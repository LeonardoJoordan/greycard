//! Prepare and render a small window of a JPEG export in parallel.
//! The worker still resolves names and hands finished pixels to the
//! writer in order. All frames in the window share one Subject session.

use super::shelf::FileKey;
use super::*;
use crate::ai::ExportSubject;
use crate::queue::{Frame, Set};
use greycard_edit::mask::Shape;
use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{Builder, JoinHandle};

// Nine: with the finish and the encode off the writer, six left a 16-core
// machine a third idle; nine took a batch of small JPEGs 9% faster,
// twelve no faster again (5950X and RTX 5070, 2026-12-06).
const IN_FLIGHT: usize = 9;
/// Set to a number from 1 to 16, the frames in flight in its place:
/// for measuring a machine's batch at other depths.
const IN_FLIGHT_VAR: &str = "GREYCARD_EXPORT_IN_FLIGHT";

/// The frames prepared side by side: [`IN_FLIGHT`], or what
/// [`IN_FLIGHT_VAR`] asks.
fn in_flight() -> usize {
    std::env::var(IN_FLIGHT_VAR)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| (1..=16).contains(n))
        .unwrap_or(IN_FLIGHT)
}
// Finished frames can wait for their turn at the writer while their
// slots take new work. Bound that lookahead even if the first frame stalls.
fn lookahead() -> usize {
    2 * in_flight()
}
pub(super) const MAX_PIXELS: u64 = 24_000_000;
// Keep the previous pixel budget for large images and their intermediates.
const BUFFER_PIXELS: u64 = 3 * MAX_PIXELS;
const FREE_RAM: u64 = 6 * (1 << 30);

type Rendered = (Instant, Edit, export::Unwritten);

enum Work {
    Running(JoinHandle<Option<Rendered>>),
    Finished(Option<Box<Rendered>>),
}

impl Work {
    fn take(self) -> Option<Rendered> {
        match self {
            Self::Running(thread) => thread.join().ok().flatten(),
            Self::Finished(rendered) => rendered.map(|r| *r),
        }
    }
}

// Wake the dispatcher on every exit, including a panicking render.
struct OnFinish(usize, Sender<usize>);

impl Drop for OnFinish {
    fn drop(&mut self) {
        let _ = self.1.send(self.0);
    }
}

struct Pending {
    index: usize,
    file: FileKey,
    cache_source: PathBuf,
    pixels: u64,
    work: Work,
}

pub(super) struct Pipeline {
    set: Arc<Set>,
    subject: Arc<ExportSubject>,
    /// The frames' finish on the device, where it takes them.
    finish: Option<Arc<crate::finish::GpuFinish>>,
    lenses: Option<Arc<greycard_lens::Database>>,
    pending: VecDeque<Pending>,
    finished_tx: Sender<usize>,
    finished_rx: Receiver<usize>,
    rendered: usize,
}

impl Pipeline {
    pub(super) fn new(
        set: Arc<Set>,
        editor: &mut Ai,
        lenses: Option<Arc<greycard_lens::Database>>,
        gpu: Option<&greycard_gpu::Context>,
    ) -> Option<Self> {
        // The mask debugger writes one set of fixed filenames.
        if std::env::var_os("GREYCARD_AI_DUMP").is_some()
            || greycard_ai::ram::measured_available()? < FREE_RAM
        {
            return None;
        }
        let store = greycard_ai::Store::user().ok()?;
        if !crate::ai::unattended(&Shape::Subject {}, Some(&store), &[])
            .is_some_and(|model| model.id == greycard_ai::SUBJECT_WEBGPU.id && store.have(model))
        {
            return None;
        }
        let session = editor.take_export_subject();
        if session.is_none() && editor.has_card_subject() {
            return None;
        }
        let finish = gpu.and_then(crate::finish::GpuFinish::new).map(Arc::new);
        let subject = Arc::new(ExportSubject::new(session, store, gpu, finish.clone()).ok()?);
        let (finished_tx, finished_rx) = mpsc::channel();
        tracing::info!(
            "export: preparing up to {} JPEGs with one WebGPU Subject session",
            in_flight()
        );
        Some(Self {
            set,
            subject,
            finish,
            lenses,
            pending: VecDeque::new(),
            finished_tx,
            finished_rx,
            rendered: 0,
        })
    }

    pub(super) fn serves(
        &self,
        set: &Arc<Set>,
        lenses: Option<&Arc<greycard_lens::Database>>,
    ) -> bool {
        let same_lenses = match (self.lenses.as_ref(), lenses) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        Arc::ptr_eq(&self.set, set) && same_lenses && !set.is_canceled() && !self.subject.stopped()
    }

    pub(super) fn render(
        &mut self,
        index: usize,
        frame: &Frame,
        lock: &Mutex<Queue>,
        opened: Option<&std::path::Path>,
        deliver: &Deliver,
    ) -> Option<Rendered> {
        while self.pending.front().is_some_and(|p| p.index < index) {
            let _ = self.pending.pop_front()?.work.take();
        }
        let mut next = {
            let q = lock.lock().expect("worker queue");
            std::iter::once((index, frame.clone()))
                .chain(
                    q.exports
                        .iter()
                        .take(lookahead() - 1)
                        .map_while(|job| match job {
                            Job::ExportFrame { set, index, frame }
                                if Arc::ptr_eq(set, &self.set) =>
                            {
                                Some((*index, frame.clone()))
                            }
                            _ => None,
                        }),
                )
                .collect::<VecDeque<_>>()
        };
        loop {
            while let Ok(done) = self.finished_rx.try_recv() {
                self.complete(done);
            }
            self.fill(&mut next, opened, deliver);
            let front = self.pending.front()?;
            if front.index != index {
                return None;
            }
            if matches!(front.work, Work::Finished(_)) {
                break;
            }
            // Refill on any completed frame, even while the writer is
            // waiting for the first frame's result.
            let done = self.finished_rx.recv().ok()?;
            self.complete(done);
        }
        let pending = self.pending.pop_front()?;
        let rendered = pending.work.take()?;
        if FileKey::of(&pending.file.path).as_ref() != Some(&pending.file) {
            return None;
        }
        self.rendered += 1;
        Some(rendered)
    }

    fn complete(&mut self, index: usize) {
        if let Some(pending) = self.pending.iter_mut().find(|p| p.index == index) {
            let work = std::mem::replace(&mut pending.work, Work::Finished(None));
            pending.work = Work::Finished(work.take().map(Box::new));
        }
    }

    fn fill(
        &mut self,
        next: &mut VecDeque<(usize, Frame)>,
        opened: Option<&std::path::Path>,
        deliver: &Deliver,
    ) {
        // Do not keep more full-float images under memory pressure.
        if !greycard_ai::ram::measured_available().is_some_and(|b| b >= FREE_RAM) {
            return;
        }
        let mut active = self
            .pending
            .iter()
            .filter(|p| matches!(p.work, Work::Running(_)))
            .count();
        let mut buffered: u64 = self.pending.iter().map(|p| p.pixels).sum();
        let (in_flight, lookahead) = (in_flight(), lookahead());
        while active < in_flight
            && self.pending.len() < lookahead
            && !self.set.is_canceled()
            && !self.subject.stopped()
        {
            let Some(&(index, ref frame)) = next.front() else {
                break;
            };
            if self.pending.iter().any(|p| p.index == index) {
                next.pop_front();
                continue;
            }
            let Some(pixels) = eligible_pixels(frame, opened) else {
                // Leave the first unsupported frame to the ordinary worker.
                next.clear();
                break;
            };
            if buffered + pixels > BUFFER_PIXELS {
                break;
            }
            let cache_source = crate::mask_base::canonical(&frame.source);
            // Aliases or versions of one source can share a mask
            // cache slot. Only one may write that slot at a time.
            if self.pending.iter().any(|p| p.cache_source == cache_source) {
                break;
            }
            let Some(file) = FileKey::of(&frame.source) else {
                next.clear();
                break;
            };
            let (_, frame) = next.pop_front().expect("a candidate was just inspected");
            let source = file.clone();
            let subject = self.subject.clone();
            let finish = self.finish.clone();
            let set = self.set.clone();
            let lenses = self.lenses.clone();
            let deliver = deliver.clone();
            let done = OnFinish(index, self.finished_tx.clone());
            let Ok(work) = Builder::new()
                .name("greycard export frame".into())
                .spawn(move || {
                    let _done = done;
                    if set.is_canceled() || subject.stopped() {
                        return None;
                    }
                    let started = Instant::now();
                    let (edit, rendered) = export::export_pipelined(
                        &frame,
                        &source,
                        subject,
                        finish.as_deref(),
                        lenses.as_deref(),
                        &deliver,
                        &set.settings,
                        set.exposure_at(index),
                        set.focus_review(),
                    )?;
                    Some((started, edit, rendered))
                })
            else {
                next.clear();
                break;
            };
            self.pending.push_back(Pending {
                index,
                file,
                cache_source,
                pixels,
                work: Work::Running(work),
            });
            active += 1;
            buffered += pixels;
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.subject.stop();
        for pending in self.pending.drain(..) {
            let _ = pending.work.take();
        }
        tracing::info!(
            "export: {} frames rendered with the shared Subject session",
            self.rendered
        );
    }
}

pub(super) fn eligible(frame: &Frame, opened: Option<&std::path::Path>) -> bool {
    eligible_pixels(frame, opened).is_some()
}

fn eligible_pixels(frame: &Frame, opened: Option<&std::path::Path>) -> Option<u64> {
    if opened == Some(frame.source.as_path()) || !frame.edit.retouch.is_empty() {
        return None;
    }
    if !frame
        .source
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg"))
    {
        return None;
    }
    let mut learned = frame
        .edit
        .adjustments
        .iter()
        .filter(|a| a.enabled)
        .flat_map(|a| a.mask.live().map(|(_, c)| &c.shape))
        .filter(|shape| shape.is_learned())
        .peekable();
    if learned.peek().is_none()
        || !learned.all(|shape| matches!(shape, Shape::Subject {} | Shape::Background {}))
    {
        return None;
    }
    greycard_core::picture::stance_path(&frame.source)
        .ok()
        .and_then(|(_, size)| size)
        .map(|(w, h)| u64::from(w) * u64::from(h))
        .filter(|&pixels| pixels <= MAX_PIXELS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use greycard_edit::{Adjustment, mask::Component};

    #[test]
    fn only_supported_jpegs_use_the_shared_subject_session() {
        let dir = crate::testing::scratch_dir("export-subject");
        let source = dir.join("frame.JPG");
        image::RgbImage::new(32, 24).save(&source).unwrap();
        let mut frame = Frame {
            source: source.clone(),
            edit: Edit::default(),
            version: None,
            turn: 0,
            time_shift: 0,
            seed_blend: false,
            out: dir.join("out.jpg"),
            moved_from: None,
        };
        assert!(!eligible(&frame, None));
        let mut adjustment = Adjustment::default();
        adjustment.mask.components.push(Component {
            shape: Shape::Subject {},
            ..Default::default()
        });
        frame.edit.adjustments.push(adjustment);
        assert!(eligible(&frame, None));
        assert!(!eligible(&frame, Some(&source)));
        frame.edit.adjustments[0].mask.components.push(Component {
            shape: Shape::Sky { picks: Vec::new() },
            ..Default::default()
        });
        assert!(!eligible(&frame, None));
        frame.edit.adjustments[0].mask.components[1].enabled = false;
        assert!(eligible(&frame, None));
        crate::testing::remove_dir_retry(&dir);
    }
}
