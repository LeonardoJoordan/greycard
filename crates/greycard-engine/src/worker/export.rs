//! The export path: opening a frame for it, and writing its picture.

use super::*;
use crate::export_diagnostics as diagnostics;
use crate::exposure;
use crate::walk::NoLearned;

/// The open file to be written to `path` under `edit` at `turn`:
/// walked through its stage list for the export from what the window's
/// walks kept, `held`, and finished under the sheet's `settings`. The
/// walk resumes from a copy of the window's points, sharing their
/// pictures: what it keeps and lets go of in resuming is the copy's, so
/// the window's points (on the device too) are as they were for its
/// next develop. With `gpu` the export's device stages run there as the
/// viewport's do, so the viewport's points serve it; without one it
/// resumes only from a point the CPU made. The file to write, and what
/// of the edit was left out.
#[allow(clippy::too_many_arguments)]
pub(super) fn export_open(
    edit: &Edit,
    turn: u8,
    input: Option<&Input>,
    held: Option<&FrameKept>,
    models: &mut WorkerModels<'_>,
    lenses: Option<&greycard_lens::Database>,
    gpu: &mut Option<greycard_gpu::Context>,
    written: Written,
) -> Result<(Unwritten, Vec<String>), String> {
    let Some(f) = input else {
        return Err("no file is open".into());
    };
    let (rendered, left_out) =
        render_open(edit, turn, f, held, models, lenses, gpu, &written.settings)?;
    let lens = lens_named(f, edit, lenses);
    let unwritten = Unwritten {
        rendered,
        edit: edit.clone(),
        written,
        lens,
        developed: crate::memory::pixels(&f.walked().facts(turn)),
        review_exposure: false,
        focus: None,
        encoded: None,
    };
    Ok((unwritten, left_out))
}

/// [`export_open`]'s pixels, with what of the edit was left out.
#[allow(clippy::too_many_arguments)]
pub(super) fn render_open(
    edit: &Edit,
    turn: u8,
    input: &Input,
    held: Option<&FrameKept>,
    models: &mut WorkerModels<'_>,
    lenses: Option<&greycard_lens::Database>,
    gpu: &mut Option<greycard_gpu::Context>,
    settings: &greycard_render::export::Settings,
) -> Result<(greycard_render::export::Rendered, Vec<String>), String> {
    let mut kept = held.map(|h| h.kept.clone()).unwrap_or_default();
    let (image, finish, mut left_out) = walk_for_export(
        input.walked(),
        edit,
        turn,
        models,
        lenses,
        settings,
        &mut kept,
        gpu,
    )?;
    drop(kept);
    let rendered = timed_finish(None, &image, edit, &finish, settings)?;
    left_out.extend(lens_left_out(input, edit, lenses));
    Ok((rendered, left_out))
}

/// Where and how an export's file is written: the sheet's `settings`,
/// at `path`, with the source's EXIF from `metadata`, its capture times
/// moved by the frame's `time_shift`.
pub(super) struct Written {
    pub settings: greycard_render::export::Settings,
    pub path: PathBuf,
    pub source: Option<PathBuf>,
    pub metadata: Option<Arc<greycard_core::decode::RawMetadata>>,
    pub time_shift: i64,
}

/// A frame's file, its pixels finished and not yet written: all of it
/// its own, so it is written off the worker ([`super::writer`]). The
/// finish stays on the worker: it runs on every core already, and
/// moved beside the next develop it slowed that develop as much as it
/// saved and held the frame's floats, not its bytes (§761's batch,
/// 2026-11-28).
pub(super) struct Unwritten {
    rendered: greycard_render::export::Rendered,
    edit: Edit,
    written: Written,
    lens: Option<greycard_core::exif::LensName>,
    /// The frame's own pixels, as developed ([`crate::memory::pixels`]),
    /// whatever size it is written at.
    developed: u64,
    pub(super) review_exposure: bool,
    /// The focus review's reading, on its way from the thread reading it
    /// beside the finish; the writer waits for it (§775).
    pub(super) focus: Option<std::sync::mpsc::Receiver<Option<crate::export_selection::Reading>>>,
    /// The file already encoded, where the frame was
    /// ([`Self::encode_ahead`]): the writer has only to write it, and
    /// the pixels are let go of.
    encoded: Option<Vec<u8>>,
}

impl Unwritten {
    /// Use the name resolved by the set when it reaches this frame.
    pub(super) fn at(mut self, path: PathBuf) -> Self {
        self.set_path(path);
        self
    }

    pub(super) fn set_path(&mut self, path: PathBuf) {
        self.written.path = path;
    }

    /// The file encoded and written; written alone where it was
    /// encoded ahead.
    pub fn write(&self) -> Result<(), String> {
        match &self.encoded {
            Some(bytes) => {
                let _write = diagnostics::span("encode_and_write", self.written.source.as_deref());
                write_file(&self.written.path, bytes)
            }
            None => write_rendered(&self.rendered, &self.edit, &self.written, self.lens.clone()),
        }
    }

    /// The file encoded now, on the caller's thread, so that frames
    /// made side by side are encoded side by side and the writer, which
    /// writes them in order one at a time, has only to write each; the
    /// pixels are let go of. Nothing of the file hangs on its name,
    /// which the set resolves later ([`Self::at`]). A failed encode is
    /// left to the writer, which fails the frame in its words.
    pub(super) fn encode_ahead(&mut self) {
        let _encode = diagnostics::span("encode_ahead", self.written.source.as_deref());
        if let Ok(bytes) =
            encode_rendered(&self.rendered, &self.edit, &self.written, self.lens.clone())
        {
            self.encoded = Some(bytes);
            self.rendered.pixels = greycard_render::export::Pixels::Eight(Vec::new());
        }
    }

    /// The frame's own pixels, as developed: what the develop of a
    /// frame like it is priced by.
    pub fn developed(&self) -> u64 {
        self.developed
    }

    /// The bytes it holds while it is written: its pixels, and the file
    /// encoded in memory before it goes to the disk
    /// ([`encoded_reckoning`]).
    pub fn held(&self) -> u64 {
        if let Some(bytes) = &self.encoded {
            return bytes.len() as u64;
        }
        let pixels = match &self.rendered.pixels {
            greycard_render::export::Pixels::Eight(p) => p.len() as u64,
            greycard_render::export::Pixels::Sixteen(p) => 2 * p.len() as u64,
        };
        let settings = &self.written.settings;
        let packet = settings.metadata != greycard_render::export::Metadata::None;
        pixels.saturating_add(encoded_reckoning(settings.format, pixels, packet))
    }
}

/// What an encode of `pixels` bytes holds in memory beside them, at
/// most, in `format`, `packet` when the file carries metadata
/// ([`greycard_render::export::write`]): a TIFF and a WebP (lossless
/// here) as large as the pixels; a PNG as large, compressed or not, and
/// a JPEG half as large at the most, each twice over when its XMP packet
/// is put in, which copies the file.
pub(super) fn encoded_reckoning(
    format: greycard_render::export::Format,
    pixels: u64,
    packet: bool,
) -> u64 {
    use greycard_render::export::Format;
    let copies = if packet { 2 } else { 1 };
    match format {
        Format::Tiff | Format::WebP => pixels,
        Format::Png => pixels.saturating_mul(copies),
        Format::Jpeg => (pixels / 2).saturating_mul(copies),
    }
}

/// The lens picked by hand that the export goes without, when it does
/// ([`crate::lens::left_out`]).
fn lens_left_out(
    input: &Input,
    edit: &Edit,
    lenses: Option<&greycard_lens::Database>,
) -> Option<String> {
    let (make, model, shot) = input.identity();
    crate::lens::left_out((make, model, shot, input.is_raw()), &edit.lens, lenses)
}

/// The lens the export names where its source names none
/// ([`crate::lens::named`]).
fn lens_named(
    input: &Input,
    edit: &Edit,
    lenses: Option<&greycard_lens::Database>,
) -> Option<greycard_core::exif::LensName> {
    let (make, model, shot) = input.identity();
    crate::lens::named((make, model, shot, input.is_raw()), &edit.lens, lenses)
}

/// A set frame's edit with its learned-denoiser blend seeded from the
/// raw's ISO when it has no sidecar yet, as its first open would.
pub(super) fn seeded(edit: &Edit, seed: bool, input: Option<&Input>) -> Edit {
    let mut edit = edit.clone();
    if seed && let Some(Input::Raw(f)) = input {
        edit.noise.learned_strength = Noise::blend_for_iso(f.shot.iso);
    }
    edit
}

/// A frame of a set that is not the open file: opened, walked through
/// its stage list for the export ([`walk_export`]), and finished for
/// `path`, the open file's base and learned pair left as they were for
/// the next develop. The edit it is written under, the file to write,
/// and what of the edit was left out. With `gpu`, its device stages run
/// there.
#[allow(clippy::too_many_arguments)]
pub(super) fn export_other(
    frame: &crate::queue::Frame,
    ai: &mut Ai,
    cache: Option<&greycard_ai::DenoiseCache>,
    lenses: Option<&greycard_lens::Database>,
    gpu: &mut Option<greycard_gpu::Context>,
    deliver: &Deliver,
    settings: &greycard_render::export::Settings,
    path: &std::path::Path,
    exposure: Option<exposure::Frame<'_>>,
    focus: Option<Arc<crate::export_selection::Selection>>,
) -> Result<(Edit, Unwritten, Vec<String>), String> {
    let _frame = diagnostics::span("render_serial", Some(&frame.source));
    let (input, metadata) = timed_open(&frame.source).map_err(|e| format!("{e:#}"))?;
    export_decoded(
        frame,
        (input, metadata),
        ai,
        cache,
        lenses,
        gpu,
        None,
        deliver,
        settings,
        path,
        exposure,
        focus,
    )
}

/// Try the same export with the set's shared Subject session. A frame
/// that needs the engine's GPU context or its retry path is left to the
/// ordinary export worker.
#[allow(clippy::too_many_arguments)]
pub(super) fn export_pipelined(
    frame: &crate::queue::Frame,
    file: &super::shelf::FileKey,
    subject: Arc<crate::ai::ExportSubject>,
    finisher: Option<&crate::finish::GpuFinish>,
    lenses: Option<&greycard_lens::Database>,
    deliver: &Deliver,
    settings: &greycard_render::export::Settings,
    exposure: Option<exposure::Frame<'_>>,
    focus: Option<Arc<crate::export_selection::Selection>>,
) -> Option<(Edit, Unwritten)> {
    let _frame = diagnostics::span("render_pipeline", Some(&frame.source));
    // Key the mask to the source about to be decoded. A replacement
    // while the frame is in flight must not give its mask the new key.
    let print = crate::mask_base::print(
        Some(&frame.source),
        &frame.edit,
        frame.turn,
        crate::mask_base::Size::Full,
    );
    let decoded = timed_open(&frame.source).ok()?;
    let facts = decoded.0.walked().facts(frame.turn % 4);
    if subject.stopped()
        || super::shelf::FileKey::of(&frame.source).as_ref() != Some(file)
        || crate::memory::pixels(&facts) > super::export_pipeline::MAX_PIXELS
    {
        return None;
    }
    let purpose = crate::stages::Purpose::Export(Box::new(settings.clone()));
    let stages = crate::stages::stages(&frame.edit, &purpose, &facts, lenses);
    if crate::walk::plan(&stages, &purpose, true).contains(&crate::walk::Place::Gpu) {
        return None;
    }
    let mut ai = Ai::new();
    ai.use_export_subject(subject, print);
    let (edit, unwritten, left_out) = export_decoded(
        frame, decoded, &mut ai, None, lenses, &mut None, finisher, deliver, settings, &frame.out,
        exposure, focus,
    )
    .ok()?;
    let mut unwritten = unwritten;
    if left_out.is_empty() {
        unwritten.encode_ahead();
    }
    left_out.is_empty().then_some((edit, unwritten))
}

#[allow(clippy::too_many_arguments)]
fn export_decoded(
    frame: &crate::queue::Frame,
    (input, metadata): (Input, greycard_core::decode::RawMetadata),
    ai: &mut Ai,
    cache: Option<&greycard_ai::DenoiseCache>,
    lenses: Option<&greycard_lens::Database>,
    gpu: &mut Option<greycard_gpu::Context>,
    finisher: Option<&crate::finish::GpuFinish>,
    deliver: &Deliver,
    settings: &greycard_render::export::Settings,
    path: &std::path::Path,
    exposure: Option<exposure::Frame<'_>>,
    focus: Option<Arc<crate::export_selection::Selection>>,
) -> Result<(Edit, Unwritten, Vec<String>), String> {
    let edit = seeded(&frame.edit, frame.seed_blend, Some(&input));
    ai.forget(Some(frame.source.clone()));
    let lens_words = lens_left_out(&input, &edit, lenses);
    let lens = lens_named(&input, &edit, lenses);
    let developed = crate::memory::pixels(&input.walked().facts(frame.turn % 4));
    let mut models = WorkerModels::new(ai, cache, deliver, 0);
    let develop = diagnostics::span("develop", Some(&frame.source));
    let (image, finish, mut left_out) = develop_export(
        input,
        &edit,
        frame.turn % 4,
        // A set frame is no develop of the window's: its fills are
        // said under the generation no develop has.
        &mut models,
        lenses,
        gpu,
        settings,
    )?;
    drop(develop);
    left_out.extend(lens_words);
    // The focus review reads the develop on a thread of its own, beside
    // the finish and the file's encoding: its model waits on the card,
    // and only the writer needs its answer (§775).
    let focus = focus.map(|selection| {
        let (image, source) = (image.clone(), frame.source.clone());
        let (answer, reading) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("greycard focus review".into())
            .spawn(move || {
                let _focus = diagnostics::span("focus_review_score", Some(&source));
                let read = selection.read_focus(&image);
                drop(image);
                tracing::debug!(
                    target: "focus_review",
                    "{}: {:?}",
                    source.display(),
                    read.as_ref().map(|r| &r.people)
                );
                let _ = answer.send(read);
            })
            .map(|_| reading)
    });
    let focus = match focus {
        Some(Ok(reading)) => Some(reading),
        Some(Err(e)) => {
            tracing::warn!("export focus review: no thread to read the frame on: {e}");
            None
        }
        None => None,
    };
    let mut render_edit = edit.clone();
    let mut review_exposure = false;
    if let Some(exposure::Frame { batch, index }) = exposure {
        let _exposure = diagnostics::span("auto_exposure", Some(&frame.source));
        let decision = models
            .exposure_mask(&image, &finish)
            .map_or(exposure::Decision::Review, |(raster, inverted)| {
                batch.decide(index, &image, &edit, finish.kind, &raster, inverted)
            });
        match decision {
            exposure::Decision::Adjust { stops, review } => {
                render_edit.light = edit.light.effective();
                render_edit.light.enabled = true;
                render_edit.light.exposure += stops;
                review_exposure = review;
                tracing::info!(
                    "automatic exposure: {} {stops:+.2} EV",
                    frame.source.display()
                );
            }
            exposure::Decision::Review => review_exposure = true,
            exposure::Decision::Keep => {}
        }
        if review_exposure {
            tracing::info!(
                "automatic exposure: {} needs review",
                frame.source.display()
            );
        }
    }
    let rendered = {
        let _finish = diagnostics::span("finish_pixels", Some(&frame.source));
        timed_finish(finisher, &image, &render_edit, &finish, settings)?
    };
    let unwritten = Unwritten {
        rendered,
        edit: render_edit,
        written: Written {
            settings: settings.clone(),
            path: path.to_path_buf(),
            source: Some(frame.source.clone()),
            metadata: Some(Arc::new(metadata)),
            time_shift: frame.time_shift,
        },
        lens,
        developed,
        review_exposure,
        focus,
        encoded: None,
    };
    Ok((edit, unwritten, left_out))
}

/// `input` walked under `edit` at `turn` through its stage list for
/// the export, from nothing kept, with `models`'s models and on `gpu`
/// where the plan puts a stage there, and finished under the sheet's
/// `settings` with its border and mark: the file's pixels. Beside
/// them, what of the edit was left out, in [`left_out_of`]'s words and
/// then [`learned_masks`]'.
#[cfg(test)]
pub(super) fn walk_export(
    input: Input,
    edit: &Edit,
    turn: u8,
    models: &mut WorkerModels<'_>,
    lenses: Option<&greycard_lens::Database>,
    gpu: &mut Option<greycard_gpu::Context>,
    settings: &greycard_render::export::Settings,
) -> Result<(greycard_render::export::Rendered, Vec<String>), String> {
    let (image, finish, left_out) =
        develop_export(input, edit, turn, models, lenses, gpu, settings)?;
    let rendered = timed_finish(None, &image, edit, &finish, settings)?;
    Ok((rendered, left_out))
}

fn develop_export(
    input: Input,
    edit: &Edit,
    turn: u8,
    models: &mut WorkerModels<'_>,
    lenses: Option<&greycard_lens::Database>,
    gpu: &mut Option<greycard_gpu::Context>,
    settings: &greycard_render::export::Settings,
) -> Result<(Arc<WorkingImage>, crate::finish::FinishInput, Vec<String>), String> {
    let mut kept = crate::walk::Kept::new();
    let (image, finish, left_out) = walk_for_export(
        input.walked(),
        edit,
        turn,
        models,
        lenses,
        settings,
        &mut kept,
        gpu,
    )?;
    Ok((image, finish, left_out))
}

/// [`crate::finish::finish_file`], its time in the log; on `gpu` where
/// it takes the frame ([`crate::finish::finish_file_with`]).
fn timed_finish(
    gpu: Option<&crate::finish::GpuFinish>,
    image: &WorkingImage,
    edit: &Edit,
    finish: &crate::finish::FinishInput,
    settings: &greycard_render::export::Settings,
) -> Result<greycard_render::export::Rendered, String> {
    let started = Instant::now();
    let rendered = crate::finish::finish_file_with(gpu, image, edit, finish, settings)
        .map_err(|e| format!("{e:#}"))?;
    tracing::info!(
        "finished {}x{} for the export in {:.2} s",
        rendered.width,
        rendered.height,
        started.elapsed().as_secs_f64()
    );
    Ok(rendered)
}

/// `input` walked under `edit` at `turn` through its stage list for
/// the export, from what `kept` holds, with `models`'s models, its
/// device stages on `gpu` where one is lent (a declined or failed
/// op runs on the CPU, as the viewport's does): the picture before the
/// finish and what the finish reads beside it. Beside them, what of the edit was left out, in
/// [`left_out_of`]'s words and then [`learned_masks`]'. The walk keeps
/// nothing new in `kept` but the patched picture a learned mask beside
/// a Fill is made on.
#[allow(clippy::too_many_arguments)]
pub(super) fn walk_for_export(
    input: crate::walk::Input,
    edit: &Edit,
    turn: u8,
    models: &mut WorkerModels<'_>,
    lenses: Option<&greycard_lens::Database>,
    settings: &greycard_render::export::Settings,
    kept: &mut crate::walk::Kept,
    gpu: &mut Option<greycard_gpu::Context>,
) -> Result<(Arc<WorkingImage>, crate::finish::FinishInput, Vec<String>), String> {
    use crate::stages::{Keep, LEARNED_DENOISER, Purpose, Skip, Stage, Step, Tap, stages};
    use crate::walk::{Buf, ExportHold, plan, walk};

    let started = Instant::now();
    models.edit = edit.clone();
    models.turn = turn;
    models.run_unmade = true;
    models.patient = true;
    models.short = None;
    let purpose = Purpose::Export(Box::new(settings.clone()));
    let facts = input.facts(turn);
    let mut steps = stages(edit, &purpose, &facts, lenses);
    // Nothing is kept for a later walk: each kept point holds a picture
    // the size of the frame, and the stage after it would copy it
    // rather than change it. The patched picture alone stays when a
    // learned mask is made beside a Fill, which it is made on where the
    // Fill meets it; no other patch changes what a mask is made on.
    let on_patched = steps
        .steps
        .iter()
        .any(|s| matches!(s, Step::Tap(Tap::Masks(_))))
        && steps.ops().any(|s| {
            matches!(s, Stage::Retouch(r, ..)
                if r.patches.iter().any(|p| p.method == greycard_edit::retouch::Method::Fill))
        });
    steps.steps.retain(|s| match s {
        Step::Keep(Keep::Patched) => on_patched,
        Step::Keep(_) => false,
        _ => true,
    });
    let plan = plan(&steps, &purpose, gpu.is_some());
    let walked =
        walk(&steps, &plan, &input, kept, models, gpu, &ExportHold).map_err(|e| e.to_string())?;
    drop(input);
    debug_assert!(walked.without.is_empty(), "an export runs its fills");
    // A model the card stayed short of fails the item, rather than
    // write a picture without what the edit asks for.
    if let Some(why) = models.short.take() {
        // A removal's said as the window says it; the reason is the
        // log's.
        if let Some(&(_, need, have)) = models.fills.short.first() {
            tracing::info!("{why}; not written");
            return Err(crate::ai::FillNotHere::Card { need, have }.words());
        }
        return Err(format!("{why}; not written"));
    }
    if let Some(NoLearned::Short(why)) = &walked.meta.stood_in {
        return Err(format!("{why}; not written"));
    }
    let fills = std::mem::take(&mut models.fills);
    let masks = std::mem::take(&mut models.masks);
    let learned = std::mem::replace(&mut models.learned, LearnedReport::Off);
    // The learned denoiser as the worker's develop reports it: what
    // stood in for it, or the mosaic it has no version for.
    let unavailable = steps.skipped.iter().find_map(|(name, why)| match why {
        Skip::Unavailable(why) if *name == LEARNED_DENOISER => Some(*why),
        _ => None,
    });
    for (name, why) in super::develop::stood_down(&steps) {
        tracing::info!("{name} stood down: {why}");
    }
    let learned = match (&walked.meta.stood_in, unavailable) {
        (Some(no), _) => super::develop::stood_in_report(no),
        (None, Some(why)) => LearnedReport::Unavailable(why),
        (None, None) => learned,
    };
    let mut left_out = left_out_words(&learned, walked.meta.gave_way.as_ref(), &fills);
    left_out.extend(super::masks::profile_left_out(edit, facts.is_raw()));
    left_out.extend(super::masks::look_left_out(edit));
    left_out.extend(masks);
    let mut walked = walked;
    // The picture the masks were made on is on the finish's device
    // whole already, from the models' preview of it: where it is the
    // picture the walk ends at, the finish draws from there. The same
    // allocation, held by the walk from the preview to here, so the
    // same samples.
    let resident = match (&walked.taps.masks, &walked.buf) {
        (Some((_, base)), Buf::Working(image)) if Arc::ptr_eq(base, image) => {
            models.take_export_resident(image)
        }
        _ => None,
    };
    // Neither is read by the finish: the base the masks were made on,
    // and the sharpen's blend, which the viewport alone paints.
    walked.taps.masks = None;
    walked.sharpen_mask = None;
    let mut finish = walked.finish_input();
    finish.camera = facts.camera();
    finish.resident = resident;
    let Buf::Working(image) = walked.buf else {
        unreachable!("an export's walk ends at a picture in memory")
    };
    // The develop's line, its denoiser and fills in its words.
    super::develop::warn_failed_fills(&fills);
    let parts: Vec<String> = super::develop::learned_part(&learned)
        .into_iter()
        .chain(
            walked
                .seconds
                .iter()
                .map(|(stage, s)| format!("{stage} {s:.2} s")),
        )
        .chain(super::develop::fill_parts(&fills))
        .collect();
    tracing::info!(
        "developed {}x{} for the export: {}, total {:.2} s",
        image.width,
        image.height,
        parts.join(", "),
        started.elapsed().as_secs_f64()
    );
    Ok((image, finish, left_out))
}

/// The file of `rendered`, finished under `edit`, as `written` says:
/// the source's EXIF with its capture times moved by the frame's time
/// shift and `lens` named where the source names none, and its name
/// and edit as where it came from; encoded and written.
fn write_rendered(
    rendered: &greycard_render::export::Rendered,
    edit: &Edit,
    written: &Written,
    lens: Option<greycard_core::exif::LensName>,
) -> Result<(), String> {
    let _encode = diagnostics::span("encode_and_write", written.source.as_deref());
    let started = Instant::now();
    let bytes = encode_rendered(rendered, edit, written, lens)?;
    write_file(&written.path, &bytes)?;
    tracing::info!(
        "encoded and written in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// [`write_rendered`]'s file in memory.
fn encode_rendered(
    rendered: &greycard_render::export::Rendered,
    edit: &Edit,
    written: &Written,
    lens: Option<greycard_core::exif::LensName>,
) -> Result<Vec<u8>, String> {
    let shifted = written.metadata.as_deref().map(|m| {
        let mut m = greycard_core::exif::with_capture_shifted(m, written.time_shift);
        if let Some(lens) = &lens {
            greycard_core::exif::name_lens(&mut m, lens);
        }
        m
    });
    let origin = greycard_render::export::Origin {
        source_name: written
            .source
            .as_deref()
            .and_then(|s| s.file_name())
            .map(|n| n.to_string_lossy().into_owned()),
        edit: Some(edit.to_json()),
    };
    greycard_render::export::encode(
        rendered,
        // The sheet's words in the file's XMP as the frame was made.
        &written.settings.for_edit(edit),
        shifted.as_ref(),
        &origin,
    )
    .map_err(|e| format!("{e:#}"))
}

/// `bytes` to the file at `path`, failed in `write_with`'s words.
fn write_file(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    let _write = diagnostics::span("write_file", Some(path));
    std::fs::write(path, bytes).map_err(|e| format!("writing {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use greycard_core::exif::LensName;

    /// A frame encoded ahead, on its own thread, writes the file the
    /// writer would have encoded and written, to the byte, in each
    /// format; it holds the file's bytes alone while it waits.
    #[test]
    fn a_frame_encoded_ahead_writes_the_same_file() {
        use greycard_render::export::{Format, Metadata, Pixels, Rendered, Settings};
        let (w, h) = (64u32, 48u32);
        let pixels: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect();
        let dir =
            std::env::temp_dir().join(format!("greycard-encode-ahead-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for format in [Format::Jpeg, Format::Png, Format::WebP] {
            let frame = |name: &str| Unwritten {
                rendered: Rendered {
                    width: w,
                    height: h,
                    pixels: Pixels::Eight(pixels.clone()),
                },
                edit: Edit::default(),
                written: Written {
                    settings: Settings {
                        format,
                        metadata: Metadata::All,
                        ..Settings::default()
                    },
                    path: dir.join(name),
                    source: None,
                    metadata: None,
                    time_shift: 0,
                },
                lens: None,
                developed: (w * h) as u64,
                review_exposure: false,
                focus: None,
                encoded: None,
            };
            frame("written").write().unwrap();
            let mut ahead = frame("ahead");
            ahead.encode_ahead();
            let written = std::fs::read(dir.join("written")).unwrap();
            assert_eq!(ahead.held(), written.len() as u64, "{format:?}");
            ahead.write().unwrap();
            assert_eq!(
                std::fs::read(dir.join("ahead")).unwrap(),
                written,
                "{format:?}"
            );
        }
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// A frame waiting on the writer holds its pixels and its file
    /// encoded in memory: a 16-bit TIFF twice its pixels' bytes, a PNG
    /// with its packet three times, a JPEG with its packet twice; and it
    /// is priced by the frame it was developed from, not the size it is
    /// written at.
    #[test]
    fn a_frame_on_the_writer_holds_its_pixels_and_its_encoded_file() {
        use greycard_render::export::{Format, Metadata, Pixels, Rendered, Settings};
        let unwritten = |format, metadata, pixels| Unwritten {
            rendered: Rendered {
                width: 100,
                height: 50,
                pixels,
            },
            edit: Edit::default(),
            written: Written {
                settings: Settings {
                    format,
                    metadata,
                    ..Settings::default()
                },
                path: PathBuf::from("out"),
                source: None,
                metadata: None,
                time_shift: 0,
            },
            lens: None,
            developed: 61_000_000,
            review_exposure: false,
            focus: None,
            encoded: None,
        };
        let eight = || Pixels::Eight(vec![0; 15_000]);
        let tiff = unwritten(
            Format::Tiff,
            Metadata::All,
            Pixels::Sixteen(vec![0; 15_000]),
        );
        assert_eq!(tiff.held(), 2 * 30_000);
        assert_eq!(tiff.developed(), 61_000_000);
        assert_eq!(
            unwritten(Format::Png, Metadata::All, eight()).held(),
            3 * 15_000
        );
        assert_eq!(
            unwritten(Format::Png, Metadata::None, eight()).held(),
            2 * 15_000
        );
        assert_eq!(
            unwritten(Format::Jpeg, Metadata::All, eight()).held(),
            2 * 15_000
        );
        assert_eq!(
            unwritten(Format::Jpeg, Metadata::None, eight()).held(),
            15_000 + 7_500
        );
        assert_eq!(
            unwritten(Format::WebP, Metadata::All, eight()).held(),
            2 * 15_000
        );
    }

    /// An export of a source naming no lens carries the lens picked;
    /// one whose source names its lens carries the source's.
    #[test]
    fn an_export_names_the_lens_picked_where_its_source_names_none() {
        let dir = crate::testing::scratch_dir("export-lens-named");
        let rendered = greycard_render::export::Rendered {
            width: 2,
            height: 1,
            pixels: greycard_render::export::Pixels::Eight(vec![128; 6]),
        };
        let settings = greycard_render::export::Settings::default();
        let picked = LensName {
            make: Some("Pentax".into()),
            model: "smc PENTAX-FA 35mm F2 AL".into(),
        };
        let written = |source_lens: Option<&str>, name: &str| {
            let mut metadata = greycard_core::decode::RawMetadata {
                make: "Pentax".into(),
                model: "K-1".into(),
                ..Default::default()
            };
            metadata.exif.lens_model = source_lens.map(String::from);
            let path = dir.join(name);
            write_rendered(
                &rendered,
                &Edit::default(),
                &Written {
                    settings: settings.clone(),
                    path: path.clone(),
                    source: None,
                    metadata: Some(Arc::new(metadata)),
                    time_shift: 0,
                },
                Some(picked.clone()),
            )
            .unwrap();
            let back = greycard_core::picture::decode_picture_path(&path).unwrap();
            (back.shot.lens_make, back.shot.lens_model)
        };
        assert_eq!(
            written(None, "none.jpg"),
            (
                Some("Pentax".into()),
                Some("smc PENTAX-FA 35mm F2 AL".into())
            )
        );
        assert_eq!(
            written(Some("Own 50mm"), "own.jpg"),
            (None, Some("Own 50mm".into()))
        );
        crate::testing::remove_dir_retry(&dir);
    }
}
