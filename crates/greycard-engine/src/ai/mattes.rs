//! The Subject, Background, Sky and Landscape mattes: Subject's
//! run and the matte it shares, a Whole person's edge, the sky's
//! scene and cut, and the Landscape button's offers.

use super::*;
use crate::export_diagnostics as diagnostics;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{Builder, JoinHandle};
use std::time::Duration;

type SubjectResult = Result<greycard_ai::Mask, String>;

struct Inference {
    planes: Vec<f32>,
    prepared: Duration,
    queued: Instant,
    file: Option<PathBuf>,
    reply: SyncSender<SubjectResult>,
}

/// One WebGPU session, run on one thread for the entire export. Each
/// photo prepares the input and refines the result on its own thread.
pub(crate) struct ExportSubject {
    requests: Option<SyncSender<Inference>>,
    stopped: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    gpu_refiner: Option<Mutex<Option<greycard_gpu::MaskRefiner>>>,
    preview_resizer: Option<Mutex<Option<greycard_gpu::PreviewResizer>>>,
    /// The export's finish on the shader, which draws the preview the
    /// model sees where it draws the frames.
    finish: Option<Arc<crate::finish::GpuFinish>>,
}

impl ExportSubject {
    pub(crate) fn new(
        session: Option<Subject>,
        store: Store,
        gpu: Option<&greycard_gpu::Context>,
        finish: Option<Arc<crate::finish::GpuFinish>>,
    ) -> std::io::Result<Self> {
        let gpu_refiner = gpu.and_then(|ctx| match greycard_gpu::MaskRefiner::new(ctx) {
            Ok(refiner) => {
                tracing::info!("export Subject: using GPU mask refinement");
                Some(Mutex::new(Some(refiner)))
            }
            Err(err) => {
                tracing::warn!("export Subject: GPU mask refinement unavailable: {err}");
                None
            }
        });
        let preview_resizer = gpu.and_then(|ctx| match greycard_gpu::PreviewResizer::new(ctx) {
            Ok(resizer) => {
                tracing::info!("export Subject: using GPU preview resize");
                Some(Mutex::new(Some(resizer)))
            }
            Err(err) => {
                tracing::warn!("export Subject: GPU preview resize unavailable: {err}");
                None
            }
        });
        let (requests, waiting) = mpsc::sync_channel::<Inference>(1);
        let stopped = Arc::new(AtomicBool::new(false));
        let stop = stopped.clone();
        let worker = Builder::new()
            .name("greycard export Subject".into())
            .spawn(move || {
                let mut session = session;
                for mut request in waiting {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let result = Self::run(&mut session, &store, &mut request);
                    let failed = result.is_err();
                    let _ = request.reply.send(result);
                    if failed {
                        break;
                    }
                }
                stop.store(true, Ordering::Relaxed);
            })?;
        Ok(Self {
            requests: Some(requests),
            stopped,
            worker: Some(worker),
            gpu_refiner,
            preview_resizer,
            finish,
        })
    }

    /// The model's preview of `edit` over `image`, the whole develop,
    /// made and drawn by the export's shader in one go: resized on the
    /// device where it is past the preview's long side, nothing read
    /// back before the preview. None where it has no shader, or the
    /// shader leaves this one to the other ways.
    /// With the preview, `image` itself where it was put on the device
    /// whole from the same upload, for the frame's finish.
    pub(super) fn whole_preview(
        &self,
        image: &WorkingImage,
        edit: &Edit,
        kind: greycard_render::finish::Source,
    ) -> Option<(Rgb8, Option<greycard_viewport::export::Resident>)> {
        let finish = self.finish.as_ref()?;
        let source = (image.width as u32, image.height as u32);
        let (rendered, resident) =
            match greycard_render::export::fit_size(image.width, image.height, Some(PREVIEW)) {
                Some(size) => finish.model_preview_resized(image, size, edit, kind, true)?,
                None => (finish.model_preview(image, edit, kind, source)?, None),
            };
        let greycard_render::export::Pixels::Eight(data) = rendered.pixels else {
            return None;
        };
        let rgb = Rgb8::new(rendered.width as usize, rendered.height as usize, data);
        Some((rgb, resident))
    }

    /// The model's preview of `edit` over `fitted` (the develop made
    /// smaller from `source`), drawn by the export's shader; none where
    /// it has none, or it leaves this one to the CPU.
    pub(super) fn finish_preview(
        &self,
        fitted: &WorkingImage,
        edit: &Edit,
        kind: greycard_render::finish::Source,
        source: (u32, u32),
    ) -> Option<Rgb8> {
        let rendered = self
            .finish
            .as_ref()?
            .model_preview(fitted, edit, kind, source)?;
        let greycard_render::export::Pixels::Eight(data) = rendered.pixels else {
            return None;
        };
        Some(Rgb8::new(
            rendered.width as usize,
            rendered.height as usize,
            data,
        ))
    }

    pub(super) fn uses_gpu_mask_cache(&self) -> bool {
        self.gpu_refiner.is_some()
    }

    pub(super) fn uses_gpu_preview_cache(&self) -> bool {
        self.preview_resizer.is_some()
    }

    pub(super) fn resize_preview(
        &self,
        image: &WorkingImage,
        file: Option<&Path>,
    ) -> Option<WorkingImage> {
        let resizer = self.preview_resizer.as_ref()?;
        let size = greycard_render::export::fit_size(image.width, image.height, Some(PREVIEW))?;
        let queued = Instant::now();
        let waiting = diagnostics::span("queue_gpu_preview_resize", file);
        let mut resizer = resizer.lock().ok()?;
        drop(waiting);
        let started = Instant::now();
        let _resize = diagnostics::span("gpu_preview_resize", file);
        let result = resizer
            .as_mut()?
            .resize(image, size, greycard_render::lanczos::taps);
        match result {
            Ok(image) => {
                tracing::debug!(
                    "export Subject: GPU preview resize {:.1} ms, waited {:.1} ms",
                    started.elapsed().as_secs_f64() * 1e3,
                    (started - queued).as_secs_f64() * 1e3,
                );
                Some(image)
            }
            Err(err @ greycard_gpu::Error::Unsupported(_)) => {
                tracing::debug!("export Subject: CPU preview for this frame: {err}");
                None
            }
            Err(err) => {
                tracing::warn!("export Subject: GPU preview resize fell back to CPU: {err}");
                *resizer = None;
                None
            }
        }
    }

    fn refine_on_gpu(
        &self,
        mask: &greycard_ai::Mask,
        guide: &[f32],
        size: (usize, usize),
        raster: (usize, usize),
        radius: usize,
        file: Option<&Path>,
    ) -> Option<Vec<u8>> {
        let refiner = self.gpu_refiner.as_ref()?;
        let queued = Instant::now();
        let waiting = diagnostics::span("queue_gpu_mask_refine", file);
        let mut refiner = refiner.lock().ok()?;
        drop(waiting);
        let started = Instant::now();
        let _refine = diagnostics::span("gpu_mask_refine", file);
        let result = refiner.as_mut()?.refine(
            (guide, size),
            (&mask.data, (mask.width, mask.height)),
            raster,
            radius,
            1e-3,
        );
        match result {
            Ok(data) => {
                tracing::debug!(
                    "export Subject: GPU mask with resizes {:.1} ms, waited {:.1} ms",
                    started.elapsed().as_secs_f64() * 1e3,
                    (started - queued).as_secs_f64() * 1e3,
                );
                Some(data)
            }
            Err(err) => {
                tracing::warn!("export Subject: GPU mask refinement fell back to CPU: {err}");
                *refiner = None;
                None
            }
        }
    }

    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
    }

    pub(crate) fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }

    fn infer(&self, rgb: &Rgb8, file: Option<&Path>) -> SubjectResult {
        let prepare = Instant::now();
        let planes = {
            let _input = diagnostics::span("subject_input", file);
            Subject::input_planes(rgb)
        };
        let queued = Instant::now();
        let (reply, answer) = mpsc::sync_channel(1);
        let enqueue = diagnostics::span("queue_subject_inference", file);
        self.requests
            .as_ref()
            .expect("the Subject queue lives with its session")
            .send(Inference {
                planes,
                prepared: queued - prepare,
                queued,
                file: file.map(Path::to_path_buf),
                reply,
            })
            .map_err(|e| e.to_string())?;
        drop(enqueue);
        let _reply = diagnostics::span("await_subject_inference", file);
        answer.recv().map_err(|e| e.to_string())?
    }

    fn run(session: &mut Option<Subject>, store: &Store, request: &mut Inference) -> SubjectResult {
        let load = Instant::now();
        let file = request.file.as_deref();
        let session = match session {
            Some(session) => session,
            None => {
                let _model = diagnostics::span("load_subject_webgpu", file);
                if greycard_ai::runtime::webgpu_free_memory()
                    .is_some_and(|(free, _)| free < mask_needs(MaskModel::Subject))
                {
                    return Err("the card is short of room for Subject".into());
                }
                let loaded =
                    Subject::load_model(store, &greycard_ai::SUBJECT_WEBGPU, &export_providers())
                        .map_err(|e| e.to_string())?;
                tracing::info!("export Subject: running on {}", loaded.provider().name());
                session.insert(loaded)
            }
        };
        let infer = Instant::now();
        let running = diagnostics::span("subject_inference_webgpu", file);
        let matte = session
            .mask_from_planes(std::mem::take(&mut request.planes))
            .map_err(|e| e.to_string())?;
        drop(running);
        tracing::debug!(
            "export Subject: input {:.1} ms, queue {:.1} ms, load {:.1} ms, inference {:.1} ms, frame {}",
            request.prepared.as_secs_f64() * 1e3,
            (load - request.queued).as_secs_f64() * 1e3,
            (infer - load).as_secs_f64() * 1e3,
            infer.elapsed().as_secs_f64() * 1e3,
            request
                .file
                .as_deref()
                .and_then(Path::file_name)
                .unwrap_or_default()
                .to_string_lossy(),
        );
        Ok(matte)
    }
}

/// Where the export's Subject runs: TensorRT, CUDA under it, where
/// ONNX Runtime's NVIDIA build is the one loaded (the export worker is
/// pointed at it when it is on the machine); WebGPU otherwise. The
/// model is the WebGPU rewrite either way: the same function, and on
/// TensorRT nearer the CPU's answer than on WebGPU (§771).
pub(crate) fn export_providers() -> Vec<Provider> {
    if Provider::TensorRt.is_available() {
        vec![Provider::TensorRt, Provider::Cuda]
    } else {
        vec![Provider::WebGpu]
    }
}

impl Drop for ExportSubject {
    fn drop(&mut self) {
        self.stop();
        self.requests.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// The found sky Foliage is cut by, by base develop and raster size,
/// and what the status line said of it: a Sky with no picks too.
pub(super) type SkyCut = (
    (u64, (usize, usize)),
    Option<greycard_ai::Mask>,
    Option<String>,
);

/// A Background's own raster from the Subject matte it shares: one
/// minus every byte. Any other shape reads it unchanged; the CPU
/// reference the composed Background is checked against.
pub(super) fn background_or_not(shape: &Shape, base: &[u8]) -> Vec<u8> {
    if matches!(shape, Shape::Background {}) {
        base.iter().map(|&v| 255 - v).collect()
    } else {
        base.to_vec()
    }
}

/// A Sky raster's making, stage by stage, in seconds.
#[derive(Debug, Clone, Default)]
pub struct SkyReport {
    /// The prior's provider, and SAM's (encoder) when it ran.
    pub prior_on: Option<Provider>,
    pub sam_on: Option<Provider>,
    /// Loading the prior, when this raster loaded it.
    pub load: f64,
    pub prior: f64,
    /// SAM's loading and embedding, when this raster paid for them.
    pub sam_load: f64,
    pub embed: f64,
    pub decodes: usize,
    pub stages: sky::Times,
    /// Bringing the matte to the raster's size.
    pub raster: f64,
    pub seeded: bool,
    pub no_sky: Option<sky::NoSky>,
    /// The outline the matte was made from, at the preview's size.
    pub outline: Option<greycard_ai::Mask>,
}

impl Ai {
    pub(crate) fn use_export_subject(&mut self, subject: Arc<ExportSubject>, print: Print) {
        self.export_subject = Some((subject, print));
    }

    /// The picture the model's preview was made of, on the export
    /// finish's device already, where it is `image` (the same samples):
    /// for the frame's finish to draw from with no upload. Taken.
    pub(crate) fn take_export_resident(
        &mut self,
        image: &WorkingImage,
    ) -> Option<greycard_viewport::export::Resident> {
        let (at, resident) = self.export_resident.take()?;
        (at == image.data.as_ptr() as usize
            && resident.size() == (image.width as u32, image.height as u32))
            .then_some(resident)
    }

    /// An export can borrow the editor's existing WebGPU session.
    pub(crate) fn take_export_subject(&mut self) -> Option<Subject> {
        self.subject.take_if(|s| {
            s.provider() == Provider::WebGpu && s.model().id == greycard_ai::SUBJECT_WEBGPU.id
        })
    }

    pub(crate) fn has_card_subject(&self) -> bool {
        self.subject
            .as_ref()
            .is_some_and(|s| s.provider() != Provider::Cpu)
    }

    /// A Subject model just arrived in the store: drop the one
    /// loaded, if any, so the next Subject mask picks up the new
    /// file rather than reusing the session's first choice forever.
    /// The shared matte is that model's; a different one makes a
    /// different matte, so a Background waiting on it must not read
    /// what the old model made.
    pub fn forget_subject(&mut self) {
        self.subject = None;
        self.cpu_chosen.subject = false;
        self.subject_matte = None;
        self.other_side.subject_matte = None;
        // A Whole person made without Subject's edge is made again.
        self.cache.retain(|_, (s, _, _)| !takes_subject_edge(s));
        self.retouched
            .retain(|_, (s, _, _, _)| !takes_subject_edge(s));
    }

    /// The Subject model a Whole person's edge would run: the one
    /// loaded, else the file the store and the providers pick, else
    /// whichever of the two the store has; none with neither.
    pub(super) fn subject_in_store(&self) -> Option<&'static Model> {
        if let Some(s) = &self.subject {
            return Some(s.model());
        }
        let store = self.store.as_ref()?;
        model_for(&Shape::Subject {}, Some(store), &[])
            .filter(|m| store.have(m))
            .or_else(|| {
                [&greycard_ai::SUBJECT, &greycard_ai::SUBJECT_WEBGPU]
                    .into_iter()
                    .find(|m| store.have(m))
            })
    }

    /// The Subject matte of base develop `stamp` at the raster's size
    /// (`raster`, as turned), as a Subject shape makes it, and the
    /// provider it ran on: the one kept in `subject_matte` when it is
    /// this develop's, else a run of `model`, kept there after. A
    /// Subject, a Background and a Whole person on one picture cost
    /// the model one run.
    pub(super) fn subject_base(
        &mut self,
        stamp: u64,
        raster: (usize, usize),
        model: &'static Model,
        store: &Store,
    ) -> Result<(Vec<u8>, Provider), String> {
        if let Some((s, base, provider)) = &self.subject_matte
            && *s == stamp
        {
            return Ok((base.clone(), *provider));
        }
        let (mask, provider) = if let Some((export, _)) = &self.export_subject {
            if model.id != greycard_ai::SUBJECT_WEBGPU.id {
                return Err("the export's Subject model changed".into());
            }
            let (_, rgb, _) = self
                .preview
                .as_ref()
                .expect("a preview is made before a mask");
            (export.infer(rgb, self.file.as_deref())?, Provider::WebGpu)
        } else {
            self.mask_room(MaskModel::Subject)?;
            let providers = self.mask_providers();
            if self.subject.is_none() {
                self.cpu_chosen.subject = self.mask_cpu;
            }
            let (_, rgb, _) = self
                .preview
                .as_ref()
                .expect("a preview is made before a mask");
            let subject = match &mut self.subject {
                Some(s) => s,
                None => {
                    let _load = diagnostics::span("load_subject", self.file.as_deref());
                    self.subject.insert(
                        Subject::load_model(store, model, &providers).map_err(|e| e.to_string())?,
                    )
                }
            };
            diagnostics::event("subject_provider", || {
                serde_json::json!({
                    "photo": self.file.as_deref().and_then(Path::file_name),
                    "provider": format!("{:?}", subject.provider()),
                })
            });
            let _infer = diagnostics::span("subject_inference", self.file.as_deref());
            (
                subject.mask(rgb).map_err(|e| e.to_string())?,
                subject.provider(),
            )
        };
        let (_, rgb, luma) = self
            .preview
            .as_ref()
            .expect("a preview is made before a mask");
        let refine_start = Instant::now();
        let radius = (rgb.width / 256).max(2);
        let base = self
            .export_subject
            .as_ref()
            .and_then(|(export, _)| {
                export.refine_on_gpu(
                    &mask,
                    luma,
                    (rgb.width, rgb.height),
                    raster,
                    radius,
                    self.file.as_deref(),
                )
            })
            .unwrap_or_else(|| {
                let _refine = diagnostics::span("cpu_mask_refine", self.file.as_deref());
                let refined = refine(&mask, luma, rgb.width, rgb.height, radius, 1e-3);
                dump(rgb, &mask, &refined);
                refined.resampled(raster.0, raster.1).to_u8()
            });
        if self.export_subject.is_some() {
            tracing::debug!(
                "export Subject: refine and resample {:.1} ms",
                refine_start.elapsed().as_secs_f64() * 1e3
            );
        }
        self.subject_matte = Some((stamp, base.clone(), provider));
        Ok((base, provider))
    }

    /// Subject's matte for a Whole person on base develop `stamp` made
    /// at `turn`, unturned as the People view is: the one a Subject or
    /// Background made on it, in memory or on disk, else a run of the
    /// Subject model, kept for them as theirs. Without the model in
    /// the store, or with a run that fails, why: the person then keeps
    /// SAM's edge, and the People run never waits on a download.
    pub(super) fn person_edge(
        &mut self,
        stamp: u64,
        turn: u8,
        raster: (usize, usize),
        store: &Store,
    ) -> Result<greycard_ai::Mask, Edgeless> {
        #[cfg(any(test, feature = "testing"))]
        if self.sams_edge_only {
            return Err(Edgeless {
                why: "SAM's edge asked for by a test".into(),
                failed: false,
            });
        }
        let Some(model) = self.subject_in_store() else {
            return Err(Edgeless {
                why: "the Subject model is not downloaded".into(),
                failed: false,
            });
        };
        let kept = self
            .subject_matte
            .as_ref()
            .filter(|(s, _, _)| *s == stamp)
            .map(|(_, base, _)| base.clone());
        let on_disk = || {
            let path = self.cached_path(&Shape::Subject {}, Some(model), turn)?;
            read_raster(&path, raster.0, raster.1)
        };
        let base = match kept.or_else(on_disk) {
            Some(base) => base,
            None => {
                let (base, _) = self
                    .subject_base(stamp, raster, model, store)
                    .map_err(|e| Edgeless {
                        why: format!("Subject did not run ({e})"),
                        failed: true,
                    })?;
                if let Some(path) = self.cached_path(&Shape::Subject {}, Some(model), turn) {
                    write_raster(&path, raster.1, &base);
                }
                base
            }
        };
        let (data, w, h) = rotate(&base, raster.0, raster.1, 1, (4 - turn % 4) % 4);
        Ok(greycard_ai::Mask::new(
            w,
            h,
            data.into_iter().map(|v| v as f32 / 255.0).collect(),
        ))
    }

    /// What the status line says of a Sky or Landscape raster that
    /// comes back from a cache, in memory or on disk, with nothing in
    /// it: the gate found none. The raster is the only record a cache
    /// keeps, and an empty one means exactly that: once a gate passes,
    /// a share of the frame is labeled the shape (half a percent for a
    /// sky; a core of a quarter of one for a landscape group), the
    /// outline is never empty (the labels are its fallback, or are it),
    /// and so neither is the matte made from it. A raster made just now
    /// carries the gate's own word (`sky_matte`, `landscape_matte`).
    /// Nothing for any other shape.
    pub(super) fn empty_note(&self, shape: &Shape, raster: &Raster) -> Option<String> {
        if raster.data().iter().any(|&v| v > 0) {
            return None;
        }
        match shape {
            Shape::Sky { .. } => Some(no_sky_note(self.file.as_deref())),
            Shape::Landscape { group } => Some(none_found_note(
                &group.label().to_lowercase(),
                self.file.as_deref(),
            )),
            _ => None,
        }
    }

    /// The scene of base develop `stamp`, made on its preview once for
    /// the develop whoever asks first (a Sky shape, the Landscape
    /// button or a Landscape shape), the sky model loaded for it then.
    /// The provider it ran on, the seconds loading took and the seconds
    /// the run and the labeling took, both none when it was kept.
    fn scene_of(&mut self, stamp: u64, store: &Store) -> Result<(Provider, f64, f64), String> {
        if let Some((s, _, provider)) = &self.scene
            && *s == stamp
        {
            return Ok((*provider, 0.0, 0.0));
        }
        self.mask_room(MaskModel::Sky)?;
        let providers = &self.mask_providers();
        if self.sky.is_none() {
            self.cpu_chosen.sky = self.mask_cpu;
        }
        let Ai {
            sky: loaded,
            scene,
            preview,
            ..
        } = self;
        let (_, rgb, _) = preview.as_ref().expect("a preview is made before a mask");
        let mut load = 0.0;
        if loaded.is_none() {
            let t = Instant::now();
            *loaded = Some(Sky::load(store, providers).map_err(|e| e.to_string())?);
            core_ml_loaded(SKY.id);
            load = t.elapsed().as_secs_f64();
        }
        let model = loaded.as_mut().expect("the Sky model was just loaded");
        let t = Instant::now();
        let made = model.scene(rgb).map_err(|e| e.to_string())?;
        let run = t.elapsed().as_secs_f64();
        *scene = Some((stamp, made, model.provider()));
        #[cfg(any(test, feature = "testing"))]
        {
            self.scene_runs += 1;
        }
        Ok((model.provider(), load, run))
    }

    /// What the Landscape button offers on the preview of base develop
    /// `stamp` of `image` under `edit`: the sky and the landscape's
    /// groups whose gates pass, the largest first; the provider the
    /// model ran on and the seconds the answer took. The model runs
    /// once a develop, for this and for every Sky and Landscape shape
    /// made on it.
    pub fn landscape(
        &mut self,
        stamp: u64,
        image: &WorkingImage,
        edit: &Edit,
        kind: greycard_render::finish::Source,
    ) -> Result<(Vec<Offer>, Provider, f64), String> {
        let store = self
            .store
            .clone()
            .ok_or("no cache directory for the models")?;
        if self.providers.is_empty() {
            self.providers = Provider::available();
        }
        let start = Instant::now();
        self.preview_of(stamp, image, edit, kind);
        let (provider, load, run) = self.scene_of(stamp, &store)?;
        let scene = &self.scene.as_ref().expect("the scene was just made").1;
        let offers = scene.offers();
        let name = self
            .file
            .as_deref()
            .and_then(|f| f.file_name())
            .map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let groups: Vec<String> = landscape::Group::ALL
            .into_iter()
            .filter(|&g| scene.measure(g).area > 0.0)
            .map(|g| {
                let m = scene.measure(g);
                format!(
                    "{} {:.1}% at {:.3}, core {:.2}% ({})",
                    g.name(),
                    m.area * 100.0,
                    m.mean,
                    m.core * 100.0,
                    match scene.gate(g) {
                        Ok(()) => "offered".to_string(),
                        Err(why) => why.says(g),
                    }
                )
            })
            .collect();
        tracing::info!(
            "landscape of {name}: model and labels {run:.3}s on {} (load {load:.2}s); sky {}; {}",
            provider.name(),
            match sky::gate(&scene.prior) {
                Ok(()) => "offered".to_string(),
                Err(why) => why.to_string(),
            },
            groups.join("; ")
        );
        Ok((offers, provider, start.elapsed().as_secs_f64()))
    }

    /// A Landscape shape's matte for `group` on the preview of base
    /// develop `stamp`, at `size`, or none when its gate refuses it;
    /// the provider the prior ran on, and what the status line says
    /// instead of the usual.
    pub(super) fn landscape_matte(
        &mut self,
        stamp: u64,
        image: &WorkingImage,
        group: &greycard_edit::mask::LandscapeGroup,
        size: (usize, usize),
        store: &Store,
    ) -> Result<(Option<greycard_ai::Mask>, Provider, Option<String>), String> {
        let label = group.label();
        let group = landscape::Group::of_name(group.name())
            .ok_or_else(|| format!("{label} is not a part of the landscape this build knows"))?;
        let (provider, load, run) = self.scene_of(stamp, store)?;
        // The sky a group is cut by: the Sky shape with no picks, as
        // it makes one (SAM's outline when SAM is in the store), kept
        // for the develop whichever asks first, a Sky or a Foliage.
        if group.capped_by_sky() && self.sky_cut.as_ref().is_none_or(|c| c.0 != (stamp, size)) {
            let t = Instant::now();
            let aspect = image.height as f32 / image.width.max(1) as f32;
            let (cut, _, _) = self.sky_matte(stamp, image, &[], aspect, size, store)?;
            tracing::info!(
                "the sky Foliage is cut by: {} in {:.3}s",
                if cut.is_some() { "found" } else { "none" },
                t.elapsed().as_secs_f64()
            );
        }
        let scene = &self.scene.as_ref().expect("the scene was just made").1;
        let (_, rgb, luma) = self
            .preview
            .as_ref()
            .expect("a preview is made before a mask");
        let frame = sky::Frame {
            display: rgb,
            luma,
            linear: image,
        };
        let name = self
            .file
            .as_deref()
            .and_then(|f| f.file_name())
            .map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let t = Instant::now();
        let cut = self
            .sky_cut
            .as_ref()
            .filter(|_| group.capped_by_sky())
            .and_then(|c| c.1.as_ref());
        let found = landscape::find(scene, group, &frame, size, cut);
        let edge = t.elapsed().as_secs_f64();
        Ok(match found {
            landscape::Found::Shape { matte, matted } => {
                tracing::info!(
                    "{} of {name}: prior {run:.3}s on {} (load {load:.2}s), edge {edge:.3}s ({})",
                    group.name(),
                    provider.name(),
                    if matted { "matte" } else { "feathered" }
                );
                (Some(matte), provider, None)
            }
            landscape::Found::None(why) => {
                tracing::info!("no {} found in {name}: {}", group.name(), why.says(group));
                (
                    None,
                    provider,
                    Some(none_found_note(group.name(), self.file.as_deref())),
                )
            }
        })
    }

    /// A Sky shape's matte on the preview of base develop `stamp`, at
    /// the preview's size, or none when the gate finds no sky; and the
    /// provider the prior ran on. The prior is kept for the develop,
    /// as SAM's embedding is, so a pick decodes again and no more.
    /// SAM is loaded and the preview embedded only once the gate has
    /// passed, so a frame with no sky never pays for them; with SAM
    /// not in the store the prior's own labels are the outline.
    pub(super) fn sky_matte(
        &mut self,
        stamp: u64,
        image: &WorkingImage,
        picks: &[greycard_edit::mask::Pick],
        aspect: f32,
        size: (usize, usize),
        store: &Store,
    ) -> Result<(Option<greycard_ai::Mask>, Provider, Option<String>), String> {
        let mut report = SkyReport::default();
        let any_positive = picks.iter().any(|p| p.positive);
        let (provider, load, run) = self.scene_of(stamp, store)?;
        report.prior_on = Some(provider);
        report.load = load;
        report.prior = run;
        // SAM's load or its encoder's run asks the card as the Object
        // shape's does, before the decode, and only when the gate
        // passes, so a frame with no sky never pays for it. Refused,
        // the prior's own labels are the outline, as for SAM failing.
        let cold = self.sam.is_none() || self.embedding.as_ref().is_none_or(|e| e.0 != stamp);
        let gated = self
            .scene
            .as_ref()
            .is_some_and(|(_, s, _)| sky::gate(&s.prior).is_ok());
        let refused = if cold && gated && store.have(&SAM) {
            self.mask_room(MaskModel::Sam).err()
        } else {
            None
        };
        let on = self.mask_providers();
        if self.sam.is_none() {
            self.cpu_chosen.sam = self.mask_cpu;
        }
        let Ai {
            scene,
            sam,
            embedding,
            preview,
            file,
            ..
        } = self;
        let (_, rgb, luma) = preview.as_ref().expect("a preview is made before a mask");
        let prior = &scene.as_ref().expect("the scene was just made").1.prior;
        let frame = sky::Frame {
            display: rgb,
            luma,
            linear: image,
        };
        // Picks are in the masks' units, the height in widths.
        let picks: Vec<([f32; 2], bool)> = picks
            .iter()
            .map(|p| ([p.pos[0], p.pos[1] / aspect], p.positive))
            .collect();
        let found = {
            let mut decode =
                |prompts: &[Prompt]| -> greycard_ai::runtime::Result<greycard_ai::Mask> {
                    if let Some(why) = &refused {
                        return Err(greycard_ai::runtime::Error::Short(why.clone()));
                    }
                    if sam.is_none() {
                        let t = Instant::now();
                        *sam = Some(Sam::load(store, &on)?);
                        report.sam_load = t.elapsed().as_secs_f64();
                    }
                    let s = sam.as_mut().expect("SAM was just loaded");
                    report.sam_on = Some(s.providers().0);
                    if embedding.as_ref().is_none_or(|e| e.0 != stamp) {
                        let t = Instant::now();
                        *embedding = Some((stamp, s.embed(rgb)?));
                        report.embed = t.elapsed().as_secs_f64();
                    }
                    let (_, e) = embedding.as_ref().expect("the preview was just embedded");
                    report.decodes += 1;
                    s.decode(e, prompts).map(|(m, _)| m)
                };
            let decode: Option<&mut sky::Decode> = if store.have(&SAM) {
                Some(&mut decode)
            } else {
                None
            };
            let mut times = sky::Times::default();
            let found = sky::find(prior, &frame, &picks, decode, size, &mut times);
            report.stages = times;
            found.map_err(|e| e.to_string())?
        };
        let name = file
            .as_deref()
            .and_then(|f| f.file_name())
            .map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let have_sam = store.have(&SAM);
        let (matte, note) = match found {
            sky::Found::Sky {
                matte,
                seeded,
                outline,
                sam_failed,
            } => {
                report.seeded = seeded;
                report.outline = Some(outline);
                let note = match sam_failed {
                    Some(e) => Some(format!(
                        "sky found from the model's labels alone: the outline model failed ({e})"
                    )),
                    None if any_positive && !have_sam => Some(
                        "sky found; a pick that adds sky needs the Object model, which is not \
                         downloaded"
                            .to_string(),
                    ),
                    None => None,
                };
                (Some(matte), note)
            }
            sky::Found::None(why) => {
                tracing::info!("no sky found in {name}: {why}");
                report.no_sky = Some(why);
                (None, Some(no_sky_note(file.as_deref())))
            }
        };
        let st = report.stages;
        tracing::info!(
            "sky of {name}: prior {:.3}s on {} (load {:.2}s), gate {:.3}s, seeds {:.3}s, \
             outline {:.3}s ({} decodes; SAM load {:.2}s, embed {:.3}s{}), edge {:.3}s",
            report.prior,
            provider.name(),
            report.load,
            st.gate,
            st.seeds,
            st.outline,
            report.decodes,
            report.sam_load,
            report.embed,
            report
                .sam_on
                .map_or(String::new(), |p| format!(" on {}", p.name())),
            st.edge,
        );
        self.last_sky = Some(report);
        // A sky with no picks is the one Foliage is cut by: kept for
        // the develop, so a Foliage after it, or a Sky after a Foliage,
        // costs no second sky. Only at a size Foliage asks for: a Sky's
        // wide matte is no Foliage's cut, and kept it would hold its
        // floats for nothing and put out the narrow one.
        if is_foliages_cut(!picks.is_empty(), size) {
            self.sky_cut = Some(((stamp, size), matte.clone(), note.clone()));
        }
        Ok((matte, provider, note))
    }
}

/// Whether a Sky made at `size`, `picked` or not, is the sky Foliage is
/// cut by, kept for the develop: no picks, and the width Foliage's
/// raster takes (`brush::raster_width` gives Foliage the narrow one on
/// every frame).
pub(super) fn is_foliages_cut(picked: bool, size: (usize, usize)) -> bool {
    !picked && size.0 == RASTER_WIDTH
}

/// The status line for a Sky shape on a frame with no sky.
fn no_sky_note(file: Option<&Path>) -> String {
    none_found_note("sky", file)
}

/// The status line for a shape the model finds none of on a frame:
/// "no water found in FILE".
pub fn none_found_note(what: &str, file: Option<&Path>) -> String {
    let name = file
        .and_then(|f| f.file_name())
        .map_or("this picture".to_string(), |n| {
            n.to_string_lossy().into_owned()
        });
    format!("no {what} found in {name}")
}

/// The shape an offer makes, by the name `Shape::of_kind` takes.
pub fn kind_of(offer: &greycard_ai::landscape::Offer) -> &'static str {
    match offer.kind {
        greycard_ai::landscape::Kind::Sky => "Sky",
        greycard_ai::landscape::Kind::Group(g) => {
            greycard_edit::mask::LandscapeGroup::from(g.name().to_string()).label()
        }
    }
}

/// An offer on the menu: its name and the share of the frame it is.
pub fn words_of(offer: &greycard_ai::landscape::Offer) -> String {
    let percent = (offer.area * 100.0).round().max(1.0);
    format!("{} {percent:.0}%", kind_of(offer))
}

#[cfg(test)]
mod tests;
