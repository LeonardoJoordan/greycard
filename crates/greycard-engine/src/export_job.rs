//! Persisted export jobs from the editor, executed by the optimized CLI.

use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use greycard_edit::Placement;
use greycard_render::export::{self, OnExists};
use serde::{Deserialize, Serialize};

pub use crate::exposure::Mode as ExposureMode;
use crate::headless::{self, Plan};
use crate::{export_diagnostics as diagnostics, export_name, queue, sheet::Sheet};

#[cfg(target_os = "linux")]
pub use crate::export_diagnostics::recovery::recover_interrupted;

pub const PROGRESS: &str = "progress.json";
pub const CANCEL: &str = "cancel.request";

pub const MANIFEST: &str = "job.json";
pub const RECEIPT: &str = "result.json";
pub const READY: &str = "completed.json";
pub const DIAGNOSTICS_ENV: &str = "GREYCARD_EXPORT_DIAGNOSTICS";

#[derive(Clone, Serialize, Deserialize)]
pub struct Destination {
    pub parent: PathBuf,
    pub name: String,
}

impl Destination {
    pub fn new(parent: &str, name: &str) -> Option<Self> {
        let name = name.trim();
        let mut parts = Path::new(name).components();
        (Path::new(parent).is_absolute()
            && matches!(parts.next(), Some(Component::Normal(part)) if part == name)
            && parts.next().is_none()
            && !name.contains(['/', '\\', '\0']))
        .then(|| Self {
            parent: parent.into(),
            name: name.into(),
        })
    }

    pub fn path(&self) -> PathBuf {
        self.parent.join(&self.name)
    }

    pub fn create(&self) -> Result<PathBuf> {
        ensure!(
            self.parent.is_dir(),
            "output folder is unavailable: {}",
            self.parent.display()
        );
        let path = self.path();
        create_folder(&path)?;
        Ok(path)
    }
}

/// The focus review's strictness unless asked otherwise (§775).
pub use crate::export_selection::DEFAULT_STRICTNESS as DEFAULT_FOCUS_STRICTNESS;

pub(crate) fn create_folder(path: &Path) -> Result<()> {
    match fs::create_dir(path) {
        Ok(()) => {}
        Err(e)
            if e.kind() == std::io::ErrorKind::AlreadyExists
                && fs::symlink_metadata(path).is_ok_and(|m| m.is_dir()) => {}
        Err(e) => return Err(e).with_context(|| format!("job folder {}", path.display())),
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    pub sheet: Sheet,
    pub exposure: ExposureMode,
    pub group_games: bool,
    pub prefix_capture_time: bool,
    pub review_focus: bool,
    /// How strict the focus review is, nought to a hundred (§775).
    pub focus_strictness: u8,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            sheet: Sheet {
                quality: 78.0,
                ..Sheet::default()
            },
            exposure: ExposureMode::Off,
            group_games: false,
            prefix_capture_time: false,
            review_focus: false,
            focus_strictness: crate::export_selection::DEFAULT_STRICTNESS,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct Job {
    pub frames: Vec<queue::Frame>,
    #[serde(default)]
    pub rated_sources: Vec<PathBuf>,
    /// The frames rated here at some point, at any number of stars,
    /// none included: for every other frame the camera's rating in the
    /// JPEG stands (`export_selection`). Empty in a job from before it.
    #[serde(default)]
    pub rated_here: Vec<PathBuf>,
    pub output: Destination,
    #[serde(flatten)]
    pub options: Options,
    pub resume: Option<PathBuf>,
    pub sidecars_in_folder: Option<bool>,
    #[serde(default)]
    pub workspace: Option<PathBuf>,
    pub xmp: bool,
    pub author: String,
    pub copyright: String,
}

#[derive(Serialize, Deserialize)]
pub struct Receipt {
    pub output: Destination,
    pub total: usize,
    pub exported: Option<usize>,
    pub incomplete: usize,
    #[serde(default)]
    pub failed_photos: Option<usize>,
    #[serde(default)]
    pub elapsed_ms: Option<u64>,
    #[serde(default)]
    pub exposure_review: usize,
    #[serde(default)]
    pub missing_capture_time: usize,
    #[serde(default)]
    pub highlights: usize,
    #[serde(default)]
    pub focus_review: usize,
    pub problem: Option<String>,
    #[serde(default)]
    pub canceled: bool,
}

impl Receipt {
    pub fn failed(&self) -> bool {
        (!self.canceled && self.exported != Some(self.total))
            || self.incomplete > 0
            || self.failed_photos.unwrap_or_default() > 0
            || self.problem.is_some()
    }
}

/// Publish a cooperative stop request to the worker in the same job directory.
pub fn request_cancel(dir: &Path) -> std::io::Result<()> {
    let path = dir.join(CANCEL);
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
    {
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error),
    }
}

pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    use std::io::Write;
    let partial = path.with_extension("partial");
    let mut file = std::io::BufWriter::new(fs::File::create(&partial)?);
    serde_json::to_writer(&mut file, value)?;
    file.flush()?;
    file.get_ref().sync_all()?;
    drop(file);
    fs::rename(partial, path)?;
    Ok(())
}

pub fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_reader(std::io::BufReader::new(
        fs::File::open(path)?,
    ))?)
}

/// The worker process never initializes the window or its renderer.
pub fn run(dir: &Path, lent: impl FnOnce() -> headless::Lent) -> Result<u8> {
    let diagnostics_dir = std::env::var_os(DIAGNOSTICS_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("diagnostics"));
    let _recorder = diagnostics::Recorder::start(&diagnostics_dir)
        .inspect_err(|err| tracing::warn!("export diagnostics unavailable: {err}"))
        .ok();
    let started = std::time::Instant::now();
    let job: Job = {
        let _reading = diagnostics::span("read_manifest", None);
        read_json(&dir.join(MANIFEST))
    }
    .inspect_err(|error| {
        diagnostics::event(
            "manifest_error",
            || serde_json::json!({ "error": error.to_string() }),
        )
    })?;
    diagnostics::event("job", || {
        serde_json::json!({
            "total": job.frames.len(), "output": job.output.path(),
            "format": job.options.sheet.format, "quality": job.options.sheet.quality,
            "size": job.options.sheet.size, "exposure": job.options.exposure,
            "group_games": job.options.group_games,
            "prefix_capture_time": job.options.prefix_capture_time,
            "review_focus": job.options.review_focus,
            "focus_strictness": job.options.focus_strictness,
            "rated_sources": job.rated_sources.len(),
            "rated_here": job.rated_here.len(),
        })
    });
    let mut receipt = Receipt {
        output: job.output.clone(),
        total: job.frames.len(),
        exported: None,
        incomplete: 0,
        failed_photos: Some(0),
        elapsed_ms: None,
        exposure_review: 0,
        missing_capture_time: 0,
        highlights: 0,
        focus_review: 0,
        problem: None,
        canceled: false,
    };
    let cancel = dir.join(CANCEL);
    let cancel_requested = || cancel.is_file();
    match run_job(job, dir, &cancel_requested, lent) {
        Ok((finished, exposure_review, missing_capture_time, selection)) => {
            receipt.canceled = finished.tally.canceled > 0 && cancel_requested();
            receipt.exported = Some(finished.tally.exported);
            receipt.incomplete = finished.left_out;
            receipt.failed_photos = Some(finished.tally.failed.len());
            receipt.exposure_review = exposure_review;
            receipt.missing_capture_time = missing_capture_time;
            receipt.problem = finished
                .tally
                .failed
                .first()
                .map(|(name, why)| format!("{name}: {why}"));
            if let Some(selection) = selection {
                let (highlights, focus_review, errors) = selection.summary();
                receipt.highlights = highlights;
                receipt.focus_review = focus_review;
                receipt.problem = receipt.problem.or_else(|| errors.into_iter().next());
            }
            eprintln!("{}", finished.line);
        }
        Err(e) => {
            tracing::error!("export job: {e:#}");
            receipt.exported = Some(0);
            receipt.problem = Some(format!("{e:#}"));
        }
    }
    receipt.elapsed_ms = Some(started.elapsed().as_millis() as u64);
    diagnostics::event("result", || serde_json::json!(receipt));
    write_json(&dir.join(RECEIPT), &receipt)?;
    Ok(u8::from(receipt.canceled || receipt.failed()))
}

fn run_job(
    job: Job,
    dir: &Path,
    cancel_requested: &(impl Fn() -> bool + Sync),
    lent: impl FnOnce() -> headless::Lent,
) -> Result<(
    headless::Finished,
    usize,
    usize,
    Option<Arc<crate::export_selection::Selection>>,
)> {
    let total = job.frames.len();
    let canceled = || {
        let finished = headless::Finished {
            tally: queue::Tally {
                canceled: total,
                ..Default::default()
            },
            left_out: 0,
            line: String::from("export canceled before rendering"),
        };
        diagnostics::event("cancel_accepted", || serde_json::json!({}));
        Ok((finished, 0, 0, None))
    };
    if cancel_requested() {
        return canceled();
    }
    let _workspace = job
        .workspace
        .as_deref()
        .map(greycard_edit::workspace::hold_for_export)
        .transpose()?;
    if let Some(directory) = &job.workspace {
        greycard_edit::workspace::activate(Some(directory.clone()));
    }
    let folder = {
        let _creating = diagnostics::span("open_destination", None);
        job.output.create()?
    };
    let selection = crate::export_selection::Selection::new(
        folder.clone(),
        job.rated_sources,
        job.rated_here,
        job.options.group_games,
        job.options
            .review_focus
            .then_some(job.options.focus_strictness),
    )
    .map(Arc::new);
    let mut frames = job.frames;
    let mut settings = job.options.sheet.settings();
    settings.rights = export::Rights::new(&job.author, &job.copyright);
    if let Some(mark) = &settings.watermark {
        mark.check()?;
    }
    let on_exists = OnExists::Increment;
    let naming = std::time::Instant::now();
    let naming_diagnostics = diagnostics::span("plan_output_names", None);
    let mut destinations = Vec::new();
    let mut waiting = Vec::new();
    if job.options.group_games {
        let mut groups = HashMap::new();
        frames.retain(|frame| {
            let code = game_code(&frame.source).unwrap_or_else(|| "Sem código".into());
            match groups.entry(code).or_insert_with_key(|code| {
                let path = folder.join(code);
                create_folder(&path)
                    .map(|()| path)
                    .map_err(|err| format!("{err:#}"))
            }) {
                Ok(path) => {
                    destinations.push(path.clone());
                    true
                }
                Err(why) => {
                    waiting.push((queue::label(frame), why.clone()));
                    false
                }
            }
        });
    }
    let (stems, missing_capture_time) = if job.options.prefix_capture_time {
        capture_stems(&frames, cancel_requested)
    } else {
        (Vec::new(), 0)
    };
    if cancel_requested() {
        return canceled();
    }
    let names = queue::named_in(
        &queue::sources_of(&frames),
        &stems,
        &destinations,
        Some(&folder),
        None,
        settings.format,
        on_exists,
    );
    drop(naming_diagnostics);
    tracing::debug!(
        "export job: planned {} output names in {:.3} s",
        names.len(),
        naming.elapsed().as_secs_f64()
    );
    let placement = job.sidecars_in_folder.map(|in_folder| {
        if job.workspace.is_some() {
            return Placement::Workspace;
        }
        if in_folder {
            Placement::Folder
        } else {
            Placement::Beside
        }
    });
    for (frame, (out, moved_from)) in frames.iter_mut().zip(names) {
        frame.out = out;
        frame.moved_from = moved_from;
    }
    let exposure = {
        let _prepare = diagnostics::span("prepare_auto_exposure", None);
        crate::exposure::Batch::prepare(job.options.exposure, &frames, cancel_requested)
            .map(Arc::new)
    };
    if cancel_requested() {
        return canceled();
    }
    let plan = Plan {
        frames,
        folder: Some(folder),
        settings,
        on_exists,
        preset: None,
        placement,
        xmp: job.xmp && job.workspace.is_none(),
        index: greycard_library::Library::user_path(),
        waiting,
        // The job's selection holds them already.
        rated: Vec::new(),
        rated_here: Vec::new(),
    };
    let mut last = None;
    let context = {
        let _gpu = diagnostics::span("initialize_render_device", None);
        lent()
    };
    diagnostics::event(
        "render_device",
        || serde_json::json!({ "device": headless::lent_line(&context) }),
    );
    let _batch = diagnostics::span("export_frames", None);
    let finished = headless::run_with_options(
        plan,
        context,
        exposure.clone(),
        selection.clone(),
        cancel_requested,
        |progress| {
            let now = std::time::Instant::now();
            if last.is_none_or(|at| now - at >= std::time::Duration::from_millis(250)) {
                last = Some(now);
                let tmp = dir.join("progress.partial");
                if let Ok(bytes) = serde_json::to_vec(&progress) {
                    let _ =
                        fs::write(&tmp, bytes).and_then(|()| fs::rename(&tmp, dir.join(PROGRESS)));
                }
            }
        },
    );
    Ok((
        finished,
        exposure
            .as_deref()
            .map_or(0, crate::exposure::Batch::review_count),
        missing_capture_time,
        selection,
    ))
}

pub(crate) fn game_code(path: &Path) -> Option<String> {
    let (prefix, suffix) = path.file_stem()?.to_str()?.rsplit_once('_')?;
    [suffix, prefix.split('_').next()?]
        .into_iter()
        .find(|token| {
            matches!(token.as_bytes(), [c, a, b]
            if c.is_ascii_alphabetic() && a.is_ascii_digit() && b.is_ascii_digit())
        })
        .map(str::to_ascii_uppercase)
}

fn capture_stems(
    frames: &[queue::Frame],
    cancel_requested: &(impl Fn() -> bool + Sync),
) -> (Vec<String>, usize) {
    use rayon::prelude::*;

    let names: Vec<_> = frames
        .par_iter()
        .map(|frame| {
            if cancel_requested() {
                return (String::new(), false);
            }
            let name = frame
                .source
                .file_stem()
                .map_or_else(|| "export".into(), |s| s.to_string_lossy());
            let stamp = export_name::capture_stamp(
                &export_name::read_shot(&frame.source),
                frame.time_shift,
            );
            match stamp {
                Some(stamp) => (format!("{stamp}_{name}"), false),
                None => (name.into_owned(), true),
            }
        })
        .collect();
    let missing = names.iter().filter(|(_, missing)| *missing).count();
    (names.into_iter().map(|(name, _)| name).collect(), missing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_codes_accept_a_suffix_first_and_the_camera_prefix_second() {
        for (name, code) in [
            ("0421_a03.JPG", Some("A03")),
            ("B02_0421.JPG", Some("B02")),
            ("A01_0421_b02.JPG", Some("B02")),
            ("IMG_0421.JPG", None),
            ("0421_AB02.JPG", None),
            ("0421_A002.JPG", None),
            ("A02.JPG", None),
        ] {
            assert_eq!(game_code(Path::new(name)).as_deref(), code);
        }
    }

    #[test]
    fn a_confirmed_request_before_render_writes_a_canceled_receipt() {
        let dir = crate::testing::scratch_dir("cancel-export");
        let job = serde_json::json!({
            "frames": [{
                "source": dir.join("unused.jpg"),
                "edit": greycard_edit::Edit::default(),
                "turn": 0, "time_shift": 0, "seed_blend": false, "out": ""
            }],
            "output": { "parent": dir, "name": "delivery" },
            "xmp": false, "author": "", "copyright": ""
        });
        write_json(&dir.join(MANIFEST), &job).unwrap();
        request_cancel(&dir).unwrap();
        request_cancel(&dir).unwrap();
        assert_eq!(
            run(&dir, || panic!(
                "a canceled job should not initialize the renderer"
            ))
            .unwrap(),
            1
        );

        let receipt: Receipt = read_json(&dir.join(RECEIPT)).unwrap();
        assert!(receipt.canceled);
        assert!(!receipt.failed());
        assert_eq!(receipt.exported, Some(0));
        assert!(!dir.join("delivery").exists());
        crate::testing::remove_dir_retry(&dir);
    }

    #[test]
    fn existing_jobs_keep_jpeg_78_and_their_exposure_mode() {
        let job: Job = serde_json::from_value(serde_json::json!({
            "frames": [],
            "output": { "parent": "/tmp", "name": "delivery" },
            "exposure": "bright_subject",
            "xmp": false,
            "author": "",
            "copyright": ""
        }))
        .unwrap();
        let options = job.options;
        assert_eq!(options.exposure, ExposureMode::BrightSubject);
        assert_eq!(options.sheet.settings().format, export::Format::Jpeg);
        assert_eq!(options.sheet.settings().quality, 78);
        assert!(!options.group_games && !options.prefix_capture_time);
    }
}
