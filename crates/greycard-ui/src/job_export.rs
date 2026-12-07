//! A delivery handed off by the editor to the headless export worker.

use std::cell::{Cell, RefCell};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, ExitStatus, Stdio};
use std::rc::Rc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use greycard_edit::Placement;
use greycard_engine::export_job::{
    CANCEL, DIAGNOSTICS_ENV, Destination, ExposureMode, Job, MANIFEST, Options, PROGRESS, READY,
    RECEIPT, Receipt, read_json, request_cancel, write_json,
};
use greycard_engine::headless::Progress;
use greycard_engine::sheet::Sheet;
use greycard_render::export::Format;
use serde::{Deserialize, Serialize};
use slint::ComponentHandle;

use crate::panel::{browser, deliver};
use crate::{App, Shared, Worker, queue, tr};

const BROWSER: &str = "browser.json";

#[derive(Serialize, Deserialize)]
pub(crate) struct BrowserResume {
    pub(crate) files: Vec<PathBuf>,
    pub(crate) view: crate::sort::View,
    pub(crate) grid: bool,
    active: Option<(PathBuf, Option<String>)>,
    selection: Vec<(PathBuf, Option<String>)>,
}

impl BrowserResume {
    fn capture(st: &crate::State, app: &App, frames: &[queue::Frame]) -> std::io::Result<Self> {
        let active = st
            .current
            .and_then(|c| st.key_of(c))
            .map(|key| {
                Ok::<_, std::io::Error>((
                    std::path::absolute(&key.path)?,
                    key.version().map(str::to_owned),
                ))
            })
            .transpose()?;
        Ok(Self {
            files: st
                .files
                .iter()
                .map(std::path::absolute)
                .collect::<Result<_, _>>()?,
            view: st.views.view.clone(),
            grid: app.get_grid_open(),
            active,
            selection: frames
                .iter()
                .map(|f| (f.source.clone(), f.version.as_ref().map(|v| v.id.clone())))
                .collect(),
        })
    }

    pub(crate) fn load(dir: &Path) -> Option<Self> {
        read_json(&dir.join(BROWSER))
            .map_err(|err| {
                tracing::warn!("could not restore the export browser: {err:#}");
            })
            .ok()
    }

    pub(crate) fn active_file(&self) -> Option<PathBuf> {
        self.active.as_ref().map(|(file, _)| file.clone())
    }

    pub(crate) fn active_row(&self, st: &crate::State) -> Option<usize> {
        let (path, version) = self.active.as_ref()?;
        let key = crate::versions::Key::of(path, version.as_deref());
        let cell = st.find_cell(&key)?;
        browser::row_of(st, cell)
    }

    pub(crate) fn restore_selection(self, st: &mut crate::State, app: &App) {
        let keys: Vec<_> = self
            .selection
            .into_iter()
            .map(|(path, version)| crate::versions::Key::of(path, version.as_deref()))
            .collect();
        let mut picked: Vec<_> = crate::rows::resolve(st, &keys, crate::rows::Scope::Line)
            .into_iter()
            .flatten()
            .filter(|&c| browser::row_of(st, c).is_some())
            .chain(st.current)
            .collect();
        picked.sort_unstable();
        picked.dedup();
        st.views.picked = picked;
        browser::show_set(st, app);
    }
}

fn jobs_path() -> Option<PathBuf> {
    Some(crate::settings::path()?.parent()?.join("export-jobs"))
}

fn diagnostics_root() -> Option<PathBuf> {
    Some(jobs_path()?.parent()?.join("export-diagnostics"))
}

pub(crate) fn install(app: &App, state: &Rc<Shared>, worker: &Rc<Worker>) {
    app.on_job_destination(|parent, name| {
        Destination::new(parent.as_str(), name.as_str()).map_or_else(Default::default, |d| {
            d.path().to_string_lossy().as_ref().into()
        })
    });
    // Scripted captures keep their ordinary preview behavior.
    if state.borrow().window.batch || cfg!(test) {
        app.set_job_defer_previews(false);
    }
    worker.defer_background_develops(app.get_job_defer_previews());
    let preview_worker = worker.clone();
    let preview_state = state.clone();
    app.on_job_preview_mode(move |on| {
        preview_worker.defer_background_develops(on);
        if !on {
            // Reoffer the rows whose thumbnails were found while deferred.
            let st = preview_state.borrow();
            for cell in browser::near_cells(&st).into_iter().flatten() {
                preview_worker.send(crate::rows::thumb_job(&st, cell));
            }
        }
    });

    let weak = app.as_weak();
    let state_for_chooser = state.clone();
    app.on_job_choose_folder(move || {
        let Some(app) = weak.upgrade() else { return };
        let (start, settings_file) = {
            let st = state_for_chooser.borrow();
            let typed = app.get_job_output_folder();
            let start = if typed.is_empty() {
                st.work
                    .export_last_folder
                    .clone()
                    .or_else(dirs::download_dir)
                    .unwrap_or_default()
            } else {
                PathBuf::from(typed.as_str())
            };
            (start, st.window.settings_file.clone())
        };
        let weak = app.as_weak();
        crate::chooser::choose_folder(tr!("Choose output folder"), start, move |answer| {
            let _ = weak.upgrade_in_event_loop(move |app| match answer {
                Ok(Some(folder)) => remember_output_folder(&app, settings_file.as_deref(), &folder),
                Ok(None) => {}
                Err(err) => say_error(&app, &err),
            });
        });
    });
    let options = install_settings(app, state.borrow().window.settings_file.clone());
    let weak = app.as_weak();
    let state = state.clone();
    let worker = worker.clone();
    app.on_job_start(move || {
        let Some(app) = weak.upgrade() else { return };
        request_export(&app, &state, &worker, options.borrow().clone());
    });
    let weak = app.as_weak();
    app.on_job_dismiss_result(move || {
        if let Some(app) = weak.upgrade() {
            app.set_job_result("".into());
        }
    });
    let weak = app.as_weak();
    app.on_job_show_output(move || {
        if let Some(app) = weak.upgrade()
            && let Err(err) =
                crate::panel::menu::open_folder(Path::new(app.get_job_result_path().as_str()))
        {
            say_error(&app, &err.into());
        }
    });
    if let Some(path) = diagnostics_root() {
        #[cfg(target_os = "linux")]
        if let Some(jobs) = jobs_path().filter(|jobs| jobs.is_dir()) {
            let diagnostics = path.clone();
            if let Err(err) = std::thread::Builder::new()
                .name("export recovery".into())
                .spawn(move || {
                    if let Err(err) =
                        greycard_engine::export_job::recover_interrupted(&jobs, &diagnostics)
                    {
                        tracing::warn!("export diagnostics recovery unavailable: {err}");
                    }
                })
            {
                tracing::warn!("could not start export diagnostics recovery: {err}");
            }
        }
        app.set_job_has_diagnostics(path.is_dir());
        app.on_job_show_diagnostics(move || open_diagnostics(&path));
    }
}

fn open_diagnostics(path: &Path) {
    if let Err(err) = crate::panel::menu::open_folder(path) {
        tracing::warn!("could not open export diagnostics: {err}");
    }
}

fn worker_console(path: &Path) -> std::io::Result<(fs::File, fs::File)> {
    fs::create_dir_all(path)?;
    let stdout = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path.join("worker.log"))?;
    let stderr = stdout.try_clone()?;
    Ok((stdout, stderr))
}

fn supervisor_note(path: &Path, message: &str) {
    use std::io::Write;

    let result = (|| -> std::io::Result<()> {
        let mut log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path.join("supervisor.log"))?;
        writeln!(log, "{} {message}", chrono::Utc::now().to_rfc3339())?;
        log.sync_data()
    })();
    if let Err(err) = result {
        tracing::warn!("export supervisor log: {err}");
    }
}

fn install_settings(app: &App, settings_file: Option<PathBuf>) -> Rc<RefCell<Options>> {
    let options = settings_file
        .as_deref()
        .map_or_else(Options::default, |path| {
            crate::settings::Settings::load_from(path).job_export
        });
    show_format_summary(app, &options);
    let saved = Rc::new(RefCell::new(options));
    let current = saved.clone();
    let weak = app.as_weak();
    app.on_job_settings(move || {
        let Some(app) = weak.upgrade() else { return };
        show_settings(&app, &current.borrow());
        app.set_job_settings_error("".into());
        app.set_job_settings_open(true);
    });

    let current = saved.clone();
    let weak = app.as_weak();
    app.on_job_settings_save(move || {
        let Some(app) = weak.upgrade() else { return };
        let options = read_settings(&app);
        if let Some(mark) = &options.sheet.settings().watermark
            && let Err(err) = mark.check()
        {
            app.set_job_settings_error(
                tr!("Could not use the watermark. {error}", error = err).into(),
            );
            return;
        }
        if let Some(path) = &settings_file {
            crate::settings::Settings::change_at(path, |s| s.job_export = options.clone());
        }
        show_format_summary(&app, &options);
        *current.borrow_mut() = options;
        app.set_job_settings_open(false);
    });

    let weak = app.as_weak();
    app.on_job_export_mark_choose(move || {
        let Some(app) = weak.upgrade() else { return };
        let current = app.get_job_export_mark_image();
        deliver::choose_watermark(&app, current.as_str(), |app, path| {
            if app.get_job_settings_open() {
                app.set_job_export_mark_image(path.to_string_lossy().as_ref().into());
                app.set_job_export_mark_image_name(browser::file_name(&path).into());
            }
        });
    });
    saved
}

fn read_settings(app: &App) -> Options {
    Options {
        sheet: Sheet {
            format: app.get_job_export_format().into(),
            quality: app.get_job_export_quality(),
            size: app.get_job_export_size().into(),
            custom: app.get_job_export_custom().into(),
            space: app.get_job_export_space().into(),
            embed: app.get_job_export_embed(),
            sharpen: app.get_job_export_sharpen().into(),
            metadata: app.get_job_export_metadata().into(),
            mark: app.get_job_export_mark().into(),
            mark_text: app.get_job_export_mark_text().into(),
            mark_image: app.get_job_export_mark_image().into(),
            mark_color: app.get_job_export_mark_color().into(),
            mark_position: app.get_job_export_mark_position().into(),
            mark_size: app.get_job_export_mark_size(),
            mark_margin: app.get_job_export_mark_margin(),
            mark_opacity: app.get_job_export_mark_opacity(),
            border: app.get_job_export_border(),
            border_width: app.get_job_export_border_width(),
            border_color: app.get_job_export_border_color().into(),
            ..Sheet::default()
        },
        exposure: match app.get_job_exposure_mode() {
            1 => ExposureMode::BrightSubject,
            2 => ExposureMode::Uniforms,
            _ => ExposureMode::Off,
        },
        group_games: app.get_job_group_games(),
        prefix_capture_time: app.get_job_prefix_capture_time(),
        review_focus: app.get_job_review_focus(),
        focus_strictness: app.get_job_focus_strictness().round().clamp(0.0, 100.0) as u8,
    }
}

fn show_settings(app: &App, options: &Options) {
    let sheet = &options.sheet;
    app.set_job_export_format(sheet.format.as_str().into());
    app.set_job_export_quality(sheet.quality);
    app.set_job_export_size(sheet.size.as_str().into());
    app.set_job_export_custom(sheet.custom.as_str().into());
    app.set_job_export_space(sheet.space.as_str().into());
    app.set_job_export_embed(sheet.embed);
    app.set_job_export_sharpen(sheet.sharpen.as_str().into());
    app.set_job_export_metadata(sheet.metadata.as_str().into());
    app.set_job_export_mark(sheet.mark.as_str().into());
    app.set_job_export_mark_text(sheet.mark_text.as_str().into());
    app.set_job_export_mark_image(sheet.mark_image.as_str().into());
    app.set_job_export_mark_color(sheet.mark_color.as_str().into());
    app.set_job_export_mark_position(sheet.mark_position.as_str().into());
    app.set_job_export_mark_size(sheet.mark_size);
    app.set_job_export_mark_margin(sheet.mark_margin);
    app.set_job_export_mark_opacity(sheet.mark_opacity);
    app.set_job_export_border(sheet.border);
    app.set_job_export_border_width(sheet.border_width);
    app.set_job_export_border_color(sheet.border_color.as_str().into());
    app.set_job_export_mark_image_name(browser::file_name(Path::new(&sheet.mark_image)).into());
    app.set_job_exposure_mode(match options.exposure {
        ExposureMode::Off => 0,
        ExposureMode::BrightSubject => 1,
        ExposureMode::Uniforms => 2,
    });
    app.set_job_group_games(options.group_games);
    app.set_job_prefix_capture_time(options.prefix_capture_time);
    app.set_job_review_focus(options.review_focus);
    app.set_job_focus_strictness(f32::from(options.focus_strictness));
}

fn show_format_summary(app: &App, options: &Options) {
    let settings = options.sheet.settings();
    let format = match settings.format {
        Format::Jpeg => format!("JPEG {}", settings.quality),
        Format::Tiff => tr!("TIFF 16-bit"),
        other => other.name().to_owned(),
    };
    let size = settings
        .long_edge
        .map_or_else(|| tr!("Full"), |edge| format!("{edge} px"));
    app.set_job_format_summary(format!("{format} · {size}").into());
}

fn remember_output_folder(app: &App, settings_file: Option<&Path>, folder: &Path) {
    let folder = folder.to_string_lossy();
    app.set_job_output_folder(folder.as_ref().into());
    if let Some(path) = settings_file {
        crate::settings::Settings::change_at(path, |s| s.job_output_folder = folder.into_owned());
    }
}

fn say_error(app: &App, err: &anyhow::Error) {
    tracing::warn!("export job: {err:#}");
    app.set_job_result_failed(true);
    app.set_job_result_folder(false);
    app.set_job_result(
        tr!(
            "Could not start or open the export job. {error}",
            error = err
        )
        .into(),
    );
}

fn request_export(app: &App, state: &Rc<Shared>, worker: &Rc<Worker>, options: Options) {
    if app.get_job_running() {
        return;
    }
    crate::panel::batch_edit::flush(&mut state.borrow_mut(), app);
    let frames: Vec<_> = {
        let st = state.borrow();
        browser::chosen_frames(&st)
            .into_iter()
            .filter_map(|c| st.key_of(c))
            .collect()
    };
    let Some(output) = Destination::new(
        app.get_job_output_folder().as_str(),
        app.get_job_folder_name().as_str(),
    ) else {
        return;
    };
    let total = frames.len();
    if total == 0 {
        return;
    }
    // Go through the same queue as preset and sync requests so the
    // snapshot includes any of those actions still waiting on sidecars.
    crate::rows::request(
        state,
        app,
        worker,
        frames,
        crate::rows::Scope::Line,
        crate::rows::Request::Export,
        Box::new(move |state, app, _, at| {
            if app.get_job_running() {
                return;
            }
            let frames: Vec<_> = at.into_iter().flatten().collect();
            let result = if frames.len() == total {
                start(app, state, &frames, output, options)
            } else {
                Err(anyhow::anyhow!("some selected photos are unavailable"))
            };
            if let Err(err) = result {
                say_error(app, &err);
            }
        }),
    );
}

fn start(
    app: &App,
    state: &Rc<Shared>,
    chosen: &[usize],
    output: Destination,
    options: Options,
) -> Result<()> {
    let program = crate::gpu_lost::program().context("could not find the editor executable")?;
    export_worker(&program, Path::new(""), false)?;
    let mut st = state.borrow_mut();
    ensure!(
        st.work.exporting.is_none() && !st.work.export_choosing,
        "another export is running"
    );
    ensure!(
        output.parent.is_dir(),
        "output folder is unavailable: {}",
        output.parent.display()
    );
    let frames = deliver::set_frames_of(&mut st, app, chosen);
    ensure!(!frames.is_empty(), "there are no photos to export");
    ensure!(
        frames.len() == chosen.len(),
        "some selected photos are unavailable"
    );
    let metadata: std::collections::HashMap<_, _> = st
        .files_of(chosen)
        .into_iter()
        .map(|file| (&st.files[file], &st.sidecars[file]))
        .collect();
    let mut rated_sources = Vec::new();
    // Rated here at any time, at no stars too: the camera's stars in
    // the JPEG speak only for the others (the engine reads them).
    let mut rated_here = Vec::new();
    let frames: Vec<_> = frames
        .into_iter()
        .map(|(source, edit, turn, seed_blend, version)| {
            let sidecar = metadata.get(&source);
            let time_shift = sidecar.map_or(0, |s| s.meta.time_shift);
            let source = std::path::absolute(source)?;
            if sidecar.is_some_and(|s| s.meta.rating >= 1) {
                rated_sources.push(source.clone());
            }
            if sidecar.is_some_and(|s| s.meta.rating >= 1 || !s.meta_at.rating.is_unset()) {
                rated_here.push(source.clone());
            }
            Ok(queue::Frame {
                time_shift,
                source,
                edit,
                turn,
                seed_blend,
                version,
                out: PathBuf::new(),
                moved_from: None,
            })
        })
        .collect::<std::io::Result<_>>()?;
    let browser = BrowserResume::capture(&st, app, &frames)?;
    let job = Job {
        frames,
        rated_sources,
        rated_here,
        output,
        options,
        resume: browser.active_file(),
        sidecars_in_folder: st.window.sidecars().map(|p| p == Placement::Folder),
        workspace: greycard_edit::workspace::directory(),
        xmp: st.window.xmp_sidecars,
        author: st.window.author.clone(),
        copyright: st.window.copyright.clone(),
    };
    drop(st);
    let root = jobs_path().context("no configuration directory")?;
    fs::create_dir_all(&root)?;
    let dir = root.join(greycard_edit::sync::new_install_id());
    fs::create_dir(&dir)?;
    let launch = (|| -> Result<_> {
        write_json(&dir.join(MANIFEST), &job)?;
        write_json(&dir.join(BROWSER), &browser)?;
        let mut command = Command::new(program);
        command
            .arg("--supervise-export-job")
            .arg(&dir)
            .stdin(Stdio::piped());
        if std::env::args_os().any(|a| a == "--cpu-ops") {
            command.arg("--cpu-ops");
        }
        Ok(crate::adapter::scrub(&mut command).spawn()?)
    })();
    match launch {
        Ok(mut child) => {
            app.set_job_running(true);
            // Keep our end of the pipe until the editor exits, including its save-at-quit.
            std::mem::forget(child.stdin.take());
            if let Err(e) = slint::quit_event_loop() {
                tracing::warn!("export job waiting for the editor to close: {e}");
            }
            Ok(())
        }
        Err(e) => {
            let _ = fs::remove_file(dir.join(MANIFEST));
            let _ = fs::remove_file(dir.join(MANIFEST).with_extension("partial"));
            let _ = fs::remove_file(dir.join(BROWSER));
            let _ = fs::remove_file(dir.join(BROWSER).with_extension("partial"));
            let _ = fs::remove_dir(dir);
            Err(e)
        }
    }
}

/// Wait for the editor to release its saves and GPU, then run the batch
/// in a child so even a failed worker can report and reopen the editor.
pub(crate) fn supervise(dir: &Path, cpu_ops: bool) -> Result<ExitCode> {
    std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink())?;
    let program = crate::gpu_lost::program().context("could not find the editor executable")?;
    let manifest = dir.join(MANIFEST);
    let Job {
        resume,
        frames,
        output,
        ..
    } = read_json(&manifest)?;
    let total = frames.len();
    drop(frames);
    let started = Instant::now();
    let diagnostics = diagnostics_root()
        .zip(dir.file_name())
        .map_or_else(|| dir.join("diagnostics"), |(root, name)| root.join(name));
    let worker = export_worker(&program, dir, cpu_ops).and_then(|mut command| {
        command.env(DIAGNOSTICS_ENV, &diagnostics);
        match worker_console(&diagnostics) {
            Ok((stdout, stderr)) => {
                command.stdout(stdout).stderr(stderr);
                supervisor_note(
                    &diagnostics,
                    &format!("launch requested, {total} photos, cpu_ops={cpu_ops}"),
                );
            }
            Err(err) => tracing::warn!("export worker console unavailable: {err}"),
        }
        crate::adapter::scrub(&mut command).spawn()
    });
    let (status, elapsed) = match worker {
        Ok(child) => {
            if diagnostics.is_dir() {
                supervisor_note(&diagnostics, &format!("worker pid={}", child.id()));
            }
            show_progress(dir, &diagnostics, &output, total, started, child)
        }
        Err(err) => (Err(err), started.elapsed()),
    };
    if diagnostics.is_dir() {
        supervisor_note(
            &diagnostics,
            &format!(
                "worker returned after {} ms: {status:?}",
                elapsed.as_millis()
            ),
        );
    }
    if read_json::<Receipt>(&dir.join(RECEIPT)).is_err() {
        let problem = match status {
            Ok(status) => format!("export worker ended without a result ({status})"),
            Err(e) => format!("could not start the export worker: {e}"),
        };
        let progress: Progress = read_json(&dir.join(PROGRESS)).unwrap_or_default();
        let receipt = Receipt {
            output,
            total,
            exported: Some(progress.exported),
            incomplete: progress.incomplete,
            failed_photos: Some(progress.failed),
            elapsed_ms: Some(elapsed.as_millis() as u64),
            exposure_review: 0,
            missing_capture_time: 0,
            highlights: 0,
            focus_review: 0,
            problem: Some(problem),
            canceled: false,
        };
        write_json(&dir.join(RECEIPT), &receipt)?;
    }
    let mut reopen = Command::new(program);
    reopen.stdin(Stdio::null());
    if cpu_ops {
        reopen.arg("--cpu-ops");
    }
    if dir.join(BROWSER).is_file() {
        reopen.arg("--resume-export-job").arg(dir);
    } else if let Some(folder) = resume
        .as_deref()
        .and_then(Path::parent)
        .filter(|p| p.is_dir())
    {
        reopen.arg("--").arg(folder);
    }
    fs::rename(dir.join(RECEIPT), dir.join(READY))?;
    crate::adapter::scrub(&mut reopen).spawn()?;
    Ok(ExitCode::SUCCESS)
}

/// A development editor dispatches to target/release. Packaged builds
/// ship the optimized CLI beside the editor.
fn export_worker(program: &Path, dir: &Path, cpu_ops: bool) -> std::io::Result<Command> {
    let cli_name = format!("greycard{}", std::env::consts::EXE_SUFFIX);
    let exe = std::env::current_exe()?;
    let cli = if cfg!(debug_assertions) {
        exe.parent()
            .and_then(Path::parent)
            .map(|target| target.join("release").join(&cli_name))
    } else {
        Some(exe.with_file_name(cli_name))
    };
    let mut command = if let Some(cli) = cli.filter(|p| p.is_file()) {
        let mut child = Command::new(cli);
        child.args(["-v", "run-export-job"]).arg(dir);
        if cpu_ops {
            child.arg("--cpu");
        }
        child
    } else if !cfg!(debug_assertions) {
        let mut child = Command::new(program);
        child.arg("--run-export-job").arg(dir);
        if cpu_ops {
            child.arg("--cpu-ops");
        }
        child
    } else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            tr!("Optimized export worker missing. Build greycard-cli in release mode."),
        ));
    };
    #[cfg(target_os = "linux")]
    if std::env::var_os("GREYCARD_ORT_DYLIB").is_none()
        && let Some(dir) = nvidia_runtime()
    {
        let mut path = std::ffi::OsString::from(&dir);
        if let Some(old) = std::env::var_os("LD_LIBRARY_PATH").filter(|p| !p.is_empty()) {
            path.push(":");
            path.push(old);
        }
        command
            .env("GREYCARD_ORT_DYLIB", dir.join("libonnxruntime.so"))
            .env("LD_LIBRARY_PATH", path);
    }
    command.stdin(Stdio::null());
    Ok(command)
}

/// ONNX Runtime's NVIDIA build, when it is on this machine: the folder
/// `GREYCARD_NVIDIA_RUNTIME` names, else `nvidia` in greycard's data
/// folder (`~/.local/share/greycard/nvidia`), holding Microsoft's
/// library as `libonnxruntime.so`, its CUDA and TensorRT providers,
/// and the CUDA, cuDNN and TensorRT libraries they load (§771). The
/// export worker alone is pointed at it, on the loader's path, and its
/// Subject runs on TensorRT; the window keeps greycard's own library
/// and WebGPU. The folder moved away is the way back.
#[cfg(target_os = "linux")]
fn nvidia_runtime() -> Option<PathBuf> {
    let dir = std::env::var_os("GREYCARD_NVIDIA_RUNTIME")
        .map(PathBuf::from)
        .or_else(|| dirs::data_dir().map(|d| d.join("greycard").join("nvidia")))?;
    dir.join("libonnxruntime.so").is_file().then_some(dir)
}

slint::slint! {
    #[edition = "1.19"]
    import { Button } from "std-widgets.slint";

    export component ExportProgressWindow inherits Window {
        in property <string> heading;
        in property <string> count;
        in property <string> succeeded;
        in property <string> failures;
        in property <string> speed;
        in property <string> elapsed;
        in property <string> remaining;
        in property <string> issues;
        in property <float> fraction;
        in property <bool> finished;
        in property <bool> can-open-output;
        in property <string> open-output-label;
        in property <string> return-label;
        in property <string> diagnostics-label;
        in property <bool> has-diagnostics;
        in-out property <bool> confirm-cancel;
        in property <bool> canceling;
        in property <string> cancel-label;
        in property <string> confirm-label;
        in property <string> continue-label;
        in property <string> confirmation-text;
        in property <string> canceling-text;
        in property <string> cancel-error;
        callback cancel-export();
        callback open-output();
        callback return-to-editor();
        callback open-diagnostics();

        title: heading;
        preferred-width: 340px;
        background: #202226;
        default-font-size: 14px;
        VerticalLayout {
            padding: 20px;
            spacing: 9px;
            Text { text: root.heading; font-weight: 600; color: #f1f1f3; }
            Text { text: root.count; color: #f1f1f3; }
            Rectangle {
                height: 5px;
                background: #3d4148;
                border-radius: 2px;
                Rectangle {
                    x: 0px;
                    width: parent.width * root.fraction;
                    background: #83b3f7;
                    border-radius: 2px;
                }
            }
            Text { text: root.succeeded; color: #f1f1f3; }
            Text { text: root.failures; color: #f1f1f3; }
            Text { text: root.speed; color: #ccd0d7; }
            Text { text: root.elapsed; color: #ccd0d7; }
            if !root.finished: Text {
                text: root.canceling ? root.canceling-text : root.remaining;
                color: #ccd0d7;
                wrap: word-wrap;
            }
            if root.issues != "": Text { text: root.issues; color: #ffce87; wrap: word-wrap; }
            if root.finished: HorizontalLayout {
                spacing: 8px;
                if root.can-open-output: Button {
                    text: root.open-output-label;
                    clicked => { root.open-output(); }
                }
                Button {
                    text: root.return-label;
                    clicked => { root.return-to-editor(); }
                }
            }
            if !root.finished && root.confirm-cancel: Text {
                text: root.confirmation-text;
                color: #f1f1f3;
                wrap: word-wrap;
            }
            if !root.finished && root.cancel-error != "": Text {
                text: root.cancel-error;
                color: #ffce87;
                wrap: word-wrap;
            }
            if !root.finished && root.confirm-cancel: HorizontalLayout {
                spacing: 8px;
                Button {
                    text: root.continue-label;
                    clicked => { root.confirm-cancel = false; }
                }
                Button {
                    text: root.confirm-label;
                    clicked => { root.cancel-export(); }
                }
            }
            if root.has-diagnostics || (!root.finished && !root.confirm-cancel && !root.canceling): HorizontalLayout {
                spacing: 8px;
                if !root.finished && !root.confirm-cancel && !root.canceling: Button {
                    text: root.cancel-label;
                    clicked => { root.confirm-cancel = true; }
                }
                Rectangle { horizontal-stretch: 1; }
                if root.has-diagnostics: Button {
                    text: root.diagnostics-label;
                    clicked => { root.open-diagnostics(); }
                }
            }
        }
    }
}

fn show_progress(
    dir: &Path,
    diagnostics: &Path,
    output: &Destination,
    total: usize,
    started: Instant,
    mut child: Child,
) -> (std::io::Result<ExitStatus>, Duration) {
    if slint::BackendSelector::new()
        .renderer_name("software".into())
        .select()
        .is_err()
    {
        return (child.wait(), started.elapsed());
    }
    let Ok(window) = ExportProgressWindow::new() else {
        return (child.wait(), started.elapsed());
    };
    let language = crate::settings::Settings::load_untouched().language;
    crate::i18n::select(if language == "en" {
        ""
    } else if language.is_empty() || language == "System" {
        crate::i18n::system()
    } else {
        crate::i18n::pick(&language)
    });
    window.set_heading(tr!("Applying edits and exporting").into());
    window.set_return_label(tr!("Return to editor").into());
    window.set_open_output_label(tr!("Open output folder").into());
    window.set_diagnostics_label(tr!("Export diagnostics").into());
    window.set_has_diagnostics(diagnostics.is_dir());
    window.set_cancel_label(tr!("Cancel export").into());
    window.set_confirm_label(tr!("Confirm cancellation").into());
    window.set_continue_label(tr!("Keep exporting").into());
    window.set_confirmation_text(
        tr!("Cancel this export? Photos already exported will be kept.").into(),
    );
    window.set_canceling_text(tr!("Waiting for the current work to finish…").into());
    let diagnostics = diagnostics.to_path_buf();
    let open_logs = diagnostics.clone();
    window.on_open_diagnostics(move || open_diagnostics(&open_logs));
    let output = output.path();
    let open = output.clone();
    window.on_open_output(move || {
        if let Err(err) = crate::panel::menu::open_folder(&open) {
            tracing::warn!("could not open the export folder: {err}");
        }
    });
    window.on_return_to_editor(|| {
        let _ = slint::quit_event_loop();
    });
    update_progress(
        &window,
        total,
        Progress::default(),
        Duration::ZERO,
        false,
        0,
    );

    let child = Rc::new(RefCell::new(child));
    let cancel_child = child.clone();
    let cancel_dir = dir.to_path_buf();
    let weak = window.as_weak();
    window.on_cancel_export(move || {
        let Some(window) = weak.upgrade() else {
            return;
        };
        if !matches!(cancel_child.borrow_mut().try_wait(), Ok(None)) {
            window.set_confirm_cancel(false);
            return;
        }
        match request_cancel(&cancel_dir) {
            Ok(()) => {
                window.set_canceling(true);
                window.set_confirm_cancel(false);
                window.set_cancel_error("".into());
                window.set_heading(tr!("Canceling export…").into());
                supervisor_note(&diagnostics, "cancellation requested");
            }
            Err(error) => window.set_cancel_error(
                tr!("Could not cancel the export: {error}", error = error).into(),
            ),
        }
    });
    let timer = Rc::new(slint::Timer::default());
    let stop_timer = Rc::downgrade(&timer);
    let stopped = Rc::new(Cell::new(None));
    let finish_time = stopped.clone();
    let file = dir.join(PROGRESS);
    let receipt = dir.join(RECEIPT);
    let weak = window.as_weak();
    let polling = child.clone();
    timer.start(
        slint::TimerMode::Repeated,
        Duration::from_secs(1),
        move || {
            let Some(window) = weak.upgrade() else { return };
            let status = polling.borrow_mut().try_wait();
            let elapsed = started.elapsed();
            let live = read_json(&file).unwrap_or_default();
            if matches!(status, Ok(None)) {
                update_progress(&window, total, live, elapsed, false, 0);
            } else {
                let receipt = read_json::<Receipt>(&receipt).ok();
                show_summary(&window, total, live, receipt.as_ref(), elapsed);
                window.set_can_open_output(output.is_dir());
                finish_time.set(Some(elapsed));
                if let Some(timer) = stop_timer.upgrade() {
                    timer.stop();
                }
            }
        },
    );
    // Closing the progress window leaves the child running. The
    // supervisor still waits for it and opens the editor afterward.
    let _ = window.run();
    timer.stop();
    let status = child.borrow_mut().wait();
    (status, stopped.get().unwrap_or_else(|| started.elapsed()))
}

fn show_summary(
    window: &ExportProgressWindow,
    total: usize,
    live: Progress,
    receipt: Option<&Receipt>,
    elapsed: Duration,
) {
    let progress = receipt.map_or(live, |r| Progress {
        exported: r.exported.unwrap_or(live.exported),
        failed: r.failed_photos.unwrap_or(live.failed),
        incomplete: r.incomplete,
    });
    let elapsed = receipt
        .and_then(|r| r.elapsed_ms)
        .map_or(elapsed, Duration::from_millis);
    let review = receipt.map_or(0, |r| r.exposure_review);
    window.set_heading(receipt_heading(receipt).into());
    window.set_confirm_cancel(false);
    window.set_canceling(false);
    window.set_finished(true);
    update_progress(window, total, progress, elapsed, true, review);
    if let Some(r) = receipt {
        let mut issues = vec![window.get_issues().to_string()];
        if r.missing_capture_time > 0 {
            issues.push(tr!(
                "Photos without capture date and time · {count}",
                count = r.missing_capture_time
            ));
        }
        if r.highlights > 0 {
            issues.push(tr!("Highlight copies · {count}", count = r.highlights));
        }
        if r.focus_review > 0 {
            issues.push(tr!(
                "Photos to check for focus · {count}",
                count = r.focus_review
            ));
        }
        issues.retain(|line| !line.is_empty());
        window.set_issues(issues.join("\n").into());
    }
}

fn receipt_heading(receipt: Option<&Receipt>) -> String {
    match receipt {
        Some(receipt) if receipt.canceled => tr!("Export canceled"),
        Some(receipt) if !receipt.failed() => tr!("Job completed successfully"),
        _ => tr!("Job completed with issues"),
    }
}

fn update_progress(
    window: &ExportProgressWindow,
    total: usize,
    progress: Progress,
    elapsed: Duration,
    finished: bool,
    review: usize,
) {
    let Progress {
        exported,
        failed,
        incomplete,
    } = progress;
    let done = (exported + failed).min(total);
    let succeeded = exported.saturating_sub(incomplete);
    let seconds = elapsed.as_secs_f64();
    let speed = if seconds == 0.0 {
        0.0
    } else {
        exported as f64 / seconds
    };
    let rate = format!("{speed:.1}");
    let time = clock(elapsed.as_secs());
    let remaining = if finished {
        String::new()
    } else if done < 3 || seconds == 0.0 {
        tr!("Calculating…")
    } else {
        let time = clock((seconds / done as f64 * (total - done) as f64).round() as u64);
        tr!("Estimated time left · {remaining}", remaining = time)
    };
    window.set_count(
        tr!(
            "{done} of {total} photos processed",
            done = done,
            total = total
        )
        .into(),
    );
    window.set_succeeded(tr!("Photos completed successfully · {count}", count = succeeded).into());
    window.set_failures(tr!("Failed photos · {count}", count = failed).into());
    window.set_speed(tr!("Average speed · {rate} photos/s", rate = rate).into());
    window.set_elapsed(if finished {
        tr!("Total time · {time}", time = time).into()
    } else {
        tr!("Elapsed time · {time}", time = time).into()
    });
    window.set_remaining(remaining.into());
    let mut issues = Vec::new();
    if incomplete > 0 {
        issues.push(tr!("Exported with issues · {count}", count = incomplete));
    }
    if finished && done < total {
        issues.push(tr!("Photos not processed · {count}", count = total - done));
    }
    if review > 0 {
        issues.push(tr!(
            "Photos to check for exposure · {count}",
            count = review
        ));
    }
    window.set_issues(issues.join("\n").into());
    window.set_fraction((done as f32 / total.max(1) as f32).min(1.0));
}

fn clock(seconds: u64) -> String {
    format!(
        "{:02}:{:02}:{:02}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60
    )
}

pub(crate) fn watch_results(app: &App) -> slint::Timer {
    let timer = slint::Timer::default();
    if let Some(root) = jobs_path() {
        // Also lets an editor opened during the export show the result.
        let weak = app.as_weak();
        timer.start(
            slint::TimerMode::Repeated,
            Duration::from_secs(1),
            move || {
                if let Some(app) = weak.upgrade() {
                    show_receipt(&app, &root);
                }
            },
        );
    }
    timer
}

fn show_receipt(app: &App, root: &Path) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let Some((dir, receipt)) = entries.filter_map(Result::ok).find_map(|entry| {
        let dir = entry.path();
        let receipt = read_json::<Receipt>(&dir.join(READY)).ok()?;
        Some((dir, receipt))
    }) else {
        return;
    };
    if app.get_job_result() != "" {
        return;
    }
    let failed = receipt.failed();
    let mut message = receipt_heading(Some(&receipt));
    if let Some(exported) = receipt.exported {
        message.push_str(&tr!(
            ". {exported} of {total} photos exported",
            exported = exported,
            total = receipt.total
        ));
    }
    if let Some(problem) = &receipt.problem {
        tracing::warn!("export job: {problem}");
    }
    if receipt.exposure_review > 0 {
        message.push_str(&tr!(
            ". Photos to check for exposure: {count}",
            count = receipt.exposure_review
        ));
    }
    if receipt.missing_capture_time > 0 {
        message.push_str(&tr!(
            ". Photos without capture date and time: {count}",
            count = receipt.missing_capture_time
        ));
    }
    if failed {
        message.push_str(&tr!(". See the log for details."));
    }
    let path = receipt.output.path();
    app.set_job_result_path(path.to_string_lossy().as_ref().into());
    app.set_job_result_folder(path.is_dir());
    app.set_job_result_failed(failed);
    app.set_job_result(message.into());
    if fs::remove_file(dir.join(READY)).is_ok() {
        let _ = fs::remove_file(dir.join(MANIFEST));
        let _ = fs::remove_file(dir.join(BROWSER));
        let _ = fs::remove_file(dir.join(PROGRESS));
        let _ = fs::remove_file(dir.join(CANCEL));
        let _ = fs::remove_file(dir.join("progress.partial"));
        let _ = fs::remove_dir(dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use greycard_render::export::OnExists;

    #[test]
    fn reopening_after_export_keeps_the_whole_browser_and_the_selected_photos() {
        let dir = crate::testing::scratch_dir("export-job-browser");
        let files = crate::testing::folder(3);
        let resume = BrowserResume {
            files: files.clone(),
            view: crate::sort::View::Folder,
            grid: false,
            active: Some((files[1].clone(), None)),
            selection: vec![(files[0].clone(), None), (files[1].clone(), None)],
        };
        write_json(&dir.join(BROWSER), &resume).unwrap();
        let resume = BrowserResume::load(&dir).unwrap();
        let app = crate::testing::window(files.len());
        let (state, _) = crate::testing::state_for(&app, resume.files.clone());
        state.borrow_mut().launch.export_resume = Some(resume);

        browser::open_at_start(&state, &app, 0);

        let st = state.borrow();
        assert_eq!(st.files, files);
        assert_eq!(st.current, Some(1));
        assert_eq!(browser::chosen_frames(&st), vec![0, 1]);
        assert_eq!(app.get_job_frame_count(), 2);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn progress_counts_written_files_and_reports_failures() {
        let _editor = crate::testing::window(0);
        let window = ExportProgressWindow::new().unwrap();
        update_progress(
            &window,
            100,
            Progress::default(),
            Duration::from_secs(2),
            false,
            0,
        );
        assert!(window.get_remaining().contains("Calculating"));
        assert_eq!(window.get_succeeded(), "Photos completed successfully · 0");
        assert_eq!(window.get_failures(), "Failed photos · 0");
        update_progress(
            &window,
            100,
            Progress {
                exported: 32,
                failed: 1,
                incomplete: 0,
            },
            Duration::from_secs(18),
            false,
            0,
        );
        assert_eq!(window.get_count(), "33 of 100 photos processed");
        assert_eq!(window.get_succeeded(), "Photos completed successfully · 32");
        assert_eq!(window.get_failures(), "Failed photos · 1");
        assert!(window.get_speed().contains("1.8"));
        assert!(window.get_remaining().contains("00:00:37"));
    }

    #[test]
    fn the_summary_uses_final_counts_and_the_workers_elapsed_time() {
        let _editor = crate::testing::window(0);
        let window = ExportProgressWindow::new().unwrap();
        let receipt = Receipt {
            output: Destination {
                parent: PathBuf::from("test"),
                name: "delivery".into(),
            },
            total: 100,
            exported: Some(97),
            incomplete: 1,
            failed_photos: Some(2),
            elapsed_ms: Some(45_250),
            exposure_review: 8,
            highlights: 0,
            focus_review: 0,
            missing_capture_time: 2,
            problem: Some("unavailable photo".into()),
            canceled: false,
        };
        show_summary(
            &window,
            100,
            Progress {
                exported: 90,
                failed: 1,
                incomplete: 0,
            },
            Some(&receipt),
            Duration::from_secs(47),
        );
        assert!(window.get_finished());
        assert_eq!(window.get_heading(), "Job completed with issues");
        assert_eq!(window.get_count(), "99 of 100 photos processed");
        assert_eq!(window.get_succeeded(), "Photos completed successfully · 96");
        assert_eq!(window.get_failures(), "Failed photos · 2");
        assert_eq!(window.get_elapsed(), "Total time · 00:00:45");
        assert!(window.get_remaining().is_empty());
        let issues = window.get_issues();
        assert!(issues.contains("Exported with issues · 1"));
        assert!(issues.contains("Photos not processed · 1"));
        assert!(issues.contains("Photos to check for exposure · 8"));
        assert!(issues.contains("Photos without capture date and time · 2"));
    }

    #[test]
    fn saving_job_settings_keeps_the_normal_export_sheet_and_reloads_the_choices() {
        let app = crate::testing::window(0);
        let root = crate::testing::scratch_dir("export-job-settings");
        let path = root.join("settings.json");
        let saved = install_settings(&app, Some(path.clone()));
        assert_eq!(saved.borrow().sheet.quality, 78.0);
        app.set_export_quality(92.0);
        app.invoke_job_settings();
        assert!(app.invoke_sheet_open());
        app.set_job_export_format("PNG".into());
        app.set_job_export_size("2048".into());
        app.set_job_export_sharpen("High".into());
        app.set_job_group_games(true);
        app.set_job_prefix_capture_time(true);
        app.set_job_exposure_mode(2);
        app.invoke_job_settings_save();
        assert!(!app.invoke_sheet_open());
        assert_eq!(app.get_export_quality(), 92.0);
        assert_eq!(app.get_job_format_summary(), "PNG · 2048 px");
        let disk = crate::settings::Settings::load_from(&path).job_export;
        assert_eq!(*saved.borrow(), disk);
        assert!(disk.group_games && disk.prefix_capture_time);
        assert_eq!(disk.exposure, ExposureMode::Uniforms);
        assert_eq!(disk.sheet.sharpen, "High");

        app.invoke_job_settings();
        app.set_job_group_games(false);
        app.set_job_settings_open(false);
        app.invoke_job_settings();
        assert!(app.get_job_group_games());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_job_folder_is_one_child_and_can_be_reused() {
        let parent = crate::testing::scratch_dir("export-job-folder");
        let path = parent.to_str().unwrap();
        for name in ["", ".", "..", "one/two", "one\\two"] {
            assert!(Destination::new(path, name).is_none(), "{name}");
        }
        let destination = Destination::new(path, "  Jogo de domingo  ").unwrap();
        assert_eq!(
            destination.create().unwrap(),
            parent.join("Jogo de domingo")
        );
        let kept = destination.path().join("IMG_01.jpg");
        fs::write(&kept, b"first delivery").unwrap();
        assert_eq!(destination.create().unwrap(), kept.parent().unwrap());
        let names = queue::named_of(
            &[(parent.join("IMG_01.JPG"), None)],
            Some(&destination.path()),
            None,
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(names[0].0.file_name().unwrap(), "IMG_01-1.jpg");
        assert_eq!(fs::read(&kept).unwrap(), b"first delivery");
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn the_job_footer_ends_where_the_filmstrip_does() {
        let app = crate::testing::window(0);
        let (strip, strip_size) = crate::testing::by_id(&app, "App::strip");
        let (footer, footer_size) = crate::testing::by_id(&app, "App::job-export");
        assert!((strip.x + strip_size.width - footer.x).abs() <= 1.0);
        assert!((strip.y + strip_size.height - footer.y - footer_size.height).abs() <= 1.0);
    }

    #[test]
    fn choosing_a_job_output_persists_only_the_parent() {
        let app = crate::testing::window(0);
        let root = crate::testing::scratch_dir("export-job-preference");
        let settings = root.join("settings.json");
        let output = root.join("output");
        fs::create_dir(&output).unwrap();
        app.set_job_folder_name("This delivery".into());
        remember_output_folder(&app, Some(&settings), &output);
        assert_eq!(
            app.get_job_output_folder().as_str(),
            output.to_str().unwrap()
        );
        let kept = crate::settings::Settings::load_from(&settings);
        assert_eq!(kept.job_output_folder, output.to_str().unwrap());
        assert!(kept.export_last_folder.is_empty());
        assert!(
            !fs::read_to_string(settings)
                .unwrap()
                .contains("This delivery")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_editor_shows_a_completed_jobs_partial_result() {
        let app = crate::testing::window(0);
        let root = crate::testing::scratch_dir("export-job-result");
        let dir = root.join("delivery");
        fs::create_dir(&dir).unwrap();
        let output = Destination::new(root.to_str().unwrap(), "Exported").unwrap();
        output.create().unwrap();
        let receipt = Receipt {
            output,
            total: 3,
            exported: Some(2),
            incomplete: 0,
            failed_photos: Some(1),
            elapsed_ms: Some(4_000),
            exposure_review: 1,
            highlights: 0,
            focus_review: 0,
            missing_capture_time: 1,
            problem: Some("unavailable photo".into()),
            canceled: false,
        };
        write_json(&dir.join(RECEIPT), &receipt).unwrap();
        app.set_job_output_folder("/another-output".into());
        show_receipt(&app, &root);
        assert_eq!(app.get_job_result(), "");
        fs::rename(dir.join(RECEIPT), dir.join(READY)).unwrap();
        show_receipt(&app, &root);
        assert!(app.get_job_result_failed());
        assert!(app.get_job_result_folder());
        assert!(app.get_job_result().contains("2 of 3 photos"));
        assert!(
            app.get_job_result()
                .contains("Photos to check for exposure: 1")
        );
        assert_eq!(app.get_job_folder_name(), "");
        assert_eq!(app.get_job_output_folder(), "/another-output");
        assert!(!dir.exists());
        fs::remove_dir_all(root).unwrap();
    }
}
