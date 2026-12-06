use super::{Found, loading_done};
use crate::{App, Shared, Worker, rows, tr};
use greycard_edit::workspace::{self, Work};
use slint::ComponentHandle;
use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::rc::Rc;

pub(super) struct Opening {
    root: PathBuf,
    previous: Option<Work>,
    files: BTreeSet<String>,
    portable: bool,
}

impl Opening {
    pub(super) fn read(paths: &[PathBuf]) -> io::Result<Self> {
        let root =
            workspace::root().ok_or_else(|| io::Error::other("Pictures folder unavailable"))?;
        let previous = Work::load(&root)?;
        let files = Work::files(paths)?;
        let portable = previous.is_none()
            && paths
                .iter()
                .any(|path| greycard_edit::Sidecar::find_beside(path).is_some());
        Ok(Self {
            root,
            previous,
            files,
            portable,
        })
    }

    fn can_resume(&self) -> bool {
        self.portable
            || self
                .previous
                .as_ref()
                .is_some_and(|work| work.overlaps(&self.files))
    }
}

pub(super) fn land(
    state: &Rc<Shared>,
    app: &App,
    worker: &Rc<Worker>,
    found: Found,
    opening: io::Result<Opening>,
) {
    let opening = match opening {
        Ok(o) => o,
        Err(err) => {
            stop(state, app, Some(err));
            return;
        }
    };
    let can_resume = opening.can_resume();
    let automatic =
        state.borrow().launch.export_resume.is_some() && can_resume && !opening.portable;
    if automatic || (opening.previous.is_none() && !opening.portable) {
        apply(state, app, worker, found, opening, automatic);
        return;
    }

    app.set_photo_work_can_resume(can_resume);
    app.set_photo_work_message(if opening.portable {
        tr!("Bring the edits saved beside these photos into the work folder?")
    } else if can_resume {
        tr!("Continue editing these photos or clear the current work and start over?")
    } else {
        tr!("These photos belong to a different work. Starting it clears the current work’s saved edits.")
    }.into());
    app.set_photo_work_open(true);
    let weak = app.as_weak();
    let state = Rc::downgrade(state);
    let worker = Rc::downgrade(worker);
    let pending = std::cell::RefCell::new(Some((found, opening)));
    app.on_photo_work_answer(move |answer| {
        let (Some(app), Some(state), Some(worker), Some((found, opening))) = (
            weak.upgrade(),
            state.upgrade(),
            worker.upgrade(),
            pending.borrow_mut().take(),
        ) else {
            return;
        };
        app.set_photo_work_open(false);
        if state.borrow().views.view_generation != found.generation {
            return;
        }
        if answer == 0 || (answer == 1 && !opening.can_resume()) {
            stop(&state, &app, None);
        } else {
            apply(&state, &app, &worker, found, opening, answer == 1);
        }
    });
}

fn stop(state: &Rc<Shared>, app: &App, error: Option<io::Error>) {
    let mut st = state.borrow_mut();
    loading_done(&mut st.views.library, app);
    st.views.library.awaiting = false;
    app.set_status(
        error
            .map_or_else(
                || tr!("Opening canceled"),
                |err| tr!("Could not open photo work: {err}", err = err),
            )
            .into(),
    );
}

fn apply(
    state: &Rc<Shared>,
    app: &App,
    worker: &Rc<Worker>,
    mut found: Found,
    opening: Opening,
    resume: bool,
) {
    let Opening {
        root,
        previous,
        files,
        portable,
    } = opening;
    let legacy = portable && resume;
    let new = previous.is_none() || !resume;

    {
        let mut st = state.borrow_mut();
        if st.work.exporting.is_some() || app.get_job_running() {
            drop(st);
            stop(
                state,
                app,
                Some(io::Error::other(tr!(
                    "Finish the export before changing work."
                ))),
            );
            return;
        }
        crate::panel::browser::save_leaving(&mut st, app);
        crate::panel::saves::finish(&mut st, None);
        if !new {
            crate::sidecars::retry_leaving(&mut st, crate::sidecars::LEAVE_WRITE_WAIT);
        }
    }
    let changed = if new {
        let restore = if legacy {
            found.files.as_deref().unwrap_or_default()
        } else {
            &[]
        };
        Work::start(&root, files, previous, restore)
    } else {
        let mut work = previous.expect("resume a current work");
        work.resume(&root, files).map(|()| work)
    };
    let work = match changed {
        Ok(work) => work,
        Err(err) => {
            stop(state, app, Some(err));
            return;
        }
    };
    if new {
        workspace::activate(Some(work.path(&root)));
        let mut st = state.borrow_mut();
        // Leaving the old photo was saved before switching stores.
        st.current = None;
        st.work.unsaved = Default::default();
        let fresh = st.window.fresh();
        let mode = if legacy { st.window.sidecars() } else { None };
        drop(st);
        found.fresh = found.files.clone().unwrap_or_default();
        found.held = rows::bring(
            &found.fresh,
            &vec![None; found.fresh.len()],
            mode,
            fresh,
            None,
            greycard_edit_io::on_disk::frame_shape,
        );
    } else if workspace::directory().as_deref() != Some(work.path(&root).as_path()) {
        stop(
            state,
            app,
            Some(io::Error::other(
                "the active work changed in another window",
            )),
        );
        return;
    }
    super::landing::land(state, app, worker, found);
}

pub(crate) fn location() -> String {
    workspace::root()
        .as_deref()
        .and_then(Path::parent)
        .map_or_else(String::new, |path| path.display().to_string())
}
