//! The export queue: a set of frames developed one at a time on the
//! worker, behind whatever develop is running, each under its own
//! edit and all under one sheet, and each written while the next is
//! developed (`worker::writer`).
//!
//! The set is shared between the window, which holds it to cancel it
//! and to say how far it has got, and the worker, which takes its
//! frames off the export queue one at a time and records what came of
//! each. What is here is the part that needs no engine: the names the
//! frames are written under, the tally, the cancel and the words the
//! status line says, so it is tested without a raw or a window.

use crate::naming::safe;
use greycard_core::output::Resolved;
use greycard_edit::Edit;
use greycard_render::export::{Format, OnExists, Settings};
use std::cell::OnceCell;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// One frame of a set: the file, the edit it is written under, and
/// where it goes.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Frame {
    pub source: PathBuf,
    pub edit: Edit,
    /// The version of the file this frame is: none for the file's own
    /// line (version 0). Its name joins the export's stem ([`named_of`],
    /// through [`sources_of`]); its id is where the export is recorded.
    pub version: Option<Version>,
    /// The frame's quarter turns (`Sidecar::turn`).
    pub turn: u8,
    /// The capture time's shift in seconds (`Meta::time_shift`): what
    /// the export's EXIF and XMP dates are moved by, so the picture says
    /// when it was taken rather than what a wrong clock said.
    pub time_shift: i64,
    /// A raw with no sidecar yet: its learned-denoiser blend is seeded
    /// from its ISO, as its first open would.
    pub seed_blend: bool,
    /// The name asked for; the policy may write another beside it.
    pub out: PathBuf,
    /// When naming the set moved `out` off a file already on disk
    /// ([`named`]), the name it would have had: the export then says
    /// so, as the policy does for a name taken at the moment of
    /// writing.
    pub moved_from: Option<PathBuf>,
}

/// A version of a file, as the export needs it: the id the sidecar
/// names it by and the name the user gave it.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct Version {
    pub id: String,
    pub name: String,
}

/// What came of one frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Done {
    Exported {
        path: PathBuf,
        seconds: f64,
        /// What the policy made of a file of that name being there.
        note: Option<String>,
        /// What the edit names and the file was written without: a
        /// look not in the look directory, a learned model not
        /// downloaded or failing.
        left_out: Vec<String>,
    },
    /// A file of that name was there and the policy said leave it.
    Skipped {
        path: PathBuf,
    },
    Failed {
        message: String,
    },
    /// The set was canceled before this frame was begun.
    Canceled,
}

/// What a set has come to so far.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tally {
    pub exported: usize,
    pub skipped: usize,
    pub canceled: usize,
    /// The frames that failed, by source name, and why.
    pub failed: Vec<(String, String)>,
    /// The frames written with a People mask empty: asking which
    /// person, and with their person not in the picture.
    pub parts: (usize, usize),
}

/// A set on its way through the queue.
pub struct Set {
    pub total: usize,
    /// Where the frames go: the folder chosen, for the finished line.
    /// None when each goes beside its own file.
    pub folder: Option<PathBuf>,
    /// With no folder, the subfolder of each frame's own folder it goes
    /// into, made when it is not there; none for beside the file.
    pub sub: Option<PathBuf>,
    pub settings: Settings,
    pub on_exists: OnExists,
    /// The export preset the sheet was when the set began, for each
    /// frame's history; none when the sheet was not one as saved.
    pub preset: Option<String>,
    pub(crate) exposure: Option<std::sync::Arc<crate::exposure::Batch>>,
    pub(crate) selection: Option<std::sync::Arc<crate::export_selection::Selection>>,
    pub started: std::time::Instant,
    canceled: AtomicBool,
    tally: Mutex<Tally>,
}

impl Set {
    pub fn new(
        total: usize,
        folder: Option<PathBuf>,
        settings: Settings,
        on_exists: OnExists,
    ) -> Self {
        Self {
            total,
            folder,
            sub: None,
            settings,
            on_exists,
            preset: None,
            exposure: None,
            selection: None,
            started: std::time::Instant::now(),
            canceled: AtomicBool::new(false),
            tally: Mutex::new(Tally::default()),
        }
    }

    /// The set, with `preset` as the export preset it was begun under.
    pub fn with_preset(self, preset: Option<String>) -> Self {
        Self { preset, ..self }
    }

    pub(crate) fn exposure_at(&self, index: usize) -> Option<crate::exposure::Frame<'_>> {
        self.exposure
            .as_deref()
            .map(|batch| crate::exposure::Frame { batch, index })
    }

    /// The set's focus review, when it has one (§775).
    pub(crate) fn focus_review(
        &self,
    ) -> Option<std::sync::Arc<crate::export_selection::Selection>> {
        self.selection
            .clone()
            .filter(|selection| selection.reviews_focus())
    }

    /// The set, each frame into `sub` under its own folder when it has
    /// no folder of its own.
    pub fn with_sub(self, sub: Option<PathBuf>) -> Self {
        Self { sub, ..self }
    }

    /// Where the frames go, for the status line and the log: "to
    /// FOLDER", "into SUB beside their files" or "beside their files".
    pub fn place(&self) -> String {
        place(self.folder.as_deref(), self.sub.as_deref())
    }

    /// Stop after the frame in hand: every frame not yet begun is
    /// passed over.
    pub fn cancel(&self) {
        self.canceled.store(true, Ordering::SeqCst);
    }

    pub fn is_canceled(&self) -> bool {
        self.canceled.load(Ordering::SeqCst)
    }

    /// Count what came of the frame named `name` ([`label`]), and say
    /// where the set stands.
    pub fn record(&self, name: &str, done: &Done) -> Tally {
        let mut t = self.tally.lock().expect("the set's tally");
        match done {
            Done::Exported { left_out, .. } => {
                t.exported += 1;
                let (asks, nobody) = crate::ai::parts_left_out(left_out);
                t.parts.0 += usize::from(asks > 0);
                t.parts.1 += usize::from(nobody > 0);
            }
            Done::Skipped { .. } => t.skipped += 1,
            Done::Canceled => t.canceled += 1,
            Done::Failed { message } => t.failed.push((name.to_string(), message.clone())),
        }
        t.clone()
    }

    pub fn tally(&self) -> Tally {
        self.tally.lock().expect("the set's tally").clone()
    }

    /// Whether frame `index` is the set's last, after which the worker
    /// says the set is finished.
    pub fn is_last(&self, index: usize) -> bool {
        index + 1 >= self.total
    }
}

/// A frame of a set as the set's lines name it: the file's name, or for
/// a version of it the file's stem and the version's name, "IMG_0001
/// (Warm)".
pub fn label(frame: &Frame) -> String {
    label_of(&frame.source, frame.version.as_ref())
}

/// [`label`] of a file and the version it is exported as, none for
/// the file's own.
pub fn label_of(source: &Path, version: Option<&Version>) -> String {
    match version {
        None => file_name(source),
        Some(v) => {
            let stem = source
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            format!("{stem} ({})", v.name)
        }
    }
}

/// What the set's policy makes of frame's name at the moment of
/// writing, with a name [`named`] moved off a file on disk told as
/// the policy tells a name taken then: the file was there already and
/// this one is written beside it.
pub fn resolve(set: &Set, frame: &Frame) -> Resolved {
    let resolved = set.on_exists.resolve(&frame.out);
    match (resolved, &frame.moved_from) {
        (Resolved::Free(path), Some(asked)) => Resolved::Renamed {
            path,
            asked: asked.clone(),
        },
        (resolved, _) => resolved,
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

/// Where each frame of a set goes in `folder`: its own name with the
/// format's extension. Without a folder, each goes into `sub` under its
/// own file's folder by that name, or with no `sub` either (no chooser
/// to ask) beside its own file under the `.greycard` name the editor
/// writes there, which no camera does. Two frames of one name (a raw and its camera
/// JPEG) are told apart as the policy would tell them, `-1` on the
/// second (`-2` on a third), so neither writes over the other whatever the policy says;
/// the names are compared as a case-blind file system compares them.
/// A name that would be the source itself (a JPEG exported as a JPEG
/// into its own folder) takes the `.greycard` name the editor writes
/// beside a file when it has no chooser to ask.
pub fn names(
    sources: &[PathBuf],
    folder: Option<&Path>,
    sub: Option<&Path>,
    format: Format,
    on_exists: OnExists,
) -> Vec<PathBuf> {
    named(sources, folder, sub, format, on_exists)
        .into_iter()
        .map(|(path, _)| path)
        .collect()
}

/// [`names`], and with each the name it was moved off when a file
/// already on disk (under Increment) took it, so the export can say
/// "was there already" for it as it does for a single file.
pub fn named(
    sources: &[PathBuf],
    folder: Option<&Path>,
    sub: Option<&Path>,
    format: Format,
    on_exists: OnExists,
) -> Vec<(PathBuf, Option<PathBuf>)> {
    let sources: Vec<(PathBuf, Option<String>)> =
        sources.iter().map(|s| (s.clone(), None)).collect();
    named_of(&sources, folder, sub, format, on_exists)
}

/// The stem a version's export takes: `<stem>-<name>`, the name made
/// file-safe the way an import's name is ([`crate::naming::safe`]:
/// slashes, colons, quotes and control characters to `_`, whitespace
/// trimmed), and a name with nothing left in it falling back to
/// `v<N>`, `N` the position given. Version 0 never comes here: its
/// stem is the file's.
///
/// Virtual copies part 4: to build. The tests below say what it does.
pub fn version_stem(stem: &str, name: &str, position: usize) -> String {
    let safe_postfix = safe(name);

    let tail = if safe_postfix.is_empty() {
        format!("v{position}")
    } else {
        safe_postfix
    };

    format!("{stem}-{tail}")
}

/// A set's frames as [`named_of`] takes them: each frame's file and
/// the name of its version, none for the file's own line.
pub fn sources_of(frames: &[Frame]) -> Vec<(PathBuf, Option<String>)> {
    frames
        .iter()
        .map(|f| (f.source.clone(), f.version.as_ref().map(|v| v.name.clone())))
        .collect()
}

/// [`named`] for sources that may each be a version of their file: the
/// version's name joins the stem through [`version_stem`] before the
/// extension, the infix and the numbering, so `IMG_0001-Warm.jpg`,
/// `IMG_0001-Warm.greycard.jpg` beside the raw, and `IMG_0001-Warm-1.jpg`
/// under Increment, exactly as the file's own export would. Every
/// name of the set is taken before any is numbered, so a version
/// named "1" and the original's Increment sort themselves out.
pub fn named_of(
    sources: &[(PathBuf, Option<String>)],
    folder: Option<&Path>,
    sub: Option<&Path>,
    format: Format,
    on_exists: OnExists,
) -> Vec<(PathBuf, Option<PathBuf>)> {
    named_as(sources, &[], folder, sub, format, on_exists)
}

/// [`named_of`] with each frame's stem given, as the sheet's Name
/// pattern fills it, in place of its file's; a frame `stems` does not
/// reach takes its file's. The version, the infix, and the numbering
/// go on it as on the file's own, so two frames the pattern names
/// alike are told apart as a raw and its camera JPEG are.
pub fn named_as(
    sources: &[(PathBuf, Option<String>)],
    stems: &[String],
    folder: Option<&Path>,
    sub: Option<&Path>,
    format: Format,
    on_exists: OnExists,
) -> Vec<(PathBuf, Option<PathBuf>)> {
    named_in(sources, stems, &[], folder, sub, format, on_exists)
}

/// Like `named_as`, allowing a destination folder for each frame.
pub(crate) fn named_in(
    sources: &[(PathBuf, Option<String>)],
    stems: &[String],
    folders: &[PathBuf],
    folder: Option<&Path>,
    sub: Option<&Path>,
    format: Format,
    on_exists: OnExists,
) -> Vec<(PathBuf, Option<PathBuf>)> {
    let key = |p: &Path| p.to_string_lossy().to_lowercase();
    // Every source of the set is taken before any name is given: a
    // frame's export must never land on another frame's file (a raw's
    // `X.jpg` on the camera's `X.JPG`, which a case-blind file system
    // holds as one), or that frame would be read back from the export.
    let mut taken: HashSet<String> = sources.iter().map(|(s, _)| key(s)).collect();
    // An existing output path can also be a symlink to an original.
    // Build the index once when a candidate has a canonical path.
    let originals = OnceCell::<HashSet<PathBuf>>::new();
    let aliases_source = |path: &Path| {
        path.canonicalize().is_ok_and(|canonical| {
            originals
                .get_or_init(|| {
                    sources
                        .iter()
                        .filter_map(|(source, _)| source.canonicalize().ok())
                        .collect()
                })
                .contains(&canonical)
        })
    };
    // Under Increment a file already there is taken too, so a pair
    // sharing a name goes to the next two free ones (`X-1`, `X-2`)
    // rather than the second hunting past the first on its own.
    // Overwrite and Skip leave the name to the policy.
    // A folder chosen that is a frame's own is beside it all the same:
    // the camera's `X.JPG` there is never offered to be written over by
    // the raw's `X.jpg`. Asked once a folder of the set, not a frame,
    // since the file system is asked.
    let mut own_chosen = std::collections::HashMap::new();
    sources
        .iter()
        .enumerate()
        .map(|(position, (source, version))| {
            let stem = stems.get(position).cloned().unwrap_or_else(|| {
                source
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "export".into())
            });
            // Virtual copies part 4: a version's name joins the stem
            // here, before the infix and the numbering below.
            let stem = match version {
                Some(name) => version_stem(&stem, name, position),
                None => stem,
            };
            let ext = format.extension();
            let own = || source.parent().map(Path::to_path_buf).unwrap_or_default();
            let destination = folders.get(position).map(PathBuf::as_path).or(folder);
            let (folder, beside) = match (destination, sub) {
                (Some(f), _) => {
                    let mine = *own_chosen
                        .entry((f, own()))
                        .or_insert_with_key(|(f, own)| same_file(f, own));
                    (f.to_path_buf(), mine)
                }
                (None, Some(sub)) => (own().join(sub), false),
                (None, None) => (own(), true),
            };
            let mut path = folder.join(format!("{stem}.{ext}"));
            if beside || same_file(&path, source) {
                path = folder.join(format!("{stem}.greycard.{ext}"));
            }
            let base = path.clone();
            let mut n = 1;
            let mut moved = false;
            loop {
                let on_disk = on_exists == OnExists::Increment && path.exists();
                if !on_disk && !taken.contains(&key(&path)) && !aliases_source(&path) {
                    break;
                }
                moved |= on_disk;
                path = greycard_core::output::numbered(&base, n);
                n += 1;
            }
            taken.insert(key(&path));
            (path, moved.then_some(base))
        })
        .collect()
}

/// Whether two paths name one file: the same path in any case, or, when
/// both are there, the same file by the file system's own account.
fn same_file(a: &Path, b: &Path) -> bool {
    if a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase() {
        return true;
    }
    a.canonicalize()
        .is_ok_and(|a| b.canonicalize().is_ok_and(|b| a == b))
}

/// "1 frame", "3 frames".
pub fn frames(n: usize) -> String {
    format!("{n} frame{}", if n == 1 { "" } else { "s" })
}

/// The status line while frame `index` (from zero) is being written.
pub fn progress_line(index: usize, total: usize, name: &str) -> String {
    format!("exporting {} of {total}: {name}", index + 1)
}

/// Where a set's frames go, in words: "to FOLDER", "into SUB beside
/// their files" or "beside their files".
pub fn place(folder: Option<&Path>, sub: Option<&Path>) -> String {
    match (folder, sub) {
        (Some(f), _) => format!("to {}", f.display()),
        (None, Some(sub)) => format!("into {} beside their files", sub.display()),
        (None, None) => "beside their files".into(),
    }
}

/// The status line once the set is done with: how many were written,
/// where (`place`), and what did not go.
pub fn finished_line(tally: &Tally, total: usize, place: &str, seconds: f64) -> String {
    let mut s = if tally.canceled > 0 {
        format!("export stopped: {} of {total} exported", tally.exported)
    } else {
        format!("exported {}", frames(tally.exported))
    };
    if !place.is_empty() {
        s.push(' ');
        s.push_str(place);
    }
    s.push_str(&format!(" in {seconds:.1} s"));
    if tally.skipped > 0 {
        s.push_str(&format!(", {} skipped (there already)", tally.skipped));
    }
    s.push_str(&crate::ai::parts_words(true, tally.parts));
    if !tally.failed.is_empty() {
        s.push_str(&format!(", {} failed", tally.failed.len()));
        if let [(name, why)] = tally.failed.as_slice() {
            s.push_str(&format!(" ({name}: {why})"));
        } else {
            s.push_str(" (see the log)");
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frame `index` of `set` run through `work` unless the set has been
    /// canceled, what came of it recorded, and whether the set is done:
    /// what the worker does of a frame taken off the queue, with the
    /// engine behind `work` (`worker::writer`).
    fn step(set: &Set, index: usize, name: &str, work: impl FnOnce() -> Done) -> (Done, bool) {
        let done = if set.is_canceled() {
            Done::Canceled
        } else {
            work()
        };
        set.record(name, &done);
        (done, set.is_last(index))
    }

    fn set(total: usize) -> Set {
        Set::new(
            total,
            Some(PathBuf::from("out")),
            Settings::default(),
            OnExists::Increment,
        )
    }

    fn sources(n: usize) -> Vec<PathBuf> {
        (0..n)
            .map(|i| PathBuf::from(format!("shoot/IMG_{i:04}.CR3")))
            .collect()
    }

    /// Five frames, the cancel pressed while the third is in hand: the
    /// third is finished, the last two are passed over, the set is
    /// said to be done once, at the last, and the frames run in order.
    #[test]
    fn a_cancel_finishes_the_frame_in_hand_and_passes_over_the_rest() {
        let s = set(5);
        let files = sources(5);
        let mut ran = Vec::new();
        let mut finished = Vec::new();
        let mut results = Vec::new();
        for (i, f) in files.iter().enumerate() {
            let (done, last) = step(&s, i, &file_name(f), || {
                ran.push(i);
                if i == 2 {
                    // Pressed while this one is being written.
                    s.cancel();
                }
                Done::Exported {
                    path: PathBuf::from(format!("out/{i}.jpg")),
                    seconds: 0.1,
                    note: None,
                    left_out: Vec::new(),
                }
            });
            results.push(done);
            if last {
                finished.push(i);
            }
        }
        assert_eq!(ran, vec![0, 1, 2]);
        assert_eq!(finished, vec![4]);
        assert!(matches!(results[2], Done::Exported { .. }));
        assert_eq!(results[3], Done::Canceled);
        assert_eq!(results[4], Done::Canceled);
        let t = s.tally();
        assert_eq!((t.exported, t.canceled, t.skipped), (3, 2, 0));
        assert!(t.failed.is_empty());
        let line = finished_line(&t, 5, &s.place(), 3.0);
        assert!(
            line.starts_with("export stopped: 3 of 5 exported"),
            "{line}"
        );
    }

    /// A frame that fails is counted and named, and the rest go.
    #[test]
    fn a_failure_is_counted_and_the_rest_are_exported() {
        let s = set(4);
        let files = sources(4);
        for (i, f) in files.iter().enumerate() {
            step(&s, i, &file_name(f), || {
                if i == 1 || i == 3 {
                    Done::Failed {
                        message: "not a raw".into(),
                    }
                } else {
                    Done::Exported {
                        path: PathBuf::from("x.jpg"),
                        seconds: 0.0,
                        note: None,
                        left_out: Vec::new(),
                    }
                }
            });
        }
        let t = s.tally();
        assert_eq!(t.exported, 2);
        assert_eq!(
            t.failed,
            vec![
                ("IMG_0001.CR3".to_string(), "not a raw".to_string()),
                ("IMG_0003.CR3".to_string(), "not a raw".to_string()),
            ]
        );
        let line = finished_line(&t, 4, &place(Some(Path::new("/tmp/out")), None), 2.5);
        assert_eq!(
            line,
            "exported 2 frames to /tmp/out in 2.5 s, 2 failed (see the log)"
        );
        // One failure is said in full.
        let one = Tally {
            exported: 4,
            failed: vec![("IMG_0009.CR3".into(), "no such file".into())],
            ..Tally::default()
        };
        assert_eq!(
            finished_line(&one, 5, &place(None, None), 1.0),
            "exported 4 frames beside their files in 1.0 s, 1 failed (IMG_0009.CR3: no such file)"
        );
        assert_eq!(
            progress_line(2, 5, "5M0A3021.jpg"),
            "exporting 3 of 5: 5M0A3021.jpg"
        );
    }

    /// A stem given for each frame stands for its file's, and two the
    /// pattern names alike are numbered as a pair of one name is.
    #[test]
    fn a_stem_given_names_the_frame_and_a_collision_is_numbered() {
        let folder = Path::new("out");
        let sources: Vec<(PathBuf, Option<String>)> = vec![
            (PathBuf::from("a/IMG_1.CR3"), None),
            (PathBuf::from("a/IMG_2.CR3"), Some("Warm".into())),
            (PathBuf::from("a/IMG_3.CR3"), None),
            (PathBuf::from("a/IMG_4.CR3"), None),
        ];
        let stems = ["trip".to_string(), "trip".into(), "trip".into()];
        let got: Vec<PathBuf> = named_as(
            &sources,
            &stems,
            Some(folder),
            None,
            Format::Jpeg,
            OnExists::Overwrite,
        )
        .into_iter()
        .map(|(p, _)| p)
        .collect();
        assert_eq!(
            got,
            vec![
                folder.join("trip.jpg"),
                folder.join("trip-Warm.jpg"),
                folder.join("trip-1.jpg"),
                // Past the stems given: the file's own.
                folder.join("IMG_4.jpg"),
            ]
        );
    }

    #[test]
    fn a_set_s_names_never_meet_each_other_or_their_sources() {
        let folder = Path::new("out");
        let files = vec![
            PathBuf::from("a/IMG_1.CR3"),
            PathBuf::from("a/IMG_1.jpg"),
            PathBuf::from("b/img_1.CR3"),
            PathBuf::from("a/IMG_2.CR3"),
        ];
        let got = names(
            &files,
            Some(folder),
            None,
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(
            got,
            vec![
                folder.join("IMG_1.jpg"),
                folder.join("IMG_1-1.jpg"),
                folder.join("img_1-2.jpg"),
                folder.join("IMG_2.jpg"),
            ]
        );
        // A JPEG into its own folder as a JPEG is not written over.
        let a = Path::new("a");
        let own = names(
            &[a.join("IMG_3.JPG")],
            Some(a),
            None,
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(own, vec![a.join("IMG_3.greycard.jpg")]);
        let tiff = names(
            &[a.join("IMG_3.JPG")],
            Some(a),
            None,
            Format::Tiff,
            OnExists::Increment,
        );
        // The frame's own folder chosen is beside it: `.greycard` in any
        // format, as with no folder.
        assert_eq!(tiff, vec![a.join("IMG_3.greycard.tif")]);
        // A raw alone into its own folder never names the camera's
        // JPEG beside it, under any policy: Overwrite would offer to
        // write over the camera's original.
        for on_exists in [OnExists::Increment, OnExists::Overwrite, OnExists::Skip] {
            let alone = names(&[a.join("X.CR3")], Some(a), None, Format::Jpeg, on_exists);
            assert_eq!(alone, vec![a.join("X.greycard.jpg")], "{on_exists:?}");
        }
        // A raw and the camera's JPEG beside it, both of the set.
        let pair = names(
            &[a.join("X.CR3"), a.join("X.jpg")],
            Some(a),
            None,
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(
            pair,
            vec![a.join("X.greycard.jpg"), a.join("X.greycard-1.jpg")]
        );
        // The same in any case: one file on macOS and Windows.
        let upper = names(
            &[a.join("A.CR3"), a.join("A.JPG")],
            Some(a),
            None,
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(
            upper,
            vec![a.join("A.greycard.jpg"), a.join("A.greycard-1.jpg")]
        );
        // Into another folder, the frame's own name.
        let other = names(
            &[a.join("X.CR3")],
            Some(Path::new("b")),
            None,
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(other, vec![Path::new("b").join("X.jpg")]);
        // Beside the files, a source already named `.greycard` is not
        // written over by another frame's export.
        let beside = names(
            &[a.join("X.CR3"), a.join("X.greycard.jpg")],
            None,
            None,
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(
            beside,
            vec![
                a.join("X.greycard-1.jpg"),
                a.join("X.greycard.greycard.jpg")
            ]
        );
        // No folder: each beside its own, a raw and its JPEG apart.
        let beside = names(
            &[a.join("IMG_4.CR3"), a.join("IMG_4.JPG")],
            None,
            None,
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(
            beside,
            vec![a.join("IMG_4.greycard.jpg"), a.join("IMG_4.greycard-1.jpg")]
        );
    }

    #[test]
    fn a_subfolder_takes_each_frame_s_own_name_under_its_own_folder() {
        let (a, b, sub) = (Path::new("a"), Path::new("b"), Path::new("export"));
        let got = names(
            &[
                a.join("IMG_1.CR3"),
                b.join("IMG_2.CR3"),
                a.join("IMG_1.JPG"),
            ],
            None,
            Some(sub),
            Format::Jpeg,
            OnExists::Increment,
        );
        // No `.greycard`: the subfolder is not where the camera writes.
        // Two of one name in one subfolder are still told apart.
        assert_eq!(
            got,
            vec![
                a.join("export/IMG_1.jpg"),
                b.join("export/IMG_2.jpg"),
                a.join("export/IMG_1-1.jpg"),
            ]
        );
        // A camera's own `-0042` is a name, not a counter: three
        // frames of one such name become `-1` and `-2`, never `DSC-0043`.
        let cam = names(
            &[
                a.join("DSC-0042.CR3"),
                a.join("DSC-0042.JPG"),
                a.join("DSC-0042.DNG"),
            ],
            None,
            Some(sub),
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(
            cam,
            vec![
                a.join("export/DSC-0042.jpg"),
                a.join("export/DSC-0042-1.jpg"),
                a.join("export/DSC-0042-2.jpg"),
            ]
        );
        // A chosen folder wins over the subfolder.
        let chosen = names(
            &[a.join("IMG_1.CR3")],
            Some(b),
            Some(sub),
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(chosen, vec![b.join("IMG_1.jpg")]);
        assert_eq!(place(None, Some(sub)), "into export beside their files");
        assert_eq!(place(Some(b), Some(sub)), "to b");
    }

    #[cfg(unix)]
    #[test]
    fn a_destination_symlink_to_another_original_is_numbered_under_every_policy() {
        use std::fs;
        use std::os::unix::fs::symlink;

        let dir = crate::testing::scratch_dir("export-names-alias");
        let out = dir.join("out");
        fs::create_dir(&out).unwrap();
        let sources = [dir.join("A.JPG"), dir.join("B.JPG")];
        for source in &sources {
            fs::write(source, b"original").unwrap();
        }
        let alias = out.join("A.jpg");
        symlink(sources[1].canonicalize().unwrap(), &alias).unwrap();

        for policy in [OnExists::Increment, OnExists::Overwrite, OnExists::Skip] {
            assert_eq!(
                named(&sources, Some(&out), None, Format::Jpeg, policy),
                vec![
                    (
                        out.join("A-1.jpg"),
                        (policy == OnExists::Increment).then(|| alias.clone())
                    ),
                    (out.join("B.jpg"), None)
                ],
                "{policy:?}"
            );
        }
        crate::testing::remove_dir_retry(&dir);
    }

    /// A High Res Shot's merge and its single frame into one folder:
    /// the second numbered under every policy, so neither is lost.
    #[test]
    fn a_high_res_shot_and_its_single_frame_export_to_two_names() {
        let (a, out) = (Path::new("a"), Path::new("out"));
        for policy in [OnExists::Increment, OnExists::Overwrite, OnExists::Skip] {
            let got = names(
                &[a.join("P1.ORF"), a.join("P1.ORI")],
                Some(out),
                None,
                Format::Jpeg,
                policy,
            );
            assert_eq!(got, vec![out.join("P1.jpg"), out.join("P1-1.jpg")]);
        }
    }

    #[test]
    fn a_pair_re_exported_goes_to_the_next_free_names_not_a_name_hunting_a_name() {
        let dir = std::env::temp_dir().join(format!("greycard-names-{}", std::process::id()));
        crate::testing::remove_dir_retry(&dir);
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let pair = [dir.join("X.CR3"), dir.join("X.jpg")];
        let touch = |p: PathBuf| std::fs::write(p, b"").unwrap();
        // An earlier export left `X.jpg` there: the pair takes the
        // next two free names.
        touch(out.join("X.jpg"));
        let first = names(&pair, Some(&out), None, Format::Jpeg, OnExists::Increment);
        assert_eq!(first, vec![out.join("X-1.jpg"), out.join("X-2.jpg")]);
        for p in first {
            touch(p);
        }
        // Again, with those on disk: the next two, never `X-1-1`.
        let again = names(&pair, Some(&out), None, Format::Jpeg, OnExists::Increment);
        assert_eq!(again, vec![out.join("X-3.jpg"), out.join("X-4.jpg")]);
        // Overwrite and Skip leave what is on disk to the policy.
        for policy in [OnExists::Overwrite, OnExists::Skip] {
            let got = names(&pair, Some(&out), None, Format::Jpeg, policy);
            assert_eq!(got, vec![out.join("X.jpg"), out.join("X-1.jpg")]);
        }
        crate::testing::remove_dir_retry(&dir);
    }

    #[test]
    fn a_name_moved_off_a_file_on_disk_says_what_it_was_moved_from() {
        let dir = std::env::temp_dir().join(format!("greycard-moved-{}", std::process::id()));
        crate::testing::remove_dir_retry(&dir);
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join("X.jpg"), b"").unwrap();
        let sources = [dir.join("X.CR3"), dir.join("Y.CR3"), dir.join("X.jpg")];
        let got = named(
            &sources,
            Some(&out),
            None,
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(
            got,
            vec![
                (out.join("X-1.jpg"), Some(out.join("X.jpg"))),
                (out.join("Y.jpg"), None),
                // The camera's JPEG, a source: its name is X.jpg too.
                (out.join("X-2.jpg"), Some(out.join("X.jpg"))),
            ]
        );
        // With nothing on disk, nothing is said; the in-set `-1` is quiet.
        let quiet = named(
            &sources[..1],
            Some(&dir.join("none")),
            None,
            Format::Jpeg,
            OnExists::Increment,
        );
        assert_eq!(quiet[0].1, None);
        crate::testing::remove_dir_retry(&dir);
    }

    #[test]
    fn a_moved_name_is_told_as_a_name_taken() {
        let dir = std::env::temp_dir().join(format!("greycard-told-{}", std::process::id()));
        crate::testing::remove_dir_retry(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let set = Set::new(
            1,
            Some(dir.clone()),
            Settings::default(),
            OnExists::Increment,
        );
        let frame = Frame {
            version: None,
            source: dir.join("X.CR3"),
            edit: Edit::default(),
            turn: 0,
            time_shift: 0,
            seed_blend: false,
            out: dir.join("X-1.jpg"),
            moved_from: Some(dir.join("X.jpg")),
        };
        let told = resolve(&set, &frame);
        assert_eq!(
            told.note().as_deref(),
            Some("X.jpg was there already: wrote X-1.jpg")
        );
        let plain = Frame {
            moved_from: None,
            ..frame
        };
        assert_eq!(resolve(&set, &plain).note(), None);
        crate::testing::remove_dir_retry(&dir);
    }

    // Virtual copies part 4. These say what the version's name does to
    // an export's name

    #[test]
    fn a_version_s_stem_is_the_file_s_stem_and_its_name_made_safe() {
        assert_eq!(version_stem("IMG_0001", "Warm", 1), "IMG_0001-Warm");
        assert_eq!(version_stem("IMG_0001", " Warm ", 1), "IMG_0001-Warm");
        assert_eq!(
            version_stem("IMG_0001", "B/W: print", 1),
            "IMG_0001-B_W_ print"
        );
        assert_eq!(
            version_stem("IMG_0001", "\"quoted\"", 1),
            "IMG_0001-_quoted_"
        );
        assert_eq!(
            version_stem("IMG_0001", "Version 2", 1),
            "IMG_0001-Version 2"
        );
        // Nothing left of the name: the position stands in.
        assert_eq!(version_stem("IMG_0001", "", 3), "IMG_0001-v3");
        assert_eq!(version_stem("IMG_0001", "...", 3), "IMG_0001-v3");
        // Refused characters become `_` and stand; only a name with
        // nothing left falls back.
        assert_eq!(version_stem("IMG_0001", "::", 3), "IMG_0001-__");
    }

    #[test]
    fn a_version_s_export_is_named_beside_the_original_s_as_the_file_s_own_would_be() {
        let folder = Path::new("out");
        let set = vec![
            (PathBuf::from("a/IMG_0001.CR3"), None),
            (PathBuf::from("a/IMG_0001.CR3"), Some("Warm".to_string())),
            (PathBuf::from("a/IMG_0001.CR3"), Some("Cool".to_string())),
            (PathBuf::from("a/IMG_0002.CR3"), Some("Warm".to_string())),
        ];
        let got: Vec<PathBuf> =
            named_of(&set, Some(folder), None, Format::Jpeg, OnExists::Increment)
                .into_iter()
                .map(|(p, _)| p)
                .collect();
        assert_eq!(
            got,
            vec![
                folder.join("IMG_0001.jpg"),
                folder.join("IMG_0001-Warm.jpg"),
                folder.join("IMG_0001-Cool.jpg"),
                folder.join("IMG_0002-Warm.jpg"),
            ]
        );
        // Beside the raw, the infix goes after the name.
        let beside: Vec<PathBuf> =
            named_of(&set[..2], None, None, Format::Jpeg, OnExists::Increment)
                .into_iter()
                .map(|(p, _)| p)
                .collect();
        assert_eq!(
            beside,
            vec![
                Path::new("a").join("IMG_0001.greycard.jpg"),
                Path::new("a").join("IMG_0001-Warm.greycard.jpg"),
            ]
        );
        // Two versions of one name are told apart as two files of one
        // name are, by the policy's number.
        let twins = vec![
            (PathBuf::from("a/IMG_0001.CR3"), Some("Warm".to_string())),
            (PathBuf::from("a/IMG_0001.CR3"), Some("Warm".to_string())),
        ];
        let got: Vec<PathBuf> = named_of(
            &twins,
            Some(folder),
            None,
            Format::Jpeg,
            OnExists::Increment,
        )
        .into_iter()
        .map(|(p, _)| p)
        .collect();
        assert_eq!(
            got,
            vec![
                folder.join("IMG_0001-Warm.jpg"),
                folder.join("IMG_0001-Warm-1.jpg")
            ]
        );
        // A version named "1" takes the very name Increment would give
        // the original; every name is taken before any is numbered, so
        // the original goes to -2.
        let one = vec![
            (PathBuf::from("a/IMG_0001.CR3"), Some("1".to_string())),
            (PathBuf::from("a/IMG_0001.CR3"), None),
            (PathBuf::from("a/IMG_0001.jpg"), None),
        ];
        let got: Vec<PathBuf> =
            named_of(&one, Some(folder), None, Format::Jpeg, OnExists::Increment)
                .into_iter()
                .map(|(p, _)| p)
                .collect();
        assert_eq!(
            got,
            vec![
                folder.join("IMG_0001-1.jpg"),
                folder.join("IMG_0001.jpg"),
                folder.join("IMG_0001-2.jpg"),
            ]
        );
    }

    /// A set's lines name a version's frame by the file's stem and the
    /// version's name, the file's own by its name.
    #[test]
    fn a_set_s_line_names_a_version_s_frame() {
        let source = PathBuf::from("/shoot/IMG_0001.CR3");
        assert_eq!(label_of(&source, None), "IMG_0001.CR3");
        let warm = Version {
            id: "ab".repeat(8),
            name: "Warm".into(),
        };
        assert_eq!(label_of(&source, Some(&warm)), "IMG_0001 (Warm)");
    }
}
