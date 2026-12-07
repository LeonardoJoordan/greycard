//! The export's focus review (§775), and the job's two extra
//! destinations: the rated frames copied into `destaque`, and the
//! unfocused ones written into `desfocadas` instead of with the rest.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use greycard_ai::Rgb8;
use greycard_ai::people::People;
use greycard_ai::sky::Sky;
use greycard_core::{color, image::WorkingImage, output::OnExists, sharpness};

pub(crate) const HIGHLIGHTS: &str = "destaque";
pub(crate) const FOCUS_REVIEW: &str = "desfocadas";

/// The strictness a review takes unless asked otherwise: the one the
/// rule was fitted at (§775).
pub const DEFAULT_STRICTNESS: u8 = 50;

pub(crate) struct Selection {
    focus: Option<Focus>,
    copy_highlights: bool,
    root: PathBuf,
    rated: HashSet<PathBuf>,
    /// Frames rated here at some point, whatever their stars now: the
    /// camera's rating no longer speaks for them.
    rated_here: HashSet<PathBuf>,
    /// Whether the camera rated each frame asked about, read once.
    camera: Mutex<HashMap<PathBuf, bool>>,
    highlights: AtomicUsize,
    reviews: AtomicUsize,
    errors: Mutex<Vec<String>>,
}

/// A focus review: how strict, and the people model, loaded at the
/// first frame read and kept for the job (or the reason it would not
/// load, so it is tried once).
struct Focus {
    strictness: u8,
    model: Mutex<Option<Result<Sky, String>>>,
}

impl Selection {
    /// `rated`, the frames with stars here; `rated_here`, those rated
    /// here at all. Any other frame is rated as its camera rated it, in
    /// the JPEG's own XMP, since a camera's stars are only ever read
    /// for a frame this export copies or reviews. `focus`, the review's
    /// strictness, nought to a hundred, when the job reviews focus.
    pub(crate) fn new(
        root: PathBuf,
        rated: Vec<PathBuf>,
        rated_here: Vec<PathBuf>,
        copy_highlights: bool,
        focus: Option<u8>,
    ) -> Option<Self> {
        (focus.is_some() || copy_highlights).then(|| Self {
            focus: focus.map(|strictness| Focus {
                strictness: strictness.min(100),
                model: Mutex::default(),
            }),
            copy_highlights,
            root,
            rated: rated.into_iter().collect(),
            rated_here: rated_here.into_iter().collect(),
            camera: Mutex::default(),
            highlights: AtomicUsize::new(0),
            reviews: AtomicUsize::new(0),
            errors: Mutex::default(),
        })
    }

    pub(crate) fn reviews_focus(&self) -> bool {
        self.focus.is_some()
    }

    /// Whether `source`, read as `reading`, is written into the focus
    /// review rather than with the rest: unfocused at the job's
    /// strictness, and without stars.
    pub(crate) fn review(&self, source: &Path, reading: &Reading) -> bool {
        self.focus
            .as_ref()
            .is_some_and(|focus| reading.unfocused(focus.strictness))
            && !self.is_rated(source)
    }

    /// `image`, the frame's develop, turned as it is shown, read for the
    /// review: its people found and each one's focus measured. None
    /// where the job reviews no focus, or the people model will not
    /// run: the frame then goes out with the rest.
    pub(crate) fn read_focus(&self, image: &WorkingImage) -> Option<Reading> {
        use crate::export_diagnostics::span;
        let focus = self.focus.as_ref()?;
        let input = span("focus_people_input", None);
        let boxed = greycard_ai::sky::letterbox(&model_picture(image));
        let content = (boxed.width, boxed.height);
        drop(input);
        let logits = {
            let _waiting = span("focus_people_model", None);
            let mut model = focus.model.lock().expect("focus review model");
            match model.get_or_insert_with(load_people) {
                Ok(session) => session.logits(boxed.planes),
                Err(_) => return None,
            }
        };
        match logits {
            Ok(logits) => {
                let _measure = span("focus_measure", None);
                Some(Reading::of(
                    image,
                    &greycard_ai::people::people(&logits, content),
                    sharp_at(focus.strictness),
                ))
            }
            Err(e) => {
                tracing::warn!("export focus review: the people model failed on a frame: {e}");
                None
            }
        }
    }

    /// Whether `source` has stars: its own here, or, never rated here,
    /// the camera's.
    fn is_rated(&self, source: &Path) -> bool {
        if self.rated.contains(source) {
            return true;
        }
        if self.rated_here.contains(source) {
            return false;
        }
        if let Some(&rated) = self.camera.lock().expect("camera ratings").get(source) {
            return rated;
        }
        let rated = greycard_edit_io::xmp::embedded_rating(source).is_some_and(|stars| stars >= 1);
        self.camera
            .lock()
            .expect("camera ratings")
            .insert(source.to_path_buf(), rated);
        rated
    }

    pub(crate) fn reserve_review(&self, path: &Path) -> anyhow::Result<PathBuf> {
        self.reserve(FOCUS_REVIEW, path).map(|(path, _)| path)
    }

    pub(crate) fn record_review(&self) {
        self.reviews.fetch_add(1, Relaxed);
    }

    pub(crate) fn copy_highlight(&self, source: &Path, written: &Path) {
        if !self.copy_highlights || !self.is_rated(source) {
            return;
        }
        let result = (|| -> anyhow::Result<()> {
            let mut input = File::open(written)?;
            let (path, mut copy) = self.reserve(HIGHLIGHTS, written)?;
            if let Err(error) = std::io::copy(&mut input, &mut copy) {
                drop(copy);
                let _ = fs::remove_file(&path);
                return Err(error.into());
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.highlights.fetch_add(1, Relaxed);
            }
            Err(error) => self.record_error(HIGHLIGHTS, written, &error),
        }
    }

    fn reserve(&self, folder: &str, file: &Path) -> anyhow::Result<(PathBuf, File)> {
        let folder = self.root.join(folder);
        crate::export_job::create_folder(&folder)?;
        let name = file
            .file_name()
            .ok_or_else(|| anyhow::anyhow!("missing export name"))?;
        let asked = folder.join(name);
        loop {
            let chosen = OnExists::Increment.resolve(&asked);
            let path = chosen
                .path()
                .ok_or_else(|| anyhow::anyhow!("no free name in {}", folder.display()))?;
            match File::create_new(path) {
                Ok(file) => return Ok((path.to_owned(), file)),
                Err(e)
                    if e.kind() == std::io::ErrorKind::AlreadyExists
                        && fs::symlink_metadata(path)
                            .is_ok_and(|m| m.is_symlink() && !path.exists()) =>
                {
                    anyhow::bail!("destination {} is a broken link", path.display());
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }

    pub(crate) fn record_error(&self, folder: &str, path: &Path, error: &anyhow::Error) {
        let message = format!("{} → {folder}: {error:#}", path.display());
        tracing::warn!("export: {message}");
        self.errors
            .lock()
            .expect("export organization errors")
            .push(message);
    }

    pub(crate) fn summary(&self) -> (usize, usize, Vec<String>) {
        (
            self.highlights.load(Relaxed),
            self.reviews.load(Relaxed),
            self.errors
                .lock()
                .expect("export organization errors")
                .clone(),
        )
    }
}

/// The people model, on the providers the export's Subject runs on.
fn load_people() -> Result<Sky, String> {
    let loaded = greycard_ai::store::Store::user()
        .map_err(|e| e.to_string())
        .and_then(|store| {
            Sky::load(&store, &crate::ai::export_providers()).map_err(|e| e.to_string())
        });
    match &loaded {
        Ok(session) => tracing::info!(
            "export focus review: people model on {}",
            session.provider().name()
        ),
        Err(e) => tracing::warn!(
            "export focus review: the people model would not load, so no frame is reviewed: {e}"
        ),
    }
    loaded
}

/// The long edge the focus is measured at: a whole factor down, so a
/// frame of 24 megapixels and one of 6 are read at about one scale
/// (the rule was fitted on 3024 by 2016 read at half, §775), and a high
/// ISO's grain is averaged down.
const MEASURE_EDGE: usize = 1512;

/// The people measured, the largest first.
const MEASURED_PEOPLE: usize = 8;

/// The share of the picture the largest person must cover for the frame
/// to have a subject; under it (a start line's crowd, a street from
/// above) it has none.
const MAIN_SHARE: f32 = 0.01;

/// The share of the picture a person must cover to weigh in the rescue
/// of a frame whose largest is soft, on either side; a smaller one is
/// not measured.
const COUNTED_SHARE: f32 = 0.005;

/// How much of the picture the clearly sharp people must cover, against
/// the soft ones, to stand for a frame whose largest is soft: a runner
/// behind clear of the one blurred in front, not one small sharp face in
/// a blurred crowd.
const RESCUE_SHARE: f32 = 0.15;

/// The focus the largest person must read for the frame to be in
/// focus: this plus [`SHARP_PER_POINT`] for each point of strictness
/// (54 at 50, the middle of the gap the samples left between the soft
/// largest and the sharp, §775).
const SHARP_AT_NOUGHT: f32 = 34.0;
const SHARP_PER_POINT: f32 = 0.4;

/// How much sharper than that another person must read to count as
/// clearly sharp in the rescue: a runner behind, clear past the one
/// blurred in front.
const RESCUE_ABOVE: f32 = 15.0;

/// The focus the largest person must read at `strictness`.
fn sharp_at(strictness: u8) -> f32 {
    SHARP_AT_NOUGHT + SHARP_PER_POINT * f32::from(strictness.min(100))
}

/// The sRGB encoding, linear nought to one in, eight-bit levels out,
/// by a table: the review encodes a few million values a frame, and
/// the curve's power is most of their cost.
fn encoded(linear: f32) -> f32 {
    const STEPS: usize = 16384;
    static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        (0..STEPS)
            .map(|i| color::srgb_encode(i as f32 / (STEPS - 1) as f32) * 255.0)
            .collect()
    });
    table[(linear.clamp(0.0, 1.0) * (STEPS - 1) as f32).round() as usize]
}

/// `image` encoded to eight bits for the people model: a whole factor
/// down to the model's square or a little over (its letterbox takes
/// the rest), each block read at its middle two by two.
fn model_picture(image: &WorkingImage) -> Rgb8 {
    let f = (image.width.max(image.height) / greycard_ai::sky::SIZE).max(1);
    let (w, h) = ((image.width / f).max(1), (image.height / f).max(1));
    let take = f.min(2);
    let skip = (f - take) / 2;
    let n = (take * take) as f32;
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0.0f32; 3];
            for yy in y * f + skip..(y * f + skip + take).min(image.height) {
                let row = &image.data[yy * image.width * 3..(yy + 1) * image.width * 3];
                for xx in x * f + skip..(x * f + skip + take).min(image.width) {
                    for c in 0..3 {
                        sum[c] += row[xx * 3 + c];
                    }
                }
            }
            for v in sum {
                data.push(encoded(v / n).round() as u8);
            }
        }
    }
    Rgb8::new(w, h, data)
}

/// One person of a reading: the share of the picture they cover, and
/// their focus, nought to a hundred (none where no tile of them reads:
/// a blur so deep it leaves nothing but flat tiles).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Seen {
    pub(crate) share: f32,
    pub(crate) focus: Option<f32>,
}

/// A frame's people, the largest first, as the review reads them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Reading {
    pub(crate) people: Vec<Seen>,
}

impl Reading {
    /// The focus of each of `people` over `image` of [`COUNTED_SHARE`]
    /// or more, the largest first: the luma at [`MEASURE_EDGE`], each
    /// person's cells brought to it, and [`sharpness::region_focus`]
    /// over them. A largest reading `sharp` or over decides the frame
    /// alone, so the rest are not measured.
    fn of(image: &WorkingImage, people: &People, sharp: f32) -> Self {
        let f =
            ((image.width.max(image.height) as f32 / MEASURE_EDGE as f32).round() as usize).max(1);
        let (w, h) = (image.width / f, image.height / f);
        let measured = people
            .persons
            .iter()
            .take(MEASURED_PEOPLE)
            .filter(|p| p.share >= COUNTED_SHARE);
        let tiny = w < sharpness::REGION_TILE || h < sharpness::REGION_TILE || people.width == 0;
        if tiny {
            return Self {
                people: measured
                    .map(|p| Seen {
                        share: p.share,
                        focus: None,
                    })
                    .collect(),
            };
        }
        // Each column and row of the luma's grid, on the people's.
        let columns: Vec<usize> = (0..w)
            .map(|x| (x * people.width / w).min(people.width - 1))
            .collect();
        let rows: Vec<usize> = (0..h)
            .map(|y| (y * people.height / h).min(people.height - 1))
            .collect();
        let mut luma = Luma::new(image, f, w, h);
        let mut seen = Vec::new();
        for person in measured {
            let focus =
                cell_bounds(&person.cells, people.width).and_then(|(cx0, cy0, cx1, cy1)| {
                    let x0 = columns.partition_point(|&c| c < cx0);
                    let x1 = columns.partition_point(|&c| c <= cx1).saturating_sub(1);
                    let y0 = rows.partition_point(|&c| c < cy0);
                    let y1 = rows.partition_point(|&c| c <= cy1).saturating_sub(1);
                    if x0 > x1 || y0 > y1 {
                        return None;
                    }
                    let mut inside = vec![false; w * h];
                    for y in y0..=y1 {
                        let cells = &person.cells[rows[y] * people.width..][..people.width];
                        for x in x0..=x1 {
                            inside[y * w + x] = cells[columns[x]];
                        }
                    }
                    luma.fill((x0, y0, x1, y1));
                    sharpness::region_focus(&luma.values, w, h, &inside)
                });
            let first = seen.is_empty();
            seen.push(Seen {
                share: person.share,
                focus,
            });
            if first && focus.is_some_and(|f| f >= sharp) {
                break;
            }
        }
        Self { people: seen }
    }

    /// Whether the frame is out of focus at `strictness`: no subject
    /// (no person, or the largest under [`MAIN_SHARE`]), or the largest
    /// soft and the people clearly sharp ([`RESCUE_ABOVE`]) covering
    /// less than [`RESCUE_SHARE`] of what the soft ones cover, each
    /// counted from [`COUNTED_SHARE`].
    pub(crate) fn unfocused(&self, strictness: u8) -> bool {
        let sharp = sharp_at(strictness);
        let Some(main) = self.people.first().filter(|p| p.share >= MAIN_SHARE) else {
            return true;
        };
        if main.focus.is_some_and(|f| f >= sharp) {
            return false;
        }
        let counted = || self.people.iter().filter(|p| p.share >= COUNTED_SHARE);
        let clear: f32 = counted()
            .filter(|p| p.focus.is_some_and(|f| f >= sharp + RESCUE_ABOVE))
            .map(|p| p.share)
            .sum();
        let soft: f32 = counted()
            .filter(|p| p.focus.is_none_or(|f| f < sharp))
            .map(|p| p.share)
            .sum();
        !(clear > 0.0 && clear >= RESCUE_SHARE * soft)
    }
}

/// The first and last column and row of the cells set, on a grid
/// `width` across.
fn cell_bounds(cells: &[bool], width: usize) -> Option<(usize, usize, usize, usize)> {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for (y, row) in cells.chunks(width).enumerate() {
        if let (Some(first), Some(last)) =
            (row.iter().position(|&v| v), row.iter().rposition(|&v| v))
        {
            x0 = x0.min(first);
            x1 = x1.max(last);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
    }
    (x0 <= x1).then_some((x0, y0, x1, y1))
}

/// The luma of a frame at the review's scale, eight-bit levels of the
/// encoded luminance averaged over `f` by `f`, made only where a person
/// is read (and a margin for the reblur) and only once: the rest stays
/// at nought, since nothing reads it.
struct Luma<'a> {
    image: &'a WorkingImage,
    f: usize,
    width: usize,
    height: usize,
    values: Vec<f32>,
    made: Vec<bool>,
}

impl<'a> Luma<'a> {
    fn new(image: &'a WorkingImage, f: usize, width: usize, height: usize) -> Self {
        Self {
            image,
            f,
            width,
            height,
            values: vec![0.0; width * height],
            made: vec![false; width * height],
        }
    }

    /// Make the luma over `bounds`, its first and last column and row,
    /// and the reblur's margin about them.
    fn fill(&mut self, (x0, y0, x1, y1): (usize, usize, usize, usize)) {
        let margin = sharpness::REBLUR_RADIUS * 2 + 2;
        let (x0, y0) = (x0.saturating_sub(margin), y0.saturating_sub(margin));
        let (x1, y1) = (
            (x1 + margin).min(self.width - 1),
            (y1 + margin).min(self.height - 1),
        );
        let (f, iw) = (self.f, self.image.width);
        let n = (f * f) as f32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let i = y * self.width + x;
                if self.made[i] {
                    continue;
                }
                let mut sum = 0.0f32;
                for yy in y * f..(y + 1) * f {
                    let row = &self.image.data[(yy * iw + x * f) * 3..(yy * iw + (x + 1) * f) * 3];
                    for p in row.as_chunks::<3>().0 {
                        sum += 0.2627 * p[0] + 0.6780 * p[1] + 0.0593 * p[2];
                    }
                }
                self.values[i] = encoded(sum / n);
                self.made[i] = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(share: f32, focus: Option<f32>) -> Seen {
        Seen { share, focus }
    }

    fn reading(people: &[Seen]) -> Reading {
        Reading {
            people: people.to_vec(),
        }
    }

    /// The rule on the cases it was fitted on (§775): at 50 the largest
    /// person must read 54, and the people reading 69 or more must cover
    /// 15 hundredths or more of what the soft ones cover to stand for it.
    #[test]
    fn the_largest_person_decides_unless_another_is_clearly_sharp() {
        let at = DEFAULT_STRICTNESS;
        // No one, or no one large enough: a street from above.
        assert!(reading(&[]).unfocused(at));
        assert!(reading(&[seen(0.007, Some(80.0)), seen(0.005, Some(80.0))]).unfocused(at));
        // The largest sharp.
        assert!(!reading(&[seen(0.2, Some(60.0))]).unfocused(at));
        // The largest soft, alone, or with others only a little sharper.
        assert!(reading(&[seen(0.2, Some(40.0))]).unfocused(at));
        assert!(reading(&[seen(0.2, Some(40.0)), seen(0.05, Some(62.0))]).unfocused(at));
        // The largest so soft nothing in it reads.
        assert!(reading(&[seen(0.3, None)]).unfocused(at));
        // A runner behind clearly sharp stands for the frame, but not
        // one too small to, and not one small sharp face in a blurred
        // crowd (A01_8452 of the samples).
        assert!(!reading(&[seen(0.07, Some(30.0)), seen(0.03, Some(71.0))]).unfocused(at));
        assert!(reading(&[seen(0.07, Some(30.0)), seen(0.004, Some(75.0))]).unfocused(at));
        assert!(
            reading(&[
                seen(0.18, Some(26.0)),
                seen(0.12, Some(32.0)),
                seen(0.095, Some(36.0)),
                seen(0.054, Some(38.0)),
                seen(0.025, Some(71.0)),
            ])
            .unfocused(at)
        );
        // Two small runners behind, together enough (A01_8761).
        assert!(
            !reading(&[
                seen(0.061, Some(33.0)),
                seen(0.019, Some(57.0)),
                seen(0.009, Some(74.0)),
                seen(0.007, Some(69.0)),
            ])
            .unfocused(at)
        );
    }

    /// Strictness moves the line: at nought only a deep blur goes, at a
    /// hundred a frame must be crisp to stay.
    #[test]
    fn the_strictness_moves_the_line() {
        let soft = reading(&[seen(0.2, Some(45.0))]);
        assert!(!soft.unfocused(0));
        assert!(soft.unfocused(50));
        let crisp = reading(&[seen(0.2, Some(70.0))]);
        assert!(!crisp.unfocused(50));
        assert!(crisp.unfocused(100));
        let edge = reading(&[seen(0.2, Some(74.5))]);
        assert_eq!(
            edge.unfocused(255),
            edge.unfocused(100),
            "held to a hundred"
        );
        assert!(!edge.unfocused(255));
    }

    /// A frame with stars, here or the camera's, is never reviewed;
    /// a job reviewing no focus reviews nothing.
    #[test]
    fn stars_keep_a_frame_with_the_rest() {
        let rated = PathBuf::from("/photos/A01_0004.jpg");
        let soft = reading(&[seen(0.2, Some(20.0))]);
        let selection = Selection::new(
            "/job".into(),
            vec![rated.clone()],
            vec![PathBuf::from("/photos/A01_0001.jpg")],
            false,
            Some(DEFAULT_STRICTNESS),
        )
        .unwrap();
        assert!(selection.reviews_focus());
        assert!(selection.review(Path::new("/photos/A01_0001.jpg"), &soft));
        assert!(!selection.review(&rated, &soft));
        let highlights = Selection::new("/job".into(), Vec::new(), Vec::new(), true, None).unwrap();
        assert!(!highlights.reviews_focus());
        assert!(!highlights.review(Path::new("/photos/A01_0001.jpg"), &soft));
        assert!(highlights.read_focus(&WorkingImage::new(64, 64)).is_none());
    }

    /// Each person is measured on the develop, apart: a sharp one on the
    /// left reads well over a blurred one on the right, the light about
    /// them nothing.
    #[test]
    fn each_person_is_measured_apart_on_the_develop() {
        let (w, h) = (1024, 768);
        let block = |x: usize, y: usize| {
            let hash = ((x / 6) as u32).wrapping_mul(73_856_093)
                ^ ((y / 6) as u32).wrapping_mul(19_349_663);
            0.02 + (hash.wrapping_mul(2_654_435_761) >> 24) as f32 / 255.0 * 0.6
        };
        let sharp: Vec<f32> = (0..w * h).map(|i| block(i % w, i / w)).collect();
        let soft = sharpness::box_blur(&sharpness::box_blur(&sharp, w, h, 3), w, h, 3);
        let mut image = WorkingImage::new(w, h);
        for (i, p) in image.pixels_mut().enumerate() {
            p.fill(if i % w < w / 2 { sharp[i] } else { soft[i] });
        }
        // A grid of 64 by 48 cells: one person on the left half, a
        // smaller one on the right.
        let (gw, gh) = (64, 48);
        let cells = |x0: usize, x1: usize| -> Vec<bool> {
            (0..gw * gh)
                .map(|i| (x0..x1).contains(&(i % gw)) && (8..40).contains(&(i / gw)))
                .collect()
        };
        let people = People {
            width: gw,
            height: gh,
            persons: vec![
                greycard_ai::people::Person {
                    cells: cells(6, 26),
                    share: (20 * 32) as f32 / (gw * gh) as f32,
                },
                greycard_ai::people::Person {
                    cells: cells(40, 56),
                    share: (16 * 32) as f32 / (gw * gh) as f32,
                },
            ],
        };
        // The sharp largest decides alone: the other is not measured.
        assert_eq!(Reading::of(&image, &people, 53.0).people.len(), 1);
        let read = Reading::of(&image, &people, f32::INFINITY);
        assert_eq!(read.people.len(), 2);
        assert_eq!(read.people[0].share, people.persons[0].share);
        let (left, right) = (read.people[0].focus.unwrap(), read.people[1].focus.unwrap());
        assert!(left > 70.0, "left {left}");
        assert!(right < left - 25.0, "left {left} right {right}");
        assert!(!read.unfocused(DEFAULT_STRICTNESS));
        let swapped = Reading {
            people: vec![read.people[1], read.people[0]],
        };
        // The sharp one is behind now, and clearly sharper: it stands.
        assert!(!swapped.unfocused(DEFAULT_STRICTNESS));
    }

    #[test]
    fn copies_of_rated_exports_are_exact_and_keep_existing_names_safe() {
        let root = crate::testing::scratch_dir("export-highlight-copies");
        let source = root.join("source.jpg");
        let written = root.join("output.jpg");
        fs::write(&written, b"encoded bytes").unwrap();
        let ungrouped = Selection::new(
            root.clone(),
            vec![source.clone()],
            Vec::new(),
            false,
            Some(DEFAULT_STRICTNESS),
        )
        .unwrap();
        ungrouped.copy_highlight(&source, &written);
        assert!(!root.join(HIGHLIGHTS).exists());
        let selection =
            Selection::new(root.clone(), vec![source.clone()], Vec::new(), true, None).unwrap();
        selection.copy_highlight(Path::new("unrated.jpg"), &written);
        assert!(!root.join(HIGHLIGHTS).exists());
        selection.copy_highlight(&source, &written);
        let copy = root.join(HIGHLIGHTS).join("output.jpg");
        assert_eq!(fs::read(&copy).unwrap(), b"encoded bytes");
        fs::write(&written, b"new export").unwrap();
        selection.copy_highlight(&source, &written);
        assert_eq!(fs::read(copy).unwrap(), b"encoded bytes");
        assert_eq!(
            fs::read(root.join(HIGHLIGHTS).join("output-1.jpg")).unwrap(),
            b"new export"
        );
        assert_eq!(selection.summary(), (2, 0, Vec::new()));
        crate::testing::remove_dir_retry(&root);
    }

    /// A frame the camera rated, never rated here, is copied with the
    /// highlights; once rated here, even at no stars, it is not, since
    /// the stars here are the truth from then on.
    #[test]
    fn a_cameras_stars_count_until_the_frame_is_rated_here() {
        let root = crate::testing::scratch_dir("export-camera-stars");
        let jpeg = |stars: u8| {
            let head = [
                &[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10][..],
                b"JFIF\0\x01\x02\0\0\x01\0\x01\0\0",
                &[0xFF, 0xDA, 0x00, 0x02, 0xFF, 0xD9],
            ]
            .concat();
            greycard_core::exif::with_packet(head, |_| {
                format!(
                    "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF \
                     xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
                     <rdf:Description rdf:about=\"\" xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\">\
                     <xmp:Rating>{stars}</xmp:Rating></rdf:Description></rdf:RDF></x:xmpmeta>"
                )
            })
        };
        let starred = root.join("A01_0001.JPG");
        let plain = root.join("A01_0002.JPG");
        let unrated_here = root.join("A01_0003.JPG");
        fs::write(&starred, jpeg(1)).unwrap();
        fs::write(&plain, jpeg(0)).unwrap();
        fs::write(&unrated_here, jpeg(2)).unwrap();
        let written = root.join("output.jpg");
        fs::write(&written, b"encoded bytes").unwrap();

        let selection = Selection::new(
            root.clone(),
            Vec::new(),
            vec![unrated_here.clone()],
            true,
            None,
        )
        .unwrap();
        selection.copy_highlight(&plain, &written);
        selection.copy_highlight(&unrated_here, &written);
        assert!(!root.join(HIGHLIGHTS).exists());
        selection.copy_highlight(&starred, &written);
        assert_eq!(
            fs::read(root.join(HIGHLIGHTS).join("output.jpg")).unwrap(),
            b"encoded bytes"
        );
        assert_eq!(selection.summary(), (1, 0, Vec::new()));
        crate::testing::remove_dir_retry(&root);
    }
}
