//! Subject sharpness from the existing export mask, and the job's two extra destinations.

use std::collections::{HashSet, VecDeque};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use chrono::NaiveDateTime;
use greycard_core::{decode::RawMetadata, image::WorkingImage, output::OnExists, sharpness};
use greycard_edit::brush::Raster;

pub(crate) const HIGHLIGHTS: &str = "destaque";
pub(crate) const FOCUS_REVIEW: &str = "Revisar foco";

pub(crate) struct Selection {
    pub(crate) focus: bool,
    copy_highlights: bool,
    root: PathBuf,
    rated: HashSet<PathBuf>,
    recent: Mutex<VecDeque<(PathBuf, Reading)>>,
    highlights: AtomicUsize,
    reviews: AtomicUsize,
    errors: Mutex<Vec<String>>,
}

impl Selection {
    pub(crate) fn new(
        root: PathBuf,
        rated: Vec<PathBuf>,
        copy_highlights: bool,
        focus: bool,
    ) -> Option<Self> {
        (focus || (copy_highlights && !rated.is_empty())).then(|| Self {
            focus,
            copy_highlights,
            root,
            rated: rated.into_iter().collect(),
            recent: Mutex::default(),
            highlights: AtomicUsize::new(0),
            reviews: AtomicUsize::new(0),
            errors: Mutex::default(),
        })
    }

    pub(crate) fn review(&self, source: &Path, reading: Reading) -> bool {
        // The writer sees frames in order. Keep only nearby, similar-sized
        // observations from the same source folder and game.
        let group = source
            .parent()
            .unwrap_or(Path::new(""))
            .join(crate::export_job::game_code(source).unwrap_or_default());
        let mut recent = self.recent.lock().expect("recent focus readings");
        let markedly_softer = recent
            .iter()
            .any(|(key, earlier)| key == &group && reading.markedly_softer_than(earlier));
        recent.push_back((group, reading));
        if recent.len() > 8 {
            recent.pop_front();
        }
        markedly_softer && !self.rated.contains(source)
    }

    pub(crate) fn reserve_review(&self, path: &Path) -> anyhow::Result<PathBuf> {
        self.reserve(FOCUS_REVIEW, path).map(|(path, _)| path)
    }

    pub(crate) fn record_review(&self) {
        self.reviews.fetch_add(1, Relaxed);
    }

    pub(crate) fn copy_highlight(&self, source: &Path, written: &Path) {
        if !self.copy_highlights || !self.rated.contains(source) {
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

#[derive(Debug, Clone, Copy)]
pub(crate) struct Reading {
    taken: i64,
    body: f32,
    around: f32,
    center: (usize, usize),
    size: (usize, usize),
    stride: usize,
}

impl Reading {
    fn markedly_softer_than(&self, earlier: &Self) -> bool {
        let similar = |a: usize, b: usize| a.min(b) * 3 >= a.max(b) * 2;
        self.taken.abs_diff(earlier.taken) <= 2
            && self.stride == earlier.stride
            && similar(self.size.0, earlier.size.0)
            && similar(self.size.1, earlier.size.1)
            && self.center.0.abs_diff(earlier.center.0) <= self.size.0 / 2
            && self.center.1.abs_diff(earlier.center.1) <= self.size.1 / 2
            // Energy is squared. Require a large loss both from the
            // nearby subject and from the background in this frame.
            && self.body < earlier.body * 0.30
            && earlier.body > earlier.around * 0.60
            && self.body < self.around * 0.35
            && self.around >= 0.001
    }
}

pub(crate) fn read_focus(
    image: &WorkingImage,
    raster: &Raster,
    inverted: bool,
    metadata: &RawMetadata,
) -> Option<Reading> {
    let date = metadata
        .exif
        .date_time_original
        .as_deref()
        .or(metadata.exif.create_date.as_deref())?;
    let taken = NaiveDateTime::parse_from_str(date.get(..19)?, "%Y:%m:%d %H:%M:%S")
        .ok()?
        .and_utc()
        .timestamp();
    measure(image, raster, inverted, taken)
}

fn measure(image: &WorkingImage, raster: &Raster, inverted: bool, taken: i64) -> Option<Reading> {
    const GRID: usize = 40;
    const MAX_EDGE: usize = 640;
    if image.width < 120 || image.height < 120 || raster.data().is_empty() {
        return None;
    }
    let mask = |x: usize, y: usize| {
        let mx = x * raster.width / image.width;
        let my = y * raster.height / image.height;
        let value = raster.data()[my * raster.width + mx];
        if inverted { 255 - value } else { value }
    };
    let (mut left, mut top, mut right, mut bottom) = (image.width, image.height, 0, 0);
    for gy in 0..GRID {
        let y = (2 * gy + 1) * image.height / (2 * GRID);
        for gx in 0..GRID {
            let x = (2 * gx + 1) * image.width / (2 * GRID);
            if mask(x, y) >= 225 {
                left = left.min(x);
                right = right.max(x);
                top = top.min(y);
                bottom = bottom.max(y);
            }
        }
    }
    let size = (right.checked_sub(left)?, bottom.checked_sub(top)?);
    if size.0 < 100 || size.1 < 120 {
        return None;
    }
    let center = (left + size.0 / 2, top + size.1 / 2);
    let (px, py) = (size.0 / 6, size.1 / 6);
    left = left.saturating_sub(px);
    top = top.saturating_sub(py);
    right = (right + px).min(image.width - 1);
    bottom = (bottom + py).min(image.height - 1);
    let stride = (right - left + 1)
        .max(bottom - top + 1)
        .div_ceil(MAX_EDGE)
        .max(image.width.max(image.height).div_ceil(1536));
    let (width, height) = ((right - left) / stride + 1, (bottom - top) / stride + 1);
    if width < 9 || height < 9 {
        return None;
    }
    let mut log = Vec::with_capacity(width * height);
    let mut labels = Vec::with_capacity(width * height);
    for row in 0..height {
        for col in 0..width {
            let (x, y) = (left + col * stride, top + row * stride);
            let [r, g, b] = image.pixel(x, y);
            let luminance = 0.2627 * r + 0.6780 * g + 0.0593 * b;
            log.push((luminance.max(0.0) + 0.03125).log2());
            labels.push(match mask(x, y) {
                225..=255 => 1,
                0..=30 => 2,
                _ => 0,
            });
        }
    }
    let energy = sharpness::of_plane(&log, width, height, 1);
    let (mut body, mut around) = (Vec::new(), Vec::new());
    for y in 2..height - 2 {
        for x in 2..width - 2 {
            let i = y * width + x;
            let label = labels[i];
            // Ignore the outline, which can be sharp even when the
            // player's face and clothing are soft.
            if label == 0
                || [i - 2, i + 2, i - 2 * width, i + 2 * width]
                    .into_iter()
                    .any(|p| labels[p] != label)
            {
                continue;
            }
            if label == 1 {
                body.push(energy[i]);
            } else {
                around.push(energy[i]);
            }
        }
    }
    let level = |values: &mut [f32]| {
        let n = values.len();
        (n >= 1024).then(|| {
            *values
                .select_nth_unstable_by((n - 1) * 95 / 100, f32::total_cmp)
                .1
        })
    };
    Some(Reading {
        taken,
        body: level(&mut body)?,
        around: level(&mut around)?,
        center,
        size,
        stride,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_soft_body_with_a_sharp_background_is_flagged_in_its_own_burst() {
        let edge = 512;
        let mut sharp = WorkingImage::new(edge, edge);
        let mut soft = WorkingImage::new(edge, edge);
        let mut mask = vec![0; edge * edge];
        for (i, (sharp, soft)) in sharp.pixels_mut().zip(soft.pixels_mut()).enumerate() {
            let (x, y) = (i % edge, i / edge);
            let body = (110..390).contains(&x) && (90..450).contains(&y);
            let level = if (x / 10 + y / 10).is_multiple_of(2) {
                0.12
            } else {
                0.55
            };
            sharp.fill(level);
            soft.fill(if body { 0.29 } else { level });
            mask[i] = if body { 255 } else { 0 };
        }
        let raster = Raster::from_data(1.0, edge, mask);
        let sharp = measure(&sharp, &raster, false, 40).unwrap();
        let soft = measure(&soft, &raster, false, 41).unwrap();

        let rated = PathBuf::from("/photos/A01_0004.jpg");
        let selection = Selection::new("/job".into(), vec![rated.clone()], false, true).unwrap();
        assert!(!selection.review(Path::new("/photos/A01_0001.jpg"), sharp));
        assert!(!selection.review(Path::new("/photos/B01_0002.jpg"), soft));
        assert!(selection.review(Path::new("/photos/A01_0003.jpg"), soft));
        assert!(!selection.review(&rated, soft));
        assert!(!selection.review(
            Path::new("/photos/A01_0005.jpg"),
            Reading { taken: 60, ..soft },
        ));
    }

    #[test]
    fn copies_of_rated_exports_are_exact_and_keep_existing_names_safe() {
        let root = crate::testing::scratch_dir("export-highlight-copies");
        let source = root.join("source.jpg");
        let written = root.join("output.jpg");
        fs::write(&written, b"encoded bytes").unwrap();
        let ungrouped = Selection::new(root.clone(), vec![source.clone()], false, true).unwrap();
        ungrouped.copy_highlight(&source, &written);
        assert!(!root.join(HIGHLIGHTS).exists());
        let selection = Selection::new(root.clone(), vec![source.clone()], true, false).unwrap();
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
}
