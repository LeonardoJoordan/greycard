//! Exposure decisions for an export job, made before the file's finish.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use chrono::NaiveDateTime;
use greycard_core::{color::srgb_decode, image::WorkingImage};
use greycard_edit::{Edit, brush::Raster};
use greycard_render::finish::Source;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::queue;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Off,
    BrightSubject,
    Uniforms,
}

const GRID: usize = 32;
const SAMPLES: usize = GRID * GRID;
const SUBJECT_GRID: usize = 64;
const MIN_SUBJECT: usize = 32;
const MIN_BACKGROUND: usize = 48;
const MAX_NEIGHBORS: usize = 8;
const MAX_SECONDS: i64 = 15;

static LINEAR: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| srgb_decode(i as f32 / 255.0)));

struct Preview {
    frame: usize,
    taken: i64,
    gain: f32,
    camera: (String, String),
    aspect: f32,
    rgb: [[u8; 3]; SAMPLES],
}

impl Preview {
    fn read(frame: usize, item: &queue::Frame) -> Option<Self> {
        if !item
            .source
            .extension()?
            .to_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("jpeg") || s.eq_ignore_ascii_case("jpg"))
        {
            return None;
        }
        let exif = greycard_core::picture::probe_path(&item.source).ok()?;
        let taken = NaiveDateTime::parse_from_str(exif.taken.as_ref()?, "%Y:%m:%d %H:%M:%S")
            .ok()?
            .and_utc()
            .timestamp();
        let gain = (f64::from(exif.iso?) * exif.exposure_time? / exif.fnumber?.powi(2)).log2();
        if !gain.is_finite() || exif.model.is_empty() {
            return None;
        }
        let mut image = image::open(&item.source).ok()?;
        let orientation = exif.orientation.turned(i32::from(item.turn % 4));
        image.apply_orientation(image::metadata::Orientation::from_exif(
            orientation.to_exif() as u8,
        )?);
        let (width, height) = (image.width() as usize, image.height() as usize);
        let aspect = height as f32 / width as f32;
        use image::GenericImageView;
        let rgb = std::array::from_fn(|i| {
            let (x, y) = grid_pixel(i, GRID, width, height);
            let [r, g, b, _] = image.get_pixel(x as u32, y as u32).0;
            [r, g, b]
        });
        Some(Self {
            frame,
            taken,
            gain: gain as f32,
            camera: (exif.make, exif.model),
            aspect,
            rgb,
        })
    }
}

pub(crate) struct Batch {
    mode: Mode,
    previews: Vec<Preview>,
    ranks: Vec<Option<usize>>,
    review: AtomicUsize,
}

#[derive(Clone, Copy)]
pub(crate) struct Frame<'a> {
    pub batch: &'a Batch,
    pub index: usize,
}

impl Batch {
    pub(crate) fn prepare(
        mode: Mode,
        frames: &[queue::Frame],
        cancel_requested: &(impl Fn() -> bool + Sync),
    ) -> Option<Self> {
        if mode == Mode::Off {
            return None;
        }
        let (mut previews, mut ranks) = (Vec::new(), Vec::new());
        if mode == Mode::Uniforms && frames.len() > 1 {
            let started = std::time::Instant::now();
            // Read a bounded number of JPEGs at a time. Keep just the grid.
            let chunk = frames.len().div_ceil(4);
            previews = frames
                .par_chunks(chunk)
                .enumerate()
                .flat_map_iter(|(group, frames)| {
                    frames
                        .iter()
                        .enumerate()
                        .take_while(move |_| !cancel_requested())
                        .filter_map(move |(i, item)| Preview::read(group * chunk + i, item))
                })
                .collect();
            previews.sort_unstable_by_key(|item| (item.taken, item.frame));
            ranks.resize(frames.len(), None);
            for (rank, item) in previews.iter().enumerate() {
                ranks[item.frame] = Some(rank);
            }
            tracing::info!(
                "automatic exposure: {} comparable JPEG previews read in {:.2} s",
                previews.len(),
                started.elapsed().as_secs_f64()
            );
        }
        Some(Self {
            mode,
            previews,
            ranks,
            review: AtomicUsize::new(0),
        })
    }

    pub(crate) fn record_review(&self) {
        self.review.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn review_count(&self) -> usize {
        self.review.load(Ordering::Relaxed)
    }

    fn neighboring_delta(&self, index: usize, background: &[usize]) -> Option<f32> {
        let rank = (*self.ranks.get(index)?)?;
        let frame = &self.previews[rank];
        let nearby = &self.previews[rank.saturating_sub(MAX_NEIGHBORS)
            ..(rank + MAX_NEIGHBORS + 1).min(self.previews.len())];
        let mut shifts: Vec<_> = nearby
            .iter()
            .filter(|other| {
                other.frame != index && frame.taken.abs_diff(other.taken) <= MAX_SECONDS as u64
            })
            .filter_map(|other| background_delta(frame, other, background))
            .collect();
        if shifts.is_empty() {
            return None;
        }
        // Include the frame itself so a pair converges on a common level.
        shifts.push(0.0);
        Some(median(&mut shifts))
    }

    pub(crate) fn decide(
        &self,
        index: usize,
        image: &WorkingImage,
        edit: &Edit,
        kind: Source,
        raster: &Raster,
        inverted: bool,
    ) -> Decision {
        // Sample the global look of the developed picture, with its
        // white balance and without the preset's local mask adjustments.
        let mut small = WorkingImage::new(SUBJECT_GRID, SUBJECT_GRID);
        for (i, rgb) in small.pixels_mut().enumerate() {
            let (x, y) = grid_pixel(i, SUBJECT_GRID, image.width, image.height);
            rgb.copy_from_slice(&image.pixel(x, y));
        }
        let preview = crate::ai::preview(&small, edit, kind);
        let mut foreground = Vec::new();
        let mut background = Vec::new();
        let mut background_levels = Vec::new();
        let foreground_at = |i: usize, grid: usize| {
            let u = ((i % grid) as f32 + 0.5) / grid as f32;
            let v = ((i / grid) as f32 + 0.5) / grid as f32;
            let value = raster.at(u, v * raster.aspect);
            if inverted { 1.0 - value } else { value }
        };
        for (i, rgb) in preview.data.as_chunks::<3>().0.iter().enumerate() {
            if foreground_at(i, SUBJECT_GRID) >= 0.85 {
                foreground.push(SubjectPixel::from(*rgb));
            }
        }
        let Some(subject) = Subject::of(&mut foreground) else {
            return Decision::Review;
        };
        if self.mode == Mode::Uniforms {
            for i in (0..SAMPLES).filter(|&i| foreground_at(i, GRID) <= 0.15) {
                background.push(i);
                let (x, y) = grid_pixel(i, GRID, SUBJECT_GRID, SUBJECT_GRID);
                let offset = 3 * (y * SUBJECT_GRID + x);
                let rgb = preview.data[offset..offset + 3]
                    .try_into()
                    .expect("an RGB sample");
                if let Some((level, _)) = comparable(rgb) {
                    background_levels.push(level);
                }
            }
        }
        decide(
            self.mode,
            subject,
            self.neighboring_delta(index, &background),
            &mut background_levels,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Decision {
    Keep,
    Adjust { stops: f32, review: bool },
    Review,
}

fn grid_pixel(i: usize, grid: usize, width: usize, height: usize) -> (usize, usize) {
    (
        (2 * (i % grid) + 1) * width / (2 * grid),
        (2 * (i / grid) + 1) * height / (2 * grid),
    )
}

fn linear(rgb: [u8; 3]) -> [f32; 3] {
    rgb.map(|channel| LINEAR[channel as usize])
}

fn luminance([r, g, b]: [f32; 3]) -> f32 {
    r * 0.2126 + g * 0.7152 + b * 0.0722
}

fn comparable(rgb: [u8; 3]) -> Option<(f32, [f32; 3])> {
    let linear = linear(rgb);
    let level = luminance(linear);
    if level < 0.025 || rgb.into_iter().any(|v| v >= 246) {
        return None;
    }
    let total = linear.into_iter().sum::<f32>();
    Some((level, linear.map(|v| v / total)))
}

/// A gain has to explain corresponding parts of the background and
/// agree with the change in capture settings. The two conditions rule
/// out many changes of view and cases where Auto ISO followed the light.
fn background_delta(frame: &Preview, other: &Preview, background: &[usize]) -> Option<f32> {
    if frame.camera != other.camera || (frame.aspect / other.aspect).ln().abs() > 0.05 {
        return None;
    }
    let mut shifts: Vec<_> = background
        .iter()
        .filter_map(|&i| {
            let (a, color_a) = comparable(frame.rgb[i])?;
            let (b, color_b) = comparable(other.rgb[i])?;
            let chroma = color_a
                .into_iter()
                .zip(color_b)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>();
            (chroma <= 0.14).then(|| (b / a).log2())
        })
        .collect();
    if shifts.len() < MIN_BACKGROUND || shifts.len() * 2 < background.len() {
        return None;
    }
    let agreement = quantile(&mut shifts, 0.75) - quantile(&mut shifts, 0.25);
    let shift = median(&mut shifts);
    let gain = other.gain - frame.gain;
    (agreement <= 0.38 && (shift - gain).abs() <= 0.4).then_some(shift)
}

fn quantile(values: &mut [f32], at: f32) -> f32 {
    values.sort_unstable_by(f32::total_cmp);
    values[((values.len() - 1) as f32 * at).round() as usize]
}

fn median(values: &mut [f32]) -> f32 {
    values.sort_unstable_by(f32::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
}

#[derive(Clone, Copy)]
struct SubjectPixel {
    light: f32,
    peak: f32,
    clipped: bool,
}

impl From<[u8; 3]> for SubjectPixel {
    fn from(rgb: [u8; 3]) -> Self {
        let color = linear(rgb);
        Self {
            light: luminance(color),
            peak: color.into_iter().fold(0.0, f32::max),
            clipped: rgb.into_iter().all(|v| v >= 250),
        }
    }
}

struct Subject {
    middle: f32,
    upper: f32,
    highlights: f32,
    intact_peak: f32,
    clipped: f32,
}

impl Subject {
    fn of(values: &mut [SubjectPixel]) -> Option<Self> {
        if values.len() < MIN_SUBJECT {
            return None;
        }
        values.sort_unstable_by(|a, b| a.light.total_cmp(&b.light));
        let at = |at: f32| values[((values.len() - 1) as f32 * at).round() as usize].light;
        let clipped = values.iter().filter(|p| p.clipped).count() as f32 / values.len() as f32;
        let mut peaks: Vec<_> = values
            .iter()
            .filter(|p| !p.clipped)
            .map(|p| p.peak)
            .collect();
        Some(Self {
            middle: at(0.50),
            upper: at(0.65),
            highlights: at(0.85),
            intact_peak: if peaks.is_empty() {
                1.0
            } else {
                quantile(&mut peaks, 0.95)
            },
            clipped,
        })
    }
}

fn decide(mode: Mode, subject: Subject, nearby: Option<f32>, background: &mut [f32]) -> Decision {
    let review = subject.clipped >= 0.06;
    let bright =
        subject.upper > 0.58 || (subject.middle > 0.35 && subject.highlights > 0.88 && review);
    let reduce = || (0.49 / subject.upper).log2().clamp(-1.25, -0.15);
    let stops = match (mode, nearby) {
        (Mode::BrightSubject, _) if bright => reduce(),
        (Mode::Uniforms, Some(delta)) if delta.abs() >= 0.15 => delta.clamp(-1.25, 1.25),
        (Mode::Uniforms, None) if bright => reduce(),
        (Mode::Uniforms, None)
            if background.len() >= MIN_BACKGROUND
                && subject.upper < 0.17
                && subject.highlights < 0.32 =>
        {
            let background = quantile(background, 0.5);
            if background < 0.12 {
                (0.17 / subject.upper.max(0.02)).log2().min(0.55)
            } else {
                0.0
            }
        }
        _ => 0.0,
    };
    // Keep highlights that still have information, including on a
    // white uniform. Existing clipped areas never justify more lift.
    let stops = if stops > 0.0 {
        let limit = if review {
            0.0
        } else {
            (0.95 / subject.intact_peak.max(0.01)).log2().max(0.0)
        };
        stops.min(limit)
    } else if mode == Mode::Uniforms && stops < 0.0 && subject.highlights < 0.22 {
        // A matching background can be in sunlight while the player is in shade.
        stops.max((0.10 / subject.upper.max(0.01)).log2().min(0.0))
    } else {
        stops
    };
    if stops.abs() >= 0.12 {
        Decision::Adjust {
            stops: (stops * 100.0).round() / 100.0,
            review,
        }
    } else if review {
        Decision::Review
    } else {
        Decision::Keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipped_background_does_not_darken_a_well_exposed_player() {
        let mut scene = WorkingImage::new(GRID, GRID);
        for (i, pixel) in scene.pixels_mut().enumerate() {
            pixel.fill(if i % GRID < GRID / 2 { 0.18 } else { 1.0 });
        }
        let raster = Raster::from_data(
            1.0,
            GRID,
            (0..SAMPLES)
                .map(|i| if i % GRID < GRID / 2 { 255 } else { 0 })
                .collect(),
        );
        let exposure = Batch::prepare(Mode::BrightSubject, &[], &|| false).unwrap();
        let decide = |scene: &WorkingImage| {
            exposure.decide(0, scene, &Edit::default(), Source::Display, &raster, false)
        };
        assert_eq!(decide(&scene), Decision::Keep);
        for (i, pixel) in scene.pixels_mut().enumerate() {
            if i % GRID < GRID / 2 {
                pixel.fill(if i / GRID < GRID / 4 { 1.0 } else { 0.8 });
            }
        }
        assert!(matches!(
            decide(&scene),
            Decision::Adjust { stops, review: true } if stops < -0.45
        ));
    }

    #[test]
    fn uniform_correction_converges_when_the_gain_explains_the_background() {
        let preview = |frame, level, gain| Preview {
            frame,
            taken: 100,
            gain,
            camera: ("Nikon".into(), "Z6 II".into()),
            aspect: 1.0,
            rgb: [[level; 3]; SAMPLES],
        };
        // After decoding the transfer curve, 160 is about one stop above 116.
        let darker = preview(0, 116, 0.0);
        let brighter = preview(1, 160, 1.0);
        let compensated = preview(2, 116, 1.0);
        let background: Vec<_> = (0..SAMPLES).collect();
        assert!(background_delta(&darker, &compensated, &background).is_none());
        let batch = Batch {
            mode: Mode::Uniforms,
            previews: vec![darker, brighter],
            ranks: vec![Some(0), Some(1)],
            review: AtomicUsize::new(0),
        };
        let choose = |index| {
            let subject = Subject::of(&mut [SubjectPixel::from([120; 3]); 64]).unwrap();
            decide(
                Mode::Uniforms,
                subject,
                batch.neighboring_delta(index, &background),
                &mut [],
            )
        };
        assert!(matches!(choose(0), Decision::Adjust { stops, review: false } if stops > 0.4));
        assert!(matches!(choose(1), Decision::Adjust { stops, review: false } if stops < -0.4));
    }
}
