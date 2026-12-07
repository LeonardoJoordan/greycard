//! The one finish: what the shader and the render crate's CPU finish
//! both read off a walk, and the CPU's.

use std::sync::Arc;

use greycard_core::image::WorkingImage;
use greycard_edit::{Edit, WhiteShift};
use greycard_render::detail::DetailPlanes;
use greycard_render::export;
use greycard_render::finish::{Guide, Source};

use crate::walk::{Buf, Rasters, Walked};

/// What either finish reads beside the picture.
#[derive(Clone)]
pub struct FinishInput {
    /// The developed picture's size, before its geometry.
    pub source: (u32, u32),
    /// The full develop's size, before any bin.
    pub full: (u32, u32),
    pub guide: Option<Arc<Guide>>,
    pub planes: Option<Arc<DetailPlanes>>,
    pub rasters: Rasters,
    pub white: Option<WhiteShift>,
    pub clip_level: f32,
    pub kind: Source,
    /// The camera's frame on the picture (`stages::Facts::camera`),
    /// which frames an edit with no crop; none where the camera framed
    /// all of it, or where the caller frames the picture its own way.
    pub camera: Option<greycard_edit::geometry::Crop>,
    /// The picture on the export finish's device already, where it is
    /// there (made beside the models' preview): drawn from with no
    /// upload.
    pub resident: Option<greycard_viewport::export::Resident>,
}

impl Walked {
    /// What the finish reads of this walk.
    pub fn finish_input(&self) -> FinishInput {
        let source = match &self.buf {
            Buf::Working(image) => (image.width as u32, image.height as u32),
            Buf::Device(image) => (image.width(), image.height()),
            Buf::Texture(texture) => (texture.width(), texture.height()),
            _ => (0, 0),
        };
        FinishInput {
            source,
            full: self.meta.full,
            guide: self.taps.guide_for_finish(),
            planes: self.taps.planes.clone(),
            rasters: self.rasters.clone(),
            white: self.meta.white_shift(),
            clip_level: self.meta.clip_level,
            kind: self.meta.source,
            camera: None,
            resident: None,
        }
    }
}

/// `image` finished on the CPU under `edit` and the sheet's
/// `settings`, as an export is: the edit's geometry, then the render
/// crate's finish, with the masks' bands taken through the same
/// geometry when they are the picture's size. No border and no mark.
/// An edit with no crop on a frame the camera framed is cut to the
/// camera's frame (`input.camera`). A frame too large to hold is
/// refused before it is cut, unless the export asks for it smaller:
/// then it is cut near the size asked ([`export::reduced_frame`]) and
/// finished as the whole frame would have been, the fit taking it the
/// rest of the way.
pub fn render(
    image: &WorkingImage,
    edit: &Edit,
    input: &FinishInput,
    settings: &export::Settings,
) -> Result<export::Rendered, greycard_render::geometry::TooLarge> {
    let (w, h) = (image.width as f32, image.height as f32);
    let edit = &Edit {
        geometry: edit.geometry.with_camera_frame(w, h, input.camera),
        ..edit.clone()
    };
    let framed;
    let whole = edit.geometry.is_identity_on(w, h, None);
    // The frame's own size and the smaller one it was cut at instead.
    let mut reduced = None;
    let picture: &WorkingImage = if whole {
        image
    } else {
        framed = match greycard_render::geometry::apply(image, &edit.geometry) {
            Ok(framed) => framed,
            Err(e) => {
                let at = export::reduced_frame(e.size, settings.long_edge, e.limit).ok_or(e)?;
                tracing::info!(
                    "a frame of {} by {} cut at {} by {} for a long edge of {:?}",
                    e.size.0,
                    e.size.1,
                    at.0,
                    at.1,
                    settings.long_edge
                );
                reduced = Some((e.size, at));
                greycard_render::geometry::apply_at(image, &edit.geometry, at)?
            }
        };
        &framed
    };
    let planes = input
        .planes
        .as_ref()
        .filter(|p| (p.width as u32, p.height as u32) == input.source);
    let detail = planes
        .map(|p| {
            let bands = p.to_image();
            match reduced {
                _ if whole => Ok(bands),
                Some((_, at)) => bands.framed_at(&edit.geometry, at),
                None => bands.framed(&edit.geometry),
            }
        })
        .transpose()?;
    // The picture stands for the frame at its own width, as one cut
    // whole stands for itself.
    let own = reduced.map_or(picture.width, |(size, _)| size.0) as f32;
    Ok(export::render_framed(
        picture,
        own,
        own,
        edit,
        &crate::stages::stores(),
        input.source,
        settings,
        &input.rasters,
        input.clip_level,
        input.guide.as_deref(),
        input.kind,
        input.white.as_ref(),
        detail.as_ref().zip(planes.map(|p| &p.meta)),
    ))
}

/// [`render`], then the border and the mark: the file's pixels. A mark
/// that cannot be drawn fails the finish rather than let an unmarked
/// picture out.
pub fn finish_file(
    image: &WorkingImage,
    edit: &Edit,
    input: &FinishInput,
    settings: &export::Settings,
) -> anyhow::Result<export::Rendered> {
    finish_file_with(None, image, edit, input, settings)
}

/// [`finish_file`], its pixels drawn by `gpu` where it takes the frame
/// ([`GpuFinish::render`]) and by the CPU where it does not.
pub fn finish_file_with(
    gpu: Option<&GpuFinish>,
    image: &WorkingImage,
    edit: &Edit,
    input: &FinishInput,
    settings: &export::Settings,
) -> anyhow::Result<export::Rendered> {
    let mut rendered = match gpu.and_then(|g| g.render(image, edit, input, settings)) {
        Some(rendered) => rendered,
        None => render(image, edit, input, settings)?,
    };
    export::border(&mut rendered, settings);
    export::mark(&mut rendered, settings)?;
    Ok(rendered)
}

/// Set to anything but empty, an export finishes every frame on the
/// CPU: for a comparison of the two, or a device that draws wrong.
pub const CPU_FINISH: &str = "GREYCARD_EXPORT_CPU_FINISH";

/// How many of the shader's renderers a batch export keeps, 1 to 8,
/// in place of [`FINISHERS`].
pub const FINISHERS_VAR: &str = "GREYCARD_EXPORT_GPU_FINISHERS";

/// The renderers a batch export finishes on side by side: a frame's
/// upload, its read back and the copies on either side of them take
/// longer than its draw, so one frame's overlap another's.
const FINISHERS: usize = 3;

fn finishers() -> usize {
    std::env::var(FINISHERS_VAR)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| (1..=8).contains(n))
        .unwrap_or(FINISHERS)
}

/// The viewport's shader as a batch export's finish
/// (`greycard_viewport::export`), shared by the frames in flight: each
/// makes its frame ready on its own thread, then takes a free renderer
/// of [`finishers`] for its draw, waiting for one where none is. Let go
/// of when the device fails, and every frame after finishes on the
/// CPU, as one it does not take does.
pub struct GpuFinish {
    free: std::sync::Mutex<Vec<greycard_viewport::export::Finisher>>,
    returned: std::sync::Condvar,
    failed: std::sync::atomic::AtomicBool,
    most_side: u32,
}

impl GpuFinish {
    /// One on `gpu`'s device; none where [`CPU_FINISH`] asks for the
    /// CPU or the device cannot build the shader's pipelines.
    pub fn new(gpu: &greycard_gpu::Context) -> Option<Self> {
        if std::env::var_os(CPU_FINISH).is_some_and(|v| !v.is_empty()) {
            tracing::info!("export: finishing on the CPU, as {CPU_FINISH} asks");
            return None;
        }
        Self::with(gpu, finishers())
    }

    /// One of `count` renderers on `gpu`'s device, or as many of them
    /// as it builds; none where it builds none.
    fn with(gpu: &greycard_gpu::Context, count: usize) -> Option<Self> {
        let started = std::time::Instant::now();
        let mut free = Vec::new();
        for _ in 0..count {
            match greycard_viewport::export::Finisher::new(gpu.device(), gpu.queue()) {
                Ok(finisher) => free.push(finisher),
                Err(e) if free.is_empty() => {
                    tracing::warn!("export: finishing on the CPU, the GPU's finish failed: {e:#}");
                    return None;
                }
                Err(e) => {
                    tracing::warn!("export: {} of the GPU's finishers: {e:#}", free.len());
                    break;
                }
            }
        }
        tracing::info!(
            "export: finishing on {}, {} side by side, ready in {:.2} s",
            gpu.name(),
            free.len(),
            started.elapsed().as_secs_f64()
        );
        Some(Self {
            most_side: free[0].most_side(),
            free: std::sync::Mutex::new(free),
            returned: std::sync::Condvar::new(),
            failed: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// A free renderer, waited for; none once the device has failed.
    fn take(&self) -> Option<greycard_viewport::export::Finisher> {
        use std::sync::atomic::Ordering;
        let mut free = self.free.lock().ok()?;
        loop {
            if self.failed.load(Ordering::Acquire) {
                return None;
            }
            if let Some(finisher) = free.pop() {
                return Some(finisher);
            }
            free = self.returned.wait(free).ok()?;
        }
    }

    /// `finisher` back for the next frame; let go of where the device
    /// failed while it drew.
    fn give(&self, finisher: greycard_viewport::export::Finisher) {
        if let Ok(mut free) = self.free.lock()
            && !self.failed.load(std::sync::atomic::Ordering::Acquire)
        {
            free.push(finisher);
        }
        self.returned.notify_one();
    }

    /// Every renderer let go of after a device's failure, and the
    /// frames waiting for one woken to finish on the CPU.
    fn fail(&self) {
        self.failed
            .store(true, std::sync::atomic::Ordering::Release);
        if let Ok(mut free) = self.free.lock() {
            free.clear();
        }
        self.returned.notify_all();
    }

    /// What [`render`] makes of `image`, drawn by the shader; none
    /// where the shader does not draw the frame as the CPU does (a
    /// geometry, a resize, a file of sixteen bits or one channel, a
    /// space under its own curve), or the device has failed.
    pub fn render(
        &self,
        image: &WorkingImage,
        edit: &Edit,
        input: &FinishInput,
        settings: &export::Settings,
    ) -> Option<export::Rendered> {
        let (w, h) = (image.width as f32, image.height as f32);
        let edit = &Edit {
            geometry: edit.geometry.with_camera_frame(w, h, input.camera),
            ..edit.clone()
        };
        if !edit.geometry.is_identity_on(w, h, None) {
            return None;
        }
        let planes = input
            .planes
            .as_ref()
            .filter(|p| (p.width as u32, p.height as u32) == input.source);
        let loader = crate::stages::stores();
        let frame = greycard_viewport::export::Frame {
            image,
            edit,
            loader: &loader,
            source: input.source,
            settings,
            learned: &input.rasters,
            guide: input.guide.as_deref(),
            kind: input.kind,
            white: input.white.as_ref(),
            planes,
        };
        // Drawn from the picture on the device already, where it is
        // there: no half floats made and nothing uploaded.
        if let Some(resident) = &input.resident {
            let prepared =
                greycard_viewport::export::prepare_resident(&frame, resident, self.most_side);
            return self.draw_with(prepared, ["queue_gpu_finish", "gpu_finish_kept"], |f, p| {
                f.draw_resident(resident, p)
            });
        }
        self.draw_frame(&frame, ["queue_gpu_finish", "gpu_finish"])
    }

    /// What a learned model is shown of `edit` over `fitted`, the
    /// develop made smaller from `source` (its full size): the CPU's
    /// `export::render_framed` under [`export::model_view`], drawn by the
    /// shader. None where the shader does not take it or the device
    /// has failed, and the caller draws it on the CPU.
    pub fn model_preview(
        &self,
        fitted: &WorkingImage,
        edit: &Edit,
        kind: Source,
        source: (u32, u32),
    ) -> Option<export::Rendered> {
        let (edit, settings) = export::model_view(edit, None);
        let loader = greycard_edit_io::Stores::user();
        let learned = std::collections::HashMap::new();
        let frame = greycard_viewport::export::Frame {
            image: fitted,
            edit: &edit,
            loader: &loader,
            source,
            settings: &settings,
            learned: &learned,
            // No guide plane, as the CPU's preview has none: what a
            // mask is drawn around takes no stop.
            guide: None,
            kind,
            white: None,
            planes: None,
        };
        self.draw_frame(&frame, ["queue_gpu_preview_finish", "gpu_preview_finish"])
    }

    /// What a learned model is shown of `edit` over `image`, the whole
    /// develop: [`Self::model_preview`] of it made `size` by the CPU's
    /// Lanczos, the resize done on the device and drawn from there.
    /// With `keep_whole`, `image` too, on the device whole from the same
    /// upload, for the frame's finish ([`FinishInput::resident`]). None
    /// where the device does not take it or has failed, and the caller
    /// makes it the other way.
    pub fn model_preview_resized(
        &self,
        image: &WorkingImage,
        size: (u32, u32),
        edit: &Edit,
        kind: Source,
        keep_whole: bool,
    ) -> Option<(
        export::Rendered,
        Option<greycard_viewport::export::Resident>,
    )> {
        let (edit, settings) = export::model_view(edit, None);
        let loader = greycard_edit_io::Stores::user();
        let learned = std::collections::HashMap::new();
        let frame = greycard_viewport::export::Frame {
            image,
            edit: &edit,
            loader: &loader,
            source: (image.width as u32, image.height as u32),
            settings: &settings,
            learned: &learned,
            guide: None,
            kind,
            white: None,
            planes: None,
        };
        let prepared = greycard_viewport::export::prepare_resized(&frame, size, self.most_side);
        self.draw_with(prepared, ["queue_gpu_preview", "gpu_preview"], |f, p| {
            f.draw_resized(image, p, greycard_render::lanczos::taps, keep_whole)
        })
    }

    /// `frame` prepared off the device and drawn on it, under the
    /// spans `spans` names for the wait and the draw.
    fn draw_frame(
        &self,
        frame: &greycard_viewport::export::Frame<'_>,
        spans: [&'static str; 2],
    ) -> Option<export::Rendered> {
        let prepared = greycard_viewport::export::prepare(frame, self.most_side);
        self.draw_with(prepared, spans, |f, p| f.draw(p))
    }

    /// `prepared` drawn by `draw` on a free renderer, under the spans
    /// `spans` names for the wait and the draw. A device's failure
    /// leaves the finisher behind: the CPU finishes from then. A
    /// picture the device does not take (`greycard_gpu::Error::Unsupported`)
    /// leaves the frame alone to the CPU.
    fn draw_with<T>(
        &self,
        prepared: Result<
            greycard_viewport::export::Prepared<'_>,
            greycard_viewport::export::Refused,
        >,
        spans: [&'static str; 2],
        draw: impl FnOnce(
            &mut greycard_viewport::export::Finisher,
            &greycard_viewport::export::Prepared<'_>,
        ) -> anyhow::Result<T>,
    ) -> Option<T> {
        let prepared = match prepared {
            Ok(prepared) => prepared,
            Err(why) => {
                tracing::debug!("export: the CPU finishes this frame: {why:?}");
                return None;
            }
        };
        let waiting = crate::export_diagnostics::span(spans[0], None);
        let mut finisher = self.take()?;
        drop(waiting);
        let drawing = crate::export_diagnostics::span(spans[1], None);
        let drawn = draw(&mut finisher, &prepared);
        drop(drawing);
        match drawn {
            Ok(rendered) => {
                self.give(finisher);
                Some(rendered)
            }
            Err(e)
                if matches!(
                    e.downcast_ref::<greycard_gpu::Error>(),
                    Some(greycard_gpu::Error::Unsupported(_))
                ) =>
            {
                tracing::debug!("export: the CPU finishes this frame: {e:#}");
                self.give(finisher);
                None
            }
            Err(e) => {
                tracing::warn!(
                    "export: the GPU's finish failed, the CPU finishes from here: {e:#}"
                );
                self.fail();
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use greycard_edit::geometry::{Aspect, Geometry};
    use greycard_edit::mask::{Component, Shape};

    /// A gradient across and down, so a picture shifted by a pixel or
    /// cut elsewhere reads differently.
    fn ramp(w: usize, h: usize) -> WorkingImage {
        let mut image = WorkingImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let k = (y * w + x) * 3;
                image.data[k] = 0.05 + 0.4 * x as f32 / w as f32;
                image.data[k + 1] = 0.05 + 0.4 * y as f32 / h as f32;
                image.data[k + 2] = 0.2;
            }
        }
        image
    }

    fn input(w: usize, h: usize) -> FinishInput {
        FinishInput {
            source: (w as u32, h as u32),
            full: (w as u32, h as u32),
            guide: None,
            planes: None,
            rasters: Rasters::default(),
            white: None,
            clip_level: f32::INFINITY,
            kind: Source::Display,
            camera: None,
            resident: None,
        }
    }

    /// An edit placing things by the frame: a vignette over it and a
    /// radial mask off its center.
    fn placed() -> Edit {
        let mut edit = Edit::default();
        edit.vignette.enabled = true;
        edit.vignette.amount = -0.6;
        let mut a = greycard_edit::Adjustment {
            id: 1,
            ..Default::default()
        };
        a.mask.components.push(Component {
            shape: Shape::Radial {
                center: [0.3, 0.4],
                radius: [0.2, 0.15],
                angle: 10.0,
                feather: 0.5,
            },
            ..Default::default()
        });
        a.look.light.exposure = 1.0;
        edit.adjustments.push(a);
        edit
    }

    fn pixels(r: &export::Rendered) -> &[u8] {
        match &r.pixels {
            export::Pixels::Eight(p) => p,
            export::Pixels::Sixteen(_) => panic!("eight bits asked"),
        }
    }

    /// On a frame the camera framed at 3:2 of its 4:3 sensor, an edit
    /// with no crop exports the camera's frame: the same file, to the
    /// byte, as that frame stored as the crop, the vignette and the mask
    /// placed alike. A crop set to the whole sensor exports all of it,
    /// and a frame the camera framed nothing of is as it was.
    #[test]
    fn no_crop_on_a_frame_the_camera_framed_exports_its_frame() {
        let (w, h) = (120, 90);
        let image = ramp(w, h);
        let settings = export::Settings::default();
        let band = greycard_edit::geometry::Crop {
            x: 0.0,
            y: 5.0 / 90.0,
            w: 1.0,
            h: 80.0 / 90.0,
        };
        let framed = FinishInput {
            camera: Some(band),
            ..input(w, h)
        };
        let uncropped = placed();
        let mut by_crop = uncropped.clone();
        by_crop.geometry.crop = Some(band);
        let a = render(&image, &uncropped, &framed, &settings).unwrap();
        let b = render(&image, &by_crop, &input(w, h), &settings).unwrap();
        assert_eq!((a.width, a.height), (120, 80), "3:2, not the whole 4:3");
        assert!(pixels(&a) == pixels(&b), "placed alike");
        let mut whole = uncropped.clone();
        whole.geometry.crop = Some(greycard_edit::geometry::Crop {
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 1.0,
        });
        let c = render(&image, &whole, &framed, &settings).unwrap();
        assert_eq!((c.width, c.height), (120, 90), "the whole sensor");
        let d = render(&image, &uncropped, &input(w, h), &settings).unwrap();
        assert_eq!((d.width, d.height), (120, 90), "no camera frame");
    }

    /// An aspect over no crop (a sidecar 0.11.0 wrote on Crop and Done
    /// under Last used) exports the frame the viewport shows: the same
    /// file, to the byte, as the crop that aspect fits, stored, with the
    /// vignette and the mask placed alike.
    #[test]
    fn an_aspect_over_no_crop_exports_as_its_fitted_crop() {
        let (w, h) = (120, 90);
        let image = ramp(w, h);
        let settings = export::Settings::default();
        let mut by_aspect = placed();
        by_aspect.geometry = Geometry {
            aspect: Aspect::Ratio { w: 3.0, h: 2.0 },
            ..Default::default()
        };
        let mut by_crop = by_aspect.clone();
        by_crop.geometry.crop = Some(by_aspect.geometry.effective_crop(w as f32, h as f32, None));
        let a = render(&image, &by_aspect, &input(w, h), &settings).unwrap();
        let b = render(&image, &by_crop, &input(w, h), &settings).unwrap();
        assert_eq!((a.width, a.height), (120, 80), "3:2, not the whole 4:3");
        assert_eq!((a.width, a.height), (b.width, b.height));
        assert!(pixels(&a) == pixels(&b), "placed alike");
    }

    /// A ratio that is the frame's own shape cuts nothing: the file is
    /// the one no geometry writes, to the byte.
    #[test]
    fn the_frames_own_ratio_exports_as_no_geometry() {
        let (w, h) = (120, 80);
        let image = ramp(w, h);
        let settings = export::Settings::default();
        let plain = placed();
        let mut own = plain.clone();
        own.geometry.aspect = Aspect::Ratio { w: 3.0, h: 2.0 };
        let a = render(&image, &plain, &input(w, h), &settings).unwrap();
        let b = render(&image, &own, &input(w, h), &settings).unwrap();
        assert_eq!((a.width, a.height), (b.width, b.height));
        assert!(pixels(&a) == pixels(&b));
    }

    /// A crop dragged out to an extreme keystone's bounds on a 12 MP
    /// picture fails the finish, and the file with it, with the frame's
    /// size and the limit, before any of the frame is allocated.
    #[test]
    fn a_frame_too_large_to_hold_fails_the_finish() {
        let (w, h) = (4320, 2880);
        let edit = Edit {
            geometry: Geometry {
                vertical: -40.0,
                horizontal: -40.0,
                angle: -30.0,
                crop: Some(greycard_edit::geometry::Crop {
                    x: -3.49,
                    y: 0.26,
                    w: 3.98,
                    h: 4.22,
                }),
                ..Default::default()
            },
            ..Edit::default()
        };
        let image = WorkingImage::new(w, h);
        let settings = export::Settings::default();
        let err = render(&image, &edit, &input(w, h), &settings)
            .map(|_| ())
            .unwrap_err();
        assert_eq!(err.limit, greycard_render::geometry::MAX_FRAME_PIXELS);
        assert!(err.size.0 * err.size.1 > err.limit, "{err}");
        let err = finish_file(&image, &edit, &input(w, h), &settings)
            .map(|_| ())
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("megapixels one may hold"),
            "{err:#}"
        );
    }

    /// The frame of [`a_frame_too_large_to_hold_fails_the_finish`]
    /// asked for small is cut near that size rather than refused: the
    /// export is the whole frame's shape at the size asked, and each
    /// of the source's marks lands where the frame's mapping puts it:
    /// lit to a pixel of its edge, black past the fit's reach. Asked
    /// for at full size it is still refused.
    #[test]
    fn a_frame_too_large_to_hold_is_finished_small() {
        let (w, h) = (4320, 2880);
        let geometry = Geometry {
            vertical: -40.0,
            horizontal: -40.0,
            angle: -30.0,
            crop: Some(greycard_edit::geometry::Crop {
                x: -3.49,
                y: 0.26,
                w: 3.98,
                h: 4.22,
            }),
            ..Default::default()
        };
        let edit = Edit {
            geometry,
            ..Edit::default()
        };
        // Black, with a white square in each corner and the middle.
        let marks = [
            (400, 300),
            (3600, 300),
            (400, 2300),
            (3600, 2300),
            (2000, 1300),
        ];
        let mark = |x: f32, y: f32| {
            marks.iter().any(|&(mx, my)| {
                (mx as f32..mx as f32 + 300.0).contains(&x)
                    && (my as f32..my as f32 + 300.0).contains(&y)
            })
        };
        let mut image = WorkingImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                if mark(x as f32 + 0.5, y as f32 + 0.5) {
                    let k = (y * w + x) * 3;
                    image.data[k..k + 3].fill(1.0);
                }
            }
        }
        let full = export::Settings::default();
        let err = render(&image, &edit, &input(w, h), &full)
            .map(|_| ())
            .unwrap_err();
        let settings = export::Settings {
            long_edge: Some(512),
            sharpen: export::Sharpen::Off,
            ..Default::default()
        };
        let out = render(&image, &edit, &input(w, h), &settings).unwrap();
        let (fw, fh) = (err.size.0 as f64, err.size.1 as f64);
        assert_eq!(out.width, 512, "{err}");
        assert_eq!(out.height, (fh * 512.0 / fw).round() as u32, "{err}");
        // Where each pixel's center falls in the source, as the frame
        // maps it: inside a mark, or not.
        let (sw, sh) = (w as f32, h as f32);
        let frame = edit.geometry.frame(sw, sh, None);
        let scale = err.size.0 as f32 / out.width as f32;
        let inside = |x: f32, y: f32| {
            let r = (frame.origin.0 + x * scale, frame.origin.1 + y * scale);
            let s = edit.geometry.to_source(r, sw, sh);
            mark(s.0, s.1)
        };
        let p = pixels(&out);
        let (ow, oh) = (out.width as i64, out.height as i64);
        let all = |x: i64, y: i64, reach: i64, want: bool| {
            (-reach..=reach).all(|j| {
                (-reach..=reach).all(|i| inside((x + i) as f32 + 0.5, (y + j) as f32 + 0.5) == want)
            })
        };
        let (mut bright, mut dark) = (0, 0);
        for y in 0..oh {
            for x in 0..ow {
                let v = p[((y * ow + x) * 3) as usize];
                // A mark's edge may fall a pixel either way, and the
                // fit's Lanczos reaches three pixels past it.
                if all(x, y, 1, true) {
                    assert!(v > 160, "{v} at {x},{y} in a mark");
                    bright += 1;
                } else if all(x, y, 3, false) {
                    assert!(v < 24, "{v} at {x},{y} off the marks");
                    dark += 1;
                }
            }
        }
        assert!(bright > 200 && dark > 100_000, "{bright} {dark}");
        // The output sharpening runs after the fit, as ever.
        let sharpened = export::Settings {
            long_edge: Some(512),
            ..Default::default()
        };
        let s = render(&image, &edit, &input(w, h), &sharpened).unwrap();
        assert_eq!((s.width, s.height), (out.width, out.height));
        assert!(pixels(&s) != p);
    }
    /// Six frames at a time on three renderers, each frame taking one
    /// while the others draw: every frame is the CPU's, at its own size
    /// under an edit placed on the frame, and the models' preview of it
    /// two thirds the size with the mixer on; and every renderer is
    /// back once they are done.
    #[test]
    fn frames_finished_side_by_side_are_the_cpus() {
        let Ok(ctx) = greycard_gpu::Context::own() else {
            return;
        };
        let Some(gpu) = GpuFinish::with(&ctx, 3) else {
            return;
        };
        let (w, h) = (240, 160);
        let image = ramp(w, h);
        let fitted = ramp(160, 107);
        let mut edit = placed();
        edit.mixer.hue[2] = 0.3;
        edit.mixer.saturation[5] = -0.4;
        let settings = export::Settings::default();
        let cpu = render(&image, &edit, &input(w, h), &settings).unwrap();
        let (view, view_settings) = export::model_view(&edit, None);
        let cpu_preview = export::render_framed(
            &fitted,
            w as f32,
            w as f32,
            &view,
            &greycard_edit_io::Stores::user(),
            (w as u32, h as u32),
            &view_settings,
            &std::collections::HashMap::new(),
            f32::INFINITY,
            None,
            Source::Display,
            None,
            None,
        );
        // The whole develop made smaller to the fitted size and then
        // finished, as the CPU's preview of it is.
        let size = export::fit_size(w, h, Some(160)).expect("made smaller");
        let (_, sized_settings) = export::model_view(&edit, Some(160));
        let cpu_resized = export::render_framed(
            &image,
            w as f32,
            w as f32,
            &view,
            &greycard_edit_io::Stores::user(),
            (w as u32, h as u32),
            &sized_settings,
            &std::collections::HashMap::new(),
            f32::INFINITY,
            None,
            Source::Display,
            None,
            None,
        );
        let close = |gpu: &export::Rendered, cpu: &export::Rendered| {
            assert_eq!((gpu.width, gpu.height), (cpu.width, cpu.height));
            let (g, c) = (pixels(gpu), pixels(cpu));
            let diffs: Vec<u8> = g.iter().zip(c).map(|(a, b)| a.abs_diff(*b)).collect();
            let mean = diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / diffs.len() as f64;
            let most = diffs.iter().copied().max().unwrap_or(0);
            assert!(mean < 0.25 && most <= 4, "mean {mean}, most {most}");
        };
        std::thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| {
                    for _ in 0..3 {
                        let full = gpu
                            .render(&image, &edit, &input(w, h), &settings)
                            .expect("a frame the GPU draws");
                        close(&full, &cpu);
                        let preview = gpu
                            .model_preview(&fitted, &edit, Source::Display, (w as u32, h as u32))
                            .expect("a preview the GPU draws");
                        close(&preview, &cpu_preview);
                        let (resized, resident) = gpu
                            .model_preview_resized(&image, size, &edit, Source::Display, true)
                            .expect("a preview the GPU resizes and draws");
                        close(&resized, &cpu_resized);
                        // The frame's finish drawn from the picture kept
                        // on the device: the uploaded one's, exactly.
                        let kept = gpu
                            .render(
                                &image,
                                &edit,
                                &FinishInput {
                                    resident,
                                    ..input(w, h)
                                },
                                &settings,
                            )
                            .expect("a frame the GPU draws from its picture");
                        assert!(pixels(&kept) == pixels(&full), "the same finish");
                    }
                });
            }
        });
        assert_eq!(gpu.free.lock().unwrap().len(), 3, "every renderer back");
    }
}
