//! The export's finish on the viewport's shader: the picture drawn at
//! its own size, a texel a pixel, through `viewport.wgsl`, and read
//! back as the file's eight-bit samples. The shader is held to the
//! render crate's CPU finish over random edits
//! (`render::tests::the_shader_is_the_cpu_over_random_edits`); this
//! module sets it up as `greycard_render::export::render` sets up the
//! CPU's, with the same locals, look and guide
//! (`export::locals_of`, `export::look_of`, `export::guide_read`), and
//! its tests hold the two exports to each other.
//!
//! It takes a frame only where the draw is the CPU's: a frame written
//! at its own size (no resize, so no sharpen after one, and the masks
//! read the picture they would), whole (the caller has cut nothing:
//! the picture is the develop's size), within the device's textures,
//! and in eight bits of color under the sRGB curve (sRGB, Display P3,
//! Rec.2020). Anything else is [`Refused`], and the caller finishes it
//! on the CPU.
//!
//! A model's input is drawn too: the shader takes the curves' round
//! trip through their encoding at every pixel, straight curves or not,
//! which is what the CPU keeps for one (`Settings::model_input`). And
//! so is a whole frame the caller made smaller, the models' preview,
//! where the draw places nothing on the frame (no local, vignette,
//! grain, output sharpen, guide or detail planes): the hue's mean box
//! is scaled to the scene's pixels as the CPU's (`Renderer::set_reach`).

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use greycard_core::image::WorkingImage;
use greycard_edit::brush::Raster;
use greycard_gpu::wgpu as gpu;
use greycard_render::detail::DetailPlanes;
use greycard_render::export::{self, Format, Pixels, Rendered, Settings, Space};
use greycard_render::finish::{Guide, Source};
use greycard_render::halves::Halves;

use crate::render::{Renderer, View};

/// What the export hands the finish beside the picture: the same as
/// `greycard_render::export::render` takes.
pub struct Frame<'a> {
    /// The picture through the develop, the frame's own size.
    pub image: &'a WorkingImage,
    pub edit: &'a greycard_edit::Edit,
    pub loader: &'a dyn greycard_edit::Loader,
    /// The developed picture's size, before its geometry.
    pub source: (u32, u32),
    pub settings: &'a Settings,
    /// The learned masks by adjustment id and component.
    pub learned: &'a HashMap<(u64, usize), Arc<Raster>>,
    pub guide: Option<&'a Guide>,
    pub kind: Source,
    pub white: Option<&'a greycard_edit::WhiteShift>,
    /// The masks' detail bands, the develop's size.
    pub planes: Option<&'a Arc<DetailPlanes>>,
}

/// Why a frame is left to the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// Sixteen bits (TIFF) or one channel.
    NotEightBitColor,
    /// A space under a curve of its own (Adobe RGB), which the CPU
    /// recodes from the sRGB curve's values before they are rounded.
    NotSrgbCurve,
    /// Resized for the file: the resize and the sharpen after it are
    /// the CPU's.
    Resized,
    /// The picture is not the develop's whole frame, or is it made
    /// smaller under a draw that places something on the frame.
    Framed,
    /// Past the device's largest texture, where the viewport would
    /// draw it reduced.
    TooLarge,
}

/// Whether the GPU finishes `frame` as the CPU would, or why not.
pub fn covers(frame: &Frame<'_>, most_side: u32) -> Result<(), Refused> {
    let size = (frame.image.width as u32, frame.image.height as u32);
    covers_at(frame, size, most_side)
}

/// [`covers`] of `frame` drawn at `size`: its picture's own, or the
/// size the finish makes it smaller to on the device.
fn covers_at(frame: &Frame<'_>, size: (u32, u32), most_side: u32) -> Result<(), Refused> {
    let settings = frame.settings.for_edit(frame.edit);
    if settings.space.is_grey()
        || !matches!(settings.format, Format::Jpeg | Format::Png | Format::WebP)
    {
        return Err(Refused::NotEightBitColor);
    }
    if !matches!(
        settings.file_space(),
        Space::Srgb | Space::DisplayP3 | Space::Rec2020
    ) {
        return Err(Refused::NotSrgbCurve);
    }
    let (w, h) = size;
    if export::fit_size(w as usize, h as usize, settings.long_edge).is_some() {
        return Err(Refused::Resized);
    }
    if size != frame.source && !(smaller_whole(frame.source, size) && !placed(frame)) {
        return Err(Refused::Framed);
    }
    if w.max(h) > most_side || w == 0 || h == 0 {
        return Err(Refused::TooLarge);
    }
    Ok(())
}

/// Whether a picture of `size` is the whole frame of `source` made
/// smaller: the source fitted to the picture's long side.
fn smaller_whole(source: (u32, u32), (w, h): (u32, u32)) -> bool {
    let (sw, sh) = source;
    w > 0 && w < sw && export::fit_size(sw as usize, sh as usize, Some(w.max(h))) == Some((w, h))
}

/// Whether the draw places something on the frame, which a picture
/// smaller than the frame would put elsewhere than the CPU: a local's
/// mask, the vignette, the grain, the output sharpen, the guide plane
/// or the detail planes.
fn placed(frame: &Frame<'_>) -> bool {
    let edit = frame.edit;
    edit.adjustments.iter().any(|a| a.enabled)
        || !edit.vignette.is_off()
        || greycard_render::finish::grain_drawn(&edit.grain, &[]).is_some()
        || !edit.output_sharpen.is_off()
        || export::guide_read(edit, frame.guide).is_some()
        || frame.planes.is_some()
}

/// The viewport's renderer on a device of the export's, kept between
/// frames so its pipelines are built once.
pub struct Finisher {
    device: gpu::Device,
    queue: gpu::Queue,
    renderer: Renderer,
    /// The model preview's resize, built on its first preview.
    resizer: Option<greycard_gpu::PreviewResizer>,
}

impl Finisher {
    /// A finisher on `device`, its pipelines built here: an error where
    /// the device cannot build them.
    pub fn new(device: &gpu::Device, queue: &gpu::Queue) -> Result<Self> {
        let renderer = scoped(device, "building the viewport's pipelines", || {
            Ok(Renderer::new(device, queue))
        })?;
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            renderer,
            resizer: None,
        })
    }

    /// The device's largest texture side.
    pub fn most_side(&self) -> u32 {
        self.device.limits().max_texture_dimension_2d
    }

    /// `frame` finished for its file: [`prepare`] and then [`Self::draw`].
    /// `Ok(Err(_))` where [`covers`] leaves it to the CPU; an error
    /// where the device failed.
    pub fn render(&mut self, frame: &Frame<'_>) -> Result<Result<Rendered, Refused>> {
        match prepare(frame, self.most_side()) {
            Ok(prepared) => self.draw(&prepared).map(Ok),
            Err(why) => Ok(Err(why)),
        }
    }

    /// `prepared` drawn and read back, interleaved RGB, eight bits: what
    /// `greycard_render::export::render` makes of its frame. An error
    /// where the device failed.
    pub fn draw(&mut self, prepared: &Prepared<'_>) -> Result<Rendered> {
        let Some(halves) = &prepared.halves else {
            bail!("a frame prepared to be resized drawn as it is");
        };
        self.renderer.upload(halves);
        self.draw_source(prepared)
    }

    /// `image`, the develop at its full size, made smaller on the
    /// device to the size `prepared` is of with `taps_of`'s weights (the
    /// CPU resize's: `greycard_render::lanczos::taps`), and drawn from
    /// there: the CPU's resize and then [`Self::draw`] of its result,
    /// with nothing in between read back. An error where the device
    /// failed; [`greycard_gpu::Error::Unsupported`] in its chain where
    /// the resize does not take the picture, and the caller resizes it
    /// on the CPU. With `keep_whole`, `image` stays on the device too,
    /// whole, from the same upload: what [`Self::draw_resident`] draws
    /// its finish from.
    pub fn draw_resized(
        &mut self,
        image: &WorkingImage,
        prepared: &Prepared<'_>,
        taps_of: impl Fn(usize, usize) -> Vec<(usize, Vec<f32>)>,
        keep_whole: bool,
    ) -> Result<(Rendered, Option<Resident>)> {
        if prepared.halves.is_some() {
            bail!("a frame prepared at its own size drawn resized");
        }
        if self.resizer.is_none() {
            self.resizer = Some(greycard_gpu::PreviewResizer::on_device(
                &self.device,
                &self.queue,
            )?);
        }
        let resizer = self.resizer.as_mut().expect("the preview's resize");
        let (texture, whole) =
            resizer.resize_to_texture(image, prepared.size, taps_of, keep_whole)?;
        self.renderer.use_source(texture);
        Ok((self.draw_source(prepared)?, whole.map(Resident)))
    }

    /// `prepared` ([`prepare_resident`]) drawn from `resident`, its
    /// picture on the device already: [`Self::draw`] with no upload.
    pub fn draw_resident(
        &mut self,
        resident: &Resident,
        prepared: &Prepared<'_>,
    ) -> Result<Rendered> {
        if prepared.halves.is_some() || resident.size() != prepared.size {
            bail!("a frame not prepared for its picture on the device");
        }
        self.renderer.use_source(resident.0.clone());
        self.draw_source(prepared)
    }

    /// The source on the renderer drawn under `prepared` and read back.
    fn draw_source(&mut self, prepared: &Prepared<'_>) -> Result<Rendered> {
        let (w, h) = prepared.size;
        let renderer = &mut self.renderer;
        let shown = scoped(&self.device, "the export's finish", || {
            renderer.set_look(prepared.look.as_ref());
            renderer.set_output(prepared.output);
            renderer.set_reach(prepared.reach);
            renderer.set_guide(prepared.guide);
            renderer.set_detail(prepared.planes);
            let target = renderer.render(w, h, &prepared.view).0;
            renderer.read_back(&target)
        })?;
        if shown.dimensions() != (w, h) {
            bail!("the finish read back {:?} for {w}x{h}", shown.dimensions());
        }
        let rgb: Vec<u8> = shown
            .as_raw()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect();
        Ok(Rendered {
            width: w,
            height: h,
            pixels: Pixels::Eight(rgb),
        })
    }
}

/// A develop at its full size on the device already, as
/// [`Renderer::upload`] puts one there (RGBA half floats, as
/// `Halves::from_image` makes them): made beside the models' preview
/// from the same upload ([`Finisher::draw_resized`]), for the frame's
/// finish to draw from with no upload of its own. Of the finishers'
/// device.
#[derive(Clone)]
pub struct Resident(gpu::Texture);

impl Resident {
    pub fn size(&self) -> (u32, u32) {
        (self.0.width(), self.0.height())
    }
}

/// No guide plane: the shader falls back to the pixel's own luminance.
static NO_GUIDE: Guide = Guide::NONE;

/// A frame made ready for the shader on the CPU, off the device: the
/// picture in half floats, the locals baked and refined, the look
/// table read. What [`Finisher::draw`] takes, so the frames in flight
/// do this part side by side and hold the device only to draw.
pub struct Prepared<'a> {
    size: (u32, u32),
    /// The picture in half floats; none where the device resizes it
    /// ([`prepare_resized`]).
    halves: Option<Halves>,
    look: Option<greycard_core::lut::Look>,
    output: [[f32; 3]; 3],
    /// A texel in full-size develop pixels: one but for a picture made
    /// smaller.
    reach: f32,
    guide: &'a Guide,
    planes: Option<&'a Arc<DetailPlanes>>,
    view: View,
}

/// `frame` made ready for [`Finisher::draw`], or why the GPU leaves it
/// to the CPU ([`covers`]) on a device whose textures reach `most_side`.
pub fn prepare<'a>(frame: &Frame<'a>, most_side: u32) -> Result<Prepared<'a>, Refused> {
    let size = (frame.image.width as u32, frame.image.height as u32);
    prepare_at(frame, size, most_side, true)
}

/// [`prepare`] of `frame` for [`Finisher::draw_resident`], its picture
/// on the device already: none of it in half floats here. The caller
/// holds `resident` to be `frame`'s picture.
pub fn prepare_resident<'a>(
    frame: &Frame<'a>,
    resident: &Resident,
    most_side: u32,
) -> Result<Prepared<'a>, Refused> {
    let size = (frame.image.width as u32, frame.image.height as u32);
    if resident.size() != size {
        return Err(Refused::Framed);
    }
    prepare_at(frame, size, most_side, false)
}

/// `frame`, whose picture is the develop's whole frame, made ready for
/// [`Finisher::draw_resized`] to make it `size` on the device: as
/// [`prepare`] makes ready the frame of the picture resized to `size`
/// on the CPU, but for its half floats.
pub fn prepare_resized<'a>(
    frame: &Frame<'a>,
    size: (u32, u32),
    most_side: u32,
) -> Result<Prepared<'a>, Refused> {
    let whole = (frame.image.width as u32, frame.image.height as u32);
    if whole != frame.source {
        return Err(Refused::Framed);
    }
    prepare_at(frame, size, most_side, false)
}

/// `frame` made ready to draw at `size`, with its picture in half
/// floats where `halves` says.
fn prepare_at<'a>(
    frame: &Frame<'a>,
    size: (u32, u32),
    most_side: u32,
    halves: bool,
) -> Result<Prepared<'a>, Refused> {
    covers_at(frame, size, most_side)?;
    let Frame {
        image,
        edit,
        loader,
        source,
        settings,
        learned,
        guide,
        kind,
        white,
        planes,
    } = *frame;
    let global = export::global_of(edit, loader, kind);
    let locals = export::locals_of(edit, source, learned, guide, white, &global, kind);
    let look = export::look_of(edit, loader, &global);
    let (w, h) = size;
    let view = View {
        center: (w as f32 / 2.0, h as f32 / 2.0),
        plane: (w as f32, h as f32),
        frame_size: (w as f32, h as f32),
        locals,
        source: kind,
        profile_tone: global.profile_tone.clone(),
        ..View::with_look(edit)
    };
    Ok(Prepared {
        size: (w, h),
        halves: halves.then(|| Halves::from_image(image, None)),
        look,
        output: settings.space.matrix(),
        // As the CPU's `render_framed` has it: the picture's width over
        // the frame's at full size.
        reach: w as f32 / source.0 as f32,
        guide: export::guide_read(edit, guide).unwrap_or(&NO_GUIDE),
        planes,
        view,
    })
}

/// `f`'s result, or the device's error while it ran: a validation, an
/// allocation or an internal one, rather than the device's handler
/// taking it.
fn scoped<T>(device: &gpu::Device, what: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let validation = device.push_error_scope(gpu::ErrorFilter::Validation);
    let memory = device.push_error_scope(gpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(gpu::ErrorFilter::Internal);
    let result = f();
    let caught = [
        pollster::block_on(internal.pop()),
        pollster::block_on(memory.pop()),
        pollster::block_on(validation.pop()),
    ];
    if let Some(error) = caught.into_iter().flatten().next() {
        return Err(anyhow::anyhow!("{error}")).context(what.to_string());
    }
    result.with_context(|| what.to_string())
}

#[cfg(test)]
mod tests;
