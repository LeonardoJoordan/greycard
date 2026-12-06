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
//! in eight bits of color under the sRGB curve (sRGB, Display P3,
//! Rec.2020), and not a model's input. Anything else is
//! [`Refused`], and the caller finishes it on the CPU.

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
    /// The render a learned mask is made from, which keeps the curves'
    /// round trip the CPU's finish has for it.
    ModelInput,
    /// Sixteen bits (TIFF) or one channel.
    NotEightBitColor,
    /// A space under a curve of its own (Adobe RGB), which the CPU
    /// recodes from the sRGB curve's values before they are rounded.
    NotSrgbCurve,
    /// Resized for the file: the resize and the sharpen after it are
    /// the CPU's.
    Resized,
    /// The picture is not the develop's whole frame.
    Framed,
    /// Past the device's largest texture, where the viewport would
    /// draw it reduced.
    TooLarge,
}

/// Whether the GPU finishes `frame` as the CPU would, or why not.
pub fn covers(frame: &Frame<'_>, most_side: u32) -> Result<(), Refused> {
    let settings = frame.settings.for_edit(frame.edit);
    let image = frame.image;
    if settings.model_input {
        return Err(Refused::ModelInput);
    }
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
    if export::fit_size(image.width, image.height, settings.long_edge).is_some() {
        return Err(Refused::Resized);
    }
    if (image.width as u32, image.height as u32) != frame.source {
        return Err(Refused::Framed);
    }
    if image.width.max(image.height) as u32 > most_side || image.width == 0 || image.height == 0 {
        return Err(Refused::TooLarge);
    }
    Ok(())
}

/// The viewport's renderer on a device of the export's, kept between
/// frames so its pipelines are built once.
pub struct Finisher {
    device: gpu::Device,
    renderer: Renderer,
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
            renderer,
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
        let (w, h) = prepared.size;
        let renderer = &mut self.renderer;
        let shown = scoped(&self.device, "the export's finish", || {
            renderer.upload(&prepared.halves);
            renderer.set_look(prepared.look.as_ref());
            renderer.set_output(prepared.output);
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

/// No guide plane: the shader falls back to the pixel's own luminance.
static NO_GUIDE: Guide = Guide::NONE;

/// A frame made ready for the shader on the CPU, off the device: the
/// picture in half floats, the locals baked and refined, the look
/// table read. What [`Finisher::draw`] takes, so the frames in flight
/// do this part side by side and hold the device only to draw.
pub struct Prepared<'a> {
    size: (u32, u32),
    halves: Halves,
    look: Option<greycard_core::lut::Look>,
    output: [[f32; 3]; 3],
    guide: &'a Guide,
    planes: Option<&'a Arc<DetailPlanes>>,
    view: View,
}

/// `frame` made ready for [`Finisher::draw`], or why the GPU leaves it
/// to the CPU ([`covers`]) on a device whose textures reach `most_side`.
pub fn prepare<'a>(frame: &Frame<'a>, most_side: u32) -> Result<Prepared<'a>, Refused> {
    covers(frame, most_side)?;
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
    let (w, h) = (image.width as u32, image.height as u32);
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
        halves: Halves::from_image(image, None),
        look,
        output: settings.space.matrix(),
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
