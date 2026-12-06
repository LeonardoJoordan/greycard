use super::*;
use crate::testing::{colors, device};
use greycard_edit::mask::{Component, Mode, Shape};
use greycard_edit::{Adjustment, Edit};

/// A picture with something everywhere: hue across, value down, past
/// the clip at the bottom right, and a fine checker over it so the
/// output sharpen has edges to act on.
fn picture(w: usize, h: usize) -> WorkingImage {
    let data = colors(w, h)
        .into_iter()
        .enumerate()
        .flat_map(|(i, px)| {
            let (x, y) = (i % w, i / w);
            let lift = 1.0 + 0.4 * (x + y) as f32 / (w + h) as f32;
            let check = if (x / 3 + y / 3) % 2 == 0 { 1.0 } else { 0.92 };
            px.map(|v| 0.01 + v * lift * check)
        })
        .collect();
    WorkingImage {
        width: w,
        height: h,
        data,
    }
}

/// A learned mask of soft blobs and a hard edge, as a Subject's has.
fn learned(aspect: f32, phase: f32) -> Arc<Raster> {
    let w = greycard_edit::brush::RASTER_WIDTH;
    let h = ((w as f32 * aspect).round() as usize).max(1);
    let data = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| {
            let (u, v) = (x as f32 / w as f32, y as f32 / w as f32);
            let blob = (0.5 + 0.5 * (u * 9.0 + phase).sin() * (v * 13.0).cos()).clamp(0.0, 1.0);
            let edge = if (u - 0.6).abs() < 0.15 && v > 0.3 {
                1.0
            } else {
                0.0
            };
            ((blob * 0.7 + edge * 0.3) * 255.0).round() as u8
        })
        .collect();
    Arc::new(Raster::from_data(aspect, w, data))
}

fn adjustment(id: u64, shapes: Vec<(Shape, Mode)>) -> Adjustment {
    let mut a = Adjustment {
        id,
        ..Default::default()
    };
    for (shape, mode) in shapes {
        a.mask.components.push(Component {
            shape,
            mode,
            ..Default::default()
        });
    }
    a
}

/// A sports batch's edit: the picture's highlights down and shadows
/// up, a little vibrance, and three masks: a radial with the subject
/// taken out of it, the subject, and the background.
fn sports() -> Edit {
    let mut edit = Edit::default();
    edit.light.tone.highlights = -0.49;
    edit.light.tone.shadows = 0.27;
    edit.light.tone.blacks = -0.012;
    edit.color.vibrance = 0.1;
    let mut radial = adjustment(
        1,
        vec![
            (
                Shape::Radial {
                    center: [0.5, 0.855],
                    radius: [0.66, 0.88],
                    angle: -67.9,
                    feather: 0.34,
                },
                Mode::Add,
            ),
            (Shape::Subject {}, Mode::Subtract),
        ],
    );
    radial.look.light.exposure = 0.63;
    let mut subject = adjustment(2, vec![(Shape::Subject {}, Mode::Add)]);
    subject.look.light.exposure = 0.38;
    subject.look.light.tone.highlights = -0.4;
    subject.look.light.tone.whites = -0.08;
    let mut background = adjustment(3, vec![(Shape::Background {}, Mode::Add)]);
    background.look.color.saturation = -0.2;
    edit.adjustments = vec![radial, subject, background];
    edit
}

/// The rest of the finish: a point curve, a band of the mixer, the
/// vignette, the grain, the output sharpen, and a mask's own curve.
fn busy() -> Edit {
    let mut edit = sports();
    edit.curves.rgb = vec![[0.0, 0.0], [0.3, 0.24], [0.7, 0.78], [1.0, 1.0]];
    edit.mixer.hue[2] = 0.3;
    edit.mixer.saturation[5] = -0.4;
    edit.vignette.enabled = true;
    edit.vignette.amount = -0.6;
    edit.grain.enabled = true;
    edit.grain.amount = 0.25;
    edit.output_sharpen.enabled = true;
    edit.output_sharpen.amount = 0.8;
    edit.adjustments[1].look.curves.rgb = vec![[0.0, 0.05], [1.0, 1.0]];
    edit
}

/// The learned masks of [`sports`]'s adjustments, by id and component.
fn masks(aspect: f32) -> HashMap<(u64, usize), Arc<Raster>> {
    let subject = learned(aspect, 0.0);
    HashMap::from([
        ((1, 1), subject.clone()),
        ((2, 0), subject),
        ((3, 0), learned(aspect, 1.7)),
    ])
}

fn eight(r: &Rendered) -> &[u8] {
    match &r.pixels {
        Pixels::Eight(p) => p,
        Pixels::Sixteen(_) => panic!("eight bits asked"),
    }
}

/// `edit` exported both ways, and how far apart: the mean, the most,
/// and the share of samples more than two levels out.
fn apart(edit: &Edit, kind: Source, settings: &Settings) -> Option<(f64, u8, f64)> {
    let (device, queue) = device("the export's finish on the GPU")?;
    let (w, h) = (300, 200);
    let image = picture(w, h);
    let aspect = h as f32 / w as f32;
    let learned = masks(aspect);
    let guide = greycard_render::finish::guide_plane(&image).with_picture(Some(Arc::new(
        greycard_render::refine::mask_picture(&image),
    )));
    let loader = greycard_edit::NoStores;
    let frame = Frame {
        image: &image,
        edit,
        loader: &loader,
        source: (w as u32, h as u32),
        settings,
        learned: &learned,
        guide: Some(&guide),
        kind,
        white: None,
        planes: None,
    };
    let mut finisher = Finisher::new(&device, &queue).expect("the pipelines");
    let gpu = finisher
        .render(&frame)
        .expect("the device")
        .expect("a frame the GPU takes");
    let cpu = export::render(
        &image,
        edit,
        &loader,
        (w as u32, h as u32),
        settings,
        &learned,
        f32::INFINITY,
        Some(&guide),
        kind,
        None,
        None,
    );
    assert_eq!((gpu.width, gpu.height), (cpu.width, cpu.height));
    let (g, c) = (eight(&gpu), eight(&cpu));
    assert_eq!(g.len(), c.len());
    let diffs: Vec<u8> = g.iter().zip(c).map(|(a, b)| a.abs_diff(*b)).collect();
    let mean = diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / diffs.len() as f64;
    let most = diffs.iter().copied().max().unwrap_or(0);
    let over = diffs.iter().filter(|&&d| d > 2).count() as f64 / diffs.len() as f64;
    eprintln!(
        "mean {mean:.3} levels, most {most}, {:.4}% over two",
        over * 100.0
    );
    Some((mean, most, over))
}

/// The shader's draw, held to the CPU's within the parity check's
/// bound (`the_shader_is_the_cpu_over_random_edits`: 2.5 levels of the
/// CPU's bracket), on average well under a level.
fn holds((mean, most, over): (f64, u8, f64)) {
    assert!(mean < 0.25, "mean {mean} levels");
    assert!(most <= 4, "{most} levels at most");
    assert!(over < 0.001, "{over} of the samples over two levels");
}

/// A camera JPEG's frame under a sports batch's edit: the file the GPU
/// writes is the CPU's.
#[test]
fn a_pictures_export_on_the_gpu_is_the_cpus() {
    if let Some(d) = apart(&sports(), Source::Display, &Settings::default()) {
        holds(d);
    }
}

/// A raw's scene, with the curves, the mixer, the vignette, the grain
/// and the output sharpen on, into Display P3 as a PNG.
#[test]
fn a_scenes_busy_export_on_the_gpu_is_the_cpus() {
    let settings = Settings {
        format: Format::Png,
        space: Space::DisplayP3,
        ..Settings::default()
    };
    if let Some(d) = apart(&busy(), Source::SCENE, &settings) {
        holds(d);
    }
}

/// What the shader does not draw as the CPU does is left to it.
#[test]
fn a_frame_the_gpu_does_not_draw_as_the_cpu_is_left_to_it() {
    let (w, h) = (300, 200);
    let image = picture(w, h);
    let edit = sports();
    let learned = HashMap::new();
    let loader = greycard_edit::NoStores;
    let check = |settings: Settings, source: (u32, u32), most: u32| {
        covers(
            &Frame {
                image: &image,
                edit: &edit,
                loader: &loader,
                source,
                settings: &settings,
                learned: &learned,
                guide: None,
                kind: Source::Display,
                white: None,
                planes: None,
            },
            most,
        )
    };
    let whole = (w as u32, h as u32);
    let at = Settings::default;
    assert_eq!(check(at(), whole, 8192), Ok(()));
    assert_eq!(
        check(
            Settings {
                model_input: true,
                ..at()
            },
            whole,
            8192
        ),
        Err(Refused::ModelInput)
    );
    assert_eq!(
        check(
            Settings {
                format: Format::Tiff,
                ..at()
            },
            whole,
            8192
        ),
        Err(Refused::NotEightBitColor)
    );
    assert_eq!(
        check(
            Settings {
                space: Space::GreyGamma22,
                ..at()
            },
            whole,
            8192
        ),
        Err(Refused::NotEightBitColor)
    );
    assert_eq!(
        check(
            Settings {
                space: Space::AdobeRgb,
                ..at()
            },
            whole,
            8192
        ),
        Err(Refused::NotSrgbCurve)
    );
    assert_eq!(
        check(
            Settings {
                long_edge: Some(200),
                ..at()
            },
            whole,
            8192
        ),
        Err(Refused::Resized)
    );
    // A long edge the frame is within is no resize.
    assert_eq!(
        check(
            Settings {
                long_edge: Some(300),
                ..at()
            },
            whole,
            8192
        ),
        Ok(())
    );
    assert_eq!(
        check(at(), (w as u32 + 10, h as u32), 8192),
        Err(Refused::Framed)
    );
    assert_eq!(check(at(), whole, 256), Err(Refused::TooLarge));
}
