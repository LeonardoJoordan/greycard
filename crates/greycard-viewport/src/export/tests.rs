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

/// Two hues the mixer moves apart, an orange and a blue, in blocks of
/// two pixels over a ramp of value: what a pixel's mean hue reads
/// depends on how far the box about it reaches.
fn hues(w: usize, h: usize) -> WorkingImage {
    let data = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let value = 0.05 + 0.5 * (x + y) as f32 / (w + h) as f32;
            let px = if (x / 2 + y / 2) % 2 == 0 {
                [0.9, 0.45, 0.12]
            } else {
                [0.15, 0.3, 0.85]
            };
            px.map(|v| v * value)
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
    // A model's input: the shader keeps the curves' round trip the CPU
    // keeps for one.
    assert_eq!(
        check(
            Settings {
                model_input: true,
                ..at()
            },
            whole,
            8192
        ),
        Ok(())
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
    // The whole frame made smaller, under masks the smaller picture
    // would place elsewhere: the CPU's.
    let larger = (w as u32 * 3 / 2, h as u32 * 3 / 2);
    assert_eq!(check(at(), larger, 8192), Err(Refused::Framed));
}

/// The whole frame made smaller is drawn only where the draw places
/// nothing on it, and only where it is the frame fitted, not a part.
#[test]
fn a_smaller_frame_is_drawn_only_with_nothing_placed_on_it() {
    let (w, h) = (300, 200);
    let image = picture(w, h);
    let learned = HashMap::new();
    let loader = greycard_edit::NoStores;
    let (plain, settings) = export::model_view(&busy(), None);
    let check = |edit: &Edit, source: (u32, u32)| {
        covers(
            &Frame {
                image: &image,
                edit,
                loader: &loader,
                source,
                settings: &settings,
                learned: &learned,
                guide: None,
                kind: Source::Display,
                white: None,
                planes: None,
            },
            8192,
        )
    };
    assert_eq!(check(&plain, (450, 300)), Ok(()));
    // Not the frame's shape: a part of it.
    assert_eq!(check(&plain, (450, 400)), Err(Refused::Framed));
    // Larger than the frame.
    assert_eq!(check(&plain, (200, 133)), Err(Refused::Framed));
    let placing: [fn(&mut Edit); 4] = [
        |e| e.adjustments = sports().adjustments,
        |e| e.vignette = busy().vignette,
        |e| e.grain = busy().grain,
        |e| e.output_sharpen = busy().output_sharpen,
    ];
    for place in placing {
        let mut edit = plain.clone();
        place(&mut edit);
        assert_eq!(check(&edit, (450, 300)), Err(Refused::Framed));
    }
}

/// The models' preview: the global look of a busy edit (the mixer
/// on, whose hue is read from a box that spans the same part of the
/// scene at any size) over a picture two thirds of the frame, as a
/// model's input. The GPU's is the CPU's, as `render_framed` draws it
/// for the masks.
#[test]
fn a_models_preview_on_the_gpu_is_the_cpus() {
    let Some((device, queue)) = device("the models' preview on the GPU") else {
        return;
    };
    let (w, h) = (300, 200);
    let source = (450, 300);
    let image = hues(w, h);
    let (edit, settings) = export::model_view(&busy(), None);
    assert!(!edit.mixer.is_identity(), "the hue's box is read");
    let learned = HashMap::new();
    let loader = greycard_edit::NoStores;
    let frame = Frame {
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
    };
    let mut finisher = Finisher::new(&device, &queue).expect("the pipelines");
    let gpu = finisher
        .render(&frame)
        .expect("the device")
        .expect("a preview the GPU takes");
    let cpu = |reach_of: (u32, u32)| {
        export::render_framed(
            &image,
            reach_of.0 as f32,
            reach_of.0 as f32,
            &edit,
            &loader,
            reach_of,
            &settings,
            &learned,
            f32::INFINITY,
            None,
            Source::Display,
            None,
            None,
        )
    };
    let measure = |cpu: &Rendered| {
        let (g, c) = (eight(&gpu), eight(cpu));
        assert_eq!(g.len(), c.len());
        let diffs: Vec<u8> = g.iter().zip(c).map(|(a, b)| a.abs_diff(*b)).collect();
        let mean = diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / diffs.len() as f64;
        let most = diffs.iter().copied().max().unwrap_or(0);
        let over = diffs.iter().filter(|&&d| d > 2).count() as f64 / diffs.len() as f64;
        eprintln!(
            "mean {mean:.3} levels, most {most}, {:.4}% over two",
            over * 100.0
        );
        (mean, most, over)
    };
    let scaled = measure(&cpu(source));
    holds(scaled);
    // The same picture taken as the frame's own size reads its hue
    // from the plain 5x5 and comes out elsewhere: the box's reach is
    // what the two agree on.
    let unscaled = measure(&cpu((w as u32, h as u32)));
    assert!(
        unscaled.0 > 4.0 * scaled.0 && unscaled.1 > scaled.1,
        "the reach changes the preview: {unscaled:?} against {scaled:?}"
    );
}

/// The models' preview made smaller on the device and drawn from
/// there, nothing read back between: the CPU's preview of the whole
/// develop, resized by its Lanczos and then finished
/// (`export::render_framed` with the preview's long side).
#[test]
fn a_models_preview_resized_on_the_gpu_is_the_cpus() {
    let Some((device, queue)) = device("the models' preview resized on the GPU") else {
        return;
    };
    let source = (450u32, 300u32);
    let image = hues(source.0 as usize, source.1 as usize);
    let size = export::fit_size(450, 300, Some(300)).expect("made smaller");
    let (edit, settings) = export::model_view(&busy(), None);
    let learned = HashMap::new();
    let loader = greycard_edit::NoStores;
    let frame = Frame {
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
    };
    let mut finisher = Finisher::new(&device, &queue).expect("the pipelines");
    let prepared = prepare_resized(&frame, size, finisher.most_side()).expect("taken");
    let (gpu, whole) = finisher
        .draw_resized(&image, &prepared, greycard_render::lanczos::taps, true)
        .expect("the device");
    let whole = whole.expect("the whole picture kept");
    let (cpu_edit, cpu_settings) = export::model_view(&busy(), Some(300));
    let cpu = export::render_framed(
        &image,
        source.0 as f32,
        source.0 as f32,
        &cpu_edit,
        &loader,
        source,
        &cpu_settings,
        &learned,
        f32::INFINITY,
        None,
        Source::Display,
        None,
        None,
    );
    assert_eq!((cpu.width, cpu.height), size);
    assert_eq!((gpu.width, gpu.height), size);
    let (g, c) = (eight(&gpu), eight(&cpu));
    let diffs: Vec<u8> = g.iter().zip(c).map(|(a, b)| a.abs_diff(*b)).collect();
    let mean = diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / diffs.len() as f64;
    let most = diffs.iter().copied().max().unwrap_or(0);
    let over = diffs.iter().filter(|&&d| d > 2).count() as f64 / diffs.len() as f64;
    eprintln!(
        "mean {mean:.3} levels, most {most}, {:.4}% over two",
        over * 100.0
    );
    holds((mean, most, over));
    // The frame's finish drawn from the picture kept on the device is
    // the one drawn from its own upload, bit for bit, on this finisher
    // or another.
    let edit = busy();
    let settings = Settings::default();
    let full = Frame {
        edit: &edit,
        settings: &settings,
        ..frame
    };
    let uploaded = finisher
        .render(&full)
        .expect("the device")
        .expect("a frame the GPU takes");
    let mut other = Finisher::new(&device, &queue).expect("the pipelines");
    for finisher in [&mut finisher, &mut other] {
        let prepared = prepare_resident(&full, &whole, finisher.most_side()).expect("taken");
        let kept = finisher
            .draw_resident(&whole, &prepared)
            .expect("the device");
        assert_eq!((kept.width, kept.height), (uploaded.width, uploaded.height));
        assert!(eight(&kept) == eight(&uploaded), "the same finish");
    }
    // Not this picture's size: refused, and the frame is uploaded.
    let cut = hues(300, 200);
    let other_frame = Frame {
        image: &cut,
        source: (300, 200),
        ..full
    };
    assert_eq!(
        prepare_resident(&other_frame, &whole, 8192).err(),
        Some(Refused::Framed)
    );
}

/// A preview is resized only from the develop's whole frame, and as
/// the CPU would draw the picture it makes.
#[test]
fn a_preview_is_resized_only_from_the_whole_frame() {
    let source = (450u32, 300u32);
    let image = hues(450, 300);
    let cut = hues(400, 300);
    let (edit, settings) = export::model_view(&busy(), None);
    let learned = HashMap::new();
    let loader = greycard_edit::NoStores;
    let frame = |image| Frame {
        image,
        edit: &edit,
        loader: &loader,
        source,
        settings: &settings,
        learned: &learned,
        guide: None,
        kind: Source::Display,
        white: None,
        planes: None,
    };
    assert!(prepare_resized(&frame(&image), (300, 200), 8192).is_ok());
    assert_eq!(
        prepare_resized(&frame(&cut), (300, 225), 8192).err(),
        Some(Refused::Framed)
    );
    // Not the whole frame fitted: another shape.
    assert_eq!(
        prepare_resized(&frame(&image), (300, 150), 8192).err(),
        Some(Refused::Framed)
    );
    // Something placed on the frame, which the smaller picture would
    // put elsewhere.
    let placed = sports();
    assert_eq!(
        prepare_resized(
            &Frame {
                edit: &placed,
                ..frame(&image)
            },
            (300, 200),
            8192
        )
        .err(),
        Some(Refused::Framed)
    );
}

/// Where a full-size frame's time goes on the GPU's finish: the CPU's
/// preparation, the upload, the draw, the read back and the copy to
/// RGB, for a 3024x2016 frame under a sports batch's edit. A
/// measurement, not a check: `cargo test --release -p greycard-viewport
/// -- --ignored --nocapture a_frames_finish_timed`.
#[test]
#[ignore = "a measurement"]
fn a_frames_finish_timed() {
    use std::time::Instant;
    let Some((device, queue)) = device("the export's finish, timed") else {
        return;
    };
    let (w, h) = (3024, 2016);
    let image = picture(w, h);
    let aspect = h as f32 / w as f32;
    let learned = masks(aspect);
    let guide = greycard_render::finish::guide_plane(&image).with_picture(Some(Arc::new(
        greycard_render::refine::mask_picture(&image),
    )));
    let loader = greycard_edit::NoStores;
    let edit = sports();
    let settings = Settings::default();
    let frame = Frame {
        image: &image,
        edit: &edit,
        loader: &loader,
        source: (w as u32, h as u32),
        settings: &settings,
        learned: &learned,
        guide: Some(&guide),
        kind: Source::Display,
        white: None,
        planes: None,
    };
    let mut finisher = Finisher::new(&device, &queue).expect("the pipelines");
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    // This thread's minor page faults so far (`proc(5)`, field 10).
    let faults = || -> u64 {
        let stat = std::fs::read_to_string("/proc/thread-self/stat").unwrap_or_default();
        let after = stat.rsplit_once(')').map_or("", |(_, r)| r);
        after
            .split_whitespace()
            .nth(7)
            .and_then(|f| f.parse().ok())
            .unwrap_or(0)
    };
    for round in 0..8 {
        let f0 = faults();
        let t = Instant::now();
        let prepared = prepare(&frame, finisher.most_side()).expect("taken");
        let prepare_ms = ms(t);
        let renderer = &mut finisher.renderer;
        let t = Instant::now();
        renderer.upload(prepared.halves.as_ref().expect("half floats"));
        renderer.set_look(prepared.look.as_ref());
        renderer.set_output(prepared.output);
        renderer.set_reach(prepared.reach);
        renderer.set_guide(prepared.guide);
        renderer.set_detail(prepared.planes);
        let _ = device.poll(gpu::PollType::wait_indefinitely());
        let upload_ms = ms(t);
        let f1 = faults();
        let t = Instant::now();
        let target = renderer.render(w as u32, h as u32, &prepared.view).0;
        let _ = device.poll(gpu::PollType::wait_indefinitely());
        let draw_ms = ms(t);
        let f2 = faults();
        let t = Instant::now();
        let shown = renderer.read_back(&target).expect("read back");
        let read_ms = ms(t);
        let f3 = faults();
        let t = Instant::now();
        let rgb: Vec<u8> = shown
            .as_raw()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect();
        let rgb_ms = ms(t);
        assert_eq!(rgb.len(), w * h * 3);
        let f4 = faults();
        eprintln!(
            "round {round}: prepare {prepare_ms:.1} ms, upload {upload_ms:.1}, draw {draw_ms:.1}, read back {read_ms:.1}, to RGB {rgb_ms:.1}; \
             page faults: prepare and upload {}, draw {}, read back {}, to RGB {}",
            f1 - f0,
            f2 - f1,
            f3 - f2,
            f4 - f3
        );
    }
}
