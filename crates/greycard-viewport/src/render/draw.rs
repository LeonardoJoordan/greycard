use super::*;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    view: [f32; 2],
    image: [f32; 2],
    center: [f32; 2],
    frame_origin: [f32; 2],
    frame_size: [f32; 2],
    /// The plane's size, the rows of the plane-to-source matrix, the
    /// perspective's row in its xy (`Geometry::perspective`), and
    /// whether it resamples.
    plane: [f32; 2],
    turn0: [f32; 2],
    turn1: [f32; 2],
    persp: [f32; 4],
    /// Its x; y paints the sharpen's mask, from the source's alpha;
    /// z says the source is encoded sRGB already (the camera's JPEG
    /// in the culling loupe) and goes to the monitor's table and
    /// nowhere else; w says the picture goes through no table at all
    /// (`Through::Nothing`), or stops where the curves take it in
    /// (`Through::Tap`).
    cubic: [f32; 4],
    /// Its x: which clipping warnings to paint, 1 the shadows, 2 the
    /// highlights, 3 both (`Warn::bits`).
    clip: [f32; 4],
    zoom: f32,
    exposure: f32,
    curve: f32,
    contrast: f32,
    highlights: f32,
    shadows: f32,
    whites: f32,
    blacks: f32,
    mixer: f32,
    /// The color curves shift something.
    shaded: f32,
    /// How many local adjustments, and which one's mask to paint (its
    /// index plus one; nothing at zero).
    locals: f32,
    show_mask: f32,
    /// Global vibrance and saturation, in the same pass as the mixer.
    color: f32,
    saturation: f32,
    vibrance: f32,
    /// Quarter turns clockwise the source texture stands behind the
    /// source the view is in (`View::source_turn`). Also keeps `m0`
    /// 16-byte aligned.
    source_turn: f32,
    m0: [f32; 4],
    m1: [f32; 4],
    m2: [f32; 4],
    w0: [f32; 4],
    w1: [f32; 4],
    w2: [f32; 4],
    ok_in: [[f32; 4]; 3],
    ok_out: [[f32; 4]; 3],
    mix_hue: [[f32; 4]; 2],
    mix_sat: [[f32; 4]; 2],
    mix_lum: [[f32; 4]; 2],
    /// Amount (stops), midpoint, feather, roundness.
    vignette: [f32; 4],
    /// Amount, the lattice's level and how far through its octave the
    /// size is (`Grain::level`), then the kind's character
    /// (`grain.rs`): radius; spread, floor, tint, norm.
    grain0: [f32; 4],
    grain1: [f32; 4],
    /// The canvas outside the frame, encoded: the panel's choice, not
    /// the picture's, so it skips the display table.
    canvas: [f32; 4],
    /// The black and white: its switch in x, then the eight bands'
    /// weights. Global only, so no local carries one.
    bw: [f32; 4],
    bw_w: [[f32; 4]; 2],
    /// The global look's tint as a vector, its amount in its hue's
    /// direction, in x and y (`tint.rs`); each local adds its own.
    tint: [f32; 4],
    /// The tone equalizer's guide plane: in xy the source pixels its
    /// texture covers (its size times the source pixels to a texel),
    /// which the shader's `guide_at` reads the source pixels to a texel
    /// from, as `Guide::at` does; in z whether there is one.
    guide: [f32; 4],
    /// The frame's own range, its median and top in scene stops over
    /// mid grey (`Guide::range`), in x and y: where the highlights ramp
    /// sits (`finish::highlights_span`). A typical frame's when there
    /// is no plane, as the CPU has it. In z a merge's headroom
    /// (`finish::Kept`).
    frame_range: [f32; 4],
    /// The target pixel this view's top left corner sits at, for a
    /// view drawn into part of the target (the compare view's tiles);
    /// zero for the whole of it.
    tile: [f32; 4],
    /// The look table: its strength in x, its nodes an axis in y,
    /// which transfer function its input is in in z (`lut::Encoding`,
    /// in the shader's order) and a plain gamma's exponent in w.
    look: [f32; 4],
    /// What its first and last nodes stand for, per channel.
    look_min: [f32; 4],
    look_max: [f32; 4],
    /// The working space to the table's primaries and back, rows.
    look_in: [[f32; 4]; 3],
    look_out: [[f32; 4]; 3],
    /// The range masks: in x what of the picture a live shape reads,
    /// so the shader samples it once a pixel (`finish::sample`): 0
    /// nothing, 1 its lightness, 2 its color too, which is the mean
    /// about it. In y whether to draw the shown mask's weight alone,
    /// as grey, in place of the picture, for measuring it against the
    /// CPU's; in z the sample's exposure, the global one without the
    /// baseline.
    range: [f32; 4],
    /// The masks' Detail (`greycard_render::detail`): the airlight in xyz and in
    /// w whether there are planes to read; the gains and the dehaze's
    /// strength and floor; the develop's clip level in x (none under
    /// zero), the fade's start as a share of it in y, and Structure's
    /// gain in z.
    detail: [f32; 4],
    detail_k: [f32; 4],
    detail_clip: [f32; 4],
    /// The display curve's white where the frame's baseline puts the
    /// sensor's clip (`finish::White`): in scene light, in stops over
    /// mid grey, the shoulder's gain there, and AgX's shoulder scale.
    white: [f32; 4],
    /// AgX fitted to that white (`agx::shader_params`): its gain, its
    /// range, its pivot and its toe scale.
    agx: [f32; 4],
    /// In x whether the range masks read their own picture, the one
    /// from before the Detail section, rather than the source.
    range_sample: [f32; 4],
    /// In x the taps a side the shader averages over a pixel
    /// (`minify::taps`), in y the factor the texture is reduced by,
    /// in z a picture pixel's side in frame pixels, the grid the
    /// shader snaps to, where the view draws blocks, and 0 elsewhere,
    /// the bilinear (`magnify::blocked`), and in w a source texel in
    /// full-size develop pixels, the hue mean's reach (`set_reach`).
    minify: [f32; 4],
    /// In x the midtones (`Tone::midtones`): stops of shift by the
    /// guide plane's region, as the highlights and shadows are. In y
    /// the picture's acting grain Amount, which the masks' Amounts add
    /// to (`Grain::drawn`).
    tone: [f32; 4],
    /// The output sharpen: the picture's amount in x, and the draw's
    /// part in it in w (0 none, 1 the luminance, 2 the sharpened
    /// picture); the taps' spacing, the blurs' count, the luminance's
    /// margin, and the terms' count; each blur's standard deviation in
    /// target pixels and taps a side, a layer a lane; and each term's
    /// threshold and the layer it reads, -1 for none (`osharp`).
    osharp: [f32; 4],
    osharp_taps: [f32; 4],
    osharp_sigma: [f32; 4],
    osharp_n: [f32; 4],
    osharp_threshold: [f32; 4],
    osharp_reads: [f32; 4],
    /// The camera profile's tone curve, when it renders (curve 3): the
    /// gain before it in x, and the working space to linear ProPhoto
    /// and back, rows (`profile_tone::ProfileTone`).
    profile: [f32; 4],
    pro_in: [[f32; 4]; 3],
    pro_out: [[f32; 4]; 3],
    /// In x 1 where the vignette acts on the picture as shown, after
    /// the look table, rather than in the exposure
    /// (`vignette::Place`).
    vignette_place: [f32; 4],
    /// The output's gamut op as `greycard_render::gamut::Op::shader`
    /// hands it over, with cone space to the look table's primaries for
    /// its cube.
    g_rail: [f32; 4],
    g_bound: [f32; 4],
    g_roll: [f32; 4],
    g_srgb: [[f32; 4]; 3],
    g_unsrgb: [[f32; 4]; 3],
    g_from: [[f32; 4]; 3],
    g_lms: [[f32; 4]; 3],
    g_cube: [[f32; 4]; 3],
}

/// What of the picture and its overlays (the clipping paint, the
/// mask's and the sharpen's red, the proof's gamut grey) a draw writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Layer {
    Both,
    /// The picture with no overlay: what focus peaking measures and
    /// paints on.
    Bare,
    /// The overlays alone, every other pixel of the target left as it
    /// is: drawn over the peaking's paint.
    Overlays,
}

/// Where a draw goes in its target and what of it: into `rect` (x, y,
/// width, height) with the rest left as it is, or the whole target.
#[derive(Debug, Clone, Copy)]
struct Part {
    rect: Option<(u32, u32, u32, u32)>,
    layer: Layer,
}

impl Part {
    const WHOLE: Part = Part {
        rect: None,
        layer: Layer::Both,
    };
}

/// Which table a draw ends in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Through {
    /// The developed picture, to the monitor through the display
    /// table: the viewport and the navigator.
    Monitor,
    /// The developed picture's encoded values in the export space,
    /// what the file will hold, through no table: what the scopes bin
    /// and the readout under the pointer reads.
    Nothing,
    /// An encoded sRGB picture through its own table.
    Encoded,
    /// The developed picture stopped where the curves take it in: the
    /// encoded working-space values `tap` names, through no table.
    Tap(Tap),
}

impl Renderer {
    pub(super) fn make_target(&self, label: &str, width: u32, height: u32) -> gpu::Texture {
        self.device.create_texture(&gpu::TextureDescriptor {
            label: Some(label),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT
                | gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Draw the view into `target` through the viewport shader: to
    /// the monitor with `table`, or as the export space's encoded
    /// values without it.
    pub(super) fn draw(
        &self,
        encoder: &mut gpu::CommandEncoder,
        target: &gpu::Texture,
        v: &View,
        table: bool,
    ) {
        self.draw_layer(encoder, target, v, table, Layer::Both);
    }

    /// Draw the view into `target` stopped where `tap` says the curves
    /// take it in; an encoded source as [`Self::draw`] draws it.
    pub(super) fn draw_tap(
        &self,
        encoder: &mut gpu::CommandEncoder,
        target: &gpu::Texture,
        v: &View,
        tap: Tap,
    ) {
        let through = if self.encoded {
            Through::Encoded
        } else {
            Through::Tap(tap)
        };
        self.draw_source(encoder, target, v, self.shown(), through, Part::WHOLE);
    }

    /// [`Self::draw`], of `layer` alone.
    pub(super) fn draw_layer(
        &self,
        encoder: &mut gpu::CommandEncoder,
        target: &gpu::Texture,
        v: &View,
        table: bool,
        layer: Layer,
    ) {
        let through = match (self.encoded, table) {
            (true, _) => Through::Encoded,
            (false, true) => Through::Monitor,
            (false, false) => Through::Nothing,
        };
        self.draw_source(
            encoder,
            target,
            v,
            self.shown(),
            through,
            Part { rect: None, layer },
        );
    }

    /// The source with the size the view takes it at: its own full
    /// size, whatever the texture holds.
    fn shown(&self) -> Option<(&gpu::Texture, (u32, u32))> {
        self.source.as_ref().map(|s| (s, self.full))
    }

    /// The whole factor `texture` holds a picture of `full` reduced
    /// by: 1 where it holds it whole, else the one [`Self::upload`]
    /// and [`Self::encoded_texture`] reduce by on this device.
    pub(super) fn factor_of(&self, texture: &gpu::Texture, full: (u32, u32)) -> u32 {
        if (texture.width(), texture.height()) == full {
            1
        } else {
            reduce::factor(full.0, full.1, self.most_side)
        }
    }

    /// Draw the view of `source` into `target`, or into the part of it
    /// `part` says. An encoded source is sRGB bytes already and skips
    /// the look. The source comes with its full size, which the view's
    /// geometry is in; the shader reads the texture, reduced or not,
    /// where those pixels land in it.
    fn draw_source(
        &self,
        encoder: &mut gpu::CommandEncoder,
        target: &gpu::Texture,
        v: &View,
        source: Option<(&gpu::Texture, (u32, u32))>,
        through: Through,
        part: Part,
    ) {
        let Part { rect, layer } = part;
        let encoded = through == Through::Encoded;
        // The source the view is in: its full size, stood on end by
        // an odd turn the texture has not caught up with.
        let k = source.map_or(1, |(s, full)| self.factor_of(s, full));
        let image = source
            .map(|(_, (w, h))| {
                let (w, h) = (w as f32, h as f32);
                if v.source_turn % 2 == 1 {
                    [h, w]
                } else {
                    [w, h]
                }
            })
            .unwrap_or([1.0, 1.0]);
        let (ox, oy, tw, th) = rect.unwrap_or((0, 0, target.width(), target.height()));
        let m = self.output;
        let rail = greycard_render::agx::rail_weights_for(&m);
        let w = v.white;
        // The profile's curve renders a scene in the display curve's
        // place, and its white is the one the Whites aim at.
        let placed = v
            .profile_tone
            .as_ref()
            .filter(|_| v.source.is_scene())
            .map(|p| p.placed(v.source, &v.light));
        let profile = placed.as_ref();
        let display = greycard_render::finish::White::of(v.source, &v.light).under(profile);
        let (pro_in, pro_out) = greycard_render::profile_tone::ProfileTone::matrices();
        let agx = greycard_render::agx::shader_params(display.agx);
        // The output's gamut op at the source's thresholds, as the export
        // takes it (`finish_pixel_output`), and the look table's cube.
        let wide = |m: [[f32; 3]; 3]| m.map(|r| [r[0], r[1], r[2], 0.0]);
        let op = greycard_render::gamut::Op::for_output(
            &m,
            greycard_render::finish::gamut_params(v.source),
        );
        let (g_lanes, g_mats) = op.map_or(([[0.0; 4]; 3], [[[0.0; 3]; 3]; 4]), |op| op.shader());
        let to_lut = self.look.to_lut.map(|r| [r[0], r[1], r[2]]);
        let g_cube =
            greycard_render::gamut::Op::for_output(&to_lut, greycard_render::gamut::Params::CUBE)
                .map_or([[0.0; 3]; 3], |op| op.cone_to_output());
        // The grain's field and the picture's share of it, as the
        // export draws them; the shader takes a zero amount as none.
        let locals_shown = &v.locals[..v.locals.len().min(MAX_LOCALS)];
        let (grain, grain_amount, grain_base) =
            match greycard_render::finish::grain_drawn(&v.grain, locals_shown) {
                Some((g, base)) => (g, g.amount, base),
                None => (v.grain, 0.0, 0.0),
            };
        let params = Params {
            view: [tw as f32, th as f32],
            image,
            center: [v.center.0, v.center.1],
            frame_origin: [v.frame_origin.0, v.frame_origin.1],
            frame_size: [v.frame_size.0, v.frame_size.1],
            plane: [v.plane.0, v.plane.1],
            turn0: v.matrix[0],
            turn1: v.matrix[1],
            persp: [v.persp[0], v.persp[1], 0.0, 0.0],
            cubic: [
                if v.cubic { 1.0 } else { 0.0 },
                if v.show_sharpen { 1.0 } else { 0.0 },
                if encoded { 1.0 } else { 0.0 },
                match through {
                    Through::Nothing => 1.0,
                    Through::Tap(Tap::BeforeCurves) => 2.0,
                    Through::Tap(Tap::BeforeGlobalCurves) => 3.0,
                    Through::Tap(Tap::AfterCurves) => 4.0,
                    Through::Monitor | Through::Encoded => 0.0,
                },
            ],
            clip: [v.warn.bits() as f32, 0.0, 0.0, 0.0],
            zoom: v.zoom,
            exposure: v.source.baseline(&v.light) + v.light.exposure,
            // The shape, then 0 the display curve per channel, 1 a
            // clip, for a picture that has had its curve, 2 AgX.
            // 3 the camera profile's own curve, for a scene.
            curve: match (v.source, v.display_curve) {
                (Source::Scene(_), _) if profile.is_some() => 3.0,
                (Source::Scene(_), greycard_edit::DisplayCurve::Channels) => 0.0,
                (Source::Display, _) => 1.0,
                (Source::Scene(_), greycard_edit::DisplayCurve::Agx) => 2.0,
            },
            contrast: v.light.tone.contrast,
            highlights: v.light.tone.highlights,
            shadows: v.light.tone.shadows,
            whites: v.light.tone.whites,
            blacks: v.light.tone.blacks,
            mixer: if v.mixer.enabled { 1.0 } else { 0.0 },
            shaded: if v.curves.shaded { 1.0 } else { 0.0 },
            locals: v.locals.len().min(MAX_LOCALS) as f32,
            show_mask: v.show_mask.map(|i| i as f32 + 1.0).unwrap_or(0.0),
            color: if v.color.enabled { 1.0 } else { 0.0 },
            saturation: v.color.saturation,
            vibrance: v.color.vibrance,
            source_turn: f32::from(v.source_turn % 4),
            // The fourth lane carries the AgX output rail's luminance
            // weights for this output space (`agx::rail_weights_for`).
            m0: [m[0][0], m[0][1], m[0][2], rail[0]],
            m1: [m[1][0], m[1][1], m[1][2], rail[1]],
            m2: [m[2][0], m[2][1], m[2][2], rail[2]],
            w0: [w[0][0], w[0][1], w[0][2], 0.0],
            w1: [w[1][0], w[1][1], w[1][2], 0.0],
            w2: [w[2][0], w[2][1], w[2][2], 0.0],
            ok_in: self.oklab.to_lms.map(|r| [r[0], r[1], r[2], 0.0]),
            ok_out: self.oklab.from_lms.map(|r| [r[0], r[1], r[2], 0.0]),
            mix_hue: halves(&v.mixer.hue),
            mix_sat: halves(&v.mixer.saturation),
            mix_lum: halves(&v.mixer.luminance),
            // The amounts through the off-tests, as the export reads
            // them: the shader takes a zero amount as nothing to do.
            vignette: [
                if v.vignette.is_off() {
                    0.0
                } else {
                    v.vignette.amount
                },
                v.vignette.midpoint,
                v.vignette.feather,
                v.vignette.roundness,
            ],
            // The one field the export draws, the picture's or the
            // masks' alone (`finish::grain_drawn`), which the masks'
            // Amounts make stronger or weaker by the pixel.
            grain0: {
                let c = grain.kind.character();
                let (level, f) = grain.level();
                [grain_amount, level as f32, f, c.radius]
            },
            grain1: {
                let c = grain.kind.character();
                [c.spread, c.floor, c.tint, c.norm]
            },
            canvas: [v.canvas[0], v.canvas[1], v.canvas[2], 1.0],
            bw: [
                if v.bw.enabled { 1.0 } else { 0.0 },
                v.bw.strength,
                0.0,
                0.0,
            ],
            bw_w: halves(&v.bw.weights),
            tint: {
                let t = v.tint.vector();
                [t[0], t[1], 0.0, 0.0]
            },
            guide: self.guide_cover,
            frame_range: [
                self.frame_range[0],
                self.frame_range[1],
                v.source.headroom(),
                0.0,
            ],
            tile: [
                ox as f32,
                oy as f32,
                if layer == Layer::Bare { 1.0 } else { 0.0 },
                if layer == Layer::Overlays { 1.0 } else { 0.0 },
            ],
            look: self.look.params,
            look_min: self.look.min,
            look_max: self.look.max,
            look_in: self.look.to_lut,
            look_out: self.look.from_lut,
            range: [
                range_reads(&v.locals),
                if v.mask_alone { 1.0 } else { 0.0 },
                v.light.exposure,
                v.weigh_by.map(|k| k as f32 + 1.0).unwrap_or(0.0),
            ],
            detail: self.detail_meta,
            detail_k: [
                greycard_core::develop::local_contrast::TEXTURE_GAIN,
                greycard_core::develop::local_contrast::CLARITY_GAIN,
                greycard_core::develop::dehaze::FULL_STRENGTH,
                greycard_core::develop::dehaze::MIN_TRANSMISSION,
            ],
            detail_clip: [
                self.detail_clip[0],
                self.detail_clip[1],
                greycard_core::develop::local_contrast::STRUCTURE_GAIN,
                self.detail_clip[3],
            ],
            white: [display.white, display.stops, display.gain, agx[4]],
            agx: [agx[0], agx[1], agx[2], agx[3]],
            range_sample: [if self.has_sample() { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            minify: [
                minify::taps_at_most(v.zoom, self.most_taps) as f32,
                k as f32,
                if magnify::blocked(v.zoom, v.pixel, v.blocks) {
                    v.pixel
                } else {
                    0.0
                },
                self.mean_reach,
            ],
            tone: [v.light.tone.midtones, grain_base, 0.0, 0.0],
            osharp: [0.0; 4],
            osharp_taps: [0.0; 4],
            osharp_sigma: [0.0; 4],
            osharp_n: [0.0; 4],
            osharp_threshold: [0.0; 4],
            osharp_reads: [-1.0; 4],
            profile: [profile.map_or(1.0, |p| p.gain()), 0.0, 0.0, 0.0],
            pro_in: pro_in.map(|r| [r[0], r[1], r[2], 0.0]),
            pro_out: pro_out.map(|r| [r[0], r[1], r[2], 0.0]),
            vignette_place: [
                if v.vignette.on_display() { 1.0 } else { 0.0 },
                0.0,
                0.0,
                0.0,
            ],
            g_rail: g_lanes[0],
            g_bound: g_lanes[1],
            g_roll: g_lanes[2],
            g_srgb: wide(g_mats[0]),
            g_unsrgb: wide(g_mats[1]),
            g_from: wide(g_mats[2]),
            g_lms: wide(g_mats[3]),
            g_cube: wide(g_cube),
        };
        // The output sharpen on the developed picture drawn whole: not
        // on the camera's JPEG, nor a compare view's tile.
        let source = source.map(|(s, _)| s);
        let taps = source
            .filter(|_| !encoded && rect.is_none())
            .and_then(|_| osharp::Taps::of(v));
        // Off, its targets are let go of; not by a tapped analysis,
        // whose view has it off only because it stops before it.
        if osharp::Taps::of(v).is_none() && !matches!(through, Through::Tap(_)) {
            self.osharp.release();
        }
        // The overlays alone keep what they paint and discard every
        // other pixel: no sharpened picture is wanted of them.
        let taps = taps.filter(|_| layer != Layer::Overlays);
        // The tables as the shader has them: the tone table, then the
        // color shifts padded to vec4s.
        let mut tables = [[0.0f32; 4]; 2 * LUT_SIZE];
        tables[..LUT_SIZE].copy_from_slice(&v.curves.tone);
        for (t, c) in tables[LUT_SIZE..].iter_mut().zip(&v.curves.color) {
            *t = [c[0], c[1], 0.0, 0.0];
        }
        let curves_buffer = self.device.create_buffer(&gpu::BufferDescriptor {
            label: Some("viewport curves"),
            size: std::mem::size_of_val(&tables) as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&curves_buffer, 0, bytemuck::cast_slice(&tables));
        let LocalsGpu {
            params: local_params,
            tables: local_tables,
            shapes,
            ..
        } = locals_gpu(&v.locals, self.most_side, taps.as_ref().map(|t| &t.plan));
        let storage = |label: &str, bytes: &[u8]| {
            let buffer = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some(label),
                size: bytes.len() as u64,
                usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&buffer, 0, bytes);
            buffer
        };
        let locals_buffer = storage("viewport locals", bytemuck::cast_slice(&local_params));
        let local_tables_buffer =
            storage("viewport local tables", bytemuck::cast_slice(&local_tables));
        let shapes_buffer = storage("viewport shapes", bytemuck::cast_slice(&shapes));
        // The profile's curve, or one value where there is none, since
        // a binding is never empty.
        let profile_buffer = storage(
            "viewport profile curve",
            bytemuck::cast_slice(profile.map_or(&[0.0f32][..], |p| p.table())),
        );
        // One draw of the shader with `params` through `pipeline` into
        // `into`, the output sharpen's blur across read from `across`.
        let shade = |encoder: &mut gpu::CommandEncoder,
                     params: &Params,
                     pipeline: &gpu::RenderPipeline,
                     into: &gpu::Texture,
                     load: gpu::LoadOp<gpu::Color>,
                     across: &gpu::Texture| {
            // Each draw has its own uniform buffer, since two draws
            // share a submission.
            let params_buffer = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("viewport params"),
                size: std::mem::size_of::<Params>() as u64,
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue
                .write_buffer(&params_buffer, 0, bytemuck::bytes_of(params));
            let view = into.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("viewport"),
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: gpu::Operations {
                        load,
                        store: gpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                ..Default::default()
            });
            if rect.is_some() {
                pass.set_viewport(ox as f32, oy as f32, tw as f32, th as f32, 0.0, 1.0);
                pass.set_scissor_rect(ox, oy, tw, th);
            }
            let Some(source) = source else {
                return;
            };
            let source_view = source.create_view(&Default::default());
            let lut = if encoded {
                &self.lut_encoded
            } else {
                &self.lut
            };
            let lut_view = lut.create_view(&Default::default());
            let brushes_view = self.brushes.view();
            let wide_view = self.wide.view();
            let guide_view = self.guide.create_view(&Default::default());
            let detail_view = self.detail.create_view(&Default::default());
            let sharpen_view = self.sharpen.create_view(&Default::default());
            let sample_view = self.sample.create_view(&Default::default());
            let look_view = self.look.texture.create_view(&Default::default());
            let across_view = osharp::OutputSharpen::layers_view(across);
            let texture = |binding: u32, view| gpu::BindGroupEntry {
                binding,
                resource: gpu::BindingResource::TextureView(view),
            };
            let bind_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("viewport"),
                layout: &self.layout,
                entries: &[
                    gpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buffer.as_entire_binding(),
                    },
                    texture(1, &source_view),
                    gpu::BindGroupEntry {
                        binding: 2,
                        resource: gpu::BindingResource::Sampler(&self.sampler),
                    },
                    texture(3, &lut_view),
                    gpu::BindGroupEntry {
                        binding: 4,
                        resource: gpu::BindingResource::Sampler(&self.lut_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 5,
                        resource: curves_buffer.as_entire_binding(),
                    },
                    gpu::BindGroupEntry {
                        binding: 6,
                        resource: locals_buffer.as_entire_binding(),
                    },
                    gpu::BindGroupEntry {
                        binding: 7,
                        resource: local_tables_buffer.as_entire_binding(),
                    },
                    gpu::BindGroupEntry {
                        binding: 8,
                        resource: shapes_buffer.as_entire_binding(),
                    },
                    texture(9, &brushes_view),
                    texture(10, &guide_view),
                    texture(11, &look_view),
                    texture(12, &detail_view),
                    texture(13, &wide_view),
                    texture(14, &sharpen_view),
                    texture(15, &sample_view),
                    texture(16, &across_view),
                    gpu::BindGroupEntry {
                        binding: 17,
                        resource: profile_buffer.as_entire_binding(),
                    },
                ],
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        };
        // A tile is drawn over what the target holds, and so are the
        // overlays alone; the whole target starts from a clear.
        let load = if rect.is_some() || layer == Layer::Overlays {
            gpu::LoadOp::Load
        } else {
            gpu::LoadOp::Clear(gpu::Color {
                r: 0.004,
                g: 0.004,
                b: 0.004,
                a: 1.0,
            })
        };
        match taps {
            None => shade(
                encoder,
                &params,
                &self.pipeline,
                target,
                load,
                &self.osharp.none,
            ),
            // The luminance, its blur across, then the picture with
            // the blur down read from that.
            Some(t) => {
                // The luminance with a margin of the blur's reach past
                // each side of the target: drawn as the target's own
                // pixels are, moved in by the margin.
                let m = t.margin;
                let (lum, across) =
                    self.osharp
                        .targets(&self.device, tw + 2 * m, th + 2 * m, t.blurs.len() as u32);
                let ((sigma, n), (threshold, reads)) = (t.blur_lanes(), t.term_lanes());
                let first = Params {
                    osharp: [t.amount, 0.0, 0.0, 1.0],
                    osharp_taps: [t.step, t.blurs.len() as f32, m as f32, t.terms.len() as f32],
                    osharp_sigma: sigma,
                    osharp_n: n,
                    osharp_threshold: threshold,
                    osharp_reads: reads,
                    tile: [m as f32, m as f32, params.tile[2], params.tile[3]],
                    ..params
                };
                // Cleared to the mark past the picture's edge, as the
                // shader writes on the canvas (`OSHARP_PAST`).
                shade(
                    encoder,
                    &first,
                    &self.osharp.lum_pipeline,
                    &lum,
                    gpu::LoadOp::Clear(gpu::Color {
                        r: -1.0,
                        ..gpu::Color::BLACK
                    }),
                    &self.osharp.none,
                );
                self.osharp
                    .across(&self.device, &self.queue, encoder, (&lum, &across), &t);
                let last = Params {
                    osharp: [t.amount, 0.0, 0.0, 2.0],
                    tile: params.tile,
                    ..first
                };
                shade(encoder, &last, &self.pipeline, target, load, &across);
            }
        }
    }

    /// The developed picture on show, as uploaded or set: none while
    /// an encoded one (the camera's JPEG) stands in. Handed back to
    /// [`Renderer::set_source`] later, it shows again without another
    /// upload.
    pub fn developed(&self) -> Option<&gpu::Texture> {
        self.source.as_ref().filter(|_| !self.encoded)
    }

    /// Show a developed picture that is on the GPU already: an
    /// engine op's texture, the sharpen's mask in its alpha, at the
    /// texture's own size.
    pub fn set_source(&mut self, texture: gpu::Texture) {
        let full = (texture.width(), texture.height());
        self.set_source_sized(texture, full);
    }

    /// The developed picture's own size as its texture stands, which
    /// the view's geometry is in: the texture's, or more for a picture
    /// that went up reduced. Handed back with the texture to
    /// [`Self::set_source_sized`], the two show as they did.
    pub fn developed_size(&self) -> Option<(u32, u32)> {
        self.developed().map(|_| self.full)
    }

    /// [`Self::set_source`] of a texture that stands for a picture of
    /// `full`: one [`Self::developed`] gave back, reduced from it.
    pub fn set_source_sized(&mut self, texture: gpu::Texture, full: (u32, u32)) {
        self.full = full;
        if (texture.width(), texture.height()) == full {
            self.reduced_said = None;
        }
        self.source = Some(texture);
        self.encoded = false;
        // A new picture, perhaps of another shape: the readout under
        // the pointer reads nothing until its own analysis is back,
        // and no analysis taken of the last one is shown.
        self.scopes.pixels = None;
        self.scopes.new_source();
        self.redraw = true;
    }

    /// A picture of encoded sRGB bytes, RGBA, on the GPU: the camera's
    /// JPEG for the culling loupe. Shown through the monitor's table
    /// and nothing else of the shader. One past the device's textures
    /// goes up reduced to fit ([`reduce`]); its [`Tile`] names the
    /// size it was before, and the view stays in that.
    pub fn encoded_texture(&self, width: u32, height: u32, rgba: &[u8]) -> gpu::Texture {
        let k = reduce::factor(width, height, self.most_side);
        if k > 1 {
            let (rw, rh) = reduce::reduced_size(width, height, k);
            tracing::info!(
                "viewport: a {width}x{height} preview is past the device's {} a side; shown {k} times smaller, {rw}x{rh}",
                self.most_side
            );
            let reduced = reduce::bytes::<4>(rgba, width as usize, height as usize, k as usize);
            return self.encoded_texture(rw, rh, &reduced);
        }
        let texture = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("camera preview"),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba8Unorm,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            rgba,
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        texture
    }

    /// Draw `tiles` of encoded pictures, each its own view into its
    /// own rectangle of a `width` by `height` target: the culling
    /// loupe, and its compare view. The scopes read nothing of it.
    /// With `peaking`, the tiles' sharpest parts are painted in it,
    /// each tile measured on its own.
    pub fn render_encoded(
        &mut self,
        width: u32,
        height: u32,
        canvas: [f32; 3],
        tiles: &[Tile],
        peaking: Option<[f32; 3]>,
    ) -> gpu::Texture {
        let target = match &self.target {
            Some(t) if t.width() == width && t.height() == height => t.clone(),
            _ => {
                let t = self.make_target("viewport target", width, height);
                self.target = Some(t.clone());
                t
            }
        };
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("viewport"),
            });
        // The clear with nothing drawn, so a tile still waiting for
        // its picture shows the canvas.
        let blank = View {
            canvas,
            ..View::blank()
        };
        self.draw_source(
            &mut encoder,
            &target,
            &blank,
            None,
            Through::Encoded,
            Part::WHOLE,
        );
        for tile in tiles {
            self.draw_source(
                &mut encoder,
                &target,
                &tile.view,
                Some((tile.texture, tile.full)),
                Through::Encoded,
                Part {
                    rect: Some(tile.rect),
                    layer: Layer::Both,
                },
            );
        }
        if let Some(color) = peaking {
            let rects: Vec<_> = tiles
                .iter()
                .filter_map(|t| shown_rect(&t.view, t.rect))
                .take(MOST_RECTS)
                .collect();
            self.peak(&mut encoder, &target, &rects, color);
        }
        self.queue.submit(Some(encoder.finish()));
        target
    }

    /// The peaking passes over what `target` holds, made the first
    /// time they are wanted.
    fn peak(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        target: &gpu::Texture,
        rects: &[crate::peaking::Rect],
        color: [f32; 3],
    ) {
        let device = self.device.clone();
        let peaking = self
            .peaking
            .get_or_insert_with(|| peaking::Peaking::new(&device));
        peaking.encode(&device, &self.queue, encoder, target, rects, color);
    }

    /// Put a developed image on the GPU: as it is, or, past the
    /// device's textures, reduced by the smallest whole factor that
    /// fits ([`reduce`]). The view stays in the picture's own pixels;
    /// 1:1 then shows the reduced picture magnified.
    pub fn upload(&mut self, image: &Halves) {
        self.redraw = true;
        let full = (image.width, image.height);
        let k = reduce::factor(full.0, full.1, self.most_side);
        let reduced;
        let (w, h, halves) = if k > 1 {
            let (w, h) = reduce::reduced_size(full.0, full.1, k);
            if self.reduced_said != Some((full, k)) {
                tracing::info!(
                    "viewport: the {}x{} picture is past the device's {} a side; shown {k} times smaller, {w}x{h}, its geometry in its own pixels",
                    full.0,
                    full.1,
                    self.most_side
                );
                self.reduced_said = Some((full, k));
            }
            reduced =
                reduce::halves::<4>(&image.pixels, full.0 as usize, full.1 as usize, k as usize);
            (w, h, &reduced)
        } else {
            self.reduced_said = None;
            (full.0, full.1, &image.pixels)
        };
        let texture = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("developed"),
            size: gpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_DST
                | gpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            bytemuck::cast_slice(halves),
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            gpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.source = Some(texture);
        self.full = full;
        self.encoded = false;
        // A new picture, perhaps of another shape: the readout under
        // the pointer reads nothing until its own analysis is back,
        // and no analysis taken of the last one is shown.
        self.scopes.pixels = None;
        self.scopes.new_source();
        self.redraw = true;
    }

    /// A developed picture already on the device as the source: what
    /// [`Self::upload`] would make of it, RGBA half floats within the
    /// device's textures, made there (the export's model preview,
    /// resized on the device). The caller has checked its size.
    pub fn use_source(&mut self, texture: gpu::Texture) {
        self.reduced_said = None;
        self.full = (texture.width(), texture.height());
        self.source = Some(texture);
        self.encoded = false;
        self.scopes.pixels = None;
        self.scopes.new_source();
        self.redraw = true;
    }

    /// The whole factor the source went up reduced by: 1 for one that
    /// fit the device as it is.
    pub fn reduced_by(&self) -> u32 {
        match &self.source {
            Some(s) if !self.encoded => self.factor_of(s, self.full),
            _ => 1,
        }
    }

    /// Draw the view: `width` by `height` display pixels, `zoom` display
    /// pixels per image pixel, the image pixel `center` in the middle.
    pub fn render(&mut self, width: u32, height: u32, v: &View) -> (gpu::Texture, bool) {
        self.sync_sample(v);
        let same = !self.redraw
            && self
                .drawn
                .as_ref()
                .is_some_and(|(w, h, d)| *w == width && *h == height && d == v);
        if same && let Some(t) = &self.target {
            return (t.clone(), false);
        }
        if std::env::var_os("GREYCARD_UI_TIMING").is_some() {
            let why = if self.redraw {
                "flag".to_string()
            } else if let Some((w, h, d)) = &self.drawn {
                if *w != width || *h != height {
                    "size".to_string()
                } else {
                    let mut f = Vec::new();
                    macro_rules! diff { ($($n:ident),*) => { $( if d.$n != v.$n { f.push(stringify!($n)); } )* } }
                    diff!(
                        zoom,
                        pixel,
                        blocks,
                        center,
                        light,
                        mixer,
                        color,
                        bw,
                        tint,
                        matrix,
                        persp,
                        plane,
                        cubic,
                        frame_origin,
                        frame_size,
                        curves,
                        white,
                        locals,
                        show_mask,
                        show_sharpen,
                        mask_alone,
                        weigh_by,
                        vignette,
                        grain,
                        output_sharpen,
                        warn,
                        peaking,
                        canvas,
                        source,
                        display_curve,
                        source_turn
                    );
                    format!("{f:?}")
                }
            } else {
                "first".to_string()
            };
            tracing::info!("viewport drawn: {why}");
        }
        self.redraw = false;
        self.drawn = Some((width, height, v.clone()));
        // For their rasters alone: no sharpen's terms.
        let locals = locals_gpu(&v.locals, self.most_side, None);
        self.brushes
            .sync(&self.device, &self.queue, &locals.rasters);
        self.wide.sync(&self.device, &self.queue, &locals.wide);
        let target = match &self.target {
            Some(t) if t.width() == width && t.height() == height => t.clone(),
            _ => {
                let t = self.make_target("viewport target", width, height);
                self.target = Some(t.clone());
                t
            }
        };
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("viewport"),
            });
        if let Some(color) = v.peaking {
            // The picture bare, the peaks painted on it, and the
            // overlays over the paint, so neither the clipping paint
            // nor a mask's red is taken for detail, and both still
            // show.
            self.draw_layer(&mut encoder, &target, v, true, Layer::Bare);
            let rects: Vec<_> = shown_rect(v, (0, 0, width, height)).into_iter().collect();
            self.peak(&mut encoder, &target, &rects, color);
            let overlays = v.warn != Warn::default()
                || v.show_mask.is_some()
                || v.show_sharpen
                || self.gamut_marks;
            if overlays {
                self.draw_layer(&mut encoder, &target, v, true, Layer::Overlays);
            }
        } else {
            self.draw(&mut encoder, &target, v, true);
        }
        self.queue.submit(Some(encoder.finish()));
        (target, true)
    }

    /// The target as an 8-bit sRGB image, for a screenshot.
    pub fn read_back(&self, texture: &gpu::Texture) -> Result<image::RgbaImage> {
        let (w, h) = (texture.width(), texture.height());
        let row = (w * 4).div_ceil(256) * 256;
        let buffer = self.device.create_buffer(&gpu::BufferDescriptor {
            label: Some("read back"),
            size: (row * h) as u64,
            usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("read back"),
            });
        encoder.copy_texture_to_buffer(
            gpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            gpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            gpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let submitted = self.queue.submit(Some(encoder.finish()));
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(gpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        // This copy and what the queue ran before it, not what another
        // thread's export frame submitted since.
        let waited = gpu::PollType::Wait {
            submission_index: Some(submitted),
            timeout: None,
        };
        crate::lost::poll(&self.device, waited)
            .map_err(anyhow::Error::msg)
            .context("waiting for the read back")?;
        rx.recv()
            .context("map callback")?
            .context("mapping the read back buffer")?;
        let data = slice
            .get_mapped_range()
            .context("reading the read back buffer")?;
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            out.extend_from_slice(&data[(y * row) as usize..(y * row + w * 4) as usize]);
        }
        drop(data);
        buffer.unmap();
        image::RgbaImage::from_raw(w, h, out).context("read back size")
    }
}
