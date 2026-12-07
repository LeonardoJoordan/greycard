struct Size {
    width: u32,
    output_width: u32,
    output_height: u32,
    padding: u32,
}

struct Tap {
    first: u32,
    start: u32,
    count: u32,
}

@group(0) @binding(0) var<uniform> size: Size;
@group(0) @binding(1) var<storage, read> image: array<f32>;
@group(0) @binding(2) var<storage, read_write> tall: array<f32>;
@group(0) @binding(3) var<storage, read_write> fitted: array<f32>;
@group(0) @binding(4) var<storage, read> down: array<Tap>;
@group(0) @binding(5) var<storage, read> down_weights: array<f32>;
@group(0) @binding(6) var<storage, read> across: array<Tap>;
@group(0) @binding(7) var<storage, read> across_weights: array<f32>;

// Observe the product's f32 representation before adding it, as the
// CPU does. Normalize a negative zero to the accumulator's zero so
// the multiply and the following add cannot contract into an FMA.
fn term(rgb: vec3<f32>, weight: f32) -> vec3<f32> {
    let bits = bitcast<vec3<u32>>(rgb * weight);
    return bitcast<vec3<f32>>(select(bits, vec3<u32>(0u), bits == vec3<u32>(0x80000000u)));
}

@compute @workgroup_size(16, 8)
fn columns(@builtin(global_invocation_id) at: vec3<u32>) {
    if at.x >= size.width || at.y >= size.output_height { return; }
    let t = down[at.y];
    var rgb = vec3<f32>(0.0);
    for (var k = 0u; k < t.count; k++) {
        let i = ((t.first + k) * size.width + at.x) * 3u;
        rgb += term(vec3<f32>(image[i], image[i + 1u], image[i + 2u]), down_weights[t.start + k]);
    }
    let o = (at.y * size.width + at.x) * 3u;
    tall[o] = rgb.x;
    tall[o + 1u] = rgb.y;
    tall[o + 2u] = rgb.z;
}

@compute @workgroup_size(16, 8)
fn rows(@builtin(global_invocation_id) at: vec3<u32>) {
    if at.x >= size.output_width || at.y >= size.output_height { return; }
    let t = across[at.x];
    var rgb = vec3<f32>(0.0);
    for (var k = 0u; k < t.count; k++) {
        let i = (at.y * size.width + t.first + k) * 3u;
        rgb += term(vec3<f32>(tall[i], tall[i + 1u], tall[i + 2u]), across_weights[t.start + k]);
    }
    let o = (at.y * size.output_width + at.x) * 3u;
    fitted[o] = rgb.x;
    fitted[o + 1u] = rgb.y;
    fitted[o + 2u] = rgb.z;
}

// The output as the viewport takes a picture (`Halves::from_image`):
// half floats, let in finite as `image::admit` lets them (a NaN to
// zero, anything past a half's largest held there), alpha zero.
@group(1) @binding(0) var packed: texture_storage_2d<rgba16float, write>;

const SAMPLE_LIMIT: f32 = 65504.0;

fn admit(v: f32) -> f32 {
    // By its bits: a shader may take a float compared with itself as
    // never a NaN.
    if (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u { return 0.0; }
    return clamp(v, -SAMPLE_LIMIT, SAMPLE_LIMIT);
}

// `v` rounded to the nearest half float, ties to even, as the CPU's
// `f16::from_f32` rounds: the device's own conversion on a store may
// cut toward zero instead. Exact in a half, the store keeps it as it
// is. `v` is admitted, inside a half's range.
fn half_rounded(v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    let magnitude = bits & 0x7fffffffu;
    if magnitude < 0x38800000u {
        // Under a half's smallest normal: whole steps of 2^-24, where
        // `round` takes a tie to even.
        return round(v * 16777216.0) / 16777216.0;
    }
    // Thirteen bits fewer in the mantissa, a tie to the even one; a
    // carry goes on into the exponent, as it should.
    let rounded = (magnitude + 0xfffu + ((magnitude >> 13u) & 1u)) & ~0x1fffu;
    return bitcast<f32>((bits & 0x80000000u) | rounded);
}

@compute @workgroup_size(16, 8)
fn pack(@builtin(global_invocation_id) at: vec3<u32>) {
    if at.x >= size.output_width || at.y >= size.output_height { return; }
    let o = (at.y * size.output_width + at.x) * 3u;
    let rgb = vec3<f32>(
        half_rounded(admit(fitted[o])),
        half_rounded(admit(fitted[o + 1u])),
        half_rounded(admit(fitted[o + 2u])),
    );
    textureStore(packed, vec2<i32>(i32(at.x), i32(at.y)), vec4<f32>(rgb, 0.0));
}

// The input itself, whole, packed as `pack` packs the output: the
// picture at its full size for the finish to draw from later.
@compute @workgroup_size(16, 8)
fn pack_whole(@builtin(global_invocation_id) at: vec3<u32>) {
    let dims = textureDimensions(packed);
    if at.x >= dims.x || at.y >= dims.y { return; }
    let i = (at.y * size.width + at.x) * 3u;
    let rgb = vec3<f32>(
        half_rounded(admit(image[i])),
        half_rounded(admit(image[i + 1u])),
        half_rounded(admit(image[i + 2u])),
    );
    textureStore(packed, vec2<i32>(i32(at.x), i32(at.y)), vec4<f32>(rgb, 0.0));
}
