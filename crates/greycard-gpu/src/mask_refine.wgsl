struct Params {
    width: u32,
    height: u32,
    radius: u32,
    eps: f32,
    mask_size: vec2<u32>,
    output_size: vec2<u32>,
    mask_scale: vec2<f32>,
    output_scale: vec2<f32>,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> guide: array<f32>;
@group(0) @binding(2) var<storage, read> mask: array<f32>;
@group(0) @binding(3) var<storage, read_write> rows: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> coefficients: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> output_mask: array<u32>;
@group(0) @binding(6) var<storage, read_write> aligned: array<f32>;

fn inside(at: vec3<u32>) -> bool {
    return at.x < p.width && at.y < p.height;
}

fn low(position: u32) -> u32 {
    return position - min(position, p.radius);
}

struct Sample {
    lo: vec2<u32>,
    hi: vec2<u32>,
    weight: vec2<f32>,
}

fn sample_at(at: vec2<u32>, size: vec2<u32>, scale: vec2<f32>) -> Sample {
    let f = max((vec2<f32>(at) + 0.5) * scale - 0.5, vec2<f32>(0.0));
    let last = size - 1u;
    let lo = min(vec2<u32>(f), last);
    return Sample(lo, min(lo + 1u, last), f - vec2<f32>(lo));
}

fn bilinear(w: vec2<f32>, tl: f32, tr: f32, bl: f32, br: f32) -> f32 {
    let top = tl + (tr - tl) * w.x;
    let bottom = bl + (br - bl) * w.x;
    return top + (bottom - top) * w.y;
}

@compute @workgroup_size(16, 8)
fn align_mask(@builtin(global_invocation_id) at: vec3<u32>) {
    if !inside(at) { return; }
    let s = sample_at(at.xy, p.mask_size, p.mask_scale);
    let top = s.lo.y * p.mask_size.x;
    let bottom = s.hi.y * p.mask_size.x;
    aligned[at.y * p.width + at.x] = bilinear(
        s.weight, mask[top + s.lo.x], mask[top + s.hi.x],
        mask[bottom + s.lo.x], mask[bottom + s.hi.x]
    );
}

@compute @workgroup_size(16, 8)
fn stats_rows(@builtin(global_invocation_id) at: vec3<u32>) {
    if !inside(at) { return; }
    let row = at.y * p.width;
    let start = low(at.x);
    let end = min(at.x + p.radius + 1u, p.width);
    var sum = vec4<f32>(0.0);
    for (var x = start; x < end; x++) {
        let i = guide[row + x];
        let m = aligned[row + x];
        sum += vec4<f32>(i, m, i * i, i * m);
    }
    rows[row + at.x] = sum / f32(end - start);
}

@compute @workgroup_size(16, 8)
fn stats_cols(@builtin(global_invocation_id) at: vec3<u32>) {
    if !inside(at) { return; }
    let start = low(at.y);
    let end = min(at.y + p.radius + 1u, p.height);
    var sum = vec4<f32>(0.0);
    for (var y = start; y < end; y++) {
        sum += rows[y * p.width + at.x];
    }
    let mean = sum / f32(end - start);
    let variance = mean.z - mean.x * mean.x;
    let covariance = mean.w - mean.x * mean.y;
    let a = covariance / (variance + p.eps);
    coefficients[at.y * p.width + at.x] = vec2<f32>(a, mean.y - a * mean.x);
}

@compute @workgroup_size(16, 8)
fn coefficient_rows(@builtin(global_invocation_id) at: vec3<u32>) {
    if !inside(at) { return; }
    let row = at.y * p.width;
    let start = low(at.x);
    let end = min(at.x + p.radius + 1u, p.width);
    var sum = vec2<f32>(0.0);
    for (var x = start; x < end; x++) {
        sum += coefficients[row + x];
    }
    rows[row + at.x] = vec4<f32>(sum / f32(end - start), 0.0, 0.0);
}

@compute @workgroup_size(16, 8)
fn finish(@builtin(global_invocation_id) at: vec3<u32>) {
    if !inside(at) { return; }
    let start = low(at.y);
    let end = min(at.y + p.radius + 1u, p.height);
    var sum = vec2<f32>(0.0);
    for (var y = start; y < end; y++) {
        sum += rows[y * p.width + at.x].xy;
    }
    let mean = sum / f32(end - start);
    let k = at.y * p.width + at.x;
    aligned[k] = clamp(mean.x * guide[k] + mean.y, 0.0, 1.0);
}

// Pack four pixels into each word so the readback is the final mask's
// bytes. The last word can straddle a row or end with padding.
@compute @workgroup_size(256)
fn pack_output(@builtin(global_invocation_id) at: vec3<u32>) {
    let total = p.output_size.x * p.output_size.y;
    let first = at.x * 4u;
    if first >= total { return; }
    var word = 0u;
    for (var i = 0u; i < 4u && first + i < total; i++) {
        let index = first + i;
        let pixel = vec2<u32>(index % p.output_size.x, index / p.output_size.x);
        let s = sample_at(pixel, vec2<u32>(p.width, p.height), p.output_scale);
        let top = s.lo.y * p.width;
        let bottom = s.hi.y * p.width;
        let value = bilinear(
            s.weight, aligned[top + s.lo.x], aligned[top + s.hi.x],
            aligned[bottom + s.lo.x], aligned[bottom + s.hi.x]
        );
        let byte = u32(floor(clamp(value, 0.0, 1.0) * 255.0 + 0.5));
        word |= byte << (8u * i);
    }
    output_mask[at.x] = word;
}
