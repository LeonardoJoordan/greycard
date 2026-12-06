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
