// BloodSR WebGPU input preprocess: RGBA8 tile -> FP16 (or FP32 fallback) NHWC f16vec4.
// Exact border semantics: (px - in_mean) * in_scale, alpha forced to 0 so conv_1 never leaks it.
enable f16;

struct Params {
    src: vec4<u32>,   // src0, src1, src2, dst (byte offsets in arena)
    wb: vec4<u32>,    // weight, bias, aux (byte offsets in slab), width
    dims: vec4<u32>,  // height, reserved...
    pad: vec4<u32>,
};
@group(0) @binding(0) var<uniform> pc: Params;
@group(0) @binding(1) var<storage, read_write> arena: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> weights: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> consts: array<f32>;
@group(0) @binding(4) var<storage, read> raw_in: array<u32>;
@group(0) @binding(5) var<storage, read_write> raw_out: array<u32>;

// BSR_STORAGE_BEGIN
fn storage_to_f32(v: vec4<f16>) -> vec4<f32> { return vec4<f32>(v); }
fn f32_to_storage(v: vec4<f32>) -> vec4<f16> { return vec4<f16>(v); }
// BSR_STORAGE_END

override IN_C4: u32 = 1u;
override OUT_C4: u32 = 1u;
override ACT_KIND: u32 = 0u;
override EPILOGUE_FLAGS: u32 = 0u;
override ALPHA_BITS: u32 = 0u;
override ELEM_BYTES: u32 = 8u;

const ACT_NONE: u32 = 0u;

fn unpack_rgba8(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 0xFFu),
        f32((packed >> 8u) & 0xFFu),
        f32((packed >> 16u) & 0xFFu),
        f32((packed >> 24u) & 0xFFu)
    ) * (1.0 / 255.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let width = pc.wb.w;
    let height = pc.dims.x;
    if (x >= width || y >= height) { return; }
    let idx = y * width + x;
    let packed = raw_in[idx];
    var px = unpack_rgba8(packed);
    if (pc.wb.y != 0xFFFFFFFFu) {
        let b = pc.wb.y / 4u;
        let mean = vec4<f32>(consts[b], consts[b + 1u], consts[b + 2u], consts[b + 3u]);
        let scale = consts[b + 4u];
        px = (px - mean) * scale;
    }
    px.a = 0.0;
    let dst_base = pc.src.w / ELEM_BYTES;
    arena[dst_base + idx * OUT_C4] = f32_to_storage(px);
}
