// BloodSR WebGPU 1x1 convolution with optional ACCUM_INTO_DST (SPAN split-concat).
// Weight layout 3: [O/4][I/4][4_in][4_out], FP16 storage, FP32 accumulation.
enable f16;

struct Params {
    src: vec4<u32>,
    wb: vec4<u32>,
    dims: vec4<u32>,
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

override IN_C4: u32 = 16u;
override OUT_C4: u32 = 16u;
override ACT_KIND: u32 = 0u;
override EPILOGUE_FLAGS: u32 = 0u;
override ALPHA_BITS: u32 = 0u;
override ELEM_BYTES: u32 = 8u;

const ACT_PRELU: u32 = 1u;
const ACT_SILU: u32 = 2u;
const ACT_CLAMP_01: u32 = 3u;
const EPI_ADD_SRC1: u32 = 1u;
const EPI_ACCUM_INTO_DST: u32 = 2u;
const EPI_SPAN_SYM_ATTN: u32 = 4u;

fn fc4(i: u32) -> vec4<f32> {
    return vec4<f32>(consts[i], consts[i + 1u], consts[i + 2u], consts[i + 3u]);
}

fn apply_activation(x: vec4<f32>, oc4: u32) -> vec4<f32> {
    if (ACT_KIND == ACT_PRELU) {
        let si = pc.wb.z / 4u + oc4 * 4u;
        let s = fc4(si);
        return select(x * s, x, x >= vec4<f32>(0.0));
    }
    if (ACT_KIND == ACT_SILU) {
        return x / (vec4<f32>(1.0) + exp(-x));
    }
    if (ACT_KIND == ACT_CLAMP_01) {
        return clamp(x, vec4<f32>(0.0), vec4<f32>(1.0));
    }
    return x;
}

@compute @workgroup_size(16, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let oc4 = gid.z;
    let width = pc.wb.w;
    let height = pc.dims.x;
    if (x >= width || y >= height || oc4 >= OUT_C4) { return; }

    let src_base = pc.src.x / ELEM_BYTES;
    let dst_base = pc.src.w / ELEM_BYTES;
    let in_base = (y * width + x) * IN_C4;
    let out_idx = (y * width + x) * OUT_C4 + oc4;

    var acc = vec4<f32>(0.0);
    if ((EPILOGUE_FLAGS & EPI_ACCUM_INTO_DST) != 0u) {
        acc = storage_to_f32(arena[dst_base + out_idx]);
    }
    if (pc.wb.y != 0xFFFFFFFFu) {
        acc = acc + fc4(pc.wb.y / 4u + oc4 * 4u);
    }
    let w_oc4 = pc.wb.x / 8u + oc4 * (IN_C4 * 4u);
    for (var ic4: u32 = 0u; ic4 < IN_C4; ic4 = ic4 + 1u) {
        let pin = storage_to_f32(arena[src_base + in_base + ic4]);
        let wb = w_oc4 + ic4 * 4u;
        let w0 = storage_to_f32(weights[wb + 0u]);
        let w1 = storage_to_f32(weights[wb + 1u]);
        let w2 = storage_to_f32(weights[wb + 2u]);
        let w3 = storage_to_f32(weights[wb + 3u]);
        acc = fma(w0, vec4<f32>(pin.x), acc);
        acc = fma(w1, vec4<f32>(pin.y), acc);
        acc = fma(w2, vec4<f32>(pin.z), acc);
        acc = fma(w3, vec4<f32>(pin.w), acc);
    }
    var v = apply_activation(acc, oc4);
    if ((EPILOGUE_FLAGS & EPI_SPAN_SYM_ATTN) != 0u) {
        let skip = storage_to_f32(arena[pc.src.y / ELEM_BYTES + out_idx]);
        let alpha = bitcast<f32>(ALPHA_BITS);
        let sim_att = (vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v))) + vec4<f32>(alpha);
        v = (v + skip) * sim_att;
    } else if ((EPILOGUE_FLAGS & EPI_ADD_SRC1) != 0u) {
        v = v + storage_to_f32(arena[pc.src.y / ELEM_BYTES + out_idx]);
    }
    arena[dst_base + out_idx] = f32_to_storage(v);
}
