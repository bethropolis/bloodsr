// BloodSR WebGPU direct 3x3 convolution, 4 output channels x 2x2 pixels per thread.
// Weight layout 1: [O/4][3][3][I/4][4_in][4_out], FP16 storage, FP32 accumulation.
enable f16;

struct Params {
    src: vec4<u32>,   // src0, src1, src2, dst
    wb: vec4<u32>,    // weight, bias, aux, width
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

fn store_pixel(px: u32, py: u32, oc4: u32, v0: vec4<f32>) {
    let width = pc.wb.w;
    let height = pc.dims.x;
    if (px >= width || py >= height) { return; }
    var v = apply_activation(v0, oc4);
    let out_idx = (py * width + px) * OUT_C4 + oc4;
    if ((EPILOGUE_FLAGS & EPI_SPAN_SYM_ATTN) != 0u) {
        let skip = storage_to_f32(arena[pc.src.y / ELEM_BYTES + out_idx]);
        let alpha = bitcast<f32>(ALPHA_BITS);
        let sim_att = (vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v))) + vec4<f32>(alpha);
        v = (v + skip) * sim_att;
    } else if ((EPILOGUE_FLAGS & EPI_ADD_SRC1) != 0u) {
        v = v + storage_to_f32(arena[pc.src.y / ELEM_BYTES + out_idx]);
    }
    arena[pc.src.w / ELEM_BYTES + out_idx] = f32_to_storage(v);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox0 = gid.x * 2u;
    let oy0 = gid.y * 2u;
    let oc4 = gid.z;
    let width = pc.wb.w;
    let height = pc.dims.x;
    if (ox0 >= width || oy0 >= height || oc4 >= OUT_C4) { return; }

    var b = vec4<f32>(0.0);
    if (pc.wb.y != 0xFFFFFFFFu) {
        b = fc4(pc.wb.y / 4u + oc4 * 4u);
    }
    var a00 = b;
    var a01 = b;
    var a10 = b;
    var a11 = b;

    let src_base = pc.src.x / ELEM_BYTES;
    let w_oc4 = pc.wb.x / 8u + oc4 * (9u * IN_C4 * 4u);
    let W = i32(width);
    let H = i32(height);

    for (var ky: u32 = 0u; ky < 3u; ky = ky + 1u) {
        let iy0 = i32(oy0) + i32(ky) - 1;
        let iy1 = iy0 + 1;
        let y0_ok = (iy0 >= 0 && iy0 < H);
        let y1_ok = (iy1 >= 0 && iy1 < H);
        for (var kx: u32 = 0u; kx < 3u; kx = kx + 1u) {
            let ix0 = i32(ox0) + i32(kx) - 1;
            let ix1 = ix0 + 1;
            let x0_ok = (ix0 >= 0 && ix0 < W);
            let x1_ok = (ix1 >= 0 && ix1 < W);
            let row0 = u32(max(iy0, 0)) * width;
            let row1 = u32(max(iy1, 0)) * width;
            let idx00 = (row0 + u32(max(ix0, 0))) * IN_C4;
            let idx01 = (row0 + u32(max(ix1, 0))) * IN_C4;
            let idx10 = (row1 + u32(max(ix0, 0))) * IN_C4;
            let idx11 = (row1 + u32(max(ix1, 0))) * IN_C4;
            let w_khw = w_oc4 + (ky * 3u + kx) * (IN_C4 * 4u);

            for (var ic4: u32 = 0u; ic4 < IN_C4; ic4 = ic4 + 1u) {
                var p00 = vec4<f32>(0.0);
                var p01 = vec4<f32>(0.0);
                var p10 = vec4<f32>(0.0);
                var p11 = vec4<f32>(0.0);
                if (y0_ok && x0_ok) { p00 = storage_to_f32(arena[src_base + idx00 + ic4]); }
                if (y0_ok && x1_ok) { p01 = storage_to_f32(arena[src_base + idx01 + ic4]); }
                if (y1_ok && x0_ok) { p10 = storage_to_f32(arena[src_base + idx10 + ic4]); }
                if (y1_ok && x1_ok) { p11 = storage_to_f32(arena[src_base + idx11 + ic4]); }

                let wb = w_khw + ic4 * 4u;
                let w0 = storage_to_f32(weights[wb + 0u]);
                let w1 = storage_to_f32(weights[wb + 1u]);
                let w2 = storage_to_f32(weights[wb + 2u]);
                let w3 = storage_to_f32(weights[wb + 3u]);

                a00 = fma(w0, vec4<f32>(p00.x), a00);
                a00 = fma(w1, vec4<f32>(p00.y), a00);
                a00 = fma(w2, vec4<f32>(p00.z), a00);
                a00 = fma(w3, vec4<f32>(p00.w), a00);
                a01 = fma(w0, vec4<f32>(p01.x), a01);
                a01 = fma(w1, vec4<f32>(p01.y), a01);
                a01 = fma(w2, vec4<f32>(p01.z), a01);
                a01 = fma(w3, vec4<f32>(p01.w), a01);
                a10 = fma(w0, vec4<f32>(p10.x), a10);
                a10 = fma(w1, vec4<f32>(p10.y), a10);
                a10 = fma(w2, vec4<f32>(p10.z), a10);
                a10 = fma(w3, vec4<f32>(p10.w), a10);
                a11 = fma(w0, vec4<f32>(p11.x), a11);
                a11 = fma(w1, vec4<f32>(p11.y), a11);
                a11 = fma(w2, vec4<f32>(p11.z), a11);
                a11 = fma(w3, vec4<f32>(p11.w), a11);
            }
        }
    }
    store_pixel(ox0, oy0, oc4, a00);
    store_pixel(ox0 + 1u, oy0, oc4, a01);
    store_pixel(ox0, oy0 + 1u, oc4, a10);
    store_pixel(ox0 + 1u, oy0 + 1u, oc4, a11);
}
