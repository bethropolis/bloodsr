// BloodSR WebGPU .bsr v2 OP_DWCONV_PARTIAL: zero-padded depthwise k x k conv + bias
// + symmetric clamp on channels [0, active_c), pass-through on [active_c, total_c).
// Overrides: IN_C4=total_c/4, OUT_C4=active_c/4, ACT_KIND=kernel_size (5/7/9),
// ALPHA_BITS=bitcast(clamp_max f32).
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

override IN_C4: u32 = 8u;
override OUT_C4: u32 = 4u;
override ACT_KIND: u32 = 7u;
override EPILOGUE_FLAGS: u32 = 0u;
override ALPHA_BITS: u32 = 0u;
override ELEM_BYTES: u32 = 8u;

fn scalar_from_weights(base_elem: u32, idx: u32) -> f32 {
    let e = base_elem + idx;
    let blk = weights[e >> 2u];
    let lane = e & 3u;
    if (lane == 0u) { return f32(blk.x); }
    if (lane == 1u) { return f32(blk.y); }
    if (lane == 2u) { return f32(blk.z); }
    return f32(blk.w);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let oc4 = gid.z;
    let width = pc.wb.w;
    let height = pc.dims.x;
    if (x >= width || y >= height || oc4 >= IN_C4) { return; }

    let src_base = pc.src.x / ELEM_BYTES;
    let dst_base = pc.src.w / ELEM_BYTES;
    let pix = y * width + x;
    let idx = pix * IN_C4 + oc4;
    if (oc4 >= OUT_C4) {
        arena[dst_base + idx] = arena[src_base + idx];
        return;
    }

    let k = ACT_KIND;
    let half_k = i32(k / 2u);
    let clamp_max = bitcast<f32>(ALPHA_BITS);
    let weight_base = pc.wb.x >> 1u;
    let bias_base = pc.wb.y >> 1u;
    let c0 = oc4 * 4u;

    var acc = vec4<f32>(0.0);
    for (var ky: u32 = 0u; ky < k; ky = ky + 1u) {
        let iy = i32(y) + i32(ky) - half_k;
        if (iy < 0 || iy >= i32(height)) { continue; }
        for (var kx: u32 = 0u; kx < k; kx = kx + 1u) {
            let ix = i32(x) + i32(kx) - half_k;
            if (ix < 0 || ix >= i32(width)) { continue; }
            let npix = u32(iy) * width + u32(ix);
            let xv = storage_to_f32(arena[src_base + npix * IN_C4 + oc4]);
            let tap = ky * k + kx;
            let wv = vec4<f32>(
                scalar_from_weights(weight_base, (c0 + 0u) * k * k + tap),
                scalar_from_weights(weight_base, (c0 + 1u) * k * k + tap),
                scalar_from_weights(weight_base, (c0 + 2u) * k * k + tap),
                scalar_from_weights(weight_base, (c0 + 3u) * k * k + tap),
            );
            acc = fma(xv, wv, acc);
        }
    }
    let bv = vec4<f32>(
        scalar_from_weights(bias_base, c0 + 0u),
        scalar_from_weights(bias_base, c0 + 1u),
        scalar_from_weights(bias_base, c0 + 2u),
        scalar_from_weights(bias_base, c0 + 3u),
    );
    let v = clamp(acc + bv, vec4<f32>(-clamp_max), vec4<f32>(clamp_max));
    arena[dst_base + idx] = f32_to_storage(v);
}
