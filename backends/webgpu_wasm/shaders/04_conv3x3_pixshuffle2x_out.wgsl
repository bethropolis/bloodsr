// BloodSR WebGPU zero-pass PixelShuffle2x tail: Conv3x3 -> 4 RGBA8 subpixels.
// Weight layout 5: [4_subpx][3][3][I/4][4_in][4_rgba], FP16 storage, FP32 accumulation.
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
override OUT_C4: u32 = 4u;
override ACT_KIND: u32 = 0u;
override EPILOGUE_FLAGS: u32 = 0u;
override ALPHA_BITS: u32 = 0u;
override ELEM_BYTES: u32 = 8u;

const EPI_ADD_NEAREST2X_INPUT: u32 = 8u;

fn fc4(i: u32) -> vec4<f32> {
    return vec4<f32>(consts[i], consts[i + 1u], consts[i + 2u], consts[i + 3u]);
}

fn unpack_rgba8(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 0xFFu),
        f32((packed >> 8u) & 0xFFu),
        f32((packed >> 16u) & 0xFFu),
        f32((packed >> 24u) & 0xFFu)
    ) * (1.0 / 255.0);
}

fn pack_rgba8(rgba: vec4<f32>) -> u32 {
    let c = clamp(rgba, vec4<f32>(0.0), vec4<f32>(1.0));
    let q = vec4<u32>(round(c * vec4<f32>(255.0)));
    return q.r | (q.g << 8u) | (q.b << 16u) | (q.a << 24u);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let width = pc.wb.w;
    let height = pc.dims.x;
    if (x >= width || y >= height) { return; }

    var acc = array<vec4<f32>, 4>(
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0)
    );
    if (pc.wb.y != 0xFFFFFFFFu) {
        let b = pc.wb.y / 4u;
        acc[0] = fc4(b + 0u);
        acc[1] = fc4(b + 4u);
        acc[2] = fc4(b + 8u);
        acc[3] = fc4(b + 12u);
    }

    let src_base = pc.src.x / ELEM_BYTES;
    let w_subpx_stride = 9u * IN_C4 * 4u;
    let w_base = pc.wb.x / 8u;
    let W = i32(width);
    let H = i32(height);

    for (var ky: u32 = 0u; ky < 3u; ky = ky + 1u) {
        let iy = i32(y) + i32(ky) - 1;
        let y_ok = (iy >= 0 && iy < H);
        for (var kx: u32 = 0u; kx < 3u; kx = kx + 1u) {
            let ix = i32(x) + i32(kx) - 1;
            if (!y_ok || ix < 0 || ix >= W) { continue; }
            let in_base = (u32(iy) * width + u32(ix)) * IN_C4;
            let khw_off = (ky * 3u + kx) * (IN_C4 * 4u);
            for (var ic4: u32 = 0u; ic4 < IN_C4; ic4 = ic4 + 1u) {
                let pin = storage_to_f32(arena[src_base + in_base + ic4]);
                for (var s: u32 = 0u; s < 4u; s = s + 1u) {
                    let wb = w_base + s * w_subpx_stride + khw_off + ic4 * 4u;
                    let w0 = storage_to_f32(weights[wb + 0u]);
                    let w1 = storage_to_f32(weights[wb + 1u]);
                    let w2 = storage_to_f32(weights[wb + 2u]);
                    let w3 = storage_to_f32(weights[wb + 3u]);
                    acc[s] = fma(w0, vec4<f32>(pin.x), acc[s]);
                    acc[s] = fma(w1, vec4<f32>(pin.y), acc[s]);
                    acc[s] = fma(w2, vec4<f32>(pin.z), acc[s]);
                    acc[s] = fma(w3, vec4<f32>(pin.w), acc[s]);
                }
            }
        }
    }

    var skip_rgb = vec4<f32>(0.0);
    if ((EPILOGUE_FLAGS & EPI_ADD_NEAREST2X_INPUT) != 0u && pc.src.y != 0xFFFFFFFFu) {
        skip_rgb = unpack_rgba8(raw_in[y * width + x]);
        skip_rgb.a = 0.0;
    }

    var out_mean = vec4<f32>(0.0);
    var out_scale = 1.0;
    if (pc.wb.z != 0xFFFFFFFFu) {
        let b = pc.wb.z / 4u;
        out_mean = fc4(b);
        out_scale = consts[b + 4u];
    }

    let out_w = width * 2u;
    let ox = x * 2u;
    let oy = y * 2u;
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        var px = acc[s] * out_scale + out_mean + skip_rgb;
        px.a = 1.0;
        let dx = ox + (s & 1u);
        let dy = oy + (s >> 1u);
        raw_out[dy * out_w + dx] = pack_rgba8(px);
    }
}
