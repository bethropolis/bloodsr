// BloodSR WebGPU .bsr v2 OP_SIMPLE_GATE: split total_c into two halves and output X1 * X2.
// Overrides: IN_C4=total_c/4, OUT_C4=(total_c/2)/4.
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
override ACT_KIND: u32 = 0u;
override EPILOGUE_FLAGS: u32 = 0u;
override ALPHA_BITS: u32 = 0u;
override ELEM_BYTES: u32 = 8u;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let oc4 = gid.z;
    let width = pc.wb.w;
    let height = pc.dims.x;
    if (x >= width || y >= height || oc4 >= OUT_C4) { return; }

    let src_base = pc.src.x / ELEM_BYTES;
    let dst_base = pc.src.w / ELEM_BYTES;
    let pix = y * width + x;
    let x1 = storage_to_f32(arena[src_base + pix * IN_C4 + oc4]);
    let x2 = storage_to_f32(arena[src_base + pix * IN_C4 + oc4 + OUT_C4]);
    arena[dst_base + pix * OUT_C4 + oc4] = f32_to_storage(x1 * x2);
}
