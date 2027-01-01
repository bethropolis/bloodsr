// Shared Vulkan 1.2+ compute definitions for BloodSR Lab
// Requires: VK_KHR_buffer_device_address, VK_KHR_shader_float16_int8, VK_KHR_16bit_storage

#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64   : require
#extension GL_EXT_shader_16bit_storage                     : require
#extension GL_EXT_buffer_reference                         : require
#extension GL_EXT_buffer_reference2                        : require
#extension GL_EXT_scalar_block_layout                      : require

// Buffer Device Address typed pointers (zero descriptor sets!)
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer BufF16Vec4 {
    f16vec4 v[];
};

// Read-only / write-only activation views enable restrict-based L1 read caching and
// let compilers avoid read-after-write hazards on destination tensors.
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly restrict buffer BufF16Vec4RO {
    f16vec4 v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 8) writeonly restrict buffer BufF16Vec4WO {
    f16vec4 v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly restrict buffer BufWeightF16Mat4 {
    // One 4x4 FP16 block = 4 rows of f16vec4 (one row per input channel lane, 4 output channels)
    f16vec4 row[4];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer BufF32Vec4 {
    vec4 v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly restrict buffer BufF32Vec4RO {
    vec4 v[];
};

// Scalar FP16 tensor views (.bsr v2 DWCONV_PARTIAL weights/bias).
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly restrict buffer BufF16 {
    float16_t v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer BufU32 {
    uint v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly restrict buffer BufU32RO {
    uint v[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) writeonly restrict buffer BufU32WO {
    uint v[];
};

// 64-byte Push Constants (fits inside 128B Vulkan minimum with room to spare)
layout(push_constant, scalar) uniform PushConstants {
    uint64_t src0_ptr;
    uint64_t src1_ptr;
    uint64_t src2_ptr;
    uint64_t dst_ptr;
    uint64_t weight_ptr;
    uint64_t bias_ptr;
    uint64_t aux_ptr;
    uint     width;
    uint     height;
} pc;

// Pipeline Specialization Constants
layout(constant_id = 0) const uint IN_C4          = 16u;
layout(constant_id = 1) const uint OUT_C4         = 16u;
layout(constant_id = 2) const uint ACT_KIND       = 0u;  // 0=NONE, 1=PRELU, 2=SILU, 3=CLAMP_01
layout(constant_id = 3) const uint EPILOGUE_FLAGS = 0u;
layout(constant_id = 4) const uint ALPHA_BITS     = 0u;

const uint ACT_NONE     = 0u;
const uint ACT_PRELU    = 1u;
const uint ACT_SILU     = 2u;
const uint ACT_CLAMP_01 = 3u;

const uint EPI_ADD_SRC1            = 1u;
const uint EPI_ACCUM_INTO_DST      = 2u;
const uint EPI_SPAN_SYM_ATTN       = 4u;
const uint EPI_ADD_NEAREST2X_INPUT = 8u;

vec4 apply_activation(vec4 x, uint oc4_idx) {
    if (ACT_KIND == ACT_PRELU) {
        BufF32Vec4RO slopes = BufF32Vec4RO(pc.aux_ptr);
        vec4 s = slopes.v[oc4_idx];
        return mix(x * s, x, greaterThanEqual(x, vec4(0.0)));
    } else if (ACT_KIND == ACT_SILU) {
        return x / (vec4(1.0) + exp(-x));
    } else if (ACT_KIND == ACT_CLAMP_01) {
        return clamp(x, vec4(0.0), vec4(1.0));
    }
    return x;
}

uint pack_rgba8(vec4 rgba) {
    vec4 c = clamp(rgba, vec4(0.0), vec4(1.0));
    uvec4 q = uvec4(round(c * 255.0));
    return (q.r) | (q.g << 8u) | (q.b << 16u) | (q.a << 24u);
}

vec4 unpack_rgba8(uint packed) {
    return vec4(
        float((packed)       & 0xFFu),
        float((packed >> 8u) & 0xFFu),
        float((packed >> 16u)& 0xFFu),
        float((packed >> 24u)& 0xFFu)
    ) * (1.0 / 255.0);
}
