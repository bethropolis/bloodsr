#ifndef BLOODSR_VK_SHIM_H
#define BLOODSR_VK_SHIM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handles managed as linear types on the Blood side. The C shim returns/accepts
// pointers with the same 64-bit ABI as Blood's `@repr(transparent)` handle structs.
typedef struct BsrVkContext BsrVkContext;
typedef struct BsrVkBuffer  BsrVkBuffer;
typedef struct BsrVkPipeline BsrVkPipeline;

// Numeric-only caps mirrored into a Blood `@repr(C)` struct. Device name is fetched via
// bsr_vk_device_name() to avoid fixed char arrays crossing FFI.
typedef struct BsrVkDeviceCaps {
    uint32_t api_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t compute_queue_family;
    uint32_t min_storage_buffer_offset_align;
    uint32_t max_push_constants_size;
    uint32_t max_compute_shared_memory_size;
    uint32_t max_compute_workgroup_invocations;
    uint32_t subgroup_size;
    uint32_t uma_heap_index;
    uint8_t  has_fp16_arith;          // VK_KHR_shader_float16_int8
    uint8_t  has_fp16_storage;        // VK_KHR_16bit_storage
    uint8_t  has_bda;                 // VK_KHR_buffer_device_address
    uint8_t  has_sync2;               // VK_KHR_synchronization2
    uint8_t  has_external_mem_host;   // VK_EXT_external_memory_host
    uint8_t  has_uma_device_local;    // DEVICE_LOCAL | HOST_VISIBLE heap present
    uint8_t  has_int64;               // shaderInt64 feature
    uint8_t  _pad[1];
} BsrVkDeviceCaps;

// Matches docs/BSR_FORMAT_SPEC.md Section 4 (exactly 64 bytes)
typedef struct BsrPushConstants {
    uint64_t src0_ptr;
    uint64_t src1_ptr;
    uint64_t src2_ptr;
    uint64_t dst_ptr;
    uint64_t weight_ptr;
    uint64_t bias_ptr;
    uint64_t aux_ptr;
    uint32_t width;
    uint32_t height;
} BsrPushConstants;

// Specialization constants baked into each pipeline variant
typedef struct BsrSpecConstants {
    uint32_t in_c4;
    uint32_t out_c4;
    uint32_t act_kind;
    uint32_t epilogue_flags;
    uint32_t alpha_bits;
} BsrSpecConstants;

typedef struct BsrDispatchOp {
    uint64_t            pipeline;       // opaque BsrVkPipeline handle value
    BsrPushConstants    pc;
    uint32_t            group_x;
    uint32_t            group_y;
    uint32_t            group_z;
    uint8_t             barrier_before; // 1 = emit compute->compute memory barrier before dispatch
    uint8_t             _pad[3];
} BsrDispatchOp;

// Status codes (0 = OK, negative = error)
enum {
    BSR_VK_OK                  = 0,
    BSR_VK_ERR_DLOPEN          = -1,
    BSR_VK_ERR_NO_DEVICE       = -2,
    BSR_VK_ERR_MISSING_FEATURE = -3,
    BSR_VK_ERR_OOM            = -4,
    BSR_VK_ERR_SHADER         = -5,
    BSR_VK_ERR_SUBMIT         = -6,
    BSR_VK_ERR_INVALID_ARG    = -7,
    BSR_VK_ERR_VERIFY         = -8,
};

// Lifecycle
BsrVkContext* bsr_vk_create(int32_t enable_validation, BsrVkDeviceCaps* out_caps);
void          bsr_vk_destroy(BsrVkContext* ctx);
int32_t       bsr_vk_last_error(void);
uint32_t      bsr_vk_device_name(const BsrVkContext* ctx, char* out, size_t out_cap);
uint32_t      bsr_vk_has_timestamps(const BsrVkContext* ctx);
uint32_t      bsr_vk_external_mem_alignment(const BsrVkContext* ctx);

// Memory buffers (prefers DEVICE_LOCAL | HOST_VISIBLE on Android UMA)
BsrVkBuffer* bsr_vk_buffer_create(BsrVkContext* ctx, uint64_t byte_size, uint32_t host_visible);
// Zero-copy VK_EXT_external_memory_host import of a host buffer holding `len` bytes.
// Copies into an aligned host allocation owned by the buffer, then imports that memory.
BsrVkBuffer* bsr_vk_buffer_create_import(BsrVkContext* ctx, const uint8_t* data, size_t len);
// Zero-copy mmap + VK_EXT_external_memory_host import of a file range (fallback: aligned pread).
BsrVkBuffer* bsr_vk_buffer_import_file(BsrVkContext* ctx, const uint8_t* path, size_t path_len, uint64_t offset, uint64_t len);
void         bsr_vk_buffer_destroy(BsrVkContext* ctx, BsrVkBuffer* buf);
uint32_t     bsr_vk_buffer_is_mmap(const BsrVkBuffer* buf);
uint64_t     bsr_vk_buffer_bda(const BsrVkBuffer* buf);
void*        bsr_vk_buffer_map_ptr(const BsrVkBuffer* buf);
int32_t      bsr_vk_buffer_write(BsrVkContext* ctx, BsrVkBuffer* buf, uint64_t offset, const uint8_t* data, size_t len);
int32_t      bsr_vk_buffer_read(BsrVkContext* ctx, BsrVkBuffer* buf, uint64_t offset, uint8_t* data, size_t len);
int32_t      bsr_vk_buffer_flush(BsrVkContext* ctx, BsrVkBuffer* buf, uint64_t offset, uint64_t size);
int32_t      bsr_vk_buffer_invalidate(BsrVkContext* ctx, BsrVkBuffer* buf, uint64_t offset, uint64_t size);

// Pipeline cache (optional persistence across app launches)
int32_t bsr_vk_pipeline_cache_load(BsrVkContext* ctx, const uint8_t* data, size_t size);
int32_t bsr_vk_pipeline_cache_save(BsrVkContext* ctx, uint8_t* out_data, size_t out_cap, uint32_t* inout_size);

// Compute pipelines from embedded SPIR-V words
BsrVkPipeline* bsr_vk_pipeline_create(
    BsrVkContext* ctx,
    const uint32_t* spirv_words,
    size_t spirv_word_count,
    const BsrSpecConstants* spec
);
void bsr_vk_pipeline_destroy(BsrVkContext* ctx, BsrVkPipeline* pipe);

// Record all ops into one command buffer, submit once, wait for completion.
// Returns GPU execution time in nanoseconds via out_gpu_ns (0 when timestamps are unavailable).
int32_t bsr_vk_execute_schedule(
    BsrVkContext* ctx,
    const BsrDispatchOp* ops,
    size_t num_ops,
    uint64_t* out_gpu_ns
);

// Same as execute_schedule, plus per-dispatch GPU timestamps in nanoseconds via VkQueryPool
// (out_op_ns must have capacity >= num_ops; values are 0 when timestamps are unsupported).
int32_t bsr_vk_execute_schedule_profile(
    BsrVkContext* ctx,
    const BsrDispatchOp* ops,
    size_t num_ops,
    uint64_t* out_gpu_ns,
    uint64_t* out_op_ns,
    size_t out_op_cap
);

// Process telemetry helpers (host + Android).
uint64_t bsr_vk_peak_rss_kb(void);
uint64_t bsr_vk_self_binary_size(void);

// Spike 1 smoke compute dispatch: fills 256 u32 with i*3+1, verifies readback and returns sum.
int32_t bsr_vk_smoke_test(BsrVkContext* ctx, uint32_t* out_sum);

#ifdef __cplusplus
}
#endif

#endif // BLOODSR_VK_SHIM_H
