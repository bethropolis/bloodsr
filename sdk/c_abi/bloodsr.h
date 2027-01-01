/*
 * BloodSR C ABI (libbloodsr) — opaque-handle native interface.
 *
 * One shared library serves Android JNI wrappers and native applications.
 * Portable pure core packages (`bsr_format`, `bsr_plan`, `bsr_cpu`) and the Vulkan backend
 * (`bsr_vulkan`) sit behind this ABI; no ONNX or PyTorch runtime is linked.
 *
 * Threading: each thread entering the library is registered automatically, and an active model
 * claim guards against concurrent upscaling of the same model (a second overlapping call returns
 * BSR_ERR_BUSY). Engine lifecycle and model load/destroy calls are not internally serialized;
 * callers must not destroy an engine while another thread is using it, and should externally
 * synchronize concurrent load/destroy operations on the same engine. Buffers and models passed to
 * bsr_upscale_rgba8 / bsr_upscale_rgba8_ex must remain valid for the duration of the call. The
 * progress callback runs synchronously on the calling thread and must not re-enter the same engine
 * or call bsr_destroy. Cancellation tokens may be cancelled from any thread while an upscale runs.
 */
#ifndef BLOODSR_H
#define BLOODSR_H

#include <stddef.h>
#include <stdint.h>

#include "bsr_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BSR_ABI_VERSION 1u

typedef struct BsrEngine BsrEngine;
typedef struct BsrModel BsrModel;
typedef struct BsrCancelToken BsrCancelToken;

/* Status codes (0 = success, negative = error). */
enum {
    BSR_OK = 0,
    BSR_ERR_INVALID_ARGUMENT = -1,
    BSR_ERR_PARSE = -2,
    BSR_ERR_METADATA = -3,
    BSR_ERR_BACKEND_UNAVAILABLE = -4,
    BSR_ERR_PLAN = -5,
    BSR_ERR_BACKEND_FAILED = -6,
    BSR_ERR_OUTPUT_TOO_SMALL = -7,
    BSR_ERR_OUT_OF_MEMORY = -8,
    BSR_ERR_UNSUPPORTED = -9,
    BSR_ERR_BUSY = -10,
    BSR_ERR_INVALID_HANDLE = -11,
    BSR_ERR_IO = -12,
    BSR_ERR_SELF_TEST = -13,
    BSR_ERR_CANCELLED = -14
};

/* Backend selection. AUTO uses Vulkan when available and falls back to the CPU oracle. */
enum {
    BSR_BACKEND_AUTO = 0,
    BSR_BACKEND_CPU = 1,
    BSR_BACKEND_VULKAN = 2
};

/* Convolution kernel preference. AUTO picks the model's native packed layout. */
enum {
    BSR_KERNEL_AUTO = 0,
    BSR_KERNEL_O4 = 1,
    BSR_KERNEL_O4_SHARED = 2,
    BSR_KERNEL_O8 = 3,
    BSR_KERNEL_WINOGRAD = 4
};

/* Weight/activation precision. F16 is the default; F32 is the CPU oracle / fallback path. */
enum {
    BSR_PRECISION_F16 = 0,
    BSR_PRECISION_F32 = 1
};

/* Output alpha channel policy. */
enum {
    BSR_ALPHA_OPAQUE = 0,   /* every output pixel alpha = 255 */
    BSR_ALPHA_PRESERVE = 1  /* nearest-neighbor copy of the input alpha channel */
};

/* Progress stages emitted through BsrProgressFn. */
enum {
    BSR_PROGRESS_PLAN = 0,
    BSR_PROGRESS_TILE = 1,
    BSR_PROGRESS_DONE = 2
};

/* One progress event (matches bsr_plan.ProgressEvent field-for-field). */
typedef struct BsrProgress {
    uint32_t stage;
    uint32_t done;
    uint32_t total;
    uint32_t tile_index;
    uint32_t op_index;
    uint32_t op_total;
    uint32_t reserved;
} BsrProgress;

typedef void (*BsrProgressFn)(const BsrProgress *event, void *user_data);

/*
 * Engine configuration. Always set struct_size = sizeof(BsrConfig) before calling
 * bsr_engine_create (or use BSR_CONFIG_INIT). The progress callback is invoked synchronously
 * on the calling thread during bsr_upscale_rgba8; it must not call bsr_destroy.
 */
typedef struct BsrConfig {
    uint32_t struct_size;
    uint32_t backend;
    uint32_t kernel_pref;
    uint32_t precision;
    uint32_t tile_size;          /* 0 = full-frame / automatic budget shrinking */
    uint32_t alpha_policy;
    uint64_t vram_budget_bytes;  /* 0 = unlimited; planner shrinks tiles to fit */
    uint32_t zero_copy_weights;  /* 1 = try mmap + VK_EXT_external_memory_host for files */
    uint32_t reserved0;
    BsrProgressFn progress;
    void *progress_user_data;
    /*
     * Optional path (NUL-terminated UTF-8) for persisting the Vulkan VkPipelineCache across
     * launches, e.g. a file inside Android's context.cacheDir. NULL/empty disables caching.
     * If the file exists at model load it is passed to VkPipelineCacheCreateInfo; after a
     * successful Vulkan model load the updated cache is written back (best-effort).
     * Backward compatible: older callers with a smaller struct_size leave this field NULL.
     */
    const char *pipeline_cache_path;
} BsrConfig;

#define BSR_CONFIG_INIT { \
    (uint32_t)sizeof(BsrConfig), BSR_BACKEND_AUTO, BSR_KERNEL_AUTO, BSR_PRECISION_F16, \
    0u, BSR_ALPHA_OPAQUE, 0u, 0u, 0u, (BsrProgressFn)0, (void *)0, (const char *)0 \
}

/*
 * Lock-free cancellation token. Create one per upscale request (or reuse sequentially after
 * bsr_cancel_token_reset). bsr_cancel_token_cancel is thread-safe, lock-free, idempotent, and
 * safe on NULL; bsr_cancel_token_is_cancelled returns 0 or 1 (0 on NULL).
 * bsr_cancel_token_destroy is safe on NULL, but callers must destroy a token only after no thread
 * is inside bsr_upscale_rgba8_ex (or bsr_upscale_rgba8) or bsr_cancel_token_cancel using it.
 */
BsrCancelToken *bsr_cancel_token_create(void);
void bsr_cancel_token_cancel(BsrCancelToken *token);
int32_t bsr_cancel_token_is_cancelled(const BsrCancelToken *token);
void bsr_cancel_token_reset(BsrCancelToken *token);
void bsr_cancel_token_destroy(BsrCancelToken *token);

/*
 * Extensible per-call options for bsr_upscale_rgba8_ex. Set struct_size = sizeof(BsrUpscaleOptions)
 * (or use BSR_UPSCALE_OPTIONS_INIT). Fields left zero/NULL use the engine configuration defaults.
 * Extra trailing fields in larger future structs are ignored by this ABI version.
 */
typedef struct BsrUpscaleOptions {
    uint32_t struct_size;
    uint32_t tile_size_override; /* 0 = use engine config */
    BsrCancelToken *cancel_token; /* NULL = not cancelable */
    BsrProgressFn progress;       /* NULL = use engine config */
    void *progress_user_data;
} BsrUpscaleOptions;

#define BSR_UPSCALE_OPTIONS_INIT { \
    (uint32_t)sizeof(BsrUpscaleOptions), 0u, (BsrCancelToken *)0, \
    (BsrProgressFn)0, (void *)0 \
}

/* ABI version implemented by this library (currently 1). */
uint32_t bsr_abi_version(void);

/* Last error diagnostic on the calling thread (never NULL, empty after a successful call). */
const char *bsr_last_error(void);

/*
 * Creates an engine using config (NULL selects defaults). Returns NULL on failure and, when
 * out_status is non-NULL, stores a negative BSR_ERR_* code. The engine owns every model loaded
 * through it; release them all with bsr_destroy.
 */
BsrEngine *bsr_engine_create(const BsrConfig *config, int32_t *out_status);

/*
 * Loads and validates a .bsr model. `data` is copied and may be freed immediately after return.
 * `path` is NUL-terminated UTF-8 (used for zero-copy file-backed weights when enabled).
 * On success returns BSR_OK and stores a model handle in *out_model; the model lives until
 * bsr_destroy(engine). On failure *out_model is set to NULL.
 */
int32_t bsr_model_load_memory(BsrEngine *engine, const uint8_t *data, size_t len,
                              BsrModel **out_model);
int32_t bsr_model_load_file(BsrEngine *engine, const char *path, BsrModel **out_model);

/*
 * Writes a UTF-8 JSON model-info object containing the Zone 2 metadata (license, attribution,
 * source URL, hashes) plus selected engine fields (scale, arch_id, num_ops, backend...).
 * Returns the JSON byte length excluding the terminating NUL (>= 0). This follows snprintf-style
 * sizing: call with out == NULL (or out_cap == 0) to probe the length, then allocate at least
 * length + 1 bytes and pass that capacity. If out != NULL and out_cap >= length + 1, the JSON is
 * copied and NUL-terminated; if the buffer is too small nothing is written, but the required
 * length is still returned. Negative returns are BSR_ERR_* codes.
 */
int32_t bsr_model_info_json(const BsrModel *model, char *out, size_t out_cap);

/*
 * Upscales an RGBA8 image (width*height*4 bytes, row-major). The model scale is applied (2x for
 * all v1 models). On success writes RGBA8 into rgba_out (out_cap bytes), stores the output
 * dimensions when out_width/out_height are non-NULL, and returns BSR_OK.
 *
 * If rgba_out is NULL or out_cap is too small, returns BSR_ERR_OUTPUT_TOO_SMALL and still stores
 * the required out_width/out_height so callers can allocate and retry. Alpha policy and
 * precision are taken from the engine config used to load the model.
 */
int32_t bsr_upscale_rgba8(BsrEngine *engine, const BsrModel *model,
                          const uint8_t *rgba_in, uint32_t width, uint32_t height,
                          uint8_t *rgba_out, size_t out_cap,
                          uint32_t *out_width, uint32_t *out_height);

/*
 * Extensible upscale entry point. Same buffer/argument contract as bsr_upscale_rgba8, plus
 * optional per-call tile override, cancellation token, and progress callback override. Passing
 * NULL options is identical to bsr_upscale_rgba8. A per-call non-NULL progress overrides the
 * engine callback for this call only (no mutation of engine defaults).
 *
 * Cancellation: if options->cancel_token is already cancelled before the call, returns
 * BSR_ERR_CANCELLED immediately before copying the input or entering a backend. If cancelled
 * mid-upscale (from another thread or a progress callback), returns BSR_ERR_CANCELLED promptly.
 * On BSR_ERR_CANCELLED, rgba_out contents are indeterminate, BSR_PROGRESS_DONE is not emitted,
 * bsr_last_error() reports "upscale cancelled", and the engine/model remain clean and
 * immediately reusable (no BSR_ERR_BUSY leak).
 */
int32_t bsr_upscale_rgba8_ex(BsrEngine *engine, const BsrModel *model,
                             const uint8_t *rgba_in, uint32_t width, uint32_t height,
                             uint8_t *rgba_out, size_t out_cap,
                             uint32_t *out_width, uint32_t *out_height,
                             const BsrUpscaleOptions *options);

/*
 * Runs the tiny 8x8 driver canary embedded in the model's Zone 2 metadata
 * (`driver_canary`) through the model's selected backend and checks the 16x16 RGBA8
 * output against the embedded reference (hash + MAE/max-abs LSB tolerances).
 *
 * If a Vulkan/F16 check fails, the model is automatically switched to the CPU/F32
 * oracle and the canary is retried; BSR_OK means the active backend passed. Returns
 * BSR_ERR_SELF_TEST when the canary is missing/malformed or both backends fail.
 * Model loading also runs this check automatically when a canary is present, so a
 * failing GPU driver falls back to CPU during load.
 */
int32_t bsr_self_test(BsrEngine *engine, const BsrModel *model);

/* Releases an engine and all models loaded through it. Safe on NULL. */
void bsr_destroy(BsrEngine *engine);

#ifdef __cplusplus
}
#endif

#endif /* BLOODSR_H */
