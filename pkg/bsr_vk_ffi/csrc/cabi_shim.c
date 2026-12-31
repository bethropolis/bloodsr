/*
 * BloodSR C ABI shell (`bsr_*`) over the Blood implementation in pkg/bsr_cabi.
 *
 * Kept in pkg/bsr_vk_ffi so only the designated FFI package touches native C + dlopen/runtime
 * access. No Vulkan calls live here: real work is delegated to pure Blood exports.
 */
#define _GNU_SOURCE
#include "../../../sdk/c_abi/bloodsr.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Blood cdylib runtime API (generated in every --emit cdylib build). Weak so the
 * standalone CLI executable can link the shared shim without a C ABI consumer. */
extern __attribute__((weak)) int32_t blood_thread_enter(void);
extern __attribute__((weak)) void blood_thread_leave(void);
extern __attribute__((weak)) int32_t blood_last_trap_code(void);
extern __attribute__((weak)) const char *blood_last_trap_msg(void);
extern __attribute__((weak)) int32_t blood_cdylib_last_trap(void);

/* Internal pure-Blood exports (not part of the public C header). Weak references let
 * non-CABI consumers (e.g. the CLI/JNI cdylib) link the shared shim without pulling in
 * bsr_cabi; libbloodsr links the strong @export definitions from pkg/bsr_cabi. */
extern __attribute__((weak)) uint32_t bsr_native_abi_version(void);
extern __attribute__((weak)) int32_t bsr_native_model_create(
    const uint8_t *blob, size_t blob_len,
    const uint8_t *path, size_t path_len,
    const uint8_t *cache_in, size_t cache_in_len,
    uint32_t backend, uint32_t kernel_pref, uint32_t precision,
    uint32_t tile_size, uint64_t vram_budget, uint32_t zero_copy,
    uint32_t alpha_policy,
    uint64_t *out_handle, uint32_t *out_scale, uint32_t *out_backend,
    uint32_t *out_arch, uint32_t *out_num_ops);
extern __attribute__((weak)) int32_t bsr_native_model_destroy(uint64_t handle);
extern __attribute__((weak)) int32_t bsr_native_model_info(uint64_t handle, uint8_t *out, size_t out_len);
extern __attribute__((weak)) int32_t bsr_native_model_self_test(uint64_t handle);
extern __attribute__((weak)) int32_t bsr_native_model_restore_blob(uint64_t handle, const uint8_t *blob, size_t blob_len);
extern __attribute__((weak)) uint32_t bsr_native_model_backend(uint64_t handle);
extern __attribute__((weak)) int32_t bsr_native_model_save_pipeline_cache(uint64_t handle, uint8_t *out, size_t out_len);
extern __attribute__((weak)) int32_t bsr_native_model_upscale(
    uint64_t handle,
    const uint8_t *rgba, size_t rgba_len,
    uint32_t width, uint32_t height,
    uint8_t *out, size_t out_len);

/* Internal signal from pkg/bsr_cabi when a CPU fallback needs the dropped extmem blob. */
#define BSR_NATIVE_ERR_RELOAD_REQUIRED (-100)

struct BsrModel {
    BsrEngine *engine;
    uint64_t handle;
    uint32_t scale;
    uint32_t backend;
    uint32_t arch_id;
    uint32_t num_ops;
    char *info_json;
    size_t info_len;
    char *path;
    BsrModel *next;
};

struct BsrEngine {
    BsrConfig cfg;
    BsrModel *models;
};

static _Thread_local char g_error[512];
static _Thread_local int g_blood_depth;
static _Thread_local BsrProgressFn g_active_progress;
static _Thread_local void *g_active_progress_user;

static void set_error(const char *msg) {
    if (!msg) msg = "";
    snprintf(g_error, sizeof(g_error), "%s", msg);
}

static void clear_error(void) {
    g_error[0] = '\0';
}

static void set_errorf(const char *what, int32_t rc) {
    snprintf(g_error, sizeof(g_error), "%s failed (status %d)", what, rc);
}

/* Called by Blood progress callbacks (pkg/bsr_vk_ffi CabiSys). */
void bsr_cabi_emit_progress(uint32_t stage, uint32_t done, uint32_t total,
                            uint32_t tile_index, uint32_t op_index, uint32_t op_total) {
    BsrProgressFn cb = g_active_progress;
    if (!cb) return;
    BsrProgress ev;
    ev.stage = stage;
    ev.done = done;
    ev.total = total;
    ev.tile_index = tile_index;
    ev.op_index = op_index;
    ev.op_total = op_total;
    ev.reserved = 0;
    cb(&ev, g_active_progress_user);
}

static int api_enter(void) {
    if (g_blood_depth == 0 && blood_thread_enter) {
        int32_t rc = blood_thread_enter();
        if (rc != 0) {
            set_error("blood_thread_enter failed");
            return 0;
        }
    }
    g_blood_depth++;
    return 1;
}

static void api_leave(void) {
    if (g_blood_depth > 0) {
        g_blood_depth--;
        if (g_blood_depth == 0 && blood_thread_leave) blood_thread_leave();
    }
}

/* Check the Blood cdylib trap guard after every native export call. */
static int32_t guard_call(int32_t rc, const char *what) {
    int32_t cdylib_trap = blood_cdylib_last_trap ? blood_cdylib_last_trap() : 0;
    int32_t trap_code = blood_last_trap_code ? blood_last_trap_code() : 0;
    if (cdylib_trap != 0 || trap_code != 0) {
        const char *msg = blood_last_trap_msg ? blood_last_trap_msg() : "";
        snprintf(g_error, sizeof(g_error), "%s: Blood runtime trap %d: %s",
                 what, trap_code, (msg && msg[0]) ? msg : "unknown");
        return BSR_ERR_BACKEND_FAILED;
    }
    if (rc < 0) {
        set_errorf(what, rc);
        return rc;
    }
    return rc;
}

static int valid_enum_config(const BsrConfig *cfg) {
    if (cfg->backend > BSR_BACKEND_VULKAN) return 0;
    if (cfg->kernel_pref > BSR_KERNEL_WINOGRAD) return 0;
    if (cfg->precision > BSR_PRECISION_F32) return 0;
    if (cfg->alpha_policy > BSR_ALPHA_PRESERVE) return 0;
    return 1;
}

static uint32_t cabi_abi_version(void) {
    return BSR_ABI_VERSION;
}

static const char *cabi_last_error(void) {
    return g_error;
}

static BsrEngine *cabi_engine_create(const BsrConfig *config, int32_t *out_status) {
    clear_error();
    BsrConfig cfg = BSR_CONFIG_INIT;
    if (config != NULL) {
        if (config->struct_size < 24u) {
            set_error("invalid BsrConfig.struct_size");
            if (out_status) *out_status = BSR_ERR_INVALID_ARGUMENT;
            return NULL;
        }
        memset(&cfg, 0, sizeof(cfg));
        size_t copy = config->struct_size < sizeof(BsrConfig)
                    ? (size_t)config->struct_size : sizeof(BsrConfig);
        memcpy(&cfg, config, copy);
        cfg.struct_size = (uint32_t)sizeof(BsrConfig);
        /* Older callers: fields beyond struct_size remain zeroed (NULL pipeline cache path),
         * while progress/progress_user_data inside their struct_size stay intact. */
    }
    if (!valid_enum_config(&cfg)) {
        set_error("invalid BsrConfig enum value");
        if (out_status) *out_status = BSR_ERR_INVALID_ARGUMENT;
        return NULL;
    }
    BsrEngine *engine = (BsrEngine *)calloc(1, sizeof(BsrEngine));
    if (!engine) {
        set_error("out of memory allocating engine");
        if (out_status) *out_status = BSR_ERR_OUT_OF_MEMORY;
        return NULL;
    }
    engine->cfg = cfg;
    if (out_status) *out_status = BSR_OK;
    return engine;
}

static uint8_t *read_optional_file(const char *path, size_t *out_len) {
    if (out_len) *out_len = 0;
    if (!path || path[0] == '\0') return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return NULL; }
    if (out_len) *out_len = got;
    return buf;
}

static void save_pipeline_cache_to_path(uint64_t handle, const char *path) {
    if (!bsr_native_model_save_pipeline_cache || !path || path[0] == '\0') return;
    int32_t need = bsr_native_model_save_pipeline_cache(handle, NULL, 0);
    if (need <= 0) return;
    uint8_t *buf = (uint8_t *)malloc((size_t)need);
    if (!buf) return;
    int32_t got = bsr_native_model_save_pipeline_cache(handle, buf, (size_t)need);
    if (got == need) {
        FILE *f = fopen(path, "wb");
        if (f) {
            (void)fwrite(buf, 1, (size_t)need, f);
            fclose(f);
        }
    }
    free(buf);
}

static int32_t refresh_model_info(BsrModel *model) {
    if (!model || !bsr_native_model_info) {
        set_error("model info unavailable");
        return BSR_ERR_UNSUPPORTED;
    }
    int32_t need = bsr_native_model_info(model->handle, NULL, 0);
    need = guard_call(need, "model info probe");
    if (need < 0) return need;
    char *json = (char *)malloc((size_t)need + 1u);
    if (!json) {
        set_error("out of memory allocating model info JSON");
        return BSR_ERR_OUT_OF_MEMORY;
    }
    int32_t wrote = bsr_native_model_info(model->handle, (uint8_t *)json, (size_t)need);
    wrote = guard_call(wrote, "model info");
    if (wrote < 0 || wrote != need) {
        if (wrote >= 0) {
            set_error("model info returned an inconsistent length");
            wrote = BSR_ERR_BACKEND_FAILED;
        }
        free(json);
        return wrote;
    }
    json[need] = '\0';
    free(model->info_json);
    model->info_json = json;
    model->info_len = (size_t)need;
    if (bsr_native_model_backend) {
        model->backend = bsr_native_model_backend(model->handle);
    }
    return BSR_OK;
}

static BsrModel *load_model_bytes(BsrEngine *engine, const uint8_t *data, size_t len,
                                  const uint8_t *path, size_t path_len, int32_t *out_status) {
    if (out_status) *out_status = BSR_ERR_PARSE;
    BsrModel *model = (BsrModel *)calloc(1, sizeof(BsrModel));
    if (!model) {
        set_error("out of memory allocating model handle");
        if (out_status) *out_status = BSR_ERR_OUT_OF_MEMORY;
        return NULL;
    }
    uint8_t *cache_buf = NULL;
    size_t cache_len = 0;
    if (engine->cfg.pipeline_cache_path && engine->cfg.pipeline_cache_path[0] != '\0') {
        cache_buf = read_optional_file(engine->cfg.pipeline_cache_path, &cache_len);
    }
    uint64_t handle = 0;
    uint32_t scale = 0, backend = 0, arch = 0, num_ops = 0;
    int32_t rc = bsr_native_model_create(
        data, len, path, path_len,
        cache_buf, cache_len,
        engine->cfg.backend, engine->cfg.kernel_pref, engine->cfg.precision,
        engine->cfg.tile_size, engine->cfg.vram_budget_bytes,
        engine->cfg.zero_copy_weights, engine->cfg.alpha_policy,
        &handle, &scale, &backend, &arch, &num_ops);
    free(cache_buf);
    rc = guard_call(rc, "model load");
    if (rc != BSR_OK || handle == 0) {
        if (rc == BSR_OK) {
            set_error("model load returned an empty handle");
            rc = BSR_ERR_BACKEND_FAILED;
        }
        if (out_status) *out_status = rc;
        free(model);
        return NULL;
    }
    model->engine = engine;
    model->handle = handle;
    model->scale = scale;
    model->backend = backend;
    model->arch_id = arch;
    model->num_ops = num_ops;
    if (path && path_len > 0) {
        model->path = (char *)malloc(path_len + 1u);
        if (model->path) {
            memcpy(model->path, path, path_len);
            model->path[path_len] = '\0';
        }
    }
    int32_t irc = refresh_model_info(model);
    if (irc != BSR_OK) {
        if (out_status) *out_status = irc;
        int32_t drc = bsr_native_model_destroy(handle);
        (void)guard_call(drc, "model destroy after info failure");
        free(model->path);
        free(model);
        return NULL;
    }
    if (engine->cfg.pipeline_cache_path && engine->cfg.pipeline_cache_path[0] != '\0') {
        save_pipeline_cache_to_path(handle, engine->cfg.pipeline_cache_path);
    }
    model->next = engine->models;
    engine->models = model;
    if (out_status) *out_status = BSR_OK;
    return model;
}

static int32_t cabi_model_load_memory(BsrEngine *engine, const uint8_t *data, size_t len,
                                       BsrModel **out_model) {
    clear_error();
    if (out_model) *out_model = NULL;
    if (!engine || !data || len == 0 || !out_model) {
        set_error("invalid argument to bsr_model_load_memory");
        return BSR_ERR_INVALID_ARGUMENT;
    }
    if (!api_enter()) return BSR_ERR_BACKEND_FAILED;
    int32_t status = BSR_OK;
    BsrModel *m = load_model_bytes(engine, data, len, NULL, 0, &status);
    api_leave();
    if (!m) return status;
    *out_model = m;
    return BSR_OK;
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(g_error, sizeof(g_error), "cannot open '%s': %s", path, strerror(errno));
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        set_error("failed to seek model file");
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        set_error("model file is empty or not seekable");
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        set_error("failed to rewind model file");
        return NULL;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        set_error("out of memory reading model file");
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)sz, f);
    int err = ferror(f);
    fclose(f);
    if (err || got != (size_t)sz) {
        free(buf);
        set_error("failed to read model file");
        return NULL;
    }
    *out_len = got;
    return buf;
}

static int32_t cabi_model_load_file(BsrEngine *engine, const char *path, BsrModel **out_model) {
    clear_error();
    if (out_model) *out_model = NULL;
    if (!engine || !path || path[0] == '\0' || !out_model) {
        set_error("invalid argument to bsr_model_load_file");
        return BSR_ERR_INVALID_ARGUMENT;
    }
    size_t len = 0;
    uint8_t *buf = read_entire_file(path, &len);
    if (!buf) return BSR_ERR_IO;
    if (!api_enter()) {
        free(buf);
        return BSR_ERR_BACKEND_FAILED;
    }
    int32_t status = BSR_OK;
    BsrModel *m = load_model_bytes(engine, buf, len, (const uint8_t *)path, strlen(path), &status);
    api_leave();
    free(buf);
    if (!m) {
        if (g_error[0] == '\0') set_error("model load failed");
        return status;
    }
    *out_model = m;
    return BSR_OK;
}

static int32_t cabi_model_info_json(const BsrModel *model, char *out, size_t out_cap) {
    clear_error();
    if (!model || !model->info_json) {
        set_error("invalid model handle");
        return BSR_ERR_INVALID_HANDLE;
    }
    size_t need = model->info_len;
    if (out != NULL && out_cap >= need + 1u) {
        memcpy(out, model->info_json, need);
        out[need] = '\0';
    }
    return (int32_t)need;
}

static int32_t cabi_upscale_rgba8(BsrEngine *engine, const BsrModel *model,
                                 const uint8_t *rgba_in, uint32_t width, uint32_t height,
                                 uint8_t *rgba_out, size_t out_cap,
                                 uint32_t *out_width, uint32_t *out_height) {
    clear_error();
    if (!engine || !model || model->engine != engine || !rgba_in || width == 0u || height == 0u) {
        set_error("invalid argument to bsr_upscale_rgba8");
        return BSR_ERR_INVALID_ARGUMENT;
    }
    uint64_t in_w = width, in_h = height;
    uint64_t scale = model->scale ? model->scale : 1u;
    if (in_w > 65535u || in_h > 65535u || in_w > (uint64_t)UINT32_MAX / scale ||
        in_h > (uint64_t)UINT32_MAX / scale) {
        set_error("input dimensions out of range");
        return BSR_ERR_INVALID_ARGUMENT;
    }
    uint32_t ow = (uint32_t)(in_w * scale);
    uint32_t oh = (uint32_t)(in_h * scale);
    if (out_width) *out_width = ow;
    if (out_height) *out_height = oh;
    uint64_t in_bytes = in_w * in_h * 4u;
    uint64_t out_bytes = (uint64_t)ow * (uint64_t)oh * 4u;
    if (in_bytes > (uint64_t)SIZE_MAX || out_bytes > (uint64_t)SIZE_MAX) {
        set_error("image size exceeds addressable memory");
        return BSR_ERR_INVALID_ARGUMENT;
    }
    if (!rgba_out || out_cap < (size_t)out_bytes) {
        snprintf(g_error, sizeof(g_error), "output buffer too small: need %llu bytes for %ux%u",
                 (unsigned long long)out_bytes, ow, oh);
        return BSR_ERR_OUTPUT_TOO_SMALL;
    }
    if (!api_enter()) return BSR_ERR_BACKEND_FAILED;
    BsrProgressFn prev_cb = g_active_progress;
    void *prev_user = g_active_progress_user;
    g_active_progress = engine->cfg.progress;
    g_active_progress_user = engine->cfg.progress_user_data;
    int32_t rc = bsr_native_model_upscale(
        model->handle, rgba_in, (size_t)in_bytes, width, height,
        rgba_out, (size_t)out_bytes);
    rc = guard_call(rc, "upscale");
    g_active_progress = prev_cb;
    g_active_progress_user = prev_user;
    api_leave();
    return rc;
}

static int32_t cabi_self_test(BsrEngine *engine, BsrModel *model) {
    clear_error();
    if (!engine || !model || model->engine != engine) {
        set_error("invalid argument to bsr_self_test");
        return BSR_ERR_INVALID_ARGUMENT;
    }
    if (!bsr_native_model_self_test) {
        set_error("self-test unavailable in this build");
        return BSR_ERR_UNSUPPORTED;
    }
    if (!api_enter()) return BSR_ERR_BACKEND_FAILED;
    int32_t rc = bsr_native_model_self_test(model->handle);
    if (rc == BSR_NATIVE_ERR_RELOAD_REQUIRED) {
        /* Model loaded with extmem dropped Zone 1 from RAM; reload the file for CPU fallback. */
        size_t len = 0;
        uint8_t *buf = model->path ? read_optional_file(model->path, &len) : NULL;
        if (!buf) {
            set_error("failed to reload model file for CPU fallback");
            rc = BSR_ERR_IO;
        } else {
            int32_t brc = bsr_native_model_restore_blob
                ? bsr_native_model_restore_blob(model->handle, buf, len)
                : BSR_ERR_UNSUPPORTED;
            free(buf);
            rc = (brc == BSR_OK) ? bsr_native_model_self_test(model->handle) : brc;
        }
    }
    rc = guard_call(rc, "self test");
    if (rc == BSR_OK) {
        (void)refresh_model_info(model);
    }
    api_leave();
    if (rc == BSR_ERR_SELF_TEST && g_error[0] == '\0') {
        set_error("driver canary self-test failed");
    }
    return rc;
}

static void cabi_destroy(BsrEngine *engine) {
    if (!engine) return;
    clear_error();
    if (api_enter()) {
        BsrModel *m = engine->models;
        while (m) {
            BsrModel *next = m->next;
            int32_t rc = bsr_native_model_destroy(m->handle);
            (void)guard_call(rc, "model destroy");
            free(m->info_json);
            free(m->path);
            free(m);
            m = next;
        }
        api_leave();
    }
    free(engine);
}

/* Raw-address bridges exported to Blood @export wrappers in pkg/bsr_cabi. Public C symbols
 * (bsr_*) are exported by those Blood wrappers through the Blood cdylib version script. */
uint32_t bsr_shim_abi_version(void) {
    return cabi_abi_version();
}

uint64_t bsr_shim_last_error(void) {
    return (uint64_t)(uintptr_t)cabi_last_error();
}

uint64_t bsr_shim_engine_create(uint64_t config_addr, uint64_t status_addr) {
    return (uint64_t)(uintptr_t)cabi_engine_create(
        (const BsrConfig *)(uintptr_t)config_addr,
        (int32_t *)(uintptr_t)status_addr);
}

int32_t bsr_shim_model_load_memory(uint64_t engine_addr, uint64_t data_addr,
                                   uint64_t len, uint64_t out_model_addr) {
    return cabi_model_load_memory(
        (BsrEngine *)(uintptr_t)engine_addr,
        (const uint8_t *)(uintptr_t)data_addr,
        (size_t)len,
        (BsrModel **)(uintptr_t)out_model_addr);
}

int32_t bsr_shim_model_load_file(uint64_t engine_addr, uint64_t path_addr,
                                 uint64_t out_model_addr) {
    return cabi_model_load_file(
        (BsrEngine *)(uintptr_t)engine_addr,
        (const char *)(uintptr_t)path_addr,
        (BsrModel **)(uintptr_t)out_model_addr);
}

int32_t bsr_shim_model_info_json(uint64_t model_addr, uint64_t out_addr, uint64_t out_cap) {
    return cabi_model_info_json(
        (const BsrModel *)(uintptr_t)model_addr,
        (char *)(uintptr_t)out_addr,
        (size_t)out_cap);
}

int32_t bsr_shim_upscale_rgba8(uint64_t engine_addr, uint64_t model_addr,
                               uint64_t rgba_in_addr, uint32_t width, uint32_t height,
                               uint64_t rgba_out_addr, uint64_t out_cap,
                               uint64_t out_width_addr, uint64_t out_height_addr) {
    return cabi_upscale_rgba8(
        (BsrEngine *)(uintptr_t)engine_addr,
        (const BsrModel *)(uintptr_t)model_addr,
        (const uint8_t *)(uintptr_t)rgba_in_addr,
        width, height,
        (uint8_t *)(uintptr_t)rgba_out_addr,
        (size_t)out_cap,
        (uint32_t *)(uintptr_t)out_width_addr,
        (uint32_t *)(uintptr_t)out_height_addr);
}

int32_t bsr_shim_self_test(uint64_t engine_addr, uint64_t model_addr) {
    return cabi_self_test(
        (BsrEngine *)(uintptr_t)engine_addr,
        (BsrModel *)(uintptr_t)model_addr);
}

void bsr_shim_destroy(uint64_t engine_addr) {
    cabi_destroy((BsrEngine *)(uintptr_t)engine_addr);
}
