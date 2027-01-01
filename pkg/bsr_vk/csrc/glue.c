#define _GNU_SOURCE
// Tiny native ABI glue retained by pkg/bsr_vk:
//   - thread-local diagnostic string backing bsr_last_error()
//   - C progress-callback callout (function pointer + user_data)
//   - lock-free C11 cancellation token storage for pkg/bsr_cabi / CancelSys
//   - Android JNI report sink, raw file writer, and process/binary telemetry
// No Vulkan headers or Vulkan entry points live here.
#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <dlfcn.h>

static _Thread_local char g_bsr_error[512];
static _Thread_local int32_t g_bsr_vk_error;

// Minimal lock-free cancellation token backing the public BsrCancelToken ABI.
// Exposed to Blood through the CancelSys service only; no Vulkan objects here.
typedef struct BsrCancelToken {
    _Atomic uint32_t cancelled;
} BsrCancelToken;

uint64_t bsr_glue_cancel_create(void) {
    BsrCancelToken *t = (BsrCancelToken *)calloc(1u, sizeof(*t));
    if (!t) return 0;
    atomic_init(&t->cancelled, 0u);
    return (uint64_t)(uintptr_t)t;
}

void bsr_glue_cancel_cancel(uint64_t handle) {
    BsrCancelToken *t = (BsrCancelToken *)(uintptr_t)handle;
    if (t) atomic_store_explicit(&t->cancelled, 1u, memory_order_release);
}

int32_t bsr_glue_cancel_is_cancelled(uint64_t handle) {
    const BsrCancelToken *t = (const BsrCancelToken *)(uintptr_t)handle;
    if (!t) return 0;
    return atomic_load_explicit(&t->cancelled, memory_order_acquire) != 0u ? 1 : 0;
}

void bsr_glue_cancel_reset(uint64_t handle) {
    BsrCancelToken *t = (BsrCancelToken *)(uintptr_t)handle;
    if (t) atomic_store_explicit(&t->cancelled, 0u, memory_order_release);
}

void bsr_glue_cancel_destroy(uint64_t handle) {
    BsrCancelToken *t = (BsrCancelToken *)(uintptr_t)handle;
    if (t) free(t);
}

void bsr_glue_set_vk_error(int32_t code) {
    g_bsr_vk_error = code;
}

int32_t bsr_glue_get_vk_error(void) {
    return g_bsr_vk_error;
}

void bsr_glue_clear_error(void) {
    g_bsr_error[0] = '\0';
}

void bsr_glue_set_error(const uint8_t *msg, size_t len) {
    if (!msg) len = 0;
    if (len > sizeof(g_bsr_error) - 1u) len = sizeof(g_bsr_error) - 1u;
    if (len > 0u) memcpy(g_bsr_error, msg, len);
    g_bsr_error[len] = '\0';
}

uint64_t bsr_glue_error_ptr(void) {
    return (uint64_t)(uintptr_t)g_bsr_error;
}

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

void bsr_glue_call_progress(uint64_t fp, uint32_t stage, uint32_t done, uint32_t total,
                            uint32_t tile_index, uint32_t op_index, uint32_t op_total,
                            uint64_t user) {
    if (!fp) return;
    BsrProgress ev;
    ev.stage = stage;
    ev.done = done;
    ev.total = total;
    ev.tile_index = tile_index;
    ev.op_index = op_index;
    ev.op_total = op_total;
    ev.reserved = 0u;
    ((BsrProgressFn)(uintptr_t)fp)(&ev, (void *)(uintptr_t)user);
}

void bsr_glue_android_write_report(const uint8_t *data, size_t len) {
#ifdef __ANDROID__
    FILE *f = fopen("/data/user/0/com.bloodsr.probe/report.txt", "wb");
    if (f) {
        (void)fwrite(data, 1u, len, f);
        fclose(f);
    }
    typedef int (*bsr_android_log_print_fn)(int prio, const char *tag, const char *fmt, ...);
    char buf[4096];
    size_t n = len < sizeof(buf) - 1u ? len : sizeof(buf) - 1u;
    if (n > 0u) memcpy(buf, data, n);
    buf[n] = '\0';
    void *loglib = dlopen("liblog.so", RTLD_NOW | RTLD_LOCAL);
    if (loglib) {
        bsr_android_log_print_fn log_print =
            (bsr_android_log_print_fn)dlsym(loglib, "__android_log_print");
        if (log_print) log_print(4, "BloodSRProbe", "%s", buf);
        dlclose(loglib);
    }
#else
    (void)data;
    (void)len;
#endif
}

int32_t bsr_glue_write_file_raw(const uint8_t *path, size_t path_len,
                                const uint8_t *data, size_t len) {
    if (!path || path_len == 0u || path_len >= 512u || (!data && len > 0u)) return -7;
    char p[512];
    memcpy(p, path, path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "wb");
    if (!f) return -7;
    size_t w = (len > 0u) ? fwrite(data, 1u, len, f) : 0u;
    int rc = fclose(f);
    return (w == len && rc == 0) ? 0 : -7;
}

uint64_t bsr_glue_peak_rss_kb(void) {
    FILE *f = fopen("/proc/self/status", "rb");
    if (!f) return 0u;
    char line[256];
    uint64_t kb = 0u;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6u) == 0) {
            unsigned long long v = 0;
            if (sscanf(line + 6, "%llu", &v) == 1) kb = (uint64_t)v;
            break;
        }
    }
    fclose(f);
    return kb;
}

uint64_t bsr_glue_self_binary_size(void) {
    struct stat st;
    Dl_info info;
    if (dladdr((void *)(uintptr_t)&bsr_glue_self_binary_size, &info) != 0 && info.dli_fname) {
        if (stat(info.dli_fname, &st) == 0) return (uint64_t)st.st_size;
    }
    if (stat("/proc/self/exe", &st) == 0) return (uint64_t)st.st_size;
    return 0u;
}
