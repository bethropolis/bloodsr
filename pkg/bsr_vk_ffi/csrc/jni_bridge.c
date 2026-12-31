#define _GNU_SOURCE
// On-device probe report sink for the optional APK harness.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <dlfcn.h>

typedef int (*bsr_android_log_print_fn)(int prio, const char* tag, const char* fmt, ...);

void bsr_android_write_report(const uint8_t* data, size_t len) {
#ifdef __ANDROID__
    // Best-effort app-private file, plus logcat via dlopen("liblog.so") so no -llog is required.
    FILE* f = fopen("/data/user/0/com.bloodsr.probe/report.txt", "wb");
    if (f) {
        fwrite(data, 1, len, f);
        fclose(f);
    }
    char buf[4096];
    size_t n = len < sizeof(buf) - 1 ? len : sizeof(buf) - 1;
    for (size_t i = 0; i < n; i++) buf[i] = (char)data[i];
    buf[n] = 0;
    void* loglib = dlopen("liblog.so", RTLD_NOW | RTLD_LOCAL);
    if (loglib) {
        bsr_android_log_print_fn log_print =
            (bsr_android_log_print_fn)dlsym(loglib, "__android_log_print");
        if (log_print) log_print(4 /* ANDROID_LOG_INFO */, "BloodSRProbe", "%s", buf);
        dlclose(loglib);
    }
#else
    (void)data;
    (void)len;
#endif
}

// Raw truncate-write to a path (preserves existing file permissions; no atomic rename).
// Used by the APK harness so host-side shell can read output/report files pre-created 0666.
int32_t bsr_vk_write_file_raw(const uint8_t* path, size_t path_len, const uint8_t* data, size_t len) {
    if (!path || path_len == 0 || path_len >= 512 || (!data && len > 0)) return -7;
    char p[512];
    for (size_t i = 0; i < path_len; i++) p[i] = (char)path[i];
    p[path_len] = 0;
    FILE* f = fopen(p, "wb");
    if (!f) return -7;
    size_t w = (len > 0) ? fwrite(data, 1, len, f) : 0;
    int rc = fclose(f);
    return (w == len && rc == 0) ? 0 : -7;
}

uint64_t bsr_vk_peak_rss_kb(void) {
    FILE* f = fopen("/proc/self/status", "rb");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            unsigned long long v = 0;
            if (sscanf(line + 6, "%llu", &v) == 1) kb = (uint64_t)v;
            break;
        }
    }
    fclose(f);
    return kb;
}

uint64_t bsr_vk_self_binary_size(void) {
    struct stat st;
    Dl_info info;
    if (dladdr((void*)(uintptr_t)&bsr_vk_self_binary_size, &info) != 0 && info.dli_fname) {
        if (stat(info.dli_fname, &st) == 0) return (uint64_t)st.st_size;
    }
    if (stat("/proc/self/exe", &st) == 0) return (uint64_t)st.st_size;
    return 0;
}
