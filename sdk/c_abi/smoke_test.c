/*
 * Host smoke/contract test for libbloodsr (sdk/c_abi/bloodsr.h).
 *
 * Build (after building target/libbloodsr.so):
 *   cc -std=c11 -O2 -Wall -Wextra -I sdk/c_abi sdk/c_abi/smoke_test.c \
 *      -L target -lbloodsr -Wl,-rpath,$PWD/target -o target/test_cabi
 * Run (defaults to the self-authored MIT synthetic fixture; pass any .bsr to override):
 *   target/test_cabi
 *   target/test_cabi path/to/model.bsr
 */
#define _GNU_SOURCE
#include "bloodsr.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int progress_count = 0;
static int progress_tiles = 0;
static int progress_done = 0;

static void on_progress(const BsrProgress *ev, void *user) {
    int *tag = (int *)user;
    if (!tag || *tag != 42) {
        fprintf(stderr, "progress user_data mismatch\n");
        exit(1);
    }
    progress_count++;
    if (ev->stage == BSR_PROGRESS_TILE) progress_tiles++;
    if (ev->stage == BSR_PROGRESS_DONE) progress_done++;
}

static uint8_t *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return NULL; }
    uint8_t *b = malloc((size_t)n);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) {
        free(b); fclose(f); return NULL;
    }
    fclose(f);
    *len = (size_t)n;
    return b;
}

static int run_backend(const char *model_path, uint32_t backend, uint32_t alpha_policy,
                       int w, int h, uint8_t **out_rgba, size_t *out_bytes) {
    BsrConfig cfg = BSR_CONFIG_INIT;
    cfg.backend = backend;
    cfg.alpha_policy = alpha_policy;
    cfg.precision = BSR_PRECISION_F16;
    int tag = 42;
    cfg.progress = on_progress;
    cfg.progress_user_data = &tag;
    int32_t status = 123;
    progress_count = progress_tiles = progress_done = 0;

    BsrEngine *eng = bsr_engine_create(&cfg, &status);
    if (!eng || status != BSR_OK) {
        printf("engine_create failed status=%d err=%s\n", status, bsr_last_error());
        return 1;
    }
    size_t mlen = 0;
    uint8_t *mbytes = read_file(model_path, &mlen);
    if (!mbytes) { printf("cannot read model: %s\n", model_path); return 1; }
    BsrModel *model = NULL;
    int32_t rc = bsr_model_load_memory(eng, mbytes, mlen, &model);
    free(mbytes);
    if (rc != BSR_OK || !model) {
        printf("load_memory failed rc=%d err=%s\n", rc, bsr_last_error());
        return 1;
    }
    BsrModel *model2 = NULL;
    rc = bsr_model_load_file(eng, model_path, &model2);
    if (rc != BSR_OK || !model2) {
        printf("load_file failed rc=%d err=%s\n", rc, bsr_last_error());
        return 1;
    }

    int32_t need = bsr_model_info_json(model, NULL, 0);
    if (need <= 0) { printf("info probe failed %d %s\n", need, bsr_last_error()); return 1; }
    char *info = malloc((size_t)need + 1);
    if (!info) return 1;
    int32_t got = bsr_model_info_json(model, info, (size_t)need + 1);
    if (got != need) { printf("info len mismatch %d vs %d\n", got, need); return 1; }
    if (!strstr(info, "\"license\"") || !strstr(info, "\"creator_attribution\"") ||
        !strstr(info, "\"source_url\"") || !strstr(info, "\"weight_slab_bytes\"")) {
        printf("required metadata keys missing!\n");
        return 1;
    }
    char tiny[4];
    if (bsr_model_info_json(model, tiny, sizeof(tiny)) != need) {
        printf("info size-probe contract failed\n");
        return 1;
    }
    printf("  [backend=%u] info=%d bytes: %s\n", backend, need, info);
    free(info);

    uint8_t *in = malloc((size_t)w * h * 4);
    if (!in) return 1;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int i = (y * w + x) * 4;
        in[i] = (uint8_t)(x * 7 + y * 3);
        in[i + 1] = (uint8_t)(x * 13 + y * 5);
        in[i + 2] = (uint8_t)(x * 29 + y * 11);
        in[i + 3] = (uint8_t)(32 + ((x + y) % 7) * 30);
    }
    uint32_t ow = 0, oh = 0;
    rc = bsr_upscale_rgba8(eng, model, in, (uint32_t)w, (uint32_t)h, NULL, 0, &ow, &oh);
    if (rc != BSR_ERR_OUTPUT_TOO_SMALL || ow != (uint32_t)w * 2 || oh != (uint32_t)h * 2) {
        printf("size probe failed rc=%d ow=%u oh=%u err=%s\n", rc, ow, oh, bsr_last_error());
        return 1;
    }
    size_t on = (size_t)ow * oh * 4;
    uint8_t *out = malloc(on);
    if (!out) return 1;
    rc = bsr_upscale_rgba8(eng, model, in, (uint32_t)w, (uint32_t)h, out, on, &ow, &oh);
    if (rc != BSR_OK) {
        printf("upscale failed rc=%d err=%s\n", rc, bsr_last_error());
        return 1;
    }
    printf("  upscale %dx%d -> %ux%u progress=%d tiles=%d done=%d\n",
           w, h, ow, oh, progress_count, progress_tiles, progress_done);
    if (progress_count < 4 || progress_tiles < 1 || progress_done < 1) {
        printf("progress callbacks missing!\n");
        return 1;
    }
    for (uint32_t y = 0; y < oh; y++) for (uint32_t x = 0; x < ow; x++) {
        uint8_t a = out[(y * ow + x) * 4 + 3];
        uint8_t want = (alpha_policy == BSR_ALPHA_PRESERVE)
            ? in[((y / 2) * (uint32_t)w + (x / 2)) * 4 + 3] : 255;
        if (a != want) {
            printf("alpha mismatch at %u,%u got %u want %u\n", x, y, a, want);
            return 1;
        }
    }
    free(in);
    bsr_destroy(eng);
    *out_rgba = out;
    *out_bytes = on;
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1]
        : "sdk/c_abi/fixtures/bloodsr-synthetic-2x.bsr";
    printf("abi=%u\n", bsr_abi_version());
    if (bsr_abi_version() != BSR_ABI_VERSION) return 1;

    uint8_t *cpu = NULL, *vk = NULL, *autob = NULL;
    size_t cpu_n = 0, vk_n = 0, auto_n = 0;
    if (run_backend(model_path, BSR_BACKEND_CPU, BSR_ALPHA_PRESERVE, 16, 16, &cpu, &cpu_n)) {
        return 1;
    }
    if (run_backend(model_path, BSR_BACKEND_VULKAN, BSR_ALPHA_OPAQUE, 16, 16, &vk, &vk_n)) {
        return 1;
    }
    if (run_backend(model_path, BSR_BACKEND_AUTO, BSR_ALPHA_PRESERVE, 16, 16, &autob, &auto_n)) {
        return 1;
    }
    int maxd = 0, diff = 0;
    for (size_t i = 0; i < cpu_n; i++) {
        if ((i % 4) == 3) continue;
        int d = abs((int)cpu[i] - (int)vk[i]);
        if (d) diff++;
        if (d > maxd) maxd = d;
    }
    printf("cpu-vulkan small RGB diff bytes=%d max=%d\n", diff, maxd);
    if (maxd > 2) { printf("cpu/vulkan parity failed\n"); return 1; }
    free(cpu); free(vk); free(autob);

    int32_t st = 0;
    BsrEngine *e = bsr_engine_create(NULL, &st);
    if (!e || st != BSR_OK) return 1;
    BsrModel *m = (BsrModel *)1;
    uint8_t bad[128] = {0};
    int32_t rc = bsr_model_load_memory(e, bad, sizeof(bad), &m);
    if (rc >= 0 || m != NULL) { printf("malformed model accepted!\n"); return 1; }
    printf("malformed model rc=%d err=%s\n", rc, bsr_last_error());
    m = (BsrModel *)1;
    {
        BsrEngine *se = bsr_engine_create(NULL, &st);
        BsrModel *sm = NULL;
        if (!se || st != BSR_OK) return 1;
        int32_t lrc = bsr_model_load_file(se, model_path, &sm);
        if (lrc != BSR_OK || !sm) { printf("self-test model load failed %d %s\n", lrc, bsr_last_error()); return 1; }
        int32_t trc = bsr_self_test(se, sm);
        if (trc != BSR_OK) { printf("bsr_self_test failed %d %s\n", trc, bsr_last_error()); return 1; }
        printf("driver canary self-test OK\n");
        bsr_destroy(se);
    }
    m = (BsrModel *)1;
    rc = bsr_model_load_file(e, "/nonexistent.bsr", &m);
    if (rc != BSR_ERR_IO || m != NULL) { printf("missing model handling failed!\n"); return 1; }
    printf("missing file rc=%d err=%s\n", rc, bsr_last_error());
    bsr_destroy(e);
    bsr_destroy(NULL);

    BsrConfig badcfg = BSR_CONFIG_INIT;
    badcfg.struct_size = 4;
    st = 0;
    e = bsr_engine_create(&badcfg, &st);
    if (e || st != BSR_ERR_INVALID_ARGUMENT) { printf("invalid config accepted!\n"); return 1; }

    /* Explicit Vulkan + F32 must be rejected, never silently run CPU. */
    {
        BsrConfig f32cfg = BSR_CONFIG_INIT;
        f32cfg.backend = BSR_BACKEND_VULKAN;
        f32cfg.precision = BSR_PRECISION_F32;
        BsrEngine *fe = bsr_engine_create(&f32cfg, &st);
        if (!fe || st != BSR_OK) { printf("f32 engine create failed\n"); return 1; }
        BsrModel *fm = NULL;
        int32_t frc = bsr_model_load_file(fe, model_path, &fm);
        if (frc != BSR_ERR_UNSUPPORTED || fm != NULL) {
            printf("explicit vulkan+f32 not rejected: rc=%d err=%s\n", frc, bsr_last_error());
            return 1;
        }
        printf("explicit vulkan+f32 rc=%d err=%s\n", frc, bsr_last_error());
        bsr_destroy(fe);
    }

    /* Pipeline cache persistence: first load writes the cache file; second load reads it. */
    {
        const char *cache_path = "target/test_cabi_pipeline_cache.bin";
        remove(cache_path);
        BsrConfig ccfg = BSR_CONFIG_INIT;
        ccfg.backend = BSR_BACKEND_VULKAN;
        ccfg.zero_copy_weights = 1u;
        ccfg.pipeline_cache_path = cache_path;
        BsrEngine *ce = bsr_engine_create(&ccfg, &st);
        if (!ce || st != BSR_OK) { printf("cache engine create failed\n"); return 1; }
        BsrModel *cm = NULL;
        int32_t crc = bsr_model_load_file(ce, model_path, &cm);
        if (crc != BSR_OK || !cm) {
            printf("cache first load failed rc=%d err=%s\n", crc, bsr_last_error());
            return 1;
        }
        size_t clen = 0;
        uint8_t *cbytes = read_file(cache_path, &clen);
        if (!cbytes || clen == 0) {
            printf("pipeline cache file not written\n");
            return 1;
        }
        printf("pipeline cache written: %zu bytes\n", clen);
        free(cbytes);
        bsr_destroy(ce);

        BsrEngine *ce2 = bsr_engine_create(&ccfg, &st);
        if (!ce2 || st != BSR_OK) { printf("cache engine recreate failed\n"); return 1; }
        BsrModel *cm2 = NULL;
        crc = bsr_model_load_file(ce2, model_path, &cm2);
        if (crc != BSR_OK || !cm2) {
            printf("cache second load failed rc=%d err=%s\n", crc, bsr_last_error());
            return 1;
        }
        int32_t need = bsr_model_info_json(cm2, NULL, 0);
        char *cinfo = (need > 0) ? malloc((size_t)need + 1) : NULL;
        if (!cinfo || bsr_model_info_json(cm2, cinfo, (size_t)need + 1) != need) {
            printf("cache info probe failed\n");
            return 1;
        }
        const char *p = strstr(cinfo, "\"pipeline_cache_bytes\":");
        long cached = p ? strtol(p + strlen("\"pipeline_cache_bytes\":"), NULL, 10) : 0;
        const char *rp = strstr(cinfo, "\"retained_blob_bytes\":");
        long retained = rp ? strtol(rp + strlen("\"retained_blob_bytes\":"), NULL, 10) : -1;
        int extmem = strstr(cinfo, "\"extmem_active\":true") != NULL;
        printf("pipeline cache second load: pipeline_cache_bytes=%ld retained_blob_bytes=%ld extmem_active=%d\n",
               cached, retained, extmem);
        if (cached <= 0) { printf("pipeline cache not loaded on second run\n"); return 1; }
        if (extmem && retained != 0) { printf("extmem load retained duplicate weight blob\n"); return 1; }
        free(cinfo);
        bsr_destroy(ce2);
    }

    printf("cabi smoke tests OK\n");
    return 0;
}
