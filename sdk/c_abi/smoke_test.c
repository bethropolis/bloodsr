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
#include <pthread.h>
#include <time.h>
#include <unistd.h>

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

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

typedef struct ProgressCapture {
    int expect_tag;
    int bad_tag;
    int count;
    int plans;
    int tiles;
    int done;
    BsrCancelToken *cancel_on_plan_done1;
    BsrCancelToken *cancel_on_first_tile;
    int signal_on_plan_done1;
    int signal_on_first_tile;
    int wait_finished_after_signal;
    pthread_mutex_t *mu;
    pthread_cond_t *cv;
    int *started;
    int *finished;
    int signaled;
} ProgressCapture;

typedef struct CancelThreadArgs {
    BsrCancelToken *token;
    pthread_mutex_t *mu;
    pthread_cond_t *cv;
    int *started;
    int *finished;
    int delay_us;
} CancelThreadArgs;

static void signal_cancel_thread(ProgressCapture *c) {
    pthread_mutex_lock(c->mu);
    *c->started = 1;
    c->signaled = 1;
    pthread_cond_broadcast(c->cv);
    if (c->wait_finished_after_signal) {
        while (!*c->finished) pthread_cond_wait(c->cv, c->mu);
    }
    pthread_mutex_unlock(c->mu);
}

static void capture_progress_cb(const BsrProgress *ev, void *user) {
    ProgressCapture *c = (ProgressCapture *)user;
    if (!c) return;
    if (c->expect_tag != 42 && c->expect_tag != 77) {
        /* tags are checked by the caller through ProgressCapture; marker only */
    }
    c->count++;
    if (ev->stage == BSR_PROGRESS_PLAN) {
        c->plans++;
        if (ev->done == 1u && c->cancel_on_plan_done1) {
            bsr_cancel_token_cancel(c->cancel_on_plan_done1);
        }
        if (ev->done == 1u && c->signal_on_plan_done1 && !c->signaled) {
            signal_cancel_thread(c);
        }
    } else if (ev->stage == BSR_PROGRESS_TILE) {
        c->tiles++;
        if (c->tiles == 1 && c->cancel_on_first_tile) {
            bsr_cancel_token_cancel(c->cancel_on_first_tile);
        }
        if (c->tiles == 1 && c->signal_on_first_tile && !c->signaled) {
            signal_cancel_thread(c);
        }
    } else if (ev->stage == BSR_PROGRESS_DONE) {
        c->done++;
    }
}

static void *cancel_thread_main(void *arg) {
    CancelThreadArgs *a = (CancelThreadArgs *)arg;
    pthread_mutex_lock(a->mu);
    while (!*a->started) pthread_cond_wait(a->cv, a->mu);
    pthread_mutex_unlock(a->mu);
    if (a->delay_us > 0) usleep((useconds_t)a->delay_us);
    bsr_cancel_token_cancel(a->token);
    pthread_mutex_lock(a->mu);
    *a->finished = 1;
    pthread_cond_broadcast(a->cv);
    pthread_mutex_unlock(a->mu);
    return NULL;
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

static void make_input(uint8_t *in, int w, int h) {
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int i = (y * w + x) * 4;
        in[i] = (uint8_t)(x * 7 + y * 3 + 1);
        in[i + 1] = (uint8_t)(x * 13 + y * 5 + 2);
        in[i + 2] = (uint8_t)(x * 29 + y * 11 + 3);
        in[i + 3] = (uint8_t)(32 + ((x + y) % 7) * 30);
    }
}

static int recovery_check(BsrEngine *eng, BsrModel *model, const uint8_t *in,
                          int w, int h, const uint8_t *baseline, size_t out_n,
                          uint32_t tile_override, BsrCancelToken *token,
                          const char *label) {
    uint8_t *out = malloc(out_n);
    if (!out) return 1;
    memset(out, 0xA5, out_n);
    BsrUpscaleOptions opts = BSR_UPSCALE_OPTIONS_INIT;
    opts.tile_size_override = tile_override;
    opts.cancel_token = token;
    uint32_t ow = 0, oh = 0;
    int32_t rc = bsr_upscale_rgba8_ex(eng, model, in, (uint32_t)w, (uint32_t)h,
                                      out, out_n, &ow, &oh, &opts);
    if (rc != BSR_OK || ow != (uint32_t)w * 2 || oh != (uint32_t)h * 2) {
        printf("recovery [%s] failed rc=%d err=%s\n", label, rc, bsr_last_error());
        free(out);
        return 1;
    }
    if (memcmp(out, baseline, out_n) != 0) {
        size_t diffs = 0, first = 0;
        for (size_t i = 0; i < out_n; i++) {
            if (out[i] != baseline[i]) {
                if (diffs == 0) first = i;
                diffs++;
            }
        }
        printf("recovery [%s] output differs from uninterrupted baseline diff_bytes=%zu first=%zu got=%u want=%u\n",
               label, diffs, first, (unsigned)out[first], (unsigned)baseline[first]);
        free(out);
        return 1;
    }
    free(out);
    return 0;
}

static int run_cancel_tests(const char *model_path) {
    printf("cancellation tests: model=%s\n", model_path);
    /* Token API null-safety, idempotence, reset. */
    bsr_cancel_token_cancel(NULL);
    bsr_cancel_token_reset(NULL);
    bsr_cancel_token_destroy(NULL);
    if (bsr_cancel_token_is_cancelled(NULL) != 0) {
        printf("NULL token is_cancelled != 0\n");
        return 1;
    }
    BsrCancelToken *sanity = bsr_cancel_token_create();
    if (!sanity || bsr_cancel_token_is_cancelled(sanity) != 0) {
        printf("token create failed\n");
        return 1;
    }
    bsr_cancel_token_cancel(sanity);
    bsr_cancel_token_cancel(sanity);
    if (bsr_cancel_token_is_cancelled(sanity) != 1) {
        printf("token cancel not idempotent\n");
        return 1;
    }
    bsr_cancel_token_reset(sanity);
    if (bsr_cancel_token_is_cancelled(sanity) != 0) {
        printf("token reset failed\n");
        return 1;
    }
    bsr_cancel_token_destroy(sanity);

    const int W = 96, H = 96;
    const uint32_t OW = (uint32_t)W * 2, OH = (uint32_t)H * 2;
    const size_t out_n = (size_t)OW * OH * 4u;
    size_t mlen = 0;
    uint8_t *mbytes = read_file(model_path, &mlen);
    if (!mbytes) { printf("cancel tests cannot read model %s\n", model_path); return 1; }
    uint8_t *in = malloc((size_t)W * H * 4u);
    uint8_t *baseline = malloc(out_n);
    if (!in || !baseline) { printf("cancel tests oom\n"); return 1; }
    make_input(in, W, H);

    for (int b = 0; b < 2; b++) {
        uint32_t backend = b == 0 ? BSR_BACKEND_CPU : BSR_BACKEND_VULKAN;
        const char *bname = b == 0 ? "cpu" : "vulkan";
        BsrConfig cfg = BSR_CONFIG_INIT;
        cfg.backend = backend;
        cfg.precision = BSR_PRECISION_F16;
        int32_t st = 0;
        BsrEngine *eng = bsr_engine_create(&cfg, &st);
        if (!eng || st != BSR_OK) { printf("cancel %s engine create failed\n", bname); return 1; }
        BsrModel *model = NULL;
        int32_t lrc = bsr_model_load_memory(eng, mbytes, mlen, &model);
        if (lrc != BSR_OK || !model) {
            printf("cancel %s model load failed rc=%d err=%s\n", bname, lrc, bsr_last_error());
            return 1;
        }
        /* Uninterrupted baseline with the same tiled options used by cancellation calls. */
        {
            BsrUpscaleOptions bopts = BSR_UPSCALE_OPTIONS_INIT;
            bopts.tile_size_override = 64u;
            uint32_t ow = 0, oh = 0;
            int32_t rc = bsr_upscale_rgba8_ex(eng, model, in, (uint32_t)W, (uint32_t)H,
                                              baseline, out_n, &ow, &oh, &bopts);
            if (rc != BSR_OK || ow != OW || oh != OH) {
                printf("cancel %s baseline failed rc=%d err=%s\n", bname, rc, bsr_last_error());
                return 1;
            }
        }

        /* (a) Pre-cancelled token returns BSR_ERR_CANCELLED before input copy/backend. */
        BsrCancelToken *tok = bsr_cancel_token_create();
        if (!tok) { printf("cancel %s token create failed\n", bname); return 1; }
        bsr_cancel_token_cancel(tok);
        ProgressCapture cap;
        memset(&cap, 0, sizeof(cap));
        cap.expect_tag = 77;
        BsrUpscaleOptions opts = BSR_UPSCALE_OPTIONS_INIT;
        opts.tile_size_override = 64u;
        opts.cancel_token = tok;
        opts.progress = capture_progress_cb;
        opts.progress_user_data = &cap;
        uint8_t *out = malloc(out_n);
        if (!out) return 1;
        uint32_t ow = 0, oh = 0;
        int32_t rc = bsr_upscale_rgba8_ex(eng, model, in, (uint32_t)W, (uint32_t)H,
                                          out, out_n, &ow, &oh, &opts);
        if (rc != BSR_ERR_CANCELLED || !bsr_last_error()[0] ||
            !strstr(bsr_last_error(), "cancelled") || cap.done != 0) {
            printf("pre-cancel %s failed rc=%d err='%s' done=%d\n",
                   bname, rc, bsr_last_error(), cap.done);
            return 1;
        }
        printf("  pre-cancel %s rc=%d err='%s' done_events=%d\n",
               bname, rc, bsr_last_error(), cap.done);
        /* (c) Immediate recovery with a fresh token. */
        BsrCancelToken *fresh = bsr_cancel_token_create();
        if (!fresh || recovery_check(eng, model, in, W, H, baseline, out_n, 64u, fresh,
                                     bname)) {
            printf("pre-cancel fresh-token recovery failed\n");
            return 1;
        }
        bsr_cancel_token_destroy(fresh);
        /* (c) Recovery after resetting the SAME token. */
        bsr_cancel_token_reset(tok);
        if (bsr_cancel_token_is_cancelled(tok) != 0 ||
            recovery_check(eng, model, in, W, H, baseline, out_n, 64u, tok, bname)) {
            printf("pre-cancel reset recovery failed\n");
            return 1;
        }
        bsr_cancel_token_destroy(tok);

        /* (b1) Mid-upscale cancel from the progress callback. */
        tok = bsr_cancel_token_create();
        if (!tok) return 1;
        memset(&cap, 0, sizeof(cap));
        cap.expect_tag = 77;
        opts = (BsrUpscaleOptions)BSR_UPSCALE_OPTIONS_INIT;
        opts.tile_size_override = 64u;
        opts.cancel_token = tok;
        opts.progress = capture_progress_cb;
        opts.progress_user_data = &cap;
        if (backend == BSR_BACKEND_CPU) {
            cap.cancel_on_plan_done1 = tok;
        } else {
            cap.cancel_on_first_tile = tok;
        }
        double t0 = now_ms();
        memset(out, 0, out_n);
        rc = bsr_upscale_rgba8_ex(eng, model, in, (uint32_t)W, (uint32_t)H,
                                  out, out_n, &ow, &oh, &opts);
        double elapsed = now_ms() - t0;
        if (rc != BSR_ERR_CANCELLED || !strstr(bsr_last_error(), "cancelled") ||
            cap.done != 0 || elapsed > 2000.0) {
            printf("progress-cancel %s failed rc=%d err='%s' done=%d elapsed=%.1fms\n",
                   bname, rc, bsr_last_error(), cap.done, elapsed);
            return 1;
        }
        printf("  progress-cancel %s rc=%d elapsed=%.1fms tiles=%d plans=%d done_events=%d\n",
               bname, rc, elapsed, cap.tiles, cap.plans, cap.done);
        bsr_cancel_token_reset(tok);
        if (bsr_cancel_token_is_cancelled(tok) != 0 ||
            recovery_check(eng, model, in, W, H, baseline, out_n, 64u, tok,
                           bname)) {
            printf("progress-cancel reset recovery failed\n");
            return 1;
        }
        bsr_cancel_token_destroy(tok);

        /* (b2) Mid-upscale cancel from a concurrent pthread. */
        tok = bsr_cancel_token_create();
        if (!tok) return 1;
        pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
        int started = 0, finished = 0;
        CancelThreadArgs args;
        args.token = tok;
        args.mu = &mu;
        args.cv = &cv;
        args.started = &started;
        args.finished = &finished;
        args.delay_us = backend == BSR_BACKEND_CPU ? 1000 : 0;
        pthread_t th;
        if (pthread_create(&th, NULL, cancel_thread_main, &args) != 0) {
            printf("pthread_create failed\n");
            return 1;
        }
        memset(&cap, 0, sizeof(cap));
        cap.expect_tag = 77;
        cap.mu = &mu;
        cap.cv = &cv;
        cap.started = &started;
        cap.finished = &finished;
        if (backend == BSR_BACKEND_CPU) {
            cap.signal_on_plan_done1 = 1;
        } else {
            cap.signal_on_first_tile = 1;
            cap.wait_finished_after_signal = 1;
        }
        opts = (BsrUpscaleOptions)BSR_UPSCALE_OPTIONS_INIT;
        opts.tile_size_override = 64u;
        opts.cancel_token = tok;
        opts.progress = capture_progress_cb;
        opts.progress_user_data = &cap;
        t0 = now_ms();
        rc = bsr_upscale_rgba8_ex(eng, model, in, (uint32_t)W, (uint32_t)H,
                                  out, out_n, &ow, &oh, &opts);
        elapsed = now_ms() - t0;
        pthread_join(th, NULL);
        if (rc != BSR_ERR_CANCELLED || !strstr(bsr_last_error(), "cancelled") ||
            cap.done != 0 || elapsed > 2000.0) {
            printf("pthread-cancel %s failed rc=%d err='%s' done=%d elapsed=%.1fms\n",
                   bname, rc, bsr_last_error(), cap.done, elapsed);
            return 1;
        }
        printf("  pthread-cancel %s rc=%d elapsed=%.1fms tiles=%d plans=%d done_events=%d\n",
               bname, rc, elapsed, cap.tiles, cap.plans, cap.done);
        fresh = bsr_cancel_token_create();
        if (!fresh || recovery_check(eng, model, in, W, H, baseline, out_n, 64u, fresh,
                                     bname)) {
            printf("pthread-cancel fresh recovery failed\n");
            return 1;
        }
        bsr_cancel_token_destroy(fresh);
        /* Legacy API must be immediately reusable with identical result. */
        memset(out, 0x5A, out_n);
        ow = oh = 0;
        rc = bsr_upscale_rgba8(eng, model, in, (uint32_t)W, (uint32_t)H,
                               out, out_n, &ow, &oh);
        if (rc != BSR_OK || ow != OW || oh != OH || memcmp(out, baseline, out_n) != 0) {
            printf("pthread-cancel legacy recovery failed rc=%d err=%s\n",
                   rc, bsr_last_error());
            return 1;
        }
        bsr_cancel_token_destroy(tok);
        pthread_mutex_destroy(&mu);
        pthread_cond_destroy(&cv);
        free(out);
        bsr_destroy(eng);
    }

    /* (d) Per-call tile_size_override + progress override without mutating engine defaults. */
    {
        BsrConfig cfg = BSR_CONFIG_INIT;
        cfg.backend = BSR_BACKEND_VULKAN;
        cfg.precision = BSR_PRECISION_F16;
        cfg.tile_size = 0u;
        ProgressCapture engcap;
        memset(&engcap, 0, sizeof(engcap));
        engcap.expect_tag = 42;
        cfg.progress = capture_progress_cb;
        cfg.progress_user_data = &engcap;
        int32_t st = 0;
        BsrEngine *eng = bsr_engine_create(&cfg, &st);
        if (!eng || st != BSR_OK) { printf("options engine create failed\n"); return 1; }
        BsrModel *model = NULL;
        int32_t lrc = bsr_model_load_memory(eng, mbytes, mlen, &model);
        if (lrc != BSR_OK || !model) {
            printf("options model load failed rc=%d err=%s\n", lrc, bsr_last_error());
            return 1;
        }
        /* Model load's canary may emit progress through the engine callback; start clean. */
        memset(&engcap, 0, sizeof(engcap));
        engcap.expect_tag = 42;
        uint8_t *out = malloc(out_n);
        if (!out) return 1;
        uint32_t ow = 0, oh = 0;
        /* Default engine path: full-frame tile (tile_size=0). */
        int32_t rc = bsr_upscale_rgba8(eng, model, in, (uint32_t)W, (uint32_t)H,
                                       baseline, out_n, &ow, &oh);
        if (rc != BSR_OK || engcap.tiles != 1 || engcap.done != 1) {
            printf("options default call failed rc=%d tiles=%d done=%d\n",
                   rc, engcap.tiles, engcap.done);
            return 1;
        }
        int eng_count_before = engcap.count;
        ProgressCapture ov;
        memset(&ov, 0, sizeof(ov));
        ov.expect_tag = 77;
        BsrUpscaleOptions opts = BSR_UPSCALE_OPTIONS_INIT;
        opts.tile_size_override = 64u;
        opts.progress = capture_progress_cb;
        opts.progress_user_data = &ov;
        rc = bsr_upscale_rgba8_ex(eng, model, in, (uint32_t)W, (uint32_t)H,
                                  out, out_n, &ow, &oh, &opts);
        if (rc != BSR_OK || ov.tiles < 2 || ov.done != 1 ||
            engcap.count != eng_count_before || engcap.done != 1 ||
            memcmp(out, baseline, out_n) != 0) {
            printf("options override failed rc=%d ov_tiles=%d ov_done=%d eng_delta=%d\n",
                   rc, ov.tiles, ov.done, engcap.count - eng_count_before);
            return 1;
        }
        printf("  options override: tile=64 -> tiles=%d, engine_default_calls_unchanged=%d\n",
               ov.tiles, engcap.count == eng_count_before);
        /* Per-call NULL progress falls back to engine config. */
        engcap.count = engcap.plans = engcap.tiles = engcap.done = 0;
        opts = (BsrUpscaleOptions)BSR_UPSCALE_OPTIONS_INIT;
        opts.tile_size_override = 64u;
        opts.progress = NULL;
        opts.progress_user_data = NULL;
        rc = bsr_upscale_rgba8_ex(eng, model, in, (uint32_t)W, (uint32_t)H,
                                  out, out_n, &ow, &oh, &opts);
        if (rc != BSR_OK || engcap.tiles < 2 || engcap.done != 1 ||
            memcmp(out, baseline, out_n) != 0) {
            printf("options progress fallback failed rc=%d tiles=%d done=%d\n",
                   rc, engcap.tiles, engcap.done);
            return 1;
        }
        /* Engine defaults unchanged: legacy call still full-frame and same callback. */
        engcap.count = engcap.plans = engcap.tiles = engcap.done = 0;
        rc = bsr_upscale_rgba8(eng, model, in, (uint32_t)W, (uint32_t)H,
                               out, out_n, &ow, &oh);
        if (rc != BSR_OK || engcap.tiles != 1 || engcap.done != 1 ||
            memcmp(out, baseline, out_n) != 0) {
            printf("options mutated engine defaults rc=%d tiles=%d done=%d\n",
                   rc, engcap.tiles, engcap.done);
            return 1;
        }
        /* options == NULL delegates to the same path as bsr_upscale_rgba8. */
        rc = bsr_upscale_rgba8_ex(eng, model, in, (uint32_t)W, (uint32_t)H,
                                  out, out_n, &ow, &oh, NULL);
        if (rc != BSR_OK || memcmp(out, baseline, out_n) != 0) {
            printf("options NULL delegation failed rc=%d\n", rc);
            return 1;
        }
        BsrUpscaleOptions bad = BSR_UPSCALE_OPTIONS_INIT;
        bad.struct_size = 4u;
        rc = bsr_upscale_rgba8_ex(eng, model, in, (uint32_t)W, (uint32_t)H,
                                  out, out_n, &ow, &oh, &bad);
        if (rc != BSR_ERR_INVALID_ARGUMENT || !bsr_last_error()[0]) {
            printf("invalid options.struct_size accepted rc=%d\n", rc);
            return 1;
        }
        printf("  options struct_size validation + fallback/default invariants OK\n");
        free(out);
        bsr_destroy(eng);
    }

    free(in);
    free(baseline);
    free(mbytes);
    printf("cancellation tests OK\n");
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

    if (run_cancel_tests(model_path)) return 1;
    printf("cabi smoke tests OK\n");
    return 0;
}
