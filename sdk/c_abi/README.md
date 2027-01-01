# BloodSR Native C ABI (`libbloodsr`)

`sdk/c_abi/bloodsr.h` is the shared opaque-handle C interface for Android JNI wrappers and
native applications. One `libbloodsr.so` (Android ARM64 or host) contains the pure Blood
core, the schedule-driven Vulkan backend, and the CPU fallback oracle.

## Build and link

```bash
# Host shared library
blood build bsr_cabi --emit cdylib --release -o target/libbloodsr.so

# Android ARM64 shared library (strip + check seal)
ANDROID_NDK_HOME=/path/to/ndk \
  blood build bsr_cabi --emit cdylib --target android-arm64 --release \
  -o target/android-arm64/libbloodsr.so
llvm-strip --strip-all target/android-arm64/libbloodsr.so
./scripts/check_seal.sh target/android-arm64/libbloodsr.so
```

Link native code with `-I sdk/c_abi -lbloodsr` (Android: package `libbloodsr.so` in the APK's
`jniLibs/arm64-v8a/` and load it from JNI with `System.loadLibrary("bloodsr")`).

## Typical use

```c
#include "bloodsr.h"

BsrConfig cfg = BSR_CONFIG_INIT;   /* AUTO backend, F16, opaque alpha */
int32_t status = 0;
BsrEngine *engine = bsr_engine_create(&cfg, &status);
BsrModel *model = NULL;
int32_t rc = bsr_model_load_file(engine, "/path/to/model.bsr", &model);

uint32_t out_w = 0, out_h = 0;
rc = bsr_upscale_rgba8(engine, model, rgba, w, h, NULL, 0, &out_w, &out_h);
/* rc == BSR_ERR_OUTPUT_TOO_SMALL; allocate out_w * out_h * 4 bytes */
rc = bsr_upscale_rgba8(engine, model, rgba, w, h, out, out_w * out_h * 4u, &out_w, &out_h);
bsr_destroy(engine);
```

- `bsr_model_info_json()` returns Zone 2 provenance metadata merged with engine/model fields.
  Probe with `out == NULL` to get the byte length (excluding NUL), then pass a buffer of at least
  length + 1 bytes. Buffer must be NUL-terminated for C string use.
- `bsr_upscale_rgba8()` passes RGB through the selected backend (CPU, Vulkan, or AUTO) and
  applies the configured alpha policy (`BSR_ALPHA_OPAQUE` or `BSR_ALPHA_PRESERVE`) afterward.
- `bsr_upscale_rgba8_ex()` adds per-call `tile_size_override`, a lock-free `BsrCancelToken`,
  and a per-call progress callback override without mutating engine defaults. On
  `BSR_ERR_CANCELLED` (`-14`), `rgba_out` is indeterminate, `BSR_PROGRESS_DONE` is not emitted,
  `bsr_last_error()` is `"upscale cancelled"`, and the engine/model remain immediately reusable.
  Tokens cancel safely from any thread (including a progress callback) and `reset` clears them for
  sequential reuse; destroy a token only after no thread is inside an upscale using it.
- A model is owned by its engine and released by `bsr_destroy()`; a model cannot be upscaled
  concurrently (second overlapping call returns `BSR_ERR_BUSY`). Engine lifecycle/load calls
  should be externally serialized.
- API errors are negative `BSR_ERR_*` codes; `bsr_last_error()` returns a thread-local message.

## Smoke test

```bash
cc -std=c11 -O2 -Wall -Wextra -pthread -I sdk/c_abi sdk/c_abi/smoke_test.c \
   -L target -lbloodsr -Wl,-rpath,$PWD/target -o target/test_cabi
target/test_cabi  # or pass any .bsr path to override the synthetic fixture
```
