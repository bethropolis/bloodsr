# Integrator Guide

BloodSR ships the inference engine and tooling only — it distributes **no
third-party model weights**. An application chooses its own upstream checkpoint,
converts it locally at build time with the native Blood converter, bundles the
resulting `.bsr` file, and surfaces the provenance stored in Zone 2 at runtime.

The three integration steps are below.

---

## 1. Obtain an upstream checkpoint (on your side)

Download the original checkpoint from its publisher (a `.pth` or `.safetensors`
file). BloodSR does not re-host third-party weights.

Supported inputs for `bsr_convert`:

* `.safetensors` (recommended): `F32`, `F16`, or `BF16` tensors, 64 MiB header cap.
* Modern PyTorch ZIP `.pth` `state_dict` (PyTorch 1.6+): STORE or DEFLATE entries,
  pickle protocol 2–5, strict allow-list of pickle globals (no arbitrary code
  execution).

Accepted network architectures (2× RGB; custom widths/blocks are inferred, no
code changes):

* **Compact** (`SRVGGNetCompact`): `body.0`, `body.2`, ..., `body.{2*nc+2}` conv
  weights plus `body.{odd}.weight` PReLU slopes. `num_feat` is inferred from
  `body.0.weight` output channels (any multiple of 4 for `direct`/`winograd`,
  any multiple of 8 for `o8`), `nc` is inferred from the consecutive even conv
  indices, PReLU slopes may be per-channel (`[num_feat]`) or broadcast (`[1]`),
  and the tail conv must output 12 channels (2×).
* **SPAN** (`conv_1`, `block_1..block_N.{c1_r,c2_r,c3_r}`, optional `conv_cat`,
  `conv_2`, `upsampler.0`): `num_feat` is inferred from `conv_1` output channels,
  `num_blocks` (`N >= 2`) from consecutive `block_1..block_N`, and `conv_cat`
  taps `k = conv_cat.in_channels / num_feat` from `conv_cat.weight` (`k=4`:
  `[conv_1, conv_2(last), block_1, last block c1_r after SiLU]`; `k=3`:
  `[conv_1, conv_2(last), block_1]`; `k=2`: lean `[conv_1, conv_2(last)]`). If
  `conv_cat` is absent, `conv_2` feeds `upsampler.0` directly when it expects
  `num_feat` channels. Every conv block may be either an unfolded `Conv3XC`
  (`sk` + `conv.0/1/2`, or `sk` + `k0/k1/k2` aliases) folded offline in `f64`,
  or an already-folded plain 3×3 `Conv2d` (`weight`/`bias`, with no
  `sk`/`conv.*`/`k*` sub-keys). The final block's `c1_r` output gets SiLU before
  being used as the 4th skip tap, matching standard SPAN.
* Both `.safetensors` and modern PyTorch ZIP `.pth` inputs work for all of the
  above. Scale is fixed at 2× for `.bsr` v1; `o8` on a `num_feat` not divisible
  by 8 is rejected with an explicit error (use `direct` or `winograd` instead).

Unsupported scales or unknown key sets are rejected with a clear error. Legacy
non-ZIP `.pth` and full pickled `nn.Module` objects must be exported as a
`state_dict` / `.safetensors` first. The converter build entry is
`bsr_convert.main.main`; build it with:

```bash
blood build bsr_convert.main.main --release -o target/bsr_convert
install -m 755 target/bsr_convert ~/.local/bin/bsr_convert
```

The examples below use the standalone `bsr_convert` command.

---

## 2. Convert locally with `bsr_convert`

Inspect the checkpoint first (prints tensor names, shapes, dtypes, and the input
SHA-256):

```bash
bsr_convert --inspect path/to/model.safetensors
bsr_convert --inspect path/to/model.pth
```

Convert to `.bsr` v1 with your provenance metadata:

```bash
bsr_convert \
  --input  path/to/model.safetensors \
  --output app/src/main/assets/models/my-model-o8.bsr \
  --mode o8 \
  --model-name "My Model 2x" \
  --license "MIT" \
  --attribution "Creator Name" \
  --model-url "https://example.com/my-model"
```

CLI reference:

```text
bsr_convert --inspect <model.safetensors|model.pth>

bsr_convert --input <model.safetensors|model.pth> --output <out.bsr> \
  --mode <o8|direct|winograd> \
  [--arch <auto|compact|span>] \
  [--model-name <name>] \
  [--license <spdx-or-text>] \
  [--attribution <creator>] \
  [--model-url <url>] \
  [--in-mean <r,g,b>] [--in-scale <f32>] \
  [--out-mean <r,g,b>] [--out-scale <f32>] \
  [--no-canary]

bsr_convert --emit-test-model [<out.bsr>]   # tiny MIT synthetic fixture for smoke tests
```

* `--mode direct` emits O4 packed weights, `--mode o8` emits O8 (fastest default
  on most devices), `--mode winograd` emits Winograd F(2×2,3×3) transformed
  weights.
* The converter always computes the SHA-256 of `--input` and writes both
  `source_sha256` and `source_pth_sha256`, plus
  `converter_version: "blood-bsr-convert-1"`, into Zone 2 JSON.
* By default it bakes a Zone 2 `driver_canary` (deterministic 8×8 RGBA8 input →
  16×16 RGBA8 expected output through `pkg/bsr_cpu`, with SHA-256 and
  tolerances). `--no-canary` omits it.
* Before writing `--output`, the emitted blob is validated with
  `bsr_format.parse_model` (structure, alignment, CRC32C, sub-slab containment,
  op semantics).
* No network access is used or available to the converter (`caps: [.Stdio, .Env, .Fs]`).

For native test fixtures without any external checkpoint:

```bash
bsr_convert --emit-test-model sdk/c_abi/fixtures/bloodsr-synthetic-2x.bsr
```

The MIT `CourSPAN-2x-32ch-4b` model is published at
<https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b>; its `.bsr` artifacts can be
used directly or used as a reference when packaging your own model.

---

## 3. Embed and ship

### 3.1 Android packaging

1. Build the Android ARM64 shared library (16 KiB ELF LOAD/RELRO aligned,
   stripped):

   ```bash
   export ANDROID_NDK_HOME=/path/to/ndk
   blood build bsr_cabi --emit cdylib --target android-arm64 --release \
     -o target/android-arm64/libbloodsr.so
   llvm-strip --strip-all target/android-arm64/libbloodsr.so
   ./scripts/check_seal.sh target/android-arm64/libbloodsr.so
   ```

2. Copy `libbloodsr.so` into `app/src/main/jniLibs/arm64-v8a/`.

3. Package your `.bsr` file either as an asset or as a downloaded file. `.bsr`
   is already compressed/opaque, so if you bundle it in an APK add
   `noCompress += "bsr"` to `androidResources`/`aaptOptions` to avoid double
   compression. Alternatively serve it and load with `bsr_model_load_memory()`.

4. Load and run through the public C ABI (`sdk/c_abi/bloodsr.h`):

   ```c
   #include "bloodsr.h"

   BsrConfig cfg = BSR_CONFIG_INIT;
   cfg.backend = BSR_BACKEND_AUTO;       /* Vulkan f16 -> CPU f32 fallback */
   cfg.alpha_policy = BSR_ALPHA_OPAQUE;  /* or BSR_ALPHA_PRESERVE */
   int32_t status = 0;
   BsrEngine *engine = bsr_engine_create(&cfg, &status);

   BsrModel *model = NULL;
   int32_t rc = bsr_model_load_file(engine, "/path/to/my-model-o8.bsr", &model);
   /* Load runs the Zone 2 driver_canary automatically when present. */

   int32_t need = bsr_model_info_json(model, NULL, 0);
   char *info = malloc((size_t)need + 1);
   bsr_model_info_json(model, info, (size_t)need + 1);
   /* info is JSON containing license, creator_attribution, source_url,
      weight_slab_bytes, ... */

   uint32_t out_w = 0, out_h = 0;
   rc = bsr_upscale_rgba8(engine, model, rgba_in, w, h, NULL, 0, &out_w, &out_h);
   /* allocate out_w * out_h * 4 bytes, then call again with rgba_out/out_cap */

   bsr_destroy(engine);
   ```

### 3.2 Surfacing Zone 2 provenance

`bsr_model_info_json()` exposes the provenance fields read from Zone 2 so a host
application can display them in an About/Model Credits screen:

* `model_name`
* `license`
* `creator_attribution`
* `source_url`
* `source_pth_sha256` / `source_sha256`
* `converter_version`
* `driver_canary` (when baked)
* `scale`, `arch_id`, `num_ops`, `weight_slab_bytes`, `f16_weights_size`,
  `f32_params_size`, `required_features`, `backend`, `precision`,
  `kernel_pref`, `tile_size`, `alpha_policy`, `pipeline_cache_bytes`,
  `retained_blob_bytes`, `extmem_active`

If the upstream license requires attribution (for example CC-BY-4.0 or MIT),
preserve the creator name, license text, and source URL in the `--attribution`,
`--license`, and `--model-url` flags at conversion time; they travel inside the
`.bsr` file and are surfaced verbatim by the C ABI and `@bloodsr/web`.

### 3.3 Runtime notes

* `BSR_BACKEND_AUTO` prefers Vulkan FP16 and automatically falls back to the
  FP32 CPU oracle when Vulkan is unavailable or fails the driver canary.
* `bsr_self_test(engine, model)` can be called explicitly to re-run the Zone 2
  canary; it returns `BSR_OK` or `BSR_ERR_SELF_TEST (-13)`.
* The engine is offline-only: no network capability or symbols are present in
  `libbloodsr.so`.
