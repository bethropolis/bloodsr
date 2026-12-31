# `@bloodsr/web`

Tiny browser/WebWorker WebGPU runner for BloodSR `.bsr` v1 super-resolution models. It uses a
pure-Blood WASM core (`bsr_format` + `bsr_plan` + `bsr_cpu`) for validation, planning, the Zone 2
`driver_canary` self-test, and an automatic CPU fallback.

## Usage

```ts
import { Bloodsr } from "@bloodsr/web";

const upscaler = await Bloodsr.create({
  // Optional explicit URLs (e.g. built from Astro's import.meta.env.BASE_URL):
  workerUrl: "/sub/sdk/worker.js",
  wasmUrl: "/sub/sdk/bloodsr_core.wasm",
  modelUrl: "/sub/models/courspan_32ch_4b_2tap_s2.bsr",
});
const info = await upscaler.loadModel(); // uses options.modelUrl
console.log(info.model_name, info.license, info.creator_attribution);

// RGBA8 input; returns RGBA8 with configurable precision / tiling / alpha policy.
const result = await upscaler.upscaleRGBA(rgba, width, height, {
  backend: "auto",          // "auto" | "webgpu" | "cpu"
  precision: "f16",         // "f16" (default) or "f32"
  kernel_pref: "auto",      // "auto" | "o4" | "o4_shared" | "o8" | "winograd"
  tile_size: 256,           // 0 = full frame / planner default
  vram_budget_bytes: 0,     // 0 = unlimited
  alpha_policy: "opaque",   // "opaque" | "preserve"
  progress: (ev) => console.log(ev.stage, ev.done, ev.total),
});
console.log(
  result.resolved,          // e.g. "webgpu · f16" or "cpu-wasm · f32"
  result.canary,            // "pass" | "skip"
  result.fallbacks,         // e.g. ["webgpu · f16 failed: canary mismatch (...)"] 
  result.width, result.height, result.ms,
);
await upscaler.dispose();
```

To read Zone 2 provenance metadata using the same pure-Blood `bsr_plan.get_model_metadata()`
implementation (also exposed as WASM export `bsr_wasm_model_metadata`):

```ts
import { get_model_metadata } from "@bloodsr/web";

const info = await get_model_metadata("/models/courspan_32ch_4b_2tap_s2.bsr", {
  wasmUrl: "/sub/sdk/bloodsr_core.wasm",
});
console.log(info.model_name, info.license, info.creator_attribution, info.source_url);
```

### Lazy loading and cancellation

Nothing is fetched when `Bloodsr.create()` runs: the worker is started and `wasmUrl` /
`modelUrl` are fetched only when `loadModel()` is called. Reusing a loaded model keeps the
worker alive. `cancel()` calls `worker.terminate()` (or disposes the GPU session in
non-worker mode) and rejects pending promises with a `BloodsrCancelledError`; the next
`upscaleRGBA()` lazily re-creates the worker and re-initializes the cached model bytes.

By default the runner starts the module worker (`dist/worker.js`) when `Worker` exists. Pass
`useWorker: false` to run on the calling thread, or provide `workerUrl` / `wasmUrl` / `modelUrl`
when hosting the assets at custom paths. The worker accepts `ImageBitmap`/`OffscreenCanvas`
helpers via `upscaleImageBitmap()`.

## Precision, `driver_canary` and fallback

The `.bsr` v1 format stores Zone 2 `driver_canary` metadata (8x8 RGBA8 input -> 16x16
expected RGBA8 output, SHA-256 and MAE/max-abs LSB tolerances). Every backend candidate is
gated by it before inference:

1. **`webgpu · f16`** (when requested, adapter has `shader-f16`, and not forced f32):
   FP16 weights/activations in storage, FP32 dot-product accumulation.
2. **`webgpu · f32`**: generated FP32 WGSL shader variant. The contiguous `.bsr` v1 sub-slabs are
   used for a fast one-pass widening of `F16_WEIGHTS` only (`F16_WEIGHTS` -> `vec4<f32>`,
   keeping block indices unchanged); `F32_PARAMS` (biases, PReLU slopes, SPAN normalization) are
   uploaded raw to the `consts` buffer and their offsets shifted by `-f16_weights_size`.
3. **`cpu-wasm · f32`**: pure-Blood FP32 reference oracle.

If a WebGPU candidate fails the canary, the next candidate is tried automatically and the
fallback reason is reported in `result.fallbacks`. `result.attempts` lists every candidate
tried, `result.canary` is the outcome on the backend that produced the result, and
`result.resolved` is a UI-ready label such as `webgpu · f16`, `webgpu · f32`, or
`cpu-wasm · f32`. Models without a `driver_canary` object skip the check (`canary: "skip"`).

When `backend: "auto"` (or `"webgpu"`) and no WebGPU adapter is available, the call fails fast
with `No WebGPU adapter — select CPU-WASM manually for slow scalar fallback` instead of
silently running the multi-minute scalar CPU oracle. Pass `backend: "cpu"` explicitly to use the
CPU-WASM fallback. `result.initMs` reports the worker/model/canary initialization time and
`result.ms` reports inference time.

## Browser smoke demo

`sdk/web/demo.html` is a static single-page smoke test for the built bundles:

```bash
# from the repository root
python3 -m http.server 8000
# open http://localhost:8000/sdk/web/demo.html
```

It imports `./dist/index.js` and supports:

- drag-and-drop cover images (WebP/PNG/JPG) or click-to-pick, plus dropping a `.bsr` file to load it;
- model selector for the MIT `courspan_32ch_4b_2tap_s2.bsr` demo model (served from
  `site/public/models/`) and the MIT synthetic fixture (`sdk/c_abi/fixtures/`);
- compute mode toggles: **WebGPU f16** (FP16 storage, FP32 accumulation), **WebGPU f32 fallback**
  (host-widened FP16 weights + FP32 WGSL variant), and **CPU-WASM** (FP32 oracle);
- alpha policy, tile size, Worker on/off toggle, live progress bar, and a draggable side-by-side
  split view of original vs 2× upscaled output;
- Zone 2 provenance metadata readout via exported `get_model_metadata()` and the raw Zone 2 JSON.

The default Worker path uses `dist/worker.js` and `wasm/bloodsr_core.wasm`; WebGPU paths need a
WebGPU-capable browser, while CPU-WASM works without WebGPU (and serves as an automatic fallback
when WebGPU is unavailable or its canary fails). The model is not fetched until you load it or
drop a cover.

## Build and test

```bash
bun install                 # once, for TypeScript declarations
./scripts/build_web.sh      # regenerates shaders_generated.ts, wasm core, JS bundles, sizes
bun run types               # optional: emit dist/*.d.ts
bun run test                # CPU + Web Worker + canary smoke tests (no browser required)
```

`dist/`, `wasm/bloodsr_core.wasm`, and `src/shaders_generated.ts` are generated
build outputs around the source files; CI rebuilds the WASM core from Blood
source before running the headless tests. `BUILD_SIZES.txt` records the last
local build sizes.

Built sizes are recorded in `BUILD_SIZES.txt`. The WASM core has zero imports and exports the
following functions (`blood_alloc`/`blood_free` for host memory):

- `bsr_wasm_abi_version`
- `bsr_wasm_validate`
- `bsr_wasm_model_metadata`
- `bsr_wasm_plan`
- `bsr_wasm_cpu_upscale_rgba8`
