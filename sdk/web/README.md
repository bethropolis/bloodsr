# `@bloodsr/web`

Tiny browser/Web Worker 2× RGB super-resolution runtime for `.bsr` v1 models. WebGPU runs WGSL compute shaders with FP16 storage and FP32 accumulation, with an automatic FP32 WebGPU fallback and an explicit CPU-WASM fallback. The pure WASM core handles validation, planning, Zone 2 `driver_canary` checks, and CPU inference — no ONNX or PyTorch runtime.

## Install

```bash
npm install @bloodsr/web
```

## Quick start

```ts
import { Bloodsr, get_model_metadata } from "@bloodsr/web";

const modelUrl = new URL("./models/courspan_32ch_4b_2tap_s2.bsr", import.meta.url).href;

// Read Zone 2 provenance metadata without loading the engine.
const meta = await get_model_metadata(modelUrl);
console.log(meta.model_name, meta.license, meta.creator_attribution, meta.source_url);

const client = await Bloodsr.create({ modelUrl });
const info = await client.loadModel(); // uses options.modelUrl
console.log(info.model_name, info.license);

// RGBA8 input (width * height * 4 bytes) -> RGBA8 2x output.
const rgba = new Uint8Array(width * height * 4); // fill pixels
const result = await client.upscaleRGBA(rgba, width, height, {
  backend: "auto", // "auto" | "webgpu" | "cpu"
  precision: "f16", // "f16" | "f32"
  alpha_policy: "opaque", // "opaque" | "preserve"
  progress: (ev) => console.log(ev.stage, ev.done, ev.total),
});
console.log(result.resolved, result.width, result.height, result.ms);

await client.dispose();
```

## Bundler asset overrides

By default the package resolves its worker and WASM core relative to the installed module:

- `workerUrl`: `new URL("./worker.js", import.meta.url)`
- `wasmUrl`: `new URL("../wasm/bloodsr_core.wasm", import.meta.url)`

If your bundler rewrites asset URLs or you host assets under a custom path/prefix (for example Vite, Astro, or an edge CDN), pass explicit overrides to `Bloodsr.create()` or `get_model_metadata()`:

```ts
const client = await Bloodsr.create({
  workerUrl: new URL("/assets/bloodsr/worker.js", location.origin).href,
  wasmUrl: new URL("/assets/bloodsr/bloodsr_core.wasm", location.origin).href,
  modelUrl: new URL("/models/my-model.bsr", location.origin).href,
});
```

`wasmBytes` is also accepted when you want to ship the WASM core yourself instead of fetching it.

## Backends and fallback

- **WebGPU f16** — FP16 weights/activations with FP32 accumulation when `shader-f16` is available.
- **WebGPU f32** — automatic fallback using a generated FP32 WGSL variant.
- **CPU-WASM f32** — pure WASM reference path; select `backend: "cpu"` explicitly. When `auto` is used without a WebGPU adapter, the call fails fast instead of running the slow scalar fallback.

Every backend candidate is checked against the model's Zone 2 `driver_canary` before inference. Fallback details are returned in `result.fallbacks`, with the chosen path in `result.resolved`.

## Models

The package ships no model weights. Bring any `.bsr` v1 model, or start with the MIT-licensed CourSPAN 2× weights:

- [CourSPAN 2× weights and model card on Hugging Face](https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b)

`@bloodsr/web` reads `model_name`, `license`, `creator_attribution`, and `source_url` from each `.bsr` file's Zone 2 metadata.

## License

MIT
