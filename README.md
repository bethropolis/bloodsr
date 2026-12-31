# BloodSR Lab

[![CI](https://github.com/bethropolis/bloodsr/actions/workflows/ci.yml/badge.svg)](https://github.com/bethropolis/bloodsr/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/bethropolis/bloodsr)](https://github.com/bethropolis/bloodsr/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A standalone, zero-runtime 2× RGB super-resolution engine written in **Blood**
(`blood-lang.org`): a native Vulkan compute backend for Android ARM64 and
desktop, a browser WebGPU/WASM SDK (`@bloodsr/web`), a formal C ABI
(`libbloodsr`), and a `.bsr` v1 model format with an offline native converter
(`bsr_convert`). It handles anime art, photography, manga, game textures, and
UI art. No ONNX Runtime or PyTorch is linked into any device runtime.

## Model weights

BloodSR Lab distributes **no third-party model weights**. The repository ships:

- **CourSPAN 2× S2** (`32ch × 4 blocks`, 2-tap): **275.22 KiB** MIT `.bsr` v1
  model for the live web demo. Model card and weights:
  <https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b>
- **Synthetic 2× fixture** (`bloodsr-synthetic-2x.bsr`, 35.3 KiB, MIT): a
  self-authored pipeline smoke-test model, not a trained network.

Bring your own `.pth` or `.safetensors` checkpoint and convert it locally with
the native `bsr_convert` CLI. License, creator attribution, and source URL
travel in `.bsr` Zone 2 metadata and are exposed through `get_model_metadata()`
and `bsr_model_info_json()`. No copyrighted training images or covers are
included.

## Architecture

- **Pure core (`caps: []`):** `pkg/bsr_format` (bounds-hardened `.bsr` v1
  parser, CRC32C, arena/tile planning), `pkg/bsr_cpu` (FP32 reference oracle),
  and `pkg/bsr_plan` (`BloodsrConfig`, backend-neutral `DispatchSchedule`,
  model metadata).
- **Vulkan backend:** `backends/vulkan` executes the planned schedule with
  `VK_KHR_buffer_device_address`, FP16 storage / FP32 accumulation,
  offline-embedded SPIR-V (O4 direct/shared, O8, Winograd F(2×2,3×3)),
  `VkPipelineCache`, `VK_EXT_external_memory_host` zero-copy weight import, and
  tiled halo execution.
- **Native C ABI:** `sdk/c_abi/bloodsr.h` defines opaque `BsrEngine`/`BsrModel`
  handles (`bsr_engine_create`, `bsr_model_load_file`/`_memory`,
  `bsr_model_info_json`, `bsr_self_test`, `bsr_upscale_rgba8`, `bsr_destroy`)
  implemented by `pkg/bsr_cabi` + `pkg/bsr_vk_ffi/csrc/cabi_shim.c`.
- **Schema-as-code `.bsr` v1:** `tools/bsr_convert/bsr_v1.schema.json` is the
  single source of truth; `gen_bsr_schema.py` generates the Python codec,
  `pkg/bsr_format/src/bsr_schema.blood`, `sdk/c_abi/bsr_format.h`,
  `sdk/web/src/bsr_format.ts`, and the shared round-trip fixture. See
  [`docs/BSR_FORMAT_SPEC.md`](docs/BSR_FORMAT_SPEC.md). The format is 16 KiB
  zone-aligned with contiguous F16 weights / F32 params sub-slabs, explicit
  `required_features` and OpDesc convolution fields, and a Zone 2 8×8→16×16
  `driver_canary` self-test (auto-run on load, with Vulkan→CPU fallback).
- **WebGPU/WASM SDK:** a pure Blood core compiled to `wasm32-unknown-unknown`
  (zero imports) with `pkg/bsr_plan` validation/CPU fallback; native WGSL compute
  shaders (`@group(0)` storage bindings, `override` constants, ≤ 6 bindings, no
  BDA) with automatic `shader-f16` FP16 path and one-pass FP32 widening of the
  `F16_WEIGHTS` sub-slab; `@bloodsr/web` module Worker runner with buffer
  pooling, `OffscreenCanvas`/`ImageBitmap`, cancellation, progress events, and
  explicit `wasmUrl`/`workerUrl`/`modelUrl` options.
- **Native model converter (`app/bsr_convert`):** host-only Blood CLI
  (`caps: [.Stdio, .Env, .Fs]`, zero Python/PyTorch/ONNX runtime) that converts
  `.safetensors` and modern PyTorch ZIP `.pth` `state_dict` checkpoints into
  `.bsr` v1. It supports custom Compact/SPAN widths and depths: `num_feat` is
  inferred (multiple of 4 for `direct`/`winograd`, multiple of 8 for `o8`),
  SPAN `num_blocks` (`N >= 2`) and 0/2/3/4-tap `conv_cat` layouts are inferred,
  unfolded `Conv3XC` blocks are folded in `f64`, and plain folded 3×3 `Conv2d`
  weights are accepted directly. It never links into `libbloodsr.so`,
  `bloodsr_cli`, or `bloodsr_core.wasm`.
- **Standalone CLI/JNI harness:** `app/bloodsr_cli` for host/Android upscale,
  verification, and benchmarks.
- **Web demo (`site/`):** an Astro landing page + lazy `@bloodsr/web` inference
  demo that defaults to the MIT CourSPAN S2 `.bsr` (275.22 KiB), offers the
  synthetic fixture as a sanity model, and accepts any local `.bsr` (kept in
  memory) or CORS-enabled `.bsr` URL. It displays each model's Zone 2 license,
  creator attribution, and source URL live.

## Quickstart

Prerequisites: **Blood 0.0.25** (`blood-lang.org`), **Bun 1.4+**, **Python 3.12+**
for optional tooling, and a C compiler (`cc`/`gcc`). `glslc` and `spirv-opt` are
only needed when regenerating embedded shaders; `ANDROID_NDK_HOME` is only
needed for Android builds.

```bash
# Blood workspace + generated schema/round-trip bindings
blood check && blood test
./scripts/test_schema.sh

# Native converter CLI (host-only; .safetensors/.pth -> .bsr v1)
blood build bsr_convert.main.main --release -o target/bsr_convert
target/bsr_convert --inspect model.safetensors
target/bsr_convert --input model.safetensors --output out.bsr --mode o8 \
  --model-name "MyModel" --attribution "Creator" --license "MIT" \
  --model-url "https://example.com/model"

# Native C ABI on host (defaults to the self-authored MIT synthetic fixture)
blood build bsr_cabi --emit cdylib --release -o target/libbloodsr.so
cc -std=c11 -O2 -Wall -Wextra -I sdk/c_abi sdk/c_abi/smoke_test.c \
   -L target -lbloodsr -Wl,-rpath,$PWD/target -o target/test_cabi
target/test_cabi

# Web SDK: regenerates shaders_generated.ts, WASM core, JS bundles, sizes
./scripts/build_web.sh
bun sdk/web/test/bsr_format_roundtrip.mjs
bun sdk/web/test/smoke_cpu.mjs
bun sdk/web/test/smoke_worker.mjs
bun sdk/web/test/smoke_canary.mjs

# Astro site (prebuild runs scripts/sync_site_assets.sh)
cd site && bun install --frozen-lockfile && bun run build
```

### Generated vs tracked web assets

- `sdk/web/dist/`, `sdk/web/wasm/bloodsr_core.wasm`, `site/public/sdk/`, and
  `site/dist/` are **generated and git-ignored**. CI builds the WASM core from
  source with the official Blood release, so no WASM binary is committed.
- `site/public/models/courspan_32ch_4b_2tap_s2.bsr` and
  `site/public/models/bloodsr-synthetic-2x.bsr` are the only tracked demo models.
  `scripts/sync_site_assets.sh` preserves them, mirrors generated SDK assets
  into `site/public/sdk/`, and removes any other `.bsr` from `site/public/models/`.

## Model format and conversion

Supported modes: `direct`, `o8`, `winograd`. Optional flags: `--arch <auto|compact|span>`,
`--in-mean <r,g,b>`, `--in-scale <f32>`, `--out-mean <r,g,b>`, `--out-scale <f32>`,
`--no-canary`. Scale is fixed at 2× for `.bsr` v1; `o8` requires `num_feat`
divisible by 8. The converter build entry is `bsr_convert.main.main`.

The Python tools in `tools/bsr_convert/` remain available as optional parity
tooling (`uv pip install '.[parity]'`). The native Blood converter is the primary
path and produces `.bsr` files with an embedded Zone 2 canary.

See [`docs/BSR_FORMAT_SPEC.md`](docs/BSR_FORMAT_SPEC.md) for the binary layout
and [`docs/CONSUMER_INTEGRATION.md`](docs/CONSUMER_INTEGRATION.md) for the
end-to-end converter and embedding guide.

## Verification highlights

- **Parity:** C ABI CPU/Vulkan/AUTO paths and WebGPU f16/f32/CPU-WASM paths
  pass the Zone 2 `driver_canary`; tiled output is bit-exact against full-frame
  on odd dimensions. CourSPAN S1/S2 CPU-vs-Vulkan diff is **1 LSB max**, zero
  NaNs.
- **Native sizes (stripped, < 1 MiB gate):** Android ARM64 `libbloodsr.so`
  437,712 B (427.5 KiB), `libbloodsr_run.so` 320,456 B (312.9 KiB), `bloodsr_cli`
  395,936 B (386.7 KiB); all pass `scripts/check_seal.sh` with zero forbidden
  symbols and 16 KiB ELF LOAD/RELRO alignment.
- **Web SDK sizes:** see `sdk/web/BUILD_SIZES.txt`; the WASM core has zero
  imports. `@bloodsr/web` runs headless smoke tests for CPU-WASM, Worker, and
  canary paths.
- **CourSPAN host Vulkan (desktop reference, 225×298 → 450×596, 3-trial median
  of 10 runs after 5 warmups):** S1 **224.73 ms**, S2 **237.27 ms**; each uses
  **17.17 MB** activation arena, **17.43 MB** total VRAM, **4** physical
  activation buffers, and a 262,144 B weight slab. Benchmarks are host reference
  numbers, not phone-GPU claims.
- **Docs:** [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) for the
  full measurement matrix and verification notes.

## License

MIT — see [`LICENSE`](LICENSE). Model weights are distributed separately under
their own declared license in Zone 2 metadata; the bundled CourSPAN S2 and
synthetic fixture are MIT.
