<div align="center">

<img src="site/public/branding/bloodsr-mark.svg" alt="BloodSR" width="56" height="56" />

# BloodSR

**A tiny, zero-dependency 2× super-resolution engine written in [Blood](https://blood-lang.org).**  
Native Vulkan for Android & desktop · WebGPU + WASM for the browser · C11 ABI · `.bsr` v1/v2 format.

<br />

[![CI](https://img.shields.io/github/actions/workflow/status/bethropolis/bloodsr/ci.yml?branch=main&style=for-the-badge&label=CI&labelColor=131111&color=e03131)](https://github.com/bethropolis/bloodsr/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/bethropolis/bloodsr?style=for-the-badge&label=RELEASE&labelColor=131111&color=991b1b&include_prereleases)](https://github.com/bethropolis/bloodsr/releases)
[![npm @bloodsr/web](https://img.shields.io/npm/v/%40bloodsr%2Fweb?style=for-the-badge&label=%40bloodsr%2Fweb&labelColor=131111&color=e03131&logo=npm&logoColor=f1eded)](https://www.npmjs.com/package/@bloodsr/web)
[![CourSPAN 2x](https://img.shields.io/badge/COURSPAN_2x-275.2_KiB-e03131?style=for-the-badge&logo=huggingface&logoColor=f1eded&labelColor=131111)](https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b)
[![License: MIT](https://img.shields.io/badge/LICENSE-MIT-7f1d1d?style=for-the-badge&labelColor=131111)](LICENSE)

[![Blood](https://img.shields.io/badge/BLOOD-0.0.30-e03131?style=flat-square&labelColor=131111)](https://blood-lang.org)
[![Vulkan](https://img.shields.io/badge/VULKAN-FP16_·_BDA-b91c1c?style=flat-square&logo=vulkan&logoColor=f1eded&labelColor=131111)](#architecture)
[![WebGPU + WASM](https://img.shields.io/badge/WEBGPU-WGSL_+_WASM-991b1b?style=flat-square&logo=webassembly&logoColor=f1eded&labelColor=131111)](#architecture)
[![Zero Runtime](https://img.shields.io/badge/DEPS-ZERO_ONNX_·_ZERO_PYTORCH-7f1d1d?style=flat-square&labelColor=131111)](#benchmarks--sizes)
[![Android .so](https://img.shields.io/badge/ANDROID_.SO-549.8_KiB-2a2525?style=flat-square&labelColor=131111)](#benchmarks--sizes)

[Models](#models) &nbsp;·&nbsp;
[Architecture](#architecture) &nbsp;·&nbsp;
[Usage](#usage) &nbsp;·&nbsp;
[Quickstart](#quickstart) &nbsp;·&nbsp;
[Benchmarks](#benchmarks--sizes) &nbsp;·&nbsp;
[Docs](#documentation)

</div>

---

BloodSR upscales RGB images 2× across anime art, manga, photography, game textures, and UI assets — without linking ONNX Runtime or PyTorch on device. A single pure Blood core powers native Android ARM64 Vulkan, desktop Vulkan, a C11 ABI (`libbloodsr.so`), and a zero-import WebGPU + WebAssembly SDK (`@bloodsr/web`).

## Models

BloodSR ships only its own MIT-licensed demo models — no third-party checkpoints or copyrighted images.

| Model | Purpose | Size | License | Source |
| :--- | :--- | :---: | :---: | :--- |
| **CourSPAN 2× S2** (`32ch × 4b`, 2-tap) | Default web demo model | **275.22 KiB** | MIT | [Bethro/CourSPAN-2x-32ch-4b](https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b) |
| **Synthetic 2× Fixture** (`bloodsr-synthetic-2x.bsr`) | Pipeline smoke test | `35.3 KiB` | MIT | `sdk/c_abi/fixtures/` |

To run your own weights, convert any `.safetensors` or PyTorch ZIP `.pth` checkpoint locally with `bsr_convert`. Each `.bsr` v1/v2 file stores its license, attribution, source URL, and an 8×8→16×16 driver canary self-test in Zone 2 — automatically verified on load and readable via `bsr_model_info_json()` or `get_model_metadata()`. The additive v2 format adds `DWCONV_PARTIAL` and `SIMPLE_GATE` opcodes for newer SPAN/CourSPAN exports while preserving v1 compatibility.

## Architecture

| Layer | Path | What it does |
| :--- | :--- | :--- |
| **Pure Core (`caps: []`)** | `pkg/bsr_format`, `pkg/bsr_plan`, `pkg/bsr_cpu` | Safe `.bsr` v1/v2 parser, CRC32C checks, tile/arena planner, and FP32 CPU reference — shared directly between native and `wasm32`. |
| **Vulkan Backend** | `backends/vulkan`, `shaders/` | Buffer device address (BDA), 64 B push constants, FP16 storage with FP32 accumulation, embedded SPIR-V (`direct`, `o4_shared`, streamed-weight `o8` with a mobile 2×1 fast path, horizontal input reuse, fused Conv1x1 split-concat chain, Winograd F(2×2,3×3), v2 `dwconv_partial`/`simple_gate`), cached dispatch schedule/scratch, persistent `Scratch` slab, exact-range mapped flush, `VkPipelineCache`, and zero-copy host weight import. |
| **Native C ABI** | `sdk/c_abi/`, `pkg/bsr_cabi` | Clean `BsrEngine` / `BsrModel` C11 library (`libbloodsr.so`) with tiled halo execution, automatic Vulkan→CPU fallback if a driver fails the canary, and race-free per-request cancellation (`bsr_cancel_token_*` + `bsr_upscale_rgba8_ex`). |
| **WebGPU + WASM** | `backends/webgpu_wasm`, `sdk/web/` | Zero-import `wasm32` core + 7 native WGSL shaders (`shader-f16` with automatic FP32 fallback), Worker runner, buffer pooling, cancellation, and progress callbacks. |
| **Model Converter** | `app/bsr_convert` | Host-only Blood CLI (`caps: [.Stdio, .Env, .Fs]`) that folds `Conv3XC` blocks in `f64` and packs `.safetensors` / `.pth` into `.bsr` v1/v2 with zero Python dependencies. Stays completely out of device binaries. |
| **CLI & Web Demo** | `app/bloodsr_cli`, `site/` | Benchmark CLI for host/Android plus a lazy-loading Astro demo that lets you drop local `.bsr` files or load CORS URLs in the browser. |

```text
.bsr v1/v2 binary (16 KiB page-aligned)
├── Zone 0 · Control     128 B BsrHeader · Slot / Tensor / OpDesc tables · CRC32C
├── Zone 1 · Weight Slab Contiguous F16_WEIGHTS (256 B aligned) + F32_PARAMS · CRC32C
└── Zone 2 · Provenance  UTF-8 JSON metadata (license, attribution, source_url) + 8×8 driver_canary
```

`tools/bsr_convert/bsr_v1.schema.json` is the single source of truth — `gen_bsr_schema.py` generates the Blood, C, TypeScript, and Python codecs along with the shared round-trip test fixture. The `.bsr` v2 additions are strictly additive: existing v1 blobs, offsets, and `VkSys`/C ABI signatures remain unchanged.

## Usage

**Web SDK (`npm i @bloodsr/web`)**

```ts
import { Bloodsr } from "@bloodsr/web";

const client = await Bloodsr.create();
await client.loadModel(bsrBytes);
const { data, width, height } = await client.upscaleRGBA(rgba, w, h);
```

**Native C ABI (`sdk/c_abi/bloodsr.h` → `libbloodsr.so`)**

```c
BsrConfig cfg = BSR_CONFIG_INIT;
BsrEngine *engine = bsr_engine_create(&cfg, &status);
BsrModel *model = NULL;
bsr_model_load_file(engine, "courspan_32ch_4b_2tap_s2.bsr", &model);
bsr_upscale_rgba8(engine, model, rgba_in, w, h, rgba_out, cap, &out_w, &out_h);
bsr_destroy(engine, model);
```

## Quickstart

Need just the prebuilt Linux x86_64 CLI tools (`bsr_convert` + `bloodsr_cli`)? Grab them from [Releases](https://github.com/bethropolis/bloodsr/releases) or run:

```bash
curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh
```

To build from source, you'll need [Blood 0.0.30](https://blood-lang.org), Bun 1.4+, and a C compiler (`cc`/`gcc`). (`glslc`/`spirv-opt` are only needed if you edit shaders; `ANDROID_NDK_HOME` is only needed for Android builds.)

```bash
# 1. Check the Blood workspace and generated schema bindings
blood check && blood test
./scripts/test_schema.sh

# 2. Build the converter CLI and pack a checkpoint
blood build bsr_convert.main.main --release -o target/bsr_convert
target/bsr_convert --inspect model.safetensors
target/bsr_convert --input model.safetensors --output out.bsr --mode o8 \
  --model-name "MyModel" --attribution "Creator" --license "MIT" \
  --model-url "https://example.com/model"

# 3. Build and smoke-test the C ABI
blood build bsr_cabi --emit cdylib --release -o target/libbloodsr.so
cc -std=c11 -O2 -Wall -Wextra -pthread -I sdk/c_abi sdk/c_abi/smoke_test.c \
   -L target -lbloodsr -Wl,-rpath,$PWD/target -o target/test_cabi
target/test_cabi

# 4. Build and test the WebGPU/WASM SDK
./scripts/build_web.sh
bun sdk/web/test/bsr_format_roundtrip.mjs
bun sdk/web/test/smoke_cpu.mjs
bun sdk/web/test/smoke_worker.mjs
bun sdk/web/test/smoke_canary.mjs

# 5. Build the Astro site
cd site && bun install --frozen-lockfile && bun run build
```

<details>
<summary><strong>Converter flags, installer options &amp; generated assets</strong></summary>

- **Converter modes:** `direct`, `o8` (`num_feat` divisible by 8), `winograd` (`num_feat` divisible by 4). Automatically infers Compact/SPAN `num_feat`, SPAN depth (`N >= 2`), and 0/2/3/4-tap `conv_cat` layouts, folding `Conv3XC` in `f64` (pre-folded 3×3 `Conv2d` weights work too).
- **Optional converter flags:** `--arch <auto|compact|span>`, `--in-mean <r,g,b>`, `--in-scale <f32>`, `--out-mean <r,g,b>`, `--out-scale <f32>`, `--no-canary`.
- **Optional Python parity tools:** `uv pip install -e '.[parity]'` from the repository root.
- **Installer options:** Pass `--version v0.1.1`, `--dir <path>`, `--no-modify-path`, or `--uninstall` via `sh -s -- <flags>`.
- **Generated web files:** `sdk/web/dist/`, `sdk/web/wasm/bloodsr_core.wasm`, `site/public/sdk/`, and `site/dist/` are git-ignored and built from source in CI. Only `courspan_32ch_4b_2tap_s2.bsr` and `bloodsr-synthetic-2x.bsr` are tracked under `site/public/models/`.

</details>

## Benchmarks & Sizes

### Host Vulkan Reference

3-trial median of 10 timed runs after 5 warmups (FP16 storage, FP32
accumulation). The CLI preconverts PPM to RGBA8 once, preallocates the 2×
output, and times `run_engine_rgba8_into` over the cached schedule/scratch;
desktop host reference, not mobile-device numbers.

| Input | Model | Warm Median | Activation Arena | Total VRAM | Phys Buffers |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 225×318 | **CourSPAN S2** *(2-tap)* | **232.86 ms** | 18.32 MB | 18.58 MB | 4 |
| 225×318 | **CourSPAN S1** *(2-tap)* | 246.90 ms | 18.32 MB | 18.58 MB | 4 |
| 225×318 | **4-tap O8** *(synthetic)* | **225.70 ms** | 27.48 MB | 27.75 MB | 6 |
| 225×318 | **v2 synthetic** | 30.04 ms | 9.16 MB | 9.18 MB | 2 |
| 424×600 | **CourSPAN S2** *(2-tap)* | **690.64 ms** | 65.13 MB | 65.39 MB | 4 |
| 424×600 | **CourSPAN S1** *(2-tap)* | 719.14 ms | 65.13 MB | 65.39 MB | 4 |
| 424×600 | **4-tap O8** *(synthetic)* | **695.30 ms** | 97.69 MB | 97.97 MB | 6 |
| 424×600 | **v2 synthetic** | 82.44 ms | 32.56 MB | 32.58 MB | 2 |

Host A/B of the universal desktop O8 kernel: shared weights beat no-shared
direct loads at 424×600 (**735.25 ms** vs 790.29 ms, 1.07× faster), so shared
universal weights stay. On-device A/B kept no-shared streamed weights for the
mobile 2×1 O8 kernel (**1.43×** faster at 225×318, **1.32×** at 424×600) and
shared halo/weights for `DWCONV_PARTIAL` (**1.25×** and **1.27×** faster); full
per-op tables are in
[`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md#5a-physical-android-arm64-device).

### Physical Android ARM64 (2× output)

Final on-device `bloodsr_cli --bench --backend vk --tile 0` (FP16 storage, FP32
accumulation), 3-trial median of 3 timed runs after one warmup, with a 15 s
cooldown before every timed invocation and the lean recovered mobile 2×1 O8
kernel (streamed no-shared weights, 2 live input `vec4`s, no horizontal
reuse/branch duplication). Hardware identifiers are omitted.

| Input | Model | Warm median | Activation arena | Peak RSS |
| :--- | :--- | ---: | ---: | ---: |
| 225×318 | **2-tap S2** | **995.87 ms** | 17.47 MiB | 57,652 KB |
| 225×318 | **4-tap O8** | **1,026.94 ms** | 26.20 MiB | 66,656 KB |
| 225×318 | **v2 synthetic** | **47.59 ms** | 8.73 MiB | 48,224 KB |
| 424×600 | **2-tap S2** | **3,529.81 ms** | 62.11 MiB | 106,616 KB |
| 424×600 | **4-tap O8** | **3,605.52 ms** | 93.16 MiB | 139,520 KB |
| 424×600 | **v2 synthetic** | **160.05 ms** | 31.05 MiB | 75,088 KB |

The 13 `conv3x3` ops are the hotspot (~72 ms/op at 225×318, ~256–258 ms/op at
424×600); fused Conv1x1 is 25.27/88.60 ms for 2-tap and 47.69/168.35 ms for
4-tap, and the pixshuffle tail is 22.24/80.49 ms. The lean O8 recovery was
measured on device against the reuse+branch variant (**1.57×** faster
at 225×318 for 2-tap, **1.56×** for 4-tap); shared O8 weights lost **1.43×**
and shared `DWCONV_PARTIAL` halo won **1.25×** in the earlier same-device A/B.
On-device CLI parity is **≤ 1 LSB** across all three models, with
`driver_canary` passing on Vulkan (`vulkan · f16`), and the Android
`libbloodsr.so` C ABI smoke (including pthread cancellation) passes all models.

### Artifact Footprint

| Artifact | Raw | Gzip / Seal Gate |
| :--- | :---: | :---: |
| `libbloodsr.so` *(Android ARM64 C ABI)* | **549.8 KiB** | `seal pass` (`< 1 MiB`, 16 KiB ELF align) |
| `libbloodsr_run.so` *(Android JNI)* | 383.2 KiB | `seal pass` |
| `bloodsr_cli` *(Android ARM64)* | 466.1 KiB | `seal pass` |
| `bloodsr_cli` *(host release)* | 534.5 KiB | `seal pass` |
| `bloodsr_core.wasm` *(wasm32, 0 imports)* | **164.5 KiB** | **61.3 KiB gzip** |
| `@bloodsr/web` *(index + worker JS)* | 123.0 KiB | 32.7 KiB gzip |

The native runtime stack (`pkg/bsr_vk` + `pkg/bsr_cabi` + `backends/vulkan` +
`app/bloodsr_cli`) is **98.7% pure Blood** (12,535 Blood lines vs 166 C lines);
the pure-Blood Vulkan HAL (`pkg/bsr_vk`) itself is **97.0%** Blood against its
166-line C glue (TLS error sink / progress callout / lock-free cancellation
token / telemetry only).

> **Verification:** CPU vs. Vulkan parity on CourSPAN S1/S2 stays within **≤ 1 LSB** with zero NaNs on host and physical ARM64, and tiled output is **bit-exact (`0 diff px`)** against full-frame on odd dimensions. All C ABI, WebGPU `f16`/`f32`, and CPU-WASM paths pass the Zone 2 canary and `scripts/check_seal.sh`. `bsr_upscale_rgba8_ex` cancellation is verified on host and Android for pre-cancelled tokens, progress-callback cancellation, concurrent pthread cancellation, immediate post-cancel recovery, and per-call options without mutating engine defaults.

## Documentation

- [`docs/BSR_FORMAT_SPEC.md`](docs/BSR_FORMAT_SPEC.md) — Binary `.bsr` v1/v2 layout, tensor swizzles, and Zone 2 canary spec
- [`docs/CONSUMER_INTEGRATION.md`](docs/CONSUMER_INTEGRATION.md) — Checkpoint conversion and native/web embedding guide
- [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) — Full benchmark matrix and verification logs
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Conventional Commits (`git-cliff`) and local test workflow

## License

MIT — BloodSR, the bundled CourSPAN S2 model, and the synthetic fixture are released under the [MIT License](LICENSE).

