<div align="center">

<img src="site/public/branding/bloodsr-mark.svg" alt="BloodSR" width="56" height="56" />

# BloodSR

**Tiny, zero-dependency 2× RGB super-resolution engine written in [Blood](https://blood-lang.org).**  
Native Vulkan compute for Android ARM64 & desktop · WebGPU + WASM for the browser · Formal C ABI · `.bsr` v1 format.

<br />

[![CI](https://img.shields.io/github/actions/workflow/status/bethropolis/bloodsr/ci.yml?branch=main&style=for-the-badge&label=CI&labelColor=131111&color=e03131)](https://github.com/bethropolis/bloodsr/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/bethropolis/bloodsr?style=for-the-badge&label=RELEASE&labelColor=131111&color=991b1b&include_prereleases)](https://github.com/bethropolis/bloodsr/releases)
[![npm @bloodsr/web](https://img.shields.io/npm/v/%40bloodsr%2Fweb?style=for-the-badge&label=%40bloodsr%2Fweb&labelColor=131111&color=e03131&logo=npm&logoColor=f1eded)](https://www.npmjs.com/package/@bloodsr/web)
[![CourSPAN 2x](https://img.shields.io/badge/COURSPAN_2x-275.2_KiB-e03131?style=for-the-badge&logo=huggingface&logoColor=f1eded&labelColor=131111)](https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b)
[![License: MIT](https://img.shields.io/badge/LICENSE-MIT-7f1d1d?style=for-the-badge&labelColor=131111)](LICENSE)

[![Blood](https://img.shields.io/badge/BLOOD-0.0.25-e03131?style=flat-square&labelColor=131111)](https://blood-lang.org)
[![Vulkan](https://img.shields.io/badge/VULKAN-FP16_·_BDA-b91c1c?style=flat-square&logo=vulkan&logoColor=f1eded&labelColor=131111)](#architecture)
[![WebGPU + WASM](https://img.shields.io/badge/WEBGPU-WGSL_+_WASM-991b1b?style=flat-square&logo=webassembly&logoColor=f1eded&labelColor=131111)](#architecture)
[![Zero Runtime](https://img.shields.io/badge/DEPS-ZERO_ONNX_·_ZERO_PYTORCH-7f1d1d?style=flat-square&labelColor=131111)](#benchmarks--sizes)
[![Android .so](https://img.shields.io/badge/ANDROID_.SO-427.5_KiB-2a2525?style=flat-square&labelColor=131111)](#benchmarks--sizes)

[Models](#model-weights) &nbsp;·&nbsp;
[Architecture](#architecture) &nbsp;·&nbsp;
[Embed](#embed) &nbsp;·&nbsp;
[Install CLI](#install-cli) &nbsp;·&nbsp;
[Quickstart](#quickstart) &nbsp;·&nbsp;
[Benchmarks](#benchmarks--sizes) &nbsp;·&nbsp;
[Docs](#documentation)

</div>

---

BloodSR runs 2× RGB super-resolution for anime art, manga, photography, game textures, and UI assets with **no ONNX Runtime or PyTorch linked on device**. One pure Blood core drives Android ARM64 Vulkan, desktop Vulkan, a C11 ABI (`libbloodsr.so`), and a zero-import WebAssembly + WebGPU SDK (`@bloodsr/web`).

## Model Weights

BloodSR distributes **no third-party model weights** and **no copyrighted training images**.

| Model | Role | Size | License | Source |
| :--- | :--- | :---: | :---: | :--- |
| **CourSPAN 2× S2** (`32ch × 4b`, 2-tap) | Default web demo model | **275.22 KiB** | MIT | [Bethro/CourSPAN-2x-32ch-4b](https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b) |
| **Synthetic 2× Fixture** (`bloodsr-synthetic-2x.bsr`) | Pipeline smoke test (not trained) | `35.3 KiB` | MIT | Bundled in `sdk/c_abi/fixtures/` |

Convert your own `.safetensors` or PyTorch ZIP `.pth` checkpoints locally with the native `bsr_convert` CLI. Each `.bsr` v1 file carries its own Zone 2 `license`, `creator_attribution`, `source_url`, and an 8×8→16×16 `driver_canary` self-test (auto-run on load, exposed via `bsr_model_info_json()` and `get_model_metadata()`).

## Architecture

| Layer | Path | Summary |
| :--- | :--- | :--- |
| **Pure Core (`caps: []`)** | `pkg/bsr_format`, `pkg/bsr_plan`, `pkg/bsr_cpu` | Bounds-hardened `.bsr` v1 parser, CRC32C, alias-colored arena & tile planner, and FP32 reference oracle — shared verbatim across native and `wasm32`. |
| **Vulkan Backend** | `backends/vulkan`, `shaders/` | `VK_KHR_buffer_device_address`, 64 B push constants, FP16 storage / FP32 accumulation, embedded SPIR-V (`direct`, `o4_shared`, `o8`, Winograd F(2×2,3×3)), `VkPipelineCache`, and `VK_EXT_external_memory_host`. |
| **Native C ABI** | `sdk/c_abi/`, `pkg/bsr_cabi` | Opaque `BsrEngine` / `BsrModel` C11 interface (`libbloodsr.so`) with automatic Vulkan→CPU canary fallback and tiled halo execution. |
| **WebGPU + WASM SDK** | `backends/webgpu_wasm`, `sdk/web/` | Zero-import `wasm32` core + 5 native WGSL shaders (`shader-f16` with automatic one-pass f32 fallback), Worker runner, buffer pooling, cancellation, and progress callbacks. |
| **Native Converter** | `app/bsr_convert` | Host-only Blood CLI (`caps: [.Stdio, .Env, .Fs]`) converting `.safetensors` & `.pth` → `.bsr` v1 with `f64` `Conv3XC` folding and zero Python/PyTorch runtime. Never linked into device binaries. |
| **CLI & Web Demo** | `app/bloodsr_cli`, `site/` | Standalone host/Android benchmark CLI and lazy-loading Astro web demo supporting local `.bsr` drop and CORS URLs. |

```text
.bsr v1 binary (16 KiB page-aligned)
├── Zone 0 · Control     128 B BsrHeader · Slot / Tensor / OpDesc tables · CRC32C
├── Zone 1 · Weight Slab Contiguous F16_WEIGHTS (256 B aligned) + F32_PARAMS · CRC32C
└── Zone 2 · Provenance  UTF-8 JSON metadata (license, attribution, source_url) + 8×8 driver_canary
```

Schema-as-code lives in `tools/bsr_convert/bsr_v1.schema.json`; `gen_bsr_schema.py` generates the Blood, C, TypeScript, and Python codecs plus the shared round-trip fixture.

## Embed

**Native C ABI (`sdk/c_abi/bloodsr.h` → `libbloodsr.so`)**

```c
BsrConfig cfg = BSR_CONFIG_INIT;
BsrEngine *engine = bsr_engine_create(&cfg, &status);
BsrModel *model = NULL;
bsr_model_load_file(engine, "courspan_32ch_4b_2tap_s2.bsr", &model);
bsr_upscale_rgba8(engine, model, rgba_in, w, h, rgba_out, cap, &out_w, &out_h);
bsr_destroy(engine, model);
```

**Web SDK (`@bloodsr/web`)**

```ts
import { Bloodsr } from "@bloodsr/web";

const client = await Bloodsr.create();
await client.loadModel(bsrBytes);
const { data, width, height } = await client.upscaleRGBA(rgba, w, h);
```

## Install CLI

```bash
curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh
```

Installs the latest prebuilt Linux x86_64 `bsr_convert` and `bloodsr_cli` binaries into `~/.local/bin`, verifies `SHA256SUMS.txt`, and adds the install directory to your shell `PATH` when needed.

```text
$ curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh

      ▲      BloodSR  CLI INSTALLER
     ╱ ╲     Blood · Vulkan · WebGPU · Zero ONNX
    ▕▪ ▫▏    Native 2× RGB Super-Resolution & .bsr v1
     ╲_╱     https://github.com/bethropolis/bloodsr

  ──────────────────────────────────────────────────────
  ▸ Detected platform linux-x86_64
  ✓ Resolved release v0.1.0 (bloodsr-cli-v0.1.0-linux-x86_64.tar.gz)
  ▸ Downloading bloodsr-cli-v0.1.0-linux-x86_64.tar.gz
  ✓ Verified SHA-256 4f9c2a7d8e1b3c56…
  ✓ Installed bsr_convert, bloodsr_cli → ~/.local/bin
  ──────────────────────────────────────────────────────
  READY     BloodSR v0.1.0
  Binaries  bsr_convert, bloodsr_cli
  Location  ~/.local/bin
  SHA-256   4f9c2a7d8e1b3c56…
```

<details>
<summary><strong>Installer flags, environment variables &amp; uninstall</strong></summary>

```text
Usage:
  curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh
  curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh -s -- [OPTIONS]

Options:
  -v, --version <tag>   Install a specific release (e.g. v0.1.0, default: latest)
  -d, --dir <path>      Install binaries into <path> (default: ~/.local/bin)
  --no-modify-path      Do not edit shell profile files to add install dir to PATH
  --no-verify           Skip SHA256SUMS.txt checksum verification
  --uninstall           Remove installed BloodSR CLI binaries from install dir
  -q, --quiet           Minimal output (errors only)
  -h, --help            Show this help message

Environment:
  BLOODSR_VERSION         Pin a specific release tag (default: latest)
  BLOODSR_INSTALL_DIR     Target bin directory (default: $XDG_BIN_HOME or ~/.local/bin)
  BLOODSR_REPO            GitHub repo slug (default: bethropolis/bloodsr)
  BLOODSR_NO_MODIFY_PATH  Set to 1 to skip shell profile PATH updates
  BLOODSR_GITHUB_TOKEN    Optional GitHub token for API rate limits or private repos
  NO_COLOR                Disable ANSI colors
```

Pin a release or install into a custom directory:

```bash
curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh -s -- --version v0.1.0 --dir "$HOME/.local/bin"
```

Uninstall:

```bash
curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh -s -- --uninstall
```

</details>

## Quickstart

**Prerequisites:** [Blood 0.0.25](https://blood-lang.org), Bun 1.4+, a C compiler (`cc`/`gcc`), and optionally Python 3.12+ for parity tools. (`glslc`/`spirv-opt` are only needed to recompile SPIR-V; `ANDROID_NDK_HOME` is only needed for Android builds.)

```bash
# 1. Verify Blood workspace & generated schema bindings
blood check && blood test
./scripts/test_schema.sh

# 2. Build the native converter CLI & convert a checkpoint
blood build bsr_convert.main.main --release -o target/bsr_convert
target/bsr_convert --inspect model.safetensors
target/bsr_convert --input model.safetensors --output out.bsr --mode o8 \
  --model-name "MyModel" --attribution "Creator" --license "MIT" \
  --model-url "https://example.com/model"

# 3. Build & smoke-test the native C ABI (runs against the MIT synthetic fixture)
blood build bsr_cabi --emit cdylib --release -o target/libbloodsr.so
cc -std=c11 -O2 -Wall -Wextra -I sdk/c_abi sdk/c_abi/smoke_test.c \
   -L target -lbloodsr -Wl,-rpath,$PWD/target -o target/test_cabi
target/test_cabi

# 4. Build & test the WebGPU/WASM SDK
./scripts/build_web.sh
bun sdk/web/test/bsr_format_roundtrip.mjs
bun sdk/web/test/smoke_cpu.mjs
bun sdk/web/test/smoke_worker.mjs
bun sdk/web/test/smoke_canary.mjs

# 5. Build the Astro landing page & live demo
cd site && bun install --frozen-lockfile && bun run build
```

<details>
<summary><strong>Converter modes, flags & generated web assets</strong></summary>

- **Supported modes:** `direct`, `o8` (`num_feat` divisible by 8), `winograd` (`num_feat` divisible by 4).
- **Architecture inference:** Infers Compact/SPAN `num_feat`, SPAN `num_blocks` (`N >= 2`), and 0/2/3/4-tap `conv_cat` layouts automatically. Folds `Conv3XC` in `f64` and also accepts pre-folded 3×3 `Conv2d` weights.
- **Optional flags:** `--arch <auto|compact|span>`, `--in-mean <r,g,b>`, `--in-scale <f32>`, `--out-mean <r,g,b>`, `--out-scale <f32>`, `--no-canary`.
- **Optional Python parity tooling:** `uv pip install '.[parity]'` in `tools/bsr_convert/`.
- **Generated vs. tracked assets:** `sdk/web/dist/`, `sdk/web/wasm/bloodsr_core.wasm`, `site/public/sdk/`, and `site/dist/` are git-ignored and built from source in CI. Only `courspan_32ch_4b_2tap_s2.bsr` and `bloodsr-synthetic-2x.bsr` are tracked in `site/public/models/` (synced via `scripts/sync_site_assets.sh`).

</details>

## Benchmarks & Sizes

### CourSPAN 2× — Host Vulkan Reference (`225×298 → 450×596`)

3-trial median of 10 timed runs after 5 warmups (FP16 storage, FP32 accumulation; desktop host reference, not phone-GPU claims).

| Model | `.bsr` Size | Warm Median | Weight Slab | Activation Arena | Total VRAM | Phys Buffers |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CourSPAN S2** *(sharp, recommended)* | **275.22 KiB** | **237.27 ms** | 256.0 KiB | 17.17 MB | 17.43 MB | 4 |
| **CourSPAN S1** *(clean PSNR)* | **275.22 KiB** | **224.73 ms** | 256.0 KiB | 17.17 MB | 17.43 MB | 4 |

### Artifact Footprint

| Artifact | Raw | Gzip / Seal Gate |
| :--- | :---: | :---: |
| `libbloodsr.so` *(Android ARM64 C ABI)* | **427.5 KiB** | `seal pass` (`< 1 MiB`, 16 KiB ELF align) |
| `libbloodsr_run.so` *(Android JNI)* | 312.9 KiB | `seal pass` |
| `bloodsr_cli` *(Android ARM64)* | 386.7 KiB | `seal pass` |
| `bloodsr_core.wasm` *(wasm32, 0 imports)* | **168.7 KiB** | **59.3 KiB gzip** |
| `@bloodsr/web` *(index + worker JS)* | 112.7 KiB | 31.1 KiB gzip (`90.4 KiB` total SDK) |

> **Verification:** CPU vs. Vulkan parity on CourSPAN S1/S2 is **≤ 1 LSB max, 0 NaNs**. Tiled vs. full-frame output is **bit-exact (`0 diff px`)** on odd dimensions. All C ABI, WebGPU `f16`/`f32`, and CPU-WASM paths pass the embedded Zone 2 `driver_canary` and `scripts/check_seal.sh`.

## Documentation

- [`docs/BSR_FORMAT_SPEC.md`](docs/BSR_FORMAT_SPEC.md) — Binary `.bsr` v1 layout, tensor swizzles, and Zone 2 canary spec
- [`docs/CONSUMER_INTEGRATION.md`](docs/CONSUMER_INTEGRATION.md) — End-to-end checkpoint conversion and native/web embedding guide
- [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) — Full benchmark matrix and verification logs
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Conventional Commits (`git-cliff`) and local verification workflow

## License

Released under the [MIT License](LICENSE). Model weights carry their own declared license in Zone 2 metadata; the bundled CourSPAN S2 model and synthetic fixture are MIT.

