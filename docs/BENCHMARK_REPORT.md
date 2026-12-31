# BloodSR Lab — Benchmark & Verification Report

This report summarizes measured correctness, binary size, and host-reference
performance for the BloodSR runtime, C ABI, Web SDK, and the MIT
`CourSPAN-2x-32ch-4b` models. It contains no third-party model weights or
copyrighted input images.

## 1. Scope and environment

- **Engine:** `.bsr` v1 runtime on the pure Blood core, Vulkan compute backend,
  and WebGPU/WASM (`@bloodsr/web`) SDK.
- **Reference models:**
  - `courspan_32ch_4b_2tap_s2.bsr` — MIT, `32ch × 4 blocks`, 2-tap, mode `o8`.
  - `courspan_32ch_4b_2tap_s1.bsr` — MIT, `32ch × 4 blocks`, 2-tap, mode `o8`.
  - `bloodsr-synthetic-2x.bsr` — self-authored MIT synthetic fixture (36,114 B),
    used for headless smoke tests and the schema/runtime contract.
- **Host benchmark:** desktop Linux host Vulkan reference (3-trial median of 10
  timed runs after 5 warmup runs, full-frame inference). These are host
  reference numbers, not phone-GPU claims. Physical Android ARM64 device
  measurements remain pending hardware availability and are intentionally not
  presented as measured phone results.
- **Input for the reference latency table:** 225×298 RGB test image → 450×596
  output, Vulkan FP16 storage with FP32 accumulation.

## 2. `.bsr` v1 model verification

| Model | Size | SHA-256 |
| :--- | ---: | :--- |
| `courspan_32ch_4b_2tap_s2.bsr` | 281,824 B (275.22 KiB) | `68e59c40ef4905725c6d9d19796d62e99fd1be3565e51cffdaf6febc21492748` |
| `courspan_32ch_4b_2tap_s1.bsr` | 281,824 B (275.22 KiB) | `e5904893d0c396b6ab865887fb508a6b7a57d2c98ee106a0c16ea60e307fcad5` |
| `bloodsr-synthetic-2x.bsr` | 36,114 B (35.3 KiB) | `9d647ebdb05763bfa8ed9495bff1f7526829792bbc16e51d4a403de5f9fffd20` |

CourSPAN S1/S2 header and layout checks:

- `version=1`, `arch_id=2` (SPAN), `scale=2`, `flags=9`
  (`IN_NORM | SPAN_REPARAM`), `num_slots=18`, `num_tensors=35`, `num_ops=18`,
  `num_phys_buffers=4`.
- 16 KiB zone alignment: `weight_slab_offset=16384`,
  `metadata_offset=278528`; file end equals
  `metadata_offset + metadata_size` (281,824 B).
- `f16_weights_size=255232`, `f32_params_size=4384`, `weight_slab_size=262144`,
  `recommended_halo_px=18`, `tile_align_px=4`, `required_features=15`.
- Normalization fields (`courspan_32ch_4b_2tap_s2.bsr`):
  `in_mean=(0.4488, 0.4371, 0.4040)`, `in_scale=1.0`,
  `out_mean=(0.4488, 0.4371, 0.4040)`, `out_scale=1.0`, with the tail op
  carrying an auxiliary FP32 tensor for output denormalization.
- Zone 2 metadata includes the MIT license, creator/attribution fields, source
  checkpoint SHA-256, converter version, and an embedded 8×8→16×16
  `driver_canary`.

Parity and validity checks:

- `.bsr` schema parser/verifier, CRC32C, alignment, and bounds checks pass.
- C ABI CPU, Vulkan, and AUTO inference complete with zero NaNs and correct
  `2w × 2h` dimensions; the `driver_canary` self-test passes on every backend.
- CourSPAN S1/S2 CPU-vs-Vulkan on a 225×298 input: max per-channel difference
  **1 LSB**, no NaNs, expected output dimensions.
- The optional Python schema/converter tests and the shared C/TypeScript
  round-trip fixture cover header, slot, tensor, and op encoding.

## 3. Native sizes and seal checks

All native outputs are built in release mode and stripped for Android ARM64;
each passes `scripts/check_seal.sh` with zero forbidden network/ONNX/PyTorch/
shaderc symbols and 16 KiB ELF LOAD/RELRO alignment.

| Artifact | Stripped bytes | Size | Role |
| :--- | ---: | ---: | :--- |
| `libbloodsr.so` | 437,712 | 427.5 KiB | Public C ABI shared library (CPU + Vulkan) |
| `libbloodsr_run.so` | 320,456 | 312.9 KiB | Android JNI/APK harness library |
| `bloodsr_cli` | 395,936 | 386.7 KiB | Standalone host/Android CLI |

All native binaries remain below the aspirational **1 MiB** stripped-size target.

## 4. Web SDK (`@bloodsr/web`) sizes and checks

Built with the Blood WASM core + Bun bundles; the WASM core has **0 imports** and
10 exports. Sizes are also recorded in `sdk/web/BUILD_SIZES.txt`.

| Artifact | Raw bytes | Raw size | gzip -9 |
| :--- | ---: | ---: | ---: |
| `sdk/web/wasm/bloodsr_core.wasm` | 172,777 | 168.7 KiB | 60,697 B (59.3 KiB) |
| `sdk/web/dist/index.js` | 65,106 | 63.6 KiB | 18,309 B (17.9 KiB) |
| `sdk/web/dist/worker.js` | 50,261 | 49.1 KiB | 13,574 B (13.3 KiB) |

Headless tests (Bun, no browser required) pass for:

- `sdk/web/test/bsr_format_roundtrip.mjs` — shared schema round-trip fixture;
- `sdk/web/test/smoke_cpu.mjs` — CPU-WASM fallback and alpha policy;
- `sdk/web/test/smoke_worker.mjs` — module Worker fallback;
- `sdk/web/test/smoke_canary.mjs` — worker + model URL loading and Zone 2
  `driver_canary` execution.

The SDK runs the Zone 2 canary before accepting each backend/precision
candidate (`webgpu · f16 -> webgpu · f32 -> cpu-wasm · f32`) and reports the
resolved backend, precision, attempts, fallbacks, and canary outcome. Tiled
output is bit-exact against full-frame output on odd dimensions. WebGPU
without `shader-f16` uses the generated FP32 WGSL variant that widens only the
`F16_WEIGHTS` sub-slab.

## 5. Host Vulkan reference latency

Measured with `bloodsr_cli --bench --backend vk` (Vulkan FP16 storage, FP32
accumulation), 3-trial median of 10 timed runs after 5 warmup runs, on
225×298 input → 450×596 output:

| Model | Warm median | Activation arena | Total VRAM | Physical buffers | Weight slab |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `courspan_32ch_4b_2tap_s1.bsr` | **224.73 ms** | 17.17 MB | 17.43 MB | 4 | 262,144 B |
| `courspan_32ch_4b_2tap_s2.bsr` | **237.27 ms** | 17.17 MB | 17.43 MB | 4 | 262,144 B |

Both models use 281,824 B (275.22 KiB) `.bsr` files. The numbers describe this
host Vulkan reference run only; Android Adreno/Mali measurements need physical
hardware and should be collected with `scripts/build_android.sh` and
`scripts/adb_bench.sh` before making device-specific performance claims.

## 6. Visual and color behavior

On a 225×298 input upscaled to 450×596, the CourSPAN S1/S2 output stays close
to the input's brightness and pure-white coverage in the reference run, while
the synthetic fixture is only a pipeline smoke test and is not intended as a
quality benchmark. Visual quality should be evaluated by the model publisher
using the MIT CourSPAN model card and representative user-owned inputs.

## 7. Reproducing checks

```bash
# Schema/round-trip tests
./scripts/test_schema.sh

# Blood workspace tests
blood check && blood test

# Host C ABI smoke test (synthetic fixture by default)
blood build bsr_cabi --emit cdylib --release -o target/libbloodsr.so
cc -std=c11 -O2 -Wall -Wextra -I sdk/c_abi sdk/c_abi/smoke_test.c \
   -L target -lbloodsr -Wl,-rpath,$PWD/target -o target/test_cabi
target/test_cabi

# Web SDK build + headless tests
./scripts/build_web.sh
bun sdk/web/test/bsr_format_roundtrip.mjs
bun sdk/web/test/smoke_cpu.mjs
bun sdk/web/test/smoke_worker.mjs
bun sdk/web/test/smoke_canary.mjs

# Astro site build
cd site && bun install --frozen-lockfile && bun run build
```

## 8. Licensing and provenance

BloodSR Lab source is MIT-licensed (see `LICENSE`). The bundled CourSPAN S2
`.bsr` and synthetic fixture are MIT. Model weights are published separately at
<https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b>; no third-party weights or
copyrighted images are distributed by this repository.
