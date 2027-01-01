# BloodSR Lab — Benchmark & Verification Report

This report summarizes measured correctness, binary size, and host-reference
performance for the BloodSR runtime, C ABI, Web SDK, and the MIT
`CourSPAN-2x-32ch-4b` models. It contains no third-party model weights or
copyrighted input images.

## 1. Scope and environment

- **Engine:** `.bsr` v1/v2 runtime on the pure Blood core, Vulkan compute backend,
  and WebGPU/WASM (`@bloodsr/web`) SDK.
- **Reference models:**
  - `courspan_32ch_4b_2tap_s2.bsr` — MIT, `32ch × 4 blocks`, 2-tap, mode `o8`.
  - `courspan_32ch_4b_2tap_s1.bsr` — MIT, `32ch × 4 blocks`, 2-tap, mode `o8`.
  - `courspan_v2_32ch_4b_4tap_o8.bsr` — synthetic MIT 32-channel × 4-block ×
    4-tap pre-folded plain-3×3 SPAN fixture (`num_feat=32`, `gain=4`,
    `fp16_act_clamp=24.0`), 298,248 B (291.3 KiB), 20 ops, 36 tensors,
    6 physical buffers. Native `app/bsr_convert` and the optional Python tooling
    both ingest the `.safetensors` source directly without ONNX/PyTorch.
  - `bsr_v2_synthetic.bsr` — self-authored MIT v2 fixture (36,024 B), exercising
    `OP_DWCONV_PARTIAL` (k=7, active 16 / total 32, clamp 24.0) and
    `OP_SIMPLE_GATE` (32→16) with a 5-op graph reducing to 2 physical buffers.
  - `bloodsr-synthetic-2x.bsr` — self-authored MIT synthetic fixture (36,114 B),
    used for headless smoke tests and the schema/runtime contract.
- **Host benchmark:** desktop Linux host Vulkan reference (3-trial median of 10
  timed runs after 5 warmup runs, full-frame inference, Vulkan FP16 storage
  with FP32 accumulation). The CLI preconverts the P6 RGB input to RGBA8 once
  and preallocates the 2× output buffer, then times
  `run_engine_rgba8_into` with a cached dispatch schedule, arena, and scratch
  vectors; a warmed-path allocation regression test lives in
  `app/bloodsr_cli/src/bloodsr_cli_tests.blood`. Per-op timestamps are captured
  on a separate profiling frame after the timed runs. These are host reference
  numbers, not phone-GPU claims. Physical Android ARM64 device (Mali-G52 MC2
  GPU) measurements, including the real-silicon shared-memory A/B pass and
  final post-winner timings, are reported in §5a.
- **Inputs for the host reference tables:** 225×318 → 450×636 and 424×600 →
  848×1200 RGB images.

## 2. `.bsr` v1 model verification

| Model | Size | SHA-256 |
| :--- | ---: | :--- |
| `courspan_32ch_4b_2tap_s2.bsr` | 281,824 B (275.22 KiB) | `68e59c40ef4905725c6d9d19796d62e99fd1be3565e51cffdaf6febc21492748` |
| `courspan_32ch_4b_2tap_s1.bsr` | 281,824 B (275.22 KiB) | `e5904893d0c396b6ab865887fb508a6b7a57d2c98ee106a0c16ea60e307fcad5` |
| `bloodsr-synthetic-2x.bsr` | 36,114 B (35.3 KiB) | `9d647ebdb05763bfa8ed9495bff1f7526829792bbc16e51d4a403de5f9fffd20` |
| `courspan_v2_32ch_4b_4tap_o8.bsr` (synthetic) | 298,248 B (291.3 KiB) | `fec94ced7656b69931c984a12e599fa961e1ad64554de6fd58188c1ff0c81b45` |
| `bsr_v2_synthetic.bsr` (v2 fixture) | 36,024 B (35.2 KiB) | `aa51aa2a8e41ea54f8441912ae9a2e3e563d64ba1684fcb3979367a31eea9844` |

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
- 4-tap and synthetic v2 parity matrix (16×16 input, `scripts/test_parity.sh` +
  `sdk/web/test/v2_parity.mjs`, headless Dawn WebGPU):

| Model | Backend | Canary | vs CPU max LSB | vs CPU max normalized abs |
| :--- | :--- | :--- | ---: | ---: |
| `bsr_v2_synthetic.bsr` | native CPU | pass | 0 (exact) | 0 |
| | Vulkan f16 | pass | 1 | 0.0039 |
| | WebGPU f16 | pass | 1 | 0.0039 |
| | WebGPU f32 | pass | 0 | 0 |
| `courspan_v2_32ch_4b_4tap_o8.bsr` | native CPU | pass | 0 (exact) | 0 |
| | Vulkan f16 | pass | 1 | 0.0039 |
| | WebGPU f16 | pass | 1 | 0.0039 |
| | WebGPU f32 | pass | 0 | 0 |

  FP16 *storage* simulation in the Python reference (`f16_storage=True`) vs the
  FP32 reference stays below `2e-3` max absolute activation difference
  (measured 1.14e-3 on the v2 fixture pre-quantization), satisfying the v2
  FP16 parity threshold; native/WASM CPU outputs match byte-for-byte.
- Header v1/v2 compatibility: the shared v1 round-trip fixture remains 36,022 B
  and unchanged; v2 opcodes in a v1 header and malformed active/total/kernel
  splits are rejected by both Python and Blood parsers.
- The optional Python schema/converter tests and the shared C/TypeScript
  round-trip fixture cover header, slot, tensor, and op encoding.

## 3. Native sizes and seal checks

All native outputs are built in release mode and stripped for Android ARM64;
each passes `scripts/check_seal.sh` with zero forbidden network/ONNX/PyTorch/
shaderc symbols and 16 KiB ELF LOAD/RELRO alignment.

| Artifact | Stripped bytes | Size | Role |
| :--- | ---: | ---: | :--- |
| `libbloodsr.so` (Android ARM64) | 563,024 | 549.8 KiB | Public C ABI shared library (CPU + Vulkan, v2 ops + fused Conv1x1 + cached schedule + cancellation) |
| `libbloodsr_run.so` (Android ARM64) | 392,376 | 383.2 KiB | Android JNI/APK harness library |
| `bloodsr_cli` (Android ARM64) | 477,304 | 466.1 KiB | Standalone Android CLI (includes 13 embedded SPIR-V shaders) |
| `bloodsr_cli` (host release) | 547,312 | 534.5 KiB | Host CLI / benchmark harness |
| `libbloodsr.so` (host release) | 641,288 | 626.3 KiB | Host C ABI shared library |
| `bsr_convert` (host release) | 657,880 | 642.5 KiB | Host-only `.safetensors`/`.pth` → `.bsr` converter CLI |

Embedded Vulkan SPIR-V totals **113,296 B** across 13 shaders (universal O8
33,252 B, Mali O8 lean no-shared 11,616 B, Conv1x1 7,008 B, fused Conv1x1 chain
8,828 B, tail 9,264 B, v2 `dwconv_partial` 6,180 B, `simple_gate` 1,792 B).
All native binaries remain below the aspirational **1 MiB** stripped-size
target, and `scripts/check_seal.sh` passes for every Linux and Android artifact
above.

## 4. Web SDK (`@bloodsr/web`) sizes and checks

Built with the Blood WASM core + Bun bundles; the WASM core has **0 imports** and
10 exports. Sizes are also recorded in `sdk/web/BUILD_SIZES.txt`.

| Artifact | Raw bytes | Raw size | gzip -9 |
| :--- | ---: | ---: | ---: |
| `sdk/web/wasm/bloodsr_core.wasm` | 168,432 | 164.5 KiB | 62,778 B (61.3 KiB) |
| `sdk/web/dist/index.js` | 70,595 | 68.9 KiB | 19,154 B (18.7 KiB) |
| `sdk/web/dist/worker.js` | 55,376 | 54.1 KiB | 14,300 B (14.0 KiB) |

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

Measured with `bloodsr_cli --backend vk --bench --tile 0 --runs 10 --warmup 5`
(Vulkan FP16 storage, FP32 accumulation, full-frame inference) on the host
Intel HD Graphics 520 Vulkan reference. 3-trial median of 10 timed runs after 5
warmups; the CLI preconverts the PPM input to RGBA8 once, preallocates the 2×
output, and times `run_engine_rgba8_into` over the cached schedule/scratch:

| Input | Model | Warm median | Activation arena | Total VRAM | Physical buffers |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 225×318 | `courspan_32ch_4b_2tap_s1` | 246.90 ms | 18.32 MB (18,317,312 B) | 18.58 MB (18,579,456 B) | 4 |
| 225×318 | `courspan_32ch_4b_2tap_s2` | **232.86 ms** | 18.32 MB (18,317,312 B) | 18.58 MB (18,579,456 B) | 4 |
| 225×318 | 4-tap `courspan_v2_32ch_4b_4tap_o8` | **225.70 ms** | 27.48 MB (27,475,968 B) | 27.75 MB (27,754,496 B) | 6 |
| 225×318 | `bsr_v2_synthetic` (v2) | **30.04 ms** | 9.16 MB (9,158,656 B) | 9.18 MB (9,175,040 B) | 2 |
| 424×600 | `courspan_32ch_4b_2tap_s1` | 719.14 ms | 65.13 MB (65,126,400 B) | 65.39 MB (65,388,544 B) | 4 |
| 424×600 | `courspan_32ch_4b_2tap_s2` | **690.64 ms** | 65.13 MB (65,126,400 B) | 65.39 MB (65,388,544 B) | 4 |
| 424×600 | 4-tap `courspan_v2_32ch_4b_4tap_o8` | **695.30 ms** | 97.69 MB (97,689,600 B) | 97.97 MB (97,968,128 B) | 6 |
| 424×600 | `bsr_v2_synthetic` (v2) | **82.44 ms** | 32.56 MB (32,563,200 B) | 32.58 MB (32,579,584 B) | 2 |

The 4-tap model adds two extra concat `Conv1x1` taps (20 ops vs 18) and the v2
synthetic fixture's 2 physical buffers confirm liveness aliasing across
`DWCONV_PARTIAL`/`SIMPLE_GATE`. The fused Conv1x1 chain lowers the four concat
`Conv1x1` dispatches in the 4-tap graph to one op15 dispatch (its follower ops
16–18 report 0 ns in per-op profiles).

### Host Intel supporting A/B

The desktop universal O8 kernel (`shaders/02_conv3x3_o8.comp`) shared-weight
staging vs no-shared direct loads was checked on the host Intel HD Graphics
520 at 424×600 with the 4-tap model (3-trial × 10-run protocol, 20-op graph):

| 4-tap O8, 424×600 | Shared weights (kept) | No-shared direct | Result |
| :--- | ---: | ---: | :--- |
| Warm median | **735.25 ms** | 790.29 ms | shared **1.07× faster** |
| Per-op median, ops 2–14 (`conv3x3`) | **44.84 ms** | 50.35 ms | shared faster |
| op15 fused Conv1x1 chain | 67.25 ms | 76.49 ms | noise reference |
| op19 pixshuffle tail | 56.04 ms | 53.45 ms | unaffected |

Shared universal O8 weights stay; the ~630→690 ms host movement is not
explained by shared weight staging (both variants were slower in this fresh
host session, and shared still won). The host Intel v2 `DWCONV_PARTIAL` A/B
(3-trial × 10-run at 225×318/424×600) also favored shared halo/weights
(29.45 vs 37.46 ms at 225×318, 80.18 vs 97.15 ms at 424×600). The real Mali
A/B in §5a selects the no-shared variant only for the ARM Mali 2×1 kernel and
confirms shared staging for v2 DW.

Earlier extended host matrix (previous revision before fused Conv1x1/scratch
caching; retained for tiled VRAM comparisons at 800×1130, `--extmem`):

| Profile | Model | Warm median | Activation arena | Total VRAM | Physical buffers |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 424×600, tile 0 | `courspan_32ch_4b_2tap_s1` | **633.65 ms** | 65.13 MB | 65.39 MB | 4 |
| 424×600, tile 0 | `courspan_32ch_4b_2tap_s2` | **630.32 ms** | 65.13 MB | 65.39 MB | 4 |
| 424×600, tile 0 | 4-tap `courspan_v2_32ch_4b_4tap_o8` | **692.52 ms** | 97.69 MB | 97.97 MB | 6 |
| 424×600, tile 0 | `bsr_v2_synthetic` (v2) | **142.53 ms** | 32.56 MB | 32.58 MB | 2 |
| 800×1130, tile 256 | 4-tap `courspan_v2_32ch_4b_4tap_o8` | **4,718.68 ms** | 32.74 MB | 33.02 MB | 6 |
| 800×1130, tile 512 | 4-tap `courspan_v2_32ch_4b_4tap_o8` | **2,987.57 ms** | 111.53 MB | 111.81 MB | 6 |
| 800×1130, tile 256 | `bsr_v2_synthetic` (v2) | **876.44 ms** | 9.47 MB | 9.49 MB | 2 |
| 800×1130, tile 512 | `bsr_v2_synthetic` (v2) | **640.84 ms** | 35.14 MB | 35.16 MB | 2 |

The 4-tap model adds two extra concat `Conv1x1` taps (20 ops vs 18) and costs
~6% more than the 2-tap profile in the earlier 424×600 matrix; tiled 800×1130
favors tile 512 (2.99 s vs 4.72 s). The v2 synthetic fixture's 2 physical
buffers confirm liveness aliasing across `DWCONV_PARTIAL`/`SIMPLE_GATE`.

### Host CPU oracle before/after SIMD vectorization

Native CLI CPU backend (`--backend cpu`, FP32 oracle), same input image,
before = scalar `pkg/bsr_cpu`, after = `f32x8`-vectorized input preprocess,
f16 weight decode, tail op, plus v2 kernels; outputs remain byte-exact.

| Model / input | Before | After | Delta |
| :--- | ---: | ---: | ---: |
| 4-tap, 424×600 | 11,218 ms | 10,122 ms | -9.8% |
| 4-tap, 800×1130 | 42,998 ms | 39,836 ms | -7.4% |
| Compact O8, 424×600 | 46,761 ms | 40,566 ms | -13.3% |
| v2 synthetic, 424×600 | — (new) | 522 ms | — |
| v2 synthetic, 800×1130 | — (new) | 1,855 ms | — |

The numbers describe this host Vulkan/CPU reference run only; Android
Adreno/Mali measurements need physical hardware and should be collected with
`scripts/build_android.sh` and `scripts/adb_bench.sh` before making
device-specific performance claims.

## 5a. Physical Android ARM64 device

Measured on a physical Android 15 (SDK 35) ARM64 phone over wireless ADB, with
a Mali-G52 MC2 GPU. Device model, SoC, serial, and network identifiers are
intentionally omitted. Userspace is `arm64-v8a` (abilist includes
`armeabi-v7a,armeabi`). No third-party weights or copyrighted artwork are
involved (the 4-tap model and v2 fixture are synthetic MIT test artifacts; the
2-tap S2 model is MIT).

### Device preflight and `--vk-probe`

Device preflight confirmed `arm64-v8a` userspace and Android 15 / SDK 35.
Final stripped Android ARM64 `bloodsr_cli` is 477,304 B (466.1 KiB); its
`--vk-probe` output:

```text
BloodSR Lab --vk-probe
GPU: Mali-G52 MC2
Vulkan API: 1.3.278 (0x403116)
Vendor/Device: 0x13b5 / 0x74021000
Compute queue family: 0
Subgroup size: 8 | max workgroup invocations: 384
Max push constants: 256 B | max compute shared memory: 32768 B
Min storage buffer offset align: 64 B
UMA heap index: 0 | DEVICE_LOCAL|HOST_VISIBLE heap: yes
Feature flags:
  shaderFloat16 (fp16 arith): yes
  storageBuffer16BitAccess: yes
  bufferDeviceAddress: yes
  synchronization2: yes
  shaderInt64: yes
  VK_EXT_external_memory_host: no
  VK_KHR_cooperative_matrix: no (tiles=0)
  VK_EXT_shader_atomic_float: no
Smoke compute dispatch: PASS (256 u32 written+verified via BDA, sum=98176, expected 98176)
SPIKE 1 PROBE: ALL REQUIRED FEATURES PRESENT + SMOKE OK
```

The phone has every required feature (FP16 storage/arithmetic, BDA,
synchronization2) and all four optional extensions are cleanly disabled;
`extmem_active=0` and weights are copied into device memory without fallback.
The device kernel logs a harmless `Could not open module param file
'/sys/module/mali_kbase/parameters/large_page_conf'` line on stdout from the
vendor driver.

### Real-silicon mobile-optimization A/B

Three rounds of real-Mali experiments selected the final shader set:

1. **O8 weight staging (earlier same-device pass):** no-shared streamed weights
   beat shared 9.2 KiB staging by **1.43×** at 225×318 (2,592.48 ms vs
   3,699.32 ms) and **1.32×** at 424×600 (5,727.28 ms vs 7,547.19 ms).
2. **Mali 2×1 loop pressure recovery (this pass):** adding horizontal input
   reuse + interior/border branch duplication regressed the 13 `conv3x3` ops
   from ~72 ms/op to ~115 ms/op at 225×318. Reverting to the lean `2×1`
   streamed-weight loop (`ky -> kx -> ic4`, 2 live input `vec4`s, keeping
   `readonly restrict` BDA views, 32-bit indexing, unrolled output writes, and
   the fused Conv1x1 chain) restored performance on cool silicon.
3. **v2 `DWCONV_PARTIAL` (earlier same-device pass):** shared halo/weights beat
   the direct vectorized global path by **1.25×** at 225×318 (47.89 ms vs
   59.79 ms; op2 23.45 vs 34.92 ms) and **1.27×** at 424×600 (160.78 vs
   204.90 ms; op2 82.18 vs 126.79 ms).

Cooled A/B with a 15 s cooldown before every timed invocation (3-trial median
of `--runs 3 --warmup 1`, same phone, same images):

| 225×318, 4-tap O8 | Reuse + branch duplication | Lean streamed (kept) | Result |
| :--- | ---: | ---: | :--- |
| Warm median | 1,581.28 ms | **1,012.69 ms** | lean **1.56× faster** |
| Per-op median, ops 2–14 (`conv3x3`) | 114.57 ms | **71.62 ms** | lean faster |
| op15 fused Conv1x1 chain | 46.81 ms | 46.84 ms | unchanged |
| op19 pixshuffle tail | 22.29 ms | 22.46 ms | unchanged |

| 225×318, 2-tap S2 | Reuse + branch duplication | Lean streamed (kept) | Result |
| :--- | ---: | ---: | :--- |
| Warm median | 1,567.19 ms | **1,000.06 ms** | lean **1.57× faster** |
| Per-op median, ops 2–14 (`conv3x3`) | 115.37 ms | **72.05 ms** | lean faster |
| op15 Conv1x1 concat | 24.86 ms | 24.93 ms | unchanged |
| op17 pixshuffle tail | 22.16 ms | 22.25 ms | unchanged |

The lean kernel was kept. The desktop universal O8 kernel
(`shaders/02_conv3x3_o8.comp`) was checked separately on the host Intel GPU
(shared 735.25 ms vs no-shared 790.29 ms at 424×600), so shared universal
weights stay.

### Final physical Android ARM64 benchmarks

Full-frame 2× upsampling with the recovered lean shader set and 15 s cooldown
before every invocation, `--bench --backend vk --tile 0 --runs 3 --warmup 1`
(FP16 storage, FP32 accumulation), 3-trial median:

| Input | Model | Warm median | Activation arena | Total VRAM | Peak RSS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 225×318 | 2-tap S2 | **995.87 ms** | 17.47 MiB (18,317,312 B) | 17.72 MiB (18,579,456 B) | 57,652 KB |
| 225×318 | 4-tap O8 | **1,026.94 ms** | 26.20 MiB (27,475,968 B) | 26.47 MiB (27,754,496 B) | 66,656 KB |
| 225×318 | v2 synthetic | **47.59 ms** | 8.73 MiB (9,158,656 B) | 8.75 MiB (9,175,040 B) | 48,224 KB |
| 424×600 | 2-tap S2 | **3,529.81 ms** | 62.11 MiB (65,126,400 B) | 62.36 MiB (65,388,544 B) | 106,616 KB |
| 424×600 | 4-tap O8 | **3,605.52 ms** | 93.16 MiB (97,689,600 B) | 93.43 MiB (97,968,128 B) | 139,520 KB |
| 424×600 | v2 synthetic | **160.05 ms** | 31.05 MiB (32,563,200 B) | 31.07 MiB (32,579,584 B) | 75,088 KB |

Spot checks with the final cancellation-enabled CLI (477,304 B, 15 s cooldown,
one trial) confirmed no regression: 225×318 **989.29 / 1,012.22 / 47.41 ms**
and 424×600 **3,517.62 / 3,626.26 / 160.48 ms** (2-tap S2 / 4-tap O8 / v2).

Per-op GPU timestamp hotspots (medians over the profiling frames):

| Input | Model | Dominant ops | Fused Conv1x1 / gate | Tail / other |
| :--- | :--- | ---: | ---: | ---: |
| 225×318 | 2-tap S2 | ops 2–14 (`conv3x3`, median 72.27 ms/op, 13 ops) | op15 Conv1x1 concat 25.27 ms | op17 pixshuffle 22.24 ms; op1 preprocess 5.35 ms |
| 225×318 | 4-tap O8 | ops 2–14 (`conv3x3`, median 72.33 ms/op, 13 ops) | op15 fused Conv1x1 chain 47.69 ms (ops 16–18 fused, 0 ms) | op19 pixshuffle 22.50 ms; op1 preprocess 5.16 ms |
| 225×318 | v2 synthetic | op2 `DWCONV_PARTIAL` 23.68 ms | op4 `SIMPLE_GATE` 9.59 ms | op1 preprocess 6.86 ms, op3 3.68 ms |
| 424×600 | 2-tap S2 | ops 2–14 (`conv3x3`, median 256.04 ms/op, 13 ops) | op15 Conv1x1 concat 88.60 ms | op17 pixshuffle 80.49 ms; op1 preprocess 17.33 ms |
| 424×600 | 4-tap O8 | ops 2–14 (`conv3x3`, median 257.78 ms/op, 13 ops) | op15 fused Conv1x1 chain 168.35 ms (ops 16–18 fused, 0 ms) | op19 pixshuffle 80.55 ms; op1 preprocess 18.57 ms |
| 424×600 | v2 synthetic | op2 `DWCONV_PARTIAL` 82.21 ms | op4 `SIMPLE_GATE` 34.33 ms | op1 preprocess 21.68 ms, op3 13.27 ms |

The 13 `conv3x3` ops account for ~93–94% of total latency on the CourSPAN
models; the 4-tap model adds ~3.1% over 2-tap at 225×318 and ~2.1% at 424×600.

### On-device parity, canary, cancellation, and C ABI smoke

Final 16×16 input (→32×32 output), native CPU vs Vulkan CLI parity and Android
`libbloodsr.so` C ABI smoke (`android-smoke-test` compiled with NDK clang):

| Model | CLI max LSB | CLI diff bytes | CLI MAE | C ABI max LSB (diff bytes) | Canary | Pipeline cache bytes |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `courspan_32ch_4b_2tap_s2.bsr` | 1 | 83 | 0.027 | 1 (48) | pass | 29,615 |
| `courspan_v2_32ch_4b_4tap_o8.bsr` | 1 | 87 | 0.028 | 1 (104) | pass | 34,367 |
| `bsr_v2_synthetic.bsr` | 1 | 48 | 0.016 | 1 (34) | pass | 14,781 |

All three C ABI smoke runs exit 0 (CPU/Vulkan/AUTO, malformed-model rejection,
explicit Vulkan+F32 rejection, `driver_canary` self-test, pipeline-cache
persistence, `cabi smoke tests OK`); retained model blobs are 281,824 /
298,248 / 36,024 B with `extmem_active=0`.

Race-free cancellation verification (`sdk/c_abi/smoke_test.c`, expanded with
pthread cases) passed on host and Android for all three models:

- **Token API:** create/cancel/reset/destroy; NULL-safe; cancel is idempotent
  and lock-free (`_Atomic uint32_t`, release store / acquire load in
  `pkg/bsr_vk/csrc/glue.c`); `bsr_cancel_token_is_cancelled(NULL) == 0`.
- **Pre-cancelled token:** returns `BSR_ERR_CANCELLED` (`-14`) immediately on
  both CPU and Vulkan with non-empty `bsr_last_error()` (`"upscale cancelled"`),
  zero progress callbacks, and no input copy/backend entry.
- **Mid-upscale cancellation (96×96, `tile_size_override=64`):** progress
  callback cancellation and concurrent-pthread cancellation both return
  `-14` with no `PROGRESS_DONE`; measured return latency on device:

| Model (Android) | Progress cancel CPU / Vulkan | pthread cancel CPU / Vulkan |
| :--- | ---: | ---: |
| `courspan_32ch_4b_2tap_s2.bsr` | 0.3 ms / 97.6 ms | 2.6 ms / 97.6 ms |
| `courspan_v2_32ch_4b_4tap_o8.bsr` | 0.3 ms / 99.5 ms | 1.8 ms / 101.2 ms |
| `bsr_v2_synthetic.bsr` | 0.3 ms / 13.7 ms | 2.9 ms / 13.8 ms |

  Host fixture latencies were ~0.1–1.7 ms across the same cases. CPU polls
  before every op and every 8 rows inside `conv3x3`, `conv1x1`, `dwconv_partial`,
  and `tail`; Vulkan polls before planning, before every tile, after every
  synchronous `execute_schedule`, and before `PROGRESS_DONE`.
- **Recovery:** immediately after each cancellation, the same `BsrModel` with a
  fresh token and after `bsr_cancel_token_reset` both return `BSR_OK` with
  byte-identical output to an uninterrupted baseline; the legacy
  `bsr_upscale_rgba8` path also returns byte-identical output (no
  `BSR_ERR_BUSY` leak or Vulkan state corruption).
- **Per-call options:** `tile_size_override=64` yielded 4 tiles vs 1 default;
  per-call progress override fired on the options callback without touching the
  engine default; NULL per-call progress fell back to the engine callback;
  legacy calls after options still used the default full-frame tile and output;
  invalid `options.struct_size` returned `BSR_ERR_INVALID_ARGUMENT`.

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
cc -std=c11 -O2 -Wall -Wextra -pthread -I sdk/c_abi sdk/c_abi/smoke_test.c \
   -L target -lbloodsr -Wl,-rpath,$PWD/target -o target/test_cabi
target/test_cabi

# Web SDK build + headless tests
./scripts/build_web.sh
bun sdk/web/test/bsr_format_roundtrip.mjs
bun sdk/web/test/smoke_cpu.mjs
bun sdk/web/test/smoke_worker.mjs
bun sdk/web/test/smoke_canary.mjs

# Headless CPU/Vulkan/WebGPU parity (requires `webgpu` npm module on NODE_PATH)
BSR_WEBGPU_MODULE=/path/to/webgpu/index.js ./scripts/test_parity.sh

# Astro site build
cd site && bun install --frozen-lockfile && bun run build
```

## 8. Licensing and provenance

BloodSR Lab source is MIT-licensed (see `LICENSE`). The bundled CourSPAN S2
`.bsr` and synthetic fixture are MIT. Model weights are published separately at
<https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b>; no third-party weights or
copyrighted images are distributed by this repository.


## 9. Pure-Blood Vulkan HAL (`pkg/bsr_vk`) migration

The former C Vulkan shim (`pkg/bsr_vk_ffi/csrc/vk_shim.c`, `vk_shim.h`, `smoke_spv.h`,
`cabi_shim.c`, `jni_bridge.c`, and the vendored Khronos headers) was replaced by a
pure-Blood compute HAL in `pkg/bsr_vk` with one tiny C file (`csrc/glue.c`, 129 lines):

- **Layer boundary:** `pkg/bsr_vk` exposes `service VkSys` + `layer NativeVk`; downstream
  `backends/vulkan`, `pkg/bsr_cabi`, and the CLI use safe `VkSys` calls. Raw pointers,
  `std.Unsafe`, dynamic loading, and Vulkan `@indirect` declarations are confined to
  `src/abi.blood` + `src/loader.blood`; no C Vulkan headers remain in the repository.
- **No loader trampoline:** instance/device entry points are resolved once through
  `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr` and invoked directly through the
  driver-resolved pointer.
- **Exact ABI:** 56 `@repr(C)` Vulkan structs are declared in `src/abi.blood` and pinned
  by `src/abi_layout_tests.blood` (`std.mem.size_of` / `offset_of`) against the LP64
  Vulkan C layout, including `VkBufferMemoryBarrier2`, `VkSubmitInfo2`,
  `VkComputePipelineCreateInfo`, `VkSpecializationInfo`, and all `pNext` feature structs.
- **Generic HAL additions:** 2 independent command-buffer/fence slots with reset support,
  explicit barriers/fill/copy in command batches, aligned `Arena` sub-views, optional
  `VK_KHR_cooperative_matrix` and `VK_EXT_shader_atomic_float` capability probing (never
  required for inference/canary), persistent `VkPipelineCache`, and 128-byte push-constant
  range (capped by device limits).
- **C ABI:** `pkg/bsr_cabi` now implements all public `bsr_*` entry points, engine/model
  state, file loading, JSON sizing, progress and self-test/reload logic in pure Blood;
  `sdk/c_abi/bloodsr.h`, `smoke_test.c`, and `bsr_roundtrip_test.c` are unchanged.
- **Code share:** `pkg/bsr_vk` non-test Blood sources total 5,000 lines vs 129 lines of
  C glue (**97.0% pure Blood**); the native runtime stack (`pkg/bsr_vk` + `pkg/bsr_cabi`
  + `backends/vulkan` + `app/bloodsr_cli`) is 12,535 Blood lines vs 166 C lines
  (**98.7%**).

Verification gates:

- `blood check` + `blood test` pass (46 tests, including the exact Vulkan ABI layout test and the warmed-path `run_engine_rgba8_into` zero-allocation regression test).
- Host Vulkan probe passes: Intel HD 520, required FP16 storage/arith, BDA, sync2,
  external-memory-host; smoke compute verifies 256 u32 via BDA (sum 98,176).
- `sdk/c_abi/smoke_test.c` passes CPU / Vulkan / AUTO, canary, error paths, alpha policies,
  progress callbacks and pipeline-cache persistence; fallback metadata refresh test passes.
- `sdk/c_abi/bsr_roundtrip_test.c` and `scripts/test_schema.sh` pass; Web SDK smoke tests
  (`format_roundtrip`, `smoke_cpu`, `smoke_worker`, `smoke_canary`) pass unchanged.
- Output parity: Compact O8 `225×318` host Vulkan output is byte-identical to the previous
  implementation, and `tile=128` is bit-exact vs full-frame.
- `scripts/check_seal.sh` passes for host/Android `libbloodsr.so`, `libbloodsr_run.so`, and
  `bloodsr_cli` (0 forbidden symbols; ARM64 16 KiB LOAD/RELRO alignment OK).

Host reference before/after (same 424×600 and 800×1130 matrix, median ns → ms):

| Profile | Model | Before | After | Delta |
| :--- | :--- | ---: | ---: | ---: |
| 424×600, tile 0 | `compact_direct_f16` | 5,290.2 ms | 5,138.1 ms | -2.9% |
| 424×600, tile 0 | `compact_o8_f16` | 2,975.6 ms | 2,851.1 ms | -4.2% |
| 424×600, tile 0 | `compact_winograd_f16` | 4,318.5 ms | 4,217.4 ms | -2.3% |
| 424×600, tile 0 | `span_direct_f16` | 3,917.4 ms | 3,821.6 ms | -2.4% |
| 424×600, tile 0 | `span_o8_f16` | 2,293.9 ms | 2,214.9 ms | -3.4% |
| 424×600, tile 0 | `span_winograd_f16` | 3,536.3 ms | 3,509.6 ms | -0.8% |
| 424×600, tile 0 | `courspan_32ch_4b_2tap_s1` | 700.4 ms | 615.2 ms | -12.2% |
| 424×600, tile 0 | `courspan_32ch_4b_2tap_s2` | 668.0 ms | 614.8 ms | -8.0% |
| 800×1130, tile 256 | `compact_o8_f16` | 15,243.0 ms | 14,695.9 ms | -3.6% |
| 800×1130, tile 512 | `compact_o8_f16` | 12,119.1 ms | 11,749.2 ms | -3.1% |
| 800×1130, tile 256 | `span_o8_f16` | 12,351.5 ms | 11,924.7 ms | -3.5% |
| 800×1130, tile 512 | `span_o8_f16` | 9,558.2 ms | 9,136.5 ms | -4.4% |

VRAM/arena byte totals are unchanged (`compact_o8_f16` 66,144,000 B arena /
67,356,416 B total; `courspan_s2` 65,126,400 B arena / 65,388,544 B total); peak RSS is
within 1% (45,908 KB vs 45,816 KB for `compact_o8_f16`). Host CLI size grew 428,528 B →
465,392 B (+36,864 B) while still remaining far below the 1 MiB target.
