#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Runs the CPU (native + WASM) vs native Vulkan vs WebGPU f16/f32 parity matrix
# for the synthetic .bsr v2 fixture and an optional 4-tap CourSPAN model.
# Requires a built target/bloodsr_cli, built @bloodsr/web, and a `webgpu` npm module.
: "${MODEL_V1:=target/courspan_v2_32ch_4b_4tap_o8.bsr}"
: "${MODEL_V2:=tools/bsr_convert/fixtures/bsr_v2_synthetic.bsr}"
: "${INPUT_PPM:=target/parity_input_16.ppm}"
python3 - "$INPUT_PPM" <<'PY'
import sys
w = h = 16
with open(sys.argv[1], "wb") as f:
    f.write(f"P6\n{w} {h}\n255\n".encode())
    for y in range(h):
        for x in range(w):
            f.write(bytes([
                (x * 37 + y * 53 + 11) & 255,
                (x * 17 + y * 29 + 97) & 255,
                (x * 61 + y * 7 + 173) & 255,
            ]))
PY
run_model() {
    local kind="$1" tag="$2" model="$3"
    target/bloodsr_cli --model "$model" --input "$INPUT_PPM" --output "target/parity_${tag}_cpu.ppm" --backend cpu
    target/bloodsr_cli --model "$model" --input "$INPUT_PPM" --output "target/parity_${tag}_vk.ppm" --backend vk
    BSR_TEST_KIND="$kind" \
    BSR_MODEL_V2="$MODEL_V2" \
    BSR_MODEL_V1="$MODEL_V1" \
    BSR_INPUT_PPM="$INPUT_PPM" \
    BSR_CPU_PPM="target/parity_${tag}_cpu.ppm" \
    BSR_VULKAN_PPM="target/parity_${tag}_vk.ppm" \
      node sdk/web/test/v2_parity.mjs
}
if [ -f "$MODEL_V2" ]; then
    run_model v2 v2 "$MODEL_V2"
fi
if [ -f "$MODEL_V1" ]; then
    run_model v1 v1_4tap "$MODEL_V1"
fi
