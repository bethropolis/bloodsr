#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Pipeline-cache and external-memory A/B benchmark for one model on a connected device.
# Usage: scripts/bench_post.sh <model.bsr> [tag]
MODEL="${1:?Usage: $0 <model.bsr> [tag]}"
NAME="${2:-$(basename "$MODEL" .bsr)}"
INPUT_225="${INPUT_225:-target/bench_inputs/input_225x318.ppm}"
C225="tile=0 direct_variant=0 extmem=1"

adb shell 'rm -f /data/local/tmp/bloodsr/pipeline_cache.bin' >/dev/null
./scripts/bench_point.sh "cache_empty_${NAME}" "$MODEL" "$INPUT_225" "$C225 runs=1 warmup=0 cache_load=0 cache_save=1 profile=0" 0 | tail -1
./scripts/bench_point.sh "cache_warm_${NAME}" "$MODEL" "$INPUT_225" "$C225 runs=1 warmup=0 cache_load=1 cache_save=0 profile=0" 0 | tail -1
./scripts/bench_point.sh "extmem_off_${NAME}" "$MODEL" "$INPUT_225" "tile=0 direct_variant=0 extmem=0 runs=10 warmup=2 cache_load=0 cache_save=0 profile=1" 0 | tail -1
./scripts/bench_point.sh "extmem_on_${NAME}" "$MODEL" "$INPUT_225" "tile=0 direct_variant=0 extmem=1 runs=10 warmup=2 cache_load=0 cache_save=0 profile=1" 0 | tail -1

# Optional odd-dimension tiled correctness check for a Winograd model.
if [ -n "${WINO_MODEL:-}" ]; then
  INPUT_ODD="${INPUT_ODD:-target/bench_inputs/input_223x317.ppm}"
  ./scripts/bench_point.sh "odd_tiled_${NAME}" "$WINO_MODEL" "$INPUT_ODD" "tile=256 direct_variant=0 extmem=1 runs=1 warmup=0 cache_load=0 cache_save=0 profile=0" 1 | tail -1
fi
