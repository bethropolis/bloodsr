#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Tiled benchmark at 800x1130 for the supplied .bsr models (tile 256 and 512).
INPUT="${INPUT:-target/bench_inputs/input_800x1130.ppm}"
CFG_BASE="direct_variant=0 extmem=1 runs=10 warmup=1 cache_load=0 cache_save=0 profile=1"

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  shopt -s nullglob
  MODELS=(assets/models/*.bsr)
  shopt -u nullglob
fi
if [ "${#MODELS[@]}" -eq 0 ]; then
  echo "usage: $0 <model.bsr> [...]   (or set INPUT=/path/to/input.ppm)" >&2
  exit 2
fi

for MODEL in "${MODELS[@]}"; do
  BASE="$(basename "$MODEL" .bsr)"
  ./scripts/bench_point.sh "${BASE}_800_t256" "$MODEL" "$INPUT" "tile=256 $CFG_BASE" 1 | tail -1
  ./scripts/bench_point.sh "${BASE}_800_t512" "$MODEL" "$INPUT" "tile=512 $CFG_BASE" 1 | tail -1
done
