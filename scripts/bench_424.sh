#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Runs the 424x600 Android benchmark profile for the supplied .bsr models
# (defaults to every assets/models/*.bsr available in the local checkout).
INPUT="${INPUT:-target/bench_inputs/input_424x600.ppm}"
CFG="${CFG:-tile=0 direct_variant=0 extmem=1 runs=10 warmup=1 cache_load=0 cache_save=0 profile=1}"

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
  TAG="bench424_$(basename "$MODEL" .bsr)"
  ./scripts/bench_point.sh "$TAG" "$MODEL" "$INPUT" "$CFG" 1 | tail -1
done
