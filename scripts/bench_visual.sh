#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Runs single-shot visual parity outputs for the supplied .bsr models over every
# target/bench_inputs/*.ppm input (defaults to assets/models/*.bsr).
CFG="tile=0 direct_variant=0 extmem=1 runs=1 warmup=0 cache_load=0 cache_save=0 profile=0"

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  shopt -s nullglob
  MODELS=(assets/models/*.bsr)
  shopt -u nullglob
fi
if [ "${#MODELS[@]}" -eq 0 ]; then
  echo "usage: $0 <model.bsr> [...]" >&2
  exit 2
fi

shopt -s nullglob
INPUTS=(target/bench_inputs/*.ppm)
shopt -u nullglob
if [ "${#INPUTS[@]}" -eq 0 ]; then
  echo "ERROR: no target/bench_inputs/*.ppm files found" >&2
  exit 1
fi

for MODEL in "${MODELS[@]}"; do
  BASE="$(basename "$MODEL" .bsr)"
  for IN in "${INPUTS[@]}"; do
    STEM="$(basename "$IN" .ppm)"
    TAG="visual_${BASE}_${STEM}"
    ./scripts/bench_point.sh "$TAG" "$MODEL" "$IN" "$CFG" 1 | tail -1
  done
done
