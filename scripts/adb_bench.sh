#!/usr/bin/env bash
set -euo pipefail

# Pushes the Android ARM64 CLI, a .bsr model, and a binary P6 .ppm input to
# /data/local/tmp/bloodsr, runs the Vulkan probe + benchmark, and pulls the
# upscaled PPM output back for parity checks.
#
# Usage: scripts/adb_bench.sh <model.bsr> <input.ppm> [runs] [output.ppm]
# Device selection: ANDROID_SERIAL=<serial> (or a single connected device).

MODEL="${1:?Usage: $0 <model.bsr> <input.ppm> [runs] [output.ppm]}"
INPUT="${2:?Usage: $0 <model.bsr> <input.ppm> [runs] [output.ppm]}"
RUNS="${3:-10}"
OUTPUT="${4:-assets/out/android_output.ppm}"

case "$INPUT" in
    *.ppm) ;;
    *)
        echo "ERROR: input must be a binary P6 .ppm file (got: $INPUT)" >&2
        exit 1
        ;;
esac

ADB="${ADB:-adb}"
if [ -n "${ANDROID_SERIAL:-}" ]; then
    ADB="$ADB -s $ANDROID_SERIAL"
fi

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT_DIR/target/android-arm64/bloodsr_cli"
REMOTE="/data/local/tmp/bloodsr"

if [ ! -x "$BIN" ]; then
    echo "ERROR: $BIN missing; run scripts/build_android.sh first" >&2
    exit 1
fi

$ADB shell "mkdir -p $REMOTE"
$ADB push "$BIN" "$REMOTE/bloodsr_cli" >/dev/null
$ADB push "$MODEL" "$REMOTE/model.bsr" >/dev/null
$ADB push "$INPUT" "$REMOTE/input.ppm" >/dev/null
$ADB shell "chmod 755 $REMOTE/bloodsr_cli"

echo "=== Vulkan Probe ==="
$ADB shell "$REMOTE/bloodsr_cli --vk-probe"

echo "=== Benchmark ($RUNS runs) ==="
$ADB shell "$REMOTE/bloodsr_cli --model $REMOTE/model.bsr --input $REMOTE/input.ppm --output $REMOTE/output.ppm --backend vk --bench --runs $RUNS"

mkdir -p "$(dirname "$OUTPUT")"
$ADB pull "$REMOTE/output.ppm" "$OUTPUT" >/dev/null
echo "Pulled output to $OUTPUT"
