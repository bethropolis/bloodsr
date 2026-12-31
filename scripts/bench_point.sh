#!/usr/bin/env bash
set -euo pipefail
TAG="$1"; MODEL="$2"; INPUT="$3"; CONFIG="$4"; PULL_OUT="${5:-0}"
OUTDIR="target/bench_results/$TAG"
mkdir -p "$OUTDIR"
adb push "$MODEL" /data/local/tmp/bloodsr/model.bsr >/dev/null
adb push "$INPUT" /data/local/tmp/bloodsr/input.ppm >/dev/null
printf '%s\n' "$CONFIG" > "$OUTDIR/config.txt"
adb push "$OUTDIR/config.txt" /data/local/tmp/bloodsr/config.txt >/dev/null
adb shell 'chmod 777 /data/local/tmp/bloodsr; chmod 666 /data/local/tmp/bloodsr/model.bsr /data/local/tmp/bloodsr/input.ppm /data/local/tmp/bloodsr/config.txt; rm -f /data/local/tmp/bloodsr/report.txt /data/local/tmp/bloodsr/output.ppm; touch /data/local/tmp/bloodsr/report.txt /data/local/tmp/bloodsr/output.ppm; chmod 666 /data/local/tmp/bloodsr/report.txt /data/local/tmp/bloodsr/output.ppm; am force-stop com.bloodsr.run; am start -n com.bloodsr.run/.RunActivity >/dev/null'
for i in $(seq 1 600); do
  if adb shell 'test -s /data/local/tmp/bloodsr/report.txt' 2>/dev/null; then break; fi
  sleep 0.5
done
adb pull /data/local/tmp/bloodsr/report.txt "$OUTDIR/report.txt" >/dev/null
if [ "$PULL_OUT" = "1" ]; then
  adb pull /data/local/tmp/bloodsr/output.ppm "$OUTDIR/output.ppm" >/dev/null
fi
echo "done $TAG: $(grep -E '^warm_median_ns=|^warm_p95_ns=|^timestamps=|^peak_rss_kb=|^total_vram_bytes=' "$OUTDIR/report.txt" | tr '\n' ' ')"
