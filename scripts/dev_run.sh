#!/usr/bin/env bash
set -euo pipefail
MODEL="$1"; INPUT="$2"; CONFIG="$3"; OUT="${4:-}"
adb push "$MODEL" /data/local/tmp/bloodsr/model.bsr >/dev/null
adb push "$INPUT" /data/local/tmp/bloodsr/input.ppm >/dev/null
printf '%s\n' "$CONFIG" > target/dev_config.txt
adb push target/dev_config.txt /data/local/tmp/bloodsr/config.txt >/dev/null
if [ "${KEEP_CACHE:-0}" = "0" ]; then adb shell "rm -f /data/local/tmp/bloodsr/pipeline_cache.bin"; fi
adb shell 'chmod 777 /data/local/tmp/bloodsr; chmod 666 /data/local/tmp/bloodsr/model.bsr /data/local/tmp/bloodsr/input.ppm /data/local/tmp/bloodsr/config.txt; rm -f /data/local/tmp/bloodsr/report.txt /data/local/tmp/bloodsr/output.ppm; touch /data/local/tmp/bloodsr/report.txt /data/local/tmp/bloodsr/output.ppm /data/local/tmp/bloodsr/pipeline_cache.bin; chmod 666 /data/local/tmp/bloodsr/report.txt /data/local/tmp/bloodsr/output.ppm /data/local/tmp/bloodsr/pipeline_cache.bin; am force-stop com.bloodsr.run; am start -n com.bloodsr.run/.RunActivity >/dev/null'
for i in $(seq 1 360); do
  if adb shell 'test -s /data/local/tmp/bloodsr/report.txt' 2>/dev/null; then break; fi
  sleep 0.5
done
adb pull /data/local/tmp/bloodsr/report.txt target/dev_report.txt >/dev/null 2>&1 || true
cat target/dev_report.txt
if [ -n "$OUT" ]; then
  adb pull /data/local/tmp/bloodsr/output.ppm "$OUT" >/dev/null 2>&1 || true
  ls -l "$OUT" 2>/dev/null || true
fi
