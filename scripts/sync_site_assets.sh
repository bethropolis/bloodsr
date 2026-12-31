#!/usr/bin/env bash
set -euo pipefail

# Copies the lazy-loaded @bloodsr/web runtime and the tracked MIT demo models
# into site/public/ for static hosting (Astro copies public/ verbatim into dist/).
#
# Generated SDK assets (from ./scripts/build_web.sh):
#   sdk/web/wasm/bloodsr_core.wasm -> site/public/sdk/bloodsr_core.wasm
#   sdk/web/dist/index.js          -> site/public/sdk/index.js
#   sdk/web/dist/worker.js         -> site/public/sdk/worker.js
#
# Tracked MIT demo models (kept in site/public/models/):
#   courspan_32ch_4b_2tap_s2.bsr   (CourSPAN 2x S2, 275.22 KiB)
#   bloodsr-synthetic-2x.bsr       (synthetic pipeline fixture, 35.3 KiB)
#
# No third-party model weights or copyrighted images are copied into site/public/.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SDK_OUT="$ROOT_DIR/site/public/sdk"
MODEL_OUT="$ROOT_DIR/site/public/models"

mkdir -p "$SDK_OUT" "$MODEL_OUT"

copy_one() {
    local src="$1"
    local dst="$2"
    if [ ! -f "$src" ]; then
        echo "ERROR: missing $src" >&2
        exit 1
    fi
    cp -f "$src" "$dst"
}

# Keep only the two tracked MIT demo models in site/public/models/.
for f in "$MODEL_OUT"/*.bsr; do
    [ -e "$f" ] || continue
    base="$(basename "$f")"
    case "$base" in
        bloodsr-synthetic-2x.bsr|courspan_32ch_4b_2tap_s2.bsr) ;;
        *) rm -f "$f" ;;
    esac
done

# SDK assets are built by ./scripts/build_web.sh (CI builds the WASM from source).
copy_one "$ROOT_DIR/sdk/web/wasm/bloodsr_core.wasm" "$SDK_OUT/bloodsr_core.wasm"
copy_one "$ROOT_DIR/sdk/web/dist/index.js" "$SDK_OUT/index.js"
copy_one "$ROOT_DIR/sdk/web/dist/worker.js" "$SDK_OUT/worker.js"

# Synthetic fixture is sourced from its tracked canonical copy.
copy_one "$ROOT_DIR/sdk/c_abi/fixtures/bloodsr-synthetic-2x.bsr" "$MODEL_OUT/bloodsr-synthetic-2x.bsr"

# CourSPAN S2 is tracked in site/public/models/. Refresh it from assets/models/
# when a local checkout has the source artifact, otherwise keep the tracked copy.
COURSPAN_TRACKED="$MODEL_OUT/courspan_32ch_4b_2tap_s2.bsr"
COURSPAN_SOURCE="$ROOT_DIR/assets/models/courspan_32ch_4b_2tap_s2.bsr"
if [ -f "$COURSPAN_SOURCE" ]; then
    cp -f "$COURSPAN_SOURCE" "$COURSPAN_TRACKED"
fi
if [ ! -f "$COURSPAN_TRACKED" ]; then
    echo "ERROR: missing $COURSPAN_TRACKED (restore the tracked MIT CourSPAN S2 model)" >&2
    exit 1
fi
if [ "$(wc -c < "$COURSPAN_TRACKED")" -ne 281824 ]; then
    echo "ERROR: unexpected CourSPAN S2 .bsr size: $(wc -c < "$COURSPAN_TRACKED") bytes" >&2
    exit 1
fi

total=0
for f in "$SDK_OUT/bloodsr_core.wasm" "$SDK_OUT/index.js" "$SDK_OUT/worker.js" \
         "$MODEL_OUT/bloodsr-synthetic-2x.bsr" "$MODEL_OUT/courspan_32ch_4b_2tap_s2.bsr"; do
    total=$((total + $(wc -c < "$f")))
done

echo "[sync-site-assets] copied 5 lazy assets ($(awk "BEGIN {printf \"%.1f\", $total/1024}") KiB total) -> site/public/sdk + site/public/models"
echo "[sync-site-assets] demo models: courspan_32ch_4b_2tap_s2.bsr (MIT, 275.22 KiB) + bloodsr-synthetic-2x.bsr (MIT, 35.3 KiB)"
