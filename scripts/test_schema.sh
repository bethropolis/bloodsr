#!/usr/bin/env bash
set -euo pipefail

# Verifies schema-as-code generation and the shared round-trip test binary across
# Python, C and TypeScript bindings.
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-python3}"
if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    PYTHON="$ROOT_DIR/.venv/bin/python"
fi

echo "[1/4] schema generated files are up to date"
"$PYTHON" tools/bsr_convert/gen_bsr_schema.py --check

echo "[2/4] Python converter/schema unit tests"
"$PYTHON" -m unittest discover -s tools/bsr_convert -v

echo "[3/4] C header + shared round-trip fixture"
mkdir -p target
cc -std=c11 -O2 -Wall -Wextra -Werror -I sdk/c_abi \
   sdk/c_abi/bsr_roundtrip_test.c -o target/test_bsr_roundtrip
target/test_bsr_roundtrip tools/bsr_convert/fixtures/bsr_v1_roundtrip.bsr

echo "[4/4] TypeScript bindings + shared round-trip fixture"
bun sdk/web/test/bsr_format_roundtrip.mjs
