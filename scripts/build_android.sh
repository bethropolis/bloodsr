#!/usr/bin/env bash
set -euo pipefail

# Cross-compiles BloodSR Lab CLI for Android ARM64 (API 28+), strips it, and reports size.
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT_DIR/target/android-arm64"
mkdir -p "$OUT_DIR"

: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to your Android NDK root directory}"

HOST_TAG="$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"
case "$HOST_TAG" in
    linux-x86_64)  NDK_HOST="linux-x86_64" ;;
    darwin-arm64)  NDK_HOST="darwin-x86_64" ;;
    darwin-x86_64) NDK_HOST="darwin-x86_64" ;;
    *)             NDK_HOST="$HOST_TAG" ;;
esac

TOOLCHAIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$NDK_HOST/bin"
STRIP="$TOOLCHAIN/llvm-strip"

echo "[1/2] Building Blood CLI (with C Vulkan shim via FFI manifest) for android-arm64..."
# Blood compiles pkg/bsr_vk_ffi/csrc/vk_shim.c + jni_bridge.c + cabi_shim.c automatically through
# the package.blood Ffi Link manifest, using the NDK discovered via ANDROID_NDK_HOME.
blood build bloodsr_cli.main --release --target android-arm64 -o "$OUT_DIR/bloodsr_cli"

echo "[2/2] Stripping & measuring size (aspirational target: < 1,048,576 bytes)..."
if [ -f "$OUT_DIR/bloodsr_cli" ]; then
    if [ -x "$STRIP" ]; then
        "$STRIP" --strip-all "$OUT_DIR/bloodsr_cli"
    elif command -v llvm-strip >/dev/null 2>&1; then
        llvm-strip --strip-all "$OUT_DIR/bloodsr_cli"
    elif command -v strip >/dev/null 2>&1; then
        strip --strip-all "$OUT_DIR/bloodsr_cli"
    fi
    BYTES="$(wc -c < "$OUT_DIR/bloodsr_cli")"
    echo "Stripped android-arm64 binary size: $BYTES bytes ($(awk "BEGIN {printf \"%.1f\", $BYTES/1024}") KiB)"
fi
