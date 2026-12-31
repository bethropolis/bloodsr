#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

# Required tooling (no machine-specific paths):
#   JAVA_HOME         JDK with bin/java and bin/jarsigner
#   APKTOOL_JAR       apktool.jar
#   ANDROID_NDK_HOME  Android NDK root (used by Blood for android-arm64 C compilation)
#   LLVM_STRIP        optional; defaults to llvm-strip / strip on PATH

: "${JAVA_HOME:?Set JAVA_HOME to a JDK installation}"
: "${APKTOOL_JAR:?Set APKTOOL_JAR to an apktool.jar}"
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to your Android NDK root}"
export ANDROID_NDK_HOME

JAVA_BIN="$JAVA_HOME/bin/java"
JARSIGNER_BIN="$JAVA_HOME/bin/jarsigner"
if [ ! -x "$JAVA_BIN" ] || [ ! -x "$JARSIGNER_BIN" ]; then
    echo "ERROR: $JAVA_HOME/bin/{java,jarsigner} not found; set JAVA_HOME to a JDK" >&2
    exit 1
fi
if [ ! -f "$APKTOOL_JAR" ]; then
    echo "ERROR: APKTOOL_JAR not found: $APKTOOL_JAR" >&2
    exit 1
fi
if [ -z "${LLVM_STRIP:-}" ]; then
    LLVM_STRIP="$(command -v llvm-strip || command -v strip || true)"
fi
if [ -z "$LLVM_STRIP" ] || [ ! -x "$LLVM_STRIP" ]; then
    echo "ERROR: set LLVM_STRIP to llvm-strip (or install it on PATH)" >&2
    exit 1
fi

KEYSTORE="${BLOODSR_KEYSTORE:-target/probe.jks}"
KEYSTORE_PASS="${BLOODSR_KEYSTORE_PASS:-android}"
KEY_ALIAS="${BLOODSR_KEY_ALIAS:-bloodsr}"
KEY_PASS="${BLOODSR_KEY_PASS:-android}"
[ -f "$KEYSTORE" ] || { echo "ERROR: keystore not found: $KEYSTORE" >&2; exit 1; }

ADB="${ADB:-adb}"
if [ -n "${ANDROID_SERIAL:-}" ]; then
    ADB="$ADB -s $ANDROID_SERIAL"
fi

blood build bloodsr_cli --emit cdylib --target android-arm64 --release -o target/android-arm64/libbloodsr_run.so
"$LLVM_STRIP" --strip-all target/android-arm64/libbloodsr_run.so
cp target/android-arm64/libbloodsr_run.so target/run_apk/lib/arm64-v8a/libbloodsr_run.so
JAVA_HOME="$JAVA_HOME" "$JAVA_BIN" -jar "$APKTOOL_JAR" b target/run_apk -o target/run_unsigned.apk >/dev/null
cp target/run_unsigned.apk target/run_signed.apk
"$JARSIGNER_BIN" -keystore "$KEYSTORE" -storepass "$KEYSTORE_PASS" -keypass "$KEY_PASS" \
    -sigalg SHA256withRSA -digestalg SHA-256 target/run_signed.apk "$KEY_ALIAS" >/dev/null
$ADB install -r target/run_signed.apk >/dev/null
echo "installed run_signed.apk; libbloodsr_run.so $(wc -c < target/android-arm64/libbloodsr_run.so) bytes"
