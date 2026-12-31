#!/usr/bin/env bash
set -euo pipefail

# Verifies BloodSR binary hygiene (inspired by llama.blood's check_seal.sh):
#   1. Zero network / socket symbols
#   2. Zero ONNX / PyTorch / shaderc runtime symbols
#   3. Reports stripped size against the 1 MiB aspirational target
#   4. For AArch64 ELFs: verifies 16 KiB LOAD/RELRO segment congruence (Android 15+ page size)

BIN="${1:?Usage: $0 <path/to/bloodsr_cli>}"
[ -f "$BIN" ] || { echo "Binary not found: $BIN" >&2; exit 1; }

SYMS="$(nm -D "$BIN" 2>/dev/null || readelf -Ws "$BIN" 2>/dev/null || true)"

FORBIDDEN_REGEX='(socket|connect|getaddrinfo|curl_|SSL_connect|OrtGetApiBase|onnxruntime|libtorch|shaderc_compiler)'
HITS="$(echo "$SYMS" | grep -E "$FORBIDDEN_REGEX" || true)"

if [ -n "$HITS" ]; then
    echo "SEAL FAILURE — forbidden symbols detected:" >&2
    echo "$HITS" >&2
    exit 1
fi

BYTES="$(wc -c < "$BIN")"
echo "SEAL OK: 0 forbidden network/ONNX/PyTorch/shaderc symbols."
echo "Binary size: $BYTES bytes ($(awk "BEGIN {printf \"%.1f\", $BYTES/1024}") KiB / 1024.0 KiB target)"

# Android 16 KiB page-size compatibility check (AArch64 only):
# every PT_LOAD must declare p_align >= 0x4000 and satisfy file_offset == vaddr (mod p_align),
# and PT_GNU_RELRO (when present) must live inside such a segment with 16 KiB congruence.
if command -v readelf >/dev/null 2>&1 && \
   readelf -h "$BIN" 2>/dev/null | grep -q 'AArch64'; then
    readelf -lW "$BIN" | awk '
        BEGIN { fail = 0; load_count = 0; relro = 0 }
        $1 == "LOAD" {
            load_count++
            off = strtonum($2); vaddr = strtonum($3); align = strtonum($NF)
            if (align < 16384) {
                printf("SEAL FAILURE: PT_LOAD %d p_align=0x%x < 0x4000\n", load_count, align) > "/dev/stderr"
                fail = 1
            } else if ((off % align) != (vaddr % align)) {
                printf("SEAL FAILURE: PT_LOAD %d offset/vaddr not congruent mod p_align\n", load_count) > "/dev/stderr"
                fail = 1
            } else if ((off % 16384) != (vaddr % 16384)) {
                printf("SEAL FAILURE: PT_LOAD %d not 16 KiB congruent\n", load_count) > "/dev/stderr"
                fail = 1
            }
            load_off[load_count] = off; load_va[load_count] = vaddr
            load_fs[load_count] = strtonum($5); load_ms[load_count] = strtonum($6)
        }
        $1 == "GNU_RELRO" {
            relro = 1
            roff = strtonum($2); rva = strtonum($3)
            if ((roff % 16384) != (rva % 16384)) {
                printf("SEAL FAILURE: PT_GNU_RELRO not 16 KiB congruent\n") > "/dev/stderr"
                fail = 1
            }
            covered = 0
            for (i = 1; i <= load_count; i++) {
                if (roff >= load_off[i] && roff < load_off[i] + load_fs[i]) covered = 1
            }
            if (!covered) {
                printf("SEAL FAILURE: PT_GNU_RELRO not covered by a PT_LOAD segment\n") > "/dev/stderr"
                fail = 1
            }
        }
        END {
            if (load_count == 0) { print "SEAL FAILURE: no PT_LOAD segments" > "/dev/stderr"; fail = 1 }
            exit fail
        }
    ' || exit 1
    echo "ELF 16 KiB page-size alignment OK (LOAD/RELRO)."
fi
