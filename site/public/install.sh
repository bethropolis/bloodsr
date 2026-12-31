#!/usr/bin/env sh
# BloodSR CLI Installer — https://github.com/bethropolis/bloodsr
# Usage:
#   curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh
#   curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh -s -- --version v0.1.0
#
# Environment overrides:
#   BLOODSR_VERSION         Pin a specific release tag (default: latest)
#   BLOODSR_INSTALL_DIR     Target bin directory (default: $XDG_BIN_HOME or ~/.local/bin)
#   BLOODSR_REPO            GitHub repo slug (default: bethropolis/bloodsr)
#   BLOODSR_NO_MODIFY_PATH  Set to 1 to skip shell profile PATH updates
#   BLOODSR_GITHUB_TOKEN    Optional GitHub token (for private repos or API rate limits)
#   NO_COLOR                Disable ANSI colors

set -eu

REPO="${BLOODSR_REPO:-bethropolis/bloodsr}"
API_BASE="${BLOODSR_API_BASE:-https://api.github.com}"
VERSION="${BLOODSR_VERSION:-latest}"
INSTALL_DIR="${BLOODSR_INSTALL_DIR:-}"
NO_MODIFY_PATH="${BLOODSR_NO_MODIFY_PATH:-0}"
VERIFY_SHA="${BLOODSR_VERIFY_SHA:-1}"
QUIET=0
UNINSTALL=0
GITHUB_TOKEN="${BLOODSR_GITHUB_TOKEN:-${GITHUB_TOKEN:-}}"
TMP_DIR=""

# ── Color & Typography Setup (BloodSR #e03131 Crimson Palette) ───────────────
setup_colors() {
    C_RESET=""
    C_BOLD=""
    C_DIM=""
    C_RED=""
    C_DARK_RED=""
    C_TEXT=""
    C_MUTED=""
    C_OK=""
    C_WARN=""

    if [ -n "${NO_COLOR:-}" ]; then
        return
    fi

    if [ -t 1 ] || [ "${FORCE_COLOR:-0}" = "1" ]; then
        ESC=$(printf '\033')
        C_RESET="${ESC}[0m"
        C_BOLD="${ESC}[1m"
        C_DIM="${ESC}[2m"
        case "${COLORTERM:-}" in
            truecolor|24bit)
                C_RED="${ESC}[38;2;224;49;49m"
                C_DARK_RED="${ESC}[38;2;153;27;27m"
                C_TEXT="${ESC}[38;2;241;237;237m"
                C_MUTED="${ESC}[38;2;158;149;149m"
                C_OK="${ESC}[38;2;241;237;237m"
                C_WARN="${ESC}[38;2;230;179;179m"
                ;;
            *)
                C_RED="${ESC}[31m"
                C_DARK_RED="${ESC}[31m"
                C_TEXT="${ESC}[97m"
                C_MUTED="${ESC}[90m"
                C_OK="${ESC}[97m"
                C_WARN="${ESC}[33m"
                ;;
        esac
    fi
}

say() {
    [ "$QUIET" -eq 1 ] && return 0
    printf '%s\n' "$*"
}

step() {
    [ "$QUIET" -eq 1 ] && return 0
    printf '  %s▸%s %s\n' "$C_RED" "$C_RESET" "$*"
}

ok() {
    [ "$QUIET" -eq 1 ] && return 0
    printf '  %s✓%s %s\n' "$C_RED$C_BOLD" "$C_RESET" "$*"
}

warn() {
    printf '  %s!%s %s\n' "$C_WARN" "$C_RESET" "$*" >&2
}

fail() {
    printf '\n  %s×%s %s%s%s\n\n' "$C_RED$C_BOLD" "$C_RESET" "$C_TEXT" "$*" "$C_RESET" >&2
    exit 1
}

rule() {
    [ "$QUIET" -eq 1 ] && return 0
    printf '  %s──────────────────────────────────────────────────────%s\n' "$C_MUTED" "$C_RESET"
}

print_banner() {
    [ "$QUIET" -eq 1 ] && return 0
    printf '\n'
    printf '      %s▲%s      %sBlood%s%sSR%s  %sCLI INSTALLER%s\n' \
        "$C_RED" "$C_RESET" \
        "$C_TEXT$C_BOLD" "$C_RESET" "$C_RED$C_BOLD" "$C_RESET" \
        "$C_MUTED" "$C_RESET"
    printf '     %s╱ ╲%s     %sBlood · Vulkan · WebGPU · Zero ONNX%s\n' \
        "$C_RED" "$C_RESET" "$C_MUTED" "$C_RESET"
    printf '    %s▕▪ ▫▏%s    %sNative 2× RGB Super-Resolution & .bsr v1%s\n' \
        "$C_DARK_RED" "$C_RESET" "$C_MUTED" "$C_RESET"
    printf '     %s╲_╱%s     %shttps://github.com/%s%s\n' \
        "$C_DARK_RED" "$C_RESET" "$C_DIM" "$REPO" "$C_RESET"
    printf '\n'
    rule
}

print_help() {
    print_banner
    cat <<EOF

  ${C_TEXT}${C_BOLD}USAGE${C_RESET}
    curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh
    curl -fsSL https://bethropolis.github.io/bloodsr/install.sh | sh -s -- [OPTIONS]

  ${C_TEXT}${C_BOLD}OPTIONS${C_RESET}
    -v, --version <tag>   Install a specific release (e.g. v0.1.0, default: latest)
    -d, --dir <path>      Install binaries into <path> (default: ~/.local/bin)
    --no-modify-path      Do not edit shell profile files to add install dir to PATH
    --no-verify           Skip SHA256SUMS.txt checksum verification
    --uninstall           Remove installed BloodSR CLI binaries from install dir
    -q, --quiet           Minimal output (errors only)
    -h, --help            Show this help message

  ${C_TEXT}${C_BOLD}ENVIRONMENT${C_RESET}
    BLOODSR_VERSION, BLOODSR_INSTALL_DIR, BLOODSR_REPO,
    BLOODSR_NO_MODIFY_PATH=1, BLOODSR_GITHUB_TOKEN, NO_COLOR=1

EOF
}

cleanup() {
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}

# ── Argument Parsing ─────────────────────────────────────────────────────────
parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            -v|--version)
                [ "$#" -ge 2 ] || fail "Missing value for $1"
                VERSION="$2"
                shift 2
                ;;
            -d|--dir)
                [ "$#" -ge 2 ] || fail "Missing value for $1"
                INSTALL_DIR="$2"
                shift 2
                ;;
            --no-modify-path)
                NO_MODIFY_PATH=1
                shift
                ;;
            --no-verify)
                VERIFY_SHA=0
                shift
                ;;
            --uninstall)
                UNINSTALL=1
                shift
                ;;
            -q|--quiet)
                QUIET=1
                shift
                ;;
            -h|--help)
                setup_colors
                print_help
                exit 0
                ;;
            *)
                setup_colors
                fail "Unknown option: $1 (run with --help)"
                ;;
        esac
    done
}

# ── Platform & HTTP Helpers ──────────────────────────────────────────────────
resolve_install_dir() {
    if [ -n "$INSTALL_DIR" ]; then
        return
    fi
    if [ -n "${XDG_BIN_HOME:-}" ]; then
        INSTALL_DIR="$XDG_BIN_HOME"
    elif [ -n "${PREFIX:-}" ] && [ -d "${PREFIX}/bin" ] && [ -n "${TERMUX_VERSION:-}" ]; then
        INSTALL_DIR="${PREFIX}/bin"
    else
        INSTALL_DIR="${HOME}/.local/bin"
    fi
}

detect_platform() {
    RAW_OS=$(uname -s 2>/dev/null || printf 'unknown')
    RAW_ARCH=$(uname -m 2>/dev/null || printf 'unknown')

    case "$RAW_OS" in
        Linux)  OS="linux" ;;
        Darwin) OS="darwin" ;;
        MINGW*|MSYS*|CYGWIN*)
            fail "Windows native shell is not supported yet. Use WSL2 or build from source with Blood."
            ;;
        *)
            fail "Unsupported operating system: $RAW_OS"
            ;;
    esac

    case "$RAW_ARCH" in
        x86_64|amd64)  ARCH="x86_64" ;;
        aarch64|arm64) ARCH="aarch64" ;;
        *)
            fail "Unsupported CPU architecture: $RAW_ARCH"
            ;;
    esac

    TARGET="${OS}-${ARCH}"
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || fail "Required command not found: $1"
}

detect_http() {
    if command -v curl >/dev/null 2>&1; then
        HTTP_CLIENT="curl"
    elif command -v wget >/dev/null 2>&1; then
        HTTP_CLIENT="wget"
    else
        fail "Neither curl nor wget was found. Please install curl and retry."
    fi
}

http_get_text() {
    url="$1"
    if [ "$HTTP_CLIENT" = "curl" ]; then
        if [ -n "$GITHUB_TOKEN" ]; then
            curl -fsSL \
                -H "Accept: application/vnd.github+json" \
                -H "Authorization: Bearer ${GITHUB_TOKEN}" \
                -H "User-Agent: bloodsr-installer" \
                "$url"
        else
            curl -fsSL \
                -H "Accept: application/vnd.github+json" \
                -H "User-Agent: bloodsr-installer" \
                "$url"
        fi
    else
        if [ -n "$GITHUB_TOKEN" ]; then
            wget -qO- \
                --header="Accept: application/vnd.github+json" \
                --header="Authorization: Bearer ${GITHUB_TOKEN}" \
                --header="User-Agent: bloodsr-installer" \
                "$url"
        else
            wget -qO- \
                --header="Accept: application/vnd.github+json" \
                --header="User-Agent: bloodsr-installer" \
                "$url"
        fi
    fi
}

http_download() {
    url="$1"
    dest="$2"
    if [ "$HTTP_CLIENT" = "curl" ]; then
        if [ -n "$GITHUB_TOKEN" ]; then
            curl -fsSL \
                -H "Accept: application/octet-stream" \
                -H "Authorization: Bearer ${GITHUB_TOKEN}" \
                -H "User-Agent: bloodsr-installer" \
                -o "$dest" "$url"
        else
            curl -fsSL \
                -H "User-Agent: bloodsr-installer" \
                -o "$dest" "$url"
        fi
    else
        if [ -n "$GITHUB_TOKEN" ]; then
            wget -qO "$dest" \
                --header="Accept: application/octet-stream" \
                --header="Authorization: Bearer ${GITHUB_TOKEN}" \
                --header="User-Agent: bloodsr-installer" \
                "$url"
        else
            wget -qO "$dest" \
                --header="User-Agent: bloodsr-installer" \
                "$url"
        fi
    fi
}

sha256_of() {
    file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$file" | awk '{print $1}'
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "$file" | awk '{print $NF}'
    else
        printf ''
    fi
}

# ── GitHub Release Discovery (Zero jq Dependency) ────────────────────────────
fetch_release_metadata() {
    if [ "$VERSION" = "latest" ]; then
        META_URL="${API_BASE}/repos/${REPO}/releases/latest"
    else
        case "$VERSION" in
            v*) TAG_QUERY="$VERSION" ;;
            *)  TAG_QUERY="v${VERSION}" ;;
        esac
        META_URL="${API_BASE}/repos/${REPO}/releases/tags/${TAG_QUERY}"
    fi

    step "Querying release metadata (${C_TEXT}${VERSION}${C_RESET})"
    RELEASE_JSON=$(http_get_text "$META_URL" 2>/dev/null) || {
        if [ "$VERSION" = "latest" ]; then
            fail "Could not fetch latest release from ${REPO}. Is the repository public and tagged? (Or export BLOODSR_GITHUB_TOKEN for private repos.)"
        else
            fail "Release '${VERSION}' not found in ${REPO}."
        fi
    }

    RESOLVED_TAG=$(printf '%s' "$RELEASE_JSON" | tr ',' '\n' | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)
    [ -n "$RESOLVED_TAG" ] || fail "Failed to parse tag_name from GitHub release response."

    # Extract all download URLs cleanly (supports public browser_download_url & private API asset URLs)
    ASSET_URLS=$(printf '%s' "$RELEASE_JSON" | tr ',' '\n' | sed -n 's/.*"browser_download_url"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')

    # Pick best matching archive in priority order:
    # 1) bloodsr-cli-<tag>-<os>-<arch>.tar.gz
    # 2) bloodsr-<tag>-<os>-<arch>.tar.gz
    # 3) bloodsr-c-abi-<tag>.tar.gz (only on linux-x86_64 fallback)
    ARCHIVE_URL=""
    for pattern in \
        "bloodsr-cli-${RESOLVED_TAG}-${TARGET}.tar.gz" \
        "bloodsr-cli-${TARGET}.tar.gz" \
        "bloodsr-${RESOLVED_TAG}-${TARGET}.tar.gz" \
        "bloodsr-${TARGET}.tar.gz"; do
        match=$(printf '%s\n' "$ASSET_URLS" | grep "/${pattern}$" | head -n 1 || true)
        if [ -n "$match" ]; then
            ARCHIVE_URL="$match"
            ARCHIVE_NAME="$pattern"
            break
        fi
    done

    if [ -z "$ARCHIVE_URL" ] && [ "$TARGET" = "linux-x86_64" ]; then
        match=$(printf '%s\n' "$ASSET_URLS" | grep "/bloodsr-c-abi-${RESOLVED_TAG}.tar.gz$" | head -n 1 || true)
        if [ -n "$match" ]; then
            ARCHIVE_URL="$match"
            ARCHIVE_NAME="bloodsr-c-abi-${RESOLVED_TAG}.tar.gz"
        fi
    fi

    if [ -z "$ARCHIVE_URL" ]; then
        warn "No prebuilt CLI archive found for ${TARGET} in ${RESOLVED_TAG}."
        say "  ${C_MUTED}Build from source with Blood:${C_RESET}"
        say "    ${C_TEXT}git clone https://github.com/${REPO}.git && cd bloodsr${C_RESET}"
        say "    ${C_TEXT}blood build bsr_convert.main.main --release -o target/bsr_convert${C_RESET}"
        exit 1
    fi

    SUMS_URL=$(printf '%s\n' "$ASSET_URLS" | grep '/SHA256SUMS\.txt$' | head -n 1 || true)

    # For private repos with a token, browser_download_url requires the API asset endpoint
    if [ -n "$GITHUB_TOKEN" ]; then
        API_ASSET_URL=$(printf '%s' "$RELEASE_JSON" | awk -v target="$ARCHIVE_NAME" '
            BEGIN { RS="\\{"; url="" }
            index($0, "\"name\"") && index($0, "\"" target "\"") {
                if (match($0, /"url"[[:space:]]*:[[:space:]]*"[^"]*\/releases\/assets\/[0-9]+"/)) {
                    s = substr($0, RSTART, RLENGTH)
                    sub(/.*"url"[[:space:]]*:[[:space:]]*"/, "", s)
                    sub(/"$/, "", s)
                    print s
                    exit
                }
            }')
        if [ -n "$API_ASSET_URL" ]; then
            ARCHIVE_URL="$API_ASSET_URL"
        fi
        if [ -n "$SUMS_URL" ]; then
            API_SUMS_URL=$(printf '%s' "$RELEASE_JSON" | awk '
                BEGIN { RS="\\{" }
                index($0, "\"name\"") && index($0, "\"SHA256SUMS.txt\"") {
                    if (match($0, /"url"[[:space:]]*:[[:space:]]*"[^"]*\/releases\/assets\/[0-9]+"/)) {
                        s = substr($0, RSTART, RLENGTH)
                        sub(/.*"url"[[:space:]]*:[[:space:]]*"/, "", s)
                        sub(/"$/, "", s)
                        print s
                        exit
                    }
                }')
            if [ -n "$API_SUMS_URL" ]; then
                SUMS_URL="$API_SUMS_URL"
            fi
        fi
    fi
}

# ── PATH Configuration ───────────────────────────────────────────────────────
in_path() {
    case ":${PATH:-}:" in
        *":${1}:"*) return 0 ;;
        *) return 1 ;;
    esac
}

configure_path() {
    PATH_UPDATED=""
    if in_path "$INSTALL_DIR"; then
        return 0
    fi
    if [ "$NO_MODIFY_PATH" = "1" ]; then
        return 0
    fi

    SHELL_NAME=$(basename "${SHELL:-sh}")
    case "$SHELL_NAME" in
        fish)
            RC_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/bloodsr.fish"
            EXPORT_LINE="fish_add_path \"${INSTALL_DIR}\""
            ;;
        zsh)
            RC_FILE="${ZDOTDIR:-$HOME}/.zshrc"
            EXPORT_LINE="export PATH=\"${INSTALL_DIR}:\$PATH\""
            ;;
        bash)
            if [ -f "$HOME/.bashrc" ]; then
                RC_FILE="$HOME/.bashrc"
            else
                RC_FILE="$HOME/.profile"
            fi
            EXPORT_LINE="export PATH=\"${INSTALL_DIR}:\$PATH\""
            ;;
        *)
            RC_FILE="$HOME/.profile"
            EXPORT_LINE="export PATH=\"${INSTALL_DIR}:\$PATH\""
            ;;
    esac

    mkdir -p "$(dirname "$RC_FILE")" 2>/dev/null || return 0
    if [ -f "$RC_FILE" ] && grep -F "$INSTALL_DIR" "$RC_FILE" >/dev/null 2>&1; then
        return 0
    fi
    if { printf '\n# BloodSR CLI\n%s\n' "$EXPORT_LINE" >> "$RC_FILE"; } 2>/dev/null; then
        PATH_UPDATED="$RC_FILE"
    fi
}

# ── Uninstall Mode ───────────────────────────────────────────────────────────
do_uninstall() {
    print_banner
    step "Removing BloodSR CLI binaries from ${C_TEXT}${INSTALL_DIR}${C_RESET}"
    REMOVED=0
    for bin in bsr_convert bloodsr_cli bloodsr; do
        if [ -f "${INSTALL_DIR}/${bin}" ] || [ -L "${INSTALL_DIR}/${bin}" ]; then
            rm -f "${INSTALL_DIR}/${bin}"
            ok "Removed ${INSTALL_DIR}/${bin}"
            REMOVED=$((REMOVED + 1))
        fi
    done
    if [ "$REMOVED" -eq 0 ]; then
        warn "No BloodSR binaries found in ${INSTALL_DIR}"
    else
        rule
        say "  ${C_TEXT}${C_BOLD}Uninstalled${C_RESET} ${C_MUTED}(${REMOVED} file(s) removed)${C_RESET}"
        printf '\n'
    fi
    exit 0
}

# ── Main Flow ────────────────────────────────────────────────────────────────
main() {
    parse_args "$@"
    setup_colors
    resolve_install_dir

    if [ "$UNINSTALL" -eq 1 ]; then
        do_uninstall
    fi

    print_banner
    detect_platform
    detect_http
    need_cmd tar

    step "Detected platform ${C_TEXT}${TARGET}${C_RESET}"
    fetch_release_metadata
    ok "Resolved release ${C_TEXT}${C_BOLD}${RESOLVED_TAG}${C_RESET} ${C_MUTED}(${ARCHIVE_NAME})${C_RESET}"

    TMP_DIR=$(mktemp -d 2>/dev/null || mktemp -d -t bloodsr)
    trap cleanup EXIT INT TERM

    ARCHIVE_PATH="${TMP_DIR}/${ARCHIVE_NAME}"
    step "Downloading ${C_TEXT}${ARCHIVE_NAME}${C_RESET}"
    http_download "$ARCHIVE_URL" "$ARCHIVE_PATH" || fail "Failed to download ${ARCHIVE_NAME}"

    VERIFIED_SHA="skipped"
    if [ "$VERIFY_SHA" = "1" ] && [ -n "$SUMS_URL" ]; then
        SUMS_PATH="${TMP_DIR}/SHA256SUMS.txt"
        if http_download "$SUMS_URL" "$SUMS_PATH" 2>/dev/null; then
            EXPECTED=$(awk -v f="$ARCHIVE_NAME" '$2 == f || $2 == ("*" f) || $2 == ("./" f) {print $1; exit}' "$SUMS_PATH")
            ACTUAL=$(sha256_of "$ARCHIVE_PATH")
            if [ -n "$EXPECTED" ] && [ -n "$ACTUAL" ]; then
                if [ "$EXPECTED" != "$ACTUAL" ]; then
                    printf '  %sexpected:%s %s\n' "$C_MUTED" "$C_RESET" "$EXPECTED" >&2
                    printf '  %sactual:%s   %s\n' "$C_MUTED" "$C_RESET" "$ACTUAL" >&2
                    fail "SHA-256 mismatch for ${ARCHIVE_NAME}"
                fi
                VERIFIED_SHA=$(printf '%s' "$ACTUAL" | cut -c1-16)
                ok "Verified SHA-256 ${C_MUTED}${VERIFIED_SHA}…${C_RESET}"
            else
                warn "Checksum entry or local sha256 tool unavailable — continuing without verification"
            fi
        else
            warn "Could not download SHA256SUMS.txt — continuing without verification"
        fi
    fi

    EXTRACT_DIR="${TMP_DIR}/extract"
    mkdir -p "$EXTRACT_DIR" "$INSTALL_DIR"
    tar -xzf "$ARCHIVE_PATH" -C "$EXTRACT_DIR" || fail "Failed to extract ${ARCHIVE_NAME}"

    INSTALLED_BINS=""
    for bin in bsr_convert bloodsr_cli bloodsr; do
        FOUND=$(find "$EXTRACT_DIR" -type f -name "$bin" | head -n 1 || true)
        if [ -n "$FOUND" ]; then
            chmod 755 "$FOUND"
            cp "$FOUND" "${INSTALL_DIR}/${bin}.tmp.$$"
            mv -f "${INSTALL_DIR}/${bin}.tmp.$$" "${INSTALL_DIR}/${bin}"
            if [ -z "$INSTALLED_BINS" ]; then
                INSTALLED_BINS="$bin"
            else
                INSTALLED_BINS="${INSTALLED_BINS}, ${bin}"
            fi
        fi
    done

    [ -n "$INSTALLED_BINS" ] || fail "No BloodSR CLI binaries (bsr_convert / bloodsr_cli) found inside ${ARCHIVE_NAME}."
    ok "Installed ${C_TEXT}${C_BOLD}${INSTALLED_BINS}${C_RESET} ${C_MUTED}→ ${INSTALL_DIR}${C_RESET}"

    configure_path

    # Summary Card
    rule
    say ""
    say "  ${C_RED}${C_BOLD}READY${C_RESET}     ${C_TEXT}${C_BOLD}BloodSR ${RESOLVED_TAG}${C_RESET}"
    say "  ${C_MUTED}Binaries${C_RESET}  ${C_TEXT}${INSTALLED_BINS}${C_RESET}"
    say "  ${C_MUTED}Location${C_RESET}  ${C_TEXT}${INSTALL_DIR}${C_RESET}"
    say "  ${C_MUTED}SHA-256${C_RESET}   ${C_MUTED}${VERIFIED_SHA}${C_RESET}"

    if ! in_path "$INSTALL_DIR"; then
        say ""
        if [ -n "${PATH_UPDATED:-}" ]; then
            say "  ${C_WARN}!${C_RESET} Added ${C_TEXT}${INSTALL_DIR}${C_RESET} to ${C_TEXT}${PATH_UPDATED}${C_RESET}"
            say "    Restart your shell or run:"
            say "    ${C_TEXT}export PATH=\"${INSTALL_DIR}:\$PATH\"${C_RESET}"
        else
            say "  ${C_WARN}!${C_RESET} ${C_TEXT}${INSTALL_DIR}${C_RESET} is not in your PATH. Add it with:"
            say "    ${C_TEXT}export PATH=\"${INSTALL_DIR}:\$PATH\"${C_RESET}"
        fi
    fi

    say ""
    say "  ${C_MUTED}Quickstart:${C_RESET}"
    say "    ${C_TEXT}bsr_convert --inspect model.safetensors${C_RESET}"
    say "    ${C_TEXT}bsr_convert --input model.safetensors --output out.bsr --mode o8${C_RESET}"
    say ""
    rule
    say ""
}

main "$@"
