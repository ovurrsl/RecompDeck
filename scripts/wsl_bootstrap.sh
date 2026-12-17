#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Idempotent Ubuntu/Debian WSL2 setup script: installs build/runtime dependencies,
# sets up portable Zig toolchain + PATH shims, and compiles deck-recomp-runner.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZIG_VERSION="${ZIG_VERSION:-0.14.1}"
ZIG_DIR="${ZIG_DIR:-$HOME/zig}"
BIN_DIR="${BIN_DIR:-$HOME/bin}"
SKIP_APT=0
SKIP_BUILD=0

usage() {
  cat <<'EOF'
Usage: scripts/wsl_bootstrap.sh [options]

Options:
  --skip-apt            Skip apt-get dependency installation
  --skip-build          Skip compiling native_runner/deck-recomp-runner
  --zig-version <ver>   Zig version to install if missing (default: 0.14.1)
  --zig-dir <dir>       Zig install directory (default: $HOME/zig)
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-apt)
      SKIP_APT=1
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --zig-version)
      [[ $# -ge 2 ]] || { echo "error: --zig-version requires a value" >&2; exit 2; }
      ZIG_VERSION="$2"
      shift 2
      ;;
    --zig-dir)
      [[ $# -ge 2 ]] || { echo "error: --zig-dir requires a value" >&2; exit 2; }
      ZIG_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

log() {
  printf '[wsl-bootstrap] %s\n' "$*"
}

install_apt_deps() {
  if ! command -v apt-get >/dev/null 2>&1; then
    echo "error: apt-get not found; this script targets Ubuntu/Debian WSL2" >&2
    exit 1
  fi

  local sudo_cmd=""
  if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    if command -v sudo >/dev/null 2>&1; then
      sudo_cmd="sudo"
    else
      echo "error: root privileges or sudo required to install apt packages" >&2
      exit 1
    fi
  fi

  local pkgs=(
    build-essential
    binutils
    python3
    python3-capstone
    libvulkan1
    mesa-vulkan-drivers
    vulkan-tools
    libopus0
    pipewire-pulse
    curl
    xz-utils
    ca-certificates
  )

  log "Updating apt index and installing base build/runtime packages..."
  DEBIAN_FRONTEND=noninteractive $sudo_cmd apt-get update -y
  DEBIAN_FRONTEND=noninteractive $sudo_cmd apt-get install -y "${pkgs[@]}"

  # Ubuntu 24.04 lacks libsdl3-dev in default apt repos, while newer releases provide it.
  # native_runner loads libSDL3.so.0 via dlopen at runtime so headers are optional.
  if apt-cache show libsdl3-dev >/dev/null 2>&1; then
    log "Installing libsdl3-dev..."
    DEBIAN_FRONTEND=noninteractive $sudo_cmd apt-get install -y libsdl3-dev
  elif apt-cache show libsdl3-0 >/dev/null 2>&1; then
    log "Installing libsdl3-0..."
    DEBIAN_FRONTEND=noninteractive $sudo_cmd apt-get install -y libsdl3-0
  elif apt-cache show libsdl2-dev >/dev/null 2>&1; then
    log "libsdl3-dev not in apt cache; installing libsdl2-dev as compat dependency..."
    DEBIAN_FRONTEND=noninteractive $sudo_cmd apt-get install -y libsdl2-dev
  fi

  if ! ldconfig -p 2>/dev/null | grep -q 'libSDL3\.so\.0'; then
    if [[ ! -e /usr/local/lib/libSDL3.so.0 ]]; then
      log "note: libSDL3.so.0 not detected in ldconfig; headless mode works, or install SDL3 for windowed WSLg output."
    fi
  fi

  python3 -c "import capstone" >/dev/null 2>&1 || {
    echo "error: python3-capstone import check failed" >&2
    exit 1
  }
}

_WSL_TMP_TAR=""
cleanup_tmp() {
  if [[ -n "${_WSL_TMP_TAR:-}" ]]; then
    rm -f "$_WSL_TMP_TAR"
  fi
}
trap cleanup_tmp EXIT

install_zig_toolchain() {
  local arch
  arch="$(uname -m)"
  if [[ "$arch" != "x86_64" ]]; then
    echo "error: unsupported architecture '$arch' (expected x86_64)" >&2
    exit 1
  fi

  if [[ ! -x "$ZIG_DIR/zig" ]]; then
    local url_primary="https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz"
    local url_legacy="https://ziglang.org/download/${ZIG_VERSION}/zig-linux-x86_64-${ZIG_VERSION}.tar.xz"
    _WSL_TMP_TAR="$(mktemp /tmp/zig-XXXXXX.tar.xz)"

    log "Downloading Zig ${ZIG_VERSION} to ${ZIG_DIR}..."
    if ! curl -fsSL "$url_primary" -o "$_WSL_TMP_TAR"; then
      log "Primary URL unavailable, trying legacy archive naming..."
      curl -fsSL "$url_legacy" -o "$_WSL_TMP_TAR"
    fi

    mkdir -p "$ZIG_DIR"
    tar -xJf "$_WSL_TMP_TAR" --strip-components=1 -C "$ZIG_DIR"
    chmod +x "$ZIG_DIR/zig"
    rm -f "$_WSL_TMP_TAR"
    _WSL_TMP_TAR=""
  else
    log "Zig already installed at $ZIG_DIR/zig ($("$ZIG_DIR/zig" version))"
  fi

  mkdir -p "$BIN_DIR"
  ln -sfn "$ZIG_DIR/zig" "$BIN_DIR/zig"

  write_cc_shim() {
    local shim_path="$1"
    local subcmd="$2"
    cat >"$shim_path" <<EOF
#!/usr/bin/env bash
set -euo pipefail
has_target=0
for arg in "\$@"; do
  case "\$arg" in
    -target|--target|--target=*) has_target=1; break ;;
  esac
done
if [[ "\$has_target" -eq 0 ]]; then
  exec "$ZIG_DIR/zig" $subcmd -target x86_64-linux-gnu "\$@"
else
  exec "$ZIG_DIR/zig" $subcmd "\$@"
fi
EOF
    chmod +x "$shim_path"
  }

  write_cc_shim "$BIN_DIR/gcc" "cc"
  write_cc_shim "$BIN_DIR/g++" "c++"
  write_cc_shim "$BIN_DIR/clang" "cc"
  write_cc_shim "$BIN_DIR/clang++" "c++"

  export PATH="$BIN_DIR:$PATH"
  log "Toolchain shims ready in $BIN_DIR (zig: $("$BIN_DIR/zig" version))"
}

build_native_runner() {
  local jobs
  jobs="$(nproc 2>/dev/null || echo 4)"
  local zig_bin="$ZIG_DIR/zig"
  if [[ ! -x "$zig_bin" ]]; then
    zig_bin="$(command -v zig || true)"
  fi

  log "Building native_runner/deck-recomp-runner with -j${jobs}..."
  if [[ -n "$zig_bin" && -x "$zig_bin" ]]; then
    make -C "$REPO_DIR/native_runner" \
      CC="$zig_bin cc -target x86_64-linux-gnu" \
      CXX="$zig_bin c++ -target x86_64-linux-gnu" \
      -j"$jobs"
  else
    make -C "$REPO_DIR/native_runner" -j"$jobs"
  fi

  if [[ ! -x "$REPO_DIR/native_runner/deck-recomp-runner" ]]; then
    echo "error: build succeeded but deck-recomp-runner binary is missing" >&2
    exit 1
  fi
  log "Built $REPO_DIR/native_runner/deck-recomp-runner"
}

if [[ "$SKIP_APT" -eq 0 ]]; then
  install_apt_deps
else
  log "Skipping apt-get installation (--skip-apt)"
fi

install_zig_toolchain

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  build_native_runner
else
  log "Skipping native_runner build (--skip-build)"
fi

log "Environment check:"
log "  DISPLAY=${DISPLAY:-<unset>}"
log "  WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-<unset>}"
if [[ -d /usr/share/vulkan/icd.d ]]; then
  log "  Vulkan ICDs: $(ls -1 /usr/share/vulkan/icd.d/*.json 2>/dev/null | tr '\n' ' ' || true)"
fi
log "Done. Ensure PATH includes \$HOME/bin (export PATH=\"\$HOME/bin:\$PATH\")."
