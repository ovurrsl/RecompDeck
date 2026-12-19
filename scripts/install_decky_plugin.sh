#!/usr/bin/env bash
set -euo pipefail

# Install the RecompDeck Decky plugin from this tree.
# By default the zip is rebuilt first, so the installed plugin always matches
# the tree. With --no-rebuild an existing zip is used only after it passes
# verification (package.json version, SHA256SUMS and file hashes vs the tree).
# Extra arguments after the options are passed to the packager on rebuild
# (for example --allow-no-runner).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PACKAGER="${REPO_ROOT}/scripts/package_decky_plugin.py"
PLUGIN_DIR="${HOME}/homebrew/plugins/RecompDeck"
REBUILD=1
PACKAGER_ARGS=()

for arg in "$@"; do
  case "${arg}" in
    --rebuild) REBUILD=1 ;;
    --no-rebuild) REBUILD=0 ;;
    *) PACKAGER_ARGS+=("${arg}") ;;
  esac
done

# Version and zip name come from package.json via the packager (single source).
ZIP_PATH="$(cd "${REPO_ROOT}" && python3 "${PACKAGER}" --print-zip-path)"

if [[ "${REBUILD}" -eq 1 ]]; then
  echo "[install] Building Decky plugin package..."
  (cd "${REPO_ROOT}" && python3 "${PACKAGER}" ${PACKAGER_ARGS[@]+"${PACKAGER_ARGS[@]}"})
fi

if [[ ! -f "${ZIP_PATH}" ]]; then
  echo "[install] Missing plugin archive: ${ZIP_PATH}" >&2
  exit 1
fi

if ! (cd "${REPO_ROOT}" && python3 "${PACKAGER}" --verify "${ZIP_PATH}"); then
  echo "[install] Refusing to install ${ZIP_PATH}: it does not match this tree (rerun without --no-rebuild)" >&2
  exit 1
fi

echo "[install] Installing ${ZIP_PATH} into ${PLUGIN_DIR}..."
sudo rm -rf "${PLUGIN_DIR}"
sudo unzip -oq "${ZIP_PATH}" -d "${HOME}/homebrew/plugins/"
sudo chown -R root:root "${PLUGIN_DIR}"
sudo systemctl restart plugin_loader.service
sleep 2

echo "[install] Service state: $(systemctl is-active plugin_loader.service || true)"
journalctl -u plugin_loader.service -n 30 --no-pager | grep -i -E "recompdeck|error|traceback|loaded" || true
