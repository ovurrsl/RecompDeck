#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZIP_PATH="${REPO_ROOT}/build/RecompDeck-v0.0.1.zip"
PLUGIN_DIR="${HOME}/homebrew/plugins/RecompDeck"
REBUILD=0

if [[ "${1:-}" == "--rebuild" ]]; then
  REBUILD=1
fi

if [[ "${REBUILD}" -eq 1 || ! -f "${ZIP_PATH}" ]]; then
  echo "[install] Building Decky plugin package..."
  (cd "${REPO_ROOT}" && python3 scripts/package_decky_plugin.py)
fi

if [[ ! -f "${ZIP_PATH}" ]]; then
  echo "[install] Missing plugin archive: ${ZIP_PATH}" >&2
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
