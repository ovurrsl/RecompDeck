#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Steam Deck one-shot build & verification script.
set -euo pipefail

export PATH="$HOME/bin:$HOME/zig:$PATH"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "[1/3] Building deck-recomp-runner..."
make -C native_runner -j"$(nproc)"

echo "[2/3] Running unit test suite..."
python3 -m unittest discover -s tests

echo "[3/3] Packaging Decky plugin..."
python3 scripts/package_decky_plugin.py
echo "Done."
