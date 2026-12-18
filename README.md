# RecompDeck (`v0.0.1-dev`)

Native `ARM64 -> x86_64` static recompilation engine and **Decky Loader** plugin built exclusively for **SteamOS** on **Steam Deck (LCD)**, **Steam Deck (OLED)**, and **Steam Machine (2026)** (`-mcpu=znver2`, RADV Vulkan + SDL3 + PipeWire, direct native execution with no compatibility layer).

> [!NOTE]
> This project is in early development (`v0.0.1-dev`). End-user builds target only the three SteamOS devices listed above; recompilation runs locally on-device with full SteamOS / Gamescope performance control integration.

## Target Devices
- **Steam Deck LCD (800p / 60Hz):** Native Zen 2 compilation, RADV Vulkan, live Dock transitions, Dual-LRA haptics, and Gamescope TDP/FPS control.
- **Steam Deck OLED (90Hz / HDR):** OLED panel timing, power profile tuning, and high-refresh-rate frame pacing.
- **Steam Machine (2026):** High-resolution Vulkan scaling and performance profiles for SteamOS living-room/desktop setups.

## Repository Layout
- `native_runner/` — Native C/C++ runtime, Vulkan GPU executor (`gpu_edenvk/`), hardware layer (`deck_hw/`), and OS service bridges (`src/hle/`).
- `py_modules/` — ARM64-to-C99 lifter, virtual filesystem (`PFS0`/`NSO0`), build pipeline, and Decky backend helpers.
- `src/` & `main.py` — Decky Loader UI (Simple Console Menu / Developer Mode) and Python plugin bridge.
- `recompforge/` — Rust helper tool for fast offline analysis and packaging.
- `docs/` — Architecture, language, and technical decision documentation.
- `tests/` — Unit and integration verification suite.

## Verification Tests
```bash
python3 -m unittest discover -s tests -v
cd recompforge && cargo test
```
