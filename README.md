# RecompDeck (`v0.0.1-dev`)

Native `ARM64 -> x86_64` static recompilation engine and **Decky Loader** plugin built exclusively for **SteamOS** on **Steam Deck (LCD)**, **Steam Deck (OLED)**, and **Steam Machine (2026)** (`-mcpu=znver2`, RADV Vulkan + SDL3 + PipeWire, direct native execution with no compatibility layer).

> [!NOTE]
> This project is in early development (`v0.0.1-dev`). End-user builds target only the three SteamOS devices listed above; recompilation runs locally on-device with full SteamOS / Gamescope performance control integration.

## Input Policy
RecompDeck does not handle keys, firmware, or decryption. It accepts only game folders that you have already extracted yourself; it does not accept container packages or network uploads.

## Target Devices
- **Steam Deck LCD (800p / 60Hz):** Native Zen 2 compilation, RADV Vulkan, live Dock transitions, Dual-LRA haptics, and Gamescope TDP/FPS control.
- **Steam Deck OLED (90Hz / HDR):** OLED panel timing, power profile tuning, and high-refresh-rate frame pacing.
- **Steam Machine (2026):** High-resolution Vulkan scaling and performance profiles for SteamOS living-room/desktop setups.

## Verified Steam Deck Capabilities (`main`)
- **Performance & Binary Footprint:** Progressed from `8.41 FPS` baseline to **`48.26 FPS` avg / `67.1 FPS` peak** (`14.9 ms` min, `0` errors, `0 svcBreak`, `rt_dim_mismatch=0`, `30/30` GPU tests OK, `0` open CodeQL alerts) on Steam Deck RADV with `libgame_multi_opt2.so` (`2.5 GB -> 570 MB`, `0` UBSan, `0` TLSGD, `-O3` O(1) lookup cache). Upgraded in PR #173 to `libgame_multi_opt3.so` (`569.7 MiB`, 8-byte `initial-exec` L1 TLS pointer with lazily allocated 1024-entry table, `recomp_call_pc` `0x265 -> 0xb4 B` frame-free tail call, `recomp_lookup_fn_slow` `4.37% -> 1.14%`).
- **Vulkan & Macro JIT:** Persistent `VkPipelineCache` (`ms_pipe` **`161.9 ms -> 1.7 ms`**), x86-64 MME Macro JIT via header-only `xbyak` (`FlushPendingMme` **`5.32% -> 1.37%`**, `ApplyMaxwellMethod` **`2.85% -> 1.14%`**), MRU RT/color/SSBO/VB/UBO cache reuse, opt-in `RECOMPDECK_ENABLE_COMPUTE=1` compute dispatch (`comp_exec#=16`, `0` errors), and PR #174 `VK_EXT_external_memory_host` zero-copy VB/IB/UBO binding across both headless and windowed paths (`95.1%` hit rate / `56.5M` hits, `fl=2` across `3,900` frames, `memcpyFast -37%`, `host_present#5580` in `123.3s` untraced).
- **SteamOS Hardware & UX Integration:**
  - Live Dual-LRA HD Haptics (Neptune `hidraw`, DualSense `hidraw`, and SDL3 rumble fallback).
  - Live SDL3 motion/gyro (`SDL_SENSOR_ACCEL` / `SDL_SENSOR_GYRO` -> `npad[8]` `SixAxisSensorState` LIFO).
  - Live docked `800p <-> 1080p` detection (`/sys/class/drm` HDMI/DP + `RECOMPDECK_FORCE_DOCKED=0|1`) with dynamic `appletOE` `OperationModeChanged` / `PerformanceModeChanged` notifications and built-in P2 demotion.
  - Rate-limited 1 Hz SteamOS live telemetry (`APU W | °C | Bat% | GPU/CPU MHz`) gated under Developer Mode in the Decky drawer.
  - Decky launcher auto-discovery (`libgame_multi_opt3.so` -> `libgame_multi_opt2.so` -> `libgame_multi_opt.so` -> `libgame_multi.so` -> `libgame.so`), spawn-failure recovery, `DATA_ROOT` / `patch_script.bin` `chown_deck()`, and React 18 / TypeScript 5 Dependabot major-bump pins.
- **Storage, Audio & Font Services:** Crash-safe save flush (`hle_fs_flush_all` + `atomic_save_commit_all` + async-signal-safe `SIGTERM`/`SIGINT`/window-close wakeup with `errno` preservation), `pl:u` SteamOS TTF font loader, `audren` mix routing / BufferMixer / Biquad / Delay DSP with NaN-safe sink clamping, end-to-end DLC enumeration & mounting (`aoc:u` + `OpenDataStorageByDataId` `202u`), and `RECOMPDECK_PATCH_ROMFS_DIR` read-only patch RomFS overlay.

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
npm test  # UI behaviour tests (vitest + jsdom) in tests/ui/
cd recompforge && cargo test
```
