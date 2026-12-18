# RecompDeck (`v0.0.1-dev`)

Native ARM64-to-x86_64 static recompilation engine & Decky Loader plugin built **exclusively for SteamOS** — **Steam Deck (LCD)**, **Steam Deck (OLED)**, and **Steam Machine (2026)** (`-mcpu=znver2` / native `-O3`, RADV Vulkan + SDL3 + PipeWire, zero compatibility-layer translation overhead).

> [!NOTE]
> Active early development (`v0.0.1-dev`): Windows support is **not** shipped; recompilation and production builds run directly on the target Valve hardware, with full integration for SteamOS / Gamescope Quick Access performance controls. Current focus is full 3D rendering, live input, and audio stability before finalizing per-device graphics/FSR profiles.

## Target Devices (SteamOS Exclusive)
- **Steam Deck LCD (60Hz / 800p)**: Zen 2 native compilation (`x86_64-linux-gnu.2.35`, `-fno-plt -Wl,-Bsymbolic -flto=thin`), RADV Vulkan, Decky Loader Quick Access & Studio UI, live 800p/1080p Dock transitions, Dual-LRA haptics, PipeWire audio, and Gamescope performance/TDP/FPS integration.
- **Steam Deck OLED (90Hz / HDR)**: Tailored for 90Hz panel timing, OLED power envelope, and SteamOS Gamescope frame pacing & performance overlay controls.
- **Steam Machine (2026)**: Designed for native SteamOS living-room deployment with high-resolution RADV Vulkan swapchain scaling and desktop-class quality/performance profiles.

## Architecture & Directory Layout
- **Decky Dual-Mode UI & Orchestrator**:
  - `plugin.json`, `package.json`, `rollup.config.js`, `tsconfig.json`, `main.py`
  - `src/index.tsx`, `src/StudioPage.tsx`, `src/SimpleGameDrawer.tsx`, `src/DevTelemetryDrawer.tsx`
- **Native Runner (`native_runner/`)**:
  - `include/recomp_host_api.h`: Frozen C ABI v1 (`RecompHostAPI_v1`, `recomp_module_entry`).
  - `src/main.c`: `dlopen` loader, non-zero `guest_base`, RADV Vulkan enforcement, `epoll` IPC (`/tmp/deck-recomp.sock`).
  - `src/blackbox_shm.{h,c}`: 4 MB `/dev/shm/recomp_blackbox.bin` 64-byte cache-aligned binary ring buffer (`__rdtsc()`).
  - `src/dual_unwinder.{h,c}`: `.recomp_pcs` binary-search host-to-ARM64 unwinder + TLS `X0–X30`/`SP`/`NZCV` async-signal-safe crash handler.
  - `src/atomic_save.{h,c}`: Journaled `save_staging/` -> `CommitSaveData` atomic `rename()` + `fsync()`.
  - `src/open_sysdata.{h,c}` & `assets/open_sysdata/`: Firmware-free `U+E000–U+E0FF` PUA controller glyph resolver & open fallback `nn::mii` geometry.
  - `src/nvdec_vaapi.{h,c}`: AMD RDNA2 `radeonsi` VA-API -> DMA-BUF hardware video decode bridge.
  - `src/uma_memory.{h,c}`: Steam Deck 16 GB LPDDR5 UMA `/proc/meminfo` pressure detector, `MADV_DONTNEED` guest page release, and `malloc_trim`.
  - `src/hle_kernel.{h,c}`: Horizon OS SVC dispatcher behind `RecompHostAPI_v1.svc_dispatch` (SetHeapSize/QueryMemory/ExitProcess/Sleep/ConnectNamedPort/GetInfo etc., `sm:`/`hid`/`vi:`/`fsp-srv`/`audout:u` handle lookup); Mode 2 spoof table in `main.c` takes precedence.
  - `gpu_edenvk/gpu_edenvk.{h,c}`: 4-thread Zen 2 async shader cap, DRS lock, FSR 3.1 Frame Gen, 64-bit XXH texture hash, Mode 1 `>8ms` stutter counter, Mode 3 `mprotect(PROT_NONE)` guard & RenderDoc probe.
  - `deck_hw/`: `lra_haptics.{h,c}` (Valve Neptune `0x8F` Hidraw + DualSense `0x02` USB reports), `dock_monitor.{h,c}`, `deck_input.{h,c}` (16:10 touch, SixAxisSensor raw IMU + L4/R4 shake, PipeWire `nn::audio::AudioIn`), `virtual_clock.{h,c}`, `swkbd_osk.{h,c}`.
- **Python Subsystems (`py_modules/`)**:
  - `nsp_vfs.py` & `a64_lifter.py`: Zero-unpacking `PFS0`/`XCI`/`NSO0` virtual filesystem (`VirtualRomFsOverlay`) and ARM64 A64-to-C99 instruction lifter.
  - `compiler_pipeline.py`: End-to-end `build_title_package_to_libgame`, 2,000-fn chunked builder, `-fno-plt -Wl,-Bsymbolic`, `libgame.prev.so` rollback backup, `.recomp_pcs` emitter.
  - `toolchain_bootstrap.py` & `profile_sdk.py`: First-launch SHA-256 verified portable `zig` + `deck-recomp-runner` (`.prev` engine rollback) installer, RecompLauncher-SDK `profile.json`, SHA-256 dump verification, cover art staging, and Achievements tracker.
  - `auto_discovery.py`: Zero-setup EmuDeck / Yuzu / Ryujinx / Eden `prod.keys`, ROM, and NAND save scanner.
  - `diagnostics.py`: `/dev/shm` post-mortem harvester, Mode 1 stub ranking, Mode 2 `:8485` Live Console & HLE Service Spoofer, Mode 3 `.jsonl.zst` export, PII sanitizer, 50 MB FIFO cap.
  - `cloud_drive.py`, `lan_archive.py`, `zst_archive.py`: Zero-desktop Gaming Mode SVG QR OAuth2 Device Flow, 5-slot `.tar.zst` save + `profile.json` + `.foz` shader sync, `:8484` Web Dropzone, SHA-256 LAN Cold Storage.
  - `ldn_discovery.py`, `patch_loader.py`: Async `nn::ldn` UDP LAN room discovery + Rustendo/P2P room codes (strict Nextendo block), runtime `.pchtxt` and `.ips`/`IPS32` mod loader.
- **Rust Headless PC Companion (`recompforge/`)**:
  - `Cargo.toml`, `src/lib.rs`, `src/main.rs` (Rust ARM64-to-C lifter, zero-unpacking `PFS0`/`NSO0` parser, `.recomp_pcs` writer, `_deckrecomp._tcp.local.` mDNS PTR builder, `:8484` LAN package streamer, strict PC game execution block).
- **Antigravity Skills & Documentation**:
  - `.agent/skills/{recomp-abi-and-zig,decky-dual-mode-ux,blackbox-telemetry,steamos-hardware-integration}/SKILL.md`
  - `docs/ARCHITECTURE_TR.md`, `docs/DECISIONS_AND_RESEARCH_TR.md`, `NOTICE.txt`

## Running Verification Suite
```bash
python3 -m unittest discover -s tests -v
cd recompforge && cargo test
```
