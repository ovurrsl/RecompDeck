# Architecture Decisions and Open Research Topics

## A. Architecture Decisions

### Decided

1. **Lifter strategy — [Decided: Python Lifter]:**
   We chose to expand the Python lifter (`py_modules/a64_lifter.py`, 4,485 lines) rather than porting an external open-source C++ recompiler framework to Linux. Writing a new C++ lifter from scratch would take months, whereas the Python pipeline enables rapid instruction coverage, relocation handling, and incremental C99 patching.

2. **GPU backend — [Decided: Embedded `edenvk`]:**
   We embedded the `edenvk` GPU stack (`native_runner/gpu_edenvk/`, `native_runner/third_party/shader_recompiler`, `native_runner/third_party/sirit`) instead of implementing a Maxwell/NVN-to-Vulkan translation and SPIR-V compiler from scratch.

3. **Windowing and input (SDL3) — [Decided: Runtime `dlopen` Loading]:**
   Rather than linking `native_runner` against SDL3 at compile time or writing raw Wayland/Gamescope windowing from scratch, `native_runner/gpu_edenvk/gpu_edenvk.c` loads `libSDL3.so.0` dynamically at runtime via `dlopen` (`pfn_SDL_*` function pointers). This preserves zero compile-time SDL3 linkage while providing window, Vulkan surface, gamepad, rumble fallback, and `SDL_SENSOR_ACCEL`/`SDL_SENSOR_GYRO` motion support on SteamOS.

4. **Maxwell MME macro execution & shader cache — [Decided: `xbyak` x86-64 JIT + Persistent `VkPipelineCache`]:**
   Header-only `xbyak` (`native_runner/third_party/xbyak/`) compiles Maxwell MME macros directly to x86-64 machine code (`FlushPendingMme` `5.32% -> 1.37%`, `ApplyMaxwellMethod` `2.85% -> 1.14%`), with clean interpreter fallback and `RECOMPDECK_MME_JIT=0` override. `VkPipelineCache` persists atomically to `RECOMPDECK_DATA_DIR/vk_pipeline_cache.bin`, reducing `ms_pipe` from `161.9 ms` to `1.7 ms`.

5. **Open system font loading (`pl:u`) — [Completed for Base TTF]:**
   `hle_populate_pl_shm` now loads installed SteamOS/Linux TTF fonts (or `RECOMPDECK_SHARED_FONT_PATH`) with `sfnt` validation and `HLE_PL_SHMEM_SIZE` bounds checking, falling back cleanly to the minimal `HLE_PL_FONT_SIZE` stub on CI/Windows. Custom PUA controller/button glyph coverage remains open.

### Open Decisions

6. **Google Drive OAuth (`py_modules/cloud_drive.py`):**
   Device Flow with the `drive.file` scope is implemented, but credential provisioning remains open: embedding a client secret in the plugin is insecure, so we need to decide whether users provide their own OAuth client credentials or authenticate through an external PKCE/device-flow proxy.

7. **Plugin zip size vs. bundled toolchain (`scripts/package_decky_plugin.py`, `py_modules/toolchain_bootstrap.py`):**
   The Decky plugin zip stays under `10 MB` (shipping the native runner binary at `bin/deck-recomp-runner`), while portable `zig` (~80 MB) is downloaded and verified on first launch. The pinned Zig release URL/version and canonical SHA-256 verification source still need to be finalized.

8. **Target accuracy benchmark:**
   We need to designate the canonical initial verification target (starting with minimal NRO/homebrew executables before graduating to full-title soak tests).

## B. Open Research & Engineering Follow-Ups

> [!NOTE]
> The items below capture ongoing research and verification work; remaining open gaps are intended to be tracked in dedicated GitHub issues.

1. **LTO memory footprint:**
   Measure peak RAM usage during `-flto=thin` linking of a single `libgame.so` with 200,000+ functions on SteamOS (16 GB system RAM, `< 2.5 GB` target peak). `py_modules/compiler_pipeline.py` currently gates LTO via `lto_allowed` based on chunk count; hardware profiling is still needed.

2. **NSO loading and dynamic relocations:**
   Loading `.rodata`/`.data`/`.bss` alongside `.text`, `MOD0` parsing, and dynamic/`RELR` relocations have initial implementations in `py_modules/nso_rtld.py` and continue to be hardened across multi-module binaries.

3. **A64 instruction class coverage:**
   Logical immediates, bitfields (`UBFM`/`SBFM`/`LSL`/`UXTB`), extend-register, `LDR` literal, pre/post-index and register-offset `LDR`/`STR`, `LDXR`/`STXR`/`CAS` atomics, NEON/FP, `BR`/`BLR`, `MRS` (`CNTPCT`, `TPIDR`), and `SVC` ABI handling are actively implemented in `py_modules/a64_lifter.py`, with full edge-case and SIMD optimization parity ongoing.

4. **Indirect branches and jump tables:**
   Static jump-table recovery and `.eh_frame` analysis are implemented (`tests/test_jumptable_lifter.py`, `tests/test_eh_frame_jumptable.py`); arbitrary unrecovered `BR`/`BLR` targets still require fallback runtime dispatch hardening.

5. **Function boundary discovery:**
   Simple splitting on `RET` misclassifies multi-exit and tail-call functions. Entry-point + `BL` target + unwind/symbol table discovery continues to be refined.

6. **Guest virtual memory model:**
   Modulo arena wrapping (`% arena_size`) does not faithfully model `0x7100000000`-based virtual addresses. Fixed virtual arena mapping (`guest_base` + dedicated code/heap/stack/TLS regions in `native_runner/src/uma_memory.c`) needs full end-to-end verification.

7. **HLE service surface — [Partially Completed]:**
   Core HLE modules (`fs`, `hid`, `audio`, `vi`, `nvdrv`, `am`, `sys`, `media`) live under `native_runner/src/hle/`. Completed milestones include crash-safe save flush (`hle_fs_flush_all` + `atomic_save_commit_all`), `RECOMPDECK_PATCH_ROMFS_DIR` overlay (`OpenPatchDataStorageByCurrentProcess`), `audren` mix/biquad/delay DSP + safe clamping, live `appletOE` docked mode transitions (`OperationModeChanged`/`PerformanceModeChanged`), and `pl:u` SteamOS TTF font loading. Priority coverage for remaining network/account/local-wireless services (`nifm`, `ldn`, `account`) and DLC enumeration continues to evolve.

8. **SteamOS hardware paths — [Live Verified on Steam Deck]:**
   Live Dual-LRA haptics (Neptune/DualSense `hidraw` + SDL3 rumble fallback), live SDL3 gyro/accel (`SixAxisSensorState`), live DRM HDMI/DP docked `800p <-> 1080p` switching, and 1 Hz Developer-gated telemetry (`W | °C | Bat% | MHz`) are implemented and verified on Steam Deck hardware. RADV/Mesa VA-API H.264/VP9 hardware decode (`native_runner/src/nvdec_vaapi.c`) and **Steam Machine (2026)** hardware validation remain open.

9. **Decky API integration:**
   `plugin.json` metadata, `@decky/api` `call`/event handling, and current `SteamClient.Apps.AddShortcut` signatures need end-to-end validation on live SteamOS / Decky Loader builds.

10. **Suspend/resume handling (`PrepareForSleep`):**
    Evaluating whether to replace `dbus-monitor` with `jeepney`/`dbus-next` or a `systemd-logind` sleep inhibitor.

11. **Real-device performance measurement — [Initial Baseline Completed]:**
    Real Steam Deck RADV benchmarks reached **`40.83 FPS` steady / `57.69 FPS` peak** (`24.35 ms` median, up from `8.41 FPS`) with `libgame_multi_opt2.so` (`570 MB`, down from `2.5 GB`), persistent `VkPipelineCache` (`ms_pipe` `161.9 -> 1.7 ms`), and `xbyak` MME Macro JIT (`FlushPendingMme` `5.32% -> 1.37%`). Ongoing profiling targets locked `60 FPS` and thermal/battery tuning across all three SteamOS devices.

## C. Historical Fix Note
- An early `STP`/`LDP` instruction mask bug caused instructions to fall through as unhandled comments; this was fixed and covered by regression tests rejecting unhandled instruction output.
