# Architecture Decisions and Open Research Topics

## A. Architecture Decisions

### Decided

1. **Lifter strategy — [Decided: Python Lifter]:**
   We chose to expand the Python lifter (`py_modules/a64_lifter.py`, 4,485 lines) rather than porting an external open-source C++ recompiler framework to Linux. Writing a new C++ lifter from scratch would take months, whereas the Python pipeline enables rapid instruction coverage, relocation handling, and incremental C99 patching.

2. **GPU backend — [Decided: Embedded `edenvk`]:**
   We embedded the `edenvk` GPU stack (`native_runner/gpu_edenvk/`, `native_runner/third_party/shader_recompiler`, `native_runner/third_party/sirit`) instead of implementing a Maxwell/NVN-to-Vulkan translation and SPIR-V compiler from scratch.

3. **Windowing and input (SDL3) — [Decided: Runtime `dlopen` Loading]:**
   Rather than linking `native_runner` against SDL3 at compile time or writing raw Wayland/Gamescope windowing from scratch, `native_runner/gpu_edenvk/gpu_edenvk.c` loads `libSDL3.so.0` dynamically at runtime via `dlopen` (`pfn_SDL_*` function pointers). This preserves zero compile-time SDL3 linkage while providing window, Vulkan surface, and gamepad input support on SteamOS.

### Open Decisions

4. **Google Drive OAuth (`py_modules/cloud_drive.py`):**
   Device Flow with the `drive.file` scope is implemented, but credential provisioning remains open: embedding a client secret in the plugin is insecure, so we need to decide whether users provide their own OAuth client credentials or authenticate through an external PKCE/device-flow proxy.

5. **Plugin zip size vs. bundled toolchain (`scripts/package_decky_plugin.py`, `py_modules/toolchain_bootstrap.py`):**
   The Decky plugin zip stays under `10 MB` (shipping the native runner binary at `bin/deck-recomp-runner`), while portable `zig` (~80 MB) is downloaded and verified on first launch. The pinned Zig release URL/version and canonical SHA-256 verification source still need to be finalized.

6. **Target accuracy benchmark:**
   We need to designate the canonical initial verification target (starting with minimal NRO/homebrew executables before graduating to full-title soak tests).

7. **Open system font & PUA glyphs (`assets/open_sysdata/pua_glyph_map.json`, `native_runner/src/open_sysdata.c`):**
   Selecting the bundled/fallback Latin and CJK font family (e.g., Noto) and completing custom PUA button/icon glyph coverage remain open.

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

7. **HLE service surface:**
   Core HLE modules (`fs`, `hid`, `audio`, `vi`, `nvdrv`, `am`, `sys`, `media`) live under `native_runner/src/hle/`; priority coverage for remaining network/account/local-wireless services (`nifm`, `ldn`, `account`) needs mapping against target workloads.

8. **SteamOS hardware paths:**
   Neptune/DualSense `hidraw` packet formats, RADV/Mesa VA-API H.264/VP9 hardware decode (`native_runner/src/nvdec_vaapi.c`), and Gamescope refresh/FPS cap IPC (`src/SimpleGameDrawer.tsx`, `main.py`) require live verification across **Steam Deck LCD**, **Steam Deck OLED**, and **Steam Machine (2026)**.

9. **Decky API integration:**
   `plugin.json` metadata, `@decky/api` `call`/event handling, and current `SteamClient.Apps.AddShortcut` signatures need end-to-end validation on live SteamOS / Decky Loader builds.

10. **Suspend/resume handling (`PrepareForSleep`):**
    Evaluating whether to replace `dbus-monitor` with `jeepney`/`dbus-next` or a `systemd-logind` sleep inhibitor.

11. **Real-device performance measurement:**
    All frame-rate, thermal, and incremental-update-time targets require systematic benchmarking on physical SteamOS hardware.

## C. Historical Fix Note
- An early `STP`/`LDP` instruction mask bug caused instructions to fall through as unhandled comments; this was fixed and covered by regression tests rejecting unhandled instruction output.
