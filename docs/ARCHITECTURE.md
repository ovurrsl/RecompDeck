# RecompDeck — Unified Architecture, Telemetry, and Module Map (v2.0)

This document summarizes RecompDeck's core architectural invariants, SteamOS hardware/Dock/cloud/LAN layers, `/dev/shm` binary blackbox telemetry, and module layout across the repository.

## 1. Core Architectural Rules
- **100% Native Linux ELF**: No compatibility layers or Windows executables for end-user execution. Targets SteamOS on **Steam Deck (LCD)**, **Steam Deck (OLED)**, and **Steam Machine (2026)** using `zig cc -target x86_64-linux-gnu.2.35 -mcpu=znver2 -O3 -fno-plt -fPIC -shared -Wl,-Bsymbolic` (with optional `-flto=thin` gated by chunk count).
- **Single `libgame.so` + Chunked Object Cache**: Chunked `.o` object cache (`cache/build_chunks/<TitleID>/`), `libgame.prev.so` rollback snapshot, and zero-recompile data-only DLC mounting.
- **Frozen C ABI (`recomp_host_api.h`)**: `RecompHostAPI_v1` contract between generated `libgame.so` and `deck-recomp-runner --run <TitleID>`.
- **Stock SteamOS Purity**: No `sudo` or `vm.mmap_min_addr=0` required (`guest_base` virtual memory arena in `native_runner/src/uma_memory.c`).

## 2. Module Map
- **Decky UI & Backend**: `plugin.json`, `package.json`, `rollup.config.js`, `src/{index.tsx,StudioPage.tsx,SimpleGameDrawer.tsx,DevTelemetryDrawer.tsx}`, `main.py`
- **Native Runner, HLE & Hardware**:
  - ABI & Core Runtime: `native_runner/include/recomp_host_api.h`, `native_runner/src/{main.c,blackbox_shm.c,dual_unwinder.c,atomic_save.c,open_sysdata.c,nvdec_vaapi.c,uma_memory.c,hle_kernel.c}`
  - HLE Services: `native_runner/src/hle/{hle_mem.c,hle_svc_am.c,hle_svc_fs.c,hle_svc_media.c,hle_svc_nvdrv.c,hle_svc_sys.c,hle_svc_vi.c}`
  - GPU Stack (`edenvk`): `native_runner/gpu_edenvk/{gpu_edenvk.c,edenvk_vma_sirit.cpp,edenvk_maxwell_recomp.cpp,edenvk_maxwell_gpu.cpp}`
  - SteamOS Hardware Layer: `native_runner/deck_hw/{lra_haptics.c,dock_monitor.c,deck_input.c,deck_audio_out.c,virtual_clock.c,swkbd_osk.c}`
- **Python Lifter, Pipeline & Tools**: `py_modules/{a64_lifter.py,compiler_pipeline.py,nro_loader.py,nso_rtld.py,nsp_vfs.py,auto_discovery.py,diagnostics.py,cloud_drive.py,lan_archive.py,ldn_discovery.py,patch_loader.py,profile_sdk.py,toolchain_bootstrap.py,zst_archive.py}`
- **Rust Headless Builder (Draft)**: `recompforge/{Cargo.toml,src/lib.rs,src/main.rs}`
- **Repository Skills**: `.agent/skills/{recomp-abi-and-zig,decky-dual-mode-ux,blackbox-telemetry,steamos-hardware-integration}/SKILL.md`
