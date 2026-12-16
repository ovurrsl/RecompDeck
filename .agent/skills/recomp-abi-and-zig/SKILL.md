---
name: recomp-abi-and-zig
description: Enforce RecompDeck's frozen C ABI v1 (recomp_host_api.h), single libgame.so output, and zig cc -mcpu=znver2 -fno-plt -Wl,-Bsymbolic compilation invariants.
---

# RecompDeck ABI & Zig Compiler Invariants

1. **100% Native Linux ELF**: Never target Win32/PE or Proton. Always compile to `x86_64-linux-gnu.2.35` with `-mcpu=znver2 -O3 -fno-plt -fPIC -shared -Wl,-Bsymbolic -flto=thin`.
2. **Single `libgame.so` Output**: Compile the highest-version ExeFS (Base or Update) into one `libgame.so` using 2,000-function `.o` chunks cached in `cache/build_chunks/<TitleID>/`. Back up previous `libgame.so` to `libgame.prev.so`. Mount DLCs as RomFS/ncm data only.
3. **Frozen C ABI (`recomp_host_api.h`)**: `libgame.so` must never link against SDL3, libvulkan, or runner globals; `deck-recomp-runner` resolves `recomp_module_entry(const RecompHostAPI_v1 *api)` via `dlsym`.
4. **Non-Zero `guest_base`**: Never require `sudo sysctl vm.mmap_min_addr=0`.
