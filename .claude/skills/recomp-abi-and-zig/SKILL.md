---
name: recomp-abi-and-zig
description: RecompDeck ABI and compiler invariants - frozen RecompHostAPI_v1, single libgame.so, zig cc target flags. Use when changing native_runner/include/recomp_host_api.h, py_modules/compiler_pipeline.py, the lifter output or the runner's module loading.
---

# ABI and compiler invariants

Mirrors `.agent/skills/recomp-abi-and-zig/SKILL.md`.

1. **Native Linux ELF only:** never target Win32/PE or Proton. Compile to `x86_64-linux-gnu.2.35` with `-mcpu=znver2 -O3 -fno-plt -fPIC -shared -Wl,-Bsymbolic`. The skill text in `.agent/` also lists `-flto=thin`; the pipeline does not enable it yet, and the flag set will be updated from measurements (plan item 2.5, tracking issue #185).
2. **Single `libgame.so` output:** build the highest-version executable set (base or update) into one `libgame.so` from chunked objects cached under `cache/build_chunks/<TitleID>/`; keep the previous build as `libgame.prev.so`. Additional content is mounted as read-only data only.
3. **Frozen C ABI (`native_runner/include/recomp_host_api.h`):** `libgame.so` never links against SDL3, libvulkan or runner globals; the runner resolves `recomp_module_entry(const RecompHostAPI_v1 *api)` with `dlsym`. New v1 fields are trailing and guarded by `struct_size`.
4. **Non-zero `guest_base`:** never require `sysctl vm.mmap_min_addr=0` or any other root setting.
