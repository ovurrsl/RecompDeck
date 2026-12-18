# RecompDeck Programming Language Audit and Architectural Decisions

This document summarizes the programming languages used across the RecompDeck codebase, why competing alternatives were rejected, and the long-term architectural decisions adopted for the project.

## 1. First-Party Language Inventory

| Layer | Directory / File | Language | Size | Role |
|---|---|---|---|---|
| Plugin Frontend | `src/*.tsx` | TypeScript + React | 4 files, ~534 lines | SteamUI / Decky Loader UI components |
| Plugin Backend | `main.py` | Python | 1 file, 753 lines | Decky Loader plugin bridge and IPC management |
| Lifter & Build Pipeline | `py_modules/`, `scripts/`, `tests/` | Python | 45 files, ~33,079 lines (`py_modules/`: 14 files, ~8,004 lines incl. `a64_lifter.py` at 4,485 lines; `scripts/`: 5 files, ~1,889 lines; `tests/`: 26 files, ~23,186 lines) | Binary parsing, relocations, C99 code generation, incremental patching, and automated tests |
| Headless Builder Draft | `recompforge/src/*.rs` | Rust | 2 files, ~535 lines | Headless CLI builder and LAN distribution draft |
| Native Runner & HLE | `native_runner/` (`.c` / `.h`) | C99 | 22 `.c` (~15,379 lines), 19 `.h` (~1,163 lines) | Frozen ABI (`RecompHostAPI_v1`), core HLE services, SteamOS hardware layer, signal/crash unwinding |
| GPU & Shader Compiler | `native_runner/gpu_edenvk/*.cpp` | C++20 | 3 `.cpp` (~15,346 lines) + third-party stack | Command processing (`edenvk`) and SPIR-V shader recompilation |
| Generated Target Code | `libgame.so` | Generated C99 + `zig cc` | Dynamic output | Static AOT library compiled with `-target x86_64-linux-gnu.2.35 -mcpu=znver2 -Wl,-Bsymbolic` |

## 2. Language Rationale, Trade-offs, and Rejected Alternatives

### A. Plugin Frontend: TypeScript + React (`src/`)
- **Why:** The Decky Loader runtime loads UI components directly through `@decky/ui` and React 18.
- **Pros:** Compile-time type checking (`tsc --noEmit`), compact bundle size, no extra frontend runtime overhead.
- **Cons:** Tightly coupled to the SteamOS CEF/browser environment.
- **Rejected alternatives:** Vue, Svelte, or pure WebAssembly UI frameworks are incompatible with the `@decky/ui` component contract.

### B. Plugin Backend & Current Lifter Pipeline: Python (`main.py`, `py_modules/`, `scripts/`) + Rust (`recompforge/`)
- **Why:** Decky Loader executes plugin backends via a Python `Plugin` class. Binary parsing and AOT lifter prototyping were built in Python to iterate quickly in the same ecosystem, while a separate Rust draft was opened for a headless remote builder.
- **Pros:** Rapid experimentation and tooling turnaround in Python (e.g., `scripts/patch_libgame_overrides.py`, fast unit/E2E iteration).
- **Cons:** Pure Python loops consume significant CPU/RAM at ~200,000-function scale, and maintaining two separate lifter tracks (Python + Rust) introduces divergence risk.
- **Rejected alternatives:** Go, C#/.NET, or Java/Kotlin introduce heavy runtime and GC overhead inside the SteamOS plugin root. Long-term consolidation into a single native language (C++20 or Rust) remains cleaner and faster once bring-up stabilizes.

### C. Native Runner, Core ABI & Signal Handling: C99 (`native_runner/src`, `native_runner/deck_hw`)
- **Why:** The binary contract between `libgame.so` and the runner (`RecompHostAPI_v1`) is a strict C ABI. Memory protection fault handlers and async-signal-safe crash unwinders (`dual_unwinder`, `blackbox_shm`) require predictable C-level semantics.
- **Pros:** Zero runtime overhead, deterministic memory and thread control, direct `pthread`/POSIX/Vulkan compatibility.
- **Cons:** Managing dynamic tables, synchronization primitives, and state machines in complex HLE services increases boilerplate.
- **Rejected alternatives:** Go (its runtime signal handlers interfere with `SIGSEGV` chaining and CGO call overhead is high); C#/.NET or JVM (GC pauses hurt frame-time pacing and pull heavy runtime dependencies onto SteamOS).

### D. GPU & Shader Recompilation: C++20 (`native_runner/gpu_edenvk/`)
- **Why:** `shader_recompiler`, `sirit` (SPIR-V emission), and `VMA` are built natively in modern C++20.
- **Pros:** Allows direct integration of a proven shader translation and caching pipeline without rewriting a SPIR-V backend from scratch.
- **Cons:** Longer compile times and heavier header dependencies compared to C99.
- **Rejected alternatives:** Rewriting a full Maxwell/SPIR-V shader IR pipeline from scratch in C99 or Rust would cost months of duplicated engineering.

### E. Generated Target Binary & Cross-Compilation: Generated C99 + `zig cc`
- **Why:** A single portable toolchain targets `x86_64-linux-gnu.2.35` and Zen 2 (`-mcpu=znver2`, `-Wl,-Bsymbolic`) on SteamOS without requiring system compiler packages, while generated C99 remains human-readable for `gdb` and source inspection.
- **Pros:** Fast debugging, incremental function override patching (`scripts/patch_libgame_overrides.py`), deterministic linking.
- **Cons:** Large `.so` artifacts in unoptimized `-O0` builds and high memory/time cost for full `-O3`/LTO builds.
- **Rejected alternatives:** Dynamic JIT engines conflict with the static AOT architecture and introduce runtime compilation stutter. Direct LLVM IR or Cranelift emission makes sense during a later optimization phase, whereas C99 + `zig cc` maximizes bring-up velocity today.

## 3. Adopted Architectural Decisions

1. **Lifter & Build Pipeline:** The Python lifter (`py_modules/a64_lifter.py`) is the chosen path for bring-up and active development until live boot and first-frame rendering stabilize; consolidating `py_modules/` vs. `recompforge/` into a single native implementation is deferred to a later phase.
2. **Runner & HLE Layer:** The core ABI (`RecompHostAPI_v1`), virtual memory map, and async-signal-safe crash/signal handlers remain pure C99. C++20 is permitted in GPU and complex HLE subsystems to integrate proven open-source C++ components (`edenvk`, `shader_recompiler`, `sirit`), with runtime `dlopen` loading for `libSDL3.so.0`.
3. **Static Recompilation Backend:** C99 codegen + `zig cc` + incremental patching (`scripts/patch_libgame_overrides.py`) remains the active backend for bring-up, with direct LLVM IR or a more compact IR backend to be evaluated in the optimization phase.
