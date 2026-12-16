---
name: blackbox-telemetry
description: Enforce /dev/shm binary ring buffer, dual x86_64<->ARM64 crash unwinding, and PII/token sanitization in RecompDeck diagnostics.
---

# Blackbox Telemetry & Crash Forensics

1. **4 MB `/dev/shm` Ring Buffer (`blackbox_shm.c`)**: Use `mmap(MAP_SHARED)` at `/dev/shm/recomp_blackbox.bin` with 64-byte cache-line aligned `RecompTracePacket` (`__rdtsc()`). Never call `snprintf` on game threads.
2. **Dual Unwinder (`dual_unwinder.c`)**: Map `libgame.so` offsets back to Switch `.nso` ARM64 addresses using `.recomp_pcs` in an async-signal-safe `SIGSEGV`/`SIGILL`/`SIGBUS`/`SIGABRT` handler.
3. **Sanitizer & Storage Guard (`diagnostics.py`)**: Strip `/home/<user>` paths, IP addresses, Steam usernames, and OAuth tokens before export, and enforce a strict 50 MB FIFO cap on local logs.
