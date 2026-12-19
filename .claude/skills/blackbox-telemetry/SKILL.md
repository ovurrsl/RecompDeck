---
name: blackbox-telemetry
description: Rules for RecompDeck crash forensics and diagnostics - the shared-memory trace ring, the async-signal-safe crash handler and the log sanitizer. Use when touching blackbox_shm.c, dual_unwinder.c, py_modules/diagnostics.py or py_modules/event_log.py.
---

# Blackbox telemetry and crash forensics

Mirrors `.agent/skills/blackbox-telemetry/SKILL.md` with neutral wording.

1. **4 MB `/dev/shm` ring buffer (`native_runner/src/blackbox_shm.c`):** `mmap(MAP_SHARED)` at `/dev/shm/recomp_blackbox.bin` (or `RECOMPDECK_BLACKBOX_PATH`) with 64-byte, cache-line aligned `RecompTracePacket` records stamped with `__rdtsc()`. Never call `snprintf` or other formatting on game threads.
2. **Crash handler (`native_runner/src/dual_unwinder.c`):** maps `libgame.so` offsets back to guest ARM64 addresses through the `.recomp_pcs` table inside an async-signal-safe `SIGSEGV`/`SIGILL`/`SIGBUS`/`SIGABRT` handler. Resolve anything that is not async-signal-safe (for example the module base via `dladdr`) once at load time, never inside the handler.
3. **Sanitizer and storage (`py_modules/diagnostics.py`, `py_modules/event_log.py`):** strip `/home/<user>` paths, IP addresses, user names and tokens before anything leaves the device; keep the local log tree under its 50 MB cap.
