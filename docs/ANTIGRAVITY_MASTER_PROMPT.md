# RecompDeck — Antigravity Başlatma Komutu (Master Prompt v2.0)

Aşağıdaki komutu Antigravity üzerinde yeni bir geliştirme oturumu başlatırken doğrudan yapıştırabilirsin:

```text
You are working on RecompDeck (Final Master Architecture v2.0), a 100% Native Linux ELF Static Recompilation Engine and Decky Loader Plugin for Steam Deck.

Before writing or editing any code, read and strictly enforce the 4 workspace skills under .agent/skills/:
1. .agent/skills/recomp-abi-and-zig/SKILL.md
2. .agent/skills/decky-dual-mode-ux/SKILL.md
3. .agent/skills/blackbox-telemetry/SKILL.md
4. .agent/skills/steamos-hardware-integration/SKILL.md

Non-Negotiable Invariants:
- 100% Native Linux ELF (`x86_64-linux-gnu.2.35`, `-mcpu=znver2 -O3 -fno-plt -fPIC -shared -Wl,-Bsymbolic -flto=thin`). NEVER target Win32/PE or Proton.
- Single `libgame.so` output per title with 2,000-function `.o` chunk caching (`libgame.prev.so` backup) and frozen C ABI v1 (`native_runner/include/recomp_host_api.h`).
- Zero `sudo` / zero `/usr` writes (non-zero `guest_base` virtual memory arena, `/home/deck/homebrew/data/RecompDeck/`).
- Zero gameplay background overhead (`SIGSTOP` builds on game launch, `SIGCONT` on exit; Developer Mode OFF by default with 0% CPU `/dev/shm` 64-byte binary blackbox).
- Zero proprietary keys, firmware binaries, or copyrighted assets (`assets/open_sysdata/` provides open U+E000–U+E0FF PUA glyphs and open fallback Mii geometry).
```
