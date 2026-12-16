---
name: decky-dual-mode-ux
description: Enforce RecompDeck's Dual-Mode UX (Simple Console UX by default, Developer Mode gate) and zero gameplay UI overhead.
---

# Decky Dual-Mode UX & Zero Gameplay Overhead

1. **Zero Gameplay Overhead**: Unmount `StudioPage` when a game launches, pause active background builds with `SIGSTOP` (resume with `SIGCONT` on exit), and block Cloud/LAN transfers during active gameplay.
2. **Developer Mode Gate (`developer_mode: false` default)**: Standard users see a clean 5-item Quick Access menu and simple 0–100% build progress. Diagnostic tabs, `:8485` WebSocket console, and frame-budget HUDs remain unallocated unless Developer Mode is enabled (hot-swappable via `/tmp/deck-recomp.sock`).
3. **SteamOS Update Resilience**: Register Steam Library shortcuts directly to `/home/deck/homebrew/data/RecompDeck/bin/deck-recomp-runner --run <TitleID>`.
