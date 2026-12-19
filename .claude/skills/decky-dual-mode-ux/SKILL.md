---
name: decky-dual-mode-ux
description: RecompDeck Decky UI rules - simple console experience by default, Developer Mode gate, zero overhead during gameplay. Use when changing src/*.tsx, dist/index.js or the plugin RPCs in main.py.
---

# Dual-mode UX and zero gameplay overhead

Mirrors `.agent/skills/decky-dual-mode-ux/SKILL.md` with neutral wording and the owner-approved change to build pausing.

1. **Zero gameplay overhead:** unmount `StudioPage` when a game launches; stop running build jobs when a game starts and resume them from the object cache after it exits (a frozen compiler would keep its memory for the whole session); block cloud and LAN transfers during gameplay.
2. **Developer Mode gate (`developer_mode: false` by default):** standard users see a short Quick Access menu (at most five items) and simple 0-100% build progress. Diagnostic views, the local diagnostics console and frame-budget overlays stay unallocated unless Developer Mode is on (switchable at runtime over the runner IPC socket).
3. **Steam library shortcuts:** point at `/home/deck/homebrew/data/RecompDeck/bin/deck-recomp-runner --run <TitleID>`.
4. **Honest UI:** never show a control that does nothing; hide it until the runner consumes it.
