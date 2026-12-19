---
name: steamos-hardware-integration
description: RecompDeck SteamOS hardware goals - haptics, docking, controller handoff, delegating audio and remapping to SteamOS. Use when changing native_runner/deck_hw/, input handling in gpu_edenvk.c or the guest input services.
---

# SteamOS and Steam Deck hardware integration

Mirrors `.agent/skills/steamos-hardware-integration/SKILL.md` with neutral names for third-party hardware. Items marked *goal* are not fully implemented yet (see tracking issue #184).

1. **Delegate to SteamOS:** master volume, audio routing (PipeWire) and standard button remapping (Steam Input) stay with SteamOS.
2. **Haptics (`lra_haptics.c`):** Steam Deck LCD chassis band-pass filter (attenuate above 320 Hz and below 45 Hz); route rumble through SDL by default. *Goal:* pass rumble through to an external gamepad when docked.
3. **Docking and controller handoff (`dock_monitor.c`):** switch to docked mode (1080p output, upscaling) when an external display is connected, with a short stability window before switching; the console profile without an internal panel is always docked. *Goals:* move the built-in controls to player 2 when an external gamepad is present; a mode that splits the built-in controls into the guest's left and right detachable controllers; warn about 40 Hz refresh for titles with fixed 60 FPS physics.
4. **Keyboard and mouse:** keyboard always maps to the guest pad; mouse-as-right-stick is opt-in (`RECOMPDECK_MOUSE_STICK=1`).
