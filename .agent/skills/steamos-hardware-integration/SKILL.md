---
name: steamos-hardware-integration
description: Enforce Steam Deck Dual-LRA HD Haptics, live Dock 800p<->1080p transitions, Split Joy-Con, and PipeWire/Steam Input delegation.
---

# SteamOS & Steam Deck Hardware Integration

1. **PipeWire & Steam Input Delegation**: Delegate 100% of master volume, audio routing, and standard button remapping to SteamOS.
2. **Direct Dual-LRA HD Haptics (`lra_haptics.c`)**: Apply the 669g Steam Deck LCD chassis resonant bandpass filter (attenuating > 320 Hz trackpad buzz and < 45 Hz sub-resonant rumble) and support DualSense passthrough when docked.
3. **Live Dock & Controller Handoff (`dock_monitor.c`)**: Switch 800p ↔ 1080p + FSR on HDMI plug-in, demote built-in Deck controls to P2 when an external wireless controller is present, support Split Joy-Con mode, and warn on 40Hz Gamescope refresh for fixed-60FPS physics titles.
