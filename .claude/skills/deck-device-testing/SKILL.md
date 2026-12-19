---
name: deck-device-testing
description: How to build, test, measure and hand over RecompDeck on the owner's Steam Deck over SSH without touching the owner's data. Use before running anything on the device or delivering a plugin zip.
---

# Testing on the Steam Deck

The SSH target comes from the developer's own `~/.ssh/config` (never write a host name, address or user name into the repository, a commit or a PR).

1. **Work only in `~/recompdeck-claude/`** on the device: `repo/` (clone), `wt/<label>/` (worktrees per branch), `run/` (logs), `baseline/` (copies). Never touch the owner's own checkout, the installed plugin, or game files; never copy game files off the device.
2. **Never start the runner with default paths.** Use `~/recompdeck-claude/guarded.sh <command>`: it points `RECOMPDECK_DATA_DIR`, `RECOMPDECK_SAVE_DIR` (copied saves), `RECOMPDECK_SOCK_PATH` and `RECOMPDECK_BLACKBOX_PATH` into the scratch folder, refuses to run while a runner is running or without AC power, and wraps the job in `systemd-run --user -p MemoryMax=...` with `nice`/`ionice`.
3. **Tests:** `~/recompdeck-claude/run_pr_tests.sh <git-ref> <label> <test modules...>` checks the ref out into its own worktree and runs the modules with a tmpfs over `~/homebrew/data`, so no test can write real plugin settings.
4. **Builds:** `WORKDIR=<worktree> ~/recompdeck-claude/guarded.sh make -C native_runner -j8`.
5. **Measurements:** count presents by the frame counter in `host_present#N` trace lines, not by the number of trace lines (the trace only logs selected frames).
6. **Plugin hand-over:** build the zip from merged `main` with `scripts/package_decky_plugin.py`, copy it to the device's `~/Downloads` as `RecompDeck-v<version>-<short sha>.zip` with its `.sha256`, delete older RecompDeck zips there, and tell the owner the file name and hash. The owner installs it with Decky's install-from-ZIP option; never use sudo or type passwords.
7. **Privacy:** sanitize device output before putting it into a PR or issue; raw device logs stay on the device.
