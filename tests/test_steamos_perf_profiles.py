# SPDX-License-Identifier: MIT
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_win_runner import discover_zig

RUNNER_DIR = REPO_ROOT / "native_runner"
DECK_HW_DIR = RUNNER_DIR / "deck_hw"
GPU_DIR = RUNNER_DIR / "gpu_edenvk"
SRC_DIR = RUNNER_DIR / "src"


def _find_host_c_compiler() -> list[str]:
    for cand in ("gcc", "clang", "cc"):
        found = shutil.which(cand)
        if found:
            return [found]
    try:
        zig_bin = discover_zig()
        return [str(zig_bin), "cc"]
    except FileNotFoundError:
        return []


def _lines_outside_win32_guard(src_text: str) -> list[tuple[int, str]]:
    """Return (line_no, line) for lines active when _WIN32 is NOT defined."""
    active: list[tuple[int, str]] = []
    # Stack entries: (is_win32_block, in_else_branch)
    stack: list[tuple[bool, bool]] = []
    win32_depth = 0
    for idx, line in enumerate(src_text.splitlines(), start=1):
        stripped = line.strip()
        if re.match(r"^#\s*ifdef\s+_WIN32\b", stripped) or re.match(
            r"^#\s*if\s+defined\s*\(\s*_WIN32\s*\)", stripped
        ):
            stack.append((True, False))
            win32_depth += 1
            continue
        if re.match(r"^#\s*ifndef\s+_WIN32\b", stripped) or re.match(
            r"^#\s*if\s+!\s*defined\s*\(\s*_WIN32\s*\)", stripped
        ):
            stack.append((False, False))
            continue
        if re.match(r"^#\s*if\b", stripped):
            stack.append((False, False))
            continue
        if re.match(r"^#\s*else\b", stripped) and stack:
            is_win32, in_else = stack[-1]
            if is_win32 and not in_else:
                win32_depth -= 1
                stack[-1] = (True, True)
            continue
        if re.match(r"^#\s*endif\b", stripped) and stack:
            is_win32, in_else = stack.pop()
            if is_win32 and not in_else:
                win32_depth -= 1
            continue
        if win32_depth == 0:
            active.append((idx, line))
    return active


class TestSteamOSPerfProfiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir_obj = tempfile.TemporaryDirectory()
        cls._tmpdir = Path(cls._tmpdir_obj.name)
        cls._cc = _find_host_c_compiler()
        if not cls._cc:
            raise unittest.SkipTest("No C compiler (gcc/clang/zig cc) available")

        runner_c = cls._tmpdir / "test_dock_runner.c"
        runner_exe = cls._tmpdir / ("test_dock_runner.exe" if sys.platform == "win32" else "test_dock_runner")

        runner_c.write_text(
            r"""
#define _POSIX_C_SOURCE 200809L
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dock_monitor.h"

static void test_set_env(const char *name, const char *val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val && val[0] != '\0') {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void write_text_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    size_t len = strlen(text);
    size_t written = fwrite(text, 1u, len, f);
    assert(written == len);
    fclose(f);
}

static void test_profiles_and_refresh_range(void) {
    DeckDisplayState s;
    dock_state_init(&s);
    assert(s.device_profile == DECK_PROFILE_DEV_HOST);
    assert(s.gamescope_refresh_hz == 60u);
    assert(s.max_refresh_hz == 60u);
    assert(s.target_fps_cap == 60u);
    assert(!s.vrr_supported);
    assert(!s.hdr_supported);
    assert(!s.dynamic_fps_limiter);

    /* Jupiter -> Steam Deck LCD (60Hz, no HDR) */
    assert(dock_detect_steamos_profile(&s, "Jupiter", "Steam Deck") == DECK_PROFILE_STEAM_DECK_LCD);
    assert(s.device_profile == DECK_PROFILE_STEAM_DECK_LCD);
    assert(s.max_refresh_hz == 60u);
    assert(s.gamescope_refresh_hz == 60u);
    assert(!s.hdr_supported);
    assert(!s.vrr_supported);
    assert(strstr(dock_profile_name(s.device_profile), "LCD") != NULL);

    /* Galileo -> Steam Deck OLED (90Hz, HDR) */
    assert(dock_detect_steamos_profile(&s, "Galileo", "Steam Deck") == DECK_PROFILE_STEAM_DECK_OLED);
    assert(s.device_profile == DECK_PROFILE_STEAM_DECK_OLED);
    assert(s.max_refresh_hz == 90u);
    assert(s.gamescope_refresh_hz == 90u);
    assert(s.hdr_supported);
    assert(!s.vrr_supported);
    assert(strstr(dock_profile_name(s.device_profile), "OLED") != NULL);

    /* Steam Machine 2026 (120Hz, VRR) */
    assert(dock_detect_steamos_profile(&s, "Fremont", "Steam Machine") == DECK_PROFILE_STEAM_MACHINE_2026);
    assert(s.device_profile == DECK_PROFILE_STEAM_MACHINE_2026);
    assert(s.max_refresh_hz == 120u);
    assert(s.gamescope_refresh_hz == 120u);
    assert(s.vrr_supported);
    assert(strstr(dock_profile_name(s.device_profile), "Steam Machine") != NULL);

    /* Neptune board/product fallback -> Steam Machine 2026 */
    assert(dock_detect_steamos_profile(&s, "Neptune", "SteamOS") == DECK_PROFILE_STEAM_MACHINE_2026);

    /* Unknown -> Dev Host */
    assert(dock_detect_steamos_profile(&s, "Unknown", "Unknown") == DECK_PROFILE_DEV_HOST);
    assert(s.device_profile == DECK_PROFILE_DEV_HOST);
    assert(s.max_refresh_hz == 60u);
    assert(!s.vrr_supported);
    assert(!s.hdr_supported);
    assert(strcmp(dock_profile_name(s.device_profile), "Dev Host") == 0);

    /* Empty / NULL fallback on non-SteamOS host -> Dev Host (no crash) */
    assert(dock_detect_steamos_profile(&s, "", "") == DECK_PROFILE_DEV_HOST);
    if (strcmp(dock_profile_name(dock_detect_steamos_profile(&s, NULL, NULL)), "") == 0) {
        assert(0 && "profile name must be non-empty");
    }

    /* Full 30..120 Hz refresh rate support without legacy 40:60 lock */
    const uint32_t rates[] = { 30u, 40u, 45u, 60u, 90u, 120u };
    for (size_t i = 0; i < sizeof(rates) / sizeof(rates[0]); i++) {
        dock_update_display_and_controller(&s, true, true, rates[i], true);
        assert(s.gamescope_refresh_hz == rates[i]);
        assert(s.target_fps_cap == rates[i]);
        assert(s.render_width == 1920u && s.render_height == 1080u);
        assert(s.fsr_enabled);
        assert(s.builtin_demoted_to_p2);
        assert(s.warn_fixed_timestep_60hz == (rates[i] < 60u));
    }

    /* Clamping below 30 / above 120 */
    dock_update_display_and_controller(&s, false, false, 15u, true);
    assert(s.gamescope_refresh_hz == 30u);
    assert(s.render_width == 1280u && s.render_height == 800u);
    dock_update_display_and_controller(&s, false, false, 240u, true);
    assert(s.gamescope_refresh_hz == 120u);
    assert(!s.warn_fixed_timestep_60hz);
}

static void test_target_fps_cap_clamping(void) {
    DockState s;

    /* Steam Deck LCD: max 60Hz, VRR off */
    dock_state_init(&s);
    dock_detect_steamos_profile(&s, "Jupiter", "Steam Deck");
    assert(!s.vrr_supported && s.max_refresh_hz == 60u);
    dock_set_target_fps_cap(&s, 90u);
    assert(s.target_fps_cap == 60u && s.gamescope_refresh_hz == 60u);
    dock_set_target_fps_cap(&s, 40u);
    assert(s.target_fps_cap == 40u && s.gamescope_refresh_hz == 40u);
    dock_set_target_fps_cap(&s, 15u);
    assert(s.target_fps_cap == 30u && s.gamescope_refresh_hz == 30u);
    dock_set_target_fps_cap(&s, 0u);
    assert(s.target_fps_cap == 0u && s.gamescope_refresh_hz == 60u);

    /* Steam Deck OLED: max 90Hz, VRR off */
    dock_state_init(&s);
    dock_detect_steamos_profile(&s, "Galileo", "Steam Deck");
    assert(!s.vrr_supported && s.max_refresh_hz == 90u);
    dock_set_target_fps_cap(&s, 90u);
    assert(s.target_fps_cap == 90u && s.gamescope_refresh_hz == 90u);
    dock_set_target_fps_cap(&s, 120u);
    assert(s.target_fps_cap == 90u && s.gamescope_refresh_hz == 90u);
    dock_set_target_fps_cap(&s, 45u);
    assert(s.target_fps_cap == 45u && s.gamescope_refresh_hz == 45u);
    dock_set_target_fps_cap(&s, 0u);
    assert(s.target_fps_cap == 0u && s.gamescope_refresh_hz == 90u);

    /* Steam Machine 2026: max 120Hz, VRR on */
    dock_state_init(&s);
    dock_detect_steamos_profile(&s, "Fremont", "Steam Machine");
    assert(s.vrr_supported && s.max_refresh_hz == 120u);
    dock_set_target_fps_cap(&s, 120u);
    assert(s.target_fps_cap == 120u && s.gamescope_refresh_hz == 120u);
    dock_set_target_fps_cap(&s, 240u);
    assert(s.target_fps_cap == 120u && s.gamescope_refresh_hz == 120u);
    dock_set_target_fps_cap(&s, 40u);
    assert(s.target_fps_cap == 40u && s.gamescope_refresh_hz == 40u);
    dock_set_target_fps_cap(&s, 0u);
    assert(s.target_fps_cap == 0u && s.gamescope_refresh_hz == 120u);

    /* VRR enabled on 90Hz panel allows caps above max_refresh_hz up to 120Hz */
    s.max_refresh_hz = 90u;
    s.vrr_supported = true;
    dock_set_target_fps_cap(&s, 120u);
    assert(s.target_fps_cap == 120u && s.gamescope_refresh_hz == 120u);
}

static void test_live_gamescope_limiter_poll(const char *path1, const char *path2) {
    DockState s;
    dock_state_init(&s);
    dock_detect_steamos_profile(&s, "Galileo", "Steam Deck");

    remove(path1);
    remove(path2);
    test_set_env("GAMESCOPE_LIMITER_FILE", path1);

    /* Missing file -> false and existing state preserved */
    assert(!dock_poll_gamescope_limiter(&s));
    assert(s.gamescope_refresh_hz == 90u && s.target_fps_cap == 90u);

    /* Mid-game transitions: 60 -> 40 -> 90 -> 0 */
    write_text_file(path1, "60\n");
    assert(dock_poll_gamescope_limiter(&s));
    assert(s.gamescope_refresh_hz == 60u && s.target_fps_cap == 60u);
    assert(!dock_poll_gamescope_limiter(&s));

    write_text_file(path1, "40\n");
    assert(dock_poll_gamescope_limiter(&s));
    assert(s.gamescope_refresh_hz == 40u && s.target_fps_cap == 40u);
    assert(!dock_poll_gamescope_limiter(&s));

    write_text_file(path1, "90\n");
    assert(dock_poll_gamescope_limiter(&s));
    assert(s.gamescope_refresh_hz == 90u && s.target_fps_cap == 90u);
    assert(!dock_poll_gamescope_limiter(&s));

    write_text_file(path1, "0\n");
    assert(dock_poll_gamescope_limiter(&s));
    assert(s.target_fps_cap == 0u && s.gamescope_refresh_hz == 90u);
    assert(!dock_poll_gamescope_limiter(&s));

    /* Deleting file preserves last known values and returns false */
    remove(path1);
    assert(!dock_poll_gamescope_limiter(&s));
    assert(s.target_fps_cap == 0u && s.gamescope_refresh_hz == 90u);

    /* Switching GAMESCOPE_LIMITER_FILE path triggers immediate update */
    write_text_file(path2, "45\n");
    test_set_env("GAMESCOPE_LIMITER_FILE", path2);
    assert(dock_poll_gamescope_limiter(&s));
    assert(s.gamescope_refresh_hz == 45u && s.target_fps_cap == 45u);
    assert(!dock_poll_gamescope_limiter(&s));

    /* Unsetting env returns false and preserves values */
    test_set_env("GAMESCOPE_LIMITER_FILE", NULL);
    assert(!dock_poll_gamescope_limiter(&s));
    assert(s.gamescope_refresh_hz == 45u && s.target_fps_cap == 45u);
    remove(path2);
}

static void print_sync_snapshot(const char *board, const char *product) {
    DeckDisplayState s;
    dock_state_init(&s);
    dock_detect_steamos_profile(&s, board, product);
    dock_sync_gamescope_perf(&s);
    printf("profile=%d refresh=%u max=%u cap=%u vrr=%d dyn=%d hdr=%d\n",
           (int)s.device_profile,
           s.gamescope_refresh_hz,
           s.max_refresh_hz,
           s.target_fps_cap,
           s.vrr_supported ? 1 : 0,
           s.dynamic_fps_limiter ? 1 : 0,
           s.hdr_supported ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--sync") == 0) {
        print_sync_snapshot(argv[2], argv[3]);
        return 0;
    }
    if (argc == 4 && strcmp(argv[1], "--poll") == 0) {
        test_live_gamescope_limiter_poll(argv[2], argv[3]);
        printf("C_LIVE_POLL_TESTS_OK\n");
        return 0;
    }
    test_profiles_and_refresh_range();
    test_target_fps_cap_clamping();
    printf("C_PROFILE_UNIT_TESTS_OK\n");
    return 0;
}
""",
            encoding="utf-8",
        )

        cmd = [
            *cls._cc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{DECK_HW_DIR}",
            str(runner_c),
            str(DECK_HW_DIR / "dock_monitor.c"),
            "-o",
            str(runner_exe),
        ]
        subprocess.run(cmd, check=True)
        cls._runner_exe = runner_exe

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmpdir_obj"):
            cls._tmpdir_obj.cleanup()

    def _run_sync(self, board: str, product: str, extra_env: dict[str, str]) -> dict[str, int]:
        env = os.environ.copy()
        for k in (
            "STEAM_GAMESCOPE_VRR_SUPPORTED",
            "STEAM_GAMESCOPE_DYNAMIC_FPSLIMITER",
            "GAMESCOPE_LIMITER_FILE",
        ):
            env.pop(k, None)
        env.update(extra_env)
        out = subprocess.check_output(
            [str(self._runner_exe), "--sync", board, product],
            env=env,
            text=True,
        ).strip()
        parsed: dict[str, int] = {}
        for tok in out.split():
            k, v = tok.split("=", 1)
            parsed[k] = int(v)
        return parsed

    def test_c_device_profiles_and_refresh_bounds(self) -> None:
        out = subprocess.check_output([str(self._runner_exe)], text=True)
        self.assertIn("C_PROFILE_UNIT_TESTS_OK", out)

    def test_c_live_gamescope_limiter_poll(self) -> None:
        p1 = self._tmpdir / "live_limiter_1.txt"
        p2 = self._tmpdir / "live_limiter_2.txt"
        out = subprocess.check_output(
            [str(self._runner_exe), "--poll", str(p1), str(p2)],
            text=True,
        )
        self.assertIn("C_LIVE_POLL_TESTS_OK", out)

    def test_gamescope_limiter_file_and_vrr_scenarios(self) -> None:
        limiter_file = self._tmpdir / "gamescope_limiter.txt"

        for hz in (30, 40, 45, 60, 90, 120):
            limiter_file.write_text(f"{hz}\n", encoding="utf-8")
            snap = self._run_sync(
                "Galileo",
                "Steam Deck",
                {
                    "GAMESCOPE_LIMITER_FILE": str(limiter_file),
                    "STEAM_GAMESCOPE_VRR_SUPPORTED": "1",
                    "STEAM_GAMESCOPE_DYNAMIC_FPSLIMITER": "1",
                },
            )
            self.assertEqual(snap["refresh"], hz)
            self.assertEqual(snap["cap"], hz)
            self.assertEqual(snap["max"], 90)
            self.assertEqual(snap["vrr"], 1)
            self.assertEqual(snap["dyn"], 1)
            self.assertEqual(snap["hdr"], 1)

        # Out-of-range clamp (15 -> 30, 240 -> 120) and 0 (unlimited cap)
        limiter_file.write_text("fps=15\n", encoding="utf-8")
        self.assertEqual(
            self._run_sync("Jupiter", "Steam Deck", {"GAMESCOPE_LIMITER_FILE": str(limiter_file)})["refresh"],
            30,
        )
        limiter_file.write_text("240", encoding="utf-8")
        self.assertEqual(
            self._run_sync("Jupiter", "Steam Deck", {"GAMESCOPE_LIMITER_FILE": str(limiter_file)})["refresh"],
            120,
        )
        limiter_file.write_text("0\n", encoding="utf-8")
        uncapped = self._run_sync("Galileo", "Steam Deck", {"GAMESCOPE_LIMITER_FILE": str(limiter_file)})
        self.assertEqual(uncapped["cap"], 0)
        self.assertEqual(uncapped["refresh"], 90)

        # Direct numeric GAMESCOPE_LIMITER_FILE fallback + VRR override off on Steam Machine
        direct = self._run_sync(
            "Fremont",
            "Steam Machine",
            {
                "GAMESCOPE_LIMITER_FILE": "45",
                "STEAM_GAMESCOPE_VRR_SUPPORTED": "0",
                "STEAM_GAMESCOPE_DYNAMIC_FPSLIMITER": "0",
            },
        )
        self.assertEqual(direct["refresh"], 45)
        self.assertEqual(direct["cap"], 45)
        self.assertEqual(direct["max"], 120)
        self.assertEqual(direct["vrr"], 0)
        self.assertEqual(direct["dyn"], 0)

        # Unknown host defaults to DEV_HOST (60Hz, VRR off, HDR off)
        dev_host = self._run_sync("Unknown", "Unknown", {})
        self.assertEqual(dev_host["profile"], 0)
        self.assertEqual(dev_host["refresh"], 60)
        self.assertEqual(dev_host["vrr"], 0)
        self.assertEqual(dev_host["hdr"], 0)

    def test_source_wiring_and_win32_only_keyboard_hid(self) -> None:
        dock_h = (DECK_HW_DIR / "dock_monitor.h").read_text(encoding="utf-8")
        dock_c = (DECK_HW_DIR / "dock_monitor.c").read_text(encoding="utf-8")
        main_c = (SRC_DIR / "main.c").read_text(encoding="utf-8")
        deck_input_c = (DECK_HW_DIR / "deck_input.c").read_text(encoding="utf-8")
        gpu_edenvk_c = (GPU_DIR / "gpu_edenvk.c").read_text(encoding="utf-8")

        for sym in (
            "DeckDeviceProfile",
            "DECK_PROFILE_STEAM_DECK_LCD",
            "DECK_PROFILE_STEAM_DECK_OLED",
            "DECK_PROFILE_STEAM_MACHINE_2026",
            "DECK_PROFILE_DEV_HOST",
            "DeckDisplayState",
            "dock_detect_steamos_profile",
            "dock_sync_gamescope_perf",
            "dock_poll_gamescope_limiter",
            "dock_set_target_fps_cap",
            "dock_profile_name",
        ):
            self.assertIn(sym, dock_h)

        self.assertIn("/sys/class/dmi/id/board_name", dock_c)
        self.assertIn("/sys/class/dmi/id/product_name", dock_c)
        self.assertIn("STEAM_GAMESCOPE_VRR_SUPPORTED", dock_c)
        self.assertIn("STEAM_GAMESCOPE_DYNAMIC_FPSLIMITER", dock_c)
        self.assertIn("GAMESCOPE_LIMITER_FILE", dock_c)
        self.assertNotIn("refresh_hz == 40) ? 40 : 60", dock_c)

        self.assertNotIn("boot_dock_state", main_c)
        self.assertIn("dock_state_init(&ipc_ctx.dock_state)", main_c)
        self.assertIn("dock_detect_steamos_profile(&ipc_ctx.dock_state", main_c)
        self.assertIn("dock_sync_gamescope_perf(&ipc_ctx.dock_state)", main_c)
        self.assertIn("dock_poll_gamescope_limiter(&ctx->dock_state)", main_c)
        self.assertIn("sync_gamescope_perf", main_c)
        self.assertIn("dock_sync_gamescope_perf(&ctx->dock_state)", main_c)
        self.assertIn("set_fps_cap", main_c)
        self.assertIn("dock_set_target_fps_cap(&ctx->dock_state", main_c)
        for json_key in (
            '\\"device_profile\\"',
            '\\"max_refresh_hz\\"',
            '\\"target_fps_cap\\"',
            '\\"vrr_supported\\"',
            '\\"dynamic_fps_limiter\\"',
            '\\"hdr_supported\\"',
        ):
            self.assertIn(json_key, main_c)
        self.assertIn("[deck-hw]", main_c)

        # Verify keyboard -> HID translation is strictly guarded by #ifdef _WIN32
        for path_label, text in (
            ("gpu_edenvk.c", gpu_edenvk_c),
            ("main.c", main_c),
            ("deck_input.c", deck_input_c),
        ):
            non_win32 = "\n".join(line for _, line in _lines_outside_win32_guard(text))
            self.assertNotIn(
                "SDL_GetKeyboardState",
                non_win32,
                msg=f"{path_label} must guard SDL_GetKeyboardState with #ifdef _WIN32",
            )
            self.assertNotIn(
                "get_keyboard_state",
                non_win32,
                msg=f"{path_label} must guard get_keyboard_state with #ifdef _WIN32",
            )
        self.assertIn("SDL_GetKeyboardState", gpu_edenvk_c)

    def test_decky_plugin_steamos_ipc_and_fallback(self) -> None:
        import main as main_module

        plugin = main_module.Plugin()
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "deck-recomp.sock"
            missing_sock = Path(td) / "missing.sock"

            with patch.object(main_module, "IPC_SOCK_PATH", str(missing_sock)):
                fallback = asyncio.run(plugin.get_runner_status())
            self.assertEqual(fallback["device_profile"], "SteamOS / Linux")
            self.assertEqual(fallback["max_refresh_hz"], 60)
            self.assertEqual(fallback["target_fps_cap"], 60)
            self.assertIs(fallback["vrr_supported"], False)
            self.assertIs(fallback["dynamic_fps_limiter"], False)
            self.assertIs(fallback["hdr_supported"], False)

            received_cmds: list[dict] = []
            runner_state = {
                "running": True,
                "title_id": "0100000000010000",
                "fps": 60.0,
                "refresh_hz": 90,
                "docked": False,
                "split_joycon": False,
                "audio_latency_ms": 15,
                "device_profile": "Steam Deck OLED",
                "max_refresh_hz": 90,
                "target_fps_cap": 90,
                "vrr_supported": False,
                "dynamic_fps_limiter": True,
                "hdr_supported": True,
            }

            def handle_payload(raw_line: str) -> bytes:
                req = json.loads(raw_line)
                received_cmds.append(req)
                cmd = req.get("cmd")
                if cmd == "set_fps_cap":
                    cap = int(req.get("fps_cap", 60))
                    runner_state["target_fps_cap"] = cap
                    runner_state["refresh_hz"] = 90 if cap == 0 else min(90, cap)
                elif cmd == "sync_gamescope_perf":
                    runner_state["dynamic_fps_limiter"] = False
                return (json.dumps(runner_state) + "\n").encode("utf-8")

            if hasattr(socket, "AF_UNIX"):
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                srv.bind(str(sock_path))
                srv.listen(16)
                stop_evt = threading.Event()

                def _serve() -> None:
                    srv.settimeout(0.05)
                    while not stop_evt.is_set():
                        try:
                            conn, _ = srv.accept()
                        except socket.timeout:
                            continue
                        except OSError:
                            break
                        with conn:
                            data = conn.recv(4096).decode("utf-8").strip()
                            if data:
                                conn.sendall(handle_payload(data))

                t = threading.Thread(target=_serve, daemon=True)
                t.start()
                try:
                    with patch.object(main_module, "IPC_SOCK_PATH", str(sock_path)):
                        self._exercise_plugin_ipc(plugin, main_module, received_cmds)
                finally:
                    stop_evt.set()
                    srv.close()
                    t.join(timeout=2.0)
            else:
                sock_path.write_text("fake-unix-socket", encoding="utf-8")

                class _FakeUnixSocket:
                    def __init__(self, family: int, stype: int, proto: int = 0) -> None:
                        self._family = family
                        self._stype = stype
                        self._proto = proto
                        self._resp = b""

                    def __enter__(self) -> "_FakeUnixSocket":
                        return self

                    def __exit__(self, *_args: object) -> None:
                        return None

                    def settimeout(self, _timeout: float) -> None:
                        return None

                    def connect(self, addr: str) -> None:
                        if addr != str(sock_path):
                            raise ConnectionRefusedError(addr)

                    def sendall(self, data: bytes) -> None:
                        self._resp = handle_payload(data.decode("utf-8").strip())

                    def recv(self, bufsize: int) -> bytes:
                        out = self._resp[:bufsize]
                        self._resp = self._resp[bufsize:]
                        return out

                fake_socket_mod = types.SimpleNamespace(
                    AF_UNIX=1,
                    SOCK_STREAM=socket.SOCK_STREAM,
                    socket=_FakeUnixSocket,
                )

                with (
                    patch.object(main_module, "IPC_SOCK_PATH", str(sock_path)),
                    patch.object(main_module, "socket", fake_socket_mod),
                ):
                    self._exercise_plugin_ipc(plugin, main_module, received_cmds)

            # IPC failure path returns False for mutators and fallback dict for status
            sock_path.unlink(missing_ok=True)
            sock_path.write_text("broken-socket", encoding="utf-8")
            with (
                patch.object(main_module, "IPC_SOCK_PATH", str(sock_path)),
                patch.object(plugin, "_ipc_request", side_effect=OSError("ipc down")),
            ):
                self.assertIs(asyncio.run(plugin.set_fps_cap(60)), False)
                self.assertIs(asyncio.run(plugin.sync_gamescope_perf()), False)
                err_fallback = asyncio.run(plugin.get_runner_status())
                self.assertEqual(err_fallback["device_profile"], "SteamOS / Linux")
                self.assertEqual(err_fallback["target_fps_cap"], 60)

    def _exercise_plugin_ipc(
        self,
        plugin: object,
        main_module: object,
        received_cmds: list[dict],
    ) -> None:
        status = asyncio.run(plugin.get_runner_status())
        self.assertEqual(status["device_profile"], "Steam Deck OLED")
        self.assertEqual(status["max_refresh_hz"], 90)
        self.assertEqual(status["target_fps_cap"], 90)
        self.assertIs(status["hdr_supported"], True)
        self.assertIs(status["dynamic_fps_limiter"], True)
        self.assertIs(status["vrr_supported"], False)

        self.assertIs(asyncio.run(plugin.set_fps_cap(0)), True)
        self.assertIs(asyncio.run(plugin.set_fps_cap(-5)), True)
        self.assertIs(asyncio.run(plugin.set_fps_cap(15)), True)
        self.assertIs(asyncio.run(plugin.set_fps_cap(45)), True)
        self.assertIs(asyncio.run(plugin.set_fps_cap(240)), True)
        self.assertIs(asyncio.run(plugin.sync_gamescope_perf()), True)

        self.assertEqual(
            received_cmds,
            [
                {"cmd": "status"},
                {"cmd": "set_fps_cap", "fps_cap": 0},
                {"cmd": "set_fps_cap", "fps_cap": 0},
                {"cmd": "set_fps_cap", "fps_cap": 30},
                {"cmd": "set_fps_cap", "fps_cap": 45},
                {"cmd": "set_fps_cap", "fps_cap": 120},
                {"cmd": "sync_gamescope_perf"},
            ],
        )
        updated = asyncio.run(plugin.get_runner_status())
        self.assertEqual(updated["target_fps_cap"], 120)
        self.assertIs(updated["dynamic_fps_limiter"], False)
        self.assertTrue(hasattr(main_module.Plugin, "set_fps_cap"))
        self.assertTrue(hasattr(main_module.Plugin, "sync_gamescope_perf"))

    def test_simple_game_drawer_steamos_ui_invariants(self) -> None:
        drawer_tsx = (REPO_ROOT / "src" / "SimpleGameDrawer.tsx").read_text(encoding="utf-8")
        for field in (
            "device_profile?: string;",
            "max_refresh_hz?: number;",
            "target_fps_cap?: number;",
            "vrr_supported?: boolean;",
            "dynamic_fps_limiter?: boolean;",
            "hdr_supported?: boolean;",
        ):
            self.assertIn(field, drawer_tsx)

        for ui_tok in (
            "[0, 30, 40, 45, 60, 90, 120]",
            '"set_fps_cap"',
            '"sync_gamescope_perf"',
            "Sync Gamescope",
            "FPS Cap",
            "VRR:",
            "HDR:",
            "status.refresh_hz",
            "maxRefreshHz",
            "status.developer_mode && (",
            "<DevTelemetryDrawer",
            '"set_split_joycon"',
            '"set_swap_ab_glyphs"',
            '"set_audio_latency"',
            '"set_drs_lock"',
            '"set_fsr31_fg"',
        ):
            self.assertIn(ui_tok, drawer_tsx)

        dist_js = REPO_ROOT / "dist" / "index.js"
        if dist_js.is_file():
            dist_text = dist_js.read_text(encoding="utf-8")
            for bundle_tok in ("set_fps_cap", "sync_gamescope_perf", "Sync Gamescope"):
                self.assertIn(bundle_tok, dist_text)

    def test_c_live_frame_pacing_budgets_and_sleep(self) -> None:
        c_src = r'''
#include <assert.h>
#include <stdint.h>
#include "dock_monitor.h"

int main(void) {
    DockState st;
    dock_state_init(&st);
    dock_detect_steamos_profile(&st, "Galileo", "Steam Deck");
    assert(st.target_fps_cap == 90u);
    assert(dock_frame_budget_ns(&st) == 1000000000ULL / 90ULL);

    dock_set_target_fps_cap(&st, 0u);
    assert(dock_frame_budget_ns(&st) == 0ULL);
    assert(dock_compute_pace_sleep_ns(&st, 1000000000ULL) == 0ULL);

    dock_set_target_fps_cap(&st, 40u);
    assert(dock_frame_budget_ns(&st) == 25000000ULL);
    assert(dock_compute_pace_sleep_ns(&st, 1000000000ULL) == 0ULL);
    uint64_t sleep_ns = dock_compute_pace_sleep_ns(&st, 1010000000ULL);
    assert(sleep_ns == 15000000ULL);
    /* Over-budget frame (30 ms elapsed > 25 ms budget) does not sleep */
    assert(dock_compute_pace_sleep_ns(&st, 1055000000ULL) == 0ULL);
    /* Hitch (>250 ms) resets pacing base cleanly */
    assert(dock_compute_pace_sleep_ns(&st, 1500000000ULL) == 0ULL);
    assert(dock_compute_pace_sleep_ns(&st, 1505000000ULL) == 20000000ULL);

    dock_on_frame_presented(&st, 1525000000ULL);
    assert(st.last_present_ns == 1525000000ULL);
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            c_path = tmp_path / "test_frame_pacer.c"
            exe = tmp_path / ("test_frame_pacer.exe" if sys.platform == "win32" else "test_frame_pacer")
            c_path.write_text(c_src, encoding="utf-8")
            subprocess.check_call([
                *self._cc,
                "-std=c99",
                "-O2",
                f"-I{REPO_ROOT / 'native_runner' / 'deck_hw'}",
                str(c_path),
                str(REPO_ROOT / "native_runner" / "deck_hw" / "dock_monitor.c"),
                "-o",
                str(exe),
            ])
            res = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)

    def test_main_c_frame_pacer_wiring(self) -> None:
        main_c = (REPO_ROOT / "native_runner" / "src" / "main.c").read_text(encoding="utf-8")
        for sym in (
            "g_live_ipc_ctx",
            "dock_compute_pace_sleep_ns",
            "dock_on_frame_presented",
        ):
            self.assertIn(sym, main_c)

    def test_c_steamos_live_telemetry_and_ui_wiring(self) -> None:
        c_src = r'''
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "dock_monitor.h"

int main(int argc, char **argv) {
    DockState st;
    dock_state_init(&st);
    assert(st.telemetry.battery_pct == -1);
    assert(st.telemetry.apu_watts == 0.0f);
    assert(st.telemetry.temp_c == 0.0f);
    assert(st.telemetry.gpu_mhz == 0u);
    assert(st.telemetry.cpu_mhz == 0u);
    assert(!st.telemetry.battery_charging);

#ifdef __linux__
    assert(argc >= 6);
    const char *hwmon_root = argv[1];
    const char *ps_root = argv[2];
    const char *cpu_freq_path = argv[3];
    const char *drm_root = argv[4];
    const char *empty_root = argv[5];

    assert(dock_poll_steamos_telemetry_from_roots(
        &st, 1000000000ULL, hwmon_root, ps_root, cpu_freq_path, drm_root));
    assert(fabsf(st.telemetry.apu_watts - 12.45f) < 0.05f);
    assert(fabsf(st.telemetry.temp_c - 64.5f) < 0.1f);
    assert(st.telemetry.battery_pct == 87);
    assert(st.telemetry.battery_charging);
    assert(st.telemetry.gpu_mhz == 1100u);
    assert(st.telemetry.cpu_mhz == 2800u);

    /* Update CPU frequency on disk; +0.5s call must be rate-limited */
    FILE *fp = fopen(cpu_freq_path, "wb");
    assert(fp != NULL);
    fputs("3500000\n", fp);
    fclose(fp);
    assert(!dock_poll_steamos_telemetry_from_roots(
        &st, 1500000000ULL, hwmon_root, ps_root, cpu_freq_path, drm_root));
    assert(st.telemetry.cpu_mhz == 2800u);

    /* +1.0s call refreshes telemetry */
    assert(dock_poll_steamos_telemetry_from_roots(
        &st, 2000000000ULL, hwmon_root, ps_root, cpu_freq_path, drm_root));
    assert(st.telemetry.cpu_mhz == 3500u);

    /* Missing sysfs roots / drm pp_dpm_sclk fallback */
    assert(dock_poll_steamos_telemetry_from_roots(
        &st, 3000000000ULL, empty_root, empty_root, "", drm_root));
    assert(st.telemetry.battery_pct == -1);
    assert(st.telemetry.apu_watts == 0.0f);
    assert(st.telemetry.gpu_mhz == 1200u);
    assert(st.telemetry.cpu_mhz == 0u);
#else
    (void)argc;
    (void)argv;
    assert(!dock_poll_steamos_telemetry_from_roots(
        &st, 1000000000ULL, "", "", "", ""));
    assert(st.telemetry.battery_pct == -1);
    assert(st.telemetry.apu_watts == 0.0f);
    assert(!dock_poll_steamos_telemetry_from_roots(
        &st, 1500000000ULL, "", "", "", ""));
#endif
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hwmon_root = tmp_path / "hwmon"
            k10_dir = hwmon_root / "hwmon5"
            amd_dir = hwmon_root / "hwmon6"
            k10_dir.mkdir(parents=True)
            amd_dir.mkdir(parents=True)
            (k10_dir / "name").write_text("k10temp\n", encoding="utf-8")
            (k10_dir / "temp1_input").write_text("64500\n", encoding="utf-8")
            (amd_dir / "name").write_text("amdgpu\n", encoding="utf-8")
            (amd_dir / "power1_average").write_text("12450000\n", encoding="utf-8")
            (amd_dir / "freq1_input").write_text("1100000000\n", encoding="utf-8")
            (amd_dir / "temp1_input").write_text("61000\n", encoding="utf-8")

            ps_root = tmp_path / "power_supply"
            bat_dir = ps_root / "BAT1"
            bat_dir.mkdir(parents=True)
            (bat_dir / "capacity").write_text("87\n", encoding="utf-8")
            (bat_dir / "status").write_text("Charging\n", encoding="utf-8")

            cpu_freq = tmp_path / "scaling_cur_freq"
            cpu_freq.write_text("2800000\n", encoding="utf-8")

            drm_root = tmp_path / "drm"
            sclk_dir = drm_root / "card0" / "device"
            sclk_dir.mkdir(parents=True)
            (sclk_dir / "pp_dpm_sclk").write_text("0: 400Mhz \n1: 1200Mhz *\n", encoding="utf-8")

            empty_root = tmp_path / "empty"
            empty_root.mkdir()

            c_path = tmp_path / "test_steamos_telemetry.c"
            exe = tmp_path / ("test_steamos_telemetry.exe" if sys.platform == "win32" else "test_steamos_telemetry")
            c_path.write_text(c_src, encoding="utf-8")
            cmd = [
                *self._cc,
                "-std=c99",
                "-O2",
                f"-I{REPO_ROOT / 'native_runner' / 'deck_hw'}",
                str(c_path),
                str(REPO_ROOT / "native_runner" / "deck_hw" / "dock_monitor.c"),
                "-o",
                str(exe),
            ]
            if sys.platform != "win32":
                cmd.append("-lm")
            subprocess.check_call(cmd)
            res = subprocess.run(
                [str(exe), str(hwmon_root), str(ps_root), str(cpu_freq), str(drm_root), str(empty_root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)

        main_c = (REPO_ROOT / "native_runner" / "src" / "main.c").read_text(encoding="utf-8")
        main_py = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
        drawer_tsx = (REPO_ROOT / "src" / "SimpleGameDrawer.tsx").read_text(encoding="utf-8")
        telemetry_keys = (
            "apu_watts",
            "temp_c",
            "battery_pct",
            "battery_charging",
            "gpu_mhz",
            "cpu_mhz",
        )
        self.assertIn("dock_poll_steamos_telemetry", main_c)
        for key in telemetry_keys:
            self.assertIn(key, main_c)
            self.assertIn(key, main_py)
            self.assertIn(key, drawer_tsx)
        self.assertIn("Performance Telemetry", drawer_tsx)

        dist_js = REPO_ROOT / "dist" / "index.js"
        if dist_js.is_file():
            dist_text = dist_js.read_text(encoding="utf-8")
            self.assertIn("Performance Telemetry", dist_text)
            for key in telemetry_keys:
                self.assertIn(key, dist_text)

    def test_decky_plugin_launch_spec_horizon_manifest_and_steamos_env(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import main as main_module

        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp) / "data"
            games_dir = data_root / "games"
            saves_dir = data_root / "saves"
            bin_dir = data_root / "bin"
            bin_dir.mkdir(parents=True)
            runner_bin = bin_dir / "deck-recomp-runner"
            runner_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

            tid = "01007EF00011E000"
            gdir = games_dir / tid
            gdir.mkdir(parents=True)
            multi_so = gdir / "libgame_multi.so"
            multi_so.write_bytes(b"\x7fELF")
            patches_bin = gdir / "patches.bin"
            patches_bin.write_bytes(b"RDPA\x00\x00\x00\x00")
            ro_bin = gdir / "rodata.bin"
            ro_bin.write_bytes(b"\x00" * 16)
            romfs_dir = gdir / "romfs"
            romfs_dir.mkdir()
            manifest = {
                "title_id": tid,
                "loads": [{"path": str(ro_bin), "va_hex": "0x7100100000"}],
                "init_arrays": [{"module": "main", "va_hex": "0x7100200000", "count": 3}],
                "entry_offs": "va:0x7200000100,init_arrays,va:0x7100000600",
                "romfs_dir": str(romfs_dir),
            }
            (gdir / "segments_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            tid_single = "0100000000001000"
            sdir = games_dir / tid_single
            sdir.mkdir(parents=True)
            (sdir / "libgame.so").write_bytes(b"\x7fELF")

            plugin = main_module.Plugin()
            sock_path = Path(tmp) / "deck-recomp.sock"
            bb_path = Path(tmp) / "blackbox.bin"
            with (
                patch.object(main_module, "DATA_ROOT", data_root),
                patch.object(main_module, "GAMES_DIR", games_dir),
                patch.object(main_module, "SAVES_DIR", saves_dir),
                patch.object(main_module, "RUNNER_BIN", runner_bin),
                patch.object(main_module, "RUNNER_PREV_BIN", bin_dir / "deck-recomp-runner.prev"),
                patch.object(main_module, "IPC_SOCK_PATH", str(sock_path)),
                patch.object(main_module, "BLACKBOX_SHM_PATH", bb_path),
                patch.dict(os.environ, {"RECOMPDECK_HEADLESS": "1"}, clear=False),
            ):
                state = asyncio.run(plugin.get_studio_state())
                found_ids = {g["title_id"]: g["status"] for g in state["games"]}
                self.assertEqual(found_ids[tid], "Ready")
                self.assertEqual(found_ids[tid_single], "Ready")

                args, env = plugin._build_launch_spec(tid)
                self.assertEqual(args[:5], [str(runner_bin), "--title-id", tid, "--lib", str(multi_so)])
                self.assertIn("--patches", args)
                self.assertIn(str(patches_bin), args)
                self.assertIn("--load", args)
                self.assertIn(f"{ro_bin}@0x7100100000", args)
                self.assertIn("--init-array", args)
                self.assertIn("0x7100200000:3", args)
                self.assertIn("--romfs", args)
                self.assertIn(str(romfs_dir), args)
                self.assertIn("--save-dir", args)
                self.assertEqual(env["RECOMPDECK_ENTRY_OFF"], "va:0x7200000100,init_arrays,va:0x7100000600")
                self.assertEqual(env["RECOMPDECK_DATA_DIR"], str(data_root))
                self.assertEqual(env["RECOMPDECK_SOCK_PATH"], str(sock_path))
                self.assertEqual(env["RECOMPDECK_BLACKBOX_PATH"], str(bb_path))

                args_single, env_single = plugin._build_launch_spec(tid_single)
                self.assertEqual(args_single[:3], [str(runner_bin), "--run", tid_single])
                self.assertIn("--save-dir", args_single)
                self.assertNotIn("RECOMPDECK_ENTRY_OFF", env_single)

    def test_c_live_docked_mode_and_appletoe_transitions(self) -> None:
        c_src = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include "dock_monitor.h"
#include "hle_kernel.h"
#include "hle/hle_services.h"

#define CHECK(cond, code) do { if (!(cond)) { fprintf(stderr, "CHECK failed line %d (code %d)\n", __LINE__, (code)); exit(code); } } while (0)

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_ASLR_BASE, 0x100000ULL },
};
const size_t GUEST_WINDOWS_COUNT = 1;

int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_sys_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}
void hle_nvdrv_reset(void) {}

static uint32_t query_am_u32(uint32_t cmd_id) {
    uint8_t tls[64] = {0};
    uint8_t pay[32] = {0};
    size_t pay_sz = 0;
    uint32_t out_h = 0, out_ch = 0, out_res = 0;
    HleCmifCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.handle = HLE_HANDLE_OE_COMMON_STATE;
    ctx.cmd_id = cmd_id;
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.payload = pay;
    ctx.payload_sz = &pay_sz;
    ctx.out_handle = &out_h;
    ctx.out_copy_handle = &out_ch;
    ctx.out_result = &out_res;
    CHECK(hle_svc_am_dispatch(&ctx) == 1 && out_res == 0u, 1);
    uint32_t val = 0;
    memcpy(&val, pay, 4);
    return val;
}

static void query_am_res(int32_t *out_w, int32_t *out_h) {
    uint8_t tls[64] = {0};
    uint8_t pay[32] = {0};
    size_t pay_sz = 0;
    uint32_t oh = 0, och = 0, ores = 0;
    HleCmifCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.handle = HLE_HANDLE_OE_COMMON_STATE;
    ctx.cmd_id = 60u;
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.payload = pay;
    ctx.payload_sz = &pay_sz;
    ctx.out_handle = &oh;
    ctx.out_copy_handle = &och;
    ctx.out_result = &ores;
    CHECK(hle_svc_am_dispatch(&ctx) == 1 && ores == 0u && pay_sz == 8u, 2);
    memcpy(out_w, pay, 4);
    memcpy(out_h, pay + 4, 4);
}

static uint32_t pop_oe_msg(void) {
    uint32_t msg = 0;
    CHECK(hle_internal_oe_pop_msg(&msg) == 1, 3);
    return msg;
}

int main(int argc, char **argv) {
    CHECK(argc >= 3, 4);
    const char *drm_disconnected = argv[1];
    const char *drm_hdmi_connected = argv[2];

    const uint64_t arena_sz = 0x10000000ULL;
    uint8_t *arena = (uint8_t *)mmap(
        NULL, (size_t)arena_sz, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0
    );
    CHECK(arena != MAP_FAILED, 5);
    hle_kernel_init(arena, arena_sz);

    /* Drain initial launch OE messages (15, 31) */
    CHECK(pop_oe_msg() == 15u, 6);
    CHECK(pop_oe_msg() == 31u, 7);
    uint32_t dummy = 0;
    CHECK(hle_internal_oe_pop_msg(&dummy) == 0, 8);

    /* Initial state is Handheld / Normal / 1280x720 */
    CHECK(query_am_u32(5u) == 0u, 9);
    CHECK(query_am_u32(6u) == 0u, 10);
    int32_t rw = 0, rh = 0;
    query_am_res(&rw, &rh);
    CHECK(rw == 1280 && rh == 720, 11);

    DockState st;
    dock_state_init(&st);
    dock_set_target_fps_cap(&st, 45u);
    bool changed = false;

#ifdef __linux__
    /* Internal eDP-1 connected alone must NOT trigger docked mode */
    CHECK(dock_poll_external_display_from_root(
        &st, 1000000000ULL, drm_disconnected, true, 0u, false, &changed), 12);
    CHECK(!changed && !st.external_display_connected, 13);
    CHECK(st.render_width == 1280u && st.render_height == 800u, 14);
    CHECK(!st.builtin_demoted_to_p2 && st.target_fps_cap == 45u, 15);

    /* +0.5s must be rate-limited */
    CHECK(!dock_poll_external_display_from_root(
        &st, 1500000000ULL, drm_hdmi_connected, true, 0u, false, &changed), 16);
    CHECK(!changed, 17);

    /* HDMI-A-1 appears at 2.0s: the change is pending until it stays stable for 2s */
    CHECK(dock_poll_external_display_from_root(
        &st, 2000000000ULL, drm_hdmi_connected, true, 0u, false, &changed), 46);
    CHECK(!changed && !st.external_display_connected, 47);
    CHECK(dock_poll_external_display_from_root(
        &st, 3000000000ULL, drm_hdmi_connected, true, 0u, false, &changed), 48);
    CHECK(!changed && !st.external_display_connected, 49);

    /* Stable for 2.0s: switches to 1080p + FSR + P2 demotion */
    CHECK(dock_poll_external_display_from_root(
        &st, 4000000000ULL, drm_hdmi_connected, true, 0u, false, &changed), 18);
    CHECK(changed && st.external_display_connected, 19);
    CHECK(st.render_width == 1920u && st.render_height == 1080u, 20);
    CHECK(st.fsr_enabled && st.builtin_demoted_to_p2, 21);
    CHECK(st.target_fps_cap == 45u, 22);

    /* Push docked transition to appletOE */
    hle_oe_set_docked_mode(st.external_display_connected);
    CHECK(query_am_u32(5u) == 1u, 23);
    CHECK(query_am_u32(6u) == 1u, 24);
    query_am_res(&rw, &rh);
    CHECK(rw == 1920 && rh == 1080, 25);
    CHECK(pop_oe_msg() == 30u, 26); /* OperationModeChanged */
    CHECK(pop_oe_msg() == 31u, 27); /* PerformanceModeChanged */
    CHECK(hle_internal_oe_pop_msg(&dummy) == 0, 28);

    /* Redundant docked call must NOT spam OE messages */
    hle_oe_set_docked_mode(true);
    CHECK(hle_internal_oe_pop_msg(&dummy) == 0, 29);

    /* A short unplug (cable wiggle) that comes back within 2s changes nothing */
    CHECK(dock_poll_external_display_from_root(
        &st, 5000000000ULL, drm_disconnected, true, 0u, false, &changed), 50);
    CHECK(!changed && st.external_display_connected, 51);
    CHECK(dock_poll_external_display_from_root(
        &st, 6000000000ULL, drm_hdmi_connected, true, 0u, false, &changed), 52);
    CHECK(!changed && st.external_display_connected, 53);

    /* Undock transition 1 -> 0 after 2s of stable disconnection */
    CHECK(dock_poll_external_display_from_root(
        &st, 7000000000ULL, drm_disconnected, true, 0u, false, &changed), 54);
    CHECK(!changed && st.external_display_connected, 55);
    CHECK(dock_poll_external_display_from_root(
        &st, 9000000000ULL, drm_disconnected, true, 0u, false, &changed), 30);
    CHECK(changed && !st.external_display_connected, 31);
    CHECK(st.render_width == 1280u && st.render_height == 800u, 32);
    CHECK(!st.fsr_enabled && !st.builtin_demoted_to_p2, 33);
    hle_oe_set_docked_mode(false);
    CHECK(query_am_u32(5u) == 0u, 34);
    CHECK(query_am_u32(6u) == 0u, 35);
    query_am_res(&rw, &rh);
    CHECK(rw == 1280 && rh == 720, 36);
    CHECK(pop_oe_msg() == 30u, 37);
    CHECK(pop_oe_msg() == 31u, 38);
#else
    (void)drm_disconnected;
    (void)drm_hdmi_connected;
    CHECK(dock_poll_external_display_from_root(
        &st, 1000000000ULL, "", true, 0u, false, &changed), 40);
    CHECK(!changed && !st.external_display_connected, 41);
    hle_oe_set_docked_mode(true);
    CHECK(query_am_u32(5u) == 1u && query_am_u32(6u) == 1u, 42);
    CHECK(pop_oe_msg() == 30u && pop_oe_msg() == 31u, 43);
    hle_oe_set_docked_mode(false);
    CHECK(query_am_u32(5u) == 0u && query_am_u32(6u) == 0u, 44);
    CHECK(pop_oe_msg() == 30u && pop_oe_msg() == 31u, 45);
#endif

    /* A console profile without an internal panel always reports docked, without debounce */
    DockState console;
    dock_state_init(&console);
    console.device_profile = DECK_PROFILE_STEAM_MACHINE_2026;
    CHECK(dock_poll_external_display_from_root(
        &console, 1000000000ULL, drm_disconnected, false, 0u, false, &changed), 56);
    CHECK(changed && console.external_display_connected, 57);
    CHECK(console.render_width == 1920u && console.render_height == 1080u, 58);

    munmap(arena, (size_t)arena_sz);
    printf("LIVE_DOCK_MODE_OK\n");
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            drm_off = tmp_path / "drm_off"
            (drm_off / "card0-eDP-1").mkdir(parents=True)
            (drm_off / "card0-eDP-1" / "status").write_text("connected\n", encoding="utf-8")
            (drm_off / "card0-HDMI-A-1").mkdir(parents=True)
            (drm_off / "card0-HDMI-A-1" / "status").write_text("disconnected\n", encoding="utf-8")

            drm_on = tmp_path / "drm_on"
            (drm_on / "card0-eDP-1").mkdir(parents=True)
            (drm_on / "card0-eDP-1" / "status").write_text("connected\n", encoding="utf-8")
            (drm_on / "card0-HDMI-A-1").mkdir(parents=True)
            (drm_on / "card0-HDMI-A-1" / "status").write_text("connected\n", encoding="utf-8")

            c_path = tmp_path / "test_live_dock.c"
            exe = tmp_path / ("test_live_dock.exe" if sys.platform == "win32" else "test_live_dock")
            c_path.write_text(c_src, encoding="utf-8")
            srcs = [
                str(REPO_ROOT / "native_runner" / "deck_hw" / "dock_monitor.c"),
                str(REPO_ROOT / "native_runner" / "src" / "hle_kernel.c"),
                str(REPO_ROOT / "native_runner" / "src" / "hle" / "hle_mem.c"),
                str(REPO_ROOT / "native_runner" / "src" / "hle" / "hle_svc_am.c"),
            ]
            cmd = [*self._cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]
            if sys.platform == "win32":
                cmd += [
                    "-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX",
                    f"-I{REPO_ROOT / 'native_runner' / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                ]
            else:
                cmd += ["-pthread"]
            cmd += [
                f"-I{REPO_ROOT / 'native_runner' / 'include'}",
                f"-I{REPO_ROOT / 'native_runner' / 'deck_hw'}",
                f"-I{REPO_ROOT / 'native_runner' / 'src'}",
                str(c_path),
                *srcs,
                "-o", str(exe),
            ]
            if sys.platform == "win32":
                cmd += ["-lws2_32"]
            subprocess.check_call(cmd)
            env = dict(os.environ)
            env.pop("RECOMPDECK_FORCE_DOCKED", None)
            res = subprocess.run(
                [str(exe), str(drm_off), str(drm_on)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("LIVE_DOCK_MODE_OK", res.stdout)

        main_c = (REPO_ROOT / "native_runner" / "src" / "main.c").read_text(encoding="utf-8")
        for sym in ("host_poll_dock_mode", "dock_poll_external_display", "hle_oe_set_docked_mode"):
            self.assertIn(sym, main_c)
        dock_c = (REPO_ROOT / "native_runner" / "deck_hw" / "dock_monitor.c").read_text(encoding="utf-8")
        self.assertIn("RECOMPDECK_FORCE_DOCKED", dock_c)
        self.assertIn("dock_update_display_and_controller", dock_c)

    def test_decky_launch_safety_ownership_and_signal_errno(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import main as main_module

        plugin = main_module.Plugin()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            games_dir = data_root / "games"
            saves_dir = data_root / "saves"
            runner_bin = root / "deck-recomp-runner"
            runner_bin.write_bytes(b"ELF")

            tid = "01007EF00011E000"
            gdir = games_dir / tid
            gdir.mkdir(parents=True)
            opt3_so = gdir / "libgame_multi_opt3.so"
            opt2_so = gdir / "libgame_multi_opt2.so"
            opt_so = gdir / "libgame_multi_opt.so"
            multi_so = gdir / "libgame_multi.so"
            opt3_so.write_bytes(b"OPT3")
            opt2_so.write_bytes(b"OPT2")
            opt_so.write_bytes(b"OPT1")
            multi_so.write_bytes(b"BASE")
            patch_romfs = gdir / "patch_romfs"
            patch_romfs.mkdir()
            dlc_dir = gdir / "dlc"
            dlc_dir.mkdir()

            chowned = []
            resumed = []
            with (
                patch.object(main_module, "DATA_ROOT", data_root),
                patch.object(main_module, "GAMES_DIR", games_dir),
                patch.object(main_module, "SAVES_DIR", saves_dir),
                patch.object(main_module, "RUNNER_BIN", runner_bin),
                patch.object(main_module, "chown_deck", lambda p, recursive=False: chowned.append(Path(p))),
                patch.object(plugin, "_resume_builds", lambda: resumed.append(True)),
                patch.object(asyncio, "create_subprocess_exec", side_effect=PermissionError("no exec")),
            ):
                state = asyncio.run(plugin.get_studio_state())
                self.assertEqual([g["title_id"] for g in state["games"]], [tid])

                args, env = plugin._build_launch_spec(tid)
                self.assertEqual(args[4], str(opt3_so))
                self.assertEqual(env["RECOMPDECK_PATCH_ROMFS_DIR"], str(patch_romfs))
                self.assertEqual(env["RECOMPDECK_DLC_DIR"], str(dlc_dir))

                opt3_so.unlink()
                args_opt2, _ = plugin._build_launch_spec(tid)
                self.assertEqual(args_opt2[4], str(opt2_so))

                opt2_so.unlink()
                args_opt, _ = plugin._build_launch_spec(tid)
                self.assertEqual(args_opt[4], str(opt_so))

                ok = asyncio.run(plugin.launch_game(tid))
                self.assertFalse(ok)
                self.assertFalse(plugin._game_running)
                self.assertIsNone(plugin._current_title_id)
                self.assertEqual(resumed, [True])
                self.assertIn(data_root, chowned)

        main_c = (REPO_ROOT / "native_runner" / "src" / "main.c").read_text(encoding="utf-8")
        self.assertIn("int saved_errno = errno;", main_c)
        self.assertIn("errno = saved_errno;", main_c)
        self.assertIn("g_signal_stop_efd = ipc_ctx.stop_efd;", main_c)

    def test_plugin_runtime_flags_and_pipeline_cache(self) -> None:
        import main as main_module

        plugin = main_module.Plugin()
        with tempfile.TemporaryDirectory() as td:
            data_root = Path(td) / "data"
            games_dir = data_root / "games"
            tid = "0100000000010000"
            game_dir = games_dir / tid
            game_dir.mkdir(parents=True)
            (game_dir / "libgame.so").write_bytes(b"so")
            (game_dir / "dlc").mkdir()
            (game_dir / "patch_romfs").mkdir()
            settings_path = data_root / "settings.json"
            cache_path = data_root / "vk_pipeline_cache.bin"

            with (
                patch.object(main_module, "DATA_ROOT", data_root),
                patch.object(main_module, "GAMES_DIR", games_dir),
                patch.object(main_module, "SAVES_DIR", data_root / "saves"),
                patch.object(main_module, "SETTINGS_PATH", settings_path),
                patch.object(main_module, "PIPELINE_CACHE_PATH", cache_path),
                patch.object(main_module, "chown_deck", lambda *_a, **_kw: None),
            ):
                # Default settings
                defaults = asyncio.run(plugin.get_plugin_settings())
                self.assertEqual(defaults["enable_compute"], "auto")
                self.assertEqual(defaults["zero_copy"], "auto")
                self.assertEqual(defaults["crash_trace"], "auto")
                self.assertEqual(defaults["force_docked"], "auto")

                # Reject invalid keys / values
                self.assertFalse(asyncio.run(plugin.set_runtime_flag("unknown_key", "1")))
                self.assertFalse(asyncio.run(plugin.set_runtime_flag("enable_compute", "invalid")))

                # Persist valid flags (string, bool, docked/handheld aliases)
                self.assertTrue(asyncio.run(plugin.set_runtime_flag("enable_compute", "1")))
                self.assertTrue(asyncio.run(plugin.set_runtime_flag("zero_copy", False)))
                self.assertTrue(asyncio.run(plugin.set_runtime_flag("crash_trace", True)))
                self.assertTrue(asyncio.run(plugin.set_runtime_flag("force_docked", "docked")))

                # Verify reload from disk
                reloaded = main_module.Plugin()
                reloaded._load_settings()
                loaded_settings = asyncio.run(reloaded.get_plugin_settings())
                self.assertEqual(loaded_settings["enable_compute"], "1")
                self.assertEqual(loaded_settings["zero_copy"], "0")
                self.assertEqual(loaded_settings["crash_trace"], "1")
                self.assertEqual(loaded_settings["force_docked"], "1")

                # Verify _build_launch_spec wires env vars
                _, env = reloaded._build_launch_spec(tid)
                self.assertEqual(env["RECOMPDECK_ENABLE_COMPUTE"], "1")
                self.assertEqual(env["RECOMPDECK_ZERO_COPY"], "0")
                self.assertEqual(env["RECOMPDECK_CRASH_TRACE"], "1")
                self.assertEqual(env["RECOMPDECK_FORCE_DOCKED"], "1")

                # Verify studio state exposes has_dlc / has_patch_romfs
                studio = asyncio.run(reloaded.get_studio_state())
                self.assertEqual(len(studio["games"]), 1)
                self.assertTrue(studio["games"][0]["has_dlc"])
                self.assertTrue(studio["games"][0]["has_patch_romfs"])

                # Pipeline cache info / clear
                info_missing = asyncio.run(reloaded.get_pipeline_cache_info())
                self.assertFalse(info_missing["exists"])
                self.assertEqual(info_missing["size_bytes"], 0)

                cache_path.write_bytes(b"x" * 2048)
                info_present = asyncio.run(reloaded.get_pipeline_cache_info())
                self.assertTrue(info_present["exists"])
                self.assertEqual(info_present["size_bytes"], 2048)

                cleared = asyncio.run(reloaded.clear_pipeline_cache())
                self.assertTrue(cleared["ok"])
                self.assertEqual(cleared["cleared_bytes"], 2048)
                self.assertFalse(cache_path.exists())

    def test_plugin_banner_and_installer_script(self) -> None:
        meta = json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))
        image_rel = meta.get("publish", {}).get("image", "")
        self.assertTrue(image_rel, "plugin.json publish.image must be set")
        image_path = REPO_ROOT / image_rel
        self.assertTrue(image_path.is_file(), f"Missing banner image: {image_rel}")
        self.assertIn("<svg", image_path.read_text(encoding="utf-8"))

        pkg_py = (REPO_ROOT / "scripts" / "package_decky_plugin.py").read_text(encoding="utf-8")
        self.assertIn(image_rel, pkg_py)

        installer = REPO_ROOT / "scripts" / "install_decky_plugin.sh"
        raw = installer.read_bytes()
        self.assertNotIn(b"\r", raw, "install_decky_plugin.sh must use LF endings")
        self.assertIn(b"plugin_loader.service", raw)


if __name__ == "__main__":
    unittest.main()
