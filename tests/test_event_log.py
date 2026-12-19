# SPDX-License-Identifier: MIT
"""Behaviour of the organized build/session log tree (py_modules/event_log.py) and its use by the plugin."""
import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from py_modules.event_log import EventLog, describe_exit, tail_lines


class EventLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name) / "logs"
        self.log = EventLog(self.root, tree_cap_bytes=10_000)
        self.log.start()

    def tearDown(self) -> None:
        self.log.stop()
        self._td.cleanup()

    def test_start_creates_layout_and_readme(self) -> None:
        for sub in ("plugin", "events", "sessions", "builds", "crashes"):
            self.assertTrue((self.root / sub).is_dir(), sub)
        self.assertIn("sessions/", (self.root / "README.txt").read_text(encoding="utf-8"))

    def test_events_are_appended_as_json_lines_per_day(self) -> None:
        ts = time.mktime((2026, 12, 19, 12, 0, 0, 0, 0, -1))
        self.log.event("launch", now=ts, title_id="0123456789ABCDEF", pid=42)
        self.log.event("session_end", now=ts + 5, title_id="0123456789ABCDEF", result="exit 0")
        lines = (self.root / "events" / "2026-12-19.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        self.assertEqual([r["event"] for r in records], ["launch", "session_end"])
        self.assertEqual(records[0]["pid"], 42)
        self.assertEqual(records[0]["time"], "2026-12-19T12:00:00")

    def test_run_log_has_header_and_safe_name(self) -> None:
        path, f = self.log.open_run_log("sessions", "../evil id", header=["title x"])
        self.assertIsNotNone(f)
        f.write(b"runner output\n")
        f.close()
        self.assertEqual(path.parent, self.root / "sessions")
        self.assertNotIn("/", path.name.split("_", 1)[1])
        self.assertTrue(path.name.endswith("evil_id.log"))
        self.assertEqual(path.read_text(encoding="utf-8"), "# title x\nrunner output\n")
        with self.assertRaises(ValueError):
            self.log.open_run_log("elsewhere", "x")

    def test_crash_summary_keeps_exit_reason_and_tail(self) -> None:
        path, f = self.log.open_run_log("sessions", "T")
        f.write("".join(f"line {i}\n" for i in range(500)).encode())
        f.close()
        crash = self.log.write_crash_summary("T", -11, 12.34, path, extra={"blackbox_events": 3})
        data = json.loads(crash.read_text(encoding="utf-8"))
        self.assertEqual(data["result"], "signal SIGSEGV (11)")
        self.assertEqual(data["duration_s"], 12.3)
        self.assertEqual(len(data["last_lines"]), 200)
        self.assertEqual(data["last_lines"][-1], "line 499")
        self.assertEqual(data["blackbox_events"], 3)

    def test_cap_removes_oldest_files_but_keeps_protected(self) -> None:
        old = self.root / "builds" / "old.log"
        live = self.root / "sessions" / "live.log"
        new = self.root / "builds" / "new.log"
        for i, p in enumerate((live, old, new)):
            p.write_bytes(b"x" * 6000)
            os.utime(p, (1000 + i, 1000 + i))
        removed = self.log.enforce_cap(keep=[live])
        self.assertGreaterEqual(removed, 6000)
        self.assertTrue(live.exists(), "a log still being written must survive")
        self.assertFalse(old.exists())
        self.assertTrue((self.root / "README.txt").exists())

    def test_plugin_log_rotates(self) -> None:
        import py_modules.event_log as ev
        with patch.object(ev, "PLUGIN_LOG_MAX_BYTES", 200):
            for i in range(40):
                self.log.info(f"message {i:03d} " + "x" * 20)
        plugin_dir = self.root / "plugin"
        self.assertTrue((plugin_dir / "plugin.log").is_file())
        self.assertTrue((plugin_dir / "plugin.log.1").is_file())
        self.assertFalse((plugin_dir / "plugin.log.6").exists())
        self.assertIn("message 039", (plugin_dir / "plugin.log").read_text(encoding="utf-8"))

    def test_live_log_is_trimmed_and_created_files_reach_the_hook(self) -> None:
        created = []
        log = EventLog(self.root / "hooked", on_create=created.append)
        log.start()
        path, f = log.open_run_log("sessions", "T", header=["h"])
        f.write(b"y" * 5000)
        f.flush()
        self.assertTrue(log.trim_live_log(path, limit=1000))
        f.write(b"after\n")
        f.close()
        text = path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("# truncated"))
        self.assertTrue(text.endswith("after\n"))
        self.assertFalse(log.trim_live_log(path, limit=10_000))
        log.event("launch", title_id="T")
        self.assertIn(path, created)
        self.assertTrue(any(p.suffix == ".jsonl" for p in created))

    def test_events_are_not_written_before_start(self) -> None:
        log = EventLog(self.root / "idle")
        log.event("launch", title_id="T")
        self.assertFalse((self.root / "idle" / "events").exists())

    def test_describe_exit_and_tail(self) -> None:
        self.assertEqual(describe_exit(0), "exit 0")
        self.assertEqual(describe_exit(3), "exit 3")
        self.assertEqual(describe_exit(-15), "signal SIGTERM (15)")
        self.assertEqual(describe_exit(-200), "signal 200")
        self.assertEqual(describe_exit(None), "unknown")
        self.assertEqual(tail_lines(self.root / "missing.log", 5), [])


@unittest.skipIf(sys.platform == "win32", "plugin process launch is POSIX-only")
class PluginSessionLogTests(unittest.TestCase):
    def test_runner_output_and_abnormal_exit_are_logged(self) -> None:
        import main as main_module

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fake_runner = tdp / "runner"
            fake_runner.write_text("placeholder", encoding="utf-8")
            plugin = main_module.Plugin()
            plugin._event_log = EventLog(tdp / "logs")
            plugin._event_log.start()
            script = "import sys; print('runner says hello'); sys.stdout.flush(); sys.exit(3)"
            env = dict(os.environ, RECOMPDECK_SAVE_DIR=str(tdp / "saves"), RECOMPDECK_HEADLESS="1")

            async def no_sync(*_a, **_k):
                return None

            async def run() -> None:
                with patch.object(main_module, "RUNNER_BIN", fake_runner), \
                     patch.object(main_module, "DATA_ROOT", tdp / "data"), \
                     patch.object(main_module, "BLACKBOX_SHM_PATH", tdp / "no_blackbox.bin"), \
                     patch.object(plugin, "_build_launch_spec", return_value=([sys.executable, "-c", script], env)), \
                     patch.object(plugin, "_flush_pending_sync", no_sync), \
                     patch.object(main_module, "deck_proc_kwargs", lambda: {}):
                    self.assertTrue(await plugin.launch_game("0123456789ABCDEF"))
                    for _ in range(100):
                        if not plugin._game_running:
                            break
                        await asyncio.sleep(0.05)
                    self.assertFalse(plugin._game_running)

            asyncio.run(run())
            plugin._event_log.stop()

            sessions = list((tdp / "logs" / "sessions").glob("*_0123456789ABCDEF.log"))
            self.assertEqual(len(sessions), 1)
            text = sessions[0].read_text(encoding="utf-8")
            self.assertIn("# title 0123456789ABCDEF", text)
            self.assertIn("runner says hello", text)
            crashes = list((tdp / "logs" / "crashes").glob("*.json"))
            self.assertEqual(len(crashes), 1)
            crash = json.loads(crashes[0].read_text(encoding="utf-8"))
            self.assertEqual(crash["result"], "exit 3")
            self.assertIn("runner says hello", crash["last_lines"])
            events = []
            for f in (tdp / "logs" / "events").glob("*.jsonl"):
                events += [json.loads(line)["event"] for line in f.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events, ["launch", "session_end", "crash"])

    def _plugin_env(self, tdp):
        import main as main_module
        plugin = main_module.Plugin()
        plugin._event_log = EventLog(tdp / "logs")
        plugin._event_log.start()
        env = dict(os.environ, RECOMPDECK_SAVE_DIR=str(tdp / "saves"), RECOMPDECK_HEADLESS="1")
        return main_module, plugin, env

    def _events(self, tdp):
        out = []
        for f in (tdp / "logs" / "events").glob("*.jsonl"):
            out += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
        return out

    def test_user_stop_is_not_a_crash_and_second_launch_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            main_module, plugin, env = self._plugin_env(tdp)
            fake_runner = tdp / "runner"
            fake_runner.write_text("placeholder", encoding="utf-8")
            # Exits non-zero on SIGTERM, like the runner's own handler.
            script = ("import signal, sys, time\n"
                      "signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))\n"
                      "print('ready', flush=True)\n"
                      "time.sleep(30)\n")

            async def no_sync(*_a, **_k):
                return None

            async def run() -> None:
                with patch.object(main_module, "RUNNER_BIN", fake_runner), \
                     patch.object(main_module, "DATA_ROOT", tdp / "data"), \
                     patch.object(main_module, "BLACKBOX_SHM_PATH", tdp / "no_blackbox.bin"), \
                     patch.object(plugin, "_build_launch_spec", return_value=([sys.executable, "-c", script], env)), \
                     patch.object(plugin, "_flush_pending_sync", no_sync), \
                     patch.object(main_module, "deck_proc_kwargs", lambda: {}):
                    self.assertTrue(await plugin.launch_game("0123456789ABCDEF"))
                    self.assertFalse(await plugin.launch_game("FEDCBA9876543210"))
                    await asyncio.sleep(0.5)
                    self.assertTrue(await plugin.stop_game())
                    for _ in range(100):
                        if not plugin._game_running:
                            break
                        await asyncio.sleep(0.05)
                    self.assertFalse(plugin._game_running)

            asyncio.run(run())
            plugin._event_log.stop()
            events = self._events(tdp)
            kinds = [e["event"] for e in events]
            self.assertEqual(kinds, ["launch", "launch_failed", "stop_requested", "session_end"])
            self.assertEqual(events[1]["reason"], "already_running")
            self.assertTrue(events[3]["stopped_by_user"])
            self.assertEqual(list((tdp / "logs" / "crashes").glob("*.json")), [])
            self.assertIsNone(plugin._session_log_file)

    def test_missing_runner_is_logged(self) -> None:
        import main as main_module

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            plugin = main_module.Plugin()
            plugin._event_log = EventLog(tdp / "logs")
            plugin._event_log.start()
            with patch.object(main_module, "RUNNER_BIN", tdp / "absent"):
                self.assertFalse(asyncio.run(plugin.launch_game("0123456789ABCDEF")))
            plugin._event_log.stop()
            lines = []
            for f in (tdp / "logs" / "events").glob("*.jsonl"):
                lines += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["event"] for r in lines], ["launch_failed"])
            self.assertEqual(lines[0]["reason"], "runner_missing")


if __name__ == "__main__":
    unittest.main()
