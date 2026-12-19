# SPDX-License-Identifier: MIT
"""
Extracted-folder-only input, removed network upload surface, hardened live
console and crash-safe LAN restore ordering.
"""
import asyncio
import base64
import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import main as main_module
from py_modules.diagnostics import (
    HleSpoofRegistry,
    generate_console_token,
    start_live_console_server,
)

TOKEN = "unit-test-session-token"


class StartTitleBuildInputTests(unittest.TestCase):
    def _build(self, plugin: main_module.Plugin, source: str) -> Dict[str, Any]:
        return asyncio.run(plugin.start_title_build("0100000000010000", source))

    def test_container_package_files_are_refused(self) -> None:
        plugin = main_module.Plugin()
        with tempfile.TemporaryDirectory() as td:
            for name in ("game.nsp", "GAME.XCI", "game.nsz", "game.xcz"):
                pkg = Path(td) / name
                pkg.write_bytes(b"\x00" * 16)
                res = self._build(plugin, str(pkg))
                self.assertEqual(res["status"], "error", name)
                self.assertEqual(res["error_code"], "unsupported_input", name)
                self.assertIn("extract", res["message"].lower(), name)

    def test_other_non_directory_inputs_are_refused(self) -> None:
        plugin = main_module.Plugin()
        with tempfile.TemporaryDirectory() as td:
            plain_file = Path(td) / "main.bin"
            plain_file.write_bytes(b"\x00")
            for source in (str(plain_file), str(Path(td) / "missing"), "", "   ", ".", "relative/folder"):
                res = self._build(plugin, source)
                self.assertEqual(res["status"], "error", source)
                self.assertEqual(res["error_code"], "unsupported_input", source)
                self.assertIn("extract", res["message"].lower(), source)

    def test_directory_input_does_not_crash_and_writes_nothing(self) -> None:
        plugin = main_module.Plugin()
        with tempfile.TemporaryDirectory() as td:
            data_root = Path(td) / "data"
            folder = Path(td) / "extracted_game"
            folder.mkdir()
            with (
                patch.object(main_module, "DATA_ROOT", data_root),
                patch.object(main_module, "GAMES_DIR", data_root / "games"),
            ):
                res = self._build(plugin, str(folder))
            self.assertEqual(res["status"], "error")
            self.assertEqual(res["error_code"], "folder_build_unavailable")
            self.assertTrue(res["message"])
            self.assertFalse(data_root.exists())
            self.assertIsNone(plugin._build_active_title)

    def test_build_is_blocked_during_gameplay(self) -> None:
        plugin = main_module.Plugin()
        plugin._game_running = True
        self.assertEqual(self._build(plugin, "anything")["status"], "blocked_during_gameplay")


class RemovedSurfaceTests(unittest.TestCase):
    def test_plugin_no_longer_offers_key_import_or_upload_server(self) -> None:
        for rpc in ("run_auto_discovery_import", "toggle_web_dropzone"):
            self.assertFalse(hasattr(main_module.Plugin, rpc), rpc)
        self.assertFalse(hasattr(main_module, "KEYS_DIR"))
        self.assertFalse(hasattr(main_module, "UPLOADS_DIR"))

    def test_studio_state_reports_no_keys_or_uploads(self) -> None:
        plugin = main_module.Plugin()
        with tempfile.TemporaryDirectory() as td:
            games_dir = Path(td) / "games"
            with patch.object(main_module, "GAMES_DIR", games_dir):
                state = asyncio.run(plugin.get_studio_state())
        for removed in ("keys_present", "uploads", "dropzone_active"):
            self.assertNotIn(removed, state)
        self.assertEqual(state["games"], [])

    def test_saved_upload_flag_is_ignored_and_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            settings_path = Path(td) / "settings.json"
            settings_path.write_text(json.dumps({"dropzone_enabled": True}), encoding="utf-8")
            with (
                patch.object(main_module, "SETTINGS_PATH", settings_path),
                patch.object(main_module, "chown_deck", lambda *_a, **_kw: None),
            ):
                plugin = main_module.Plugin()
                plugin._load_settings()
                plugin._save_settings()
                settings = asyncio.run(plugin.get_plugin_settings())
            self.assertNotIn("dropzone_enabled", settings)
            self.assertNotIn("dropzone_enabled", json.loads(settings_path.read_text(encoding="utf-8")))


class _FakeServer:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None


class LiveConsoleLifecycleTests(unittest.TestCase):
    def test_console_never_auto_starts_from_saved_settings(self) -> None:
        started: List[Dict[str, Any]] = []

        async def _fake_start(*args: Any, **kwargs: Any) -> _FakeServer:
            started.append(kwargs)
            return _FakeServer()

        async def _no_sleep_watch(self: main_module.Plugin) -> None:
            return None

        with tempfile.TemporaryDirectory() as td:
            data_root = Path(td) / "data"
            settings_path = data_root / "settings.json"
            data_root.mkdir()
            settings_path.write_text(json.dumps({"developer_mode": True, "telemetry_mode": 3}), encoding="utf-8")
            dirs = {
                "DATA_ROOT": data_root,
                "BIN_DIR": data_root / "bin",
                "GAMES_DIR": data_root / "games",
                "SAVES_DIR": data_root / "saves",
                "LOGS_DIR": data_root / "logs",
                "CACHE_DIR": data_root / "cache",
                "LAN_COLD_DIR": data_root / "lan_archive",
                "SETTINGS_PATH": settings_path,
            }
            with (
                patch.multiple(main_module, **dirs),
                patch.object(main_module, "chown_deck", lambda *_a, **_kw: None),
                patch.object(main_module, "install_hid_udev_rule", lambda *_a, **_kw: False),
                patch.object(main_module, "start_live_console_server", _fake_start),
                patch.object(main_module.Plugin, "_watch_prepare_for_sleep", _no_sleep_watch),
                patch.object(main_module.Plugin, "_ipc_request", side_effect=OSError("no runner")),
            ):
                plugin = main_module.Plugin()

                async def _flow() -> None:
                    await plugin._main()
                    self.assertTrue(plugin._developer_mode)
                    self.assertEqual(plugin._telemetry_mode, 3)
                    self.assertEqual(started, [])
                    self.assertFalse((await plugin.get_live_console_info())["active"])

                    # Re-enabling Developer Mode alone does not start it either.
                    await plugin.set_developer_mode(True)
                    self.assertEqual(started, [])

                    # An explicit console telemetry mode choice starts it with a fresh token.
                    await plugin.set_telemetry_mode(2)
                    self.assertEqual(len(started), 1)
                    token = started[0]["token"]
                    self.assertGreaterEqual(len(token), 32)
                    info = await plugin.get_live_console_info()
                    self.assertTrue(info["active"])
                    self.assertTrue(info["url"].startswith("http://127.0.0.1:"))
                    self.assertTrue(info["url"].endswith(f"?token={token}"))

                    # Leaving Developer Mode stops it and forgets the token.
                    await plugin.set_developer_mode(False)
                    self.assertIsNone(plugin._live_console_server)
                    self.assertEqual(await plugin.get_live_console_info(), {"active": False, "url": ""})

                asyncio.run(_flow())


def _ws_upgrade_request(port: int, target: str, extra_headers: str = "") -> bytes:
    key = base64.b64encode(b"recompdeck-unit!").decode("ascii")
    return (
        f"GET {target} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n{extra_headers}\r\n"
    ).encode("ascii")


def _masked_frame(opcode: int, payload: bytes) -> bytes:
    mask = b"\x01\x02\x03\x04"
    n = len(payload)
    hdr = bytes([0x80 | opcode, 0x80 | n]) if n < 126 else bytes([0x80 | opcode, 0x80 | 126]) + struct.pack(">H", n)
    return hdr + mask + bytes(b ^ mask[i & 3] for i, b in enumerate(payload))


async def _read_status_and_headers(reader: asyncio.StreamReader) -> Tuple[int, bytes]:
    status_line = await asyncio.wait_for(reader.readline(), timeout=3.0)
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=3.0)
        if line in (b"", b"\r\n"):
            break
    return int(status_line.split()[1]), status_line


async def _read_server_frame(reader: asyncio.StreamReader) -> Tuple[int, bytes]:
    hdr = await asyncio.wait_for(reader.readexactly(2), timeout=3.0)
    n = hdr[1] & 0x7F
    if n == 126:
        n = struct.unpack(">H", await reader.readexactly(2))[0]
    elif n == 127:
        n = struct.unpack(">Q", await reader.readexactly(8))[0]
    return hdr[0] & 0x0F, await reader.readexactly(n)


class LiveConsoleSecurityTests(unittest.TestCase):
    def _run(self, scenario, **server_kwargs: Any) -> HleSpoofRegistry:
        registry = HleSpoofRegistry()

        async def _outer() -> None:
            with tempfile.TemporaryDirectory() as td:
                srv = await start_live_console_server(
                    Path(td) / "bb.bin",
                    registry,
                    token=TOKEN,
                    host="127.0.0.1",
                    port=0,
                    stream_interval_sec=0.05,
                    **server_kwargs,
                )
                port = srv.sockets[0].getsockname()[1]
                try:
                    await scenario(port)
                finally:
                    srv.close()
                    await srv.wait_closed()

        asyncio.run(_outer())
        return registry

    async def _request(self, port: int, raw: bytes) -> Tuple[int, bytes]:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(raw)
            await writer.drain()
            status, _ = await _read_status_and_headers(reader)
            body = await asyncio.wait_for(reader.read(), timeout=3.0)
            return status, body
        finally:
            writer.close()

    def _post_spoof(self, port: int, body: bytes, headers: str = "") -> bytes:
        return (
            f"POST /spoof HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n{headers}\r\n"
        ).encode("ascii") + body

    def test_server_refuses_non_loopback_bind_and_missing_token(self) -> None:
        async def _try(**kwargs: Any) -> None:
            await start_live_console_server(Path("unused.bin"), HleSpoofRegistry(), port=0, **kwargs)

        with self.assertRaises(ValueError):
            asyncio.run(_try(token=TOKEN, host="0.0.0.0"))
        with self.assertRaises(ValueError):
            asyncio.run(_try(token=""))

    def test_generated_tokens_are_random_and_long(self) -> None:
        a, b = generate_console_token(), generate_console_token()
        self.assertNotEqual(a, b)
        self.assertGreaterEqual(len(a), 32)

    def test_websocket_upgrade_requires_token(self) -> None:
        statuses: Dict[str, int] = {}

        async def scenario(port: int) -> None:
            statuses["none"], _ = await self._request(port, _ws_upgrade_request(port, "/ws"))
            statuses["wrong"], _ = await self._request(port, _ws_upgrade_request(port, "/ws?token=wrong"))
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(_ws_upgrade_request(port, f"/ws?token={TOKEN}"))
                await writer.drain()
                statuses["good"], _ = await _read_status_and_headers(reader)
                opcode, payload = await _read_server_frame(reader)
                self.assertEqual(opcode, 0x1)
                self.assertEqual(json.loads(payload)["type"], "blackbox_stream")
            finally:
                writer.close()

        self._run(scenario)
        self.assertEqual(statuses, {"none": 401, "wrong": 401, "good": 101})

    def test_post_and_snapshot_require_token(self) -> None:
        results: Dict[str, int] = {}
        body = json.dumps({"service": "svc:0x21", "result": 5}).encode("utf-8")

        async def scenario(port: int) -> None:
            results["post_none"], _ = await self._request(port, self._post_spoof(port, body))
            results["post_wrong"], _ = await self._request(
                port, self._post_spoof(port, body, "X-RecompDeck-Token: nope\r\n")
            )
            results["snapshot_none"], _ = await self._request(
                port, f"GET /snapshot HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode("ascii")
            )
            results["post_good"], _ = await self._request(
                port, self._post_spoof(port, body, f"X-RecompDeck-Token: {TOKEN}\r\n")
            )

        registry = self._run(scenario)
        self.assertEqual(
            results, {"post_none": 401, "post_wrong": 401, "snapshot_none": 401, "post_good": 200}
        )
        self.assertEqual(registry.snapshot(), {"svc:0x21": 5})

    def test_non_local_host_or_origin_is_rejected_even_with_token(self) -> None:
        results: Dict[str, int] = {}

        async def scenario(port: int) -> None:
            results["host"], _ = await self._request(
                port,
                f"GET /snapshot?token={TOKEN} HTTP/1.1\r\nHost: console.example:{port}\r\n\r\n".encode("ascii"),
            )
            results["origin"], _ = await self._request(
                port, _ws_upgrade_request(port, f"/ws?token={TOKEN}", "Origin: http://console.example\r\n")
            )
            results["local_origin"], _ = await self._request(
                port,
                (
                    f"GET /snapshot?token={TOKEN} HTTP/1.1\r\nHost: localhost:{port}\r\n"
                    f"Origin: http://localhost:{port}\r\n\r\n"
                ).encode("ascii"),
            )

        self._run(scenario)
        self.assertEqual(results, {"host": 403, "origin": 403, "local_origin": 200})

    def test_post_body_over_cap_is_rejected(self) -> None:
        results: Dict[str, int] = {}
        big = json.dumps({"service": "svc:0x21", "result": 1, "pad": "x" * 256}).encode("utf-8")

        async def scenario(port: int) -> None:
            results["big"], _ = await self._request(
                port, self._post_spoof(port, big, f"X-RecompDeck-Token: {TOKEN}\r\n")
            )

        registry = self._run(scenario, max_body_bytes=128)
        self.assertEqual(results, {"big": 413})
        self.assertEqual(registry.snapshot(), {})

    def test_websocket_frame_over_cap_closes_with_1009(self) -> None:
        close_payload: List[bytes] = []

        async def scenario(port: int) -> None:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(_ws_upgrade_request(port, f"/ws?token={TOKEN}"))
                await writer.drain()
                status, _ = await _read_status_and_headers(reader)
                self.assertEqual(status, 101)
                await _read_server_frame(reader)  # initial stream frame
                cmd = json.dumps({"cmd": "spoof", "service": "svc:0x21", "result": 9, "pad": "y" * 200})
                writer.write(_masked_frame(0x1, cmd.encode("utf-8")))
                await writer.drain()
                while True:
                    opcode, payload = await _read_server_frame(reader)
                    if opcode == 0x8:
                        close_payload.append(payload)
                        break
            finally:
                writer.close()

        registry = self._run(scenario, max_frame_bytes=64)
        self.assertEqual(close_payload, [struct.pack(">H", 1009)])
        self.assertEqual(registry.snapshot(), {})

    def test_stalled_request_headers_time_out(self) -> None:
        results: Dict[str, int] = {}

        async def scenario(port: int) -> None:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(b"GET /snapshot HTTP/1.1\r\n")  # never finishes the headers
                await writer.drain()
                results["stalled"], _ = await _read_status_and_headers(reader)
            finally:
                writer.close()

        self._run(scenario, read_timeout_sec=0.2)
        self.assertEqual(results, {"stalled": 408})


class RestoreParkedGameTests(unittest.TestCase):
    TITLE = "0100000000010000"

    def _park(self, td: Path) -> Tuple[main_module.Plugin, Path, Dict[str, Any]]:
        games_dir = td / "games"
        game_dir = games_dir / self.TITLE
        game_dir.mkdir(parents=True)
        (game_dir / "libgame.so").write_bytes(b"\x7fELF_TEST")
        (game_dir / "manifest.json").write_text('{"name":"Sample Title"}', encoding="utf-8")
        plugin = main_module.Plugin()
        self.assertTrue(asyncio.run(plugin.park_game_on_lan(self.TITLE, str(td / "lan"))))
        marker = game_dir / "PARKED_ON_LAN"
        self.assertTrue(marker.is_file())
        self.assertFalse((game_dir / "libgame.so").exists())
        return plugin, game_dir, json.loads(marker.read_text(encoding="utf-8"))

    def _assert_untouched(self, game_dir: Path) -> None:
        self.assertTrue((game_dir / "PARKED_ON_LAN").is_file())
        self.assertEqual(json.loads((game_dir / "manifest.json").read_text(encoding="utf-8"))["name"], "Sample Title")
        self.assertFalse((game_dir / "libgame.so").exists())
        leftovers = sorted(p.name for p in game_dir.parent.iterdir())
        self.assertEqual(leftovers, [self.TITLE])

    def test_corrupted_archive_deletes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            with patch.object(main_module, "GAMES_DIR", td / "games"):
                plugin, game_dir, info = self._park(td)
                archive = Path(info["archive"])
                archive.write_bytes(archive.read_bytes() + b"corruption")
                self.assertFalse(asyncio.run(plugin.restore_parked_game(self.TITLE)))
                self._assert_untouched(game_dir)

    def test_unreadable_archive_with_matching_checksum_deletes_nothing(self) -> None:
        from py_modules.lan_archive import sha256_file

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            with patch.object(main_module, "GAMES_DIR", td / "games"):
                plugin, game_dir, info = self._park(td)
                archive, sha = Path(info["archive"]), Path(info["sha256_file"])
                archive.write_bytes(b"not an archive at all")
                sha.write_text(f"{sha256_file(archive)}  {archive.name}\n", encoding="utf-8")
                self.assertFalse(asyncio.run(plugin.restore_parked_game(self.TITLE)))
                self._assert_untouched(game_dir)

    def test_valid_archive_is_swapped_into_place(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            with patch.object(main_module, "GAMES_DIR", td / "games"):
                plugin, game_dir, _info = self._park(td)
                self.assertTrue(asyncio.run(plugin.restore_parked_game(self.TITLE)))
                self.assertEqual((game_dir / "libgame.so").read_bytes(), b"\x7fELF_TEST")
                self.assertFalse((game_dir / "PARKED_ON_LAN").exists())
                self.assertEqual(sorted(p.name for p in game_dir.parent.iterdir()), [self.TITLE])


if __name__ == "__main__":
    unittest.main()
