import asyncio
import base64
import json
import os
import socket
import struct
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

from main import Plugin
from py_modules.a64_lifter import lift_arm64_text_to_c
from py_modules.cloud_drive import (
    encode_qr_matrix,
    load_oauth_tokens,
    render_device_auth_qr_svg,
    save_oauth_tokens,
)
from py_modules.compiler_pipeline import (
    compile_chunks_to_shared_lib,
    partition_functions_to_chunks,
)
from py_modules.diagnostics import (
    HleSpoofRegistry,
    start_live_console_server,
)
from py_modules.patch_loader import (
    PATCH_SCRIPT_MAGIC,
    PatchEntry,
    build_patch_script_bytes,
    collect_title_patch_script,
)
from scripts.package_decky_plugin import build_decky_plugin_zip

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "native_runner" / "include"
RUNNER_BIN = REPO_ROOT / "native_runner" / "deck-recomp-runner"


def _mask_ws_client_frame(opcode: int, payload: bytes) -> bytes:
    mask = b"\x12\x34\x56\x78"
    fin_op = 0x80 | (opcode & 0x0F)
    n = len(payload)
    if n < 126:
        hdr = bytes([fin_op, 0x80 | n])
    else:
        hdr = bytes([fin_op, 0x80 | 126]) + struct.pack(">H", n)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return hdr + mask + masked


async def _read_ws_server_text(reader: asyncio.StreamReader) -> dict:
    hdr = await asyncio.wait_for(reader.readexactly(2), timeout=3.0)
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack(">H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack(">Q", await reader.readexactly(8))[0]
    data = await reader.readexactly(length)
    return json.loads(data.decode("utf-8"))


class TestPluginRegressions(unittest.TestCase):
    def test_01_build_pid_registration_and_cleanup(self) -> None:
        started_pids = []
        ended_pids = []
        plugin = Plugin()

        def on_start(pid: int) -> None:
            started_pids.append(pid)
            plugin._register_build_pid(pid)

        def on_end(pid: int) -> None:
            ended_pids.append(pid)
            plugin._unregister_build_pid(pid)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            chunks = partition_functions_to_chunks(
                ['int recomp_module_entry(const RecompHostAPI_v1 *api) { (void)api; return 0; }'],
                root / "chunks",
            )
            asyncio.run(
                compile_chunks_to_shared_lib(
                    chunk_files=chunks,
                    cache_dir=root / "cache",
                    output_so=root / "libgame.so",
                    include_dir=INCLUDE_DIR,
                    on_process_start=on_start,
                    on_process_end=on_end,
                )
            )

        self.assertGreaterEqual(len(started_pids), 2)  # chunk compile + link
        self.assertEqual(set(started_pids), set(ended_pids))
        self.assertEqual(plugin._active_build_pids, [])

    def test_02_expanded_a64_lifter_loop_branch_csel_stp_ldp(self) -> None:
        """
        Real ARM64 program computing sum 1..5 (= 15) using:
          stp x29, x30, [sp, #-16]!    (0xA9BF7BFD)
          movz x0, #0                  (0xD2800000)
          movz x1, #5                  (0xD28000A1)
        loop:
          add x0, x0, x1               (0x8B010000)
          subs x1, x1, #1              (0xF1000421)
          b.ne loop (-8 bytes = -2)    (0x54FFFFC1)
          ldp x29, x30, [sp], #16      (0xA8C17BFD)
          ret                          (0xD65F03C0)
        """
        insns = [
            0xA9BF7BFD,  # stp x29, x30, [sp, #-16]!
            0xD2800000,  # movz x0, #0
            0xD28000A1,  # movz x1, #5
            0x8B010000,  # add x0, x0, x1
            0xF1000421,  # subs x1, x1, #1
            0x54FFFFC1,  # b.ne -8
            0xA8C17BFD,  # ldp x29, x30, [sp], #16
            0xD65F03C0,  # ret
        ]
        text = b"".join(struct.pack("<I", w) for w in insns)
        lifted = lift_arm64_text_to_c(text)
        joined = "\n".join(lifted.c_functions)
        self.assertNotIn("unhandled", joined)
        self.assertIn("goto L_", joined)
        self.assertIn("fl_z", joined)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            chunks = partition_functions_to_chunks(lifted.c_functions, root / "chunks")
            so_path = asyncio.run(
                compile_chunks_to_shared_lib(
                    chunk_files=chunks,
                    cache_dir=root / "cache",
                    output_so=root / "libgame.so",
                    include_dir=INCLUDE_DIR,
                )
            )
            env = os.environ.copy()
            env["RECOMPDECK_SOCK_PATH"] = str(root / "runner.sock")
            env["RECOMPDECK_BLACKBOX_PATH"] = str(root / "bb.bin")
            async def _run_once() -> int:
                proc = await asyncio.create_subprocess_exec(
                    str(RUNNER_BIN),
                    "--lib",
                    str(so_path),
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await proc.communicate()
                return proc.returncode

            rc = asyncio.run(_run_once())
            self.assertEqual(rc, 15)  # 5+4+3+2+1 = 15!

    def test_03_runner_prepare_for_sleep_monotonic_and_spoof_ipc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Build a tiny libgame.so that sleeps 150ms so we can send live IPC commands
            c_src = (
                "#include <unistd.h>\n"
                "int recomp_module_entry(const RecompHostAPI_v1 *api) {\n"
                "  usleep(250000);\n"
                "  uint64_t regs[8] = {0};\n"
                "  return (int)api->svc_dispatch(0x21u, regs);\n"
                "}\n"
            )
            chunks = partition_functions_to_chunks([c_src], root / "chunks")
            so_path = asyncio.run(
                compile_chunks_to_shared_lib(
                    chunk_files=chunks,
                    cache_dir=root / "cache",
                    output_so=root / "libgame.so",
                    include_dir=INCLUDE_DIR,
                )
            )
            sock_path = root / "ipc.sock"
            env = os.environ.copy()
            env["RECOMPDECK_SOCK_PATH"] = str(sock_path)
            env["RECOMPDECK_BLACKBOX_PATH"] = str(root / "bb.bin")

            async def _run_ipc_flow():
                proc = await asyncio.create_subprocess_exec(
                    str(RUNNER_BIN), "--lib", str(so_path), env=env
                )
                for _ in range(50):
                    if sock_path.exists():
                        break
                    await asyncio.sleep(0.01)

                def _ipc(payload: dict) -> dict:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.settimeout(1.0)
                        s.connect(str(sock_path))
                        s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
                        return json.loads(s.recv(4096).decode("utf-8").strip())

                st1 = _ipc({"cmd": "prepare_for_sleep", "enabled": True})
                self.assertTrue(st1["frozen_for_sleep"])
                await asyncio.sleep(0.02)
                st2 = _ipc({"cmd": "prepare_for_sleep", "enabled": False})
                self.assertFalse(st2["frozen_for_sleep"])
                self.assertGreater(st2["accumulated_sleep_ns"], 0)

                # Python-supplied CLOCK_MONOTONIC stamps: exact 2.5 s suspend delta must be accounted
                base_acc = st2["accumulated_sleep_ns"]
                t0 = time.monotonic_ns()
                _ipc({"cmd": "prepare_for_sleep", "enabled": True, "host_ns": t0})
                st3 = _ipc({"cmd": "prepare_for_sleep", "enabled": False, "host_ns": t0 + 2_500_000_000})
                self.assertEqual(st3["accumulated_sleep_ns"] - base_acc, 2_500_000_000)

                # Enable developer mode and spoof SVC 0x21 -> 42
                _ipc({"cmd": "set_developer_mode", "enabled": True})
                _ipc({"cmd": "spoof_svc", "svc_id": 0x21, "result": 42})
                rc = await proc.wait()
                return rc

            rc = asyncio.run(_run_ipc_flow())
            self.assertEqual(rc, 42)

    def test_04_ws_continuous_stream_and_spoof_ipc_callback(self) -> None:
        forwarded = []

        async def _on_spoof(svc_id: int, res):
            forwarded.append((svc_id, res))

        async def _exercise():
            with tempfile.TemporaryDirectory() as td:
                shm = Path(td) / "bb.bin"
                reg = HleSpoofRegistry()
                srv = await start_live_console_server(
                    shm,
                    reg,
                    token="test-session-token",
                    host="127.0.0.1",
                    port=0,
                    on_spoof_ipc=_on_spoof,
                    stream_interval_sec=0.05,
                )
                port = srv.sockets[0].getsockname()[1]
                try:
                    reader, writer = await asyncio.open_connection("127.0.0.1", port)
                    ws_key = base64.b64encode(b"recompdeck-test!").decode("ascii")
                    req = (
                        f"GET /ws?token=test-session-token HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                        f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
                    )
                    writer.write(req.encode("ascii"))
                    await writer.drain()
                    # Read HTTP 101 headers
                    while True:
                        line = await reader.readline()
                        if line in (b"", b"\r\n"):
                            break
                    first = await _read_ws_server_text(reader)
                    self.assertEqual(first["type"], "blackbox_stream")

                    # Send masked client JSON spoof frame
                    cmd = json.dumps({"cmd": "spoof", "service": "svc:0x21", "result": 7}).encode("utf-8")
                    writer.write(_mask_ws_client_frame(0x1, cmd))
                    await writer.drain()
                    ack = await _read_ws_server_text(reader)
                    self.assertEqual(ack["type"], "spoof_ack")
                    self.assertEqual(ack["spoofs"]["svc:0x21"], 7)

                    # Send Close frame
                    writer.write(_mask_ws_client_frame(0x8, b""))
                    await writer.drain()
                    writer.close()
                finally:
                    srv.close()
                    await srv.wait_closed()

        asyncio.run(_exercise())
        self.assertEqual(forwarded, [(0x21, 7)])

    def test_05_real_iso18004_qr_and_token_storage(self) -> None:
        m = encode_qr_matrix("https://www.google.com/device?user_code=ABCD-EFGH")
        size = len(m)
        self.assertIn(size, (21, 25, 29, 33, 37))
        # Verify 7x7 finder corners & timing pattern & dark module
        for r in range(7):
            self.assertTrue(m[0][r])
            self.assertTrue(m[6][r])
        self.assertTrue(m[3][3])  # center of top-left finder
        self.assertTrue(m[6][8])  # timing pattern starts dark at (6,8)
        self.assertFalse(m[6][9])

        svg = render_device_auth_qr_svg("https://www.google.com/device", "ABCD-EFGH")
        self.assertIn("<svg", svg)
        self.assertIn("ABCD-EFGH", svg)

        with tempfile.TemporaryDirectory() as td:
            tok_file = Path(td) / "cloud_tokens.json"
            save_oauth_tokens(tok_file, {"access_token": "tok_123", "expires_in": 3600})
            mode = tok_file.stat().st_mode & 0o777
            # POSIX mode bits are meaningless on Windows (st_mode reports 0o666
            # regardless of chmod); the 0o600 guarantee only applies on Linux/Deck.
            if sys.platform != "win32":
                self.assertEqual(mode, 0o600)
            loaded = load_oauth_tokens(tok_file)
            self.assertEqual(loaded["access_token"], "tok_123")
            self.assertIn("expires_at", loaded)

    def test_06_plugin_zip_includes_dist_src_and_runner(self) -> None:
        if not RUNNER_BIN.is_file():
            self.skipTest(
                "native runner not built yet — run `make -C native_runner` first "
                "(runner requirement itself is covered by test_07)"
            )
        with tempfile.TemporaryDirectory() as td:
            out_zip = Path(td) / "RecompDeck.zip"
            zip_path, _sha, sz = build_decky_plugin_zip(REPO_ROOT, out_zip)
            self.assertLess(sz, 10 * 1024 * 1024)
            with zipfile.ZipFile(zip_path) as zf:
                names = set(zf.namelist())
            self.assertIn("RecompDeck/dist/index.js", names)
            self.assertIn("RecompDeck/src/StudioPage.tsx", names)
            self.assertIn("RecompDeck/bin/deck-recomp-runner", names)

    def test_07_plugin_zip_requires_runner_unless_explicitly_allowed(self) -> None:
        # A release package must never silently ship without the runner binary;
        # omitting it is only allowed when explicitly requested (dev packages).
        with tempfile.TemporaryDirectory() as td:
            out_zip = Path(td) / "RecompDeck.zip"
            if RUNNER_BIN.is_file():
                # Runner present: default packaging must include it.
                zip_path, _sha, _sz = build_decky_plugin_zip(REPO_ROOT, out_zip)
                with zipfile.ZipFile(zip_path) as zf:
                    self.assertIn("RecompDeck/bin/deck-recomp-runner", set(zf.namelist()))
            else:
                with self.assertRaises(FileNotFoundError):
                    build_decky_plugin_zip(REPO_ROOT, out_zip)
                # Explicit opt-out still produces a (dev-only) zip without the runner.
                zip_path, _sha, _sz = build_decky_plugin_zip(REPO_ROOT, out_zip, require_runner=False)
                with zipfile.ZipFile(zip_path) as zf:
                    self.assertNotIn("RecompDeck/bin/deck-recomp-runner", set(zf.namelist()))

    def test_08_hle_kernel_wired_into_runner_build(self) -> None:
        # Regression guard: hle_kernel.c/h must be compiled into the runner and
        # reachable via the frozen HostAPI svc_dispatch slot (not just exist).
        makefile = (RUNNER_BIN.parent / "Makefile").read_text(encoding="utf-8")
        self.assertIn("src/hle_kernel.c", makefile)
        self.assertIn("src/hle_kernel.h", makefile)

        main_c = (RUNNER_BIN.parent / "src" / "main.c").read_text(encoding="utf-8")
        self.assertIn("hle_kernel_init(guest_base, GUEST_ARENA_SIZE)", main_c)
        self.assertIn("return hle_svc_dispatch(svc_id, regs_x0_x7);", main_c)

        def const_value(header_text: str, name: str) -> int:
            for line in header_text.splitlines():
                if line.startswith(f"#define {name}"):
                    token = line.split()[-1]
                    return int(token[:-3] if token.endswith("ULL") else token, 16)
            self.fail(f"#define {name} not found")
            return 0

        hle_h = (RUNNER_BIN.parent / "src" / "hle_kernel.h").read_text(encoding="utf-8")
        self.assertEqual(
            const_value(main_c, "GUEST_HEAP_BASE"),
            const_value(hle_h, "HLE_GUEST_HEAP_BASE"),
            "HLE heap base must match the arena region the runner mprotects RW",
        )

    def test_09_unwinder_snapshot_and_atomic_save_wired(self) -> None:
        # Crash forensics: HostAPI trailing snapshot_regs slot must exist after
        # flush_saves, be implemented by dual_unwinder (full X0-X30 dump), be
        # wired in main.c, and be emitted by the lifter's recomp_call_pc.
        api_h = (REPO_ROOT / "native_runner" / "include" / "recomp_host_api.h").read_text(encoding="utf-8")
        self.assertLess(api_h.index("flush_saves"), api_h.index("snapshot_regs"))
        self.assertIn("void (*snapshot_regs)(const uint64_t *x0_x30, uint64_t sp, uint64_t pc);", api_h)

        unwinder_c = (RUNNER_BIN.parent / "src" / "dual_unwinder.c").read_text(encoding="utf-8")
        self.assertIn("void dual_unwinder_snapshot_regs(", unwinder_c)
        self.assertIn("for (int i = 0; i < 31; i++)", unwinder_c)  # X0..X30 dump loop
        self.assertIn("NZCV=", unwinder_c)

        main_c = (RUNNER_BIN.parent / "src" / "main.c").read_text(encoding="utf-8")
        self.assertIn(".snapshot_regs = dual_unwinder_snapshot_regs", main_c)
        self.assertIn("dual_unwinder_snapshot_regs(regs_x0_x7, 0, 0)", main_c)

        # Save durability: flush_saves must commit journaled staging files,
        # not just fsync the directory (atomic_save_commit_all wired in main.c).
        self.assertIn('#include "atomic_save.h"', main_c)
        self.assertIn("atomic_save_commit_all(g_save_dir)", main_c)

        # Lifter emits the snapshot call on every indirect branch dispatch.
        prog = lift_arm64_text_to_c(
            struct.pack("<II", 0xD61F0200, 0xD65F03C0),  # BR X16; RET
            base_pc=0x7100000000,
        )
        self.assertIn("api->snapshot_regs(x, sp, pc)", "\n".join(prog.c_functions))

    def test_10_isolated_import_and_settings_persistence(self) -> None:
        # Decky Loader v3 execs main.py in isolated mode (-I) without the
        # plugin dir on sys.path: `import py_modules` must still resolve via
        # main.py's own sys.path insert (regression: backend never started
        # on device, all RPCs dead while the frontend JS loaded fine).
        import subprocess
        import sys as _sys

        bootstrap = (
            "import importlib.util;"
            f"s=importlib.util.spec_from_file_location('deck_main', r'{REPO_ROOT}/main.py');"
            "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
            "assert hasattr(m,'Plugin'),'Plugin class missing';print('ISOLATED_IMPORT_OK')"
        )
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [_sys.executable, "-I", "-c", bootstrap],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("ISOLATED_IMPORT_OK", proc.stdout)

        # Settings persistence: toggles survive a fresh Plugin instance, and
        # telemetry without developer mode is clamped back to 0 on load.
        import main as main_module

        with tempfile.TemporaryDirectory() as td:
            settings_path = Path(td) / "settings.json"
            original = main_module.SETTINGS_PATH
            main_module.SETTINGS_PATH = settings_path
            try:
                first = Plugin()
                first._developer_mode = True
                first._telemetry_mode = 3
                first._save_settings()

                second = Plugin()
                second._load_settings()
                self.assertTrue(second._developer_mode)
                self.assertEqual(second._telemetry_mode, 3)

                settings_path.write_text(
                    json.dumps({"developer_mode": False, "telemetry_mode": 3}),
                    encoding="utf-8",
                )
                third = Plugin()
                third._load_settings()
                self.assertEqual(third._telemetry_mode, 0)

                settings_path.write_text("not json{{", encoding="utf-8")
                fourth = Plugin()
                fourth._load_settings()  # must not raise; defaults intact
                self.assertFalse(fourth._developer_mode)
            finally:
                main_module.SETTINGS_PATH = original

    def test_11_patch_script_build_collect_and_launch_wiring(self) -> None:
        base = 0x7100000000
        script = build_patch_script_bytes(
            [PatchEntry(offset=0x10, data=b"\x01\x02\x03"), PatchEntry(offset=0x20, data=b"\xFF")],
            base,
        )
        self.assertEqual(script[:4], PATCH_SCRIPT_MAGIC)
        (count,) = struct.unpack_from("<I", script, 4)
        self.assertEqual(count, 2)
        addr0, len0 = struct.unpack_from("<QI", script, 8)
        self.assertEqual((addr0, len0), (base + 0x10, 3))
        self.assertEqual(script[20:23], b"\x01\x02\x03")

        with tempfile.TemporaryDirectory() as td:
            mods = Path(td) / "mods"
            mods.mkdir()
            (mods / "a.pchtxt").write_text("@enabled\n10 0102\n")
            # Minimal IPS: one 2-byte record at offset 0x05, then EOF.
            (mods / "b.ips").write_bytes(b"PATCH" + (5).to_bytes(3, "big") + (2).to_bytes(2, "big") + b"\xAA\xBB" + b"EOF")
            (mods / "ignore.txt").write_text("not a mod")
            (mods / "broken.pchtxt").write_text("@enabled\nZZZZ nothex\n")

            collected, files = collect_title_patch_script(mods, base)
            self.assertEqual(files, 2)  # a.pchtxt + b.ips; broken/ignored skipped
            (ccount,) = struct.unpack_from("<I", collected, 4)
            self.assertEqual(ccount, 2)
            self.assertIn(b"\x01\x02", collected)
            self.assertIn(b"\xAA\xBB", collected)

            empty, empty_files = collect_title_patch_script(Path(td) / "missing", base)
            self.assertEqual((empty, empty_files), (b"", 0))

        # Wiring guards: Python launcher passes the script, runner consumes it
        # with arena bounds checks (mirrors the C-side --patch-script parser).
        main_py = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn("collect_title_patch_script", main_py)
        self.assertIn('"--patch-script"', main_py)
        runner_c = (RUNNER_BIN.parent / "src" / "main.c").read_text(encoding="utf-8")
        self.assertIn('"--patch-script"', runner_c)
        self.assertIn('"RDPT"', runner_c)
        self.assertIn("GUEST_ARENA_SIZE - addr", runner_c)


if __name__ == "__main__":
    unittest.main()
