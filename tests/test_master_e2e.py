import asyncio
import ctypes
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

from py_modules.cloud_drive import build_gdrive_multipart_upload, render_device_auth_qr_svg
from py_modules.compiler_pipeline import (
    TitlePackage,
    build_title_package_to_libgame,
    compile_chunks_to_shared_lib,
    partition_functions_to_chunks,
)
from py_modules.diagnostics import harvest_blackbox_shm
from py_modules.lan_archive import start_web_dropzone_server
from py_modules.ldn_discovery import (
    LdnRoomBeacon,
    broadcast_ldn_beacon,
    decode_rustendo_room_code,
    encode_rustendo_room_code,
    listen_for_ldn_beacons,
    validate_relay_endpoint,
)
from py_modules.profile_sdk import (
    GameProfile,
    RecompAchievementsTracker,
    load_game_profile,
    save_game_profile,
    stage_cover_art,
    verify_dump_sha256,
)
from py_modules.toolchain_bootstrap import (
    bootstrap_portable_zig,
    install_or_upgrade_runner_binary,
)
from py_modules.zst_archive import create_tar_zst

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = REPO_ROOT / "native_runner"
RUNNER_BIN = RUNNER_DIR / "deck-recomp-runner"
INCLUDE_DIR = RUNNER_DIR / "include"
RECOMPFORGE_DIR = REPO_ROOT / "recompforge"


def _build_pfs0(files: dict[str, bytes]) -> bytes:
    names_blob = bytearray()
    entries = []
    data_blob = bytearray()
    for name, payload in files.items():
        str_off = len(names_blob)
        names_blob.extend(name.encode("utf-8") + b"\x00")
        data_off = len(data_blob)
        data_blob.extend(payload)
        entries.append((data_off, len(payload), str_off))

    hdr = struct.pack("<4sIII", b"PFS0", len(entries), len(names_blob), 0)
    entry_tbl = b"".join(struct.pack("<QQII", o, s, so, 0) for o, s, so in entries)
    return hdr + entry_tbl + bytes(names_blob) + bytes(data_blob)


def _build_uncompressed_nso0(arm64_insns: list[int], build_id: bytes = b"\xAA\xBB\xCC\xDD") -> bytes:
    text_bytes = b"".join(struct.pack("<I", insn) for insn in arm64_insns)
    header = bytearray(0x100)
    header[0:4] = b"NSO0"
    struct.pack_into("<I", header, 0x0C, 0)  # flags = 0 (uncompressed)
    struct.pack_into("<III", header, 0x10, 0x100, 0x0, len(text_bytes))  # .text foff, moff, size
    header[0x40 : 0x40 + len(build_id)] = build_id
    return bytes(header) + text_bytes


class DeckUmaStats(ctypes.Structure):
    _fields_ = [
        ("mem_total_kb", ctypes.c_uint64),
        ("mem_available_kb", ctypes.c_uint64),
        ("under_pressure", ctypes.c_bool),
    ]


class LraActuatorFrame(ctypes.Structure):
    _fields_ = [
        ("left_gain", ctypes.c_float),
        ("left_freq_hz", ctypes.c_float),
        ("right_gain", ctypes.c_float),
        ("right_freq_hz", ctypes.c_float),
        ("dualsense_passthrough", ctypes.c_bool),
    ]


class SixAxisSensorFrame(ctypes.Structure):
    _fields_ = [
        ("gyro_rad_s", ctypes.c_float * 3),
        ("accel_g", ctypes.c_float * 3),
        ("angle_integrated", ctypes.c_float * 3),
    ]


class PipewireAudioInState(ctypes.Structure):
    _fields_ = [
        ("active", ctypes.c_bool),
        ("sample_rate_hz", ctypes.c_uint32),
        ("channels", ctypes.c_uint16),
        ("ring_pcm", ctypes.c_int16 * 1024),
        ("write_pos", ctypes.c_size_t),
    ]


class TestMasterEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        subprocess.run(["make", "-C", str(RUNNER_DIR)], check=True)

    def test_zero_unpacking_nsp_a64_lift_compile_and_execute(self) -> None:
        """
        Synthesize Base .nsp + higher-version Update .nsp (with real ARM64 A64 instructions)
        + data-only DLC .nsp -> lift -> compile libgame.so -> execute on deck-recomp-runner.
        """
        # Function 0 (@ 0x7100000000):
        #   MOVZ X1, #0x7000,LSL16 (0xD2AE0001) mapped guest stack
        #   MOVZ X2, #40         (0xD2800502)
        #   STR  X2, [X1, #0]    (0xF9000022)
        #   LDR  X0, [X1, #0]    (0xF9400020)
        #   BL   +12 -> fn1      (0x94000003) -> PC + 12 = 0x710000001C
        #   DMB  SY              (0xD5033FBF)
        #   RET                  (0xD65F03C0)
        # Function 1 (@ 0x710000001C):
        #   ADD  X0, X0, #2      (0x91000800) -> 40 + 2 = 42
        #   SVC  #0x0026         (0xD40004C1) -> sets X0 = svc_dispatch(0x26) = 0
        #   RET                  (0xD65F03C0)
        upd_insns = [
            0xD2AE0001,  # movz x1,#0x7000,lsl16 -> guest stack region
            0xD2800502,
            0xF9000022,
            0xF9400020,
            0x94000003,
            0xD5033FBF,
            0xD65F03C0,
            0x91000800,
            0xD40004C1,
            0xD65F03C0,
        ]
        # Base NSP returns non-zero (99) if mistakenly selected instead of Update NSP
        base_insns = [0xD2800C60, 0xD65F03C0]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_nsp = tmp_path / "base.nsp"
            upd_nsp = tmp_path / "update.nsp"
            dlc_nsp = tmp_path / "dlc01.nsp"

            base_nsp.write_bytes(_build_pfs0({"main": _build_uncompressed_nso0(base_insns), "romfs.bin": b"BASE_V1"}))
            upd_nsp.write_bytes(_build_pfs0({"main": _build_uncompressed_nso0(upd_insns), "romfs.bin": b"UPD_V2"}))
            dlc_nsp.write_bytes(_build_pfs0({"dlc_stage.pak": b"DLC_CONTENT"}))

            pkg = TitlePackage(
                title_id="0100152000022000",
                base_path=base_nsp,
                update_path=upd_nsp,
                dlc_paths=[dlc_nsp],
                base_version=0,
                update_version=131072,
            )
            out_so = tmp_path / "games" / pkg.title_id / "libgame.so"
            so_path, vfs = asyncio.run(
                build_title_package_to_libgame(
                    pkg=pkg,
                    work_dir=tmp_path / "work",
                    cache_dir=tmp_path / "cache",
                    output_so=out_so,
                    include_dir=INCLUDE_DIR,
                )
            )
            self.assertTrue(so_path.is_file())
            self.assertTrue(so_path.with_suffix(".recomp_pcs").is_file())
            self.assertEqual(vfs.resolve("romfs.bin").read_bytes(), b"UPD_V2")
            self.assertEqual(len(vfs.list_dlc_ids()), 1)

            shm_file = tmp_path / "blackbox.bin"
            sock_file = tmp_path / "runner.sock"
            env = {
                **os.environ,
                "RECOMPDECK_BLACKBOX_PATH": str(shm_file),
                "RECOMPDECK_SOCK_PATH": str(sock_file),
            }
            res = subprocess.run([str(RUNNER_BIN), "--lib", str(so_path)], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            events = harvest_blackbox_shm(shm_file)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].event_id, 0x0026)
            self.assertEqual(events[0].arg0, 42)

    def test_live_midgame_blocking_epoll_ipc_and_svc_spoofing(self) -> None:
        """
        Verify deck-recomp-runner's blocking epoll_wait(-1) pthread answers Quick Access IPC
        and applies Mode 2 live SVC return-code spoofing WHILE a game is actively executing.
        """
        c_func = (
            "#include <time.h>\n"
            "int recomp_module_entry(const RecompHostAPI_v1 *api) {\n"
            "  uint64_t regs[8] = {0};\n"
            "  struct timespec ts = {0, 10 * 1000 * 1000};\n"
            "  for (int i = 0; i < 200; ++i) {\n"
            "    if (api->svc_dispatch(0x33u, regs) == 4242ULL) return 0;\n"
            "    nanosleep(&ts, NULL);\n"
            "  }\n"
            "  return 99;\n"
            "}"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            chunks = partition_functions_to_chunks([c_func], tmp_path / "chunks")
            so_path = asyncio.run(
                compile_chunks_to_shared_lib(chunks, tmp_path / "cache", tmp_path / "libgame.so", INCLUDE_DIR)
            )
            sock_path = tmp_path / "live.sock"
            shm_path = tmp_path / "live_bb.bin"
            env = {
                **os.environ,
                "RECOMPDECK_SOCK_PATH": str(sock_path),
                "RECOMPDECK_BLACKBOX_PATH": str(shm_path),
            }
            proc = subprocess.Popen([str(RUNNER_BIN), "--lib", str(so_path)], env=env)
            try:
                for _ in range(50):
                    if sock_path.exists():
                        break
                    time.sleep(0.02)
                self.assertTrue(sock_path.exists())

                def _ipc(cmd_obj: dict) -> dict:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.settimeout(1.0)
                        s.connect(str(sock_path))
                        s.sendall((json.dumps(cmd_obj) + "\n").encode("utf-8"))
                        return json.loads(s.recv(4096).decode("utf-8"))

                st1 = _ipc({"cmd": "set_developer_mode", "enabled": True})
                self.assertTrue(st1["developer_mode"])
                st2 = _ipc({"cmd": "spoof_svc", "svc_id": 0x33, "result": 4242})
                self.assertTrue(st2["running"])

                rc = proc.wait(timeout=3.0)
                self.assertEqual(rc, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()

    def test_uma_memory_hid_packets_imu_and_audio_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so_path = Path(tmp) / "libhwextra.so"
            subprocess.run(
                [
                    "gcc",
                    "-shared",
                    "-fPIC",
                    "-O2",
                    str(RUNNER_DIR / "src" / "uma_memory.c"),
                    str(RUNNER_DIR / "deck_hw" / "lra_haptics.c"),
                    str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                    "-o",
                    str(so_path),
                ],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))

            stats = DeckUmaStats()
            lib.uma_query_stats.argtypes = [ctypes.POINTER(DeckUmaStats)]
            lib.uma_query_stats.restype = ctypes.c_int
            self.assertEqual(lib.uma_query_stats(ctypes.byref(stats)), 0)
            self.assertGreater(stats.mem_total_kb, 0)

            frame = LraActuatorFrame(0.8, 160.0, 0.5, 200.0, True)
            deck_pkt = (ctypes.c_uint8 * 64)()
            ds_pkt = (ctypes.c_uint8 * 48)()
            lib.lra_build_steamdeck_hid_packet(ctypes.byref(frame), deck_pkt)
            lib.lra_build_dualsense_usb_report(ctypes.byref(frame), ds_pkt)
            self.assertEqual(deck_pkt[0], 0x8F)
            self.assertEqual(ds_pkt[0], 0x02)

            imu = SixAxisSensorFrame()
            lib.deck_imu_integrate_sixaxis.argtypes = [
                ctypes.POINTER(SixAxisSensorFrame),
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_bool,
            ]
            lib.deck_imu_integrate_sixaxis(ctypes.byref(imu), 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, True)
            self.assertAlmostEqual(imu.angle_integrated[0], 0.1, places=4)
            self.assertGreater(imu.accel_g[1], 3.5)

            mic = PipewireAudioInState()
            pcm = (ctypes.c_int16 * 4)(100, -100, 250, -250)
            lib.deck_audio_in_init(ctypes.byref(mic), 48000, 1)
            lib.deck_audio_in_push_pcm.restype = ctypes.c_size_t
            pushed = lib.deck_audio_in_push_pcm(ctypes.byref(mic), pcm, 4)
            self.assertEqual(pushed, 4)

    def test_toolchain_bootstrap_profile_sdk_qr_cloud_and_ldn_p2p(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bin_dir = tmp_path / "bin"

            # 1. Runner install + upgrade retains deck-recomp-runner.prev
            v1_bin = tmp_path / "runner_v1"
            v2_bin = tmp_path / "runner_v2"
            v1_bin.write_bytes(b"RUNNER_V1")
            v2_bin.write_bytes(b"RUNNER_V2")
            v2_sha = hashlib.sha256(b"RUNNER_V2").hexdigest()

            install_or_upgrade_runner_binary(v1_bin, bin_dir)
            install_or_upgrade_runner_binary(v2_bin, bin_dir, expected_sha256=v2_sha)
            self.assertEqual((bin_dir / "deck-recomp-runner").read_bytes(), b"RUNNER_V2")
            self.assertEqual((bin_dir / "deck-recomp-runner.prev").read_bytes(), b"RUNNER_V1")

            # Portable zig .tar.zst bootstrap
            fake_zig_dir = tmp_path / "zig-linux-x86_64"
            fake_zig_dir.mkdir()
            (fake_zig_dir / "zig").write_bytes(b"#!/bin/sh\necho zig\n")
            zig_archive = create_tar_zst(fake_zig_dir, tmp_path / "zig.tar.zst", arcname="zig-linux")
            zig_bin = bootstrap_portable_zig(zig_archive, bin_dir)
            self.assertTrue(zig_bin.exists())

            # 2. Profile SDK + Dump SHA-256 + Cover Art + Achievements
            self.assertTrue(verify_dump_sha256(v2_bin, v2_sha))
            game_dir = tmp_path / "games" / "0100152000022000"
            prof = GameProfile(title_id="0100152000022000", name="Mario Kart 8 Deluxe")
            self.assertTrue(prof.requires_60hz_physics)
            save_game_profile(prof, game_dir)
            loaded_prof = load_game_profile(game_dir)
            self.assertEqual(loaded_prof.name, "Mario Kart 8 Deluxe")

            dummy_png = tmp_path / "art.png"
            dummy_png.write_bytes(b"\x89PNG\r\n\x1a\n")
            staged = stage_cover_art(game_dir, "grid", dummy_png)
            self.assertTrue(staged.is_file())

            ach = RecompAchievementsTracker(game_dir / "achievements.json", prof.title_id)
            self.assertTrue(ach.unlock("FIRST_BOOT", "Native Zen 2 Boot", timestamp=1700000000))
            self.assertFalse(ach.unlock("FIRST_BOOT", "Native Zen 2 Boot", timestamp=1700000001))
            self.assertEqual(len(ach.list_unlocked()), 1)

            # 3. Cloud QR SVG + Google Drive multipart builder
            svg = render_device_auth_qr_svg("https://www.google.com/device", "ABCD-EFGH")
            self.assertIn("<svg", svg)
            self.assertIn("ABCD-EFGH", svg)
            ctype, body = build_gdrive_multipart_upload(zig_archive, "folder123")
            self.assertIn("multipart/related", ctype)
            self.assertIn(b"zig.tar.zst", body)

            # 4. Rustendo/P2P room codes + Anti-Nextendo guardrail + Async UDP LDN discovery
            with self.assertRaises(ValueError):
                validate_relay_endpoint("https://api.nextendo.online/v1")
            code = encode_rustendo_room_code("192.168.1.77", 11452, 0x2000)
            self.assertEqual(decode_rustendo_room_code(code), ("192.168.1.77", 11452, 0x2000))

            async def _test_ldn_udp() -> None:
                # Find free ephemeral UDP port
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                    probe.bind(("127.0.0.1", 0))
                    udp_port = probe.getsockname()[1]

                beacon = LdnRoomBeacon("0100152000022000", "DeckHost", 2, 8, code)

                def _delayed_send() -> None:
                    time.sleep(0.04)
                    broadcast_ldn_beacon(beacon, port=udp_port, target_addr="127.0.0.1")

                t = threading.Thread(target=_delayed_send, daemon=True)
                t.start()
                rooms = await listen_for_ldn_beacons("127.0.0.1", udp_port, duration_sec=0.15)
                t.join()
                self.assertEqual(len(rooms), 1)
                self.assertEqual(rooms[0].room_code, code)

            asyncio.run(_test_ldn_udp())

    def test_recompforge_rust_cli_refuses_pc_exec_and_streams_over_lan(self) -> None:
        if shutil.which("cargo") is None:
            self.skipTest("cargo is not installed on this host")
        subprocess.run(["cargo", "build"], cwd=str(RECOMPFORGE_DIR), check=True)
        forge_bin = RECOMPFORGE_DIR / "target" / "debug" / "recompforge"
        self.assertTrue(forge_bin.is_file())

        # Invariant: PC game execution must be strictly refused
        refused = subprocess.run([str(forge_bin), "--run", "0100000000010000"], capture_output=True, text=True)
        self.assertEqual(refused.returncode, 2)

        async def _stream_push() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                pkg = tmp_path / "0100000000010000.tar.zst"
                pkg.write_bytes(b"FORGE_BUILT_PACKAGE_ZST")
                uploads = tmp_path / "deck_uploads"

                srv = await start_web_dropzone_server(uploads, host="127.0.0.1", port=0)
                port = srv.sockets[0].getsockname()[1]
                try:
                    push_res = await asyncio.to_thread(
                        subprocess.run,
                        [str(forge_bin), "--push", f"127.0.0.1:{port}", str(pkg)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(push_res.returncode, 0, msg=push_res.stderr)
                    self.assertEqual((uploads / pkg.name).read_bytes(), b"FORGE_BUILT_PACKAGE_ZST")
                finally:
                    srv.close()
                    await srv.wait_closed()

        asyncio.run(_stream_push())

    def test_lz4_nso0_websocket_8485_plugin_park_and_decky_zip(self) -> None:
        from py_modules.diagnostics import HleSpoofRegistry, start_live_console_server
        from py_modules.nsp_vfs import VfsFileSlice, extract_nso_text, parse_prod_keys
        from scripts.package_decky_plugin import MAX_PLUGIN_ZIP_BYTES, build_decky_plugin_zip

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. LZ4-compressed NSO0 extraction + user prod.keys parser
            keys_file = tmp_path / "user_keys.txt"
            keys_file.write_text("# user dump\nheader_key = 00112233445566778899aabbccddeeff\n", encoding="utf-8")
            parsed_keys = parse_prod_keys(keys_file)
            self.assertEqual(parsed_keys["header_key"], bytes.fromhex("00112233445566778899aabbccddeeff"))

            lz4_stream = bytes([0x40, 0x1F, 0x20, 0x03, 0xD5, 0x04, 0x00])  # 2x ARM64 NOP (8 bytes)
            nso_hdr = bytearray(0x100)
            nso_hdr[0:4] = b"NSO0"
            struct.pack_into("<I", nso_hdr, 0x0C, 1)  # compressed .text flag
            struct.pack_into("<III", nso_hdr, 0x10, 0x100, 0, 8)
            struct.pack_into("<I", nso_hdr, 0x60, len(lz4_stream))
            nso_path = tmp_path / "compressed.nso"
            nso_path.write_bytes(bytes(nso_hdr) + lz4_stream)
            _info, decomp_text = extract_nso_text(VfsFileSlice(nso_path, "main", 0, 0x100 + len(lz4_stream)))
            self.assertEqual(decomp_text, b"\x1F\x20\x03\xD5" * 2)

            # 2. RFC 6455 WebSocket upgrade & live JSON frame stream on :8485
            async def _ws_check() -> None:
                shm_file = tmp_path / "ws_bb.bin"
                spoofs = HleSpoofRegistry()
                srv = await start_live_console_server(shm_file, spoofs, host="127.0.0.1", port=0)
                port = srv.sockets[0].getsockname()[1]
                try:
                    reader, writer = await asyncio.open_connection("127.0.0.1", port)
                    req = (
                        "GET /ws HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{port}\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                        "Sec-WebSocket-Version: 13\r\n\r\n"
                    )
                    writer.write(req.encode("ascii"))
                    await writer.drain()

                    status_line = await reader.readline()
                    self.assertIn(b"101 Switching Protocols", status_line)
                    while True:
                        hline = await reader.readline()
                        if not hline or hline == b"\r\n":
                            break

                    fhdr = await reader.readexactly(2)
                    self.assertEqual(fhdr[0], 0x81)  # FIN + Text frame
                    plen = fhdr[1] & 0x7F
                    if plen == 126:
                        plen = struct.unpack(">H", await reader.readexactly(2))[0]
                    elif plen == 127:
                        plen = struct.unpack(">Q", await reader.readexactly(8))[0]
                    payload = json.loads((await reader.readexactly(plen)).decode("utf-8"))
                    self.assertEqual(payload["type"], "blackbox_stream")
                    writer.close()
                finally:
                    srv.close()
                    await srv.wait_closed()

            asyncio.run(_ws_check())

            # 3. < 10 MB Decky Plugin Zip Packager & Legal Hygiene Check
            # Runner presence in the zip is asserted by test_audit_fixes.test_06;
            # this test covers hygiene/size/sha and must also run in checkouts
            # where the runner has not been built yet.
            out_zip = tmp_path / "RecompDeck-v0.0.1.zip"
            zpath, zsha, zsize = build_decky_plugin_zip(REPO_ROOT, out_zip, require_runner=False)
            self.assertTrue(zpath.is_file())
            self.assertEqual(len(zsha), 64)
            self.assertLess(zsize, MAX_PLUGIN_ZIP_BYTES)


if __name__ == "__main__":
    unittest.main()

