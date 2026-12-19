import asyncio
import ctypes
import json
import struct
import subprocess
import tempfile
import unittest
import urllib.request
from pathlib import Path

from py_modules.auto_discovery import scan_emulator_locations
from py_modules.compiler_pipeline import emit_recomp_pcs_table
from py_modules.diagnostics import (
    HleSpoofRegistry,
    enforce_log_fifo_cap,
    export_forensic_jsonl_zst,
    harvest_blackbox_shm,
    rank_unimplemented_stubs,
    sanitize_diagnostic_text,
    start_live_console_server,
)
from py_modules.zst_archive import zstd_decompress_bytes

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = REPO_ROOT / "native_runner"
RUNNER_SRC = RUNNER_DIR / "src"
GPU_DIR = RUNNER_DIR / "gpu_edenvk"
DECK_HW_DIR = RUNNER_DIR / "deck_hw"


class RecompPcMapEntry(ctypes.Structure):
    _fields_ = [
        ("host_offset", ctypes.c_uint64),
        ("guest_arm_pc", ctypes.c_uint64),
    ]


class OpenMiiCharInfo(ctypes.Structure):
    _fields_ = [
        ("create_id", ctypes.c_uint8 * 16),
        ("nickname", ctypes.c_char * 22),
        ("font_region", ctypes.c_uint8),
        ("favorite_color", ctypes.c_uint8),
        ("gender", ctypes.c_uint8),
        ("height", ctypes.c_uint8),
        ("build", ctypes.c_uint8),
        ("faceline_type", ctypes.c_uint8),
        ("hair_type", ctypes.c_uint8),
        ("eye_type", ctypes.c_uint8),
        ("eyebrow_type", ctypes.c_uint8),
        ("nose_type", ctypes.c_uint8),
        ("mouth_type", ctypes.c_uint8),
    ]


class EdenVkFrameBudget(ctypes.Structure):
    _fields_ = [
        ("cpu_logic_ms", ctypes.c_float),
        ("hle_svc_ms", ctypes.c_float),
        ("vulkan_gpu_ms", ctypes.c_float),
        ("shader_compile_ms", ctypes.c_float),
        ("shader_stutter_over_8ms_count", ctypes.c_uint32),
    ]


class EdenVkConfig(ctypes.Structure):
    _fields_ = [
        ("async_shader_threads", ctypes.c_uint32),
        ("drs_locked", ctypes.c_bool),
        ("fsr31_framegen_enabled", ctypes.c_bool),
        ("custom_textures_enabled", ctypes.c_bool),
        ("radv_fault_debug", ctypes.c_bool),
        ("budget", EdenVkFrameBudget),
    ]


class VirtualArmClock(ctypes.Structure):
    _fields_ = [
        ("frozen_for_sleep", ctypes.c_bool),
        ("freeze_start_ns", ctypes.c_uint64),
        ("accumulated_sleep_ns", ctypes.c_uint64),
        ("r5_turbo_multiplier", ctypes.c_uint32),
        ("time_travel_offset_sec", ctypes.c_int64),
    ]


class HorizonAccountUid(ctypes.Structure):
    _fields_ = [
        ("lo", ctypes.c_uint64),
        ("hi", ctypes.c_uint64),
    ]


class TestDiagnosticsAndRuntimeHelpers(unittest.TestCase):
    def test_blackbox_harvester_live_console_and_recomp_pcs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            so_path = tmp_path / "libdiag.so"
            subprocess.run(
                [
                    "gcc",
                    "-shared",
                    "-fPIC",
                    "-O2",
                    str(RUNNER_SRC / "blackbox_shm.c"),
                    str(RUNNER_SRC / "dual_unwinder.c"),
                    "-o",
                    str(so_path),
                ],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))

            shm_file = tmp_path / "recomp_blackbox.bin"
            lib.blackbox_shm_init.argtypes = [ctypes.c_char_p]
            lib.blackbox_shm_init.restype = ctypes.c_int
            self.assertEqual(lib.blackbox_shm_init(str(shm_file).encode("utf-8")), 0)

            lib.blackbox_shm_record(0x71004B21, 0x18F4A20, 1, 42, 10, 20, 0)
            lib.blackbox_shm_record(0x71004B28, 0x18F4A30, 1, 42, 11, 21, 1)
            lib.blackbox_shm_record(0x71004C00, 0x18F4B00, 1, 99, 12, 22, 0)
            lib.blackbox_shm_close()

            # Harvest post-mortem binary ring buffer via diagnostics.py
            events = harvest_blackbox_shm(shm_file)
            self.assertEqual(len(events), 3)
            ranked = rank_unimplemented_stubs(events)
            self.assertEqual(ranked[0], (42, 2))

            # Mode 3 .jsonl.zst export & decompression verification
            zst_out = export_forensic_jsonl_zst(events, tmp_path / "trace.jsonl.zst")
            raw_jsonl = zstd_decompress_bytes(zst_out.read_bytes()).decode("utf-8")
            self.assertEqual(len(raw_jsonl.strip().splitlines()), 3)

            # Mode 2 Live LAN Console (:8485) HLE Service Spoofer & Snapshot test
            async def _test_console() -> None:
                spoofs = HleSpoofRegistry()
                srv = await start_live_console_server(shm_file, spoofs, host="127.0.0.1", port=0)
                port = srv.sockets[0].getsockname()[1]
                try:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/spoof",
                        data=b'{"service":"nn::account::IBaas","result":0}',
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    await asyncio.to_thread(lambda: urllib.request.urlopen(req, timeout=2).read())
                    self.assertEqual(spoofs.snapshot()["nn::account::IBaas"], 0)

                    snap_bytes = await asyncio.to_thread(
                        lambda: urllib.request.urlopen(f"http://127.0.0.1:{port}/snapshot", timeout=2).read()
                    )
                    snap = json.loads(snap_bytes.decode("utf-8"))
                    self.assertEqual(snap["event_count"], 3)
                finally:
                    srv.close()
                    await srv.wait_closed()

            asyncio.run(_test_console())

            # Emit .recomp_pcs and verify C loader + binary search lookup
            pcs_file = emit_recomp_pcs_table(
                [(0x1000, 0x71000000), (0x2000, 0x71004B20)],
                tmp_path / "libgame.recomp_pcs",
            )
            lib.dual_unwinder_load_pc_map.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            lib.dual_unwinder_load_pc_map.restype = ctypes.c_int
            self.assertEqual(lib.dual_unwinder_load_pc_map(str(pcs_file).encode("utf-8"), 0), 0)

            entries = (RecompPcMapEntry * 2)(
                RecompPcMapEntry(0x1000, 0x71000000),
                RecompPcMapEntry(0x2000, 0x71004B20),
            )
            lib.dual_unwinder_lookup_arm_pc.argtypes = [
                ctypes.POINTER(RecompPcMapEntry),
                ctypes.c_size_t,
                ctypes.c_uint64,
            ]
            lib.dual_unwinder_lookup_arm_pc.restype = ctypes.c_uint64
            self.assertEqual(lib.dual_unwinder_lookup_arm_pc(entries, 2, 0x2050), 0x71004B20)
            lib.dual_unwinder_unload_pc_map()

    def test_open_sysdata_edenvk_vaapi_clock_and_osk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            so_path = tmp_path / "libv2full.so"
            subprocess.run(
                [
                    "gcc",
                    "-shared",
                    "-fPIC",
                    "-O2",
                    "-DVK_NO_PROTOTYPES",
                    f"-isystem{RUNNER_SRC.parent / 'third_party'}",
                    str(RUNNER_SRC / "open_sysdata.c"),
                    str(RUNNER_SRC / "nvdec_vaapi.c"),
                    str(GPU_DIR / "gpu_edenvk.c"),
                    str(RUNNER_SRC.parent / "third_party" / "volk" / "volk.c"),
                    str(DECK_HW_DIR / "virtual_clock.c"),
                    str(DECK_HW_DIR / "swkbd_osk.c"),
                    "-ldl",
                    "-o",
                    str(so_path),
                ],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))

            # 1. Open Sysdata PUA glyph lookup + A/B swap + open Mii
            lib.open_sysdata_resolve_pua_glyph.argtypes = [ctypes.c_uint32, ctypes.c_bool]
            lib.open_sysdata_resolve_pua_glyph.restype = ctypes.c_char_p
            self.assertEqual(lib.open_sysdata_resolve_pua_glyph(0xE0A0, False), b"[A]")
            self.assertEqual(lib.open_sysdata_resolve_pua_glyph(0xE0A0, True), b"[B]")
            self.assertEqual(lib.open_sysdata_resolve_pua_glyph(0xE0A6, False), b"[ZL]")

            mii = OpenMiiCharInfo()
            lib.open_sysdata_populate_default_mii.argtypes = [ctypes.POINTER(OpenMiiCharInfo), ctypes.c_uint32]
            lib.open_sysdata_populate_default_mii(ctypes.byref(mii), 0)
            self.assertEqual(mii.nickname, b"DeckP1")

            # 2. GPU EdenVk 4-thread Zen 2 shader cap, >8ms stutter counter, and 64-bit texture hash
            cfg = EdenVkConfig()
            lib.edenvk_config_init.argtypes = [ctypes.POINTER(EdenVkConfig), ctypes.c_uint32]
            lib.edenvk_config_init(ctypes.byref(cfg), 16)
            self.assertEqual(cfg.async_shader_threads, 4)
            self.assertTrue(cfg.drs_locked)

            lib.edenvk_record_frame_budget.argtypes = [
                ctypes.POINTER(EdenVkConfig),
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
            ]
            lib.edenvk_record_frame_budget(ctypes.byref(cfg), 2.1, 0.4, 6.2, 11.5)
            self.assertEqual(cfg.budget.shader_stutter_over_8ms_count, 1)

            lib.edenvk_hash_texture64.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
            lib.edenvk_hash_texture64.restype = ctypes.c_uint64
            h1 = lib.edenvk_hash_texture64(b"RGBA_TEX_DATA_01", 16, 0)
            h2 = lib.edenvk_hash_texture64(b"RGBA_TEX_DATA_02", 16, 0)
            self.assertNotEqual(h1, h2)

            # 3. Virtual ARM Clock: PrepareForSleep freeze + R5 3x Turbo + Time Travel
            clk = VirtualArmClock()
            lib.virtual_clock_init.argtypes = [ctypes.POINTER(VirtualArmClock)]
            lib.virtual_clock_init(ctypes.byref(clk))
            lib.virtual_clock_on_prepare_for_sleep.argtypes = [
                ctypes.POINTER(VirtualArmClock),
                ctypes.c_bool,
                ctypes.c_uint64,
            ]
            lib.virtual_clock_query_cntpct.argtypes = [ctypes.POINTER(VirtualArmClock), ctypes.c_uint64]
            lib.virtual_clock_query_cntpct.restype = ctypes.c_uint64

            # Freeze at t=1s, sleep for 10s, wake at t=11s -> effective elapsed at t=12s is 2s (38,400,000 ticks)
            lib.virtual_clock_on_prepare_for_sleep(ctypes.byref(clk), True, 1_000_000_000)
            ticks_while_asleep = lib.virtual_clock_query_cntpct(ctypes.byref(clk), 6_000_000_000)
            self.assertEqual(ticks_while_asleep, 19_200_000)
            lib.virtual_clock_on_prepare_for_sleep(ctypes.byref(clk), False, 11_000_000_000)
            ticks_after_wake = lib.virtual_clock_query_cntpct(ctypes.byref(clk), 12_000_000_000)
            self.assertEqual(ticks_after_wake, 38_400_000)

            # 4. Gamescope OSK URI + SteamID64 Account UID
            lib.deck_swkbd_gamescope_uri.argtypes = [ctypes.c_bool]
            lib.deck_swkbd_gamescope_uri.restype = ctypes.c_char_p
            self.assertEqual(lib.deck_swkbd_gamescope_uri(False), b"steam://open/keyboard")

            lib.deck_account_uid_from_steamid64.argtypes = [ctypes.c_uint64]
            lib.deck_account_uid_from_steamid64.restype = HorizonAccountUid
            uid = lib.deck_account_uid_from_steamid64(76561198000000042)
            self.assertEqual(uid.lo, 76561198000000042)

    def test_auto_discovery_and_diagnostics_sanitizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            emu_dir = tmp_path / "local_emulator"
            (emu_dir / "keys").mkdir(parents=True)
            (emu_dir / "keys" / "prod.keys").write_text("key=1", encoding="utf-8")
            (emu_dir / "nand" / "user" / "save").mkdir(parents=True)
            (tmp_path / "game.nsp").write_bytes(b"NSP")

            res = scan_emulator_locations([emu_dir, tmp_path])
            self.assertEqual(res.prod_keys, emu_dir / "keys" / "prod.keys")
            self.assertEqual(len(res.rom_files), 1)
            self.assertEqual(len(res.save_dirs), 1)

            sanitized = sanitize_diagnostic_text(
                "User /home/deck/keys at 192.168.1.42 with ya29.secret_tok hash 0123456789abcdef0123456789abcdef"
            )
            self.assertNotIn("/home/deck", sanitized)
            self.assertNotIn("192.168.1.42", sanitized)
            self.assertNotIn("ya29.secret_tok", sanitized)
            self.assertNotIn("0123456789abcdef0123456789abcdef", sanitized)

            log_dir = tmp_path / "logs"
            log_dir.mkdir()
            (log_dir / "old.log").write_bytes(b"A" * 100)
            (log_dir / "new.log").write_bytes(b"B" * 100)
            removed = enforce_log_fifo_cap(log_dir, max_bytes=120)
            self.assertEqual(removed, 100)

    def test_atomic_save_stage_and_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            so_path = tmp_path / "libatomicsave.so"
            subprocess.run(
                [
                    "gcc",
                    "-shared",
                    "-fPIC",
                    "-O2",
                    str(RUNNER_SRC / "atomic_save.c"),
                    "-o",
                    str(so_path),
                ],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))
            lib.atomic_save_stage.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.atomic_save_stage.restype = ctypes.c_int
            lib.atomic_save_commit.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            lib.atomic_save_commit.restype = ctypes.c_int

            save_root = tmp_path / "saves"
            save_root.mkdir()
            payload = b"ATOMIC_SAVE_V2"
            self.assertEqual(
                lib.atomic_save_stage(str(save_root).encode(), b"slot0.sav", payload, len(payload)),
                0,
            )
            self.assertTrue((save_root / "save_staging" / "slot0.sav.tmp").is_file())
            self.assertEqual(lib.atomic_save_commit(str(save_root).encode(), b"slot0.sav"), 0)
            self.assertEqual((save_root / "slot0.sav").read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
