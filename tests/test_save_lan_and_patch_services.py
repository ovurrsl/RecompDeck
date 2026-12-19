import tempfile
import unittest
from pathlib import Path

from py_modules.cloud_drive import (
    MAX_ROLLING_SLOTS,
    create_rolling_save_archive,
    import_external_save,
)
from py_modules.lan_archive import park_game_to_lan, restore_game_from_lan
from py_modules.ldn_discovery import LdnRoomBeacon


class TestSaveLanAndPatchServices(unittest.TestCase):
    def test_rolling_5_slot_save_sync_and_importer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eden_save = tmp_path / "eden_save"
            eden_save.mkdir()
            (eden_save / "slot0.bin").write_bytes(b"SAVE_DATA_V1")

            deck_save = tmp_path / "deck_save"
            copied = import_external_save(eden_save, deck_save)
            self.assertEqual(copied, 1)
            self.assertEqual((deck_save / "slot0.bin").read_bytes(), b"SAVE_DATA_V1")

            profile = tmp_path / "profile.json"
            profile.write_text('{"drs_locked":true}', encoding="utf-8")
            foz = tmp_path / "pipeline.foz"
            foz.write_bytes(b"FOSSILIZE_CACHE")

            cloud_root = tmp_path / "cloud"
            for ts in range(100, 107):
                create_rolling_save_archive(
                    save_dir=deck_save,
                    out_dir=cloud_root,
                    steam_id64="76561198000000001",
                    title_id="0100000000010000",
                    timestamp=ts,
                    profile_json=profile,
                    foz_shader_cache=foz,
                )

            game_cloud = cloud_root / "DeckRecompCloud" / "games" / "0100000000010000"
            self.assertTrue((game_cloud / "profile.json").is_file())
            self.assertTrue((game_cloud / "shaders" / "pipeline.foz").is_file())
            slots_dir = game_cloud / "saves" / "76561198000000001"
            slots = sorted(p.name for p in slots_dir.glob("save_*.tar.*"))
            self.assertEqual(len(slots), MAX_ROLLING_SLOTS)
            self.assertEqual(slots[0], "save_102.tar.zst")
            self.assertEqual(slots[-1], "save_106.tar.zst")

    def test_park_and_restore_lan_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            games_root = tmp_path / "RecompGames"
            game_dir = games_root / "0100000000010000"
            game_dir.mkdir(parents=True)
            (game_dir / "libgame.so").write_bytes(b"\x7fELF_FAKE_SO")
            (game_dir / "manifest.json").write_text('{"name":"Test Game"}', encoding="utf-8")

            lan_dir = tmp_path / "lan_share"
            archive, sha = park_game_to_lan(game_dir, lan_dir, "0100000000010000")
            self.assertFalse(game_dir.exists())
            self.assertTrue(archive.is_file())
            self.assertTrue(sha.is_file())

            restored = restore_game_from_lan(archive, sha, games_root)
            self.assertTrue((restored / "libgame.so").is_file())
            self.assertEqual((restored / "libgame.so").read_bytes(), b"\x7fELF_FAKE_SO")

    def test_ldn_beacon_roundtrip(self) -> None:
        beacon = LdnRoomBeacon(
            title_id="0100152000022000",
            host_name="SteamDeck-1",
            player_count=1,
            max_players=8,
            room_code="MK8-4291",
        )
        parsed = LdnRoomBeacon.from_bytes(beacon.to_bytes())
        self.assertEqual(parsed, beacon)

    def test_web_dropzone_upload_roundtrip(self) -> None:
        import asyncio
        import urllib.request
        from py_modules.lan_archive import start_web_dropzone_server

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                upload_dir = Path(tmp) / "uploads"
                server = await start_web_dropzone_server(upload_dir, host="127.0.0.1", port=0)
                port = server.sockets[0].getsockname()[1]
                try:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/upload",
                        data=b"NSP_PAYLOAD",
                        headers={"X-Filename": "game.nsp"},
                        method="POST",
                    )
                    def _post() -> int:
                        with urllib.request.urlopen(req, timeout=2) as resp:
                            return resp.status

                    status = await asyncio.to_thread(_post)
                    self.assertEqual(status, 200)
                    self.assertEqual((upload_dir / "game.nsp").read_bytes(), b"NSP_PAYLOAD")
                finally:
                    server.close()
                    await server.wait_closed()

        asyncio.run(_run())

    def test_pchtxt_runtime_patch_loader(self) -> None:
        from py_modules.patch_loader import apply_patches_to_buffer, parse_pchtxt

        with tempfile.TemporaryDirectory() as tmp:
            pch = Path(tmp) / "60fps.pchtxt"
            pch.write_text(
                "@nsobid-1234\n"
                "@enabled\n"
                "00000004 1F2003D5\n"
                "@disabled\n"
                "00000008 D503201F\n",
                encoding="utf-8",
            )
            entries = parse_pchtxt(pch)
            self.assertEqual(len(entries), 1)
            buf = bytearray(16)
            applied = apply_patches_to_buffer(buf, entries)
            self.assertEqual(applied, 1)
            self.assertEqual(buf[4:8], bytes.fromhex("1F2003D5"))

            from py_modules.patch_loader import parse_ips

            ips_file = Path(tmp) / "widescreen.ips"
            # PATCH + offset 0x000002 + size 0x0003 + b'ABC' + RLE at 0x000008 (size 0, count 4, 0xFF) + EOF
            ips_payload = (
                b"PATCH"
                + (2).to_bytes(3, "big")
                + (3).to_bytes(2, "big")
                + b"ABC"
                + (8).to_bytes(3, "big")
                + (0).to_bytes(2, "big")
                + (4).to_bytes(2, "big")
                + b"\xff"
                + b"EOF"
            )
            ips_file.write_bytes(ips_payload)
            ips_entries = parse_ips(ips_file)
            self.assertEqual(len(ips_entries), 2)
            ips_buf = bytearray(16)
            self.assertEqual(apply_patches_to_buffer(ips_buf, ips_entries), 2)
            self.assertEqual(ips_buf[2:5], b"ABC")
            self.assertEqual(ips_buf[8:12], b"\xff\xff\xff\xff")


if __name__ == "__main__":
    unittest.main()
