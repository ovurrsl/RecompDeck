# SPDX-License-Identifier: MIT
"""Behavioural tests for the reproducible, verifiable Decky plugin packager."""

import hashlib
import json
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from scripts.package_decky_plugin import (
    MANIFEST_NAME,
    PackageIntegrityError,
    build_decky_plugin_zip,
    classify_forbidden_content,
    default_zip_path,
    verify_plugin_zip,
)

BUNDLE_JS = b"(function () {\n  'use strict';\n  var plugin = {};\n  return plugin;\n})();\n"


def _make_tree(root: Path, version: str = "0.0.1", with_runner: bool = False) -> Path:
    files = {
        "plugin.json": json.dumps({"name": "RecompDeck", "api_version": 1}).encode(),
        "package.json": json.dumps({"name": "recompdeck", "version": version}).encode(),
        "main.py": b"class Plugin:\n    pass\n",
        "NOTICE.txt": b"notice\n",
        "native_runner/include/recomp_host_api.h": b"#pragma once\n",
        "assets/open_sysdata/pua_glyph_map.json": b"{}\n",
        "assets/open_sysdata/open_mii_default.json": b"{}\n",
        "assets/banner.svg": b"<svg xmlns=\"http://www.w3.org/2000/svg\"/>\n",
        "py_modules/helper.py": b"VALUE = 1\n",
        "src/index.tsx": b"export default {};\n",
        "dist/index.js": BUNDLE_JS,
    }
    if with_runner:
        files["native_runner/deck-recomp-runner"] = b"\x7fELF" + b"\x00" * 60
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


def _zip_entries(zip_path: Path):
    with zipfile.ZipFile(zip_path) as zf:
        return {info.filename: (info, zf.read(info.filename)) for info in zf.infolist()}


class PackageIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.root = _make_tree(self.tmp / "tree")
        env = {k: v for k, v in os.environ.items() if k != "SOURCE_DATE_EPOCH"}
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _build(self, out_name: str = "RecompDeck-v0.0.1.zip", root: Path = None, **kw):
        root = root or self.root
        self._builds = getattr(self, "_builds", 0) + 1
        out_dir = self.tmp / "out" / str(self._builds)
        return build_decky_plugin_zip(root, out_dir / out_name, require_runner=kw.pop("require_runner", False), **kw)

    def test_two_builds_are_byte_identical(self) -> None:
        z1, sha1, _ = self._build()
        # Touch every source file with a different mtime; output must not change.
        for p in self.root.rglob("*"):
            if p.is_file():
                os.utime(p, (1_700_000_000, 1_700_000_000))
        z2, sha2, _ = self._build()
        self.assertNotEqual(z1, z2)
        self.assertEqual(z1.read_bytes(), z2.read_bytes())
        self.assertEqual(sha1, sha2)

    def test_entries_sorted_with_fixed_time_and_normalized_modes(self) -> None:
        root = _make_tree(self.tmp / "with_runner", with_runner=True)
        zip_path, _, _ = self._build(root=root, require_runner=True)
        with zipfile.ZipFile(zip_path) as zf:
            infos = zf.infolist()
        names = [i.filename for i in infos]
        self.assertEqual(names, sorted(names))
        for info in infos:
            self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
            self.assertEqual(info.create_system, 3)
            self.assertEqual(info.extra, b"")
            mode = (info.external_attr >> 16) & 0o777
            if info.filename == "RecompDeck/bin/deck-recomp-runner":
                self.assertEqual(mode, 0o755)
            else:
                self.assertEqual(mode, 0o644, info.filename)
        self.assertIn("RecompDeck/bin/deck-recomp-runner", names)

    def test_source_date_epoch_sets_entry_time(self) -> None:
        with mock.patch.dict(os.environ, {"SOURCE_DATE_EPOCH": "1700000000"}):
            zip_path, _, _ = self._build()
        with zipfile.ZipFile(zip_path) as zf:
            times = {i.date_time for i in zf.infolist()}
        self.assertEqual(times, {(2023, 11, 14, 22, 13, 20)})

    def test_missing_bundle_is_refused(self) -> None:
        (self.root / "dist" / "index.js").unlink()
        with self.assertRaises(FileNotFoundError):
            self._build()

    def test_placeholder_bundle_is_refused(self) -> None:
        (self.root / "dist" / "index.js").write_bytes(
            b"/* Built by `rollup -c` from src/index.tsx during CI release */\n"
        )
        with self.assertRaises(PackageIntegrityError):
            self._build()
        (self.root / "dist" / "index.js").write_bytes(b"\n  // nothing here\n")
        with self.assertRaises(PackageIntegrityError):
            self._build()

    def test_version_comes_from_package_json(self) -> None:
        root = _make_tree(self.tmp / "v2", version="0.0.1")
        self.assertEqual(default_zip_path(root).name, "RecompDeck-v0.0.1.zip")
        zip_path, _, _ = build_decky_plugin_zip(root, require_runner=False)
        self.assertEqual(zip_path, root / "build" / "RecompDeck-v0.0.1.zip")

    def test_version_mismatch_is_refused(self) -> None:
        meta = json.loads((self.root / "plugin.json").read_text(encoding="utf-8"))
        meta["version"] = "9.9.9"
        (self.root / "plugin.json").write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaises(PackageIntegrityError):
            self._build()

    def test_manifest_lists_every_packaged_file(self) -> None:
        zip_path, sha, _ = self._build()
        entries = _zip_entries(zip_path)
        manifest_name = f"RecompDeck/{MANIFEST_NAME}"
        self.assertIn(manifest_name, entries)
        lines = entries[manifest_name][1].decode("utf-8").splitlines()
        listed = {}
        for line in lines:
            digest, rel = line.split("  ", 1)
            listed[rel] = digest
        packaged = {n[len("RecompDeck/"):]: data for n, (_, data) in entries.items() if n != manifest_name}
        self.assertEqual(set(listed), set(packaged))
        for rel, data in packaged.items():
            self.assertEqual(listed[rel], hashlib.sha256(data).hexdigest(), rel)
        self.assertEqual(listed["dist/index.js"], hashlib.sha256(BUNDLE_JS).hexdigest())
        sidecar = zip_path.with_name(zip_path.name + ".sha256")
        self.assertEqual(sidecar.read_text(encoding="utf-8"), f"{sha}  {zip_path.name}\n")
        self.assertEqual(sha, hashlib.sha256(zip_path.read_bytes()).hexdigest())

    def test_verify_accepts_fresh_zip_and_refuses_stale_or_tampered(self) -> None:
        zip_path, _, _ = build_decky_plugin_zip(self.root, require_runner=False)
        verify_plugin_zip(self.root, zip_path)

        (self.root / "py_modules" / "helper.py").write_bytes(b"VALUE = 2\n")
        with self.assertRaises(PackageIntegrityError):
            verify_plugin_zip(self.root, zip_path)

        zip_path, _, _ = build_decky_plugin_zip(self.root, require_runner=False)
        verify_plugin_zip(self.root, zip_path)
        # Rewrite one entry without updating SHA256SUMS.
        entries = _zip_entries(zip_path)
        with zipfile.ZipFile(zip_path, "w") as zf:
            for name, (info, data) in entries.items():
                if name == "RecompDeck/main.py":
                    data = b"class Plugin:\n    tampered = True\n"
                zf.writestr(info, data)
        with self.assertRaises(PackageIntegrityError):
            verify_plugin_zip(self.root, zip_path)

    def test_verify_refuses_zip_from_other_version(self) -> None:
        zip_path, _, _ = build_decky_plugin_zip(self.root, require_runner=False)
        pkg = json.loads((self.root / "package.json").read_text(encoding="utf-8"))
        pkg["version"] = "0.0.2"
        (self.root / "package.json").write_text(json.dumps(pkg), encoding="utf-8")
        with self.assertRaises(PackageIntegrityError):
            verify_plugin_zip(self.root, zip_path)

    def test_magic_bytes_are_rejected_in_packaged_files(self) -> None:
        nro = bytearray(0x80)
        nro[0x10:0x14] = b"NRO0"
        xci = bytearray(0x200)
        xci[0x100:0x104] = b"HEAD"
        pe = bytearray(0x80)
        pe[0:2] = b"MZ"
        struct.pack_into("<I", pe, 0x3C, 0x40)
        pe[0x40:0x44] = b"PE\x00\x00"
        samples = {
            "nso": b"NSO0" + b"\x00" * 0x100,
            "nro": bytes(nro),
            "pfs0": b"PFS0" + b"\x00" * 12,
            "hfs0": b"HFS0" + b"\x00" * 12,
            "xci": bytes(xci),
            "pe": bytes(pe),
        }
        for label, blob in samples.items():
            with self.subTest(label=label):
                root = _make_tree(self.tmp / f"magic_{label}")
                # Innocent names and suffixes: only the content gives them away.
                (root / "assets" / "open_sysdata" / "pua_glyph_map.json").write_bytes(blob)
                with self.assertRaises(ValueError):
                    self._build(root=root)

    def test_key_like_text_is_rejected(self) -> None:
        (self.root / "NOTICE.txt").write_text(
            "header_key = " + "0f" * 32 + "\n", encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            self._build()

    def test_benign_content_is_accepted(self) -> None:
        self.assertIsNone(classify_forbidden_content(BUNDLE_JS))
        self.assertIsNone(classify_forbidden_content(b"\x7fELF" + b"\x00" * 300))
        self.assertIsNone(classify_forbidden_content(b"MAGIC = 0x4E534F30\nname = abc\n"))


if __name__ == "__main__":
    unittest.main()
