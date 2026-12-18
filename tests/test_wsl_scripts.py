# SPDX-License-Identifier: MIT
"""Static cleanliness, syntax, and CLI tests for WSL2 bootstrap & live-boot scripts."""
from __future__ import annotations

import base64
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BOOTSTRAP_SH = REPO_ROOT / "scripts" / "wsl_bootstrap.sh"
LIVE_BOOT_SH = REPO_ROOT / "scripts" / "wsl_live_boot.sh"
TESTS_PY = Path(__file__).resolve()

# Decoded at runtime so the test file itself never embeds literal third-party marks.
_FORBIDDEN_B64 = (
    b"bmludGVuZG8=",
    b"c3dpdGNo",
    b"emVsZGE=",
    b"Ym90dw==",
    b"aHlydWxl",
    b"YnJlYXRoIG9mIHRoZSB3aWxk",
    b"bGVnZW5kIG9m",
    b"bWFyaW8=",
    b"eXV6dQ==",
    b"cnl1amlueA==",
    b"c3V5dQ==",
    b"Y2l0cm9u",
)
FORBIDDEN_TERMS = tuple(base64.b64decode(item).decode("ascii") for item in _FORBIDDEN_B64)


def _find_bash() -> str | None:
    if os.name == "nt":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.is_file():
            return str(git_bash)
        for cand in (
            Path(r"C:\Program Files (x86)\Git\bin\bash.exe"),
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Git" / "bin" / "bash.exe",
        ):
            if cand.is_file():
                return str(cand)
        return None
    return shutil.which("bash")


def _to_bash_path(path: Path) -> str:
    s = str(path)
    if os.name == "nt" and len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/{drive}{rest}"
    return s


def _make_minimal_nso(init_pc: int = 0x20) -> bytes:
    """Create a minimal uncompressed NSO0 with MOD0/.dynamic for segment & RDPA tests."""
    text = bytearray(0x100)
    rodata = bytearray(0x200)
    data = bytearray(0x100)

    ro_mem = 0x100
    da_mem = 0x300
    mod0_ro_off = 0x10
    dyn_ro_off = 0x40
    mod0_abs = ro_mem + mod0_ro_off
    dyn_abs = ro_mem + dyn_ro_off

    # Loader header: [version, mod0_off, dynamic_off]
    struct.pack_into("<3I", text, 0, 1, mod0_abs, dyn_abs)
    # Minimal function at init_pc: ret (0xD65F03C0)
    struct.pack_into("<I", text, init_pc, 0xD65F03C0)

    rodata[mod0_ro_off : mod0_ro_off + 4] = b"MOD0"
    struct.pack_into("<i", rodata, mod0_ro_off + 4, dyn_abs - mod0_abs)

    # Minimal .dynamic with DT_INIT and DT_NULL
    struct.pack_into("<qQ", rodata, dyn_ro_off, 12, init_pc)
    struct.pack_into("<qQ", rodata, dyn_ro_off + 16, 0, 0)

    text_foff = 0x100
    ro_foff = text_foff + len(text)
    da_foff = ro_foff + len(rodata)

    hdr = bytearray(0x100)
    hdr[0:4] = b"NSO0"
    struct.pack_into("<I", hdr, 0x0C, 0)  # uncompressed
    struct.pack_into("<3I", hdr, 0x10, text_foff, 0, len(text))
    struct.pack_into("<3I", hdr, 0x20, ro_foff, ro_mem, len(rodata))
    struct.pack_into("<3I", hdr, 0x30, da_foff, da_mem, len(data))
    struct.pack_into("<I", hdr, 0x3C, 0x40)  # bss_size
    return bytes(hdr) + bytes(text) + bytes(rodata) + bytes(data)


class TestWslScriptsCleanliness(unittest.TestCase):
    def test_scripts_exist_with_lf_line_endings_and_strict_mode(self):
        for script in (BOOTSTRAP_SH, LIVE_BOOT_SH):
            self.assertTrue(script.is_file(), f"Missing script: {script}")
            raw = script.read_bytes()
            self.assertGreater(len(raw), 100)
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {script.name}; must be LF")
            self.assertNotIn(b"\r", raw, f"CR byte detected in {script.name}; must be LF")
            text = raw.decode("utf-8")
            self.assertTrue(text.startswith("#!/usr/bin/env bash\n"))
            self.assertIn("set -euo pipefail", text)

    def test_zero_third_party_brand_names(self):
        for path in (BOOTSTRAP_SH, LIVE_BOOT_SH, TESTS_PY):
            lower = path.read_text(encoding="utf-8").lower()
            for term in FORBIDDEN_TERMS:
                self.assertNotIn(
                    term,
                    lower,
                    f"Forbidden third-party brand term {term!r} found in {path.name}",
                )

    def test_bootstrap_contains_required_deps_and_zig_setup(self):
        text = BOOTSTRAP_SH.read_text(encoding="utf-8")
        for pkg in (
            "build-essential",
            "python3",
            "python3-capstone",
            "libsdl3-dev",
            "libvulkan1",
            "mesa-vulkan-drivers",
            "vulkan-tools",
            "libopus0",
            "pipewire-pulse",
            "curl",
            "xz-utils",
        ):
            self.assertIn(pkg, text, f"Missing dependency {pkg!r} in wsl_bootstrap.sh")
        self.assertIn("$HOME/zig", text)
        self.assertIn("$HOME/bin", text)
        for shim in ("gcc", "g++", "clang", "zig"):
            self.assertIn(shim, text)
        self.assertIn("make -C", text)
        self.assertIn("native_runner", text)

    def test_live_boot_contains_pipeline_and_runtime_flags(self):
        text = LIVE_BOOT_SH.read_text(encoding="utf-8")
        for token in (
            "RECOMPDECK_GAME_DIR",
            "--game-dir",
            "--extracted-dir",
            "--work-dir",
            "--build-only",
            "--test-only",
            "--romfs",
            "--save-dir",
            "01007EF00011E000",
            "segments_",
            "rodata.bin",
            "data.bin",
            "patches.bin",
            "build_exact_rdpa_patches",
            "build_multi_module_to_libgame",
            "patch_libgame_overrides.py",
            "tpidr,jumptable,bitops,fpsimd",
            "libgame_multi.so",
            "nnosInitialize",
            "nninitStartup",
            "nnMain",
            "init_arrays",
            "--init-array",
            "va:0x",
            "DISPLAY",
            "python3 -m unittest",
        ):
            self.assertIn(token, text, f"Missing {token!r} in wsl_live_boot.sh")

    def test_bash_syntax_valid(self):
        bash = _find_bash()
        if not bash:
            self.skipTest("bash not found on this host")
        for script in (BOOTSTRAP_SH, LIVE_BOOT_SH):
            proc = subprocess.run(
                [bash, "-n", _to_bash_path(script)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"bash -n failed for {script.name}: {proc.stderr}",
            )


class TestWslScriptsCli(unittest.TestCase):
    def setUp(self):
        self.bash = _find_bash()
        if not self.bash:
            self.skipTest("bash not found on this host")

    def _run_sh(self, script: Path, args: list[str], env_extra: dict[str, str] | None = None):
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [self.bash, _to_bash_path(script), *args],
            capture_output=True,
            text=True,
            env=env,
        )

    def test_bootstrap_help_and_unknown_flag(self):
        ok = self._run_sh(BOOTSTRAP_SH, ["--help"])
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("--skip-apt", ok.stdout)

        bad = self._run_sh(BOOTSTRAP_SH, ["--not-a-real-flag"])
        self.assertEqual(bad.returncode, 2)

    def test_live_boot_help_and_unknown_flag(self):
        ok = self._run_sh(LIVE_BOOT_SH, ["--help"])
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("--build-only", ok.stdout)
        self.assertIn("--test-only", ok.stdout)

        bad = self._run_sh(LIVE_BOOT_SH, ["--unknown-flag"])
        self.assertEqual(bad.returncode, 2)

    def test_live_boot_test_only_dry_run(self):
        res = self._run_sh(LIVE_BOOT_SH, ["--test-only", "--dry-run"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("unittest", res.stdout)

    def test_live_boot_cli_and_env_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ext = root / "extracted"
            (ext / "exefs").mkdir(parents=True)
            (ext / "romfs").mkdir(parents=True)
            (ext / "exefs" / "main").write_bytes(_make_minimal_nso())
            fake_zig = root / "zig"
            fake_zig.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_zig.chmod(0o755)

            res = self._run_sh(
                LIVE_BOOT_SH,
                [
                    "--game-dir",
                    _to_bash_path(ext),
                    "--work-dir",
                    _to_bash_path(root / "work"),
                    "--save-dir",
                    _to_bash_path(root / "saves"),
                    "--zig",
                    _to_bash_path(fake_zig),
                    "--modes",
                    "all",
                    "--build-only",
                    "--dry-run",
                ],
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("OVERRIDE_MODES=tpidr,jumptable,bitops,fpsimd", res.stdout)
            self.assertIn("BUILD_ONLY=1", res.stdout)
            self.assertIn("TITLE_ID=01007EF00011E000", res.stdout)

            # Verify RECOMPDECK_GAME_DIR fallback works without --game-dir
            res_env = self._run_sh(
                LIVE_BOOT_SH,
                [
                    "--work-dir",
                    _to_bash_path(root / "work"),
                    "--zig",
                    _to_bash_path(fake_zig),
                    "--dry-run",
                ],
                env_extra={"RECOMPDECK_GAME_DIR": _to_bash_path(ext)},
            )
            self.assertEqual(res_env.returncode, 0, res_env.stderr)
            self.assertIn("EXEFS_DIR=", res_env.stdout)

    def test_live_boot_missing_game_dir_errors_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            res = self._run_sh(
                LIVE_BOOT_SH,
                ["--game-dir", _to_bash_path(Path(td) / "nonexistent")],
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("extracted title directory not found", res.stderr)


class TestSegmentAndRdpaExtraction(unittest.TestCase):
    def test_extract_segments_and_rdpa_from_synthetic_modules(self):
        sys.path.insert(0, str(REPO_ROOT))
        from py_modules.nso_rtld import build_exact_rdpa_patches, parse_mod0_elf_info
        from py_modules.nsp_vfs import (
            VfsFileSlice,
            extract_nso_data,
            extract_nso_rodata,
            extract_nso_text,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exefs = root / "exefs"
            exefs.mkdir()
            mods = []
            for name, base, init_pc in (
                ("main", 0x7100000000, 0x40),
                ("sdk", 0x7200000000, 0x20),
                ("subsdk0", 0x7300000000, 0x30),
            ):
                p = exefs / name
                p.write_bytes(_make_minimal_nso(init_pc=init_pc))
                sl = VfsFileSlice(p, name, 0, p.stat().st_size)
                ti, txt = extract_nso_text(sl)
                _ri, ro = extract_nso_rodata(sl)
                _di, da = extract_nso_data(sl)
                seg = root / f"segments_{name}"
                seg.mkdir()
                (seg / "rodata.bin").write_bytes(ro)
                (seg / "data.bin").write_bytes(da)
                mods.append(
                    parse_mod0_elf_info(
                        txt, ro, da, ti.rodata_mem_offset, ti.data_mem_offset, base=base
                    )
                )

            blob, stats = build_exact_rdpa_patches(mods)
            self.assertEqual(blob[:4], b"RDPA")
            self.assertEqual(stats["unresolved_strong"], 0)
            self.assertEqual([m.init_pc for m in mods], [0x40, 0x20, 0x30])
            for name in ("main", "sdk", "subsdk0"):
                self.assertTrue((root / f"segments_{name}" / "rodata.bin").is_file())
                self.assertTrue((root / f"segments_{name}" / "data.bin").is_file())

    def test_live_boot_horizon_entry_offs_and_init_arrays(self):
        from types import SimpleNamespace

        text = LIVE_BOOT_SH.read_text(encoding="utf-8")
        prefix_start = text.index("_HORIZON_INIT_PREFIX = (")
        prefix_end = text.index("\ndef collect_extra_starts(", prefix_start)
        helpers_start = text.index("def collect_exported_symbols(")
        helpers_end = text.index("\n\nexported_syms = ", helpers_start)
        ns: dict = {
            "MODULE_LAYOUT": (("main", 0x7100000000), ("sdk", 0x7200000000), ("subsdk0", 0x7300000000)),
            "INIT_ORDER": ("sdk", "subsdk0", "main"),
            "MAIN_BASE": 0x7100000000,
        }
        exec(text[prefix_start:prefix_end] + "\n" + text[helpers_start:helpers_end], ns)

        sym = lambda name, val, bind=1: SimpleNamespace(name=name, shndx=1, value=val, info=(bind << 4) | 0)
        mod_sdk = SimpleNamespace(
            init_pc=0x20,
            init_array=(0, 0),
            syms=[sym("_init_libc0", 0x100), sym("nnosInitialize", 0x200), sym("nninitInitializeSdkModule", 0x300)],
        )
        mod_main = SimpleNamespace(
            init_pc=0,
            init_array=(0x4000, 16),
            syms=[sym("nninitStartup", 0x500), sym("nnMain", 0x600)],
        )
        mod0_by_name = {"sdk": (0x7200000000, mod_sdk), "main": (0x7100000000, mod_main)}
        exported = ns["collect_exported_symbols"](mod0_by_name)
        init_arrays = ns["collect_init_arrays"](mod0_by_name)
        entry_offs = ns["build_entry_offs"](mod0_by_name, exported, init_arrays)
        self.assertEqual(
            init_arrays,
            [{"module": "main", "va_hex": "0x7100004000", "count": 2}],
        )
        self.assertEqual(
            entry_offs,
            [
                "va:0x7200000100",
                "va:0x7200000200",
                "va:0x7200000300",
                "va:0x7100000500",
                "va:0x7200000020",
                "init_arrays",
                "va:0x7100000600",
            ],
        )


if __name__ == "__main__":
    unittest.main()
