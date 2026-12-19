import asyncio
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from py_modules.compiler_pipeline import (
    TitlePackage,
    _undefined_symbols_via_elf,
    audit_undefined_symbols,
    compile_chunks_to_shared_lib,
    partition_functions_to_chunks,
    resolve_exefs_main_slice,
    select_highest_exefs_source,
)
from py_modules.a64_lifter import lift_arm64_text_to_c
from py_modules.nsp_vfs import VirtualRomFsOverlay, extract_uncompressed_nso_text

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = REPO_ROOT / "native_runner"
RUNNER_BIN = RUNNER_DIR / "deck-recomp-runner"
INCLUDE_DIR = RUNNER_DIR / "include"


class TestBuildPipeline(unittest.TestCase):
    def test_exefs_selection_prefers_highest_update(self) -> None:
        pkg = TitlePackage(
            title_id="0100000000010000",
            base_path=Path("/tmp/base.nsp"),
            update_path=Path("/tmp/upd.nsp"),
            base_version=0,
            update_version=65536,
        )
        self.assertEqual(select_highest_exefs_source(pkg), Path("/tmp/upd.nsp"))

    def test_loose_exefs_dir_resolves_main_and_romfs(self) -> None:
        # Extracted layout (nsptools/hactool dumps): <exefs>/main NSO0 file plus
        # a sibling romfs/ tree â€” pipeline must resolve without any container.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exefs_dir = root / "exefs"
            exefs_dir.mkdir()
            text_words = struct.pack("<II", 0xD28000E0, 0xD65F03C0)  # movz x0,#7; ret
            hdr = bytearray(0x100)
            hdr[0:4] = b"NSO0"
            struct.pack_into("<III", hdr, 0x10, 0x100, 0, len(text_words))
            (exefs_dir / "main").write_bytes(bytes(hdr) + text_words)
            romfs_game = root / "romfs" / "Game"
            romfs_game.mkdir(parents=True)
            (romfs_game / "test.txt").write_bytes(b"romfs-bytes")

            pkg = TitlePackage(title_id="01007ef00011e000", base_path=exefs_dir)
            vfs = VirtualRomFsOverlay()
            main_slice = resolve_exefs_main_slice(pkg, vfs)
            self.assertEqual(main_slice.name, "main")
            _info, text = extract_uncompressed_nso_text(main_slice)
            self.assertEqual(text, text_words)
            romfs_slice = vfs.resolve("Game/test.txt")
            self.assertIsNotNone(romfs_slice)
            self.assertEqual(romfs_slice.read_bytes(), b"romfs-bytes")

    def test_lift_output_is_not_quadratic_in_function_count(self) -> None:
        # Regression: sibling declarations were emitted into EVERY function
        # (O(F^2) output; open-world-scale lift OOMed the Deck at ~12 GB). Total
        # lifted text for 300 tiny functions must stay small, and non-first
        # functions must not carry other functions' declarations.
        words: list[int] = []
        for i in range(300):
            words += [0xD2800000 | (i << 5), 0xD65F03C0]  # movz x0, #i; ret
        progress_calls: list[tuple[int, int]] = []
        lifted = lift_arm64_text_to_c(
            struct.pack(f"<{len(words)}I", *words),
            progress_cb=lambda done, total: progress_calls.append((done, total)),
        )
        total_len = sum(len(fn) for fn in lifted.c_functions)
        self.assertLess(total_len, 1_000_000)
        # First function carries the full decl block (300 decls); the second
        # function only mentions its own definition + the entry declaration.
        self.assertGreater(lifted.c_functions[0].count("uint64_t recomp_fn_"), 100)
        self.assertEqual(lifted.c_functions[1].count("uint64_t recomp_fn_"), 2)
        fn2_pc = 0x7100000000 + 8  # third function's pc (base + 2 insns)
        self.assertNotIn(
            f"uint64_t recomp_fn_{fn2_pc:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);",
            lifted.c_functions[1],
        )
        self.assertTrue(progress_calls)
        self.assertEqual(progress_calls[0][1], 300)

    def test_partition_chunks_get_decl_block(self) -> None:
        # Cross-chunk BL targets need declarations in every chunk TU — exactly
        # once per chunk (not per function).
        functions = [f"/* fn {i} */" for i in range(4)]
        decl_pcs = [0x7100000000 + i * 4 for i in range(4)]
        with tempfile.TemporaryDirectory() as td:
            chunks = partition_functions_to_chunks(
                functions, Path(td), chunk_size=2, decl_pcs=decl_pcs
            )
            self.assertEqual(len(chunks), 2)
            for chunk in chunks:
                text = chunk.read_text(encoding="utf-8")
                for pc in decl_pcs:
                    self.assertIn(f"recomp_fn_{pc:010X}", text)

    def test_audit_undefined_symbols_elf_fallback(self) -> None:
        # SteamOS has no binutils `nm`: the ELF dynsym parser must reproduce
        # the ABI lock (recomp_* + GLIBC_* allowed, vk*/SDL* rejected).
        probe = subprocess.run(
            [sys.executable, "-m", "ziglang", "version"], capture_output=True, timeout=30
        )
        if probe.returncode != 0:
            self.skipTest("ziglang not installed (pip install ziglang)")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "probe.c"
            so = Path(td) / "probe.so"
            src.write_text(
                "#include <math.h>\n"
                "extern int vkEvilInject(void);\n"
                "extern int recomp_custom(void);\n"
                "double probe_fn(double x) { return sqrt(x) + vkEvilInject() + recomp_custom(); }\n",
                encoding="utf-8",
            )
            build = subprocess.run(
                [
                    sys.executable, "-m", "ziglang", "cc",
                    "-target", "x86_64-linux-gnu.2.35",
                    "-shared", "-fPIC", str(src), "-o", str(so), "-lm",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if build.returncode != 0:
                self.skipTest(f"zig cc unavailable: {build.stderr[-300:]}")

            undef = dict(_undefined_symbols_via_elf(so))
            self.assertIn("vkEvilInject", undef)
            self.assertIn("recomp_custom", undef)

            bad = audit_undefined_symbols(so)
            self.assertIn("vkEvilInject", bad)
            self.assertNotIn("recomp_custom", bad)
            self.assertNotIn("sqrt", bad)

    def test_compile_and_run_libgame_so(self) -> None:
        subprocess.run(["make", "-C", str(RUNNER_DIR)], check=True)
        self.assertTrue(RUNNER_BIN.is_file())

        funcs = [
            "int helper_fn(int x) { return x + 1; }",
            (
                "int helper_fn(int x);\n"
                "int recomp_module_entry(const RecompHostAPI_v1 *api) {\n"
                "  if (!api || api->abi_version != RECOMP_HOST_ABI_VERSION_1) return 10;\n"
                "  if (api->guest_base == 0 || api->guest_arena_size == 0) return 11;\n"
                "  api->guest_base[0x7100000000ULL] = (uint8_t)helper_fn(41);\n"
                "  api->hle_log(0, \"TEST\", \"libgame.so executed via RecompHostAPI_v1\");\n"
                "  return (api->guest_base[0x7100000000ULL] == 42) ? 0 : 12;\n"
                "}"
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            chunks_dir = tmp_path / "chunks"
            cache_dir = tmp_path / "cache"
            output_so = tmp_path / "libgame.so"

            chunks = partition_functions_to_chunks(funcs, chunks_dir, chunk_size=1)
            self.assertEqual(len(chunks), 2)

            so_path = asyncio.run(
                compile_chunks_to_shared_lib(
                    chunk_files=chunks,
                    cache_dir=cache_dir,
                    output_so=output_so,
                    include_dir=INCLUDE_DIR,
                    keep_obj_cache=True,
                )
            )
            self.assertTrue(so_path.is_file())
            self.assertEqual(list(chunks_dir.glob("*.c")), [])
            self.assertEqual(len(list(cache_dir.glob("*.o"))), 2)

            res = subprocess.run(
                [str(RUNNER_BIN), "--lib", str(so_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn("libgame.so executed via RecompHostAPI_v1", res.stderr)

    def test_partition_chunks_respects_max_body_bytes(self) -> None:
        functions = ["/* " + ("x" * 90) + " */" for _ in range(5)]
        with tempfile.TemporaryDirectory() as td:
            chunks = partition_functions_to_chunks(
                functions, Path(td), chunk_size=100, max_body_bytes=200
            )
            self.assertGreaterEqual(len(chunks), 3)


if __name__ == "__main__":
    unittest.main()
