# SPDX-License-Identifier: MIT
"""Unit and end-to-end tests for Windows PE DLL lifting, compilation, and launcher."""
from __future__ import annotations

import asyncio
import base64
import ctypes
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from py_modules import a64_lifter  # noqa: E402
from py_modules import compiler_pipeline as cp  # noqa: E402
from scripts import win_live_boot  # noqa: E402

INCLUDE_DIR = REPO_ROOT / "native_runner" / "include"
WIN_LIVE_BOOT_PY = REPO_ROOT / "scripts" / "win_live_boot.py"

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


def _find_windows_zig() -> Path | None:
    env_zig = os.environ.get("RECOMPDECK_ZIG_BIN", "").strip()
    if env_zig and Path(env_zig).is_file():
        return Path(env_zig)
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        cand = Path(local_app) / "RecompDeck-tools" / "zig" / "zig.exe"
        if cand.is_file():
            return cand
    which = shutil.which("zig")
    return Path(which) if which else None


def _build_synthetic_pe32_plus_dll(imports_by_dll: list[tuple[str, list[str]]]) -> bytes:
    """Construct a minimal PE32+ DLL with an Import Directory Table for unit tests."""
    # Layout:
    # 0x000..0x200: DOS header + PE header + PE32+ optional header + 1 section (.idata)
    # 0x200..0x600: .idata section mapped at RVA 0x1000
    sec_rva = 0x1000
    sec_raw = 0x200
    idata = bytearray(0x800)

    desc_count = len(imports_by_dll)
    desc_table_size = (desc_count + 1) * 20
    cursor = desc_table_size

    descriptors: list[tuple[int, int, int]] = []
    for dll_name, syms in imports_by_dll:
        oft_off = cursor
        cursor += (len(syms) + 1) * 8
        name_off = cursor
        dll_bytes = dll_name.encode("ascii") + b"\x00"
        idata[name_off : name_off + len(dll_bytes)] = dll_bytes
        cursor += len(dll_bytes)
        if cursor & 1:
            cursor += 1
        for idx, sym in enumerate(syms):
            hint_off = cursor
            sym_bytes = b"\x00\x00" + sym.encode("ascii") + b"\x00"
            idata[hint_off : hint_off + len(sym_bytes)] = sym_bytes
            cursor += len(sym_bytes)
            if cursor & 1:
                cursor += 1
            struct.pack_into("<Q", idata, oft_off + idx * 8, sec_rva + hint_off)
        descriptors.append((sec_rva + oft_off, sec_rva + name_off, sec_rva + oft_off))

    for idx, (oft_rva, name_rva, ft_rva) in enumerate(descriptors):
        struct.pack_into("<5I", idata, idx * 20, oft_rva, 0, 0, name_rva, ft_rva)

    pe_off = 0x80
    opt_size = 240  # standard PE32+ optional header with 16 data directories
    sec_off = pe_off + 24 + opt_size

    buf = bytearray(sec_raw + len(idata))
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    # COFF File Header: AMD64, 1 section, SizeOfOptionalHeader=240, DLL
    struct.pack_into("<HHIIIHH", buf, pe_off + 4, 0x8664, 1, 0, 0, 0, opt_size, 0x2022)

    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, 0x20B)  # PE32+
    struct.pack_into("<I", buf, opt_off + 60, sec_raw)  # SizeOfHeaders
    struct.pack_into("<I", buf, opt_off + 108, 16)  # NumberOfRvaAndSizes
    if imports_by_dll:
        struct.pack_into("<II", buf, opt_off + 112 + 8, sec_rva, desc_table_size)

    # Section header: .idata
    buf[sec_off : sec_off + 6] = b".idata"
    struct.pack_into("<4I", buf, sec_off + 8, len(idata), sec_rva, len(idata), sec_raw)
    struct.pack_into("<I", buf, sec_off + 36, 0xC0000040)

    buf[sec_raw:] = idata
    return bytes(buf)


def _make_minimal_nso(init_pc: int = 0x20) -> bytes:
    text = bytearray(0x100)
    rodata = bytearray(0x200)
    data = bytearray(0x100)

    ro_mem = 0x100
    da_mem = 0x300
    mod0_ro_off = 0x10
    dyn_ro_off = 0x40
    mod0_abs = ro_mem + mod0_ro_off
    dyn_abs = ro_mem + dyn_ro_off

    struct.pack_into("<3I", text, 0, 1, mod0_abs, dyn_abs)
    struct.pack_into("<I", text, init_pc, 0xD65F03C0)  # ret

    rodata[mod0_ro_off : mod0_ro_off + 4] = b"MOD0"
    struct.pack_into("<i", rodata, mod0_ro_off + 4, dyn_abs - mod0_abs)

    struct.pack_into("<qQ", rodata, dyn_ro_off, 12, init_pc)  # DT_INIT
    struct.pack_into("<qQ", rodata, dyn_ro_off + 16, 0, 0)

    text_foff = 0x100
    ro_foff = text_foff + len(text)
    da_foff = ro_foff + len(rodata)

    hdr = bytearray(0x100)
    hdr[0:4] = b"NSO0"
    struct.pack_into("<I", hdr, 0x0C, 0)
    struct.pack_into("<3I", hdr, 0x10, text_foff, 0, len(text))
    struct.pack_into("<3I", hdr, 0x20, ro_foff, ro_mem, len(rodata))
    struct.pack_into("<3I", hdr, 0x30, da_foff, da_mem, len(data))
    struct.pack_into("<I", hdr, 0x3C, 0x40)
    return bytes(hdr) + bytes(text) + bytes(rodata) + bytes(data)


def _make_horizon_nso(
    init_pc: int = 0x20,
    init_array_entries: tuple[int, ...] = (),
    exports: tuple[tuple[str, int, int, int], ...] = (),
) -> bytes:
    """Create a synthetic NSO0 with MOD0, .dynamic, DT_INIT_ARRAY, and dynsym/dynstr."""
    text = bytearray(0x400)
    rodata = bytearray(0x800)
    data = bytearray(0x200)

    ro_mem = 0x400
    da_mem = 0xC00
    mod0_ro_off = 0x10
    dyn_ro_off = 0x40
    mod0_abs = ro_mem + mod0_ro_off
    dyn_abs = ro_mem + dyn_ro_off

    struct.pack_into("<3I", text, 0, 1, mod0_abs, dyn_abs)
    if init_pc:
        struct.pack_into("<I", text, init_pc, 0xD65F03C0)  # ret
    for _name, val, _info, shndx in exports:
        if shndx != 0 and 0 < val < len(text):
            struct.pack_into("<I", text, val, 0xD65F03C0)  # ret

    rodata[mod0_ro_off : mod0_ro_off + 4] = b"MOD0"
    struct.pack_into("<i", rodata, mod0_ro_off + 4, dyn_abs - mod0_abs)

    dyn_tags: list[tuple[int, int]] = []
    if init_pc:
        dyn_tags.append((12, init_pc))  # DT_INIT

    if init_array_entries:
        arr_da_off = 0x20
        for idx, val in enumerate(init_array_entries):
            struct.pack_into("<Q", data, arr_da_off + idx * 8, val)
        dyn_tags.append((25, da_mem + arr_da_off))  # DT_INIT_ARRAY
        dyn_tags.append((27, len(init_array_entries) * 8))  # DT_INIT_ARRAYSZ

    if exports:
        sym_ro_off = 0x200
        str_ro_off = sym_ro_off + (1 + len(exports)) * 24
        strtab = bytearray(b"\x00")
        for idx, (name, val, info, shndx) in enumerate(exports, start=1):
            noff = len(strtab)
            strtab.extend(name.encode("ascii") + b"\x00")
            struct.pack_into("<IBBHQQ", rodata, sym_ro_off + idx * 24, noff, info, 0, shndx, val, 4)
        rodata[str_ro_off : str_ro_off + len(strtab)] = strtab
        dyn_tags.append((6, ro_mem + sym_ro_off))  # DT_SYMTAB
        dyn_tags.append((5, ro_mem + str_ro_off))  # DT_STRTAB
        dyn_tags.append((10, len(strtab)))  # DT_STRSZ

    dyn_tags.append((0, 0))  # DT_NULL
    for idx, (tag, val) in enumerate(dyn_tags):
        struct.pack_into("<qQ", rodata, dyn_ro_off + idx * 16, tag, val)

    text_foff = 0x100
    ro_foff = text_foff + len(text)
    da_foff = ro_foff + len(rodata)

    hdr = bytearray(0x100)
    hdr[0:4] = b"NSO0"
    struct.pack_into("<I", hdr, 0x0C, 0)
    struct.pack_into("<3I", hdr, 0x10, text_foff, 0, len(text))
    struct.pack_into("<3I", hdr, 0x20, ro_foff, ro_mem, len(rodata))
    struct.pack_into("<3I", hdr, 0x30, da_foff, da_mem, len(data))
    struct.pack_into("<I", hdr, 0x3C, 0x40)
    return bytes(hdr) + bytes(text) + bytes(rodata) + bytes(data)


class _RecompHostAPIv1(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("guest_base", ctypes.c_void_p),
        ("guest_arena_size", ctypes.c_uint64),
        ("mem_barrier_dmb", ctypes.c_void_p),
        ("mem_barrier_dsb", ctypes.c_void_p),
        ("mem_barrier_isb", ctypes.c_void_p),
        ("svc_dispatch", ctypes.c_void_p),
        ("hle_log", ctypes.c_void_p),
        ("nvn_submit_commands", ctypes.c_void_p),
        ("nvn_present_frame", ctypes.c_void_p),
        ("flush_saves", ctypes.c_void_p),
        ("snapshot_regs", ctypes.c_void_p),
        ("get_tpidrro_el0", ctypes.c_void_p),
    ]


class TestWindowsLifterAndCompiler(unittest.TestCase):
    def test_cntpct_and_cntvct_emit_win32_qpc_and_linux_clock_gettime(self):
        for insn, reg in ((0xD53BE025, 5), (0xD53BE047, 7)):  # CNTPCT_EL0->x5, CNTVCT_EL0->x7
            c_stmt = a64_lifter.decode_a64_instruction(insn, 0x7100001000, set())
            self.assertIn("#ifdef _WIN32", c_stmt)
            self.assertIn("QueryPerformanceCounter", c_stmt)
            self.assertIn("QueryPerformanceFrequency", c_stmt)
            self.assertIn("long long *", c_stmt)
            self.assertIn("(_uq / _uf) * 19200000ULL + ((_uq % _uf) * 19200000ULL) / _uf", c_stmt)
            self.assertIn("#else", c_stmt)
            self.assertIn("clock_gettime", c_stmt)
            self.assertIn("#endif", c_stmt)
            self.assertIn(f"x[{reg}]", c_stmt)
            self.assertNotIn("windows.h", c_stmt.lower())

        lifted = a64_lifter.lift_arm64_text_to_c(
            struct.pack("<II", 0xD53BE025, 0xD65F03C0),
            base_pc=0x7100000000,
        )
        joined = "\n".join(lifted.c_functions)
        self.assertNotIn("windows.h", joined.lower())
        self.assertIn("QueryPerformanceCounter", joined)
        self.assertIn("clock_gettime", joined)

    def test_dllexport_on_entry_and_lookup_fn(self):
        lifted = a64_lifter.lift_arm64_text_to_c(
            struct.pack("<II", 0xD2800020, 0xD65F03C0),
            base_pc=0x7100000000,
        )
        joined = "\n".join(lifted.c_functions)
        self.assertIn("#ifdef _WIN32\n__declspec(dllexport)\n#endif\nint recomp_module_entry(", joined)
        self.assertIn("#ifdef _WIN32\n__declspec(dllexport)\n#endif\nrecomp_fn_t recomp_lookup_fn(", joined)

        union_disp = cp._build_union_dispatcher([0x7100000000, 0x7200000000])
        self.assertIn("#ifdef _WIN32\n__declspec(dllexport)\n#endif\nrecomp_fn_t recomp_lookup_fn(", union_disp)

        lifted2 = a64_lifter.lift_arm64_text_to_c(
            struct.pack("<II", 0xD2800040, 0xD65F03C0),
            base_pc=0x7200000000,
        )
        merged_funcs, _ = cp._merge_lifted_programs([lifted, lifted2])
        merged_text = "\n".join(merged_funcs)
        self.assertEqual(
            merged_text.count("#ifdef _WIN32\n__declspec(dllexport)\n#endif\nint recomp_module_entry("),
            1,
        )
        self.assertEqual(
            merged_text.count("#ifdef _WIN32\n__declspec(dllexport)\n#endif\nrecomp_fn_t recomp_lookup_fn("),
            1,
        )

    def test_resolve_compiler_windows_vs_linux_default(self):
        with tempfile.TemporaryDirectory() as td:
            fake_zig = Path(td) / ("zig.exe" if os.name == "nt" else "zig")
            fake_zig.write_bytes(b"")

            win_cmd = cp.resolve_compiler(fake_zig, target="x86_64-windows-gnu")
            self.assertEqual(
                win_cmd,
                [str(fake_zig), "cc", "-target", "x86_64-windows-gnu", "-mcpu=x86_64_v3"],
            )

            linux_cmd = cp.resolve_compiler(fake_zig)
            self.assertEqual(
                linux_cmd,
                [str(fake_zig), "cc", "-target", "x86_64-linux-gnu.2.35", "-mcpu=znver2"],
            )

            with mock.patch("shutil.which", return_value=None):
                fallback = cp.resolve_compiler(None)
                self.assertEqual(fallback, ["gcc", "-march=znver2"])

    def test_compile_chunks_command_flags_for_dll_vs_so(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_zig = root / "zig.exe"
            fake_zig.write_bytes(b"")
            chunk = root / "chunks" / "chunk_000.c"
            chunk.parent.mkdir()
            chunk.write_text("int recomp_module_entry(const RecompHostAPI_v1 *a) { return 0; }\n", encoding="utf-8")

            recorded_cmds: list[list[str]] = []
            recorded_kwargs: list[dict] = []

            class _FakeProc:
                pid = 1234
                returncode = 0

                async def communicate(self):
                    return b"", b""

            async def _fake_exec(*cmd, **kwargs):
                recorded_cmds.append(list(cmd))
                recorded_kwargs.append(dict(kwargs))
                # Create expected output file for stat/size logging
                if "-o" in cmd:
                    out_p = Path(cmd[cmd.index("-o") + 1])
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_bytes(b"MZ" + b"\x00" * 62)
                return _FakeProc()

            out_dll = root / "out" / "libgame.dll"
            with mock.patch("asyncio.create_subprocess_exec", side_effect=_fake_exec), mock.patch.object(
                cp, "_audit_pe_imports", return_value=[]
            ) as pe_audit, mock.patch.object(cp, "audit_undefined_symbols") as elf_audit:
                asyncio.run(
                    cp.compile_chunks_to_shared_lib(
                        chunk_files=[chunk],
                        cache_dir=root / "cache",
                        output_so=out_dll,
                        include_dir=INCLUDE_DIR,
                        zig_bin=fake_zig,
                        pc_map_entries=[(0x1000, 0x7100000000)],
                    )
                )

            self.assertEqual(pe_audit.call_count, 1)
            self.assertEqual(elf_audit.call_count, 0)
            self.assertTrue(out_dll.with_suffix(".recomp_pcs").is_file())
            self.assertEqual(len(recorded_cmds), 2)
            compile_cmd, link_cmd = recorded_cmds
            self.assertIn("x86_64-windows-gnu", compile_cmd)
            self.assertIn("-mcpu=x86_64_v3", compile_cmd)
            self.assertIn("-fvisibility=hidden", compile_cmd)
            self.assertIn("-Wa,-mbig-obj", compile_cmd)
            self.assertNotIn("-fno-plt", compile_cmd)
            self.assertNotIn("-fPIC", compile_cmd)
            self.assertIn("-shared", link_cmd)
            self.assertIn("-lkernel32", link_cmd)
            self.assertIn("-lm", link_cmd)
            self.assertNotIn("-Wl,-Bsymbolic", link_cmd)
            if os.name == "nt":
                for kw in recorded_kwargs:
                    self.assertNotIn("start_new_session", kw)

    def test_audit_pe_imports_synthetic_clean_and_forbidden(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clean_dll = root / "clean.dll"
            clean_dll.write_bytes(
                _build_synthetic_pe32_plus_dll(
                    [
                        ("KERNEL32.dll", ["QueryPerformanceCounter", "QueryPerformanceFrequency", "VirtualProtect"]),
                        ("api-ms-win-crt-math-l1-1-0.dll", ["sqrt", "floor"]),
                    ]
                )
            )
            self.assertEqual(cp._audit_pe_imports(clean_dll), [])

            dirty_dll = root / "dirty.dll"
            dirty_dll.write_bytes(
                _build_synthetic_pe32_plus_dll(
                    [
                        ("KERNEL32.dll", ["QueryPerformanceCounter"]),
                        ("vulkan-1.dll", ["vkQueuePresentKHR"]),
                        ("SDL3.dll", ["SDL_Init"]),
                        ("libpulse.dll", ["pa_simple_new"]),
                        ("libasound.dll", ["snd_pcm_open"]),
                    ]
                )
            )
            self.assertEqual(
                cp._audit_pe_imports(dirty_dll),
                ["vkQueuePresentKHR", "SDL_Init", "pa_simple_new", "snd_pcm_open"],
            )

            not_pe = root / "bad.dll"
            not_pe.write_bytes(b"\x7fELF" + b"\x00" * 64)
            with self.assertRaises(RuntimeError):
                cp._audit_pe_imports(not_pe)

    def test_e2e_arm64_pe_dll_compile_audit_and_ctypes_exec(self):
        zig_bin = _find_windows_zig()
        if zig_bin is None:
            self.skipTest("Portable Zig (%LOCALAPPDATA%\\RecompDeck-tools\\zig\\zig.exe) not found")

        # Function 0 (0x7100000000):
        #   stp x29, x30, [sp, #-16]!
        #   mrs x9, cntpct_el0        (0xD53BE029)
        #   subs xzr, x9, #0          (0xF100013F)
        #   cset x19, ne              (0x9A9F07F3 -> CSINC X19, XZR, XZR, EQ => 1 if NE)
        #   bl +0x10 -> 0x7100000020  (0x94000004)
        #   add x0, x0, x19           (0x8B130000) -> 41 + 1 = 42
        #   ldp x29, x30, [sp], #16   (0xA8C17BFD)
        #   ret                       (0xD65F03C0)
        # Function 1 (0x7100000020):
        #   movz x0, #41              (0xD2800520)
        #   ret                       (0xD65F03C0)
        words = [
            0xA9BF7BFD,
            0xD53BE029,
            0xF100013F,
            0x9A9F07F3,
            0x94000004,
            0x8B130000,
            0xA8C17BFD,
            0xD65F03C0,
            0xD2800520,
            0xD65F03C0,
        ]
        raw = struct.pack(f"<{len(words)}I", *words)
        base_pc = 0x7100000000
        lifted = a64_lifter.lift_arm64_text_to_c(raw, base_pc=base_pc)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            decl_pcs = [pc for _host, pc in lifted.pc_map_entries]
            chunks = cp.partition_functions_to_chunks(
                lifted.c_functions,
                root / "chunks",
                chunk_size=1,
                decl_pcs=decl_pcs,
            )
            self.assertGreaterEqual(len(chunks), 2)

            out_dll = root / "libgame.dll"
            built = asyncio.run(
                cp.compile_chunks_to_shared_lib(
                    chunk_files=chunks,
                    cache_dir=root / "cache",
                    output_so=out_dll,
                    include_dir=INCLUDE_DIR,
                    zig_bin=zig_bin,
                    pc_map_entries=lifted.pc_map_entries,
                )
            )
            self.assertTrue(built.is_file())
            self.assertTrue(out_dll.with_suffix(".recomp_pcs").is_file())
            self.assertEqual(cp._audit_pe_imports(out_dll), [])
            imports = cp._parse_pe_imports(out_dll)
            qpc_syms = {sym for _dll, sym in imports}
            self.assertIn("QueryPerformanceCounter", qpc_syms)

            if os.name == "nt":
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
                kernel32.VirtualAlloc.restype = ctypes.c_void_p
                kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
                kernel32.VirtualFree.restype = ctypes.c_int
                kernel32.FreeLibrary.argtypes = [ctypes.c_void_p]

                arena_size = 0x70300000
                guest_mem = kernel32.VirtualAlloc(None, arena_size, 0x2000, 0x04)  # MEM_RESERVE
                self.assertTrue(guest_mem)
                stack_page = kernel32.VirtualAlloc(guest_mem + 0x701FF000, 0x1000, 0x1000, 0x04)  # MEM_COMMIT
                self.assertTrue(stack_page)

                api = _RecompHostAPIv1()
                api.abi_version = 1
                api.struct_size = ctypes.sizeof(_RecompHostAPIv1)
                api.guest_base = guest_mem
                api.guest_arena_size = arena_size

                dll = ctypes.CDLL(str(out_dll))
                try:
                    entry = dll.recomp_module_entry
                    entry.argtypes = [ctypes.POINTER(_RecompHostAPIv1)]
                    entry.restype = ctypes.c_int
                    rc = entry(ctypes.byref(api))
                    self.assertEqual(rc, 42)

                    lookup = dll.recomp_lookup_fn
                    lookup.argtypes = [ctypes.c_uint64]
                    lookup.restype = ctypes.c_void_p
                    self.assertTrue(lookup(base_pc))
                    self.assertTrue(lookup(base_pc + 0x20))
                    self.assertIsNone(lookup(0xDEADBEEF))
                finally:
                    kernel32.FreeLibrary(ctypes.c_void_p(dll._handle))
                    kernel32.VirtualFree(ctypes.c_void_p(guest_mem), 0, 0x8000)  # MEM_RELEASE

    def test_e2e_multi_module_to_dll(self):
        zig_bin = _find_windows_zig()
        if zig_bin is None:
            self.skipTest("Portable Zig (%LOCALAPPDATA%\\RecompDeck-tools\\zig\\zig.exe) not found")

        def _nso_with_ret_val(imm: int) -> bytes:
            nso = bytearray(_make_minimal_nso(init_pc=0x20))
            # NSO header is 0x100; text starts at 0x100, init_pc=0x20 -> file off 0x120
            struct.pack_into("<II", nso, 0x120, 0xD2800000 | (imm << 5), 0xD65F03C0)
            return bytes(nso)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            main_dir = root / "mod_main"
            sdk_dir = root / "mod_sdk"
            main_dir.mkdir()
            sdk_dir.mkdir()
            (main_dir / "main").write_bytes(_nso_with_ret_val(7))
            (sdk_dir / "main").write_bytes(_nso_with_ret_val(11))

            specs = [
                cp.ModuleBuildSpec(
                    pkg=cp.TitlePackage(title_id="01007EF00011E000", base_path=main_dir),
                    text_base=0x7100000000,
                    extra_starts_extra=[0x7100000020],
                ),
                cp.ModuleBuildSpec(
                    pkg=cp.TitlePackage(title_id="sdk", base_path=sdk_dir),
                    text_base=0x7200000000,
                    extra_starts_extra=[0x7200000020],
                ),
            ]
            out_dll = root / "libgame_multi.dll"
            built, _vfs = asyncio.run(
                cp.build_multi_module_to_libgame(
                    specs=specs,
                    work_dir=root / "work",
                    cache_dir=root / "cache",
                    output_so=out_dll,
                    include_dir=INCLUDE_DIR,
                    zig_bin=zig_bin,
                )
            )
            self.assertTrue(built.is_file())
            self.assertTrue(out_dll.with_suffix(".recomp_pcs").is_file())
            self.assertEqual(cp._audit_pe_imports(out_dll), [])
            if os.name == "nt":
                arena = (ctypes.c_uint8 * 4096)()
                api = _RecompHostAPIv1()
                api.abi_version = 1
                api.struct_size = ctypes.sizeof(_RecompHostAPIv1)
                api.guest_base = ctypes.cast(arena, ctypes.c_void_p)
                api.guest_arena_size = ctypes.sizeof(arena)
                dll = ctypes.CDLL(str(out_dll))
                try:
                    entry = dll.recomp_module_entry
                    entry.argtypes = [ctypes.POINTER(_RecompHostAPIv1)]
                    entry.restype = ctypes.c_int
                    self.assertEqual(entry(ctypes.byref(api)), 0)
                    lookup = dll.recomp_lookup_fn
                    lookup.argtypes = [ctypes.c_uint64]
                    lookup.restype = ctypes.c_void_p
                    main_fn_ptr = lookup(0x7100000020)
                    sdk_fn_ptr = lookup(0x7200000020)
                    self.assertTrue(main_fn_ptr)
                    self.assertTrue(sdk_fn_ptr)
                    fn_t = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.POINTER(_RecompHostAPIv1), ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64)
                    regs = (ctypes.c_uint64 * 32)()
                    self.assertEqual(fn_t(main_fn_ptr)(ctypes.byref(api), regs, 0x100), 7)
                    self.assertEqual(fn_t(sdk_fn_ptr)(ctypes.byref(api), regs, 0x100), 11)
                finally:
                    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                    kernel32.FreeLibrary.argtypes = [ctypes.c_void_p]
                    kernel32.FreeLibrary(ctypes.c_void_p(dll._handle))


class TestWinLiveBoot(unittest.TestCase):
    def test_zero_third_party_brand_names(self):
        for path in (WIN_LIVE_BOOT_PY, Path(__file__).resolve()):
            lower = path.read_text(encoding="utf-8").lower()
            for term in FORBIDDEN_TERMS:
                self.assertNotIn(term, lower, f"Forbidden brand term {term!r} in {path.name}")

    def test_help_and_missing_game_dir(self):
        res = subprocess.run(
            [sys.executable, str(WIN_LIVE_BOOT_PY), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        for flag in (
            "--game-dir",
            "--work-dir",
            "--cache-dir",
            "--save-dir",
            "--title-id",
            "--zig",
            "--sdl3",
            "--jobs",
            "--rebuild",
            "--no-cache",
            "--build-only",
            "--headless",
            "--dry-run",
        ):
            self.assertIn(flag, res.stdout)

        with tempfile.TemporaryDirectory() as td:
            bad = subprocess.run(
                [sys.executable, str(WIN_LIVE_BOOT_PY), "--game-dir", str(Path(td) / "missing")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("extracted title directory not found", bad.stderr)

    def test_dry_run_resolves_paths_and_env(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ext = root / "extracted"
            (ext / "exefs").mkdir(parents=True)
            (ext / "romfs").mkdir(parents=True)
            (ext / "exefs" / "main").write_bytes(_make_minimal_nso())
            (root / "SDL3.dll").write_bytes(b"MZ")
            fake_zig = root / "zig.exe"
            fake_zig.write_bytes(b"")

            res = subprocess.run(
                [
                    sys.executable,
                    str(WIN_LIVE_BOOT_PY),
                    "--game-dir",
                    str(ext),
                    "--work-dir",
                    str(root / "work"),
                    "--save-dir",
                    str(root / "saves"),
                    "--zig",
                    str(fake_zig),
                    "--build-only",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("TITLE_ID=01007EF00011E000", res.stdout)
            self.assertIn(f"ZIG_BIN={fake_zig}", res.stdout)
            self.assertIn(f"SDL3_DLL={root / 'SDL3.dll'}", res.stdout)
            self.assertIn("libgame_multi.dll", res.stdout)
            self.assertIn("BUILD_ONLY=1", res.stdout)

            env = os.environ.copy()
            env["RECOMPDECK_GAME_DIR"] = str(ext)
            res_env = subprocess.run(
                [
                    sys.executable,
                    str(WIN_LIVE_BOOT_PY),
                    "--work-dir",
                    str(root / "work"),
                    "--zig",
                    str(fake_zig),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(res_env.returncode, 0, res_env.stderr)
            self.assertIn(f"EXEFS_DIR={ext / 'exefs'}", res_env.stdout)

    def test_prepare_and_build_modules_writes_patches_manifest_and_entry_order(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exefs = root / "exefs"
            romfs = root / "romfs"
            exefs.mkdir()
            romfs.mkdir()
            (exefs / "main").write_bytes(_make_minimal_nso(init_pc=0x40))
            (exefs / "sdk").write_bytes(_make_minimal_nso(init_pc=0x20))
            (exefs / "subsdk0").write_bytes(_make_minimal_nso(init_pc=0x30))
            work = root / "work"
            work.mkdir()
            fake_zig = root / "zig.exe"
            fake_zig.write_bytes(b"")

            async def _fake_build(**kwargs):
                out_dll = kwargs["output_so"]
                out_dll.write_bytes(b"MZ")
                out_dll.with_suffix(".recomp_pcs").write_bytes(b"RPCS\x00\x00\x00\x00")
                return out_dll, None

            with mock.patch.object(win_live_boot, "build_multi_module_to_libgame", side_effect=_fake_build) as m_build:
                out_dll, patches_path, manifest = win_live_boot.prepare_and_build_modules(
                    exefs_dir=exefs,
                    romfs_dir=romfs,
                    work_dir=work,
                    cache_dir=root / "cache",
                    title_id="01007EF00011E000",
                    zig_bin=fake_zig,
                    jobs=4,
                    force_rebuild=False,
                    keep_cache=True,
                )

            self.assertEqual(m_build.call_count, 1)
            self.assertEqual(out_dll.name, "libgame_multi.dll")
            self.assertTrue(patches_path.read_bytes().startswith(b"RDPA"))
            # Init order: sdk (0x7200000000 - 0x7100000000 + 0x20), subsdk0 (+0x30), main (+0x40)
            self.assertEqual(manifest["entry_offs"], "0x100000020,0x200000030,0x40")
            saved_manifest = json.loads((work / "segments_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_manifest["entry_offs"], "0x100000020,0x200000030,0x40")
            self.assertEqual(saved_manifest["init_arrays"], [])

    def _prepare_horizon_test_manifest(
        self,
        root: Path,
        sdk_init_pc: int,
        subsdk0_init_pc: int,
        main_init_pc: int,
        check_reuse: bool = False,
    ) -> tuple[dict[str, object], Path]:
        exefs = root / "exefs"
        romfs = root / "romfs"
        exefs.mkdir()
        romfs.mkdir()

        stb_global_func = (1 << 4) | 2
        stb_weak_func = (2 << 4) | 2
        (exefs / "sdk").write_bytes(
            _make_horizon_nso(
                init_pc=sdk_init_pc,
                init_array_entries=(0x200, 0x220),
                exports=(
                    ("_init_libc0", 0x40, stb_global_func, 1),
                    ("nnosInitialize", 0x60, stb_global_func, 1),
                    ("_init_libc1", 0x80, stb_global_func, 1),
                    ("nninitInitializeSdkModule", 0xA0, stb_global_func, 1),
                    ("nninitStartup", 0xC0, stb_weak_func, 1),
                    ("_init_libc2", 0xE0, stb_global_func, 1),
                ),
            )
        )
        (exefs / "subsdk0").write_bytes(
            _make_horizon_nso(
                init_pc=subsdk0_init_pc,
                init_array_entries=(0x240,),
            )
        )
        (exefs / "main").write_bytes(
            _make_horizon_nso(
                init_pc=main_init_pc,
                init_array_entries=(0x260, 0x280, 0x2A0),
                exports=(
                    ("nninitStartup", 0x100, stb_global_func, 1),
                    ("nnMain", 0x140, stb_global_func, 1),
                ),
            )
        )

        work = root / "work"
        work.mkdir()
        fake_zig = root / "zig.exe"
        fake_zig.write_bytes(b"")

        async def _fake_build(**kwargs):
            out_dll = kwargs["output_so"]
            out_dll.write_bytes(b"MZ")
            out_dll.with_suffix(".recomp_pcs").write_bytes(b"RPCS\x00\x00\x00\x00")
            return out_dll, None

        with mock.patch.object(win_live_boot, "build_multi_module_to_libgame", side_effect=_fake_build) as m_build:
            _dll1, _patches1, manifest1 = win_live_boot.prepare_and_build_modules(
                exefs_dir=exefs,
                romfs_dir=romfs,
                work_dir=work,
                cache_dir=root / "cache",
                title_id="01007EF00011E000",
                zig_bin=fake_zig,
                jobs=4,
                force_rebuild=False,
                keep_cache=True,
            )
            self.assertEqual(m_build.call_count, 1)

            if check_reuse:
                # Second invocation without NSO changes must reuse up-to-date libgame_multi.dll.
                _dll2, _patches2, manifest2 = win_live_boot.prepare_and_build_modules(
                    exefs_dir=exefs,
                    romfs_dir=romfs,
                    work_dir=work,
                    cache_dir=root / "cache",
                    title_id="01007EF00011E000",
                    zig_bin=fake_zig,
                    jobs=4,
                    force_rebuild=False,
                    keep_cache=True,
                )
                self.assertEqual(m_build.call_count, 1)
                self.assertEqual(manifest2["init_arrays"], manifest1["init_arrays"])

        return manifest1, work

    def test_horizon_startup_sequence_init_arrays_and_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            manifest1, work = self._prepare_horizon_test_manifest(
                Path(td),
                sdk_init_pc=0x20,
                subsdk0_init_pc=0x30,
                main_init_pc=0x50,
                check_reuse=True,
            )

            self.assertEqual(manifest1["init_arrays"], [])
            expected_entry_offs = ",".join(
                [
                    "va:0x7200000040",  # _init_libc0
                    "va:0x7200000060",  # nnosInitialize
                    "va:0x7200000080",  # _init_libc1
                    "va:0x72000000A0",  # nninitInitializeSdkModule
                    "va:0x7100000100",  # nninitStartup (strong main override over weak sdk)
                    "va:0x72000000E0",  # _init_libc2
                    "va:0x7200000020",  # sdk DT_INIT
                    "va:0x7300000030",  # subsdk0 DT_INIT
                    "va:0x7100000050",  # main DT_INIT
                    "va:0x7100000140",  # nnMain
                ]
            )
            self.assertEqual(manifest1["entry_offs"], expected_entry_offs)
            self.assertNotIn("init_arrays", manifest1["entry_offs"].split(","))
            saved = json.loads((work / "segments_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["entry_offs"], expected_entry_offs)
            self.assertEqual(saved["init_arrays"], [])

    def test_horizon_startup_collects_init_arrays_when_init_pc_zero(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, _work = self._prepare_horizon_test_manifest(
                Path(td),
                sdk_init_pc=0x20,
                subsdk0_init_pc=0,
                main_init_pc=0,
            )

            expected_init_arrays = [
                {"module": "subsdk0", "va_hex": "0x7300000C20", "count": 1},
                {"module": "main", "va_hex": "0x7100000C20", "count": 3},
            ]
            self.assertEqual(manifest["init_arrays"], expected_init_arrays)
            expected_entry_offs = ",".join(
                [
                    "va:0x7200000040",  # _init_libc0
                    "va:0x7200000060",  # nnosInitialize
                    "va:0x7200000080",  # _init_libc1
                    "va:0x72000000A0",  # nninitInitializeSdkModule
                    "va:0x7100000100",  # nninitStartup
                    "va:0x72000000E0",  # _init_libc2
                    "va:0x7200000020",  # sdk DT_INIT (sdk omitted from init_arrays)
                    "init_arrays",      # subsdk0 + main have init_pc == 0
                    "va:0x7100000140",  # nnMain
                ]
            )
            self.assertEqual(manifest["entry_offs"], expected_entry_offs)
            self.assertIn("init_arrays", manifest["entry_offs"].split(","))

    def test_launcher_passes_init_array_cli_args_and_entry_offs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ext = root / "extracted"
            (ext / "exefs").mkdir(parents=True)
            (ext / "romfs").mkdir(parents=True)
            (ext / "exefs" / "main").write_bytes(_make_minimal_nso())
            fake_zig = root / "zig.exe"
            fake_zig.write_bytes(b"")
            work = root / "work"
            work.mkdir()
            save = root / "saves"
            out_dll = work / "libgame_multi.dll"
            patches = work / "patches.bin"
            ro_bin = work / "rodata.bin"
            ro_bin.write_bytes(b"\x00" * 16)

            fake_manifest = {
                "title_id": "01007EF00011E000",
                "loads": [{"path": str(ro_bin), "va_hex": "0x7100000400"}],
                "init_arrays": [
                    {"module": "sdk", "va_hex": "0x7200000C20", "count": 2},
                    {"module": "main", "va_hex": "0x7100000C20", "count": 3},
                ],
                "entry_offs": "va:0x7200000060,init_arrays,va:0x7100000140",
                "romfs_dir": str(ext / "romfs"),
            }

            recorded: dict[str, object] = {}

            def _fake_run(cmd, env=None, **_kwargs):
                recorded["cmd"] = list(cmd)
                recorded["env"] = dict(env or {})
                return subprocess.CompletedProcess(cmd, 0)

            clean_env = {k: v for k, v in os.environ.items() if k != "RECOMPDECK_ENTRY_OFF"}
            with mock.patch.dict(os.environ, clean_env, clear=True), mock.patch.object(
                win_live_boot, "ensure_win_runner_built"
            ), mock.patch.object(
                win_live_boot,
                "prepare_and_build_modules",
                return_value=(out_dll, patches, fake_manifest),
            ), mock.patch.object(win_live_boot.subprocess, "run", side_effect=_fake_run):
                rc = win_live_boot.main(
                    [
                        "--game-dir",
                        str(ext),
                        "--work-dir",
                        str(work),
                        "--save-dir",
                        str(save),
                        "--zig",
                        str(fake_zig),
                        "--headless",
                    ]
                )

            self.assertEqual(rc, 0)
            cmd = recorded["cmd"]
            init_pairs = [
                cmd[i + 1]
                for i, tok in enumerate(cmd)
                if tok == "--init-array" and i + 1 < len(cmd)
            ]
            self.assertEqual(init_pairs, ["0x7200000C20:2", "0x7100000C20:3"])
            self.assertNotIn("--windowed", cmd)
            self.assertEqual(recorded["env"]["RECOMPDECK_ENTRY_OFF"], fake_manifest["entry_offs"])
            self.assertEqual(recorded["env"]["RECOMPDECK_HEADLESS"], "1")

            win_cmd = win_live_boot.build_runner_launch_cmd(
                runner_exe=root / "deck-recomp-runner.exe",
                title_id="01007EF00011E000",
                output_dll=out_dll,
                patches_path=patches,
                manifest=fake_manifest,
                save_dir=save,
                headless=False,
            )
            self.assertIn("--windowed", win_cmd)

    def test_e2e_runner_horizon_init_arrays_va_and_legacy_entry(self):
        if os.name != "nt":
            self.skipTest("Windows runner execution test requires Windows")
        zig_bin = _find_windows_zig()
        if zig_bin is None:
            self.skipTest("Portable Zig (%LOCALAPPDATA%\\RecompDeck-tools\\zig\\zig.exe) not found")

        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "build_win_runner.py"), "--zig", str(zig_bin)],
            cwd=str(REPO_ROOT),
            check=True,
        )
        runner_exe = REPO_ROOT / "native_runner" / "deck-recomp-runner.exe"
        self.assertTrue(runner_exe.is_file())

        guest_c = r"""
#include <stdint.h>
#include "recomp_host_api.h"

#define HLE_MAIN_THREAD 0x103FULL
#define LOG_VA 0x1000000000ULL

static void append_step(const RecompHostAPI_v1 *api, uint64_t step) {
    volatile uint64_t *log = (volatile uint64_t *)(api->guest_base + LOG_VA);
    uint64_t idx = log[0];
    log[1 + idx] = step;
    log[0] = idx + 1;
}

static uint64_t fn_nnos_init(const RecompHostAPI_v1 *api, uint64_t *x, uint64_t sp) {
    (void)sp;
    if (x[0] != HLE_MAIN_THREAD || x[1] != 0ULL) return 10ULL;
    volatile uint64_t *tls = (volatile uint64_t *)(api->guest_base + 0x6FFE0000ULL);
    if (tls[0x1F0 / 8] != 0x6FFE0400ULL || tls[0x1F8 / 8] != 0x6FFE0800ULL) return 15ULL;
    *(volatile uint64_t *)(api->guest_base + 0x6FFE0400ULL) = 0xCAFE1234ULL;
    append_step(api, 1ULL);
    return 0ULL;
}

static uint64_t fn_sdk_ctor0(const RecompHostAPI_v1 *api, uint64_t *x, uint64_t sp) {
    (void)sp;
    if (x[0] != HLE_MAIN_THREAD || x[1] != 0ULL) return 11ULL;
    append_step(api, 2ULL);
    return 1234ULL;  /* void ctor scratch in x0 must not abort sequence */
}

static uint64_t fn_sdk_ctor1(const RecompHostAPI_v1 *api, uint64_t *x, uint64_t sp) {
    (void)sp;
    if (x[0] != HLE_MAIN_THREAD || x[1] != 0ULL) return 12ULL;
    append_step(api, 3ULL);
    return 0ULL;
}

static uint64_t fn_main_ctor0(const RecompHostAPI_v1 *api, uint64_t *x, uint64_t sp) {
    (void)sp;
    if (x[0] != HLE_MAIN_THREAD || x[1] != 0ULL) return 13ULL;
    append_step(api, 4ULL);
    return 0ULL;
}

static uint64_t fn_worker(const RecompHostAPI_v1 *api, uint64_t *x, uint64_t sp) {
    (void)x;
    (void)sp;
    uint64_t tls_va = api->get_tpidrro_el0 ? api->get_tpidrro_el0() : 0ULL;
    if (tls_va < 0x6FFE1000ULL) return 41ULL;
    const volatile uint64_t *wtls = (const volatile uint64_t *)(api->guest_base + tls_va);
    if (wtls[0x1F0 / 8] != tls_va + 0x400ULL || wtls[0x1F8 / 8] != tls_va + 0x200ULL) return 42ULL;
    if (wtls[0x1F0 / 8] == 0x6FFE0400ULL) return 43ULL;

    volatile uint32_t *mtx = (volatile uint32_t *)(api->guest_base + 0x1000001000ULL);
    volatile uint32_t *started = (volatile uint32_t *)(api->guest_base + 0x1000001008ULL);
    volatile uint32_t *worker_ok = (volatile uint32_t *)(api->guest_base + 0x100000100CULL);
    volatile uint64_t *seen_tpidr = (volatile uint64_t *)(api->guest_base + 0x1000001010ULL);
    *seen_tpidr = wtls[0x1F0 / 8];

    uint64_t tid_r[8] = { 0ULL, 0xFFFF8000ULL };
    if (api->svc_dispatch(0x25u, tid_r) != 0ULL || tid_r[1] == 0ULL) return 44ULL;
    uint32_t wtag = (uint32_t)tid_r[1];

    __atomic_store_n((uint32_t *)mtx, wtag, __ATOMIC_SEQ_CST);
    __atomic_store_n((uint32_t *)started, 1u, __ATOMIC_SEQ_CST);

    uint64_t wr[8] = { 0x1000001000ULL, 0x1000001004ULL, (uint64_t)wtag, (uint64_t)(-1LL) };
    if (api->svc_dispatch(0x1Cu, wr) != 0ULL) return 45ULL;
    if (__atomic_load_n((uint32_t *)mtx, __ATOMIC_SEQ_CST) != wtag) return 46ULL;
    __atomic_store_n((uint32_t *)mtx, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n((uint32_t *)worker_ok, 1u, __ATOMIC_SEQ_CST);
    return 0ULL;
}

static uint64_t fn_nn_main(const RecompHostAPI_v1 *api, uint64_t *x, uint64_t sp) {
    (void)sp;
    if (x[0] != HLE_MAIN_THREAD || x[1] != 0ULL) return 14ULL;
    const volatile uint64_t *log = (const volatile uint64_t *)(api->guest_base + LOG_VA);
    if (log[0] != 4ULL) return 20ULL;
    if (log[1] != 1ULL || log[2] != 2ULL || log[3] != 3ULL || log[4] != 4ULL) return 21ULL;

    /* Verify expanded 128 KiB TLS window upper half is mapped and writable. */
    volatile uint64_t *tls_upper = (volatile uint64_t *)(api->guest_base + 0x6FFFEFF8ULL);
    *tls_upper = 0x55AAULL;
    if (*tls_upper != 0x55AAULL) return 22ULL;

    /* Verify svcWaitProcessWideKeyAtomic timeout returns 0xEA01 with mutex left unlocked. */
    volatile uint32_t *mtx = (volatile uint32_t *)(api->guest_base + 0x1000001000ULL);
    volatile uint32_t *cv = (volatile uint32_t *)(api->guest_base + 0x1000001004ULL);
    volatile uint32_t *started = (volatile uint32_t *)(api->guest_base + 0x1000001008ULL);
    volatile uint32_t *worker_ok = (volatile uint32_t *)(api->guest_base + 0x100000100CULL);
    volatile uint64_t *seen_tpidr = (volatile uint64_t *)(api->guest_base + 0x1000001010ULL);
    *mtx = HLE_MAIN_THREAD;
    *cv = 0u;
    *started = 0u;
    *worker_ok = 0u;
    *seen_tpidr = 0ULL;
    uint64_t to_r[8] = { 0x1000001000ULL, 0x1000001004ULL, HLE_MAIN_THREAD, 2000000ULL };
    if (api->svc_dispatch(0x1Cu, to_r) != 0xEA01ULL) return 23ULL;
    if (__atomic_load_n((uint32_t *)mtx, __ATOMIC_SEQ_CST) != 0u) return 24ULL;
    if (__atomic_load_n((uint32_t *)cv, __ATOMIC_SEQ_CST) != 0u) return 25ULL;

    /* Spawn worker, check *cv_va 0->1->0 fast-path signal and disjoint +0x1F0 TLS. */
    uint64_t cr[8] = { 0ULL, 0x7100000400ULL, 0ULL, 0x70200000ULL, 44ULL, 0ULL };
    if (api->svc_dispatch(0x08u, cr) != 0ULL || cr[1] == 0ULL) return 26ULL;
    uint32_t th = (uint32_t)cr[1];
    uint64_t sr[8] = { th };
    if (api->svc_dispatch(0x09u, sr) != 0ULL) return 27ULL;

    while (__atomic_load_n((uint32_t *)started, __ATOMIC_SEQ_CST) == 0u ||
           __atomic_load_n((uint32_t *)mtx, __ATOMIC_SEQ_CST) != 0u) {
        uint64_t slp[8] = { 1000000ULL };
        (void)api->svc_dispatch(0x0Bu, slp);
    }
    if (__atomic_load_n((uint32_t *)cv, __ATOMIC_SEQ_CST) != 1u) return 28ULL;
    if (__atomic_load_n((uint32_t *)cv, __ATOMIC_SEQ_CST) != 0u) {
        uint64_t sig_r[8] = { 0x1000001004ULL, 1ULL };
        if (api->svc_dispatch(0x1Du, sig_r) != 0ULL) return 29ULL;
    }
    if (__atomic_load_n((uint32_t *)cv, __ATOMIC_SEQ_CST) != 0u) return 30ULL;

    *(volatile uint32_t *)(api->guest_base + 0x1000001020ULL) = th;
    uint64_t wr[8] = { 0ULL, 0x1000001020ULL, 1ULL, (uint64_t)(-1LL) };
    if (api->svc_dispatch(0x18u, wr) != 0ULL || wr[1] != 0ULL) return 31ULL;
    uint64_t cl_r[8] = { th };
    (void)api->svc_dispatch(0x16u, cl_r);

    if (__atomic_load_n((uint32_t *)worker_ok, __ATOMIC_SEQ_CST) != 1u) return 32ULL;
    if (*seen_tpidr == 0ULL || *seen_tpidr == 0x6FFE0400ULL) return 33ULL;
    const volatile uint64_t *main_tls = (const volatile uint64_t *)(api->guest_base + 0x6FFE0000ULL);
    if (main_tls[0x1F0 / 8] != 0x6FFE0400ULL) return 34ULL;
    if (*(const volatile uint64_t *)(api->guest_base + 0x6FFE0400ULL) != 0xCAFE1234ULL) return 35ULL;
    return 0ULL;
}

static uint64_t fn_legacy_single(const RecompHostAPI_v1 *api, uint64_t *x, uint64_t sp) {
    (void)api;
    (void)sp;
    return (x[0] == HLE_MAIN_THREAD && x[1] == 0ULL) ? 42ULL : 99ULL;
}

typedef uint64_t (*recomp_fn_t)(const RecompHostAPI_v1 *, uint64_t *, uint64_t);

__declspec(dllexport)
int recomp_module_entry(const RecompHostAPI_v1 *api) {
    (void)api;
    return 0;
}

__declspec(dllexport)
recomp_fn_t recomp_lookup_fn(uint64_t pc) {
    if (pc == 0x7100000040ULL) return fn_legacy_single;
    if (pc == 0x7200000100ULL) return fn_nnos_init;
    if (pc == 0x7200000200ULL) return fn_sdk_ctor0;
    if (pc == 0x7200000220ULL) return fn_sdk_ctor1;
    if (pc == 0x7100000200ULL) return fn_main_ctor0;
    if (pc == 0x7100000300ULL) return fn_nn_main;
    if (pc == 0x7100000400ULL) return fn_worker;
    return 0;
}
"""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            src_c = root / "synth_guest.c"
            dll_path = root / "libgame_multi.dll"
            src_c.write_text(guest_c, encoding="utf-8")
            subprocess.run(
                [
                    str(zig_bin),
                    "cc",
                    "-target",
                    "x86_64-windows-gnu",
                    "-shared",
                    "-O2",
                    f"-I{INCLUDE_DIR}",
                    str(src_c),
                    "-o",
                    str(dll_path),
                ],
                check=True,
            )

            sdk_arr = root / "sdk_init_array.bin"
            main_arr = root / "main_init_array.bin"
            sdk_arr.write_bytes(struct.pack("<3Q", 0x7200000200, 0, 0x7200000220))
            main_arr.write_bytes(struct.pack("<2Q", 0x7100000200, 0x7100009999))

            base_env = os.environ.copy()
            base_env["RECOMPDECK_HEADLESS"] = "1"
            base_env["RECOMPDECK_DATA_DIR"] = str(root / "data")
            base_env["RECOMPDECK_SAVE_DIR"] = str(root / "save")
            base_env["RECOMPDECK_BLACKBOX_PATH"] = str(root / "bb.shm")

            horizon_env = dict(base_env)
            horizon_env["RECOMPDECK_ENTRY_OFF"] = "va:0x7200000100,init_arrays,va:0x7100000300"
            res = subprocess.run(
                [
                    str(runner_exe),
                    "--title-id",
                    "01007EF00011E000",
                    "--lib",
                    str(dll_path),
                    "--load",
                    f"{sdk_arr}@0x7200001000",
                    "--load",
                    f"{main_arr}@0x7100001000",
                    "--init-array",
                    "0x7200001000:3",
                    "--init-array",
                    "0x7100001000:2",
                    "--save-dir",
                    str(root / "save"),
                ],
                env=horizon_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("[deck-recomp-runner] ran 3 init_array constructors", res.stderr)
            self.assertIn("0x7100009999 not found", res.stderr)

            legacy_env = dict(base_env)
            legacy_env["RECOMPDECK_ENTRY_OFF"] = "0x40"
            res_legacy = subprocess.run(
                [
                    str(runner_exe),
                    "--title-id",
                    "01007EF00011E000",
                    "--lib",
                    str(dll_path),
                    "--save-dir",
                    str(root / "save"),
                ],
                env=legacy_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_legacy.returncode, 42, res_legacy.stderr)

            bad_cli = subprocess.run(
                [str(runner_exe), "--lib", str(dll_path), "--init-array", "bad_spec"],
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_cli.returncode, 2)


if __name__ == "__main__":
    unittest.main()
