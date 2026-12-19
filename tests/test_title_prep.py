# SPDX-License-Identifier: MIT
"""Tests for py_modules.title_prep and py_modules.launch_file.

All inputs are synthetic NSO0 modules and program metadata built in memory;
no compiler is invoked.
"""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from py_modules import launch_file as lf  # noqa: E402
from py_modules import title_prep as tp  # noqa: E402
from py_modules.nso_rtld import build_exact_rdpa_patches  # noqa: E402

TITLE_ID = 0x0123456789ABC000
STB_GLOBAL_FUNC = (1 << 4) | 2
STB_WEAK_FUNC = (2 << 4) | 2
R_ABS64 = 257
R_GLOB_DAT = 1025
R_RELATIVE = 1027

TEXT_SIZE = 0x400
RO_MEM = 0x400
RO_SIZE = 0x800
DA_MEM = 0xC00
DA_SIZE = 0x200
IMPORT_SLOT_OFF = 0x100  # data offset of the first import slot


def make_nso(
    init_pc: int = 0x20,
    init_array_entries: Sequence[int] = (),
    exports: Sequence[Tuple[str, int, int, int]] = (),
    imports: Sequence[Tuple[str, int]] = (),
    relatives: Sequence[Tuple[int, int]] = (),
    text_pointers: Sequence[Tuple[int, int]] = (),
    build_id: bytes = b"",
    bss_size: int = 0x40,
) -> bytes:
    """Synthetic uncompressed NSO0 with MOD0, .dynamic, symbols and RELA.

    ``exports``: (name, value, info, shndx); ``imports``: (name, bind) undefined
    symbols bound through GLOB_DAT slots at data+0x100; ``relatives``:
    (data offset, addend); ``text_pointers``: (data offset, text offset)
    stored in data and covered by an ABS64 relocation.
    """
    text = bytearray(TEXT_SIZE)
    rodata = bytearray(RO_SIZE)
    data = bytearray(DA_SIZE)
    mod0_ro_off = 0x10
    dyn_ro_off = 0x40
    mod0_abs = RO_MEM + mod0_ro_off
    dyn_abs = RO_MEM + dyn_ro_off

    struct.pack_into("<3I", text, 0, 1, mod0_abs, dyn_abs)
    if init_pc:
        struct.pack_into("<I", text, init_pc, 0xD65F03C0)  # ret
    for _name, val, _info, shndx in exports:
        if shndx != 0 and 0 < val < len(text):
            struct.pack_into("<I", text, val, 0xD65F03C0)

    rodata[mod0_ro_off : mod0_ro_off + 4] = b"MOD0"
    struct.pack_into("<i", rodata, mod0_ro_off + 4, dyn_abs - mod0_abs)

    tags = []
    if init_pc:
        tags.append((12, init_pc))  # DT_INIT
    if init_array_entries:
        arr_off = 0x20
        for idx, val in enumerate(init_array_entries):
            struct.pack_into("<Q", data, arr_off + idx * 8, val)
        tags.append((25, DA_MEM + arr_off))  # DT_INIT_ARRAY
        tags.append((27, len(init_array_entries) * 8))  # DT_INIT_ARRAYSZ

    syms = [(name, val, info, shndx) for name, val, info, shndx in exports]
    syms += [(name, 0, (bind << 4) | 2, 0) for name, bind in imports]
    if syms:
        sym_ro_off = 0x200
        str_ro_off = sym_ro_off + (1 + len(syms)) * 24
        strtab = bytearray(b"\x00")
        for idx, (name, val, info, shndx) in enumerate(syms, start=1):
            noff = len(strtab)
            strtab.extend(name.encode("ascii") + b"\x00")
            struct.pack_into("<IBBHQQ", rodata, sym_ro_off + idx * 24, noff, info, 0, shndx, val, 4)
        rodata[str_ro_off : str_ro_off + len(strtab)] = strtab
        tags += [(6, RO_MEM + sym_ro_off), (5, RO_MEM + str_ro_off), (10, len(strtab))]

    rela = []
    for j, _imp in enumerate(imports):
        sym_idx = 1 + len(exports) + j
        rela.append((DA_MEM + IMPORT_SLOT_OFF + j * 8, (sym_idx << 32) | R_GLOB_DAT, 0))
    for da_off, addend in relatives:
        rela.append((DA_MEM + da_off, R_RELATIVE, addend))
    for da_off, text_off in text_pointers:
        struct.pack_into("<Q", data, da_off, text_off)
        rela.append((DA_MEM + da_off, R_ABS64, text_off))
    if rela:
        rela_ro_off = 0x600
        for idx, (off, info, addend) in enumerate(rela):
            struct.pack_into("<QQq", rodata, rela_ro_off + idx * 24, off, info, addend)
        tags += [(7, RO_MEM + rela_ro_off), (8, len(rela) * 24)]

    tags.append((0, 0))
    for idx, (tag, val) in enumerate(tags):
        struct.pack_into("<qQ", rodata, dyn_ro_off + idx * 16, tag, val)

    text_foff = 0x100
    ro_foff = text_foff + len(text)
    da_foff = ro_foff + len(rodata)
    hdr = bytearray(0x100)
    hdr[0:4] = b"NSO0"
    struct.pack_into("<3I", hdr, 0x10, text_foff, 0, len(text))
    struct.pack_into("<3I", hdr, 0x20, ro_foff, RO_MEM, len(rodata))
    struct.pack_into("<3I", hdr, 0x30, da_foff, DA_MEM, len(data))
    struct.pack_into("<I", hdr, 0x3C, bss_size)
    hdr[0x40 : 0x40 + len(build_id)] = build_id
    return bytes(hdr) + bytes(text) + bytes(rodata) + bytes(data)


def make_npdm(
    program_id: int = TITLE_ID,
    name: bytes = b"Synthetic",
    acid_range: Optional[Tuple[int, int]] = None,
) -> bytes:
    """Synthetic program metadata: META header, optional ACID, ACI0."""
    hdr = bytearray(0x80)
    hdr[0:4] = b"META"
    hdr[0x20 : 0x20 + len(name)] = name
    acid = b""
    if acid_range is not None:
        acid_buf = bytearray(0x240)
        acid_buf[0x200:0x204] = b"ACID"
        struct.pack_into("<QQ", acid_buf, 0x210, *acid_range)
        acid = bytes(acid_buf)
    aci = bytearray(0x50)
    aci[0:4] = b"ACI0"
    struct.pack_into("<Q", aci, 0x10, program_id)
    struct.pack_into("<II", aci, 0x20, 0x40, 0x10)  # file access section inside ACI0
    acid_off = 0x80 if acid else 0
    aci_off = 0x80 + len(acid)
    struct.pack_into("<4I", hdr, 0x70, aci_off, len(aci), acid_off, len(acid))
    return bytes(hdr) + acid + bytes(aci)


def make_title(root: Path, modules: Dict[str, bytes], npdm: Optional[bytes] = None, romfs: bool = True) -> Path:
    exefs = root / "exefs"
    exefs.mkdir(parents=True)
    for name, blob in modules.items():
        (exefs / name).write_bytes(blob)
    (exefs / "main.npdm").write_bytes(make_npdm() if npdm is None else npdm)
    if romfs:
        (root / "romfs").mkdir()
        (root / "romfs" / "data.bin").write_bytes(b"\x00" * 16)
    return root


def bid(byte: int) -> bytes:
    return bytes([byte]) * 20  # 20 significant bytes, zero padded to 32


# ---------------------------------------------------------------------------
# Program metadata
# ---------------------------------------------------------------------------


class TestProgramMetadata(unittest.TestCase):
    def test_reads_program_id_and_name(self):
        meta = tp.parse_program_metadata(make_npdm())
        self.assertEqual(meta.program_id, TITLE_ID)
        self.assertEqual(meta.title_id_hex, "0123456789ABC000")
        self.assertEqual(meta.name, "Synthetic")

    def test_acid_range_is_enforced(self):
        ok = make_npdm(acid_range=(TITLE_ID, TITLE_ID + 0xFFF))
        self.assertEqual(tp.parse_program_metadata(ok).program_id, TITLE_ID)
        bad = make_npdm(acid_range=(TITLE_ID + 0x1000, TITLE_ID + 0x1FFF))
        with self.assertRaises(tp.TitlePrepError):
            tp.parse_program_metadata(bad)

    def test_rejects_bad_magic_and_short_files(self):
        blob = bytearray(make_npdm())
        blob[0:4] = b"XXXX"
        for bad in (bytes(blob), make_npdm()[:0x7F], b""):
            with self.assertRaises(tp.TitlePrepError):
                tp.parse_program_metadata(bad)

    def test_rejects_offsets_and_sizes_outside_the_file(self):
        good = make_npdm()
        aci_off, aci_size, _ao, _as = struct.unpack_from("<4I", good, 0x70)
        cases = []
        # ACI0 runs past the end of the file.
        b = bytearray(good)
        struct.pack_into("<I", b, 0x74, aci_size + 1)
        cases.append(bytes(b))
        # ACI0 offset beyond the file.
        b = bytearray(good)
        struct.pack_into("<I", b, 0x70, 0xFFFFFFF0)
        cases.append(bytes(b))
        # ACI0 overlapping the META header.
        b = bytearray(good)
        struct.pack_into("<I", b, 0x70, 0x10)
        cases.append(bytes(b))
        # ACI0 smaller than its own header.
        b = bytearray(good)
        struct.pack_into("<I", b, 0x74, 0x20)
        cases.append(bytes(b))
        # Inner section leaves ACI0.
        b = bytearray(good)
        struct.pack_into("<II", b, aci_off + 0x28, 0x48, 0x10)
        cases.append(bytes(b))
        # ACID declared but runs past the end of the file.
        b = bytearray(good)
        struct.pack_into("<II", b, 0x78, 0x80, 0x240)
        cases.append(bytes(b))
        # ACID offset without a size.
        b = bytearray(good)
        struct.pack_into("<II", b, 0x78, 0x80, 0)
        cases.append(bytes(b))
        # Bad ACI0 magic.
        b = bytearray(good)
        b[aci_off : aci_off + 4] = b"ACIX"
        cases.append(bytes(b))
        for idx, blob in enumerate(cases):
            with self.subTest(case=idx), self.assertRaises(tp.TitlePrepError):
                tp.parse_program_metadata(blob)

    def test_rejects_zero_program_id(self):
        with self.assertRaises(tp.TitlePrepError):
            tp.parse_program_metadata(make_npdm(program_id=0))


# ---------------------------------------------------------------------------
# Launch file
# ---------------------------------------------------------------------------

BID_A = "AB" * 32
BID_B = "CD" * 32


def sample_spec() -> lf.LaunchSpec:
    return lf.LaunchSpec(
        title_id=TITLE_ID,
        library="prep/libgame_multi.so",
        modules=[
            lf.LaunchModule("main", 0x7100000000, 0x1000, BID_A),
            lf.LaunchModule("subsdk1", 0x7400000000, 0x2000, BID_B),
        ],
        relocations_path="prep/patches.bin",
        relocations_count=5,
        segments=[
            lf.LaunchSegment("main", "prep/segments/main/rodata.bin", 0x7100000400, 0x800, "r"),
            lf.LaunchSegment("main", "prep/segments/main/data.bin", 0x7100000C00, 0x200, "rw"),
            lf.LaunchSegment("subsdk1", "prep/segments/subsdk1/data.bin", 0x7400000C00, 0x200, "rw"),
        ],
        init_arrays=[lf.LaunchInitArray(0x7100000C20, 3)],
        entries=[
            lf.LaunchEntry(lf.ENTRY_CALL, 0x7400000020),
            lf.LaunchEntry(lf.ENTRY_INIT_ARRAYS),
            lf.LaunchEntry(lf.ENTRY_CALL, 0x7100000140),
        ],
        romfs="romfs",
        fixups=[lf.LaunchFixup(BID_B, 0x40, bytes.fromhex("1F2003D5"))],
    )


class TestLaunchFile(unittest.TestCase):
    def test_round_trip(self):
        spec = sample_spec()
        text = lf.format_launch_file(spec)
        self.assertTrue(text.startswith("recompdeck-launch 1\ntitle 0x0123456789ABC000\n"))
        self.assertTrue(text.endswith("save per-title\nfixup " + BID_B + " 0x40 1F2003D5\nend\n"))
        self.assertEqual(lf.parse_launch_file(text), spec)
        self.assertEqual(lf.format_launch_file(lf.parse_launch_file(text)), text)
        with tempfile.TemporaryDirectory() as td:
            path = lf.write_launch_file(Path(td) / lf.LAUNCH_FILE_NAME, spec)
            self.assertEqual(path.read_bytes(), text.encode("ascii"))
            self.assertEqual(lf.read_launch_file(path), spec)
        self.assertEqual(spec.entry_sequence_string(), "va:0x7400000020,init_arrays,va:0x7100000140")

    def test_parser_accepts_tabs_extra_spaces_and_lowercase_hex(self):
        text = lf.format_launch_file(sample_spec())
        loose = text.replace("relocations prep/patches.bin 0x5", "relocations\t prep/patches.bin   0x5")
        loose = loose.replace("entry call 0x7100000140\n", "  entry call 0x7100000140 \n")
        loose = loose.replace("0x7100000C20", "0x7100000c20")
        self.assertEqual(lf.parse_launch_file(loose), sample_spec())

    def _assert_rejected(self, text: str, fragment: str = "") -> None:
        with self.assertRaises(lf.LaunchFileError) as ctx:
            lf.parse_launch_file(text)
        if fragment:
            self.assertIn(fragment, str(ctx.exception))

    def _mutate(self, old: str, new: str) -> str:
        text = lf.format_launch_file(sample_spec())
        self.assertIn(old, text)
        return text.replace(old, new, 1)

    def test_rejects_unknown_record(self):
        self._assert_rejected(self._mutate("romfs romfs\n", "romfs romfs\nshell rm\n"), "unknown record")
        self._assert_rejected(self._mutate("end\n", "End\n"), "unknown record")

    def test_rejects_bad_header_and_version(self):
        self._assert_rejected(self._mutate("recompdeck-launch 1", "recompdeck-launch 2"), "version")
        self._assert_rejected(self._mutate("recompdeck-launch 1", "recompdeck-launch 0x1"), "version")
        self._assert_rejected(self._mutate("recompdeck-launch 1", "launch 1"), "first line")
        self._assert_rejected(self._mutate("recompdeck-launch 1\n", ""), "first line")

    def test_rejects_path_traversal_and_absolute_paths(self):
        for bad in (
            "../escape.so",
            "prep/../../escape.so",
            "/abs/libgame.so",
            "C:/libgame.so",
            "prep\\libgame.so",
            "./libgame.so",
            "prep//libgame.so",
            "prep/.hidden",
            "prep/",
        ):
            with self.subTest(path=bad):
                self._assert_rejected(self._mutate("library prep/libgame_multi.so", f"library {bad}"))
        self._assert_rejected(self._mutate("romfs romfs", "romfs .."))
        self._assert_rejected(self._mutate("prep/segments/main/data.bin", "prep/segments/../data.bin"))
        self._assert_rejected(self._mutate("library prep/libgame_multi.so", "library " + "a" * 201))
        # Whitespace inside a path just becomes an extra token.
        self._assert_rejected(self._mutate("library prep/libgame_multi.so", "library prep/lib game.so"))

    def test_rejects_oversized_counts(self):
        self._assert_rejected(self._mutate("init-array 0x7100000C20 0x3", "init-array 0x7100000C20 0x100001"))
        self._assert_rejected(self._mutate("init-array 0x7100000C20 0x3", "init-array 0x7100000C20 0x0"))
        self._assert_rejected(self._mutate("relocations prep/patches.bin 0x5", "relocations prep/patches.bin 0x1000001"))
        many = "init-array 0x7100000C20 0x1\n" * (lf.MAX_INIT_ARRAYS + 1)
        self._assert_rejected(self._mutate("init-array 0x7100000C20 0x3\n", many), "init-array")
        entries = "entry call 0x7100000140\n" * (lf.MAX_ENTRIES + 1)
        self._assert_rejected(self._mutate("entry call 0x7100000140\n", entries), "entry")
        fix = self._mutate("1F2003D5", "00" * (lf.MAX_FIXUP_BYTES + 1))
        self._assert_rejected(fix, "fixup")
        too_many_lines = self._mutate("romfs romfs\n", "romfs romfs\n" + "save per-title\n" * lf.MAX_LINES)
        self._assert_rejected(too_many_lines)
        self._assert_rejected(self._mutate("library prep/libgame_multi.so", "library " + "a" * 600), "longer")

        spec = sample_spec()
        spec.modules = [lf.LaunchModule(n, 0x7100000000 + i * 0x100000000, 0x1000, BID_A) for i, n in enumerate(lf.MODULE_LOAD_ORDER)]
        spec.modules.append(lf.LaunchModule("main", 0x7F00000000, 0x1000, BID_A))
        with self.assertRaises(lf.LaunchFileError):
            lf.format_launch_file(spec)

    def test_rejects_malformed_numbers(self):
        for bad in ("7100000140", "0x", "0x-1", "-0x1", "0x7100000140g", "0x00000007100000140", "0X7100000140", "+0x1"):
            with self.subTest(number=bad):
                self._assert_rejected(self._mutate("entry call 0x7100000140", f"entry call {bad}"))
        self._assert_rejected(self._mutate("title 0x0123456789ABC000", "title 0x123456789ABC000"), "16 hex")
        self._assert_rejected(self._mutate("title 0x0123456789ABC000", "title 0x0000000000000000"), "non-zero")
        self._assert_rejected(self._mutate(BID_A, BID_A[:-1]), "build id")
        self._assert_rejected(self._mutate("1F2003D5", "1F2003D"), "fixup")

    def test_rejects_structure_errors(self):
        text = lf.format_launch_file(sample_spec())
        self._assert_rejected(text[:-4], "end")  # truncated: no end record
        self._assert_rejected(text[:-1], "line feed")
        self._assert_rejected(text + "romfs romfs\n", "after 'end'")
        self._assert_rejected(text.replace("\n", "\r\n"), "forbidden byte")
        self._assert_rejected(text.replace("romfs romfs", "romfs r\u00f6mfs"), "ASCII")
        self._assert_rejected(text.replace("romfs romfs\n", "romfs romfs\n\n"), "empty line")
        self._assert_rejected(self._mutate("save per-title\n", ""), "save")
        self._assert_rejected(self._mutate("save per-title", "save shared"), "save rule")
        self._assert_rejected(self._mutate("romfs romfs\n", "romfs romfs\nromfs romfs\n"), "duplicate")
        # Out of order: a module after a segment.
        self._assert_rejected(
            self._mutate("relocations", "module sdk 0x7200000000 0x1000 " + BID_A + "\nrelocations"), "order"
        )
        # Module load order: subsdk1 before main.
        moved = text.replace("module main", "module tmp").replace("module subsdk1", "module main").replace("module tmp", "module subsdk1")
        self._assert_rejected(moved)
        self._assert_rejected(self._mutate("module subsdk1", "module helper"), "module name")
        self._assert_rejected(self._mutate("entry init-arrays", "entry init-arrays now"), "argument")
        self._assert_rejected(self._mutate("init-array 0x7100000C20 0x3\n", ""), "init-arrays")
        self._assert_rejected(self._mutate("rw\nsegment subsdk1", "rwx\nsegment subsdk1"), "permission")
        # Segment outside its module and entry outside every module.
        self._assert_rejected(self._mutate("0x7100000C00 0x200 rw", "0x7100000F00 0x200 rw"), "outside")
        self._assert_rejected(self._mutate("entry call 0x7100000140", "entry call 0x7000000000"), "outside")
        # Fixup for a build id no module has.
        self._assert_rejected(self._mutate("fixup " + BID_B, "fixup " + "EF" * 32), "build id")

    def test_file_size_limit(self):
        spec = sample_spec()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / lf.LAUNCH_FILE_NAME
            path.write_bytes(b"x" * (lf.MAX_FILE_BYTES + 1))
            with self.assertRaises(lf.LaunchFileError):
                lf.read_launch_file(path)
        self.assertTrue(lf.format_launch_file(spec))


# ---------------------------------------------------------------------------
# Title preparation: checks ported from the developer launch script tests
# ---------------------------------------------------------------------------


def _three_module_startup_title(root: Path, sdk_init_pc: int, subsdk0_init_pc: int, main_init_pc: int) -> Path:
    return make_title(
        root,
        {
            "sdk": make_nso(
                init_pc=sdk_init_pc,
                init_array_entries=(0x200, 0x220),
                exports=(
                    ("_init_libc0", 0x40, STB_GLOBAL_FUNC, 1),
                    ("nnosInitialize", 0x60, STB_GLOBAL_FUNC, 1),
                    ("_init_libc1", 0x80, STB_GLOBAL_FUNC, 1),
                    ("nninitInitializeSdkModule", 0xA0, STB_GLOBAL_FUNC, 1),
                    ("nninitStartup", 0xC0, STB_WEAK_FUNC, 1),
                    ("_init_libc2", 0xE0, STB_GLOBAL_FUNC, 1),
                ),
            ),
            "subsdk0": make_nso(init_pc=subsdk0_init_pc, init_array_entries=(0x240,)),
            "main": make_nso(
                init_pc=main_init_pc,
                init_array_entries=(0x260, 0x280, 0x2A0),
                exports=(
                    ("nninitStartup", 0x100, STB_GLOBAL_FUNC, 1),
                    ("nnMain", 0x140, STB_GLOBAL_FUNC, 1),
                ),
            ),
        },
    )


class TestTitlePrepPorted(unittest.TestCase):
    def test_three_modules_patches_and_legacy_entry_order(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_title(
                Path(td),
                {"main": make_nso(init_pc=0x40), "sdk": make_nso(init_pc=0x20), "subsdk0": make_nso(init_pc=0x30)},
            )
            report = tp.prepare_title(root)
            self.assertTrue((root / report.relocations_path).read_bytes().startswith(b"RDPA"))
            # Init order sdk -> subsdk0 -> main, offsets relative to the main base.
            self.assertEqual(report.entry_offs, "0x100000020,0x200000030,0x40")
            self.assertEqual(report.init_arrays, [])
            self.assertEqual(
                [(e.kind, e.address) for e in report.launch.entries],
                [("call", 0x7200000020), ("call", 0x7300000030), ("call", 0x7100000040)],
            )
            self.assertEqual(report.launch.entry_sequence_string(), "va:0x7200000020,va:0x7300000030,va:0x7100000040")

    def test_startup_sequence_with_dt_init_everywhere(self):
        with tempfile.TemporaryDirectory() as td:
            root = _three_module_startup_title(Path(td), 0x20, 0x30, 0x50)
            report = tp.prepare_title(root)
            self.assertEqual(report.init_arrays, [])
            self.assertEqual(
                report.entry_sequence,
                [
                    "va:0x7200000040",  # _init_libc0
                    "va:0x7200000060",  # nnosInitialize
                    "va:0x7200000080",  # _init_libc1
                    "va:0x72000000A0",  # nninitInitializeSdkModule
                    "va:0x7100000100",  # nninitStartup (strong main definition beats weak sdk one)
                    "va:0x72000000E0",  # _init_libc2
                    "va:0x7200000020",  # sdk DT_INIT
                    "va:0x7300000030",  # subsdk0 DT_INIT
                    "va:0x7100000050",  # main DT_INIT
                    "va:0x7100000140",  # program entry
                ],
            )
            self.assertEqual(report.launch.entry_sequence_string(), report.entry_offs)

    def test_startup_sequence_collects_init_arrays_when_dt_init_missing(self):
        with tempfile.TemporaryDirectory() as td:
            root = _three_module_startup_title(Path(td), 0x20, 0, 0)
            report = tp.prepare_title(root)
            self.assertEqual(
                report.init_arrays,
                [tp.InitArray("subsdk0", 0x7300000C20, 1), tp.InitArray("main", 0x7100000C20, 3)],
            )
            self.assertEqual(
                report.entry_offs,
                ",".join(
                    [
                        "va:0x7200000040",
                        "va:0x7200000060",
                        "va:0x7200000080",
                        "va:0x72000000A0",
                        "va:0x7100000100",
                        "va:0x72000000E0",
                        "va:0x7200000020",
                        "init_arrays",
                        "va:0x7100000140",
                    ]
                ),
            )
            parsed = lf.read_launch_file(report.launch_path)
            self.assertEqual(
                [(a.address, a.count) for a in parsed.init_arrays], [(0x7300000C20, 1), (0x7100000C20, 3)]
            )
            self.assertEqual(parsed.entry_sequence_string(), report.entry_offs)

    def test_second_run_is_identical(self):
        with tempfile.TemporaryDirectory() as td:
            root = _three_module_startup_title(Path(td), 0x20, 0x30, 0)
            first = tp.prepare_title(root)
            launch1 = first.launch_path.read_bytes()
            patches1 = (root / first.relocations_path).read_bytes()
            second = tp.prepare_title(root)
            self.assertEqual(second.launch_path.read_bytes(), launch1)
            self.assertEqual((root / second.relocations_path).read_bytes(), patches1)
            self.assertEqual(second.init_arrays, first.init_arrays)
            self.assertEqual(second.to_dict(), first.to_dict())

    def test_extra_starts_include_dt_init_symbols_and_data_text_pointers(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_title(
                Path(td),
                {
                    "main": make_nso(
                        init_pc=0x20,
                        exports=(("helper_fn", 0x80, STB_GLOBAL_FUNC, 1),),
                        text_pointers=((0x40, 0x1C0),),
                    )
                },
            )
            report = tp.prepare_title(root)
            spec = report.build_specs[0]
            self.assertEqual(list(spec.extra_starts_extra), [0x7100000020, 0x7100000080, 0x71000001C0])


# ---------------------------------------------------------------------------
# Synthetic title with five loaded modules
# ---------------------------------------------------------------------------


class TestFiveModuleTitle(unittest.TestCase):
    MODULES = {
        "rtld": make_nso(init_pc=0x20, build_id=bid(0x01)),
        "main": make_nso(
            init_pc=0,
            init_array_entries=(0x300, 0x320),
            exports=(
                ("nninitStartup", 0x100, STB_GLOBAL_FUNC, 1),
                ("nnMain", 0x140, STB_GLOBAL_FUNC, 1),
            ),
            imports=(("shared_service_fn", 1), ("missing_fn", 1), ("optional_fn", 2)),
            relatives=((0x180, 0x200),),
            build_id=bid(0x11),
        ),
        "subsdk0": make_nso(init_pc=0x30, build_id=bid(0x22)),
        "subsdk1": make_nso(
            init_pc=0,
            init_array_entries=(0x200,),
            imports=(("shared_service_fn", 1),),
            build_id=bid(0x33),
        ),
        "subsdk3": make_nso(init_pc=0x24, build_id=bid(0x44)),
        "sdk": make_nso(
            init_pc=0x20,
            exports=(
                ("_init_libc0", 0x40, STB_GLOBAL_FUNC, 1),
                ("nnosInitialize", 0x60, STB_GLOBAL_FUNC, 1),
                ("shared_service_fn", 0x180, STB_GLOBAL_FUNC, 1),
            ),
            build_id=bid(0x55),
        ),
        "notes.txt": b"not a module",
    }

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        # The directory name looks like a title id on purpose: it must be ignored.
        self.root = make_title(Path(self._td.name) / "0100000000000999", self.MODULES)
        self.report = tp.prepare_title(self.root)

    def tearDown(self):
        self._td.cleanup()

    def test_discovery_order_bases_and_title_id(self):
        r = self.report
        self.assertEqual(r.title_id, "0123456789ABC000")
        self.assertEqual([m.name for m in r.modules], ["rtld", "main", "subsdk0", "subsdk1", "subsdk3", "sdk"])
        self.assertFalse(r.modules[0].loaded)
        self.assertEqual(
            [(m.name, m.base) for m in r.loaded_modules],
            [
                ("main", 0x7100000000),
                ("subsdk0", 0x7300000000),
                ("subsdk1", 0x7400000000),
                ("subsdk3", 0x7600000000),
                ("sdk", 0x7200000000),
            ],
        )
        main = r.loaded_modules[0]
        self.assertEqual(main.build_id, (bid(0x11) + bytes(12)).hex().upper())
        self.assertEqual(main.image_size, 0x1000)
        self.assertEqual(main.source, "exefs/main")
        self.assertIn("ignored unknown exefs entry 'notes.txt'", r.warnings)

    def test_segments_are_staged(self):
        r = self.report
        self.assertEqual(len(r.segments), 10)
        self.assertEqual(
            [(s.module, s.kind) for s in r.segments[:2]], [("main", "rodata"), ("main", "data")]
        )
        source = self.MODULES["subsdk1"]
        for seg in r.segments:
            path = self.root / seg.path
            self.assertTrue(path.is_file(), seg.path)
            self.assertEqual(path.stat().st_size, seg.size)
            self.assertFalse(Path(seg.path).is_absolute())
        sub1_data = next(s for s in r.segments if s.module == "subsdk1" and s.kind == "data")
        self.assertEqual(sub1_data.address, 0x7400000C00)
        self.assertEqual(sub1_data.perm, "rw")
        self.assertEqual((self.root / sub1_data.path).read_bytes(), source[0x100 + TEXT_SIZE + RO_SIZE :])

    def test_relocations_and_unresolved_strong_warnings(self):
        r = self.report
        self.assertEqual(r.unresolved_strong, [("main", "missing_fn")])
        self.assertIn("unresolved strong import 'missing_fn' in module main", r.warnings)
        counts = r.relocation_counts
        self.assertEqual(counts["unresolved_strong"], 1)
        self.assertEqual(counts["unresolved_weak"], 1)
        self.assertEqual(counts["resolved_imports"], 2)
        self.assertEqual(counts["total"], 5)
        self.assertEqual(r.launch.relocations_count, 5)

        blob = (self.root / r.relocations_path).read_bytes()
        self.assertEqual(blob[:4], b"RDPA")
        (count,) = struct.unpack_from("<I", blob, 4)
        records = {}
        for i in range(count):
            slot, value, mode = struct.unpack_from("<QQB", blob, 8 + i * 24)
            records[slot] = (value, mode)
        # Cross-module import from main and from subsdk1 both bind to the sdk export.
        self.assertEqual(records[0x7100000000 + DA_MEM + IMPORT_SLOT_OFF], (0x7200000180, 0))
        self.assertEqual(records[0x7400000000 + DA_MEM + IMPORT_SLOT_OFF], (0x7200000180, 0))
        # RELATIVE relocation in main: base + addend.
        self.assertEqual(records[0x7100000000 + DA_MEM + 0x180], (0x7100000200, 0))

        # Build inputs follow the load order.
        self.assertEqual(
            [s.text_base for s in r.build_specs],
            [0x7100000000, 0x7300000000, 0x7400000000, 0x7600000000, 0x7200000000],
        )

    def test_init_arrays_and_entry_sequence(self):
        r = self.report
        self.assertEqual(
            r.init_arrays,
            [tp.InitArray("subsdk1", 0x7400000C20, 1), tp.InitArray("main", 0x7100000C20, 2)],
        )
        self.assertEqual(
            r.entry_sequence,
            [
                "va:0x7200000040",  # _init_libc0 (sdk)
                "va:0x7200000060",  # nnosInitialize (sdk)
                "va:0x7100000100",  # nninitStartup (main)
                "va:0x7200000020",  # sdk DT_INIT
                "va:0x7600000024",  # subsdk3 DT_INIT
                "va:0x7300000030",  # subsdk0 DT_INIT
                "init_arrays",
                "va:0x7100000140",  # program entry
            ],
        )

    def test_build_specs_and_staging(self):
        r = self.report
        first = r.build_specs[0]
        self.assertEqual(first.pkg.title_id, "0123456789ABC000")
        self.assertEqual([s.pkg.title_id for s in r.build_specs[1:]], ["subsdk0", "subsdk1", "subsdk3", "sdk"])
        for spec, name in zip(r.build_specs, ["main", "subsdk0", "subsdk1", "subsdk3", "sdk"]):
            self.assertEqual((spec.pkg.base_path / "main").read_bytes(), self.MODULES[name])

    def test_launch_file_written_and_parsed(self):
        r = self.report
        self.assertEqual(r.launch_path, self.root / lf.LAUNCH_FILE_NAME)
        parsed = lf.read_launch_file(r.launch_path)
        self.assertEqual(parsed, r.launch)
        self.assertEqual(parsed.title_id, TITLE_ID)
        self.assertEqual(parsed.library, "prep/libgame_multi.so")
        self.assertEqual([m.name for m in parsed.modules], ["main", "subsdk0", "subsdk1", "subsdk3", "sdk"])
        self.assertEqual(parsed.romfs, "romfs")
        self.assertEqual(parsed.save_rule, "per-title")
        self.assertEqual(parsed.fixups, [])
        self.assertEqual(parsed.entry_sequence_string(), r.entry_offs)
        for seg in parsed.segments:
            self.assertEqual((self.root / seg.path).stat().st_size, seg.size)
        d = r.to_dict()
        self.assertEqual(d["unresolved_strong"], [{"module": "main", "symbol": "missing_fn"}])
        self.assertEqual(d["relocations"]["total"], 5)

    def test_fixups_keyed_by_build_id(self):
        sub1 = next(m for m in self.report.loaded_modules if m.name == "subsdk1")
        unrelated = "77" * 32
        report = tp.prepare_title(
            self.root,
            fixups={sub1.build_id: ((0x24, bytes.fromhex("1F2003D5")),), unrelated: ((0, b"\x00"),)},
        )
        parsed = lf.read_launch_file(report.launch_path)
        self.assertEqual(parsed.fixups, [lf.LaunchFixup(sub1.build_id, 0x24, bytes.fromhex("1F2003D5"))])

    def test_unresolved_count_matches_nso_rtld(self):
        from py_modules.nso_rtld import parse_mod0_elf_info

        infos = []
        for name in ("main", "subsdk0", "subsdk1", "subsdk3", "sdk"):
            blob = self.MODULES[name]
            text = blob[0x100 : 0x100 + TEXT_SIZE]
            ro = blob[0x100 + TEXT_SIZE : 0x100 + TEXT_SIZE + RO_SIZE]
            da = blob[0x100 + TEXT_SIZE + RO_SIZE :]
            infos.append(parse_mod0_elf_info(text, ro, da, RO_MEM, DA_MEM, base=tp.module_base(name)))
        blob, stats = build_exact_rdpa_patches(infos)
        self.assertEqual(stats, self.report.relocation_counts)
        self.assertEqual(blob, (self.root / self.report.relocations_path).read_bytes())


class TestTitlePrepErrors(unittest.TestCase):
    def test_missing_main_and_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "exefs").mkdir()
            (root / "exefs" / "sdk").write_bytes(make_nso())
            with self.assertRaises(tp.TitlePrepError):
                tp.prepare_title(root)
        with tempfile.TemporaryDirectory() as td:
            root = make_title(Path(td), {"main": make_nso()})
            (root / "exefs" / "main.npdm").unlink()
            with self.assertRaises(tp.TitlePrepError):
                tp.prepare_title(root)

    def test_truncated_or_foreign_module(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_title(Path(td), {"main": make_nso()[:0x300]})
            with self.assertRaises(tp.TitlePrepError):
                tp.prepare_title(root)
        with tempfile.TemporaryDirectory() as td:
            root = make_title(Path(td), {"main": make_nso(), "subsdk2": b"ELF?" + bytes(0x100)})
            with self.assertRaises(tp.TitlePrepError):
                tp.prepare_title(root)

    def test_without_romfs_and_without_launch_write(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_title(Path(td), {"main": make_nso()}, romfs=False)
            report = tp.prepare_title(root, write_launch=False)
            self.assertIsNone(report.launch_path)
            self.assertFalse((root / lf.LAUNCH_FILE_NAME).exists())
            self.assertIsNone(report.launch.romfs)
            self.assertNotIn("romfs", lf.format_launch_file(report.launch))

    def test_load_and_init_order_helpers(self):
        names = ["sdk", "subsdk2", "main", "subsdk0", "subsdk9"]
        self.assertEqual(tp.load_order(names), ["main", "subsdk0", "subsdk2", "subsdk9", "sdk"])
        self.assertEqual(tp.init_order(names), ["sdk", "subsdk9", "subsdk2", "subsdk0", "main"])
        self.assertEqual(tp.module_base("subsdk9"), 0x7C00000000)
        with self.assertRaises(tp.TitlePrepError):
            tp.module_base("rtld")


if __name__ == "__main__":
    unittest.main()
