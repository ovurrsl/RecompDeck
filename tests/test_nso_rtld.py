"""Tests for py_modules.nso_rtld (nnrtld MOD0/dynamic/dynsym parsing)."""
import os
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py_modules"))

from nso_rtld import (  # noqa: E402
    DT_INIT,
    DT_JMPREL,
    DT_NULL,
    DT_PLTRELSZ,
    DT_RELA,
    DT_RELASZ,
    DT_RELR,
    DT_RELRSZ,
    DT_STRSZ,
    DT_STRTAB,
    DT_SYMTAB,
    DYN_IMPORT_DATA,
    DYN_IMPORT_FUNC,
    DYN_RELATIVE,
    R_AARCH64_ABS64,
    R_AARCH64_GLOB_DAT,
    R_AARCH64_JUMP_SLOT,
    R_AARCH64_RELATIVE,
    build_exact_rdpa_patches,
    decode_elf_relr,
    discover_extra_starts,
    parse_dynamic_entries,
    parse_mod0_elf_info,
    parse_module_rtld,
)

TEXT_MEM_OFF = 0
RODATA_MEM_OFF = 0x4000
DATA_MEM_OFF = 0x8000
DATA_SIZE = 0x800
BSS_SIZE = 0x100
TEXT_SIZE = 0x4000
MOD0_OFF = 0x4100
DYNAMIC_OFF = MOD0_OFF + 0x34
PLT0_OFF = 0x3EF0
PLT_STUB_OFF = 0x3F00
GOT_FUNC_SLOT = 0x8100
GOT_DATA_SLOT = 0x8108
REL_SLOT = 0x8008


def _adrp_words(stub_off: int, got_va: int):
    """adrp x16 / ldr x17,[x16,#imm] / add x16,x16,#imm / br x17 for a GOT VA."""
    page_diff = got_va - ((stub_off) & ~0xFFF)
    imm21 = page_diff >> 12
    imm = got_va & 0xFFF
    w0 = 0x90000000 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7FFFF) << 5) | 16
    w1 = 0xF9400000 | ((imm >> 3) << 10) | (16 << 5) | 17
    w2 = 0x91000000 | (imm << 10) | (16 << 5) | 16
    return struct.pack("<4I", w0, w1, w2, 0xD61F0220)


def build_synthetic():
    text = bytearray(TEXT_SIZE)
    struct.pack_into("<3I", text, 0, 1, MOD0_OFF, DYNAMIC_OFF)
    text[PLT_STUB_OFF:PLT_STUB_OFF + 16] = _adrp_words(PLT_STUB_OFF, GOT_FUNC_SLOT)

    rodata = bytearray(0x2000)
    struct.pack_into("<I", rodata, MOD0_OFF - RODATA_MEM_OFF, 0x30444F4D)  # "MOD0"
    eoff = DYNAMIC_OFF + 4 - RODATA_MEM_OFF
    entries = [
        (0, 0, REL_SLOT, 0, DYN_RELATIVE, 0),
        (0, 0, GOT_FUNC_SLOT, 0, DYN_IMPORT_FUNC, 1),
        (0, 0, GOT_DATA_SLOT, 0, DYN_IMPORT_DATA, 2),
    ]
    for i, e in enumerate(entries):
        struct.pack_into("<6I", rodata, eoff + 24 * i, *e)

    # dynstr: null + 70 symbol-like names
    names = ["_init", "foo_func", "some_obj"] + [f"sym_{i}" for i in range(67)]
    dynstr_base = 0x200
    off = dynstr_base
    name_off = {}
    rodata[off] = 0
    off += 1
    for nm in names:
        name_off[nm] = off - dynstr_base
        b = nm.encode()
        rodata[off:off + len(b) + 1] = b + b"\x00"
        off += len(b) + 1

    # dynsym: null + imports foo_func(1), some_obj(2) + defined _init(3) + padding syms
    dynsym_base = 0x800
    struct.pack_into("<IBBHQQ", rodata, dynsym_base, 0, 0, 0, 0, 0, 0)
    struct.pack_into("<IBBHQQ", rodata, dynsym_base + 24, name_off["foo_func"], 0x12, 0, 0, 0, 0)
    struct.pack_into("<IBBHQQ", rodata, dynsym_base + 48, name_off["some_obj"], 0x11, 0, 0, 0, 0)
    struct.pack_into("<IBBHQQ", rodata, dynsym_base + 72, name_off["_init"], 0x12, 0, 2, 0x500, 0x40)
    for i in range(67):
        struct.pack_into(
            "<IBBHQQ", rodata, dynsym_base + 24 * (i + 4), name_off[f"sym_{i}"], 0x12, 0, 0, 0, 0
        )

    data = bytearray(DATA_SIZE)
    struct.pack_into("<Q", data, REL_SLOT - DATA_MEM_OFF, 0x300)  # text ptr
    struct.pack_into("<Q", data, GOT_FUNC_SLOT - DATA_MEM_OFF, PLT0_OFF)
    struct.pack_into("<Q", data, GOT_DATA_SLOT - DATA_MEM_OFF, PLT0_OFF)
    return bytes(text), bytes(rodata), bytes(data)


class TestNsoRtld(unittest.TestCase):
    def test_parse_dynamic_entries(self):
        text, rodata, _data = build_synthetic()
        entries = parse_dynamic_entries(text, rodata, RODATA_MEM_OFF, DATA_MEM_OFF, DATA_SIZE, BSS_SIZE)
        self.assertEqual(len(entries), 3)
        self.assertEqual((entries[0].slot, entries[0].type), (REL_SLOT, DYN_RELATIVE))
        self.assertEqual((entries[1].slot, entries[1].type, entries[1].aux), (GOT_FUNC_SLOT, DYN_IMPORT_FUNC, 1))
        self.assertEqual((entries[2].slot, entries[2].type, entries[2].aux), (GOT_DATA_SLOT, DYN_IMPORT_DATA, 2))

    def test_parse_dynsym_and_imports(self):
        text, rodata, _data = build_synthetic()
        info = parse_module_rtld(text, rodata, RODATA_MEM_OFF, DATA_MEM_OFF, DATA_SIZE, BSS_SIZE)
        self.assertEqual(len(info.syms), 71)
        self.assertEqual(info.syms[1].name, "foo_func")
        self.assertTrue(info.syms[1].is_import)
        defined = info.defined_symbols()
        self.assertEqual(defined["_init"].value, 0x500)
        self.assertTrue(defined["_init"].is_defined)
        imp = info.import_for_slot(info.entries[1])
        self.assertIsNotNone(imp)
        self.assertEqual(imp.name, "foo_func")

    def test_discover_extra_starts(self):
        text, rodata, data = build_synthetic()
        info = parse_module_rtld(text, rodata, RODATA_MEM_OFF, DATA_MEM_OFF, DATA_SIZE, BSS_SIZE)
        base = 0x7100000000
        starts = discover_extra_starts(info, text, data, DATA_MEM_OFF, TEXT_MEM_OFF, TEXT_SIZE, base)
        self.assertIn(base + PLT0_OFF, starts)  # from GOT slot initial values
        self.assertIn(base + PLT_STUB_OFF, starts)  # from PLT pattern scan
        self.assertIn(base + 0x300, starts)  # RELATIVE slot holding a text pointer

    def test_garbage_text_yields_nothing(self):
        entries = parse_dynamic_entries(b"\x00" * 64, b"\x00" * 64, 0x4000, 0x8000, 0x800, 0)
        self.assertEqual(entries, [])


class TestMergeLifted(unittest.TestCase):
    def test_merge_two_modules_single_dispatcher(self):
        from a64_lifter import lift_arm64_text_to_c
        from compiler_pipeline import _merge_lifted_programs

        words = [0x52800020, 0xD65F03C0, 0x52800040, 0xD65F03C0]
        a = lift_arm64_text_to_c(struct.pack("<4I", *words), 0x7100000000)
        b = lift_arm64_text_to_c(struct.pack("<4I", *words), 0x7200000000)
        funcs, pcmap = _merge_lifted_programs([a, b])
        joined = "\n".join(funcs)
        self.assertEqual(joined.count("recomp_dispatch_table[] = {"), 1)
        self.assertEqual(joined.count("int recomp_module_entry(const RecompHostAPI_v1 *api) {"), 1)
        self.assertIn("{0x7200000000ULL, recomp_fn_7200000000}", joined)
        self.assertIn("{0x7100000008ULL, recomp_fn_7100000008}", joined)
        hosts = [h for h, _ in pcmap]
        self.assertEqual(hosts, sorted(hosts))
        self.assertEqual(len(set(hosts)), len(hosts))


class Mod0ExactElfRelocTests(unittest.TestCase):
    def test_decode_elf_relr_base_and_bitmap(self):
        # Base 0x8000, then odd bitmap (bit0=1, bit2=1 => +0x00 and +0x10 from 0x8008)
        bitmap = 1 | (1 << 1) | (1 << 3)  # bit 0 of relocations -> 0x8008, bit 2 -> 0x8018
        blob = struct.pack("<2Q", 0x8000, bitmap)
        self.assertEqual(decode_elf_relr(blob, 0, len(blob)), [0x8000, 0x8008, 0x8018])

    def _build_mod0_image(self, base: int, sym_specs, relr_words, rela_specs, jmprel_specs):
        text = bytearray(0x4000)
        ro = bytearray(0x4000)
        data = bytearray(0x1000)
        struct.pack_into("<II", text, 0, 0, 0x4100)
        ro[0x100:0x104] = b"MOD0"
        struct.pack_into("<i", ro, 0x104, 0x100)  # dynamic at 0x4200

        dynstr = bytearray(b"\x00")
        name_offs = []
        for nm, _, _, _ in sym_specs:
            name_offs.append(len(dynstr))
            dynstr.extend(nm.encode("ascii") + b"\x00")

        sym_off = 0x4400
        for idx, (_nm, info, shndx, val) in enumerate(sym_specs):
            struct.pack_into("<IBBHQQ", ro, (sym_off - 0x4000) + idx * 24, name_offs[idx], info, 0, shndx, val, 0)
        str_off = sym_off + len(sym_specs) * 24
        ro[str_off - 0x4000 : str_off - 0x4000 + len(dynstr)] = dynstr

        relr_off = 0x4800
        for i, w in enumerate(relr_words):
            struct.pack_into("<Q", ro, (relr_off - 0x4000) + i * 8, w)
        rela_off = 0x4900
        for i, (r_off, r_type, sidx, addend) in enumerate(rela_specs):
            struct.pack_into("<QQq", ro, (rela_off - 0x4000) + i * 24, r_off, (sidx << 32) | r_type, addend)
        jmp_off = 0x4A00
        for i, (r_off, r_type, sidx, addend) in enumerate(jmprel_specs):
            struct.pack_into("<QQq", ro, (jmp_off - 0x4000) + i * 24, r_off, (sidx << 32) | r_type, addend)

        tags = [
            (DT_SYMTAB, sym_off),
            (DT_STRTAB, str_off),
            (DT_STRSZ, len(dynstr)),
            (DT_RELR, relr_off),
            (DT_RELRSZ, len(relr_words) * 8),
            (DT_RELA, rela_off),
            (DT_RELASZ, len(rela_specs) * 24),
            (DT_JMPREL, jmp_off),
            (DT_PLTRELSZ, len(jmprel_specs) * 24),
            (DT_INIT, 0x20),
            (DT_NULL, 0),
        ]
        for i, (t, v) in enumerate(tags):
            struct.pack_into("<qQ", ro, 0x200 + i * 16, t, v)

        return parse_mod0_elf_info(bytes(text), bytes(ro), bytes(data), 0x4000, 0x8000, base=base)

    def test_cross_module_exact_rdpa_strong_over_weak_and_mutex_clean(self):
        # Module 0 (main @ 0x7100000000): weak export foo@0x1100, imports strong_bar & missing_weak
        m0 = self._build_mod0_image(
            base=0x7100000000,
            sym_specs=[
                ("", 0, 0, 0),
                ("foo", (2 << 4) | 2, 1, 0x1100),       # STB_WEAK defined
                ("strong_bar", (1 << 4) | 1, 0, 0),    # STB_GLOBAL undef import
                ("missing_weak", (2 << 4) | 2, 0, 0),  # STB_WEAK undef
            ],
            relr_words=[0x8010],
            rela_specs=[
                (0x8020, R_AARCH64_GLOB_DAT, 2, 8),
                (0x8028, R_AARCH64_RELATIVE, 0, 0x1234),
            ],
            jmprel_specs=[
                (0x8030, R_AARCH64_JUMP_SLOT, 3, 0),
                (0x8038, R_AARCH64_ABS64, 1, 0),
            ],
        )
        # Module 1 (sdk @ 0x7200000000): strong export foo@0x2200 and strong_bar@0x8400
        m1 = self._build_mod0_image(
            base=0x7200000000,
            sym_specs=[
                ("", 0, 0, 0),
                ("foo", (1 << 4) | 2, 1, 0x2200),
                ("strong_bar", (1 << 4) | 1, 2, 0x8400),
            ],
            relr_words=[0x8040],
            rela_specs=[],
            jmprel_specs=[],
        )
        blob, stats = build_exact_rdpa_patches([m0, m1])
        self.assertEqual(blob[:4], b"RDPA")
        cnt, = struct.unpack_from("<I", blob, 4)
        self.assertEqual(cnt, 6)
        self.assertEqual(stats["unresolved_strong"], 0)
        self.assertEqual(stats["unresolved_weak"], 1)
        self.assertEqual(stats["resolved_imports"], 1)

        recs = {
            va: (val, mode)
            for va, val, mode in (
                struct.unpack_from("<QQB", blob, 8 + i * 24) for i in range(cnt)
            )
        }
        self.assertEqual(recs[0x7100008010], (0x7100000000, 1))
        self.assertEqual(recs[0x7200008040], (0x7200000000, 1))
        self.assertEqual(recs[0x7100008020], (0x7200008408, 0))  # strong_bar + addend 8
        self.assertEqual(recs[0x7100008028], (0x7100001234, 0))  # R_AARCH64_RELATIVE
        self.assertEqual(recs[0x7100008030], (0, 0))             # missing weak -> 0
        self.assertEqual(recs[0x7100008038], (0x7200002200, 0))  # strong foo overrides weak foo
        # Unrelated memory/mutex slot not in ELF tables must never be touched
        self.assertNotIn(0x7200B85028, recs)


if __name__ == "__main__":
    unittest.main()
