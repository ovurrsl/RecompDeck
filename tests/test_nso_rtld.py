"""Tests for py_modules.nso_rtld (nnrtld MOD0/dynamic/dynsym parsing)."""
import os
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py_modules"))

from nso_rtld import (  # noqa: E402
    DYN_IMPORT_DATA,
    DYN_IMPORT_FUNC,
    DYN_RELATIVE,
    discover_extra_starts,
    parse_dynamic_entries,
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


if __name__ == "__main__":
    unittest.main()
