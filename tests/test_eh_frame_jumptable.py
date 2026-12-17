# SPDX-License-Identifier: MIT
import struct
import tempfile
import unittest
from pathlib import Path

from py_modules.a64_lifter import (
    GUEST_TEXT_BASE,
    decode_a64_instruction,
    find_eh_frame_functions,
    find_jumptable_targets,
    lift_arm64_text_to_c,
    parse_eh_frame_functions,
)


def _adrp(rd, pc, page):
    imm = (page - (pc & ~0xFFF)) >> 12
    immlo, immhi = imm & 3, (imm >> 2) & 0x7FFFF
    return 0x90000000 | (immlo << 29) | (immhi << 5) | rd


def _adr(rd, pc, target):
    imm = target - pc
    immlo, immhi = imm & 3, (imm >> 2) & 0x7FFFF
    return 0x10000000 | (immlo << 29) | (immhi << 5) | rd


def _bcond(pc, target, cond):
    off = (target - pc) >> 2
    return 0x54000000 | ((off & 0x7FFFF) << 5) | cond
from py_modules.nsp_vfs import VfsFileSlice, extract_nso_rodata


def _build_eh_frame(eh_vaddr: int, pc_begin: int = 0x7100000080, pc_range: int = 0x40) -> bytes:
    """Minimal CIE ("zR", pcrel|sdata4) + one FDE, as in test_parse_eh_frame_*."""
    cie_body = bytearray()
    cie_body += struct.pack("<I", 0)
    cie_body += bytes([1])
    cie_body += b"zR\x00"
    cie_body += bytes([4, 0x78, 30])
    cie_body += bytes([1, 0x1B])
    cie_rec = struct.pack("<I", len(cie_body)) + cie_body

    fde1_off = len(cie_rec)
    pc_begin_field_vaddr = eh_vaddr + fde1_off + 8
    rel = pc_begin - pc_begin_field_vaddr
    fde1_body = struct.pack("<Iii", fde1_off + 4, rel, pc_range)
    fde1_rec = struct.pack("<I", len(fde1_body)) + fde1_body
    return cie_rec + fde1_rec + struct.pack("<I", 0)


class TestEhFrameAndJumpTable(unittest.TestCase):
    def test_parse_eh_frame_cie_and_fde_pcrel_sdata4(self):
        # Build minimal CIE (version=1, aug="zR", code_align=4, data_align=-8, ra=30, R=0x1B pcrel|sdata4)
        cie_body = bytearray()
        cie_body += struct.pack("<I", 0)        # CIE_id = 0
        cie_body += bytes([1])                  # version = 1
        cie_body += b"zR\x00"                   # augmentation
        cie_body += bytes([4, 0x78, 30])        # uleb(4), sleb(-8), ra=30
        cie_body += bytes([1, 0x1B])            # aug_len=1, FDE enc = pcrel|sdata4 (0x1B)
        cie_rec = struct.pack("<I", len(cie_body)) + cie_body

        eh_vaddr = 0x7100010000
        # FDE1: PC_begin = 0x7100000080, range = 0x40
        fde1_off = len(cie_rec)
        # Inside FDE1: length(4) + cie_ptr(4) + pc_begin(4) + pc_range(4)
        pc_begin_field_vaddr = eh_vaddr + fde1_off + 8
        rel1 = 0x7100000080 - pc_begin_field_vaddr
        fde1_body = struct.pack("<Iii", fde1_off + 4, rel1, 0x40)
        fde1_rec = struct.pack("<I", len(fde1_body)) + fde1_body

        eh_bytes = cie_rec + fde1_rec + struct.pack("<I", 0)
        ranges = parse_eh_frame_functions(eh_bytes, eh_vaddr)
        self.assertEqual(ranges, [(0x7100000080, 0x71000000C0)])

    def test_br_jump_table_emits_intra_function_switch(self):
        # BR X16 with valid_labels -> switch (x[16]) { case ...: goto L_...; default: return recomp_call_pc(...); }
        stmt = decode_a64_instruction(
            0xD61F0200,
            GUEST_TEXT_BASE,
            [GUEST_TEXT_BASE],
            valid_labels=[GUEST_TEXT_BASE + 0x10, GUEST_TEXT_BASE + 0x20],
        )
        self.assertIn("switch (x[16])", stmt)
        self.assertIn(f"case 0x{GUEST_TEXT_BASE + 0x10:X}ULL: goto L_{GUEST_TEXT_BASE + 0x10:010X};", stmt)
        self.assertIn("default: return recomp_call_pc(api, x[16], x, sp);", stmt)

    def test_lift_with_extra_labels_emits_jump_target_labels(self):
        # movz x0, #1; br x16; movz x0, #42; ret
        words = [0xD2800020, 0xD61F0200, 0xD2800540, 0xD65F03C0]
        text = b"".join(struct.pack("<I", w) for w in words)
        prog = lift_arm64_text_to_c(
            text,
            base_pc=GUEST_TEXT_BASE,
            extra_labels=[GUEST_TEXT_BASE + 8],
        )
        joined = "\n".join(prog.c_functions)
        self.assertIn(f"L_{GUEST_TEXT_BASE + 8:010X}: ;", joined)
        self.assertIn("switch (x[16])", joined)

    def test_byte_jump_table_arms_become_switch_cases(self):
        # cmp w8, #2; b.hi end; adrp/add/adr/ldrb/add/br; three arms; ret
        base = GUEST_TEXT_BASE
        ro_base = base + 0x10000
        arm0 = base + 8 * 4
        end = base + 14 * 4
        words = [0] * 15
        words[0] = 0x7100001F | (2 << 10) | (8 << 5)          # cmp w8, #2
        words[1] = _bcond(base + 4, end, 8)                   # b.hi
        words[2] = _adrp(9, base + 8, ro_base)
        words[3] = 0x91000000 | (9 << 5) | 9                  # add x9, x9, #0
        words[4] = _adr(10, base + 16, arm0)
        words[5] = 0x38686800 | (8 << 16) | (9 << 5) | 11     # ldrb w11, [x9, x8]
        words[6] = 0x8B000000 | (11 << 16) | (2 << 10) | (10 << 5) | 10
        words[7] = 0xD61F0000 | (10 << 5)                     # br x10
        words[8] = 0xD2800020                                 # movz x0, #1
        words[9] = 0x14000000 | (((end - (base + 9 * 4)) >> 2) & 0x3FFFFFF)
        words[10] = 0xD2800040                                # movz x0, #2
        words[11] = 0x14000000 | (((end - (base + 11 * 4)) >> 2) & 0x3FFFFFF)
        words[12] = 0xD2800060                                # movz x0, #3
        words[13] = 0x14000000 | (((end - (base + 13 * 4)) >> 2) & 0x3FFFFFF)
        words[14] = 0xD65F03C0                                # ret
        text = b"".join(struct.pack("<I", w) for w in words)
        rodata = bytes((0, 2, 4))
        tables = find_jumptable_targets(text, base, rodata, ro_base)
        self.assertEqual(tables[base + 7 * 4], [arm0, arm0 + 8, arm0 + 16])
        prog = lift_arm64_text_to_c(text, base_pc=base, jump_tables=tables)
        joined = "\n".join(prog.c_functions)
        for arm in (arm0, arm0 + 8, arm0 + 16):
            self.assertIn(f"case 0x{arm:X}ULL: goto L_{arm:010X};", joined)
        # The arms stay in the same function as the BR, so the dispatch
        # table has a single guest entry (plus the call_pc/entry wrappers).
        self.assertEqual(prog.pc_map_entries[0][1], base)

    def test_find_eh_frame_inside_rodata_with_padding(self):
        # NSO0 has no section table: pipeline must scan .rodata for .eh_frame.
        eh_vaddr = 0x7100010040
        eh_bytes = _build_eh_frame(eh_vaddr)
        rodata_vaddr = 0x7100010000
        rodata = b"\xAA" * 0x40 + eh_bytes + b"\xBB" * 0x40
        ranges = find_eh_frame_functions(
            rodata, rodata_vaddr, text_base=GUEST_TEXT_BASE, text_size=0x10000
        )
        self.assertEqual(ranges, [(0x7100000080, 0x71000000C0)])

    def test_find_eh_frame_garbage_only_returns_empty(self):
        ranges = find_eh_frame_functions(
            b"\xAA" * 4096, 0x7100010000, text_base=GUEST_TEXT_BASE, text_size=0x10000
        )
        self.assertEqual(ranges, [])

    def test_find_eh_frame_rejects_ranges_outside_text(self):
        # FDE claims a function outside [.text): must not be trusted.
        eh_vaddr = 0x7100010000
        eh_bytes = _build_eh_frame(eh_vaddr, pc_begin=0x7100020000)
        ranges = find_eh_frame_functions(
            eh_bytes, eh_vaddr, text_base=GUEST_TEXT_BASE, text_size=0x1000
        )
        self.assertEqual(ranges, [])

    def test_extract_nso_rodata_uncompressed(self):
        text_bytes = b"\x1F\x20\x03\xD5" * 4  # 4x ARM64 NOP
        rodata_bytes = bytes(range(256)) * 2
        hdr = bytearray(0x100)
        hdr[0:4] = b"NSO0"
        struct.pack_into("<I", hdr, 0x0C, 0)  # flags: nothing compressed
        struct.pack_into("<III", hdr, 0x10, 0x100, 0, len(text_bytes))
        struct.pack_into("<III", hdr, 0x20, 0x100 + len(text_bytes), len(text_bytes), len(rodata_bytes))
        struct.pack_into("<III", hdr, 0x30, 0x100 + len(text_bytes) + len(rodata_bytes), 0, 0)
        struct.pack_into("<III", hdr, 0x60, len(text_bytes), len(rodata_bytes), 0)

        with tempfile.TemporaryDirectory() as td:
            nso_path = Path(td) / "main"
            nso_path.write_bytes(bytes(hdr) + text_bytes + rodata_bytes)
            info, extracted = extract_nso_rodata(VfsFileSlice(nso_path, "main", 0, nso_path.stat().st_size))
        self.assertEqual(extracted, rodata_bytes)
        self.assertEqual(info.rodata_file_offset, 0x100 + len(text_bytes))
        self.assertEqual(info.rodata_mem_offset, len(text_bytes))


if __name__ == "__main__":
    unittest.main()
