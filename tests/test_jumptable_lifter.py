# SPDX-License-Identifier: MIT
"""Unit tests for jump-table recovery in py_modules.a64_lifter."""
from __future__ import annotations

import base64
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from py_modules.a64_lifter import (  # noqa: E402
    GUEST_TEXT_BASE,
    _clobbers,
    _ldrsw_reg,
    _sets_flags_or_branch,
    find_jumptable_targets,
    lift_arm64_text_to_c,
)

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
_FORBIDDEN_TERMS = tuple(base64.b64decode(item).decode("ascii") for item in _FORBIDDEN_B64)


def _adrp(rd: int, pc: int, page: int) -> int:
    imm = (page - (pc & ~0xFFF)) >> 12
    immlo, immhi = imm & 3, (imm >> 2) & 0x7FFFF
    return 0x90000000 | (immlo << 29) | (immhi << 5) | rd


def _adr(rd: int, pc: int, target: int) -> int:
    imm = target - pc
    immlo, immhi = imm & 3, (imm >> 2) & 0x7FFFF
    return 0x10000000 | (immlo << 29) | (immhi << 5) | rd


def _add_imm64(rd: int, rn: int, imm12: int) -> int:
    return 0x91000000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd


def _add_lsl(rd: int, rn: int, rm: int, shift: int = 0) -> int:
    return 0x8B000000 | (rm << 16) | ((shift & 0x3F) << 10) | (rn << 5) | rd


def _mov_reg64(rd: int, rm: int) -> int:
    return 0xAA0003E0 | (rm << 16) | rd


def _mov_reg32(rd: int, rm: int) -> int:
    return 0x2A0003E0 | (rm << 16) | rd


def _ldrsw_insn(rt: int, rn: int, rm: int, option: int = 3, scale: int = 1) -> int:
    return 0xB8A00800 | (rm << 16) | ((option & 7) << 13) | ((scale & 1) << 12) | (rn << 5) | rt


def _cmp_imm32(rn: int, imm12: int) -> int:
    return 0x7100001F | ((imm12 & 0xFFF) << 10) | (rn << 5)


def _ccmp_imm32(rn: int, imm5: int, nzcv: int, cond: int) -> int:
    return 0x7A400800 | ((imm5 & 0x1F) << 16) | ((cond & 0xF) << 12) | ((rn & 0x1F) << 5) | (nzcv & 0xF)


def _ldrb_reg(rt: int, rn: int, rm: int) -> int:
    return 0x38606800 | ((rm & 0x1F) << 16) | ((rn & 0x1F) << 5) | (rt & 0x1F)


def _b_uncond(pc: int, target: int) -> int:
    return 0x14000000 | (((target - pc) >> 2) & 0x03FFFFFF)


def _bcond(pc: int, target: int, cond: int) -> int:
    imm19 = ((target - pc) >> 2) & 0x7FFFF
    return 0x54000000 | (imm19 << 5) | (cond & 0xF)


def _ubfm32(rd: int, rn: int, immr: int, imms: int) -> int:
    return 0x53000000 | ((immr & 0x3F) << 16) | ((imms & 0x3F) << 10) | (rn << 5) | rd


def _br(rn: int) -> int:
    return 0xD61F0000 | (rn << 5)


def _movz64(rd: int, imm16: int) -> int:
    return 0xD2800000 | ((imm16 & 0xFFFF) << 5) | rd


_RET = 0xD65F03C0
_NOP = 0xD503201F
_ret = _RET
_nop = _NOP


class JumpTableLifterTests(unittest.TestCase):
    def test_file_contains_no_forbidden_terms(self):
        text = Path(__file__).read_text(encoding="utf-8").lower()
        for term in _FORBIDDEN_TERMS:
            self.assertNotIn(term, text)

    def test_ldrsw_reg_decoder_variants(self):
        for option in (2, 3, 6):
            w = _ldrsw_insn(8, 9, 10, option=option, scale=1)
            self.assertEqual(_ldrsw_reg(w), (4, 10, 9, 8))
        # Unscaled (S=0) or SXTX (option=7) must be rejected.
        self.assertIsNone(_ldrsw_reg(_ldrsw_insn(8, 9, 10, option=3, scale=0)))
        self.assertIsNone(_ldrsw_reg(_ldrsw_insn(8, 9, 10, option=7, scale=1)))

    def test_ldrsw_table_relative_and_lifting(self):
        base = GUEST_TEXT_BASE
        ro_base = base + 0x10000
        tbl_off = 0x40
        table_va = ro_base + tbl_off

        # 6 dispatch insns + BR (idx 6), followed by 4 arms (idx 7..10) + default ret (idx 11).
        arms = [base + 7 * 4, base + 8 * 4, base + 9 * 4, base + 10 * 4]
        default_pc = base + 11 * 4
        words = [
            _cmp_imm32(8, 3),
            _bcond(base + 4, default_pc, 8),
            _adrp(9, base + 8, ro_base),
            _add_imm64(9, 9, tbl_off),
            _ldrsw_insn(8, 9, 8, option=3),
            _add_lsl(8, 8, 9, 0),
            _br(8),
            _movz64(0, 10),
            _movz64(0, 20),
            _movz64(0, 30),
            _movz64(0, 40),
            _ret,
        ]
        text = struct.pack(f"<{len(words)}I", *words)
        rodata = bytearray(0x100)
        offs = [arm - table_va for arm in arms]
        struct.pack_into("<4i", rodata, tbl_off, *offs)

        jt = find_jumptable_targets(text, base, bytes(rodata), ro_base)
        br_pc = base + 6 * 4
        self.assertEqual(jt.get(br_pc), arms)

        prog = lift_arm64_text_to_c(text, base_pc=base, jump_tables=jt)
        joined = "\n".join(prog.c_functions)
        for arm in arms:
            self.assertIn(f"L_{arm:010X}: ;", joined)
            self.assertIn(f"case 0x{arm:X}ULL: goto L_{arm:010X};", joined)

    def test_ldrsw_adr_relative_negative_and_positive_offsets(self):
        base = GUEST_TEXT_BASE
        ro_base = base + 0x10000
        tbl_off = 0x80

        # Place arm0 BEFORE the ADR anchor so signed32 tests both negative and positive offsets.
        arm_before = base + 0 * 4
        adr_anchor = base + 6 * 4
        arm_after1 = base + 10 * 4
        arm_after2 = base + 11 * 4
        arms = [arm_before, arm_after1, arm_after2]
        default_pc = base + 12 * 4

        words = [
            _movz64(0, 1),                      # 0: arm_before
            _ret,                               # 1
            _cmp_imm32(8, 2),                   # 2: cmp w8, #2
            _bcond(base + 8, default_pc, 8),    # 3: b.hi default
            _adrp(11, base + 16, ro_base),      # 4: adrp x11, ro_base
            _add_imm64(12, 11, tbl_off),        # 5: add x12, x11, #tbl_off (rd != rn!)
            _adr(10, adr_anchor, adr_anchor),   # 6: adr x10, .
            _ldrsw_insn(8, 12, 8, option=2),    # 7: ldrsw x8, [x12, w8, uxtw #2]
            _add_lsl(8, 8, 10, 0),              # 8: add x8, x8, x10
            _br(8),                             # 9
            _movz64(0, 2),                      # 10: arm_after1
            _movz64(0, 3),                      # 11: arm_after2
            _ret,                               # 12: default
        ]
        text = struct.pack(f"<{len(words)}I", *words)
        rodata = bytearray(0x100)
        offs = [arm - adr_anchor for arm in arms]
        self.assertLess(offs[0], 0)
        struct.pack_into("<3i", rodata, tbl_off, *offs)

        jt = find_jumptable_targets(text, base, bytes(rodata), ro_base)
        self.assertEqual(jt.get(base + 9 * 4), arms)

        # Out-of-bounds signed32 arm must reject the entire table.
        bad_ro = bytearray(rodata)
        struct.pack_into("<i", bad_ro, tbl_off + 4, 0x80000)
        self.assertNotIn(base + 9 * 4, find_jumptable_targets(text, base, bytes(bad_ro), ro_base))

    def test_hoisted_mov_table_base_across_prolog_and_early_ret(self):
        base = GUEST_TEXT_BASE
        ro_base = base + 0x10000
        tbl_off = 0x20
        table_va = ro_base + tbl_off

        # Hoist ADRP+ADD into x9, copy to x10, place 18 instructions + early RET before LDRSW.
        words = [
            _adrp(9, base, ro_base),            # 0: adrp x9, ro_base
            _add_imm64(9, 9, tbl_off),          # 1: add x9, x9, #tbl_off
            _mov_reg64(10, 9),                  # 2: mov x10, x9
        ] + [_nop] * 17 + [
            _ret,                               # 20: early ret
        ]
        dispatch_idx = len(words)               # 21
        arms = [base + (dispatch_idx + k) * 4 for k in range(6, 9)]
        default_pc = base + (dispatch_idx + 9) * 4
        words += [
            _mov_reg32(8, 0),                   # 21: mov w8, w0 (scheduled before cmp!)
            _cmp_imm32(0, 2),                   # 22: cmp w0, #2
            _bcond(base + (dispatch_idx + 2) * 4, default_pc, 8),  # 23: b.hi
            _ldrsw_insn(9, 10, 8, option=6),    # 24: ldrsw x9, [x10, w8, sxtw #2]
            _add_lsl(9, 9, 10, 0),              # 25: add x9, x9, x10
            _br(9),                             # 26: br x9
            _movz64(0, 1),                      # 27: arm0
            _movz64(0, 2),                      # 28: arm1
            _movz64(0, 3),                      # 29: arm2
            _ret,                               # 30: default
        ]
        text = struct.pack(f"<{len(words)}I", *words)
        rodata = bytearray(0x100)
        struct.pack_into("<3i", rodata, tbl_off, *[a - table_va for a in arms])

        jt = find_jumptable_targets(text, base, bytes(rodata), ro_base)
        self.assertEqual(jt.get(base + (dispatch_idx + 5) * 4), arms)

    def test_ubfx_bitfield_bounded_without_cmp(self):
        base = GUEST_TEXT_BASE
        ro_base = base + 0x10000
        tbl_off = 0x10
        table_va = ro_base + tbl_off

        # Include an unrelated earlier CMP on w0 with a larger bound to verify UBFX bound wins.
        words = [
            _cmp_imm32(0, 20),                  # 0: unrelated cmp w0, #20
            _bcond(base + 4, base + 12 * 4, 8), # 1: b.hi
            _ubfm32(8, 0, 3, 4),                # 2: ubfx w8, w0, #3, #2 (4 entries)
            _adrp(9, base + 12, ro_base),       # 3
            _add_imm64(9, 9, tbl_off),          # 4
            _ldrsw_insn(8, 9, 8, option=3),     # 5
            _add_lsl(8, 8, 9, 0),               # 6
            _br(8),                             # 7
        ]
        arms = [base + (8 + k) * 4 for k in range(4)]
        words += [_movz64(0, k + 1) for k in range(4)] + [_ret]
        text = struct.pack(f"<{len(words)}I", *words)
        rodata = bytearray(0x100)
        struct.pack_into("<4i", rodata, tbl_off, *[a - table_va for a in arms])

        jt = find_jumptable_targets(text, base, bytes(rodata), ro_base)
        self.assertEqual(jt.get(base + 7 * 4), arms)

    def test_outlined_cmp_bls_and_blo_into_dispatch_block(self):
        base = GUEST_TEXT_BASE
        ro_base = base + 0x10000

        # Case A: B.LS (cond=9 -> imm + 1 = 4 arms) jumping over > 96 insns + early RET into dispatch.
        tbl_off_a = 0x20
        table_va_a = ro_base + tbl_off_a
        dispatch_idx_a = 110
        dispatch_pc_a = base + dispatch_idx_a * 4
        words = [
            _cmp_imm32(8, 3),                   # 0: cmp w8, #3
            _bcond(base + 4, dispatch_pc_a, 9), # 1: b.ls dispatch_pc_a
            _movz64(0, 99),                     # 2: default path
            _ret,                               # 3: early ret
        ] + [_nop] * (dispatch_idx_a - 4)
        arms_a = [base + (dispatch_idx_a + 5 + k) * 4 for k in range(4)]
        words += [
            _adrp(9, dispatch_pc_a, ro_base),   # +0
            _add_imm64(9, 9, tbl_off_a),        # +1
            _ldrsw_insn(8, 9, 8, option=3),     # +2 (load_at)
            _add_lsl(8, 8, 9, 0),               # +3
            _br(8),                             # +4
        ] + [_movz64(0, k + 1) for k in range(4)] + [_ret]

        # Case B: B.LO (cond=3 -> imm = 3 arms) jumping into dispatch.
        tbl_off_b = 0x60
        table_va_b = ro_base + tbl_off_b
        cmp_idx_b = len(words)
        dispatch_idx_b = cmp_idx_b + 8
        dispatch_pc_b = base + dispatch_idx_b * 4
        arms_b = [base + (dispatch_idx_b + 5 + k) * 4 for k in range(3)]
        words += [
            _cmp_imm32(8, 3),                                   # cmp w8, #3
            _bcond(base + (cmp_idx_b + 1) * 4, dispatch_pc_b, 3),  # b.lo dispatch_pc_b
            _movz64(0, 88),
            _ret,
        ] + [_nop] * 4 + [
            _adrp(9, dispatch_pc_b, ro_base),
            _add_imm64(9, 9, tbl_off_b),
            _ldrsw_insn(8, 9, 8, option=3),
            _add_lsl(8, 8, 9, 0),
            _br(8),
        ] + [_movz64(0, k + 10) for k in range(3)] + [_ret]

        text = struct.pack(f"<{len(words)}I", *words)
        rodata = bytearray(0x100)
        struct.pack_into("<4i", rodata, tbl_off_a, *[a - table_va_a for a in arms_a])
        struct.pack_into("<3i", rodata, tbl_off_b, *[a - table_va_b for a in arms_b])

        jt = find_jumptable_targets(text, base, bytes(rodata), ro_base)
        self.assertEqual(jt.get(base + (dispatch_idx_a + 4) * 4), arms_a)
        self.assertEqual(jt.get(base + (dispatch_idx_b + 4) * 4), arms_b)

    def test_scheduling_gap_12_between_add_and_br(self):
        base = GUEST_TEXT_BASE
        ro_base = base + 0x10000
        tbl_off = 0x40
        table_va = ro_base + tbl_off

        gap = 12
        br_idx = 6 + gap
        arms = [base + (br_idx + 1 + k) * 4 for k in range(3)]
        default_pc = base + (br_idx + 4) * 4
        words = [
            _cmp_imm32(8, 2),
            _bcond(base + 4, default_pc, 8),
            _adrp(9, base + 8, ro_base),
            _add_imm64(9, 9, tbl_off),
            _ldrsw_insn(8, 9, 8, option=3),
            _add_lsl(8, 8, 9, 0),
        ] + [_mov_reg64(19 + (k % 5), 0) for k in range(gap)] + [
            _br(8),
        ] + [_movz64(0, k + 1) for k in range(3)] + [_ret]

        text = struct.pack(f"<{len(words)}I", *words)
        rodata = bytearray(0x100)
        struct.pack_into("<3i", rodata, tbl_off, *[a - table_va for a in arms])

        jt = find_jumptable_targets(text, base, bytes(rodata), ro_base)
        self.assertEqual(jt.get(base + br_idx * 4), arms)

        # Clobbering br_reg (x8) inside the gap must prevent matching.
        clob_words = list(words)
        clob_words[6 + 5] = _movz64(8, 0)
        clob_text = struct.pack(f"<{len(clob_words)}I", *clob_words)
        self.assertNotIn(base + br_idx * 4, find_jumptable_targets(clob_text, base, bytes(rodata), ro_base))

    def test_ccmp_imm_bounds_check_recovers_targets(self):
        base = GUEST_TEXT_BASE
        ro_base = base + 0x10000
        tbl_off = 0x30

        adr_anchor = base + 10 * 4
        arms = [base + (10 + k) * 4 for k in range(4)]
        default_pc = base + 14 * 4
        words = [
            _cmp_imm32(0, 0),                   # 0: cmp w0, #0
            _ccmp_imm32(21, 3, 2, 1),           # 1: ccmp w21, #3, #2, ne
            _bcond(base + 8, default_pc, 8),    # 2: b.hi default_pc
            _mov_reg32(8, 21),                  # 3: mov w8, w21
            _adrp(9, base + 16, ro_base),       # 4: adrp x9, ro_base
            _add_imm64(9, 9, tbl_off),          # 5: add x9, x9, #tbl_off
            _adr(10, base + 24, adr_anchor),    # 6: adr x10, adr_anchor
            _ldrb_reg(11, 9, 8),                # 7: ldrb w11, [x9, x8]
            _add_lsl(10, 10, 11, 2),            # 8: add x10, x10, x11, lsl #2
            _br(10),                            # 9: br x10
        ] + [_movz64(0, k + 1) for k in range(4)] + [_ret]

        text = struct.pack(f"<{len(words)}I", *words)
        rodata = bytearray(0x100)
        rodata[tbl_off : tbl_off + 4] = bytes((arm - adr_anchor) // 4 for arm in arms)

        jt = find_jumptable_targets(text, base, bytes(rodata), ro_base)
        self.assertEqual(jt.get(base + 9 * 4), arms)

    def test_movk_not_treated_as_flag_clobber_between_cmp_and_bcond(self):
        # MOVK (bit 23 == 1) must not clobber flags, while ANDS imm (bit 23 == 0) must.
        self.assertFalse(_sets_flags_or_branch(0x72A0801C))  # movk w28, #0x400, lsl #16
        self.assertFalse(_sets_flags_or_branch(0xF2801234))  # movk x20, #0x91
        self.assertTrue(_sets_flags_or_branch(0x72001C1F))   # tst w0, #0xff
        self.assertTrue(_sets_flags_or_branch(0xF2400C1F))   # tst x0, #0xf

        base = GUEST_TEXT_BASE
        ro_base = base + 0x10000
        tbl_off = 0x50
        table_va = ro_base + tbl_off

        arms = [base + (8 + k) * 4 for k in range(3)]
        default_pc = base + 11 * 4
        words = [
            _cmp_imm32(8, 2),                   # 0: cmp w8, #2
            0x72A0801C,                         # 1: movk w28, #0x400, lsl #16
            _bcond(base + 8, default_pc, 8),    # 2: b.hi default_pc
            _adrp(9, base + 12, ro_base),       # 3
            _add_imm64(9, 9, tbl_off),          # 4
            _ldrsw_insn(8, 9, 8, option=3),     # 5
            _add_lsl(8, 8, 9, 0),               # 6
            _br(8),                             # 7
        ] + [_movz64(0, k + 1) for k in range(3)] + [_ret]

        text = struct.pack(f"<{len(words)}I", *words)
        rodata = bytearray(0x100)
        struct.pack_into("<3i", rodata, tbl_off, *[a - table_va for a in arms])

        jt = find_jumptable_targets(text, base, bytes(rodata), ro_base)
        self.assertEqual(jt.get(base + 7 * 4), arms)

    def test_clobbers_scalar_fp_stores_simd_loads_and_writeback(self):
        # Scalar FP ops, non-writeback stores, and V=1 SIMD loads targeting reg 10 must not clobber X10.
        non_clobber_x10 = (
            0x1E2E100A,  # fmov s10, #1.0
            0x1E21280A,  # fadd s10, s0, s1
            0x1E21400A,  # fneg s10, s0
            0x1F01080A,  # fmadd s10, s0, s1, s2
            0x1E210C0A,  # fcsel s10, s0, s1, eq
            0x1E202148,  # fcmp s10, #0.0
            0x1E21040A,  # fccmp s0, s1, #10, eq
            0x1E22000A,  # scvtf s10, w0
            0x9E63000A,  # ucvtf d10, x0
            0xF90007EA,  # str x10, [sp, #8]
            0x3900082A,  # strb w10, [x1, #2]
            0xF81F802A,  # stur x10, [x1, #-8]
            0xA9012FEA,  # stp x10, x11, [sp, #16]
            0xA8012C2A,  # stnp x10, x11, [x1, #16]
            0xBD40042A,  # ldr s10, [x1, #4]
            0x3CDF002A,  # ldur q10, [x1, #-16]
            0x6D412C2A,  # ldp d10, d11, [x1, #16]
            0x6C412C2A,  # ldnp d10, d11, [x1, #16]
        )
        for insn in non_clobber_x10:
            self.assertFalse(_clobbers(insn, 10), f"0x{insn:08X} unexpectedly clobbered X10")
        self.assertFalse(_clobbers(0x1E202008, 8))  # fcmp s0, #0.0 must not clobber X8

        # Real GPR writes and pre/post-index Rn writebacks MUST still clobber.
        self.assertTrue(_clobbers(0x1E26000A, 10))  # fmov w10, s0
        self.assertTrue(_clobbers(0x1E38000A, 10))  # fcvtzs w10, s0
        self.assertTrue(_clobbers(0xF940042A, 10))  # ldr x10, [x1, #8]
        self.assertTrue(_clobbers(0xF8410D40, 10))  # ldr x0, [x10, #16]! (Rn writeback)
        self.assertTrue(_clobbers(0xF8410D40, 0))   # ldr x0, [x10, #16]! (Rt write)
        self.assertTrue(_clobbers(0xFC408540, 10))  # ldr d0, [x10], #8 (V=1 Rn writeback)
        self.assertFalse(_clobbers(0xFC408540, 0))  # ldr d0, [x10], #8 (Dt != X0)
        self.assertTrue(_clobbers(0xF81F0D40, 10))  # str x0, [x10, #-16]! (Rn writeback)
        self.assertFalse(_clobbers(0xF81F0D40, 0))  # str x0, [x10, #-16]! (Rt not written)
        self.assertTrue(_clobbers(0xA9BF0540, 10))  # stp x0, x1, [x10, #-16]! (Rn writeback)
        self.assertFalse(_clobbers(0xA9BF0540, 0))  # stp x0, x1, [x10, #-16]! (Rt not written)

        # End-to-end: hoisted X10 table base survives interleaved FP/store/SIMD ops.
        base = GUEST_TEXT_BASE
        ro_base = base + 0x10000
        tbl_off = 0x40
        table_va = ro_base + tbl_off
        arms = [base + (11 + k) * 4 for k in range(3)]
        default_pc = base + 14 * 4
        words = [
            _adrp(10, base, ro_base),           # 0: adrp x10, ro_base
            _add_imm64(10, 10, tbl_off),        # 1: add x10, x10, #tbl_off
            _cmp_imm32(8, 2),                   # 2: cmp w8, #2
            _bcond(base + 12, default_pc, 8),   # 3: b.hi default_pc
            0x1E21280A,                         # 4: fadd s10, s0, s1
            0xF90007EA,                         # 5: str x10, [sp, #8]
            0xBD40042A,                         # 6: ldr s10, [x1, #4]
            0x1E202148,                         # 7: fcmp s10, #0.0
            _ldrsw_insn(9, 10, 8, option=3),    # 8: ldrsw x9, [x10, x8, lsl #2]
            _add_lsl(9, 9, 10, 0),              # 9: add x9, x9, x10
            _br(9),                             # 10: br x9
        ] + [_movz64(0, k + 1) for k in range(3)] + [_ret]
        text = struct.pack(f"<{len(words)}I", *words)
        rodata = bytearray(0x100)
        struct.pack_into("<3i", rodata, tbl_off, *[a - table_va for a in arms])

        jt = find_jumptable_targets(text, base, bytes(rodata), ro_base)
        self.assertEqual(jt.get(base + 10 * 4), arms)

    def test_cold_block_after_ret_merges_into_preceding_function(self):
        base = GUEST_TEXT_BASE
        join_pc = base + 1 * 4
        cold1_pc = base + 3 * 4
        cold1_interior = base + 4 * 4
        cold2_pc = base + 6 * 4
        fn2_pc = base + 9 * 4

        # fn0: [0..3), cold1: [3..6) -> join_pc, cold2: [6..9) -> cold1_interior, fn2: [9..11) (in extra_starts)
        words = [
            _movz64(1, 1),                      # 0: fn0 entry
            _movz64(0, 42),                     # 1: join_pc (interior target)
            _ret,                               # 2: RET splits initial fn_ranges
            _movz64(1, 2),                      # 3: cold1_pc (not in starts)
            _movz64(0, 99),                     # 4: cold1_interior
            _b_uncond(cold1_pc + 8, join_pc),   # 5: b join_pc
            _movz64(1, 3),                      # 6: cold2_pc (not in starts)
            _movz64(0, 77),                     # 7
            _b_uncond(cold2_pc + 8, cold1_interior),  # 8: b cold1_interior (cascading merge)
            _movz64(0, 5),                      # 9: fn2_pc (explicit start boundary)
            _ret,                               # 10
        ]
        text = struct.pack(f"<{len(words)}I", *words)
        prog = lift_arm64_text_to_c(text, base_pc=base, extra_starts=[fn2_pc])

        self.assertEqual(len(prog.pc_map_entries), 2)
        self.assertEqual(len(prog.c_functions[:-3]), 2)
        fn0_c = prog.c_functions[0]
        self.assertNotIn("out-of-range", "\n".join(prog.c_functions))
        self.assertIn(f"L_{join_pc:010X}: ;", fn0_c)
        self.assertIn(f"goto L_{join_pc:010X};", fn0_c)
        self.assertIn(f"L_{cold1_interior:010X}: ;", fn0_c)
        self.assertIn(f"goto L_{cold1_interior:010X};", fn0_c)
        self.assertIn(f"recomp_fn_{fn2_pc:010X}(const RecompHostAPI_v1", prog.c_functions[1])

        # A real `starts` boundary at cold1_pc must never merge into fn0 (cold2 merges into cold1).
        prog_split = lift_arm64_text_to_c(text, base_pc=base, extra_starts=[cold1_pc, fn2_pc])
        self.assertEqual(len(prog_split.pc_map_entries), 3)
        self.assertEqual(len(prog_split.c_functions[:-3]), 3)
        self.assertIn(f"recomp_fn_{cold1_pc:010X}(const RecompHostAPI_v1", prog_split.c_functions[1])


if __name__ == "__main__":
    unittest.main()
