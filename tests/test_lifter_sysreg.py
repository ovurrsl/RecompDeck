"""MRS/MSR system-register lifting (TPIDR/CNTVCT/NZCV) regression tests.

Live-boot evidence: sdk nn::os code reads TPIDRRO_EL0 to reach its TLS
struct; with MRS unhandled the register read as stale 0 and the runner
segfaulted dereferencing [0 + 0x1F8].  Words verified against sdk text.
"""
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py_modules"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from a64_lifter import (  # noqa: E402
    decode_a64_instruction,
    find_jumptable_targets,
    find_tpidr_functions,
    lift_arm64_text_to_c,
)
from nsp_vfs import lz4_decompress_block  # noqa: E402
from patch_libgame_overrides import build_shard_c_source, extract_lifted_fn_definition  # noqa: E402


def dec(word: int) -> str:
    return decode_a64_instruction(word, 0x7100001000, [])


class MrsTpidrTests(unittest.TestCase):
    def test_mrs_tpidrro_el0_reads_per_thread_hook(self):
        # mrs x8, tpidrro_el0 (sdk+0x14991C) -> guarded get_tpidrro_el0() with 0x6FFE0000 fallback
        out = dec(0xD53BD068)
        self.assertIn("x[8] =", out)
        self.assertIn("get_tpidrro_el0", out)
        self.assertIn("struct_size", out)
        self.assertIn("0x6FFE0000ULL", out)

    def test_mrs_tpidr_el0_reads_recomp_tpidr_el0(self):
        # mrs x3, tpidr_el0
        self.assertEqual(dec(0xD53BD043), "x[3] = recomp_tpidr_el0;")

    def test_mrs_cntpct_uses_monotonic_clock(self):
        out = dec(0xD53BE025)  # mrs x5, cntpct_el0
        self.assertIn("clock_gettime", out)
        self.assertIn("x[5]", out)

    def test_mrs_cntfrq_reads_19_2mhz(self):
        # mrs x5, cntfrq_el0 — must not read 0 (guest calibration divides by it)
        self.assertEqual(dec(0xD53BE005), "x[5] = 19200000ULL;")

    def test_clrex_clears_exclusive_monitor(self):
        # CLREX encoding lives in hint space; must not be swallowed by MSR block
        self.assertEqual(dec(0xD503305F), "recomp_xaddr = ~0ULL;")

    def test_msr_nzcv_xzr_clears_flags(self):
        out = dec(0xD51B421F)  # msr nzcv, xzr
        self.assertIn("fl_n = (int)((0ULL >> 31)", out)

    def test_mrs_nzcv_composes_flags(self):
        out = dec(0xD53B4202)  # mrs x2, nzcv
        self.assertIn("fl_n", out)
        self.assertIn("x[2]", out)

    def test_mrs_fpcr_reads_zero(self):
        self.assertEqual(dec(0xD53B4400), "x[0] = 0ULL;")  # mrs x0, fpcr

    def test_mrs_xzr_is_noop(self):
        self.assertEqual(dec(0xD53BD07F), "/* mrs xzr */")  # mrs xzr, tpidrro_el0

    def test_msr_nzcv_writes_flags(self):
        out = dec(0xD51B4207)  # msr nzcv, x7
        self.assertIn("fl_n = (int)((x[7] >> 31)", out)
        self.assertIn("fl_v = (int)((x[7] >> 28)", out)

    def test_msr_fpcr_is_noop_comment(self):
        self.assertEqual(dec(0xD51B4401), "/* msr/hint no-op */")  # msr fpcr, x1

    def test_msr_tpidr_write_updates_recomp_tpidr_el0(self):
        self.assertEqual(dec(0xD51BD056), "recomp_tpidr_el0 = x[22];")  # msr tpidr_el0, x22
        self.assertEqual(dec(0xD51BD042), "recomp_tpidr_el0 = x[2];")   # msr tpidr_el0, x2

    def test_hint_space_still_noop(self):
        self.assertEqual(dec(0xD503205F), "/* msr/hint no-op */")  # wfe-ish hint


class JumpTableAndLz4Tests(unittest.TestCase):
    def test_jumptable_gap2_scheduled_insns_recovered(self):
        # Verified scheduling pattern (cmp/b.hi/mov/adrp/add/adr/ldrh/add + 2 movs + br x10)
        text_base = 0x720019D380
        rodata_base = 0x7200927000
        insns = [
            0xD10143FF,  # +0x00 (0x19d380) filler
            0xD10143FF,  # +0x04 (0x19d384) sub sp, sp, #0x50
            0xA9037BFD,  # +0x08
            0xA9044FF4,  # +0x0C
            0x9100C3FD,  # +0x10
            0x71004C3F,  # +0x14 cmp w1, #0x13
            0x54001928,  # +0x18 b.hi
            0x2A0103E8,  # +0x1C mov w8, w1
            0xD0003C49,  # +0x20 (0x19d3a0) adrp x9, 0x7200927000
            0x9139A929,  # +0x24 add x9, x9, #0xe6a
            0x100000CA,  # +0x28 adr x10, #0x18 -> 0x720019d3c0
            0x7868792B,  # +0x2C ldrh w11, [x9, x8, lsl #1]
            0x8B0B094A,  # +0x30 add x10, x10, x11, lsl #2
            0xAA0003F3,  # +0x34 gap insn 1: mov x19, x0
            0x2A1F03E0,  # +0x38 gap insn 2: mov w0, wzr
            0xD61F0140,  # +0x3C (0x19d3bc) br x10
        ] + [0xD65F03C0] * 16  # arms room through +0x7c
        text = struct.pack(f"<{len(insns)}I", *insns)
        rodata = bytearray(0xF00)
        entries = list(range(20))
        # Clamp entries so all targets fall inside text
        entries = [i % 8 for i in range(20)]
        struct.pack_into("<20H", rodata, 0xE6A, *entries)
        jt = find_jumptable_targets(text, text_base, bytes(rodata), rodata_base)
        br_pc = 0x720019D3BC
        self.assertIn(br_pc, jt)
        self.assertEqual(len(jt[br_pc]), 20)
        self.assertEqual(jt[br_pc][0], 0x720019D3C0)

    def test_jumptable_ubfm_neon_hoisted_and_andmask(self):
        # Test 1: CMP w1, #3; NEON fadd; B.HI; UBFM w8, w1, #2, #31; ADRP/ADD hoisted across early RET; 3 gap insns
        text_base = 0x7100000000
        rodata_base = 0x7100004000
        # adrp at idx 0 -> 0x7100004000 (immlo=0, immhi=2 -> bits[23:5]=2 -> immhi=2<<5 = 0x40 => 0x90000029)
        insns = [
            0x90000029,  # 0x00 adrp x9, +0x4000 (0x7100004000)
            0x91004129,  # 0x04 add x9, x9, #0x10
            0xD65F03C0,  # 0x08 early ret
            0x71000C3F,  # 0x0C cmp w1, #3
            0x4E20D400,  # 0x10 fadd v0.4s, v0.4s, v0.4s
            0x54000208,  # 0x14 b.hi
            0x53027C28,  # 0x18 ubfm w8, w1, #2, #31
            0x1000010A,  # 0x1C adr x10, +0x20 -> 0x3C
            0x3868692B,  # 0x20 ldrb w11, [x9, x8]
            0x8B0B094A,  # 0x24 add x10, x10, x11, lsl #2
            0xD503201F,  # 0x28 nop (gap 1)
            0xAA0003F3,  # 0x2C mov x19, x0 (gap 2)
            0x2A1F03E0,  # 0x30 mov w0, wzr (gap 3)
            0xD61F0140,  # 0x34 br x10
            0xD503201F,  # 0x38
            0xD65F03C0,  # 0x3C arm 0
            0xD65F03C0,  # 0x40 arm 1
            0xD65F03C0,  # 0x44 arm 2
            0xD65F03C0,  # 0x48 arm 3
        ]
        # Switch without CMP using AND w8, w1, #3 (4 entries at rodata+0x20)
        and_switch_base = len(insns)
        insns += [
            0x90000029,  # adrp x9, 0x7100004000 (pc page still 0x7100000000 -> +0x4000)
            0x91008129,  # add x9, x9, #0x20
            0x12000428,  # and w8, w1, #3
            0x1000008A,  # adr x10, +0x10
            0x3868692B,  # ldrb w11, [x9, x8]
            0x8B0B094A,  # add x10, x10, x11, lsl #2
            0xD61F0140,  # br x10
            0xD65F03C0,  # arm 0..3
            0xD65F03C0,
            0xD65F03C0,
            0xD65F03C0,
        ]
        text = struct.pack(f"<{len(insns)}I", *insns)
        rodata = bytearray(0x100)
        rodata[0x10:0x14] = bytes([0, 1, 2, 3])
        rodata[0x20:0x24] = bytes([0, 1, 2, 3])
        jt = find_jumptable_targets(text, text_base, bytes(rodata), rodata_base)
        self.assertEqual(jt.get(0x7100000034), [0x710000003C, 0x7100000040, 0x7100000044, 0x7100000048])
        and_br_pc = text_base + (and_switch_base + 6) * 4
        arm0 = text_base + (and_switch_base + 7) * 4
        self.assertEqual(jt.get(and_br_pc), [arm0, arm0 + 4, arm0 + 8, arm0 + 12])

    def test_recomp_call_pc_logs_hex_target(self):
        prog = lift_arm64_text_to_c(struct.pack("<I", 0xD65F03C0), 0x7100000000, [0x7100000000])
        joined = "\n".join(prog.c_functions)
        self.assertIn("unresolved indirect branch target pc=0x0000000000000000", joined)
        self.assertIn("_m[39 + _i] =", joined)

    def test_lz4_decompress_block_valid_and_invalid(self):
        raw_lit = bytes([0x40, 0x41, 0x42, 0x43, 0x44])  # token 0x40 -> 4 literal bytes
        self.assertEqual(lz4_decompress_block(raw_lit, 4), b"ABCD")
        with self.assertRaises(ValueError):
            lz4_decompress_block(b"\x50AB", 5)

    def test_find_tpidr_functions_detects_tpidrro_and_tpidr(self):
        base = 0x7200000000
        words = [
            0xD2800000,  # +0x00: fn0: mov x0, #0
            0xD65F03C0,  # +0x04: ret
            0xD53BD068,  # +0x08: fn1: mrs x8, tpidrro_el0
            0xD65F03C0,  # +0x0C: ret
            0xD53BD049,  # +0x10: fn2: mrs x9, tpidr_el0
            0xD65F03C0,  # +0x14: ret
            0xD503201F,  # +0x18: fn3: nop
            0xD51BD049,  # +0x1C: msr tpidr_el0, x9
            0xD65F03C0,  # +0x20: ret
        ]
        raw = b"".join(struct.pack("<I", w) for w in words)
        starts = [base, base + 0x08, base + 0x10, base + 0x18]
        self.assertEqual(
            find_tpidr_functions(raw, base, starts),
            [base + 0x08, base + 0x10, base + 0x18],
        )
        self.assertEqual(find_tpidr_functions(raw, base, []), [])

    def test_lift_slice_with_external_fn_pcs_resolves_tail_branch(self):
        fn_pc = 0x7200001000
        ext_pc = 0x7200002000
        imm26 = ((ext_pc - (fn_pc + 4)) // 4) & 0x03FFFFFF
        slice_words = [
            0xD53BD068,           # mrs x8, tpidrro_el0
            0x14000000 | imm26,   # b ext_pc
        ]
        raw = b"".join(struct.pack("<I", w) for w in slice_words)
        prog = lift_arm64_text_to_c(raw, base_pc=fn_pc, external_fn_pcs={ext_pc})
        c_src = prog.c_functions[0]
        self.assertIn("api->get_tpidrro_el0()", c_src)
        self.assertIn(f"return recomp_fn_{ext_pc:010X}(api, x, sp);", c_src)

    def test_patch_shard_builder_emits_minimal_external_decls(self):
        fn_pc = 0x7200003000
        ext_pc = 0x7200004000
        imm26 = ((ext_pc - (fn_pc + 4)) // 4) & 0x03FFFFFF
        raw = b"".join(struct.pack("<I", w) for w in (0xD53BD068, 0x14000000 | imm26))
        prog = lift_arm64_text_to_c(raw, base_pc=fn_pc, external_fn_pcs={ext_pc})
        sym, fn_body = extract_lifted_fn_definition(prog.c_functions[0])
        shard = build_shard_c_source([(sym, fn_body)])
        self.assertIn('#include "recomp_host_api.h"', shard)
        self.assertIn("extern __thread uint64_t recomp_xaddr, recomp_xval, recomp_tpidr_el0;", shard)
        self.assertIn(f"uint64_t recomp_fn_{ext_pc:010X}(", shard)



if __name__ == "__main__":
    unittest.main()
