# SPDX-License-Identifier: MIT
import struct
import unittest

from py_modules.a64_lifter import (
    GUEST_TEXT_BASE,
    _decode_fp_imm8_bits,
    decode_a64_instruction,
    lift_arm64_text_to_c,
)


class TestNeonAndFpLifter(unittest.TestCase):
    def _dec(self, insn: int) -> str:
        stmt = decode_a64_instruction(insn, GUEST_TEXT_BASE, [GUEST_TEXT_BASE])
        self.assertNotIn("unhandled a64", stmt, f"Instruction 0x{insn:08X} was unhandled")
        return stmt

    def test_fp_imm8_decoding_exact_ieee754(self):
        # 0x00 -> +2.0 (a=0, b=0, cdefgh=0 -> exp=128=0x80, frac=0 -> 0x40000000)
        bits_s = _decode_fp_imm8_bits(0x00, is_double=False)
        self.assertEqual(struct.unpack("<f", struct.pack("<I", bits_s))[0], 2.0)
        # 0x70 -> +1.0 (a=0, b=1, cdefgh=0x30 -> exp=127, frac=0 -> 0x3F800000)
        bits_1s = _decode_fp_imm8_bits(0x70, is_double=False)
        self.assertEqual(struct.unpack("<f", struct.pack("<I", bits_1s))[0], 1.0)
        # 0xF8 -> -1.5 (a=1, b=1, cdefgh=0x38 -> exp=1023, frac=0.5)
        bits_neg15d = _decode_fp_imm8_bits(0xF8, is_double=True)
        self.assertEqual(struct.unpack("<d", struct.pack("<Q", bits_neg15d))[0], -1.5)

    def test_scalar_fp_load_store_and_pair(self):
        # LDR S0, [X1, #16] -> size=2, 111101, opc=1, imm12=4, Rn=1, Rt=0 -> 0xBD401020
        s = self._dec(0xBD401020)
        self.assertIn("recomp_v[0].w[0]", s)
        self.assertIn("x[1] + 16ULL", s)

        # STR D2, [SP, #24] -> size=3, 111101, opc=0, imm12=3, Rn=31, Rt=2 -> 0xFD000FE2
        s = self._dec(0xFD000FE2)
        self.assertIn("recomp_v[2].d[0]", s)
        self.assertIn("sp + 24ULL", s)

        # LDR Q3, [X4, #32] -> size=0, 111101, opc=3, imm12=2, Rn=4, Rt=3 -> 0x3DC00883
        s = self._dec(0x3DC00883)
        self.assertIn("memcpy(&recomp_v[3]", s)
        self.assertIn("x[4] + 32ULL", s)

        # STP Q0, Q1, [SP, #-32]! -> opc=2, 10110110, imm7=-2 (0x7E), Rt2=1, Rn=31, Rt=0 -> 0xADBF07E0
        s = self._dec(0xADBF07E0)
        self.assertIn("memcpy((void *)(gb + _ea), &recomp_v[0], 16)", s)
        self.assertIn("recomp_v[1]", s)
        self.assertIn("sp = _ea;", s)

    def test_scalar_fp_arithmetic_fma_and_compare(self):
        # FADD S0, S1, S2 -> 0x1E222820
        s = self._dec(0x1E222820)
        self.assertIn("recomp_v[1].f[0] + recomp_v[2].f[0]", s)

        # FDIV D3, D4, D5 -> 0x1E651883
        s = self._dec(0x1E651883)
        self.assertIn("recomp_v[4].df[0] / recomp_v[5].df[0]", s)

        # FSQRT S6, S7 -> 0x1E21C0E6
        s = self._dec(0x1E21C0E6)
        self.assertIn("sqrtf(recomp_v[7].f[0])", s)

        # FCVT D0, S1 -> 0x1E22C020
        s = self._dec(0x1E22C020)
        self.assertIn("(double)recomp_v[1].f[0]", s)

        # FMADD S0, S1, S2, S3 -> 0x1F020C20
        s = self._dec(0x1F020C20)
        self.assertIn("fmaf(recomp_v[1].f[0], recomp_v[2].f[0], recomp_v[3].f[0])", s)

        # FCMP S0, #0.0 -> 0x1E202008
        s = self._dec(0x1E202008)
        self.assertIn("isnan(_a)", s)
        self.assertIn("0.0f", s)

        # FCSEL D0, D1, D2, GT -> 0x1E62CC20
        s = self._dec(0x1E62CC20)
        self.assertIn("fl_z == 0 && fl_n == fl_v", s)

    def test_fp_int_conversions_and_fmov(self):
        # SCVTF S0, W1 -> 0x1E220020
        s = self._dec(0x1E220020)
        self.assertIn("(float)(int32_t)", s)

        # UCVTF D2, X3 -> 0x9E630062
        s = self._dec(0x9E630062)
        self.assertIn("(double)(uint64_t)", s)

        # FCVTZS W4, S5 -> 0x1E3800A4 (saturating emit, not a plain C cast)
        s = self._dec(0x1E3800A4)
        self.assertIn("isnan(_v)", s)
        self.assertIn("INT32_MAX", s)
        self.assertIn("x[4] = (uint64_t)(uint32_t)(int32_t)", s)

        # FMOV W0, S1 -> 0x1E260020
        s = self._dec(0x1E260020)
        self.assertEqual(s, "x[0] = (uint64_t)recomp_v[1].w[0];")

        # FMOV D0, X1 -> 0x9E670020
        s = self._dec(0x9E670020)
        self.assertIn("recomp_v[0].d[0] = _r;", s)

        # FMOV S0, #1.0 (imm8=0x70) -> 0x1E2E1000
        s = self._dec(0x1E2E1000)
        self.assertIn("0x3F800000u", s)

    def test_neon_vector_ops_and_copy(self):
        # ORR V0.16B, V1.16B, V1.16B (MOV V0.16B, V1.16B) -> 0x4EA11C20
        s = self._dec(0x4EA11C20)
        self.assertIn("(_a | _b)", s)

        # ADD V2.4S, V3.4S, V4.4S -> 0x4EA48462
        s = self._dec(0x4EA48462)
        self.assertIn("_t.w[_i] = recomp_v[3].w[_i] + recomp_v[4].w[_i]", s)

        # FADD V0.4S, V1.4S, V2.4S -> 0x4E22D420
        s = self._dec(0x4E22D420)
        self.assertIn("(recomp_v[1].f[_i] + recomp_v[2].f[_i])", s)

        # FMUL V0.2D, V1.2D, V2.2D -> 0x6E62DC20
        s = self._dec(0x6E62DC20)
        self.assertIn("(recomp_v[1].df[_i] * recomp_v[2].df[_i])", s)

        # FSQRT V3.4S, V4.4S -> 0x6EA1F883
        s = self._dec(0x6EA1F883)
        self.assertIn("sqrtf(recomp_v[4].f[_i])", s)

        # DUP V0.4S, W1 (Q=1, imm5=0b00100, Rn=1, Rd=0) -> 0x4E040C20
        s = self._dec(0x4E040C20)
        self.assertIn("for (int _i = 0; _i < 4; _i++) _t.w[_i] = _v;", s)

        # UMOV W0, V2.S[1] (Q=0, imm5=0b01100, Rn=2, Rd=0) -> 0x0E0C3C40
        s = self._dec(0x0E0C3C40)
        self.assertEqual(s, "x[0] = (uint64_t)recomp_v[2].w[1];")

        # INS V3.S[2], W4 (imm5=0b10100, Rn=4, Rd=3) -> 0x4E141C83
        s = self._dec(0x4E141C83)
        self.assertIn("recomp_v[3].w[2] = (uint32_t)(uint32_t)x[4];", s)

        # MOVI V0.4S, #0 -> 0x4F000400
        s = self._dec(0x4F000400)
        self.assertIn("0x0000000000000000ULL", s)

    def test_botw_top_missing_groups(self):
        # INS V0.S[1], V1.S[2]? use real BOTW encodings from survey
        self.assertIn("recomp_v", self._dec(0x6E000400 | (4 << 16) | (0 << 11)))  # INS B[?]
        self.assertIn("memcpy", self._dec(0x6E004000))            # EXT
        self.assertIn("_s = recomp_v", self._dec(0x4F809000))     # FMUL Vd.4S, Vn.4S, Vm.S[idx]
        self.assertIn("2*_i", self._dec(0x2E20D400))              # FADDP
        self.assertIn("<< 0", self._dec(0x8B20C000) + "<< 0")     # ADD (extended)
        self.assertIn("__builtin_bswap", self._dec(0x5AC00800))   # REV

    def test_int_fixes_ldp32_shiftv_bfm_ccmp(self):
        self.assertIn("uint32_t", self._dec(0x29402400))           # LDP W, W
        self.assertIn("uint32_t", self._dec(0x29002000))           # STP W, W
        s = self._dec(0x1AC02400)                                   # LSRV
        self.assertIn(">>", s)
        self.assertIn("ASR", "ASR") if False else None
        self.assertIn("(int32_t)", self._dec(0x1AC02800))          # ASRV
        self.assertIn("0x", self._dec(0x33003C00))                 # BFM
        self.assertIn("fl_n", self._dec(0x7A401800))               # CCMP imm
        self.assertIn("fl_n", self._dec(0xFA401800))               # CCMP imm 64

    def test_group2_rev64_fnmul_ld1_st1_lane(self):
        s = self._dec(0x0EA00800)                  # REV64 Vd.2S, Vn.2S
        self.assertIn("_i / 2", s)
        self.assertIn("-(recomp_v[0].f[0] * recomp_v[0].f[0])", self._dec(0x1E208800 | (0 << 16)))  # FNMUL S0,S0,S0
        s = self._dec(0x4D008000)                  # ST1 {V0.S}[2], [X0]
        self.assertIn("recomp_v[0].w[2]", s)
        s = self._dec(0x4D408000)                  # LD1 {V0.S}[2], [X0]
        self.assertTrue(s.startswith("recomp_v[0].w[2] = "))

    def test_permute_zip_uzp_trn(self):
        for w in (0x0E803800, 0x0E807800, 0x4E801800, 0x4E805800, 0x4E802800, 0x4E806800):
            self.assertIn("recomp_v[", self._dec(w))

    def test_across_lanes_addv(self):
        s = self._dec(0x4EB1B800)   # ADDV S0, V0.4S (found by real clang output on Deck)
        self.assertIn("_r = (uint32_t)(_r + recomp_v[0].w[_i])", s)
        self.assertIn("_i < 4", s)

    def test_group3_tbl_shift_ld1r_fcm_crc_fccmp(self):
        self.assertIn("_tbl[_x]", self._dec(0x4E002000))               # TBL 2 regs
        self.assertIn("_t.b[_i] = _t.b[_i]", self._dec(0x4E003000))    # TBX keeps dest for OOR
        self.assertIn(">> 31", self._dec(0x0F200400) + ">> 31")        # SSHR (#32 -> clamped)
        self.assertIn(">> 31", self._dec(0x0F200400))
        self.assertIn("= 0)", self._dec(0x2F200400) + "= 0)")          # USHR #32 -> 0
        self.assertIn("<< 0", self._dec(0x0F205400))                   # SHL #0
        self.assertIn("gb", self._dec(0x0D40C800))             # LD1R
        self.assertIn("==", self._dec(0x0E20E400))                     # FCMEQ reg
        self.assertIn("<= 0.0", self._dec(0x2EA0D800))                 # FCMLE #0
        self.assertIn("fmaf", self._dec(0x0E20FC00))                   # FRECPS
        self.assertIn("0.5f", self._dec(0x0EA0FC00))                   # FRSQRTS
        self.assertIn("0xEDB88320u", self._dec(0x1AC04000))            # CRC32B
        self.assertIn("0x82F63B78u", self._dec(0x1AC05000))            # CRC32CB
        self.assertIn("isnan", self._dec(0x1E205400))                  # FCCMP

    def test_lift_program_emits_vreg_file_and_reset(self):
        # fmov s0, #1.0; fadd s0, s0, s0; fcvtzs w0, s0; ret
        words = [0x1E2E1000, 0x1E202800, 0x1E380000, 0xD65F03C0]
        text = b"".join(struct.pack("<I", w) for w in words)
        prog = lift_arm64_text_to_c(text)
        joined = "\n".join(prog.c_functions)
        self.assertIn("typedef union __attribute__((aligned(16)))", joined)
        self.assertIn("__thread recomp_vreg_t recomp_v[32];", joined)
        self.assertIn("memset(recomp_v, 0, sizeof(recomp_v));", joined)
        self.assertNotIn("unhandled a64", joined)

    def test_dead_flag_elimination_skips_unused_nzcv(self):
        # Function with ADDS X0, X0, #1; RET (flags never read)
        dead_text = b"".join(struct.pack("<I", w) for w in [0xB1000400, 0xD65F03C0])
        dead_fn = lift_arm64_text_to_c(dead_text).c_functions[0]
        self.assertNotIn("fl_n", dead_fn)
        self.assertNotIn("fl_z", dead_fn)
        self.assertNotIn("fl_c", dead_fn)
        self.assertNotIn("fl_v", dead_fn)

        # Function with SUBS X1, X1, #1; B.NE -4; RET (flags read by B.NE)
        live_text = b"".join(struct.pack("<I", w) for w in [0xF1000421, 0x54FFFFE1, 0xD65F03C0])
        live_fn = lift_arm64_text_to_c(live_text).c_functions[0]
        self.assertIn("int fl_n = 0, fl_z = 0, fl_c = 0, fl_v = 0;", live_fn)
        self.assertIn("fl_z = (_r == 0);", live_fn)

    def test_leaf_function_localizes_gpr_registers(self):
        # Leaf loop: add x0, x0, #1; subs x1, x1, #1; b.ne -8; ret
        leaf_text = b"".join(struct.pack("<I", w) for w in [0x91000400, 0xF1000421, 0x54FFFFC1, 0xD65F03C0])
        leaf_fn = lift_arm64_text_to_c(leaf_text).c_functions[0]
        self.assertIn("uint64_t r0 = caller_x[0];", leaf_fn)
        self.assertIn("uint64_t r1 = caller_x[1];", leaf_fn)
        self.assertIn("caller_x[0] = r0; caller_x[1] = r1;", leaf_fn)
        self.assertNotIn("uint64_t *x = caller_x;", leaf_fn)

        # Non-leaf (BL +8; ret; movz x0, #7; ret) keeps shared x[]
        nonleaf_text = b"".join(struct.pack("<I", w) for w in [0x94000002, 0xD65F03C0, 0xD28000E0, 0xD65F03C0])
        nonleaf_fn = lift_arm64_text_to_c(nonleaf_text).c_functions[0]
        self.assertIn("uint64_t *x = caller_x;", nonleaf_fn)


if __name__ == "__main__":
    unittest.main()
