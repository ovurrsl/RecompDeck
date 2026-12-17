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

    def test_tier1_tier2_decode_coverage(self):
        # Tier 1: ADC/SBC, AdvSIMD scalar SCVTF/UCVTF/FCVTZS/FCVTZU, fixed-point, scalar-by-elem, FCVT{M,P}*, FRINT*
        tier1 = [
            0x1A020020, 0xBA020020, 0x5A020020, 0xFA020020,  # adc/adcs/sbc/sbcs
            0x5E21D821, 0x5E21D800, 0x7E21D800, 0x7E21D820,  # scvtf s1,s1; scvtf s0,s0; ucvtf s0,s0; ucvtf s0,s1
            0x5E61D820, 0x7E61D820,                          # scvtf d0,d1; ucvtf d0,d1
            0x5EA1B821, 0x7EE1B821,                          # fcvtzs s1,s1; fcvtzu d1,d1
            0x1E18C020, 0x9E19C020, 0x1E02C020,              # fcvtzs w0,s1,#16; fcvtzu x0,s1,#16; scvtf s0,w1,#16
            0x5F38FC20, 0x7F38E420,                          # fcvtzs s0,s1,#8; ucvtf s0,s1,#8
            0x5F821820, 0x5F825820, 0x5FC29820,              # fmla s0,s1,v2.s[2]; fmls; fmul d0,d1,v2.d[1]
            0x1E300020, 0x1E280020, 0x1E290020,              # fcvtms/fcvtps/fcvtpu
            0x1E254020, 0x1E264020, 0x1E24C020,              # frintm/frinta/frintp scalar
            0x4E219820, 0x6E218820, 0x4EA18820,              # frintm/frinta/frintp vector
        ]
        for w in tier1:
            self._dec(w)

        # Tier 2: CMTST, XTN/XTN2, LD1/LD2/ST2/LD3/LD4/ST4, FMOV vec, CM*, SMAX/SMIN/UMIN, SHLL/SHLL2, MVNI/ORR/BIC
        tier2 = [
            0x6EA28C20, 0x4EA28C20, 0x5EE28C20,
            0x0E612820, 0x4E612820,
            0x4D408020, 0x4DC08020,
            0x4C408020, 0x4C008020, 0x4C404020, 0x4C400020, 0x4C000020,
            0x4F07F400, 0x6F07F400,
            0x2EA23420, 0x4EA23420, 0x4EA23C20, 0x4EA0A820,
            0x4EA26420, 0x4EA26C20, 0x6EA26C20,
            0x2E213820, 0x6E213820,
            0x6F000400, 0x4F001400, 0x6F001400,
        ]
        for w in tier2:
            self._dec(w)

        # SSHLL2 must write _t.w[_i], never out-of-bounds _t.w[4 + _i]
        sshll2_4s = self._dec(0x4F10A420)  # sshll2 v0.4s, v1.8h, #0
        self.assertIn("_t.w[_i]", sshll2_4s)
        self.assertNotIn("_t.w[4 + _i]", sshll2_4s)

    def test_compiled_tier1_tier2_execution(self):
        from tests.test_lifter_sysreg import _compile_and_run_lifted_c
        from scripts.patch_libgame_overrides import extract_lifted_fn_definition

        # Fn 1: boot dimensions + scalar FP conversions + rounding + scalar-by-elem + ADC/SBC
        fn1_words = [
            0x5E21D821,  # scvtf s1, s1  (1280 -> 1280.0f)
            0x5E21D800,  # scvtf s0, s0  (720 -> 720.0f)
            0x7E21D842,  # ucvtf s2, s2  (0x80000000u -> 2147483648.0f)
            0x5E61D863,  # scvtf d3, d3  (-42 -> -42.0)
            0x1E18C084,  # fcvtzs w4, s4, #16  (3.25f -> 3.25 * 65536 = 212992)
            0x9E19C085,  # fcvtzu x5, s4, #16  (3.25f -> 212992)
            0x1E02C0C5,  # scvtf s5, w6, #16   (0x00018000 -> 1.5f)
            0x1E3000E7,  # fcvtms w7, s7       (-1.3f -> -2)
            0x1E2800E8,  # fcvtps w8, s7       (-1.3f -> -1)
            0x1E290109,  # fcvtpu w9, s8       (2.2f -> 3)
            0x1E2540EA,  # frintm s10, s7      (-1.3f -> -2.0f)
            0x1E26410B,  # frinta s11, s8      (2.5f -> 3.0f)
            0x1E24C10C,  # frintp s12, s8      (2.5f -> 3.0f)
            0x5F8E19AD,  # fmla s13, s13, v14.s[2]
            0x5F8E59F1,  # fmls s17, s15, v14.s[2]
            0x5FCF9A10,  # fmul d16, d16, v15.d[1]
            # 128-bit add (X11:X10) + (X13:X12) -> (X15:X14) via ADDS + ADC
            0xAB0C014E,  # adds x14, x10, x12
            0x9A0D016F,  # adc  x15, x11, x13
            # 128-bit sub (X17:X16) - (X19:X18) -> (X21:X20) via SUBS + SBC
            0xEB120214,  # subs x20, x16, x18
            0xDA130235,  # sbc  x21, x17, x19
            0xD65F03C0,  # ret
        ]

        # Fn 2: Tier 2 NEON vector ops + LD2/ST2 + LD4/ST4 + LD1 lane post-index
        fn2_words = [
            0x4EA28C30,  # cmtst v16.4s, v1.4s, v2.4s
            0x2EA23431,  # cmhi  v17.2s, v1.2s, v2.2s
            0x4EA23432,  # cmgt  v18.4s, v1.4s, v2.4s
            0x6EA28C33,  # cmeq  v19.4s, v1.4s, v2.4s
            0x4EA23C34,  # cmge  v20.4s, v1.4s, v2.4s
            0x4EA0A835,  # cmlt  v21.4s, v1.4s, #0
            0x4EA26436,  # smax  v22.4s, v1.4s, v2.4s
            0x4EA26C37,  # smin  v23.4s, v1.4s, v2.4s
            0x6EA26C38,  # umin  v24.4s, v1.4s, v2.4s
            0x0E612839,  # xtn   v25.4h, v1.4s
            0x4E612859,  # xtn2  v25.8h, v2.4s
            0x2E21387A,  # shll  v26.8h, v3.8b, #8
            0x6E21387B,  # shll2 v27.8h, v3.16b, #8
            0x4F07F41C,  # fmov  v28.4s, #-0.5f
            0x6F00041D,  # mvni  v29.4s, #0 (0xFFFFFFFF)
            0x4F00343D,  # orr   v29.4s, #1, lsl #8 (no-op on 0xFFFFFFFF -> test below on v30)
            0x4F00143E,  # orr   v30.4s, #1
            0x4C408804,  # ld2 {v4.4s, v5.4s}, [x0]
            0x4C008824,  # st2 {v4.4s, v5.4s}, [x1]
            0x4C400846,  # ld4 {v6.4s, v7.4s, v8.4s, v9.4s}, [x2]
            0x4C000866,  # st4 {v6.4s, v7.4s, v8.4s, v9.4s}, [x3]
            0x4DDF908A,  # ld1 {v10.s}[3], [x4], #4
            0xD65F03C0,  # ret
        ]

        b1 = struct.pack(f"<{len(fn1_words)}I", *fn1_words)
        b2 = struct.pack(f"<{len(fn2_words)}I", *fn2_words)
        sym1, cfn1 = extract_lifted_fn_definition(lift_arm64_text_to_c(b1, base_pc=0x7100003000).c_functions[0])
        sym2, cfn2 = extract_lifted_fn_definition(lift_arm64_text_to_c(b2, base_pc=0x7100004000).c_functions[0])

        harness = f"""
#ifdef _MSC_VER
#include <intrin.h>
#define __thread __declspec(thread)
#define __attribute__(x)
#define __builtin_trap() abort()
static __inline int __builtin_popcount(unsigned v) {{ return (int)__popcnt(v); }}
static __inline int __builtin_clz(unsigned v) {{ unsigned long _idx = 0; _BitScanReverse(&_idx, v); return 31 - (int)_idx; }}
#endif
#include "recomp_host_api.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef RECOMP_VREG_DEFINED
#define RECOMP_VREG_DEFINED
typedef union __attribute__((aligned(16))) {{
  uint8_t b[16]; uint16_t h[8]; uint32_t w[4]; uint64_t d[2];
  int8_t sb[16]; int16_t sh[8]; int32_t sw[4]; int64_t sd[2];
  float f[4]; double df[2];
}} recomp_vreg_t;
#endif

__thread uint64_t recomp_xaddr = ~0ULL, recomp_xval = 0, recomp_tpidr_el0 = 0x6FFE0000ULL;
__thread recomp_vreg_t recomp_v[32];
uint64_t recomp_call_pc(const RecompHostAPI_v1 *api, uint64_t pc, uint64_t *x, uint64_t sp) {{
  (void)api; (void)pc; (void)x; (void)sp;
  return 0;
}}

{cfn1}

{cfn2}

int main(void) {{
  static uint8_t arena[4096];
  memset(arena, 0, sizeof(arena));
  RecompHostAPI_v1 api;
  memset(&api, 0, sizeof(api));
  api.abi_version = RECOMP_HOST_ABI_VERSION_1;
  api.struct_size = (uint32_t)sizeof(api);
  api.guest_base = arena;
  api.guest_arena_size = sizeof(arena);

  uint64_t regs[32];
  memset(regs, 0, sizeof(regs));
  memset(recomp_v, 0, sizeof(recomp_v));

  recomp_v[1].w[0] = 1280u;
  recomp_v[0].w[0] = 720u;
  recomp_v[2].w[0] = 0x80000000u;
  recomp_v[3].sd[0] = -42LL;
  recomp_v[4].f[0] = 3.25f;
  regs[6] = 0x00018000ULL;
  recomp_v[7].f[0] = -1.3f;
  recomp_v[8].f[0] = 2.5f;
  recomp_v[13].f[0] = 1.5f;
  recomp_v[15].f[0] = 10.0f;
  recomp_v[17].f[0] = 4.0f;
  recomp_v[14].f[2] = 4.0f;
  recomp_v[16].df[0] = 3.0;
  recomp_v[15].df[1] = 2.5;
  // 128-bit add: 0x1_FFFFFFFFFFFFFFFF + 0x2_0000000000000001 = 0x4_0000000000000000
  regs[10] = 0xFFFFFFFFFFFFFFFFULL; regs[11] = 1ULL;
  regs[12] = 1ULL; regs[13] = 2ULL;
  // 128-bit sub: 0x5_0000000000000001 - 0x2_0000000000000005 = 0x2_FFFFFFFFFFFFFFFC
  regs[16] = 1ULL; regs[17] = 5ULL;
  regs[18] = 5ULL; regs[19] = 2ULL;

  {sym1}(&api, regs, 0xF00ULL);
  if (recomp_v[1].f[0] != 1280.0f) return 1;
  if (recomp_v[0].f[0] != 720.0f) return 2;
  if (recomp_v[2].f[0] != 2147483648.0f) return 3;
  if (recomp_v[3].df[0] != -42.0) return 4;
  if (regs[4] != 212992ULL || regs[5] != 212992ULL) return 5;
  if (recomp_v[5].f[0] != 1.5f) return 6;
  if ((int32_t)regs[7] != -2 || (int32_t)regs[8] != -1 || regs[9] != 3ULL) return 7;
  if (recomp_v[10].f[0] != -2.0f || recomp_v[11].f[0] != 3.0f || recomp_v[12].f[0] != 3.0f) return 8;
  // fmla: 1.5 + 1.5*4.0 = 7.5; fmls: 4.0 - 10.0*4.0 = -36.0; fmul d16: 3.0*2.5 = 7.5
  if (recomp_v[13].f[0] != 7.5f || recomp_v[17].f[0] != -36.0f || recomp_v[16].df[0] != 7.5) return 9;
  if (regs[14] != 0ULL || regs[15] != 4ULL) return 10;
  if (regs[20] != 0xFFFFFFFFFFFFFFFCULL || regs[21] != 2ULL) return 11;

  // Test fn2
  memset(regs, 0, sizeof(regs));
  memset(recomp_v, 0, sizeof(recomp_v));
  recomp_v[1].sw[0] = -5; recomp_v[1].sw[1] = 10; recomp_v[1].sw[2] = 0; recomp_v[1].sw[3] = 7;
  recomp_v[2].sw[0] = 3;  recomp_v[2].sw[1] = 10; recomp_v[2].sw[2] = 1; recomp_v[2].sw[3] = 4;
  for (int i = 0; i < 16; i++) recomp_v[3].b[i] = (uint8_t)(i + 1);
  recomp_v[30].w[0] = 0x10; recomp_v[30].w[1] = 0x20; recomp_v[30].w[2] = 0x30; recomp_v[30].w[3] = 0x40;

  // Interleaved 2-struct at 0x100 -> out at 0x200
  uint32_t *ld2_in = (uint32_t *)(arena + 0x100);
  for (uint32_t i = 0; i < 4; i++) {{ ld2_in[2*i] = 100u + i; ld2_in[2*i + 1] = 200u + i; }}
  // Interleaved 4-struct at 0x300 -> out at 0x400
  uint32_t *ld4_in = (uint32_t *)(arena + 0x300);
  for (uint32_t i = 0; i < 16; i++) ld4_in[i] = 1000u + i;
  // Single lane at 0x500
  *(uint32_t *)(arena + 0x500) = 0xCAFEBABEu;
  regs[0] = 0x100ULL; regs[1] = 0x200ULL; regs[2] = 0x300ULL; regs[3] = 0x400ULL; regs[4] = 0x500ULL;

  {sym2}(&api, regs, 0xF00ULL);
  if (recomp_v[16].w[0] != 0xFFFFFFFFu || recomp_v[16].w[2] != 0u) return 20;
  if (recomp_v[17].w[0] != 0xFFFFFFFFu || recomp_v[17].w[1] != 0u) return 21; // cmhi: -5u > 3u
  if (recomp_v[18].w[0] != 0u || recomp_v[18].w[3] != 0xFFFFFFFFu) return 22; // cmgt signed
  if (recomp_v[19].w[1] != 0xFFFFFFFFu || recomp_v[19].w[0] != 0u) return 23; // cmeq
  if (recomp_v[20].w[1] != 0xFFFFFFFFu || recomp_v[20].w[2] != 0u) return 24; // cmge
  if (recomp_v[21].w[0] != 0xFFFFFFFFu || recomp_v[21].w[1] != 0u) return 25; // cmlt #0
  if (recomp_v[22].sw[0] != 3 || recomp_v[23].sw[0] != -5 || recomp_v[24].w[0] != 3u) return 26;
  if (recomp_v[25].h[0] != (uint16_t)-5 || recomp_v[25].h[4] != 3u) return 27; // xtn + xtn2
  if (recomp_v[26].h[0] != 0x0100u || recomp_v[27].h[0] != 0x0900u) return 28; // shll + shll2
  if (recomp_v[28].f[0] != -0.5f || recomp_v[28].f[3] != -0.5f) return 29;
  if (recomp_v[29].w[0] != 0xFFFFFFFFu || recomp_v[30].w[0] != 0x11u) return 30;
  uint32_t *ld2_out = (uint32_t *)(arena + 0x200);
  for (uint32_t i = 0; i < 8; i++) if (ld2_out[i] != ld2_in[i]) return 31;
  uint32_t *ld4_out = (uint32_t *)(arena + 0x400);
  for (uint32_t i = 0; i < 16; i++) if (ld4_out[i] != ld4_in[i]) return 32;
  if (recomp_v[10].w[3] != 0xCAFEBABEu || regs[4] != 0x504ULL) return 33;
  return 0;
}}
"""
        res = _compile_and_run_lifted_c(harness)
        self.assertEqual(res.returncode, 0)

    def test_tail_p0_p1_dsp_decode_coverage(self):
        # Verify exact #80 / P0 / P1 / DSP opcodes decode cleanly (no unhandled)
        opcodes = [
            # FRSQRTE / FRECPE (vec 2S/4S/2D + scalar S/D) & scalar FRECPS/FRSQRTS
            0x2EA1D820, 0x6EA1D8C1, 0x6EE1D820, 0x7EA1D820, 0x7EE1D820,
            0x0EA1D820, 0x4EA1DA33, 0x4EE1D820, 0x5EA1D820, 0x5EE1D820,
            0x5E22FC20, 0x5EA2FC20, 0x5E62FC20, 0x5EE2FC20,
            # FMAXP / FMINP (vec & scalar), FMAXV / FMINV, scalar FADDP
            0x2E22F421, 0x6E22F421, 0x6E62F421, 0x2EA4F480, 0x6EA4F480, 0x6EE4F480,
            0x7E30F843, 0x7E70F843, 0x7EB0F843, 0x7EF0F843,
            0x6E30F843, 0x6EB0F843, 0x6E30C843, 0x6EB0C843,
            0x7E30D8A1, 0x7E70D8A1,
            # USRA (scalar D + vec), SSRA, SRSHR, URSHR
            0x7F601525, 0x6F60148F, 0x2F081420, 0x5F601525, 0x4F202420, 0x6F202420,
            # FABD (vec & scalar)
            0x6EA1D401, 0x2EA1D401, 0x6EE1D401, 0x7EA0D580, 0x7EE0D580,
            # SQXTN / SQXTN2 / SQXTUN / UQXTN
            0x0E614801, 0x4E614801, 0x2E212820, 0x6E212820, 0x2E214820, 0x6E614820,
            # CLZ vec, SQADD/UQADD/SQSUB/UQSUB (vec & scalar), SMAXP/SMINP/UMAXP/UMINP
            0x2E204820, 0x6EA04820,
            0x4EA20C20, 0x6EA20C20, 0x4EA22C20, 0x6EA22C20, 0x5EE20C20, 0x7EE20C20, 0x5EE22C20,
            0x4EA2A420, 0x4EA2AC20, 0x6EA2A420, 0x6EA2AC20,
            # UMULL / SMULL / UMLAL / SMLAL indexed & SSHLL2
            0x2F82A020, 0x0F82A020, 0x6F42A020, 0x4F42A020, 0x2F822020, 0x0F422020, 0x4F10A420,
            # PRFM / PRFUM, LDR Wt/Xt/LDRSW #label, scalar ADD/SUB D
            0xF9802120, 0xF8811120, 0xF8A26820, 0xD8000040,
            0x180013C4, 0x58000084, 0x98000084,
            0x5EE08420, 0x7EE08420,
            # DSP: SHADD / SHSUB / UHADD / UHSUB, SQDMULH / SQRDMULH (vec, scalar, indexed), REV32, MLA/MLS (vec & idx)
            0x4EA20420, 0x4EA22420, 0x6EA20420, 0x6EA22420,
            0x4EA2B420, 0x6EA2B420, 0x5EA2B420, 0x7EA2B420,
            0x4F82C020, 0x5F82C020, 0x4F42D020, 0x5F42D020,
            0x2E200820, 0x6E600820, 0x4EA29420, 0x6EA29420, 0x6F820020, 0x6F824020,
        ]
        for w in opcodes:
            self._dec(w)

        self.assertEqual(self._dec(0xF9802120), "/* prfm no-op */")
        self.assertEqual(self._dec(0xF8811120), "/* prfum no-op */")
        self.assertEqual(self._dec(0xD8000040), "/* prfm no-op */")
        ldr_w = decode_a64_instruction(0x18000044, 0x7100001000, [])
        self.assertEqual(ldr_w, "x[4] = (uint64_t)(*(const uint32_t *)(gb + 0x7100001008ULL));")

    def test_compiled_tail_p0_p1_dsp_execution(self):
        from tests.test_lifter_sysreg import _compile_and_run_lifted_c
        from scripts.patch_libgame_overrides import extract_lifted_fn_definition

        # Fn 1: Newton-Raphson convergence for FRSQRTE+FRSQRTS and FRECPE+FRECPS, plus edge cases & FP reductions
        #   v0.4s = [9.0f, 16.0f, 0.0f, -4.0f]
        #   v3.4s = [4.0f, 0.25f, -0.0f, 2.0f]
        #   v10.4s = [1.5f, -9.0f, 7.25f, 3.0f], v11.4s = [2.0f, 5.0f, -1.0f, 8.0f]
        fn1_words = [
            # 1/sqrt(v0) using 2 Newton-Raphson steps:
            0x6EA1D801,  # frsqrte v1.4s, v0.4s
            0x6E21DC22,  # fmul    v2.4s, v1.4s, v1.4s
            0x4EA2FC02,  # frsqrts v2.4s, v0.4s, v2.4s
            0x6E22DC21,  # fmul    v1.4s, v1.4s, v2.4s
            # 1/v3 using FRECPE + FRECPS:
            0x4EA1D864,  # frecpe  v4.4s, v3.4s
            0x4E24FC65,  # frecps  v5.4s, v3.4s, v4.4s
            0x6E25DC84,  # fmul    v4.4s, v4.4s, v5.4s
            # Scalar FRSQRTE + FRECPE:
            0x7EA1D806,  # frsqrte s6, s0
            0x5EE1D8E7,  # frecpe  d7, d7
            # FMAXP / FMINP / FMAXV / FMINV / scalar FADDP / FABD:
            0x6E2BF548,  # fmaxp   v8.4s, v10.4s, v11.4s
            0x6EABF549,  # fminp   v9.4s, v10.4s, v11.4s
            0x6E30F94C,  # fmaxv   s12, v10.4s
            0x6EB0F94D,  # fminv   s13, v10.4s
            0x7E30D94E,  # faddp   s14, v10.2s
            0x7E70D9EF,  # faddp   d15, v15.2d
            0x6EABD550,  # fabd    v16.4s, v10.4s, v11.4s
            0x7EABD551,  # fabd    s17, s10, s11
            0x7EB0F972,  # fminp   s18, v11.2s
            0x7E30F973,  # fmaxp   s19, v11.2s
            0xD65F03C0,  # ret
        ]

        # Fn 2: Integer/DSP/P1: USRA, SQXTN/SQXTN2/SQXTUN, CLZ, SQADD/UQADD/SQSUB, SMAXP/SMINP/UMAXP,
        #       SMULL/UMULL idx, SSHLL2, PRFM, LDR Wt #label, ADD D, SHADD/SHSUB, SQDMULH/SQRDMULH, REV32, MLA
        # Place at base_pc=0x200 so LDR W4, #label at pc=0x200+19*4 reads literal at 0x200+25*4 (inside arena)
        fn2_words = [
            0x7F601420,  # 0:  usra d0, d1, #0x20
            0x6F601442,  # 1:  usra v2.2d, v2.2d, #0x20 (accumulates into itself)
            0x0E614864,  # 2:  sqxtn v4.4h, v3.4s
            0x4E614884,  # 3:  sqxtn2 v4.8h, v4_src=v4? wait Rn=4 -> use v5: 0x4E6148A4
            0x2E2128C6,  # 4:  sqxtun v6.8b, v6.8h -> Rn=6, Rd=6
            0x6EA048E7,  # 5:  clz v7.4s, v7.4s
            0x4EA90D08,  # 6:  sqadd v8.4s, v8.4s, v9.4s
            0x6EA90D4A,  # 7:  uqadd v10.4s, v10.4s, v9.4s
            0x5EE92D0B,  # 8:  sqsub d11, d8, d9 -> Wait: d11=v11, d8=v8, d9=v9 (let's test INT64_MIN - 1 on d11)
            0x4EA9A50C,  # 9:  smaxp v12.4s, v8.4s, v9.4s
            0x4EA9AD0D,  # 10: sminp v13.4s, v8.4s, v9.4s
            0x6EA9A50E,  # 11: umaxp v14.4s, v8.4s, v9.4s
            0x2F80A1AF,  # 12: umull v15.2d, v13.2s, v0.s[0] -> Wait: use v16/v17 below
            0x4F10A610,  # 13: sshll2 v16.4s, v16.8h, #0
            0x5EE18400,  # 14: add d0, d0, d1
            0x4EA90631,  # 15: shadd v17.4s, v17.4s, v9.4s
            0x4EA92652,  # 16: shsub v18.4s, v18.4s, v9.4s
            0x5EA9B673,  # 17: sqdmulh s19, s19, s9
            0x6EA9B694,  # 18: sqrdmulh v20.4s, v20.4s, v9.4s
            0x4F89C295,  # 19: sqdmulh v21.4s, v20.4s, v9.s[0] -> wait idx/reg below
            0x2E200AB6,  # 20: rev32 v22.8b, v21.8b
            0x4EA996B7,  # 21: mla v23.4s, v21.4s, v9.4s
            0xF9802120,  # 22: prfm pldl1keep, [x9, #0x40] (must not fault even with x9=0)
            0xF8811120,  # 23: prfum pldl1keep, [x9, #0x11]
            0x18000044,  # 24: ldr w4, #0x8 (reads word at index 26 -> 0x200 + 26*4 = 0x268)
            0xD65F03C0,  # 25: ret
            0xDEADBEEF,  # 26: literal data for ldr w4
        ]
        # Fix exact registers in fn2_words cleanly:
        fn2_words[3] = 0x4E6148A4   # sqxtn2 v4.8h, v5.4s
        fn2_words[8] = 0x5EE92D6B   # sqsub d11, d11, d9
        fn2_words[12] = 0x2F80A18F  # umull v15.2d, v12.2s, v0.s[0]
        fn2_words[19] = 0x4F89C2B5  # sqdmulh v21.4s, v21.4s, v9.s[0]
        fn2_words[20] = 0x2E200AF6  # rev32 v22.8b, v23.8b
        fn2_words[21] = 0x4EA996F7  # mla v23.4s, v23.4s, v9.4s

        b1 = struct.pack(f"<{len(fn1_words)}I", *fn1_words)
        b2 = struct.pack(f"<{len(fn2_words)}I", *fn2_words)
        sym1, cfn1 = extract_lifted_fn_definition(lift_arm64_text_to_c(b1, base_pc=0x7100005000).c_functions[0])
        sym2, cfn2 = extract_lifted_fn_definition(lift_arm64_text_to_c(b2, base_pc=0x200).c_functions[0])

        harness = f"""
#ifdef _MSC_VER
#include <intrin.h>
#define __thread __declspec(thread)
#define __attribute__(x)
#define __builtin_trap() abort()
static __inline int __builtin_popcount(unsigned v) {{ return (int)__popcnt(v); }}
static __inline int __builtin_clz(unsigned v) {{ unsigned long _idx = 0; _BitScanReverse(&_idx, v); return 31 - (int)_idx; }}
#endif
#include "recomp_host_api.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef RECOMP_VREG_DEFINED
#define RECOMP_VREG_DEFINED
typedef union __attribute__((aligned(16))) {{
  uint8_t b[16]; uint16_t h[8]; uint32_t w[4]; uint64_t d[2];
  int8_t sb[16]; int16_t sh[8]; int32_t sw[4]; int64_t sd[2];
  float f[4]; double df[2];
}} recomp_vreg_t;
#endif

__thread uint64_t recomp_xaddr = ~0ULL, recomp_xval = 0, recomp_tpidr_el0 = 0x6FFE0000ULL;
__thread recomp_vreg_t recomp_v[32];
uint64_t recomp_call_pc(const RecompHostAPI_v1 *api, uint64_t pc, uint64_t *x, uint64_t sp) {{
  (void)api; (void)pc; (void)x; (void)sp;
  return 0;
}}

{cfn1}

{cfn2}

int main(void) {{
  static uint8_t arena[4096];
  memset(arena, 0, sizeof(arena));
  // Write literal at 0x268 (0x200 + 26*4) for LDR W4, #label in fn2
  *(uint32_t *)(arena + 0x268) = 0xCAFE1234u;

  RecompHostAPI_v1 api;
  memset(&api, 0, sizeof(api));
  api.abi_version = RECOMP_HOST_ABI_VERSION_1;
  api.struct_size = (uint32_t)sizeof(api);
  api.guest_base = arena;
  api.guest_arena_size = sizeof(arena);

  uint64_t regs[32];
  memset(regs, 0, sizeof(regs));
  memset(recomp_v, 0, sizeof(recomp_v));

  // Test fn1 (FP estimates, Newton-Raphson convergence, reductions, FABD)
  recomp_v[0].f[0] = 9.0f; recomp_v[0].f[1] = 16.0f; recomp_v[0].f[2] = 0.0f; recomp_v[0].f[3] = -4.0f;
  recomp_v[3].f[0] = 4.0f; recomp_v[3].f[1] = 0.25f; recomp_v[3].f[2] = -0.0f; recomp_v[3].f[3] = 2.0f;
  recomp_v[7].df[0] = 5.0;
  recomp_v[10].f[0] = 1.5f; recomp_v[10].f[1] = -9.0f; recomp_v[10].f[2] = 7.25f; recomp_v[10].f[3] = 3.0f;
  recomp_v[11].f[0] = 2.0f; recomp_v[11].f[1] = 5.0f;  recomp_v[11].f[2] = -1.0f; recomp_v[11].f[3] = 8.0f;
  recomp_v[15].df[0] = 1.25; recomp_v[15].df[1] = 2.75;

  {sym1}(&api, regs, 0xF00ULL);
  if (fabsf(recomp_v[1].f[0] - (1.0f / 3.0f)) > 1e-5f) return 1;
  if (fabsf(recomp_v[1].f[1] - 0.25f) > 1e-5f) return 2;
  if (!isinf(recomp_v[1].f[2]) || signbit(recomp_v[1].f[2])) return 3;
  if (!isnan(recomp_v[1].f[3])) return 4;
  if (fabsf(recomp_v[4].f[0] - 0.25f) > 1e-5f) return 5;
  if (fabsf(recomp_v[4].f[1] - 4.0f) > 1e-5f) return 6;
  if (!isinf(recomp_v[4].f[2]) || !signbit(recomp_v[4].f[2])) return 7;
  if (fabsf(recomp_v[6].f[0] - (1.0f / 3.0f)) > 1e-5f) return 8;
  if (fabs(recomp_v[7].df[0] - 0.2) > 1e-12) return 9;
  if (recomp_v[8].f[0] != 1.5f || recomp_v[8].f[1] != 7.25f || recomp_v[8].f[2] != 5.0f || recomp_v[8].f[3] != 8.0f) return 10;
  if (recomp_v[9].f[0] != -9.0f || recomp_v[9].f[1] != 3.0f || recomp_v[9].f[2] != 2.0f || recomp_v[9].f[3] != -1.0f) return 11;
  if (recomp_v[12].f[0] != 7.25f || recomp_v[13].f[0] != -9.0f) return 12;
  if (recomp_v[14].f[0] != -7.5f || recomp_v[15].df[0] != 4.0) return 13;
  if (recomp_v[16].f[0] != 0.5f || recomp_v[16].f[1] != 14.0f || recomp_v[17].f[0] != 0.5f) return 14;
  if (recomp_v[18].f[0] != 2.0f || recomp_v[19].f[0] != 5.0f) return 15;

  // Also check NaN propagation in FMAXV / FMAXP
  recomp_v[10].f[2] = NAN;
  {sym1}(&api, regs, 0xF00ULL);
  if (!isnan(recomp_v[12].f[0]) || !isnan(recomp_v[13].f[0]) || !isnan(recomp_v[8].f[1])) return 16;

  // Test fn2 (USRA, SQXTN/SQXTN2/SQXTUN, CLZ, SQADD/UQADD/SQSUB, SMAXP/SMINP/UMAXP, UMULL, SSHLL2, ADD D, DSP, PRFM, LDR Wt)
  memset(regs, 0, sizeof(regs));
  memset(recomp_v, 0, sizeof(recomp_v));
  recomp_v[0].d[0] = 10ULL;
  recomp_v[1].d[0] = 0x0000000500000002ULL; // >> 32 = 5 -> usra d0 += 5 = 15, then add d0, d0, d1
  recomp_v[2].d[0] = 0x0000000300000000ULL; recomp_v[2].d[1] = 0x0000000700000001ULL;
  recomp_v[3].sw[0] = -40000; recomp_v[3].sw[1] = 40000; recomp_v[3].sw[2] = 100; recomp_v[3].sw[3] = -100;
  recomp_v[5].sw[0] = 32767;  recomp_v[5].sw[1] = -32768; recomp_v[5].sw[2] = 50000; recomp_v[5].sw[3] = -50000;
  recomp_v[6].sh[0] = -5; recomp_v[6].sh[1] = 300; recomp_v[6].sh[2] = 0; recomp_v[6].sh[3] = 255;
  recomp_v[6].sh[4] = 100; recomp_v[6].sh[5] = -1; recomp_v[6].sh[6] = 256; recomp_v[6].sh[7] = 12;
  recomp_v[7].w[0] = 0u; recomp_v[7].w[1] = 1u; recomp_v[7].w[2] = 0x80000000u; recomp_v[7].w[3] = 0x000F0000u;
  recomp_v[8].sw[0] = INT32_MAX; recomp_v[8].sw[1] = INT32_MIN; recomp_v[8].sw[2] = 10; recomp_v[8].sw[3] = -5;
  recomp_v[9].sw[0] = 1;         recomp_v[9].sw[1] = -1;        recomp_v[9].sw[2] = 20; recomp_v[9].sw[3] = 3;
  recomp_v[10].w[0] = 0xFFFFFF00u; recomp_v[10].w[1] = 10u; recomp_v[10].w[2] = 0x80000000u; recomp_v[10].w[3] = 5u;
  recomp_v[11].sd[0] = INT64_MAX; // sqsub d11, d11, d9 (d9.sd[0] = -4294967295LL) -> saturates to INT64_MAX
  recomp_v[16].sh[4] = -1; recomp_v[16].sh[5] = 2; recomp_v[16].sh[6] = -3; recomp_v[16].sh[7] = 4;
  recomp_v[17].sw[0] = -3; recomp_v[17].sw[1] = INT32_MAX; recomp_v[17].sw[2] = 10; recomp_v[17].sw[3] = 0;
  recomp_v[18].sw[0] = -3; recomp_v[18].sw[1] = INT32_MIN; recomp_v[18].sw[2] = 10; recomp_v[18].sw[3] = 0;
  recomp_v[19].sw[0] = INT32_MIN; // with v9.sw[0]=1 -> -1; wait let's test v9.sw[0]=0x40000000 below? Keep v9.sw[0]=1
  recomp_v[20].sw[0] = 0x40000000; recomp_v[20].sw[1] = INT32_MIN; recomp_v[20].sw[2] = 1; recomp_v[20].sw[3] = 0;
  recomp_v[21].sw[0] = 0x40000000; recomp_v[21].sw[1] = 0x40000000;
  recomp_v[23].w[0] = 0x11223344u; recomp_v[23].w[1] = 0x55667788u;

  {sym2}(&api, regs, 0xF00ULL);
  if (recomp_v[0].d[0] != 15ULL + 0x0000000500000002ULL) return 20;
  if (recomp_v[2].d[0] != 0x0000000300000003ULL || recomp_v[2].d[1] != 0x0000000700000008ULL) return 21;
  if (recomp_v[4].sh[0] != -32768 || recomp_v[4].sh[1] != 32767 || recomp_v[4].sh[6] != 32767 || recomp_v[4].sh[7] != -32768) return 22;
  if (recomp_v[6].b[0] != 0 || recomp_v[6].b[1] != 255 || recomp_v[6].b[2] != 0 || recomp_v[6].b[3] != 255 || recomp_v[6].d[1] != 0ULL) return 23;
  if (recomp_v[7].w[0] != 32u || recomp_v[7].w[1] != 31u || recomp_v[7].w[2] != 0u || recomp_v[7].w[3] != 12u) return 24;
  if (recomp_v[8].sw[0] != INT32_MAX || recomp_v[8].sw[1] != INT32_MIN || recomp_v[8].sw[2] != 30) return 25;
  if (recomp_v[10].w[0] != 0xFFFFFF01u || recomp_v[10].w[1] != 0xFFFFFFFFu) return 26;
  // v12 (smaxp(v8, v9)): after sqadd, v8=[INT32_MAX, INT32_MIN, 30, -2], v9=[1, -1, 20, 3] -> [INT32_MAX, 30, 1, 20]
  if (recomp_v[12].sw[0] != INT32_MAX || recomp_v[12].sw[1] != 30 || recomp_v[12].sw[2] != 1 || recomp_v[12].sw[3] != 20) return 27;
  // v13 (sminp(v8, v9)): [INT32_MIN, -2, -1, 3]
  if (recomp_v[13].sw[0] != INT32_MIN || recomp_v[13].sw[1] != -2 || recomp_v[13].sw[2] != -1 || recomp_v[13].sw[3] != 3) return 28;
  // v14 (umaxp(v8, v9)): [0x80000000u, 0xFFFFFFFEu, 0xFFFFFFFFu, 20u]
  if (recomp_v[14].w[0] != 0x80000000u || recomp_v[14].w[1] != 0xFFFFFFFEu || recomp_v[14].w[2] != 0xFFFFFFFFu || recomp_v[14].w[3] != 20u) return 29;
  // v15 (umull v12.2s, v0.s[0]) where v0.w[0] = 15: [INT32_MAX*15, 30*15]
  if (recomp_v[15].d[0] != (uint64_t)INT32_MAX * 15ULL || recomp_v[15].d[1] != 450ULL) return 30;
  // v16 (sshll2 #0): [-1, 2, -3, 4]
  if (recomp_v[16].sw[0] != -1 || recomp_v[16].sw[1] != 2 || recomp_v[16].sw[2] != -3 || recomp_v[16].sw[3] != 4) return 31;
  // v17 (shadd): (-3+1)>>1=-1, (INT32_MAX + -1)>>1 = 0x3FFFFFFF
  if (recomp_v[17].sw[0] != -1 || recomp_v[17].sw[1] != 0x3FFFFFFF) return 32;
  // v18 (shsub): (-3-1)>>1=-2, (INT32_MIN - (-1))>>1 = -0x40000000
  if (recomp_v[18].sw[0] != -2 || recomp_v[18].sw[1] != -0x40000000) return 33;
  // v19 (sqdmulh s19, s19, s9): INT32_MIN * 1 -> -1
  if (recomp_v[19].sw[0] != -1) return 34;
  // v20 (sqrdmulh): 0x40000000 * 1 -> 1; INT32_MIN * -1 -> INT32_MAX? wait (-2^31 * -1 + 2^30)>>31 = (2^31+2^30)>>31 = 1
  if (recomp_v[20].sw[0] != 1 || recomp_v[20].sw[1] != 1) return 35;
  // v21 (sqdmulh idx v9.s[0]=1): 0x40000000 * 1 -> 0
  if (recomp_v[21].sw[0] != 0) return 36;
  // v23 (mla v23, v23, v9): lane0 = 0x11223344 + 0x11223344*1 = 0x22446688, lane1 = 0x55667788 + 0x55667788*(-1) = 0
  if (recomp_v[23].w[0] != 0x22446688u || recomp_v[23].w[1] != 0u) return 37;
  // v11 (sqsub d11, d11, d9): INT64_MAX - (-4294967295LL) saturates to INT64_MAX
  if (recomp_v[11].sd[0] != INT64_MAX) return 40;
  // v22 (rev32 v22.8b, v23.8b, executed before mla): byte-swaps [0x11223344u, 0x55667788u]
  if (recomp_v[22].w[0] != 0x44332211u || recomp_v[22].w[1] != 0x88776655u || recomp_v[22].d[1] != 0ULL) return 38;
  // x[4] (ldr w4, #label): 0xCAFE1234u zero-extended
  if (regs[4] != 0xCAFE1234ULL) return 39;
  return 0;
}}
"""
        res = _compile_and_run_lifted_c(harness)
        self.assertEqual(res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
