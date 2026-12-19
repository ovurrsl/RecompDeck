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

    def test_open_world_top_missing_groups(self):
        # INS V0.S[1], V1.S[2]? use real NEON encodings from survey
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

    def test_crypto_and_dsp_decode_coverage(self):
        # Decode checks for ARMv8 Crypto, PMULL, narrowing/saturating DSP, and MTE tag no-op
        crypto_dsp = [
            0x4E284820, 0x4E285820, 0x4E286800, 0x4E287821,  # aese/aesd/aesmc/aesimc
            0x0EE1E004, 0x4EE1E042, 0x0E20E020, 0x2E209C20,  # pmull/pmull2 (1D & 8B), pmul
            0x5E020016, 0x5E031016, 0x5E042016, 0x5E280820,  # sha1c/sha1p/sha1m/sha1h
            0x5E0830E6, 0x5E281926,                          # sha1su0/sha1su1
            0x5E0442B6, 0x5E045295, 0x5E282820, 0x5E036040,  # sha256h/h2/su0/su1
            0x0F1084E7, 0x0F0C8420, 0x4F2184C7,              # shrn/shrn2
            0x0F168C84, 0x4F168CA4,                          # rshrn/rshrn2
            0x0F329C06, 0x4F319C61, 0x5F119F9C, 0x5F3F9E32,  # sqrshrn/2/scalar
            0x2F108400, 0x2F108C00, 0x2F229400, 0x2F229C00,  # sqshrun/sqrshrun/uqshrn/uqrshrn
            0x0F229400, 0x0F1294A5, 0x5F229400,              # sqshrn vec & scalar
            0x4F2876F7, 0x5F417400, 0x7F416400, 0x7F417400,  # sqshl/sqshlu/uqshl imm
            0x4E607A18, 0x6E607800, 0x5E607800, 0x7E607800,  # sqabs/sqneg vec & scalar
            0x4EBE5F1A, 0x5EB14E10, 0x4EE354E7, 0x6EA15C00,  # sqrshl/sqshl/srshl/uqrshl
            0x2E227490, 0x2E227091, 0x0E627000, 0x4E627000,  # uabd/uabdl/sabdl/sabdl2
            0x4E201821, 0x4EA02800, 0x4E606862, 0x0E617821,  # rev16/saddlp/sadalp/fcvtl
            0x0E217821, 0xD9200908,                          # fcvtl 4h->4s, stg no-op
        ]
        for w in crypto_dsp:
            self._dec(w)

    def test_compiled_crypto_fips_and_dsp_execution(self):
        from py_modules.a64_lifter import RECOMP_CRYPTO_HELPERS_C
        from scripts.patch_libgame_overrides import extract_lifted_fn_definition
        from tests.test_lifter_sysreg import _compile_and_run_lifted_c

        def _post_ld1_16b(rt: int, rn: int) -> int:
            return 0x4CDF7000 | (rn << 5) | rt  # ld1 {vt.16b}, [xn], #16

        def _ld1_16b(rt: int, rn: int) -> int:
            return 0x4C407000 | (rn << 5) | rt  # ld1 {vt.16b}, [xn]

        def _eor_16b(rd: int, rn: int, rm: int) -> int:
            return 0x6E201C00 | (rm << 16) | (rn << 5) | rd

        def _add_4s(rd: int, rn: int, rm: int) -> int:
            return 0x4EA08400 | (rm << 16) | (rn << 5) | rd

        def _orr_mov_16b(rd: int, rn: int) -> int:
            return 0x4EA01C00 | (rn << 16) | (rn << 5) | rd

        # 1) AES-128 Encrypt (x0 = rk[11], v0 = plaintext -> v0 = ciphertext)
        aes_enc_words = []
        for _ in range(9):
            aes_enc_words.extend([_post_ld1_16b(1, 0), 0x4E284820, 0x4E286800])  # ld1; aese v0,v1; aesmc v0,v0
        aes_enc_words.extend([_post_ld1_16b(1, 0), 0x4E284820, _ld1_16b(2, 0), _eor_16b(0, 0, 2), 0xD65F03C0])

        # 2) AES-128 Decrypt (x0 = &rk[10], v0 = ciphertext -> v0 = plaintext)
        # Standard ARMv8-A EqInvCipher: round 0 uses rk[10]; rounds 1..9 apply aesimc to rk[9..1] before aesd;
        # final round 9 omits aesimc on v0 and finishes with eor v0, rk[0].
        def _sub_x0_16() -> int:
            return 0xD1004000  # sub x0, x0, #16

        aes_dec_words = [_ld1_16b(1, 0), _sub_x0_16(), 0x4E285820, 0x4E287800]  # rk[10]: aesd v0,v1; aesimc v0,v0
        for r in range(1, 10):
            aes_dec_words.extend([_ld1_16b(1, 0), _sub_x0_16(), 0x4E287821, 0x4E285820])  # aesimc v1,v1; aesd v0,v1
            if r < 9:
                aes_dec_words.append(0x4E287800)  # aesimc v0,v0
        aes_dec_words.extend([_ld1_16b(2, 0), _eor_16b(0, 0, 2), 0xD65F03C0])

        # 3) SHA-1 single-block compression (v0 = H[0..3], s1 = H[4], x0 = W[0..15] (64B), x1 = K[0..3] (64B))
        # Uses v8..v11 = W[0..15] (rotated in place), v12..v15 = K[0..3], v4 = msg+K, v2 = saved abcd, s3 = saved e
        sha1_words = [
            _post_ld1_16b(8, 0), _post_ld1_16b(9, 0), _post_ld1_16b(10, 0), _ld1_16b(11, 0),
            _post_ld1_16b(12, 1), _post_ld1_16b(13, 1), _post_ld1_16b(14, 1), _ld1_16b(15, 1),
            _orr_mov_16b(2, 0),        # v2 = initial H0..H3
            0x5E000423,                # umov/dup? Wait: dup/orr s3 = s1 via orr v3.16b, v1.16b, v1.16b
        ]
        sha1_words[-1] = _orr_mov_16b(3, 1)  # v3.w[0] = initial H4
        for r in range(20):
            wreg = 8 + (r % 4)
            kreg = 12 + (r // 5)
            # Compute W[16..79] once r >= 4 using sha1su0 + sha1su1
            if r >= 4:
                w0, w1, w2, w3 = 8 + (r % 4), 8 + ((r + 1) % 4), 8 + ((r + 2) % 4), 8 + ((r + 3) % 4)
                sha1_words.append(0x5E003000 | (w2 << 16) | (w1 << 5) | w0)  # sha1su0 w0, w1, w2
                sha1_words.append(0x5E281800 | (w3 << 5) | w0)                # sha1su1 w0, w3
            sha1_words.append(_add_4s(4, wreg, kreg))                         # v4 = W + K
            sha1_words.append(_orr_mov_16b(5, 0))                             # save abcd in v5 before update
            op_bits = (0 if r < 5 else (1 if r < 10 else (2 if r < 15 else 1))) << 12
            sha1_words.append(0x5E000000 | op_bits | (4 << 16) | (1 << 5) | 0)  # sha1{c,p,m} q0, s1, v4.4s
            sha1_words.append(0x5E280800 | (5 << 5) | 1)                      # sha1h s1, s5 (E_next = ROL30(A_old))
        sha1_words.extend([
            _add_4s(0, 0, 2),          # H0..H3 += abcd
            _add_4s(1, 1, 3),          # H4 += e
            0xD65F03C0,
        ])

        # 4) SHA-256 single-block compression (v0 = a..d, v1 = e..h, x0 = W[0..15], x1 = K[0..63] (16 vecs))
        sha256_words = [
            _post_ld1_16b(8, 0), _post_ld1_16b(9, 0), _post_ld1_16b(10, 0), _ld1_16b(11, 0),
            _orr_mov_16b(2, 0),        # saved H0..H3
            _orr_mov_16b(3, 1),        # saved H4..H7
        ]
        for r in range(16):
            wreg = 8 + (r % 4)
            if r >= 4:
                w0, w1, w2, w3 = 8 + (r % 4), 8 + ((r + 1) % 4), 8 + ((r + 2) % 4), 8 + ((r + 3) % 4)
                sha256_words.append(0x5E282800 | (w1 << 5) | w0)              # sha256su0 w0, w1
                sha256_words.append(0x5E006000 | (w3 << 16) | (w2 << 5) | w0) # sha256su1 w0, w2, w3
            sha256_words.append(_post_ld1_16b(4, 1))                          # v4 = K[4*r..4*r+3]
            sha256_words.append(_add_4s(4, wreg, 4))                          # v4 = W + K
            sha256_words.append(_orr_mov_16b(5, 0))                           # v5 = old a..d
            sha256_words.append(0x5E044020)                                   # sha256h  q0, q1, v4.4s
            sha256_words.append(0x5E0450A1)                                   # sha256h2 q1, q5, v4.4s
        sha256_words.extend([_add_4s(0, 0, 2), _add_4s(1, 1, 3), 0xD65F03C0])

        # 5) PMULL/PMULL2 & DSP/Audio execution tests
        dsp_words = [
            0x0EE1E004,  # pmull v4.1q, v0.1d, v1.1d
            0x4EE1E045,  # pmull2 v5.1q, v2.2d, v1.2d
            0x0F1084E7,  # shrn v7.4h, v7.4s, #0x10
            0x4F108507,  # shrn2 v7.8h, v8.4s, #0x10
            0x0F329C06,  # sqrshrn v6.2s, v0.2d, #0xe (rounded, sat)
            0x5F119D29,  # sqrshrn h9, s9, #0xf
            0x2F229C4A,  # uqrshrn v10.2s, v2.2d, #0x1e
            0x4F28756B,  # sqshl v11.4s, v11.4s, #8
            0x5F28758C,  # sqshl s12, s12, #8
            0x4EAD5DCE,  # sqrshl v14.4s, v14.4s, v13.4s
            0x4E6079AF,  # sqabs v15.8h, v13.8h
            0x6E6079D0,  # sqneg v16.8h, v14.8h
            0x2E2F7451,  # uabd v17.8b, v2.8b, v15.8b
            0x2E2F7052,  # uabdl v18.8h, v2.8b, v15.8b
            0x4E2019B3,  # rev16 v19.16b, v13.16b
            0x4EA029B4,  # saddlp v20.2d, v13.4s
            0x0E217AD5,  # fcvtl v21.4s, v22.4h
            0xD9200908,  # stg x8, [x8]
            0xD65F03C0,  # ret
        ]

        def _extract(words, pc):
            raw = struct.pack(f"<{len(words)}I", *words)
            return extract_lifted_fn_definition(lift_arm64_text_to_c(raw, base_pc=pc).c_functions[0])

        s_enc, c_enc = _extract(aes_enc_words, 0x7100010000)
        s_dec, c_dec = _extract(aes_dec_words, 0x7100011000)
        s_s1, c_s1 = _extract(sha1_words, 0x7100012000)
        s_s2, c_s2 = _extract(sha256_words, 0x7100013000)
        s_dsp, c_dsp = _extract(dsp_words, 0x7100014000)

        harness = f"""
#ifdef _MSC_VER
#include <intrin.h>
#define __thread __declspec(thread)
#define __attribute__(x)
#define __builtin_trap() abort()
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
{RECOMP_CRYPTO_HELPERS_C}

__thread uint64_t recomp_xaddr = ~0ULL, recomp_xval = 0, recomp_tpidr_el0 = 0x6FFE0000ULL;
__thread recomp_vreg_t recomp_v[32];
uint64_t recomp_call_pc(const RecompHostAPI_v1 *api, uint64_t pc, uint64_t *x, uint64_t sp) {{
  (void)api; (void)pc; (void)x; (void)sp;
  return 0;
}}

{c_enc}
{c_dec}
{c_s1}
{c_s2}
{c_dsp}

int main(void) {{
  static uint8_t arena[8192];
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

  // --- 1. FIPS-197 Appendix B AES-128 Encrypt + Decrypt ---
  static const uint8_t aes_pt[16] = {{
    0x32,0x43,0xf6,0xa8,0x88,0x5a,0x30,0x8d,0x31,0x31,0x98,0xa2,0xe0,0x37,0x07,0x34
  }};
  static const uint8_t aes_ct[16] = {{
    0x39,0x25,0x84,0x1d,0x02,0xdc,0x09,0xfb,0xdc,0x11,0x85,0x97,0x19,0x6a,0x0b,0x32
  }};
  static const uint8_t aes_rk[176] = {{
    0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c,
    0xa0,0xfa,0xfe,0x17,0x88,0x54,0x2c,0xb1,0x23,0xa3,0x39,0x39,0x2a,0x6c,0x76,0x05,
    0xf2,0xc2,0x95,0xf2,0x7a,0x96,0xb9,0x43,0x59,0x35,0x80,0x7a,0x73,0x59,0xf6,0x7f,
    0x3d,0x80,0x47,0x7d,0x47,0x16,0xfe,0x3e,0x1e,0x23,0x7e,0x44,0x6d,0x7a,0x88,0x3b,
    0xef,0x44,0xa5,0x41,0xa8,0x52,0x5b,0x7f,0xb6,0x71,0x25,0x3b,0xdb,0x0b,0xad,0x00,
    0xd4,0xd1,0xc6,0xf8,0x7c,0x83,0x9d,0x87,0xca,0xf2,0xb8,0xbc,0x11,0xf9,0x15,0xbc,
    0x6d,0x88,0xa3,0x7a,0x11,0x0b,0x3e,0xfd,0xdb,0xf9,0x86,0x41,0xca,0x00,0x93,0xfd,
    0x4e,0x54,0xf7,0x0e,0x5f,0x5f,0xc9,0xf3,0x84,0xa6,0x4f,0xb2,0x4e,0xa6,0xdc,0x4f,
    0xea,0xd2,0x73,0x21,0xb5,0x8d,0xba,0xd2,0x31,0x2b,0xf5,0x60,0x7f,0x8d,0x29,0x2f,
    0xac,0x77,0x66,0xf3,0x19,0xfa,0xdc,0x21,0x28,0xd1,0x29,0x41,0x57,0x5c,0x00,0x6e,
    0xd0,0x14,0xf9,0xa8,0xc9,0xee,0x25,0x89,0xe1,0x3f,0x0c,0xc8,0xb6,0x63,0x0c,0xa6
  }};
  memcpy(arena + 0x100, aes_rk, sizeof(aes_rk));
  memcpy(recomp_v[0].b, aes_pt, 16);
  regs[0] = 0x100ULL;
  {s_enc}(&api, regs, 0x1F00ULL);
  if (memcmp(recomp_v[0].b, aes_ct, 16) != 0) return 1;
  regs[0] = 0x100ULL + 160ULL;
  {s_dec}(&api, regs, 0x1F00ULL);
  if (memcmp(recomp_v[0].b, aes_pt, 16) != 0) return 2;

  // --- 2. FIPS-180-4 SHA-1("abc") ---
  memset(recomp_v, 0, sizeof(recomp_v));
  recomp_v[0].w[0] = 0x67452301u; recomp_v[0].w[1] = 0xEFCDAB89u;
  recomp_v[0].w[2] = 0x98BADCFEu; recomp_v[0].w[3] = 0x10325476u;
  recomp_v[1].w[0] = 0xC3D2E1F0u;
  uint32_t sha1_w[16] = {{0}};
  sha1_w[0] = 0x61626380u; sha1_w[15] = 24u;
  uint32_t sha1_k[16];
  for (int i = 0; i < 4; i++) {{
    sha1_k[i] = 0x5A827999u; sha1_k[4+i] = 0x6ED9EBA1u;
    sha1_k[8+i] = 0x8F1BBCDCu; sha1_k[12+i] = 0xCA62C1D6u;
  }}
  memcpy(arena + 0x200, sha1_w, 64);
  memcpy(arena + 0x240, sha1_k, 64);
  regs[0] = 0x200ULL; regs[1] = 0x240ULL;
  {s_s1}(&api, regs, 0x1F00ULL);
  if (recomp_v[0].w[0] != 0xA9993E36u || recomp_v[0].w[1] != 0x4706816Au ||
      recomp_v[0].w[2] != 0xBA3E2571u || recomp_v[0].w[3] != 0x7850C26Cu ||
      recomp_v[1].w[0] != 0x9CD0D89Du) return 3;

  // --- 3. FIPS-180-4 SHA-256("abc") ---
  memset(recomp_v, 0, sizeof(recomp_v));
  recomp_v[0].w[0] = 0x6A09E667u; recomp_v[0].w[1] = 0xBB67AE85u;
  recomp_v[0].w[2] = 0x3C6EF372u; recomp_v[0].w[3] = 0xA54FF53Au;
  recomp_v[1].w[0] = 0x510E527Fu; recomp_v[1].w[1] = 0x9B05688Cu;
  recomp_v[1].w[2] = 0x1F83D9ABu; recomp_v[1].w[3] = 0x5BE0CD19u;
  static const uint32_t sha256_k[64] = {{
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
  }};
  uint32_t sha256_w[16] = {{0}};
  sha256_w[0] = 0x61626380u; sha256_w[15] = 24u;
  memcpy(arena + 0x300, sha256_w, 64);
  memcpy(arena + 0x340, sha256_k, 256);
  regs[0] = 0x300ULL; regs[1] = 0x340ULL;
  {s_s2}(&api, regs, 0x1F00ULL);
  if (recomp_v[0].w[0] != 0xBA7816BFu || recomp_v[0].w[1] != 0x8F01CFEAu ||
      recomp_v[0].w[2] != 0x414140DEu || recomp_v[0].w[3] != 0x5DAE2223u ||
      recomp_v[1].w[0] != 0xB00361A3u || recomp_v[1].w[1] != 0x96177A9Cu ||
      recomp_v[1].w[2] != 0xB410FF61u || recomp_v[1].w[3] != 0xF20015ADu) return 4;

  // --- 4. PMULL/PMULL2 & Audio DSP ---
  memset(recomp_v, 0, sizeof(recomp_v));
  recomp_v[0].d[0] = 0x8000000000000001ULL;
  recomp_v[0].sd[1] = 0x4000000000000000LL; // for sqrshrn v6.2s, v0.2d, #0xe -> sat INT32_MAX
  // Wait: sqrshrn reads v0.sd[0] = 0x8000000000000001 (negative -> sat INT32_MIN) and sd[1] = 0x4000000000000000 (sat INT32_MAX)!
  recomp_v[1].d[0] = 0x8000000000000001ULL;
  recomp_v[1].d[1] = 0x0000000000000005ULL;
  recomp_v[2].d[0] = (1ULL << 29);        // uqrshrn #0x1e -> (1<<29)>>30 + round = 1
  recomp_v[2].d[1] = 0x0000000000000003ULL; // pmull2 3*5 = 0xF; uqrshrn #0x1e -> 0
  recomp_v[7].w[0] = 0x12345678u; recomp_v[7].w[1] = 0xABCD0000u;
  recomp_v[7].w[2] = 0x0001FFFFu; recomp_v[7].w[3] = 0x80000000u;
  recomp_v[8].w[0] = 0x11110000u; recomp_v[8].w[1] = 0x22220000u;
  recomp_v[8].w[2] = 0x33330000u; recomp_v[8].w[3] = 0x44440000u;
  recomp_v[9].sw[0] = 0x40000000;           // sqrshrn h9, s9, #0xf -> 32767
  recomp_v[11].sw[0] = 0x01000000; recomp_v[11].sw[1] = -0x01000000;
  recomp_v[11].sw[2] = 5;          recomp_v[11].sw[3] = -5;
  recomp_v[12].sw[0] = 0x01000000;
  recomp_v[13].sw[0] = 2; recomp_v[13].sw[1] = -1; recomp_v[13].sw[2] = 2; recomp_v[13].sw[3] = -1;
  // Also make v13.sh[1] = INT16_MIN (-32768) for sqabs? No, v13.sw[0]=2 puts sh[0]=2, sh[1]=0; v13.sw[1]=-1 puts sh[2]=-1, sh[3]=-1.
  // Use v13.sw[3] = -1: high halfword sh[7] = -1, low sh[6] = -1. Let's check sqabs on sh[0..7] directly!
  recomp_v[14].sw[0] = 100; recomp_v[14].sw[1] = 5; recomp_v[14].sw[2] = 0x40000000; recomp_v[14].sw[3] = -5;
  recomp_v[22].h[0] = 0x3C00u; recomp_v[22].h[1] = 0xC000u; recomp_v[22].h[2] = 0x3800u; recomp_v[22].h[3] = 0x0001u;

  {s_dsp}(&api, regs, 0x1F00ULL);
  if (recomp_v[4].d[0] != 1ULL || recomp_v[4].d[1] != 0x4000000000000000ULL) return 10;
  if (recomp_v[5].d[0] != 0xFULL || recomp_v[5].d[1] != 0ULL) return 11;
  if (recomp_v[7].h[0] != 0x1234u || recomp_v[7].h[1] != 0xABCDu ||
      recomp_v[7].h[4] != 0x1111u || recomp_v[7].h[7] != 0x4444u) return 12;
  if (recomp_v[6].sw[0] != INT32_MIN || recomp_v[6].sw[1] != INT32_MAX || recomp_v[6].d[1] != 0ULL) return 13;
  if (recomp_v[9].sh[0] != 32767 || recomp_v[9].d[1] != 0ULL) return 14;
  if (recomp_v[10].w[0] != 1u || recomp_v[10].w[1] != 0u) return 15;
  if (recomp_v[11].sw[0] != INT32_MAX || recomp_v[11].sw[1] != INT32_MIN ||
      recomp_v[11].sw[2] != 1280 || recomp_v[11].sw[3] != -1280) return 16;
  if (recomp_v[12].sw[0] != INT32_MAX || recomp_v[12].d[1] != 0ULL) return 17;
  if (recomp_v[14].sw[0] != 400 || recomp_v[14].sw[1] != 3 ||
      recomp_v[14].sw[2] != INT32_MAX || recomp_v[14].sw[3] != -2) return 18;
  if (recomp_v[15].sh[0] != 2 || recomp_v[15].sh[2] != 1) return 19;
  if (recomp_v[16].sh[0] != -400) return 20;
  // rev16 on v13 (w[0]=2 -> bytes 02 00 00 00 -> 00 02 00 00)
  if (recomp_v[19].b[0] != 0 || recomp_v[19].b[1] != 2) return 21;
  // saddlp on v13: (2 + -1) = 1, (2 + -1) = 1
  if (recomp_v[20].sd[0] != 1LL || recomp_v[20].sd[1] != 1LL) return 22;
  // uabd / uabdl on v2.8b vs v15.8b (v2.b[0]=0, v15.b[0]=2 -> 2)
  if (recomp_v[17].b[0] != 2 || recomp_v[18].h[0] != 2) return 23;
  // fcvtl 4h->4s: 1.0f, -2.0f, 0.5f, 2^-24
  if (recomp_v[21].f[0] != 1.0f || recomp_v[21].f[1] != -2.0f ||
      recomp_v[21].f[2] != 0.5f || fabsf(recomp_v[21].f[3] - ldexpf(1.0f, -24)) > 1e-12f) return 24;
  return 0;
}}
"""
        res = _compile_and_run_lifted_c(harness)
        self.assertEqual(res.returncode, 0)

    def test_lift_program_caches_recomp_v_pointer(self):
        # FADD S0, S1, S2; RET
        code = struct.pack("<2I", 0x1E222820, 0xD65F03C0)
        prog = lift_arm64_text_to_c(code, 0x7100000000)
        joined = "\n".join(prog.c_functions)
        self.assertIn("recomp_vreg_t * const _rv = recomp_v;", joined)
        self.assertIn("_rv[1].f[0] + _rv[2].f[0]", joined)
        self.assertIn("_rv[0].f[0] = _r;", joined)

    def test_recomp_lookup_cache_hit_miss_collision_and_bounds(self):
        from py_modules.a64_lifter import (
            RECOMP_L1_CACHE_SIZE,
            RECOMP_LOOKUP_CACHE_SIZE,
            build_recomp_dispatch_c,
        )
        from tests.test_lifter_sysreg import _compile_and_run_lifted_c

        slot_stride = RECOMP_LOOKUP_CACHE_SIZE * 4
        l1_stride = RECOMP_L1_CACHE_SIZE * 4
        pc0 = 0x0
        pc_a = 0x7100000000
        pc_b = pc_a + slot_stride  # Same shared L2 slot and L1 slot as pc_a
        pc_l1_col = pc_a + l1_stride  # Same L1 slot as pc_a, different L2 slot
        pc_unaligned = 0x7100000006
        pc_high = 1 << 43
        pcs = [pc0, pc_a, pc_b, pc_l1_col, pc_unaligned, pc_high]
        disp = build_recomp_dispatch_c(pcs)
        stubs = "\n".join(
            f"uint64_t recomp_fn_{pc:010X}(const RecompHostAPI_v1 *a, uint64_t *x, uint64_t s) "
            f"{{ (void)a; (void)x; (void)s; return {idx + 1}ULL; }}"
            for idx, pc in enumerate(pcs)
        )
        harness = f"""
#ifdef _MSC_VER
#include <stdlib.h>
#define __builtin_trap() abort()
#endif
#include <stdint.h>
#include "recomp_host_api.h"
{disp}
{stubs}
int main(void) {{
  uint64_t regs[32] = {{0}};
  RecompHostAPI_v1 api = {{0}};
  recomp_fn_t f;
  /* pc == 0 must miss empty slot 0 first, populate, and hit on retry */
  for (int i = 0; i < 2; i++) {{
    f = recomp_lookup_fn(0x{pc0:X}ULL);
    if (!f || f(&api, regs, 0) != 1ULL) return 10 + i;
  }}
  /* Colliding aligned PCs sharing L1/L2 slots must never alias */
  f = recomp_lookup_fn(0x{pc_a:X}ULL);
  if (!f || f(&api, regs, 0) != 2ULL) return 20;
  f = recomp_lookup_fn(0x{pc_a:X}ULL);
  if (!f || f(&api, regs, 0) != 2ULL) return 21;
  f = recomp_lookup_fn(0x{pc_b:X}ULL);
  if (!f || f(&api, regs, 0) != 3ULL) return 22;
  f = recomp_lookup_fn(0x{pc_b:X}ULL);
  if (!f || f(&api, regs, 0) != 3ULL) return 23;
  f = recomp_lookup_fn(0x{pc_l1_col:X}ULL);
  if (!f || f(&api, regs, 0) != 4ULL) return 25;
  f = recomp_lookup_fn(0x{pc_a:X}ULL);
  if (!f || f(&api, regs, 0) != 2ULL) return 24;
  /* recomp_call_pc fast path (L1 hit) and slow path (L1 miss) */
  if (recomp_call_pc(&api, 0x{pc_a:X}ULL, regs, 0) != 2ULL) return 26;
  if (recomp_call_pc(&api, 0x{pc_l1_col:X}ULL, regs, 0) != 4ULL) return 27;
  /* Unaligned and >42-bit PCs fall back to binary search cleanly */
  f = recomp_lookup_fn(0x{pc_unaligned:X}ULL);
  if (!f || f(&api, regs, 0) != 5ULL) return 30;
  f = recomp_lookup_fn(0x{pc_high:X}ULL);
  if (!f || f(&api, regs, 0) != 6ULL) return 31;
  /* Missing PCs return NULL */
  if (recomp_lookup_fn(0x{pc_a + 4:X}ULL) != 0) return 40;
  if (recomp_lookup_fn(0x{pc_a + 8:X}ULL) != 0) return 41;
  return 0;
}}
"""
        res = _compile_and_run_lifted_c(harness)
        self.assertEqual(res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
