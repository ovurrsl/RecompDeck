"""MRS/MSR system-register lifting (TPIDR/CNTVCT/NZCV) regression tests.

Live-boot evidence: sdk nn::os code reads TPIDRRO_EL0 to reach its TLS
struct; with MRS unhandled the register read as stale 0 and the runner
segfaulted dereferencing [0 + 0x1F8].  Words verified against sdk text.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py_modules"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from a64_lifter import (  # noqa: E402
    decode_a64_instruction,
    find_bitops_functions,
    find_crypto_dsp_functions,
    find_fpsimd_functions,
    find_jumptable_targets,
    find_tpidr_functions,
    lift_arm64_text_to_c,
)
from nsp_vfs import lz4_decompress_block  # noqa: E402
from patch_libgame_overrides import (  # noqa: E402
    build_redefine_syms_lines,
    build_shard_c_source,
    extract_lifted_fn_definition,
    find_target_pcs_for_module,
    parse_nm_defined_symbols,
    patch_override_trampolines,
    weaken_colliding_objects,
)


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


def _compile_and_run_lifted_c(c_src: str) -> subprocess.CompletedProcess:
    """Compile and execute a standalone C test harness using gcc/clang/zig or MSVC cl.exe."""
    repo_root = Path(__file__).resolve().parent.parent
    include_dir = repo_root / "native_runner" / "include"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td_path = Path(td)
        src_path = td_path / "test_harness.c"
        exe_path = td_path / ("test_harness.exe" if os.name == "nt" else "test_harness")
        src_path.write_text(c_src, encoding="utf-8")

        cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        zig = shutil.which("zig") or ("/home/deck/zig/zig" if Path("/home/deck/zig/zig").is_file() else None)
        if cc:
            subprocess.run([cc, "-std=c99", "-O2", f"-I{include_dir}", str(src_path), "-o", str(exe_path), "-lm"], check=True)
        elif zig:
            subprocess.run([zig, "cc", "-std=c99", "-O2", f"-I{include_dir}", str(src_path), "-o", str(exe_path), "-lm"], check=True)
        elif os.name == "nt":
            vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
            if not vswhere.is_file():
                raise unittest.SkipTest("No C compiler (gcc/clang/zig/MSVC) available")
            inst = subprocess.check_output(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
            ).strip()
            vcvars = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if not vcvars.is_file():
                raise unittest.SkipTest("MSVC vcvars64.bat not found")
            bat_path = td_path / "build.bat"
            obj_path = td_path / "test_harness.obj"
            bat_path.write_text(
                f'@echo off\r\ncall "{vcvars}" >nul\r\ncl.exe /nologo /O2 /I"{include_dir}" "{src_path}" /Fo:"{obj_path}" /Fe:"{exe_path}"\r\n',
                encoding="utf-8",
            )
            subprocess.run(["cmd.exe", "/c", str(bat_path)], cwd=str(td_path), check=True)
        else:
            raise unittest.SkipTest("No C compiler (gcc/clang/zig) available")

        return subprocess.run([str(exe_path)], check=True, capture_output=True, text=True)


def _build_sha1_arm64_insns() -> bytes:
    """Assemble ARM64 SHA-1 compression block function using EXTR (ROR #imm) and RORV."""
    # Inputs: X0 = guest W[80] u32 array, X1 = guest H[5] u32 array.
    words: list[int] = []
    labels: dict[str, int] = {}
    fixups: list[tuple[int, str, str, int]] = []  # (idx, kind, label, cond)

    def emit(w: int) -> None:
        words.append(w & 0xFFFFFFFF)

    def mark(name: str) -> None:
        labels[name] = len(words)

    def b_to(name: str) -> None:
        fixups.append((len(words), "b", name, 0))
        emit(0x14000000)

    def b_cond(cond: int, name: str) -> None:
        fixups.append((len(words), "bcond", name, cond))
        emit(0x54000000 | cond)

    def movz_w(rd: int, imm16: int, hw: int = 0) -> None:
        emit(0x52800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movk_w(rd: int, imm16: int, hw: int = 1) -> None:
        emit(0x72800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def mov_w(rd: int, rm: int) -> None:
        emit(0x2A0003E0 | (rm << 16) | rd)

    def add_w_imm(rd: int, rn: int, imm12: int) -> None:
        emit(0x11000000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd)

    def sub_w_imm(rd: int, rn: int, imm12: int) -> None:
        emit(0x51000000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd)

    def cmp_w_imm(rn: int, imm12: int) -> None:
        emit(0x7100001F | ((imm12 & 0xFFF) << 10) | (rn << 5))

    def add_w(rd: int, rn: int, rm: int) -> None:
        emit(0x0B000000 | (rm << 16) | (rn << 5) | rd)

    def and_w(rd: int, rn: int, rm: int) -> None:
        emit(0x0A000000 | (rm << 16) | (rn << 5) | rd)

    def bic_w(rd: int, rn: int, rm: int) -> None:
        emit(0x0A200000 | (rm << 16) | (rn << 5) | rd)

    def orr_w(rd: int, rn: int, rm: int) -> None:
        emit(0x2A000000 | (rm << 16) | (rn << 5) | rd)

    def eor_w(rd: int, rn: int, rm: int) -> None:
        emit(0x4A000000 | (rm << 16) | (rn << 5) | rd)

    def ror_w_imm(rd: int, rn: int, imms: int) -> None:
        emit(0x13800000 | (rn << 16) | (imms << 10) | (rn << 5) | rd)

    def rorv_w(rd: int, rn: int, rm: int) -> None:
        emit(0x1AC02C00 | (rm << 16) | (rn << 5) | rd)

    def ldr_w_uoff(rt: int, rn: int, idx: int) -> None:
        emit(0xB9400000 | (idx << 10) | (rn << 5) | rt)

    def str_w_uoff(rt: int, rn: int, idx: int) -> None:
        emit(0xB9000000 | (idx << 10) | (rn << 5) | rt)

    def ldr_w_idx(rt: int, rn: int, rm: int) -> None:
        emit(0xB8607800 | (rm << 16) | (rn << 5) | rt)

    def str_w_idx(rt: int, rn: int, rm: int) -> None:
        emit(0xB8207800 | (rm << 16) | (rn << 5) | rt)

    # 1. Expand W[16..79] using RORV (rotate right by 31 == rotl by 1)
    movz_w(16, 31)
    movz_w(7, 16)
    mark("loop_w")
    sub_w_imm(8, 7, 3)
    ldr_w_idx(9, 0, 8)
    sub_w_imm(8, 7, 8)
    ldr_w_idx(10, 0, 8)
    eor_w(9, 9, 10)
    sub_w_imm(8, 7, 14)
    ldr_w_idx(10, 0, 8)
    eor_w(9, 9, 10)
    sub_w_imm(8, 7, 16)
    ldr_w_idx(10, 0, 8)
    eor_w(9, 9, 10)
    rorv_w(9, 9, 16)
    str_w_idx(9, 0, 7)
    add_w_imm(7, 7, 1)
    cmp_w_imm(7, 80)
    b_cond(0xB, "loop_w")  # B.LT

    # 2. Load H[0..4] -> W2..W6 (a..e)
    for idx, reg in enumerate((2, 3, 4, 5, 6)):
        ldr_w_uoff(reg, 1, idx)

    # 3. 80 rounds using EXTR (ROR #27 and ROR #2)
    movz_w(7, 0)
    mark("loop_r")
    cmp_w_imm(7, 20)
    b_cond(0xA, "chk_40")  # B.GE
    and_w(9, 3, 4)
    bic_w(10, 5, 3)
    orr_w(9, 9, 10)
    movz_w(11, 0x7999)
    movk_w(11, 0x5A82, 1)
    b_to("do_step")

    mark("chk_40")
    cmp_w_imm(7, 40)
    b_cond(0xA, "chk_60")
    eor_w(9, 3, 4)
    eor_w(9, 9, 5)
    movz_w(11, 0xEBA1)
    movk_w(11, 0x6ED9, 1)
    b_to("do_step")

    mark("chk_60")
    cmp_w_imm(7, 60)
    b_cond(0xA, "do_80")
    and_w(9, 3, 4)
    and_w(10, 3, 5)
    orr_w(9, 9, 10)
    and_w(10, 4, 5)
    orr_w(9, 9, 10)
    movz_w(11, 0xBCDC)
    movk_w(11, 0x8F1B, 1)
    b_to("do_step")

    mark("do_80")
    eor_w(9, 3, 4)
    eor_w(9, 9, 5)
    movz_w(11, 0xC1D6)
    movk_w(11, 0xCA62, 1)

    mark("do_step")
    ror_w_imm(8, 2, 27)  # EXTR W8, W2, W2, #27 == ROTL32(a, 5)
    add_w(8, 8, 9)
    add_w(8, 8, 6)
    add_w(8, 8, 11)
    ldr_w_idx(12, 0, 7)
    add_w(8, 8, 12)
    mov_w(6, 5)
    mov_w(5, 4)
    ror_w_imm(4, 3, 2)   # EXTR W4, W3, W3, #2 == ROTL32(b, 30)
    mov_w(3, 2)
    mov_w(2, 8)
    add_w_imm(7, 7, 1)
    cmp_w_imm(7, 80)
    b_cond(0xB, "loop_r")

    # 4. Accumulate into H[0..4]
    for idx, reg in enumerate((2, 3, 4, 5, 6)):
        ldr_w_uoff(8, 1, idx)
        add_w(8, 8, reg)
        str_w_uoff(8, 1, idx)

    movz_w(0, 0)
    emit(0xD65F03C0)  # ret

    for idx, kind, label, cond in fixups:
        delta = labels[label] - idx
        if kind == "b":
            words[idx] = 0x14000000 | (delta & 0x03FFFFFF)
        else:
            words[idx] = 0x54000000 | ((delta & 0x7FFFF) << 5) | cond
    return struct.pack(f"<{len(words)}I", *words)


class BitopsExtrNeonTests(unittest.TestCase):
    def test_extr_32_and_64_bit_encodings(self):
        # 32-bit ROR W0, W1, #5 (EXTR W0, W1, W1, #5)
        out = dec(0x13811420)
        self.assertIn(">> 5)", out)
        self.assertIn("<< 27)", out)
        self.assertIn("(uint32_t)", out)

        # 64-bit ROR X0, X1, #13 (EXTR X0, X1, X1, #13)
        out64 = dec(0x93C13420)
        self.assertEqual(out64, "x[0] = ((x[1]) >> 13) | ((x[1]) << 51);")

        # 32-bit EXTR W2, W3, W4, #8 (Rm != Rn)
        out_mix32 = dec(0x13842062)
        self.assertIn("((uint32_t)x[4]) >> 8", out_mix32)
        self.assertIn("((uint32_t)x[3]) << 24", out_mix32)

        # 64-bit EXTR X2, X3, X4, #16 (Rm != Rn)
        out_mix64 = dec(0x93C44062)
        self.assertEqual(out_mix64, "x[2] = ((x[4]) >> 16) | ((x[3]) << 48);")

        # imms == 0 must copy Rm with zero shift UB
        self.assertEqual(dec(0x138700C5), "x[5] = (uint64_t)(uint32_t)x[7];")
        self.assertEqual(dec(0x93C700C5), "x[5] = x[7];")

        # Rd == 31 (XZR/WZR) is a no-op
        self.assertEqual(dec(0x93C2103F), "/* extr xzr */")

        # Invalid sf=0, imms=32 or N=1 must remain unhandled
        self.assertIn("unhandled a64", dec(0x13818020))
        self.assertIn("unhandled a64", dec(0x13C11420))

    def test_rorv_32_and_64_bit_encodings(self):
        out32 = dec(0x1AC22C20)  # ror w0, w1, w2
        self.assertIn("& 31u", out32)
        self.assertIn("32u - _sh", out32)
        self.assertIn("x[0] = (uint64_t)_res;", out32)

        out64 = dec(0x9AC22C20)  # ror x0, x1, x2
        self.assertIn("& 63u", out64)
        self.assertIn("64u - _sh", out64)
        self.assertIn("x[0] = _res;", out64)

        self.assertEqual(dec(0x1AC22C3F), "/* shiftv xzr */")

    def test_neon_cnt_and_addlv_encodings(self):
        cnt8 = dec(0x0E205820)   # cnt v0.8b, v1.8b
        self.assertIn("_i < 8", cnt8)
        self.assertIn("__builtin_popcount", cnt8)

        cnt16 = dec(0x4E205862)  # cnt v2.16b, v3.16b
        self.assertIn("_i < 16", cnt16)
        self.assertIn("recomp_v[3].b[_i]", cnt16)

        u8 = dec(0x2E303820)     # uaddlv h0, v1.8b
        self.assertIn("_i < 8", u8)
        self.assertIn("recomp_v[1].b[_i]", u8)
        self.assertIn("_t.h[0] = (uint16_t)_r;", u8)

        s8 = dec(0x0E303820)     # saddlv h0, v1.8b
        self.assertIn("(int64_t)recomp_v[1].sb[_i]", s8)
        self.assertIn("_t.h[0] = (uint16_t)_r;", s8)

        u16 = dec(0x6E703820)    # uaddlv s0, v1.8h
        self.assertIn("_i < 8", u16)
        self.assertIn("_t.w[0] = (uint32_t)_r;", u16)

        s32 = dec(0x4EB03820)    # saddlv d0, v1.4s
        self.assertIn("_i < 4", s32)
        self.assertIn("(int64_t)recomp_v[1].sw[_i]", s32)
        self.assertIn("_t.d[0] = (uint64_t)_r;", s32)

        # Invalid size=2, Q=0 (2S) must stay unhandled
        self.assertIn("unhandled a64", dec(0x2EB03820))

    def test_find_bitops_functions_and_patch_modes(self):
        base = 0x7200000000
        words = [
            0xD2800000, 0xD65F03C0,  # +0x00: plain mov; ret
            0x13811420, 0xD65F03C0,  # +0x08: extr/ror; ret
            0x9AC22C20, 0xD65F03C0,  # +0x10: rorv; ret
            0x0E205820, 0xD65F03C0,  # +0x18: cnt; ret
            0x2E303820, 0xD65F03C0,  # +0x20: uaddlv; ret
            0xD53BD068, 0xD65F03C0,  # +0x28: mrs tpidrro_el0; ret
        ]
        raw = b"".join(struct.pack("<I", w) for w in words)
        starts = [base + i * 8 for i in range(6)]
        self.assertEqual(
            find_bitops_functions(raw, base, starts),
            [base + 0x08, base + 0x10, base + 0x18, base + 0x20],
        )
        targets_bitops, _ = find_target_pcs_for_module(raw, base, b"", 0, starts, {"tpidr", "jumptable", "bitops"})
        self.assertEqual(
            targets_bitops,
            [base + 0x08, base + 0x10, base + 0x18, base + 0x20, base + 0x28],
        )
        targets_extr, _ = find_target_pcs_for_module(raw, base, b"", 0, starts, {"extr"})
        self.assertEqual(
            targets_extr,
            [base + 0x08, base + 0x10, base + 0x18, base + 0x20],
        )

    def test_find_fpsimd_functions_and_patch_modes(self):
        base = 0x7100C61B60
        words = [
            0xD2800000, 0xD65F03C0,  # +0x00: plain mov; ret (excluded)
            0x5E21D821, 0xD65F03C0,  # +0x08: scvtf s1, s1; ret
            0x7E21D800, 0xD65F03C0,  # +0x10: ucvtf s0, s0; ret
            0x5F821820, 0xD65F03C0,  # +0x18: fmla s0, s1, v2.s[2]; ret
            0x9A0D016F, 0xD65F03C0,  # +0x20: adc x15, x11, x13; ret
            0x4EA28C30, 0xD65F03C0,  # +0x28: cmtst v16.4s, v1.4s, v2.4s; ret
            0x0E612839, 0xD65F03C0,  # +0x30: xtn v25.4h, v1.4s; ret
            0x4C408804, 0xD65F03C0,  # +0x38: ld2 {v4.4s, v5.4s}, [x0]; ret
            0x4F07F41C, 0xD65F03C0,  # +0x40: fmov v28.4s, #-0.5; ret
            0x4D408020, 0xD65F03C0,  # +0x48: existing no-wb ld1 {v0.s}[2], [x1]; ret (excluded)
        ]
        raw = b"".join(struct.pack("<I", w) for w in words)
        starts = [base + i * 8 for i in range(10)]
        expected = [base + i * 8 for i in range(1, 9)]
        self.assertEqual(find_fpsimd_functions(raw, base, starts), expected)
        targets_fpsimd, _ = find_target_pcs_for_module(raw, base, b"", 0, starts, {"fpsimd"})
        self.assertEqual(targets_fpsimd, expected)
        targets_alias, _ = find_target_pcs_for_module(raw, base, b"", 0, starts, {"fp_simd"})
        self.assertEqual(targets_alias, expected)

    def test_find_fpsimd_functions_matches_tail_p0_p1_dsp_opcodes(self):
        base = 0x7100D00000
        new_ops = [
            0x6EA1D8C1,  # frsqrte v1.4s, v6.4s
            0x4EA1DA33,  # frecpe v19.4s, v17.4s
            0x0EA5FC83,  # frsqrts v3.2s, v4.2s, v5.2s
            0x5E22FC20,  # frecps s0, s1, s2
            0x2E22F421,  # fmaxp v1.2s, v1.2s, v2.2s
            0x7EB0F843,  # fminp s3, v2.2s
            0x6E30F843,  # fmaxv s3, v2.4s
            0x6EB0F843,  # fminv s3, v2.4s
            0x7E30D8A1,  # faddp s1, v5.2s
            0x6F60148F,  # usra v15.2d, v4.2d, #0x20
            0x6EA1D401,  # fabd v1.4s, v0.4s, v1.4s
            0x7EA0D580,  # fabd s0, s12, s0
            0x0E614801,  # sqxtn v1.4h, v0.4s
            0x2E204820,  # clz v0.8b, v1.8b
            0x6EA20C20,  # uqadd v0.4s, v1.4s, v2.4s
            0x4EA22C20,  # sqsub v0.4s, v1.4s, v2.4s
            0x4EA2A420,  # smaxp v0.4s, v1.4s, v2.4s
            0x2F82A020,  # umull v0.2d, v1.2s, v2.s[0]
            0x4F10A420,  # sshll2 v0.4s, v1.8h, #0
            0xF9802120,  # prfm pldl1keep, [x9, #0x40]
            0xF8811120,  # prfum pldl1keep, [x9, #0x11]
            0x180013C4,  # ldr w4, #label
            0x5EE08420,  # add d0, d1, d0
            0x4EA20420,  # shadd v0.4s, v1.4s, v2.4s
            0x4EA2B420,  # sqdmulh v0.4s, v1.4s, v2.4s
            0x4F82C020,  # sqdmulh v0.4s, v1.4s, v2.s[0]
            0x2E200820,  # rev32 v0.8b, v1.8b
            0x4EA29420,  # mla v0.4s, v1.4s, v2.4s
        ]
        words = [0xD2800000, 0xD65F03C0]  # +0x00: baseline excluded
        for op in new_ops:
            words.extend([op, 0xD65F03C0])
        raw = b"".join(struct.pack("<I", w) for w in words)
        starts = [base + i * 8 for i in range(1 + len(new_ops))]
        self.assertEqual(find_fpsimd_functions(raw, base, starts), starts[1:])

    def test_find_crypto_dsp_functions_and_shard_helpers(self):
        base = 0x7200400000
        crypto_dsp_ops = [
            0x4E284820,  # aese
            0x4E285820,  # aesd
            0x4E286800,  # aesmc
            0x4E287821,  # aesimc
            0x5E280820,  # sha1h
            0x5E020016,  # sha1c
            0x5E031016,  # sha1p
            0x5E042016,  # sha1m
            0x5E0830E6,  # sha1su0
            0x5E281926,  # sha1su1
            0x5E0442B6,  # sha256h
            0x5E045295,  # sha256h2
            0x5E282820,  # sha256su0
            0x5E036040,  # sha256su1
            0x0EE1E004,  # pmull
            0x4EE1E042,  # pmull2
            0x0F1084E7,  # shrn
            0x4F2184C7,  # shrn2
            0x0F329C06,  # sqrshrn
            0x5F119F9C,  # sqrshrn scalar
            0x2F229C00,  # uqrshrn
            0x4F2876F7,  # sqshl imm
            0x4EBE5F1A,  # sqrshl reg
            0x5EB14E10,  # sqshl scalar reg
            0x4EE354E7,  # srshl
            0x2E227490,  # uabd
            0x2E227091,  # uabdl
            0x4E607A18,  # sqabs
            0x4E201821,  # rev16
            0x4EA02800,  # saddlp
            0x4E606862,  # sadalp
            0x0E617821,  # fcvtl
            0xD9200908,  # stg
        ]
        words = [0xD2800000, 0xD65F03C0]  # baseline excluded
        for op in crypto_dsp_ops:
            words.extend([op, 0xD65F03C0])
        raw = b"".join(struct.pack("<I", w) for w in words)
        starts = [base + i * 8 for i in range(1 + len(crypto_dsp_ops))]
        self.assertEqual(find_crypto_dsp_functions(raw, base, starts), starts[1:])
        self.assertEqual(find_fpsimd_functions(raw, base, starts), starts[1:])
        t_crypto, _ = find_target_pcs_for_module(raw, base, b"", 0, starts, {"crypto"})
        t_all, _ = find_target_pcs_for_module(raw, base, b"", 0, starts, {"all"})
        self.assertEqual(t_crypto, starts[1:])
        self.assertEqual(t_all, starts[1:])

        # Verify patch shard builder injects RECOMP_CRYPTO_HELPERS_C when crypto ops are present
        aes_raw = b"".join(struct.pack("<I", w) for w in (0x4E284820, 0xD65F03C0))
        sym, body = extract_lifted_fn_definition(lift_arm64_text_to_c(aes_raw, base_pc=base).c_functions[0])
        shard = build_shard_c_source([(sym, body)])
        self.assertIn("RECOMP_CRYPTO_HELPERS_DEFINED", shard)
        self.assertIn("recomp_aes_e(", shard)

    def test_compiled_sha1_empty_and_bitops_execution(self):
        sha1_bytes = _build_sha1_arm64_insns()
        # Second function exercising 64-bit EXTR (Rm!=Rn & imms==0), 64-bit RORV (sh==0 & sh==17),
        # CNT 8B/16B, UADDLV, and SADDLV.
        bitops_words = [
            0x93C44062,  # extr x2, x3, x4, #16
            0x93C700C5,  # extr x5, x6, x7, #0
            0x9AC92D08,  # rorv x8, x8, x9
            0x9ACB2D4A,  # rorv x10, x10, x11
            0x0E205820,  # cnt v0.8b, v1.8b
            0x2E303800,  # uaddlv h0, v0.8b
            0x0E023C0C,  # umov w12, v0.h[0]
            0x4E205862,  # cnt v2.16b, v3.16b
            0x6E303842,  # uaddlv h2, v2.16b
            0x0E023C4D,  # umov w13, v2.h[0]
            0x0E303884,  # saddlv h4, v4.8b
            0x0E023C8E,  # umov w14, v4.h[0]
            0x4EB038A5,  # saddlv d5, v5.4s
            0x4E083CAF,  # umov x15, v5.d[0]
            0xD65F03C0,  # ret
        ]
        bitops_bytes = struct.pack(f"<{len(bitops_words)}I", *bitops_words)

        sha1_pc = 0x7100001000
        bitops_pc = 0x7100002000
        prog1 = lift_arm64_text_to_c(sha1_bytes, base_pc=sha1_pc)
        prog2 = lift_arm64_text_to_c(bitops_bytes, base_pc=bitops_pc)
        sym1, fn1 = extract_lifted_fn_definition(prog1.c_functions[0])
        sym2, fn2 = extract_lifted_fn_definition(prog2.c_functions[0])

        harness = f"""
#ifdef _MSC_VER
#include <intrin.h>
#define __thread __declspec(thread)
#define __attribute__(x)
#define __builtin_trap() abort()
static __inline int __builtin_popcount(unsigned v) {{ return (int)__popcnt(v); }}
#endif
#include "recomp_host_api.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

{fn1}

{fn2}

int main(void) {{
  static uint8_t arena[4096];
  memset(arena, 0, sizeof(arena));
  RecompHostAPI_v1 api;
  memset(&api, 0, sizeof(api));
  api.abi_version = RECOMP_HOST_ABI_VERSION_1;
  api.struct_size = (uint32_t)sizeof(api);
  api.guest_base = arena;
  api.guest_arena_size = sizeof(arena);

  // SHA-1("") padded 512-bit block at offset 0x100, H[5] at offset 0x300
  uint32_t *w_buf = (uint32_t *)(arena + 0x100);
  w_buf[0] = 0x80000000u;
  uint32_t *h_buf = (uint32_t *)(arena + 0x300);
  h_buf[0] = 0x67452301u;
  h_buf[1] = 0xEFCDAB89u;
  h_buf[2] = 0x98BADCFEu;
  h_buf[3] = 0x10325476u;
  h_buf[4] = 0xC3D2E1F0u;

  uint64_t regs[32];
  memset(regs, 0, sizeof(regs));
  regs[0] = 0x100ULL;
  regs[1] = 0x300ULL;
  {sym1}(&api, regs, 0xF00ULL);

  char hex[41];
  snprintf(hex, sizeof(hex), "%08x%08x%08x%08x%08x",
           h_buf[0], h_buf[1], h_buf[2], h_buf[3], h_buf[4]);
  if (strcmp(hex, "da39a3ee5e6b4b0d3255bfef95601890afd80709") != 0) {{
    fprintf(stderr, "SHA-1 mismatch: %s\\n", hex);
    return 1;
  }}

  // Bitops & NEON popcount/addlv verification
  memset(regs, 0, sizeof(regs));
  memset(recomp_v, 0, sizeof(recomp_v));
  regs[3] = 0x1122334455667788ULL;
  regs[4] = 0xAABBCCDDEEFF0011ULL;
  regs[6] = 0xCAFEBABE12345678ULL;
  regs[7] = 0xDEADBEEF87654321ULL;
  regs[8] = 0x0123456789ABCDEFULL;
  regs[9] = 17ULL;
  regs[10] = 0xFEDCBA9876543210ULL;
  regs[11] = 64ULL; // masked to 0 -> must not UB
  recomp_v[1].d[0] = 0xFF0F0301000715AAULL; // popcount = 8+4+2+1+0+3+3+4 = 25
  recomp_v[1].d[1] = 0xFFFFFFFFFFFFFFFFULL; // upper 64 bits ignored by 8B CNT
  recomp_v[3].d[0] = 0xFFFFFFFFFFFFFFFFULL;
  recomp_v[3].d[1] = 0x0103070F1F3F7FFFULL; // 64 + (1+2+3+4+5+6+7+8) = 100
  recomp_v[4].sb[0] = -10; recomp_v[4].sb[1] = 3; recomp_v[4].sb[2] = -1;
  recomp_v[5].sw[0] = -1000000000; recomp_v[5].sw[1] = -2000000000;
  recomp_v[5].sw[2] = -1500000000; recomp_v[5].sw[3] = 500000000;

  {sym2}(&api, regs, 0xF00ULL);
  if (regs[2] != 0x7788AABBCCDDEEFFULL) return 2;
  if (regs[5] != 0xDEADBEEF87654321ULL) return 3;
  uint64_t exp_r8 = (0x0123456789ABCDEFULL >> 17) | (0x0123456789ABCDEFULL << (64 - 17));
  if (regs[8] != exp_r8) return 4;
  if (regs[10] != 0xFEDCBA9876543210ULL) return 5;
  if (regs[12] != 25ULL) return 6;
  if (regs[13] != 100ULL) return 7;
  if (regs[14] != (uint16_t)(-8)) return 8;
  if (regs[15] != (uint64_t)(int64_t)(-4000000000LL)) return 9;
  if (recomp_v[0].d[1] != 0ULL || recomp_v[4].w[0] != (uint32_t)(uint16_t)(-8)) return 10;
  return 0;
}}
"""
        res = _compile_and_run_lifted_c(harness)
        self.assertEqual(res.returncode, 0)


class OverrideTrampolinePatchTests(unittest.TestCase):
    @staticmethod
    def _build_minimal_elf64_so(vaddr: int = 0x1000, file_off: int = 0x100, payload_size: int = 0x400) -> bytearray:
        """Build a minimal 64-bit ELF with one PT_LOAD segment at `file_off` -> `vaddr`."""
        buf = bytearray(file_off + payload_size)
        # ELF64 header (64 bytes): ET_DYN=3, EM_X86_64=62, e_phoff=64, e_phentsize=56, e_phnum=1
        buf[0:16] = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
        struct.pack_into("<HHIQQQIHHHHHH", buf, 16, 3, 62, 1, 0, 64, 0, 0, 64, 56, 1, 0, 0, 0)
        # PT_LOAD (56 bytes at offset 64): p_type=1, p_flags=5 (RX), p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align
        struct.pack_into("<IIQQQQQQ", buf, 64, 1, 5, file_off, vaddr, vaddr, payload_size, payload_size, 0x1000)
        return buf

    def test_redefine_syms_list_and_weaken_colliding_objects(self):
        lines = build_redefine_syms_lines(["recomp_call_pc", "recomp_fn_720049BB90"], 80)
        self.assertEqual(
            lines,
            [
                "recomp_call_pc __recomp_old_80_recomp_call_pc",
                "recomp_fn_720049BB90 __recomp_old_80_recomp_fn_720049BB90",
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            c0 = td_path / "chunk_000.o"
            c1 = td_path / "chunk_001.o"
            c0.write_bytes(b"obj0")
            c1.write_bytes(b"obj1")
            weak_dir = td_path / "weak"
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 0)

            with mock.patch("patch_libgame_overrides.subprocess.run", side_effect=fake_run):
                out_objs, renamed = weaken_colliding_objects(
                    [c0, c1],
                    {c0: {"keep_fn"}, c1: {"recomp_fn_720049BB90", "recomp_call_pc"}},
                    {"recomp_fn_720049BB90"},
                    weak_dir,
                    objcopy_bin="objcopy",
                )
            self.assertEqual(renamed, 1)
            self.assertEqual(out_objs, [c0, weak_dir / "chunk_001.o"])
            redef_txt = (weak_dir / "chunk_001.redefine.txt").read_text(encoding="utf-8")
            self.assertEqual(redef_txt, "recomp_fn_720049BB90 __recomp_old_1_recomp_fn_720049BB90\n")
            self.assertEqual(
                calls,
                [["objcopy", f"--redefine-syms={weak_dir / 'chunk_001.redefine.txt'}", str(weak_dir / "chunk_001.o")]],
            )

    def test_parse_nm_defined_symbols_with_and_without_sizes(self):
        nm_out = "\n".join([
            "000000007f985000 00000000000003c4 T __recomp_old_80_recomp_fn_720049BB90",
            "0000000092b764d0 T recomp_fn_720049BB90",
            "0000000000001050 0000000000000004 t __recomp_old_1_tiny_fn",
            "                 U external_sym",
            "bad line with too many columns here 1 2",
        ])
        parsed = parse_nm_defined_symbols(nm_out)
        self.assertEqual(parsed["__recomp_old_80_recomp_fn_720049BB90"], (0x7F985000, 0x3C4, "T"))
        self.assertEqual(parsed["recomp_fn_720049BB90"], (0x92B764D0, None, "T"))
        self.assertEqual(parsed["__recomp_old_1_tiny_fn"], (0x1050, 4, "t"))
        self.assertNotIn("external_sym", parsed)

    def test_patch_override_trampolines_elf_pt_load_and_bounds(self):
        vaddr = 0x1000
        file_off = 0x100
        with tempfile.TemporaryDirectory() as td:
            so_path = Path(td) / "test.so"
            elf = self._build_minimal_elf64_so(vaddr=vaddr, file_off=file_off, payload_size=0x400)
            # Fill function slots with sentinel prologues
            elf[file_off + 0x20 : file_off + 0x28] = b"\x55\x48\x89\xe5\x90\x90\x90\xc3"  # old_pos @ 0x1020
            elf[file_off + 0x60 : file_off + 0x64] = b"\x55\x90\x90\xc3"                  # tiny @ 0x1060 (size=4)
            elf[file_off + 0x200 : file_off + 0x208] = b"\x55\x48\x89\xe5\x90\x90\x90\xc3"  # old_neg @ 0x1200
            so_path.write_bytes(elf)

            nm_stdout = "\n".join([
                "0000000000001020 0000000000000010 T __recomp_old_0_recomp_fn_720049BB90",
                "0000000000001300 0000000000000020 T recomp_fn_720049BB90",
                "0000000000001060 0000000000000004 T __recomp_old_1_tiny_fn",
                "0000000000001340 T tiny_fn",
                "0000000000001200 T __recomp_old_2_recomp_call_pc",
                "0000000000001080 T recomp_call_pc",
            ])
            fake_nm = subprocess.CompletedProcess(["nm"], 0, stdout=nm_stdout, stderr="")
            with mock.patch("patch_libgame_overrides.subprocess.run", return_value=fake_nm):
                patched = patch_override_trampolines(so_path, nm_bin="nm")

            self.assertEqual(
                patched,
                ["__recomp_old_0_recomp_fn_720049BB90", "__recomp_old_2_recomp_call_pc"],
            )
            updated = so_path.read_bytes()
            # Positive jump: 0x1020 -> 0x1300 (delta = 0x1300 - 0x1025 = 0x2DB)
            self.assertEqual(updated[file_off + 0x20 : file_off + 0x25], b"\xe9" + struct.pack("<i", 0x1300 - 0x1025))
            # Negative jump (no size in nm): 0x1200 -> 0x1080 (delta = 0x1080 - 0x1205 = -0x185)
            self.assertEqual(updated[file_off + 0x200 : file_off + 0x205], b"\xe9" + struct.pack("<i", 0x1080 - 0x1205))
            # Tiny (< 5 bytes) symbol must stay untouched
            self.assertEqual(updated[file_off + 0x60 : file_off + 0x64], b"\x55\x90\x90\xc3")

            # Out-of-range int32 jump must raise ValueError
            bad_nm = subprocess.CompletedProcess(
                ["nm"],
                0,
                stdout="\n".join([
                    "0000000000001020 0000000000000010 T __recomp_old_0_far_fn",
                    "0000000100001020 0000000000000010 T far_fn",
                ]),
                stderr="",
            )
            with mock.patch("patch_libgame_overrides.subprocess.run", return_value=bad_nm):
                with self.assertRaises(ValueError):
                    patch_override_trampolines(so_path, nm_bin="nm")

    def test_compile_shard_uses_o2_nosan_and_o0_for_huge(self):
        from patch_libgame_overrides import _compile_shard

        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "override_000.c"
            o_path = Path(td) / "override_000_opt.o"
            c_path.write_text("int f(void) { return 0; }\n", encoding="utf-8")
            huge_c = Path(td) / "override_026.c"
            huge_o = Path(td) / "override_026_opt.o"
            huge_c.write_bytes(b"int f(void) { return 0; }\n" + b" " * 2_600_000)
            cmds = []

            def fake_run(cmd, check=False, timeout=None):
                cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0)

            with mock.patch("patch_libgame_overrides.subprocess.run", side_effect=fake_run):
                _compile_shard(("/usr/bin/zig", Path(td), c_path, o_path))
                _compile_shard(("/usr/bin/zig", Path(td), huge_c, huge_o))
            self.assertEqual(len(cmds), 2)
            self.assertIn("-O2", cmds[0])
            self.assertNotIn("-O0", cmds[0])
            self.assertIn("-O0", cmds[1])
            for cmd in cmds:
                self.assertIn("-fno-sanitize=undefined", cmd)
                self.assertIn("-fno-semantic-interposition", cmd)
                self.assertIn("-ftls-model=initial-exec", cmd)

    def test_override_dispatch_uses_o1_cache_and_o3(self):
        from patch_libgame_overrides import _compile_shard, build_override_dispatch_c, build_override_globals_c

        src = build_override_dispatch_c([0x7100000000, 0x7100000040])
        self.assertIn("recomp_l1_ptr", src)
        self.assertIn("calloc(1024U, sizeof(recomp_dispatch_ent))", src)
        self.assertIn("recomp_lookup_cache[32768U]", src)
        self.assertIn("recomp_lookup_fn_fast(uint64_t pc)", src)
        self.assertIn("recomp_lookup_fn(uint64_t pc)", src)
        self.assertIn("recomp_trap_unresolved(", src)
        self.assertIn('tls_model("initial-exec")', src)
        self.assertIn("RECOMP_UNLIKELY(api->snapshot_regs)", src)
        self.assertIn("RECOMP_UNLIKELY(!f)", src)

        g_src = build_override_globals_c(False, True)
        self.assertIn("RECOMP_UNLIKELY(api->snapshot_regs)", g_src)
        self.assertIn("recomp_trap_unresolved(api, pc)", g_src)

        with tempfile.TemporaryDirectory() as td:
            d_c = Path(td) / "override_dispatch.c"
            d_o = Path(td) / "override_dispatch_opt.o"
            d_c.write_bytes(src.encode("utf-8") + b" " * 2_600_000)
            cmds = []

            def fake_run(cmd, check=False, timeout=None):
                cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0)

            with mock.patch("patch_libgame_overrides.subprocess.run", side_effect=fake_run):
                _compile_shard(("/usr/bin/zig", Path(td), d_c, d_o))
            self.assertEqual(len(cmds), 1)
            self.assertIn("-O3", cmds[0])
            self.assertIn("-fno-sanitize=undefined", cmds[0])
            self.assertIn("-fno-semantic-interposition", cmds[0])

    def test_lift_caches_tpidr_el0_in_leaf_fn(self):
        # MRS X0, TPIDR_EL0; MRS X1, TPIDR_EL0; RET
        code = struct.pack("<3I", 0xD53BD040, 0xD53BD041, 0xD65F03C0)
        prog = lift_arm64_text_to_c(code, 0x7100000000)
        fn0 = prog.c_functions[0]
        self.assertIn("const uint64_t _tpidr = recomp_tpidr_el0;", fn0)
        self.assertIn("r0 = _tpidr;", fn0)
        self.assertIn("r1 = _tpidr;", fn0)

    def test_upgrade_nosan_chunks_helpers_and_link_excludes_nosan(self):
        from patch_libgame_overrides import RECOMP_PCS_MAGIC, partition_fn_defs_by_bytes
        import upgrade_nosan_chunks as unc

        pcs = unc.extract_recomp_pcs_from_symbol_map(
            {
                Path("chunk_064_nosan.o"): {"recomp_fn_7100000040", "recomp_lookup_fn"},
                Path("chunk_000_nosan.o"): {"recomp_fn_7100000000"},
            }
        )
        self.assertEqual(pcs, [0x7100000000, 0x7100000040])

        shards = partition_fn_defs_by_bytes(
            [("a", "x" * 600), ("b", "y" * 600), ("big", "z" * 1500), ("c", "w" * 200)],
            max_shard_bytes=1000,
        )
        self.assertEqual([[s for s, _ in b] for b in shards], [["a"], ["b"], ["big"], ["c"]])

        g_src = unc.build_upgrade_globals_c(
            emit_tpidr_el0=True,
            emit_vregs=True,
            emit_xregs=True,
            entry_pc=0x7100000000,
        )
        self.assertIn("recomp_module_entry", g_src)
        self.assertIn("recomp_fn_7100000000(api, init_x, sp)", g_src)
        self.assertIn("__thread recomp_vreg_t recomp_v[32];", g_src)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_dir = root / "cache"
            work_dir = root / "work"
            out_so = root / "libgame_multi_opt.so"
            pcs_path = root / "test.recomp_pcs"
            nso_path = root / "main"
            cache_dir.mkdir()
            nso_path.write_bytes(b"NSO0")
            pcs_blob = struct.pack("<II", RECOMP_PCS_MAGIC, 2) + struct.pack(
                "<QQQQ", 0, 0x7100000000, 1, 0x7100000040
            )
            pcs_path.write_bytes(pcs_blob)
            kept_o = cache_dir / "chunk_001_aaaa.o"
            nosan_o = cache_dir / "chunk_064_bbbb_nosan.o"
            kept_o.write_bytes(b"O3")
            nosan_o.write_bytes(b"O0")

            def fake_scan(objs, nm_bin="nm"):
                out = {}
                for p in objs:
                    if p == nosan_o:
                        out[p] = {
                            "recomp_fn_7100000040",
                            "recomp_lookup_fn",
                            "recomp_call_pc",
                            "recomp_module_entry",
                            "recomp_tpidr_el0",
                            "recomp_v",
                            "recomp_xaddr",
                            "recomp_xval",
                        }
                    else:
                        out[p] = {"recomp_fn_7100000000"}
                return out

            link_cmds = []

            def fake_compile(args_tuple):
                _, _, _, o_path = args_tuple
                o_path.write_bytes(b"OBJ")
                return o_path

            def fake_run(cmd, check=False):
                link_cmds.append(list(cmd))
                out_so.write_bytes(b"SO")
                return subprocess.CompletedProcess(cmd, 0)

            with mock.patch.object(unc, "scan_defined_global_symbols", side_effect=fake_scan), \
                 mock.patch.object(
                     unc,
                     "lift_selected_pcs_for_module",
                     return_value=[("recomp_fn_7100000040", "uint64_t recomp_fn_7100000040(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp) { return 0; }")],
                 ), \
                 mock.patch.object(unc, "_compile_shard", side_effect=fake_compile), \
                 mock.patch.object(unc, "weaken_colliding_objects", return_value=([kept_o], 0)), \
                 mock.patch.object(unc, "patch_override_trampolines", return_value=[]), \
                 mock.patch.object(unc, "patch_ubsan_handlers", return_value=[]), \
                 mock.patch("subprocess.run", side_effect=fake_run):
                rc = unc.main([
                    "--module", f"name=main,nso={nso_path},base=0x7100000000",
                    "--recomp-pcs", str(pcs_path),
                    "--cache-dir", str(cache_dir),
                    "--work-dir", str(work_dir),
                    "--output-so", str(out_so),
                    "--override-modes", "",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(len(link_cmds), 1)
            self.assertIn(str(kept_o), link_cmds[0])
            self.assertNotIn(str(nosan_o), link_cmds[0])


if __name__ == "__main__":
    unittest.main()
