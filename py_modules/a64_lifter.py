# SPDX-License-Identifier: MIT
import bisect
import re
import struct
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

GUEST_TEXT_BASE = 0x7100000000
# Guest TLS window base (must match GUEST_TLS_BASE in native_runner/src/main.c).
# MRS TPIDR_EL0/TPIDRRO_EL0 materializes this VA; the runner mprotect()s the
# window RW and zero-filled, so SDK TLS slot writes/reads land in real memory.
GUEST_TLS_BASE = 0x6FFE0000


@dataclass(frozen=True)
class LiftedProgram:
    c_functions: List[str]
    pc_map_entries: List[Tuple[int, int]]
    entry_arm_pc: int


def _reg_read(rd: int, is64: bool = True) -> str:
    if rd == 31:
        return "0ULL" if is64 else "0u"
    return f"x[{rd}]" if is64 else f"(uint32_t)x[{rd}]"


def _sign_extend(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (val ^ sign) - sign


def _cond_expr(cond: int) -> str:
    """Return C99 boolean expression for ARM64 4-bit condition code against fl_n/fl_z/fl_c/fl_v."""
    table = {
        0x0: "(fl_z != 0)",                                   # EQ
        0x1: "(fl_z == 0)",                                   # NE
        0x2: "(fl_c != 0)",                                   # CS/HS
        0x3: "(fl_c == 0)",                                   # CC/LO
        0x4: "(fl_n != 0)",                                   # MI
        0x5: "(fl_n == 0)",                                   # PL
        0x6: "(fl_v != 0)",                                   # VS
        0x7: "(fl_v == 0)",                                   # VC
        0x8: "(fl_c != 0 && fl_z == 0)",                      # HI
        0x9: "(fl_c == 0 || fl_z != 0)",                      # LS
        0xA: "(fl_n == fl_v)",                                # GE
        0xB: "(fl_n != fl_v)",                                # LT
        0xC: "(fl_z == 0 && fl_n == fl_v)",                   # GT
        0xD: "(fl_z != 0 || fl_n != fl_v)",                   # LE
        0xE: "1",                                             # AL
        0xF: "1",                                             # NV
    }
    return table[cond & 0xF]


def _branch_target_if_any(insn: int, pc: int) -> Optional[int]:
    """Return intra-function branch target PC for B / B.cond / CBZ / CBNZ / TBZ / TBNZ, else None."""
    # B #imm26: 000101_imm26
    if (insn & 0xFC000000) == 0x14000000:
        return pc + _sign_extend(insn & 0x03FFFFFF, 26) * 4
    # B.cond #imm19: 01010100_imm19_0_cond
    if (insn & 0xFF000010) == 0x54000000:
        return pc + _sign_extend((insn >> 5) & 0x7FFFF, 19) * 4
    # CBZ / CBNZ: sf_011010_op_imm19_Rt
    if (insn & 0x7E000000) == 0x34000000:
        return pc + _sign_extend((insn >> 5) & 0x7FFFF, 19) * 4
    # TBZ / TBNZ: b5_011011_op_b40_imm14_Rt
    if (insn & 0x7E000000) == 0x36000000:
        return pc + _sign_extend((insn >> 5) & 0x3FFF, 14) * 4
    return None


_BACKWARD_MEM_BARRIER = (
    "\n#ifdef _MSC_VER\n"
    "  _ReadWriteBarrier();\n"
    "#else\n"
    '  __asm__ __volatile__("" ::: "memory");\n'
    "#endif\n"
)


def _emit_branch_goto(target: int, pc: int, cond_expr: Optional[str] = None) -> str:
    """Emit a C99 goto for an intra-function branch, adding a compiler barrier on backedges."""
    goto_stmt = f"goto L_{target:010X};"
    is_backward = target <= pc
    if cond_expr is None:
        return f"{{ {_BACKWARD_MEM_BARRIER} {goto_stmt} }}" if is_backward else goto_stmt
    if is_backward:
        return f"if {cond_expr} {{ {_BACKWARD_MEM_BARRIER} {goto_stmt} }}"
    return f"if {cond_expr} {goto_stmt}"


def _emit_add_flags(lhs: str, rhs: str, dst_stmt: str, is64: bool) -> str:
    if is64:
        return (
            f"{{ uint64_t _a = (uint64_t)({lhs}), _b = (uint64_t)({rhs}), _r = _a + _b; "
            f"fl_n = (int)(_r >> 63); fl_z = (_r == 0); fl_c = (_r < _a); "
            f"fl_v = (int)((~(_a ^ _b) & (_a ^ _r)) >> 63); {dst_stmt} }}"
        )
    return (
        f"{{ uint32_t _a = (uint32_t)({lhs}), _b = (uint32_t)({rhs}), _r = _a + _b; "
        f"fl_n = (int)(_r >> 31); fl_z = (_r == 0); fl_c = (_r < _a); "
        f"fl_v = (int)((~(_a ^ _b) & (_a ^ _r)) >> 31); {dst_stmt} }}"
    )


def _emit_sub_flags(lhs: str, rhs: str, dst_stmt: str, is64: bool) -> str:
    if is64:
        return (
            f"{{ uint64_t _a = (uint64_t)({lhs}), _b = (uint64_t)({rhs}), _r = _a - _b; "
            f"fl_n = (int)(_r >> 63); fl_z = (_r == 0); fl_c = (_a >= _b); "
            f"fl_v = (int)(((_a ^ _b) & (_a ^ _r)) >> 63); {dst_stmt} }}"
        )
    return (
        f"{{ uint32_t _a = (uint32_t)({lhs}), _b = (uint32_t)({rhs}), _r = _a - _b; "
        f"fl_n = (int)(_r >> 31); fl_z = (_r == 0); fl_c = (_a >= _b); "
        f"fl_v = (int)(((_a ^ _b) & (_a ^ _r)) >> 31); {dst_stmt} }}"
    )


def _apply_shift(expr: str, shift_type: int, amount: int, is64: bool) -> str:
    if amount == 0:
        return expr
    if shift_type == 0:  # LSL
        return f"({expr} << {amount})"
    if shift_type == 1:  # LSR
        return f"({expr} >> {amount})"
    if shift_type == 2:  # ASR
        stype = "int64_t" if is64 else "int32_t"
        utype = "uint64_t" if is64 else "uint32_t"
        return f"(({utype})(({stype})({expr}) >> {amount}))"
    # ROR
    w = 64 if is64 else 32
    return f"(({expr} >> {amount}) | ({expr} << ({w} - {amount})))"


def decode_bit_masks(n: int, imms: int, immr: int, is64: bool) -> Optional[int]:
    """ARM ARM DecodeBitMasks (wmask) for logical immediates."""
    length = (n << 6) | ((~imms) & 0x3F)
    if length == 0:
        return None
    len_ = length.bit_length() - 1
    if len_ < 1 or (not is64 and n):
        return None
    esize = 1 << len_
    levels = esize - 1
    s_ = imms & levels
    r_ = immr & levels
    if s_ == levels:
        return None
    welem = (1 << (s_ + 1)) - 1
    emask = (1 << esize) - 1
    rot = ((welem >> r_) | (welem << (esize - r_))) & emask if r_ else welem
    reg = 64 if is64 else 32
    out = 0
    for i in range(0, reg, esize):
        out |= rot << i
    return out


def decode_a64_instruction(
    insn: int,
    pc: int,
    known_fn_pcs: Iterable[int],
    valid_labels: Optional[Iterable[int]] = None,
) -> str:
    """
    Translate a 32-bit ARM64 A64 instruction into pure C99 statements against
    `const RecompHostAPI_v1 *api`, `uint64_t x[32]`, `uint64_t sp`, and NZCV flags.
    """
    label_set: Set[int] = set(valid_labels) if valid_labels is not None else set()

    # NOP
    if insn == 0xD503201F:
        return "/* nop */"
    # Memory barriers: DMB / DSB / ISB
    if (insn & 0xFFFFF0FF) == 0xD50330BF:
        return "api->mem_barrier_dmb();"
    if (insn & 0xFFFFF0FF) == 0xD503309F:
        return "api->mem_barrier_dsb();"
    if (insn & 0xFFFFF0FF) == 0xD50330DF:
        return "api->mem_barrier_isb();"
    # RET (Rn = X30 default 0xD65F03C0)
    if (insn & 0xFFFFFC1F) == 0xD65F0000:
        return "return x[0];"
    # SVC #imm16: 1101_0100_000_imm16_00001
    if (insn & 0xFFE0001F) == 0xD4000001:
        imm16 = (insn >> 5) & 0xFFFF
        return f"x[0] = api->svc_dispatch(0x{imm16:04X}u, x);"
    # CLREX must precede the MSR catch-all below: its encoding lives in the
    # hint/system space (0xD5033xxx) that the MSR mask would swallow.
    if (insn & 0xFFFFF0FF) == 0xD503305F:
        return "recomp_xaddr = ~0ULL;"
    # MRS (system register read): 11010101001 sysreg Rt.  Only a few registers
    # have meaningful values in the single-threaded host model (sysreg field
    # values verified against sdk module text); unknown registers read as
    # zero rather than leaking whatever stale value the register held.
    if (insn & 0xFFE00000) == 0xD5200000:
        rt = insn & 0x1F
        if rt == 31:
            return "/* mrs xzr */"
        sreg = (insn >> 5) & 0x7FFF
        if sreg == 0x5E83:  # TPIDRRO_EL0 (per-thread kernel TLS page VA)
            return (
                f"x[{rt}] = (api && api->struct_size >= (uint32_t)(offsetof(RecompHostAPI_v1, get_tpidrro_el0) + "
                f"sizeof(api->get_tpidrro_el0)) && api->get_tpidrro_el0) "
                f"? api->get_tpidrro_el0() : 0x{GUEST_TLS_BASE:X}ULL;"
            )
        if sreg == 0x5E82:  # TPIDR_EL0 (per-thread writable user TLS)
            return f"x[{rt}] = recomp_tpidr_el0;"
        if sreg == 0x5F00:  # CNTFRQ_EL0 (19.2 MHz, matches counter scaling below)
            return f"x[{rt}] = 19200000ULL;"
        # NOTE: the emitted block declares clock_gettime(int, void*) locally.
        # Never add <time.h> to the lifter preamble — its prototype would
        # clash with this block-scope declaration (C99 incompatible decl).
        if sreg in (0x5F01, 0x5F02):  # CNTPCT_EL0 / CNTVCT_EL0 (~19.2 MHz, monotonic)
            return (
                "\n#ifdef _WIN32\n"
                "  { extern int QueryPerformanceCounter(long long *); "
                "extern int QueryPerformanceFrequency(long long *); "
                "long long _qpc = 0, _qpf = 1; "
                "QueryPerformanceFrequency(&_qpf); QueryPerformanceCounter(&_qpc); "
                "uint64_t _uq = (uint64_t)_qpc, _uf = (_qpf > 0) ? (uint64_t)_qpf : 1ULL; "
                f"x[{rt}] = (_uq / _uf) * 19200000ULL + ((_uq % _uf) * 19200000ULL) / _uf; }}\n"
                "#else\n"
                "  { extern int clock_gettime(int, void *); "
                "struct { long tv_sec; long tv_nsec; } _cts; clock_gettime(1, (void *)&_cts); "
                f"x[{rt}] = (uint64_t)_cts.tv_sec * 19200000ULL + (uint64_t)_cts.tv_nsec * 192ULL / 10000ULL; }}\n"
                "#endif"
            )
        if sreg == 0x5A10:  # NZCV
            return (f"x[{rt}] = ((uint64_t)(fl_n != 0) << 31) | ((uint64_t)(fl_z != 0) << 30) "
                    f"| ((uint64_t)(fl_c != 0) << 29) | ((uint64_t)(fl_v != 0) << 28);")
        if sreg == 0x5801:  # CTR_EL0: 64-byte I/D cache lines (Cortex-A57-like)
            return f"x[{rt}] = 0x8444C004ULL;"
        return f"x[{rt}] = 0ULL;"  # FPCR/FPSR/unknown: zero
    # MSR (register) + hint/barrier space: NZCV writes through to the flag
    # locals; everything else (FPCR/FPSR/TPIDR writes, hints, barriers not
    # caught above) is a no-op in the single-threaded host model.
    if (insn & 0xFFE00000) == 0xD5000000:
        sreg = (insn >> 5) & 0x7FFF
        rt = insn & 0x1F
        if sreg == 0x5A10:  # MSR NZCV, Rt (XZR source clears all flags)
            src = "0ULL" if rt == 31 else f"x[{rt}]"
            return (f"fl_n = (int)(({src} >> 31) & 1ULL); fl_z = (int)(({src} >> 30) & 1ULL); "
                    f"fl_c = (int)(({src} >> 29) & 1ULL); fl_v = (int)(({src} >> 28) & 1ULL);")
        if sreg == 0x5E82:  # MSR TPIDR_EL0, Rt
            src = "0ULL" if rt == 31 else f"x[{rt}]"
            return f"recomp_tpidr_el0 = {src};"
        return "/* msr/hint no-op */"

    # --- Control Flow ---
    # B #imm26
    if (insn & 0xFC000000) == 0x14000000:
        target = pc + _sign_extend(insn & 0x03FFFFFF, 26) * 4
        if target in label_set:
            return _emit_branch_goto(target, pc)
        if target in known_fn_pcs:
            return f"return recomp_fn_{target:010X}(api, x, sp);"
        return f"/* b 0x{target:X} (out-of-range) */"
    # BL #imm26 (direct intra-module call leveraging -Wl,-Bsymbolic)
    if (insn & 0xFC000000) == 0x94000000:
        target_pc = pc + _sign_extend(insn & 0x03FFFFFF, 26) * 4
        if target_pc in known_fn_pcs:
            return f"x[30] = 0x{pc + 4:X}ULL; x[0] = recomp_fn_{target_pc:010X}(api, x, sp);"
        return f"/* bl 0x{target_pc:X} (external/unresolved) */"
    # B.cond #imm19
    if (insn & 0xFF000010) == 0x54000000:
        target = pc + _sign_extend((insn >> 5) & 0x7FFFF, 19) * 4
        cond = _cond_expr(insn & 0xF)
        if target in label_set:
            return _emit_branch_goto(target, pc, cond)
        return f"/* b.cond 0x{target:X} */"
    # CBZ / CBNZ
    if (insn & 0x7E000000) == 0x34000000:
        is64 = bool((insn >> 31) & 1)
        is_nz = bool((insn >> 24) & 1)
        rt = insn & 0x1F
        target = pc + _sign_extend((insn >> 5) & 0x7FFFF, 19) * 4
        op = "!=" if is_nz else "=="
        if target in label_set:
            return _emit_branch_goto(target, pc, f"({_reg_read(rt, is64)} {op} 0)")
        return f"/* cb{'n' if is_nz else ''}z 0x{target:X} */"
    # TBZ / TBNZ
    if (insn & 0x7E000000) == 0x36000000:
        bit = (((insn >> 31) & 1) << 5) | ((insn >> 19) & 0x1F)
        is_nz = bool((insn >> 24) & 1)
        rt = insn & 0x1F
        target = pc + _sign_extend((insn >> 5) & 0x3FFF, 14) * 4
        op = "!=" if is_nz else "=="
        if target in label_set:
            return _emit_branch_goto(target, pc, f"(((({_reg_read(rt, True)}) >> {bit}) & 1ULL) {op} 0ULL)")
        return f"/* tb{'n' if is_nz else ''}z 0x{target:X} */"

    # --- PC-relative Literal Loads: LDR Wt / LDR Xt / LDRSW Xt / PRFM #label ---
    if (insn & 0x3F000000) == 0x18000000:
        opc = (insn >> 30) & 3
        rt = insn & 0x1F
        addr = (pc + _sign_extend((insn >> 5) & 0x7FFFF, 19) * 4) & 0xFFFFFFFFFFFFFFFF
        if opc == 3:  # PRFM <prfop>, #label
            return "/* prfm no-op */"
        if rt == 31:
            return "/* ldr literal xzr */"
        if opc == 0:  # LDR Wt, #label
            return f"x[{rt}] = (uint64_t)(*(const uint32_t *)(gb + 0x{addr:X}ULL));"
        if opc == 1:  # LDR Xt, #label
            return f"x[{rt}] = *(const uint64_t *)(gb + 0x{addr:X}ULL);"
        # opc == 2: LDRSW Xt, #label
        return f"x[{rt}] = (uint64_t)(int64_t)(*(const int32_t *)(gb + 0x{addr:X}ULL));"

    # --- PC-relative ADR / ADRP ---
    if (insn & 0x1F000000) == 0x10000000:
        is_adrp = bool((insn >> 31) & 1)
        rd = insn & 0x1F
        immlo = (insn >> 29) & 0x3
        immhi = (insn >> 5) & 0x7FFFF
        imm = _sign_extend((immhi << 2) | immlo, 21)
        if rd == 31:
            return "/* adr/adrp xzr */"
        addr = ((pc & ~0xFFF) + (imm << 12)) if is_adrp else (pc + imm)
        return f"x[{rd}] = 0x{addr & 0xFFFFFFFFFFFFFFFF:016X}ULL;"

    # --- Move Wide: MOVZ / MOVK / MOVN (32-bit and 64-bit) ---
    if (insn & 0x1F800000) == 0x12800000:
        is64 = bool((insn >> 31) & 1)
        opc = (insn >> 29) & 0x3
        hw = (insn >> 21) & 0x3
        imm16 = (insn >> 5) & 0xFFFF
        rd = insn & 0x1F
        shift = hw * 16
        if rd == 31:
            return "/* mov-wide xzr */"
        if opc == 0:  # MOVN
            val = (~(imm16 << shift)) & (0xFFFFFFFFFFFFFFFF if is64 else 0xFFFFFFFF)
            return f"x[{rd}] = 0x{val:X}ULL;"
        if opc == 2:  # MOVZ
            val = (imm16 << shift) & (0xFFFFFFFFFFFFFFFF if is64 else 0xFFFFFFFF)
            return f"x[{rd}] = ({imm16}ULL << {shift});" if is64 else f"x[{rd}] = 0x{val:X}ULL;"
        if opc == 3:  # MOVK
            mask = ~(0xFFFF << shift) & (0xFFFFFFFFFFFFFFFF if is64 else 0xFFFFFFFF)
            if is64:
                return f"x[{rd}] = (x[{rd}] & 0x{mask:016X}ULL) | ({imm16}ULL << {shift});"
            return f"x[{rd}] = ((uint32_t)x[{rd}] & 0x{mask:08X}u) | ({imm16}u << {shift});"

    # --- ADD / ADDS / SUB / SUBS Immediate (32-bit & 64-bit) ---
    if (insn & 0x1F000000) == 0x11000000:
        is64 = bool((insn >> 31) & 1)
        is_sub = bool((insn >> 30) & 1)
        set_flags = bool((insn >> 29) & 1)
        sh = 12 if ((insn >> 22) & 1) else 0
        imm12 = (insn >> 10) & 0xFFF
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        lhs = ("sp" if is64 else "(uint32_t)sp") if rn == 31 else _reg_read(rn, is64)
        rhs = f"({imm12}ULL << {sh})" if is64 else f"({imm12}u << {sh})"
        if set_flags:
            dst_stmt = "" if rd == 31 else (f"x[{rd}] = _r;" if is64 else f"x[{rd}] = (uint64_t)_r;")
            return _emit_sub_flags(lhs, rhs, dst_stmt, is64) if is_sub else _emit_add_flags(lhs, rhs, dst_stmt, is64)
        dst = "sp" if rd == 31 else f"x[{rd}]"
        op = "-" if is_sub else "+"
        if is64:
            return f"{dst} = {lhs} {op} {rhs};"
        return f"{dst} = (uint64_t)(uint32_t)({lhs} {op} {rhs});"

    # --- ADD / ADDS / SUB / SUBS Shifted Register (32-bit & 64-bit) ---
    if (insn & 0x1F200000) == 0x0B000000:
        is64 = bool((insn >> 31) & 1)
        is_sub = bool((insn >> 30) & 1)
        set_flags = bool((insn >> 29) & 1)
        shift_type = (insn >> 22) & 0x3
        rm = (insn >> 16) & 0x1F
        imm6 = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        lhs = _reg_read(rn, is64)
        rhs = _apply_shift(_reg_read(rm, is64), shift_type, imm6, is64)
        if set_flags:
            dst_stmt = "" if rd == 31 else (f"x[{rd}] = _r;" if is64 else f"x[{rd}] = (uint64_t)_r;")
            return _emit_sub_flags(lhs, rhs, dst_stmt, is64) if is_sub else _emit_add_flags(lhs, rhs, dst_stmt, is64)
        if rd == 31:
            return "/* add/sub xzr */"
        op = "-" if is_sub else "+"
        if is64:
            return f"x[{rd}] = {lhs} {op} {rhs};"
        return f"x[{rd}] = (uint64_t)(uint32_t)({lhs} {op} {rhs});"

    # --- Logical Shifted Register: AND / ORR (incl. MOV) / EOR / ANDS (TST) ---
    if (insn & 0x1F000000) == 0x0A000000:
        is64 = bool((insn >> 31) & 1)
        opc = (insn >> 29) & 0x3
        shift_type = (insn >> 22) & 0x3
        neg = bool((insn >> 21) & 1)
        rm = (insn >> 16) & 0x1F
        imm6 = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        lhs = _reg_read(rn, is64)
        rhs = _apply_shift(_reg_read(rm, is64), shift_type, imm6, is64)
        if neg:
            rhs = f"(~{rhs})"
        op_char = "&" if opc in (0, 3) else ("|" if opc == 1 else "^")
        if opc == 3:  # ANDS / TST
            utype = "uint64_t" if is64 else "uint32_t"
            top_bit = 63 if is64 else 31
            dst_stmt = "" if rd == 31 else (f"x[{rd}] = _r;" if is64 else f"x[{rd}] = (uint64_t)_r;")
            return (
                f"{{ {utype} _r = ({utype})({lhs} & {rhs}); "
                f"fl_n = (int)(_r >> {top_bit}); fl_z = (_r == 0); fl_c = 0; fl_v = 0; {dst_stmt} }}"
            )
        if rd == 31:
            return "/* logical xzr */"
        if is64:
            return f"x[{rd}] = ({lhs} {op_char} {rhs});"
        return f"x[{rd}] = (uint64_t)(uint32_t)({lhs} {op_char} {rhs});"

    # --- Add/Subtract with Carry: ADC / ADCS / SBC / SBCS ---
    if (insn & 0x1FE0FC00) == 0x1A000000:
        is64 = bool((insn >> 31) & 1)
        is_sub = bool((insn >> 30) & 1)
        set_flags = bool((insn >> 29) & 1)
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if not set_flags and rd == 31:
            return "/* adc/sbc xzr */"
        lhs = _reg_read(rn, is64)
        rhs = _reg_read(rm, is64)
        if is64:
            b_init = f"(~(uint64_t)({rhs}))" if is_sub else f"(uint64_t)({rhs})"
            fl = (
                "fl_n = (int)(_r >> 63); fl_z = (_r == 0); "
                "fl_c = ((_s1 < _a) || (_r < _s1)); "
                "fl_v = (int)((~(_a ^ _b) & (_a ^ _r)) >> 63); "
                if set_flags
                else ""
            )
            dst = f"x[{rd}] = _r;" if rd != 31 else ""
            return (
                f"{{ uint64_t _a = (uint64_t)({lhs}), _b = {b_init}, "
                f"_cin = (uint64_t)(fl_c != 0), _s1 = _a + _b, _r = _s1 + _cin; "
                f"{fl}{dst} }}"
            )
        b_init = f"(~(uint32_t)({rhs}))" if is_sub else f"(uint32_t)({rhs})"
        fl = (
            "fl_n = (int)(_r >> 31); fl_z = (_r == 0); "
            "fl_c = (int)(_u >> 32); "
            "fl_v = (int)((~(_a ^ _b) & (_a ^ _r)) >> 31); "
            if set_flags
            else ""
        )
        dst = f"x[{rd}] = (uint64_t)_r;" if rd != 31 else ""
        return (
            f"{{ uint32_t _a = (uint32_t)({lhs}), _b = {b_init}, _cin = (uint32_t)(fl_c != 0); "
            f"uint64_t _u = (uint64_t)_a + (uint64_t)_b + (uint64_t)_cin; "
            f"uint32_t _r = (uint32_t)_u; {fl}{dst} }}"
        )

    # --- Conditional Select: CSEL / CSINC / CSINV / CSNEG ---
    if (insn & 0x1FE00800) == 0x1A800000:
        is64 = bool((insn >> 31) & 1)
        op = (insn >> 30) & 1
        o2 = (insn >> 10) & 1
        rm = (insn >> 16) & 0x1F
        cond = _cond_expr((insn >> 12) & 0xF)
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if rd == 31:
            return "/* csel xzr */"
        t_expr = _reg_read(rn, is64)
        f_base = _reg_read(rm, is64)
        if op == 0 and o2 == 0:
            f_expr = f_base
        elif op == 0 and o2 == 1:
            f_expr = f"({f_base} + 1)"
        elif op == 1 and o2 == 0:
            f_expr = f"(~{f_base})"
        else:
            f_expr = f"(0 - {f_base})"
        if is64:
            return f"x[{rd}] = {cond} ? ({t_expr}) : ({f_expr});"
        return f"x[{rd}] = (uint64_t)(uint32_t)({cond} ? ({t_expr}) : ({f_expr}));"

    # --- Data-Processing (2 source): LSLV / LSRV / ASRV ---
    if (insn & 0x7FE0F000) == 0x1AC02000:
        is64 = bool((insn >> 31) & 1)
        op2 = (insn >> 10) & 0x3
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if rd == 31:
            return "/* shiftv xzr */"
        mask = 63 if is64 else 31
        lhs = _reg_read(rn, is64)
        sh = f"({_reg_read(rm, is64)} & {mask}u)"
        if op2 == 0:
            expr = f"({lhs} << {sh})"
        elif op2 == 1:
            expr = f"({lhs} >> {sh})"
        elif op2 == 2:
            stype = "int64_t" if is64 else "int32_t"
            utype = "uint64_t" if is64 else "uint32_t"
            expr = f"(({utype})(({stype})({lhs}) >> {sh}))"
        else:
            w = 64 if is64 else 32
            utype = "uint64_t" if is64 else "uint32_t"
            rhs = _reg_read(rm, is64)
            res_expr = "_res" if is64 else "(uint64_t)_res"
            return (
                f"{{ {utype} _v = ({utype})({lhs}); unsigned _sh = (unsigned)({rhs}) & {mask}u; "
                f"{utype} _res = _sh ? (({utype})((_v >> _sh) | (_v << ({w}u - _sh)))) : _v; "
                f"x[{rd}] = {res_expr}; }}"
            )
        return f"x[{rd}] = {expr};" if is64 else f"x[{rd}] = (uint64_t)(uint32_t){expr};"

    # --- Multiply-Add / Sub (MADD / MUL / MSUB) 64-bit & 32-bit ---
    if (insn & 0x7FE00000) == 0x1B000000:
        is64 = bool((insn >> 31) & 1)
        o0 = bool((insn >> 15) & 1)
        rm = (insn >> 16) & 0x1F
        ra = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if rd == 31:
            return "/* madd/msub xzr */"
        op = "-" if o0 else "+"
        expr = f"({_reg_read(ra, is64)} {op} ({_reg_read(rn, is64)} * {_reg_read(rm, is64)}))"
        return f"x[{rd}] = {expr};" if is64 else f"x[{rd}] = (uint64_t)(uint32_t){expr};"

    # --- Load/Store Pair 64-bit: STP / LDP (signed offset, pre-index, post-index) ---
    if (insn & 0xFE000000) == 0xA8000000 and ((insn >> 23) & 0x3) != 0:
        is_load = bool((insn >> 22) & 1)
        mode = (insn >> 23) & 0x3  # 1=post-index, 2=signed-offset, 3=pre-index
        imm7 = _sign_extend((insn >> 15) & 0x7F, 7) * 8
        rt2 = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base_var = "sp" if rn == 31 else f"x[{rn}]"
        addr_expr = f"({base_var})" if mode == 1 else f"(uint64_t)((int64_t)({base_var}) + {imm7}LL)"
        stmts = [f"{{ uint64_t _ea = {addr_expr};"]
        if is_load:
            if rt != 31:
                stmts.append(f"x[{rt}] = *(const uint64_t *)(gb + _ea);")
            if rt2 != 31:
                stmts.append(f"x[{rt2}] = *(const uint64_t *)(gb + (_ea + 8ULL));")
        else:
            stmts.append(f"*(uint64_t *)(gb + _ea) = {_reg_read(rt)};")
            stmts.append(f"*(uint64_t *)(gb + (_ea + 8ULL)) = {_reg_read(rt2)};")
        if mode in (1, 3):
            stmts.append(f"{base_var} = (uint64_t)((int64_t)({base_var}) + {imm7}LL);")
        stmts.append("}")
        return " ".join(stmts)

    # --- Load/Store Unsigned Offset: 8-bit, 16-bit, 32-bit, 64-bit ---
    if (insn & 0x3F000000) == 0x39000000 and not (((insn >> 23) & 1) and ((insn >> 30) & 3) == 3):
        size = (insn >> 30) & 0x3  # 0=1B, 1=2B, 2=4B, 3=8B
        is_load = bool((insn >> 22) & 1)
        scale = 1 << size
        off = ((insn >> 10) & 0xFFF) * scale
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base_expr = "sp" if rn == 31 else f"x[{rn}]"
        ctype = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
        ea = f"((({base_expr}) + {off}ULL))"
        if (insn >> 23) & 1 and size < 3:  # LDRS{B,H,W} unsigned offset
            st = {0: "int8_t", 1: "int16_t", 2: "int32_t"}[size]
            cast = "uint32_t" if (insn >> 22) & 1 else "uint64_t"
            return f"x[{rt}] = (uint64_t)({cast})(int64_t)({st})(*(const {ctype} *)(gb + {ea}));" if rt != 31 else "/* ldrs wzr */"
        if is_load:
            if rt == 31:
                return "/* ldr xzr */"
            return f"x[{rt}] = (uint64_t)(*(const {ctype} *)(gb + {ea}));"
        return f"*(({ctype} *)(gb + {ea})) = ({ctype})({_reg_read(rt, size == 3)});"

    # BR Xn (intra-function jump table switch if valid_labels match, else tail-call via recomp_call_pc)
    if (insn & 0xFFFFFC1F) == 0xD61F0000:
        tgt_expr = _reg_read((insn >> 5) & 0x1F)
        if label_set:
            cases = " ".join(f"case 0x{lbl:X}ULL: goto L_{lbl:010X};" for lbl in sorted(label_set))
            barrier = f"{_BACKWARD_MEM_BARRIER} " if any(lbl <= pc for lbl in label_set) else ""
            return f"{barrier}switch ({tgt_expr}) {{ {cases} default: return recomp_call_pc(api, {tgt_expr}, x, sp); }}"
        return f"return recomp_call_pc(api, {tgt_expr}, x, sp);"
    if (insn & 0xFFFFFC1F) == 0xD63F0000:
        return f"{{ uint64_t _t = {_reg_read((insn >> 5) & 0x1F)}; x[30] = 0x{pc + 4:X}ULL; x[0] = recomp_call_pc(api, _t, x, sp); }}"

    # --- Logical immediate: AND/ORR/EOR/ANDS (incl. MOV/TST aliases) ---
    if (insn & 0x1F800000) == 0x12000000:
        sf = (insn >> 31) & 1
        opc = (insn >> 29) & 3
        mask = decode_bit_masks((insn >> 22) & 1, (insn >> 10) & 0x3F, (insn >> 16) & 0x3F, bool(sf))
        if mask is not None:
            rn = (insn >> 5) & 0x1F
            rd = insn & 0x1F
            lhs = _reg_read(rn, bool(sf))
            op = {0: "&", 1: "|", 2: "^", 3: "&"}[opc]
            expr = f"({lhs} {op} 0x{mask:X}ULL)"
            if not sf:
                expr = f"((uint64_t)(uint32_t){expr})"
            if opc == 3:
                fl = [f"{{ uint64_t _r = {expr};"]
                fl.append(f"fl_n = {'(_r >> 63)' if sf else '((_r >> 31) & 1)'}; fl_z = (_r == 0); fl_c = 0; fl_v = 0;")
                if rd != 31:
                    fl.append(f"x[{rd}] = _r;")
                fl.append("}")
                return " ".join(fl)
            if rd == 31:
                return f"sp = {expr};"
            return f"x[{rd}] = {expr};"

    # --- BFM (BFI / BFXIL aliases) ---
    if (insn & 0x7F800000) == 0x33000000:
        sf = (insn >> 31) & 1
        immr = (insn >> 16) & 0x3F
        imms = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        width = 64 if sf else 32
        if immr >= width or imms >= width:
            return None
        if rd == 31:
            return "/* bfm to xzr */"
        src = f"(uint64_t){_reg_read(rn, bool(sf))}"
        if imms >= immr:
            w = imms - immr + 1
            wmask = (1 << w) - 1
            field = f"((({src}) >> {immr}) & 0x{wmask:X}ULL)"
            mask = wmask
        else:
            w = imms + 1
            sh = width - immr
            wmask = (1 << w) - 1
            field = f"((({src}) & 0x{wmask:X}ULL) << {sh})"
            mask = wmask << sh
        res = f"((x[{rd}] & ~0x{mask:X}ULL) | {field})"
        return f"x[{rd}] = {res};" if sf else f"x[{rd}] = (uint64_t)(uint32_t){res};"

    # --- Bitfield: SBFM / BFM / UBFM (LSL/LSR/ASR/UBFX/SBFX/UXTB/SXTW aliases) ---
    if (insn & 0x1F800000) == 0x13000000:
        sf = (insn >> 31) & 1
        opc = (insn >> 29) & 3
        immr = (insn >> 16) & 0x3F
        imms = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if opc != 1 and rd != 31:
            width = 64 if sf else 32
            src = _reg_read(rn, bool(sf))
            if imms >= immr:
                w = imms - immr + 1
                field = f"(((uint64_t){src} >> {immr}) & 0x{(1 << w) - 1:X}ULL)"
                if opc == 0:  # SBFM: sign-extend field
                    expr = f"((uint64_t)((int64_t)({field} << {64 - w}) >> {64 - w}))"
                    if not sf:
                        expr = f"((uint64_t)(uint32_t){expr})"
                else:
                    expr = field
            else:
                w = imms + 1
                sh = width - immr
                field = f"(((uint64_t){src} & 0x{(1 << w) - 1:X}ULL) << {sh})"
                if opc == 0:
                    expr = f"((uint64_t)((int64_t)({field} << {64 - w - sh}) >> {64 - w - sh}))"
                    if not sf:
                        expr = f"((uint64_t)(uint32_t){expr})"
                else:
                    expr = field
            return f"x[{rd}] = {expr};"

    # --- Extract: EXTR (including ROR #imm alias when Rm == Rn) ---
    if (insn & 0x7FA00000) == 0x13800000:
        sf = (insn >> 31) & 1
        n_bit = (insn >> 22) & 1
        imms = (insn >> 10) & 0x3F
        width = 64 if sf else 32
        if n_bit == sf and imms < width:
            rm = (insn >> 16) & 0x1F
            rn = (insn >> 5) & 0x1F
            rd = insn & 0x1F
            if rd == 31:
                return "/* extr xzr */"
            rm_expr = _reg_read(rm, bool(sf))
            if imms == 0:
                return f"x[{rd}] = {rm_expr};" if sf else f"x[{rd}] = (uint64_t){rm_expr};"
            rn_expr = _reg_read(rn, bool(sf))
            if sf:
                return f"x[{rd}] = (({rm_expr}) >> {imms}) | (({rn_expr}) << {64 - imms});"
            return f"x[{rd}] = (uint64_t)(uint32_t)((({rm_expr}) >> {imms}) | (({rn_expr}) << {32 - imms}));"

    # --- Load/Store Pair 32-bit: STP / LDP (W regs) and LDPSW ---
    if ((insn & 0xFE000000) == 0x28000000 or (insn & 0xFE000000) == 0x68000000) and ((insn >> 23) & 0x3) != 0:
        is_ldpsw = (insn & 0xFE000000) == 0x68000000
        is_load = bool((insn >> 22) & 1)
        if is_ldpsw and not is_load:
            return None
        mode = (insn >> 23) & 0x3
        imm7 = _sign_extend((insn >> 15) & 0x7F, 7) * 4
        rt2 = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base_var = "sp" if rn == 31 else f"x[{rn}]"
        addr_expr = f"({base_var})" if mode == 1 else f"(uint64_t)((int64_t)({base_var}) + {imm7}LL)"
        stmts = [f"{{ uint64_t _ea = {addr_expr};"]
        if is_load:
            for r, off in ((rt, 0), (rt2, 4)):
                if r == 31:
                    continue
                m = f"*(const uint32_t *)(gb + (_ea + {off}ULL))"
                if is_ldpsw:
                    stmts.append(f"x[{r}] = (uint64_t)(int64_t)(int32_t){m};")
                else:
                    stmts.append(f"x[{r}] = (uint64_t){m};")
        else:
            stmts.append(f"*(uint32_t *)(gb + _ea) = (uint32_t){_reg_read(rt, False)};")
            stmts.append(f"*(uint32_t *)(gb + (_ea + 4ULL)) = (uint32_t){_reg_read(rt2, False)};")
        if mode in (1, 3):
            stmts.append(f"{base_var} = (uint64_t)((int64_t)({base_var}) + {imm7}LL);")
        stmts.append("}")
        return " ".join(stmts)

    # --- Conditional Compare: CCMN / CCMP (immediate and register) ---
    if (insn & 0x3FE00410) == 0x3A400000:
        is64 = bool((insn >> 31) & 1)
        is_sub = bool((insn >> 30) & 1)  # 1 = CCMP, 0 = CCMN
        is_imm = bool((insn >> 11) & 1)
        cond = (insn >> 12) & 0xF
        rn = (insn >> 5) & 0x1F
        nzcv = insn & 0xF
        rm_f = (insn >> 16) & 0x1F
        lhs = _reg_read(rn, is64)
        rhs = f"{rm_f}ULL" if is_imm else _reg_read(rm_f, is64)
        flags = _emit_sub_flags(lhs, rhs, "", is64) if is_sub else _emit_add_flags(lhs, rhs, "", is64)
        return (
            f"if ({_cond_expr(cond)}) {{ {flags} }} else {{ "
            f"fl_n = {(nzcv >> 3) & 1}; fl_z = {(nzcv >> 2) & 1}; fl_c = {(nzcv >> 1) & 1}; fl_v = {nzcv & 1}; }}"
        )

    # CLREX
    if (insn & 0xFFFFF0FF) == 0xD503305F:
        return "recomp_xaddr = ~0ULL;"

    # --- Widening multiply-add: SMADDL/UMADDL/SMSUBL/UMSUBL, SMULH/UMULH ---
    if (insn & 0xFF000000) == 0x9B000000 and ((insn >> 21) & 7) != 0:
        op31 = (insn >> 21) & 7
        rm = (insn >> 16) & 0x1F
        ra = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if rd == 31:
            return "/* mul -> xzr */"
        if op31 in (1, 5):
            sub = (insn >> 15) & 1
            if op31 == 1:
                prod = f"(uint64_t)((int64_t)(int32_t){_reg_read(rn, False)} * (int64_t)(int32_t){_reg_read(rm, False)})"
            else:
                prod = f"((uint64_t)(uint32_t){_reg_read(rn, False)} * (uint64_t)(uint32_t){_reg_read(rm, False)})"
            return f"x[{rd}] = {_reg_read(ra)} {'-' if sub else '+'} {prod};"
        if op31 == 6:
            return f"x[{rd}] = (uint64_t)(((unsigned __int128){_reg_read(rn)} * (unsigned __int128){_reg_read(rm)}) >> 64);"
        if op31 == 2:
            return f"x[{rd}] = (uint64_t)(((__int128)(int64_t){_reg_read(rn)} * (__int128)(int64_t){_reg_read(rm)}) >> 64);"

    # --- UDIV / SDIV (divide by zero yields 0; INT_MIN / -1 wraps) ---
    if (insn & 0x7FE0F800) == 0x1AC00800:
        sf = (insn >> 31) & 1
        sdiv = (insn >> 10) & 1
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if rd == 31:
            return "/* div -> xzr */"
        a, b = _reg_read(rn, bool(sf)), _reg_read(rm, bool(sf))
        t, st = ("uint64_t", "int64_t") if sf else ("uint32_t", "int32_t")
        if sdiv:
            e = (f"{{ {st} _a = ({st}){a}, _b = ({st}){b}; "
                 f"x[{rd}] = (uint64_t)({t})(_b == 0 ? 0 : (_b == -1 ? ({st})(0 - ({t})_a) : _a / _b)); }}")
        else:
            e = f"{{ {t} _a = ({t}){a}, _b = ({t}){b}; x[{rd}] = (uint64_t)({t})(_b == 0 ? 0 : _a / _b); }}"
        return e

    # --- Load/store exclusive & acquire/release: LDXR/LDAXR/STXR/STLXR/LDAR/STLR ---
    if (insn & 0x3F000000) == 0x08000000 and not ((insn >> 21) & 1):
        size = (insn >> 30) & 3
        o2 = (insn >> 23) & 1
        load = (insn >> 22) & 1
        rs = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
        base = "sp" if rn == 31 else f"x[{rn}]"
        mem = f"(({ct} *)(gb + _ea))"
        pre = f"{{ uint64_t _ea = {base};"
        if not o2 and load:      # LDXR / LDAXR
            return (f"{pre} {ct} _v = __atomic_load_n({mem}, __ATOMIC_SEQ_CST); recomp_xaddr = _ea; recomp_xval = _v; "
                    + (f"x[{rt}] = (uint64_t)_v; " if rt != 31 else "") + "}")
        if not o2 and not load:  # STXR / STLXR
            val = _reg_read(rt, size == 3)
            st = f"x[{rs}] = _ok ? 0 : 1;" if rs != 31 else ""
            return (f"{pre} {ct} _exp = ({ct})recomp_xval; int _ok = (recomp_xaddr == _ea) && "
                    f"__atomic_compare_exchange_n({mem}, &_exp, ({ct}){val}, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); "
                    f"recomp_xaddr = ~0ULL; {st} }}")
        if o2 and load:          # LDAR / LDLAR
            return f"{pre} " + (f"x[{rt}] = (uint64_t)__atomic_load_n({mem}, __ATOMIC_SEQ_CST); " if rt != 31 else "") + "}"
        if o2 and not load:      # STLR / STLLR
            return f"{pre} __atomic_store_n({mem}, ({ct}){_reg_read(rt, size == 3)}, __ATOMIC_SEQ_CST); }}"

    # --- CAS family (LSE): CAS/CASA/CASL/CASAL ---
    if (insn & 0x3FA07C00) == 0x08A07C00:
        size = (insn >> 30) & 3
        rs = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
        base = "sp" if rn == 31 else f"x[{rn}]"
        return (f"{{ {ct} *_p = ({ct} *)(gb + {base}); {ct} _e = ({ct}){_reg_read(rs, size == 3)}; "
                f"__atomic_compare_exchange_n(_p, &_e, ({ct}){_reg_read(rt, size == 3)}, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); "
                + (f"x[{rs}] = (uint64_t)_e; " if rs != 31 else "") + "}")

    # --- Prefetch memory hints: PRFM (imm / reg) and PRFUM (unscaled) ---
    if (insn & 0xFFC00000) == 0xF9800000 or (insn & 0xFFE00C00) == 0xF8A00800:
        return "/* prfm no-op */"
    if (insn & 0xFFE00C00) == 0xF8800000:
        return "/* prfum no-op */"

    # --- Memory Tagging Extension tag stores: STG / STZG / ST2G / STZ2G ---
    if (insn & 0xFF200000) == 0xD9200000:
        mode = (insn >> 10) & 3
        if mode != 0:
            if mode in (1, 3):
                rn = (insn >> 5) & 0x1F
                imm9 = _sign_extend((insn >> 12) & 0x1FF, 9) * 16
                base = "sp" if rn == 31 else f"x[{rn}]"
                return f"{base} = {base} + (uint64_t)(int64_t){imm9}LL; /* stg mte tag no-op */"
            return "/* stg mte tag no-op */"

    # --- Single LDR/STR family: register-offset, unscaled (LDUR), pre/post-index; incl. LDRSB/H/W ---
    # (V=0 required: FP/SIMD unscaled loads share this space and are handled below)
    if (insn & 0x3F200000) == 0x38000000 or (insn & 0x3F200C00) == 0x38200800:
        size = (insn >> 30) & 3
        opc = (insn >> 22) & 3
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base = "sp" if rn == 31 else f"x[{rn}]"
        ctype = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
        wb = None
        if (insn >> 21) & 1:  # register offset
            rm = (insn >> 16) & 0x1F
            option = (insn >> 13) & 7
            sh = size if (insn >> 12) & 1 else 0
            if option not in (2, 3, 6, 7):
                return f"/* unhandled a64 0x{insn:08X} @ 0x{pc:X} */"
            rmv = _reg_read(rm)
            if option == 2:
                rmv = f"((uint64_t)(uint32_t){rmv})"
            elif option == 6:
                rmv = f"((uint64_t)(int64_t)(int32_t){rmv})"
            ea = f"({base} + ({rmv} << {sh}))"
        else:
            imm9 = _sign_extend((insn >> 12) & 0x1FF, 9)
            mode = (insn >> 10) & 3
            if mode == 1:      # post-index
                ea = base; wb = f"{base} = {base} + (uint64_t)(int64_t){imm9}LL;"
            elif mode == 3:    # pre-index
                ea = f"({base} + (uint64_t)(int64_t){imm9}LL)"; wb = f"{base} = _ea;"
            elif mode == 0:    # unscaled
                ea = f"({base} + (uint64_t)(int64_t){imm9}LL)"
            else:
                return f"/* unhandled a64 0x{insn:08X} @ 0x{pc:X} */"
        mem = f"(*({ctype} *)(gb + _ea))"
        out = [f"{{ uint64_t _ea = {ea};"]
        if opc == 0:
            out.append(f"{mem} = ({ctype}){_reg_read(rt, size == 3)};")
        elif opc == 1:
            if rt != 31:
                out.append(f"x[{rt}] = (uint64_t){mem};")
        else:  # signed loads: opc 2 -> 64-bit dest, opc 3 -> 32-bit dest
            if size == 3 or (opc == 3 and size == 2):
                return f"/* unhandled a64 0x{insn:08X} @ 0x{pc:X} */"
            st = {0: "int8_t", 1: "int16_t", 2: "int32_t"}[size]
            if rt != 31:
                cast = "uint64_t" if opc == 2 else "uint32_t"
                out.append(f"x[{rt}] = (uint64_t)({cast})(int64_t)({st}){mem};")
        if wb:
            out.append(wb)
        out.append("}")
        return " ".join(out)

    fp_stmt = decode_fp_neon_instruction(insn, pc)
    if fp_stmt is not None:
        return fp_stmt

    return f"/* unhandled a64 0x{insn:08X} @ 0x{pc:X} */"


def _decode_fp_imm8_bits(imm8: int, is_double: bool) -> int:
    """Decode ARM64 8-bit floating-point immediate to raw IEEE-754 uint32/uint64 bits."""
    a = (imm8 >> 7) & 1
    b = (imm8 >> 6) & 1
    cdefgh = imm8 & 0x3F
    not_b = b ^ 1
    if not is_double:
        exp = (not_b << 7) | ((0x1F if b else 0) << 2) | ((cdefgh >> 4) & 3)
        frac = (cdefgh & 0xF) << 19
        return (a << 31) | (exp << 23) | frac
    exp = (not_b << 10) | ((0xFF if b else 0) << 2) | ((cdefgh >> 4) & 3)
    frac = (cdefgh & 0xF) << 48
    return (a << 63) | (exp << 52) | frac


def _emit_fp_ldst_body(rt: int, elem_bytes: int, is_load: bool, addr_expr: str) -> str:
    if is_load:
        if elem_bytes == 16:
            return f"memcpy(&recomp_v[{rt}], (const void *)(gb + {addr_expr}), 16);"
        ct = {1: "uint8_t", 2: "uint16_t", 4: "uint32_t", 8: "uint64_t"}[elem_bytes]
        fld = {1: "b[0]", 2: "h[0]", 4: "w[0]", 8: "d[0]"}[elem_bytes]
        return (
            f"recomp_v[{rt}].d[0] = 0ULL; recomp_v[{rt}].d[1] = 0ULL; "
            f"recomp_v[{rt}].{fld} = *({ct} *)(gb + {addr_expr});"
        )
    if elem_bytes == 16:
        return f"memcpy((void *)(gb + {addr_expr}), &recomp_v[{rt}], 16);"
    ct = {1: "uint8_t", 2: "uint16_t", 4: "uint32_t", 8: "uint64_t"}[elem_bytes]
    fld = {1: "b[0]", 2: "h[0]", 4: "w[0]", 8: "d[0]"}[elem_bytes]
    return f"*({ct} *)(gb + {addr_expr}) = recomp_v[{rt}].{fld};"


def _emit_fp_sat_cast(val_expr: str, is64: bool, signed: bool, rmode_fn: str) -> str:
    """Return C99 expression converting double `_v = rmode_fn(val_expr)` with ARM64 saturation."""
    if signed:
        if is64:
            clamp, lo, sat_hi, sat_lo, dst = "9223372036854775808.0", "-9223372036854775808.0", "INT64_MAX", "INT64_MIN", "int64_t"
            ut = "uint64_t"
        else:
            clamp, lo, sat_hi, sat_lo, dst = "2147483648.0", "-2147483648.0", "INT32_MAX", "INT32_MIN", "int32_t"
            ut = "uint32_t"
        return (
            f"({ut})({dst})(isnan(_v) ? 0 : (_v >= {clamp} ? {sat_hi} : (_v < {lo} ? {sat_lo} : ({dst})_v)))"
        )
    if is64:
        clamp, sat_hi, dst = "18446744073709551616.0", "UINT64_MAX", "uint64_t"
    else:
        clamp, sat_hi, dst = "4294967296.0", "4294967295u", "uint32_t"
    return f"({dst})(isnan(_v) || _v <= 0.0 ? 0 : (_v >= {clamp} ? {sat_hi} : ({dst})_v))"


_FP_INT_RMODE_TABLE = {
    (0, 0): ("nearbyint", True),   # FCVTNS
    (0, 1): ("nearbyint", False),  # FCVTNU
    (0, 4): ("round", True),       # FCVTAS
    (0, 5): ("round", False),      # FCVTAU
    (1, 0): ("ceil", True),        # FCVTPS
    (1, 1): ("ceil", False),       # FCVTPU
    (2, 0): ("floor", True),       # FCVTMS
    (2, 1): ("floor", False),      # FCVTMU
    (3, 0): ("trunc", True),       # FCVTZS
    (3, 1): ("trunc", False),      # FCVTZU
}

_SCALAR_FRINT_TABLE = {
    8: "nearbyint",   # FRINTN
    9: "ceil",        # FRINTP
    10: "floor",      # FRINTM
    11: "trunc",      # FRINTZ
    12: "round",      # FRINTA
    14: "rint",       # FRINTX
    15: "nearbyint",  # FRINTI
}

_ADVSIMD_2REG_FP_TABLE = {
    # (u, opcode, size_hi): (kind, arg1, arg2)
    # size_hi == 0 (size 0=S, 1=D)
    (0, 0x18, 0): ("frint", "nearbyint", False),
    (0, 0x19, 0): ("frint", "floor", False),
    (1, 0x18, 0): ("frint", "round", False),
    (1, 0x19, 0): ("frint", "rint", False),
    (0, 0x1A, 0): ("fcvt", "nearbyint", True),
    (1, 0x1A, 0): ("fcvt", "nearbyint", False),
    (0, 0x1B, 0): ("fcvt", "floor", True),
    (1, 0x1B, 0): ("fcvt", "floor", False),
    (0, 0x1C, 0): ("fcvt", "round", True),
    (1, 0x1C, 0): ("fcvt", "round", False),
    (0, 0x1D, 0): ("cvtf", "", True),
    (1, 0x1D, 0): ("cvtf", "", False),
    # size_hi == 1 (size 2=S, 3=D)
    (0, 0x18, 1): ("frint", "ceil", False),
    (0, 0x19, 1): ("frint", "trunc", False),
    (1, 0x19, 1): ("frint", "nearbyint", False),
    (0, 0x1A, 1): ("fcvt", "ceil", True),
    (1, 0x1A, 1): ("fcvt", "ceil", False),
    (0, 0x1B, 1): ("fcvt", "trunc", True),
    (1, 0x1B, 1): ("fcvt", "trunc", False),
    (0, 0x1D, 1): ("frecpe", "", False),
    (1, 0x1D, 1): ("frsqrte", "", False),
}


def _emit_fp_minmax_body(x_var: str, y_var: str, is_max: bool, is_nan_num: bool) -> str:
    """Return C99 NaN-aware min/max expression over pre-evaluated floats/doubles `x_var`, `y_var`."""
    cmp_op = ">" if is_max else "<"
    z_pref = f"!signbit({x_var})" if is_max else f"signbit({x_var})"
    sel = f"(({x_var} {cmp_op} {y_var} || ({x_var} == {y_var} && {z_pref})) ? {x_var} : {y_var})"
    if is_nan_num:
        return f"(isnan({x_var}) ? {y_var} : (isnan({y_var}) ? {x_var} : {sel}))"
    return f"((isnan({x_var}) || isnan({y_var})) ? ({x_var} + {y_var}) : {sel})"


def _emit_sqdmulh_body(a_expr: str, b_expr: str, size: int, is_rounding: bool) -> str:
    """Return C99 statements computing signed saturating doubling multiply high into `_r`."""
    smin = "INT16_MIN" if size == 1 else "INT32_MIN"
    smax = "INT16_MAX" if size == 1 else "INT32_MAX"
    ct = "uint16_t" if size == 1 else "uint32_t"
    sh = "15" if size == 1 else "31"
    rnd = " + 16384LL" if (is_rounding and size == 1) else (" + 1073741824LL" if is_rounding else "")
    return (
        f"int64_t _a = (int64_t)({a_expr}), _b = (int64_t)({b_expr}); "
        f"{ct} _r = ({ct})((_a == {smin} && _b == {smin}) ? {smax} : (((_a * _b){rnd}) >> {sh}));"
    )


def _emit_sat_addsub_body(a_expr: str, b_expr: str, size: int, is_sub: bool, is_unsigned: bool) -> str:
    """Return C99 statements computing saturating add/sub into `uint64_t _res` without signed UB."""
    if size == 3:
        if is_unsigned:
            if is_sub:
                return f"uint64_t _a = {a_expr}, _b = {b_expr}; uint64_t _res = (_a < _b) ? 0ULL : (_a - _b);"
            return f"uint64_t _a = {a_expr}, _s = _a + {b_expr}; uint64_t _res = (_s < _a) ? UINT64_MAX : _s;"
        if is_sub:
            return (
                f"int64_t _a = {a_expr}, _b = {b_expr}; uint64_t _d = (uint64_t)_a - (uint64_t)_b; "
                f"uint64_t _res = ((((uint64_t)_a ^ (uint64_t)_b) & ((uint64_t)_a ^ _d)) >> 63) "
                f"? (_a < 0 ? (uint64_t)INT64_MIN : (uint64_t)INT64_MAX) : _d;"
            )
        return (
            f"int64_t _a = {a_expr}, _b = {b_expr}; uint64_t _s = (uint64_t)_a + (uint64_t)_b; "
            f"uint64_t _res = ((~((uint64_t)_a ^ (uint64_t)_b) & ((uint64_t)_a ^ _s)) >> 63) "
            f"? (_a < 0 ? (uint64_t)INT64_MIN : (uint64_t)INT64_MAX) : _s;"
        )
    if is_unsigned:
        umax = {0: "0xFFULL", 1: "0xFFFFULL", 2: "0xFFFFFFFFULL"}[size]
        if is_sub:
            return f"uint64_t _a = (uint64_t)({a_expr}), _b = (uint64_t)({b_expr}); uint64_t _res = (_a < _b) ? 0ULL : (_a - _b);"
        return f"uint64_t _s = (uint64_t)({a_expr}) + (uint64_t)({b_expr}); uint64_t _res = (_s > {umax}) ? {umax} : _s;"
    smin = {0: "-128LL", 1: "-32768LL", 2: "(-2147483647LL - 1LL)"}[size]
    smax = {0: "127LL", 1: "32767LL", 2: "2147483647LL"}[size]
    op = "-" if is_sub else "+"
    return (
        f"int64_t _s = (int64_t)({a_expr}) {op} (int64_t)({b_expr}); "
        f"uint64_t _res = (_s > {smax}) ? (uint64_t){smax} : (_s < {smin} ? (uint64_t){smin} : (uint64_t)_s);"
    )


def _emit_sat_lshift_body(src_expr: str, sh_expr: str, size: int, signed_src: bool, signed_dst: bool) -> str:
    """Return C99 statements computing saturating left shift (`sh >= 0`) into `uint64_t _r` without UB."""
    esize = 8 << size
    umax = {0: "0xFFULL", 1: "0xFFFFULL", 2: "0xFFFFFFFFULL", 3: "UINT64_MAX"}[size]
    if not signed_src:
        return (
            f"uint64_t _u = (uint64_t)({src_expr}); uint64_t _r; "
            f"if (_u == 0ULL) _r = 0ULL; "
            f"else if (({sh_expr}) >= {esize} || _u > ({umax} >> ({sh_expr}))) _r = {umax}; "
            f"else _r = _u << ({sh_expr});"
        )
    if not signed_dst:
        return (
            f"int64_t _sv = (int64_t)({src_expr}); uint64_t _r; "
            f"if (_sv <= 0LL) _r = 0ULL; "
            f"else if (({sh_expr}) >= {esize} || (uint64_t)_sv > ({umax} >> ({sh_expr}))) _r = {umax}; "
            f"else _r = (uint64_t)_sv << ({sh_expr});"
        )
    smax_u = {0: "0x7FULL", 1: "0x7FFFULL", 2: "0x7FFFFFFFULL", 3: "0x7FFFFFFFFFFFFFFFULL"}[size]
    smin_u = {0: "0x80ULL", 1: "0x8000ULL", 2: "0x80000000ULL", 3: "0x8000000000000000ULL"}[size]
    return (
        f"int64_t _sv = (int64_t)({src_expr}); uint64_t _r; "
        f"if (_sv == 0LL || ({sh_expr}) == 0) _r = (uint64_t)_sv; "
        f"else if (_sv > 0LL) _r = (({sh_expr}) >= {esize} || (uint64_t)_sv > ({smax_u} >> ({sh_expr}))) ? {smax_u} : ((uint64_t)_sv << ({sh_expr})); "
        f"else {{ uint64_t _mag = 0ULL - (uint64_t)_sv; "
        f"_r = (({sh_expr}) >= {esize} || _mag > ({smin_u} >> ({sh_expr}))) ? {smin_u} : (0ULL - (_mag << ({sh_expr}))); }}"
    )


def _emit_narrow_clamp_expr(val_var: str, dst_size: int, signed_src: bool, signed_dst: bool) -> str:
    """Return C99 saturation expression narrowing `val_var` to `dst_size` (`0=B, 1=H, 2=S`)."""
    dt = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t"}[dst_size]
    umax = {0: "255ULL", 1: "65535ULL", 2: "4294967295ULL"}[dst_size]
    if not signed_src:
        return f"({dt})({val_var} > {umax} ? {umax} : {val_var})"
    if not signed_dst:
        umax_s = {0: "255LL", 1: "65535LL", 2: "4294967295LL"}[dst_size]
        return f"({dt})({val_var} < 0LL ? 0LL : ({val_var} > {umax_s} ? {umax_s} : {val_var}))"
    smin = {0: "-128LL", 1: "-32768LL", 2: "(-2147483647LL - 1LL)"}[dst_size]
    smax = {0: "127LL", 1: "32767LL", 2: "2147483647LL"}[dst_size]
    return f"({dt})(int64_t)({val_var} < {smin} ? {smin} : ({val_var} > {smax} ? {smax} : {val_var}))"


RECOMP_CRYPTO_HELPERS_C = """#ifndef RECOMP_CRYPTO_HELPERS_DEFINED
#define RECOMP_CRYPTO_HELPERS_DEFINED
static inline uint32_t _recomp_rol32(uint32_t v, unsigned n) {
  unsigned s = n & 31u;
  return s ? ((v << s) | (v >> (32u - s))) : v;
}
static inline uint32_t _recomp_ror32(uint32_t v, unsigned n) {
  unsigned s = n & 31u;
  return s ? ((v >> s) | (v << (32u - s))) : v;
}
static inline uint8_t _recomp_aes_sbox(uint8_t x) {
  static const uint8_t sb[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
  };
  return sb[x];
}
static inline uint8_t _recomp_aes_inv_sbox(uint8_t x) {
  static const uint8_t isb[256] = {
    0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
    0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
    0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
    0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
    0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
    0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
    0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
    0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
    0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
    0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
    0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
    0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
    0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
    0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
    0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
    0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d
  };
  return isb[x];
}
static inline uint8_t _recomp_aes_xtime(uint8_t a) {
  return (uint8_t)((a << 1) ^ ((a & 0x80u) ? 0x1Bu : 0u));
}
static inline recomp_vreg_t recomp_aes_e(recomp_vreg_t d, recomp_vreg_t n) {
  static const uint8_t sr[16] = {0,5,10,15,4,9,14,3,8,13,2,7,12,1,6,11};
  recomp_vreg_t r = {0};
  for (int i = 0; i < 16; i++) r.b[i] = _recomp_aes_sbox((uint8_t)(d.b[sr[i]] ^ n.b[sr[i]]));
  return r;
}
static inline recomp_vreg_t recomp_aes_d(recomp_vreg_t d, recomp_vreg_t n) {
  static const uint8_t isr[16] = {0,13,10,7,4,1,14,11,8,5,2,15,12,9,6,3};
  recomp_vreg_t r = {0};
  for (int i = 0; i < 16; i++) r.b[i] = _recomp_aes_inv_sbox((uint8_t)(d.b[isr[i]] ^ n.b[isr[i]]));
  return r;
}
static inline recomp_vreg_t recomp_aes_mc(recomp_vreg_t n) {
  recomp_vreg_t r = {0};
  for (int c = 0; c < 4; c++) {
    int p = c * 4;
    uint8_t a0 = n.b[p], a1 = n.b[p + 1], a2 = n.b[p + 2], a3 = n.b[p + 3];
    uint8_t t = (uint8_t)(a0 ^ a1 ^ a2 ^ a3);
    r.b[p]     = (uint8_t)(a0 ^ t ^ _recomp_aes_xtime((uint8_t)(a0 ^ a1)));
    r.b[p + 1] = (uint8_t)(a1 ^ t ^ _recomp_aes_xtime((uint8_t)(a1 ^ a2)));
    r.b[p + 2] = (uint8_t)(a2 ^ t ^ _recomp_aes_xtime((uint8_t)(a2 ^ a3)));
    r.b[p + 3] = (uint8_t)(a3 ^ t ^ _recomp_aes_xtime((uint8_t)(a3 ^ a0)));
  }
  return r;
}
static inline recomp_vreg_t recomp_aes_imc(recomp_vreg_t n) {
  recomp_vreg_t pre = {0};
  for (int c = 0; c < 4; c++) {
    int p = c * 4;
    uint8_t u = _recomp_aes_xtime(_recomp_aes_xtime((uint8_t)(n.b[p] ^ n.b[p + 2])));
    uint8_t v = _recomp_aes_xtime(_recomp_aes_xtime((uint8_t)(n.b[p + 1] ^ n.b[p + 3])));
    pre.b[p]     = (uint8_t)(n.b[p] ^ u);
    pre.b[p + 1] = (uint8_t)(n.b[p + 1] ^ v);
    pre.b[p + 2] = (uint8_t)(n.b[p + 2] ^ u);
    pre.b[p + 3] = (uint8_t)(n.b[p + 3] ^ v);
  }
  return recomp_aes_mc(pre);
}
static inline recomp_vreg_t recomp_pmull64(uint64_t a, uint64_t b) {
  uint64_t lo = 0ULL, hi = 0ULL;
  for (int i = 0; i < 64; i++) {
    if ((b >> i) & 1ULL) {
      lo ^= (a << i);
      if (i) hi ^= (a >> (64 - i));
    }
  }
  recomp_vreg_t r = {0};
  r.d[0] = lo; r.d[1] = hi;
  return r;
}
static inline recomp_vreg_t recomp_sha1_op(recomp_vreg_t d, recomp_vreg_t n, recomp_vreg_t m, int kind) {
  uint32_t a = d.w[0], b = d.w[1], c = d.w[2], dd = d.w[3], e = n.w[0];
  for (int i = 0; i < 4; i++) {
    uint32_t f = (kind == 0) ? (dd ^ (b & (c ^ dd)))
               : (kind == 1) ? (b ^ c ^ dd)
                             : ((b & c) | ((b | c) & dd));
    uint32_t t = e + _recomp_rol32(a, 5u) + f + m.w[i];
    e = dd; dd = c; c = _recomp_rol32(b, 30u); b = a; a = t;
  }
  recomp_vreg_t r = {0};
  r.w[0] = a; r.w[1] = b; r.w[2] = c; r.w[3] = dd;
  return r;
}
static inline recomp_vreg_t recomp_sha1_su0(recomp_vreg_t d, recomp_vreg_t n, recomp_vreg_t m) {
  recomp_vreg_t r = {0};
  r.w[0] = d.w[0] ^ d.w[2] ^ m.w[0];
  r.w[1] = d.w[1] ^ d.w[3] ^ m.w[1];
  r.w[2] = d.w[2] ^ n.w[0] ^ m.w[2];
  r.w[3] = d.w[3] ^ n.w[1] ^ m.w[3];
  return r;
}
static inline recomp_vreg_t recomp_sha1_su1(recomp_vreg_t d, recomp_vreg_t n) {
  recomp_vreg_t r = {0};
  r.w[0] = _recomp_rol32(d.w[0] ^ n.w[1], 1u);
  r.w[1] = _recomp_rol32(d.w[1] ^ n.w[2], 1u);
  r.w[2] = _recomp_rol32(d.w[2] ^ n.w[3], 1u);
  r.w[3] = _recomp_rol32(d.w[3] ^ r.w[0], 1u);
  return r;
}
static inline recomp_vreg_t recomp_sha256_h(recomp_vreg_t x, recomp_vreg_t y, recomp_vreg_t w, int part1) {
  uint32_t a = x.w[0], b = x.w[1], c = x.w[2], d = x.w[3];
  uint32_t e = y.w[0], f = y.w[1], g = y.w[2], h = y.w[3];
  for (int i = 0; i < 4; i++) {
    uint32_t s1 = _recomp_ror32(e, 6u) ^ _recomp_ror32(e, 11u) ^ _recomp_ror32(e, 25u);
    uint32_t ch = g ^ (e & (f ^ g));
    uint32_t t1 = h + s1 + ch + w.w[i];
    uint32_t s0 = _recomp_ror32(a, 2u) ^ _recomp_ror32(a, 13u) ^ _recomp_ror32(a, 22u);
    uint32_t maj = (a & b) | ((a | b) & c);
    uint32_t t2 = s0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  recomp_vreg_t r = {0};
  if (part1) { r.w[0] = a; r.w[1] = b; r.w[2] = c; r.w[3] = d; }
  else { r.w[0] = e; r.w[1] = f; r.w[2] = g; r.w[3] = h; }
  return r;
}
static inline recomp_vreg_t recomp_sha256_su0(recomp_vreg_t d, recomp_vreg_t n) {
  uint32_t t[4] = {d.w[1], d.w[2], d.w[3], n.w[0]};
  recomp_vreg_t r = {0};
  for (int i = 0; i < 4; i++) {
    uint32_t s0 = _recomp_ror32(t[i], 7u) ^ _recomp_ror32(t[i], 18u) ^ (t[i] >> 3);
    r.w[i] = d.w[i] + s0;
  }
  return r;
}
static inline recomp_vreg_t recomp_sha256_su1(recomp_vreg_t d, recomp_vreg_t n, recomp_vreg_t m) {
  recomp_vreg_t r = {0};
  uint32_t p0 = _recomp_ror32(m.w[2], 17u) ^ _recomp_ror32(m.w[2], 19u) ^ (m.w[2] >> 10);
  uint32_t p1 = _recomp_ror32(m.w[3], 17u) ^ _recomp_ror32(m.w[3], 19u) ^ (m.w[3] >> 10);
  r.w[0] = d.w[0] + n.w[1] + p0;
  r.w[1] = d.w[1] + n.w[2] + p1;
  uint32_t p2 = _recomp_ror32(r.w[0], 17u) ^ _recomp_ror32(r.w[0], 19u) ^ (r.w[0] >> 10);
  uint32_t p3 = _recomp_ror32(r.w[1], 17u) ^ _recomp_ror32(r.w[1], 19u) ^ (r.w[1] >> 10);
  r.w[2] = d.w[2] + n.w[3] + p2;
  r.w[3] = d.w[3] + m.w[0] + p3;
  return r;
}
static inline float recomp_f16_to_f32(uint16_t h) {
  uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x03FFu;
  uint32_t bits;
  if (e == 0u) {
    if (m == 0u) { bits = s; }
    else {
      e = 113u;
      while ((m & 0x0400u) == 0u) { m <<= 1; e--; }
      bits = s | (e << 23) | ((m & 0x03FFu) << 13);
    }
  } else if (e == 31u) {
    bits = s | 0x7F800000u | (m ? ((m << 13) | 0x00400000u) : 0u);
  } else {
    bits = s | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f;
  memcpy(&f, &bits, 4);
  return f;
}
#endif"""


def decode_fp_neon_instruction(insn: int, pc: int) -> Optional[str]:
    """Decode ARM64 Scalar Floating-Point, Advanced SIMD (NEON), and Crypto instructions to C99."""
    # --- ARMv8 Crypto: AES (AESE/AESD/AESMC/AESIMC) ---
    if (insn & 0xFFFF0C00) == 0x4E280800:
        opc = (insn >> 12) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if opc == 4:
            return f"recomp_v[{rd}] = recomp_aes_e(recomp_v[{rd}], recomp_v[{rn}]);"
        if opc == 5:
            return f"recomp_v[{rd}] = recomp_aes_d(recomp_v[{rd}], recomp_v[{rn}]);"
        if opc == 6:
            return f"recomp_v[{rd}] = recomp_aes_mc(recomp_v[{rn}]);"
        if opc == 7:
            return f"recomp_v[{rd}] = recomp_aes_imc(recomp_v[{rn}]);"
        return None

    # --- ARMv8 Crypto: SHA 2-register (SHA1H/SHA1SU1/SHA256SU0) ---
    if (insn & 0xFFFF0C00) == 0x5E280800:
        opc = (insn >> 12) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if opc == 0:
            return f"{{ recomp_vreg_t _t = {{0}}; _t.w[0] = _recomp_rol32(recomp_v[{rn}].w[0], 30u); recomp_v[{rd}] = _t; }}"
        if opc == 1:
            return f"recomp_v[{rd}] = recomp_sha1_su1(recomp_v[{rd}], recomp_v[{rn}]);"
        if opc == 2:
            return f"recomp_v[{rd}] = recomp_sha256_su0(recomp_v[{rd}], recomp_v[{rn}]);"
        return None

    # --- ARMv8 Crypto: SHA 3-register (SHA1C/P/M, SHA1SU0, SHA256H/H2, SHA256SU1) ---
    if (insn & 0xFFE08C00) == 0x5E000000:
        opc = (insn >> 12) & 7
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if opc in (0, 1, 2):
            return f"recomp_v[{rd}] = recomp_sha1_op(recomp_v[{rd}], recomp_v[{rn}], recomp_v[{rm}], {opc});"
        if opc == 3:
            return f"recomp_v[{rd}] = recomp_sha1_su0(recomp_v[{rd}], recomp_v[{rn}], recomp_v[{rm}]);"
        if opc == 4:
            return f"recomp_v[{rd}] = recomp_sha256_h(recomp_v[{rd}], recomp_v[{rn}], recomp_v[{rm}], 1);"
        if opc == 5:
            return f"recomp_v[{rd}] = recomp_sha256_h(recomp_v[{rn}], recomp_v[{rd}], recomp_v[{rm}], 0);"
        if opc == 6:
            return f"recomp_v[{rd}] = recomp_sha256_su1(recomp_v[{rd}], recomp_v[{rn}], recomp_v[{rm}]);"
        return None

    # --- ARMv8 Crypto / AdvSIMD Polynomial Multiply: PMULL/PMULL2 & PMUL ---
    if (insn & 0x9F20FC00) == 0x0E20E000:
        q = (insn >> 30) & 1
        size = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if size == 3:
            return f"recomp_v[{rd}] = recomp_pmull64(recomp_v[{rn}].d[{q}], recomp_v[{rm}].d[{q}]);"
        if size == 0:
            off = 8 if q else 0
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < 8; _i++) {{ "
                f"uint8_t _a = recomp_v[{rn}].b[{off} + _i], _b = recomp_v[{rm}].b[{off} + _i]; "
                f"uint16_t _p = 0; for (int _k = 0; _k < 8; _k++) if ((_b >> _k) & 1u) _p ^= (uint16_t)((uint16_t)_a << _k); "
                f"_t.h[_i] = _p; }} recomp_v[{rd}] = _t; }}"
            )
        return None
    if (insn & 0xBF20FC00) == 0x2E209C00 and ((insn >> 22) & 3) == 0:
        q = (insn >> 30) & 1
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        lanes = 16 if q else 8
        return (
            f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
            f"uint8_t _a = recomp_v[{rn}].b[_i], _b = recomp_v[{rm}].b[_i], _p = 0; "
            f"for (int _k = 0; _k < 8; _k++) if ((_b >> _k) & 1u) _p ^= (uint8_t)(_a << _k); "
            f"_t.b[_i] = _p; }} recomp_v[{rd}] = _t; }}"
        )

    # --- FP/SIMD Load/Store Unsigned Offset: size_111101_opc_imm12_Rn_Rt ---
    if (insn & 0x3F000000) == 0x3D000000:
        size = (insn >> 30) & 3
        opc = (insn >> 22) & 3
        if (opc >> 1) == 1 and size != 0:
            return None
        scale = 4 if ((opc >> 1) == 1 and size == 0) else size
        elem_bytes = 1 << scale
        is_load = (opc & 1) == 1
        imm12 = (insn >> 10) & 0xFFF
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base = "sp" if rn == 31 else f"x[{rn}]"
        off = imm12 << scale
        body = _emit_fp_ldst_body(rt, elem_bytes, is_load, "_ea")
        return f"{{ uint64_t _ea = {base} + {off}ULL; {body} }}"

    # --- FP/SIMD Load/Store Unscaled, Pre/Post-Index, Register-Offset ---
    if (insn & 0x3F200000) == 0x3C000000 or (insn & 0x3F200C00) == 0x3C200800:
        size = (insn >> 30) & 3
        opc = (insn >> 22) & 3
        if (opc >> 1) == 1 and size != 0:
            return None
        scale = 4 if ((opc >> 1) == 1 and size == 0) else size
        elem_bytes = 1 << scale
        is_load = (opc & 1) == 1
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base = "sp" if rn == 31 else f"x[{rn}]"
        wb = ""
        if (insn >> 21) & 1:  # register offset
            rm = (insn >> 16) & 0x1F
            option = (insn >> 13) & 7
            sh = scale if (insn >> 12) & 1 else 0
            if option not in (2, 3, 6, 7):
                return None
            rmv = _reg_read(rm)
            if option == 2:
                rmv = f"((uint64_t)(uint32_t){rmv})"
            elif option == 6:
                rmv = f"((uint64_t)(int64_t)(int32_t){rmv})"
            ea = f"({base} + ({rmv} << {sh}))"
        else:
            imm9 = _sign_extend((insn >> 12) & 0x1FF, 9)
            mode = (insn >> 10) & 3
            if mode == 0:
                ea = f"({base} + (uint64_t)(int64_t){imm9}LL)"
            elif mode == 1:
                ea = base
                wb = f" {base} = {base} + (uint64_t)(int64_t){imm9}LL;"
            elif mode == 3:
                ea = f"({base} + (uint64_t)(int64_t){imm9}LL)"
                wb = f" {base} = _ea;"
            else:
                return None
        body = _emit_fp_ldst_body(rt, elem_bytes, is_load, "_ea")
        return f"{{ uint64_t _ea = {ea}; {body}{wb} }}"

    # --- FP/SIMD Load/Store Pair (LDP/STP/LDNP/STNP for S, D, Q) ---
    if (insn & 0x3E000000) == 0x2C000000:
        opc = (insn >> 30) & 3
        if opc == 3:
            return None
        elem_bytes = {0: 4, 1: 8, 2: 16}[opc]
        mode = (insn >> 23) & 3  # 0=NT, 1=post, 2=signed, 3=pre
        is_load = (insn >> 22) & 1
        imm7 = _sign_extend((insn >> 15) & 0x7F, 7) * elem_bytes
        rt2 = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base = "sp" if rn == 31 else f"x[{rn}]"
        if mode == 1:
            ea = base
            wb = f" {base} = {base} + (uint64_t)(int64_t){imm7}LL;"
        elif mode == 3:
            ea = f"({base} + (uint64_t)(int64_t){imm7}LL)"
            wb = f" {base} = _ea;"
        else:
            ea = f"({base} + (uint64_t)(int64_t){imm7}LL)"
            wb = ""
        b1 = _emit_fp_ldst_body(rt, elem_bytes, bool(is_load), "_ea")
        b2 = _emit_fp_ldst_body(rt2, elem_bytes, bool(is_load), f"(_ea + {elem_bytes}ULL)")
        return f"{{ uint64_t _ea = {ea}; {b1} {b2}{wb} }}"

    # --- Scalar FP 2-source: FADD/FSUB/FMUL/FDIV/FMAX/FMIN/FMAXNM/FMINNM ---
    if (insn & 0x5F200C00) == 0x1E200800:
        ftype = (insn >> 22) & 3
        if ftype not in (0, 1):
            return None
        rm = (insn >> 16) & 0x1F
        opcode = (insn >> 12) & 0xF
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        is_d = ftype == 1
        f = "df[0]" if is_d else "f[0]"
        clr = f"recomp_v[{rd}].d[1] = 0ULL;" if is_d else f"recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL;"
        a, b = f"recomp_v[{rn}].{f}", f"recomp_v[{rm}].{f}"
        if opcode == 0:
            expr = f"({a} * {b})"
        elif opcode == 1:
            expr = f"({a} / {b})"
        elif opcode == 2:
            expr = f"({a} + {b})"
        elif opcode == 3:
            expr = f"({a} - {b})"
        elif opcode in (4, 6):
            fn = "fmax" if is_d else "fmaxf"
            expr = f"{fn}({a}, {b})"
        elif opcode in (5, 7):
            fn = "fmin" if is_d else "fminf"
            expr = f"{fn}({a}, {b})"
        elif opcode == 8:  # FNMUL
            expr = f"(-({a} * {b}))"
        else:
            return None
        ct = "double" if is_d else "float"
        return f"{{ {ct} _r = {expr}; {clr} recomp_v[{rd}].{f} = _r; }}"

    # --- Scalar FP 1-source: FMOV, FABS, FNEG, FSQRT, FCVT (S<->D), FRINT* ---
    if (insn & 0x7F207C00) == 0x1E204000:
        ftype = (insn >> 22) & 3
        if ftype not in (0, 1):
            return None
        opcode = (insn >> 15) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        is_d = ftype == 1
        src = f"recomp_v[{rn}].{'df[0]' if is_d else 'f[0]'}"
        if opcode == 0:  # FMOV
            if is_d:
                return f"{{ uint64_t _r = recomp_v[{rn}].d[0]; recomp_v[{rd}].d[0] = _r; recomp_v[{rd}].d[1] = 0ULL; }}"
            return f"{{ uint32_t _r = recomp_v[{rn}].w[0]; recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL; recomp_v[{rd}].w[0] = _r; }}"
        if opcode in (1, 2, 3) or opcode in _SCALAR_FRINT_TABLE:
            ct = "double" if is_d else "float"
            f = "df[0]" if is_d else "f[0]"
            clr = f"recomp_v[{rd}].d[1] = 0ULL;" if is_d else f"recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL;"
            if opcode == 1:
                expr = f"{'fabs' if is_d else 'fabsf'}({src})"
            elif opcode == 2:
                expr = f"-({src})"
            elif opcode == 3:
                expr = f"{'sqrt' if is_d else 'sqrtf'}({src})"
            else:
                rfn = _SCALAR_FRINT_TABLE[opcode] + ("" if is_d else "f")
                expr = f"{rfn}({src})"
            return f"{{ {ct} _r = {expr}; {clr} recomp_v[{rd}].{f} = _r; }}"
        if opcode == 4 and is_d:  # FCVT Sd, Dn
            return f"{{ float _r = (float)recomp_v[{rn}].df[0]; recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL; recomp_v[{rd}].f[0] = _r; }}"
        if opcode == 5 and not is_d:  # FCVT Dd, Sn
            return f"{{ double _r = (double)recomp_v[{rn}].f[0]; recomp_v[{rd}].d[1] = 0ULL; recomp_v[{rd}].df[0] = _r; }}"
        return None

    # --- Scalar FP 3-source: FMADD, FMSUB, FNMADD, FNMSUB ---
    if (insn & 0x5F000000) == 0x1F000000:
        ftype = (insn >> 22) & 3
        if ftype not in (0, 1):
            return None
        o1 = (insn >> 21) & 1
        rm = (insn >> 16) & 0x1F
        o0 = (insn >> 15) & 1
        ra = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        is_d = ftype == 1
        f = "df[0]" if is_d else "f[0]"
        ct = "double" if is_d else "float"
        fma_fn = "fma" if is_d else "fmaf"
        va, vn, vm = f"recomp_v[{ra}].{f}", f"recomp_v[{rn}].{f}", f"recomp_v[{rm}].{f}"
        if o1 == 0 and o0 == 0:
            expr = f"{fma_fn}({vn}, {vm}, {va})"
        elif o1 == 0 and o0 == 1:
            expr = f"{fma_fn}(-({vn}), {vm}, {va})"
        elif o1 == 1 and o0 == 0:
            expr = f"{fma_fn}(-({vn}), {vm}, -({va}))"
        else:
            expr = f"{fma_fn}({vn}, {vm}, -({va}))"
        clr = f"recomp_v[{rd}].d[1] = 0ULL;" if is_d else f"recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL;"
        return f"{{ {ct} _r = {expr}; {clr} recomp_v[{rd}].{f} = _r; }}"

    # --- Scalar FP Immediate: FMOV Sd/Dd, #imm ---
    if (insn & 0x5F201FE0) == 0x1E201000:
        ftype = (insn >> 22) & 3
        if ftype not in (0, 1):
            return None
        imm8 = (insn >> 13) & 0xFF
        rd = insn & 0x1F
        is_d = ftype == 1
        bits = _decode_fp_imm8_bits(imm8, is_d)
        if is_d:
            return f"{{ recomp_v[{rd}].d[0] = 0x{bits:016X}ULL; recomp_v[{rd}].d[1] = 0ULL; }}"
        return f"{{ recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL; recomp_v[{rd}].w[0] = 0x{bits:08X}u; }}"

    # --- Scalar FP Compare: FCMP / FCMPE ---
    if (insn & 0x5F203C07) == 0x1E202000:
        ftype = (insn >> 22) & 3
        if ftype not in (0, 1):
            return None
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        is_zero = ((insn >> 3) & 1) == 1
        is_d = ftype == 1
        ct = "double" if is_d else "float"
        f = "df[0]" if is_d else "f[0]"
        lhs = f"recomp_v[{rn}].{f}"
        rhs = "0.0" if (is_zero and is_d) else ("0.0f" if is_zero else f"recomp_v[{rm}].{f}")
        return (
            f"{{ {ct} _a = {lhs}, _b = {rhs}; "
            f"if (isnan(_a) || isnan(_b)) {{ fl_n = 0; fl_z = 0; fl_c = 1; fl_v = 1; }} "
            f"else if (_a == _b) {{ fl_n = 0; fl_z = 1; fl_c = 1; fl_v = 0; }} "
            f"else if (_a < _b) {{ fl_n = 1; fl_z = 0; fl_c = 0; fl_v = 0; }} "
            f"else {{ fl_n = 0; fl_z = 0; fl_c = 1; fl_v = 0; }} }}"
        )

    # --- Scalar FP Conditional Select: FCSEL ---
    if (insn & 0x5F200C00) == 0x1E200C00:
        ftype = (insn >> 22) & 3
        if ftype not in (0, 1):
            return None
        rm = (insn >> 16) & 0x1F
        cond = (insn >> 12) & 0xF
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        is_d = ftype == 1
        if is_d:
            return (
                f"{{ uint64_t _r = ({_cond_expr(cond)}) ? recomp_v[{rn}].d[0] : recomp_v[{rm}].d[0]; "
                f"recomp_v[{rd}].d[0] = _r; recomp_v[{rd}].d[1] = 0ULL; }}"
            )
        return (
            f"{{ uint32_t _r = ({_cond_expr(cond)}) ? recomp_v[{rn}].w[0] : recomp_v[{rm}].w[0]; "
            f"recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL; recomp_v[{rd}].w[0] = _r; }}"
        )

    # --- FP <-> Fixed-Point Conversions (GPR <-> FP, #fbits) ---
    if (insn & 0x7F200000) == 0x1E000000:
        sf = (insn >> 31) & 1
        ftype = (insn >> 22) & 3
        rmode = (insn >> 19) & 3
        opcode = (insn >> 16) & 7
        scale = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if ftype not in (0, 1) or (sf == 0 and (scale & 0x20) == 0):
            return None
        is_d = ftype == 1
        fbits = 64 - scale
        if rmode == 0 and opcode in (2, 3):  # SCVTF / UCVTF fixed-point
            signed = opcode == 2
            src_cast = ("int64_t" if sf else "int32_t") if signed else ("uint64_t" if sf else "uint32_t")
            src = f"({src_cast}){_reg_read(rn, bool(sf))}"
            scaled = f"ldexp((double){src}, -{fbits})"
            if is_d:
                return f"{{ double _r = {scaled}; recomp_v[{rd}].d[1] = 0ULL; recomp_v[{rd}].df[0] = _r; }}"
            return f"{{ float _r = (float){scaled}; recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL; recomp_v[{rd}].f[0] = _r; }}"
        if rmode == 3 and opcode in (0, 1):  # FCVTZS / FCVTZU fixed-point
            if rd == 31:
                return "/* fcvt to xzr */"
            src = f"recomp_v[{rn}].{'df[0]' if is_d else 'f[0]'}"
            sat = _emit_fp_sat_cast("_v", bool(sf), opcode == 0, "trunc")
            return f"{{ double _v = trunc(ldexp((double)({src}), {fbits})); x[{rd}] = (uint64_t){sat}; }}"
        return None

    # --- FP <-> Integer Conversions & FMOV (GPR <-> FP) ---
    if (insn & 0x7F20FC00) == 0x1E200000:
        sf = (insn >> 31) & 1
        ftype = (insn >> 22) & 3
        rmode = (insn >> 19) & 3
        opcode = (insn >> 16) & 7
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if ftype not in (0, 1):
            return None
        is_d = ftype == 1
        # SCVTF (rmode=0, opcode=2) / UCVTF (rmode=0, opcode=3)
        if rmode == 0 and opcode in (2, 3):
            signed = opcode == 2
            src_cast = ("int64_t" if sf else "int32_t") if signed else ("uint64_t" if sf else "uint32_t")
            src = f"({src_cast}){_reg_read(rn, bool(sf))}"
            if is_d:
                return f"{{ double _r = (double){src}; recomp_v[{rd}].d[1] = 0ULL; recomp_v[{rd}].df[0] = _r; }}"
            return f"{{ float _r = (float){src}; recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL; recomp_v[{rd}].f[0] = _r; }}"
        # FCVT{N,A,P,M,Z}{S,U} with ARM saturation semantics
        if (rmode, opcode) in _FP_INT_RMODE_TABLE:
            if rd == 31:
                return "/* fcvt to xzr */"
            rfn, signed = _FP_INT_RMODE_TABLE[(rmode, opcode)]
            src = f"recomp_v[{rn}].{'df[0]' if is_d else 'f[0]'}"
            sat = _emit_fp_sat_cast("_v", bool(sf), signed, rfn)
            return f"{{ double _v = {rfn}((double)({src})); x[{rd}] = (uint64_t){sat}; }}"
        # FMOV Wd/Xd, Sn/Dn (rmode=0, opcode=6)
        if rmode == 0 and opcode == 6:
            if rd == 31:
                return "/* fmov to xzr */"
            if sf == 0 and not is_d:
                return f"x[{rd}] = (uint64_t)recomp_v[{rn}].w[0];"
            if sf == 1 and is_d:
                return f"x[{rd}] = recomp_v[{rn}].d[0];"
        # FMOV Sd/Dd, Wn/Xn (rmode=0, opcode=7)
        if rmode == 0 and opcode == 7:
            if sf == 0 and not is_d:
                return f"{{ uint32_t _r = (uint32_t){_reg_read(rn, False)}; recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL; recomp_v[{rd}].w[0] = _r; }}"
            if sf == 1 and is_d:
                return f"{{ uint64_t _r = {_reg_read(rn, True)}; recomp_v[{rd}].d[0] = _r; recomp_v[{rd}].d[1] = 0ULL; }}"
        return None

    # --- NEON Bitwise 3-same: AND, BIC, ORR (MOV), ORN, EOR, BSL, BIT, BIF ---
    if (insn & 0x9F20FC00) == 0x0E201C00:
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        lanes = 2 if q else 1
        op_key = (u, size)
        ops = {
            (0, 0): "(_a & _b)",                   # AND
            (0, 1): "(_a & ~_b)",                  # BIC
            (0, 2): "(_a | _b)",                   # ORR / MOV
            (0, 3): "(_a | ~_b)",                  # ORN
            (1, 0): "(_a ^ _b)",                   # EOR
            (1, 1): "((_d & _a) | (~_d & _b))",    # BSL
            (1, 2): "((_a & _b) | (_d & ~_b))",    # BIT
            (1, 3): "((_d & _b) | (_a & ~_b))",    # BIF
        }
        expr = ops[op_key]
        clr = "" if q else f" recomp_v[{rd}].d[1] = 0ULL;"
        return (
            f"{{ for (int _i = 0; _i < {lanes}; _i++) {{ "
            f"uint64_t _a = recomp_v[{rn}].d[_i], _b = recomp_v[{rm}].d[_i], _d = recomp_v[{rd}].d[_i]; "
            f"recomp_v[{rd}].d[_i] = {expr}; }}{clr} }}"
        )

    # --- NEON Integer Vector 3-same: ADD, SUB, MUL ---
    if (insn & 0xBF20FC00) in (0x0E208400, 0x2E208400, 0x0E209C00):
        q = (insn >> 30) & 1
        size = (insn >> 22) & 3
        if size == 3 and (not q or (insn & 0xBF20FC00) == 0x0E209C00):
            return None
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
        lanes = (16 if q else 8) >> size
        op = "+" if (insn & 0xBF20FC00) == 0x0E208400 else ("-" if (insn & 0xBF20FC00) == 0x2E208400 else "*")
        clr = "" if q else f" recomp_v[{rd}].d[1] = 0ULL;"
        return (
            f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
            f"_t.{fld}[_i] = recomp_v[{rn}].{fld}[_i] {op} recomp_v[{rm}].{fld}[_i]; "
            f"recomp_v[{rd}] = _t;{clr} }}"
        )

    # --- NEON Integer 3-same long: SADDL/UADDL, SSUBL/USUBL, SABDL/UABDL, SMULL/UMULL, SMLAL/UMLAL ---
    # (bit10=0 distinguishes long from plain three-same. Across-lanes and
    # 2-reg-misc classes share this mask space, so fall through when
    # size/opcode do not identify a long op.)
    if (insn & 0x9F200400) == 0x0E200000:
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        opc = (insn >> 11) & 0x1F
        if size != 3 and opc in (0x00, 0x04, 0x0E, 0x18, 0x10):
            rm = (insn >> 16) & 0x1F
            rn = (insn >> 5) & 0x1F
            rd = insn & 0x1F
            sfld = {0: "b", 1: "h", 2: "w"}[size]
            sfld_s = {0: "sb", 1: "sh", 2: "sw"}[size]
            dfld = {0: "h", 1: "w", 2: "d"}[size]
            # Dest is always the full 128-bit register (lanes = 8>>size);
            # Q only selects the source half (low for long, upper for "2" forms).
            lanes = 8 >> size
            off = lanes if q else 0

            def _src_lane(reg, _u=u, _f=sfld, _fs=sfld_s, _off=off):
                if _u:
                    return f"(uint64_t)recomp_v[{reg}].{_f}[{_off} + _i]"
                return f"(int64_t)recomp_v[{reg}].{_fs}[{_off} + _i]"

            _a, _b = _src_lane(rn), _src_lane(rm)
            if opc == 0x00:
                expr = f"({_a} + {_b})"
            elif opc == 0x04:
                expr = f"({_a} - {_b})"
            elif opc == 0x0E:  # SABDL / UABDL
                expr = f"(({_a} >= {_b}) ? ({_a} - {_b}) : ({_b} - {_a}))"
            elif opc == 0x18:
                expr = f"({_a} * {_b})"
            else:  # multiply-accumulate long
                expr = f"(recomp_v[{rd}].{dfld}[_i] + {_a} * {_b})"
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.{dfld}[_i] = {expr}; recomp_v[{rd}] = _t; }}"
            )

    # --- NEON Add/Sub widening: SADDW/UADDW (opc5=00010), SSUBW/USUBW (opc5=00110) ---
    # Dest lanes are wide; Vn supplies wide lanes, Vm supplies narrow lanes
    # (low half when Q=0, upper half for the "2" forms when Q=1).
    if (insn & 0x9F200400) == 0x0E200000:
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        opc = (insn >> 11) & 0x1F
        if size != 3 and opc in (0x02, 0x06):
            rm = (insn >> 16) & 0x1F
            rn = (insn >> 5) & 0x1F
            rd = insn & 0x1F
            sfld = {0: "b", 1: "h", 2: "w"}[size]
            sfld_s = {0: "sb", 1: "sh", 2: "sw"}[size]
            dfld = {0: "h", 1: "w", 2: "d"}[size]
            lanes = 8 >> size
            off = lanes if q else 0
            if u:
                src = f"(uint64_t)recomp_v[{rm}].{sfld}[{off} + _i]"
            else:
                src = f"(int64_t)recomp_v[{rm}].{sfld_s}[{off} + _i]"
            op = "+" if opc == 0x02 else "-"
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.{dfld}[_i] = recomp_v[{rn}].{dfld}[_i] {op} {src}; recomp_v[{rd}] = _t; }}"
            )

    # --- NEON Shift left long immediate: SSHLL / USHLL ---
    if (insn & 0x9F00FC00) == 0x0F00A400:
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        immh = (insn >> 19) & 0x1F
        immb = (insn >> 16) & 0x7
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if immh != 0:
            esize_idx = immh.bit_length() - 1  # 0->8b, 1->16b, 2->32b, 3->64b, 4 invalid
            if esize_idx <= 2:
                esize_bits = 8 << esize_idx
                shift = ((immh << 3) | immb) - esize_bits
                if 0 <= shift < esize_bits:
                    sfld = {0: "b", 1: "h", 2: "w"}[esize_idx]
                    sfld_s = {0: "sb", 1: "sh", 2: "sw"}[esize_idx]
                    dfld = {0: "h", 1: "w", 2: "d"}[esize_idx]
                    half = (128 // esize_bits) // 2
                    src_off = half if q else 0
                    if u:
                        src_expr = f"(uint64_t)recomp_v[{rn}].{sfld}[{src_off} + _i]"
                    else:
                        src_expr = f"(uint64_t)(int64_t)recomp_v[{rn}].{sfld_s}[{src_off} + _i]"
                    return (
                        f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {half}; _i++) "
                        f"_t.{dfld}[_i] = ({src_expr} << {shift}); recomp_v[{rd}] = _t; }}"
                    )

    # --- NEON Float Vector 3-same: FADD, FSUB, FMUL, FDIV, FMLA, FMLS, FMAX/NM, FMIN/NM, FABD, FMAXP/NMP, FMINP/NMP ---
    mask_fv3 = insn & 0xBFA0FC00
    if mask_fv3 in (
        0x0E20D400, 0x0EA0D400, 0x2E20DC00, 0x2E20FC00, 0x0E20CC00, 0x0EA0CC00,
        0x0E20F400, 0x0EA0F400, 0x0E20C400, 0x0EA0C400, 0x2EA0D400,
        0x2E20F400, 0x2EA0F400, 0x2E20C400, 0x2EA0C400,
    ):
        q = (insn >> 30) & 1
        sz = (insn >> 22) & 1  # 0=float, 1=double
        if sz == 1 and not q:
            return None
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = "df" if sz else "f"
        ct = "double" if sz else "float"
        lanes = 2 if sz else (4 if q else 2)
        if mask_fv3 in (0x2E20F400, 0x2EA0F400, 0x2E20C400, 0x2EA0C400):  # FMAXP / FMINP / FMAXNMP / FMINNMP
            is_max = mask_fv3 in (0x2E20F400, 0x2E20C400)
            is_nm = mask_fv3 in (0x2E20C400, 0x2EA0C400)
            mm_expr = _emit_fp_minmax_body("_x", "_y", is_max, is_nm)
            half = lanes >> 1
            return (
                f"{{ recomp_vreg_t _t = {{0}}; "
                f"for (int _i = 0; _i < {half}; _i++) {{ "
                f"{{ {ct} _x = recomp_v[{rn}].{fld}[2*_i], _y = recomp_v[{rn}].{fld}[2*_i+1]; _t.{fld}[_i] = {mm_expr}; }} "
                f"{{ {ct} _x = recomp_v[{rm}].{fld}[2*_i], _y = recomp_v[{rm}].{fld}[2*_i+1]; _t.{fld}[_i+{half}] = {mm_expr}; }} }} "
                f"recomp_v[{rd}] = _t; }}"
            )
        a, b, d = f"recomp_v[{rn}].{fld}[_i]", f"recomp_v[{rm}].{fld}[_i]", f"recomp_v[{rd}].{fld}[_i]"
        if mask_fv3 == 0x0E20D400:
            expr = f"({a} + {b})"
        elif mask_fv3 == 0x0EA0D400:
            expr = f"({a} - {b})"
        elif mask_fv3 == 0x2E20DC00:
            expr = f"({a} * {b})"
        elif mask_fv3 == 0x2E20FC00:
            expr = f"({a} / {b})"
        elif mask_fv3 == 0x0E20CC00:
            expr = f"({d} + {a} * {b})"
        elif mask_fv3 == 0x0EA0CC00:
            expr = f"({d} - {a} * {b})"
        elif mask_fv3 == 0x2EA0D400:  # FABD
            expr = f"{'fabs' if sz else 'fabsf'}({a} - {b})"
        else:
            is_max = mask_fv3 in (0x0E20F400, 0x0E20C400)
            is_nm = mask_fv3 in (0x0E20C400, 0x0EA0C400)
            mm_expr = _emit_fp_minmax_body("_x", "_y", is_max, is_nm)
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                f"{ct} _x = {a}, _y = {b}; _t.{fld}[_i] = {mm_expr}; }} recomp_v[{rd}] = _t; }}"
            )
        return (
            f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
            f"_t.{fld}[_i] = {expr}; recomp_v[{rd}] = _t; }}"
        )

    # --- Scalar AdvSIMD FABD: Sd, Sn, Sm / Dd, Dn, Dm ---
    if (insn & 0xFFA0FC00) == 0x7EA0D400:
        sz = (insn >> 22) & 1
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = "df" if sz else "f"
        fn = "fabs" if sz else "fabsf"
        return (
            f"{{ recomp_vreg_t _t = {{0}}; "
            f"_t.{fld}[0] = {fn}(recomp_v[{rn}].{fld}[0] - recomp_v[{rm}].{fld}[0]); "
            f"recomp_v[{rd}] = _t; }}"
        )

    # --- Scalar Pairwise FP: FADDP / FMAXP / FMINP / FMAXNMP / FMINNMP ---
    if (insn & 0xFFBFFC00) in (0x7E30D800, 0x7E30F800, 0x7EB0F800, 0x7E30C800, 0x7EB0C800):
        sz = (insn >> 22) & 1
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = "df" if sz else "f"
        ct = "double" if sz else "float"
        k_sp = insn & 0xFFBFFC00
        if k_sp == 0x7E30D800:  # FADDP
            return (
                f"{{ recomp_vreg_t _t = {{0}}; "
                f"_t.{fld}[0] = recomp_v[{rn}].{fld}[0] + recomp_v[{rn}].{fld}[1]; "
                f"recomp_v[{rd}] = _t; }}"
            )
        is_max = k_sp in (0x7E30F800, 0x7E30C800)
        is_nm = k_sp in (0x7E30C800, 0x7EB0C800)
        mm_expr = _emit_fp_minmax_body("_x", "_y", is_max, is_nm)
        return (
            f"{{ {ct} _x = recomp_v[{rn}].{fld}[0], _y = recomp_v[{rn}].{fld}[1]; "
            f"recomp_vreg_t _t = {{0}}; _t.{fld}[0] = {mm_expr}; recomp_v[{rd}] = _t; }}"
        )

    # --- NEON Across-Lanes FP: FMAXV / FMINV / FMAXNMV / FMINNMV (4S -> S) ---
    if (insn & 0xFFFFFC00) in (0x6E30F800, 0x6EB0F800, 0x6E30C800, 0x6EB0C800):
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        k_av = insn & 0xFFFFFC00
        is_max = k_av in (0x6E30F800, 0x6E30C800)
        is_nm = k_av in (0x6E30C800, 0x6EB0C800)
        mm_expr = _emit_fp_minmax_body("_r", "_v", is_max, is_nm)
        return (
            f"{{ float _r = recomp_v[{rn}].f[0]; "
            f"for (int _i = 1; _i < 4; _i++) {{ float _v = recomp_v[{rn}].f[_i]; _r = {mm_expr}; }} "
            f"recomp_vreg_t _t = {{0}}; _t.f[0] = _r; recomp_v[{rd}] = _t; }}"
        )

    # --- NEON Float Vector 2-reg misc: FABS, FNEG, FSQRT ---
    mask_fv2 = insn & 0xBFBF_FC00
    if mask_fv2 in (0x0EA0F800, 0x2EA0F800, 0x2EA1F800):
        q = (insn >> 30) & 1
        sz = (insn >> 22) & 1
        if sz == 1 and not q:
            return None
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = "df" if sz else "f"
        lanes = 2 if sz else (4 if q else 2)
        src = f"recomp_v[{rn}].{fld}[_i]"
        if mask_fv2 == 0x0EA0F800:
            expr = f"{'fabs' if sz else 'fabsf'}({src})"
        elif mask_fv2 == 0x2EA0F800:
            expr = f"-({src})"
        else:
            expr = f"{'sqrt' if sz else 'sqrtf'}({src})"
        return (
            f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
            f"_t.{fld}[_i] = {expr}; recomp_v[{rd}] = _t; }}"
        )

    # --- NEON DUP (general), DUP (element), UMOV, SMOV, INS (general) ---
    if (insn & 0xBFE0FC00) in (0x0E000C00, 0x0E000400, 0x0E003C00, 0x0E002C00) or (insn & 0xFFE0FC00) == 0x4E001C00:
        q = (insn >> 30) & 1
        imm5 = (insn >> 16) & 0x1F
        if imm5 == 0:
            return None
        tz = (imm5 & -imm5).bit_length() - 1  # 0=B, 1=H, 2=S, 3=D
        if tz > 3:
            return None
        idx = imm5 >> (tz + 1)
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = {0: "b", 1: "h", 2: "w", 3: "d"}[tz]
        sfld = {0: "sb", 1: "sh", 2: "sw", 3: "sd"}[tz]
        ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[tz]
        lanes = (16 if q else 8) >> tz
        op_mask = insn & 0xBFE0FC00
        if (insn & 0xFFE0FC00) == 0x4E001C00:  # INS Vd.<Ts>[idx], Rn
            return f"recomp_v[{rd}].{fld}[{idx}] = ({ct}){_reg_read(rn, tz == 3)};"
        if op_mask == 0x0E000C00:  # DUP Vd.<T>, Rn
            if tz == 3 and not q:
                return None
            return (
                f"{{ {ct} _v = ({ct}){_reg_read(rn, tz == 3)}; recomp_vreg_t _t = {{0}}; "
                f"for (int _i = 0; _i < {lanes}; _i++) _t.{fld}[_i] = _v; recomp_v[{rd}] = _t; }}"
            )
        if op_mask == 0x0E000400:  # DUP Vd.<T>, Vn.<Ts>[idx]
            if tz == 3 and not q:
                return None
            return (
                f"{{ {ct} _v = recomp_v[{rn}].{fld}[{idx}]; recomp_vreg_t _t = {{0}}; "
                f"for (int _i = 0; _i < {lanes}; _i++) _t.{fld}[_i] = _v; recomp_v[{rd}] = _t; }}"
            )
        if op_mask == 0x0E003C00:  # UMOV Wd/Xd, Vn.<Ts>[idx]
            if rd == 31:
                return "/* umov to xzr */"
            return f"x[{rd}] = (uint64_t)recomp_v[{rn}].{fld}[{idx}];"
        if op_mask == 0x0E002C00:  # SMOV Wd/Xd, Vn.<Ts>[idx]
            if rd == 31:
                return "/* smov to xzr */"
            out_cast = "uint64_t" if q else "uint32_t"
            return f"x[{rd}] = (uint64_t)({out_cast})(int64_t)recomp_v[{rn}].{sfld}[{idx}];"

    # --- NEON Modified Immediate: MOVI, MVNI, ORR, BIC, FMOV ---
    if (insn & 0x9FF80C00) == 0x0F000400:
        q = (insn >> 30) & 1
        op = (insn >> 29) & 1
        abc = (insn >> 16) & 7
        cmode = (insn >> 12) & 0xF
        defgh = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        imm8 = (abc << 5) | defgh
        mod_kind = "mov"
        val64: Optional[int] = None
        if cmode == 0xE:
            if op == 0:  # MOVI Vd.8B/16B, #imm8
                val64 = sum(imm8 << (_k * 8) for _k in range(8))
            else:  # MOVI Vd.2D (or Dd), #imm64 bytemask
                val64 = sum((0xFF << (_k * 8)) for _k in range(8) if (imm8 >> _k) & 1)
        elif cmode == 0xF:
            if op == 0:  # FMOV Vd.2S/4S, #imm8
                b32 = _decode_fp_imm8_bits(imm8, False)
                val64 = b32 | (b32 << 32)
            elif q:  # FMOV Vd.2D, #imm8
                val64 = _decode_fp_imm8_bits(imm8, True)
        elif (cmode & 0x8) == 0:  # 32-bit shifted: MOVI/MVNI (even cmode) or ORR/BIC (odd cmode)
            v32 = (imm8 << ((cmode >> 1) * 8)) & 0xFFFFFFFF
            if (cmode & 1) == 0:
                if op:
                    v32 = (~v32) & 0xFFFFFFFF
            else:
                mod_kind = "bic" if op else "orr"
            val64 = v32 | (v32 << 32)
        elif cmode in (0x8, 0x9, 0xA, 0xB):  # 16-bit shifted: MOVI/MVNI or ORR/BIC
            v16 = (imm8 << (((cmode >> 1) & 1) * 8)) & 0xFFFF
            if (cmode & 1) == 0:
                if op:
                    v16 = (~v16) & 0xFFFF
            else:
                mod_kind = "bic" if op else "orr"
            val64 = v16 | (v16 << 16) | (v16 << 32) | (v16 << 48)
        elif cmode in (0xC, 0xD):  # 32-bit MSL #8 / #16: MOVI/MVNI
            v32 = ((imm8 << 8) | 0xFF) if cmode == 0xC else ((imm8 << 16) | 0xFFFF)
            if op:
                v32 = (~v32) & 0xFFFFFFFF
            val64 = v32 | (v32 << 32)
        if val64 is not None:
            if mod_kind == "mov":
                hi = f"0x{val64:016X}ULL" if q else "0ULL"
                return f"{{ recomp_v[{rd}].d[0] = 0x{val64:016X}ULL; recomp_v[{rd}].d[1] = {hi}; }}"
            if mod_kind == "orr":
                hi = f"recomp_v[{rd}].d[1] |= 0x{val64:016X}ULL;" if q else f"recomp_v[{rd}].d[1] = 0ULL;"
                return f"{{ recomp_v[{rd}].d[0] |= 0x{val64:016X}ULL; {hi} }}"
            hi = f"recomp_v[{rd}].d[1] &= ~0x{val64:016X}ULL;" if q else f"recomp_v[{rd}].d[1] = 0ULL;"
            return f"{{ recomp_v[{rd}].d[0] &= ~0x{val64:016X}ULL; {hi} }}"

    # --- NEON INS (element to element): Vd.<Ts>[dst], Vn.<Ts>[src] ---
    # (U=1 distinguishes INS-elt from DUP-elt which has U=0)
    if (insn & 0xBFE08400) == 0x2E000400:
        imm5 = (insn >> 16) & 0x1F
        imm4 = (insn >> 11) & 0xF
        if imm5 == 0:
            return None
        tz = (imm5 & -imm5).bit_length() - 1
        if tz > 3:
            return None
        dst_idx = imm5 >> (tz + 1)
        src_idx = imm4 >> tz
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = {0: "b", 1: "h", 2: "w", 3: "d"}[tz]
        return f"recomp_v[{rd}].{fld}[{dst_idx}] = recomp_v[{rn}].{fld}[{src_idx}];"

    # --- NEON MOV (element to scalar reg): Bd/Hd/Sd/Dd = Vn.Ts[idx], rest zeroed ---
    # (0x5E... class: bits[28:24]=11110, imm4=0; e.g. mov b1, v0.b[1])
    if (insn & 0xBFE0FC00) == 0x1E000400:
        imm5 = (insn >> 16) & 0x1F
        if imm5 == 0:
            return None
        tz = (imm5 & -imm5).bit_length() - 1
        if tz > 3:
            return None
        src_idx = imm5 >> (tz + 1)
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = {0: "b", 1: "h", 2: "w", 3: "d"}[tz]
        return (
            f"{{ recomp_vreg_t _t = {{0}}; _t.{fld}[0] = recomp_v[{rn}].{fld}[{src_idx}]; "
            f"recomp_v[{rd}] = _t; }}"
        )

    # --- NEON Permute: UZP1, TRN1, ZIP1, UZP2, TRN2, ZIP2 ---
    if (insn & 0xBF208C00) == 0x0E000800:
        q = (insn >> 30) & 1
        size = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        op = (insn >> 12) & 7
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if op not in (1, 2, 3, 5, 6, 7) or (size == 3 and not q):
            return None
        fld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
        lanes = (16 if q else 8) >> size
        half = lanes >> 1
        if op in (1, 5):  # UZP1 / UZP2
            p = 0 if op == 1 else 1
            return (
                f"{{ recomp_vreg_t _t = {{0}}; "
                f"for (int _i = 0; _i < {half}; _i++) {{ _t.{fld}[_i] = recomp_v[{rn}].{fld}[2*_i+{p}]; "
                f"_t.{fld}[_i+{half}] = recomp_v[{rm}].{fld}[2*_i+{p}]; }} recomp_v[{rd}] = _t; }}"
            )
        if op in (2, 6):  # TRN1 / TRN2
            p = 0 if op == 2 else 1
            return (
                f"{{ recomp_vreg_t _t = {{0}}; "
                f"for (int _i = 0; _i < {half}; _i++) {{ _t.{fld}[2*_i] = recomp_v[{rn}].{fld}[2*_i+{p}]; "
                f"_t.{fld}[2*_i+1] = recomp_v[{rm}].{fld}[2*_i+{p}]; }} recomp_v[{rd}] = _t; }}"
            )
        # ZIP1 / ZIP2
        base_i = 0 if op == 3 else half
        return (
            f"{{ recomp_vreg_t _t = {{0}}; "
            f"for (int _i = 0; _i < {half}; _i++) {{ _t.{fld}[2*_i] = recomp_v[{rn}].{fld}[_i+{base_i}]; "
            f"_t.{fld}[2*_i+1] = recomp_v[{rm}].{fld}[_i+{base_i}]; }} recomp_v[{rd}] = _t; }}"
        )

    # --- NEON EXT: Vd.<T>, Vn.<T>, Vm.<T>, #imm4 ---
    if (insn & 0xBFE08400) == 0x2E000000:
        q = (insn >> 30) & 1
        rm = (insn >> 16) & 0x1F
        imm4 = (insn >> 11) & 0xF
        if not q and (imm4 & 8):
            return None
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        nb = 16 if q else 8
        return (
            f"{{ uint8_t _cat[32]; memcpy(_cat, &recomp_v[{rn}], {nb}); memcpy(_cat + {nb}, &recomp_v[{rm}], {nb}); "
            f"recomp_vreg_t _t = {{0}}; memcpy(&_t, _cat + {imm4}, {nb}); recomp_v[{rd}] = _t; }}"
        )

    # --- NEON & Scalar Indexed Element: Float (FMLA/FMLS/FMUL/FMULX) & Int (MLA/MLS/MUL/SMULL/UMULL/SMLAL/UMLAL/SQDMULH/SQRDMULH) ---
    if (insn & 0x9F000400) == 0x0F000000 or (insn & 0xDF000400) == 0x5F000000:
        is_scalar = ((insn >> 28) & 1) == 1
        q = 1 if is_scalar else ((insn >> 30) & 1)
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        l_bit = (insn >> 21) & 1
        m_bit = (insn >> 20) & 1
        rm_lo = (insn >> 16) & 0xF
        opcode = (insn >> 12) & 0xF
        h_bit = (insn >> 11) & 1
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        # 1) Indexed Float (bit 23 == 1 -> size in 2..3, sz = bit 22)
        if size in (2, 3) and (u, opcode) in ((0, 1), (0, 5), (0, 9), (1, 9)):
            sz = size & 1
            if sz == 1 and (not q or l_bit):
                return None
            rm = (m_bit << 4) | rm_lo
            fld = "df" if sz else "f"
            idx = h_bit if sz else ((h_bit << 1) | l_bit)
            ct = "double" if sz else "float"
            fma_fn = "fma" if sz else "fmaf"
            if is_scalar:
                vn, vd = f"recomp_v[{rn}].{fld}[0]", f"recomp_v[{rd}].{fld}[0]"
                if opcode == 1:
                    expr = f"{fma_fn}({vn}, _s, {vd})"
                elif opcode == 5:
                    expr = f"{fma_fn}(-({vn}), _s, {vd})"
                else:
                    expr = f"({vn} * _s)"
                clr = f"recomp_v[{rd}].d[1] = 0ULL;" if sz else f"recomp_v[{rd}].d[0] = 0ULL; recomp_v[{rd}].d[1] = 0ULL;"
                return f"{{ {ct} _s = recomp_v[{rm}].{fld}[{idx}]; {ct} _r = {expr}; {clr} recomp_v[{rd}].{fld}[0] = _r; }}"
            lanes = 2 if sz else (4 if q else 2)
            a, b, d = f"recomp_v[{rn}].{fld}[_i]", "_s", f"recomp_v[{rd}].{fld}[_i]"
            if opcode == 1:
                expr = f"({d} + {a} * {b})"
            elif opcode == 5:
                expr = f"({d} - {a} * {b})"
            else:
                expr = f"({a} * {b})"
            return (
                f"{{ {ct} _s = recomp_v[{rm}].{fld}[{idx}]; recomp_vreg_t _t = {{0}}; "
                f"for (int _i = 0; _i < {lanes}; _i++) _t.{fld}[_i] = {expr}; recomp_v[{rd}] = _t; }}"
            )
        # 2) Indexed Integer (size in 1..2 -> H or S)
        if size in (1, 2):
            rm = rm_lo if size == 1 else ((m_bit << 4) | rm_lo)
            idx = ((h_bit << 2) | (l_bit << 1) | m_bit) if size == 1 else ((h_bit << 1) | l_bit)
            if (u, opcode) in ((0, 0xC), (0, 0xD)):  # SQDMULH / SQRDMULH (vector & scalar)
                is_rnd = opcode == 0xD
                sfld = "sh" if size == 1 else "sw"
                ufld = "h" if size == 1 else "w"
                lanes = 1 if is_scalar else ((16 if q else 8) >> size)
                body = _emit_sqdmulh_body(f"recomp_v[{rn}].{sfld}[_i]", "_s", size, is_rnd)
                return (
                    f"{{ int64_t _s = (int64_t)recomp_v[{rm}].{sfld}[{idx}]; recomp_vreg_t _t = {{0}}; "
                    f"for (int _i = 0; _i < {lanes}; _i++) {{ {body} _t.{ufld}[_i] = _r; }} recomp_v[{rd}] = _t; }}"
                )
            if not is_scalar and (u, opcode) in ((1, 0x0), (1, 0x4), (0, 0x8)):  # MLA / MLS / MUL
                fld = "h" if size == 1 else "w"
                lanes = (16 if q else 8) >> size
                if opcode == 0x0:
                    expr = f"(recomp_v[{rd}].{fld}[_i] + recomp_v[{rn}].{fld}[_i] * _s)"
                elif opcode == 0x4:
                    expr = f"(recomp_v[{rd}].{fld}[_i] - recomp_v[{rn}].{fld}[_i] * _s)"
                else:
                    expr = f"(recomp_v[{rn}].{fld}[_i] * _s)"
                ct = "uint16_t" if size == 1 else "uint32_t"
                return (
                    f"{{ {ct} _s = recomp_v[{rm}].{fld}[{idx}]; recomp_vreg_t _t = {{0}}; "
                    f"for (int _i = 0; _i < {lanes}; _i++) _t.{fld}[_i] = ({ct}){expr}; recomp_v[{rd}] = _t; }}"
                )
            if not is_scalar and opcode in (0x2, 0xA):  # SMLAL/UMLAL (0x2) & SMULL/UMULL (0xA)
                sfld = ("h" if u else "sh") if size == 1 else ("w" if u else "sw")
                dfld = "w" if size == 1 else "d"
                dt = "uint32_t" if size == 1 else "uint64_t"
                cast = "uint64_t" if u else "int64_t"
                lanes = 8 >> size
                off = lanes if q else 0
                prod = f"(({cast})recomp_v[{rn}].{sfld}[{off} + _i] * _s)"
                expr = f"(recomp_v[{rd}].{dfld}[_i] + ({dt}){prod})" if opcode == 0x2 else f"({dt}){prod}"
                return (
                    f"{{ {cast} _s = ({cast})recomp_v[{rm}].{sfld}[{idx}]; recomp_vreg_t _t = {{0}}; "
                    f"for (int _i = 0; _i < {lanes}; _i++) _t.{dfld}[_i] = {expr}; recomp_v[{rd}] = _t; }}"
                )

    # --- NEON Pairwise FADDP / ADDP ---
    if (insn & 0xBFA0FC00) == 0x2E20D400:  # FADDP
        q = (insn >> 30) & 1
        sz = (insn >> 22) & 1
        if sz == 1 and not q:
            return None
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = "df" if sz else "f"
        lanes = 2 if sz else (4 if q else 2)
        half = lanes >> 1
        return (
            f"{{ recomp_vreg_t _t = {{0}}; "
            f"for (int _i = 0; _i < {half}; _i++) {{ "
            f"_t.{fld}[_i] = recomp_v[{rn}].{fld}[2*_i] + recomp_v[{rn}].{fld}[2*_i+1]; "
            f"_t.{fld}[_i+{half}] = recomp_v[{rm}].{fld}[2*_i] + recomp_v[{rm}].{fld}[2*_i+1]; }} "
            f"recomp_v[{rd}] = _t; }}"
        )
    if (insn & 0xBF20FC00) == 0x0E20BC00:  # ADDP
        q = (insn >> 30) & 1
        size = (insn >> 22) & 3
        if size == 3 and not q:
            return None
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
        lanes = (16 if q else 8) >> size
        half = lanes >> 1
        return (
            f"{{ recomp_vreg_t _t = {{0}}; "
            f"for (int _i = 0; _i < {half}; _i++) {{ "
            f"_t.{fld}[_i] = recomp_v[{rn}].{fld}[2*_i] + recomp_v[{rn}].{fld}[2*_i+1]; "
            f"_t.{fld}[_i+{half}] = recomp_v[{rm}].{fld}[2*_i] + recomp_v[{rm}].{fld}[2*_i+1]; }} "
            f"recomp_v[{rd}] = _t; }}"
        )

    # --- Integer ADD/ADDS/SUB/SUBS (extended register: UXTB/H/W/X, SXTB/H/W/X) ---
    if (insn & 0x1FE00000) == 0x0B200000:
        sf = (insn >> 31) & 1
        op = (insn >> 30) & 1  # 0=ADD, 1=SUB
        set_flags = (insn >> 29) & 1
        rm = (insn >> 16) & 0x1F
        option = (insn >> 13) & 7
        imm3 = (insn >> 10) & 7
        if imm3 > 4:
            return None
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        is64 = bool(sf)
        lhs = ("sp" if rn == 31 else f"x[{rn}]") if is64 else (f"(uint32_t)sp" if rn == 31 else f"(uint32_t)x[{rn}]")
        rmv = _reg_read(rm, is64)
        ext_map = {
            0: f"(uint64_t)(uint8_t){rmv}",
            1: f"(uint64_t)(uint16_t){rmv}",
            2: f"(uint64_t)(uint32_t){rmv}",
            3: f"(uint64_t){rmv}",
            4: f"(uint64_t)(int64_t)(int8_t){rmv}",
            5: f"(uint64_t)(int64_t)(int16_t){rmv}",
            6: f"(uint64_t)(int64_t)(int32_t){rmv}",
            7: f"(uint64_t)(int64_t){rmv}",
        }
        rhs = f"(({ext_map[option]}) << {imm3})" if imm3 else f"({ext_map[option]})"
        if not is64:
            rhs = f"(uint32_t){rhs}"
        if set_flags:
            dst = "" if rd == 31 else (f"x[{rd}] = _r;" if is64 else f"x[{rd}] = (uint64_t)(uint32_t)_r;")
            return _emit_sub_flags(lhs, rhs, dst, is64) if op else _emit_add_flags(lhs, rhs, dst, is64)
        res = f"({lhs} - {rhs})" if op else f"({lhs} + {rhs})"
        if rd == 31:
            return f"sp = (uint64_t){res};" if is64 else f"sp = (uint64_t)(uint32_t){res};"
        return f"x[{rd}] = (uint64_t){res};" if is64 else f"x[{rd}] = (uint64_t)(uint32_t){res};"

    # --- NEON REV64 / REV32 / REV16 (vector, element reversal within container) ---
    if (insn & 0x9F3E0C00) == 0x0E200800 and ((insn >> 12) & 0x1F) in (0, 1):
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        opcode = (insn >> 12) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if opcode == 0:
            csize = 3 if u == 0 else 2  # log2 bytes: 64-bit (REV64) or 32-bit (REV32) container
        elif opcode == 1 and u == 0:
            csize = 1  # REV16
        else:
            csize = -1
        if csize >= 1 and size < csize:
            fld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
            per = 1 << (csize - size)
            lanes = (16 if q else 8) >> size
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.{fld}[(_i / {per}) * {per} + ({per} - 1 - (_i % {per}))] = recomp_v[{rn}].{fld}[_i]; "
                f"recomp_v[{rd}] = _t; }}"
            )

    # --- NEON Load/Store Multiple Structures: LD1/ST1/LD2/ST2/LD3/ST3/LD4/ST4 (no-wb & post-index) ---
    if (insn & 0xBFBF0000) == 0x0C000000 or (insn & 0xBFA00000) == 0x0C800000:
        q = (insn >> 30) & 1
        is_post = (insn >> 23) & 1
        is_load = (insn >> 22) & 1
        rm = (insn >> 16) & 0x1F
        opcode = (insn >> 12) & 0xF
        size = (insn >> 10) & 3
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        struct_spec = {0x7: (1, 1), 0xA: (2, 1), 0x6: (3, 1), 0x2: (4, 1), 0x8: (2, 2), 0x4: (3, 3), 0x0: (4, 4)}.get(opcode)
        if struct_spec is None:
            return None
        nregs, selem = struct_spec
        if selem >= 2 and size == 3 and not q:
            return None
        base = "sp" if rn == 31 else f"x[{rn}]"
        reg_bytes = 16 if q else 8
        total_bytes = nregs * reg_bytes
        wb = ""
        if is_post:
            wb = f" {base} += {total_bytes}ULL;" if rm == 31 else f" {base} += x[{rm}];"
        if selem == 1:
            ops: List[str] = []
            for k in range(nregs):
                r = (rt + k) & 31
                off_b = k * reg_bytes
                ea = f"(_ea + {off_b}ULL)" if off_b else "_ea"
                if is_load:
                    if q:
                        ops.append(f"memcpy(&recomp_v[{r}], (const void *)(gb + {ea}), 16);")
                    else:
                        ops.append(f"recomp_v[{r}].d[0] = *(const uint64_t *)(gb + {ea}); recomp_v[{r}].d[1] = 0ULL;")
                else:
                    if q:
                        ops.append(f"memcpy((void *)(gb + {ea}), &recomp_v[{r}], 16);")
                    else:
                        ops.append(f"*(uint64_t *)(gb + {ea}) = recomp_v[{r}].d[0];")
            return f"{{ uint64_t _ea = {base}; {' '.join(ops)}{wb} }}"
        lanes = reg_bytes >> size
        ebytes = 1 << size
        fld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
        ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
        if is_load:
            decls = " ".join(f"recomp_vreg_t _t{k} = {{0}};" for k in range(selem))
            inner = " ".join(
                f"_t{k}.{fld}[_i] = *(const {ct} *)(gb + (_ea + (uint64_t)((_i * {selem} + {k}) * {ebytes})));"
                for k in range(selem)
            )
            assigns = " ".join(f"recomp_v[{(rt + k) & 31}] = _t{k};" for k in range(selem))
            return f"{{ uint64_t _ea = {base}; {decls} for (int _i = 0; _i < {lanes}; _i++) {{ {inner} }} {assigns}{wb} }}"
        inner = " ".join(
            f"*({ct} *)(gb + (_ea + (uint64_t)((_i * {selem} + {k}) * {ebytes}))) = recomp_v[{(rt + k) & 31}].{fld}[_i];"
            for k in range(selem)
        )
        return f"{{ uint64_t _ea = {base}; for (int _i = 0; _i < {lanes}; _i++) {{ {inner} }}{wb} }}"

    # --- NEON Load/Store Single Structure (one lane or replicate, no-wb & post-index) ---
    if (insn & 0xBF9F0000) == 0x0D000000 or (insn & 0xBF800000) == 0x0D800000:
        q = (insn >> 30) & 1
        is_post = (insn >> 23) & 1
        is_load = (insn >> 22) & 1
        r_bit = (insn >> 21) & 1
        rm = (insn >> 16) & 0x1F
        opcode = (insn >> 13) & 7
        s_bit = (insn >> 12) & 1
        size = (insn >> 10) & 3
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base = "sp" if rn == 31 else f"x[{rn}]"
        selem = (((opcode & 1) << 1) | r_bit) + 1
        opc_hi = opcode >> 1
        if opc_hi == 3:  # LD1R / LD2R / LD3R / LD4R
            if not is_load or s_bit != 0:
                return None
            ebytes = 1 << size
            fld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
            ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
            lanes = (16 if q else 8) >> size
            total_bytes = selem * ebytes
            wb = ""
            if is_post:
                wb = f" {base} += {total_bytes}ULL;" if rm == 31 else f" {base} += x[{rm}];"
            parts: List[str] = []
            for k in range(selem):
                off_b = k * ebytes
                ea = f"(_ea + {off_b}ULL)" if off_b else "_ea"
                parts.append(
                    f"{{ {ct} _v = *(const {ct} *)(gb + {ea}); recomp_vreg_t _t = {{0}}; "
                    f"for (int _i = 0; _i < {lanes}; _i++) _t.{fld}[_i] = _v; recomp_v[{(rt + k) & 31}] = _t; }}"
                )
            return f"{{ uint64_t _ea = {base}; {' '.join(parts)}{wb} }}"
        if opc_hi == 0:
            fld, ct, idx, ebytes = "b", "uint8_t", (q << 3) | (s_bit << 2) | size, 1
        elif opc_hi == 1 and (size & 1) == 0:
            fld, ct, idx, ebytes = "h", "uint16_t", (q << 2) | (s_bit << 1) | (size >> 1), 2
        elif opc_hi == 2 and size == 0:
            fld, ct, idx, ebytes = "w", "uint32_t", (q << 1) | s_bit, 4
        elif opc_hi == 2 and size == 1 and s_bit == 0:
            fld, ct, idx, ebytes = "d", "uint64_t", q, 8
        else:
            fld = None
        if fld is not None:
            if selem == 1 and not is_post:
                lane = f"recomp_v[{rt}].{fld}[{idx}]"
                mem = f"*({ct} *)(gb + {base})"
                return f"{lane} = {mem};" if is_load else f"{mem} = {lane};"
            total_bytes = selem * ebytes
            wb = ""
            if is_post:
                wb = f" {base} += {total_bytes}ULL;" if rm == 31 else f" {base} += x[{rm}];"
            ops = []
            for k in range(selem):
                off_b = k * ebytes
                ea = f"(_ea + {off_b}ULL)" if off_b else "_ea"
                lane = f"recomp_v[{(rt + k) & 31}].{fld}[{idx}]"
                mem = f"*({ct} *)(gb + {ea})"
                ops.append(f"{lane} = {mem};" if is_load else f"{mem} = {lane};")
            return f"{{ uint64_t _ea = {base}; {' '.join(ops)}{wb} }}"
        return None

    # --- NEON CNT (per-byte population count: 8B / 16B) ---
    if (insn & 0xBFFFFC00) == 0x0E205800:
        q = (insn >> 30) & 1
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        lanes = 16 if q else 8
        return (
            f"{{ recomp_vreg_t _t = {{0}}; "
            f"for (int _i = 0; _i < {lanes}; _i++) _t.b[_i] = (uint8_t)__builtin_popcount((unsigned)recomp_v[{rn}].b[_i]); "
            f"recomp_v[{rd}] = _t; }}"
        )

    # --- NEON across-lanes widening sum: SADDLV / UADDLV (reduce to scalar Vd) ---
    if (insn & 0x9F3FFC00) == 0x0E303800:
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if size == 3 or (size == 2 and not q):
            return None
        sfld = {0: "b", 1: "h", 2: "w"}[size]
        ssfld = {0: "sb", 1: "sh", 2: "sw"}[size]
        dfld = {0: "h", 1: "w", 2: "d"}[size]
        dt = {0: "uint16_t", 1: "uint32_t", 2: "uint64_t"}[size]
        lanes = (16 if q else 8) >> size
        if u:
            return (
                f"{{ uint64_t _r = 0ULL; for (int _i = 0; _i < {lanes}; _i++) _r += (uint64_t)recomp_v[{rn}].{sfld}[_i]; "
                f"recomp_vreg_t _t = {{0}}; _t.{dfld}[0] = ({dt})_r; recomp_v[{rd}] = _t; }}"
            )
        return (
            f"{{ int64_t _r = 0LL; for (int _i = 0; _i < {lanes}; _i++) _r += (int64_t)recomp_v[{rn}].{ssfld}[_i]; "
            f"recomp_vreg_t _t = {{0}}; _t.{dfld}[0] = ({dt})_r; recomp_v[{rd}] = _t; }}"
        )

    # --- NEON across-lanes: ADDV, SMAXV/UMAXV, SMINV/UMINV (reduce to scalar Vd) ---
    if (insn & 0x9F3E0C00) == 0x0E300800:
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        opcode = (insn >> 12) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if size == 3 or (size == 2 and not q):
            return None
        kind = {(0, 0x1B): "add", (0, 0x0A): "smax", (1, 0x0A): "umax", (0, 0x1A): "smin", (1, 0x1A): "umin"}.get((u, opcode))
        if kind is None:
            return None
        sfld = {0: "b", 1: "h", 2: "w"}[size]
        ssfld = {0: "sb", 1: "sh", 2: "sw"}[size]
        ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t"}[size]
        st = {0: "int8_t", 1: "int16_t", 2: "int32_t"}[size]
        lanes = (16 if q else 8) >> size
        if kind == "add":
            body = f"_r = ({ct})(_r + recomp_v[{rn}].{sfld}[_i]);"
            init = f"({ct})0"
            ty = ct
        elif kind in ("smax", "smin"):
            cmp_ = ">" if kind == "smax" else "<"
            body = f"if (recomp_v[{rn}].{ssfld}[_i] {cmp_} _r) _r = recomp_v[{rn}].{ssfld}[_i];"
            init = f"recomp_v[{rn}].{ssfld}[0]"
            ty = st
        else:
            cmp_ = ">" if kind == "umax" else "<"
            body = f"if (recomp_v[{rn}].{sfld}[_i] {cmp_} _r) _r = recomp_v[{rn}].{sfld}[_i];"
            init = f"recomp_v[{rn}].{sfld}[0]"
            ty = ct
        return (
            f"{{ {ty} _r = {init}; for (int _i = {0 if kind == 'add' else 1}; _i < {lanes}; _i++) {{ {body} }} "
            f"recomp_vreg_t _t = {{0}}; _t.{sfld}[0] = ({ct})_r; recomp_v[{rd}] = _t; }}"
        )

    # --- NEON TBL / TBX (1-4 table registers, byte lookup) ---
    if (insn & 0xBFE08C00) == 0x0E000000:
        q = (insn >> 30) & 1
        rm = (insn >> 16) & 0x1F
        nreg = ((insn >> 13) & 3) + 1
        is_tbx = (insn >> 12) & 1
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        lanes = 16 if q else 8
        copies = " ".join(f"memcpy(_tbl + {16 * k}, &recomp_v[{(rn + k) & 31}], 16);" for k in range(nreg))
        init = f"recomp_v[{rd}]" if is_tbx else "(recomp_vreg_t){{0}}"
        fix = "" if q else " _t.d[1] = 0ULL;"
        return (
            f"{{ uint8_t _tbl[64]; {copies} recomp_vreg_t _t = {init}; "
            f"for (int _i = 0; _i < {lanes}; _i++) {{ uint8_t _x = recomp_v[{rm}].b[_i]; "
            f"if (_x < {16 * nreg}) _t.b[_i] = _tbl[_x]; else _t.b[_i] = {'_t.b[_i]' if is_tbx else '0'}; }}{fix} recomp_v[{rd}] = _t; }}"
        )

    # --- NEON & Scalar shift by register: SSHL/USHL, SQSHL/UQSHL, SRSHL/URSHL, SQRSHL/UQRSHL ---
    if ((insn & 0x9F200400) == 0x0E200400 or (insn & 0xDF200400) == 0x5E200400) and ((insn >> 11) & 0x1F) in (0x08, 0x09, 0x0A, 0x0B):
        is_scalar = ((insn >> 28) & 1) == 1
        q = 0 if is_scalar else ((insn >> 30) & 1)
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        opcode = (insn >> 11) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        is_sat = opcode in (0x09, 0x0B)
        is_rnd = opcode in (0x0A, 0x0B)
        if not (is_scalar and not is_sat) and not (not is_scalar and size == 3 and not q):
            fld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
            sfld = {0: "sb", 1: "sh", 2: "sw", 3: "sd"}[size]
            ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
            esize = 8 << size
            lanes = 1 if is_scalar else ((16 if q else 8) >> size)
            if is_sat:
                lbody = _emit_sat_lshift_body(
                    f"recomp_v[{rn}].{fld if u else sfld}[_i]", "_a", size, u == 0, u == 0
                )
                lshift_stmt = f"{{ {lbody} _t.{fld}[_i] = ({ct})_r; }}"
            else:
                lshift_stmt = f"_t.{fld}[_i] = ({ct})((_a >= {esize}) ? 0ULL : ((uint64_t)recomp_v[{rn}].{fld}[_i] << _a));"
            if u:
                if is_rnd:
                    rshift_stmt = (
                        f"uint64_t _uv = (uint64_t)recomp_v[{rn}].{fld}[_i]; "
                        f"if (_rsh > {esize}) _t.{fld}[_i] = 0; "
                        f"else if (_rsh == {esize}) _t.{fld}[_i] = ({ct})((_uv >> {esize - 1}) & 1ULL); "
                        f"else _t.{fld}[_i] = ({ct})((_uv >> _rsh) + ((_uv >> (_rsh - 1)) & 1ULL));"
                    )
                else:
                    rshift_stmt = f"_t.{fld}[_i] = ({ct})((_rsh >= {esize}) ? 0ULL : ((uint64_t)recomp_v[{rn}].{fld}[_i] >> _rsh));"
            else:
                if is_rnd:
                    rshift_stmt = (
                        f"int64_t _sv = (int64_t)recomp_v[{rn}].{sfld}[_i]; "
                        f"if (_rsh >= {esize}) _t.{fld}[_i] = 0; "
                        f"else _t.{fld}[_i] = ({ct})((_sv >> _rsh) + ((_sv >> (_rsh - 1)) & 1LL));"
                    )
                else:
                    rshift_stmt = (
                        f"int64_t _sv = (int64_t)recomp_v[{rn}].{sfld}[_i]; "
                        f"_t.{fld}[_i] = ({ct})((_rsh >= {esize}) ? (_sv < 0 ? ~0ULL : 0ULL) : (uint64_t)(_sv >> _rsh));"
                    )
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                f"int _a = (int)(int8_t)recomp_v[{rm}].{fld}[_i]; "
                f"if (_a >= 0) {{ {lshift_stmt} }} else {{ int _rsh = -_a; {rshift_stmt} }} "
                f"}} recomp_v[{rd}] = _t; }}"
            )

    # --- NEON & Scalar shift by immediate: SSHR/USHR/SSRA/USRA/SRSHR/URSHR/SRSRA/URSRA/SHL/SQSHL/UQSHL/SQSHLU, SHRN/RSHRN/SQSHRN/SQRSHRN/SQSHRUN/SQRSHRUN/UQSHRN/UQRSHRN, fixed-point ---
    if ((insn & 0x9F800400) == 0x0F000400 or (insn & 0xDF800400) == 0x5F000400) and ((insn >> 19) & 0xF) != 0:
        is_scalar = ((insn >> 28) & 1) == 1
        q = 1 if is_scalar else ((insn >> 30) & 1)
        u = (insn >> 29) & 1
        immh = (insn >> 19) & 0xF
        immhb = (immh << 3) | ((insn >> 16) & 7)
        opcode = (insn >> 11) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        size = immh.bit_length() - 1  # 0=B .. 3=D
        esize = 8 << size
        if opcode in (0x1C, 0x1F) and size in (2, 3):  # SCVTF/UCVTF (0x1C) / FCVTZS/FCVTZU (0x1F) fixed-point
            is_d = size == 3
            if not is_scalar and is_d and not q:
                return None
            fbits = 2 * esize - immhb
            lanes = 1 if is_scalar else (2 if is_d else (4 if q else 2))
            ffld = "df" if is_d else "f"
            ifld = "d" if is_d else "w"
            sifld = "sd" if is_d else "sw"
            if opcode == 0x1C:  # SCVTF / UCVTF
                src_f = ifld if u else sifld
                fct = "double" if is_d else "float"
                return (
                    f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                    f"_t.{ffld}[_i] = ({fct})ldexp((double)recomp_v[{rn}].{src_f}[_i], -{fbits}); "
                    f"recomp_v[{rd}] = _t; }}"
                )
            sat = _emit_fp_sat_cast("_v", is_d, u == 0, "trunc")
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                f"double _v = trunc(ldexp((double)recomp_v[{rn}].{ffld}[_i], {fbits})); "
                f"_t.{ifld}[_i] = {sat}; }} recomp_v[{rd}] = _t; }}"
            )
        if opcode in (0x10, 0x11, 0x12, 0x13) and size in (0, 1, 2):  # SHRN/RSHRN/SQSHRN/SQRSHRN/SQSHRUN/SQRSHRUN/UQSHRN/UQRSHRN (+ *2 / scalar)
            if is_scalar and u == 0 and opcode in (0x10, 0x11):
                return None
            sh = 2 * esize - immhb
            if not (1 <= sh <= esize):
                return None
            is_rnd = (opcode & 1) != 0
            is_sat = not (u == 0 and opcode in (0x10, 0x11))
            signed_src = (u == 0) or (opcode in (0x10, 0x11))
            signed_dst = (u == 0)
            sfld = ({0: "sh", 1: "sw", 2: "sd"} if signed_src else {0: "h", 1: "w", 2: "d"})[size]
            dfld = {0: "b", 1: "h", 2: "w"}[size]
            dt = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t"}[size]
            lanes = 1 if is_scalar else (8 >> size)
            init = f"recomp_v[{rd}]" if (not is_scalar and q) else "{0}"
            dst_off = lanes if (not is_scalar and q) else 0
            if signed_src:
                rnd_expr = f" + (({f'_s >> {sh - 1}'}) & 1LL)" if is_rnd else ""
                shift_stmt = f"int64_t _s = (int64_t)recomp_v[{rn}].{sfld}[_i]; int64_t _v = (_s >> {sh}){rnd_expr};"
            else:
                rnd_expr = f" + (({f'_u >> {sh - 1}'}) & 1ULL)" if is_rnd else ""
                shift_stmt = f"uint64_t _u = (uint64_t)recomp_v[{rn}].{sfld}[_i]; uint64_t _v = (_u >> {sh}){rnd_expr};"
            clamp_expr = _emit_narrow_clamp_expr("_v", size, signed_src, signed_dst) if is_sat else f"({dt})_v"
            return (
                f"{{ recomp_vreg_t _t = {init}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                f"{shift_stmt} _t.{dfld}[{dst_off} + _i] = {clamp_expr}; }} recomp_v[{rd}] = _t; }}"
            )
        allow_all_scalar_sizes = (opcode == 0x0E) or (opcode == 0x0C and u == 1)
        if (is_scalar and not allow_all_scalar_sizes and size != 3) or (not is_scalar and size == 3 and not q):
            return None
        fld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
        sfld = {0: "sb", 1: "sh", 2: "sw", 3: "sd"}[size]
        ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
        lanes = 1 if is_scalar else ((16 if q else 8) >> size)
        if opcode in (0x00, 0x02, 0x04, 0x06):  # SSHR/USHR (0), SSRA/USRA (2), SRSHR/URSHR (4), SRSRA/URSRA (6)
            sh = 2 * esize - immhb
            is_acc = (opcode & 2) != 0
            is_rnd = (opcode & 4) != 0
            if u:
                base_sh = "0ULL" if sh >= esize else f"((uint64_t)recomp_v[{rn}].{fld}[_i] >> {sh})"
                if is_rnd:
                    rnd_b = f"(((uint64_t)recomp_v[{rn}].{fld}[_i] >> {sh - 1}) & 1ULL)" if 1 <= sh <= esize else "0ULL"
                    val = f"({base_sh} + {rnd_b})"
                else:
                    val = base_sh
            else:
                base_sh = f"((int64_t)recomp_v[{rn}].{sfld}[_i] >> {min(sh, esize - 1)})"
                if is_rnd and 1 <= sh <= esize:
                    val = f"({base_sh} + (((int64_t)recomp_v[{rn}].{sfld}[_i] >> {sh - 1}) & 1LL))"
                else:
                    val = base_sh
            if is_acc:
                val = f"(recomp_v[{rd}].{fld}[_i] + ({ct}){val})"
        elif opcode == 0x0A and not u:  # SHL
            sh = immhb - esize
            val = f"(recomp_v[{rn}].{fld}[_i] << {sh})"
        elif opcode == 0x0E or (opcode == 0x0C and u == 1):  # SQSHL / UQSHL / SQSHLU
            sh = immhb - esize
            signed_src = (u == 0) or (opcode == 0x0C)
            signed_dst = (u == 0)
            body = _emit_sat_lshift_body(
                f"recomp_v[{rn}].{sfld if signed_src else fld}[_i]", str(sh), size, signed_src, signed_dst
            )
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                f"{body} _t.{fld}[_i] = ({ct})_r; }} recomp_v[{rd}] = _t; }}"
            )
        else:
            return None
        return (
            f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
            f"_t.{fld}[_i] = ({ct}){val}; recomp_v[{rd}] = _t; }}"
        )

    # --- NEON FP compare: FCMEQ/FCMGE/FCMGT (register) and vs #0.0 (FCMGT/FCMEQ/FCMLT/FCMGE/FCMLE) ---
    cmp_reg = {0x0E20E400: "==", 0x2E20E400: ">=", 0x2EA0E400: ">"}
    cmp_zero = {0x0EA0C800: ">", 0x0EA0D800: "==", 0x0EA0E800: "<", 0x2EA0C800: ">=", 0x2EA0D800: "<="}
    key_r = insn & 0xBFA0FC00
    key_z = insn & 0xBFBFFC00
    if key_r in cmp_reg or key_z in cmp_zero:
        q = (insn >> 30) & 1
        sz = (insn >> 22) & 1
        if sz == 1 and not q:
            return None
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = "df" if sz else "f"
        mfld = "d" if sz else "w"
        lanes = 2 if sz else (4 if q else 2)
        ones = "~0ULL" if sz else "0xFFFFFFFFu"
        if key_r in cmp_reg:
            rm = (insn >> 16) & 0x1F
            op = cmp_reg[key_r]
            rhs = f"recomp_v[{rm}].{fld}[_i]"
        else:
            op = cmp_zero[key_z]
            rhs = "0.0"
        return (
            f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
            f"_t.{mfld}[_i] = (recomp_v[{rn}].{fld}[_i] {op} {rhs}) ? {ones} : 0; recomp_v[{rd}] = _t; }}"
        )

    # --- NEON & Scalar FRECPS / FRSQRTS (fused Newton-Raphson step) ---
    if (insn & 0xBF20FC00) == 0x0E20FC00 or (insn & 0xDF20FC00) == 0x5E20FC00:
        is_scalar = ((insn >> 28) & 1) == 1
        q = 1 if is_scalar else ((insn >> 30) & 1)
        sz = (insn >> 22) & 1
        if not is_scalar and sz == 1 and not q:
            return None
        is_rsqrts = (insn >> 23) & 1
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        fld = "df" if sz else "f"
        ct = "double" if sz else "float"
        lanes = 1 if is_scalar else (2 if sz else (4 if q else 2))
        fma = "fma" if sz else "fmaf"
        two, three, half, zero = ("2.0", "3.0", "0.5", "0.0") if sz else ("2.0f", "3.0f", "0.5f", "0.0f")
        # ARM definitions (FPRecipStepFused / FPRSqrtStepFused):
        #   FRECPS(a,b)  = 2 - a*b   (2.0 if {a,b} == {0, Inf})
        #   FRSQRTS(a,b) = (3 - a*b) * 0.5  (1.5 if {a,b} == {0, Inf})
        inf_zero = f"((_a == {zero} && isinf(_b)) || (_b == {zero} && isinf(_a)))"
        expr = (
            f"({inf_zero} ? ({three} * {half}) : ({fma}(-(_a), _b, {three}) * {half}))"
            if is_rsqrts
            else f"({inf_zero} ? {two} : {fma}(-(_a), _b, {two}))"
        )
        return (
            f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
            f"{ct} _a = recomp_v[{rn}].{fld}[_i], _b = recomp_v[{rm}].{fld}[_i]; "
            f"_t.{fld}[_i] = {expr}; }} recomp_v[{rd}] = _t; }}"
        )

    # --- CRC32B/H/W/X and CRC32CB/CH/CW/CX ---
    # Fixed bits exclude bit12 (Castagnoli) and bits[11:10] (size).
    if (insn & 0x7FE0E000) == 0x1AC04000:
        sf = (insn >> 31) & 1
        sz = (insn >> 10) & 3
        castagnoli = (insn >> 12) & 1
        if (sf == 1) != (sz == 3):
            return None
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if rd == 31:
            return "/* crc32 to wzr */"
        poly = "0x82F63B78u" if castagnoli else "0xEDB88320u"
        nbytes = 1 << sz
        return (
            f"{{ uint32_t _c = (uint32_t){_reg_read(rn, False)}; uint64_t _d = {_reg_read(rm, bool(sf))}; "
            f"for (int _b = 0; _b < {nbytes}; _b++) {{ _c ^= (uint32_t)(_d & 0xFFu); _d >>= 8; "
            f"for (int _k = 0; _k < 8; _k++) _c = (_c >> 1) ^ ({poly} & (0u - (_c & 1u))); }} x[{rd}] = (uint64_t)_c; }}"
        )

    # --- Scalar FP conditional compare: FCCMP / FCCMPE ---
    if (insn & 0xFF200C00) == 0x1E200400:
        ftype = (insn >> 22) & 3
        if ftype not in (0, 1):
            return None
        rm = (insn >> 16) & 0x1F
        cond = (insn >> 12) & 0xF
        rn = (insn >> 5) & 0x1F
        nzcv = insn & 0xF
        ct = "double" if ftype == 1 else "float"
        f = "df[0]" if ftype == 1 else "f[0]"
        return (
            f"if ({_cond_expr(cond)}) {{ {ct} _a = recomp_v[{rn}].{f}, _b = recomp_v[{rm}].{f}; "
            f"if (isnan(_a) || isnan(_b)) {{ fl_n = 0; fl_z = 0; fl_c = 1; fl_v = 1; }} "
            f"else if (_a == _b) {{ fl_n = 0; fl_z = 1; fl_c = 1; fl_v = 0; }} "
            f"else if (_a < _b) {{ fl_n = 1; fl_z = 0; fl_c = 0; fl_v = 0; }} "
            f"else {{ fl_n = 0; fl_z = 0; fl_c = 1; fl_v = 0; }} }} else {{ "
            f"fl_n = {(nzcv >> 3) & 1}; fl_z = {(nzcv >> 2) & 1}; fl_c = {(nzcv >> 1) & 1}; fl_v = {nzcv & 1}; }}"
        )

    # --- Integer 1-source: RBIT, REV16, REV32, REV, CLZ ---
    if (insn & 0x7FFF0000) == 0x5AC00000:
        sf = (insn >> 31) & 1
        op2 = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if rd == 31:
            return "/* 1-src to xzr */"
        is64 = bool(sf)
        src = _reg_read(rn, is64)
        if op2 == 0:  # RBIT
            bits = 64 if is64 else 32
            ut = "uint64_t" if is64 else "uint32_t"
            return f"{{ {ut} _v = {src}, _r = 0; for (int _i = 0; _i < {bits}; _i++) {{ _r = (_r << 1) | (_v & 1); _v >>= 1; }} x[{rd}] = (uint64_t)_r; }}"
        if op2 == 1:  # REV16
            if is64:
                return f"{{ uint64_t _v = {src}; x[{rd}] = ((_v & 0x00FF00FF00FF00FFULL) << 8) | ((_v >> 8) & 0x00FF00FF00FF00FFULL); }}"
            return f"{{ uint32_t _v = {src}; x[{rd}] = (uint64_t)(((_v & 0x00FF00FFu) << 8) | ((_v >> 8) & 0x00FF00FFu)); }}"
        if op2 == 2:  # REV32 (64-bit) / REV (32-bit)
            if is64:
                return f"{{ uint64_t _v = {src}; x[{rd}] = ((uint64_t)__builtin_bswap32((uint32_t)_v)) | ((uint64_t)__builtin_bswap32((uint32_t)(_v >> 32)) << 32); }}"
            return f"x[{rd}] = (uint64_t)__builtin_bswap32({src});"
        if op2 == 3 and is64:  # REV (64-bit)
            return f"x[{rd}] = __builtin_bswap64({src});"
        if op2 == 4:  # CLZ
            if is64:
                return f"{{ uint64_t _v = {src}; x[{rd}] = _v ? (uint64_t)__builtin_clzll(_v) : 64ULL; }}"
            return f"{{ uint32_t _v = {src}; x[{rd}] = _v ? (uint64_t)__builtin_clz(_v) : 32ULL; }}"

    # --- NEON & Scalar AdvSIMD 2-register misc: SCVTF/UCVTF, FCVT*, FRINT*, XTN/XTN2, SHLL/SHLL2, CM* #0, ABS/NEG/MVN ---
    if (insn & 0x9F3E0C00) == 0x0E200800 or (insn & 0xDF3E0C00) == 0x5E200800:
        is_scalar = ((insn >> 28) & 1) == 1
        q = 0 if is_scalar else ((insn >> 30) & 1)
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        opcode = (insn >> 12) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        # 1) FP conversions, rounding, and reciprocal/rsqrt estimates (FRECPE/FRSQRTE)
        fp_spec = _ADVSIMD_2REG_FP_TABLE.get((u, opcode, (size >> 1) & 1))
        if fp_spec is not None:
            kind, arg, signed = fp_spec
            sz = size & 1
            if not (kind == "frint" and is_scalar) and not (not is_scalar and sz == 1 and not q):
                lanes = 1 if is_scalar else (2 if sz else (4 if q else 2))
                ffld = "df" if sz else "f"
                ifld = "d" if sz else "w"
                sifld = "sd" if sz else "sw"
                fct = "double" if sz else "float"
                if kind in ("frecpe", "frsqrte"):
                    zero = "0.0" if sz else "0.0f"
                    one = "1.0" if sz else "1.0f"
                    csign = "copysign" if sz else "copysignf"
                    sq = "sqrt" if sz else "sqrtf"
                    rhs = (
                        f"(_v == {zero} ? {csign}(INFINITY, _v) : ({one} / _v))"
                        if kind == "frecpe"
                        else f"(_v == {zero} ? {csign}(INFINITY, _v) : (_v < {zero} ? NAN : ({one} / {sq}(_v))))"
                    )
                    return (
                        f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                        f"{fct} _v = recomp_v[{rn}].{ffld}[_i]; _t.{ffld}[_i] = {rhs}; }} recomp_v[{rd}] = _t; }}"
                    )
                if kind == "frint":
                    rfn = arg + ("" if sz else "f")
                    return (
                        f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                        f"_t.{ffld}[_i] = {rfn}(recomp_v[{rn}].{ffld}[_i]); recomp_v[{rd}] = _t; }}"
                    )
                if kind == "cvtf":
                    src_f = sifld if signed else ifld
                    return (
                        f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                        f"_t.{ffld}[_i] = ({fct})recomp_v[{rn}].{src_f}[_i]; recomp_v[{rd}] = _t; }}"
                    )
                sat = _emit_fp_sat_cast("_v", bool(sz), signed, arg)
                return (
                    f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                    f"double _v = {arg}((double)recomp_v[{rn}].{ffld}[_i]); "
                    f"_t.{ifld}[_i] = {sat}; }} recomp_v[{rd}] = _t; }}"
                )
        # 2) Scalar FP compare vs #0.0 (FCMGT/FCMEQ/FCMLT/FCMGE/FCMLE)
        if is_scalar and size in (2, 3) and opcode in (0x0C, 0x0D, 0x0E):
            sz = size & 1
            scmp = {(0, 0x0C): ">", (0, 0x0D): "==", (0, 0x0E): "<", (1, 0x0C): ">=", (1, 0x0D): "<="}.get((u, opcode))
            if scmp is not None:
                ffld = "df" if sz else "f"
                mfld = "d" if sz else "w"
                ones = "~0ULL" if sz else "0xFFFFFFFFu"
                return (
                    f"{{ recomp_vreg_t _t = {{0}}; "
                    f"_t.{mfld}[0] = (recomp_v[{rn}].{ffld}[0] {scmp} 0.0) ? {ones} : 0; recomp_v[{rd}] = _t; }}"
                )
        # 3) XTN / XTN2, SQXTUN / SQXTUN2, SQXTN / SQXTN2, UQXTN / UQXTN2
        if opcode in (0x12, 0x14) and size in (0, 1, 2) and not (is_scalar and u == 0 and opcode == 0x12):
            sfld = {0: "h", 1: "w", 2: "d"}[size]
            ssfld = {0: "sh", 1: "sw", 2: "sd"}[size]
            dfld = {0: "b", 1: "h", 2: "w"}[size]
            dt = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t"}[size]
            lanes = 1 if is_scalar else (8 >> size)
            init = f"recomp_v[{rd}]" if (not is_scalar and q) else "{0}"
            dst_off = lanes if (not is_scalar and q) else 0
            if opcode == 0x12 and u == 0:  # XTN / XTN2
                expr = f"({dt})recomp_v[{rn}].{sfld}[_i]"
            elif opcode == 0x12 and u == 1:  # SQXTUN / SQXTUN2 (signed -> unsigned clamp)
                umax = {0: "255LL", 1: "65535LL", 2: "4294967295LL"}[size]
                expr = f"{{ int64_t _v = (int64_t)recomp_v[{rn}].{ssfld}[_i]; _t.{dfld}[{dst_off} + _i] = ({dt})(_v < 0 ? 0LL : (_v > {umax} ? {umax} : _v)); }}"
            elif opcode == 0x14 and u == 0:  # SQXTN / SQXTN2 (signed -> signed clamp)
                smin = {0: "-128LL", 1: "-32768LL", 2: "(-2147483647LL - 1LL)"}[size]
                smax = {0: "127LL", 1: "32767LL", 2: "2147483647LL"}[size]
                expr = f"{{ int64_t _v = (int64_t)recomp_v[{rn}].{ssfld}[_i]; _t.{dfld}[{dst_off} + _i] = ({dt})(int64_t)(_v < {smin} ? {smin} : (_v > {smax} ? {smax} : _v)); }}"
            else:  # UQXTN / UQXTN2 (unsigned -> unsigned clamp)
                umax = {0: "255ULL", 1: "65535ULL", 2: "4294967295ULL"}[size]
                expr = f"{{ uint64_t _v = (uint64_t)recomp_v[{rn}].{sfld}[_i]; _t.{dfld}[{dst_off} + _i] = ({dt})(_v > {umax} ? {umax} : _v); }}"
            if opcode == 0x12 and u == 0:
                return (
                    f"{{ recomp_vreg_t _t = {init}; for (int _i = 0; _i < {lanes}; _i++) "
                    f"_t.{dfld}[{dst_off} + _i] = {expr}; recomp_v[{rd}] = _t; }}"
                )
            return (
                f"{{ recomp_vreg_t _t = {init}; for (int _i = 0; _i < {lanes}; _i++) {expr} "
                f"recomp_v[{rd}] = _t; }}"
            )
        # 3b) CLZ vector (B/H/S)
        if not is_scalar and u == 1 and opcode == 0x04 and size in (0, 1, 2):
            fld = {0: "b", 1: "h", 2: "w"}[size]
            ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t"}[size]
            esize = 8 << size
            lanes = (16 if q else 8) >> size
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                f"unsigned _v = (unsigned)recomp_v[{rn}].{fld}[_i]; "
                f"_t.{fld}[_i] = ({ct})(_v ? (__builtin_clz(_v) - {32 - esize}) : {esize}); }} "
                f"recomp_v[{rd}] = _t; }}"
            )
        # 4) SHLL / SHLL2
        if not is_scalar and u == 1 and opcode == 0x13 and size in (0, 1, 2):
            sfld = {0: "b", 1: "h", 2: "w"}[size]
            dfld = {0: "h", 1: "w", 2: "d"}[size]
            dt = {0: "uint16_t", 1: "uint32_t", 2: "uint64_t"}[size]
            lanes = 8 >> size
            src_off = lanes if q else 0
            sh = 8 << size
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.{dfld}[_i] = (({dt})recomp_v[{rn}].{sfld}[{src_off} + _i]) << {sh}; recomp_v[{rd}] = _t; }}"
            )
        # 5) Integer compare vs #0: CMGT, CMEQ, CMLT, CMGE, CMLE
        cmz_op = {(0, 0x08): "> 0", (0, 0x09): "== 0", (0, 0x0A): "< 0", (1, 0x08): ">= 0", (1, 0x09): "<= 0"}.get((u, opcode))
        if cmz_op is not None and ((is_scalar and size == 3) or (not is_scalar and not (size == 3 and not q))):
            lanes = 1 if is_scalar else ((16 if q else 8) >> size)
            sfld = {0: "sb", 1: "sh", 2: "sw", 3: "sd"}[size]
            ufld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
            ones = {0: "0xFFu", 1: "0xFFFFu", 2: "0xFFFFFFFFu", 3: "~0ULL"}[size]
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.{ufld}[_i] = (recomp_v[{rn}].{sfld}[_i] {cmz_op}) ? {ones} : 0; recomp_v[{rd}] = _t; }}"
            )
        # 6) Integer ABS / NEG / MVN (NOT)
        if opcode == 0x0B and ((is_scalar and size == 3) or (not is_scalar and not (size == 3 and not q))):
            lanes = 1 if is_scalar else ((16 if q else 8) >> size)
            sfld = {0: "sb", 1: "sh", 2: "sw", 3: "sd"}[size]
            ufld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
            ut = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
            if u == 0:  # ABS
                expr = f"(_s < 0 ? ({ut})(0 - ({ut})_s) : ({ut})_s)"
                return (
                    f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                    f"int64_t _s = (int64_t)recomp_v[{rn}].{sfld}[_i]; _t.{ufld}[_i] = {expr}; }} recomp_v[{rd}] = _t; }}"
                )
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.{ufld}[_i] = ({ut})(0 - recomp_v[{rn}].{ufld}[_i]); recomp_v[{rd}] = _t; }}"
            )
        if not is_scalar and u == 1 and opcode == 0x05 and size == 0:  # MVN / NOT
            lanes = 16 if q else 8
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.b[_i] = (uint8_t)(~recomp_v[{rn}].b[_i]); recomp_v[{rd}] = _t; }}"
            )
        # 7) SADDLP / UADDLP (opc=0x02) & SADALP / UADALP (opc=0x06)
        if not is_scalar and opcode in (0x02, 0x06) and size in (0, 1, 2):
            sfld = ({0: "b", 1: "h", 2: "w"} if u else {0: "sb", 1: "sh", 2: "sw"})[size]
            dfld = {0: "h", 1: "w", 2: "d"}[size]
            dt = {0: "uint16_t", 1: "uint32_t", 2: "uint64_t"}[size]
            cast = "uint64_t" if u else "int64_t"
            pairs = (8 if q else 4) >> size
            sum_e = f"({dt})(({cast})recomp_v[{rn}].{sfld}[2*_i] + ({cast})recomp_v[{rn}].{sfld}[2*_i+1])"
            expr = f"({dt})(recomp_v[{rd}].{dfld}[_i] + {sum_e})" if opcode == 0x06 else sum_e
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {pairs}; _i++) "
                f"_t.{dfld}[_i] = {expr}; recomp_v[{rd}] = _t; }}"
            )
        # 8) SQABS (u=0, opc=0x07) & SQNEG (u=1, opc=0x07) (vec & scalar)
        if opcode == 0x07 and ((is_scalar and size in (0, 1, 2, 3)) or (not is_scalar and not (size == 3 and not q))):
            lanes = 1 if is_scalar else ((16 if q else 8) >> size)
            sfld = {0: "sb", 1: "sh", 2: "sw", 3: "sd"}[size]
            ufld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
            ut = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
            smin_s = {0: "INT8_MIN", 1: "INT16_MIN", 2: "INT32_MIN", 3: "INT64_MIN"}[size]
            smax_u = {0: "0x7FULL", 1: "0x7FFFULL", 2: "0x7FFFFFFFULL", 3: "0x7FFFFFFFFFFFFFFFULL"}[size]
            if u == 0:
                expr = f"((_s == {smin_s}) ? ({ut}){smax_u} : (_s < 0 ? ({ut})(0ULL - (uint64_t)_s) : ({ut})_s))"
            else:
                expr = f"((_s == {smin_s}) ? ({ut}){smax_u} : ({ut})(0ULL - (uint64_t)_s))"
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                f"int64_t _s = (int64_t)recomp_v[{rn}].{sfld}[_i]; _t.{ufld}[_i] = {expr}; }} recomp_v[{rd}] = _t; }}"
            )
        # 9) FCVTL / FCVTL2 (u=0, opc=0x17, size in 0..1)
        if not is_scalar and u == 0 and opcode == 0x17 and size in (0, 1):
            if size == 1:
                off = 2 if q else 0
                return (
                    f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < 2; _i++) "
                    f"_t.df[_i] = (double)recomp_v[{rn}].f[{off} + _i]; recomp_v[{rd}] = _t; }}"
                )
            off = 4 if q else 0
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < 4; _i++) "
                f"_t.f[_i] = recomp_f16_to_f32(recomp_v[{rn}].h[{off} + _i]); recomp_v[{rd}] = _t; }}"
            )

    # --- NEON & Scalar 3-same Integer: ADD/SUB D, SQADD/UQADD/SQSUB/UQSUB, SHADD/UHADD/SHSUB/UHSUB, SABD/UABD, MLA/MLS, SQDMULH/SQRDMULH, SMAXP/SMINP/UMAXP/UMINP, CM*, SMAX/SMIN/UMAX/UMIN ---
    if (insn & 0x9F200400) == 0x0E200400 or (insn & 0xDF200400) == 0x5E200400:
        is_scalar = ((insn >> 28) & 1) == 1
        q = 0 if is_scalar else ((insn >> 30) & 1)
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        opcode = (insn >> 11) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if is_scalar and size == 3 and opcode == 0x10:  # Scalar ADD/SUB Dd, Dn, Dm
            op = "-" if u else "+"
            return f"{{ recomp_vreg_t _t = {{0}}; _t.d[0] = recomp_v[{rn}].d[0] {op} recomp_v[{rm}].d[0]; recomp_v[{rd}] = _t; }}"
        if opcode in (0x01, 0x05) and ((is_scalar and size in (0, 1, 2, 3)) or (not is_scalar and not (size == 3 and not q))):
            lanes = 1 if is_scalar else ((16 if q else 8) >> size)
            is_sub = opcode == 0x05
            is_uns = u == 1
            fld = ({0: "b", 1: "h", 2: "w", 3: "d"} if is_uns else {0: "sb", 1: "sh", 2: "sw", 3: "sd"})[size]
            ufld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
            ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t", 3: "uint64_t"}[size]
            body = _emit_sat_addsub_body(f"recomp_v[{rn}].{fld}[_i]", f"recomp_v[{rm}].{fld}[_i]", size, is_sub, is_uns)
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                f"{body} _t.{ufld}[_i] = ({ct})_res; }} recomp_v[{rd}] = _t; }}"
            )
        if not is_scalar and size in (0, 1, 2) and opcode in (0x00, 0x04):  # SHADD/UHADD/SHSUB/UHSUB
            lanes = (16 if q else 8) >> size
            is_sub = opcode == 0x04
            ufld = {0: "b", 1: "h", 2: "w"}[size]
            sfld = {0: "sb", 1: "sh", 2: "sw"}[size]
            ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t"}[size]
            op = "-" if is_sub else "+"
            if u:
                if is_sub:
                    expr = f"({ct})(((int64_t)(uint64_t)recomp_v[{rn}].{ufld}[_i] - (int64_t)(uint64_t)recomp_v[{rm}].{ufld}[_i]) >> 1)"
                else:
                    expr = f"({ct})(((uint64_t)recomp_v[{rn}].{ufld}[_i] + (uint64_t)recomp_v[{rm}].{ufld}[_i]) >> 1)"
            else:
                expr = f"({ct})(((int64_t)recomp_v[{rn}].{sfld}[_i] {op} (int64_t)recomp_v[{rm}].{sfld}[_i]) >> 1)"
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.{ufld}[_i] = {expr}; recomp_v[{rd}] = _t; }}"
            )
        if not is_scalar and size in (0, 1, 2) and opcode == 0x0E:  # SABD / UABD
            lanes = (16 if q else 8) >> size
            sfld = ({0: "b", 1: "h", 2: "w"} if u else {0: "sb", 1: "sh", 2: "sw"})[size]
            ufld = {0: "b", 1: "h", 2: "w"}[size]
            ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t"}[size]
            cast = "uint64_t" if u else "int64_t"
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                f"{cast} _a = ({cast})recomp_v[{rn}].{sfld}[_i], _b = ({cast})recomp_v[{rm}].{sfld}[_i]; "
                f"_t.{ufld}[_i] = ({ct})((_a >= _b) ? (_a - _b) : (_b - _a)); }} recomp_v[{rd}] = _t; }}"
            )
        if not is_scalar and size in (0, 1, 2) and opcode == 0x12:  # MLA / MLS
            lanes = (16 if q else 8) >> size
            fld = {0: "b", 1: "h", 2: "w"}[size]
            ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t"}[size]
            op = "-" if u else "+"
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.{fld}[_i] = ({ct})(recomp_v[{rd}].{fld}[_i] {op} (recomp_v[{rn}].{fld}[_i] * recomp_v[{rm}].{fld}[_i])); "
                f"recomp_v[{rd}] = _t; }}"
            )
        if opcode == 0x16 and size in (1, 2):  # SQDMULH / SQRDMULH (vector & scalar)
            lanes = 1 if is_scalar else ((16 if q else 8) >> size)
            sfld = "sh" if size == 1 else "sw"
            ufld = "h" if size == 1 else "w"
            body = _emit_sqdmulh_body(f"recomp_v[{rn}].{sfld}[_i]", f"recomp_v[{rm}].{sfld}[_i]", size, u == 1)
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) {{ "
                f"{body} _t.{ufld}[_i] = _r; }} recomp_v[{rd}] = _t; }}"
            )
        if not is_scalar and size in (0, 1, 2) and opcode in (0x14, 0x15):  # SMAXP/UMAXP/SMINP/UMINP
            lanes = (16 if q else 8) >> size
            half = lanes >> 1
            is_min = opcode == 0x15
            cmp_ = "<" if is_min else ">"
            fld = ({0: "b", 1: "h", 2: "w"} if u else {0: "sb", 1: "sh", 2: "sw"})[size]
            ufld = {0: "b", 1: "h", 2: "w"}[size]
            ct = {0: "uint8_t", 1: "uint16_t", 2: "uint32_t"}[size]
            ty = ct if u else {0: "int8_t", 1: "int16_t", 2: "int32_t"}[size]
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {half}; _i++) {{ "
                f"{ty} _a0 = recomp_v[{rn}].{fld}[2*_i], _a1 = recomp_v[{rn}].{fld}[2*_i+1]; "
                f"_t.{ufld}[_i] = ({ct})((_a0 {cmp_} _a1) ? _a0 : _a1); "
                f"{ty} _b0 = recomp_v[{rm}].{fld}[2*_i], _b1 = recomp_v[{rm}].{fld}[2*_i+1]; "
                f"_t.{ufld}[_i+{half}] = ({ct})((_b0 {cmp_} _b1) ? _b0 : _b1); }} recomp_v[{rd}] = _t; }}"
            )
        cmp_spec = {
            (0, 0x06): ("s", ">"),
            (0, 0x07): ("s", ">="),
            (1, 0x06): ("u", ">"),
            (1, 0x07): ("u", ">="),
            (0, 0x11): ("tst", ""),
            (1, 0x11): ("u", "=="),
        }.get((u, opcode))
        if cmp_spec is not None and ((is_scalar and size == 3) or (not is_scalar and not (size == 3 and not q))):
            kind, op = cmp_spec
            lanes = 1 if is_scalar else ((16 if q else 8) >> size)
            fld = ({0: "sb", 1: "sh", 2: "sw", 3: "sd"} if kind == "s" else {0: "b", 1: "h", 2: "w", 3: "d"})[size]
            ufld = {0: "b", 1: "h", 2: "w", 3: "d"}[size]
            ones = {0: "0xFFu", 1: "0xFFFFu", 2: "0xFFFFFFFFu", 3: "~0ULL"}[size]
            if kind == "tst":
                cond = f"((recomp_v[{rn}].{ufld}[_i] & recomp_v[{rm}].{ufld}[_i]) != 0)"
            else:
                cond = f"(recomp_v[{rn}].{fld}[_i] {op} recomp_v[{rm}].{fld}[_i])"
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.{ufld}[_i] = {cond} ? {ones} : 0; recomp_v[{rd}] = _t; }}"
            )
        minmax_spec = {
            (0, 0x0C): ("s", ">"),
            (0, 0x0D): ("s", "<"),
            (1, 0x0C): ("u", ">"),
            (1, 0x0D): ("u", "<"),
        }.get((u, opcode))
        if minmax_spec is not None and not is_scalar and size in (0, 1, 2):
            signedness, op = minmax_spec
            lanes = (16 if q else 8) >> size
            fld = ({0: "sb", 1: "sh", 2: "sw"} if signedness == "s" else {0: "b", 1: "h", 2: "w"})[size]
            ufld = {0: "b", 1: "h", 2: "w"}[size]
            a, b = f"recomp_v[{rn}].{fld}[_i]", f"recomp_v[{rm}].{fld}[_i]"
            return (
                f"{{ recomp_vreg_t _t = {{0}}; for (int _i = 0; _i < {lanes}; _i++) "
                f"_t.{ufld}[_i] = ({a} {op} {b}) ? ({a}) : ({b}); recomp_v[{rd}] = _t; }}"
            )

    return None


def _is_leaf_function(fn_insns: Sequence[int]) -> bool:
    """Return True if a bounded function performs no calls, indirect jumps, or system/exception insns."""
    if len(fn_insns) > 2000:
        return False
    for w in fn_insns:
        if (
            (w & 0xFC000000) == 0x94000000      # BL
            or (w & 0xFF000000) == 0xD4000000   # SVC / HVC / SMC / BRK / HLT
            or ((w & 0xFE000000) == 0xD6000000 and (w & 0xFFFFFC1F) != 0xD65F0000)  # BR / BLR / etc. except plain RET
        ):
            return False
    return True


def _fn_reads_flags(fn_insns: Sequence[int]) -> bool:
    """Return True if any instruction in the function reads NZCV flags."""
    for w in fn_insns:
        if (
            (w & 0xFF000010) == 0x54000000      # B.cond
            or (w & 0x1FE00000) == 0x1A800000   # CSEL/CSINC/CSINV/CSNEG
            or (w & 0x5F200C00) == 0x1E200C00   # FCSEL
            or (w & 0x3FE00410) == 0x3A400000   # CCMP/CCMN
            or (w & 0xFF200C00) == 0x1E200400   # FCCMP/FCCMPE
            or (w & 0x1FE0FC00) == 0x1A000000   # ADC/ADCS/SBC/SBCS
        ):
            return True
    return False


def _adr_target(w: int, pc: int) -> Optional[Tuple[int, int]]:
    """ADR Xd, label -> (rd, absolute target). None if `w` is not ADR."""
    if (w & 0x9F000000) != 0x10000000:
        return None
    imm = (((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3)
    if imm & 0x100000:
        imm -= 0x200000
    return (w & 0x1F), (pc + imm) & 0xFFFFFFFFFFFFFFFF


def _adrp_page(w: int, pc: int) -> Optional[Tuple[int, int]]:
    """ADRP Xd, page -> (rd, page address). None if `w` is not ADRP."""
    if (w & 0x9F000000) != 0x90000000:
        return None
    imm = (((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3)
    if imm & 0x100000:
        imm -= 0x200000
    return (w & 0x1F), (pc & ~0xFFF) + (imm << 12)


def _add_imm64(w: int) -> Optional[Tuple[int, int, int]]:
    """ADD Xd, Xn, #imm -> (rd, rn, imm). None otherwise."""
    if (w & 0xFF800000) != 0x91000000:
        return None
    imm = (w >> 10) & 0xFFF
    if (w >> 22) & 1:
        imm <<= 12
    return (w & 0x1F), ((w >> 5) & 0x1F), imm


def _add_lsl(w: int, shift: int) -> Optional[Tuple[int, int, int]]:
    """ADD Xd, Xn, Xm, lsl #shift -> (rd, rn, rm)."""
    if (w & 0xFF200000) != 0x8B000000:
        return None
    if ((w >> 22) & 3) != 0 or ((w >> 10) & 0x3F) != shift:
        return None
    return (w & 0x1F), ((w >> 5) & 0x1F), ((w >> 16) & 0x1F)


def _ldrb_or_ldrh_reg(w: int) -> Optional[Tuple[int, int, int, int]]:
    """LDRB/LDRH (register, LSL) -> (entry_size, index_reg, base_reg, rt)."""
    if (w & 0x3F200C00) != 0x38200800:
        return None
    size = (w >> 30) & 3
    if size not in (0, 1):
        return None
    # Natural scale: byte unshifted, half shifted by 1.
    if ((w >> 12) & 1) != size:
        return None
    return (1 << size), ((w >> 16) & 0x1F), ((w >> 5) & 0x1F), (w & 0x1F)


def _ldrsw_reg(w: int) -> Optional[Tuple[int, int, int, int]]:
    """LDRSW (register, UXTW/LSL/SXTW #2) -> (4, index_reg, base_reg, rt)."""
    if (w & 0xFFE00C00) != 0xB8A00800:
        return None
    if ((w >> 13) & 7) not in (2, 3, 6):
        return None
    if ((w >> 12) & 1) != 1:
        return None
    return 4, ((w >> 16) & 0x1F), ((w >> 5) & 0x1F), (w & 0x1F)


def _cmp_imm(w: int) -> Optional[Tuple[int, int]]:
    """CMP Wn/Xn, #imm or non-destructive SUBS Wd/Xd, Wn/Xn, #imm -> (rn, imm)."""
    if (w & 0x7F800000) != 0x71000000:
        return None
    rd = w & 0x1F
    rn = (w >> 5) & 0x1F
    if rd != 31 and rd == rn:
        return None
    imm = (w >> 10) & 0xFFF
    if (w >> 22) & 1:
        imm <<= 12
    return rn, imm


def _ccmp_imm(w: int) -> Optional[Tuple[int, int]]:
    """CCMP Wn/Xn, #imm, #nzcv, cond -> (rn, imm5)."""
    if (w & 0x7FE00C10) != 0x7A400800:
        return None
    return ((w >> 5) & 0x1F), ((w >> 16) & 0x1F)


def _mov_reg(w: int) -> Optional[Tuple[int, int]]:
    """MOV Wd, Wm / MOV Xd, Xm (ORR Rd, ZR, Rm) -> (rd, rm)."""
    if (w & 0xFFE0FFE0) not in (0x2A0003E0, 0xAA0003E0):
        return None
    return (w & 0x1F), ((w >> 16) & 0x1F)


def _clobbers(w: int, reg: int) -> bool:
    """Conservative: could this instruction write GPR `reg`? Branches do not."""
    if reg == 31:
        return False
    if (w & 0xFC000000) in (0x14000000, 0x94000000):
        return False
    if (w & 0xFF000010) == 0x54000000:
        return False
    if (w & 0x7E000000) in (0x34000000, 0x36000000):
        return False
    if (w & 0xFFFFFC1F) in (0xD61F0000, 0xD63F0000, 0xD65F0000):
        return False
    # Flag-only compares (Rd == XZR/WZR), CCMP/CCMN, and MSR/hints/barriers.
    if (w & 0x7F20001F) == 0x6B00001F or (w & 0x7F80001F) == 0x7100001F:
        return False
    if (w & 0x7F20001F) == 0x6A00001F or (w & 0x7F80001F) == 0x7200001F:
        return False
    if (w & 0x3FE00410) == 0x3A400000 or (w & 0xFFE00000) == 0xD5000000:
        return False
    # Scalar FP & AdvSIMD: bits [28:25] == x111. Only SMOV/UMOV, FCVT*->GPR, and FMOV Rd, Vn write GPRs.
    if (w & 0x0E000000) == 0x0E000000:
        if (w & 0xBFE0FC00) in (0x0E002C00, 0x0E003C00):
            return (w & 0x1F) == reg
        if (w & 0x7F200000) == 0x1E000000:
            if ((w >> 19) & 3) == 3 and ((w >> 16) & 7) in (0, 1):
                return (w & 0x1F) == reg
            return False
        if (w & 0x7F20FC00) == 0x1E200000:
            if ((w >> 16) & 7) in (0, 1, 4, 5, 6):
                return (w & 0x1F) == reg
            return False
        return False
    # Load/Store Pair (V=0 GPR, V=1 SIMD): STP/LDP/STNP/LDNP.
    if (w & 0x3A000000) == 0x28000000:
        if ((w >> 23) & 1) and ((w >> 5) & 0x1F) == reg:  # pre/post-index writeback Rn
            return True
        if ((w >> 22) & 1) and not ((w >> 26) & 1):  # GPR load writes Rt and Rt2
            return (w & 0x1F) == reg or ((w >> 10) & 0x1F) == reg
        return False
    # Load/Store Single Unsigned Immediate (V=0 GPR, V=1 SIMD).
    if (w & 0x3B000000) == 0x39000000:
        if (w >> 26) & 1:
            return False
        size = (w >> 30) & 3
        opc = (w >> 22) & 3
        if opc == 0 or (size == 3 and opc >= 2):  # STR* or PRFM
            return False
        return (w & 0x1F) == reg
    # Load/Store Single Unscaled, Pre/Post-Index, Reg-Offset, Atomic, PAC.
    if (w & 0x3B000000) == 0x38000000:
        is_simd = bool((w >> 26) & 1)
        size = (w >> 30) & 3
        opc = (w >> 22) & 3
        if not ((w >> 21) & 1):
            mode = (w >> 10) & 3
            if mode in (1, 3) and ((w >> 5) & 0x1F) == reg:  # pre/post-index writeback Rn
                return True
            if is_simd or opc == 0 or (size == 3 and opc == 2 and mode == 0):
                return False
            return (w & 0x1F) == reg
        if ((w >> 10) & 3) == 2:  # register offset
            if is_simd or opc == 0 or (size == 3 and opc == 2):
                return False
            return (w & 0x1F) == reg
        if ((w >> 10) & 3) in (1, 3) and ((w >> 11) & 1) and ((w >> 5) & 0x1F) == reg:
            return True
        return (w & 0x1F) == reg
    # Load Literal (V=0 GPR, V=1 SIMD) / PRFM literal.
    if (w & 0x3B000000) == 0x18000000:
        if (w >> 26) & 1 or ((w >> 30) & 3) == 3:
            return False
        return (w & 0x1F) == reg
    # AdvSIMD Load/Store Structures (LD1..ST4): only post-index updates Rn.
    if (w & 0xBF000000) == 0x0C000000 or (w & 0xBF200000) == 0x0D000000:
        return bool((w >> 23) & 1) and ((w >> 5) & 0x1F) == reg
    # Load/Store Exclusive, Acquire/Release, and CAS/CASP.
    if (w & 0x3F000000) == 0x08000000:
        if (w & 0xBFA07C00) == 0x08207C00:  # CASP writes Rs and Rs+1
            rs = (w >> 16) & 0x1F
            return reg in (rs, (rs + 1) & 0x1F)
        if (w & 0x3FA07C00) == 0x08A07C00:  # CAS writes Rs
            return ((w >> 16) & 0x1F) == reg
        is_load = bool((w >> 22) & 1)
        if not is_load:
            return ((w >> 16) & 0x1F) == reg if not ((w >> 23) & 1) else False
        if (w >> 21) & 1:  # LDXP/LDAXP writes Rt and Rt2
            return (w & 0x1F) == reg or ((w >> 10) & 0x1F) == reg
        return (w & 0x1F) == reg
    return (w & 0x1F) == reg


def _sets_flags_or_branch(w: int) -> bool:
    """Instructions that overwrite NZCV flags or divert control flow."""
    if (w & 0xFC000000) in (0x14000000, 0x94000000):  # B / BL
        return True
    if (w & 0xFF000010) == 0x54000000:  # B.cond
        return True
    if (w & 0xFE000000) == 0xD6000000:  # BR / BLR / RET
        return True
    if (w & 0x7F800000) == 0x72000000:  # ANDS imm (distinct from MOVK 0x728/0xF28)
        return True
    top8 = (w >> 24) & 0xFF
    if top8 in (
        0x31, 0x71, 0xB1, 0xF1,  # ADDS/SUBS imm
        0x2B, 0x6B, 0xAB, 0xEB,  # ADDS/SUBS shifted/extended reg
        0x6A, 0xEA,              # ANDS shifted reg
        0x3A, 0x7A, 0xBA, 0xFA,  # ADCS/SBCS / CCMP
    ):
        return True
    if (w & 0xFF20FC00) == 0x1E202000:  # FCMP / FCCMP
        return True
    return False


def _bcond_target(w: int, pc: int) -> Optional[Tuple[int, int]]:
    """B.cond -> (cond, target). cond 2 = HS, 8 = HI."""
    if (w & 0xFF000010) != 0x54000000:
        return None
    imm = _sign_extend((w >> 5) & 0x7FFFF, 19)
    return (w & 0xF), pc + imm * 4


def _is_branch_or_call(w: int) -> bool:
    """Return True if instruction is B, BL, B.cond, CBZ, CBNZ, TBZ, TBNZ, BR, BLR, or RET."""
    return (
        (w & 0xFC000000) in (0x14000000, 0x94000000)
        or (w & 0xFF000010) == 0x54000000
        or (w & 0x7E000000) in (0x34000000, 0x36000000)
        or (w & 0xFFFFFC1F) in (0xD61F0000, 0xD63F0000, 0xD65F0000)
    )


def _is_bb_terminator(w: int) -> bool:
    """Return True if instruction terminates or branches a basic block."""
    return (
        (w & 0xFC000000) == 0x14000000
        or (w & 0xFF000010) == 0x54000000
        or (w & 0x7E000000) in (0x34000000, 0x36000000)
        or (w & 0xFFFFFC1F) in (0xD61F0000, 0xD65F0000)
        or (w & 0xFFFF0000) == 0x00000000
        or (w & 0xFFE0001F) == 0xD4200000
    )


def find_jumptable_targets(
    text: bytes,
    text_base: int,
    rodata: bytes,
    rodata_base: int,
) -> dict:
    """Map each byte/halfword/signed-word jump-table BR to the arm PCs it can reach.

    Handles compiler scheduling gaps (up to 15 instructions) between ``ADD`` and
    ``BR``, hoisted ``ADRP+ADD`` table bases (including ``MOV`` aliases),
    ``UBFM``/``AND`` index aliases, bitmask-bounded jump tables without a trailing
    ``CMP``, and outlined ``CMP + B.LS/B.LO`` bounds checks.
    """
    n = len(text) // 4
    words = struct.unpack_from(f"<{n}I", text, 0)
    out: dict = {}

    def pc_of(idx: int) -> int:
        return text_base + idx * 4

    def is_epilogue_restore(w2: int, reg: int, at_idx: int, limit: int) -> bool:
        if reg < 19 or ((w2 >> 26) & 1) or ((w2 >> 5) & 0x1F) not in (29, 31):
            return False
        if not (
            (w2 & 0x3A400000) == 0x28400000
            or (w2 & 0x3B400000) == 0x39400000
            or (w2 & 0x3B600000) == 0x38400000
        ):
            return False
        for fwd in range(1, 13):
            at = at_idx + fwd
            if at >= limit:
                break
            fw = words[at]
            if (fw & 0xFFFFFC1F) == 0xD65F0000:
                return True
            if _is_branch_or_call(fw):
                break
        return False

    def resolve_table_va(tbl_reg: int, load_at: int) -> Optional[int]:
        cur_reg = tbl_reg
        if cur_reg == 31:
            return None
        addi_imm = None
        adrp_reg = None
        add_at = None
        for step in range(1, min(load_at, 2048) + 1):
            at_idx = load_at - step
            w2 = words[at_idx]
            mov = _mov_reg(w2)
            if mov and mov[0] == cur_reg:
                if mov[1] == 31:
                    return None
                cur_reg = mov[1]
                continue
            cand = _add_imm64(w2)
            if cand and cand[0] == cur_reg:
                addi_imm = cand[2]
                adrp_reg = cand[1]
                add_at = at_idx
                break
            if _clobbers(w2, cur_reg):
                if is_epilogue_restore(w2, cur_reg, at_idx, load_at):
                    continue
                break
        if add_at is None or addi_imm is None or adrp_reg is None or adrp_reg == 31:
            return None
        cur_reg = adrp_reg
        for step in range(1, min(add_at, 256) + 1):
            at_idx = add_at - step
            w2 = words[at_idx]
            mov = _mov_reg(w2)
            if mov and mov[0] == cur_reg:
                if mov[1] == 31:
                    return None
                cur_reg = mov[1]
                continue
            got = _adrp_page(w2, pc_of(at_idx))
            if got and got[0] == cur_reg:
                return got[1] + addi_imm
            if _clobbers(w2, cur_reg):
                if is_epilogue_restore(w2, cur_reg, at_idx, add_at):
                    continue
                break
        return None

    def match_dispatch(br_idx: int, br_reg: int) -> Optional[Tuple[int, int, int, int, int, bool]]:
        for gap in range(0, 16):
            if br_idx - 3 - gap < 0:
                break
            if gap > 0:
                prev = words[br_idx - gap]
                if _clobbers(prev, br_reg):
                    break
                if (
                    (prev & 0xFC000000) in (0x14000000, 0x94000000)
                    or (prev & 0xFF000010) == 0x54000000
                    or (prev & 0x7E000000) in (0x34000000, 0x36000000)
                ):
                    break
            add_idx = br_idx - 1 - gap
            # Form A: LDRB/LDRH + ADD (shift 2)
            addw = _add_lsl(words[add_idx], 2)
            if addw and addw[0] == br_reg and addw[1] == br_reg:
                loadw = None
                load_at = None
                adr = None
                for back in range(1, 10):
                    idx = add_idx - back
                    if idx < 0:
                        break
                    if loadw is None:
                        lw = _ldrb_or_ldrh_reg(words[idx])
                        if lw and lw[3] == addw[2]:
                            loadw = lw
                            load_at = idx
                    if adr is None:
                        ad = _adr_target(words[idx], pc_of(idx))
                        if ad and ad[0] == br_reg:
                            adr = ad
                if loadw and adr and load_at is not None:
                    esize, idx_reg, tbl_reg, _ldr_rt = loadw
                    tva = resolve_table_va(tbl_reg, load_at)
                    if tva is not None:
                        return (tva, esize, idx_reg, adr[1], load_at, False)
            # Form B: 32-bit signed LDRSW + ADD (shift 0)
            add0 = _add_lsl(words[add_idx], 0)
            if add0 and add0[0] == br_reg:
                _, r1, r2 = add0
                if r1 == r2:
                    continue
                loadw = None
                load_at = None
                for back in range(1, 10):
                    idx = add_idx - back
                    if idx < 0:
                        break
                    lw = _ldrsw_reg(words[idx])
                    if lw and lw[3] in (r1, r2):
                        loadw = lw
                        load_at = idx
                        break
                if loadw and load_at is not None:
                    _esize, idx_reg, tbl_reg, ldr_rt = loadw
                    other_reg = r2 if ldr_rt == r1 else r1
                    tva = resolve_table_va(tbl_reg, load_at)
                    if tva is not None:
                        if other_reg == tbl_reg:
                            for idx in range(add_idx - 1, load_at, -1):
                                ad = _adr_target(words[idx], pc_of(idx))
                                if ad and ad[0] == other_reg:
                                    return (tva, 4, idx_reg, ad[1], load_at, True)
                            return (tva, 4, idx_reg, tva, load_at, True)
                        for back in range(1, 12):
                            idx = add_idx - back
                            if idx < 0:
                                break
                            ad = _adr_target(words[idx], pc_of(idx))
                            if ad and ad[0] == other_reg:
                                return (tva, 4, idx_reg, ad[1], load_at, True)
                        if resolve_table_va(other_reg, add_idx) == tva:
                            return (tva, 4, idx_reg, tva, load_at, True)
        return None

    def infer_bcond_count(
        cmp_at: int,
        imm_val: int,
        allow_fwd: bool,
        load_at: int,
        br_idx: int,
    ) -> Optional[Tuple[int, int, int]]:
        lo_pc = pc_of(max(0, load_at - 16))
        hi_pc = pc_of(load_at)
        for fwd in range(1, 64):
            at = cmp_at + fwd
            if at >= br_idx:
                break
            bc = _bcond_target(words[at], pc_of(at))
            if bc:
                cond, tgt = bc
                if allow_fwd and cond in (2, 8):
                    return (imm_val + (1 if cond == 8 else 0), at, tgt)
                if cond in (3, 9) and lo_pc <= tgt <= hi_pc:
                    return (imm_val + (1 if cond == 9 else 0), at, tgt)
            if _sets_flags_or_branch(words[at]):
                break
        return None

    matched_sites: List[Tuple[int, Tuple[int, int, int, int, int, bool]]] = []
    for i, w in enumerate(words):
        if (w & 0xFFFFFC1F) != 0xD61F0000 or i < 5:
            continue
        br_reg = (w >> 5) & 0x1F
        matched = match_dispatch(i, br_reg)
        if matched is not None:
            matched_sites.append((i, matched))
    all_table_vas = sorted({m[0] for _, m in matched_sites})

    eh_ranges: Optional[List[Tuple[int, int]]] = None
    eh_starts: List[int] = []
    fn_branch_cache: Dict[Tuple[int, int], Set[int]] = {}
    text_end = text_base + len(text)

    for i, matched in matched_sites:
        table_va, esize, idx_reg, base_tgt, load_at, is_signed32 = matched
        count = None
        alias = {idx_reg}
        alias_def_at: Dict[int, int] = {idx_reg: load_at}
        and_mask_count = None
        pending_cmps: List[Tuple[int, int, int, int, int]] = []
        for back in range(1, min(load_at, 96) + 1):
            at_idx = load_at - back
            w2 = words[at_idx]
            op_kind = None
            op_rd = op_src = -1
            op_mask: Optional[int] = None
            op_immr = op_imms = 0
            mov = _mov_reg(w2)
            if mov:
                op_kind = "mov"
                op_rd, op_src = mov
            elif (w2 & 0x7F800000) == 0x53000000:
                op_kind = "ubfm"
                op_rd = w2 & 0x1F
                op_src = (w2 >> 5) & 0x1F
                op_immr = (w2 >> 16) & 0x3F
                op_imms = (w2 >> 10) & 0x3F
            elif (w2 & 0x7F800000) == 0x12000000:
                op_kind = "and"
                op_rd = w2 & 0x1F
                op_src = (w2 >> 5) & 0x1F
                op_mask = decode_bit_masks(
                    (w2 >> 22) & 1, (w2 >> 10) & 0x3F, (w2 >> 16) & 0x3F, bool((w2 >> 31) & 1)
                )

            if op_kind is not None:
                if op_rd in alias and (op_kind != "ubfm" or op_imms >= op_immr):
                    if op_kind == "ubfm":
                        width = op_imms - op_immr + 1
                        if 1 <= width <= 8 and and_mask_count is None:
                            and_mask_count = 1 << width
                    elif op_kind == "and":
                        if (
                            op_mask
                            and (op_mask & (op_mask + 1)) == 0
                            and op_mask + 1 <= 256
                            and and_mask_count is None
                        ):
                            and_mask_count = op_mask + 1
                    alias.add(op_src)
                    if op_rd == op_src:
                        alias_def_at[op_src] = at_idx
                    else:
                        alias_def_at.setdefault(op_src, at_idx)
                    if op_kind == "mov":
                        for p_reg, p_cnt, p_at, _, _ in pending_cmps:
                            if (
                                p_reg == op_src
                                and p_at - at_idx <= 4
                                and not any(_clobbers(words[k], op_src) for k in range(at_idx + 1, p_at))
                                and (and_mask_count is None or p_cnt <= and_mask_count)
                            ):
                                count = p_cnt
                                break
                        if count is not None:
                            break
                if op_src in alias:
                    for p_reg, p_cnt, p_at, _, _ in pending_cmps:
                        if not (
                            op_rd == p_reg
                            and p_at - at_idx <= 12
                            and not any(_clobbers(words[k], p_reg) for k in range(at_idx + 1, p_at))
                            and not any(
                                _clobbers(words[k], op_src)
                                for k in range(at_idx + 1, alias_def_at[op_src])
                            )
                            and (and_mask_count is None or p_cnt <= and_mask_count)
                        ):
                            continue
                        if op_kind == "and" and not (op_mask is not None and p_cnt <= op_mask + 1):
                            continue
                        if op_kind == "ubfm" and not (
                            op_imms >= op_immr
                            and (op_imms - op_immr + 1 > 16 or p_cnt <= (1 << (op_imms - op_immr + 1)))
                        ):
                            continue
                        count = p_cnt
                        break
                    if count is not None:
                        break
            cmpw = _cmp_imm(w2) or _ccmp_imm(w2)
            if cmpw is None:
                continue
            cand = infer_bcond_count(at_idx, cmpw[1], True, load_at, i)
            if cand is None:
                continue
            cand_count, bcond_at, bcond_tgt = cand
            if cmpw[0] in alias:
                if and_mask_count is None or cand_count <= and_mask_count:
                    count = cand_count
                    break
            else:
                pending_cmps.append((cmpw[0], cand_count, at_idx, bcond_at, bcond_tgt))
        if count is None:
            for back in range(1, min(load_at, 256) + 1):
                at_idx = load_at - back
                cmpw = _cmp_imm(words[at_idx]) or _ccmp_imm(words[at_idx])
                if cmpw is None or cmpw[0] not in alias:
                    continue
                cand = infer_bcond_count(at_idx, cmpw[1], False, load_at, i)
                if cand is not None and (and_mask_count is None or cand[0] <= and_mask_count):
                    count = cand[0]
                    break
        if count is None and (and_mask_count is None or and_mask_count == 256):
            for p_reg, p_cnt, p_at, p_bcond_at, p_bcond_tgt in pending_cmps:
                if (
                    load_at - p_at <= 16
                    and p_bcond_at is not None
                    and not (pc_of(p_at) < p_bcond_tgt <= pc_of(i))
                    and not any(_is_branch_or_call(words[k]) for k in range(p_bcond_at + 1, load_at))
                    and (and_mask_count is None or p_cnt <= and_mask_count)
                ):
                    count = p_cnt
                    break
        if count is None and and_mask_count is not None:
            count = and_mask_count

        off = table_va - rodata_base
        if count is None and and_mask_count is None and not is_signed32:
            if eh_ranges is None:
                eh_ranges = sorted(find_eh_frame_functions(rodata, rodata_base, text_base, len(text)))
                eh_starts = [s for s, _ in eh_ranges]
            br_pc = pc_of(i)
            r_idx = bisect.bisect_right(eh_starts, br_pc) - 1
            if r_idx < 0:
                continue
            fn_s, fn_e = eh_ranges[r_idx]
            if not (fn_s <= br_pc < fn_e):
                continue
            fn_key = (fn_s, fn_e)
            fn_branch_tgts = fn_branch_cache.get(fn_key)
            if fn_branch_tgts is None:
                fn_branch_tgts = set()
                s_idx = (fn_s - text_base) // 4
                e_idx = (fn_e - text_base) // 4
                for idx in range(s_idx, e_idx):
                    bt = _branch_target_if_any(words[idx], pc_of(idx))
                    if bt is not None and fn_s <= bt < fn_e:
                        fn_branch_tgts.add(bt)
                fn_branch_cache[fn_key] = fn_branch_tgts
            nt_idx = bisect.bisect_right(all_table_vas, table_va)
            next_tva = all_table_vas[nt_idx] if nt_idx < len(all_table_vas) else None
            if next_tva is not None and (next_tva - table_va) <= 64 * esize:
                max_entries = min(64, (next_tva - table_va) // esize)
            else:
                max_entries = 32
            arms = []
            seen_nonzero = False
            zero_run = 0
            for k in range(max_entries):
                entry_off = off + k * esize
                if entry_off < 0 or entry_off + esize > len(rodata):
                    break
                if esize == 1:
                    entry = rodata[entry_off]
                else:
                    entry = struct.unpack_from("<H", rodata, entry_off)[0]
                if entry == 0:
                    if seen_nonzero:
                        zero_run += 1
                        if zero_run >= 3:
                            break
                else:
                    seen_nonzero = True
                    zero_run = 0
                tgt = base_tgt + entry * 4
                if not (base_tgt <= tgt < fn_e and text_base <= tgt < text_end) or (tgt - text_base) % 4 != 0:
                    break
                prev_idx = (tgt - text_base) // 4 - 1
                if not (
                    tgt == base_tgt
                    or tgt in fn_branch_tgts
                    or (prev_idx >= 0 and _is_bb_terminator(words[prev_idx]))
                ):
                    break
                arms.append(tgt)
            if len(arms) >= 2 and len(set(arms)) >= 2:
                out[br_pc] = arms
            continue

        if not count or count > 4096:
            continue
        if off < 0 or off + count * esize > len(rodata):
            continue
        arms = []
        if is_signed32:
            for k in range(count):
                entry = struct.unpack_from("<i", rodata, off + k * 4)[0]
                tgt = (base_tgt + entry) & 0xFFFFFFFFFFFFFFFF
                if not (
                    text_base <= tgt < text_end
                    and (tgt - text_base) % 4 == 0
                    and abs(tgt - pc_of(i)) <= 0x40000
                ):
                    arms = []
                    break
                arms.append(tgt)
        else:
            for k in range(count):
                if esize == 1:
                    entry = rodata[off + k]
                else:
                    entry = struct.unpack_from("<H", rodata, off + k * 2)[0]
                tgt = base_tgt + entry * 4
                if not (base_tgt <= tgt <= base_tgt + 0x10000):
                    arms = []
                    break
                if text_base <= tgt < text_end and (tgt - text_base) % 4 == 0:
                    arms.append(tgt)
        if arms:
            out[pc_of(i)] = arms
    return out


def find_tpidr_functions(
    text: bytes,
    text_base: int,
    fn_starts: Sequence[int],
) -> List[int]:
    """Return sorted function start VAs within [text_base, text_base + len(text)) that access TPIDRRO_EL0 or TPIDR_EL0."""
    text_end = text_base + len(text)
    sorted_starts = sorted({pc for pc in fn_starts if text_base <= pc < text_end})
    if not sorted_starts:
        return []
    hits: Set[int] = set()
    limit = len(text) - (len(text) % 4)
    for off in range(0, limit, 4):
        w = struct.unpack_from("<I", text, off)[0]
        # MRS Rt, TPIDRRO_EL0 (0xD53BD060..0xD53BD07F) or MRS/MSR TPIDR_EL0 (0xD51BD040/0xD53BD040..+0x1F)
        if (w & 0xFFFFFFE0) == 0xD53BD060 or (w & 0xFFDFFFE0) == 0xD51BD040:
            pc = text_base + off
            idx = bisect.bisect_right(sorted_starts, pc) - 1
            if idx >= 0:
                hits.add(sorted_starts[idx])
    return sorted(hits)


def find_bitops_functions(
    text: bytes,
    text_base: int,
    fn_starts: Sequence[int],
) -> List[int]:
    """Return sorted function start VAs within [text_base, text_base + len(text)) using EXTR, RORV, CNT, or UADDLV/SADDLV."""
    text_end = text_base + len(text)
    sorted_starts = sorted({pc for pc in fn_starts if text_base <= pc < text_end})
    if not sorted_starts:
        return []
    hits: Set[int] = set()
    limit = len(text) - (len(text) % 4)
    for off in range(0, limit, 4):
        w = struct.unpack_from("<I", text, off)[0]
        sf = (w >> 31) & 1
        is_extr = (
            (w & 0x7FA00000) == 0x13800000
            and ((w >> 22) & 1) == sf
            and ((w >> 10) & 0x3F) < (64 if sf else 32)
        )
        is_rorv = (w & 0x7FE0FC00) == 0x1AC02C00
        is_cnt = (w & 0xBFFFFC00) == 0x0E205800
        sz = (w >> 22) & 3
        is_addlv = (w & 0x9F3FFC00) == 0x0E303800 and (sz < 2 or (sz == 2 and bool((w >> 30) & 1)))
        if is_extr or is_rorv or is_cnt or is_addlv:
            pc = text_base + off
            idx = bisect.bisect_right(sorted_starts, pc) - 1
            if idx >= 0:
                hits.add(sorted_starts[idx])
    return sorted(hits)


def _is_crypto_dsp_word(w: int) -> bool:
    """Return True if 32-bit ARM64 instruction word `w` is an ARMv8 Crypto, DSP, or MTE tag opcode."""
    if (w & 0xFFFF0C00) == 0x4E280800 and ((w >> 12) & 0x1F) in (4, 5, 6, 7):  # AES
        return True
    if (w & 0xFFFF0C00) == 0x5E280800 and ((w >> 12) & 0x1F) in (0, 1, 2):  # SHA1H/SHA1SU1/SHA256SU0
        return True
    if (w & 0xFFE08C00) == 0x5E000000 and ((w >> 12) & 7) <= 6:  # SHA 3-reg
        return True
    if (w & 0x9F20FC00) == 0x0E20E000 and ((w >> 22) & 3) in (0, 3):  # PMULL/PMULL2
        return True
    if (w & 0xBF20FC00) == 0x2E209C00 and ((w >> 22) & 3) == 0:  # PMUL
        return True
    if (w & 0x9F20FC00) == 0x0E207000 and ((w >> 22) & 3) != 3:  # SABDL/UABDL
        return True
    if ((w & 0x9F800400) == 0x0F000400 or (w & 0xDF800400) == 0x5F000400) and ((w >> 19) & 0xF) != 0:
        if ((w >> 11) & 0x1F) in (0x0C, 0x0E, 0x10, 0x11, 0x12, 0x13):  # SHRN*/RSHRN*/SQSHRN*/SQRSHRN*/SQSHL*/UQSHL*
            return True
    if (w & 0x9F200400) == 0x0E200400 or (w & 0xDF200400) == 0x5E200400:
        opc = (w >> 11) & 0x1F
        if opc in (0x09, 0x0A, 0x0B) or (opc == 0x0E and ((w >> 28) & 1) == 0 and ((w >> 22) & 3) != 3):
            return True
    if (w & 0x9F3E0C00) == 0x0E200800 and ((w >> 12) & 0x1F) in (0x01, 0x02, 0x06, 0x07, 0x17):
        return True
    if (w & 0xDF3E0C00) == 0x5E200800 and ((w >> 12) & 0x1F) == 0x07:
        return True
    if (w & 0xFF200000) == 0xD9200000 and ((w >> 10) & 3) != 0:
        return True
    return False


def find_crypto_dsp_functions(
    text: bytes,
    text_base: int,
    fn_starts: Sequence[int],
) -> List[int]:
    """Return sorted function start VAs within [text_base, text_base + len(text)) using ARMv8 Crypto or DSP ops."""
    text_end = text_base + len(text)
    sorted_starts = sorted({pc for pc in fn_starts if text_base <= pc < text_end})
    if not sorted_starts:
        return []
    hits: Set[int] = set()
    n_words = len(text) // 4
    words = struct.unpack_from(f"<{n_words}I", text, 0)
    for i, w in enumerate(words):
        if _is_crypto_dsp_word(w):
            pc = text_base + i * 4
            idx = bisect.bisect_right(sorted_starts, pc) - 1
            if idx >= 0:
                hits.add(sorted_starts[idx])
    return sorted(hits)


def find_fpsimd_functions(
    text: bytes,
    text_base: int,
    fn_starts: Sequence[int],
) -> List[int]:
    """Return sorted function start VAs within [text_base, text_base + len(text)) using newly added FP, AdvSIMD, Crypto, DSP, or ADC/SBC ops."""
    text_end = text_base + len(text)
    sorted_starts = sorted({pc for pc in fn_starts if text_base <= pc < text_end})
    if not sorted_starts:
        return []
    hits: Set[int] = set()
    n_words = len(text) // 4
    words = struct.unpack_from(f"<{n_words}I", text, 0)
    fp_int_extra_keys = set(_FP_INT_RMODE_TABLE) - {(3, 0), (3, 1)}
    vec_2reg_new_opcs = {0x01, 0x02, 0x04, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x12, 0x13, 0x14, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D}
    vec_3same_new_opcs = {0x00, 0x01, 0x04, 0x05, 0x06, 0x07, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x11, 0x12, 0x14, 0x15, 0x16}
    vec_idx_int_opcs = {0x0, 0x2, 0x4, 0x8, 0xA, 0xC, 0xD}
    vec_fp3_new_masks = {0x2EA0D400, 0x2E20F400, 0x2EA0F400, 0x2E20C400, 0x2EA0C400, 0x0E20C400, 0x0EA0C400}
    sca_pair_fp_masks = {0x7E30D800, 0x7E30F800, 0x7EB0F800, 0x7E30C800, 0x7EB0C800}
    vec_across_fp_masks = {0x6E30F800, 0x6EB0F800, 0x6E30C800, 0x6EB0C800}
    for i, w in enumerate(words):
        hit = False
        if _is_crypto_dsp_word(w):
            hit = True
        elif (w & 0x1FE0FC00) == 0x1A000000:  # ADC/ADCS/SBC/SBCS
            hit = True
        elif (w & 0x3F000000) == 0x18000000:  # LDR Wt/Xt/LDRSW/PRFM #label
            hit = True
        elif (w & 0xFFC00000) == 0xF9800000 or (w & 0xFFE00C00) in (0xF8800000, 0xF8A00800):  # PRFM/PRFUM
            hit = True
        elif (w & 0x7F200000) == 0x1E000000 and ((w >> 22) & 3) in (0, 1):  # GPR<->FP fixed-point
            hit = True
        elif (w & 0x7F20FC00) == 0x1E200000 and ((w >> 22) & 3) in (0, 1):  # FCVT{N,P,M,A}{S,U}
            if (((w >> 19) & 3), ((w >> 16) & 7)) in fp_int_extra_keys:
                hit = True
        elif (w & 0x7F207C00) == 0x1E204000 and ((w >> 22) & 3) in (0, 1):  # Scalar FP FRINT*
            if ((w >> 15) & 0x3F) in _SCALAR_FRINT_TABLE:
                hit = True
        elif (w & 0xDF000400) == 0x5F000000:  # Scalar indexed float & SQDMULH/SQRDMULH
            hit = True
        elif (w & 0x9F000400) == 0x0F000000 and ((w >> 12) & 0xF) in vec_idx_int_opcs:  # Vector int indexed
            hit = True
        elif (w & 0xBFA0FC00) in vec_fp3_new_masks or (w & 0xFFA0FC00) == 0x7EA0D400:  # FABD/FMAXP/FMINP/FMAXNM/FMINNM
            hit = True
        elif (w & 0xBF20FC00) == 0x0E20FC00 or (w & 0xDF20FC00) == 0x5E20FC00:  # FRECPS/FRSQRTS
            hit = True
        elif (w & 0xFFBFFC00) in sca_pair_fp_masks or (w & 0xFFFFFC00) in vec_across_fp_masks:
            hit = True  # Scalar FADDP/FMAXP/FMINP & vector FMAXV/FMINV
        elif (w & 0xDF3E0C00) == 0x5E200800:  # AdvSIMD scalar 2-reg misc
            hit = True
        elif (w & 0x9F3E0C00) == 0x0E200800:  # AdvSIMD vector 2-reg misc (new opcodes + REV32)
            opc = (w >> 12) & 0x1F
            u = (w >> 29) & 1
            if opc in vec_2reg_new_opcs or (u == 1 and opc == 0x05 and ((w >> 22) & 3) == 0) or (u == 1 and opc == 0x00 and ((w >> 22) & 3) in (0, 1)):
                hit = True
        elif ((w & 0x9F800400) == 0x0F000400 or (w & 0xDF800400) == 0x5F000400) and ((w >> 19) & 0xF) != 0:
            opc = (w >> 11) & 0x1F
            if opc in (0x02, 0x04, 0x06, 0x0C, 0x0E, 0x10, 0x11, 0x12, 0x13, 0x14, 0x1C, 0x1F) or ((w >> 28) & 1) == 1:
                hit = True
        elif (w & 0x9F200400) == 0x0E200400 or (w & 0xDF200400) == 0x5E200400:  # 3-same new opcodes + scalar ADD/SUB D
            opc = (w >> 11) & 0x1F
            if opc in vec_3same_new_opcs or ((w & 0xDFE0FC00) == 0x5EE08400):
                hit = True
        elif (w & 0x9FF80C00) == 0x0F000400:  # FMOV/MVNI/ORR/BIC/MOVI(16b/MSL)
            op = (w >> 29) & 1
            cmode = (w >> 12) & 0xF
            if not ((op == 0 and cmode in (0x0, 0x2, 0x4, 0x6, 0xE)) or (op == 1 and cmode == 0xE)):
                hit = True
        elif (w & 0xBF200000) == 0x0C000000:  # Multi-struct LD/ST
            hit = True
        elif (w & 0xBF000000) == 0x0D000000:  # Single-struct LD/ST (new LD2/3/4, LDxR, or post-index)
            is_post = (w >> 23) & 1
            r_bit = (w >> 21) & 1
            opc = (w >> 13) & 7
            if is_post or r_bit or (opc & 1):
                hit = True
        if hit:
            pc = text_base + i * 4
            idx = bisect.bisect_right(sorted_starts, pc) - 1
            if idx >= 0:
                hits.add(sorted_starts[idx])
    return sorted(hits)


UNRESOLVED_PC_TRAP_C = (
    '  if (!f) { char _m[64] = "unresolved indirect branch target pc=0x0000000000000000"; '
    'static const char _h[] = "0123456789abcdef"; '
    'for (int _i = 0; _i < 16; _i++) _m[39 + _i] = _h[(pc >> ((15 - _i) * 4)) & 0xFULL]; '
    'api->hle_log(2, "RECOMP", _m); __builtin_trap(); }\n'
)

UNRESOLVED_PC_TRAP_FN_C = (
    "static RECOMP_NOINLINE_COLD RECOMP_NORETURN void recomp_trap_unresolved("
    "const RecompHostAPI_v1 *api, uint64_t pc) {\n"
    '  char _m[64] = "unresolved indirect branch target pc=0x0000000000000000";\n'
    '  static const char _h[] = "0123456789abcdef";\n'
    "  for (int _i = 0; _i < 16; _i++) _m[39 + _i] = _h[(pc >> ((15 - _i) * 4)) & 0xFULL];\n"
    '  api->hle_log(2, "RECOMP", _m);\n'
    "  __builtin_trap();\n"
    "}\n"
)

RECOMP_L1_CACHE_SIZE = 1024
RECOMP_LOOKUP_CACHE_SIZE = 32768


def build_recomp_dispatch_c(pcs: Sequence[int]) -> str:
    """Emit the sorted dispatch table, TLS L1 + shared L2 lookup caches, and recomp_call_pc."""
    sorted_pcs = sorted(set(pcs))
    decls = "\n".join(
        f"uint64_t recomp_fn_{pc:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);"
        for pc in sorted_pcs
    )
    entries = ",\n".join(f"  {{0x{pc:X}ULL, recomp_fn_{pc:010X}}}" for pc in sorted_pcs)
    l1_mask = RECOMP_L1_CACHE_SIZE - 1
    mask = RECOMP_LOOKUP_CACHE_SIZE - 1
    return (
        decls
        + "\ntypedef uint64_t (*recomp_fn_t)(const RecompHostAPI_v1 *, uint64_t *, uint64_t);\n"
        "typedef struct { uint64_t pc; recomp_fn_t fn; } recomp_dispatch_ent;\n"
        f"static const recomp_dispatch_ent recomp_dispatch_table[] = {{\n{entries}\n}};\n"
        # Pack (pc >> 2) [bits 63:24] and 1-based table index [bits 23:0] into a single
        # 64-bit relaxed atomic slot so concurrent threads never read torn {pc, fn} pairs.
        f"static uint64_t recomp_lookup_cache[{RECOMP_LOOKUP_CACHE_SIZE}U];\n"
        "#ifdef _MSC_VER\n"
        "#define RECOMP_LIKELY(x) (x)\n"
        "#define RECOMP_UNLIKELY(x) (x)\n"
        "#define RECOMP_ATOMIC_LOAD64(p) (*(volatile const uint64_t *)(p))\n"
        "#define RECOMP_ATOMIC_STORE64(p, v) (*(volatile uint64_t *)(p) = (v))\n"
        "#define RECOMP_TLS __declspec(thread)\n"
        "#define RECOMP_NOINLINE_COLD __declspec(noinline)\n"
        "#define RECOMP_NORETURN __declspec(noreturn)\n"
        "#define RECOMP_INLINE static __forceinline\n"
        "#else\n"
        "#define RECOMP_LIKELY(x) __builtin_expect(!!(x), 1)\n"
        "#define RECOMP_UNLIKELY(x) __builtin_expect(!!(x), 0)\n"
        "#define RECOMP_ATOMIC_LOAD64(p) __atomic_load_n((p), __ATOMIC_RELAXED)\n"
        "#define RECOMP_ATOMIC_STORE64(p, v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)\n"
        "#if defined(__linux__) && defined(__x86_64__)\n"
        '#define RECOMP_TLS __thread __attribute__((tls_model("initial-exec")))\n'
        "#else\n"
        "#define RECOMP_TLS __thread\n"
        "#endif\n"
        "#define RECOMP_NOINLINE_COLD __attribute__((noinline, cold))\n"
        "#define RECOMP_NORETURN __attribute__((noreturn))\n"
        "#define RECOMP_INLINE static inline __attribute__((always_inline))\n"
        "#endif\n"
        # Thread-local pointer (8 bytes static TLS so dlopen never exceeds glibc's
        # default static TLS surplus) to a lazily allocated 16 KiB L1 cache (zero
        # atomics, stores fn directly) in front of the shared 256 KiB cache.
        "#include <stdlib.h>\n"
        "#if !defined(_WIN32)\n"
        "#include <pthread.h>\n"
        "#endif\n"
        "static RECOMP_TLS recomp_dispatch_ent *recomp_l1_ptr;\n"
        "#if !defined(_WIN32)\n"
        "static pthread_once_t recomp_l1_key_once = PTHREAD_ONCE_INIT;\n"
        "static pthread_key_t recomp_l1_key;\n"
        "static void recomp_l1_key_init(void) { (void)pthread_key_create(&recomp_l1_key, free); }\n"
        "#endif\n"
        "static recomp_dispatch_ent *recomp_l1_ensure(void) {\n"
        "  recomp_dispatch_ent *tbl = recomp_l1_ptr;\n"
        "  if (RECOMP_UNLIKELY(!tbl)) {\n"
        f"    tbl = (recomp_dispatch_ent *)calloc({RECOMP_L1_CACHE_SIZE}U, sizeof(recomp_dispatch_ent));\n"
        "    if (tbl) {\n"
        "#if !defined(_WIN32)\n"
        "      (void)pthread_once(&recomp_l1_key_once, recomp_l1_key_init);\n"
        "      (void)pthread_setspecific(recomp_l1_key, tbl);\n"
        "#endif\n"
        "      recomp_l1_ptr = tbl;\n"
        "    }\n"
        "  }\n"
        "  return tbl;\n"
        "}\n"
        "static recomp_fn_t recomp_lookup_fn_slow(uint64_t pc) {\n"
        f"  uint32_t l1_slot = (uint32_t)(((pc >> 2) ^ (pc >> 11)) & {l1_mask}U);\n"
        f"  uint32_t slot = (uint32_t)((pc >> 2) & {mask}U);\n"
        "  if (RECOMP_LIKELY((pc & 3ULL) == 0ULL && (pc >> 42) == 0ULL)) {\n"
        "    uint64_t ent = RECOMP_ATOMIC_LOAD64(&recomp_lookup_cache[slot]);\n"
        "    uint64_t tag = (pc >> 2) << 24;\n"
        "    if (RECOMP_LIKELY((ent & ~0xFFFFFFULL) == tag && (ent & 0xFFFFFFULL) != 0ULL)) {\n"
        "      recomp_fn_t f = recomp_dispatch_table[(uint32_t)(ent & 0xFFFFFFULL) - 1U].fn;\n"
        "      recomp_dispatch_ent *tbl = recomp_l1_ensure();\n"
        "      if (RECOMP_LIKELY(tbl != 0)) { tbl[l1_slot].pc = pc; tbl[l1_slot].fn = f; }\n"
        "      return f;\n"
        "    }\n"
        "  }\n"
        "  unsigned lo = 0, hi = (unsigned)(sizeof(recomp_dispatch_table) / sizeof(recomp_dispatch_table[0]));\n"
        "  while (lo < hi) {\n"
        "    unsigned mid = lo + ((hi - lo) >> 1);\n"
        "    if (recomp_dispatch_table[mid].pc == pc) {\n"
        "      recomp_fn_t f = recomp_dispatch_table[mid].fn;\n"
        "      if ((pc & 3ULL) == 0ULL && (pc >> 42) == 0ULL && mid < 0xFFFFFFU - 1U) {\n"
        "        uint64_t packed = ((pc >> 2) << 24) | (uint64_t)(mid + 1U);\n"
        "        RECOMP_ATOMIC_STORE64(&recomp_lookup_cache[slot], packed);\n"
        "      }\n"
        "      recomp_dispatch_ent *tbl = recomp_l1_ensure();\n"
        "      if (RECOMP_LIKELY(tbl != 0)) { tbl[l1_slot].pc = pc; tbl[l1_slot].fn = f; }\n"
        "      return f;\n"
        "    }\n"
        "    if (recomp_dispatch_table[mid].pc < pc) lo = mid + 1; else hi = mid;\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
        "RECOMP_INLINE recomp_fn_t recomp_lookup_fn_fast(uint64_t pc) {\n"
        "  recomp_dispatch_ent *tbl = recomp_l1_ptr;\n"
        "  if (RECOMP_LIKELY(tbl != 0)) {\n"
        f"    uint32_t l1_slot = (uint32_t)(((pc >> 2) ^ (pc >> 11)) & {l1_mask}U);\n"
        "    recomp_dispatch_ent *e = &tbl[l1_slot];\n"
        "    if (RECOMP_LIKELY(e->pc == pc && e->fn != 0)) {\n"
        "      return e->fn;\n"
        "    }\n"
        "  }\n"
        "  return recomp_lookup_fn_slow(pc);\n"
        "}\n"
        + UNRESOLVED_PC_TRAP_FN_C
        + "#ifdef _WIN32\n__declspec(dllexport)\n#endif\n"
        "recomp_fn_t recomp_lookup_fn(uint64_t pc) {\n"
        "  return recomp_lookup_fn_fast(pc);\n"
        "}\n"
        "uint64_t recomp_call_pc(const RecompHostAPI_v1 *api, uint64_t pc, uint64_t *x, uint64_t sp) {\n"
        "  if (RECOMP_UNLIKELY(api->snapshot_regs)) api->snapshot_regs(x, sp, pc);\n"
        "  recomp_fn_t f = recomp_lookup_fn_fast(pc);\n"
        "  if (RECOMP_UNLIKELY(!f)) recomp_trap_unresolved(api, pc);\n"
        "  return f(api, x, sp);\n}"
    )


def lift_arm64_text_to_c(
    text_bytes: bytes,
    base_pc: int = GUEST_TEXT_BASE,
    extra_starts: Sequence[int] = (),
    extra_labels: Sequence[int] = (),
    jump_tables: Optional[dict] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    external_fn_pcs: Optional[Iterable[int]] = None,
) -> LiftedProgram:
    """
    Partition an ARM64 .text section into lifted C99 functions on RET boundaries,
    generating intra-function branch labels, NZCV flags, forward declarations,
    intra-module direct calls (-Wl,-Bsymbolic), recomp_module_entry(const RecompHostAPI_v1 *api),
    and .recomp_pcs mapping entries.
    """
    if len(text_bytes) % 4 != 0:
        raise ValueError("ARM64 .text section length must be a multiple of 4 bytes")

    insns = [
        struct.unpack_from("<I", text_bytes, off)[0]
        for off in range(0, len(text_bytes), 4)
    ]
    if not insns:
        insns = [0xD2800000, 0xD65F03C0]  # movz x0, #0; ret

    # Function boundary discovery: starts = entry + BL targets + extra (code pointers in data);
    # a function ends at RET / BR / unconditional B only when no earlier in-function branch
    # targets beyond it (max_branch_target), or when the next instruction is a known start.
    n_insn = len(insns)
    starts: Set[int] = {0}
    for idx in extra_starts:
        if base_pc <= idx < base_pc + n_insn * 4 and (idx - base_pc) % 4 == 0:
            starts.add((idx - base_pc) // 4)
    for i, w in enumerate(insns):
        if (w & 0xFC000000) == 0x94000000:
            t = i + _sign_extend(w & 0x03FFFFFF, 26)
            if 0 <= t < n_insn:
                starts.add(t)
    extra_label_indices = {
        (lbl - base_pc) // 4
        for lbl in extra_labels
        if base_pc <= lbl < base_pc + n_insn * 4 and (lbl - base_pc) % 4 == 0
    }
    jt = jump_tables or {}
    fn_ranges: List[Tuple[int, int]] = []
    start_idx = 0
    max_tgt = 0
    for idx, word in enumerate(insns):
        if (word & 0xFFFFFC1F) == 0xD61F0000:
            for ti in extra_label_indices:
                if ti not in starts and ti > idx:
                    max_tgt = max(max_tgt, ti)
            for tgt in jt.get(base_pc + idx * 4, ()):
                ti = (tgt - base_pc) // 4
                if ti not in starts and idx < ti < n_insn:
                    max_tgt = max(max_tgt, ti)
        tgt = _branch_target_if_any(word, base_pc + idx * 4)
        if tgt is not None:
            ti = (tgt - base_pc) // 4
            if ti not in starts and idx < ti < n_insn:
                max_tgt = max(max_tgt, ti)
        is_term = ((word & 0xFFFFFC1F) == 0xD65F0000 or (word & 0xFFFFFC1F) == 0xD61F0000
                   or (word & 0xFC000000) == 0x14000000)
        next_is_start = (idx + 1) in starts
        if idx == n_insn - 1 or next_is_start or (is_term and idx >= max_tgt):
            fn_ranges.append((start_idx, idx + 1))
            start_idx = idx + 1
            max_tgt = 0

    # Merge non-start cold blocks (following a RET/BR/B) that branch strictly into
    # the preceding function's interior, cascading without crossing `starts`.
    merged_ranges: List[Tuple[int, int]] = []
    for cur_s, cur_e in fn_ranges:
        if merged_ranges and cur_s not in starts:
            back_tgts: List[int] = []
            for k in range(cur_s, cur_e):
                w_k = insns[k]
                tgt = _branch_target_if_any(w_k, base_pc + k * 4)
                if tgt is not None:
                    ti = (tgt - base_pc) // 4
                    if 0 <= ti < cur_s:
                        back_tgts.append(ti)
                if (w_k & 0xFFFFFC1F) == 0xD61F0000:
                    for jtgt in jt.get(base_pc + k * 4, ()):
                        ti = (jtgt - base_pc) // 4
                        if 0 <= ti < cur_s:
                            back_tgts.append(ti)
            if back_tgts:
                min_ti = min(back_tgts)
                merge_idx = None
                for j in range(len(merged_ranges) - 1, -1, -1):
                    js, je = merged_ranges[j]
                    if any(js < ti < je for ti in back_tgts):
                        merge_idx = j
                    if js in starts or je <= min_ti:
                        break
                if merge_idx is not None:
                    merged_ranges[merge_idx:] = [(merged_ranges[merge_idx][0], cur_e)]
                    continue
        merged_ranges.append((cur_s, cur_e))
    fn_ranges = merged_ranges

    fn_pcs = [base_pc + (s * 4) for s, _ in fn_ranges]
    if external_fn_pcs is None:
        call_known_pcs = set(fn_pcs)
    elif isinstance(external_fn_pcs, (set, frozenset)) and all(pc in external_fn_pcs for pc in fn_pcs):
        # Fast path: reuse caller's prebuilt set across per-function override lifts (avoids O(N*M) set copies).
        call_known_pcs = external_fn_pcs
    else:
        call_known_pcs = set(fn_pcs) | set(external_fn_pcs)
    decls = "\n".join(
        f"uint64_t recomp_fn_{fpc:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);"
        for fpc in fn_pcs
    )

    c_funcs: List[str] = []
    pc_map: List[Tuple[int, int]] = []

    for fn_idx, (s_idx, e_idx) in enumerate(fn_ranges):
        fn_pc = base_pc + (s_idx * 4)
        fn_end_pc = base_pc + (e_idx * 4)
        pc_map.append((0x1000 + fn_idx * 0x40, fn_pc))

        # Collect intra-function branch targets so we emit only referenced labels
        fn_labels: Set[int] = set()
        for lbl in extra_labels:
            if fn_pc <= lbl < fn_end_pc:
                fn_labels.add(lbl)
        for i in range(s_idx, e_idx):
            for tgt in jt.get(base_pc + i * 4, ()):
                if fn_pc <= tgt < fn_end_pc:
                    fn_labels.add(tgt)
        for i in range(s_idx, e_idx):
            cur_pc = base_pc + (i * 4)
            tgt = _branch_target_if_any(insns[i], cur_pc)
            if tgt is not None and fn_pc <= tgt < fn_end_pc:
                fn_labels.add(tgt)

        reads_flags = _fn_reads_flags(insns[s_idx:e_idx])
        is_leaf = _is_leaf_function(insns[s_idx:e_idx])
        body_lines: List[str] = []
        if progress_cb is not None and fn_idx % 1024 == 0:
            progress_cb(fn_idx, len(fn_ranges))
        for i in range(s_idx, e_idx):
            cur_pc = base_pc + (i * 4)
            if cur_pc in fn_labels:
                body_lines.append(f"L_{cur_pc:010X}: ;")
            stmt = decode_a64_instruction(insns[i], cur_pc, call_known_pcs, valid_labels=fn_labels)
            if not reads_flags and "fl_" in stmt:
                stmt = re.sub(r"fl_[nzcv] = [^;]+;\s*", "", stmt)
            body_lines.append(f"  {stmt}")
        if not body_lines or not body_lines[-1].lstrip().startswith("return "):
            body_lines.append("  return x[0];")

        body_blob = "\n".join(body_lines)
        used_regs: List[int] = []
        if is_leaf and not any(tok in body_blob for tok in ("&x[", "x[31]", "recomp_call_pc", "svc_dispatch", "recomp_fn_")):
            used_regs = sorted({int(m) for m in re.findall(r"\bx\[(\d+)\]", body_blob) if 0 <= int(m) <= 30})
        if used_regs:
            writeback = " ".join(f"caller_x[{k}] = r{k};" for k in used_regs)
            loc_lines: List[str] = []
            for ln in body_lines:
                ln2 = re.sub(
                    r"\bx\[(\d+)\]",
                    lambda m: f"r{m.group(1)}" if int(m.group(1)) <= 30 else m.group(0),
                    ln,
                )
                if "return " in ln2:
                    ln2 = re.sub(
                        r"\breturn ([^;]+);",
                        lambda m: f"{{ uint64_t _ret = {m.group(1)}; {writeback} return _ret; }}",
                        ln2,
                    )
                loc_lines.append(ln2)
            body_lines = loc_lines

        body_text = "\n".join(body_lines)
        uses_vreg = "recomp_v[" in body_text
        if uses_vreg:
            body_lines = [ln.replace("recomp_v[", "_rv[") for ln in body_lines]
            body_text = "\n".join(body_lines)
        has_calls = any(tok in body_text for tok in ("recomp_call_pc", "svc_dispatch", "recomp_fn_"))
        caches_tpidr = (
            "recomp_tpidr_el0" in body_text
            and "recomp_tpidr_el0 =" not in body_text
            and not has_calls
        )
        if caches_tpidr:
            body_lines = [ln.replace("recomp_tpidr_el0", "_tpidr") for ln in body_lines]
            body_text = "\n".join(body_lines)
        needs_crypto_helpers = any(
            tok in body_text
            for tok in ("recomp_aes_", "recomp_pmull", "recomp_sha", "recomp_f16_to_f32")
        )
        lines = [
            decls if fn_idx == 0 else f"uint64_t recomp_fn_{fn_pcs[0]:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);",
            f"uint64_t recomp_fn_{fn_pc:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp) {{",
            "  (void)api; (void)sp;",
            "  uint8_t * const gb = (uint8_t *)api->guest_base; (void)gb;",
            *(
                [f"  uint64_t r{k} = caller_x[{k}]; (void)r{k};" for k in used_regs]
                if used_regs
                else ["  uint64_t *x = caller_x; /* single shared guest register file */"]
            ),
            *(["  recomp_vreg_t * const _rv = recomp_v; (void)_rv;"] if uses_vreg else []),
            *(["  const uint64_t _tpidr = recomp_tpidr_el0; (void)_tpidr;"] if caches_tpidr else []),
            *(["  int fl_n = 0, fl_z = 0, fl_c = 0, fl_v = 0;",
               "  (void)fl_n; (void)fl_z; (void)fl_c; (void)fl_v;"] if reads_flags else []),
        ]
        lines.insert(0, "extern __thread recomp_vreg_t recomp_v[32];")
        lines.insert(0, "extern __thread uint64_t recomp_xaddr, recomp_xval, recomp_tpidr_el0;")
        lines.insert(0, (
            "#ifndef RECOMP_VREG_DEFINED\n"
            "#define RECOMP_VREG_DEFINED\n"
            "#include <math.h>\n"
            "#include <stddef.h>\n"
            "#include <string.h>\n"
            "typedef union __attribute__((aligned(16))) {\n"
            "  uint8_t b[16]; uint16_t h[8]; uint32_t w[4]; uint64_t d[2];\n"
            "  int8_t sb[16]; int16_t sh[8]; int32_t sw[4]; int64_t sd[2];\n"
            "  float f[4]; double df[2];\n"
            "} recomp_vreg_t;\n"
            "#endif"
            + ("\n" + RECOMP_CRYPTO_HELPERS_C if needs_crypto_helpers else "")
        ))
        lines.insert(0, "uint64_t recomp_call_pc(const RecompHostAPI_v1 *api, uint64_t pc, uint64_t *x, uint64_t sp);")
        # NOTE: sibling declarations are NOT emitted per function — that made
        # output O(F^2) (~50k decls x 50k functions at large multi-module scale) and OOMed
        # the Deck. The first function carries the full decl block, and
        # partition_functions_to_chunks prepends it once per chunk file.
        lines.extend(body_lines)
        lines.append("}")
        c_funcs.append("\n".join(lines))

    entry_pc = fn_pcs[0]
    vreg_preamble = (
        "#ifndef RECOMP_VREG_DEFINED\n"
        "#define RECOMP_VREG_DEFINED\n"
        "#include <math.h>\n"
        "#include <stddef.h>\n"
        "#include <string.h>\n"
        "typedef union __attribute__((aligned(16))) {\n"
        "  uint8_t b[16]; uint16_t h[8]; uint32_t w[4]; uint64_t d[2];\n"
        "  int8_t sb[16]; int16_t sh[8]; int32_t sw[4]; int64_t sd[2];\n"
        "  float f[4]; double df[2];\n"
        "} recomp_vreg_t;\n"
        "#endif\n"
    )
    entry_wrapper = (
        vreg_preamble
        + "extern __thread recomp_vreg_t recomp_v[32];\n"
        + "extern __thread uint64_t recomp_tpidr_el0;\n"
        + f"uint64_t recomp_fn_{entry_pc:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);\n"
        "#ifdef _WIN32\n__declspec(dllexport)\n#endif\n"
        "int recomp_module_entry(const RecompHostAPI_v1 *api) {\n"
        "  if (!api || api->abi_version != RECOMP_HOST_ABI_VERSION_1 || !api->guest_base) return -1;\n"
        "  uint64_t init_x[32] = {0};\n"
        "  memset(recomp_v, 0, sizeof(recomp_v));\n"
        f"  recomp_tpidr_el0 = 0x{GUEST_TLS_BASE:X}ULL;\n"
        "  uint64_t sp = 0x70200000ULL - 0x100ULL; /* top of guest stack region */\n"
        f"  return (int)recomp_fn_{entry_pc:010X}(api, init_x, sp);\n"
        "}"
    )
    dispatch = build_recomp_dispatch_c(fn_pcs)
    c_funcs.append(
        "#ifndef RECOMP_VREG_DEFINED\n"
        "#define RECOMP_VREG_DEFINED\n"
        "#include <math.h>\n"
        "#include <stddef.h>\n"
        "#include <string.h>\n"
        "typedef union __attribute__((aligned(16))) {\n"
        "  uint8_t b[16]; uint16_t h[8]; uint32_t w[4]; uint64_t d[2];\n"
        "  int8_t sb[16]; int16_t sh[8]; int32_t sw[4]; int64_t sd[2];\n"
        "  float f[4]; double df[2];\n"
        "} recomp_vreg_t;\n"
        "#endif\n"
        f"__thread uint64_t recomp_xaddr = ~0ULL, recomp_xval, recomp_tpidr_el0 = 0x{GUEST_TLS_BASE:X}ULL;\n"
        "__thread recomp_vreg_t recomp_v[32];"
    )
    c_funcs.append(dispatch)
    c_funcs.append(entry_wrapper)
    return LiftedProgram(c_functions=c_funcs, pc_map_entries=pc_map, entry_arm_pc=entry_pc)


def _read_uleb128(data: bytes, off: int) -> Tuple[int, int]:
    val, shift = 0, 0
    while off < len(data):
        b = data[off]
        off += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    return val, off


def _read_sleb128(data: bytes, off: int) -> Tuple[int, int]:
    val, shift, b = 0, 0, 0
    while off < len(data):
        b = data[off]
        off += 1
        val |= (b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            break
    if b & 0x40:
        val |= -(1 << shift)
    return val, off


def _read_eh_ptr(data: bytes, off: int, enc: int, field_vaddr: int) -> Tuple[Optional[int], int]:
    if enc == 0xFF:  # DW_EH_PE_omit
        return None, off
    fmt = enc & 0x0F
    app = enc & 0x70
    if fmt in (0x03, 0x0B):  # udata4 / sdata4
        raw = struct.unpack_from("<i" if fmt == 0x0B else "<I", data, off)[0]
        off += 4
    elif fmt in (0x04, 0x0C, 0x00):  # udata8 / sdata8 / absptr (64-bit)
        raw = struct.unpack_from("<q" if fmt == 0x0C else "<Q", data, off)[0]
        off += 8
    elif fmt in (0x02, 0x0A):  # udata2 / sdata2
        raw = struct.unpack_from("<h" if fmt == 0x0A else "<H", data, off)[0]
        off += 2
    else:
        return None, off
    if app == 0x10:  # DW_EH_PE_pcrel
        return field_vaddr + raw, off
    return raw, off


def parse_eh_frame_functions(eh_frame_bytes: bytes, eh_frame_vaddr: int) -> List[Tuple[int, int]]:
    """Parse DWARF .eh_frame CIE/FDE records into sorted (start_pc, end_pc) function ranges."""
    ranges: List[Tuple[int, int]] = []
    cie_encs: dict[int, int] = {}
    off = 0
    n = len(eh_frame_bytes)
    while off + 4 <= n:
        rec_start = off
        length = struct.unpack_from("<I", eh_frame_bytes, off)[0]
        off += 4
        if length == 0:
            break
        if length == 0xFFFFFFFF:
            if off + 8 > n:
                break
            length = struct.unpack_from("<Q", eh_frame_bytes, off)[0]
            off += 8
        rec_end = off + length
        if rec_end > n or length < 4:
            break
        cie_id_off = off
        cie_id = struct.unpack_from("<I", eh_frame_bytes, off)[0]
        off += 4
        if cie_id == 0:
            # CIE
            if off >= rec_end:
                off = rec_end
                continue
            ver = eh_frame_bytes[off]
            off += 1
            aug_end = eh_frame_bytes.find(b"\x00", off, rec_end)
            if aug_end < 0:
                off = rec_end
                continue
            aug = eh_frame_bytes[off:aug_end].decode("ascii", "ignore")
            off = aug_end + 1
            _, off = _read_uleb128(eh_frame_bytes, off)  # code_align
            _, off = _read_sleb128(eh_frame_bytes, off)  # data_align
            if ver == 1:
                off += 1
            else:
                _, off = _read_uleb128(eh_frame_bytes, off)
            fde_enc = 0x00
            if "z" in aug and off < rec_end:
                aug_len, off = _read_uleb128(eh_frame_bytes, off)
                aug_data_end = min(off + aug_len, rec_end)
                for ch in aug[1:]:
                    if off >= aug_data_end:
                        break
                    if ch == "R":
                        fde_enc = eh_frame_bytes[off]
                        off += 1
                    elif ch == "L":
                        off += 1
                    elif ch == "P":
                        p_enc = eh_frame_bytes[off]
                        off += 1
                        _, off = _read_eh_ptr(eh_frame_bytes, off, p_enc, eh_frame_vaddr + off)
                    elif ch == "S":
                        continue
            cie_encs[rec_start] = fde_enc
        else:
            # FDE: cie_id is backward offset from cie_id_off
            cie_off = cie_id_off - cie_id
            fde_enc = cie_encs.get(cie_off, 0x1B)
            pc_begin, off2 = _read_eh_ptr(eh_frame_bytes, off, fde_enc, eh_frame_vaddr + off)
            # PC range uses same size format without pcrel
            pc_range, _ = _read_eh_ptr(eh_frame_bytes, off2, fde_enc & 0x0F, 0)
            if pc_begin is not None and pc_range is not None and pc_range > 0:
                ranges.append((pc_begin, pc_begin + pc_range))
        off = rec_end
    ranges.sort()
    return ranges


def find_eh_frame_functions(
    rodata_bytes: bytes,
    rodata_vaddr: int,
    text_base: int = GUEST_TEXT_BASE,
    text_size: int = 0,
) -> List[Tuple[int, int]]:
    """
    Locate .eh_frame inside an NSO .rodata segment (NSO0 has no section table,
    so the segment must be scanned) and return validated FDE function ranges.

    A candidate offset must start with a plausible CIE (sane length, CIE_id=0,
    version 1/3, augmentation string drawn from "zRPLSB") and every parsed FDE
    range must lie inside [.text) with 4-byte alignment and no overlaps. The
    candidate with the most ranges wins; [] means "no eh_frame found" and the
    caller simply falls back to BL-target function discovery.
    """
    if not rodata_bytes or text_size <= 0:
        return []
    text_end = text_base + text_size
    n = len(rodata_bytes)
    best: List[Tuple[int, int]] = []
    for off in range(0, max(0, n - 12), 4):
        length = struct.unpack_from("<I", rodata_bytes, off)[0]
        if length < 8 or length > 0x10000 or off + 4 + length > n:
            continue
        if struct.unpack_from("<I", rodata_bytes, off + 4)[0] != 0:
            continue  # not a CIE
        if rodata_bytes[off + 8] not in (1, 3):
            continue
        aug_end = rodata_bytes.find(b"\x00", off + 9, off + 4 + length)
        if aug_end < 0 or aug_end == off + 9:
            continue
        if any(c not in b"zRPLSB" for c in rodata_bytes[off + 9 : aug_end]):
            continue
        ranges = parse_eh_frame_functions(rodata_bytes[off:], rodata_vaddr + off)
        if not ranges:
            continue
        valid = True
        prev_end = text_base
        for start_pc, end_pc in ranges:
            if start_pc < text_base or end_pc > text_end or start_pc >= end_pc:
                valid = False
                break
            if start_pc % 4 or end_pc % 4 or start_pc < prev_end:
                valid = False
                break
            prev_end = end_pc
        if valid and len(ranges) > len(best):
            best = ranges
            if len(best) >= 64:
                break  # unambiguously the real .eh_frame; stop scanning
    return best
