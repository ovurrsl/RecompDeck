# SPDX-License-Identifier: MIT
"""Regression tests for backward-branch compiler memory barriers and -O2 spin-wait loops."""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from py_modules.a64_lifter import (  # noqa: E402
    GUEST_TEXT_BASE,
    decode_a64_instruction,
    lift_arm64_text_to_c,
)
from py_modules.compiler_pipeline import partition_functions_to_chunks  # noqa: E402

INCLUDE_DIR = REPO_ROOT / "native_runner" / "include"
_BARRIER = '__asm__ __volatile__("" ::: "memory");'
_RET = 0xD65F03C0
_NOP = 0xD503201F


def _enc_b(pc: int, target: int) -> int:
    imm26 = ((target - pc) >> 2) & 0x03FFFFFF
    return 0x14000000 | imm26


def _enc_bcond(pc: int, target: int, cond: int) -> int:
    imm19 = ((target - pc) >> 2) & 0x7FFFF
    return 0x54000000 | (imm19 << 5) | (cond & 0xF)


def _enc_cbz(pc: int, target: int, rt: int, is64: bool = False, is_nz: bool = False) -> int:
    imm19 = ((target - pc) >> 2) & 0x7FFFF
    return (
        ((1 if is64 else 0) << 31)
        | 0x34000000
        | ((1 if is_nz else 0) << 24)
        | (imm19 << 5)
        | (rt & 0x1F)
    )


def _enc_tbz(pc: int, target: int, rt: int, bit: int, is_nz: bool = False) -> int:
    imm14 = ((target - pc) >> 2) & 0x3FFF
    return (
        (((bit >> 5) & 1) << 31)
        | 0x36000000
        | ((1 if is_nz else 0) << 24)
        | ((bit & 0x1F) << 19)
        | (imm14 << 5)
        | (rt & 0x1F)
    )


def _enc_br(rn: int) -> int:
    return 0xD61F0000 | ((rn & 0x1F) << 5)


def _enc_ldr_w(rt: int, rn: int) -> int:
    return 0xB9400000 | ((rn & 0x1F) << 5) | (rt & 0x1F)


def _enc_cmp_w_imm(rn: int, imm12: int) -> int:
    return 0x7100001F | ((imm12 & 0xFFF) << 10) | ((rn & 0x1F) << 5)


def _enc_movz64(rd: int, imm16: int) -> int:
    return 0xD2800000 | ((imm16 & 0xFFFF) << 5) | (rd & 0x1F)


def _find_o2_cc() -> tuple[list[str], bool] | None:
    """Return (compiler_cmd_prefix, is_windows_target) or None if no compiler is installed."""
    env_zig = os.environ.get("RECOMPDECK_ZIG_BIN", "").strip()
    zig: Path | None = Path(env_zig) if env_zig and Path(env_zig).is_file() else None
    if zig is None and os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            cand = Path(local_app) / "RecompDeck-tools" / "zig" / "zig.exe"
            if cand.is_file():
                zig = cand
    if zig is None:
        which_zig = shutil.which("zig")
        if which_zig:
            zig = Path(which_zig)
    if zig is not None:
        if os.name == "nt":
            return ([str(zig), "cc", "-target", "x86_64-windows-gnu", "-mcpu=x86_64_v3"], True)
        return ([str(zig), "cc", "-target", "x86_64-linux-gnu.2.35", "-mcpu=znver2"], False)
    if os.name != "nt":
        cc = shutil.which("gcc") or shutil.which("cc")
        if cc:
            return ([cc], False)
    return None


def _extract_object_text_section(obj_bytes: bytes) -> bytes:
    """Extract raw .text bytes from a COFF or ELF64 relocatable object."""
    if obj_bytes[:4] == b"\x7fELF":
        e_shoff = struct.unpack_from("<Q", obj_bytes, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", obj_bytes, 58)
        str_hdr_off = e_shoff + e_shstrndx * e_shentsize
        str_off, str_sz = struct.unpack_from("<QQ", obj_bytes, str_hdr_off + 24)
        shstr = obj_bytes[str_off : str_off + str_sz]
        parts: list[bytes] = []
        for idx in range(e_shnum):
            sh_off = e_shoff + idx * e_shentsize
            sh_name, sh_type = struct.unpack_from("<II", obj_bytes, sh_off)
            sec_off, sec_sz = struct.unpack_from("<QQ", obj_bytes, sh_off + 24)
            end = shstr.find(b"\x00", sh_name)
            name = shstr[sh_name:end] if end != -1 else shstr[sh_name:]
            if name == b".text" and sh_type != 8 and sec_sz > 0:
                parts.append(obj_bytes[sec_off : sec_off + sec_sz])
        return b"".join(parts)

    machine, num_sections = struct.unpack_from("<HH", obj_bytes, 0)
    if machine != 0x8664:
        raise AssertionError(f"Unexpected object format/machine: {obj_bytes[:4]!r}")
    opt_size = struct.unpack_from("<H", obj_bytes, 16)[0]
    sec_base = 20 + opt_size
    parts = []
    for idx in range(num_sections):
        off = sec_base + idx * 40
        raw_name = obj_bytes[off : off + 8].split(b"\x00", 1)[0]
        size_raw, ptr_raw = struct.unpack_from("<II", obj_bytes, off + 16)
        if raw_name == b".text" and ptr_raw > 0 and size_raw > 0:
            parts.append(obj_bytes[ptr_raw : ptr_raw + size_raw])
    return b"".join(parts)


class SpinloopBarrierTests(unittest.TestCase):
    def test_backward_branches_emit_memory_barrier(self):
        pc = GUEST_TEXT_BASE + 0x40
        back = pc - 0x10
        self_pc = pc

        for target in (back, self_pc):
            lbls = [target]
            b_stmt = decode_a64_instruction(_enc_b(pc, target), pc, (), valid_labels=lbls)
            self.assertIn(_BARRIER, b_stmt)
            self.assertTrue(b_stmt.startswith("{") and b_stmt.endswith(f"goto L_{target:010X}; }}"))

            beq_stmt = decode_a64_instruction(_enc_bcond(pc, target, 0x0), pc, (), valid_labels=lbls)
            self.assertIn(_BARRIER, beq_stmt)
            self.assertTrue(beq_stmt.startswith("if (fl_z != 0) {") and beq_stmt.endswith(f"goto L_{target:010X}; }}"))

            cbz_stmt = decode_a64_instruction(_enc_cbz(pc, target, 5, is64=False, is_nz=False), pc, (), valid_labels=lbls)
            self.assertIn(_BARRIER, cbz_stmt)
            self.assertTrue(cbz_stmt.startswith("if ((uint32_t)x[5] == 0) {") and cbz_stmt.endswith(f"goto L_{target:010X}; }}"))

            cbnz_stmt = decode_a64_instruction(_enc_cbz(pc, target, 5, is64=True, is_nz=True), pc, (), valid_labels=lbls)
            self.assertIn(_BARRIER, cbnz_stmt)
            self.assertTrue(cbnz_stmt.startswith("if (x[5] != 0) {") and cbnz_stmt.endswith(f"goto L_{target:010X}; }}"))

            tbz_stmt = decode_a64_instruction(_enc_tbz(pc, target, 3, bit=7, is_nz=False), pc, (), valid_labels=lbls)
            self.assertIn(_BARRIER, tbz_stmt)
            self.assertTrue(
                tbz_stmt.startswith("if ((((x[3]) >> 7) & 1ULL) == 0ULL) {")
                and tbz_stmt.endswith(f"goto L_{target:010X}; }}")
            )

            tbnz_stmt = decode_a64_instruction(_enc_tbz(pc, target, 3, bit=35, is_nz=True), pc, (), valid_labels=lbls)
            self.assertIn(_BARRIER, tbnz_stmt)
            self.assertTrue(
                tbnz_stmt.startswith("if ((((x[3]) >> 35) & 1ULL) != 0ULL) {")
                and tbnz_stmt.endswith(f"goto L_{target:010X}; }}")
            )

    def test_forward_branches_omit_memory_barrier(self):
        pc = GUEST_TEXT_BASE + 0x40
        fwd = pc + 0x10
        lbls = [fwd]

        b_stmt = decode_a64_instruction(_enc_b(pc, fwd), pc, (), valid_labels=lbls)
        self.assertEqual(b_stmt, f"goto L_{fwd:010X};")
        self.assertNotIn(_BARRIER, b_stmt)

        bne_stmt = decode_a64_instruction(_enc_bcond(pc, fwd, 0x1), pc, (), valid_labels=lbls)
        self.assertEqual(bne_stmt, f"if (fl_z == 0) goto L_{fwd:010X};")
        self.assertNotIn(_BARRIER, bne_stmt)

        cbz_stmt = decode_a64_instruction(_enc_cbz(pc, fwd, 5, is64=True, is_nz=False), pc, (), valid_labels=lbls)
        self.assertEqual(cbz_stmt, f"if (x[5] == 0) goto L_{fwd:010X};")
        self.assertNotIn(_BARRIER, cbz_stmt)

        cbnz_stmt = decode_a64_instruction(_enc_cbz(pc, fwd, 5, is64=False, is_nz=True), pc, (), valid_labels=lbls)
        self.assertEqual(cbnz_stmt, f"if ((uint32_t)x[5] != 0) goto L_{fwd:010X};")
        self.assertNotIn(_BARRIER, cbnz_stmt)

        tbz_stmt = decode_a64_instruction(_enc_tbz(pc, fwd, 3, bit=7, is_nz=False), pc, (), valid_labels=lbls)
        self.assertEqual(tbz_stmt, f"if ((((x[3]) >> 7) & 1ULL) == 0ULL) goto L_{fwd:010X};")
        self.assertNotIn(_BARRIER, tbz_stmt)

        tbnz_stmt = decode_a64_instruction(_enc_tbz(pc, fwd, 3, bit=35, is_nz=True), pc, (), valid_labels=lbls)
        self.assertEqual(tbnz_stmt, f"if ((((x[3]) >> 35) & 1ULL) != 0ULL) goto L_{fwd:010X};")
        self.assertNotIn(_BARRIER, tbnz_stmt)

    def test_br_jumptable_barrier_only_when_backward_arm_present(self):
        pc = GUEST_TEXT_BASE + 0x40
        fwd1, fwd2 = pc + 0x10, pc + 0x20
        fwd_stmt = decode_a64_instruction(_enc_br(16), pc, (), valid_labels=[fwd1, fwd2])
        self.assertTrue(fwd_stmt.startswith("sw" + "itch (x[16])"))
        self.assertNotIn(_BARRIER, fwd_stmt)
        self.assertIn(f"case 0x{fwd1:X}ULL: goto L_{fwd1:010X};", fwd_stmt)

        back = pc - 0x08
        sw_kw = "sw" + "itch (x[16])"
        for labels in ([back, fwd1], [pc, fwd1]):
            back_stmt = decode_a64_instruction(_enc_br(16), pc, (), valid_labels=labels)
            self.assertIn(_BARRIER, back_stmt)
            self.assertIn(sw_kw, back_stmt)
            self.assertLess(back_stmt.index(_BARRIER), back_stmt.index(sw_kw))
            for lbl in labels:
                self.assertIn(f"case 0x{lbl:X}ULL: goto L_{lbl:010X};", back_stmt)
            self.assertIn("default: return recomp_call_pc(api, x[16], x, sp);", back_stmt)

        # Full lift_arm64_text_to_c roundtrip with a backward jump-table arm.
        base = GUEST_TEXT_BASE
        words = [
            _enc_movz64(0, 1),  # 0x00: backward target arm
            _NOP,               # 0x04
            _enc_br(16),        # 0x08
            _enc_movz64(0, 2),  # 0x0C: forward target arm
            _RET,               # 0x10
        ]
        text = struct.pack(f"<{len(words)}I", *words)
        prog = lift_arm64_text_to_c(
            text,
            base_pc=base,
            jump_tables={base + 0x08: [base, base + 0x0C]},
        )
        fn_src = prog.c_functions[0]
        self.assertIn(f"L_{base:010X}: ;", fn_src)
        self.assertIn(_BARRIER, fn_src)
        self.assertIn(sw_kw, fn_src)
        self.assertIn(f"case 0x{base:X}ULL: goto L_{base:010X};", fn_src)

    def test_o2_ttas_spinloop_no_eb_fe_and_exits_on_concurrent_clear(self):
        cc_info = _find_o2_cc()
        if cc_info is None:
            self.skipTest("No Zig/GCC C compiler available for -O2 spinloop compilation")
        cc_cmd, is_win = cc_info

        base = GUEST_TEXT_BASE
        insns = [
            _enc_ldr_w(14, 9),      # ldr w14, [x9]
            _enc_cmp_w_imm(14, 1),  # cmp w14, #1
            _enc_bcond(base + 8, base, 0x0),  # b.eq -8
            _RET,                   # ret
        ]
        text = struct.pack(f"<{len(insns)}I", *insns)
        lifted = lift_arm64_text_to_c(text, base_pc=base)
        fn_src = lifted.c_functions[0]
        self.assertIn(_BARRIER, fn_src)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            chunks = partition_functions_to_chunks(lifted.c_functions, root / "chunks")
            spin_obj = root / "spin_fn.o"
            spin_only_c = root / "spin_fn.c"
            spin_only_c.write_text('#include "recomp_host_api.h"\n' + fn_src + "\n", encoding="utf-8")

            comp = subprocess.run(
                [*cc_cmd, "-O2", "-std=c99", f"-I{INCLUDE_DIR}", "-c", str(spin_only_c), "-o", str(spin_obj)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)

            text_bytes = _extract_object_text_section(spin_obj.read_bytes())
            self.assertGreater(len(text_bytes), 0)
            self.assertNotIn(b"\xeb\xfe", text_bytes, "Clang -O2 lowered spin-wait loop to EB FE (jmp .)")

            try:
                from capstone import CS_ARCH_X86, CS_MODE_64, Cs
            except ImportError:
                Cs = None
            if Cs is not None:
                md = Cs(CS_ARCH_X86, CS_MODE_64)
                disasm = list(md.disasm(text_bytes, 0x1000))
                self.assertGreater(len(disasm), 0)
                for ins in disasm:
                    if ins.mnemonic == "jmp" and ins.op_str.strip().lower() in (hex(ins.address), f"0x{ins.address:x}"):
                        self.fail(f"Found self-jump infinite loop at 0x{ins.address:x}: {ins.mnemonic} {ins.op_str}")

            harness_c = root / "harness.c"
            harness_c.write_text(
                """
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include "recomp_host_api.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
static void test_sleep_ms(long ms) {
    struct timespec ts = { ms / 1000L, (ms % 1000L) * 1000000L };
    nanosleep(&ts, NULL);
}
#endif

uint64_t recomp_fn_7100000000(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);

static uint8_t g_arena[4096];
static RecompHostAPI_v1 g_api;
static uint64_t g_regs[32];
static volatile int g_spin_done = 0;

static void spin_worker(void) {
    recomp_fn_7100000000(&g_api, g_regs, 0x800ULL);
    __atomic_store_n(&g_spin_done, 1, __ATOMIC_RELEASE);
}

static void sleeper_worker(void) {
#ifdef _WIN32
    Sleep(15);
#else
    test_sleep_ms(15);
#endif
    __atomic_store_n((uint32_t *)(g_arena + 0x100ULL), 0u, __ATOMIC_RELEASE);
}

#ifdef _WIN32
static DWORD WINAPI win_spin(LPVOID p) { (void)p; spin_worker(); return 0; }
static DWORD WINAPI win_clear(LPVOID p) { (void)p; sleeper_worker(); return 0; }
#else
static void *posix_spin(void *p) { (void)p; spin_worker(); return NULL; }
static void *posix_clear(void *p) { (void)p; sleeper_worker(); return NULL; }
#endif

int main(void) {
    g_api.abi_version = RECOMP_HOST_ABI_VERSION_1;
    g_api.struct_size = (uint32_t)sizeof(g_api);
    g_api.guest_base = g_arena;
    g_api.guest_arena_size = sizeof(g_arena);
    g_regs[0] = 77ULL;
    g_regs[9] = 0x100ULL;
    __atomic_store_n((uint32_t *)(g_arena + 0x100ULL), 1u, __ATOMIC_SEQ_CST);

#ifdef _WIN32
    HANDLE t1 = CreateThread(NULL, 0, win_spin, NULL, 0, NULL);
    HANDLE t2 = CreateThread(NULL, 0, win_clear, NULL, 0, NULL);
    if (!t1 || !t2) return 10;
    DWORD w1 = WaitForSingleObject(t1, 1000);
    DWORD w2 = WaitForSingleObject(t2, 1000);
    if (w1 != WAIT_OBJECT_0 || w2 != WAIT_OBJECT_0) return 11;
    CloseHandle(t1);
    CloseHandle(t2);
#else
    pthread_t t1, t2;
    if (pthread_create(&t1, NULL, posix_spin, NULL) != 0) return 10;
    if (pthread_create(&t2, NULL, posix_clear, NULL) != 0) return 10;
    for (int i = 0; i < 1000; i++) {
        if (__atomic_load_n(&g_spin_done, __ATOMIC_ACQUIRE)) break;
        test_sleep_ms(1);
    }
    if (!__atomic_load_n(&g_spin_done, __ATOMIC_ACQUIRE)) _exit(11);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
#endif
    if (g_regs[0] != 77ULL) return 12;
    if (g_regs[14] != 0ULL) return 13;
    return 0;
}
""".lstrip(),
                encoding="utf-8",
            )
            exe_path = root / ("spin_test.exe" if is_win else "spin_test")
            link_flags = ["-O2", "-std=c99", f"-I{INCLUDE_DIR}", str(harness_c), *(str(c) for c in chunks), "-o", str(exe_path)]
            if not is_win:
                link_flags.append("-pthread")
            link = subprocess.run([*cc_cmd, *link_flags], capture_output=True, text=True, check=False)
            self.assertEqual(link.returncode, 0, link.stderr)

            run = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=5.0, check=False)
            self.assertEqual(run.returncode, 0, f"spin_test failed rc={run.returncode} stderr={run.stderr}")


if __name__ == "__main__":
    unittest.main()
