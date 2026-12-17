"""MRS/MSR system-register lifting (TPIDR/CNTVCT/NZCV) regression tests.

Live-boot evidence: sdk nn::os code reads TPIDRRO_EL0 to reach its TLS
struct; with MRS unhandled the register read as stale 0 and the runner
segfaulted dereferencing [0 + 0x1F8].  Words verified against sdk text.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py_modules"))

from a64_lifter import decode_a64_instruction  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
