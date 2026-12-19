"""Behavior tests for tools/symbolize_guest_pc.py."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from py_modules import title_prep as tp  # noqa: E402
from test_title_prep import make_nso, make_title  # noqa: E402

import symbolize_guest_pc as sym  # noqa: E402

FUNC_GLOBAL = 0x12  # STB_GLOBAL << 4 | STT_FUNC


class TestSymbolizeGuestPc(unittest.TestCase):
    def _title(self, root: Path) -> Path:
        make_title(
            root,
            {
                "main": make_nso(init_pc=0x40, exports=[("app_main", 0x60, FUNC_GLOBAL, 1)]),
                "sdk": make_nso(init_pc=0x20, exports=[("sdk_abort", 0x80, FUNC_GLOBAL, 1),
                                                       ("sdk_data", 0x90, 0x11, 1)]),
            },
        )
        tp.prepare_title(root)
        return root

    def _run(self, *argv: str) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(sym.main(list(argv)), 0)
        return buf.getvalue()

    def test_names_addresses_from_a_break_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = self._title(Path(td))
            log = root / "session.log"
            log.write_text(
                "[HLE] svcBreak(reason=0x0, addr=0x0, size=0x0)\n"
                "[HLE] svcBreak frames: lr=0x7200000080 0x7100000064 0x7400000000\n",
                encoding="utf-8",
            )
            out = self._run("--launch", str(root / "recompdeck.launch"), "--code", str(root / "exefs"),
                            "--log", str(log))
            lines = out.splitlines()
            self.assertEqual(lines[0], "# break 1")
            self.assertEqual(lines[1], "0x7200000080  sdk+0x80 sdk_abort+0x0")
            self.assertEqual(lines[2], "0x7100000064  main+0x64 app_main+0x4 (after symbol end)")
            self.assertEqual(lines[3], "0x7400000000  outside all modules")

    def test_object_symbols_are_not_used_as_functions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = self._title(Path(td))
            out = self._run("--launch", str(root / "recompdeck.launch"), "--code", str(root / "exefs"),
                            "0x7200000094")
            self.assertIn("sdk_abort+0x14", out)
            self.assertNotIn("sdk_data", out)


if __name__ == "__main__":
    unittest.main()
