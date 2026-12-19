# SPDX-License-Identifier: MIT
"""Behaviour of the keyboard and mouse to guest-pad mapping (native_runner/deck_hw/deck_kbm_map.h)."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DECK_HW_DIR = REPO_ROOT / "native_runner" / "deck_hw"

HARNESS = r"""
#include <stdio.h>
#include "deck_kbm_map.h"

#define CHECK(cond) do { if (!(cond)) { printf("FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main(void) {
    bool keys[512] = {false};
    DeckKbmPad pad = {0, 0, 0, 0, 0};

    /* No keys and NULL input change nothing. */
    deck_kbm_apply_keyboard(keys, 512, &pad);
    deck_kbm_apply_keyboard(NULL, 512, &pad);
    CHECK(pad.buttons == 0 && pad.lx == 0 && pad.ly == 0);

    /* Enter -> A (bit 0), Escape -> B (bit 1), arrows -> DPad, Tab -> Plus. */
    keys[40] = true; keys[41] = true; keys[82] = true; keys[80] = true; keys[43] = true;
    deck_kbm_apply_keyboard(keys, 512, &pad);
    CHECK(pad.buttons == ((1ULL << 0) | (1ULL << 1) | (1ULL << 13) | (1ULL << 12) | (1ULL << 10)));

    /* W + D push the left stick up and right; opposite keys cancel. */
    DeckKbmPad move = {0, 0, 0, 0, 0};
    bool wasd[512] = {false};
    wasd[26] = true; wasd[7] = true;
    deck_kbm_apply_keyboard(wasd, 512, &move);
    CHECK(move.lx == 32767 && move.ly == 32767);
    DeckKbmPad cancel = {0, 0, 0, 0, 0};
    wasd[4] = true; wasd[22] = true;
    deck_kbm_apply_keyboard(wasd, 512, &cancel);
    CHECK(cancel.lx == 0 && cancel.ly == 0);

    /* Keyboard adds to the gamepad stick and is clamped. */
    DeckKbmPad mixed = {0, 30000, 0, 0, 0};
    bool right_only[512] = {false};
    right_only[7] = true;
    deck_kbm_apply_keyboard(right_only, 512, &mixed);
    CHECK(mixed.lx == 32767);

    /* Scancodes beyond numkeys are ignored. */
    DeckKbmPad short_state = {0, 0, 0, 0, 0};
    deck_kbm_apply_keyboard(keys, 41, &short_state);
    CHECK(short_state.buttons == (1ULL << 0));

    /* Mouse: right movement and upward movement deflect the right stick. */
    DeckKbmPad mouse = {0, 0, 0, 0, 0};
    deck_kbm_apply_mouse(2.0f, -3.0f, 0u, 1000.0f, &mouse);
    CHECK(mouse.rx == 2000 && mouse.ry == 3000);

    /* Large motion is clamped; NaN is ignored; default scale when scale <= 0. */
    DeckKbmPad big = {0, 0, 0, 0, 0};
    deck_kbm_apply_mouse(1.0e9f, 1.0e9f, 0u, 1000.0f, &big);
    CHECK(big.rx == 32767 && big.ry == -32767);
    DeckKbmPad nan_pad = {0, 0, 0, 0, 0};
    float nan_v = 0.0f / 0.0f;
    deck_kbm_apply_mouse(nan_v, nan_v, 0u, 1000.0f, &nan_pad);
    CHECK(nan_pad.rx == 0 && nan_pad.ry == 0);
    DeckKbmPad def = {0, 0, 0, 0, 0};
    deck_kbm_apply_mouse(1.0f, 0.0f, 0u, 0.0f, &def);
    CHECK(def.rx == (int32_t)DECK_KBM_DEFAULT_MOUSE_SCALE);

    /* Buttons: left -> ZR (bit 9), right -> ZL (bit 8), middle -> right stick click (bit 5). */
    DeckKbmPad clicks = {0, 0, 0, 0, 0};
    deck_kbm_apply_mouse(0.0f, 0.0f, DECK_KBM_MOUSE_LEFT | DECK_KBM_MOUSE_RIGHT | DECK_KBM_MOUSE_MIDDLE, 1000.0f, &clicks);
    CHECK(clicks.buttons == ((1ULL << 9) | (1ULL << 8) | (1ULL << 5)));

    printf("KBM_MAP_OK\n");
    return 0;
}
"""


class KeyboardMouseMappingTests(unittest.TestCase):
    def test_keyboard_and_mouse_map_to_guest_pad(self) -> None:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            self.skipTest("no C compiler available")
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "kbm_test.c"
            exe = Path(td) / "kbm_test"
            src.write_text(HARNESS, encoding="utf-8")
            subprocess.run(
                [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-div-by-zero",
                 f"-I{DECK_HW_DIR}", str(src), "-o", str(exe)],
                check=True, timeout=120,
            )
            out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            self.assertIn("KBM_MAP_OK", out.stdout)


if __name__ == "__main__":
    unittest.main()
