import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = REPO_ROOT / "native_runner"
DECK_HW_DIR = RUNNER_DIR / "deck_hw"


class LraVibration(ctypes.Structure):
    _fields_ = [
        ("amp_low", ctypes.c_float),
        ("freq_low", ctypes.c_float),
        ("amp_high", ctypes.c_float),
        ("freq_high", ctypes.c_float),
    ]


class LraActuatorFrame(ctypes.Structure):
    _fields_ = [
        ("left_gain", ctypes.c_float),
        ("left_freq_hz", ctypes.c_float),
        ("right_gain", ctypes.c_float),
        ("right_freq_hz", ctypes.c_float),
        ("dualsense_passthrough", ctypes.c_bool),
    ]


class TouchPoint16x10(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_uint16),
        ("y", ctypes.c_uint16),
        ("pressed", ctypes.c_bool),
    ]


class TestNativeRunnerBuild(unittest.TestCase):
    def test_build_runner_and_deck_hw_shared_lib(self) -> None:
        subprocess.run(["make", "-C", str(RUNNER_DIR), "clean"], check=True)
        subprocess.run(["make", "-C", str(RUNNER_DIR)], check=True)
        self.assertTrue((RUNNER_DIR / "deck-recomp-runner").is_file())

        with tempfile.TemporaryDirectory() as tmp:
            hw_so = Path(tmp) / "libdeckhw.so"
            subprocess.run(
                [
                    "gcc",
                    "-shared",
                    "-fPIC",
                    "-O2",
                    str(DECK_HW_DIR / "lra_haptics.c"),
                    str(DECK_HW_DIR / "dock_monitor.c"),
                    str(DECK_HW_DIR / "deck_input.c"),
                    "-o",
                    str(hw_so),
                ],
                check=True,
            )
            lib = ctypes.CDLL(str(hw_so))

            # Verify LRA bandpass attenuates high-pitch trackpad buzz (> 320 Hz)
            lib.lra_bandpass_gain.argtypes = [ctypes.c_float, ctypes.c_float]
            lib.lra_bandpass_gain.restype = ctypes.c_float
            mid_gain = lib.lra_bandpass_gain(160.0, 1.0)
            buzz_gain = lib.lra_bandpass_gain(500.0, 1.0)
            self.assertAlmostEqual(mid_gain, 1.0, places=3)
            self.assertLess(buzz_gain, 0.25)

            # Verify 16:10 touch calibration (1280x800 -> 1280x720)
            lib.deck_calibrate_touch_16x10.argtypes = [ctypes.c_uint16, ctypes.c_uint16, ctypes.c_bool]
            lib.deck_calibrate_touch_16x10.restype = TouchPoint16x10
            pt = lib.deck_calibrate_touch_16x10(640, 400, True)
            self.assertEqual(pt.x, 640)
            self.assertEqual(pt.y, 360)
            self.assertTrue(pt.pressed)


if __name__ == "__main__":
    unittest.main()
