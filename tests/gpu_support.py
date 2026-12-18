"""Vulkan/GPU gerektiren testleri, cihaz yoksa atlatmak için yardımcı."""
import glob
import os
import unittest


def has_gpu() -> bool:
    if os.environ.get("RECOMPDECK_FORCE_GPU_TESTS") == "1":
        return True
    return bool(glob.glob("/dev/dri/renderD*"))


requires_gpu = unittest.skipUnless(
    has_gpu(), "Vulkan GPU cihazı (/dev/dri/renderD*) yok"
)
