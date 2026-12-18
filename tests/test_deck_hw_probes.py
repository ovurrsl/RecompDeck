# SPDX-License-Identifier: MIT
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from gpu_support import requires_gpu
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_DIR = REPO_ROOT / "native_runner"


class TestDeckHwAndVkProbes(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "Linux/SteamOS runtime probe only")
    @requires_gpu
    def test_vulkan_pipewire_and_hid_shmem_probes(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")
        harness = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "gpu_edenvk.h"
#include "deck_input.h"
#include "hle_kernel.h"

int main(void) {
    int vk = edenvk_probe_vulkan_loader();
    int pw = deck_audio_out_probe();
    int16_t pcm[4] = {100, -100, 200, -200};
    if (deck_audio_out_submit(pcm, 2) != 2) return 2;

    hle_kernel_init(NULL, 0);
    hle_hid_write_buttons(0x1ULL, 1000, -1000, 500, -500);
    uint8_t *shm = hle_get_hid_shared_mem();
    if (!shm) return 3;

    char gpu_name[256] = {0};
    int gpu_cnt = edenvk_enumerate_vulkan_devices(gpu_name, sizeof(gpu_name));
    if (gpu_cnt < 1 || gpu_name[0] == '\0') return 4;

    /* Test CMIF SFCI -> SFCO: sm:GetService("hid") */
    uint8_t tls[64];
    memset(tls, 0, sizeof(tls));
    uint32_t h0 = 4u, h1 = 8u;
    uint32_t sfci = 0x49434653u, cmd_id = 1u;
    memcpy(tls + 0, &h0, 4);
    memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4);
    memcpy(tls + 24, &cmd_id, 4);
    memcpy(tls + 32, "hid\0\0\0\0\0", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 5;
    uint32_t sfco = 0, out_h = 0;
    uint64_t res = 1;
    memcpy(&out_h, tls + 12, 4);
    memcpy(&sfco, tls + 16, 4);
    memcpy(&res, tls + 24, 8);
    if (sfco != 0x4F434653u || res != 0 || out_h != HLE_HANDLE_HID) return 6;

    /* Test sm:GetService("audout:u") -> OpenAudioOut (48kHz, 2ch, PCM16) */
    memset(tls, 0, sizeof(tls));
    memcpy(tls + 0, &h0, 4);
    memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4);
    memcpy(tls + 24, &cmd_id, 4);
    memcpy(tls + 32, "audout:u", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 7;
    memcpy(&out_h, tls + 12, 4);
    if (out_h != HLE_HANDLE_AUDOUT) return 8;

    memset(tls, 0, sizeof(tls));
    memcpy(tls + 0, &h0, 4);
    memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4);
    cmd_id = 1u;
    memcpy(tls + 24, &cmd_id, 4);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT, tls, sizeof(tls)) != 0) return 9;
    uint32_t sr = 0, ch = 0, fmt = 0;
    memcpy(&out_h, tls + 12, 4);
    memcpy(&sr, tls + 32, 4);
    memcpy(&ch, tls + 36, 4);
    memcpy(&fmt, tls + 40, 4);
    if (out_h != HLE_HANDLE_AUDOUT_DEV || sr != 48000u || ch != 2u || fmt != 2u) return 10;

    /* Test vi:u GetDisplayService -> OpenDisplay (display_id=1) */
    memset(tls, 0, sizeof(tls));
    memcpy(tls + 0, &h0, 4);
    memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4);
    cmd_id = 0u;
    memcpy(tls + 24, &cmd_id, 4);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 11;
    memcpy(&out_h, tls + 12, 4);
    if (out_h != HLE_HANDLE_VI_DISPLAY) return 12;

    memset(tls, 0, sizeof(tls));
    memcpy(tls + 0, &h0, 4);
    memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4);
    cmd_id = 1010u;
    memcpy(tls + 24, &cmd_id, 4);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_DISPLAY, tls, sizeof(tls)) != 0) return 13;
    uint64_t disp_id = 0;
    memcpy(&disp_id, tls + 32, 8);
    if (disp_id != 1ULL) return 14;

    /* Test safe fallback when guest_base is non-NULL but GUEST_WINDOWS is unlinked */
    uint8_t dummy_arena[64] = {0};
    hle_kernel_init(dummy_arena, 0x100000000ULL);
    hle_hid_write_buttons(0x2ULL, 0, 0, 0, 0);

    /* Test SDL3 probe + Vulkan logical device + graphics queue */
    char sdl_ver[32] = {0};
    if (!edenvk_probe_sdl3(sdl_ver, sizeof(sdl_ver)) || sdl_ver[0] == '\0') return 15;
    EdenVkContext vctx;
    if (edenvk_init_device(&vctx) != 0 || !vctx.device || !vctx.graphics_queue) return 16;
    edenvk_destroy_device(&vctx);

    /* Test thread/sync SVCs + RomFS host bridge (with traversal guard) */
    uint64_t regs[8] = {0};
    if (hle_svc_dispatch(HLE_SVC_CREATE_THREAD, regs) != 0 || regs[1] < 0x2001u) return 17;
    if (hle_svc_dispatch(HLE_SVC_ARBITRATE_LOCK, regs) != 0 || regs[0] != 0) return 18;
    if (hle_svc_dispatch(HLE_SVC_ARBITRATE_UNLOCK, regs) != 0 || regs[0] != 0) return 19;

    const char *rom_root = getenv("RECOMP_TEST_ROMFS");
    if (rom_root) {
        hle_fs_set_romfs_root(rom_root);
        char rbuf[16] = {0};
        if (hle_fs_read_file("../escape.txt", rbuf, 0, 4) != -1) return 20;
        if (hle_fs_read_file("hello.txt", rbuf, 2, 5) != 5) return 21;
        if (memcmp(rbuf, "llo_r", 5) != 0) return 22;
    }

    printf("vk=%d pw=%d sdl=%s gpu_cnt=%d gpu=%s cmif_hid=0x%x sr=%u disp=%llu\n",
           vk, pw, sdl_ver, gpu_cnt, gpu_name, (unsigned)HLE_HANDLE_HID, sr, (unsigned long long)disp_id);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rom_dir = tdp / "romfs"
            rom_dir.mkdir()
            (rom_dir / "hello.txt").write_bytes(b"hello_recompdeck")
            c_file = tdp / "probe.c"
            bin_file = tdp / "probe"
            c_file.write_text("#include <stdlib.h>\n" + harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                "-DVK_NO_PROTOTYPES",
                f"-isystem{RUNNER_DIR / 'third_party'}",
                f"-I{RUNNER_DIR / 'gpu_edenvk'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "gpu_edenvk" / "gpu_edenvk.c"),
                str(RUNNER_DIR / "third_party" / "volk" / "volk.c"),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                str(RUNNER_DIR / "src" / "hle_kernel.c"),
                str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
                str(RUNNER_DIR / "src" / "hle" / "hle_svc_am.c"),
                str(RUNNER_DIR / "src" / "hle" / "hle_svc_fs.c"),
                str(RUNNER_DIR / "src" / "hle" / "hle_svc_sys.c"),
                str(RUNNER_DIR / "src" / "hle" / "hle_svc_vi.c"),
                str(RUNNER_DIR / "src" / "hle" / "hle_svc_nvdrv.c"),
                str(RUNNER_DIR / "src" / "hle" / "hle_svc_media.c"),
                "-ldl", "-lm", "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            env = dict(os.environ, RECOMP_TEST_ROMFS=str(rom_dir))
            out = subprocess.check_output([str(bin_file)], env=env, text=True).strip()
            self.assertIn("vk=", out)
            self.assertIn("pw=", out)
            self.assertIn("sdl=", out)
            self.assertIn("gpu_cnt=", out)
            self.assertIn("gpu=", out)
            self.assertIn("cmif_hid=0x1002", out)
            self.assertIn("sr=48000", out)
            self.assertIn("disp=1", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/SteamOS runtime probe only")
    @requires_gpu
    def test_vma_sirit_radv_compute_selftest(self):
        runner = RUNNER_DIR / "deck-recomp-runner"
        if not runner.is_file():
            self.skipTest("deck-recomp-runner not built yet")
        res = subprocess.run(
            [str(runner), "--gpu-compute-test"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        combined = (res.stdout or "") + (res.stderr or "")
        self.assertEqual(res.returncode, 0, f"--gpu-compute-test failed: {combined}")
        self.assertIn("VMA_SIRIT_COMPUTE_OK", combined)

    @unittest.skipIf(sys.platform == "win32", "Linux/SteamOS runtime probe only")
    @requires_gpu
    def test_maxwell_shader_recompiler_radv_selftest(self):
        runner = RUNNER_DIR / "deck-recomp-runner"
        if not runner.is_file():
            self.skipTest("deck-recomp-runner not built yet")
        res = subprocess.run(
            [str(runner), "--gpu-maxwell-test"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        combined = (res.stdout or "") + (res.stderr or "")
        self.assertEqual(res.returncode, 0, f"--gpu-maxwell-test failed: {combined}")
        self.assertIn("MAXWELL_SPIRV_RADV_OK", combined)

    @unittest.skipIf(sys.platform == "win32", "Linux/SteamOS runtime probe only")
    @requires_gpu
    def test_maxwell_graphics_draw_radv_selftest(self):
        runner = RUNNER_DIR / "deck-recomp-runner"
        if not runner.is_file():
            self.skipTest("deck-recomp-runner not built yet")
        res = subprocess.run(
            [str(runner), "--gpu-draw-test"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        combined = (res.stdout or "") + (res.stderr or "")
        self.assertEqual(res.returncode, 0, f"--gpu-draw-test failed: {combined}")
        self.assertIn("MAXWELL_DRAW_RADV_OK", combined)

    @unittest.skipIf(sys.platform == "win32", "Linux/SteamOS runtime probe only")
    def test_miniaudio_deck_playback_selftest(self):
        runner = RUNNER_DIR / "deck-recomp-runner"
        if not runner.is_file():
            self.skipTest("deck-recomp-runner not built yet")
        res = subprocess.run(
            [str(runner), "--audio-test"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        combined = (res.stdout or "") + (res.stderr or "")
        self.assertEqual(res.returncode, 0, f"--audio-test failed: {combined}")
        self.assertIn("MINIAUDIO_DECK_OK", combined)

    @unittest.skipIf(sys.platform == "win32", "Linux/SteamOS runtime probe only")
    @requires_gpu
    def test_maxwell_3d_depth_ubo_indexed_selftest(self):
        runner = RUNNER_DIR / "deck-recomp-runner"
        if not runner.is_file():
            self.skipTest("deck-recomp-runner not built yet")
        res = subprocess.run(
            [str(runner), "--gpu-3d-test"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        combined = (res.stdout or "") + (res.stderr or "")
        self.assertEqual(res.returncode, 0, f"--gpu-3d-test failed: {combined}")
        self.assertIn("MAXWELL_3D_DEPTH_UBO_OK", combined)

    @unittest.skipIf(sys.platform == "win32", "Linux/SteamOS runtime probe only")
    @requires_gpu
    def test_maxwell_texture_blend_cull_selftest(self):
        runner = RUNNER_DIR / "deck-recomp-runner"
        if not runner.is_file():
            self.skipTest("deck-recomp-runner not built yet")
        res = subprocess.run(
            [str(runner), "--gpu-tex-test"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        combined = (res.stdout or "") + (res.stderr or "")
        self.assertEqual(res.returncode, 0, f"--gpu-tex-test failed: {combined}")
        self.assertIn("MAXWELL_TEX_BLEND_CULL_OK", combined)


if __name__ == "__main__":
    unittest.main()
