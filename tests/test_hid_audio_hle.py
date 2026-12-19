# SPDX-License-Identifier: MIT
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER_DIR = ROOT / "native_runner"
HLE_SRCS = [
    str(RUNNER_DIR / "src" / "hle_kernel.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_am.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_fs.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_sys.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_vi.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_nvdrv.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_media.c"),
]


def _find_windows_zig() -> Path | None:
    env_zig = os.environ.get("RECOMPDECK_ZIG_BIN", "").strip()
    if env_zig and Path(env_zig).is_file():
        return Path(env_zig)
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        cand = Path(local_app) / "RecompDeck-tools" / "zig" / "zig.exe"
        if cand.is_file():
            return cand
    which = shutil.which("zig")
    return Path(which) if which else None


HID_VIB_CHECK_C = r"""
static int check_hid_vibration_cmif(uint8_t *arena, uint64_t in_va) {
    uint8_t *in_p = arena + in_va;
    uint8_t tls[256];
    uint32_t vh0 = 0x00020001u; /* Left */
    uint32_t vh1 = 0x01020001u; /* Right */

    /* 203: CreateActiveVibrationDeviceList -> MoveHandle HLE_HANDLE_HID_VIB_LIST (0x104F) */
    prep_cmif(tls, sizeof(tls), 203u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 200;
    if ((get_u32(tls + 4) & 0x3FFu) != 8u || (get_u32(tls + 4) >> 31) != 1u) return 201;
    if (get_u32(tls + 8) != (1u << 5)) return 202; /* MoveHandle descriptor (move_cnt=1) */
    uint32_t vib_list_h = get_u32(tls + 12);
    if (vib_list_h != HLE_HANDLE_HID_VIB_LIST) return 203;

    /* IActiveVibrationDeviceList cmd=0 (Activate) & cmd=1 */
    prep_cmif(tls, sizeof(tls), 0u, 10u);
    put_u32(tls + 32, vh0);
    if (hle_ipc_handle_cmif(vib_list_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 204;
    if (get_u32(tls + 4) != 8u) return 205;

    prep_cmif(tls, sizeof(tls), 0u, 10u);
    put_u32(tls + 32, vh1);
    if (hle_ipc_handle_cmif(vib_list_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 206;

    prep_cmif(tls, sizeof(tls), 1u, 8u);
    if (hle_ipc_handle_cmif(vib_list_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 207;

    /* 200: GetVibrationDeviceInfo -> 8B raw SFCO payload { type=1 (LRA), pos=0/1 } */
    prep_cmif(tls, sizeof(tls), 200u, 10u);
    put_u32(tls + 32, vh0);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 208;
    if (get_u32(tls + 4) != 10u || get_u32(tls + 32) != 1u || get_u32(tls + 36) != 0u) return 209;

    prep_cmif(tls, sizeof(tls), 200u, 10u);
    put_u32(tls + 32, vh1);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 210;
    if (get_u32(tls + 4) != 10u || get_u32(tls + 32) != 1u || get_u32(tls + 36) != 1u) return 211;

    /* 201: SendVibrationValue + 202: GetActualVibrationValue */
    prep_cmif(tls, sizeof(tls), 201u, 16u);
    put_u32(tls + 32, vh0);
    put_f32(tls + 36, 0.5f); put_f32(tls + 40, 160.0f);
    put_f32(tls + 44, 0.3f); put_f32(tls + 48, 240.0f);
    put_u64(tls + 56, 0x11223344ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 212;
    if (get_u32(tls + 4) != 8u) return 213;

    prep_cmif(tls, sizeof(tls), 201u, 16u);
    put_u32(tls + 32, vh1);
    put_f32(tls + 36, 0.75f); put_f32(tls + 40, 180.0f);
    put_f32(tls + 44, 0.25f); put_f32(tls + 48, 280.0f);
    put_u64(tls + 56, 0x11223344ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 214;

    prep_cmif(tls, sizeof(tls), 202u, 10u);
    put_u32(tls + 32, vh0);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 215;
    if (get_u32(tls + 4) != 12u) return 216;
    if (get_f32(tls + 32) < 0.49f || get_f32(tls + 32) > 0.51f ||
        get_f32(tls + 36) < 159.9f || get_f32(tls + 36) > 160.1f ||
        get_f32(tls + 40) < 0.29f || get_f32(tls + 40) > 0.31f ||
        get_f32(tls + 44) < 239.9f || get_f32(tls + 44) > 240.1f) return 217;

    prep_cmif(tls, sizeof(tls), 202u, 10u);
    put_u32(tls + 32, vh1);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 218;
    if (get_u32(tls + 4) != 12u ||
        get_f32(tls + 32) < 0.74f || get_f32(tls + 32) > 0.76f ||
        get_f32(tls + 44) < 279.9f || get_f32(tls + 44) > 280.1f) return 219;

    /* 204: PermitVibration & 205: IsVibrationPermitted */
    prep_cmif(tls, sizeof(tls), 205u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 220;
    if (get_u32(tls + 4) != 9u || get_u32(tls + 32) != 1u) return 221;

    prep_cmif(tls, sizeof(tls), 204u, 9u);
    tls[32] = 0u;
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 222;
    if (get_u32(tls + 4) != 8u) return 223;

    prep_cmif(tls, sizeof(tls), 205u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 224;

    prep_cmif(tls, sizeof(tls), 204u, 9u);
    tls[32] = 1u;
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 225;

    prep_cmif(tls, sizeof(tls), 205u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 1u) return 226;

    /* 206: SendVibrationValues (A-buf 0 = handles[], A-buf 1 = values[]) */
    put_u32(in_p + 0, vh1);
    put_u32(in_p + 4, vh0);
    put_f32(in_p + 64 + 0, 0.9f); put_f32(in_p + 64 + 4, 150.0f);
    put_f32(in_p + 64 + 8, 0.4f); put_f32(in_p + 64 + 12, 300.0f);
    put_f32(in_p + 64 + 16, 0.2f); put_f32(in_p + 64 + 20, 120.0f);
    put_f32(in_p + 64 + 24, 0.1f); put_f32(in_p + 64 + 28, 200.0f);

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (2u << 20)); /* na = 2 */
    put_u32(tls + 4, 10u);
    encode_ab(tls + 8, in_va, 8ULL);
    encode_ab(tls + 20, in_va + 64ULL, 32ULL);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 206u);
    put_u64(tls + 48, 0x11223344ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 227;
    if (get_u32(tls + 4) != 8u) return 228;

    prep_cmif(tls, sizeof(tls), 202u, 10u);
    put_u32(tls + 32, vh1);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 ||
        get_f32(tls + 32) < 0.89f || get_f32(tls + 32) > 0.91f ||
        get_f32(tls + 44) < 299.9f || get_f32(tls + 44) > 300.1f) return 229;

    prep_cmif(tls, sizeof(tls), 202u, 10u);
    put_u32(tls + 32, vh0);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 ||
        get_f32(tls + 32) < 0.19f || get_f32(tls + 32) > 0.21f ||
        get_f32(tls + 44) < 199.9f || get_f32(tls + 44) > 200.1f) return 230;

    /* 207..214 */
    prep_cmif(tls, sizeof(tls), 207u, 12u);
    put_u32(tls + 32, vh0);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL || get_u32(tls + 4) != 8u) return 231;

    prep_cmif(tls, sizeof(tls), 208u, 10u);
    put_u32(tls + 32, vh0);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 232;
    if (get_u32(tls + 4) != 10u || get_u64(tls + 32) != 0ULL) return 233;

    prep_cmif(tls, sizeof(tls), 209u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL || get_u32(tls + 4) != 8u) return 234;

    prep_cmif(tls, sizeof(tls), 210u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL || get_u32(tls + 4) != 8u) return 235;

    prep_cmif(tls, sizeof(tls), 211u, 10u);
    put_u32(tls + 32, vh0);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 236;
    if (get_u32(tls + 4) != 9u || get_u32(tls + 32) != 1u) return 237;

    uint32_t extra_cmds[3] = { 212u, 213u, 214u };
    for (size_t i = 0u; i < 3u; i++) {
        prep_cmif(tls, sizeof(tls), extra_cmds[i], 8u);
        if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL || get_u32(tls + 4) != 8u) return 238;
    }

    /* svcCloseHandle on HLE_HANDLE_HID_VIB_LIST succeeds cleanly */
    uint64_t cr[8] = { vib_list_h };
    if (hle_svc_dispatch(HLE_SVC_CLOSE_HANDLE, cr) != 0ULL) return 239;

    return 0;
}
"""


class TestHidAudioHle(unittest.TestCase):
    def test_media_files_exist_and_clean_of_forbidden_names(self):
        targets = [
            RUNNER_DIR / "src" / "hle_kernel.h",
            RUNNER_DIR / "src" / "hle" / "hle_svc_media.c",
            RUNNER_DIR / "deck_hw" / "deck_audio_out.c",
            RUNNER_DIR / "deck_hw" / "deck_audio_out.h",
        ]
        # SHA-256 digests of lowercase denylisted words, so the names themselves never appear in the repository.
        forbidden_digests = {
            "c0a4942143e872cd1ae29fc759e04526de2e909ac1732734d38550a29c2e2516",
            "8d01416611a03b7c979d6fdee3b16006da68e29b5bd5cbc8785bc0e10205b7e8",
            "0ca8fe8a0e6104cffadf89ae1e3b95a394938b6655c4b90b90fa302b89318349",
            "59195c6c541c8307f1da2d1e768d6f2280c984df217ad5f4c64c3542b04111a4",
            "cfe1ad9ec0024032ab6debc6a6e5d20b65893273e9731dc00033fdd02bca93b1",
            "1844f87865a1346f2e6f5c747ba65522e391aaf7289be8c928614de41e7cb3fc",
        }
        for path in targets:
            lines = path.read_text(encoding="utf-8").splitlines()
            for idx, line in enumerate(lines, 1):
                low = line.lower()
                for word in re.findall(r"[a-z0-9]+", low):
                    digest = hashlib.sha256(word.encode("ascii")).hexdigest()
                    self.assertNotIn(digest, forbidden_digests, f"Denylisted word in {path}:{idx}")
                if "switch" in low and not low.lstrip().startswith("switch"):
                    self.assertNotIn("switch", low, f"Unexpected token 'switch' in {path}:{idx}")

    def test_hid_vibration_cmif_and_vib_list_unit(self):
        if sys.platform == "win32":
            zig = _find_windows_zig()
            if not zig:
                self.skipTest("zig.exe not available on Windows")
        else:
            cc = shutil.which("gcc") or shutil.which("cc")
            if not cc:
                self.skipTest("No C compiler available")

        harness = (
            r"""
#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"
#include "hle/hle_services.h"

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
};
const size_t GUEST_WINDOWS_COUNT = 1;

int hle_svc_am_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_sys_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_svc_am_reset(void) {}
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}
void hle_nvdrv_reset(void) {}

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void put_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static void put_f32(uint8_t *p, float v) { memcpy(p, &v, 4); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }
static float get_f32(const uint8_t *p) { float v = 0.0f; memcpy(&v, p, 4); return v; }

static void encode_ab(uint8_t *d, uint64_t addr, uint64_t size) {
    uint32_t d0 = (uint32_t)(size & 0xFFFFFFFFu);
    uint32_t d1 = (uint32_t)(addr & 0xFFFFFFFFu);
    uint32_t d2 = (uint32_t)((((addr >> 32) & 0xFu) << 28) |
                             (((size >> 32) & 0xFu) << 24) |
                             (((addr >> 36) & 0x3FFFFFu) << 2));
    put_u32(d + 0, d0);
    put_u32(d + 4, d1);
    put_u32(d + 8, d2);
}

static void prep_cmif(uint8_t *tls, size_t sz, uint32_t cmd_id, uint32_t raw_words) {
    memset(tls, 0, sz);
    put_u32(tls + 0, 4u);
    put_u32(tls + 4, raw_words);
    put_u32(tls + 16, 0x49434653u);
    put_u32(tls + 24, cmd_id);
}
"""
            + HID_VIB_CHECK_C
            + r"""
int main(void) {
    const uint64_t arena_sz = HLE_GUEST_STACK_BASE + 0x200000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 1;
    if (mprotect(arena + HLE_GUEST_STACK_BASE, 0x100000ULL, PROT_READ | PROT_WRITE) != 0) return 2;

    hle_kernel_init(arena, arena_sz);

    uint64_t r[8] = {0};
    r[0] = HLE_GUEST_STACK_BASE;
    r[1] = 0x100000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_PHYSICAL_MEMORY, r) != 0ULL) return 3;

    uint64_t in_va = HLE_GUEST_STACK_BASE + 0x10000ULL;
    int vib_rc = check_hid_vibration_cmif(arena, in_va);
    if (vib_rc != 0) return vib_rc;

    /* Domain session path: CreateActiveVibrationDeviceList -> domain obj -> Activate -> CloseVirtualHandle */
    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 5u); /* Control: ConvertCurrentObjectToDomain */
    put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u);
    put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 250;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u);
    put_u32(tls + 4, 12u);
    tls[16] = 1u; /* dom_cmd = SendMessage */
    put_u32(tls + 20, 1u); /* root IHidServer object id */
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 203u); /* CreateActiveVibrationDeviceList */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 251;
    if (get_u32(tls + 16) != 1u || get_u64(tls + 40) != 0ULL) return 252;
    uint32_t vib_obj_id = get_u32(tls + 48);
    if (vib_obj_id == 0u) return 253;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u);
    put_u32(tls + 4, 14u);
    tls[16] = 1u;
    put_u32(tls + 20, vib_obj_id);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 0u); /* Activate */
    put_u32(tls + 48, 0x00020001u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 40) != 0ULL) return 254;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u);
    put_u32(tls + 4, 8u);
    tls[16] = 2u; /* CloseVirtualHandle */
    put_u32(tls + 20, vib_obj_id);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 255;

    munmap(arena, (size_t)arena_sz);
    printf("HID_VIB_CMIF_OK\n");
    return 0;
}
"""
        )

        vib_srcs = [
            str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
            str(RUNNER_DIR / "deck_hw" / "lra_haptics.c"),
            str(RUNNER_DIR / "src" / "hle_kernel.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_media.c"),
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_hid_vib.c"
            c_file.write_text(harness, encoding="utf-8")
            if sys.platform == "win32":
                exe_file = tdp / "test_hid_vib.exe"
                cmd = [
                    str(zig), "cc", "-target", "x86_64-windows-gnu",
                    "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    f"-I{RUNNER_DIR / 'src'}",
                    str(c_file),
                    *vib_srcs,
                    "-lws2_32", "-o", str(exe_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(exe_file)], text=True).strip()
            else:
                bin_file = tdp / "test_hid_vib"
                cmd = [
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    f"-I{RUNNER_DIR / 'src'}",
                    str(c_file),
                    *vib_srcs,
                    "-ldl", "-lm", "-o", str(bin_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("HID_VIB_CMIF_OK", out)

    def test_live_lra_hidraw_and_sdl_fallback(self):
        zig = _find_windows_zig()
        cc = shutil.which("gcc") or shutil.which("cc")
        if sys.platform == "win32" and not zig:
            self.skipTest("zig.exe not available")
        if sys.platform != "win32" and not cc:
            self.skipTest("No C compiler available")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            sysfs_sd = tdp / "sysfs_sd"
            dev_sd = tdp / "dev_sd"
            (sysfs_sd / "hidraw0" / "device").mkdir(parents=True)
            (sysfs_sd / "hidraw2" / "device").mkdir(parents=True)
            dev_sd.mkdir()
            (sysfs_sd / "hidraw0" / "device" / "uevent").write_text(
                "HID_ID=0003:000028DE:00001205\nHID_PHYS=usb-0000:04:00.4-3/input0\n",
                encoding="utf-8",
            )
            (sysfs_sd / "hidraw2" / "device" / "uevent").write_text(
                "HID_ID=0003:000028DE:00001205\nHID_PHYS=usb-0000:04:00.4-3/input2\n",
                encoding="utf-8",
            )
            (dev_sd / "hidraw0").write_bytes(b"")
            (dev_sd / "hidraw2").write_bytes(b"")

            sysfs_ds = tdp / "sysfs_ds"
            dev_ds = tdp / "dev_ds"
            (sysfs_ds / "hidraw1" / "device").mkdir(parents=True)
            dev_ds.mkdir()
            (sysfs_ds / "hidraw1" / "device" / "uevent").write_text(
                "HID_ID=0003:0000054C:00000CE6\n",
                encoding="utf-8",
            )
            (dev_ds / "hidraw1").write_bytes(b"")

            empty_dir = tdp / "empty_sysfs"
            empty_dir.mkdir()

            c_src = f"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "lra_haptics.h"

static int g_rumble_calls = 0;
static uint16_t g_last_low = 0, g_last_high = 0;
static uint32_t g_last_dur = 0;

bool edenvk_rumble_active_gamepad(uint16_t low_freq, uint16_t high_freq, uint32_t duration_ms) {{
    g_rumble_calls++;
    g_last_low = low_freq;
    g_last_high = high_freq;
    g_last_dur = duration_ms;
    return true;
}}

int main(void) {{
    NnHidVibrationValue left = {{ 0.8f, 160.0f, 0.2f, 240.0f }};
    NnHidVibrationValue right = {{ 0.4f, 140.0f, 0.1f, 200.0f }};
    NnHidVibrationValue zero = {{ 0.0f, 0.0f, 0.0f, 0.0f }};
    uint8_t report[64];

    /* 1. No-hardware / empty sysfs fallback -> SDL rumble hook */
    lra_set_test_roots("{empty_dir.as_posix()}", "{dev_sd.as_posix()}");
    (void)lra_submit_live_vibration(&left, &right, report);
    if (report[0] != 0x8Fu || report[1] != 0x07u) return 10;

#ifdef __linux__
    /* 2. Steam Deck 28DE:1205 prefers input2 (hidraw2) over input0 (hidraw0) and sends 0x8F */
    lra_set_test_roots("{sysfs_sd.as_posix()}", "{dev_sd.as_posix()}");
    if (!lra_submit_live_vibration(&left, &right, report)) return 20;
    if (report[0] != 0x8Fu || report[1] != 0x07u || report[2] != 0x00u) return 21;
    /* Stop transition always dispatches immediately */
    if (!lra_submit_live_vibration(&zero, &zero, report)) return 22;
    lra_hidraw_close();

    /* 3. DualSense 054C:0CE6 sends 48B 0x02 USB report */
    lra_set_test_roots("{sysfs_ds.as_posix()}", "{dev_ds.as_posix()}");
    if (!lra_submit_live_vibration(&left, &right, report)) return 30;
    if (report[0] != 0x02u || report[1] != 0x03u || report[3] == 0u || report[4] == 0u) return 31;
    lra_hidraw_close();
#else
    /* Windows path uses SDL rumble fallback cleanly */
    if (g_rumble_calls < 1 || g_last_low == 0 || g_last_dur == 0) return 40;
    if (!lra_submit_live_vibration(&zero, &zero, report)) return 41;
    if (g_last_low != 0 || g_last_dur != 0) return 42;
#endif

    lra_set_test_roots(NULL, NULL);
    printf("LIVE_LRA_HAPTICS_OK\\n");
    return 0;
}}
"""
            c_file = tdp / "test_live_lra.c"
            c_file.write_text(c_src, encoding="utf-8")
            if sys.platform == "win32":
                exe_file = tdp / "test_live_lra.exe"
                subprocess.check_call([
                    str(zig), "cc", "-target", "x86_64-windows-gnu",
                    "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    str(c_file),
                    str(RUNNER_DIR / "deck_hw" / "lra_haptics.c"),
                    "-o", str(exe_file),
                ])
                out = subprocess.check_output([str(exe_file)], text=True).strip()
                self.assertIn("LIVE_LRA_HAPTICS_OK", out)
            else:
                bin_file = tdp / "test_live_lra"
                subprocess.check_call([
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    str(c_file),
                    str(RUNNER_DIR / "deck_hw" / "lra_haptics.c"),
                    "-o", str(bin_file),
                ])
                out = subprocess.check_output([str(bin_file)], text=True).strip()
                self.assertIn("LIVE_LRA_HAPTICS_OK", out)
                # Verify hidraw2 (input2) received 0x8F + zero stop (128 bytes), hidraw0 stayed empty
                self.assertEqual((dev_sd / "hidraw0").read_bytes(), b"")
                sd_bytes = (dev_sd / "hidraw2").read_bytes()
                self.assertEqual(len(sd_bytes), 128)
                self.assertEqual(sd_bytes[0], 0x8F)
                self.assertEqual(sd_bytes[64], 0x8F)
                self.assertEqual(sd_bytes[64 + 3], 0)
                ds_bytes = (dev_ds / "hidraw1").read_bytes()
                self.assertEqual(len(ds_bytes), 48)
                self.assertEqual(ds_bytes[0], 0x02)
                self.assertEqual(ds_bytes[1], 0x03)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck C compile test only")
    def test_hid_audout_audren_hwopus_standalone_and_full_audio_unit(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness_standalone = (
            r"""
#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"

static void put_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void put_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static void put_f32(uint8_t *p, float v) { memcpy(p, &v, 4); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }
static int64_t get_i64(const uint8_t *p) { int64_t v = 0; memcpy(&v, p, 8); return v; }
static float get_f32(const uint8_t *p) { float v = 0.0f; memcpy(&v, p, 4); return v; }

static void encode_ab(uint8_t *d, uint64_t addr, uint64_t size) {
    uint32_t d0 = (uint32_t)(size & 0xFFFFFFFFu);
    uint32_t d1 = (uint32_t)(addr & 0xFFFFFFFFu);
    uint32_t d2 = (uint32_t)((((addr >> 32) & 0xFu) << 28) |
                             (((size >> 32) & 0xFu) << 24) |
                             (((addr >> 36) & 0x3FFFFFu) << 2));
    put_u32(d + 0, d0);
    put_u32(d + 4, d1);
    put_u32(d + 8, d2);
}

static void prep_cmif(uint8_t *tls, size_t sz, uint32_t cmd_id, uint32_t raw_words) {
    memset(tls, 0, sz);
    put_u32(tls + 0, 4u);
    put_u32(tls + 4, raw_words);
    put_u32(tls + 16, 0x49434653u);
    put_u32(tls + 24, cmd_id);
}
"""
            + HID_VIB_CHECK_C
            + r"""
int main(void) {
    const uint64_t arena_sz = HLE_GUEST_STACK_BASE + 0x200000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 1;
    if (mprotect(arena + HLE_GUEST_STACK_BASE, 0x100000ULL, PROT_READ | PROT_WRITE) != 0) return 2;

    hle_kernel_init(arena, arena_sz);

    uint64_t r[8] = {0};
    r[0] = HLE_GUEST_STACK_BASE;
    r[1] = 0x100000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_PHYSICAL_MEMORY, r) != 0ULL) return 3;

    uint64_t in_va  = HLE_GUEST_STACK_BASE + 0x10000ULL;
    uint64_t out_va = HLE_GUEST_STACK_BASE + 0x20000ULL;
    uint64_t pcm_va = HLE_GUEST_STACK_BASE + 0x30000ULL;
    uint8_t *in_p  = arena + in_va;
    uint8_t *out_p = arena + out_va;
    uint8_t *pcm_p = arena + pcm_va;
    uint8_t tls[256];

    /* 1. HID CMIF commands */
    prep_cmif(tls, sizeof(tls), 11u, 8u); /* ActivateTouchScreen */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 10;

    prep_cmif(tls, sizeof(tls), 66u, 8u); /* StartSixAxisSensor */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 11;

    prep_cmif(tls, sizeof(tls), 67u, 8u); /* StopSixAxisSensor */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 12;

    prep_cmif(tls, sizeof(tls), 100u, 12u); /* SetSupportedNpadStyleSet(0x1F) */
    put_u32(tls + 32, 0x1Fu);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 13;

    prep_cmif(tls, sizeof(tls), 101u, 8u); /* GetSupportedNpadStyleSet -> 0x1F */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0x1Fu) return 14;

    put_u32(in_p + 0, 0x20u); put_u32(in_p + 4, 0u);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20)); /* na = 1 */
    put_u32(tls + 4, 10u);
    encode_ab(tls + 8, in_va, 8ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 102u); /* SetSupportedNpadIdType */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 15;

    prep_cmif(tls, sizeof(tls), 103u, 8u); /* ActivateNpad */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 16;

    prep_cmif(tls, sizeof(tls), 106u, 10u); /* AcquireNpadStyleSetUpdateEventHandle */
    put_u32(tls + 32, 0x20u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 17;
    uint32_t npad_ev = get_u32(tls + 12);
    if (npad_ev == 0u) return 18;

    prep_cmif(tls, sizeof(tls), 109u, 10u); /* ActivateNpadWithRevision */
    put_u32(tls + 32, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 19;

    prep_cmif(tls, sizeof(tls), 120u, 12u); /* SetNpadJoyHoldType(1) */
    put_u64(tls + 40, 1ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 20;

    prep_cmif(tls, sizeof(tls), 121u, 8u); /* GetNpadJoyHoldType -> 1 */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_i64(tls + 32) != 1LL) return 21;

    prep_cmif(tls, sizeof(tls), 122u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 22;
    prep_cmif(tls, sizeof(tls), 124u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 23;

    int vib_rc = check_hid_vibration_cmif(arena, in_va);
    if (vib_rc != 0) return vib_rc;

    /* SevenSixAxisSensor cmds 304..310 */
    prep_cmif(tls, sizeof(tls), 309u, 10u); /* GetSevenSixAxisSensorFusionStrength -> 0.04f */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 27;
    float fstr0 = get_f32(tls + 32);
    if (fstr0 < 0.039f || fstr0 > 0.041f) return 28;

    uint32_t ssa_cmds[5] = { 304u, 305u, 306u, 307u, 310u };
    for (size_t i = 0; i < 5u; i++) {
        prep_cmif(tls, sizeof(tls), ssa_cmds[i], 10u);
        if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 29;
    }

    prep_cmif(tls, sizeof(tls), 308u, 12u); /* SetSevenSixAxisSensorFusionStrength(0.125f) */
    put_f32(tls + 32, 0.125f);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 120;

    prep_cmif(tls, sizeof(tls), 309u, 10u); /* GetSevenSixAxisSensorFusionStrength -> 0.125f */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 121;
    float fstr1 = get_f32(tls + 32);
    if (fstr1 < 0.124f || fstr1 > 0.126f) return 122;

    prep_cmif(tls, sizeof(tls), 308u, 12u);
    put_f32(tls + 32, 0.04f);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 123;

    /* 2. audout:u ListAudioOuts, Open, Start, Append (real AudioOutBuffer), Contains, Flush, GetReleased, Vol */
    memset(out_p, 0, 512);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 24)); /* nb = 1 */
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, out_va, 256ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u); /* ListAudioOuts */
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT, tls, sizeof(tls)) != 0) return 30;
    if (get_u32(tls + 32) != 1u || strcmp((const char *)out_p, "DeviceOut") != 0) return 31;

    prep_cmif(tls, sizeof(tls), 1u, 10u); /* OpenAudioOut */
    put_u32(tls + 32, 48000u); put_u16(tls + 36, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT, tls, sizeof(tls)) != 0) return 32;
    if (get_u32(tls + 12) != HLE_HANDLE_AUDOUT_DEV || get_u32(tls + 32) != 48000u) return 33;

    prep_cmif(tls, sizeof(tls), 0u, 8u); /* GetAudioOutState -> 1 (Stopped) */
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 1u) return 34;

    prep_cmif(tls, sizeof(tls), 1u, 8u); /* StartAudioOut -> state 0 */
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0) return 35;
    prep_cmif(tls, sizeof(tls), 0u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 36;

    for (size_t i = 0; i < 480u; i++) {
        int16_t s = (int16_t)(i & 0x7FFu);
        memcpy(pcm_p + i * 4u + 0u, &s, 2);
        memcpy(pcm_p + i * 4u + 2u, &s, 2);
    }
    memset(in_p, 0, 64);
    put_u64(in_p + 8, pcm_va);
    put_u64(in_p + 16, 480ULL * 4ULL);
    put_u64(in_p + 24, 480ULL * 4ULL);

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20)); /* na = 1 */
    put_u32(tls + 4, 10u);
    encode_ab(tls + 8, in_va, 40ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 3u); /* AppendAudioOutBuffer */
    put_u64(tls + 48, 0xCAFE12345678ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0) return 37;

    prep_cmif(tls, sizeof(tls), 6u, 10u); /* ContainsAudioOutBuffer */
    put_u64(tls + 32, 0xCAFE12345678ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 1u) return 38;

    prep_cmif(tls, sizeof(tls), 9u, 8u); /* GetAudioOutBufferCount -> 1 */
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 1u) return 39;

    prep_cmif(tls, sizeof(tls), 10u, 8u); /* GetAudioOutPlayedSampleCount -> 480 */
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0 || get_u64(tls + 32) != 480ULL) return 40;

    prep_cmif(tls, sizeof(tls), 11u, 8u); /* FlushAudioOutBuffers -> 1 */
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 1u) return 41;

    memset(out_p, 0, 64);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 24)); /* nb = 1 */
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, out_va, 64ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 5u); /* GetReleasedAudioOutBuffers */
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0) return 42;
    if (get_u32(tls + 32) != 1u || get_u64(out_p + 0) != 0xCAFE12345678ULL) return 43;

    prep_cmif(tls, sizeof(tls), 12u, 9u); /* SetAudioOutVolume(0.5) */
    put_f32(tls + 32, 0.5f);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0) return 44;
    prep_cmif(tls, sizeof(tls), 13u, 8u); /* GetAudioOutVolume -> 0.5 */
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0 || get_f32(tls + 32) != 0.5f) return 45;

    /* 3. audren:u IAudioDevice & IAudioRenderer */
    prep_cmif(tls, sizeof(tls), 2u, 8u); /* GetAudioDeviceService */
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDREN, tls, sizeof(tls)) != 0) return 50;
    uint32_t auddev_h = get_u32(tls + 12);
    if (auddev_h == 0u) return 51;

    memset(out_p, 0, 512);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 24));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, out_va, 256ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u); /* ListAudioDeviceName */
    if (hle_ipc_handle_cmif(auddev_h, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 1u) return 52;

    prep_cmif(tls, sizeof(tls), 1u, 9u); /* SetAudioDeviceOutputVolume(0.75) */
    put_f32(tls + 32, 0.75f);
    if (hle_ipc_handle_cmif(auddev_h, tls, sizeof(tls)) != 0) return 53;
    prep_cmif(tls, sizeof(tls), 2u, 8u);
    if (hle_ipc_handle_cmif(auddev_h, tls, sizeof(tls)) != 0 || get_f32(tls + 32) != 0.75f) return 54;

    prep_cmif(tls, sizeof(tls), 4u, 8u); /* QueryAudioDeviceSystemEvent */
    if (hle_ipc_handle_cmif(auddev_h, tls, sizeof(tls)) != 0 || get_u32(tls + 12) == 0u) return 55;

    prep_cmif(tls, sizeof(tls), 0u, 15u); /* OpenAudioRenderer */
    put_u32(tls + 32, 48000u);
    put_u32(tls + 36, 240u);
    put_u32(tls + 40, 24u);
    put_u32(tls + 48, 1u); /* voice_count = 1 */
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDREN, tls, sizeof(tls)) != 0) return 56;
    uint32_t audren_h = get_u32(tls + 12);
    if (audren_h != HLE_HANDLE_AUDREN_INST) return 57;

    prep_cmif(tls, sizeof(tls), 0u, 8u); /* GetSampleRate */
    if (hle_ipc_handle_cmif(audren_h, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 48000u) return 58;
    prep_cmif(tls, sizeof(tls), 1u, 8u); /* GetSampleCount */
    if (hle_ipc_handle_cmif(audren_h, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 240u) return 59;
    prep_cmif(tls, sizeof(tls), 5u, 8u); /* Start */
    if (hle_ipc_handle_cmif(audren_h, tls, sizeof(tls)) != 0) return 60;
    prep_cmif(tls, sizeof(tls), 7u, 8u); /* QuerySystemEvent */
    if (hle_ipc_handle_cmif(audren_h, tls, sizeof(tls)) != 0 || get_u32(tls + 12) == 0u) return 61;

    /* RequestUpdate with 1 MemoryPool (RequestAttach=4 -> Attached=5) and 1 Voice (PCM16 240 samples) */
    memset(in_p, 0, 0x2000u);
    memset(out_p, 0, 0x2000u);
    put_u32(in_p + 0x00u, 0x34564552u); /* 'REV4' */
    put_u32(in_p + 0x04u, 0xB0u);
    put_u32(in_p + 0x08u, 0x20u);  /* 1 mempool */
    put_u32(in_p + 0x0Cu, 0x170u); /* 1 voice */
    put_u32(in_p + 0x40u + 0xB0u + 0x10u, 4u); /* MemoryPool RequestAttach = 4 */

    uint8_t *v0 = in_p + 0x40u + 0xB0u + 0x20u;
    v0[0x09] = 1u; /* in_use */
    v0[0x0A] = 0u; /* Started */
    v0[0x0B] = 2u; /* PcmInt16 */
    put_u32(v0 + 0x0Cu, 48000u);
    put_u32(v0 + 0x18u, 2u);
    put_f32(v0 + 0x1Cu, 1.0f);
    put_f32(v0 + 0x20u, 1.0f);
    put_u64(v0 + 0x50u + 0x00u, pcm_va);
    put_u64(v0 + 0x50u + 0x08u, 480ULL * 4ULL);
    put_u32(v0 + 0x50u + 0x10u, 0u);
    put_u32(v0 + 0x50u + 0x14u, 240u);

    /* Exact output size = 0x40 + 0x10(Pool) + 0x10(Voice) + 0(Eff) + 0(Sink) + 0x10(Perf) + 0xB0(Behav) + 0x10(RenderInfo) = 0x130 */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, 0x40ULL + 0xB0ULL + 0x20ULL + 0x170ULL);
    encode_ab(tls + 20, out_va, 0x130ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 4u); /* RequestUpdate */
    if (hle_ipc_handle_cmif(audren_h, tls, sizeof(tls)) != 0) return 62;
    if (get_u32(out_p + 0x04u) != 0xB0u || get_u32(out_p + 0x08u) != 0x10u ||
        get_u32(out_p + 0x0Cu) != 0x10u || get_u32(out_p + 0x20u) != 0x10u ||
        get_u32(out_p + 0x28u) != 0x10u || get_u32(out_p + 0x3Cu) != 0x130u) return 63;
    if (get_u32(out_p + 0x40u) != 5u) return 64; /* MemoryPool FIRST -> Attached (5) */
    if (get_u64(out_p + 0x50u) != 240ULL || get_u32(out_p + 0x58u) != 0u) return 65; /* Voice second */
    if (get_u32(out_p + 0x70u + 0xA0u) != 0u) return 68; /* Behavior error_count == 0 */
    if (get_u64(out_p + 0x120u) != 1ULL) return 69; /* RenderInfo.elapsed_frame_count == 1 */

    /* Second RequestUpdate: MemoryPool RequestDetach=2 -> Detached=3, played_wave_buffers=1, elapsed=2 */
    put_u32(in_p + 0x40u + 0xB0u + 0x10u, 2u); /* RequestDetach */
    memset(out_p, 0, 0x130u);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, 0x40ULL + 0xB0ULL + 0x20ULL + 0x170ULL);
    encode_ab(tls + 20, out_va, 0x130ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 4u); /* RequestUpdate */
    if (hle_ipc_handle_cmif(audren_h, tls, sizeof(tls)) != 0) return 66;
    if (get_u32(out_p + 0x40u) != 3u) return 124; /* Detached (3) */
    if (get_u32(out_p + 0x50u + 0x08u) != 1u) return 67;
    if (get_u64(out_p + 0x120u) != 2ULL) return 125;

    /* Third RequestUpdate: REV4 Effect (2 * 0x90) + Sink (1 * 0x20) -> exact 0x270 */
    put_u32(in_p + 0x00u, 0x34564552u); /* 'REV4' */
    put_u32(in_p + 0x14u, 2u * 0xC0u);  /* 2 effects */
    put_u32(in_p + 0x1Cu, 1u * 0x140u); /* 1 sink */
    memset(out_p, 0, 0x400u);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, 0x40ULL + 0xB0ULL + 0x20ULL + 0x170ULL + 2ULL * 0xC0ULL + 0x140ULL);
    encode_ab(tls + 20, out_va, 0x270ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 4u);
    if (hle_ipc_handle_cmif(audren_h, tls, sizeof(tls)) != 0) return 126;
    if (get_u32(out_p + 0x14u) != 2u * 0x90u || get_u32(out_p + 0x1Cu) != 0x20u ||
        get_u32(out_p + 0x28u) != 0x10u || get_u32(out_p + 0x3Cu) != 0x270u) return 127;
    if (get_u64(out_p + 0x260u) != 3ULL) return 128;

    /* Fourth RequestUpdate: REV1 compact Effect (2 * 0x10) + Sink (1 * 0x20) -> exact 0x170 */
    put_u32(in_p + 0x00u, 0x31564552u); /* 'REV1' */
    memset(out_p, 0, 0x400u);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, 0x40ULL + 0xB0ULL + 0x20ULL + 0x170ULL + 2ULL * 0xC0ULL + 0x140ULL);
    encode_ab(tls + 20, out_va, 0x170ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 4u);
    if (hle_ipc_handle_cmif(audren_h, tls, sizeof(tls)) != 0) return 129;
    if (get_u32(out_p + 0x14u) != 2u * 0x10u || get_u32(out_p + 0x1Cu) != 0x20u ||
        get_u32(out_p + 0x28u) != 0x10u || get_u32(out_p + 0x3Cu) != 0x170u) return 130;
    if (get_u64(out_p + 0x160u) != 4ULL) return 131;

    /* 4. hwopus manager & decoder */
    prep_cmif(tls, sizeof(tls), 1u, 10u); /* GetWorkBufferSize */
    put_u32(tls + 32, 48000u); put_u32(tls + 36, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HWOPUS, tls, sizeof(tls)) != 0 || get_u32(tls + 32) == 0u) return 70;

    prep_cmif(tls, sizeof(tls), 0u, 10u); /* OpenHardwareOpusDecoder */
    put_u32(tls + 32, 48000u); put_u32(tls + 36, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HWOPUS, tls, sizeof(tls)) != 0) return 71;
    uint32_t opus_h = get_u32(tls + 12);
    if (opus_h == 0u) return 72;

    memset(in_p, 0, 64);
    memset(out_p, 0xAA, 4096);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, 32ULL);
    encode_ab(tls + 20, out_va, 4096ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u); /* DecodeInterleaved */
    if (hle_ipc_handle_cmif(opus_h, tls, sizeof(tls)) != 0) return 73;
    if (get_u32(tls + 32) == 0u || get_u32(tls + 36) == 0u) return 74;

    munmap(arena, (size_t)arena_sz);
    printf("HID_AUDIO_HLE_STANDALONE_OK\n");
    return 0;
}
"""
        )

        harness_full_audio = r"""
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "deck_audio_out.h"
#include "lra_haptics.h"

static void test_cb(uint64_t frames_played, void *user) {
    uint64_t *max_seen = (uint64_t *)user;
    if (frames_played > *max_seen) *max_seen = frames_played;
}

int main(void) {
    deck_audio_out_set_latency_ms(40u);
    if (deck_audio_out_get_latency_ms() != 40u) return 1;
    deck_audio_out_set_latency_ms(15u);
    if (deck_audio_out_get_latency_ms() != 15u) return 2;

    int16_t src6[12] = { 1000, -1000, 1000, 200, 500, -500,
                         2000, -2000,    0,   0,   0,    0 };
    int16_t dst2[4] = {0};
    deck_audio_out_downmix_51_to_stereo(src6, dst2, 2u);
    if (dst2[0] <= 1000 || dst2[1] >= 0 || dst2[2] != 2000 || dst2[3] != -2000) return 3;

    uint64_t cb_frames = 0ULL;
    deck_audio_out_set_event_cb(test_cb, &cb_frames);
    if (!deck_audio_out_init(48000u, 2u)) return 4;
    if (deck_audio_out_submit_channels(src6, 2u, 6u) != 2u) return 5;
    struct timespec ur_ts = {0, 20000000L}; /* 20 ms */
    for (int step = 0; step < 10 && deck_audio_out_underrun_events() == 0ULL; step++) {
        nanosleep(&ur_ts, NULL);
    }
    if (deck_audio_out_underrun_events() == 0ULL || deck_audio_out_underrun_frames() == 0ULL) return 9;
    if (deck_audio_out_selftest() != 0) return 6;
    deck_audio_out_set_event_cb(NULL, NULL);
    if (cb_frames < 960ULL) return 8;

    NnHidVibrationValue v = { 0.8f, 160.0f, 0.5f, 500.0f };
    LraActuatorFrame frame;
    lra_process_vibration(&v, &v, false, &frame);
    if (frame.left_gain <= 0.0f) return 7;

    printf("DECK_AUDIO_FULL_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c1 = tdp / "test_hle_media.c"
            b1 = tdp / "test_hle_media"
            c1.write_text(harness_standalone, encoding="utf-8")
            subprocess.check_call([
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c1),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-ldl", "-lm", "-o", str(b1),
            ])
            out1 = subprocess.check_output([str(b1)], text=True).strip()
            self.assertIn("HID_AUDIO_HLE_STANDALONE_OK", out1)

            c2 = tdp / "test_audio_full.c"
            b2 = tdp / "test_audio_full"
            c2.write_text(harness_full_audio, encoding="utf-8")
            subprocess.check_call([
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-isystem{RUNNER_DIR / 'third_party'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                str(c2),
                str(RUNNER_DIR / "deck_hw" / "deck_audio_out.c"),
                str(RUNNER_DIR / "deck_hw" / "lra_haptics.c"),
                str(RUNNER_DIR / "third_party" / "miniaudio" / "miniaudio_impl.c"),
                "-ldl", "-lm", "-o", str(b2),
            ])
            p2 = subprocess.run([str(b2)], capture_output=True, text=True, check=True)
            self.assertIn("DECK_AUDIO_FULL_OK", p2.stdout.strip())
            self.assertIn("[deck-audio] shutdown summary: underrun_events=", p2.stderr)

    def test_sixaxis_sdl_sensor_and_hid_shmem_unit(self):
        if sys.platform == "win32":
            zig = _find_windows_zig()
            if not zig:
                self.skipTest("zig.exe not available on Windows")
        else:
            cc = shutil.which("gcc") or shutil.which("cc")
            if not cc:
                self.skipTest("No C compiler available")

        harness = r"""
#define _DEFAULT_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "gpu_edenvk.h"
#include "hle_kernel.h"
#include "hle/hle_services.h"

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
};
const size_t GUEST_WINDOWS_COUNT = 1;

int hle_svc_am_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_sys_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_svc_am_reset(void) {}
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}
void hle_nvdrv_reset(void) {}

static float get_f32(const uint8_t *p) { float v = 0.0f; memcpy(&v, p, 4); return v; }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }
static int64_t get_i64(const uint8_t *p) { int64_t v = 0; memcpy(&v, p, 8); return v; }

int main(void) {
    /* 1. Verify SDL3 sensor -> Horizon SixAxis unit & axis conversion */
    float sdl_accel[3] = { 0.0f, 9.80665f, 0.0f };
    float sdl_gyro[3] = { 6.28318530718f, 0.0f, -3.14159265359f };
    float accel_g[3] = {0}, gyro_tps[3] = {0};
    edenvk_convert_sdl_sensor_to_horizon(sdl_accel, sdl_gyro, accel_g, gyro_tps);
    if (fabsf(accel_g[0]) > 1e-4f || fabsf(accel_g[1]) > 1e-4f || fabsf(accel_g[2] + 1.0f) > 1e-4f) return 1;
    if (fabsf(gyro_tps[0] - 1.0f) > 1e-4f || fabsf(gyro_tps[1] - 0.5f) > 1e-4f || fabsf(gyro_tps[2]) > 1e-4f) return 2;

    /* Null ctx / empty sensor defaults */
    EdenVkSixAxisSample sample;
    if (edenvk_get_sixaxis_state(NULL, &sample) != -1 || sample.valid || fabsf(sample.accel_g[2] + 1.0f) > 1e-4f) {
        return 3;
    }

    /* 2. Verify HID shared memory SixAxis LIFO layout at npad[8] + 0x1E60 */
    const uint64_t arena_sz = 0x20000000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (arena == MAP_FAILED) return 4;
    hle_kernel_init(arena, arena_sz);

    uint8_t *shmem = hle_get_hid_shared_mem();
    if (!shmem) return 5;

    float g0[3] = { 0.25f, 0.0f, 0.0f };
    float a0[3] = { 0.0f, 0.0f, -1.0f };
    hle_hid_write_sixaxis(g0, a0, 1000000000ULL, true);
    hle_hid_write_sixaxis(g0, a0, 1100000000ULL, true); /* +0.1s -> rot.x = 0.025 turns */

    const uint8_t *npad8 = shmem + 0x9A00u + (8u * 0x5000u);
    const uint8_t *lifo = npad8 + 0x1E60u;
    if (get_u64(lifo + 0x08u) != 17ULL) return 6; /* buffer_count */
    if (get_u64(lifo + 0x10u) != 1ULL) return 7;  /* tail slot 1 */
    if (get_u64(lifo + 0x18u) != 2ULL) return 8;  /* entry count 2 */

    const uint8_t *slot1 = lifo + 0x20u + 1u * 0x68u;
    if (get_u64(slot1 + 0x00u) != (2ULL << 1)) return 9; /* commit seqlock */
    const uint8_t *st = slot1 + 0x08u;
    if (get_i64(st + 0x00u) != 100000000LL) return 10; /* delta_time == 100ms */
    if (get_i64(st + 0x08u) != 2LL) return 11;         /* sampling_number == 2 */
    if (fabsf(get_f32(st + 0x18u) + 1.0f) > 1e-4f) return 12; /* accel.z == -1.0g */
    if (fabsf(get_f32(st + 0x1Cu) - 0.25f) > 1e-4f) return 13; /* gyro.x == 0.25 tps */
    if (fabsf(get_f32(st + 0x28u) - 0.025f) > 1e-4f) return 14; /* rotation.x == 0.025 turns */
    if (get_u32(st + 0x58u) != 1u) return 15;          /* is_connected */

    /* Orientation matrix first row length should stay unit (1.0) */
    float r0x = get_f32(st + 0x34u), r0y = get_f32(st + 0x38u), r0z = get_f32(st + 0x3Cu);
    float r0len = sqrtf(r0x * r0x + r0y * r0y + r0z * r0z);
    if (fabsf(r0len - 1.0f) > 1e-3f) return 16;

    munmap(arena, (size_t)arena_sz);
    printf("SIXAXIS_SDL_HID_OK\n");
    return 0;
}
"""
        srcs = [
            str(RUNNER_DIR / "gpu_edenvk" / "gpu_edenvk.c"),
            str(RUNNER_DIR / "third_party" / "volk" / "volk.c"),
            str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
            str(RUNNER_DIR / "deck_hw" / "lra_haptics.c"),
            str(RUNNER_DIR / "src" / "hle_kernel.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_media.c"),
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_sixaxis.c"
            c_file.write_text(harness, encoding="utf-8")
            if sys.platform == "win32":
                exe_file = tdp / "test_sixaxis.exe"
                cmd = [
                    str(zig), "cc", "-target", "x86_64-windows-gnu",
                    "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX", "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{RUNNER_DIR / 'gpu_edenvk'}",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    f"-I{RUNNER_DIR / 'src'}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    str(c_file),
                    *srcs,
                    "-lws2_32", "-lm", "-o", str(exe_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(exe_file)], text=True).strip()
            else:
                bin_file = tdp / "test_sixaxis"
                cmd = [
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{RUNNER_DIR / 'gpu_edenvk'}",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    f"-I{RUNNER_DIR / 'src'}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    str(c_file),
                    *srcs,
                    "-ldl", "-lm", "-o", str(bin_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertEqual(out, "SIXAXIS_SDL_HID_OK")

        gpu_c = (RUNNER_DIR / "gpu_edenvk" / "gpu_edenvk.c").read_text(encoding="utf-8")
        main_c = (RUNNER_DIR / "src" / "main.c").read_text(encoding="utf-8")
        for sym in ("SDL_GamepadHasSensor", "SDL_SetGamepadSensorEnabled", "SDL_GetGamepadSensorData", "edenvk_get_sixaxis_state"):
            self.assertIn(sym, gpu_c)
        self.assertIn("edenvk_get_sixaxis_state", main_c)
        self.assertIn("hle_hid_write_sixaxis", main_c)

    def test_audren_mix_effects_and_clamp_unit(self):
        if sys.platform == "win32":
            self.skipTest("Linux/Steam Deck audren DSP harness")
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness = r"""
#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"
#include "hle/hle_services.h"

#define CHECK(cond, code) do { if (!(cond)) { fprintf(stderr, "CHECK line %d code %d\n", __LINE__, (code)); return (code); } } while (0)

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_ASLR_BASE, 0x100000ULL },
};
const size_t GUEST_WINDOWS_COUNT = 1;

static int16_t g_cap_pcm[1024];
static size_t g_cap_frames = 0;

size_t deck_audio_backend_submit(const int16_t *pcm, size_t frames) {
    size_t n = (frames > 240u) ? 240u : frames;
    memcpy(g_cap_pcm, pcm, n * 2u * sizeof(int16_t));
    g_cap_frames = n;
    return n;
}

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void put_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static void put_f32(uint8_t *p, float v) { memcpy(p, &v, 4); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }

static void encode_ab(uint8_t *d, uint64_t addr, uint64_t size) {
    uint32_t d0 = (uint32_t)(size & 0xFFFFFFFFu);
    uint32_t d1 = (uint32_t)(addr & 0xFFFFFFFFu);
    uint32_t d2 = (uint32_t)((((addr >> 32) & 0xFu) << 28) |
                             (((size >> 32) & 0xFu) << 24) |
                             (((addr >> 36) & 0x3FFFFFu) << 2));
    put_u32(d + 0, d0);
    put_u32(d + 4, d1);
    put_u32(d + 8, d2);
}

static void prep_cmif(uint8_t *tls, size_t tls_sz, uint32_t cmd_id, uint32_t raw_words) {
    memset(tls, 0, tls_sz);
    put_u32(tls + 0, 4u);
    put_u32(tls + 4, raw_words);
    put_u32(tls + 16, 0x49434653u);
    put_u32(tls + 24, cmd_id);
}

int main(void) {
    const uint64_t arena_sz = 0x10000000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(arena != MAP_FAILED, 1);
    hle_kernel_init(arena, arena_sz);

    uint8_t tls[0x100];
    prep_cmif(tls, sizeof(tls), 0u, 15u); /* OpenAudioRenderer */
    put_u32(tls + 32, 48000u); /* sample_rate */
    put_u32(tls + 36, 240u);   /* sample_count */
    put_u32(tls + 40, 24u);    /* mix_buffer_count */
    put_u32(tls + 48, 1u);     /* voice_count */
    put_u32(tls + 52, 1u);     /* sink_count */
    put_u32(tls + 56, 3u);     /* effect_count: BufferMixer + Biquad + Delay */
    CHECK(hle_ipc_handle_cmif(HLE_HANDLE_AUDREN, tls, sizeof(tls)) == 0, 2);
    uint32_t ar_h = get_u32(tls + 12);
    CHECK(ar_h != 0u, 3);

    prep_cmif(tls, sizeof(tls), 5u, 8u); /* Start */
    CHECK(hle_ipc_handle_cmif(ar_h, tls, sizeof(tls)) == 0, 4);

    /* Layout in guest RAM: in_va = HLE_GUEST_ASLR_BASE + 0x10000, out_va = +0x20000, pcm_va = +0x30000 */
    const uint64_t in_va  = HLE_GUEST_ASLR_BASE + 0x10000ULL;
    const uint64_t out_va = HLE_GUEST_ASLR_BASE + 0x20000ULL;
    const uint64_t pcm_va = HLE_GUEST_ASLR_BASE + 0x30000ULL;
    uint8_t *in_p  = arena + (size_t)in_va;
    uint8_t *out_p = arena + (size_t)out_va;
    int16_t *pcm_p = (int16_t *)(arena + (size_t)pcm_va);
    for (size_t i = 0; i < 960u; i++) {
        pcm_p[i] = 16000; /* ~0.488 full scale */
    }

    const uint32_t behav_sz  = 0xB0u;
    const uint32_t pools_sz  = 0x20u;
    const uint32_t voices_sz = 0x170u;
    const uint32_t eff_sz    = 3u * 0xC0u;
    const uint32_t mix_sz    = 0x40u;
    const uint32_t sink_sz   = 0x140u;
    const uint32_t in_total  = 0x40u + behav_sz + pools_sz + voices_sz + eff_sz + mix_sz + sink_sz;
    const uint32_t out_total = 0x40u + 0x10u + 0x10u + 3u * 0x90u + 0x20u + 0x10u + 0xB0u + 0x10u;

    memset(in_p, 0, in_total);
    put_u32(in_p + 0x00u, 0x34564552u); /* REV4 */
    put_u32(in_p + 0x04u, behav_sz);
    put_u32(in_p + 0x08u, pools_sz);
    put_u32(in_p + 0x0Cu, voices_sz);
    put_u32(in_p + 0x14u, eff_sz);
    put_u32(in_p + 0x18u, mix_sz);
    put_u32(in_p + 0x1Cu, sink_sz);

    uint8_t *v0 = in_p + 0x40u + behav_sz + pools_sz;
    v0[0x09] = 1u; /* in_use */
    v0[0x0A] = 0u; /* play_state = Play */
    v0[0x0B] = 2u; /* PcmInt16 */
    put_u32(v0 + 0x0Cu, 48000u);
    put_u32(v0 + 0x18u, 2u);
    put_f32(v0 + 0x1Cu, 1.0f);
    put_f32(v0 + 0x20u, 1.0f);
    put_u64(v0 + 0x50u + 0x00u, pcm_va);
    put_u64(v0 + 0x50u + 0x08u, 480ULL * 4ULL);
    put_u32(v0 + 0x50u + 0x10u, 0u);
    put_u32(v0 + 0x50u + 0x14u, 480u);

    uint8_t *eff = v0 + voices_sz;
    /* Effect 0: BufferMixer gain 0.5 */
    eff[0x00] = 1u;
    eff[0x01] = 1u;
    put_f32(eff + 0x20u, 0.5f);
    /* Effect 1: BiquadFilter pass-through scale 0.5 */
    eff[0xC0 + 0x00] = 6u;
    eff[0xC0 + 0x01] = 1u;
    put_f32(eff + 0xC0 + 0x20u, 0.5f);
    /* Effect 2: Delay tap 10 samples, wet 0.5, feedback 0.25 */
    eff[0x180 + 0x00] = 3u;
    eff[0x180 + 0x01] = 1u;
    put_u32(eff + 0x180 + 0x20u, 10u);
    put_f32(eff + 0x180 + 0x24u, 0.5f);
    put_f32(eff + 0x180 + 0x28u, 0.25f);

    /* Mix 0: in_use = 1, volume = 2.0 -> 16000 * 2.0 * 0.5 * 0.5 = 8000 before delay wet */
    uint8_t *mix0 = eff + eff_sz;
    put_f32(mix0 + 0x00u, 2.0f);
    mix0[0x04] = 1u;

    memset(out_p, 0, out_total);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, in_total);
    encode_ab(tls + 20, out_va, out_total);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 4u); /* RequestUpdate */
    g_cap_frames = 0;
    CHECK(hle_ipc_handle_cmif(ar_h, tls, sizeof(tls)) == 0, 5);
    CHECK(g_cap_frames == 240u, 6);
    /* Sample 0 has dry only (~8000); sample 10 (idx 20) adds wet (~12000); sample 20 (idx 40) adds feedback (~13000) */
    CHECK(g_cap_pcm[0] > 7800 && g_cap_pcm[0] < 8200, 7);
    CHECK(g_cap_pcm[20] > 11500 && g_cap_pcm[20] < 12500, 8);
    CHECK(g_cap_pcm[40] > g_cap_pcm[20] && g_cap_pcm[40] < 13600, 11);

    /* Reset delay & test NaN/extreme-clip clamping in sink */
    put_f32(v0 + 0x20u, 3.5f); /* > 1.0 full scale after mix */
    put_f32(eff + 0x20u, 1.0f);
    eff[0xC0 + 0x01] = 0u;
    eff[0x180 + 0x01] = 0u;
    mix0[0x04] = 0u;
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, in_total);
    encode_ab(tls + 20, out_va, out_total);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 4u); /* RequestUpdate */
    CHECK(hle_ipc_handle_cmif(ar_h, tls, sizeof(tls)) == 0, 9);
    CHECK(g_cap_pcm[0] == 32767, 10);

    munmap(arena, (size_t)arena_sz);
    printf("AUDREN_DSP_OK\n");
    return 0;
}
"""
        srcs = [
            str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
            str(RUNNER_DIR / "deck_hw" / "lra_haptics.c"),
            str(RUNNER_DIR / "src" / "hle_kernel.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_am.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_fs.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_sys.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_vi.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_nvdrv.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_media.c"),
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_audren_dsp.c"
            b_file = tdp / "test_audren_dsp"
            c_file.write_text(harness, encoding="utf-8")
            subprocess.check_call([
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                *srcs,
                "-ldl", "-lm", "-o", str(b_file),
            ])
            out = subprocess.check_output([str(b_file)], text=True).strip()
            self.assertEqual(out, "AUDREN_DSP_OK")


if __name__ == "__main__":
    unittest.main()
