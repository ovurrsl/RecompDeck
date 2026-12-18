# SPDX-License-Identifier: MIT
import asyncio
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from py_modules.a64_lifter import lift_arm64_text_to_c
from py_modules.compiler_pipeline import compile_chunks_to_shared_lib, partition_functions_to_chunks
from py_modules.nro_loader import find_code_pointers, load_nro

RUNNER_DIR = ROOT / "native_runner"
RUNNER = RUNNER_DIR / "deck-recomp-runner"
INC = RUNNER_DIR / "include"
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


class TestTipcAndCmifDomainIpc(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_tipc_and_cmif_control_domain_unit(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "hle_kernel.h"

static uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0;
    memcpy(&v, p, 4);
    return v;
}

static uint64_t read_u64(const uint8_t *p) {
    uint64_t v = 0;
    memcpy(&v, p, 8);
    return v;
}

static void write_u32(uint8_t *p, uint32_t v) {
    memcpy(p, &v, 4);
}

int main(void) {
    hle_kernel_init(NULL, 0);

    uint8_t tls[256];

    /* 1. TIPC sm::RegisterClient (type = 0x10, special header send_pid = 1) */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 0x10u);
    write_u32(tls + 4, (1u << 31) | 0u);
    write_u32(tls + 8, 1u); /* shdr: send_pid = 1 */
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 1;
    if (read_u32(tls + 0) != 0x10u) return 2;
    if (read_u32(tls + 4) != 1u) return 3;
    if (read_u32(tls + 8) != 0u) return 4;

    /* 2. TIPC sm::GetServiceHandle for appletOE, nvdrv:a, vi:u, fsp-srv, hid, pl:u, nfp:user */
    const struct {
        char name[8];
        uint32_t expected;
    } svc_cases[] = {
        { {'a','p','p','l','e','t','O','E'}, HLE_HANDLE_OE },
        { {'n','v','d','r','v',':','a',0},   HLE_HANDLE_NVDRV },
        { {'v','i',':','u',0,0,0,0},         HLE_HANDLE_VI },
        { {'f','s','p','-','s','r','v',0},   HLE_HANDLE_FSP_SRV },
        { {'h','i','d',0,0,0,0,0},           HLE_HANDLE_HID },
        { {'p','l',':','u',0,0,0,0},         HLE_HANDLE_PL },
        { {'n','f','p',':','u','s','e','r'}, HLE_HANDLE_NFP },
        { {'m','m',':','u',0,0,0,0},         HLE_HANDLE_MM },
        { {'u','n','k',':','s','v','c',0},   HLE_HANDLE_STUB_SVC },
    };
    for (size_t i = 0; i < sizeof(svc_cases) / sizeof(svc_cases[0]); i++) {
        memset(tls, 0, sizeof(tls));
        write_u32(tls + 0, 0x11u);
        write_u32(tls + 4, 2u);
        memcpy(tls + 8, svc_cases[i].name, 8);
        if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 10 + (int)i;
        if (read_u32(tls + 0) != 0x11u) return 20 + (int)i;
        if (read_u32(tls + 4) != (0x80000000u | 1u)) return 30 + (int)i;
        if (read_u32(tls + 8) != 0x20u) return 40 + (int)i;
        if (read_u32(tls + 12) != svc_cases[i].expected) return 50 + (int)i;
        if (read_u32(tls + 16) != 0u) return 60 + (int)i;
    }

    /* 3. CMIF Control QueryPointerBufferSize (type=5, cmd=3 -> 0x1000) */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 5u);
    write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u);
    write_u32(tls + 24, 3u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 70;
    if (read_u32(tls + 16) != 0x4F434653u) return 71;
    if (read_u32(tls + 32) != 0x1000u) return 72;

    /* 4. CMIF Control CloneCurrentObject (type=5, cmd=2 -> handle) */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 5u);
    write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u);
    write_u32(tls + 24, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 73;
    if (read_u32(tls + 12) != HLE_HANDLE_VI) return 74;

    /* 5. CMIF Control ConvertCurrentObjectToDomain (type=5, cmd=0 -> obj_id=1) */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 5u);
    write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u);
    write_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 75;
    if (read_u32(tls + 16) != 0x4F434653u) return 76;
    if (read_u32(tls + 32) != 1u) return 77;

    /* 6. CMIF Domain SendMessage on vi:u (obj_id=1, cmd=0 -> num_out_objs=1, out_obj_id=2) */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 12u);
    tls[16] = 1u; /* SendMessage */
    write_u32(tls + 20, 1u); /* obj_id = 1 */
    write_u32(tls + 32, 0x49434653u);
    write_u32(tls + 40, 0u); /* GetDisplayService */
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 80;
    if (read_u32(tls + 16) != 1u) return 81; /* num_out_objs = 1 */
    if (read_u32(tls + 32) != 0x4F434653u) return 82;
    if (read_u64(tls + 40) != 0ULL) return 83;
    uint32_t disp_obj = read_u32(tls + 48);
    if (disp_obj != 2u) return 84;

    /* 7. CMIF Domain SendMessage to obj_id=2 (OpenDisplay cmd=1010 -> display_id=1) */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 12u);
    tls[16] = 1u;
    write_u32(tls + 20, disp_obj);
    write_u32(tls + 32, 0x49434653u);
    write_u32(tls + 40, 1010u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 85;
    if (read_u32(tls + 16) != 0u) return 86;
    if (read_u32(tls + 32) != 0x4F434653u) return 87;
    if (read_u64(tls + 48) != 1ULL) return 88;

    /* 8. Domain CloseVirtualHandle on obj_id=2, then subsequent SendMessage fails */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 8u);
    tls[16] = 2u; /* CloseVirtualHandle */
    write_u32(tls + 20, disp_obj);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 89;
    if (read_u32(tls + 0) != 0u || read_u32(tls + 4) != 12u || read_u32(tls + 32) != 0x4F434653u) return 90;

    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 12u);
    tls[16] = 1u;
    write_u32(tls + 20, disp_obj);
    write_u32(tls + 32, 0x49434653u);
    write_u32(tls + 40, 1010u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != -1) return 91;

    /* 8b. CopyFromCurrentDomain with invalid obj_id fails; closing obj_id=1 removes root */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 5u);
    write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u);
    write_u32(tls + 24, 1u);
    write_u32(tls + 32, 999u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != -1) return 102;

    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 8u);
    tls[16] = 2u;
    write_u32(tls + 20, 1u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 103;
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 12u);
    tls[16] = 1u;
    write_u32(tls + 20, 1u);
    write_u32(tls + 32, 0x49434653u);
    write_u32(tls + 40, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != -1) return 104;

    /* 9. ExchangeBuffer descriptor stride (w_cnt = 1 -> 12 bytes before SFCI, aligned to 16 -> off=32) */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u | (1u << 28)); /* w_cnt = 1 */
    write_u32(tls + 4, 12u);
    write_u32(tls + 32, 0x49434653u);
    write_u32(tls + 40, 0u); /* hid GetSharedMemoryHandle */
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 92;
    if (read_u32(tls + 12) != HLE_HANDLE_HID_SHM) return 93;

    /* 10. Close messages (CMIF type=2 and TIPC type=0x0F) also clear domain state */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 94;
    if (read_u32(tls + 0) != 0u || read_u32(tls + 4) != 0u) return 95;
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u);
    write_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 105;
    if (read_u32(tls + 12) != HLE_HANDLE_VI_DISPLAY) return 106;

    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 0x0Fu);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 96;
    if (read_u32(tls + 0) != 0x0Fu || read_u32(tls + 4) != 0u) return 97;

    /* 11. Bounds checks on tiny buffers (including < 64 when payload is non-empty) */
    uint8_t tiny[8] = {0};
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tiny, sizeof(tiny)) != -1) return 98;
    uint8_t short_cmif[20];
    memset(short_cmif, 0, sizeof(short_cmif));
    write_u32(short_cmif + 0, 4u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, short_cmif, sizeof(short_cmif)) != -1) return 99;
    uint8_t short_ctrl[48];
    memset(short_ctrl, 0, sizeof(short_ctrl));
    write_u32(short_ctrl + 0, 5u);
    write_u32(short_ctrl + 16, 0x49434653u);
    write_u32(short_ctrl + 24, 3u); /* QueryPointerBufferSize needs 64B output */
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, short_ctrl, sizeof(short_ctrl)) != -1) return 107;

    /* 12. svcCloseHandle clears domain state for HLE_HANDLE_VI */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 5u);
    write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u);
    write_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 108;
    uint64_t close_regs[8] = { (uint64_t)HLE_HANDLE_VI };
    hle_svc_dispatch(HLE_SVC_CLOSE_HANDLE, close_regs);
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u);
    write_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 100;
    if (read_u32(tls + 12) != HLE_HANDLE_VI_DISPLAY) return 101;

    /* 13. mm:u commands (0/4 -> id=1, 3/7 -> clk=0) and HLE_HANDLE_STUB_SVC cmd=1 */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u); write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u); write_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_MM, tls, sizeof(tls)) != 0) return 109;
    if (read_u64(tls + 24) != 0ULL || read_u32(tls + 32) != 1u) return 110;

    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u); write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u); write_u32(tls + 24, 4u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_MM, tls, sizeof(tls)) != 0) return 111;
    if (read_u64(tls + 24) != 0ULL || read_u32(tls + 32) != 1u) return 112;

    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u); write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u); write_u32(tls + 24, 3u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_MM, tls, sizeof(tls)) != 0) return 113;
    if (read_u64(tls + 24) != 0ULL || read_u32(tls + 32) != 0u) return 114;

    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u); write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u); write_u32(tls + 24, 7u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_MM, tls, sizeof(tls)) != 0) return 115;
    if (read_u64(tls + 24) != 0ULL || read_u32(tls + 32) != 0u) return 116;

    /* Unknown CMIF sm:GetService -> HLE_HANDLE_STUB_SVC (not HLE_HANDLE_SM) */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u); write_u32(tls + 4, 10u);
    write_u32(tls + 16, 0x49434653u); write_u32(tls + 24, 1u);
    memcpy(tls + 32, "unk:cmif", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 117;
    if (read_u32(tls + 12) != HLE_HANDLE_STUB_SVC) return 118;

    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 4u); write_u32(tls + 4, 10u);
    write_u32(tls + 16, 0x49434653u); write_u32(tls + 24, 1u);
    memcpy(tls + 32, "hid\0\0\0\0\0", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_STUB_SVC, tls, sizeof(tls)) != 0) return 119;
    if (read_u32(tls + 12) != 0u || read_u64(tls + 24) != 0ULL) return 120;

    printf("TIPC_CMIF_UNIT_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_tipc.c"
            bin_file = tdp / "test_tipc"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("TIPC_CMIF_UNIT_OK", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    def test_guest_nro_tipc_sm_and_domain_e2e(self):
        from tools.nrotest.build_nro import BASE, build

        src = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

static inline u64 svc_connect_port(const char *name, u32 *out_handle) {
    register u64 x0 __asm__("x0") = (u64)name;
    register u64 x1 __asm__("x1");
    __asm__ volatile("svc #0x1F" : "+r"(x0), "=r"(x1) : : "memory");
    *out_handle = (u32)x1;
    return x0;
}

static inline u64 svc_send_sync(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

int _start(void) {
    volatile u32 *tls = (volatile u32 *)0x6FFE0000ULL;
    u32 sm_h = 0;
    if (svc_connect_port("sm:", &sm_h) != 0 || sm_h == 0) return 1;

    /* TIPC sm::RegisterClient (type=0x10, send_pid=1) */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 0x10u;
    tls[1] = (1u << 31);
    tls[2] = 1u;
    if (svc_send_sync(sm_h) != 0) return 2;
    if (tls[0] != 0x10u || tls[1] != 1u || tls[2] != 0u) return 3;

    /* TIPC sm::GetServiceHandle("vi:u") */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 0x11u;
    tls[1] = 2u;
    const char svc[8] = {'v','i',':','u',0,0,0,0};
    volatile char *dst = (volatile char *)&tls[2];
    for (int i = 0; i < 8; i++) dst[i] = svc[i];
    if (svc_send_sync(sm_h) != 0) return 4;
    if (tls[0] != 0x11u || tls[1] != (0x80000000u | 1u)) return 5;
    if (tls[2] != 0x20u || tls[4] != 0u) return 6;
    u32 vi_h = tls[3];
    if (vi_h == 0) return 7;

    /* CMIF Control ConvertCurrentObjectToDomain on vi:u */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 5u;
    tls[1] = 8u;
    tls[4] = 0x49434653u;
    tls[6] = 0u;
    if (svc_send_sync(vi_h) != 0) return 8;
    if (tls[4] != 0x4F434653u || tls[8] != 1u) return 9;

    /* CMIF Domain GetDisplayService (obj_id=1, cmd=0 -> out_obj=2) */
    for (int i = 0; i < 20; i++) tls[i] = 0;
    tls[0] = 4u;
    tls[1] = 12u;
    tls[4] = 1u;
    tls[5] = 1u;
    tls[8] = 0x49434653u;
    tls[10] = 0u;
    if (svc_send_sync(vi_h) != 0) return 10;
    if (tls[4] != 1u || tls[8] != 0x4F434653u) return 11;
    u32 disp_obj = tls[12];
    if (disp_obj != 2u) return 12;

    /* CMIF Domain OpenDisplay (obj_id=2, cmd=1010 -> display_id=1) */
    for (int i = 0; i < 20; i++) tls[i] = 0;
    tls[0] = 4u;
    tls[1] = 12u;
    tls[4] = 1u;
    tls[5] = disp_obj;
    tls[8] = 0x49434653u;
    tls[10] = 1010u;
    if (svc_send_sync(vi_h) != 0) return 13;
    if (tls[8] != 0x4F434653u) return 14;
    volatile u64 *pay = (volatile u64 *)&tls[12];
    if (pay[0] != 1ULL) return 15;
    return 0;
}
"""
        rc = self._compile_and_run_nro(src)
        self.assertEqual(rc, 0)

    def _compile_and_run_nro(self, src: str) -> int:
        from tools.nrotest.build_nro import BASE, build

        img = load_nro(build(src, "-O1"), BASE)
        lifted = lift_arm64_text_to_c(img.code, BASE + 0x80, extra_starts=find_code_pointers(img))
        joined = "\n".join(lifted.c_functions)
        unh = re.findall(r"unhandled a64 0x\w+ @ 0x\w+", joined)
        self.assertEqual(unh, [], f"Unexpected unhandled instructions: {unh}")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "img.bin").write_bytes(bytes(img.image))
            chunks = partition_functions_to_chunks(lifted.c_functions, root / "chunks")
            so = asyncio.run(
                compile_chunks_to_shared_lib(
                    chunk_files=chunks,
                    cache_dir=root / "cache",
                    output_so=root / "libgame.so",
                    include_dir=INC,
                )
            )
            env = dict(
                os.environ,
                RECOMPDECK_SOCK_PATH=str(root / "s.sock"),
                RECOMPDECK_BLACKBOX_PATH=str(root / "bb"),
            )

            async def _run():
                proc = await asyncio.create_subprocess_exec(
                    str(RUNNER),
                    "--lib",
                    str(so),
                    "--load",
                    f"{root / 'img.bin'}@{BASE:X}",
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await asyncio.wait_for(proc.communicate(), 10)
                return proc.returncode

            return asyncio.run(_run())

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_oe_app_proxy_and_early_boot_services_unit(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "hle_kernel.h"

static uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0; memcpy(&v, p, 4); return v;
}
static uint64_t read_u64(const uint8_t *p) {
    uint64_t v = 0; memcpy(&v, p, 8); return v;
}
static int32_t read_i32(const uint8_t *p) {
    int32_t v = 0; memcpy(&v, p, 4); return v;
}
static void write_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }

static void prep_cmif(uint8_t *tls, size_t sz, uint32_t cmd_id) {
    memset(tls, 0, sz);
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u);
    write_u32(tls + 24, cmd_id);
}

static void prep_domain(uint8_t *tls, size_t sz, uint32_t obj_id, uint32_t cmd_id) {
    memset(tls, 0, sz);
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 12u);
    tls[16] = 1u;
    write_u32(tls + 20, obj_id);
    write_u32(tls + 32, 0x49434653u);
    write_u32(tls + 40, cmd_id);
}

int main(void) {
    hle_kernel_init(NULL, 0);
    uint8_t tls[256];

    /* 1. TIPC GetServiceHandle("appletOE") + ConvertCurrentObjectToDomain */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 0x11u);
    write_u32(tls + 4, 2u);
    memcpy(tls + 8, "appletOE", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 1;
    uint32_t oe_h = read_u32(tls + 12);
    if (oe_h != HLE_HANDLE_OE) return 2;

    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 5u);
    write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u);
    write_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 32) != 1u) return 3;

    /* 2. OpenApplicationProxy (cmd=0) -> proxy_obj */
    prep_domain(tls, sizeof(tls), 1u, 0u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 16) != 1u) return 4;
    uint32_t proxy_obj = read_u32(tls + 48);
    if (proxy_obj < 2u) return 5;

    /* 3. GetCommonStateGetter (0), GetSelfController (1), GetWindowController (2), GetApplicationFunctions (20) */
    prep_domain(tls, sizeof(tls), proxy_obj, 0u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 16) != 1u) return 6;
    uint32_t csg_obj = read_u32(tls + 48);

    prep_domain(tls, sizeof(tls), proxy_obj, 1u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 16) != 1u) return 7;
    uint32_t self_obj = read_u32(tls + 48);
    (void)self_obj;

    prep_domain(tls, sizeof(tls), proxy_obj, 2u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 16) != 1u) return 8;
    uint32_t win_obj = read_u32(tls + 48);

    prep_domain(tls, sizeof(tls), proxy_obj, 20u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 16) != 1u) return 9;
    uint32_t appf_obj = read_u32(tls + 48);

    prep_domain(tls, sizeof(tls), proxy_obj, 3u); /* GetAudioController */
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 16) != 1u) return 161;
    uint32_t aud_ctrl_obj = read_u32(tls + 48);
    for (uint32_t acmd = 1u; acmd <= 2u; acmd++) {
        float vol = 0.0f;
        prep_domain(tls, sizeof(tls), aud_ctrl_obj, acmd);
        if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u64(tls + 40) != 0ULL) return 162;
        memcpy(&vol, tls + 48, 4);
        if (vol != 1.0f) return 163;
    }

    /* 4. CommonStateGetter: GetEventHandle (0) copy handle + ReceiveMessage (1) pops FocusStateChanged(15), PerformanceModeChanged(31), then 0x680 */
    prep_domain(tls, sizeof(tls), csg_obj, 0u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0) return 10;
    if ((read_u32(tls + 4) & (1u << 31)) == 0u) return 11;
    if ((read_u32(tls + 4) & 0x3FFu) != 12u) return 12;
    if (read_u32(tls + 8) != 2u || read_u32(tls + 12) != HLE_HANDLE_OE_EVENT) return 13;
    if (read_u32(tls + 32) != 0x4F434653u || read_u64(tls + 40) != 0ULL) return 14;

    /* Verify bounds check rejects domain copy-handle reply if buffer < 64 bytes */
    uint8_t small_tls[60];
    prep_domain(small_tls, sizeof(small_tls), csg_obj, 0u);
    if (hle_ipc_handle_cmif(oe_h, small_tls, sizeof(small_tls)) != -1) return 15;

    prep_domain(tls, sizeof(tls), csg_obj, 1u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u64(tls + 40) != 0ULL ||
        read_u32(tls + 48) != 15u) return 16;
    prep_domain(tls, sizeof(tls), csg_obj, 1u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u64(tls + 40) != 0ULL ||
        read_u32(tls + 48) != 31u) return 159;
    prep_domain(tls, sizeof(tls), csg_obj, 1u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u64(tls + 40) != 0x680ULL) return 160;

    prep_domain(tls, sizeof(tls), csg_obj, 9u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 48) != 1u) return 17;

    prep_domain(tls, sizeof(tls), csg_obj, 60u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 ||
        read_i32(tls + 48) != 1280 || read_i32(tls + 52) != 720) return 18;

    /* 5. WindowController::GetAppletResourceUserId (1) + ApplicationFunctions */
    prep_domain(tls, sizeof(tls), win_obj, 1u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u64(tls + 48) != 1ULL) return 19;

    prep_domain(tls, sizeof(tls), appf_obj, 21u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || memcmp(tls + 48, "en-US", 5) != 0) return 20;

    prep_domain(tls, sizeof(tls), appf_obj, 40u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 48) != 1u) return 21;

    prep_domain(tls, sizeof(tls), appf_obj, 1u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u64(tls + 40) != 0x480ULL) return 22;

    /* 6. apm, time:u, set, lm, and hid_shm copy handle */
    prep_cmif(tls, sizeof(tls), 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_APM, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 12) != HLE_HANDLE_APM_SESSION) return 23;
    prep_cmif(tls, sizeof(tls), 1u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_APM_SESSION, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 32) != 0x00020003u) return 24;

    prep_cmif(tls, sizeof(tls), 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_TIME, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 12) != HLE_HANDLE_TIME_CLOCK) return 25;
    prep_cmif(tls, sizeof(tls), 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_TIME_CLOCK, tls, sizeof(tls)) != 0 ||
        read_u64(tls + 32) <= 1700000000ULL) return 26;

    prep_cmif(tls, sizeof(tls), 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SET, tls, sizeof(tls)) != 0 ||
        memcmp(tls + 32, "en-US", 5) != 0) return 27;

    prep_cmif(tls, sizeof(tls), 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_LM, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 12) != HLE_HANDLE_LM_LOGGER) return 28;

    prep_cmif(tls, sizeof(tls), 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID_SHM, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 8) != 2u || read_u32(tls + 12) != HLE_HANDLE_HID_SHM) return 29;

    /* 7. time shared memory & steady clock, aoc:u, and pctl */
    prep_cmif(tls, sizeof(tls), 20u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_TIME, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 8) != 2u || read_u32(tls + 12) != HLE_HANDLE_TIME_SHM) return 30;
    prep_cmif(tls, sizeof(tls), 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_TIME, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 12) != HLE_HANDLE_TIME_STEADY) return 31;
    prep_cmif(tls, sizeof(tls), 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_TIME_STEADY, tls, sizeof(tls)) != 0 ||
        read_u64(tls + 32) < 3600ULL) return 32;

    prep_cmif(tls, sizeof(tls), 5u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AOC, tls, sizeof(tls)) != 0 ||
        read_u64(tls + 32) != 0x0100000000002000ULL) return 33;
    prep_cmif(tls, sizeof(tls), 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AOC, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 8) != 2u || read_u32(tls + 12) != HLE_HANDLE_AOC_EVENT) return 34;

    prep_cmif(tls, sizeof(tls), 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_PCTL, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 12) != HLE_HANDLE_PCTL_SVC) return 35;

    prep_cmif(tls, sizeof(tls), 1207u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_PCTL_SVC, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 8) != 2u || read_u32(tls + 12) != HLE_HANDLE_PCTL_EVENT) return 36;

    /* ILockAccessor::TryLock ignores dirty bytes past raw_end (8 words = 32B -> no payload) */
    prep_domain(tls, sizeof(tls), csg_obj, 30u);
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 16) != 1u) return 37;
    uint32_t lock_obj = read_u32(tls + 48);
    prep_domain(tls, sizeof(tls), lock_obj, 1u);
    write_u32(tls + 4, 8u); /* raw section ends at 16 + 32 = 48 (before byte 48) */
    tls[48] = 0xFFu;
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u32(tls + 12) != 0u) return 38;
    prep_domain(tls, sizeof(tls), lock_obj, 1u);
    tls[48] = 1u; /* raw_words = 12 in prep_domain covers byte 48 -> returns launch event */
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 12) != HLE_HANDLE_OE_LAUNCH_EVENT) return 39;

    printf("OE_EARLY_BOOT_SERVICES_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_oe.c"
            bin_file = tdp / "test_oe"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("OE_EARLY_BOOT_SERVICES_OK", out)

    def test_oe_pop_launch_parameter_unit(self):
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

int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_sys_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}
void hle_nvdrv_reset(void) {}

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void put_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }
static int64_t get_i64(const uint8_t *p) { int64_t v = 0; memcpy(&v, p, 8); return v; }

static void encode_b(uint8_t *d, uint64_t addr, uint64_t size) {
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

static void prep_domain(uint8_t *tls, size_t sz, uint32_t obj_id, uint32_t cmd_id, uint32_t raw_words) {
    memset(tls, 0, sz);
    put_u32(tls + 0, 4u);
    put_u32(tls + 4, raw_words);
    tls[16] = 1u;
    put_u32(tls + 20, obj_id);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, cmd_id);
}

static int check_preselected_buf(const uint8_t *buf) {
    uint32_t magic = get_u32(buf + 0x00u);
    uint32_t ver = get_u32(buf + 0x04u);
    uint64_t uid_lo = get_u64(buf + 0x08u);
    uint64_t uid_hi = get_u64(buf + 0x10u);
    if (magic != 0xC79497CAu || ver != 1u) return -1;
    if ((uid_lo | uid_hi) == 0ULL) return -2;
    if (uid_lo != HLE_DEFAULT_USER_UID_LO || uid_hi != HLE_DEFAULT_USER_UID_HI) return -3;
    for (size_t i = 0x18u; i < 0x88u; i++) {
        if (buf[i] != 0u) return -4;
    }
    return 0;
}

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

    uint64_t out_va = HLE_GUEST_STACK_BASE + 0x10000ULL;
    uint8_t *out_p = arena + out_va;
    uint8_t tls[256];

    /* 1. Session mode: OpenApplicationProxy (0) -> GetApplicationFunctions (20) + GetCommonStateGetter (0) */
    prep_cmif(tls, sizeof(tls), 0u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 10;
    if ((get_u32(tls + 4) >> 31) != 1u || get_u32(tls + 8) != (1u << 5)) return 11;
    uint32_t proxy_h = get_u32(tls + 12);
    if (proxy_h != HLE_HANDLE_OE_APP_PROXY) return 12;

    prep_cmif(tls, sizeof(tls), 20u, 8u);
    if (hle_ipc_handle_cmif(proxy_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 13;
    uint32_t appf_h = get_u32(tls + 12);
    if (appf_h != HLE_HANDLE_OE_APP_FUNCS) return 14;

    prep_cmif(tls, sizeof(tls), 0u, 8u);
    if (hle_ipc_handle_cmif(proxy_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 15;
    uint32_t csg_h = get_u32(tls + 12);
    if (csg_h != HLE_HANDLE_OE_COMMON_STATE) return 16;

    /* kind=1 returns 0x480 without consuming PreselectedUser */
    prep_cmif(tls, sizeof(tls), 1u, 10u);
    put_u32(tls + 32, 1u);
    if (hle_ipc_handle_cmif(appf_h, tls, sizeof(tls)) != 0) return 17;
    if ((get_u32(tls + 4) >> 31) != 0u || get_u64(tls + 24) != 0x480ULL) return 18;

    /* First kind=2 succeeds -> HLE_HANDLE_OE_STORAGE -> Open -> HLE_HANDLE_OE_STORAGE_ACC -> GetSize 0x88 -> Read */
    prep_cmif(tls, sizeof(tls), 1u, 10u);
    put_u32(tls + 32, 2u);
    if (hle_ipc_handle_cmif(appf_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 19;
    if ((get_u32(tls + 4) >> 31) != 1u || get_u32(tls + 8) != (1u << 5)) return 20;
    uint32_t stg_h = get_u32(tls + 12);
    if (stg_h != HLE_HANDLE_OE_STORAGE) return 21;

    prep_cmif(tls, sizeof(tls), 0u, 8u);
    if (hle_ipc_handle_cmif(stg_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 22;
    uint32_t acc_h = get_u32(tls + 12);
    if (acc_h != HLE_HANDLE_OE_STORAGE_ACC) return 23;

    prep_cmif(tls, sizeof(tls), 0u, 8u);
    if (hle_ipc_handle_cmif(acc_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 24;
    if (get_i64(tls + 32) != 0x88LL) return 25;

    memset(out_p, 0xAA, 0x88u);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 24)); /* nb = 1 */
    put_u32(tls + 4, 12u);
    encode_b(tls + 8, out_va, 0x88ULL);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 11u); /* Read */
    put_u64(tls + 48, 0ULL);
    if (hle_ipc_handle_cmif(acc_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 26;
    if (check_preselected_buf(out_p) != 0) return 27;

    /* Second kind=2 returns 0x480; kind=1 returns 0x480 */
    prep_cmif(tls, sizeof(tls), 1u, 10u);
    put_u32(tls + 32, 2u);
    if (hle_ipc_handle_cmif(appf_h, tls, sizeof(tls)) != 0) return 28;
    if ((get_u32(tls + 4) >> 31) != 0u || get_u64(tls + 24) != 0x480ULL) return 29;

    prep_cmif(tls, sizeof(tls), 1u, 10u);
    put_u32(tls + 32, 1u);
    if (hle_ipc_handle_cmif(appf_h, tls, sizeof(tls)) != 0) return 30;
    if ((get_u32(tls + 4) >> 31) != 0u || get_u64(tls + 24) != 0x480ULL) return 31;

    /* CommonStateGetter::ReceiveMessage still returns 0x680 when empty */
    prep_cmif(tls, sizeof(tls), 1u, 8u);
    if (hle_ipc_handle_cmif(csg_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL ||
        get_u32(tls + 32) != 15u) return 32;
    prep_cmif(tls, sizeof(tls), 1u, 8u);
    if (hle_ipc_handle_cmif(csg_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL ||
        get_u32(tls + 32) != 31u) return 33;
    prep_cmif(tls, sizeof(tls), 1u, 8u);
    if (hle_ipc_handle_cmif(csg_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0x680ULL) return 34;

    /* 2. Re-opening HLE_HANDLE_OE (cmd=0) resets so kind=2 succeeds once again */
    prep_cmif(tls, sizeof(tls), 0u, 8u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 35;
    prep_cmif(tls, sizeof(tls), 1u, 10u);
    put_u32(tls + 32, 2u);
    if (hle_ipc_handle_cmif(appf_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 36;
    if (get_u32(tls + 12) != HLE_HANDLE_OE_STORAGE) return 37;
    prep_cmif(tls, sizeof(tls), 1u, 10u);
    put_u32(tls + 32, 2u);
    if (hle_ipc_handle_cmif(appf_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0x480ULL) return 38;

    /* 3. Calling hle_svc_am_reset() directly resets without re-opening OE */
    hle_svc_am_reset();
    prep_cmif(tls, sizeof(tls), 1u, 10u);
    put_u32(tls + 32, 2u);
    if (hle_ipc_handle_cmif(appf_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 39;
    if (get_u32(tls + 12) != HLE_HANDLE_OE_STORAGE) return 40;
    prep_cmif(tls, sizeof(tls), 1u, 10u);
    put_u32(tls + 32, 2u);
    if (hle_ipc_handle_cmif(appf_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0x480ULL) return 41;

    /* 4. Domain mode parity: ConvertCurrentObjectToDomain + PopLaunchParameter + Open + GetSize + Read */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 5u);
    put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u);
    put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 1u) return 42;

    prep_domain(tls, sizeof(tls), 1u, 0u, 12u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0 || get_u32(tls + 16) != 1u) return 43;
    uint32_t proxy_obj = get_u32(tls + 48);

    prep_domain(tls, sizeof(tls), proxy_obj, 20u, 12u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0 || get_u32(tls + 16) != 1u) return 44;
    uint32_t appf_obj = get_u32(tls + 48);

    prep_domain(tls, sizeof(tls), appf_obj, 1u, 14u);
    put_u32(tls + 48, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0 || get_u64(tls + 40) != 0ULL) return 45;
    if (get_u32(tls + 16) != 1u) return 46;
    uint32_t stg_obj = get_u32(tls + 48);
    if (stg_obj == 0u) return 47;

    prep_domain(tls, sizeof(tls), stg_obj, 0u, 12u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0 || get_u64(tls + 40) != 0ULL) return 48;
    if (get_u32(tls + 16) != 1u) return 49;
    uint32_t acc_obj = get_u32(tls + 48);

    prep_domain(tls, sizeof(tls), acc_obj, 0u, 12u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0 || get_u64(tls + 40) != 0ULL) return 50;
    if (get_i64(tls + 48) != 0x88LL) return 51;

    memset(out_p, 0x55, 0x88u);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 24)); /* nb = 1 */
    put_u32(tls + 4, 16u);
    encode_b(tls + 8, out_va, 0x88ULL);
    tls[32] = 1u;
    put_u32(tls + 36, acc_obj);
    put_u32(tls + 48, 0x49434653u);
    put_u32(tls + 56, 11u);
    put_u64(tls + 64, 0ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0 || get_u64(tls + 40) != 0ULL) return 52;
    if (check_preselected_buf(out_p) != 0) return 53;

    prep_domain(tls, sizeof(tls), appf_obj, 1u, 14u);
    put_u32(tls + 48, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0) return 54;
    if (get_u32(tls + 16) != 0u || get_u64(tls + 40) != 0x480ULL) return 55;

    hle_svc_am_reset();
    prep_domain(tls, sizeof(tls), appf_obj, 1u, 14u);
    put_u32(tls + 48, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0 || get_u64(tls + 40) != 0ULL) return 56;
    if (get_u32(tls + 16) != 1u) return 57;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0) return 58;

    munmap(arena, (size_t)arena_sz);
    printf("OE_POP_LAUNCH_PARAM_OK\n");
    return 0;
}
"""
        am_srcs = [
            str(RUNNER_DIR / "src" / "hle_kernel.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_am.c"),
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_oe_lp.c"
            c_file.write_text(harness, encoding="utf-8")
            if sys.platform == "win32":
                exe_file = tdp / "test_oe_lp.exe"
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
                    *am_srcs,
                    "-lws2_32", "-o", str(exe_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(exe_file)], text=True).strip()
            else:
                bin_file = tdp / "test_oe_lp"
                cmd = [
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    f"-I{RUNNER_DIR / 'src'}",
                    str(c_file),
                    *am_srcs,
                    "-ldl", "-lm", "-o", str(bin_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("OE_POP_LAUNCH_PARAM_OK", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    def test_guest_nro_oe_applet_proxy_boot_e2e(self):
        src = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

static inline u64 svc_connect_port(const char *name, u32 *out_handle) {
    register u64 x0 __asm__("x0") = (u64)name;
    register u64 x1 __asm__("x1");
    __asm__ volatile("svc #0x1F" : "+r"(x0), "=r"(x1) : : "memory");
    *out_handle = (u32)x1;
    return x0;
}

static inline u64 svc_send_sync(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

static void domain_req(volatile u32 *tls, u32 obj_id, u32 cmd_id) {
    for (int i = 0; i < 20; i++) tls[i] = 0;
    tls[0] = 4u;
    tls[1] = 12u;
    tls[4] = 1u;
    tls[5] = obj_id;
    tls[8] = 0x49434653u;
    tls[10] = cmd_id;
}

int _start(void) {
    volatile u32 *tls = (volatile u32 *)0x6FFE0000ULL;
    u32 sm_h = 0;
    if (svc_connect_port("sm:", &sm_h) != 0 || sm_h == 0) return 1;

    /* sm::RegisterClient */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 0x10u; tls[1] = (1u << 31); tls[2] = 1u;
    if (svc_send_sync(sm_h) != 0 || tls[2] != 0u) return 2;

    /* sm::GetServiceHandle("appletOE") */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 0x11u; tls[1] = 2u;
    const char oe[8] = {'a','p','p','l','e','t','O','E'};
    volatile char *dst = (volatile char *)&tls[2];
    for (int i = 0; i < 8; i++) dst[i] = oe[i];
    if (svc_send_sync(sm_h) != 0 || tls[4] != 0u) return 3;
    u32 oe_h = tls[3];
    if (oe_h == 0) return 4;

    /* ConvertCurrentObjectToDomain */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 5u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 0u;
    if (svc_send_sync(oe_h) != 0 || tls[8] != 1u) return 5;

    /* OpenApplicationProxy -> GetCommonStateGetter & GetApplicationFunctions */
    domain_req(tls, 1u, 0u);
    if (svc_send_sync(oe_h) != 0 || tls[4] != 1u) return 6;
    u32 proxy_obj = tls[12];

    domain_req(tls, proxy_obj, 0u);
    if (svc_send_sync(oe_h) != 0 || tls[4] != 1u) return 7;
    u32 csg_obj = tls[12];

    domain_req(tls, proxy_obj, 20u);
    if (svc_send_sync(oe_h) != 0 || tls[4] != 1u) return 8;
    u32 appf_obj = tls[12];

    /* GetEventHandle (copy handle @ +12), GetCurrentFocusState (1), ReceiveMessage (15, 31, then 0x680) */
    domain_req(tls, csg_obj, 0u);
    if (svc_send_sync(oe_h) != 0 || tls[2] != 2u || tls[3] == 0u || tls[8] != 0x4F434653u) return 9;

    domain_req(tls, csg_obj, 9u);
    if (svc_send_sync(oe_h) != 0 || tls[12] != 1u) return 10;

    domain_req(tls, csg_obj, 1u);
    if (svc_send_sync(oe_h) != 0 || tls[10] != 0u || tls[12] != 15u) return 11;
    domain_req(tls, csg_obj, 1u);
    if (svc_send_sync(oe_h) != 0 || tls[10] != 0u || tls[12] != 31u) return 109;
    domain_req(tls, csg_obj, 1u);
    if (svc_send_sync(oe_h) != 0 || tls[10] != 0x680u) return 110;

    /* NotifyRunning (1) & GetDesiredLanguage ("en-US") */
    domain_req(tls, appf_obj, 40u);
    if (svc_send_sync(oe_h) != 0 || tls[12] != 1u) return 12;

    domain_req(tls, appf_obj, 21u);
    if (svc_send_sync(oe_h) != 0 || tls[8] != 0x4F434653u) return 13;
    volatile const char *lang = (volatile const char *)&tls[12];
    if (lang[0] != 'e' || lang[1] != 'n' || lang[2] != '-' || lang[3] != 'U' || lang[4] != 'S') return 14;

    return 0;
}
"""
        self.assertEqual(self._compile_and_run_nro(src), 0)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_kernel_events_wait_signal_clear_and_oe_gpu_err_event_unit(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness = r"""
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hle_kernel.h"

static uint8_t g_arena[0x2000];
const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { 0x100ULL, 0x1800ULL },
};
const size_t GUEST_WINDOWS_COUNT = 1;

static uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0; memcpy(&v, p, 4); return v;
}
static uint64_t read_u64(const uint8_t *p) {
    uint64_t v = 0; memcpy(&v, p, 8); return v;
}
static void write_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void write_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static void prep_cmif(uint8_t *tls, size_t sz, uint32_t cmd_id) {
    memset(tls, 0, sz);
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u);
    write_u32(tls + 24, cmd_id);
}

static void prep_domain(uint8_t *tls, size_t sz, uint32_t obj_id, uint32_t cmd_id) {
    memset(tls, 0, sz);
    write_u32(tls + 0, 4u);
    write_u32(tls + 4, 12u);
    tls[16] = 1u;
    write_u32(tls + 20, obj_id);
    write_u32(tls + 32, 0x49434653u);
    write_u32(tls + 40, cmd_id);
}

static void *signal_later_thread(void *arg) {
    uint32_t ev_handle = *(uint32_t *)arg;
    struct timespec ts = { 0, 5000000L }; /* 5 ms */
    nanosleep(&ts, NULL);
    uint64_t regs[8] = { (uint64_t)ev_handle };
    hle_svc_dispatch(HLE_SVC_SIGNAL_EVENT, regs);
    return NULL;
}

static void *cancel_later_thread(void *arg) {
    (void)arg;
    struct timespec ts = { 0, 5000000L }; /* 5 ms */
    nanosleep(&ts, NULL);
    uint64_t regs[8] = { 0ULL };
    hle_svc_dispatch(HLE_SVC_CANCEL_SYNC, regs);
    return NULL;
}

int main(void) {
    memset(g_arena, 0, sizeof(g_arena));
    hle_kernel_init(g_arena, sizeof(g_arena));
    uint8_t tls[256];

    /* 1. appletOE domain -> GetApplicationFunctions::GetGpuErrorDetectedSystemEvent (130) & cmd 91 */
    memset(tls, 0, sizeof(tls));
    write_u32(tls + 0, 5u); write_u32(tls + 4, 8u);
    write_u32(tls + 16, 0x49434653u); write_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0) return 1;

    prep_domain(tls, sizeof(tls), 1u, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0) return 2;
    uint32_t proxy_obj = read_u32(tls + 48);

    prep_domain(tls, sizeof(tls), proxy_obj, 1u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0) return 3;
    uint32_t self_obj = read_u32(tls + 48);

    prep_domain(tls, sizeof(tls), proxy_obj, 20u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0) return 4;
    uint32_t appf_obj = read_u32(tls + 48);

    prep_domain(tls, sizeof(tls), self_obj, 91u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0) return 5;
    if (read_u32(tls + 12) != HLE_HANDLE_OE_SUSPEND_EVENT) return 6;

    prep_domain(tls, sizeof(tls), appf_obj, 130u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_OE, tls, sizeof(tls)) != 0) return 7;
    uint32_t gpu_err_ev = read_u32(tls + 12);
    if (gpu_err_ev != HLE_HANDLE_OE_GPU_ERR_EVENT) return 8;

    /* 2. VI GetDisplayVsyncEvent (5202), AUDOUT RegisterBufferEvent (4), and FS_STORAGE GetSize (4) */
    prep_cmif(tls, sizeof(tls), 5202u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_DISPLAY, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 12) != HLE_HANDLE_VI_VSYNC_EVENT) return 9;

    prep_cmif(tls, sizeof(tls), 4u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AUDOUT_DEV, tls, sizeof(tls)) != 0 ||
        read_u32(tls + 12) != HLE_HANDLE_AUDOUT_EVENT) return 10;

    const char *rom_root = getenv("RECOMP_TEST_ROMFS");
    if (!rom_root) return 11;
    hle_fs_set_romfs_root(rom_root);
    memcpy(g_arena + 0x200u, "sample.bin\0", 11u);
    prep_cmif(tls, sizeof(tls), 1u); /* SetPath */
    write_u64(tls + 32, 0x200ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FS_STORAGE, tls, sizeof(tls)) != 0) return 12;
    prep_cmif(tls, sizeof(tls), 4u); /* GetSize */
    if (hle_ipc_handle_cmif(HLE_HANDLE_FS_STORAGE, tls, sizeof(tls)) != 0 ||
        read_u64(tls + 32) != 19ULL) return 13;

    /* 3. svcWaitSynchronization on unsignaled gpu_err_ev (timeout 0 and 2ms -> 0xEA01) */
    write_u32(g_arena + 0x100u, gpu_err_ev);
    uint64_t wregs[8];
    memset(wregs, 0, sizeof(wregs));
    wregs[1] = 0x100ULL; wregs[2] = 1ULL; wregs[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, wregs) != 0xEA01ULL || wregs[0] != 0xEA01ULL) return 14;

    memset(wregs, 0, sizeof(wregs));
    wregs[1] = 0x100ULL; wregs[2] = 1ULL; wregs[3] = 2000000ULL; /* 2ms */
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, wregs) != 0xEA01ULL || wregs[0] != 0xEA01ULL) return 15;

    /* 4. SignalEvent wakes WaitSync (res=0, idx=0), ClearEvent/ResetSignal clears back to 0xEA01 */
    uint64_t eregs[8] = { (uint64_t)gpu_err_ev };
    hle_svc_dispatch(HLE_SVC_SIGNAL_EVENT, eregs);
    memset(wregs, 0, sizeof(wregs));
    wregs[1] = 0x100ULL; wregs[2] = 1ULL; wregs[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, wregs) != 0 || wregs[0] != 0 || wregs[1] != 0) return 16;

    eregs[0] = (uint64_t)gpu_err_ev;
    hle_svc_dispatch(HLE_SVC_CLEAR_EVENT, eregs);
    memset(wregs, 0, sizeof(wregs));
    wregs[1] = 0x100ULL; wregs[2] = 1ULL; wregs[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, wregs) != 0xEA01ULL) return 17;

    /* 5. Multi-handle WaitSync [unsignaled, signaled_vsync_event] -> idx 1 */
    write_u32(g_arena + 0x100u, gpu_err_ev);
    write_u32(g_arena + 0x104u, HLE_HANDLE_VI_VSYNC_EVENT);
    memset(wregs, 0, sizeof(wregs));
    wregs[1] = 0x100ULL; wregs[2] = 2ULL; wregs[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, wregs) != 0 || wregs[0] != 0 || wregs[1] != 1ULL) return 18;

    /* 6. Cross-thread infinite WaitSync (-1) woken by SignalEvent from worker thread */
    pthread_t th;
    if (pthread_create(&th, NULL, signal_later_thread, &gpu_err_ev) != 0) return 19;
    memset(wregs, 0, sizeof(wregs));
    wregs[1] = 0x100ULL; wregs[2] = 1ULL; wregs[3] = (uint64_t)(-1LL);
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, wregs) != 0 || wregs[0] != 0 || wregs[1] != 0) return 20;
    pthread_join(th, NULL);

    eregs[0] = (uint64_t)gpu_err_ev;
    hle_svc_dispatch(HLE_SVC_RESET_SIGNAL, eregs);
    memset(wregs, 0, sizeof(wregs));
    wregs[1] = 0x100ULL; wregs[2] = 1ULL; wregs[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, wregs) != 0xEA01ULL) return 21;

    /* 7. svcCancelSynchronization wakes infinite WaitSync (-1) with 0xEC01 */
    pthread_t cth;
    if (pthread_create(&cth, NULL, cancel_later_thread, NULL) != 0) return 22;
    memset(wregs, 0, sizeof(wregs));
    wregs[1] = 0x100ULL; wregs[2] = 1ULL; wregs[3] = (uint64_t)(-1LL);
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, wregs) != 0xEC01ULL || wregs[0] != 0xEC01ULL) return 23;
    pthread_join(cth, NULL);

    printf("KERNEL_EVENTS_UNIT_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rom_dir = tdp / "romfs"
            rom_dir.mkdir()
            (rom_dir / "sample.bin").write_bytes(b"1234567890abcdef123")
            c_file = tdp / "test_ev.c"
            bin_file = tdp / "test_ev"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            env = dict(os.environ, RECOMP_TEST_ROMFS=str(rom_dir))
            out = subprocess.check_output([str(bin_file)], env=env, text=True).strip()
            self.assertIn("KERNEL_EVENTS_UNIT_OK", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    def test_guest_nro_kernel_event_sync_and_gpu_err_event_e2e(self):
        src = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long s64;

static inline u64 svc_connect_port(const char *name, u32 *out_handle) {
    register u64 x0 __asm__("x0") = (u64)name;
    register u64 x1 __asm__("x1");
    __asm__ volatile("svc #0x1F" : "+r"(x0), "=r"(x1) : : "memory");
    *out_handle = (u32)x1;
    return x0;
}

static inline u64 svc_send_sync(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

static inline u64 svc_wait_sync(u32 *out_idx, const u32 *handles, u32 count, s64 timeout_ns) {
    register u64 x0 __asm__("x0") = 0;
    register u64 x1 __asm__("x1") = (u64)handles;
    register u64 x2 __asm__("x2") = (u64)count;
    register u64 x3 __asm__("x3") = (u64)timeout_ns;
    __asm__ volatile("svc #0x18" : "+r"(x0), "+r"(x1) : "r"(x2), "r"(x3) : "memory");
    *out_idx = (u32)x1;
    return x0;
}

static inline u64 svc_signal_event(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x11" : "+r"(x0) : : "memory");
    return x0;
}

static inline u64 svc_reset_signal(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x17" : "+r"(x0) : : "memory");
    return x0;
}

static void domain_req(volatile u32 *tls, u32 obj_id, u32 cmd_id) {
    for (int i = 0; i < 20; i++) tls[i] = 0;
    tls[0] = 4u;
    tls[1] = 12u;
    tls[4] = 1u;
    tls[5] = obj_id;
    tls[8] = 0x49434653u;
    tls[10] = cmd_id;
}

int _start(void) {
    volatile u32 *tls = (volatile u32 *)0x6FFE0000ULL;
    u32 sm_h = 0;
    if (svc_connect_port("sm:", &sm_h) != 0 || sm_h == 0) return 1;

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 0x10u; tls[1] = (1u << 31); tls[2] = 1u;
    if (svc_send_sync(sm_h) != 0 || tls[2] != 0u) return 2;

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 0x11u; tls[1] = 2u;
    const char oe[8] = {'a','p','p','l','e','t','O','E'};
    volatile char *dst = (volatile char *)&tls[2];
    for (int i = 0; i < 8; i++) dst[i] = oe[i];
    if (svc_send_sync(sm_h) != 0 || tls[4] != 0u) return 3;
    u32 oe_h = tls[3];

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 5u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 0u;
    if (svc_send_sync(oe_h) != 0 || tls[8] != 1u) return 4;

    domain_req(tls, 1u, 0u);
    if (svc_send_sync(oe_h) != 0 || tls[4] != 1u) return 5;
    u32 proxy_obj = tls[12];

    domain_req(tls, proxy_obj, 20u);
    if (svc_send_sync(oe_h) != 0 || tls[4] != 1u) return 6;
    u32 appf_obj = tls[12];

    domain_req(tls, appf_obj, 130u);
    if (svc_send_sync(oe_h) != 0 || tls[8] != 0x4F434653u) return 7;
    u32 ev = tls[3];
    if (ev == 0u) return 8;

    volatile u32 *handles = (volatile u32 *)0x1000000000ULL;
    handles[0] = ev;
    u32 idx = 99u;
    if (svc_wait_sync(&idx, (const u32 *)handles, 1u, 0) != 0xEA01ULL) return 9;
    if (svc_signal_event(ev) != 0) return 10;
    if (svc_wait_sync(&idx, (const u32 *)handles, 1u, 0) != 0 || idx != 0u) return 11;
    if (svc_reset_signal(ev) != 0) return 12;
    if (svc_wait_sync(&idx, (const u32 *)handles, 1u, 0) != 0xEA01ULL) return 13;
    return 0;
}
"""
        self.assertEqual(self._compile_and_run_nro(src), 0)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_svc_get_info_abi_and_types_unit(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness = r"""
#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
    { HLE_GUEST_USER_EXC_VA, HLE_GUEST_USER_EXC_SIZE },
};
const size_t GUEST_WINDOWS_COUNT = 2;

int main(void) {
    uint64_t arena_sz = HLE_GUEST_STACK_BASE + HLE_GUEST_STACK_REGION_SIZE + 0x10000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (arena == MAP_FAILED) return 90;
    if (mprotect(arena + HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE,
                 PROT_READ | PROT_WRITE) != 0) return 91;
    if (mprotect(arena + HLE_GUEST_USER_EXC_VA, HLE_GUEST_USER_EXC_SIZE,
                 PROT_READ | PROT_WRITE) != 0) return 92;
    hle_kernel_init(arena, arena_sz);

    /* Legacy convention: x0 == 6, x1 == 0 */
    uint64_t r[8];
    memset(r, 0, sizeof(r));
    r[0] = 6ULL;
    if (hle_svc_dispatch(HLE_SVC_GET_INFO, r) != 0ULL || r[0] != 0ULL ||
        r[1] != (4ULL * 1024ULL * 1024ULL * 1024ULL)) return 1;

    /* Horizon svcSetHeapSize ABI: out_ptr in x0, size in x1 */
    memset(r, 0, sizeof(r));
    r[1] = 0x4000000ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_HEAP_SIZE, r) != 0ULL || r[1] != HLE_GUEST_HEAP_BASE) return 2;

    /* Invalid heap sizes (misaligned or > 4 GiB) fail; size=0 shrinks cleanly */
    memset(r, 0, sizeof(r));
    r[0] = 0x701fefb8ULL;
    r[1] = 0x1000ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_HEAP_SIZE, r) == 0ULL) return 3;
    memset(r, 0, sizeof(r));
    r[1] = HLE_GUEST_HEAP_MAX_SIZE + 0x200000ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_HEAP_SIZE, r) == 0ULL) return 4;
    memset(r, 0, sizeof(r));
    r[0] = 0x701fefb8ULL;
    r[1] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_HEAP_SIZE, r) != 0ULL || r[1] != HLE_GUEST_HEAP_BASE) return 5;
    memset(r, 0, sizeof(r));
    r[1] = 7ULL;
    if (hle_svc_dispatch(HLE_SVC_GET_INFO, r) != 0ULL || r[1] != 0ULL) return 6;
    memset(r, 0, sizeof(r));
    r[1] = 0x4000000ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_HEAP_SIZE, r) != 0ULL || r[1] != HLE_GUEST_HEAP_BASE) return 7;

    const struct {
        uint64_t id;
        uint64_t sub;
        uint64_t expected;
    } cases[] = {
        { 0ULL,  0ULL, 0x7ULL },
        { 1ULL,  0ULL, 0x0FFFFFFFF0000000ULL },
        { 2ULL,  0ULL, 0x2000000000ULL },
        { 3ULL,  0ULL, 0x1000000000ULL },
        { 4ULL,  0ULL, HLE_GUEST_HEAP_BASE },
        { 5ULL,  0ULL, 4ULL * 1024ULL * 1024ULL * 1024ULL },
        { 6ULL,  0ULL, 4ULL * 1024ULL * 1024ULL * 1024ULL },
        { 7ULL,  0ULL, 0x4000000ULL },
        { 12ULL, 0ULL, 0x08000000ULL },
        { 13ULL, 0ULL, 0x7FF8000000ULL },
        { 14ULL, 0ULL, 0x70000000ULL },
        { 15ULL, 0ULL, HLE_GUEST_STACK_REGION_SIZE },
        { 18ULL, 0ULL, 0x0100000000001000ULL },
        { 20ULL, 0ULL, HLE_GUEST_USER_EXC_VA },
        { 21ULL, 0ULL, 4ULL * 1024ULL * 1024ULL * 1024ULL },
        { 22ULL, 0ULL, 0x4000000ULL },
        { 23ULL, 0ULL, 1ULL },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        memset(r, 0, sizeof(r));
        r[0] = 0x70001000ULL; /* Horizon out pointer in x0 */
        r[1] = cases[i].id;
        r[2] = HLE_HANDLE_PROCESS;
        r[3] = cases[i].sub;
        if (hle_svc_dispatch(HLE_SVC_GET_INFO, r) != 0ULL || r[0] != 0ULL ||
            r[1] != cases[i].expected) {
            return 10 + (int)i;
        }
    }

    /* RandomEntropy (id=11) returns non-zero distinct values for sub 0 vs 1 */
    uint64_t e0 = 0, e1 = 0;
    memset(r, 0, sizeof(r));
    r[1] = 11ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_GET_INFO, r) != 0ULL) return 40;
    e0 = r[1];
    memset(r, 0, sizeof(r));
    r[1] = 11ULL; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_GET_INFO, r) != 0ULL) return 41;
    e1 = r[1];
    if (e0 == 0ULL || e1 == 0ULL || e0 == e1) return 42;

    /* Horizon svcSetHeapSize ABI: out_addr pointer hint in x0, requested size in x1 */
    memset(r, 0, sizeof(r));
    r[0] = 0x701fefb8ULL;
    r[1] = 0xc3000000ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_HEAP_SIZE, r) != 0ULL || r[0] != 0ULL ||
        r[1] != HLE_GUEST_HEAP_BASE) return 43;
    memset(r, 0, sizeof(r));
    r[1] = 7ULL;
    if (hle_svc_dispatch(HLE_SVC_GET_INFO, r) != 0ULL || r[1] != 0xc3000000ULL) return 44;
    memset(r, 0, sizeof(r));
    r[1] = 22ULL;
    if (hle_svc_dispatch(HLE_SVC_GET_INFO, r) != 0ULL || r[1] != 0xc3000000ULL) return 45;

    /* Notification-only svcBreak returns 0 without exiting */
    memset(r, 0, sizeof(r));
    r[0] = 0x80000000ULL;
    if (hle_svc_dispatch(HLE_SVC_BREAK, r) != 0ULL || r[0] != 0ULL) return 46;

    /* Thread scheduler SVCs (0x0C..0x10) and GetThreadId for main thread */
    memset(r, 0, sizeof(r));
    r[0] = HLE_GUEST_STACK_BASE + 0x1000ULL;
    r[1] = HLE_HANDLE_MAIN_THREAD;
    if (hle_svc_dispatch(HLE_SVC_GET_THREAD_PRIORITY, r) != 0ULL || r[1] != 44ULL) return 47;
    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_MAIN_THREAD;
    r[1] = 28ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_PRIORITY, r) != 0ULL) return 48;
    memset(r, 0, sizeof(r));
    r[1] = HLE_HANDLE_MAIN_THREAD;
    if (hle_svc_dispatch(HLE_SVC_GET_THREAD_PRIORITY, r) != 0ULL || r[1] != 28ULL) return 49;
    memset(r, 0, sizeof(r));
    r[2] = HLE_HANDLE_MAIN_THREAD;
    if (hle_svc_dispatch(HLE_SVC_GET_THREAD_CORE_MASK, r) != 0ULL ||
        r[1] != 0xFFFFFFFFULL || r[2] != 0x7ULL) return 50;
    memset(r, 0, sizeof(r));
    if (hle_svc_dispatch(HLE_SVC_GET_CURRENT_PROCESSOR_NUMBER, r) != 0ULL || r[0] != 0ULL) return 51;
    memset(r, 0, sizeof(r));
    r[1] = HLE_HANDLE_MAIN_THREAD;
    if (hle_svc_dispatch(HLE_SVC_GET_THREAD_ID, r) != 0ULL || r[1] != 1ULL) return 52;

    /* Invalid thread handles and out-of-range priorities fail loudly */
    memset(r, 0, sizeof(r));
    r[1] = 0xDEADULL;
    if (hle_svc_dispatch(HLE_SVC_GET_THREAD_PRIORITY, r) == 0ULL) return 65;
    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_MAIN_THREAD;
    r[1] = (uint64_t)(uint32_t)-1;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_PRIORITY, r) == 0ULL) return 66;
    memset(r, 0, sizeof(r));
    r[0] = 0xDEADULL;
    r[1] = 20ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_PRIORITY, r) == 0ULL) return 67;

    /* Main thread wait never reports ready (already exited) */
    *(uint32_t *)(arena + HLE_GUEST_STACK_BASE + 0x2400ULL) = HLE_HANDLE_MAIN_THREAD;
    memset(r, 0, sizeof(r));
    r[1] = HLE_GUEST_STACK_BASE + 0x2400ULL;
    r[2] = 1ULL;
    r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, r) == 0ULL) return 68;

    /* Stack alias tracking: Free before map, Mapped after svcMapMemory with Free guard margins, Free after unmap */
    uint64_t qinfo = HLE_GUEST_STACK_BASE + 0x2000ULL;
    uint32_t st = 99;
    uint64_t qsz = 0;
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = HLE_GUEST_STACK_BASE + HLE_GUEST_MAIN_STACK_SIZE;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 53;
    memcpy(&qsz, arena + qinfo + 8, 8);
    memcpy(&st, arena + qinfo + 16, 4);
    if (st != 0u || qsz != (HLE_GUEST_STACK_REGION_SIZE - HLE_GUEST_MAIN_STACK_SIZE)) return 54;

    memset(arena + HLE_GUEST_STACK_BASE + 0x10000ULL, 0x5A, 0x10000u);
    memset(r, 0, sizeof(r));
    r[0] = HLE_GUEST_STACK_BASE + 0x220000ULL;
    r[1] = HLE_GUEST_STACK_BASE + 0x10000ULL;
    r[2] = 0x10000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_MEMORY, r) != 0ULL) return 55;
    if (arena[HLE_GUEST_STACK_BASE + 0x220000ULL] != 0x5A) return 56;

    /* Guard region just before mapped alias stays Free */
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = HLE_GUEST_STACK_BASE + 0x200000ULL;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 57;
    memcpy(&qsz, arena + qinfo + 8, 8);
    memcpy(&st, arena + qinfo + 16, 4);
    if (st != 0u || qsz != 0x20000ULL) return 58;

    /* Mapped alias reports state=2 */
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = HLE_GUEST_STACK_BASE + 0x220000ULL;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 59;
    memcpy(&qsz, arena + qinfo + 8, 8);
    memcpy(&st, arena + qinfo + 16, 4);
    if (st != 2u || qsz != 0x10000ULL) return 60;

    /* Overlapping map fails loudly */
    memset(r, 0, sizeof(r));
    r[0] = HLE_GUEST_STACK_BASE + 0x228000ULL;
    r[1] = HLE_GUEST_STACK_BASE + 0x10000ULL;
    r[2] = 0x10000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_MEMORY, r) == 0ULL) return 61;

    /* Mismatched src/size unmap fails without corrupting live alias */
    memset(r, 0, sizeof(r));
    r[0] = HLE_GUEST_STACK_BASE + 0x220000ULL;
    r[1] = HLE_GUEST_STACK_BASE + 0x20000ULL;
    r[2] = 0x10000ULL;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_MEMORY, r) == 0ULL) return 69;
    if (arena[HLE_GUEST_STACK_BASE + 0x220000ULL] != 0x5A) return 70;

    /* Committed vs uncommitted heap query */
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = HLE_GUEST_HEAP_BASE;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 71;
    memcpy(&qsz, arena + qinfo + 8, 8);
    memcpy(&st, arena + qinfo + 16, 4);
    if (st != 2u || qsz != 0xc3000000ULL) return 72;
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = HLE_GUEST_HEAP_BASE + 0xc3000000ULL;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 73;
    memcpy(&qsz, arena + qinfo + 8, 8);
    memcpy(&st, arena + qinfo + 16, 4);
    if (st != 0u || qsz != (HLE_GUEST_HEAP_MAX_SIZE - 0xc3000000ULL)) return 74;

    /* Unmap restores Free state */
    memset(r, 0, sizeof(r));
    r[0] = HLE_GUEST_STACK_BASE + 0x220000ULL;
    r[1] = HLE_GUEST_STACK_BASE + 0x10000ULL;
    r[2] = 0x10000ULL;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_MEMORY, r) != 0ULL) return 62;
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = HLE_GUEST_STACK_BASE + 0x200000ULL;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 63;
    memcpy(&st, arena + qinfo + 16, 4);
    if (st != 0u) return 64;

    /* TimeSharedMemory population via svcMapSharedMemory(HLE_HANDLE_TIME_SHM, ...) */
    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_TIME_SHM;
    r[1] = HLE_GUEST_STACK_BASE + 0x30000ULL;
    r[2] = 0x1000ULL;
    r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_SHARED_MEMORY, r) != 0ULL) return 75;
    uint64_t steady_ns = 0;
    memcpy(&steady_ns, arena + HLE_GUEST_STACK_BASE + 0x30008ULL, 8);
    if (steady_ns != 3600ULL * 1000000000ULL) return 76;

    /* Bad size / unmapped VA for TimeSharedMemory must fail cleanly */
    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_TIME_SHM;
    r[1] = HLE_GUEST_STACK_BASE + 0x30000ULL;
    r[2] = 0x800ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_SHARED_MEMORY, r) == 0ULL) return 77;
    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_TIME_SHM;
    r[1] = 0x1000ULL;
    r[2] = 0x1000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_SHARED_MEMORY, r) == 0ULL) return 78;

    /* UserExceptionContextAddress (id=20) mapped RW page check via svcQueryMemory */
    uint64_t qbase = 0;
    uint32_t qperm = 0;
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = HLE_GUEST_USER_EXC_VA + 0x1C0ULL;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 79;
    memcpy(&qbase, arena + qinfo + 0, 8);
    memcpy(&qsz, arena + qinfo + 8, 8);
    memcpy(&st, arena + qinfo + 16, 4);
    memcpy(&qperm, arena + qinfo + 24, 4);
    if (qbase != HLE_GUEST_USER_EXC_VA || qsz != HLE_GUEST_USER_EXC_SIZE ||
        st != 2u || qperm != 3u) return 80;

    munmap(arena, arena_sz);
    printf("SVC_GET_INFO_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_getinfo.c"
            bin_file = tdp / "test_getinfo"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("SVC_GET_INFO_OK", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_modular_hle_services_and_worker_tls_isolation_unit(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness = r"""
#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"
#include "recomp_host_api.h"

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
    { HLE_GUEST_TLS_BASE, 0x20000ULL },
};
const size_t GUEST_WINDOWS_COUNT = 2;

static uint8_t *g_arena = NULL;
static volatile uint64_t g_worker_tls_seen = 0;

static uint64_t worker_entry(const void *api_ptr, uint64_t *caller_x, uint64_t sp) {
    (void)caller_x;
    (void)sp;
    const RecompHostAPI_v1 *api = (const RecompHostAPI_v1 *)api_ptr;
    uint64_t tls_va = api->get_tpidrro_el0 ? api->get_tpidrro_el0() : 0ULL;
    g_worker_tls_seen = tls_va;
    if (tls_va == 0ULL || tls_va == HLE_GUEST_TLS_BASE) return 1;

    uint8_t *tls = g_arena + tls_va;
    memset(tls, 0, 0x100u);
    uint32_t h0 = 4u, h1 = 8u, sfci = 0x49434653u, cmd = 0u;
    memcpy(tls + 0, &h0, 4);
    memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4);
    memcpy(tls + 24, &cmd, 4);

    uint64_t r[8] = { HLE_HANDLE_ACC, 0, 0, 0, 0, 0, 0, 0 };
    if (hle_svc_dispatch(HLE_SVC_SEND_SYNC_REQUEST, r) != 0ULL) return 2;
    return 0;
}

static hle_guest_fn_t test_lookup(uint64_t pc) {
    return (pc == 0x7200148470ULL) ? worker_entry : NULL;
}

int main(void) {
    uint64_t arena_sz = HLE_GUEST_STACK_BASE + HLE_GUEST_STACK_REGION_SIZE + 0x10000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (arena == MAP_FAILED) return 90;
    for (size_t i = 0; i < GUEST_WINDOWS_COUNT; i++) {
        if (mprotect(arena + GUEST_WINDOWS[i].base, GUEST_WINDOWS[i].size,
                     PROT_READ | PROT_WRITE) != 0) return 91;
    }
    g_arena = arena;
    hle_kernel_init(arena, arena_sz);

    RecompHostAPI_v1 api;
    memset(&api, 0, sizeof(api));
    api.abi_version = RECOMP_HOST_ABI_VERSION_1;
    api.struct_size = sizeof(api);
    api.guest_base = arena;
    api.guest_arena_size = arena_sz;
    api.get_tpidrro_el0 = hle_get_current_tls_va;
    hle_set_thread_runtime(test_lookup, &api);

    if (hle_get_current_tls_va() != HLE_GUEST_TLS_BASE) return 1;

    /* Worker thread IPC uses its own TLS page and does not overwrite main TLS */
    memset(arena + HLE_GUEST_TLS_BASE, 0xA5, 0x100u);
    uint64_t r[8];
    memset(r, 0, sizeof(r));
    r[1] = 0x7200148470ULL;
    r[3] = HLE_GUEST_STACK_BASE + 0x40000ULL;
    r[4] = 28ULL;
    if (hle_svc_dispatch(HLE_SVC_CREATE_THREAD, r) != 0ULL) return 2;
    uint32_t th = (uint32_t)r[1];
    memset(r, 0, sizeof(r));
    r[0] = th;
    if (hle_svc_dispatch(HLE_SVC_START_THREAD, r) != 0ULL) return 3;

    uint32_t wait_handles[1] = { th };
    memcpy(arena + HLE_GUEST_STACK_BASE + 0x1000ULL, wait_handles, 4);
    memset(r, 0, sizeof(r));
    r[1] = HLE_GUEST_STACK_BASE + 0x1000ULL;
    r[2] = 1ULL;
    r[3] = (uint64_t)(-1LL);
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, r) != 0ULL) return 4;

    if (g_worker_tls_seen <= HLE_GUEST_TLS_BASE) return 5;
    for (size_t i = 0; i < 0x100u; i++) {
        if (arena[HLE_GUEST_TLS_BASE + i] != 0xA5u) return 6;
    }
    uint32_t sfco = 0;
    int32_t user_cnt = 0;
    memcpy(&sfco, arena + g_worker_tls_seen + 16u, 4);
    memcpy(&user_cnt, arena + g_worker_tls_seen + 32u, 4);
    if (sfco != 0x4F434653u || user_cnt != 1) return 7;

    /* ITimeZoneService: GetDeviceLocationName(0), GetDeviceLocationNameAndUpdatedTime(6), ToCalendarTimeWithMyRule(101) */
    uint8_t tls[256];
    uint32_t tz_h = 0;
    memset(tls, 0, sizeof(tls));
    uint32_t h0 = 4u, h1 = 8u, sfci = 0x49434653u, c3 = 3u;
    memcpy(tls + 0, &h0, 4); memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4); memcpy(tls + 24, &c3, 4);
    if (hle_ipc_handle_cmif(HLE_HANDLE_TIME, tls, sizeof(tls)) != 0) return 8;
    memcpy(&tz_h, tls + 12, 4);
    if (tz_h != HLE_HANDLE_TIME_TZ) return 9;

    memset(tls, 0, sizeof(tls));
    h1 = 8u; uint32_t c0 = 0u;
    memcpy(tls + 0, &h0, 4); memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4); memcpy(tls + 24, &c0, 4);
    if (hle_ipc_handle_cmif(tz_h, tls, sizeof(tls)) != 0 || memcmp(tls + 32, "UTC", 3) != 0) return 10;

    memset(tls, 0, sizeof(tls));
    uint32_t c6 = 6u;
    memcpy(tls + 0, &h0, 4); memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4); memcpy(tls + 24, &c6, 4);
    if (hle_ipc_handle_cmif(tz_h, tls, sizeof(tls)) != 0 || memcmp(tls + 32, "UTC", 3) != 0) return 11;

    memset(tls, 0, sizeof(tls));
    h1 = 10u; uint32_t c101 = 101u;
    int64_t posix = 1700000000LL; /* 2023-11-14 22:13:20 UTC */
    memcpy(tls + 0, &h0, 4); memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4); memcpy(tls + 24, &c101, 4);
    memcpy(tls + 32, &posix, 8);
    if (hle_ipc_handle_cmif(tz_h, tls, sizeof(tls)) != 0) return 12;
    int16_t yr = 0; int8_t mo = 0, dy = 0, hr = 0, mn = 0, sc = 0;
    memcpy(&yr, tls + 32, 2);
    memcpy(&mo, tls + 34, 1); memcpy(&dy, tls + 35, 1);
    memcpy(&hr, tls + 36, 1); memcpy(&mn, tls + 37, 1); memcpy(&sc, tls + 38, 1);
    if (yr != 2023 || mo != 11 || dy != 14 || hr != 22 || mn != 13 || sc != 20) return 13;

    /* acc:u0 GetLastOpenedUser(4), GetProfile(5) -> IProfile::GetBase(1) -> "Player" */
    memset(tls, 0, sizeof(tls));
    h1 = 8u; uint32_t c4 = 4u;
    memcpy(tls + 0, &h0, 4); memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4); memcpy(tls + 24, &c4, 4);
    if (hle_ipc_handle_cmif(HLE_HANDLE_ACC, tls, sizeof(tls)) != 0) return 14;
    uint64_t uid0 = 0, uid1 = 0;
    memcpy(&uid0, tls + 32, 8); memcpy(&uid1, tls + 40, 8);
    if (uid0 == 0ULL && uid1 == 0ULL) return 15;

    memset(tls, 0, sizeof(tls));
    uint32_t c5 = 5u;
    memcpy(tls + 0, &h0, 4); memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4); memcpy(tls + 24, &c5, 4);
    if (hle_ipc_handle_cmif(HLE_HANDLE_ACC, tls, sizeof(tls)) != 0) return 16;
    uint32_t prof_h = 0;
    memcpy(&prof_h, tls + 12, 4);
    if (prof_h != HLE_HANDLE_ACC_PROFILE) return 17;

    memset(tls, 0, sizeof(tls));
    uint32_t c1 = 1u;
    memcpy(tls + 0, &h0, 4); memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4); memcpy(tls + 24, &c1, 4);
    if (hle_ipc_handle_cmif(prof_h, tls, sizeof(tls)) != 0) return 18;
    if (memcmp(tls + 32 + 24, "Player", 6) != 0) return 19;

    /* fsp-srv GetGlobalAccessLogMode(1005) and GetProgramIndexForAccessLog(1011) */
    memset(tls, 0, sizeof(tls));
    uint32_t c1005 = 1005u;
    memcpy(tls + 0, &h0, 4); memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4); memcpy(tls + 24, &c1005, 4);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0) return 20;

    memset(tls, 0, sizeof(tls));
    uint32_t c1011 = 1011u;
    memcpy(tls + 0, &h0, 4); memcpy(tls + 4, &h1, 4);
    memcpy(tls + 16, &sfci, 4); memcpy(tls + 24, &c1011, 4);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0) return 21;

    hle_threads_shutdown();
    munmap(arena, arena_sz);
    printf("MODULAR_HLE_TLS_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_mod.c"
            bin_file = tdp / "test_mod"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("MODULAR_HLE_TLS_OK", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_dynamic_aslr_memory_and_horizon_svcs_unit(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness = r"""
#define _DEFAULT_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"

typedef struct {
    uint64_t addr_va;
    volatile int entering;
    uint64_t out_rc;
} WaitAddrArg;

static void *wait_addr_thread(void *p) {
    WaitAddrArg *a = (WaitAddrArg *)p;
    __atomic_store_n(&a->entering, 1, __ATOMIC_RELEASE);
    uint64_t r[8] = { a->addr_va, 2ULL, 1ULL, (uint64_t)-1LL };
    a->out_rc = hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r);
    return NULL;
}

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
};
const size_t GUEST_WINDOWS_COUNT = 1;

int main(void) {
    uint64_t arena_sz = HLE_GUEST_STACK_BASE + HLE_GUEST_STACK_REGION_SIZE + 0x10000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (arena == MAP_FAILED) return 90;
    if (mprotect(arena + HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE,
                 PROT_READ | PROT_WRITE) != 0) return 91;
    hle_kernel_init(arena, arena_sz);

    uint64_t aslr_va = 0x10000000ULL; /* inside PROT_NONE ASLR window, outside GUEST_WINDOWS */
    uint64_t qinfo = HLE_GUEST_STACK_BASE + 0x4000ULL;
    uint64_t r[8];

    /* 1. MapSharedMemory TimeSharedMemory into dynamic ASLR page & verify slot 0 + slot 1 */
    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_TIME_SHM; r[1] = aslr_va; r[2] = 0x1000ULL; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_SHARED_MEMORY, r) != 0ULL) return 1;

    uint64_t steady0 = 0, steady1 = 0;
    int64_t mult = 0;
    memcpy(&steady0, arena + aslr_va + 0x008u, 8);
    memcpy(&steady1, arena + aslr_va + 0x020u, 8);
    memcpy(&mult, arena + aslr_va + 0x0E0u, 8);
    if (steady0 != 3600ULL * 1000000000ULL || steady1 != steady0 || mult != 1LL) return 2;

    uint32_t st = 0; uint64_t qsz = 0;
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = aslr_va;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 3;
    memcpy(&qsz, arena + qinfo + 8, 8);
    memcpy(&st, arena + qinfo + 16, 4);
    if (st != 6u || qsz != 0x1000ULL) return 4;

    /* UnmapSharedMemory restores Free state */
    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_TIME_SHM; r[1] = aslr_va; r[2] = 0x1000ULL;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_SHARED_MEMORY, r) != 0ULL) return 5;
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = aslr_va;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 6;
    memcpy(&st, arena + qinfo + 16, 4);
    if (st != 0u) return 7;

    /* 2. MapPhysicalMemory & UnmapPhysicalMemory */
    uint64_t phys_va = 0x12000000ULL;
    memset(r, 0, sizeof(r));
    r[0] = phys_va; r[1] = 0x2000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_PHYSICAL_MEMORY, r) != 0ULL) return 8;
    volatile uint32_t *p = (volatile uint32_t *)(arena + phys_va);
    *p = 0xDEADBEEFu;
    if (*p != 0xDEADBEEFu) return 9;
    memset(r, 0, sizeof(r));
    r[0] = phys_va; r[1] = 0x2000ULL;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_PHYSICAL_MEMORY, r) != 0ULL) return 10;

    /* 3. CreateTransferMemory, MapTransferMemory, UnmapTransferMemory, GetSystemTick, GetProcessId */
    uint64_t tmem_src_va = HLE_GUEST_STACK_BASE + 0x10000ULL;
    uint64_t tmem_dst_va = 0x14000000ULL;
    uint64_t tmem_sz = 0x10000ULL;
    uint32_t tmem_magic = 0x544D454Du;
    memcpy(arena + tmem_src_va, &tmem_magic, 4);
    memset(r, 0, sizeof(r));
    r[1] = tmem_src_va; r[2] = tmem_sz; r[3] = 3ULL;
    if (hle_svc_dispatch(HLE_SVC_CREATE_TRANSFER_MEMORY, r) != 0ULL || r[1] < 0x3001ULL) return 11;
    uint32_t tmem_h = (uint32_t)r[1];

    memset(r, 0, sizeof(r));
    r[0] = tmem_h; r[1] = tmem_dst_va; r[2] = tmem_sz; r[3] = 3ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_TRANSFER_MEMORY, r) != 0ULL) return 23;
    uint32_t tmem_got = 0;
    memcpy(&tmem_got, arena + tmem_dst_va, 4);
    if (tmem_got != tmem_magic) return 24;
    uint32_t tmem_w = 0xCAFEBABEu;
    memcpy(arena + tmem_dst_va + 4, &tmem_w, 4);
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = tmem_dst_va;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 25;
    memcpy(&st, arena + qinfo + 16, 4);
    if (st != 6u) return 26;
    memset(r, 0, sizeof(r));
    r[0] = tmem_h; r[1] = tmem_dst_va; r[2] = tmem_sz;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_TRANSFER_MEMORY, r) != 0ULL) return 27;
    uint32_t tmem_back = 0;
    memcpy(&tmem_back, arena + tmem_src_va + 4, 4);
    if (tmem_back != tmem_w) return 28;
    memset(r, 0, sizeof(r));
    r[0] = qinfo; r[2] = tmem_dst_va;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 29;
    memcpy(&st, arena + qinfo + 16, 4);
    if (st != 0u) return 30;
    memset(r, 0, sizeof(r)); r[0] = tmem_h;
    (void)hle_svc_dispatch(HLE_SVC_CLOSE_HANDLE, r);

    memset(r, 0, sizeof(r));
    uint64_t tick1 = hle_svc_dispatch(HLE_SVC_GET_SYSTEM_TICK, r);
    if (tick1 == 0ULL) return 12;

    memset(r, 0, sizeof(r));
    r[1] = HLE_HANDLE_PROCESS;
    if (hle_svc_dispatch(HLE_SVC_GET_PROCESS_ID, r) != 0ULL || r[1] != 0x50ULL) return 13;

    /* 4. SendSyncRequestWithUserBuffer */
    uint64_t ubuf_va = HLE_GUEST_STACK_BASE + 0x20000ULL;
    uint8_t *ubuf = arena + ubuf_va;
    memset(ubuf, 0, 0x100u);
    uint32_t h0 = 4u, h1 = 8u, sfci = 0x49434653u, cmd0 = 0u;
    memcpy(ubuf + 0, &h0, 4); memcpy(ubuf + 4, &h1, 4);
    memcpy(ubuf + 16, &sfci, 4); memcpy(ubuf + 24, &cmd0, 4);
    memset(r, 0, sizeof(r));
    r[0] = ubuf_va; r[1] = 0x100ULL; r[2] = HLE_HANDLE_ACC;
    if (hle_svc_dispatch(HLE_SVC_SEND_SYNC_REQUEST_USER_BUF, r) != 0ULL) return 14;
    uint32_t sfco = 0; int32_t ucnt = 0;
    memcpy(&sfco, ubuf + 16, 4); memcpy(&ucnt, ubuf + 32, 4);
    if (sfco != 0x4F434653u || ucnt != 1) return 15;

    /* 5. CreateEvent paired write/read handles + WaitSync + ResetSignal + CloseHandle */
    memset(r, 0, sizeof(r));
    if (hle_svc_dispatch(HLE_SVC_CREATE_EVENT, r) != 0ULL) return 16;
    uint32_t wh = (uint32_t)r[1], rh = (uint32_t)r[2];
    if (wh < 0x4001u || rh == wh) return 17;

    uint64_t hlist_va = HLE_GUEST_STACK_BASE + 0x5000ULL;
    memcpy(arena + hlist_va, &rh, 4);
    memset(r, 0, sizeof(r)); r[1] = hlist_va; r[2] = 1ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, r) != 0xEA01ULL) return 18;

    memset(r, 0, sizeof(r)); r[0] = wh;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_EVENT, r) != 0ULL) return 19;
    memset(r, 0, sizeof(r)); r[1] = hlist_va; r[2] = 1ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, r) != 0ULL) return 20;

    memset(r, 0, sizeof(r)); r[0] = rh;
    if (hle_svc_dispatch(HLE_SVC_RESET_SIGNAL, r) != 0ULL) return 21;
    memset(r, 0, sizeof(r)); r[1] = hlist_va; r[2] = 1ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, r) != 0xEA01ULL) return 22;

    memset(r, 0, sizeof(r)); r[0] = wh; (void)hle_svc_dispatch(HLE_SVC_CLOSE_HANDLE, r);
    memset(r, 0, sizeof(r)); r[0] = rh; (void)hle_svc_dispatch(HLE_SVC_CLOSE_HANDLE, r);

    /* 6. HID SHM map self-copy fix + single Handheld npad[8] active (npad[0] disconnected) */
    uint64_t hid_va = 0x15000000ULL;
    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_HID_SHM; r[1] = hid_va; r[2] = HLE_HID_SHMEM_SIZE; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_SHARED_MEMORY, r) != 0ULL) return 31;
    uint32_t style0 = 0, style8 = 0;
    memcpy(&style0, arena + hid_va + 0x9A00u, 4);
    memcpy(&style8, arena + hid_va + 0x9A00u + 8u * 0x5000u, 4);
    if (style0 != 0u || style8 != 2u) return 32;
    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_HID_SHM; r[1] = hid_va; r[2] = HLE_HID_SHMEM_SIZE;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_SHARED_MEMORY, r) != 0ULL) return 33;

    /* 7. WaitForAddress (0x34) & SignalToAddress (0x35) */
    uint64_t arb_va = HLE_GUEST_STACK_BASE + 0x6000ULL;
    int32_t *arb_p = (int32_t *)(arena + arb_va);
    *arb_p = 5;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 0ULL; r[2] = 5ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xFA01ULL) return 34;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 1ULL; r[2] = 5ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xFA01ULL || *arb_p != 5) return 35;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 1ULL; r[2] = 10ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xEA01ULL || *arb_p != 4) return 36;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 2ULL; r[2] = 3ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xFA01ULL) return 37;
    memset(r, 0, sizeof(r)); r[0] = arb_va + 2ULL; r[1] = 2ULL; r[2] = 4ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xE601ULL) return 38;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 9ULL; r[2] = 4ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xE401ULL) return 39;

    /* Timed wait returns 0xEA01 */
    *arb_p = 0;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 0ULL; r[2] = 1ULL; r[3] = 2000000ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xEA01ULL) return 40;

    *arb_p = 1;
    WaitAddrArg wa = { arb_va, 0, 999ULL };
    pthread_t wt;
    if (pthread_create(&wt, NULL, wait_addr_thread, &wa) != 0) return 41;
    while (!__atomic_load_n(&wa.entering, __ATOMIC_ACQUIRE)) {
        uint64_t sr[8] = { 1000000ULL };
        (void)hle_svc_dispatch(HLE_SVC_SLEEP_THREAD, sr);
    }
    {
        uint64_t sr[8] = { 10000000ULL };
        (void)hle_svc_dispatch(HLE_SVC_SLEEP_THREAD, sr);
    }
    memset(r, 0, sizeof(r));
    r[0] = arb_va; r[1] = 2ULL; r[2] = 1ULL; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_TO_ADDRESS, r) != 0ULL || *arb_p != 0) return 42;
    pthread_join(wt, NULL);
    if (wa.out_rc != 0ULL) return 43;

    munmap(arena, arena_sz);
    printf("DYNAMIC_ASLR_SVC_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_aslr.c"
            bin_file = tdp / "test_aslr"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("DYNAMIC_ASLR_SVC_OK", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_hipc_buffers_vi_binder_and_nvdrv_unit(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness = r"""
#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void put_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }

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

static size_t build_parcel(uint8_t *dst, const char *iface, const uint32_t *args, size_t nargs) {
    memset(dst, 0, 256);
    size_t tok_len = strlen(iface);
    size_t pos = 16;
    put_u32(dst + pos, 0x100u); pos += 4;
    put_u32(dst + pos, (uint32_t)tok_len); pos += 4;
    for (size_t i = 0; i < tok_len; i++) {
        dst[pos + i * 2] = (uint8_t)iface[i];
        dst[pos + i * 2 + 1] = 0;
    }
    pos += (((tok_len + 1u) * 2u) + 3u) & ~3u;
    for (size_t i = 0; i < nargs; i++) {
        put_u32(dst + pos, args[i]);
        pos += 4;
    }
    uint32_t data_sz = (uint32_t)(pos - 16u);
    put_u32(dst + 0, data_sz);
    put_u32(dst + 4, 16u);
    put_u32(dst + 8, 0u);
    put_u32(dst + 12, 16u + data_sz);
    return pos;
}

static int g_gpu_submits = 0;
static int g_gpu_presents = 0;
static int fake_submit(const void *b, size_t s) { (void)b; (void)s; g_gpu_submits++; return 0; }
static int fake_present(uint32_t idx) { (void)idx; g_gpu_presents++; return 0; }

int main(void) {
    const uint64_t arena_sz = HLE_GUEST_STACK_BASE + 0x100000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 1;

    hle_kernel_init(arena, arena_sz);
    hle_set_gpu_hooks(fake_submit, fake_present);

    uint64_t r[8] = {0};
    r[0] = HLE_GUEST_STACK_BASE;
    r[1] = 0x20000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_PHYSICAL_MEMORY, r) != 0ULL) return 2;

    uint64_t in_va = HLE_GUEST_STACK_BASE + 0x1000ULL;
    uint64_t out_va = HLE_GUEST_STACK_BASE + 0x2000ULL;
    uint64_t pb_va = HLE_GUEST_STACK_BASE + 0x3000ULL;
    uint8_t *in_p = arena + in_va;
    uint8_t *out_p = arena + out_va;
    uint8_t tls[256];

    /* 1. vi:m (cmd=2) -> HLE_HANDLE_VI_DISPLAY + sub-interfaces */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI, tls, sizeof(tls)) != 0) return 3;
    if (get_u32(tls + 12) != HLE_HANDLE_VI_DISPLAY) return 4;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 100u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_DISPLAY, tls, sizeof(tls)) != 0) return 5;
    if (get_u32(tls + 12) != HLE_HANDLE_VI_BINDER) return 6;

    /* 2. OpenLayer (cmd=2020) writes 0x3C NativeWindow parcel with B descriptor */
    memset(tls, 0, sizeof(tls));
    memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 24)); /* nb = 1 */
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 2020u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_DISPLAY, tls, sizeof(tls)) != 0) return 7;
    if (get_u64(tls + 32) != 0x3CULL) return 8;
    if (get_u32(out_p + 0) != 0x28u || memcmp(out_p + 0x28, "dispdrv", 8) != 0) return 9;

    /* 3. IHOSBinderDriver CONNECT (code=10), QUERY (code=9), DEQUEUE (code=3), QUEUE (code=7) */
    uint32_t c_args[3] = { 0u, 2u, 0u };
    size_t p_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", c_args, 3u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x200);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); /* na=1, nb=1 */
    put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, p_len);
    encode_ab(tls + 20, out_va, 0x200ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 10u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 10;
    if (get_u32(out_p + 16) != 1280u || get_u32(out_p + 20) != 720u || get_u32(out_p + 32) != 0u) return 11;

    uint32_t q_what = 0u; /* Width */
    size_t qp_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", &q_what, 1u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x200);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, qp_len); encode_ab(tls + 20, out_va, 0x200ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 9u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 22;
    if (get_u32(out_p + 16) != 1280u || get_u32(out_p + 20) != 0u) return 23;

    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x200);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, p_len); encode_ab(tls + 20, out_va, 0x200ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 3u); /* DEQUEUE_BUFFER */
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 24;
    if (get_u32(out_p + 16) != 0u || get_u32(out_p + 20) != 1u) return 25;

    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x200);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, p_len);
    encode_ab(tls + 20, out_va, 0x200ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 7u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 12;
    if (g_gpu_presents != 1) return 13;

    /* 4. IHOSBinderDriver GetNativeHandle (cmd=2) -> HLE_HANDLE_VI_BUFFER_EVENT */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 14;
    if (get_u32(tls + 12) != HLE_HANDLE_VI_BUFFER_EVENT) return 15;

    /* 5. nvdrv Open + nvhost-ctrl-gpu GET_CHARACTERISTICS via Ioctl */
    const char *dev_path = "/dev/nvhost-ctrl-gpu";
    memcpy(in_p, dev_path, strlen(dev_path) + 1u);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, strlen(dev_path) + 1u);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return 16;
    uint32_t gpu_ctrl_fd = get_u32(tls + 32);
    if (gpu_ctrl_fd == 0u || get_u32(tls + 36) != 0u) return 17;

    memset(in_p, 0, 0xC0); memset(out_p, 0, 0xC0);
    put_u64(in_p + 0, 0xA0ULL);
    uint32_t get_chars_ioctl = (3u << 30) | (0xB0u << 16) | (0x47u << 8) | 0x05u;
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, 0xB0ULL);
    encode_ab(tls + 20, out_va, 0xB0ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 1u);
    put_u32(tls + 48, gpu_ctrl_fd); put_u32(tls + 52, get_chars_ioctl);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return 18;
    if (get_u32(tls + 32) != 0u || get_u32(out_p + 16) != 0x120u || get_u32(out_p + 20) != 0xBu) return 19;

    /* 5b. nvmap CREATE/ALLOC/PARAM, nvhost-as-gpu ALLOC_SPACE/GET_VA_REGIONS, nvhost-gpu ALLOC_GPFIFO_EX2 */
    const char *nvmap_dev = "/dev/nvmap";
    memcpy(in_p, nvmap_dev, strlen(nvmap_dev) + 1u);
    memset(tls, 0, sizeof(tls)); put_u32(tls + 0, 4u | (1u << 20)); put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, strlen(nvmap_dev) + 1u);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return 26;
    uint32_t nvmap_fd = get_u32(tls + 32);

    memset(in_p, 0, 64); memset(out_p, 0, 64); put_u32(in_p + 0, 0x2000u);
    uint32_t nvm_create = (3u << 30) | (8u << 16) | (0x01u << 8) | 0x01u;
    memset(tls, 0, sizeof(tls)); put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, 8ULL); encode_ab(tls + 20, out_va, 8ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 1u);
    put_u32(tls + 48, nvmap_fd); put_u32(tls + 52, nvm_create);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 27;
    uint32_t nvm_h = get_u32(out_p + 4);
    if (nvm_h == 0u) return 28;

    const char *as_dev = "/dev/nvhost-as-gpu";
    memcpy(in_p, as_dev, strlen(as_dev) + 1u);
    memset(tls, 0, sizeof(tls)); put_u32(tls + 0, 4u | (1u << 20)); put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, strlen(as_dev) + 1u);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return 29;
    uint32_t as_fd = get_u32(tls + 32);

    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 4u); put_u32(in_p + 4, 0x1000u);
    uint32_t as_alloc = (3u << 30) | (24u << 16) | (0x41u << 8) | 0x02u;
    memset(tls, 0, sizeof(tls)); put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, 24ULL); encode_ab(tls + 20, out_va, 24ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 1u);
    put_u32(tls + 48, as_fd); put_u32(tls + 52, as_alloc);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 30;
    if (get_u64(out_p + 16) < 0x100000000ULL) return 31;

    const char *gpu_dev = "/dev/nvhost-gpu";
    memcpy(in_p, gpu_dev, strlen(gpu_dev) + 1u);
    memset(tls, 0, sizeof(tls)); put_u32(tls + 0, 4u | (1u << 20)); put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, strlen(gpu_dev) + 1u);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return 32;
    uint32_t gpu_fd = get_u32(tls + 32);

    memset(in_p, 0, 64); memset(out_p, 0, 64);
    uint32_t alloc_gpfifo = (3u << 30) | (28u << 16) | (0x48u << 8) | 0x1Au;
    memset(tls, 0, sizeof(tls)); put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, 28ULL); encode_ab(tls + 20, out_va, 28ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 1u);
    put_u32(tls + 48, gpu_fd); put_u32(tls + 52, alloc_gpfifo);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 33;
    if (get_u32(out_p + 12) == 0u) return 34;

    /* 6. Legacy inline nvdrv cmd=1 pushbuffer submit fallback still works */
    memset(arena + pb_va, 0, 16);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 12u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 1u);
    put_u64(tls + 32, pb_va); put_u64(tls + 40, 16ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return 20;
    if (get_u32(tls + 32) != 0u || g_gpu_submits != 1) return 21;

    munmap(arena, (size_t)arena_sz);
    printf("HIPC_VI_NVDRV_UNIT_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_vi_nv.c"
            bin_file = tdp / "test_vi_nv"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("HIPC_VI_NVDRV_UNIT_OK", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_pl_shared_font_and_nfp_user_unit(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness = r"""
#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }

static uint32_t get_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static void encode_b(uint8_t *d, uint64_t addr, uint64_t size) {
    uint32_t d0 = (uint32_t)(size & 0xFFFFFFFFu);
    uint32_t d1 = (uint32_t)(addr & 0xFFFFFFFFu);
    uint32_t d2 = (uint32_t)((((addr >> 32) & 0xFu) << 28) |
                             (((size >> 32) & 0xFu) << 24) |
                             (((addr >> 36) & 0x3FFFFFu) << 2));
    put_u32(d + 0, d0);
    put_u32(d + 4, d1);
    put_u32(d + 8, d2);
}

static void encode_c(uint8_t *d, uint64_t addr, uint64_t size) {
    uint32_t d0 = (uint32_t)(addr & 0xFFFFFFFFu);
    uint32_t d1 = (uint32_t)(((addr >> 32) & 0xFFFFu) | ((size & 0xFFFFu) << 16));
    put_u32(d + 0, d0);
    put_u32(d + 4, d1);
}

int main(void) {
    const uint64_t shm_va = HLE_GUEST_ASLR_BASE + 0x1000000ULL;
    const uint64_t scratch_va = HLE_GUEST_STACK_BASE;
    const uint64_t arena_sz = HLE_GUEST_STACK_BASE + 0x100000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 1;

    hle_kernel_init(arena, arena_sz);

    uint64_t r[8] = {0};
    r[0] = scratch_va;
    r[1] = 0x10000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_PHYSICAL_MEMORY, r) != 0ULL) return 2;

    uint8_t tls[256];

    /* 1. pl:u RequestLoad (0), GetLoadState (1), GetSize (2), GetOffset (3), GetHandle (4) */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_PL, tls, sizeof(tls)) != 0) return 3;
    if (get_u32(tls + 16) != 0x4F434653u || get_u64(tls + 24) != 0ULL) return 4;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 1u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_PL, tls, sizeof(tls)) != 0) return 5;
    if (get_u64(tls + 24) != 0ULL || get_u32(tls + 32) != 1u) return 6;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_PL, tls, sizeof(tls)) != 0) return 7;
    if (get_u64(tls + 24) != 0ULL || get_u32(tls + 32) != HLE_PL_FONT_SIZE) return 8;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 3u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_PL, tls, sizeof(tls)) != 0) return 9;
    if (get_u64(tls + 24) != 0ULL || get_u32(tls + 32) != 0u) return 10;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 4u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_PL, tls, sizeof(tls)) != 0) return 11;
    uint32_t pl_shm_h = get_u32(tls + 12);
    if (pl_shm_h != HLE_HANDLE_PL_SHM || get_u64(tls + 24) != 0ULL) return 12;

    /* 2. svcMapSharedMemory 17 MiB (0x1100000) for HLE_HANDLE_PL_SHM + verify seeded sfnt */
    memset(r, 0, sizeof(r));
    r[0] = pl_shm_h;
    r[1] = shm_va;
    r[2] = HLE_PL_SHMEM_SIZE;
    r[3] = 1u; /* PROT_READ */
    if (hle_svc_dispatch(HLE_SVC_MAP_SHARED_MEMORY, r) != 0ULL) return 13;
    if (!hle_is_guest_range_mapped(shm_va, HLE_PL_SHMEM_SIZE)) return 14;
    const uint8_t *font = arena + shm_va;
    if (get_be32(font + 0) != 0x00010000u) return 15;
    uint16_t num_tables = (uint16_t)(((uint16_t)font[4] << 8) | font[5]);
    if (num_tables != 9u) return 16;
    uint32_t whole_sum = 0u;
    for (size_t off = 0u; off < 368u; off += 4u) {
        whole_sum += get_be32(font + off);
    }
    if (whole_sum != 0xB1B0AFBAu) return 17;

    /* 3. GetSharedFontInOrderOfPriority (cmd=5) via B buffers */
    uint64_t types_va = scratch_va + 0x1000ULL;
    uint64_t offs_va  = scratch_va + 0x2000ULL;
    uint64_t sizes_va = scratch_va + 0x3000ULL;
    memset(arena + types_va, 0xAA, 64);
    memset(arena + offs_va, 0xAA, 64);
    memset(arena + sizes_va, 0xAA, 64);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (3u << 24));
    put_u32(tls + 4, 10u);
    encode_b(tls + 8, types_va, 24ULL);
    encode_b(tls + 20, offs_va, 24ULL);
    encode_b(tls + 32, sizes_va, 24ULL);
    put_u32(tls + 48, 0x49434653u); put_u32(tls + 56, 5u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_PL, tls, sizeof(tls)) != 0) return 18;
    if (get_u64(tls + 24) != 0ULL || tls[32] != 1u || get_u32(tls + 36) != 1u) return 19;
    if (get_u32(arena + types_va) != 0u || get_u32(arena + offs_va) != 0u ||
        get_u32(arena + sizes_va) != HLE_PL_FONT_SIZE) return 20;

    /* 4. GetSharedFontInOrderOfPriority (cmd=5) via C buffers */
    memset(arena + types_va, 0x55, 64);
    memset(arena + offs_va, 0x55, 64);
    memset(arena + sizes_va, 0x55, 64);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u);
    put_u32(tls + 4, 10u | (5u << 10)); /* cmode=5 -> 3 C descriptors at offset 48 (desc_end 8 + raw_words 10 * 4) */
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 5u);
    encode_c(tls + 48, types_va, 24ULL);
    encode_c(tls + 56, offs_va, 24ULL);
    encode_c(tls + 64, sizes_va, 24ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_PL, tls, sizeof(tls)) != 0) return 21;
    if (get_u64(tls + 24) != 0ULL || tls[32] != 1u || get_u32(tls + 36) != 1u) return 22;
    if (get_u32(arena + types_va) != 0u || get_u32(arena + offs_va) != 0u ||
        get_u32(arena + sizes_va) != HLE_PL_FONT_SIZE) return 23;

    memset(r, 0, sizeof(r));
    r[0] = pl_shm_h; r[1] = shm_va; r[2] = HLE_PL_SHMEM_SIZE;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_SHARED_MEMORY, r) != 0ULL) return 24;

    /* 5. CMIF sm:GetService("nfp:user") -> HLE_HANDLE_NFP -> CreateUserInterface -> HLE_HANDLE_NFP_USER */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 1u);
    memcpy(tls + 32, "nfp:user", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 25;
    uint32_t nfp_h = get_u32(tls + 12);
    if (nfp_h != HLE_HANDLE_NFP || get_u64(tls + 24) != 0ULL) return 26;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(nfp_h, tls, sizeof(tls)) != 0) return 27;
    uint32_t nfp_user_h = get_u32(tls + 12);
    if (nfp_user_h != HLE_HANDLE_NFP_USER || get_u64(tls + 24) != 0ULL) return 28;

    /* 6. IUser commands: Initialize (0), GetState (19), ListDevices (2), GetDeviceState (20), AttachAvailabilityChangeEvent (23), Finalize (1) */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 12u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(nfp_user_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 29;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 19u);
    if (hle_ipc_handle_cmif(nfp_user_h, tls, sizeof(tls)) != 0) return 30;
    if (get_u64(tls + 24) != 0ULL || get_u32(tls + 32) != 1u) return 31;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 2u);
    if (hle_ipc_handle_cmif(nfp_user_h, tls, sizeof(tls)) != 0) return 32;
    if (get_u64(tls + 24) != 0ULL || get_u32(tls + 32) != 0u) return 33;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 23u);
    if (hle_ipc_handle_cmif(nfp_user_h, tls, sizeof(tls)) != 0) return 34;
    uint32_t nfp_ev = get_u32(tls + 12);
    if (nfp_ev != HLE_HANDLE_NFP_EVENT || get_u64(tls + 24) != 0ULL) return 35;

    /* Event starts unsignaled, then signals and clears cleanly via SVCs */
    uint64_t handles_va = scratch_va + 0x4000ULL;
    put_u32(arena + handles_va, nfp_ev);
    memset(r, 0, sizeof(r));
    r[1] = handles_va; r[2] = 1u; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, r) != 0xEA01ULL) return 36;
    memset(r, 0, sizeof(r));
    r[0] = nfp_ev;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_EVENT, r) != 0ULL) return 37;
    memset(r, 0, sizeof(r));
    r[1] = handles_va; r[2] = 1u; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, r) != 0ULL || r[1] != 0ULL) return 38;
    memset(r, 0, sizeof(r));
    r[0] = nfp_ev;
    if (hle_svc_dispatch(HLE_SVC_CLEAR_EVENT, r) != 0ULL) return 39;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 1u);
    if (hle_ipc_handle_cmif(nfp_user_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 40;

    /* 7. nfp:user Domain mode: ConvertCurrentObjectToDomain -> CreateUserInterface -> GetState */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 5u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(nfp_h, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 1u) return 41;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 12u);
    tls[16] = 1u; put_u32(tls + 20, 1u);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    if (hle_ipc_handle_cmif(nfp_h, tls, sizeof(tls)) != 0 || get_u32(tls + 16) != 1u) return 42;
    uint32_t dom_user_obj = get_u32(tls + 48);
    if (dom_user_obj != 2u) return 43;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 12u);
    tls[16] = 1u; put_u32(tls + 20, dom_user_obj);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 19u);
    if (hle_ipc_handle_cmif(nfp_h, tls, sizeof(tls)) != 0) return 44;
    if (get_u64(tls + 40) != 0ULL || get_u32(tls + 48) != 1u) return 45;

    munmap(arena, (size_t)arena_sz);
    printf("PL_NFP_UNIT_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_pl_nfp.c"
            bin_file = tdp / "test_pl_nfp"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            env = dict(os.environ, RECOMPDECK_SHARED_FONT_PATH="none")
            out = subprocess.check_output([str(bin_file)], env=env, text=True).strip()
            self.assertIn("PL_NFP_UNIT_OK", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_pl_shared_font_loads_real_ttf_and_steamos_system_font(self):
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

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }

static void encode_b(uint8_t *d, uint64_t addr, uint64_t size) {
    uint32_t d0 = (uint32_t)(size & 0xFFFFFFFFu);
    uint32_t d1 = (uint32_t)(addr & 0xFFFFFFFFu);
    uint32_t d2 = (uint32_t)((((addr >> 32) & 0xFu) << 28) |
                             (((size >> 32) & 0xFu) << 24) |
                             (((addr >> 36) & 0x3FFFFFu) << 2));
    put_u32(d + 0, d0);
    put_u32(d + 4, d1);
    put_u32(d + 8, d2);
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    uint32_t expected_sz = (uint32_t)strtoul(argv[1], NULL, 10);
    const uint64_t shm_va = HLE_GUEST_ASLR_BASE + 0x1000000ULL;
    const uint64_t scratch_va = HLE_GUEST_STACK_BASE;
    const uint64_t arena_sz = HLE_GUEST_STACK_BASE + 0x100000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 2;

    hle_kernel_init(arena, arena_sz);

    uint64_t r[8] = {0};
    r[0] = scratch_va;
    r[1] = 0x10000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_PHYSICAL_MEMORY, r) != 0ULL) return 3;

    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 2u); /* GetSize */
    if (hle_ipc_handle_cmif(HLE_HANDLE_PL, tls, sizeof(tls)) != 0) return 4;
    if (get_u64(tls + 24) != 0ULL || get_u32(tls + 32) != expected_sz) return 5;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 4u); /* GetSharedMemoryNativeHandle */
    if (hle_ipc_handle_cmif(HLE_HANDLE_PL, tls, sizeof(tls)) != 0) return 6;
    uint32_t pl_shm_h = get_u32(tls + 12);
    if (pl_shm_h != HLE_HANDLE_PL_SHM) return 7;

    memset(r, 0, sizeof(r));
    r[0] = pl_shm_h; r[1] = shm_va; r[2] = HLE_PL_SHMEM_SIZE; r[3] = 1u;
    if (hle_svc_dispatch(HLE_SVC_MAP_SHARED_MEMORY, r) != 0ULL) return 8;

    const uint8_t *font = arena + shm_va;
    uint32_t magic = ((uint32_t)font[0] << 24) | ((uint32_t)font[1] << 16) |
                     ((uint32_t)font[2] << 8) | (uint32_t)font[3];
    if (magic != 0x00010000u && magic != 0x74727565u && magic != 0x4F54544Fu) return 9;
    if (argc >= 3 && strcmp(argv[2], "check_custom") == 0) {
        if (font[4] != 0xDE || font[expected_sz - 1u] != 0xAD) return 10;
    }

    uint64_t types_va = scratch_va + 0x1000ULL;
    uint64_t offs_va  = scratch_va + 0x2000ULL;
    uint64_t sizes_va = scratch_va + 0x3000ULL;
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (3u << 24));
    put_u32(tls + 4, 10u);
    encode_b(tls + 8, types_va, 24ULL);
    encode_b(tls + 20, offs_va, 24ULL);
    encode_b(tls + 32, sizes_va, 24ULL);
    put_u32(tls + 48, 0x49434653u); put_u32(tls + 56, 5u); /* GetSharedFontInOrderOfPriority */
    if (hle_ipc_handle_cmif(HLE_HANDLE_PL, tls, sizeof(tls)) != 0) return 11;
    if (get_u64(tls + 24) != 0ULL || get_u32(arena + sizes_va) != expected_sz) return 12;

    memset(r, 0, sizeof(r));
    r[0] = pl_shm_h; r[1] = shm_va; r[2] = HLE_PL_SHMEM_SIZE;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_SHARED_MEMORY, r) != 0ULL) return 13;
    munmap(arena, (size_t)arena_sz);
    printf("PL_TTF_OK:%u\n", expected_sz);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_pl_ttf.c"
            bin_file = tdp / "test_pl_ttf"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)

            # 1. Valid custom TTF overrides system probe and updates size + bytes
            custom_ttf = tdp / "custom.ttf"
            payload = bytearray(b"\x00\x01\x00\x00\xDE" + b"\x11" * (4219 - 6) + b"\xAD")
            custom_ttf.write_bytes(payload)
            out1 = subprocess.check_output(
                [str(bin_file), str(len(payload)), "check_custom"],
                env=dict(os.environ, RECOMPDECK_SHARED_FONT_PATH=str(custom_ttf)),
                text=True,
            ).strip()
            self.assertEqual(out1, f"PL_TTF_OK:{len(payload)}")

            # 2. Invalid/BFTTF magic falls back cleanly to minimal 0x1000 stub sfnt
            bad_ttf = tdp / "bad.bfttf"
            bad_ttf.write_bytes(b"bfttf_encrypted_payload_" + b"\x00" * 64)
            out2 = subprocess.check_output(
                [str(bin_file), str(0x1000)],
                env=dict(os.environ, RECOMPDECK_SHARED_FONT_PATH=str(bad_ttf)),
                text=True,
            ).strip()
            self.assertEqual(out2, f"PL_TTF_OK:{0x1000}")

            # 3. On SteamOS/Linux with installed DejaVuSans.ttf, auto-detect real system font
            sys_ttf = Path("/usr/share/fonts/TTF/DejaVuSans.ttf")
            if sys_ttf.is_file():
                clean_env = {k: v for k, v in os.environ.items() if k != "RECOMPDECK_SHARED_FONT_PATH"}
                out3 = subprocess.check_output(
                    [str(bin_file), str(sys_ttf.stat().st_size)],
                    env=clean_env,
                    text=True,
                ).strip()
                self.assertEqual(out3, f"PL_TTF_OK:{sys_ttf.stat().st_size}")

    def test_lm_logger_packet_decode_unit(self):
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
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_svc_am_reset(void) {}
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}
void hle_nvdrv_reset(void) {}

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void put_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }

static void encode_x(uint8_t *d, uint64_t addr, uint64_t size, uint32_t counter) {
    uint32_t d0 = (uint32_t)(counter & 0x3Fu) |
                  ((uint32_t)((addr >> 36) & 0x7u) << 6) |
                  ((uint32_t)((addr >> 32) & 0xFu) << 12) |
                  ((uint32_t)(size & 0xFFFFu) << 16);
    uint32_t d1 = (uint32_t)(addr & 0xFFFFFFFFu);
    put_u32(d + 0, d0);
    put_u32(d + 4, d1);
}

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

static size_t append_tlv(uint8_t *dst, size_t pos, uint8_t key, const void *data, size_t len) {
    dst[pos++] = key;
    size_t v = len;
    do {
        uint8_t b = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v != 0u) b |= 0x80u;
        dst[pos++] = b;
    } while (v != 0u);
    if (len > 0u) {
        memcpy(dst + pos, data, len);
        pos += len;
    }
    return pos;
}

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

    uint64_t pkt_va = HLE_GUEST_STACK_BASE + 0x10000ULL;
    uint8_t *pkt = arena + pkt_va;
    uint8_t tls[256];

    /* 1. sm:GetService("lm") -> HLE_HANDLE_LM -> OpenLogger (cmd=0) -> HLE_HANDLE_LM_LOGGER */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 1u);
    memcpy(tls + 32, "lm\0\0\0\0\0\0", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 4;
    uint32_t lm_h = get_u32(tls + 12);
    if (lm_h != HLE_HANDLE_LM || get_u64(tls + 24) != 0ULL) return 5;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(lm_h, tls, sizeof(tls)) != 0) return 6;
    uint32_t log_h = get_u32(tls + 12);
    if (log_h != HLE_HANDLE_LM_LOGGER || get_u64(tls + 24) != 0ULL) return 7;

    /* 2. Log via X descriptor (with dummy A={0,0}); includes non-printable byte sanitization */
    memset(pkt, 0, 512);
    put_u64(pkt + 0, 1ULL);
    put_u64(pkt + 8, 0x42ULL);
    pkt[18] = 2u; /* severity = 2 */
    size_t pos = 24u;
    pos = append_tlv(pkt, pos, 6u, "core", 4u);
    pos = append_tlv(pkt, pos, 4u, "boot.cpp", 8u);
    pos = append_tlv(pkt, pos, 5u, "main_init", 9u);
    uint32_t line_no = 42u;
    pos = append_tlv(pkt, pos, 3u, &line_no, 4u);
    const char raw_msg[] = "hello\n\x01world";
    pos = append_tlv(pkt, pos, 2u, raw_msg, sizeof(raw_msg) - 1u);
    put_u32(pkt + 20, (uint32_t)(pos - 24u));

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 16) | (1u << 20)); /* x=1, a=1 */
    put_u32(tls + 4, 8u);
    encode_x(tls + 8, pkt_va, pos, 0u);
    encode_ab(tls + 16, 0ULL, 0ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u); /* Log */
    if (hle_ipc_handle_cmif(log_h, tls, sizeof(tls)) != 0 ||
        get_u32(tls + 16) != 0x4F434653u || get_u64(tls + 24) != 0ULL) return 8;

    /* 3. Log via A descriptor fallback (dummy X={0,0}) */
    memset(pkt, 0, 512);
    put_u64(pkt + 0, 1ULL);
    put_u64(pkt + 8, 7ULL);
    pkt[18] = 1u;
    pos = 24u;
    pos = append_tlv(pkt, pos, 4u, "sys.c", 5u);
    line_no = 99u;
    pos = append_tlv(pkt, pos, 3u, &line_no, 4u);
    pos = append_tlv(pkt, pos, 2u, "fallback_a", 10u);
    put_u32(pkt + 20, (uint32_t)(pos - 24u));

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 16) | (1u << 20));
    put_u32(tls + 4, 8u);
    encode_x(tls + 8, 0ULL, 0ULL, 0u);
    encode_ab(tls + 16, pkt_va, pos);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    if (hle_ipc_handle_cmif(log_h, tls, sizeof(tls)) != 0 ||
        get_u32(tls + 16) != 0x4F434653u || get_u64(tls + 24) != 0ULL) return 9;

    /* 4. Short header-only (24B), truncated/oversized TLV, missing buffer, and SetDestination (cmd=1) */
    memset(pkt, 0, 64);
    put_u64(pkt + 8, 8ULL);
    pkt[18] = 3u;
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 16));
    put_u32(tls + 4, 8u);
    encode_x(tls + 8, pkt_va, 24u, 0u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(log_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 10;

    pkt[24] = 2u; pkt[25] = 0xFFu; pkt[26] = 0xFFu; pkt[27] = 0xFFu; pkt[28] = 0x7Fu;
    put_u32(pkt + 20, 8u);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 16));
    put_u32(tls + 4, 8u);
    encode_x(tls + 8, pkt_va, 32u, 0u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(log_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 11;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(log_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 12;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 9u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 1u); /* SetDestination */
    if (hle_ipc_handle_cmif(log_h, tls, sizeof(tls)) != 0 || get_u64(tls + 24) != 0ULL) return 13;

    munmap(arena, (size_t)arena_sz);
    printf("LM_LOGGER_UNIT_OK\n");
    return 0;
}
"""
        sys_srcs = [
            str(RUNNER_DIR / "src" / "hle_kernel.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_sys.c"),
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_lm_logger.c"
            c_file.write_text(harness, encoding="utf-8")
            if sys.platform == "win32":
                exe_file = tdp / "test_lm_logger.exe"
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
                    *sys_srcs,
                    "-lws2_32", "-o", str(exe_file),
                ]
                subprocess.check_call(cmd)
                res = subprocess.run([str(exe_file)], capture_output=True, text=True, check=True)
            else:
                bin_file = tdp / "test_lm_logger"
                cmd = [
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    f"-I{RUNNER_DIR / 'src'}",
                    str(c_file),
                    *sys_srcs,
                    "-ldl", "-lm", "-o", str(bin_file),
                ]
                subprocess.check_call(cmd)
                res = subprocess.run([str(bin_file)], capture_output=True, text=True, check=True)
            self.assertIn("LM_LOGGER_UNIT_OK", res.stdout)
            self.assertIn("[LM] sev=2 tid=0x42 mod=core boot.cpp:42 main_init(): hello  world", res.stderr)
            self.assertIn("[LM] sev=1 tid=0x7 sys.c:99: fallback_a", res.stderr)
            self.assertNotIn("\x01", res.stderr)

    def test_svc_get_info_user_exception_context_unit(self):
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
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"
#include "hle/hle_services.h"

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, 0x100000ULL },
    { HLE_GUEST_USER_EXC_VA, HLE_GUEST_USER_EXC_SIZE },
    { HLE_GUEST_TLS_BASE, 0x20000ULL },
};
const size_t GUEST_WINDOWS_COUNT = sizeof(GUEST_WINDOWS) / sizeof(GUEST_WINDOWS[0]);

int hle_svc_am_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_svc_am_reset(void) {}
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}
void hle_nvdrv_reset(void) {}

int main(void) {
    if (HLE_GUEST_USER_EXC_VA == 0ULL || (HLE_GUEST_USER_EXC_VA & 0xFFFULL) != 0ULL) return 1;
    if (HLE_GUEST_USER_EXC_VA + HLE_GUEST_USER_EXC_SIZE > HLE_GUEST_TLS_BASE) return 2;

    const uint64_t arena_sz = HLE_GUEST_STACK_BASE + 0x200000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (arena == MAP_FAILED) return 3;

    for (size_t i = 0; i < GUEST_WINDOWS_COUNT; i++) {
        if (mprotect(arena + GUEST_WINDOWS[i].base, (size_t)GUEST_WINDOWS[i].size,
                     PROT_READ | PROT_WRITE) != 0) {
            return 4;
        }
    }
    memset(arena + HLE_GUEST_USER_EXC_VA, 0, (size_t)HLE_GUEST_USER_EXC_SIZE);
    for (size_t i = 0; i < (size_t)HLE_GUEST_USER_EXC_SIZE; i++) {
        if (arena[HLE_GUEST_USER_EXC_VA + i] != 0u) return 5;
    }

    hle_kernel_init(arena, arena_sz);

    uint64_t r[8];
    memset(r, 0, sizeof(r));
    r[0] = HLE_GUEST_STACK_BASE + 0x1000ULL;
    r[1] = 20ULL; /* UserExceptionContextAddress */
    r[2] = 0xFFFF8001ULL;
    r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_GET_INFO, r) != 0ULL || r[0] != 0ULL) return 6;
    if (r[1] == 0ULL || (r[1] & 0xFFFULL) != 0ULL || r[1] != HLE_GUEST_USER_EXC_VA) return 7;

    if (!hle_is_guest_range_mapped(r[1], HLE_GUEST_USER_EXC_SIZE)) return 8;
    if (hle_is_guest_range_mapped(r[1], HLE_GUEST_USER_EXC_SIZE + 1ULL)) return 9;

    /* Simulate SetUserExceptionHandler write at [addr + 0x1C0] */
    uint64_t w0 = 0x1122334455667788ULL;
    uint64_t w1 = 0x99AABBCCDDEEFF00ULL;
    memcpy(arena + r[1] + 0x1C0ULL, &w0, 8);
    memcpy(arena + r[1] + 0x1C8ULL, &w1, 8);
    uint64_t got0 = 0, got1 = 0;
    memcpy(&got0, arena + HLE_GUEST_USER_EXC_VA + 0x1C0ULL, 8);
    memcpy(&got1, arena + HLE_GUEST_USER_EXC_VA + 0x1C8ULL, 8);
    if (got0 != w0 || got1 != w1) return 10;

    uint64_t qinfo = HLE_GUEST_STACK_BASE + 0x2000ULL;
    uint64_t qbase = 0, qsize = 0;
    uint32_t qstate = 0, qperm = 0;

    /* Query exact base and interior offset +0x1C0: both report mapped RW page */
    const uint64_t query_addrs[2] = { HLE_GUEST_USER_EXC_VA, HLE_GUEST_USER_EXC_VA + 0x1C0ULL };
    for (size_t i = 0; i < 2; i++) {
        memset(r, 0, sizeof(r));
        r[0] = qinfo;
        r[2] = query_addrs[i];
        if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL || r[0] != 0ULL) return 11;
        memcpy(&qbase, arena + qinfo + 0, 8);
        memcpy(&qsize, arena + qinfo + 8, 8);
        memcpy(&qstate, arena + qinfo + 16, 4);
        memcpy(&qperm, arena + qinfo + 24, 4);
        if (qbase != HLE_GUEST_USER_EXC_VA || qsize != HLE_GUEST_USER_EXC_SIZE ||
            qstate != 2u || qperm != 3u) {
            return 12;
        }
    }

    /* Compare against HLE_GUEST_TLS_BASE window reporting */
    uint64_t tls_base = 0, tls_size = 0;
    uint32_t tls_state = 0, tls_perm = 0;
    memset(r, 0, sizeof(r));
    r[0] = qinfo;
    r[2] = HLE_GUEST_TLS_BASE;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 13;
    memcpy(&tls_base, arena + qinfo + 0, 8);
    memcpy(&tls_size, arena + qinfo + 8, 8);
    memcpy(&tls_state, arena + qinfo + 16, 4);
    memcpy(&tls_perm, arena + qinfo + 24, 4);
    if (tls_base != HLE_GUEST_TLS_BASE || tls_size != 0x20000ULL ||
        tls_state != qstate || tls_perm != qperm) {
        return 14;
    }

    /* Page immediately preceding HLE_GUEST_USER_EXC_VA remains Free */
    memset(r, 0, sizeof(r));
    r[0] = qinfo;
    r[2] = HLE_GUEST_USER_EXC_VA - 0x1000ULL;
    if (hle_svc_dispatch(HLE_SVC_QUERY_MEMORY, r) != 0ULL) return 15;
    memcpy(&qbase, arena + qinfo + 0, 8);
    memcpy(&qsize, arena + qinfo + 8, 8);
    memcpy(&qstate, arena + qinfo + 16, 4);
    memcpy(&qperm, arena + qinfo + 24, 4);
    if (qbase != HLE_GUEST_USER_EXC_VA - 0x1000ULL || qsize != 0x1000ULL ||
        qstate != 0u || qperm != 0u) {
        return 16;
    }

    munmap(arena, (size_t)arena_sz);
    printf("USER_EXC_CONTEXT_UNIT_OK\n");
    return 0;
}
"""
        srcs = [
            str(RUNNER_DIR / "src" / "hle_kernel.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
            str(RUNNER_DIR / "src" / "hle" / "hle_svc_sys.c"),
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_user_exc_ctx.c"
            c_file.write_text(harness, encoding="utf-8")
            if sys.platform == "win32":
                exe_file = tdp / "test_user_exc_ctx.exe"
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
                    *srcs,
                    "-lws2_32", "-o", str(exe_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(exe_file)], text=True).strip()
            else:
                bin_file = tdp / "test_user_exc_ctx"
                cmd = [
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    f"-I{RUNNER_DIR / 'src'}",
                    str(c_file),
                    *srcs,
                    "-ldl", "-lm", "-o", str(bin_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("USER_EXC_CONTEXT_UNIT_OK", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_aoc_dlc_enumeration_and_bounds_unit(self):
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

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }

static void encode_b(uint8_t *d, uint64_t addr, uint64_t size) {
    uint32_t d0 = (uint32_t)(size & 0xFFFFFFFFu);
    uint32_t d1 = (uint32_t)(addr & 0xFFFFFFFFu);
    uint32_t d2 = (uint32_t)((((addr >> 32) & 0xFu) << 28) |
                             (((size >> 32) & 0xFu) << 24) |
                             (((addr >> 36) & 0x3FFFFFu) << 2));
    put_u32(d + 0, d0);
    put_u32(d + 4, d1);
    put_u32(d + 8, d2);
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    uint32_t expected_count = (uint32_t)strtoul(argv[1], NULL, 10);
    uint64_t expected_base_id = strtoull(argv[2], NULL, 0);

    const uint64_t scratch_va = HLE_GUEST_STACK_BASE;
    const uint64_t arena_sz = HLE_GUEST_STACK_BASE + 0x100000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 2;

    hle_kernel_init(arena, arena_sz);

    uint64_t r[8] = {0};
    r[0] = scratch_va;
    r[1] = 0x10000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_PHYSICAL_MEMORY, r) != 0ULL) return 3;

    uint8_t tls[256];
    /* CountAddOnContent (cmd=2) */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 2u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AOC, tls, sizeof(tls)) != 0) return 4;
    if (get_u64(tls + 24) != 0ULL || get_u32(tls + 32) != expected_count) return 5;

    /* GetAddOnContentBaseId (cmd=4) */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 4u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_AOC, tls, sizeof(tls)) != 0) return 6;
    if (get_u64(tls + 24) != 0ULL || get_u64(tls + 32) != expected_base_id) return 7;

    if (expected_count > 0u) {
        uint64_t list_va = scratch_va + 0x1000ULL;
        /* Full slice: offset=0, count=16, buf=64 bytes */
        memset(arena + list_va, 0xEE, 64);
        memset(tls, 0, sizeof(tls));
        put_u32(tls + 0, 4u | (1u << 24));
        put_u32(tls + 4, 12u);
        encode_b(tls + 8, list_va, 64ULL);
        put_u32(tls + 32, 0x49434653u);
        put_u32(tls + 40, 3u); /* ListAddOnContent */
        put_u32(tls + 48, 0u); /* offset=0 */
        put_u32(tls + 52, 16u); /* count=16 */
        if (hle_ipc_handle_cmif(HLE_HANDLE_AOC, tls, sizeof(tls)) != 0) return 8;
        if (get_u64(tls + 24) != 0ULL || get_u32(tls + 32) != 3u) return 9;
        if (get_u32(arena + list_va + 0) != 1u ||
            get_u32(arena + list_va + 4) != 2u ||
            get_u32(arena + list_va + 8) != 10u) return 10;

        /* Offset slice + buffer-size clamp: offset=1, count=5, buf=4 bytes (1 entry max) */
        memset(arena + list_va, 0xEE, 64);
        memset(tls, 0, sizeof(tls));
        put_u32(tls + 0, 4u | (1u << 24));
        put_u32(tls + 4, 12u);
        encode_b(tls + 8, list_va, 4ULL);
        put_u32(tls + 32, 0x49434653u);
        put_u32(tls + 40, 1u); /* ListAddOnContentByCurrentProcess */
        put_u32(tls + 48, 1u); /* offset=1 */
        put_u32(tls + 52, 5u); /* count=5 */
        if (hle_ipc_handle_cmif(HLE_HANDLE_AOC, tls, sizeof(tls)) != 0) return 11;
        if (get_u64(tls + 24) != 0ULL || get_u32(tls + 32) != 1u) return 12;
        if (get_u32(arena + list_va) != 2u) return 13;

        /* Out-of-bounds offset: offset=99, count=4 -> written=0 */
        memset(tls, 0, sizeof(tls));
        put_u32(tls + 0, 4u | (1u << 24));
        put_u32(tls + 4, 12u);
        encode_b(tls + 8, list_va, 64ULL);
        put_u32(tls + 32, 0x49434653u);
        put_u32(tls + 40, 3u);
        put_u32(tls + 48, 99u);
        put_u32(tls + 52, 4u);
        if (hle_ipc_handle_cmif(HLE_HANDLE_AOC, tls, sizeof(tls)) != 0) return 14;
        if (get_u64(tls + 24) != 0ULL || get_u32(tls + 32) != 0u) return 15;
    }

    munmap(arena, (size_t)arena_sz);
    printf("AOC_DLC_OK:%u\n", expected_count);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_aoc.c"
            bin_file = tdp / "test_aoc"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)

            # 1. Unset RECOMPDECK_DLC_DIR & RECOMPDECK_DATA_DIR -> count=0, default base_id
            clean_env = {
                k: v for k, v in os.environ.items()
                if k not in ("RECOMPDECK_DLC_DIR", "RECOMPDECK_DATA_DIR", "RECOMPDECK_DLC_BASE_ID", "RECOMPDECK_TITLE_ID")
            }
            out1 = subprocess.check_output([str(bin_file), "0", "0x0100000000002000"], env=clean_env, text=True).strip()
            self.assertEqual(out1, "AOC_DLC_OK:0")

            # 2. Populated DLC dir via <RECOMPDECK_DATA_DIR>/dlc fallback + derived base ID
            data_dir = tdp / "data"
            dlc_dir = data_dir / "dlc"
            (dlc_dir / "1").mkdir(parents=True)
            (dlc_dir / "0x2").mkdir()
            (dlc_dir / "01007EF00011E000_dlc_10").write_bytes(b"dlc10")
            (dlc_dir / "ignored_readme.txt").write_text("ignore", encoding="utf-8")
            (dlc_dir / "01007EF00011E000_dlc_1").mkdir()  # duplicate index 1 must deduplicate
            env2 = dict(clean_env, RECOMPDECK_DATA_DIR=str(data_dir), RECOMPDECK_TITLE_ID="01007EF00011E000")
            out2 = subprocess.check_output([str(bin_file), "3", "0x01007EF00011F000"], env=env2, text=True).strip()
            self.assertEqual(out2, "AOC_DLC_OK:3")

            # 3. RECOMPDECK_DLC_DIR + RECOMPDECK_DLC_BASE_ID override
            env3 = dict(clean_env, RECOMPDECK_DLC_DIR=str(dlc_dir), RECOMPDECK_DLC_BASE_ID="0x0100ABCDEF002000")
            out3 = subprocess.check_output([str(bin_file), "3", "0x0100ABCDEF002000"], env=env3, text=True).strip()
            self.assertEqual(out3, "AOC_DLC_OK:3")


