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

    /* 2. TIPC sm::GetServiceHandle for appletOE, nvdrv:a, vi:u, fsp-srv, hid, pl:u */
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
                str(RUNNER_DIR / "src" / "hle_kernel.c"),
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

    /* 4. CommonStateGetter: GetEventHandle (0) copy handle + ReceiveMessage (1) 0x680 + focus (9) + res (60) */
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
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u64(tls + 40) != 0x680ULL) return 16;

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
    if (hle_ipc_handle_cmif(oe_h, tls, sizeof(tls)) != 0 || read_u64(tls + 40) != 0x680ULL) return 22;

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
                str(RUNNER_DIR / "src" / "hle_kernel.c"),
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("OE_EARLY_BOOT_SERVICES_OK", out)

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

    /* GetEventHandle (copy handle @ +12), GetCurrentFocusState (1), ReceiveMessage (0x680) */
    domain_req(tls, csg_obj, 0u);
    if (svc_send_sync(oe_h) != 0 || tls[2] != 2u || tls[3] == 0u || tls[8] != 0x4F434653u) return 9;

    domain_req(tls, csg_obj, 9u);
    if (svc_send_sync(oe_h) != 0 || tls[12] != 1u) return 10;

    domain_req(tls, csg_obj, 1u);
    if (svc_send_sync(oe_h) != 0 || tls[10] != 0x680u) return 11;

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
