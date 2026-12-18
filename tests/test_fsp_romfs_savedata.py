# SPDX-License-Identifier: MIT
import ctypes
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER_DIR = ROOT / "native_runner"
RUNNER_SRC = RUNNER_DIR / "src"

HLE_SRCS = [
    str(RUNNER_SRC / "hle_kernel.c"),
    str(RUNNER_SRC / "hle" / "hle_mem.c"),
    str(RUNNER_SRC / "hle" / "hle_svc_am.c"),
    str(RUNNER_SRC / "hle" / "hle_svc_fs.c"),
    str(RUNNER_SRC / "hle" / "hle_svc_sys.c"),
    str(RUNNER_SRC / "hle" / "hle_svc_vi.c"),
    str(RUNNER_SRC / "hle" / "hle_svc_nvdrv.c"),
    str(RUNNER_SRC / "hle" / "hle_svc_media.c"),
]


def _find_cc():
    return shutil.which("gcc") or shutil.which("cc")


class TestFspRomfsSaveData(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "POSIX / Linux compiler test")
    def test_atomic_save_nested_subdirectories(self) -> None:
        cc = _find_cc()
        if not cc:
            self.skipTest("No C compiler available")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            so_path = tdp / "libatomicsave.so"
            subprocess.run(
                [
                    cc,
                    "-std=c99",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-shared",
                    "-fPIC",
                    str(RUNNER_SRC / "atomic_save.c"),
                    "-o",
                    str(so_path),
                ],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))
            lib.atomic_save_stage.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.atomic_save_stage.restype = ctypes.c_int
            lib.atomic_save_commit.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            lib.atomic_save_commit.restype = ctypes.c_int
            lib.atomic_save_commit_all.argtypes = [ctypes.c_char_p]
            lib.atomic_save_commit_all.restype = ctypes.c_int

            save_root = tdp / "saves"
            save_root.mkdir()

            payload1 = b"NESTED_SAVE_SLOT_0"
            payload2 = b"NESTED_SAVE_SLOT_5"
            self.assertEqual(lib.atomic_save_stage(str(save_root).encode(), b"0/game_data.sav", payload1, len(payload1)), 0)
            self.assertEqual(lib.atomic_save_stage(str(save_root).encode(), b"5/sub/caption.jpg", payload2, len(payload2)), 0)
            self.assertEqual(lib.atomic_save_stage(str(save_root).encode(), b"../escape.sav", payload1, len(payload1)), -1)
            self.assertEqual(lib.atomic_save_stage(str(save_root).encode(), b"/abs.sav", payload1, len(payload1)), -1)

            self.assertTrue((save_root / "save_staging" / "0" / "game_data.sav.tmp").is_file())
            self.assertEqual(lib.atomic_save_commit_all(str(save_root).encode()), 0)
            self.assertEqual((save_root / "0" / "game_data.sav").read_bytes(), payload1)
            self.assertEqual((save_root / "5" / "sub" / "caption.jpg").read_bytes(), payload2)

    @unittest.skipIf(sys.platform == "win32", "POSIX / Linux compiler test")
    def test_fsp_romfs_level3_bin_and_savedata_hle(self) -> None:
        cc = _find_cc()
        if not cc:
            self.skipTest("No C compiler available")

        harness = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"
#include "hle/hle_services.h"

extern void hle_fs_set_save_root(const char *save_dir);
extern int hle_fs_close_handle(uint32_t handle);

static uint32_t rd32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }
static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static uint32_t romfs_hash(uint32_t parent, const char *name, uint32_t len) {
    uint32_t h = parent ^ 123456789u;
    for (uint32_t i = 0; i < len; i++) {
        h = (h >> 5) | (h << 27);
        h ^= (uint8_t)name[i];
    }
    return h;
}

/* Build CMIF Domain request with optional X-bufs, A-bufs, B-bufs. */
static void prep_dom_req(
    uint8_t *tls, size_t tls_sz, uint32_t obj_id, uint32_t cmd_id,
    uint64_t x0_addr, uint64_t x0_sz,
    uint64_t x1_addr, uint64_t x1_sz,
    uint64_t a0_addr, uint64_t a0_sz,
    uint64_t b0_addr, uint64_t b0_sz,
    size_t raw_payload_bytes
) {
    memset(tls, 0, tls_sz);
    uint32_t nx = (x0_addr ? 1u : 0u) + (x1_addr ? 1u : 0u);
    uint32_t na = a0_addr ? 1u : 0u;
    uint32_t nb = b0_addr ? 1u : 0u;
    size_t off = 8u;

    if (x0_addr) {
        uint32_t d0 = ((uint32_t)(x0_sz & 0xFFFFu) << 16) | (((uint32_t)(x0_addr >> 32) & 0xFu) << 12) | (((uint32_t)(x0_addr >> 36) & 0x7u) << 6);
        wr32(tls + off, d0);
        wr32(tls + off + 4u, (uint32_t)x0_addr);
        off += 8u;
    }
    if (x1_addr) {
        uint32_t d0 = ((uint32_t)(x1_sz & 0xFFFFu) << 16) | (((uint32_t)(x1_addr >> 32) & 0xFu) << 12) | (((uint32_t)(x1_addr >> 36) & 0x7u) << 6);
        wr32(tls + off, d0);
        wr32(tls + off + 4u, (uint32_t)x1_addr);
        off += 8u;
    }
    if (a0_addr) {
        uint32_t d0 = (uint32_t)a0_sz;
        uint32_t d1 = (uint32_t)a0_addr;
        uint32_t hi4 = (uint32_t)((a0_addr >> 32) & 0xFu);
        uint32_t hi22 = (uint32_t)((a0_addr >> 36) & 0x3FFFFFu);
        uint32_t sz4 = (uint32_t)((a0_sz >> 32) & 0xFu);
        uint32_t fd2 = (hi4 << 28) | (sz4 << 24) | (hi22 << 2);
        wr32(tls + off, d0); wr32(tls + off + 4u, d1); wr32(tls + off + 8u, fd2);
        off += 12u;
    }
    if (b0_addr) {
        uint32_t d0 = (uint32_t)b0_sz;
        uint32_t d1 = (uint32_t)b0_addr;
        uint32_t hi4 = (uint32_t)((b0_addr >> 32) & 0xFu);
        uint32_t hi22 = (uint32_t)((b0_addr >> 36) & 0x3FFFFFu);
        uint32_t sz4 = (uint32_t)((b0_sz >> 32) & 0xFu);
        uint32_t fd2 = (hi4 << 28) | (sz4 << 24) | (hi22 << 2);
        wr32(tls + off, d0); wr32(tls + off + 4u, d1); wr32(tls + off + 8u, fd2);
        off += 12u;
    }
    size_t aligned = (off + 15u) & ~(size_t)15u;
    size_t data_words = (16u + 16u + raw_payload_bytes + 3u) / 4u;
    wr32(tls + 0, 4u | (nx << 16) | (na << 20) | (nb << 24));
    wr32(tls + 4, (uint32_t)data_words);
    tls[aligned + 0] = 1u; /* SendMessage */
    wr32(tls + aligned + 4u, obj_id);
    wr32(tls + aligned + 16u, 0x49434653u);
    wr32(tls + aligned + 24u, cmd_id);
}

static size_t dom_sfci_off(uint32_t nx, uint32_t na, uint32_t nb) {
    size_t off = 8u + (size_t)nx * 8u + (size_t)(na + nb) * 12u;
    off = (off + 15u) & ~(size_t)15u;
    return off + 16u;
}

static int storage_read(uint8_t *tls, size_t tls_sz, uint32_t obj_id, uint64_t off, uint64_t sz, uint64_t dst_va) {
    prep_dom_req(tls, tls_sz, obj_id, 0u, 0,0, 0,0, 0,0, dst_va, sz, 16u);
    size_t sfci = dom_sfci_off(0, 0, 1);
    wr64(tls + sfci + 16u, off);
    wr64(tls + sfci + 24u, sz);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, tls_sz) != 0) return -1;
    if (rd32(tls + 32u) != 0x4F434653u) return -2;
    if (rd64(tls + 40u) != 0ULL) return -3;
    return 0;
}

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_HEAP_BASE, 0x200000ULL },
};
const size_t GUEST_WINDOWS_COUNT = 1u;

int main(void) {
    uint64_t arena_sz = HLE_GUEST_HEAP_BASE + 0x200000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (arena == MAP_FAILED) return 1;
    if (mprotect(arena + HLE_GUEST_HEAP_BASE, 0x200000ULL, PROT_READ | PROT_WRITE) != 0) return 2;
    hle_kernel_init(arena, arena_sz);

    const char *rom_dir = getenv("TEST_ROMFS_DIR");
    const char *rom_bin = getenv("TEST_ROMFS_BIN");
    const char *save_dir = getenv("TEST_SAVE_DIR");
    if (!rom_dir || !rom_bin || !save_dir) return 3;

    hle_fs_set_romfs_root(rom_dir);
    hle_fs_set_save_root(save_dir);

    uint8_t tls[512];
    /* Convert fsp-srv to Domain */
    memset(tls, 0, sizeof(tls));
    wr32(tls + 0, 5u); wr32(tls + 4, 8u);
    wr32(tls + 16, 0x49434653u); wr32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0) return 4;
    if (rd32(tls + 32) != 1u) return 5;

    /* 1. GetProgramIndexForAccessLog(1011) -> {0, 1} */
    prep_dom_req(tls, sizeof(tls), 1u, 1011u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0) return 6;
    if (rd32(tls + 48) != 0u || rd32(tls + 52) != 1u) return 7;

    /* 2. OpenDataStorageByDataId(202) & OpenPatchDataStorage(203) -> 0x202 */
    prep_dom_req(tls, sizeof(tls), 1u, 202u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0) return 8;
    if (rd64(tls + 40) != 0x202ULL) return 9;
    prep_dom_req(tls, sizeof(tls), 1u, 203u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0) return 10;
    if (rd64(tls + 40) != 0x202ULL) return 11;

    /* 3. OpenDataStorageByCurrentProcess(200) -> Virtual RomFS Level-3 IStorage */
    prep_dom_req(tls, sizeof(tls), 1u, 200u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0) return 12;
    if (rd64(tls + 40) != 0ULL || rd32(tls + 16) != 1u) return 13;
    uint32_t rom_obj = rd32(tls + 48);

    /* GetSize(4) */
    prep_dom_req(tls, sizeof(tls), rom_obj, 4u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0) return 14;
    uint64_t rom_sz = rd64(tls + 48);
    if (rom_sz < 0x200ULL) return 15;

    /* OperateRange(5) -> 64 zero bytes */
    prep_dom_req(tls, sizeof(tls), rom_obj, 5u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0) return 16;
    if (rd64(tls + 40) != 0ULL) return 17;

    /* Read RomFS 0x50 header and parse Level-3 tables */
    uint64_t buf_va = HLE_GUEST_HEAP_BASE;
    if (storage_read(tls, sizeof(tls), rom_obj, 0ULL, 0x50ULL, buf_va) != 0) return 18;
    uint64_t hdr_len = rd64(arena + buf_va + 0x00);
    uint64_t dh_off = rd64(arena + buf_va + 0x08);
    uint64_t dh_sz  = rd64(arena + buf_va + 0x10);
    uint64_t dm_off = rd64(arena + buf_va + 0x18);
    uint64_t dm_sz  = rd64(arena + buf_va + 0x20);
    uint64_t fh_off = rd64(arena + buf_va + 0x28);
    uint64_t fh_sz  = rd64(arena + buf_va + 0x30);
    uint64_t fm_off = rd64(arena + buf_va + 0x38);
    uint64_t fm_sz  = rd64(arena + buf_va + 0x40);
    uint64_t data_off = rd64(arena + buf_va + 0x48);
    if (hdr_len != 0x50ULL || data_off != 0x200ULL) return 19;

    uint8_t *dh = malloc((size_t)dh_sz);
    uint8_t *dm = malloc((size_t)dm_sz);
    uint8_t *fh = malloc((size_t)fh_sz);
    uint8_t *fm = malloc((size_t)fm_sz);
    if (storage_read(tls, sizeof(tls), rom_obj, dh_off, dh_sz, buf_va) != 0) return 20;
    memcpy(dh, arena + buf_va, (size_t)dh_sz);
    if (storage_read(tls, sizeof(tls), rom_obj, dm_off, dm_sz, buf_va) != 0) return 21;
    memcpy(dm, arena + buf_va, (size_t)dm_sz);
    if (storage_read(tls, sizeof(tls), rom_obj, fh_off, fh_sz, buf_va) != 0) return 22;
    memcpy(fh, arena + buf_va, (size_t)fh_sz);
    if (storage_read(tls, sizeof(tls), rom_obj, fm_off, fm_sz, buf_va) != 0) return 23;
    memcpy(fm, arena + buf_va, (size_t)fm_sz);

    /* Lookup dir "System" under root (0x0) */
    uint32_t dbuckets = (uint32_t)(dh_sz / 4ULL);
    uint32_t sys_b = romfs_hash(0u, "System", 6u) % dbuckets;
    uint32_t dcur = rd32(dh + sys_b * 4u);
    uint32_t sys_dir_mo = 0xFFFFFFFFu;
    while (dcur != 0xFFFFFFFFu) {
        uint32_t nlen = rd32(dm + dcur + 0x14);
        if (rd32(dm + dcur + 0x00) == 0u && nlen == 6u && memcmp(dm + dcur + 0x18, "System", 6u) == 0) {
            sys_dir_mo = dcur;
            break;
        }
        dcur = rd32(dm + dcur + 0x10);
    }
    if (sys_dir_mo == 0xFFFFFFFFu) return 24;

    /* Lookup file "Version.txt" under System */
    uint32_t fbuckets = (uint32_t)(fh_sz / 4ULL);
    uint32_t ver_b = romfs_hash(sys_dir_mo, "Version.txt", 11u) % fbuckets;
    uint32_t fcur = rd32(fh + ver_b * 4u);
    uint64_t ver_doff = 0, ver_dsz = 0;
    int found_ver = 0;
    while (fcur != 0xFFFFFFFFu) {
        uint32_t nlen = rd32(fm + fcur + 0x1C);
        if (rd32(fm + fcur + 0x00) == sys_dir_mo && nlen == 11u && memcmp(fm + fcur + 0x20, "Version.txt", 11u) == 0) {
            ver_doff = rd64(fm + fcur + 0x08);
            ver_dsz = rd64(fm + fcur + 0x10);
            found_ver = 1;
            break;
        }
        fcur = rd32(fm + fcur + 0x18);
    }
    if (!found_ver || ver_dsz != 5ULL) return 25;
    if (storage_read(tls, sizeof(tls), rom_obj, data_off + ver_doff, ver_dsz, buf_va) != 0) return 26;
    if (memcmp(arena + buf_va, "1.9.0", 5) != 0) return 27;

    free(dh); free(dm); free(fh); free(fm);

    /* CloseVirtualHandle on rom_obj */
    memset(tls, 0, sizeof(tls));
    wr32(tls + 0, 4u); wr32(tls + 4, 4u);
    tls[16] = 2u; wr32(tls + 20, rom_obj);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0) return 28;

    /* 4. SaveData IFileSystem + IFile + IDirectory + MultiCommitManager */
    prep_dom_req(tls, sizeof(tls), 1u, 22u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 29;

    prep_dom_req(tls, sizeof(tls), 1u, 51u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 30;
    uint32_t save_fs = rd32(tls + 48);

    uint64_t path0_va = HLE_GUEST_HEAP_BASE + 0x10000u;
    uint64_t path1_va = HLE_GUEST_HEAP_BASE + 0x11000u;
    uint64_t data_va  = HLE_GUEST_HEAP_BASE + 0x12000u;

    /* Traversal check: "/../escape.sav" -> 0x202 */
    memset(arena + path0_va, 0, 0x301);
    strcpy((char *)(arena + path0_va), "/../escape.sav");
    prep_dom_req(tls, sizeof(tls), save_fs, 7u, path0_va, 0x301, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0x202ULL) return 31;

    /* CreateDirectory("/0") -> CreateFile("/0/game_data.sav", 8) */
    memset(arena + path0_va, 0, 0x301);
    strcpy((char *)(arena + path0_va), "/0");
    prep_dom_req(tls, sizeof(tls), save_fs, 2u, path0_va, 0x301, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 32;

    memset(arena + path0_va, 0, 0x301);
    strcpy((char *)(arena + path0_va), "/0/game_data.sav");
    prep_dom_req(tls, sizeof(tls), save_fs, 0u, path0_va, 0x301, 0,0, 0,0, 0,0, 16u);
    size_t sfci = dom_sfci_off(1, 0, 0);
    wr32(tls + sfci + 16u, 0u);
    wr64(tls + sfci + 24u, 8ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 33;

    /* GetEntryType("/0/game_data.sav") == 1, GetEntryType("/0") == 0 */
    prep_dom_req(tls, sizeof(tls), save_fs, 7u, path0_va, 0x301, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd32(tls + 48) != 1u) return 34;

    /* OpenFile(mode=7 Read|Write|AllowAppend) -> Write 14 bytes (grow past 8!) -> Flush -> GetSize -> Read */
    prep_dom_req(tls, sizeof(tls), save_fs, 8u, path0_va, 0x301, 0,0, 0,0, 0,0, 4u);
    wr32(tls + dom_sfci_off(1, 0, 0) + 16u, 7u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 35;
    uint32_t file_obj = rd32(tls + 48);

    memcpy(arena + data_va, "SAVE_PAYLOAD_1", 14u);
    prep_dom_req(tls, sizeof(tls), file_obj, 1u, 0,0, 0,0, data_va, 14ULL, 0,0, 24u);
    sfci = dom_sfci_off(0, 1, 0);
    wr32(tls + sfci + 16u, 0u);
    wr64(tls + sfci + 24u, 0ULL);
    wr64(tls + sfci + 32u, 14ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 36;

    prep_dom_req(tls, sizeof(tls), file_obj, 4u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 48) != 14ULL) return 37;

    memset(arena + buf_va, 0, 32u);
    prep_dom_req(tls, sizeof(tls), file_obj, 0u, 0,0, 0,0, 0,0, buf_va, 14ULL, 24u);
    sfci = dom_sfci_off(0, 0, 1);
    wr64(tls + sfci + 24u, 0ULL);
    wr64(tls + sfci + 32u, 14ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 48) != 14ULL) return 38;
    if (memcmp(arena + buf_va, "SAVE_PAYLOAD_1", 14u) != 0) return 39;

    /* OpenDirectory("/0", mode=3) -> GetEntryCount == 1 -> Read 0x310B DirectoryEntry */
    memset(arena + path0_va, 0, 0x301);
    strcpy((char *)(arena + path0_va), "/0");
    prep_dom_req(tls, sizeof(tls), save_fs, 9u, path0_va, 0x301, 0,0, 0,0, 0,0, 4u);
    wr32(tls + dom_sfci_off(1, 0, 0) + 16u, 3u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 40;
    uint32_t dir_obj = rd32(tls + 48);

    prep_dom_req(tls, sizeof(tls), dir_obj, 1u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 48) != 1ULL) return 41;

    prep_dom_req(tls, sizeof(tls), dir_obj, 0u, 0,0, 0,0, 0,0, buf_va, 0x310ULL * 2u, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 48) != 1ULL) return 42;
    if (strcmp((const char *)(arena + buf_va), "game_data.sav") != 0) return 43;
    if (arena[buf_va + 0x304] != 1u || rd64(arena + buf_va + 0x308) != 14ULL) return 44;

    /* RenameFile & Commit & MultiCommitManager */
    memset(arena + path0_va, 0, 0x301);
    memset(arena + path1_va, 0, 0x301);
    strcpy((char *)(arena + path0_va), "/0/game_data.sav");
    strcpy((char *)(arena + path1_va), "/0/game_data_v2.sav");
    prep_dom_req(tls, sizeof(tls), save_fs, 5u, path0_va, 0x301, path1_va, 0x301, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 45;

    prep_dom_req(tls, sizeof(tls), save_fs, 10u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 46;

    /* GetFreeSpaceSize(11), GetTotalSpaceSize(12), GetFileTimeStampRaw(14) */
    prep_dom_req(tls, sizeof(tls), save_fs, 11u, path1_va, 0x301, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 48) == 0ULL) return 54;
    prep_dom_req(tls, sizeof(tls), save_fs, 12u, path1_va, 0x301, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 48) == 0ULL) return 55;
    prep_dom_req(tls, sizeof(tls), save_fs, 14u, path1_va, 0x301, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || tls[48 + 24] != 1u) return 56;

    /* IFile::SetSize(3) & OperateRange(5) & Flush(2) */
    prep_dom_req(tls, sizeof(tls), file_obj, 2u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 57;
    prep_dom_req(tls, sizeof(tls), file_obj, 5u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 58;
    prep_dom_req(tls, sizeof(tls), file_obj, 3u, 0,0, 0,0, 0,0, 0,0, 8u);
    wr64(tls + dom_sfci_off(0, 0, 0) + 16u, 10ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 59;

    /* OpenMultiCommitManager(1200) -> Add(0) -> Commit(1) */
    prep_dom_req(tls, sizeof(tls), 1u, 1200u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 60;
    uint32_t mcm_obj = rd32(tls + 48);
    prep_dom_req(tls, sizeof(tls), mcm_obj, 0u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 61;
    prep_dom_req(tls, sizeof(tls), mcm_obj, 1u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 62;

    /* OpenFileSystemWithId(8) on RomFS dir */
    memset(arena + path0_va, 0, 0x301);
    strcpy((char *)(arena + path0_va), "/System");
    prep_dom_req(tls, sizeof(tls), 1u, 8u, path0_va, 0x301, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 63;

    /* Direct GetFileSystemAttribute(16) check with 256B payload buffer */
    {
        uint8_t attr_pay[256];
        size_t attr_sz = 0;
        uint32_t oh = 0, och = 0, ores = 0;
        /* Obtain handle for save_fs via OpenReadOnlySaveDataFileSystem(53) in non-domain mode check */
        HleCmifCtx fctx;
        memset(&fctx, 0, sizeof(fctx));
        fctx.handle = HLE_HANDLE_FSP_SRV;
        fctx.cmd_id = 53u;
        fctx.out_handle = &oh;
        fctx.out_copy_handle = &och;
        fctx.out_result = &ores;
        fctx.payload = attr_pay;
        fctx.payload_sz = &attr_sz;
        if (hle_svc_fs_dispatch(&fctx) != 1 || ores != 0u || oh < 0x5000u) return 47;

        /* Test GetFileSystemAttribute(16) */
        memset(&fctx, 0, sizeof(fctx));
        fctx.handle = oh;
        fctx.cmd_id = 16u;
        fctx.out_handle = &oh;
        fctx.out_copy_handle = &och;
        fctx.out_result = &ores;
        fctx.payload = attr_pay;
        fctx.payload_sz = &attr_sz;
        if (hle_svc_fs_dispatch(&fctx) != 1 || ores != 0u) return 48;
        if (attr_pay[0] != 1u || rd32(attr_pay + 0x24) != 0x300u) return 49;
        if (hle_fs_close_handle(oh) != 1) return 50;
    }

    /* 5. Direct .bin RomFS pread() backing test */
    hle_fs_set_romfs_root(rom_bin);
    prep_dom_req(tls, sizeof(tls), 1u, 200u, 0,0, 0,0, 0,0, 0,0, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_FSP_SRV, tls, sizeof(tls)) != 0 || rd64(tls + 40) != 0ULL) return 51;
    uint32_t bin_obj = rd32(tls + 48);
    if (storage_read(tls, sizeof(tls), bin_obj, 0ULL, 16ULL, buf_va) != 0) return 52;
    if (memcmp(arena + buf_va, "ROMFS_BIN_DIRECT", 16u) != 0) return 53;

    hle_threads_shutdown();
    munmap(arena, arena_sz);
    printf("FSP_ROMFS_SAVEDATA_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rom_dir = tdp / "romfs"
            (rom_dir / "System").mkdir(parents=True)
            (rom_dir / "System" / "Version.txt").write_bytes(b"1.9.0")
            (rom_dir / "Actor").mkdir(parents=True)
            (rom_dir / "Actor" / "Dummy.txt").write_bytes(b"actor_data_1234567890")

            rom_bin = tdp / "romfs.bin"
            rom_bin.write_bytes(b"ROMFS_BIN_DIRECT" + b"\x00" * 64)

            save_dir = tdp / "saves"
            save_dir.mkdir()

            c_file = tdp / "test_fs.c"
            bin_file = tdp / "test_fs"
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
            env = dict(
                **__import__("os").environ,
                TEST_ROMFS_DIR=str(rom_dir),
                TEST_ROMFS_BIN=str(rom_bin),
                TEST_SAVE_DIR=str(save_dir),
            )
            out = subprocess.check_output([str(bin_file)], env=env, text=True).strip()
            self.assertEqual(out, "FSP_ROMFS_SAVEDATA_OK")
            self.assertTrue((save_dir / "0" / "game_data_v2.sav").is_file())

    def test_save_flush_all_and_signal_shutdown_wiring(self) -> None:
        if sys.platform == "win32":
            self.skipTest("Posix mmap/fd harness executes on Linux target")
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

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_ASLR_BASE, 0x200000ULL },
};
const size_t GUEST_WINDOWS_COUNT = 1;

int main(void) {
    const uint64_t arena_sz = 0x20000000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (arena == MAP_FAILED) return 1;
    hle_kernel_init(arena, arena_sz);

    const char *save_dir = getenv("TEST_SAVE_DIR");
    if (!save_dir) return 2;
    hle_fs_set_save_root(save_dir);

    /* Open save filesystem, create & write a save file, keep fd open, flush via hle_fs_flush_all */
    uint8_t tls[0x100];
    uint32_t out_h = 0u, out_copy_h = 0u, out_res = 1u;
    uint8_t out_pay[64];
    size_t out_pay_sz = 0u;
    HleCmifCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.handle = HLE_HANDLE_FSP_SRV;
    ctx.cmd_id = 51u; /* OpenSaveDataFileSystem */
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.off = 0u;
    ctx.payload = out_pay;
    ctx.payload_sz = &out_pay_sz;
    ctx.out_handle = &out_h;
    ctx.out_copy_handle = &out_copy_h;
    ctx.out_result = &out_res;
    if (hle_svc_fs_dispatch(&ctx) != 1 || out_res != 0u || out_h == 0u) return 3;

    uint32_t fs_h = out_h;
    const char *rel = "/flush_slot.sav";
    memcpy(arena + HLE_GUEST_ASLR_BASE + 0x1000u, rel, strlen(rel) + 1u);
    memset(&ctx, 0, sizeof(ctx));
    memset(tls, 0, sizeof(tls));
    uint64_t fsz = 16ULL;
    memcpy(tls + 24u, &fsz, 8);
    ctx.handle = fs_h;
    ctx.cmd_id = 0u; /* CreateFile */
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.x_bufs[0].addr = HLE_GUEST_ASLR_BASE + 0x1000u;
    ctx.x_bufs[0].size = 0x301u;
    ctx.nx = 1u;
    ctx.payload = out_pay;
    ctx.payload_sz = &out_pay_sz;
    ctx.out_handle = &out_h;
    ctx.out_copy_handle = &out_copy_h;
    ctx.out_result = &out_res;
    if (hle_svc_fs_dispatch(&ctx) != 1 || out_res != 0u) return 4;

    memset(&ctx, 0, sizeof(ctx));
    memset(tls, 0, sizeof(tls));
    uint32_t open_rw = 3u;
    memcpy(tls + 16u, &open_rw, 4);
    ctx.handle = fs_h;
    ctx.cmd_id = 8u; /* OpenFile */
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.x_bufs[0].addr = HLE_GUEST_ASLR_BASE + 0x1000u;
    ctx.x_bufs[0].size = 0x301u;
    ctx.nx = 1u;
    ctx.payload = out_pay;
    ctx.payload_sz = &out_pay_sz;
    ctx.out_handle = &out_h;
    ctx.out_copy_handle = &out_copy_h;
    ctx.out_result = &out_res;
    if (hle_svc_fs_dispatch(&ctx) != 1 || out_res != 0u || out_h == 0u) return 5;
    uint32_t file_h = out_h;

    const char *magic = "CRASH_SAFE_FLUSH";
    memcpy(arena + HLE_GUEST_ASLR_BASE + 0x2000u, magic, 16u);
    memset(&ctx, 0, sizeof(ctx));
    memset(tls, 0, sizeof(tls));
    int64_t wr_off = 0, wr_sz = 16;
    memcpy(tls + 24u, &wr_off, 8);
    memcpy(tls + 32u, &wr_sz, 8);
    ctx.handle = file_h;
    ctx.cmd_id = 1u; /* Write */
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.a_bufs[0].addr = HLE_GUEST_ASLR_BASE + 0x2000u;
    ctx.a_bufs[0].size = 16ULL;
    ctx.na = 1u;
    ctx.payload = out_pay;
    ctx.payload_sz = &out_pay_sz;
    ctx.out_handle = &out_h;
    ctx.out_copy_handle = &out_copy_h;
    ctx.out_result = &out_res;
    if (hle_svc_fs_dispatch(&ctx) != 1 || out_res != 0u) return 6;

    /* Flush all open writable descriptors before close */
    if (hle_fs_flush_all() != 0) return 7;

    /* Commit on fs_h also invokes hle_fs_flush_all */
    memset(&ctx, 0, sizeof(ctx));
    ctx.handle = fs_h;
    ctx.cmd_id = 10u; /* Commit */
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.payload = out_pay;
    ctx.payload_sz = &out_pay_sz;
    ctx.out_handle = &out_h;
    ctx.out_copy_handle = &out_copy_h;
    ctx.out_result = &out_res;
    if (hle_svc_fs_dispatch(&ctx) != 1 || out_res != 0u) return 8;

    munmap(arena, (size_t)arena_sz);
    printf("SAVE_FLUSH_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            save_dir = tdp / "saves"
            save_dir.mkdir()
            c_file = tdp / "test_flush.c"
            bin_file = tdp / "test_flush"
            c_file.write_text(harness, encoding="utf-8")
            subprocess.check_call([
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(bin_file),
            ])
            env = dict(**__import__("os").environ, TEST_SAVE_DIR=str(save_dir))
            out = subprocess.check_output([str(bin_file)], env=env, text=True).strip()
            self.assertEqual(out, "SAVE_FLUSH_OK")
            self.assertEqual((save_dir / "flush_slot.sav").read_bytes(), b"CRASH_SAFE_FLUSH")

        main_c = (RUNNER_DIR / "src" / "main.c").read_text(encoding="utf-8")
        self.assertIn("hle_fs_flush_all()", main_c)
        self.assertIn("g_signal_stop_efd", main_c)
        self.assertIn("host_flush_saves()", main_c)

    def test_patch_romfs_storage_env_overlay(self) -> None:
        if sys.platform == "win32":
            self.skipTest("POSIX / Linux compiler test")
        cc = _find_cc()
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

#define CHECK(cond, code) do { if (!(cond)) { fprintf(stderr, "CHECK line %d code %d\n", __LINE__, (code)); exit(code); } } while (0)

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_ASLR_BASE, 0x100000ULL },
};
const size_t GUEST_WINDOWS_COUNT = 1;

int main(void) {
    const uint64_t arena_sz = 0x20000000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(arena != MAP_FAILED, 1);
    hle_kernel_init(arena, arena_sz);

    uint8_t tls[0x100] = {0};
    uint8_t pay[64] = {0};
    size_t pay_sz = 0;
    uint32_t out_h = 0, out_ch = 0, out_res = 0;
    HleCmifCtx ctx;

    /* Unset RECOMPDECK_PATCH_ROMFS_DIR -> FS_RESULT_PATH_NOT_FOUND (0x202) */
    unsetenv("RECOMPDECK_PATCH_ROMFS_DIR");
    memset(&ctx, 0, sizeof(ctx));
    ctx.handle = HLE_HANDLE_FSP_SRV;
    ctx.cmd_id = 203u; /* OpenPatchDataStorageByCurrentProcess */
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.payload = pay;
    ctx.payload_sz = &pay_sz;
    ctx.out_handle = &out_h;
    ctx.out_copy_handle = &out_ch;
    ctx.out_result = &out_res;
    CHECK(hle_svc_fs_dispatch(&ctx) == 1 && out_res == 0x202u, 2);

    /* With RECOMPDECK_PATCH_ROMFS_DIR set -> returns valid read-only IStorage */
    const char *patch_dir = getenv("TEST_PATCH_DIR");
    CHECK(patch_dir != NULL, 3);
    CHECK(setenv("RECOMPDECK_PATCH_ROMFS_DIR", patch_dir, 1) == 0, 4);
    out_h = 0; out_res = 1u;
    CHECK(hle_svc_fs_dispatch(&ctx) == 1 && out_res == 0u && out_h >= 0x5000u, 5);
    uint32_t patch_h = out_h;

    /* GetSize(4) == 20 bytes */
    memset(&ctx, 0, sizeof(ctx));
    ctx.handle = patch_h;
    ctx.cmd_id = 4u;
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.payload = pay;
    ctx.payload_sz = &pay_sz;
    ctx.out_handle = &out_h;
    ctx.out_copy_handle = &out_ch;
    ctx.out_result = &out_res;
    CHECK(hle_svc_fs_dispatch(&ctx) == 1 && out_res == 0u, 6);
    uint64_t psz = 0;
    memcpy(&psz, pay, 8);
    CHECK(psz == 20ULL, 7);

    /* Read(0) via b_bufs[0] */
    memset(&ctx, 0, sizeof(ctx));
    memset(tls, 0, sizeof(tls));
    uint64_t foff = 0ULL, fsz = 20ULL;
    memcpy(tls + 16u, &foff, 8);
    memcpy(tls + 24u, &fsz, 8);
    ctx.handle = patch_h;
    ctx.cmd_id = 0u;
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.b_bufs[0].addr = HLE_GUEST_ASLR_BASE + 0x1000ULL;
    ctx.b_bufs[0].size = 20ULL;
    ctx.nb = 1u;
    ctx.payload = pay;
    ctx.payload_sz = &pay_sz;
    ctx.out_handle = &out_h;
    ctx.out_copy_handle = &out_ch;
    ctx.out_result = &out_res;
    CHECK(hle_svc_fs_dispatch(&ctx) == 1 && out_res == 0u, 8);
    CHECK(memcmp(arena + HLE_GUEST_ASLR_BASE + 0x1000ULL, "PATCH_ROMFS_TEST_123", 20u) == 0, 9);

    CHECK(hle_fs_close_handle(patch_h) == 1, 10);
    munmap(arena, (size_t)arena_sz);
    printf("PATCH_ROMFS_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            patch_dir = tdp / "patch_romfs"
            patch_dir.mkdir()
            (patch_dir / "romfs.bin").write_bytes(b"PATCH_ROMFS_TEST_123")
            c_file = tdp / "test_patch_fs.c"
            b_file = tdp / "test_patch_fs"
            c_file.write_text(harness, encoding="utf-8")
            subprocess.check_call([
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(b_file),
            ])
            env = dict(**__import__("os").environ, TEST_PATCH_DIR=str(patch_dir))
            out = subprocess.check_output([str(b_file)], env=env, text=True).strip()
            self.assertEqual(out, "PATCH_ROMFS_OK")

    def test_dlc_data_storage_mount_and_safety(self) -> None:
        if sys.platform == "win32":
            self.skipTest("POSIX / Linux compiler test")
        cc = _find_cc()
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

#define CHECK(cond, code) do { if (!(cond)) { fprintf(stderr, "CHECK line %d code %d\n", __LINE__, (code)); exit(code); } } while (0)

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_ASLR_BASE, 0x100000ULL },
};
const size_t GUEST_WINDOWS_COUNT = 1;

static void check_dlc_read(uint8_t *arena, uint32_t h, const char *expected) {
    size_t elen = strlen(expected);
    uint8_t tls[0x100] = {0}, pay[64] = {0};
    size_t pay_sz = 0;
    uint32_t oh = 0, och = 0, ores = 0;
    HleCmifCtx ctx;

    /* GetSize(4) */
    memset(&ctx, 0, sizeof(ctx));
    ctx.handle = h;
    ctx.cmd_id = 4u;
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.payload = pay;
    ctx.payload_sz = &pay_sz;
    ctx.out_handle = &oh;
    ctx.out_copy_handle = &och;
    ctx.out_result = &ores;
    CHECK(hle_svc_fs_dispatch(&ctx) == 1 && ores == 0u, 20);
    uint64_t sz = 0;
    memcpy(&sz, pay, 8);
    CHECK(sz == (uint64_t)elen, 21);

    /* Read(0) */
    memset(&ctx, 0, sizeof(ctx));
    memset(tls, 0, sizeof(tls));
    uint64_t foff = 0ULL, fsz = (uint64_t)elen;
    memcpy(tls + 16u, &foff, 8);
    memcpy(tls + 24u, &fsz, 8);
    ctx.handle = h;
    ctx.cmd_id = 0u;
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.b_bufs[0].addr = HLE_GUEST_ASLR_BASE + 0x1000ULL;
    ctx.b_bufs[0].size = (uint64_t)elen;
    ctx.nb = 1u;
    ctx.payload = pay;
    ctx.payload_sz = &pay_sz;
    ctx.out_handle = &oh;
    ctx.out_copy_handle = &och;
    ctx.out_result = &ores;
    CHECK(hle_svc_fs_dispatch(&ctx) == 1 && ores == 0u, 22);
    CHECK(memcmp(arena + HLE_GUEST_ASLR_BASE + 0x1000ULL, expected, elen) == 0, 23);
    CHECK(hle_fs_close_handle(h) == 1, 24);
}

static int open_dlc(uint64_t data_id, uint32_t *out_handle, uint32_t *out_res) {
    uint8_t tls[0x100] = {0}, pay[64] = {0};
    size_t pay_sz = 0;
    uint32_t och = 0;
    memcpy(tls + 24u, &data_id, 8);
    HleCmifCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.handle = HLE_HANDLE_FSP_SRV;
    ctx.cmd_id = 202u; /* OpenDataStorageByDataId */
    ctx.tls_buf = tls;
    ctx.tls_len = sizeof(tls);
    ctx.payload = pay;
    ctx.payload_sz = &pay_sz;
    ctx.out_handle = out_handle;
    ctx.out_copy_handle = &och;
    ctx.out_result = out_res;
    return hle_svc_fs_dispatch(&ctx);
}

int main(void) {
    const uint64_t arena_sz = 0x20000000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(arena != MAP_FAILED, 1);
    hle_kernel_init(arena, arena_sz);

    uint32_t h = 0, res = 0;
    /* Unset RECOMPDECK_DLC_DIR & RECOMPDECK_DATA_DIR -> 0x202 */
    unsetenv("RECOMPDECK_DLC_DIR");
    unsetenv("RECOMPDECK_DATA_DIR");
    unsetenv("RECOMPDECK_DLC_BASE_ID");
    unsetenv("RECOMPDECK_TITLE_ID");
    CHECK(open_dlc(0x0100000000002001ULL, &h, &res) == 1 && res == 0x202u, 2);

    const char *dlc_dir = getenv("TEST_DLC_DIR");
    CHECK(dlc_dir != NULL, 3);
    CHECK(setenv("RECOMPDECK_DLC_DIR", dlc_dir, 1) == 0, 4);
    CHECK(setenv("RECOMPDECK_DLC_BASE_ID", "0x0100000000003000", 1) == 0, 5);

    /* Out-of-range / below base_id -> 0x202 */
    CHECK(open_dlc(0x0100000000002FFFULL, &h, &res) == 1 && res == 0x202u, 6);
    CHECK(open_dlc(0x0100000000020000ULL, &h, &res) == 1 && res == 0x202u, 7);

    /* Missing index -> 0x202 */
    CHECK(open_dlc(0x0100000000003009ULL, &h, &res) == 1 && res == 0x202u, 8);

    /* DLC 1: 1.bin */
    h = 0; res = 1u;
    CHECK(open_dlc(0x0100000000003001ULL, &h, &res) == 1 && res == 0u && h >= 0x5000u, 9);
    check_dlc_read(arena, h, "DLC_BIN_ONE");

    /* DLC 2: 2/romfs.bin */
    h = 0; res = 1u;
    CHECK(open_dlc(0x0100000000003002ULL, &h, &res) == 1 && res == 0u && h >= 0x5000u, 10);
    check_dlc_read(arena, h, "DLC_DIR_TWO_ROMFS");

    /* DLC 0xA: 0100ABCD00000000_dlc_10/romfs.bin (discovered by suffix scan) */
    h = 0; res = 1u;
    CHECK(open_dlc(0x010000000000300AULL, &h, &res) == 1 && res == 0u && h >= 0x5000u, 11);
    check_dlc_read(arena, h, "DLC_TITLE_PREFIXED_TEN");

    /* Path-traversal env value safely returns 0x202 */
    CHECK(setenv("RECOMPDECK_TITLE_ID", "../escape", 1) == 0, 12);
    CHECK(open_dlc(0x0100000000003008ULL, &h, &res) == 1 && res == 0x202u, 13);

    munmap(arena, (size_t)arena_sz);
    printf("DLC_STORAGE_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            dlc_dir = tdp / "dlc"
            dlc_dir.mkdir()
            (dlc_dir / "1.bin").write_bytes(b"DLC_BIN_ONE")
            (dlc_dir / "2").mkdir()
            (dlc_dir / "2" / "romfs.bin").write_bytes(b"DLC_DIR_TWO_ROMFS")
            (dlc_dir / "0100ABCD00000000_dlc_10").mkdir()
            (dlc_dir / "0100ABCD00000000_dlc_10" / "romfs.bin").write_bytes(b"DLC_TITLE_PREFIXED_TEN")

            c_file = tdp / "test_dlc_fs.c"
            b_file = tdp / "test_dlc_fs"
            c_file.write_text(harness, encoding="utf-8")
            subprocess.check_call([
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
                *HLE_SRCS,
                "-o", str(b_file),
            ])
            env = dict(**__import__("os").environ, TEST_DLC_DIR=str(dlc_dir))
            out = subprocess.check_output([str(b_file)], env=env, text=True).strip()
            self.assertEqual(out, "DLC_STORAGE_OK")


if __name__ == "__main__":
    unittest.main()
