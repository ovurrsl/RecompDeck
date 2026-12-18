# SPDX-License-Identifier: MIT
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER_DIR = ROOT / "native_runner"
NVDRV_UNIT_SRCS = [
    str(RUNNER_DIR / "src" / "hle_kernel.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_nvdrv.c"),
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
HLE_SRCS = [
    str(RUNNER_DIR / "src" / "hle_kernel.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_am.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_fs.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_sys.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_vi.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_nvdrv.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_media.c"),
    str(RUNNER_DIR / "deck_hw" / "deck_input.c"),
]


class TestNvdrvAndViHle(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck runtime test only")
    def test_nvdrv_autoselect_gmmu_gpfifo_syncpts_and_vi_lifecycle(self):
        cc = shutil.which("gcc") or shutil.which("cc")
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

extern int hle_nvdrv_resolve_gpu_va(uint64_t gpu_va, uint64_t *out_cpu_va, uint64_t *out_avail_bytes);
extern int hle_vi_get_last_queued_frame(
    uint32_t *out_slot,
    uint32_t *out_nvmap_handle,
    uint32_t *out_offset,
    uint32_t *out_width,
    uint32_t *out_height,
    uint32_t *out_stride,
    uint32_t *out_format,
    uint64_t *out_cpu_va
);
extern int hle_vi_get_last_queued_meta(
    int64_t *out_timestamp,
    int32_t out_crop[4],
    uint32_t *out_scaling_mode,
    uint32_t *out_transform
);
extern void hle_vi_reset(void);

static int g_submit_calls = 0;
static size_t g_last_submit_bytes = 0;
static uint64_t g_last_first_entry = 0;
static uint64_t g_last_last_entry = 0;
static int g_present_calls = 0;
static uint32_t g_last_present_slot = 0xFFFFFFFFu;

static int fake_gpu_submit(const void *buf, size_t sz) {
    g_submit_calls++;
    g_last_submit_bytes = sz;
    if (buf && sz >= 8u) {
        memcpy(&g_last_first_entry, buf, 8);
        memcpy(&g_last_last_entry, (const uint8_t *)buf + sz - 8u, 8);
    }
    return 0;
}

static int fake_gpu_present(uint32_t idx) {
    g_present_calls++;
    g_last_present_slot = idx;
    return 0;
}

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void put_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }

static void encode_x(uint8_t *dst, uint64_t addr, uint64_t size, uint32_t counter) {
    uint32_t d0 = (uint32_t)(counter & 0x3Fu) |
                  ((uint32_t)((addr >> 36) & 0x7u) << 6) |
                  ((uint32_t)((addr >> 32) & 0xFu) << 12) |
                  ((uint32_t)(size & 0xFFFFu) << 16);
    uint32_t d1 = (uint32_t)(addr & 0xFFFFFFFFu);
    put_u32(dst + 0, d0);
    put_u32(dst + 4, d1);
}

static void encode_ab(uint8_t *dst, uint64_t addr, uint64_t size) {
    uint32_t d0 = (uint32_t)(size & 0xFFFFFFFFu);
    uint32_t d1 = (uint32_t)(addr & 0xFFFFFFFFu);
    uint32_t d2 = ((uint32_t)((addr >> 36) & 0x3FFFFFu) << 2) |
                  ((uint32_t)((size >> 32) & 0xFu) << 24) |
                  ((uint32_t)((addr >> 32) & 0xFu) << 28);
    put_u32(dst + 0, d0);
    put_u32(dst + 4, d1);
    put_u32(dst + 8, d2);
}

static void encode_c(uint8_t *dst, uint64_t addr, uint64_t size) {
    uint32_t d0 = (uint32_t)(addr & 0xFFFFFFFFu);
    uint32_t d1 = (uint32_t)((addr >> 32) & 0xFFFFu) | ((uint32_t)(size & 0xFFFFu) << 16);
    put_u32(dst + 0, d0);
    put_u32(dst + 4, d1);
}

static size_t build_parcel(uint8_t *dst, const char *iface, const uint32_t *words, size_t nwords) {
    size_t pos = 16u;
    put_u32(dst + pos, 0u); pos += 4u;
    size_t ilen = strlen(iface);
    put_u32(dst + pos, (uint32_t)ilen); pos += 4u;
    for (size_t i = 0; i < ilen; i++) {
        uint16_t ch = (uint16_t)(unsigned char)iface[i];
        memcpy(dst + pos, &ch, 2);
        pos += 2u;
    }
    uint16_t z = 0;
    memcpy(dst + pos, &z, 2);
    pos += 2u;
    while (pos & 3u) pos++;
    for (size_t i = 0; i < nwords; i++) {
        put_u32(dst + pos, words[i]);
        pos += 4u;
    }
    put_u32(dst + 0, (uint32_t)(pos - 16u));
    put_u32(dst + 4, 16u);
    put_u32(dst + 8, 0u);
    put_u32(dst + 12, (uint32_t)pos);
    return pos;
}

static int nv_open_autoselect(uint8_t *in_p, uint64_t in_va, const char *path, uint32_t *out_fd) {
    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    size_t plen = strlen(path) + 1u;
    memcpy(in_p, path, plen);
    /* AutoSelect: x_cnt=1, a_cnt=1 with dummy a_bufs[0]={0,0} and real x_bufs[0] */
    put_u32(tls + 0, 4u | (1u << 16) | (1u << 20));
    put_u32(tls + 4, 8u);
    encode_x(tls + 8, in_va, plen, 0u);
    encode_ab(tls + 16, 0ULL, 0ULL);
    /* 1*8 + 1*12 = 20 -> align16 = 32 (off=32) */
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 0u); /* Open */
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return -1;
    if (get_u32(tls + 36) != 0u) return -2;
    *out_fd = get_u32(tls + 32);
    return 0;
}

static int nv_ioctl1(uint32_t fd, uint32_t ioctl_cmd, uint64_t in_va, size_t in_sz, uint64_t out_va, size_t out_sz) {
    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, in_sz);
    encode_ab(tls + 20, out_va, out_sz);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 1u);
    put_u32(tls + 48, fd);
    put_u32(tls + 52, ioctl_cmd);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return -1;
    return (int)get_u32(tls + 32);
}

static int vi_binder_call(
    uint8_t *in_p,
    uint64_t in_va,
    uint8_t *out_p,
    uint64_t out_va,
    uint32_t code,
    const uint32_t *words,
    size_t nwords
) {
    uint8_t tls[256];
    size_t plen = build_parcel(in_p, "android.gui.IGraphicBufferProducer", words, nwords);
    memset(tls, 0, sizeof(tls));
    memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, plen);
    encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u);
    put_u32(tls + 52, code);
    return hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls));
}

static int vi_prealloc_slot(
    uint8_t *in_p,
    uint64_t in_va,
    uint8_t *out_p,
    uint64_t out_va,
    uint32_t slot,
    const uint8_t *gb,
    size_t gb_len
) {
    if (gb == NULL || gb_len == 0u) {
        uint32_t words[2] = { slot, 0u };
        return vi_binder_call(in_p, in_va, out_p, out_va, 14u, words, 2u);
    }
    uint32_t words[4 + 0x90u / 4u];
    if (gb_len > 0x90u || (gb_len & 3u) != 0u) return -1;
    words[0] = slot;
    words[1] = 1u;
    words[2] = (uint32_t)gb_len;
    words[3] = 0u;
    memcpy(&words[4], gb, gb_len);
    return vi_binder_call(in_p, in_va, out_p, out_va, 14u, words, 4u + gb_len / 4u);
}

int main(void) {
    size_t arena_sz = 0x80000000ULL; /* 2 GiB (covers HLE_GUEST_STACK_BASE = 0x70000000) */
    uint8_t *arena = (uint8_t *)mmap(NULL, arena_sz, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 1;

    hle_kernel_init(arena, arena_sz);
    hle_set_gpu_hooks(fake_gpu_submit, fake_gpu_present);

    uint64_t r[8] = {0};
    r[0] = HLE_GUEST_STACK_BASE;
    r[1] = 0x100000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_PHYSICAL_MEMORY, r) != 0ULL) return 2;

    uint64_t in_va   = HLE_GUEST_STACK_BASE + 0x1000ULL;
    uint64_t out_va  = HLE_GUEST_STACK_BASE + 0x2000ULL;
    uint64_t xin_va  = HLE_GUEST_STACK_BASE + 0x3000ULL;
    uint64_t xout_va = HLE_GUEST_STACK_BASE + 0x8000ULL;
    uint64_t buf_va  = HLE_GUEST_STACK_BASE + 0x10000ULL;
    uint8_t *in_p   = arena + in_va;
    uint8_t *out_p  = arena + out_va;
    uint8_t *xin_p  = arena + xin_va;
    uint8_t *xout_p = arena + xout_va;

    uint32_t ctrl_gpu_fd = 0, ctrl_fd = 0, nvmap_fd = 0, as_fd = 0, gpu_fd = 0;
    if (nv_open_autoselect(in_p, in_va, "/dev/nvhost-ctrl-gpu", &ctrl_gpu_fd) != 0) return 3;
    if (nv_open_autoselect(in_p, in_va, "/dev/nvhost-ctrl", &ctrl_fd) != 0) return 4;
    if (nv_open_autoselect(in_p, in_va, "/dev/nvmap", &nvmap_fd) != 0) return 5;
    if (nv_open_autoselect(in_p, in_va, "/dev/nvhost-as-gpu", &as_fd) != 0) return 6;
    if (nv_open_autoselect(in_p, in_va, "/dev/nvhost-gpu", &gpu_fd) != 0) return 7;

    /* 1. Blocker #2 repro: Ioctl3 GET_CHARACTERISTICS with dummy A/B and real X/C */
    memset(in_p, 0, 0xB0);
    memset(xout_p, 0, 0xB0);
    put_u64(in_p + 0, 0xA0ULL);
    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    /* x_cnt=1, a_cnt=1, b_cnt=2, raw_words=11, cmode=4 (2 C-bufs) */
    put_u32(tls + 0, 4u | (1u << 16) | (1u << 20) | (2u << 24));
    put_u32(tls + 4, 11u | (4u << 10));
    /* desc start = 8: x=8, a=16, b0=28, b1=40 -> end=52 -> align16=64 */
    encode_x(tls + 8, in_va, 0xB0ULL, 0u);
    encode_ab(tls + 16, 0ULL, 0ULL);
    encode_ab(tls + 28, 0ULL, 0ULL);
    encode_ab(tls + 40, 0ULL, 0ULL);
    /* off = 64: SFCI(16) + 24 bytes raw (raw_words=11 -> +44 = 108) */
    put_u32(tls + 64, 0x49434653u);
    put_u32(tls + 72, 12u); /* Ioctl3 */
    put_u32(tls + 80, ctrl_gpu_fd);
    put_u32(tls + 84, (3u << 30) | (0xB0u << 16) | (0x47u << 8) | 0x05u);
    /* C descriptors at desc_end(52) + raw_words(11)*4 = 96 */
    encode_c(tls + 96, in_va, 0xB0ULL);
    encode_c(tls + 104, xout_va, 0xA0ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return 8;
    if (get_u32(tls + 32) != 0u) return 9;
    if (get_u32(xout_p + 0) != 0x120u || get_u32(xout_p + 4) != 0xBu) return 10;

    /* 1b. VSMS_MAPPING (0xC0084713) overwrites {0xC0, 0xC0} sentinel in xout_buf */
    memset(in_p, 0, 16); memset(out_p, 0, 16);
    xout_p[0] = 0u; xout_p[1] = 0u; xout_p[2] = 0xC0u; xout_p[3] = 0xC0u;
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (2u << 24));
    put_u32(tls + 4, 10u);
    encode_ab(tls + 8, in_va, 8ULL);
    encode_ab(tls + 20, out_va, 8ULL);
    encode_ab(tls + 32, xout_va, 4ULL);
    put_u32(tls + 48, 0x49434653u);
    put_u32(tls + 56, 12u); /* Ioctl3 */
    put_u32(tls + 64, ctrl_gpu_fd);
    put_u32(tls + 68, (3u << 30) | (8u << 16) | (0x47u << 8) | 0x13u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 54;
    if (xout_p[0] != 0u || xout_p[1] != 0u || xout_p[2] != 0u || xout_p[3] != 1u) return 55;

    /* 1c. ZBC_GET_ACTIVE_SLOT_MASK (0x80084714) */
    memset(out_p, 0, 16);
    if (nv_ioctl1(ctrl_gpu_fd, (2u << 30) | (8u << 16) | (0x47u << 8) | 0x14u, in_va, 8u, out_va, 8u) != 0) return 56;
    if (get_u32(out_p + 0) != 7u || get_u32(out_p + 4) != 1u) return 57;

    /* 2. INITIALIZE_EX + GET_VA_REGIONS (2-pass: Pass 1 buf+8==48 + Pass 2 Ioctl3) + BIND_CHANNEL */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 8, 0x20000u); /* big_page = 128 KiB */
    put_u64(in_p + 16, 0x200000000ULL);
    put_u64(in_p + 24, 0x3000000000ULL);
    put_u64(in_p + 32, 0x800000000ULL);
    if (nv_ioctl1(as_fd, (3u << 30) | (40u << 16) | (0x41u << 8) | 0x09u, in_va, 40u, out_va, 40u) != 0) return 11;

    memset(in_p, 0, 64);
    put_u32(in_p + 0, gpu_fd);
    if (nv_ioctl1(as_fd, (1u << 30) | (4u << 16) | (0x41u << 8) | 0x01u, in_va, 4u, out_va, 4u) != 0) return 12;

    /* Pass 1: 0xC0404108 with req_sz == 0 and no xout_buf must report 48 total bytes in buf+8 */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    if (nv_ioctl1(as_fd, (3u << 30) | (64u << 16) | (0x41u << 8) | 0x08u, in_va, 64u, out_va, 64u) != 0) return 58;
    if (get_u32(out_p + 8) != 48u) return 59;

    /* Pass 2: 0xC0404108 Ioctl3 with req_sz == 48 and xout_buf (48B) */
    memset(in_p, 0, 64); memset(out_p, 0, 64); memset(xout_p, 0, 64);
    put_u32(in_p + 8, 48u);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (2u << 24));
    put_u32(tls + 4, 10u);
    encode_ab(tls + 8, in_va, 64ULL);
    encode_ab(tls + 20, out_va, 64ULL);
    encode_ab(tls + 32, xout_va, 48ULL);
    put_u32(tls + 48, 0x49434653u);
    put_u32(tls + 56, 12u);
    put_u32(tls + 64, as_fd);
    put_u32(tls + 68, (3u << 30) | (64u << 16) | (0x41u << 8) | 0x08u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 13;
    if (get_u32(out_p + 8) != 48u || get_u64(xout_p + 0) != 0x200000000ULL ||
        get_u32(xout_p + 8) != 0x1000u ||
        get_u64(xout_p + 24) != 0x800000000ULL || get_u32(xout_p + 32) != 0x20000u) return 14;

    /* 3. Big-page ALLOC_SPACE + Fixed MAP_BUFFER_EX inside reservation + buffer_offset + GMMU resolve */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 4u);        /* 4 big pages = 0x80000 */
    put_u32(in_p + 4, 0x20000u);  /* big_page */
    if (nv_ioctl1(as_fd, (3u << 30) | (24u << 16) | (0x41u << 8) | 0x02u, in_va, 24u, out_va, 24u) != 0) return 15;
    uint64_t reserved_va = get_u64(out_p + 16);
    if (reserved_va < 0x800000000ULL) return 16;

    /* nvmap CREATE (0x10000) + ALLOC (addr = buf_va) */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 0x10000u);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (8u << 16) | (0x01u << 8) | 0x01u, in_va, 8u, out_va, 8u) != 0) return 17;
    uint32_t nvm_h = get_u32(out_p + 4);
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, nvm_h);
    put_u32(in_p + 12, 0x1000u);
    put_u64(in_p + 24, buf_va);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (32u << 16) | (0x01u << 8) | 0x04u, in_va, 32u, out_va, 32u) != 0) return 18;

    /* Fixed MAP_BUFFER_EX at reserved_va + 0x20000, buffer_offset = 0x2000, mapping_size = 0x4000 */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 1u); /* Fixed */
    put_u32(in_p + 8, nvm_h);
    put_u32(in_p + 12, 0x1000u);
    put_u64(in_p + 16, 0x2000ULL);
    put_u64(in_p + 24, 0x4000ULL);
    put_u64(in_p + 32, reserved_va + 0x20000ULL);
    if (nv_ioctl1(as_fd, (3u << 30) | (40u << 16) | (0x41u << 8) | 0x06u, in_va, 40u, out_va, 40u) != 0) return 19;
    if (get_u64(out_p + 32) != reserved_va + 0x20000ULL) return 20;

    uint64_t resolved_cpu = 0, avail = 0;
    if (hle_nvdrv_resolve_gpu_va(reserved_va + 0x20100ULL, &resolved_cpu, &avail) != 0) return 21;
    if (resolved_cpu != buf_va + 0x2100ULL || avail != 0x3F00ULL) return 22;

    /* REMAP (0x41/0x14) with 1 op at 0x1000000000ULL (page index = 0x80000 * 0x20000) and then unmap */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 4, nvm_h);
    put_u32(in_p + 8, 0u);
    put_u32(in_p + 12, 0x40000u); /* 0x40000 * 0x20000 = 0x800000000 */
    put_u32(in_p + 16, 1u);
    /* Wait: nvm_h is 0x10000 (< 0x20000), so create a 0x20000 nvmap for REMAP */
    put_u32(in_p + 0, 0x20000u);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (8u << 16) | (0x01u << 8) | 0x01u, in_va, 8u, out_va, 8u) != 0) return 23;
    uint32_t nvm_big = get_u32(out_p + 4);
    memset(in_p, 0, 64);
    put_u32(in_p + 0, nvm_big); put_u32(in_p + 12, 0x1000u); put_u64(in_p + 24, buf_va + 0x20000ULL);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (32u << 16) | (0x01u << 8) | 0x04u, in_va, 32u, out_va, 32u) != 0) return 24;
    memset(in_p, 0, 64);
    put_u32(in_p + 4, nvm_big); put_u32(in_p + 8, 0u); put_u32(in_p + 12, 0x80000u); put_u32(in_p + 16, 1u);
    if (nv_ioctl1(as_fd, (3u << 30) | (20u << 16) | (0x41u << 8) | 0x14u, in_va, 20u, out_va, 20u) != 0) return 25;
    if (hle_nvdrv_resolve_gpu_va(0x1000000000ULL + 0x400ULL, &resolved_cpu, &avail) != 0) return 26;
    if (resolved_cpu != buf_va + 0x20400ULL || avail != 0x1FC00ULL) return 27;

    /* 3b. REMAP (0xC0144114) per-op page size decoding: 4K (0x1000|0x4), 64K (0x2000), 128K (0x4000) */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 0x40000u);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (8u << 16) | (0x01u << 8) | 0x01u, in_va, 8u, out_va, 8u) != 0) return 60;
    uint32_t nvm_remap = get_u32(out_p + 4);
    memset(in_p, 0, 64);
    put_u32(in_p + 0, nvm_remap); put_u32(in_p + 12, 0x1000u); put_u64(in_p + 24, buf_va + 0x60000ULL);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (32u << 16) | (0x01u << 8) | 0x04u, in_va, 32u, out_va, 32u) != 0) return 61;

    /* 4 KiB op (flags = 0x1004, sparse bit preserved): 2 pages = 0x2000 at 0x210000000 */
    memset(in_p, 0, 64);
    put_u32(in_p + 0, 0x1004u);
    put_u32(in_p + 4, nvm_remap); put_u32(in_p + 8, 0u); put_u32(in_p + 12, 0x210000u); put_u32(in_p + 16, 2u);
    if (nv_ioctl1(as_fd, (3u << 30) | (20u << 16) | (0x41u << 8) | 0x14u, in_va, 20u, out_va, 20u) != 0) return 62;
    if (hle_nvdrv_resolve_gpu_va(0x210000000ULL + 0x100ULL, &resolved_cpu, &avail) != 0) return 63;
    if (resolved_cpu != buf_va + 0x60100ULL || avail != 0x1F00ULL) return 64;

    /* 64 KiB op (flags = 0x2000): 1 page = 0x10000 at 0x220000000, mem_off_pages = 1 (0x10000) */
    memset(in_p, 0, 64);
    put_u32(in_p + 0, 0x2000u);
    put_u32(in_p + 4, nvm_remap); put_u32(in_p + 8, 1u); put_u32(in_p + 12, 0x22000u); put_u32(in_p + 16, 1u);
    if (nv_ioctl1(as_fd, (3u << 30) | (20u << 16) | (0x41u << 8) | 0x14u, in_va, 20u, out_va, 20u) != 0) return 65;
    if (hle_nvdrv_resolve_gpu_va(0x220000000ULL + 0x200ULL, &resolved_cpu, &avail) != 0) return 66;
    if (resolved_cpu != buf_va + 0x70200ULL || avail != 0xFE00ULL) return 67;

    /* 128 KiB op (flags = 0x4000): 1 page = 0x20000 at 0x240000000, mem_off_pages = 1 (0x20000) */
    memset(in_p, 0, 64);
    put_u32(in_p + 0, 0x4000u);
    put_u32(in_p + 4, nvm_remap); put_u32(in_p + 8, 1u); put_u32(in_p + 12, 0x12000u); put_u32(in_p + 16, 1u);
    if (nv_ioctl1(as_fd, (3u << 30) | (20u << 16) | (0x41u << 8) | 0x14u, in_va, 20u, out_va, 20u) != 0) return 68;
    if (hle_nvdrv_resolve_gpu_va(0x240000000ULL + 0x300ULL, &resolved_cpu, &avail) != 0) return 69;
    if (resolved_cpu != buf_va + 0x80300ULL || avail != 0x1FD00ULL) return 70;

    /* 4. >256 maps capacity test (map 400 small nvmap objects) */
    for (uint32_t k = 0; k < 400u; k++) {
        memset(in_p, 0, 64); memset(out_p, 0, 64);
        put_u32(in_p + 0, 0x1000u);
        if (nv_ioctl1(nvmap_fd, (3u << 30) | (8u << 16) | (0x01u << 8) | 0x01u, in_va, 8u, out_va, 8u) != 0) return 28;
        uint32_t hk = get_u32(out_p + 4);
        memset(in_p, 0, 64);
        put_u32(in_p + 0, hk); put_u32(in_p + 12, 0x1000u); put_u64(in_p + 24, buf_va + 0x40000ULL);
        if (nv_ioctl1(nvmap_fd, (3u << 30) | (32u << 16) | (0x01u << 8) | 0x04u, in_va, 32u, out_va, 32u) != 0) return 29;
        memset(in_p, 0, 64); memset(out_p, 0, 64);
        put_u32(in_p + 8, hk);
        if (nv_ioctl1(as_fd, (3u << 30) | (40u << 16) | (0x41u << 8) | 0x06u, in_va, 40u, out_va, 40u) != 0) return 30;
    }

    /* 5. ALLOC_GPFIFO_EX (0x18) + SUBMIT_GPFIFO_EX (0x1B) via Ioctl2 (>4096B = 600 entries) */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 1024u);
    if (nv_ioctl1(gpu_fd, (3u << 30) | (32u << 16) | (0x48u << 8) | 0x18u, in_va, 32u, out_va, 32u) != 0) return 31;
    uint32_t sp_id = get_u32(out_p + 12);
    if (sp_id == 0u) return 32;

    uint32_t n_ents = 600u; /* 4800 bytes > 4096 scratch */
    for (uint32_t i = 0; i < n_ents; i++) {
        uint64_t ent = (reserved_va + 0x20000ULL) | ((uint64_t)(4u + i) << 42);
        put_u64(xin_p + (size_t)i * 8u, ent);
    }
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 8, n_ents);
    put_u32(in_p + 12, 2u); /* FenceIncrement */
    memset(tls, 0, sizeof(tls));
    /* Ioctl2 (cmd_id == 11) with A[0]=header, X[0]=dummy or X[1]=entries via A[1]/X[1] */
    put_u32(tls + 0, 4u | (2u << 16) | (2u << 20) | (1u << 24));
    put_u32(tls + 4, 10u);
    encode_x(tls + 8, 0ULL, 0ULL, 0u);
    encode_x(tls + 16, xin_va, (uint64_t)n_ents * 8ULL, 1u);
    encode_ab(tls + 24, in_va, 24ULL);
    encode_ab(tls + 36, 0ULL, 0ULL);
    encode_ab(tls + 48, out_va, 24ULL);
    /* 2*8 + 3*12 = 52 -> align16 = 64 */
    put_u32(tls + 64, 0x49434653u);
    put_u32(tls + 72, 11u); /* Ioctl2 */
    put_u32(tls + 80, gpu_fd);
    put_u32(tls + 84, (3u << 30) | (24u << 16) | (0x48u << 8) | 0x1Bu);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 33;
    if (g_submit_calls != 1 || g_last_submit_bytes != (size_t)n_ents * 8u) return 34;
    if (g_last_first_entry != ((reserved_va + 0x20000ULL) | (4ULL << 42))) return 35;
    if (g_last_last_entry != ((reserved_va + 0x20000ULL) | ((uint64_t)(4u + n_ents - 1u) << 42))) return 36;
    if (get_u32(out_p + 16) != sp_id || get_u32(out_p + 20) != 2u) return 37;

    /* 5b. SUBMIT_GPFIFO_EX retry (0xC018481C) via Ioctl2 */
    put_u64(xin_p, (reserved_va + 0x20000ULL) | (99ULL << 42));
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 8, 1u);
    put_u32(in_p + 12, 2u); /* FenceIncrement */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (2u << 16) | (2u << 20) | (1u << 24));
    put_u32(tls + 4, 10u);
    encode_x(tls + 8, 0ULL, 0ULL, 0u);
    encode_x(tls + 16, xin_va, 8ULL, 1u);
    encode_ab(tls + 24, in_va, 24ULL);
    encode_ab(tls + 36, 0ULL, 0ULL);
    encode_ab(tls + 48, out_va, 24ULL);
    put_u32(tls + 64, 0x49434653u);
    put_u32(tls + 72, 11u); /* Ioctl2 */
    put_u32(tls + 80, gpu_fd);
    put_u32(tls + 84, (3u << 30) | (24u << 16) | (0x48u << 8) | 0x1Cu);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 71;
    if (g_submit_calls != 2 || g_last_submit_bytes != 8u) return 72;
    if (g_last_first_entry != ((reserved_va + 0x20000ULL) | (99ULL << 42))) return 73;
    if (get_u32(out_p + 16) != sp_id || get_u32(out_p + 20) != 4u) return 74;

    /* 6. nvhost-ctrl syncpoint counters & QueryEvent distinct handles */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, sp_id);
    if (nv_ioctl1(ctrl_fd, (3u << 30) | (8u << 16) | (0x00u << 8) | 0x14u, in_va, 8u, out_va, 8u) != 0) return 38;
    if (get_u32(out_p + 4) != 4u) return 39;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 4u); /* QueryEvent */
    put_u32(tls + 32, ctrl_fd); put_u32(tls + 36, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 40;
    uint32_t ev_ctrl0 = get_u32(tls + 12);

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 4u); /* QueryEvent on gpu_fd */
    put_u32(tls + 32, gpu_fd); put_u32(tls + 36, 1u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0 || get_u32(tls + 32) != 0u) return 41;
    uint32_t ev_gpu1 = get_u32(tls + 12);
    if (ev_ctrl0 == 0u || ev_gpu1 == 0u || ev_ctrl0 == ev_gpu1 ||
        ev_ctrl0 == HLE_HANDLE_VI_VSYNC_EVENT || ev_gpu1 == HLE_HANDLE_VI_VSYNC_EVENT) return 42;

    /* 7. VI SET_PREALLOCATED_BUFFER + DEQUEUE/CANCEL/QUEUE + DestroyStrayLayer(2031) */
    uint8_t gb[0x90];
    memset(gb, 0, sizeof(gb));
    put_u32(gb + 0x00, 0x47424652u); /* GBFR */
    put_u32(gb + 0x04, 1280u);
    put_u32(gb + 0x08, 720u);
    put_u32(gb + 0x0C, 1280u);
    put_u32(gb + 0x10, 1u);
    put_u32(gb + 0x74, nvm_h);
    put_u32(gb + 0x78, 0x400u);

    /* Preallocate both slot 0 and slot 1 before consecutive DEQUEUE_BUFFER calls */
    if (vi_prealloc_slot(in_p, in_va, out_p, out_va, 0u, gb, sizeof(gb)) != 0) return 43;
    if (vi_prealloc_slot(in_p, in_va, out_p, out_va, 1u, gb, sizeof(gb)) != 0) return 43;

    /* Dequeue twice -> slot 0 then slot 1; cancel slot 1 -> next dequeue gets slot 1 again */
    uint32_t d_args[5] = { 0u, 1280u, 720u, 1u, 0u };
    size_t d_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", d_args, 5u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, d_len); encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 3u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0 || get_u32(out_p + 16) != 0u) return 44;

    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, d_len); encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 3u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0 || get_u32(out_p + 16) != 1u) return 45;

    uint32_t cancel_slot = 1u;
    size_t c_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", &cancel_slot, 1u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, c_len); encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 8u); /* CANCEL_BUFFER */
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 46;

    /* Clear VI_BUFFER_EVENT then QUEUE_BUFFER slot 0 -> triggers present and re-signals VI_BUFFER_EVENT */
    r[0] = HLE_HANDLE_VI_BUFFER_EVENT;
    hle_svc_dispatch(HLE_SVC_CLEAR_EVENT, r);

    uint32_t q_args[3] = { 0u, 0u, 0u };
    size_t q_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", q_args, 3u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, q_len); encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 7u); /* QUEUE_BUFFER */
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 47;
    if (g_present_calls != 1 || g_last_present_slot != 0u) return 48;

    uint32_t qs = 99u, qh = 0u, qoff = 0u, qw = 0u, qht = 0u, qstr = 0u, qfmt = 0u;
    uint64_t qcpu = 0ULL;
    if (hle_vi_get_last_queued_frame(&qs, &qh, &qoff, &qw, &qht, &qstr, &qfmt, &qcpu) != 0) return 49;
    if (qs != 0u || qh != nvm_h || qoff != 0x400u || qw != 1280u || qht != 720u || qcpu != buf_va + 0x400ULL) return 50;

    /* Verify VI_BUFFER_EVENT was re-signaled (wait with timeout=0 succeeds) */
    put_u32(in_p, HLE_HANDLE_VI_BUFFER_EVENT);
    r[0] = 0ULL; r[1] = in_va; r[2] = 1ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, r) != 0ULL) return 51;

    /* DestroyStrayLayer (cmd_id == 2031) must NOT call present */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 2031u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_DISPLAY, tls, sizeof(tls)) != 0) return 52;
    if (g_present_calls != 1) return 53;

    /* 7b. QUEUE_BUFFER with 8-byte FlattenableHelper prefix {flat_size=0x54, fd_count=0} */
    uint32_t q_flat_words[24];
    memset(q_flat_words, 0, sizeof(q_flat_words));
    q_flat_words[0]  = 0u;          /* slot */
    q_flat_words[1]  = 0x54u;       /* flat_size (0x30 QueueBufferInput + 0x24 Fence) */
    q_flat_words[2]  = 0u;          /* fd_count */
    q_flat_words[3]  = 0x11223344u; /* timestamp lo */
    q_flat_words[4]  = 0x00000005u; /* timestamp hi */
    q_flat_words[5]  = 1u;          /* is_auto_timestamp */
    q_flat_words[6]  = 10u;         /* crop.left */
    q_flat_words[7]  = 20u;         /* crop.top */
    q_flat_words[8]  = 1270u;       /* crop.right */
    q_flat_words[9]  = 700u;        /* crop.bottom */
    q_flat_words[10] = 2u;          /* scaling_mode */
    q_flat_words[11] = 4u;          /* transform */
    size_t qf_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", q_flat_words, 24u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, qf_len); encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 7u); /* QUEUE_BUFFER */
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 75;
    if (g_present_calls != 2 || g_last_present_slot != 0u) return 76;

    int64_t qts = 0LL;
    int32_t qcrop[4] = { 0, 0, 0, 0 };
    uint32_t qscale = 0u, qxform = 0u;
    if (hle_vi_get_last_queued_meta(&qts, qcrop, &qscale, &qxform) != 0) return 77;
    if (qts != 0x0000000511223344LL || qcrop[0] != 10 || qcrop[1] != 20 ||
        qcrop[2] != 1270 || qcrop[3] != 700 || qscale != 2u || qxform != 4u) return 78;

    /* 7c. QUEUE_BUFFER legacy unprefixed parcel (rem=0x24 < 0x4C) remains compatible */
    uint32_t q_leg_words[10] = {
        0u, 0xAABBCCDDu, 0x00000001u, 0u, 1u, 2u, 640u, 360u, 1u, 3u
    };
    size_t ql_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", q_leg_words, 10u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, ql_len); encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 7u); /* QUEUE_BUFFER */
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 79;
    if (hle_vi_get_last_queued_meta(&qts, qcrop, &qscale, &qxform) != 0) return 80;
    if (qts != 0x00000001AABBCCDDLL || qcrop[0] != 1 || qcrop[1] != 2 ||
        qcrop[2] != 640 || qcrop[3] != 360 || qscale != 1u || qxform != 3u) return 81;

    /* 7d. vi_parse_nv_graphic_buffer fallback: gb+0x74 == 0 -> native_handle+0x10 (gb+0x2C) */
    uint8_t gb_fb[0x90];
    memset(gb_fb, 0, sizeof(gb_fb));
    put_u32(gb_fb + 0x00, 0x47424652u);
    put_u32(gb_fb + 0x04, 1280u);
    put_u32(gb_fb + 0x08, 720u);
    put_u32(gb_fb + 0x0C, 1280u);
    put_u32(gb_fb + 0x10, 1u);
    put_u32(gb_fb + 0x2C, nvm_h); /* native_handle+0x10 */
    put_u32(gb_fb + 0x74, 0u);    /* zero surface hMem triggers fallback */
    put_u32(gb_fb + 0x78, 0x400u);

    uint32_t pre_fb_words[4 + 0x90 / 4];
    pre_fb_words[0] = 2u;    /* slot 2 */
    pre_fb_words[1] = 1u;    /* non_null */
    pre_fb_words[2] = 0x90u; /* flat_sz low */
    pre_fb_words[3] = 0u;    /* flat_sz high */
    memcpy(&pre_fb_words[4], gb_fb, sizeof(gb_fb));
    size_t pfb_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", pre_fb_words, 4u + 0x90u / 4u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, pfb_len); encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 14u); /* SET_PREALLOCATED_BUFFER */
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 82;

    q_flat_words[0] = 2u;
    qf_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", q_flat_words, 24u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, qf_len); encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 7u); /* QUEUE_BUFFER */
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 83;
    if (hle_vi_get_last_queued_frame(&qs, &qh, &qoff, &qw, &qht, &qstr, &qfmt, &qcpu) != 0) return 84;
    if (qs != 2u || qh != nvm_h || qoff != 0x400u || qcpu != buf_va + 0x400ULL) return 85;

    /* 7e. Short 0x30-byte GraphicBuffer (< 0x7C) still resolves nvmap_handle at gb+0x2C */
    uint8_t gb_short[0x30];
    memset(gb_short, 0, sizeof(gb_short));
    put_u32(gb_short + 0x00, 0x47424652u);
    put_u32(gb_short + 0x04, 1280u);
    put_u32(gb_short + 0x08, 720u);
    put_u32(gb_short + 0x0C, 1280u);
    put_u32(gb_short + 0x10, 1u);
    put_u32(gb_short + 0x2C, nvm_h);

    uint32_t pre_short_words[4 + 0x30 / 4];
    pre_short_words[0] = 2u;
    pre_short_words[1] = 1u;
    pre_short_words[2] = 0x30u;
    pre_short_words[3] = 0u;
    memcpy(&pre_short_words[4], gb_short, sizeof(gb_short));
    size_t ps_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", pre_short_words, 4u + 0x30u / 4u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, ps_len); encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 14u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 86;

    qf_len = build_parcel(in_p, "android.gui.IGraphicBufferProducer", q_flat_words, 24u);
    memset(tls, 0, sizeof(tls)); memset(out_p, 0, 0x100);
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24)); put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, qf_len); encode_ab(tls + 20, out_va, 0x100ULL);
    put_u32(tls + 32, 0x49434653u); put_u32(tls + 40, 0u);
    put_u32(tls + 48, 1u); put_u32(tls + 52, 7u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_VI_BINDER, tls, sizeof(tls)) != 0) return 87;
    if (hle_vi_get_last_queued_frame(&qs, &qh, &qoff, &qw, &qht, &qstr, &qfmt, &qcpu) != 0) return 88;
    if (qs != 2u || qh != nvm_h || qoff != 0u || qcpu != buf_va) return 89;

    /* 7f. DISCONNECT clears preallocated slots; DEQUEUE/QUEUE/QUERY restrict to preallocated slots */
    if (vi_binder_call(in_p, in_va, out_p, out_va, 11u, NULL, 0u) != 0 ||
        get_u32(out_p + 16) != 0u) return 90;
    for (uint32_t s = 0u; s < 3u; s++) {
        if (vi_binder_call(in_p, in_va, out_p, out_va, 1u, &s, 1u) != 0 ||
            get_u32(out_p + 16) != 0u || get_u32(out_p + 20) != (uint32_t)-19) return 91;
    }

    if (vi_prealloc_slot(in_p, in_va, out_p, out_va, 0u, gb, sizeof(gb)) != 0) return 92;
    if (vi_prealloc_slot(in_p, in_va, out_p, out_va, 1u, gb, sizeof(gb)) != 0) return 93;

    uint32_t q_what = 12u;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 9u, &q_what, 1u) != 0 ||
        get_u32(out_p + 16) != 2u || get_u32(out_p + 20) != 0u) return 94;

    uint32_t d_words[5] = { 0u, 1280u, 720u, 1u, 0u };
    uint32_t q_words[3] = { 0u, 0u, 0u };
    const uint32_t expected_cycle[3] = { 0u, 1u, 0u };
    for (uint32_t k = 0u; k < 3u; k++) {
        if (vi_binder_call(in_p, in_va, out_p, out_va, 3u, d_words, 5u) != 0 ||
            get_u32(out_p + 16) != expected_cycle[k] ||
            get_u32(out_p + 68) != 0u) return 95;
        q_words[0] = expected_cycle[k];
        if (vi_binder_call(in_p, in_va, out_p, out_va, 7u, q_words, 3u) != 0 ||
            get_u32(out_p + 32) != 0u) return 96;
    }

    uint32_t req_slot2 = 2u;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 1u, &req_slot2, 1u) != 0 ||
        get_u32(out_p + 16) != 0u ||
        get_u32(out_p + 20) != (uint32_t)-19) return 97;

    if (vi_binder_call(in_p, in_va, out_p, out_va, 3u, d_words, 5u) != 0 ||
        get_u32(out_p + 16) != 1u || get_u32(out_p + 68) != 0u) return 98;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 3u, d_words, 5u) != 0 ||
        get_u32(out_p + 16) != 0u || get_u32(out_p + 68) != 0u) return 99;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 3u, d_words, 5u) != 0 ||
        get_u32(out_p + 68) != (uint32_t)-11) return 100;

    uint32_t c_slot0 = 0u, c_slot1 = 1u;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 8u, &c_slot0, 1u) != 0 ||
        get_u32(out_p + 16) != 0u) return 101;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 8u, &c_slot1, 1u) != 0 ||
        get_u32(out_p + 16) != 0u) return 102;
    if (vi_prealloc_slot(in_p, in_va, out_p, out_va, 3u, gb, sizeof(gb)) != 0) return 103;
    q_words[0] = 3u;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 7u, q_words, 3u) != 0 ||
        get_u32(out_p + 32) != 0u) return 104;
    if (hle_vi_get_last_queued_frame(&qs, &qh, &qoff, &qw, &qht, &qstr, &qfmt, &qcpu) != 0 ||
        qs != 3u) return 105;

    if (vi_prealloc_slot(in_p, in_va, out_p, out_va, 0u, NULL, 0u) != 0) return 106;
    if (vi_prealloc_slot(in_p, in_va, out_p, out_va, 1u, NULL, 0u) != 0) return 107;
    uint32_t req_slot0 = 0u;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 1u, &req_slot0, 1u) != 0 ||
        get_u32(out_p + 20) != (uint32_t)-19) return 108;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 9u, &q_what, 1u) != 0 ||
        get_u32(out_p + 16) != 1u) return 109;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 3u, d_words, 5u) != 0 ||
        get_u32(out_p + 16) != 3u || get_u32(out_p + 68) != 0u) return 110;
    if (vi_binder_call(in_p, in_va, out_p, out_va, 3u, d_words, 5u) != 0 ||
        get_u32(out_p + 68) != (uint32_t)-11) return 111;

    hle_vi_reset();
    uint8_t gb_1080[0x90];
    memcpy(gb_1080, gb, sizeof(gb_1080));
    put_u32(gb_1080 + 0x04, 1920u);
    put_u32(gb_1080 + 0x08, 1080u);
    put_u32(gb_1080 + 0x0C, 1920u);
    put_u32(gb_1080 + 0x10, 5u);
    if (vi_prealloc_slot(in_p, in_va, out_p, out_va, 2u, gb_1080, sizeof(gb_1080)) != 0) return 112;
    const uint32_t q_checks[4][2] = { { 0u, 1920u }, { 1u, 1080u }, { 2u, 5u }, { 12u, 1u } };
    for (uint32_t i = 0u; i < 4u; i++) {
        uint32_t wq = q_checks[i][0];
        if (vi_binder_call(in_p, in_va, out_p, out_va, 9u, &wq, 1u) != 0 ||
            get_u32(out_p + 16) != q_checks[i][1] || get_u32(out_p + 20) != 0u) return 113;
    }

    munmap(arena, arena_sz);
    printf("NVDRV_VI_HLE_UNIT_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_nvdrv_vi.c"
            bin_file = tdp / "test_nvdrv_vi"
            c_file.write_text(harness, encoding="utf-8")
            cmd = [
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                *HLE_SRCS,
                "-o", str(bin_file),
            ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("NVDRV_VI_HLE_UNIT_OK", out)

    def test_nvdrv_map_buffer_ex_flags_0x100_unit(self):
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

extern int hle_nvdrv_resolve_gpu_va(uint64_t gpu_va, uint64_t *out_cpu_va, uint64_t *out_avail_bytes);

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
};
const size_t GUEST_WINDOWS_COUNT = 1;

int hle_svc_am_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_sys_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_svc_am_reset(void) {}
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}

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

static int nv_open(uint8_t *in_p, uint64_t in_va, const char *path, uint32_t *out_fd) {
    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    size_t plen = strlen(path) + 1u;
    memcpy(in_p, path, plen);
    put_u32(tls + 0, 4u | (1u << 20));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, plen);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return -1;
    if (get_u32(tls + 36) != 0u) return -2;
    *out_fd = get_u32(tls + 32);
    return 0;
}

static uint32_t nv_ioctl1(uint32_t fd, uint32_t cmd, uint64_t in_va, size_t in_sz, uint64_t out_va, size_t out_sz) {
    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, in_sz);
    encode_ab(tls + 20, out_va, out_sz);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 1u);
    put_u32(tls + 48, fd);
    put_u32(tls + 52, cmd);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return 0xFFFFFFFFu;
    return get_u32(tls + 32);
}

static uint32_t map_buffer_ex(
    uint32_t as_fd,
    uint8_t *in_p,
    uint64_t in_va,
    uint8_t *out_p,
    uint64_t out_va,
    uint32_t flags,
    uint32_t handle,
    uint32_t page_sz,
    uint64_t buf_off,
    uint64_t map_sz,
    uint64_t want
) {
    memset(in_p, 0, 64);
    memset(out_p, 0, 64);
    put_u32(in_p + 0, flags);
    put_u32(in_p + 8, handle);
    put_u32(in_p + 12, page_sz);
    put_u64(in_p + 16, buf_off);
    put_u64(in_p + 24, map_sz);
    put_u64(in_p + 32, want);
    return nv_ioctl1(as_fd, (3u << 30) | (40u << 16) | (0x41u << 8) | 0x06u, in_va, 40u, out_va, 40u);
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

    uint64_t in_va  = HLE_GUEST_STACK_BASE + 0x1000ULL;
    uint64_t out_va = HLE_GUEST_STACK_BASE + 0x2000ULL;
    uint64_t buf_va = HLE_GUEST_STACK_BASE + 0x10000ULL;
    uint8_t *in_p   = arena + in_va;
    uint8_t *out_p  = arena + out_va;

    uint32_t nvmap_fd = 0u, as_fd = 0u;
    if (nv_open(in_p, in_va, "/dev/nvmap", &nvmap_fd) != 0) return 4;
    if (nv_open(in_p, in_va, "/dev/nvhost-as-gpu", &as_fd) != 0) return 5;

    const uint64_t va_lo = 0x200000000ULL;
    const uint64_t va_hi = 0x3000000000ULL;
    const uint64_t va_split = 0x800000000ULL;
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 8, 0x20000u);
    put_u64(in_p + 16, va_lo);
    put_u64(in_p + 24, va_hi);
    put_u64(in_p + 32, va_split);
    if (nv_ioctl1(as_fd, (3u << 30) | (40u << 16) | (0x41u << 8) | 0x09u, in_va, 40u, out_va, 40u) != 0u) return 6;

    /* Create and allocate a 0x40000 nvmap object at buf_va */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 0x40000u);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (8u << 16) | (0x01u << 8) | 0x01u, in_va, 8u, out_va, 8u) != 0u) return 7;
    uint32_t nvm_h = get_u32(out_p + 4);
    if (nvm_h == 0u) return 8;

    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, nvm_h);
    put_u32(in_p + 12, 0x1000u);
    put_u64(in_p + 24, buf_va);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (32u << 16) | (0x01u << 8) | 0x04u, in_va, 32u, out_va, 32u) != 0u) return 9;

    /* 1. Dynamic MAP_BUFFER_EX with flags=0x100, want=0 (small page region) */
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0x100u, nvm_h, 0x1000u, 0x2000ULL, 0x10000ULL, 0ULL) != 0u) return 10;
    uint64_t dyn_va = get_u64(out_p + 32);
    if (dyn_va < va_lo || dyn_va >= va_split) return 11;

    uint64_t resolved_cpu = 0ULL, avail = 0ULL;
    if (hle_nvdrv_resolve_gpu_va(dyn_va + 0x100ULL, &resolved_cpu, &avail) != 0) return 12;
    if (resolved_cpu != buf_va + 0x2100ULL || avail != 0xFF00ULL) return 13;

    /* 2. Dynamic MAP_BUFFER_EX with flags=0x100, want=0 (big page pool) */
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0x100u, nvm_h, 0x20000u, 0ULL, 0x20000ULL, 0ULL) != 0u) return 14;
    uint64_t big_va = get_u64(out_p + 32);
    if (big_va < va_split || big_va >= va_hi) return 15;
    if (hle_nvdrv_resolve_gpu_va(big_va + 0x400ULL, &resolved_cpu, &avail) != 0) return 16;
    if (resolved_cpu != buf_va + 0x400ULL || avail != 0x1FC00ULL) return 17;

    /* 3. FIXED_OFFSET (bit 0) + 0x100 with want=0 must still fail with HLE_NV_EVAL (11) */
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0x101u, nvm_h, 0x1000u, 0ULL, 0x1000ULL, 0ULL) != 11u) return 18;
    if (get_u64(out_p + 32) != 0ULL) return 19;

    /* 4. In-place modify: flags=0x100, handle=0, want=existing_va (subrange & full range) */
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0x100u, 0u, 0u, 0x1000ULL, 0x4000ULL, dyn_va + 0x1000ULL) != 0u) return 20;
    if (get_u64(out_p + 32) != dyn_va + 0x1000ULL) return 21;

    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0x100u, 0u, 0u, 0ULL, 0ULL, big_va) != 0u) return 22;
    if (get_u64(out_p + 32) != big_va) return 23;

    /* Existing GPU->CPU VA mapping remains intact after in-place page-kind modify */
    if (hle_nvdrv_resolve_gpu_va(dyn_va + 0x100ULL, &resolved_cpu, &avail) != 0) return 24;
    if (resolved_cpu != buf_va + 0x2100ULL || avail != 0xFF00ULL) return 25;

    /* 5. In-place modify out-of-bounds or want=0 must return HLE_NV_EVAL (11) and zero offset 32 */
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0x100u, 0u, 0u, 0ULL, 0x1000ULL, va_lo - 0x1000ULL) != 11u ||
        get_u64(out_p + 32) != 0ULL) return 26;
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0x100u, 0u, 0u, 0ULL, 0x1000ULL, va_hi + 0x1000ULL) != 11u ||
        get_u64(out_p + 32) != 0ULL) return 27;
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0x100u, 0u, 0u, 0ULL, 0x2000ULL, va_hi - 0x1000ULL) != 11u ||
        get_u64(out_p + 32) != 0ULL) return 28;
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0x100u, 0u, 0u, 0ULL, 0x1000ULL, 0ULL) != 11u ||
        get_u64(out_p + 32) != 0ULL) return 29;

    /* 6. Overlap-replacing map with flags=0x100, handle!=0, want!=0 still updates GPU->CPU mapping */
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0x100u, nvm_h, 0x1000u, 0x8000ULL, 0x4000ULL, dyn_va + 0x2000ULL) != 0u) return 30;
    if (get_u64(out_p + 32) != dyn_va + 0x2000ULL) return 31;
    if (hle_nvdrv_resolve_gpu_va(dyn_va + 0x2100ULL, &resolved_cpu, &avail) != 0) return 32;
    if (resolved_cpu != buf_va + 0x8100ULL || avail != 0x3F00ULL) return 33;

    /* 7. 64 KiB big-page MAP_BUFFER_EX on a 4 KiB-sized nvmap (0x2000 -> aligned 0x10000) */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 0x2000u);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (8u << 16) | (0x01u << 8) | 0x01u, in_va, 8u, out_va, 8u) != 0u) return 34;
    uint32_t small_h = get_u32(out_p + 4);
    if (small_h == 0u) return 35;

    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, small_h);
    put_u32(in_p + 12, 0x1000u);
    put_u64(in_p + 24, buf_va + 0x10000ULL);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (32u << 16) | (0x01u << 8) | 0x04u, in_va, 32u, out_va, 32u) != 0u) return 36;

    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0u, small_h, 0x10000u, 0ULL, 0x10000ULL, 0ULL) != 0u) return 37;
    uint64_t big64_va = get_u64(out_p + 32);
    if (big64_va == 0ULL || (big64_va & 0xFFFFULL) != 0ULL) return 38;
    if (hle_nvdrv_resolve_gpu_va(big64_va + 0x100ULL, &resolved_cpu, &avail) != 0) return 39;
    if (resolved_cpu != buf_va + 0x10100ULL || avail != 0xFF00ULL) return 40;

    /* Genuinely oversized big-page map_sz (0x20000 > align_up(0x2000, 0x10000)) fails with HLE_NV_EVAL (11) */
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0u, small_h, 0x10000u, 0ULL, 0x20000ULL, 0ULL) != 11u ||
        get_u64(out_p + 32) != 0ULL) return 41;

    /* Zero remaining bytes (buffer_offset == m->size) with non-zero map_sz still fails */
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      0u, small_h, 0x10000u, 0x2000ULL, 0x10000ULL, 0ULL) != 11u ||
        get_u64(out_p + 32) != 0ULL) return 42;

    /* 8. REMAP with 64 KiB page (flags=0x2000) on 0x2000 nvmap: 1 page succeeds, 2 pages fails */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 0x2000u); /* flags=0x2000 -> pg=0x10000 */
    put_u32(in_p + 4, small_h);
    put_u32(in_p + 8, 0u);
    put_u32(in_p + 12, (uint32_t)(big64_va / 0x10000ULL));
    put_u32(in_p + 16, 1u);
    if (nv_ioctl1(as_fd, (3u << 30) | (20u << 16) | (0x41u << 8) | 0x14u, in_va, 20u, out_va, 20u) != 0u) return 43;

    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 0x2000u);
    put_u32(in_p + 4, small_h);
    put_u32(in_p + 8, 0u);
    put_u32(in_p + 12, (uint32_t)(big64_va / 0x10000ULL));
    put_u32(in_p + 16, 2u);
    if (nv_ioctl1(as_fd, (3u << 30) | (20u << 16) | (0x41u << 8) | 0x14u, in_va, 20u, out_va, 20u) != 11u) return 44;

    /* 9. Fixed (flags=1u) MAP_BUFFER_EX overlapping an existing mapping replaces it cleanly */
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      1u, nvm_h, 0x1000u, 0x10000ULL, 0x4000ULL, dyn_va + 0x2000ULL) != 0u) return 45;
    if (get_u64(out_p + 32) != dyn_va + 0x2000ULL) return 46;
    if (hle_nvdrv_resolve_gpu_va(dyn_va + 0x2100ULL, &resolved_cpu, &avail) != 0) return 47;
    if (resolved_cpu != buf_va + 0x10100ULL || avail != 0x3F00ULL) return 48;

    /* 10. ALLOC_SPACE + Fixed MAP_BUFFER_EX + FREE_SPACE clears all as_maps inside freed range */
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 4u);
    put_u32(in_p + 4, 0x1000u);
    if (nv_ioctl1(as_fd, (3u << 30) | (24u << 16) | (0x41u << 8) | 0x02u, in_va, 24u, out_va, 24u) != 0u) return 49;
    uint64_t space_va = get_u64(out_p + 16);
    if (space_va == 0ULL) return 50;
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va,
                      1u, nvm_h, 0x1000u, 0ULL, 0x2000ULL, space_va + 0x1000ULL) != 0u) return 51;
    if (hle_nvdrv_resolve_gpu_va(space_va + 0x1100ULL, &resolved_cpu, &avail) != 0) return 52;
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u64(in_p + 0, space_va);
    put_u32(in_p + 8, 4u);
    put_u32(in_p + 12, 0x1000u);
    if (nv_ioctl1(as_fd, (3u << 30) | (16u << 16) | (0x41u << 8) | 0x03u, in_va, 16u, out_va, 16u) != 0u) return 53;
    if (hle_nvdrv_resolve_gpu_va(space_va + 0x1100ULL, &resolved_cpu, &avail) == 0) return 54;

    /* 11. SUBMIT_GPFIFO syncpt flags: 0x02u (+2), 0x102u (+2+val), out flags=0, 0x101u -> EINVAL(4) */
    uint32_t gpu_fd = 0u;
    if (nv_open(in_p, in_va, "/dev/nvhost-gpu", &gpu_fd) != 0) return 55;
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, 64u);
    if (nv_ioctl1(gpu_fd, (3u << 30) | (24u << 16) | (0x48u << 8) | 0x18u, in_va, 24u, out_va, 24u) != 0u) return 56;
    uint32_t g_syncpt = get_u32(out_p + 12);
    if (g_syncpt == 0u) return 57;

    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 12, 0x02u); /* FenceIncrement */
    if (nv_ioctl1(gpu_fd, (3u << 30) | (24u << 16) | (0x48u << 8) | 0x08u, in_va, 24u, out_va, 24u) != 0u) return 58;
    if (get_u32(out_p + 12) != 0u || get_u32(out_p + 16) != g_syncpt || get_u32(out_p + 20) != 2u) return 59;

    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 12, 0x102u); /* FenceIncrement | IncrementWithValue */
    put_u32(in_p + 20, 3u);
    if (nv_ioctl1(gpu_fd, (3u << 30) | (24u << 16) | (0x48u << 8) | 0x08u, in_va, 24u, out_va, 24u) != 0u) return 60;
    if (get_u32(out_p + 12) != 0u || get_u32(out_p + 16) != g_syncpt || get_u32(out_p + 20) != 7u) return 61;

    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 12, 0x101u); /* FenceWait | IncrementWithValue -> EINVAL(4) */
    put_u32(in_p + 20, 1u);
    if (nv_ioctl1(gpu_fd, (3u << 30) | (24u << 16) | (0x48u << 8) | 0x08u, in_va, 24u, out_va, 24u) != 4u) return 62;

    munmap(arena, (size_t)arena_sz);
    printf("NVDRV_MAP_BUFFER_EX_0X100_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_nv_map_ex.c"
            c_file.write_text(harness, encoding="utf-8")
            if sys.platform == "win32":
                exe_file = tdp / "test_nv_map_ex.exe"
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
                    *NVDRV_UNIT_SRCS,
                    "-lws2_32", "-o", str(exe_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(exe_file)], text=True).strip()
            else:
                bin_file = tdp / "test_nv_map_ex"
                cmd = [
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    f"-I{RUNNER_DIR / 'src'}",
                    str(c_file),
                    *NVDRV_UNIT_SRCS,
                    "-ldl", "-lm", "-o", str(bin_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("NVDRV_MAP_BUFFER_EX_0X100_OK", out)

    def test_nvdrv_sorted_gmmu_tlb_stress_unit(self):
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

extern int hle_nvdrv_resolve_gpu_va(uint64_t gpu_va, uint64_t *out_cpu_va, uint64_t *out_avail_bytes);

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
};
const size_t GUEST_WINDOWS_COUNT = 1;

int hle_svc_am_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_sys_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_svc_am_reset(void) {}
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}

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

static int nv_open(uint8_t *in_p, uint64_t in_va, const char *path, uint32_t *out_fd) {
    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    size_t plen = strlen(path) + 1u;
    memcpy(in_p, path, plen);
    put_u32(tls + 0, 4u | (1u << 20));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, plen);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return -1;
    if (get_u32(tls + 36) != 0u) return -2;
    *out_fd = get_u32(tls + 32);
    return 0;
}

static uint32_t nv_ioctl1(uint32_t fd, uint32_t cmd, uint64_t in_va, size_t in_sz, uint64_t out_va, size_t out_sz) {
    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, in_sz);
    encode_ab(tls + 20, out_va, out_sz);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 1u);
    put_u32(tls + 48, fd);
    put_u32(tls + 52, cmd);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return 0xFFFFFFFFu;
    return get_u32(tls + 32);
}

static uint32_t nvmap_create(uint32_t nvmap_fd, uint8_t *in_p, uint64_t in_va, uint8_t *out_p, uint64_t out_va, uint32_t size, uint32_t *out_h) {
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, size);
    uint32_t rc = nv_ioctl1(nvmap_fd, (3u << 30) | (8u << 16) | (0x01u << 8) | 0x01u, in_va, 8u, out_va, 8u);
    *out_h = get_u32(out_p + 4);
    return rc;
}

static uint32_t nvmap_alloc(uint32_t nvmap_fd, uint8_t *in_p, uint64_t in_va, uint8_t *out_p, uint64_t out_va, uint32_t h, uint64_t addr) {
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, h);
    put_u32(in_p + 12, 0x1000u);
    put_u64(in_p + 24, addr);
    return nv_ioctl1(nvmap_fd, (3u << 30) | (32u << 16) | (0x01u << 8) | 0x04u, in_va, 32u, out_va, 32u);
}

static uint32_t nvmap_free(uint32_t nvmap_fd, uint8_t *in_p, uint64_t in_va, uint8_t *out_p, uint64_t out_va, uint32_t h) {
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, h);
    return nv_ioctl1(nvmap_fd, (3u << 30) | (24u << 16) | (0x01u << 8) | 0x05u, in_va, 24u, out_va, 24u);
}

static uint32_t map_buffer_ex(
    uint32_t as_fd,
    uint8_t *in_p,
    uint64_t in_va,
    uint8_t *out_p,
    uint64_t out_va,
    uint32_t flags,
    uint32_t handle,
    uint32_t page_sz,
    uint64_t buf_off,
    uint64_t map_sz,
    uint64_t want,
    uint64_t *out_gpu_va
) {
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, flags);
    put_u32(in_p + 8, handle);
    put_u32(in_p + 12, page_sz);
    put_u64(in_p + 16, buf_off);
    put_u64(in_p + 24, map_sz);
    put_u64(in_p + 32, want);
    uint32_t rc = nv_ioctl1(as_fd, (3u << 30) | (40u << 16) | (0x41u << 8) | 0x06u, in_va, 40u, out_va, 40u);
    if (out_gpu_va) *out_gpu_va = get_u64(out_p + 32);
    return rc;
}

static uint32_t unmap_buffer(uint32_t as_fd, uint8_t *in_p, uint64_t in_va, uint8_t *out_p, uint64_t out_va, uint64_t gpu_va) {
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u64(in_p + 0, gpu_va);
    return nv_ioctl1(as_fd, (3u << 30) | (8u << 16) | (0x41u << 8) | 0x05u, in_va, 8u, out_va, 8u);
}

static uint32_t remap_one(uint32_t as_fd, uint8_t *in_p, uint64_t in_va, uint8_t *out_p, uint64_t out_va,
                          uint16_t flags, uint32_t h, uint32_t mem_pg, uint32_t as_pg, uint32_t pages) {
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, (uint32_t)flags);
    put_u32(in_p + 4, h);
    put_u32(in_p + 8, mem_pg);
    put_u32(in_p + 12, as_pg);
    put_u32(in_p + 16, pages);
    return nv_ioctl1(as_fd, (3u << 30) | (20u << 16) | (0x41u << 8) | 0x14u, in_va, 20u, out_va, 20u);
}

static uint32_t alloc_space(uint32_t as_fd, uint8_t *in_p, uint64_t in_va, uint8_t *out_p, uint64_t out_va,
                            uint32_t pages, uint32_t page_sz, uint32_t flags, uint64_t want, uint64_t *out_offset) {
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 0, pages);
    put_u32(in_p + 4, page_sz);
    put_u32(in_p + 8, flags);
    put_u64(in_p + 16, want);
    uint32_t rc = nv_ioctl1(as_fd, (3u << 30) | (24u << 16) | (0x41u << 8) | 0x02u, in_va, 24u, out_va, 24u);
    if (out_offset) *out_offset = get_u64(out_p + 16);
    return rc;
}

static uint32_t free_space(uint32_t as_fd, uint8_t *in_p, uint64_t in_va, uint8_t *out_p, uint64_t out_va,
                           uint64_t offset, uint32_t pages, uint32_t page_sz) {
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u64(in_p + 0, offset);
    put_u32(in_p + 8, pages);
    put_u32(in_p + 12, page_sz);
    return nv_ioctl1(as_fd, (3u << 30) | (16u << 16) | (0x41u << 8) | 0x03u, in_va, 16u, out_va, 16u);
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

    uint64_t in_va = HLE_GUEST_STACK_BASE + 0x1000ULL;
    uint64_t out_va = HLE_GUEST_STACK_BASE + 0x2000ULL;
    uint64_t buf_va = HLE_GUEST_STACK_BASE + 0x10000ULL;
    uint8_t *in_p = arena + in_va;
    uint8_t *out_p = arena + out_va;

    uint32_t nvmap_fd = 0u, as_fd = 0u;
    if (nv_open(in_p, in_va, "/dev/nvmap", &nvmap_fd) != 0) return 4;
    if (nv_open(in_p, in_va, "/dev/nvhost-as-gpu", &as_fd) != 0) return 5;

    const uint64_t va_lo = 0x100000000ULL;
    const uint64_t va_hi = 0x2000000000ULL;
    const uint64_t va_split = 0x400000000ULL;
    memset(in_p, 0, 64); memset(out_p, 0, 64);
    put_u32(in_p + 8, 0x20000u);
    put_u64(in_p + 16, va_lo);
    put_u64(in_p + 24, va_hi);
    put_u64(in_p + 32, va_split);
    if (nv_ioctl1(as_fd, (3u << 30) | (40u << 16) | (0x41u << 8) | 0x09u, in_va, 40u, out_va, 40u) != 0u) return 6;

    uint32_t main_h = 0u;
    if (nvmap_create(nvmap_fd, in_p, in_va, out_p, out_va, 0x80000u, &main_h) != 0u || main_h == 0u) return 7;
    if (nvmap_alloc(nvmap_fd, in_p, in_va, out_p, out_va, main_h, buf_va) != 0u) return 8;

    /* 1. Map 900 regions in reverse & interleaved order, leaving 0x2000 holes between 0x2000 regions. */
    enum { N_STRESS = 900 };
    const uint64_t stress_base = 0x200000000ULL;
    for (uint32_t step = 0u; step < N_STRESS; step++) {
        uint32_t idx = (step & 1u) ? (step / 2u) : (N_STRESS - 1u - (step / 2u));
        uint64_t gva = stress_base + (uint64_t)idx * 0x4000ULL;
        uint64_t boff = (uint64_t)(idx & 15u) * 0x1000ULL;
        uint64_t mapped = 0ULL;
        if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va, 1u, main_h, 0x1000u, boff, 0x2000ULL, gva, &mapped) != 0u ||
            mapped != gva) {
            return 10;
        }
    }

    uint64_t cpu_va = 0ULL, avail = 0ULL;
    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t idx = 0u; idx < N_STRESS; idx++) {
            uint64_t gva = stress_base + (uint64_t)idx * 0x4000ULL;
            uint64_t boff = (uint64_t)(idx & 15u) * 0x1000ULL;
            if (hle_nvdrv_resolve_gpu_va(gva + 0x123ULL, &cpu_va, &avail) != 0) return 11;
            if (cpu_va != buf_va + boff + 0x123ULL || avail != 0x2000ULL - 0x123ULL) return 12;
            /* Unmapped gap right after region */
            if (hle_nvdrv_resolve_gpu_va(gva + 0x2000ULL, &cpu_va, &avail) == 0) return 13;
        }
    }

    /* 2. TLB invalidation on UNMAP_BUFFER */
    uint64_t u_va = stress_base + 5ULL * 0x4000ULL;
    if (hle_nvdrv_resolve_gpu_va(u_va + 0x10ULL, &cpu_va, &avail) != 0) return 14;
    if (unmap_buffer(as_fd, in_p, in_va, out_p, out_va, u_va) != 0u) return 15;
    if (hle_nvdrv_resolve_gpu_va(u_va + 0x10ULL, &cpu_va, &avail) == 0) return 16;

    /* 3. TLB invalidation on Fixed MAP_BUFFER_EX overwrite */
    uint64_t f_va = stress_base + 6ULL * 0x4000ULL;
    if (hle_nvdrv_resolve_gpu_va(f_va + 0x20ULL, &cpu_va, &avail) != 0) return 17;
    uint64_t out_gva = 0ULL;
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va, 1u, main_h, 0x1000u, 0x20000ULL, 0x2000ULL, f_va, &out_gva) != 0u) return 18;
    if (hle_nvdrv_resolve_gpu_va(f_va + 0x20ULL, &cpu_va, &avail) != 0) return 19;
    if (cpu_va != buf_va + 0x20020ULL || avail != 0x1FE0ULL) return 20;

    /* 4. TLB invalidation on REMAP */
    uint64_t r_va = stress_base + 7ULL * 0x4000ULL;
    if (hle_nvdrv_resolve_gpu_va(r_va + 0x40ULL, &cpu_va, &avail) != 0) return 21;
    if (remap_one(as_fd, in_p, in_va, out_p, out_va, 0x1000u, main_h, 0x25u, (uint32_t)(r_va / 0x1000ULL), 2u) != 0u) return 22;
    if (hle_nvdrv_resolve_gpu_va(r_va + 0x40ULL, &cpu_va, &avail) != 0) return 23;
    if (cpu_va != buf_va + 0x25040ULL || avail != 0x1FC0ULL) return 24;

    /* 5. TLB invalidation on ALLOC_SPACE + FREE_SPACE */
    uint64_t sp_va = 0ULL;
    if (alloc_space(as_fd, in_p, in_va, out_p, out_va, 4u, 0x1000u, 1u, 0x300000000ULL, &sp_va) != 0u ||
        sp_va != 0x300000000ULL) return 25;
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va, 1u, main_h, 0x1000u, 0x3000ULL, 0x2000ULL, sp_va + 0x1000ULL, &out_gva) != 0u) return 26;
    if (hle_nvdrv_resolve_gpu_va(sp_va + 0x1100ULL, &cpu_va, &avail) != 0) return 27;
    if (free_space(as_fd, in_p, in_va, out_p, out_va, sp_va, 4u, 0x1000u) != 0u) return 28;
    if (hle_nvdrv_resolve_gpu_va(sp_va + 0x1100ULL, &cpu_va, &avail) == 0) return 29;

    /* 6. TLB population on delayed NVMAP ALLOC and invalidation on NVMAP FREE */
    uint32_t dyn_h = 0u;
    if (nvmap_create(nvmap_fd, in_p, in_va, out_p, out_va, 0x4000u, &dyn_h) != 0u || dyn_h == 0u) return 30;
    uint64_t d_va = 0x310000000ULL;
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va, 1u, dyn_h, 0x1000u, 0ULL, 0x4000ULL, d_va, &out_gva) != 0u) return 31;
    if (hle_nvdrv_resolve_gpu_va(d_va + 0x100ULL, &cpu_va, &avail) == 0) return 32;
    if (nvmap_alloc(nvmap_fd, in_p, in_va, out_p, out_va, dyn_h, buf_va + 0x40000ULL) != 0u) return 33;
    if (hle_nvdrv_resolve_gpu_va(d_va + 0x100ULL, &cpu_va, &avail) != 0) return 34;
    if (cpu_va != buf_va + 0x40100ULL || avail != 0x3F00ULL) return 35;
    if (nvmap_free(nvmap_fd, in_p, in_va, out_p, out_va, dyn_h) != 0u) return 36;
    if (hle_nvdrv_resolve_gpu_va(d_va + 0x100ULL, &cpu_va, &avail) == 0) return 37;

    /* 7. Middle punch-out via REMAP (mem_handle=0) */
    uint64_t p_va = 0x320000000ULL;
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va, 1u, main_h, 0x1000u, 0x10000ULL, 0x10000ULL, p_va, &out_gva) != 0u) return 38;
    if (hle_nvdrv_resolve_gpu_va(p_va + 0x5000ULL, &cpu_va, &avail) != 0) return 39;
    if (remap_one(as_fd, in_p, in_va, out_p, out_va, 0x1000u, 0u, 0u, (uint32_t)((p_va + 0x4000ULL) / 0x1000ULL), 4u) != 0u) return 40;
    if (hle_nvdrv_resolve_gpu_va(p_va + 0x1000ULL, &cpu_va, &avail) != 0) return 41;
    if (cpu_va != buf_va + 0x11000ULL || avail != 0x3000ULL) return 42;
    if (hle_nvdrv_resolve_gpu_va(p_va + 0x4000ULL, &cpu_va, &avail) == 0) return 43;
    if (hle_nvdrv_resolve_gpu_va(p_va + 0x7FFFULL, &cpu_va, &avail) == 0) return 44;
    if (hle_nvdrv_resolve_gpu_va(p_va + 0x8000ULL, &cpu_va, &avail) != 0) return 45;
    if (cpu_va != buf_va + 0x18000ULL || avail != 0x8000ULL) return 46;

    /* 8. Contiguous multi-map removal + tail/head trimming */
    uint64_t m_va = 0x330000000ULL;
    for (uint32_t k = 0u; k < 5u; k++) {
        if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va, 1u, main_h, 0x1000u,
                          (uint64_t)k * 0x2000ULL, 0x2000ULL, m_va + (uint64_t)k * 0x2000ULL, &out_gva) != 0u) {
            return 47;
        }
    }
    if (remap_one(as_fd, in_p, in_va, out_p, out_va, 0x1000u, 0u, 0u, (uint32_t)((m_va + 0x1000ULL) / 0x1000ULL), 8u) != 0u) return 48;
    if (hle_nvdrv_resolve_gpu_va(m_va + 0x200ULL, &cpu_va, &avail) != 0) return 49;
    if (cpu_va != buf_va + 0x200ULL || avail != 0xE00ULL) return 50;
    for (uint64_t off = 0x1000ULL; off < 0x9000ULL; off += 0x1000ULL) {
        if (hle_nvdrv_resolve_gpu_va(m_va + off, &cpu_va, &avail) == 0) return 51;
    }
    if (hle_nvdrv_resolve_gpu_va(m_va + 0x9200ULL, &cpu_va, &avail) != 0) return 52;
    if (cpu_va != buf_va + 0x8000ULL + 0x1200ULL || avail != 0xE00ULL) return 53;

    /* 9. Dynamic ALLOC_SPACE & MAP_BUFFER_EX gap finding fills exact hole before va_lo + 0x20000 */
    uint64_t gap_r0 = 0ULL, gap_r1 = 0ULL, gap_dyn = 0ULL;
    if (alloc_space(as_fd, in_p, in_va, out_p, out_va, 2u, 0x1000u, 1u, va_lo, &gap_r0) != 0u) return 54;
    if (alloc_space(as_fd, in_p, in_va, out_p, out_va, 2u, 0x1000u, 1u, va_lo + 0x6000ULL, &gap_r1) != 0u) return 55;
    if (alloc_space(as_fd, in_p, in_va, out_p, out_va, 4u, 0x1000u, 0u, 0x1000ULL, &gap_dyn) != 0u ||
        gap_dyn != va_lo + 0x2000ULL) return 56;
    uint64_t gap_map = 0ULL;
    if (map_buffer_ex(as_fd, in_p, in_va, out_p, out_va, 0u, main_h, 0x1000u, 0ULL, 0x4000ULL, 0ULL, &gap_map) != 0u ||
        gap_map != va_lo + 0x8000ULL) return 57;
    if (hle_nvdrv_resolve_gpu_va(gap_map + 0x500ULL, &cpu_va, &avail) != 0) return 58;
    if (cpu_va != buf_va + 0x500ULL || avail != 0x3B00ULL) return 59;

    munmap(arena, (size_t)arena_sz);
    printf("NVDRV_SORTED_GMMU_TLB_STRESS_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_nv_sorted_tlb.c"
            c_file.write_text(harness, encoding="utf-8")
            if sys.platform == "win32":
                exe_file = tdp / "test_nv_sorted_tlb.exe"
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
                    *NVDRV_UNIT_SRCS,
                    "-lws2_32", "-o", str(exe_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(exe_file)], text=True).strip()
            else:
                bin_file = tdp / "test_nv_sorted_tlb"
                cmd = [
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    f"-I{RUNNER_DIR / 'src'}",
                    str(c_file),
                    *NVDRV_UNIT_SRCS,
                    "-ldl", "-lm", "-o", str(bin_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("NVDRV_SORTED_GMMU_TLB_STRESS_OK", out)

    def test_nvdrv_syncpt_inflight_source_invariants(self):
        nvdrv_src = (RUNNER_DIR / "src" / "hle" / "hle_svc_nvdrv.c").read_text(encoding="utf-8")

        for sym in (
            "#define HLE_NV_MAX_MAPS         16384u",
            "#define HLE_NV_MAX_RANGES       16384u",
            "#define HLE_NV_ETIMEDOUT   5u",
            "HleNvAsRange *as_ranges;",
            "size_t as_ranges_hi;",
            "HleNvAsMap *as_maps;",
            "size_t as_maps_hi;",
            "uint64_t as_gen;",
            "HleNvAsTlb as_tlb[64];",
            "nv_as_maps_find_containing",
            "g_nv_err_logs",
            "[NVDRV_ERR]#%u",
            "g_nv_syncpt_max[HLE_NV_SYNCPT_MAX]",
            "g_nv_inflight_submits",
            "g_nv_submit_cv",
            "static void nv_wait_inflight_locked(void)",
            "pthread_cond_wait(&g_nv_submit_cv, &g_nv_mtx)",
            "pthread_cond_broadcast(&g_nv_submit_cv)",
        ):
            self.assertIn(sym, nvdrv_src)
        self.assertNotIn("g_nv_as_ranges", nvdrv_src)
        self.assertNotIn("g_nv_as_maps", nvdrv_src)

        reset_s = nvdrv_src.index("void hle_nvdrv_reset(void) {")
        reset_e = nvdrv_src.index("static uint16_t rd16(", reset_s)
        reset_fn = nvdrv_src[reset_s:reset_e]
        self.assertIn("memset(g_nv_syncpt_max, 0, sizeof(g_nv_syncpt_max));", reset_fn)
        self.assertIn("g_nv_inflight_submits = 0u;", reset_fn)
        self.assertIn("g_nv_err_logs = 0u;", reset_fn)
        self.assertLess(reset_fn.index("free(g_nv_files[i].as_ranges);"), reset_fn.index("memset(g_nv_files, 0, sizeof(g_nv_files));"))

        nvmap_s = nvdrv_src.index("static uint32_t nv_ioctl_nvmap_locked(")
        nvmap_e = nvdrv_src.index("static uint32_t nv_syncpt_wait_locked(", nvmap_s)
        nvmap_fn = nvdrv_src[nvmap_s:nvmap_e]
        free_s = nvmap_fn.index("case 0x05u: { /* FREE */")
        free_e = nvmap_fn.index("case 0x09u:", free_s)
        free_case = nvmap_fn[free_s:free_e]
        self.assertLess(free_case.index("nv_wait_inflight_locked();"), free_case.index("memset(m, 0, sizeof(*m));"))

        ctrl_s = nvdrv_src.index("static uint32_t nv_syncpt_wait_locked(")
        ctrl_e = nvdrv_src.index("static void nv_write_gm20b_characteristics(", ctrl_s)
        ctrl_fn = nvdrv_src[ctrl_s:ctrl_e]
        self.assertIn("return HLE_NV_ETIMEDOUT;", ctrl_fn)
        self.assertIn("g_nv_syncpt_max[id]", ctrl_fn)
        self.assertIn("pthread_cond_wait(&g_nv_submit_cv, &g_nv_mtx);", ctrl_fn)

        as_s = nvdrv_src.index("static uint32_t nv_ioctl_as_gpu_locked(")
        as_e = nvdrv_src.index("typedef struct {", as_s)
        as_fn = nvdrv_src[as_s:as_e]
        for case_hdr, body_marker in (
            ("case 0x03u: { /* FREE_SPACE */", "nv_erase_range_locked("),
            ("case 0x05u: /* UNMAP_BUFFER */", "nv_erase_map_at_locked("),
            ("if ((flags & 1u) || ((flags & 0x100u) && want != 0ULL)) {", "nv_clear_maps_overlapping_locked("),
            ("case 0x14u: { /* REMAP */", "nv_clear_maps_overlapping_locked("),
        ):
            cs = as_fn.index(case_hdr)
            self.assertLess(as_fn.index("nv_wait_inflight_locked();", cs), as_fn.index(body_marker, cs))
        fs_s = as_fn.index("case 0x03u: { /* FREE_SPACE */")
        fs_e = as_fn.index("case 0x05u:", fs_s)
        fs_case = as_fn[fs_s:fs_e]
        self.assertLess(fs_case.index("nv_erase_range_locked(fidx, offset, &freed_sz)"), fs_case.index("nv_clear_maps_overlapping_locked(fidx, offset, freed_sz)"))

        prep_s = nvdrv_src.index("static uint32_t nv_prepare_gpfifo_submit_locked(")
        prep_e = nvdrv_src.index("static uint32_t nv_ioctl_gpu_locked(", prep_s)
        prep_fn = nvdrv_src[prep_s:prep_e]
        self.assertIn("if ((flags & 0x01u) && (flags & 0x100u)) return HLE_NV_EINVAL;", prep_fn)
        self.assertIn("if (flags & 0x02u) incr += 2u;", prep_fn)
        self.assertIn("if (flags & 0x100u) incr += fence_val_in;", prep_fn)
        self.assertIn("wr32(buf, sz, 12u, 0u);", prep_fn)

        disp_s = nvdrv_src.index("int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) {")
        disp_fn = nvdrv_src[disp_s:]
        self.assertGreaterEqual(disp_fn.count("g_nv_inflight_submits++"), 1)
        self.assertIn("nv_wait_inflight_locked();", disp_fn)
        self.assertIn("pthread_cond_broadcast(&g_nv_submit_cv);", disp_fn)

    def test_nvdrv_syncpt_inflight_multithreaded_unit(self):
        if sys.platform == "win32":
            zig = _find_windows_zig()
            if not zig:
                self.skipTest("zig.exe not available on Windows")
        else:
            cc = shutil.which("gcc") or shutil.which("cc")
            if not cc:
                self.skipTest("No C compiler available")

        harness = r"""
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include "hle_kernel.h"
#include "hle/hle_services.h"

extern int hle_nvdrv_resolve_gpu_va(uint64_t gpu_va, uint64_t *out_cpu_va, uint64_t *out_avail_bytes);

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
};
const size_t GUEST_WINDOWS_COUNT = 1;

int hle_svc_am_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_sys_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_svc_am_reset(void) {}
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}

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

static int nv_open(uint8_t *in_p, uint64_t in_va, const char *path, uint32_t *out_fd) {
    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    size_t plen = strlen(path) + 1u;
    memcpy(in_p, path, plen);
    put_u32(tls + 0, 4u | (1u << 20));
    put_u32(tls + 4, 8u);
    encode_ab(tls + 8, in_va, plen);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return -1;
    if (get_u32(tls + 36) != 0u) return -2;
    *out_fd = get_u32(tls + 32);
    return 0;
}

static uint32_t nv_ioctl1(uint32_t fd, uint32_t cmd, uint64_t in_va, size_t in_sz, uint64_t out_va, size_t out_sz) {
    uint8_t tls[256];
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u | (1u << 20) | (1u << 24));
    put_u32(tls + 4, 12u);
    encode_ab(tls + 8, in_va, in_sz);
    encode_ab(tls + 20, out_va, out_sz);
    put_u32(tls + 32, 0x49434653u);
    put_u32(tls + 40, 1u);
    put_u32(tls + 48, fd);
    put_u32(tls + 52, cmd);
    if (hle_ipc_handle_cmif(HLE_HANDLE_NVDRV, tls, sizeof(tls)) != 0) return 0xFFFFFFFFu;
    return get_u32(tls + 32);
}

static pthread_mutex_t g_test_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_test_cv = PTHREAD_COND_INITIALIZER;
static int g_submit_started = 0;
static int g_submit_finished = 0;
static int g_submit_resolve_ok = 0;
static uint64_t g_watched_gpu_va = 0ULL;
static uint64_t g_expected_cpu_va = 0ULL;

static int slow_gpu_submit(const void *buf, size_t sz) {
    (void)buf;
    if (sz == 0u) return -1;

    pthread_mutex_lock(&g_test_mtx);
    g_submit_started = 1;
    pthread_cond_broadcast(&g_test_cv);
    pthread_mutex_unlock(&g_test_mtx);

    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 40000000L; /* 40ms */
    nanosleep(&ts, NULL);

    uint64_t cpu_va = 0ULL, avail = 0ULL;
    int rrc = hle_nvdrv_resolve_gpu_va(g_watched_gpu_va, &cpu_va, &avail);

    pthread_mutex_lock(&g_test_mtx);
    g_submit_resolve_ok = (rrc == 0 && cpu_va == g_expected_cpu_va && avail >= 0x1000ULL);
    g_submit_finished = 1;
    pthread_cond_broadcast(&g_test_cv);
    pthread_mutex_unlock(&g_test_mtx);
    return 0;
}

typedef struct {
    uint32_t gpu_fd;
    uint8_t *in_p;
    uint64_t in_va;
    uint8_t *out_p;
    uint64_t out_va;
    uint64_t gpfifo_va;
    uint32_t ioctl_err;
    uint32_t out_syncpt;
    uint32_t out_val;
} SubmitArgs;

static void *submit_thread_fn(void *arg) {
    SubmitArgs *a = (SubmitArgs *)arg;
    memset(a->in_p, 0, 64);
    memset(a->out_p, 0, 64);
    put_u64(a->in_p + 0, a->gpfifo_va);
    put_u32(a->in_p + 8, 1u);      /* num_entries */
    put_u32(a->in_p + 12, 0x100u); /* flags: IncrementWithValue */
    put_u32(a->in_p + 20, 1u);     /* incr by 1 */
    a->ioctl_err = nv_ioctl1(
        a->gpu_fd,
        (3u << 30) | (24u << 16) | (0x48u << 8) | 0x08u,
        a->in_va, 24u, a->out_va, 24u
    );
    a->out_syncpt = get_u32(a->out_p + 16);
    a->out_val = get_u32(a->out_p + 20);
    return NULL;
}

static void reset_sync_flags(void) {
    pthread_mutex_lock(&g_test_mtx);
    g_submit_started = 0;
    g_submit_finished = 0;
    g_submit_resolve_ok = 0;
    pthread_mutex_unlock(&g_test_mtx);
}

static void wait_submit_started(void) {
    pthread_mutex_lock(&g_test_mtx);
    while (!g_submit_started) {
        pthread_cond_wait(&g_test_cv, &g_test_mtx);
    }
    pthread_mutex_unlock(&g_test_mtx);
}

int main(void) {
    const uint64_t arena_sz = HLE_GUEST_STACK_BASE + 0x200000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 1;
    if (mprotect(arena + HLE_GUEST_STACK_BASE, 0x100000ULL, PROT_READ | PROT_WRITE) != 0) return 2;

    hle_kernel_init(arena, arena_sz);
    hle_set_gpu_hooks(slow_gpu_submit, NULL);

    uint64_t r[8] = {0};
    r[0] = HLE_GUEST_STACK_BASE;
    r[1] = 0x100000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_PHYSICAL_MEMORY, r) != 0ULL) return 3;

    uint64_t sub_in_va  = HLE_GUEST_STACK_BASE + 0x1000ULL;
    uint64_t sub_out_va = HLE_GUEST_STACK_BASE + 0x2000ULL;
    uint64_t ctl_in_va  = HLE_GUEST_STACK_BASE + 0x3000ULL;
    uint64_t ctl_out_va = HLE_GUEST_STACK_BASE + 0x4000ULL;
    uint64_t gpfifo_va  = HLE_GUEST_STACK_BASE + 0x5000ULL;
    uint64_t buf_va     = HLE_GUEST_STACK_BASE + 0x10000ULL;

    uint8_t *sub_in_p  = arena + sub_in_va;
    uint8_t *sub_out_p = arena + sub_out_va;
    uint8_t *ctl_in_p  = arena + ctl_in_va;
    uint8_t *ctl_out_p = arena + ctl_out_va;

    uint32_t nvmap_fd = 0u, as_fd = 0u, gpu_fd = 0u, ctrl_fd = 0u;
    if (nv_open(ctl_in_p, ctl_in_va, "/dev/nvmap", &nvmap_fd) != 0) return 4;
    if (nv_open(ctl_in_p, ctl_in_va, "/dev/nvhost-as-gpu", &as_fd) != 0) return 5;
    if (nv_open(ctl_in_p, ctl_in_va, "/dev/nvhost-gpu", &gpu_fd) != 0) return 6;
    if (nv_open(ctl_in_p, ctl_in_va, "/dev/nvhost-ctrl", &ctrl_fd) != 0) return 7;

    /* Bind AS -> GPU channel and allocate GPFIFO/syncpt */
    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 0, gpu_fd);
    if (nv_ioctl1(as_fd, (3u << 30) | (4u << 16) | (0x41u << 8) | 0x01u, ctl_in_va, 4u, ctl_out_va, 4u) != 0u) return 8;

    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 0, 64u);
    if (nv_ioctl1(gpu_fd, (3u << 30) | (24u << 16) | (0x48u << 8) | 0x18u, ctl_in_va, 24u, ctl_out_va, 24u) != 0u) return 9;
    uint32_t syncpt_id = get_u32(ctl_out_p + 12);
    if (syncpt_id == 0u) return 10;

    /* Create, alloc, and map a GPU buffer */
    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 0, 0x10000u);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (8u << 16) | (0x01u << 8) | 0x01u, ctl_in_va, 8u, ctl_out_va, 8u) != 0u) return 11;
    uint32_t nvm_h = get_u32(ctl_out_p + 4);

    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 0, nvm_h);
    put_u32(ctl_in_p + 12, 0x1000u);
    put_u64(ctl_in_p + 24, buf_va);
    if (nv_ioctl1(nvmap_fd, (3u << 30) | (32u << 16) | (0x01u << 8) | 0x04u, ctl_in_va, 32u, ctl_out_va, 32u) != 0u) return 12;

    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 8, nvm_h);
    put_u32(ctl_in_p + 12, 0x1000u);
    put_u64(ctl_in_p + 24, 0x10000ULL);
    if (nv_ioctl1(as_fd, (3u << 30) | (40u << 16) | (0x41u << 8) | 0x06u, ctl_in_va, 40u, ctl_out_va, 40u) != 0u) return 13;
    uint64_t gpu_va = get_u64(ctl_out_p + 32);
    if (gpu_va == 0ULL) return 14;

    g_watched_gpu_va = gpu_va + 0x200ULL;
    g_expected_cpu_va = buf_va + 0x200ULL;
    put_u64(arena + gpfifo_va, gpu_va | (4ULL << 42));

    /* Case 1: Slow submit in-flight -> SYNCPT_WAIT(timeout=0) returns 5; timeout=-1 blocks until done */
    reset_sync_flags();
    SubmitArgs sargs;
    memset(&sargs, 0, sizeof(sargs));
    sargs.gpu_fd = gpu_fd;
    sargs.in_p = sub_in_p;
    sargs.in_va = sub_in_va;
    sargs.out_p = sub_out_p;
    sargs.out_va = sub_out_va;
    sargs.gpfifo_va = gpfifo_va;

    pthread_t tid;
    if (pthread_create(&tid, NULL, submit_thread_fn, &sargs) != 0) return 15;
    wait_submit_started();

    /* SYNCPT_READ == 0, SYNCPT_READ_MAX == 1 while submit is in-flight */
    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 0, syncpt_id);
    if (nv_ioctl1(ctrl_fd, (3u << 30) | (8u << 16) | (0x00u << 8) | 0x14u, ctl_in_va, 8u, ctl_out_va, 8u) != 0u) return 16;
    if (get_u32(ctl_out_p + 4) != 0u) return 17;

    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 0, syncpt_id);
    if (nv_ioctl1(ctrl_fd, (3u << 30) | (8u << 16) | (0x00u << 8) | 0x1Au, ctl_in_va, 8u, ctl_out_va, 8u) != 0u) return 18;
    if (get_u32(ctl_out_p + 4) != 1u) return 19;

    /* SYNCPT_WAIT(timeout=0) returns HLE_NV_ETIMEDOUT (5) */
    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 0, syncpt_id);
    put_u32(ctl_in_p + 4, 1u);
    put_u32(ctl_in_p + 8, 0u);
    if (nv_ioctl1(ctrl_fd, (3u << 30) | (12u << 16) | (0x00u << 8) | 0x16u, ctl_in_va, 12u, ctl_out_va, 12u) != 5u) return 20;

    /* SYNCPT_WAITEX(timeout=0) returns 5 and writes current value 0 at offset 12 */
    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 0, syncpt_id);
    put_u32(ctl_in_p + 4, 1u);
    put_u32(ctl_in_p + 8, 0u);
    put_u32(ctl_out_p + 12, 0xDEADu);
    if (nv_ioctl1(ctrl_fd, (3u << 30) | (16u << 16) | (0x00u << 8) | 0x19u, ctl_in_va, 16u, ctl_out_va, 16u) != 5u) return 21;
    if (get_u32(ctl_out_p + 12) != 0u) return 22;

    /* SYNCPT_WAIT(timeout=-1) blocks until slow_gpu_submit finishes */
    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 0, syncpt_id);
    put_u32(ctl_in_p + 4, 1u);
    put_u32(ctl_in_p + 8, 0xFFFFFFFFu);
    if (nv_ioctl1(ctrl_fd, (3u << 30) | (12u << 16) | (0x00u << 8) | 0x16u, ctl_in_va, 12u, ctl_out_va, 12u) != 0u) return 23;

    pthread_mutex_lock(&g_test_mtx);
    int fin1 = g_submit_finished;
    int res1 = g_submit_resolve_ok;
    pthread_mutex_unlock(&g_test_mtx);
    if (!fin1 || !res1) return 24;

    pthread_join(tid, NULL);
    if (sargs.ioctl_err != 0u || sargs.out_syncpt != syncpt_id || sargs.out_val != 1u) return 25;

    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u32(ctl_in_p + 0, syncpt_id);
    if (nv_ioctl1(ctrl_fd, (3u << 30) | (8u << 16) | (0x00u << 8) | 0x14u, ctl_in_va, 8u, ctl_out_va, 8u) != 0u) return 26;
    if (get_u32(ctl_out_p + 4) != 1u) return 27;

    /* Case 2: UNMAP_BUFFER blocks while slow submit is in-flight so GPU VA stays valid throughout */
    reset_sync_flags();
    if (pthread_create(&tid, NULL, submit_thread_fn, &sargs) != 0) return 28;
    wait_submit_started();

    memset(ctl_in_p, 0, 64); memset(ctl_out_p, 0, 64);
    put_u64(ctl_in_p + 0, gpu_va);
    if (nv_ioctl1(as_fd, (3u << 30) | (8u << 16) | (0x41u << 8) | 0x05u, ctl_in_va, 8u, ctl_out_va, 8u) != 0u) return 29;

    pthread_mutex_lock(&g_test_mtx);
    int fin2 = g_submit_finished;
    int res2 = g_submit_resolve_ok;
    pthread_mutex_unlock(&g_test_mtx);
    if (!fin2 || !res2) return 30;

    pthread_join(tid, NULL);
    if (sargs.ioctl_err != 0u || sargs.out_val != 2u) return 31;

    uint64_t post_cpu = 0ULL, post_avail = 0ULL;
    if (hle_nvdrv_resolve_gpu_va(g_watched_gpu_va, &post_cpu, &post_avail) == 0) return 32;

    munmap(arena, (size_t)arena_sz);
    printf("NVDRV_SYNCPT_INFLIGHT_MT_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_nv_syncpt_mt.c"
            c_file.write_text(harness, encoding="utf-8")
            if sys.platform == "win32":
                exe_file = tdp / "test_nv_syncpt_mt.exe"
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
                    *NVDRV_UNIT_SRCS,
                    "-lws2_32", "-o", str(exe_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(exe_file)], text=True).strip()
            else:
                bin_file = tdp / "test_nv_syncpt_mt"
                cmd = [
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{RUNNER_DIR / 'deck_hw'}",
                    f"-I{RUNNER_DIR / 'src'}",
                    str(c_file),
                    *NVDRV_UNIT_SRCS,
                    "-ldl", "-lm", "-o", str(bin_file),
                ]
                subprocess.check_call(cmd)
                out = subprocess.check_output([str(bin_file)], text=True).strip()
            self.assertIn("NVDRV_SYNCPT_INFLIGHT_MT_OK", out)


if __name__ == "__main__":
    unittest.main()
