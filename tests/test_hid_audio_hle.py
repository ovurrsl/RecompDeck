# SPDX-License-Identifier: MIT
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


class TestHidAudioHle(unittest.TestCase):
    def test_media_files_exist_and_clean_of_forbidden_names(self):
        targets = [
            RUNNER_DIR / "src" / "hle" / "hle_svc_media.c",
            RUNNER_DIR / "deck_hw" / "deck_audio_out.c",
            RUNNER_DIR / "deck_hw" / "deck_audio_out.h",
        ]
        forbidden = ("nintendo", "zelda", "botw", "mario", "yuzu", "ryujinx")
        for path in targets:
            lines = path.read_text(encoding="utf-8").splitlines()
            for idx, line in enumerate(lines, 1):
                low = line.lower()
                for tok in forbidden:
                    self.assertNotIn(tok, low, f"Unexpected token {tok!r} in {path}:{idx}")
                if "switch" in low and not low.lstrip().startswith("switch"):
                    self.assertNotIn("switch", low, f"Unexpected token 'switch' in {path}:{idx}")

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck C compile test only")
    def test_hid_audout_audren_hwopus_standalone_and_full_audio_unit(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")

        harness_standalone = r"""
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

static void encode_xc(uint8_t *d, uint64_t addr, uint64_t size) {
    uint32_t d0 = (uint32_t)(addr & 0xFFFFFFFFu);
    uint32_t d1 = (uint32_t)(((addr >> 32) & 0xFFFFu) | ((size & 0xFFFFu) << 16));
    put_u32(d + 0, d0);
    put_u32(d + 4, d1);
}

static void prep_cmif(uint8_t *tls, size_t sz, uint32_t cmd_id, uint32_t raw_words) {
    memset(tls, 0, sz);
    put_u32(tls + 0, 4u);
    put_u32(tls + 4, raw_words);
    put_u32(tls + 16, 0x49434653u);
    put_u32(tls + 24, cmd_id);
}

int main(void) {
    const uint64_t arena_sz = HLE_GUEST_STACK_BASE + 0x200000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 1;

    hle_kernel_init(arena, arena_sz);

    uint64_t r[8] = {0};
    r[0] = HLE_GUEST_STACK_BASE;
    r[1] = 0x100000ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_PHYSICAL_MEMORY, r) != 0ULL) return 2;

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

    memset(out_p, 0, 64);
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u);
    put_u32(tls + 4, 10u | (2u << 10)); /* cmode=2 -> 1 C-buf */
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 200u); /* GetVibrationDeviceHandles */
    put_u32(tls + 32, 0x20u); put_u32(tls + 36, 0x02u);
    encode_xc(tls + 48u, out_va, 8ULL);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 24;
    uint32_t vh0 = get_u32(out_p + 0);
    uint32_t vh1 = get_u32(out_p + 4);
    if (vh0 == 0u || vh1 == 0u || vh0 == vh1) return 25;

    prep_cmif(tls, sizeof(tls), 203u, 14u); /* SendVibrationValue */
    put_u32(tls + 32, vh0);
    put_f32(tls + 36, 0.5f); put_f32(tls + 40, 160.0f);
    put_f32(tls + 44, 0.3f); put_f32(tls + 48, 240.0f);
    if (hle_ipc_handle_cmif(HLE_HANDLE_HID, tls, sizeof(tls)) != 0) return 26;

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

        harness_full_audio = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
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
            out2 = subprocess.check_output([str(b2)], text=True).strip()
            self.assertIn("DECK_AUDIO_FULL_OK", out2)


if __name__ == "__main__":
    unittest.main()
