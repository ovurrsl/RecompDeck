/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define _POSIX_C_SOURCE 200809L
#include "hle_services.h"
#include "../deck_hw/deck_input.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Media & HID CMIF services:
 *   - hid (0x1002 / 0x1003 / 0x104F)
 *   - audout:u (0x1006 / 0x1010)
 *   - audren:u (0x1041 / 0x1042 / 0x6100.. / 0x6300..)
 *   - hwopus (0x1019 / 0x6200..)
 */

/* --- Weak cross-module hardware & kernel hooks (safe in standalone tests) --- */
struct NnHidVibrationValue {
    float amp_low;
    float freq_low;
    float amp_high;
    float freq_high;
};

struct LraActuatorFrame {
    float left_gain;
    float left_freq_hz;
    float right_gain;
    float right_freq_hz;
    bool dualsense_passthrough;
};

__attribute__((weak)) extern void lra_process_vibration(
    const struct NnHidVibrationValue *left,
    const struct NnHidVibrationValue *right,
    bool has_dualsense,
    struct LraActuatorFrame *out_frame
);
__attribute__((weak)) extern void lra_build_steamdeck_hid_packet(
    const struct LraActuatorFrame *frame,
    uint8_t out_report[64]
);
__attribute__((weak)) extern bool lra_submit_live_vibration(
    const struct NnHidVibrationValue *left,
    const struct NnHidVibrationValue *right,
    uint8_t out_last_report[64]
);

__attribute__((weak)) extern bool deck_audio_out_init(uint32_t sample_rate_hz, uint32_t channels);
__attribute__((weak)) extern size_t deck_audio_out_submit_channels(
    const int16_t *pcm,
    size_t frames,
    uint32_t channels
);
__attribute__((weak)) extern uint64_t deck_audio_out_frames_played(void);
__attribute__((weak)) extern void deck_audio_out_set_event_cb(
    void (*cb)(uint64_t frames_played, void *user),
    void *user
);
__attribute__((weak)) extern void hle_kernel_signal_event(uint32_t handle);

/* --- Shared helpers --- */
static pthread_mutex_t g_media_mtx = PTHREAD_MUTEX_INITIALIZER;

static const HleIpcBuf *media_in_buf_at(const HleCmifCtx *ctx, size_t idx) {
    if (idx < ctx->na && ctx->a_bufs[idx].addr != 0ULL && ctx->a_bufs[idx].size > 0ULL) {
        return &ctx->a_bufs[idx];
    }
    if (ctx->na == 0u && idx < ctx->nx && ctx->x_bufs[idx].addr != 0ULL && ctx->x_bufs[idx].size > 0ULL) {
        return &ctx->x_bufs[idx];
    }
    return NULL;
}

static const HleIpcBuf *media_first_in_buf(const HleCmifCtx *ctx) {
    return media_in_buf_at(ctx, 0u);
}

static const HleIpcBuf *media_first_out_buf(const HleCmifCtx *ctx) {
    if (ctx->nb > 0u && ctx->b_bufs[0].addr != 0ULL && ctx->b_bufs[0].size > 0ULL) {
        return &ctx->b_bufs[0];
    }
    if (ctx->nc > 0u && ctx->c_bufs[0].addr != 0ULL && ctx->c_bufs[0].size > 0ULL) {
        return &ctx->c_bufs[0];
    }
    return NULL;
}

static uint32_t media_read_u32(const uint8_t *p) {
    uint32_t v = 0u;
    memcpy(&v, p, 4);
    return v;
}

static uint16_t media_read_u16(const uint8_t *p) {
    uint16_t v = 0u;
    memcpy(&v, p, 2);
    return v;
}

static uint64_t media_read_u64(const uint8_t *p) {
    uint64_t v = 0ULL;
    memcpy(&v, p, 8);
    return v;
}

static float media_read_f32(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, 4);
    return v;
}

static int media_raw_avail(const HleCmifCtx *ctx, size_t byte_off, size_t len) {
    if (ctx->off > ctx->raw_end || ctx->off > ctx->tls_len) return 0;
    if (byte_off > ctx->raw_end - ctx->off || len > ctx->raw_end - ctx->off - byte_off) return 0;
    if (byte_off > ctx->tls_len - ctx->off || len > ctx->tls_len - ctx->off - byte_off) return 0;
    return 1;
}

static void media_signal_event(uint32_t handle) {
    if (handle == 0u) return;
    if (hle_kernel_signal_event != NULL) {
        hle_kernel_signal_event(handle);
        return;
    }
    uint64_t regs[8];
    memset(regs, 0, sizeof(regs));
    regs[0] = (uint64_t)handle;
    (void)hle_svc_dispatch(HLE_SVC_SIGNAL_EVENT, regs);
}

static int media_create_event(uint32_t *out_wh, uint32_t *out_rh, int initial_signaled) {
    uint64_t regs[8];
    memset(regs, 0, sizeof(regs));
    if (hle_svc_dispatch(HLE_SVC_CREATE_EVENT, regs) != 0ULL) {
        return 0;
    }
    uint32_t wh = (uint32_t)regs[1];
    uint32_t rh = (uint32_t)regs[2];
    if (wh == 0u || rh == 0u) {
        return 0;
    }
    if (initial_signaled) {
        media_signal_event(wh);
    }
    *out_wh = wh;
    *out_rh = rh;
    return 1;
}

static uint64_t media_frames_played_safe(void) {
    if (deck_audio_out_frames_played != NULL) {
        return deck_audio_out_frames_played();
    }
    return 0ULL;
}

static size_t media_submit_pcm_channels(const int16_t *pcm, size_t frames, uint32_t channels) {
    if (!pcm || frames == 0u) return 0u;
    if (deck_audio_out_submit_channels != NULL) {
        return deck_audio_out_submit_channels(pcm, frames, channels);
    }
    if (channels == 2u) {
        return deck_audio_out_submit(pcm, frames);
    }
    return frames;
}

static float media_clamp_vol(float vol) {
    if (!(vol >= 0.0f)) return 0.0f;
    if (vol > 1.0f) return 1.0f;
    return vol;
}

static int16_t media_clamp_s16_i32(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

/* --- Dynamic sub-interface handle ranges (0x6100..0x63FF) --- */
#define MEDIA_AUDDEV_HANDLE_BASE  0x6100u
#define MEDIA_AUDDEV_MAX_SLOTS    8u
#define MEDIA_HWOPUS_HANDLE_BASE  0x6200u
#define MEDIA_HWOPUS_MAX_SLOTS    8u
#define MEDIA_AUDREN_HANDLE_BASE  0x6300u
#define MEDIA_AUDREN_MAX_SLOTS    4u

/* --- Audio progress callback state (lock-free read on RT audio thread) --- */
static int g_audio_cb_registered = 0;
static int g_audout_started_atomic = 0;
static uint64_t g_audout_next_rel_atomic = 0ULL;
static uint32_t g_audren_ev_wh_atomic[MEDIA_AUDREN_MAX_SLOTS];
static int g_audren_started_atomic[MEDIA_AUDREN_MAX_SLOTS];

static void media_audio_progress_cb(uint64_t frames_played, void *user) {
    (void)user;
    if (__atomic_load_n(&g_audout_started_atomic, __ATOMIC_ACQUIRE)) {
        uint64_t next_rel = __atomic_load_n(&g_audout_next_rel_atomic, __ATOMIC_ACQUIRE);
        if (next_rel == 0ULL || frames_played >= next_rel) {
            media_signal_event(HLE_HANDLE_AUDOUT_EVENT);
        }
    }
    for (size_t i = 0u; i < MEDIA_AUDREN_MAX_SLOTS; i++) {
        if (__atomic_load_n(&g_audren_started_atomic[i], __ATOMIC_ACQUIRE)) {
            uint32_t wh = __atomic_load_n(&g_audren_ev_wh_atomic[i], __ATOMIC_ACQUIRE);
            if (wh != 0u) {
                media_signal_event(wh);
            }
        }
    }
}

static void media_ensure_audio_cb_registered(void) {
    if (__atomic_load_n(&g_audio_cb_registered, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (deck_audio_out_set_event_cb != NULL) {
        deck_audio_out_set_event_cb(media_audio_progress_cb, NULL);
        __atomic_store_n(&g_audio_cb_registered, 1, __ATOMIC_RELEASE);
    }
}

/* =========================================================================
 * 1. HID Service State & Dispatch
 * ========================================================================= */
#define MEDIA_HID_MAX_NPADS      10u
#define MEDIA_HID_MAX_ACTIVE_VIB 16u

typedef struct {
    uint32_t supported_style_set;
    uint32_t supported_npad_ids[MEDIA_HID_MAX_NPADS];
    uint32_t supported_npad_count;
    uint32_t npad_revision;
    int npad_active;
    int touch_active;
    int sixaxis_active;
    uint8_t sixaxis_fusion;
    float seven_sixaxis_fusion_strength;
    int64_t joy_hold_type;
    int64_t handheld_activation_mode;
    uint32_t npad_update_ev_wh[MEDIA_HID_MAX_NPADS];
    uint32_t npad_update_ev_rh[MEDIA_HID_MAX_NPADS];
    uint8_t vibration_permitted;
    int vib_session_active;
    uint32_t active_vib_handles[MEDIA_HID_MAX_ACTIVE_VIB];
    uint32_t active_vib_count;
    struct NnHidVibrationValue vib_left;
    struct NnHidVibrationValue vib_right;
    uint8_t last_hid_report[64];
} MediaHidState;

static MediaHidState g_hid = {
    .supported_style_set = 0x07u, /* FullKey | Handheld | JoyDual */
    .supported_npad_count = 0u,
    .npad_revision = 0u,
    .npad_active = 0,
    .touch_active = 0,
    .sixaxis_active = 0,
    .sixaxis_fusion = 1u,
    .seven_sixaxis_fusion_strength = 0.04f,
    .joy_hold_type = 0,
    .handheld_activation_mode = 0,
    .vibration_permitted = 1u,
    .vib_session_active = 0,
    .active_vib_count = 0u,
};

static int media_vib_is_right(uint32_t vh) {
    return ((vh >> 24) & 1u) != 0u;
}

static void media_vib_dispatch_lra(
    const struct NnHidVibrationValue *left_v,
    const struct NnHidVibrationValue *right_v
) {
    uint8_t report[64];
    if (lra_submit_live_vibration != NULL) {
        (void)lra_submit_live_vibration(left_v, right_v, report);
        pthread_mutex_lock(&g_media_mtx);
        memcpy(g_hid.last_hid_report, report, sizeof(report));
        pthread_mutex_unlock(&g_media_mtx);
        return;
    }
    if (lra_process_vibration == NULL) return;
    struct LraActuatorFrame frame;
    memset(&frame, 0, sizeof(frame));
    lra_process_vibration(left_v, right_v, false, &frame);
    if (lra_build_steamdeck_hid_packet != NULL) {
        lra_build_steamdeck_hid_packet(&frame, report);
        pthread_mutex_lock(&g_media_mtx);
        memcpy(g_hid.last_hid_report, report, sizeof(report));
        pthread_mutex_unlock(&g_media_mtx);
    }
}

static void media_vib_commit_batch(
    const uint32_t *handles,
    size_t n_handles,
    const struct NnHidVibrationValue *vals,
    size_t n_vals
) {
    if (!vals || n_vals == 0u) return;
    struct NnHidVibrationValue left_v, right_v;
    uint8_t permitted;

    pthread_mutex_lock(&g_media_mtx);
    if (handles != NULL && n_handles > 0u) {
        size_t count = (n_handles < n_vals) ? n_handles : n_vals;
        for (size_t i = 0u; i < count; i++) {
            if (media_vib_is_right(handles[i])) {
                g_hid.vib_right = vals[i];
            } else {
                g_hid.vib_left = vals[i];
            }
        }
    } else {
        g_hid.vib_left = vals[0];
        if (n_vals >= 2u) {
            g_hid.vib_right = vals[1];
        }
    }
    permitted = g_hid.vibration_permitted;
    left_v = g_hid.vib_left;
    right_v = g_hid.vib_right;
    pthread_mutex_unlock(&g_media_mtx);

    if (permitted) {
        media_vib_dispatch_lra(&left_v, &right_v);
    }
}

static size_t media_npad_id_to_slot(uint32_t npad_id) {
    if (npad_id < 8u) return (size_t)npad_id;
    if (npad_id == 0x20u) return 8u; /* Handheld */
    return 9u; /* Other */
}

static int media_handle_hid(HleCmifCtx *ctx) {
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (ctx->handle == HLE_HANDLE_HID_SHM) {
        if (cmd_id == 0u) {
            *ctx->out_copy_handle = HLE_HANDLE_HID_SHM;
        }
        return 1;
    }

    switch (cmd_id) {
    case 0u: /* CreateAppletResource */
        *ctx->out_handle = HLE_HANDLE_HID_SHM;
        return 1;

    case 1u:  /* ActivateDebugPad */
    case 21u: /* ActivateMouse */
    case 31u: /* ActivateKeyboard */
    case 70u: /* SetSixAxisSensorFusionParameters */
    case 79u: /* SetGyroscopeZeroDriftMode */
    case 91u: /* ActivateGesture */
    case 107u: /* DisconnectNpad */
    case 122u: /* SetNpadJoyAssignmentModeSingleByDefault */
    case 123u: /* SetNpadJoyAssignmentModeSingle */
    case 124u: /* SetNpadJoyAssignmentModeDual */
    case 125u: /* MergeSingleJoyAsDualNpad */
    case 126u: /* StartLrAssignmentMode */
    case 127u: /* StopLrAssignmentMode */
    case 130u: /* SwapNpadAssignment */
        return 1;

    case 11u: /* ActivateTouchScreen */
        pthread_mutex_lock(&g_media_mtx);
        g_hid.touch_active = 1;
        pthread_mutex_unlock(&g_media_mtx);
        return 1;

    case 66u: /* StartSixAxisSensor */
        pthread_mutex_lock(&g_media_mtx);
        g_hid.sixaxis_active = 1;
        pthread_mutex_unlock(&g_media_mtx);
        return 1;

    case 67u: /* StopSixAxisSensor */
        pthread_mutex_lock(&g_media_mtx);
        g_hid.sixaxis_active = 0;
        pthread_mutex_unlock(&g_media_mtx);
        return 1;

    case 68u: { /* IsSixAxisSensorFusionEnabled */
        pthread_mutex_lock(&g_media_mtx);
        uint32_t enabled = g_hid.sixaxis_fusion ? 1u : 0u;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &enabled, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 69u: /* EnableSixAxisSensorFusion */
        if (media_raw_avail(ctx, 16u, 1u)) {
            uint8_t en = ctx->tls_buf[ctx->off + 16u];
            pthread_mutex_lock(&g_media_mtx);
            g_hid.sixaxis_fusion = en ? 1u : 0u;
            pthread_mutex_unlock(&g_media_mtx);
        }
        return 1;

    case 100u: { /* SetSupportedNpadStyleSet(u32 style, u64 aruid) */
        uint32_t style = 0x07u;
        if (media_raw_avail(ctx, 16u, 4u)) {
            style = media_read_u32(ctx->tls_buf + ctx->off + 16u);
        }
        uint32_t evs[MEDIA_HID_MAX_NPADS];
        pthread_mutex_lock(&g_media_mtx);
        g_hid.supported_style_set = style;
        memcpy(evs, g_hid.npad_update_ev_wh, sizeof(evs));
        pthread_mutex_unlock(&g_media_mtx);
        for (size_t i = 0u; i < MEDIA_HID_MAX_NPADS; i++) {
            if (evs[i] != 0u) media_signal_event(evs[i]);
        }
        return 1;
    }

    case 101u: { /* GetSupportedNpadStyleSet */
        pthread_mutex_lock(&g_media_mtx);
        uint32_t style = g_hid.supported_style_set;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &style, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 102u: { /* SetSupportedNpadIdType */
        const HleIpcBuf *in_buf = media_first_in_buf(ctx);
        if (in_buf != NULL) {
            uint32_t ids[MEDIA_HID_MAX_NPADS];
            size_t got = hle_ipc_buf_read(in_buf, ids, sizeof(ids));
            uint32_t cnt = (uint32_t)(got / 4u);
            if (cnt > MEDIA_HID_MAX_NPADS) cnt = MEDIA_HID_MAX_NPADS;
            uint32_t evs[MEDIA_HID_MAX_NPADS];
            pthread_mutex_lock(&g_media_mtx);
            g_hid.supported_npad_count = cnt;
            if (cnt > 0u) {
                memcpy(g_hid.supported_npad_ids, ids, (size_t)cnt * 4u);
            }
            memcpy(evs, g_hid.npad_update_ev_wh, sizeof(evs));
            pthread_mutex_unlock(&g_media_mtx);
            for (size_t i = 0u; i < MEDIA_HID_MAX_NPADS; i++) {
                if (evs[i] != 0u) media_signal_event(evs[i]);
            }
        }
        return 1;
    }

    case 103u: /* ActivateNpad */
    case 109u: { /* ActivateNpadWithRevision */
        uint32_t rev = 0u;
        if (cmd_id == 109u && media_raw_avail(ctx, 16u, 4u)) {
            rev = media_read_u32(ctx->tls_buf + ctx->off + 16u);
        }
        uint32_t evs[MEDIA_HID_MAX_NPADS];
        pthread_mutex_lock(&g_media_mtx);
        g_hid.npad_active = 1;
        if (cmd_id == 109u) g_hid.npad_revision = rev;
        memcpy(evs, g_hid.npad_update_ev_wh, sizeof(evs));
        pthread_mutex_unlock(&g_media_mtx);
        for (size_t i = 0u; i < MEDIA_HID_MAX_NPADS; i++) {
            if (evs[i] != 0u) media_signal_event(evs[i]);
        }
        return 1;
    }

    case 104u: /* DeactivateNpad */
        pthread_mutex_lock(&g_media_mtx);
        g_hid.npad_active = 0;
        pthread_mutex_unlock(&g_media_mtx);
        return 1;

    case 106u: { /* AcquireNpadStyleSetUpdateEventHandle */
        uint32_t npad_id = 0u;
        if (media_raw_avail(ctx, 16u, 4u)) {
            npad_id = media_read_u32(ctx->tls_buf + ctx->off + 16u);
        }
        size_t slot = media_npad_id_to_slot(npad_id);
        pthread_mutex_lock(&g_media_mtx);
        uint32_t rh = g_hid.npad_update_ev_rh[slot];
        uint32_t wh = g_hid.npad_update_ev_wh[slot];
        pthread_mutex_unlock(&g_media_mtx);
        if (rh == 0u || wh == 0u) {
            uint32_t new_wh = 0u, new_rh = 0u;
            if (media_create_event(&new_wh, &new_rh, 1)) {
                pthread_mutex_lock(&g_media_mtx);
                if (g_hid.npad_update_ev_rh[slot] == 0u) {
                    g_hid.npad_update_ev_wh[slot] = new_wh;
                    g_hid.npad_update_ev_rh[slot] = new_rh;
                }
                rh = g_hid.npad_update_ev_rh[slot];
                pthread_mutex_unlock(&g_media_mtx);
            } else {
                rh = HLE_HANDLE_AUDOUT_EVENT;
            }
        } else {
            media_signal_event(wh);
        }
        *ctx->out_copy_handle = rh;
        return 1;
    }

    case 108u: { /* GetPlayerLedPattern */
        uint64_t pat = 1ULL;
        memcpy(payload, &pat, 8);
        *ctx->payload_sz = 8u;
        return 1;
    }

    case 120u: { /* SetNpadJoyHoldType */
        int64_t hold = 0;
        if (media_raw_avail(ctx, 24u, 8u)) {
            memcpy(&hold, ctx->tls_buf + ctx->off + 24u, 8);
        } else if (media_raw_avail(ctx, 16u, 8u)) {
            memcpy(&hold, ctx->tls_buf + ctx->off + 16u, 8);
        }
        pthread_mutex_lock(&g_media_mtx);
        g_hid.joy_hold_type = hold;
        pthread_mutex_unlock(&g_media_mtx);
        return 1;
    }

    case 121u: { /* GetNpadJoyHoldType */
        pthread_mutex_lock(&g_media_mtx);
        int64_t hold = g_hid.joy_hold_type;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &hold, 8);
        *ctx->payload_sz = 8u;
        return 1;
    }

    case 128u: { /* SetNpadHandheldActivationMode */
        int64_t mode = 0;
        if (media_raw_avail(ctx, 24u, 8u)) {
            memcpy(&mode, ctx->tls_buf + ctx->off + 24u, 8);
        } else if (media_raw_avail(ctx, 16u, 8u)) {
            memcpy(&mode, ctx->tls_buf + ctx->off + 16u, 8);
        }
        pthread_mutex_lock(&g_media_mtx);
        g_hid.handheld_activation_mode = mode;
        pthread_mutex_unlock(&g_media_mtx);
        return 1;
    }

    case 129u: { /* GetNpadHandheldActivationMode */
        pthread_mutex_lock(&g_media_mtx);
        int64_t mode = g_hid.handheld_activation_mode;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &mode, 8);
        *ctx->payload_sz = 8u;
        return 1;
    }

    case 200u: { /* GetVibrationDeviceInfo */
        uint32_t vh = media_raw_avail(ctx, 16u, 4u) ? media_read_u32(ctx->tls_buf + ctx->off + 16u) : 0u;
        uint32_t info[2] = { 1u /* LRA */, media_vib_is_right(vh) ? 1u : 0u };
        memcpy(payload, info, 8);
        *ctx->payload_sz = 8u;
        return 1;
    }

    case 201u: { /* SendVibrationValue */
        if (media_raw_avail(ctx, 16u, 20u)) {
            uint32_t vh = media_read_u32(ctx->tls_buf + ctx->off + 16u);
            struct NnHidVibrationValue val;
            memcpy(&val, ctx->tls_buf + ctx->off + 20u, sizeof(val));
            media_vib_commit_batch(&vh, 1u, &val, 1u);
        }
        return 1;
    }

    case 202u: { /* GetActualVibrationValue */
        uint32_t vh = media_raw_avail(ctx, 16u, 4u) ? media_read_u32(ctx->tls_buf + ctx->off + 16u) : 0u;
        struct NnHidVibrationValue val;
        pthread_mutex_lock(&g_media_mtx);
        val = media_vib_is_right(vh) ? g_hid.vib_right : g_hid.vib_left;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &val, sizeof(val));
        *ctx->payload_sz = sizeof(val);
        return 1;
    }

    case 203u: /* CreateActiveVibrationDeviceList */
        *ctx->out_handle = HLE_HANDLE_HID_VIB_LIST;
        return 1;

    case 204u: /* PermitVibration */
        if (media_raw_avail(ctx, 16u, 1u)) {
            uint8_t permit = ctx->tls_buf[ctx->off + 16u];
            pthread_mutex_lock(&g_media_mtx);
            g_hid.vibration_permitted = permit ? 1u : 0u;
            pthread_mutex_unlock(&g_media_mtx);
            if (!permit) {
                struct NnHidVibrationValue zero;
                memset(&zero, 0, sizeof(zero));
                media_vib_dispatch_lra(&zero, &zero);
            }
        }
        return 1;

    case 205u: { /* IsVibrationPermitted */
        pthread_mutex_lock(&g_media_mtx);
        uint32_t permitted = g_hid.vibration_permitted ? 1u : 0u;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &permitted, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 206u: { /* SendVibrationValues */
        const HleIpcBuf *in0 = media_in_buf_at(ctx, 0u);
        const HleIpcBuf *in1 = media_in_buf_at(ctx, 1u);
        uint32_t handles[MEDIA_HID_MAX_ACTIVE_VIB];
        struct NnHidVibrationValue vals[MEDIA_HID_MAX_ACTIVE_VIB];
        size_t n_handles = 0u, n_vals = 0u;
        if (ctx->na >= 2u || (ctx->na == 0u && ctx->nx >= 2u)) {
            if (in1 == NULL) return 1;
            if (in0 != NULL) {
                n_handles = hle_ipc_buf_read(in0, handles, sizeof(handles)) / sizeof(uint32_t);
            }
            n_vals = hle_ipc_buf_read(in1, vals, sizeof(vals)) / sizeof(struct NnHidVibrationValue);
        } else if (in0 != NULL) {
            n_vals = hle_ipc_buf_read(in0, vals, sizeof(struct NnHidVibrationValue) * 2u) /
                     sizeof(struct NnHidVibrationValue);
        }
        media_vib_commit_batch(handles, n_handles, vals, n_vals);
        return 1;
    }

    case 207u: /* SendVibrationGcErmCommand */
        return 1;

    case 208u: { /* GetActualVibrationGcErmCommand */
        uint64_t cmd = 0ULL;
        memcpy(payload, &cmd, 8);
        *ctx->payload_sz = 8u;
        return 1;
    }

    case 209u: /* BeginPermitVibrationSession */
        pthread_mutex_lock(&g_media_mtx);
        g_hid.vib_session_active = 1;
        pthread_mutex_unlock(&g_media_mtx);
        return 1;

    case 210u: /* EndPermitVibrationSession */
        pthread_mutex_lock(&g_media_mtx);
        g_hid.vib_session_active = 0;
        pthread_mutex_unlock(&g_media_mtx);
        {
            struct NnHidVibrationValue zero;
            memset(&zero, 0, sizeof(zero));
            media_vib_dispatch_lra(&zero, &zero);
        }
        return 1;

    case 211u: { /* IsVibrationDeviceMounted */
        uint32_t mounted = 1u;
        memcpy(payload, &mounted, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 212u:
    case 213u:
    case 214u:
        return 1;

    case 304u: /* ActivateSevenSixAxisSensor */
    case 305u: /* StartSevenSixAxisSensor */
    case 306u: /* InitializeSevenSixAxisSensor */
    case 307u: /* FinalizeSevenSixAxisSensor */
    case 310u: /* ResetSevenSixAxisSensorTimestamp */
        return 1;

    case 308u: { /* SetSevenSixAxisSensorFusionStrength */
        if (media_raw_avail(ctx, 16u, 4u)) {
            float strength = media_read_f32(ctx->tls_buf + ctx->off + 16u);
            pthread_mutex_lock(&g_media_mtx);
            g_hid.seven_sixaxis_fusion_strength = strength;
            pthread_mutex_unlock(&g_media_mtx);
        }
        return 1;
    }

    case 309u: { /* GetSevenSixAxisSensorFusionStrength */
        pthread_mutex_lock(&g_media_mtx);
        float strength = g_hid.seven_sixaxis_fusion_strength;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &strength, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    default:
        return 1;
    }
}

static int media_handle_hid_vib_list(HleCmifCtx *ctx) {
    uint32_t cmd_id = ctx->cmd_id;
    if (cmd_id == 0u) { /* Activate(VibrationDeviceHandle) */
        if (media_raw_avail(ctx, 16u, 4u)) {
            uint32_t vh = media_read_u32(ctx->tls_buf + ctx->off + 16u);
            pthread_mutex_lock(&g_media_mtx);
            int found = 0;
            for (uint32_t i = 0u; i < g_hid.active_vib_count; i++) {
                if (g_hid.active_vib_handles[i] == vh) {
                    found = 1;
                    break;
                }
            }
            if (!found && g_hid.active_vib_count < MEDIA_HID_MAX_ACTIVE_VIB) {
                g_hid.active_vib_handles[g_hid.active_vib_count++] = vh;
            }
            pthread_mutex_unlock(&g_media_mtx);
        }
        return 1;
    }
    if (cmd_id == 1u) {
        return 1;
    }
    return 1;
}

/* =========================================================================
 * 2. AudioOut Service (`audout:u`) & Buffer Lifecycle
 * ========================================================================= */
#define MEDIA_AUDOUT_QUEUE_CAP 32u

typedef struct {
    uint64_t tag;
    uint64_t release_at_frame;
} MediaAudioOutEntry;

typedef struct {
    uint64_t next;
    uint64_t buffer_va;
    uint64_t capacity;
    uint64_t data_size;
    uint64_t data_offset;
} MediaAudioOutBuffer;

typedef struct {
    uint32_t sample_rate;
    uint32_t channels;
    uint32_t state; /* 0 = Started, 1 = Stopped */
    float volume;
    uint64_t total_submitted_frames;
    uint64_t queued_end_frame;
    MediaAudioOutEntry pending[MEDIA_AUDOUT_QUEUE_CAP];
    size_t pending_head;
    size_t pending_count;
    uint64_t released[MEDIA_AUDOUT_QUEUE_CAP];
    size_t released_head;
    size_t released_count;
} MediaAudioOutState;

static MediaAudioOutState g_audout = {
    .sample_rate = 48000u,
    .channels = 2u,
    .state = 1u,
    .volume = 1.0f,
};

static void audout_push_released_locked(uint64_t tag) {
    if (g_audout.released_count >= MEDIA_AUDOUT_QUEUE_CAP) {
        g_audout.released_head = (g_audout.released_head + 1u) % MEDIA_AUDOUT_QUEUE_CAP;
        g_audout.released_count--;
    }
    size_t idx = (g_audout.released_head + g_audout.released_count) % MEDIA_AUDOUT_QUEUE_CAP;
    g_audout.released[idx] = tag;
    g_audout.released_count++;
}

static size_t audout_flush_all_locked(void) {
    size_t moved = g_audout.pending_count;
    while (g_audout.pending_count > 0u) {
        MediaAudioOutEntry e = g_audout.pending[g_audout.pending_head];
        g_audout.pending_head = (g_audout.pending_head + 1u) % MEDIA_AUDOUT_QUEUE_CAP;
        g_audout.pending_count--;
        audout_push_released_locked(e.tag);
    }
    __atomic_store_n(&g_audout_next_rel_atomic, 0ULL, __ATOMIC_RELEASE);
    return moved;
}

static void audout_pump_released_locked(uint64_t frames_played, int has_hw_clock) {
    if (has_hw_clock) {
        while (g_audout.pending_count > 0u) {
            MediaAudioOutEntry e = g_audout.pending[g_audout.pending_head];
            if (frames_played < e.release_at_frame) {
                break;
            }
            g_audout.pending_head = (g_audout.pending_head + 1u) % MEDIA_AUDOUT_QUEUE_CAP;
            g_audout.pending_count--;
            audout_push_released_locked(e.tag);
        }
    }
    uint64_t next_rel = (g_audout.pending_count > 0u)
        ? g_audout.pending[g_audout.pending_head].release_at_frame
        : 0ULL;
    __atomic_store_n(&g_audout_next_rel_atomic, next_rel, __ATOMIC_RELEASE);
}

static size_t media_submit_scaled_pcm(
    const uint8_t *src_bytes,
    size_t frames,
    uint32_t channels,
    float vol,
    int aligned_s16
) {
    if (vol >= 0.999f && aligned_s16) {
        const int16_t *pcm_ptr = NULL;
        memcpy(&pcm_ptr, &src_bytes, sizeof(pcm_ptr));
        return media_submit_pcm_channels(pcm_ptr, frames, channels);
    }

    enum { kChunkFrames = 256u };
    int16_t tmp[kChunkFrames * 6u];
    size_t offset = 0u;
    size_t total = 0u;
    size_t frame_bytes = (size_t)channels * sizeof(int16_t);
    while (offset < frames) {
        size_t n = frames - offset;
        if (n > (size_t)kChunkFrames) n = (size_t)kChunkFrames;
        memcpy(tmp, src_bytes + offset * frame_bytes, n * frame_bytes);
        if (vol < 0.999f) {
            size_t samples = n * (size_t)channels;
            for (size_t i = 0u; i < samples; i++) {
                float scaled = (float)tmp[i] * vol;
                tmp[i] = media_clamp_s16_i32((int32_t)scaled);
            }
        }
        size_t acc = media_submit_pcm_channels(tmp, n, channels);
        total += acc;
        if (acc < n) break;
        offset += n;
    }
    return total;
}

static int media_handle_audout_mgr(HleCmifCtx *ctx) {
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (cmd_id == 0u || cmd_id == 2u) { /* ListAudioOuts / Auto */
        const HleIpcBuf *out_buf = media_first_out_buf(ctx);
        if (out_buf != NULL) {
            uint8_t name_rec[256];
            memset(name_rec, 0, sizeof(name_rec));
            memcpy(name_rec, "DeviceOut", 9);
            (void)hle_ipc_buf_write(out_buf, name_rec, sizeof(name_rec));
        }
        int32_t count = 1;
        memcpy(payload, &count, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    if (cmd_id == 1u || cmd_id == 3u) { /* OpenAudioOut / Auto */
        uint32_t req_ch = 2u;
        if (media_raw_avail(ctx, 20u, 2u)) {
            uint16_t ch16 = media_read_u16(ctx->tls_buf + ctx->off + 20u);
            if (ch16 == 6u) req_ch = 6u;
        }
        const HleIpcBuf *out_buf = media_first_out_buf(ctx);
        if (out_buf != NULL) {
            uint8_t name_rec[256];
            memset(name_rec, 0, sizeof(name_rec));
            memcpy(name_rec, "DeviceOut", 9);
            (void)hle_ipc_buf_write(out_buf, name_rec, sizeof(name_rec));
        }

        pthread_mutex_lock(&g_media_mtx);
        memset(&g_audout, 0, sizeof(g_audout));
        g_audout.sample_rate = 48000u;
        g_audout.channels = req_ch;
        g_audout.state = 1u; /* Stopped */
        g_audout.volume = 1.0f;
        __atomic_store_n(&g_audout_started_atomic, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&g_audout_next_rel_atomic, 0ULL, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_media_mtx);

        uint32_t sr = 48000u, ch = req_ch, fmt = 2u, st = 1u;
        *ctx->out_handle = HLE_HANDLE_AUDOUT_DEV;
        memcpy(payload + 0, &sr, 4);
        memcpy(payload + 4, &ch, 4);
        memcpy(payload + 8, &fmt, 4);
        memcpy(payload + 12, &st, 4);
        *ctx->payload_sz = 16u;
        return 1;
    }

    return 1;
}

static int media_handle_audout_dev(HleCmifCtx *ctx) {
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    switch (cmd_id) {
    case 0u: { /* GetAudioOutState */
        pthread_mutex_lock(&g_media_mtx);
        uint32_t st = g_audout.state;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &st, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 1u: { /* StartAudioOut */
        media_ensure_audio_cb_registered();
        if (deck_audio_out_init != NULL) {
            (void)deck_audio_out_init(48000u, 2u);
        }
        pthread_mutex_lock(&g_media_mtx);
        g_audout.state = 0u; /* Started */
        __atomic_store_n(&g_audout_started_atomic, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_media_mtx);
        media_signal_event(HLE_HANDLE_AUDOUT_EVENT);
        return 1;
    }

    case 2u: { /* StopAudioOut */
        pthread_mutex_lock(&g_media_mtx);
        g_audout.state = 1u; /* Stopped */
        __atomic_store_n(&g_audout_started_atomic, 0, __ATOMIC_RELEASE);
        (void)audout_flush_all_locked();
        pthread_mutex_unlock(&g_media_mtx);
        media_signal_event(HLE_HANDLE_AUDOUT_EVENT);
        return 1;
    }

    case 3u:   /* AppendAudioOutBuffer */
    case 7u: { /* AppendAudioOutBufferAuto */
        const HleIpcBuf *in_buf = media_first_in_buf(ctx);
        /* Keep legacy synthetic inline (pcm_va, frames) path when no A/X buffer is attached. */
        if (in_buf == NULL && cmd_id == 3u && media_raw_avail(ctx, 16u, 16u)) {
            uint8_t *gb = hle_internal_guest_base();
            uint64_t pcm_va = media_read_u64(ctx->tls_buf + ctx->off + 16u);
            uint64_t frames = media_read_u64(ctx->tls_buf + ctx->off + 24u);
            uint64_t accepted = 0ULL;
            if ((pcm_va & 1ULL) == 0ULL && frames > 0ULL && frames <= 48000ULL &&
                hle_internal_guest_range_ok(pcm_va, frames * 4ULL)) {
                accepted = (uint64_t)deck_audio_out_submit(
                    (const int16_t *)(gb + pcm_va),
                    (size_t)frames
                );
            }
            memcpy(payload, &accepted, 8);
            *ctx->payload_sz = 8u;
            return 1;
        }

        uint64_t tag = media_raw_avail(ctx, 16u, 8u)
            ? media_read_u64(ctx->tls_buf + ctx->off + 16u)
            : 0ULL;
        MediaAudioOutBuffer abuf;
        memset(&abuf, 0, sizeof(abuf));
        if (in_buf != NULL && hle_ipc_buf_read(in_buf, &abuf, sizeof(abuf)) >= sizeof(abuf)) {
            media_ensure_audio_cb_registered();
            pthread_mutex_lock(&g_media_mtx);
            uint32_t ch = (g_audout.channels == 6u) ? 6u : 2u;
            float vol = g_audout.volume;
            pthread_mutex_unlock(&g_media_mtx);

            uint64_t frame_bytes = (uint64_t)ch * 2ULL;
            uint64_t frames = abuf.data_size / frame_bytes;
            if (abuf.buffer_va != 0ULL && abuf.data_offset <= UINT64_MAX - abuf.buffer_va) {
                uint64_t pcm_va = abuf.buffer_va + abuf.data_offset;
                if (frames > 0ULL && frames <= 48000ULL * 4ULL &&
                    hle_internal_guest_range_ok(pcm_va, frames * frame_bytes)) {
                    uint8_t *gb = hle_internal_guest_base();
                    if (gb != NULL) {
                        (void)media_submit_scaled_pcm(
                            gb + pcm_va,
                            (size_t)frames,
                            ch,
                            vol,
                            (pcm_va & 1ULL) == 0ULL
                        );
                    }
                }
            }

            uint64_t played_now = media_frames_played_safe();
            pthread_mutex_lock(&g_media_mtx);
            g_audout.total_submitted_frames += frames;
            if (g_audout.queued_end_frame < played_now) {
                g_audout.queued_end_frame = played_now;
            }
            uint64_t release_at = g_audout.queued_end_frame + frames;
            g_audout.queued_end_frame = release_at;

            if (g_audout.pending_count >= MEDIA_AUDOUT_QUEUE_CAP) {
                MediaAudioOutEntry old = g_audout.pending[g_audout.pending_head];
                g_audout.pending_head = (g_audout.pending_head + 1u) % MEDIA_AUDOUT_QUEUE_CAP;
                g_audout.pending_count--;
                audout_push_released_locked(old.tag);
            }
            size_t tail = (g_audout.pending_head + g_audout.pending_count) % MEDIA_AUDOUT_QUEUE_CAP;
            g_audout.pending[tail].tag = tag;
            g_audout.pending[tail].release_at_frame = release_at;
            g_audout.pending_count++;
            __atomic_store_n(
                &g_audout_next_rel_atomic,
                g_audout.pending[g_audout.pending_head].release_at_frame,
                __ATOMIC_RELEASE
            );
            pthread_mutex_unlock(&g_media_mtx);
        }
        return 1;
    }

    case 4u: /* RegisterBufferEvent */
        media_ensure_audio_cb_registered();
        *ctx->out_copy_handle = HLE_HANDLE_AUDOUT_EVENT;
        return 1;

    case 5u:   /* GetReleasedAudioOutBuffers */
    case 8u: { /* GetReleasedAudioOutBuffersAuto */
        int has_hw = (deck_audio_out_frames_played != NULL);
        uint64_t played_now = media_frames_played_safe();
        const HleIpcBuf *out_buf = media_first_out_buf(ctx);
        uint64_t out_tags[MEDIA_AUDOUT_QUEUE_CAP];
        size_t max_tags = out_buf ? (size_t)(out_buf->size / 8ULL) : 0u;
        if (max_tags > MEDIA_AUDOUT_QUEUE_CAP) max_tags = MEDIA_AUDOUT_QUEUE_CAP;
        size_t out_cnt = 0u;

        pthread_mutex_lock(&g_media_mtx);
        audout_pump_released_locked(played_now, has_hw);
        while (out_cnt < max_tags && g_audout.released_count > 0u) {
            out_tags[out_cnt++] = g_audout.released[g_audout.released_head];
            g_audout.released_head = (g_audout.released_head + 1u) % MEDIA_AUDOUT_QUEUE_CAP;
            g_audout.released_count--;
        }
        pthread_mutex_unlock(&g_media_mtx);

        if (out_buf != NULL && out_cnt > 0u) {
            (void)hle_ipc_buf_write(out_buf, out_tags, out_cnt * sizeof(uint64_t));
        }
        uint32_t ret_cnt = (uint32_t)out_cnt;
        memcpy(payload, &ret_cnt, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 6u: { /* ContainsAudioOutBuffer */
        uint64_t tag = media_raw_avail(ctx, 16u, 8u)
            ? media_read_u64(ctx->tls_buf + ctx->off + 16u)
            : 0ULL;
        int has_hw = (deck_audio_out_frames_played != NULL);
        uint64_t played_now = media_frames_played_safe();
        uint32_t found = 0u;

        pthread_mutex_lock(&g_media_mtx);
        audout_pump_released_locked(played_now, has_hw);
        for (size_t i = 0u; i < g_audout.pending_count; i++) {
            size_t idx = (g_audout.pending_head + i) % MEDIA_AUDOUT_QUEUE_CAP;
            if (g_audout.pending[idx].tag == tag) {
                found = 1u;
                break;
            }
        }
        pthread_mutex_unlock(&g_media_mtx);

        memcpy(payload, &found, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 9u: { /* GetAudioOutBufferCount */
        int has_hw = (deck_audio_out_frames_played != NULL);
        uint64_t played_now = media_frames_played_safe();
        pthread_mutex_lock(&g_media_mtx);
        audout_pump_released_locked(played_now, has_hw);
        uint32_t cnt = (uint32_t)g_audout.pending_count;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &cnt, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 10u: { /* GetAudioOutPlayedSampleCount */
        uint64_t played = media_frames_played_safe();
        pthread_mutex_lock(&g_media_mtx);
        if (deck_audio_out_frames_played == NULL) {
            played = g_audout.total_submitted_frames;
        }
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &played, 8);
        *ctx->payload_sz = 8u;
        return 1;
    }

    case 11u: { /* FlushAudioOutBuffers */
        pthread_mutex_lock(&g_media_mtx);
        size_t moved = audout_flush_all_locked();
        pthread_mutex_unlock(&g_media_mtx);
        media_signal_event(HLE_HANDLE_AUDOUT_EVENT);
        uint32_t flushed = (moved > 0u) ? 1u : 0u;
        memcpy(payload, &flushed, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 12u: { /* SetAudioOutVolume */
        if (media_raw_avail(ctx, 16u, 4u)) {
            float vol = media_clamp_vol(media_read_f32(ctx->tls_buf + ctx->off + 16u));
            pthread_mutex_lock(&g_media_mtx);
            g_audout.volume = vol;
            pthread_mutex_unlock(&g_media_mtx);
        }
        return 1;
    }

    case 13u: { /* GetAudioOutVolume */
        pthread_mutex_lock(&g_media_mtx);
        float vol = g_audout.volume;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &vol, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    default:
        return 1;
    }
}

/* =========================================================================
 * 3. AudioRenderer (`audren:u`: IAudioDevice + IAudioRenderer)
 * ========================================================================= */
#define MEDIA_AUDREN_MAX_VOICES 128u
#define MEDIA_AUDREN_MIX_CAP    2048u

typedef struct {
    int in_use;
    float volume;
    uint32_t event_wh;
    uint32_t event_rh;
} MediaAudioDeviceSlot;

typedef struct {
    uint32_t active_wb_idx;
    uint64_t played_samples;
    uint32_t played_wave_buffers;
    double sample_pos;
    int16_t adpcm_yn1;
    int16_t adpcm_yn2;
    uint64_t last_wb_va;
} MediaAudrenVoiceRuntime;

#define MEDIA_AUDREN_MAX_EFFECTS 8u
#define MEDIA_AUDREN_DELAY_CAP   2400u /* 50 ms stereo @ 48 kHz */

typedef struct {
    float z1[2];
    float z2[2];
} MediaAudrenBiquadState;

typedef struct {
    int in_use;
    uint32_t handle;
    uint32_t sample_rate;
    uint32_t sample_count;
    uint32_t mix_buffer_count;
    uint32_t voice_count;
    uint32_t sink_count;
    uint32_t effect_count;
    uint32_t state; /* 0 = Started, 1 = Stopped */
    uint32_t rendering_time_limit;
    uint32_t event_wh;
    uint32_t event_rh;
    uint64_t elapsed_frame_count;
    MediaAudrenVoiceRuntime voices[MEDIA_AUDREN_MAX_VOICES];
    MediaAudrenBiquadState biquad[MEDIA_AUDREN_MAX_EFFECTS];
    float delay_ring[MEDIA_AUDREN_DELAY_CAP * 2u];
    uint32_t delay_pos;
} MediaAudrenInstance;

static float audren_sanitize_f32(float x) {
    if (!(x == x) || x > 1.0e6f || x < -1.0e6f) return 0.0f;
    return x;
}

static float audren_clamp_pcm_f32(float x) {
    x = audren_sanitize_f32(x);
    if (x > 1.0f) return 1.0f;
    if (x < -1.0f) return -1.0f;
    return x;
}

static void audren_apply_mix_routing(
    const uint8_t *in_mem,
    size_t in_sz,
    size_t in_mix_off,
    uint32_t in_mixes_sz,
    uint32_t sc,
    float *mix_lr
) {
    if (!in_mem || in_mixes_sz < 0x10u || in_mix_off > in_sz || (size_t)in_mixes_sz > in_sz - in_mix_off) {
        return;
    }
    const uint8_t *mptr = in_mem + in_mix_off;
    uint8_t mix_in_use = mptr[0x04];
    float mix_vol = media_read_f32(mptr + 0x00u);
    if (!mix_in_use) return;
    mix_vol = audren_sanitize_f32(mix_vol);
    if (mix_vol < 0.0f || mix_vol > 4.0f) return;
    for (uint32_t i = 0u; i < sc * 2u; i++) {
        mix_lr[i] = audren_sanitize_f32(mix_lr[i] * mix_vol);
    }
}

static void audren_apply_effects(
    MediaAudrenInstance *inst,
    const uint8_t *in_mem,
    size_t in_sz,
    size_t in_effect_off,
    uint32_t effect_cnt,
    size_t effect_stride,
    uint32_t sc,
    float *mix_lr
) {
    if (!inst || !in_mem || effect_cnt == 0u || effect_stride < 0x38u || in_effect_off > in_sz) {
        return;
    }
    uint32_t limit = (effect_cnt < MEDIA_AUDREN_MAX_EFFECTS) ? effect_cnt : MEDIA_AUDREN_MAX_EFFECTS;
    for (uint32_t e = 0u; e < limit; e++) {
        size_t off = in_effect_off + (size_t)e * effect_stride;
        if (effect_stride > in_sz - off) break;
        const uint8_t *eptr = in_mem + off;
        uint8_t type = eptr[0x00];
        uint8_t enabled = eptr[0x01];
        if (!enabled) continue;

        if (type == 1u) { /* BufferMixer gain stage */
            float gain = audren_sanitize_f32(media_read_f32(eptr + 0x20u));
            if (gain >= 0.0f && gain <= 2.0f) {
                for (uint32_t i = 0u; i < sc * 2u; i++) {
                    mix_lr[i] = audren_sanitize_f32(mix_lr[i] * gain);
                }
            }
        } else if (type == 6u) { /* BiquadFilter (Direct Form II Transposed) */
            float b0 = audren_sanitize_f32(media_read_f32(eptr + 0x20u));
            float b1 = audren_sanitize_f32(media_read_f32(eptr + 0x24u));
            float b2 = audren_sanitize_f32(media_read_f32(eptr + 0x28u));
            float a1 = audren_sanitize_f32(media_read_f32(eptr + 0x2Cu));
            float a2 = audren_sanitize_f32(media_read_f32(eptr + 0x30u));
            float mag_a = (a1 < 0.0f ? -a1 : a1) + (a2 < 0.0f ? -a2 : a2);
            if ((b0 == 0.0f && b1 == 0.0f && b2 == 0.0f) || mag_a >= 4.0f) {
                continue;
            }
            MediaAudrenBiquadState *bq = &inst->biquad[e];
            for (uint32_t i = 0u; i < sc; i++) {
                for (uint32_t ch = 0u; ch < 2u; ch++) {
                    float x = audren_sanitize_f32(mix_lr[i * 2u + ch]);
                    float y = b0 * x + bq->z1[ch];
                    float nz1 = b1 * x - a1 * y + bq->z2[ch];
                    float nz2 = b2 * x - a2 * y;
                    if (!(y == y) || !(nz1 == nz1) || !(nz2 == nz2) ||
                        y > 1.0e6f || y < -1.0e6f) {
                        bq->z1[ch] = 0.0f;
                        bq->z2[ch] = 0.0f;
                        y = x;
                    } else {
                        bq->z1[ch] = nz1;
                        bq->z2[ch] = nz2;
                    }
                    mix_lr[i * 2u + ch] = y;
                }
            }
        } else if (type == 3u || type == 4u) { /* Delay / Reverb feedback tap */
            uint32_t d_samples = media_read_u32(eptr + 0x20u);
            float wet = audren_sanitize_f32(media_read_f32(eptr + 0x24u));
            float fb = audren_sanitize_f32(media_read_f32(eptr + 0x28u));
            if (d_samples == 0u) d_samples = 480u;
            if (d_samples >= MEDIA_AUDREN_DELAY_CAP) d_samples = MEDIA_AUDREN_DELAY_CAP - 1u;
            if (wet < 0.0f) wet = 0.0f;
            if (wet > 1.0f) wet = 1.0f;
            if (fb < 0.0f) fb = 0.0f;
            if (fb > 0.85f) fb = 0.85f;
            for (uint32_t i = 0u; i < sc; i++) {
                uint32_t rpos = (inst->delay_pos + MEDIA_AUDREN_DELAY_CAP - d_samples) % MEDIA_AUDREN_DELAY_CAP;
                uint32_t wpos = inst->delay_pos;
                for (uint32_t ch = 0u; ch < 2u; ch++) {
                    float dry = audren_sanitize_f32(mix_lr[i * 2u + ch]);
                    float tap = audren_sanitize_f32(inst->delay_ring[rpos * 2u + ch]);
                    inst->delay_ring[wpos * 2u + ch] = audren_clamp_pcm_f32(dry + tap * fb);
                    mix_lr[i * 2u + ch] = dry + tap * wet;
                }
                inst->delay_pos = (inst->delay_pos + 1u) % MEDIA_AUDREN_DELAY_CAP;
            }
        }
    }
}

static MediaAudioDeviceSlot g_auddevs[MEDIA_AUDDEV_MAX_SLOTS];
static MediaAudrenInstance g_audrens[MEDIA_AUDREN_MAX_SLOTS];

static const int16_t g_default_adpcm_coeffs[16] = {
    0, 0,
    2048, 0,
    0, 2048,
    1024, 1024,
    4096, -2048,
    3584, -1536,
    3072, -1024,
    4608, -2560
};

static int16_t audren_decode_adpcm_sample(
    const uint8_t *wb_data,
    size_t wb_size,
    uint32_t sample_idx,
    const int16_t coeffs[16],
    MediaAudrenVoiceRuntime *vrt
) {
    uint32_t frame_idx = sample_idx / 14u;
    uint32_t nib_idx = sample_idx % 14u;
    size_t frame_off = (size_t)frame_idx * 8u;
    if (frame_off + 8u > wb_size) {
        return 0;
    }
    uint8_t hdr = wb_data[frame_off];
    uint32_t pred = (hdr >> 4) & 0x7u;
    int32_t scale = 1 << (hdr & 0xFu);
    uint8_t byte_val = wb_data[frame_off + 1u + (nib_idx >> 1)];
    int32_t nib = ((nib_idx & 1u) != 0u) ? (int32_t)(byte_val & 0xFu) : (int32_t)((byte_val >> 4) & 0xFu);
    if (nib >= 8) nib -= 16;

    int32_t c1 = coeffs[pred * 2u + 0u];
    int32_t c2 = coeffs[pred * 2u + 1u];
    int32_t pred_val = c1 * (int32_t)vrt->adpcm_yn1 + c2 * (int32_t)vrt->adpcm_yn2;
    int32_t samp = ((nib * scale) << 11) + 1024 + pred_val;
    int16_t out = media_clamp_s16_i32(samp >> 11);
    vrt->adpcm_yn2 = vrt->adpcm_yn1;
    vrt->adpcm_yn1 = out;
    return out;
}

static void audren_mix_voice(
    const uint8_t *vptr,
    size_t voice_stride,
    uint32_t renderer_sr,
    uint32_t sample_count,
    MediaAudrenVoiceRuntime *vrt,
    float *mix_lr
) {
    if (voice_stride < 0x130u) return;
    uint8_t in_use = vptr[0x09];
    uint8_t play_state = vptr[0x0A];
    uint8_t fmt = vptr[0x0B];
    if (!in_use || play_state != 0u) return;

    uint32_t vsr = media_read_u32(vptr + 0x0C);
    if (vsr == 0u) vsr = renderer_sr;
    uint32_t vch = media_read_u32(vptr + 0x18);
    if (vch == 0u || vch > 6u) vch = 1u;
    float pitch = media_read_f32(vptr + 0x1C);
    float vol = media_read_f32(vptr + 0x20);
    if (!(pitch > 0.0f && pitch <= 16.0f)) pitch = 1.0f;
    if (!(vol >= 0.0f && vol <= 4.0f)) vol = 1.0f;

    uint32_t wb_idx = vrt->active_wb_idx % 4u;
    const uint8_t *wb = vptr + 0x50u + (size_t)wb_idx * 0x38u;
    uint64_t buf_va = media_read_u64(wb + 0x00u);
    uint64_t buf_sz = media_read_u64(wb + 0x08u);
    uint32_t start_off = media_read_u32(wb + 0x10u);
    uint32_t end_off = media_read_u32(wb + 0x14u);
    uint8_t looping = wb[0x18];

    if (buf_va == 0ULL || buf_sz == 0ULL || end_off <= start_off) {
        return;
    }
    if (buf_sz > (64ULL << 20) || !hle_internal_guest_range_ok(buf_va, buf_sz)) {
        return;
    }
    const uint8_t *gb = hle_internal_guest_base();
    if (!gb) return;
    const uint8_t *wb_data = gb + buf_va;

    if (vrt->last_wb_va != buf_va) {
        vrt->last_wb_va = buf_va;
        vrt->sample_pos = (double)start_off;
        vrt->adpcm_yn1 = 0;
        vrt->adpcm_yn2 = 0;
        if (fmt == 6u) {
            uint64_t ctx_va = media_read_u64(wb + 0x20u);
            uint64_t ctx_sz = media_read_u64(wb + 0x28u);
            if (ctx_va != 0ULL && ctx_sz >= 8ULL && hle_internal_guest_range_ok(ctx_va, 8ULL)) {
                memcpy(&vrt->adpcm_yn1, gb + ctx_va + 4u, 2);
                memcpy(&vrt->adpcm_yn2, gb + ctx_va + 6u, 2);
            }
        }
    }

    int16_t coeffs[16];
    memcpy(coeffs, g_default_adpcm_coeffs, sizeof(coeffs));
    if (fmt == 6u && voice_stride >= 0x140u) {
        uint64_t c_va = media_read_u64(vptr + 0x130u);
        uint64_t c_sz = media_read_u64(vptr + 0x138u);
        if (c_va != 0ULL && c_sz >= 32ULL && hle_internal_guest_range_ok(c_va, 32ULL)) {
            memcpy(coeffs, gb + c_va, 32u);
        }
    }

    double step = (double)pitch * ((double)vsr / (double)renderer_sr);
    uint32_t last_adpcm_decoded = UINT32_MAX;
    int16_t last_adpcm_sample = 0;

    for (uint32_t i = 0u; i < sample_count; i++) {
        uint32_t sidx = (uint32_t)vrt->sample_pos;
        if (sidx >= end_off) {
            if (looping) {
                vrt->sample_pos = (double)start_off;
                sidx = start_off;
            } else {
                vrt->played_wave_buffers++;
                vrt->active_wb_idx = (vrt->active_wb_idx + 1u) % 4u;
                vrt->last_wb_va = 0ULL;
                break;
            }
        }

        float fl = 0.0f, fr = 0.0f;
        if (fmt == 2u) { /* PcmInt16 */
            size_t frame_off = (size_t)sidx * (size_t)vch * 2u;
            if (frame_off + (size_t)vch * 2u <= (size_t)buf_sz) {
                int16_t s0 = 0, s1 = 0;
                memcpy(&s0, wb_data + frame_off, 2);
                if (vch >= 2u) {
                    memcpy(&s1, wb_data + frame_off + 2u, 2);
                } else {
                    s1 = s0;
                }
                fl = ((float)s0 / 32768.0f) * vol;
                fr = ((float)s1 / 32768.0f) * vol;
            }
        } else if (fmt == 6u) { /* Adpcm */
            if (sidx != last_adpcm_decoded) {
                last_adpcm_sample = audren_decode_adpcm_sample(
                    wb_data, (size_t)buf_sz, sidx, coeffs, vrt
                );
                last_adpcm_decoded = sidx;
            }
            float sf = ((float)last_adpcm_sample / 32768.0f) * vol;
            fl = sf;
            fr = sf;
        }

        mix_lr[i * 2u + 0u] += fl;
        mix_lr[i * 2u + 1u] += fr;
        vrt->sample_pos += step;
        vrt->played_samples++;
    }
}

static void audren_process_update(
    MediaAudrenInstance *inst,
    const HleIpcBuf *in_buf,
    const HleIpcBuf *out_buf
) {
    if (!out_buf || out_buf->size < 0x40ULL) return;

    uint8_t in_hdr_bytes[0x40];
    memset(in_hdr_bytes, 0, sizeof(in_hdr_bytes));
    size_t in_sz = 0u;
    uint8_t *in_mem = NULL;
    if (in_buf != NULL && in_buf->size >= 0x40ULL && in_buf->size <= 0x400000ULL) {
        in_sz = (size_t)in_buf->size;
        in_mem = (uint8_t *)malloc(in_sz);
        if (in_mem != NULL) {
            size_t got = hle_ipc_buf_read(in_buf, in_mem, in_sz);
            if (got < 0x40u) {
                free(in_mem);
                in_mem = NULL;
                in_sz = 0u;
            } else {
                in_sz = got;
                memcpy(in_hdr_bytes, in_mem, 0x40u);
            }
        }
    }

    uint32_t rev = media_read_u32(in_hdr_bytes + 0x00u);
    uint32_t in_behav_sz = media_read_u32(in_hdr_bytes + 0x04u);
    uint32_t in_pools_sz = media_read_u32(in_hdr_bytes + 0x08u);
    uint32_t in_voices_sz = media_read_u32(in_hdr_bytes + 0x0Cu);
    uint32_t in_effects_sz = media_read_u32(in_hdr_bytes + 0x14u);
    uint32_t in_mixes_sz = media_read_u32(in_hdr_bytes + 0x18u);
    uint32_t in_sinks_sz = media_read_u32(in_hdr_bytes + 0x1Cu);
    uint32_t in_perf_sz = media_read_u32(in_hdr_bytes + 0x20u);
    (void)in_perf_sz;

    uint32_t pool_cnt = in_pools_sz / 0x20u;
    uint32_t voice_stride = 0x170u;
    uint32_t voice_cnt = 0u;
    if (inst->voice_count > 0u && (size_t)in_voices_sz >= (size_t)inst->voice_count * 0x100u) {
        voice_cnt = inst->voice_count;
        voice_stride = in_voices_sz / inst->voice_count;
    } else {
        voice_cnt = in_voices_sz / 0x170u;
    }
    uint32_t effect_cnt = (inst->effect_count > 0u && (size_t)in_effects_sz >= (size_t)inst->effect_count * 0x20u)
        ? inst->effect_count : (in_effects_sz / 0xC0u);
    uint32_t sink_cnt = (inst->sink_count > 0u && (size_t)in_sinks_sz >= (size_t)inst->sink_count * 0x20u)
        ? inst->sink_count : (in_sinks_sz / 0x140u);

    size_t out_cap = (size_t)out_buf->size;
    if (out_cap > 0x400000u) out_cap = 0x400000u;
    uint8_t *out_mem = (uint8_t *)calloc(1u, out_cap);
    if (!out_mem) {
        free(in_mem);
        return;
    }

    /* Output order after 0x40 header:
     *   MemoryPool -> Voice -> Effect -> Sink -> PerformanceMetrics (0x10) -> Behavior (0xB0) -> RenderInfo (0x10)
     */
    const size_t fixed_tail_sz = 0x10u + 0xB0u + 0x10u;
    size_t var_cap = (out_cap >= 0x40u + fixed_tail_sz)
        ? (out_cap - 0x40u - fixed_tail_sz)
        : (out_cap - 0x40u);

    size_t cursor = 0x40u;

    /* 1. MemoryPool (out_hdr+0x08, pool_cnt * 0x10) */
    size_t max_pools = var_cap / 0x10u;
    if ((size_t)pool_cnt > max_pools) pool_cnt = (uint32_t)max_pools;
    uint32_t out_pools_sz = pool_cnt * 0x10u;
    size_t in_pool_off = 0x40u + (size_t)in_behav_sz;
    for (uint32_t i = 0u; i < pool_cnt; i++) {
        uint32_t st = 0u;
        if (in_mem && in_pool_off <= in_sz &&
            (size_t)i * 0x20u + 0x14u <= in_sz - in_pool_off) {
            uint32_t req_st = media_read_u32(in_mem + in_pool_off + (size_t)i * 0x20u + 0x10u);
            if (req_st == 4u) st = 5u;      /* RequestAttach -> Attached */
            else if (req_st == 2u) st = 3u; /* RequestDetach -> Detached */
            else if (req_st == 5u || req_st == 3u) st = req_st;
        }
        memcpy(out_mem + cursor + (size_t)i * 0x10u, &st, 4);
    }
    cursor += (size_t)out_pools_sz;

    /* 2. Voice (out_hdr+0x0C, voice_cnt * 0x10) */
    size_t rem_var = (0x40u + var_cap >= cursor) ? (0x40u + var_cap - cursor) : 0u;
    size_t max_voices = rem_var / 0x10u;
    if ((size_t)voice_cnt > max_voices) voice_cnt = (uint32_t)max_voices;
    uint32_t out_voices_sz = voice_cnt * 0x10u;
    size_t in_voice_off = in_pool_off + (size_t)in_pools_sz;
    uint32_t sc = inst->sample_count;
    if (sc == 0u) sc = 240u;
    if (sc > MEDIA_AUDREN_MIX_CAP) sc = MEDIA_AUDREN_MIX_CAP;

    float mix_lr[MEDIA_AUDREN_MIX_CAP * 2u];
    memset(mix_lr, 0, (size_t)sc * 2u * sizeof(float));

    for (uint32_t v = 0u; v < voice_cnt; v++) {
        if (v < MEDIA_AUDREN_MAX_VOICES && inst->state == 0u && in_mem != NULL &&
            in_voice_off <= in_sz &&
            (size_t)(v + 1u) * (size_t)voice_stride <= in_sz - in_voice_off) {
            audren_mix_voice(
                in_mem + in_voice_off + (size_t)v * (size_t)voice_stride,
                (size_t)voice_stride,
                inst->sample_rate ? inst->sample_rate : 48000u,
                sc,
                &inst->voices[v],
                mix_lr
            );
        }
        if (v < MEDIA_AUDREN_MAX_VOICES) {
            uint8_t *vo = out_mem + cursor + (size_t)v * 0x10u;
            memcpy(vo + 0x00u, &inst->voices[v].played_samples, 8);
            memcpy(vo + 0x08u, &inst->voices[v].played_wave_buffers, 4);
        }
    }
    cursor += (size_t)out_voices_sz;

    size_t in_effect_off = in_voice_off + (size_t)in_voices_sz;
    size_t in_mix_off = in_effect_off + (size_t)in_effects_sz;
    size_t in_effect_stride = (effect_cnt > 0u) ? ((size_t)in_effects_sz / (size_t)effect_cnt) : 0u;

    /* 3. Effect (out_hdr+0x14, effect_cnt * 0x90 for REV2+, 0x10 for REV1) */
    rem_var = (0x40u + var_cap >= cursor) ? (0x40u + var_cap - cursor) : 0u;
    size_t effect_stride = 0x90u;
    if (effect_cnt > 0u) {
        size_t need_90 = (size_t)effect_cnt * 0x90u + (size_t)sink_cnt * 0x20u;
        size_t need_10 = (size_t)effect_cnt * 0x10u + (size_t)sink_cnt * 0x20u;
        if (rem_var == need_10) {
            effect_stride = 0x10u;
        } else if (rem_var == need_90) {
            effect_stride = 0x90u;
        } else if (rev == 0x31564552u) { /* 'REV1' */
            effect_stride = 0x10u;
        } else if (rem_var >= need_90) {
            effect_stride = 0x90u;
        } else {
            effect_stride = 0x10u;
        }
    }
    size_t max_effects = rem_var / effect_stride;
    if ((size_t)effect_cnt > max_effects) effect_cnt = (uint32_t)max_effects;
    uint32_t out_effects_sz = effect_cnt * (uint32_t)effect_stride;
    cursor += (size_t)out_effects_sz;

    if (inst->state == 0u) {
        audren_apply_mix_routing(in_mem, in_sz, in_mix_off, in_mixes_sz, sc, mix_lr);
        audren_apply_effects(
            inst, in_mem, in_sz, in_effect_off, effect_cnt, in_effect_stride, sc, mix_lr
        );
    }

    /* 4. Sink (out_hdr+0x1C, sink_cnt * 0x20) */
    rem_var = (0x40u + var_cap >= cursor) ? (0x40u + var_cap - cursor) : 0u;
    size_t max_sinks = rem_var / 0x20u;
    if ((size_t)sink_cnt > max_sinks) sink_cnt = (uint32_t)max_sinks;
    uint32_t out_sinks_sz = sink_cnt * 0x20u;
    cursor += (size_t)out_sinks_sz;

    if (inst->state == 0u) {
        int16_t out_pcm[MEDIA_AUDREN_MIX_CAP * 2u];
        for (uint32_t i = 0u; i < sc * 2u; i++) {
            float s = audren_clamp_pcm_f32(mix_lr[i]) * 32767.0f;
            if (s >= 32767.0f) out_pcm[i] = 32767;
            else if (s <= -32768.0f) out_pcm[i] = -32768;
            else out_pcm[i] = (int16_t)s;
        }
        (void)media_submit_pcm_channels(out_pcm, (size_t)sc, 2u);
    }

    /* 5. PerformanceMetrics (out_hdr+0x20, always 0x10) */
    uint32_t out_perf_sz = (cursor + 0x10u <= out_cap) ? 0x10u : 0u;
    cursor += (size_t)out_perf_sz;

    /* 6. Behavior (out_hdr+0x04, always 0xB0, zeroed so error_count == 0 at +0xA0) */
    uint32_t out_behav_sz = (cursor + 0xB0u <= out_cap) ? 0xB0u : 0u;
    cursor += (size_t)out_behav_sz;

    /* 7. RenderInfo (out_hdr+0x28, always 0x10, +0x00 = elapsed_frame_count) */
    uint32_t out_render_sz = (cursor + 0x10u <= out_cap) ? 0x10u : 0u;
    if (out_render_sz == 0x10u) {
        if (inst->state == 0u) {
            inst->elapsed_frame_count++;
        }
        memcpy(out_mem + cursor + 0x00u, &inst->elapsed_frame_count, 8);
    }
    cursor += (size_t)out_render_sz;

    /* 8. Write out_hdr (0x40 bytes) */
    uint32_t total_sz = (uint32_t)cursor;
    memcpy(out_mem + 0x00u, &rev, 4);
    memcpy(out_mem + 0x04u, &out_behav_sz, 4);
    memcpy(out_mem + 0x08u, &out_pools_sz, 4);
    memcpy(out_mem + 0x0Cu, &out_voices_sz, 4);
    memcpy(out_mem + 0x14u, &out_effects_sz, 4);
    memcpy(out_mem + 0x1Cu, &out_sinks_sz, 4);
    memcpy(out_mem + 0x20u, &out_perf_sz, 4);
    memcpy(out_mem + 0x28u, &out_render_sz, 4);
    memcpy(out_mem + 0x3Cu, &total_sz, 4);

    (void)hle_ipc_buf_write(out_buf, out_mem, cursor);
    free(out_mem);
    free(in_mem);
}

static int media_handle_audren_mgr(HleCmifCtx *ctx) {
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (cmd_id == 0u || cmd_id == 3u) { /* OpenAudioRenderer / Auto */
        uint32_t sr = 48000u, sc = 240u, mbc = 24u, vc = 0u, skc = 0u, efc = 0u;
        if (media_raw_avail(ctx, 16u, 28u)) {
            uint32_t p_sr = media_read_u32(ctx->tls_buf + ctx->off + 16u + 0u);
            uint32_t p_sc = media_read_u32(ctx->tls_buf + ctx->off + 16u + 4u);
            uint32_t p_mb = media_read_u32(ctx->tls_buf + ctx->off + 16u + 8u);
            if (p_sr > 0u) sr = p_sr;
            if (p_sc > 0u) sc = p_sc;
            if (p_mb > 0u) mbc = p_mb;
            vc = media_read_u32(ctx->tls_buf + ctx->off + 16u + 16u);
            skc = media_read_u32(ctx->tls_buf + ctx->off + 16u + 20u);
            efc = media_read_u32(ctx->tls_buf + ctx->off + 16u + 24u);
        }

        pthread_mutex_lock(&g_media_mtx);
        size_t slot = 0u;
        for (size_t i = 0u; i < MEDIA_AUDREN_MAX_SLOTS; i++) {
            if (!g_audrens[i].in_use) {
                slot = i;
                break;
            }
        }
        MediaAudrenInstance *inst = &g_audrens[slot];
        memset(inst, 0, sizeof(*inst));
        inst->in_use = 1;
        inst->handle = (slot == 0u) ? HLE_HANDLE_AUDREN_INST : (MEDIA_AUDREN_HANDLE_BASE + (uint32_t)slot);
        inst->sample_rate = sr;
        inst->sample_count = sc;
        inst->mix_buffer_count = mbc;
        inst->voice_count = vc;
        inst->sink_count = skc;
        inst->effect_count = efc;
        inst->state = 1u; /* Stopped */
        inst->rendering_time_limit = 100u;
        uint32_t out_h = inst->handle;
        pthread_mutex_unlock(&g_media_mtx);

        uint32_t wh = 0u, rh = 0u;
        if (!media_create_event(&wh, &rh, 1)) {
            rh = HLE_HANDLE_AUDOUT_EVENT;
        }
        pthread_mutex_lock(&g_media_mtx);
        inst->event_wh = wh;
        inst->event_rh = rh;
        __atomic_store_n(&g_audren_ev_wh_atomic[slot], wh, __ATOMIC_RELEASE);
        __atomic_store_n(&g_audren_started_atomic[slot], 0, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_media_mtx);

        *ctx->out_handle = out_h;
        return 1;
    }

    if (cmd_id == 1u) { /* GetWorkBufferSize */
        uint64_t work_sz = 0x40000ULL;
        memcpy(payload, &work_sz, 8);
        *ctx->payload_sz = 8u;
        return 1;
    }

    if (cmd_id == 2u || cmd_id == 4u) { /* GetAudioDeviceService / WithRevisionInfo */
        pthread_mutex_lock(&g_media_mtx);
        size_t slot = 0u;
        for (size_t i = 0u; i < MEDIA_AUDDEV_MAX_SLOTS; i++) {
            if (!g_auddevs[i].in_use) {
                slot = i;
                break;
            }
        }
        MediaAudioDeviceSlot *dev = &g_auddevs[slot];
        memset(dev, 0, sizeof(*dev));
        dev->in_use = 1;
        dev->volume = 1.0f;
        pthread_mutex_unlock(&g_media_mtx);

        uint32_t wh = 0u, rh = 0u;
        if (!media_create_event(&wh, &rh, 1)) {
            rh = HLE_HANDLE_AUDOUT_EVENT;
        }
        pthread_mutex_lock(&g_media_mtx);
        dev->event_wh = wh;
        dev->event_rh = rh;
        pthread_mutex_unlock(&g_media_mtx);

        *ctx->out_handle = MEDIA_AUDDEV_HANDLE_BASE + (uint32_t)slot;
        return 1;
    }

    return 1;
}

static int media_handle_auddev(HleCmifCtx *ctx) {
    uint32_t slot = ctx->handle - MEDIA_AUDDEV_HANDLE_BASE;
    if (slot >= MEDIA_AUDDEV_MAX_SLOTS) return 0;

    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    switch (cmd_id) {
    case 0u:   /* ListAudioDeviceName */
    case 6u: { /* ListAudioDeviceNameAuto */
        const HleIpcBuf *out_buf = media_first_out_buf(ctx);
        if (out_buf != NULL) {
            uint8_t name_rec[256];
            memset(name_rec, 0, sizeof(name_rec));
            memcpy(name_rec, "AudioBuiltInSpeakerOutput", 25);
            (void)hle_ipc_buf_write(out_buf, name_rec, sizeof(name_rec));
        }
        int32_t count = 1;
        memcpy(payload, &count, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 1u:   /* SetAudioDeviceOutputVolume */
    case 7u: { /* SetAudioDeviceOutputVolumeAuto */
        if (media_raw_avail(ctx, 16u, 4u)) {
            float vol = media_clamp_vol(media_read_f32(ctx->tls_buf + ctx->off + 16u));
            pthread_mutex_lock(&g_media_mtx);
            g_auddevs[slot].volume = vol;
            pthread_mutex_unlock(&g_media_mtx);
        }
        return 1;
    }

    case 2u:   /* GetAudioDeviceOutputVolume */
    case 8u: { /* GetAudioDeviceOutputVolumeAuto */
        pthread_mutex_lock(&g_media_mtx);
        float vol = g_auddevs[slot].in_use ? g_auddevs[slot].volume : 1.0f;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &vol, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 3u:    /* GetActiveAudioDeviceName */
    case 10u:   /* GetActiveAudioDeviceNameAuto */
    case 13u: { /* GetActiveAudioOutputDeviceName */
        const HleIpcBuf *out_buf = media_first_out_buf(ctx);
        if (out_buf != NULL) {
            uint8_t name_rec[256];
            memset(name_rec, 0, sizeof(name_rec));
            memcpy(name_rec, "AudioBuiltInSpeakerOutput", 25);
            (void)hle_ipc_buf_write(out_buf, name_rec, sizeof(name_rec));
        }
        return 1;
    }

    case 4u:    /* QueryAudioDeviceSystemEvent */
    case 11u:   /* QueryAudioDeviceInputEvent */
    case 12u: { /* QueryAudioDeviceOutputEvent */
        pthread_mutex_lock(&g_media_mtx);
        uint32_t rh = g_auddevs[slot].event_rh ? g_auddevs[slot].event_rh : HLE_HANDLE_AUDOUT_EVENT;
        uint32_t wh = g_auddevs[slot].event_wh;
        pthread_mutex_unlock(&g_media_mtx);
        if (wh != 0u) media_signal_event(wh);
        *ctx->out_copy_handle = rh;
        return 1;
    }

    case 5u: { /* GetActiveChannelCount */
        uint32_t ch = 2u;
        memcpy(payload, &ch, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    default:
        return 1;
    }
}

static int media_handle_audren_inst(HleCmifCtx *ctx) {
    size_t slot = (ctx->handle == HLE_HANDLE_AUDREN_INST)
        ? 0u
        : (size_t)(ctx->handle - MEDIA_AUDREN_HANDLE_BASE);
    if (slot >= MEDIA_AUDREN_MAX_SLOTS) return 0;

    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    pthread_mutex_lock(&g_media_mtx);
    MediaAudrenInstance *inst = &g_audrens[slot];
    if (!inst->in_use) {
        memset(inst, 0, sizeof(*inst));
        inst->in_use = 1;
        inst->handle = ctx->handle;
        inst->sample_rate = 48000u;
        inst->sample_count = 240u;
        inst->mix_buffer_count = 24u;
        inst->state = 1u;
        inst->rendering_time_limit = 100u;
    }

    switch (cmd_id) {
    case 0u: { /* GetSampleRate */
        uint32_t sr = inst->sample_rate ? inst->sample_rate : 48000u;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &sr, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 1u: { /* GetSampleCount */
        uint32_t sc = inst->sample_count ? inst->sample_count : 240u;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &sc, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 2u: { /* GetMixBufferCount */
        uint32_t mb = inst->mix_buffer_count ? inst->mix_buffer_count : 24u;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &mb, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 3u: { /* GetState */
        uint32_t st = inst->state;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &st, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    case 4u:   /* RequestUpdate */
    case 10u: { /* RequestUpdateAuto */
        MediaAudrenInstance snap = *inst;
        pthread_mutex_unlock(&g_media_mtx);

        media_ensure_audio_cb_registered();
        const HleIpcBuf *in_buf = media_first_in_buf(ctx);
        const HleIpcBuf *out_buf = media_first_out_buf(ctx);
        audren_process_update(&snap, in_buf, out_buf);

        pthread_mutex_lock(&g_media_mtx);
        memcpy(inst->voices, snap.voices, sizeof(inst->voices));
        inst->elapsed_frame_count = snap.elapsed_frame_count;
        pthread_mutex_unlock(&g_media_mtx);
        return 1;
    }

    case 5u: { /* Start */
        inst->state = 0u;
        uint32_t wh = inst->event_wh;
        __atomic_store_n(&g_audren_started_atomic[slot], 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_media_mtx);
        media_ensure_audio_cb_registered();
        if (deck_audio_out_init != NULL) {
            (void)deck_audio_out_init(48000u, 2u);
        }
        if (wh != 0u) media_signal_event(wh);
        return 1;
    }

    case 6u: { /* Stop */
        inst->state = 1u;
        __atomic_store_n(&g_audren_started_atomic[slot], 0, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_media_mtx);
        return 1;
    }

    case 7u: { /* QuerySystemEvent */
        uint32_t wh = inst->event_wh;
        uint32_t rh = inst->event_rh;
        pthread_mutex_unlock(&g_media_mtx);
        if (rh == 0u || wh == 0u) {
            if (!media_create_event(&wh, &rh, 1)) {
                rh = HLE_HANDLE_AUDOUT_EVENT;
            } else {
                pthread_mutex_lock(&g_media_mtx);
                inst->event_wh = wh;
                inst->event_rh = rh;
                __atomic_store_n(&g_audren_ev_wh_atomic[slot], wh, __ATOMIC_RELEASE);
                pthread_mutex_unlock(&g_media_mtx);
            }
        } else {
            media_signal_event(wh);
        }
        *ctx->out_copy_handle = rh;
        return 1;
    }

    case 8u: { /* SetRenderingTimeLimit */
        uint32_t pct = media_raw_avail(ctx, 16u, 4u)
            ? media_read_u32(ctx->tls_buf + ctx->off + 16u)
            : 100u;
        inst->rendering_time_limit = pct;
        pthread_mutex_unlock(&g_media_mtx);
        return 1;
    }

    case 9u: { /* GetRenderingTimeLimit */
        uint32_t pct = inst->rendering_time_limit;
        pthread_mutex_unlock(&g_media_mtx);
        memcpy(payload, &pct, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    default:
        pthread_mutex_unlock(&g_media_mtx);
        return 1;
    }
}

/* =========================================================================
 * 4. Hardware Opus Decoder (`hwopus`)
 * ========================================================================= */
typedef void *(*opus_decoder_create_fn)(int32_t fs, int channels, int *error);
typedef int (*opus_decode_fn)(
    void *st,
    const unsigned char *data,
    int32_t len,
    int16_t *pcm,
    int frame_size,
    int decode_fec
);
typedef void (*opus_decoder_destroy_fn)(void *st);

typedef struct {
    int probed;
    void *so;
    opus_decoder_create_fn create_fn;
    opus_decode_fn decode_fn;
    opus_decoder_destroy_fn destroy_fn;
} MediaOpusLib;

typedef struct {
    int in_use;
    uint32_t sample_rate;
    uint32_t channels;
    void *opus_st;
} MediaOpusSlot;

static MediaOpusLib g_opus_lib;
static MediaOpusSlot g_opus_slots[MEDIA_HWOPUS_MAX_SLOTS];

static void hwopus_ensure_lib_locked(void) {
    if (g_opus_lib.probed) return;
    g_opus_lib.probed = 1;
#ifdef _WIN32
    void *so = dlopen("opus.dll", RTLD_LAZY | RTLD_LOCAL);
    if (!so) {
        so = dlopen("libopus-0.dll", RTLD_LAZY | RTLD_LOCAL);
    }
#else
    void *so = dlopen("libopus.so.0", RTLD_LAZY | RTLD_LOCAL);
#endif
    if (!so) return;
    void *s_create = dlsym(so, "opus_decoder_create");
    void *s_decode = dlsym(so, "opus_decode");
    void *s_destroy = dlsym(so, "opus_decoder_destroy");
    if (!s_create || !s_decode || !s_destroy) {
        dlclose(so);
        return;
    }
    g_opus_lib.so = so;
    memcpy(&g_opus_lib.create_fn, &s_create, sizeof(g_opus_lib.create_fn));
    memcpy(&g_opus_lib.decode_fn, &s_decode, sizeof(g_opus_lib.decode_fn));
    memcpy(&g_opus_lib.destroy_fn, &s_destroy, sizeof(g_opus_lib.destroy_fn));
}

static uint32_t media_read_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static int media_handle_hwopus_mgr(HleCmifCtx *ctx) {
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (cmd_id == 1u || cmd_id == 3u || cmd_id == 5u) { /* GetWorkBufferSize* */
        uint32_t work_sz = (cmd_id == 3u) ? 0x20000u : 0x10000u;
        memcpy(payload, &work_sz, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    if (cmd_id == 0u || cmd_id == 2u || cmd_id == 4u) { /* OpenHardwareOpusDecoder* */
        uint32_t sr = 48000u, ch = 2u;
        if (media_raw_avail(ctx, 16u, 8u)) {
            uint32_t p_sr = media_read_u32(ctx->tls_buf + ctx->off + 16u);
            uint32_t p_ch = media_read_u32(ctx->tls_buf + ctx->off + 20u);
            if (p_sr == 8000u || p_sr == 12000u || p_sr == 16000u || p_sr == 24000u || p_sr == 48000u) {
                sr = p_sr;
            }
            if (p_ch >= 1u && p_ch <= 6u) {
                ch = p_ch;
            }
        }

        pthread_mutex_lock(&g_media_mtx);
        hwopus_ensure_lib_locked();
        size_t slot = 0u;
        for (size_t i = 0u; i < MEDIA_HWOPUS_MAX_SLOTS; i++) {
            if (!g_opus_slots[i].in_use) {
                slot = i;
                break;
            }
        }
        if (g_opus_slots[slot].in_use && g_opus_slots[slot].opus_st && g_opus_lib.destroy_fn) {
            g_opus_lib.destroy_fn(g_opus_slots[slot].opus_st);
        }
        memset(&g_opus_slots[slot], 0, sizeof(g_opus_slots[slot]));
        g_opus_slots[slot].in_use = 1;
        g_opus_slots[slot].sample_rate = sr;
        g_opus_slots[slot].channels = ch;
        if (g_opus_lib.create_fn && ch <= 2u) {
            int err = 0;
            g_opus_slots[slot].opus_st = g_opus_lib.create_fn((int32_t)sr, (int)ch, &err);
            if (err != 0) {
                if (g_opus_slots[slot].opus_st && g_opus_lib.destroy_fn) {
                    g_opus_lib.destroy_fn(g_opus_slots[slot].opus_st);
                }
                g_opus_slots[slot].opus_st = NULL;
            }
        }
        pthread_mutex_unlock(&g_media_mtx);

        *ctx->out_handle = MEDIA_HWOPUS_HANDLE_BASE + (uint32_t)slot;
        return 1;
    }

    return 1;
}

static int media_handle_hwopus_dec(HleCmifCtx *ctx) {
    uint32_t slot = ctx->handle - MEDIA_HWOPUS_HANDLE_BASE;
    if (slot >= MEDIA_HWOPUS_MAX_SLOTS) return 0;

    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (cmd_id == 1u || cmd_id == 3u) { /* SetContext / SetContextForMultiStream */
        return 1;
    }

    pthread_mutex_lock(&g_media_mtx);
    uint32_t ch = g_opus_slots[slot].in_use ? g_opus_slots[slot].channels : 2u;
    void *opus_st = g_opus_slots[slot].opus_st;
    opus_decode_fn dec_fn = g_opus_lib.decode_fn;
    pthread_mutex_unlock(&g_media_mtx);

    if (ch == 0u) ch = 2u;
    const HleIpcBuf *in_buf = media_first_in_buf(ctx);
    const HleIpcBuf *out_buf = media_first_out_buf(ctx);

    uint32_t max_frames = 0u;
    if (out_buf != NULL && out_buf->size >= (uint64_t)ch * 2ULL) {
        uint64_t mf = out_buf->size / ((uint64_t)ch * 2ULL);
        max_frames = (mf > 5760ULL) ? 5760u : (uint32_t)mf;
    }

    uint32_t decoded_samples = 0u;
    if (max_frames > 0u) {
        size_t pcm_bytes = (size_t)max_frames * (size_t)ch * sizeof(int16_t);
        int16_t *pcm_out = (int16_t *)calloc(1u, pcm_bytes);
        if (pcm_out != NULL) {
            if (in_buf != NULL && in_buf->size > 0ULL && in_buf->size <= 65536ULL &&
                opus_st != NULL && dec_fn != NULL) {
                size_t pkt_cap = (size_t)in_buf->size;
                uint8_t *pkt = (uint8_t *)malloc(pkt_cap);
                if (pkt != NULL) {
                    size_t got = hle_ipc_buf_read(in_buf, pkt, pkt_cap);
                    const uint8_t *raw_ptr = pkt;
                    size_t raw_len = got;
                    if (got >= 8u) {
                        uint32_t be_sz = media_read_be32(pkt);
                        if (be_sz > 0u && (size_t)be_sz + 8u <= got) {
                            raw_ptr = pkt + 8u;
                            raw_len = (size_t)be_sz;
                        }
                    }
                    if (raw_len > 0u) {
                        int rc = dec_fn(opus_st, raw_ptr, (int32_t)raw_len, pcm_out, (int)max_frames, 0);
                        if (rc > 0) {
                            decoded_samples = (uint32_t)rc;
                        }
                    }
                    free(pkt);
                }
            }
            if (decoded_samples == 0u) {
                /* Graceful silent frame fallback so compressed BGM/voice threads continue cleanly. */
                decoded_samples = (max_frames >= 960u) ? 960u : max_frames;
            }
            (void)hle_ipc_buf_write(out_buf, pcm_out, (size_t)decoded_samples * (size_t)ch * 2u);
            free(pcm_out);
        }
    }

    uint32_t decoded_bytes = decoded_samples * ch * 2u;
    memcpy(payload + 0u, &decoded_bytes, 4);
    memcpy(payload + 4u, &decoded_samples, 4);
    if (cmd_id >= 4u) { /* *WithPerf */
        uint64_t perf_us = 100ULL;
        memcpy(payload + 8u, &perf_us, 8);
        *ctx->payload_sz = 16u;
    } else {
        *ctx->payload_sz = 8u;
    }
    return 1;
}

/* =========================================================================
 * Top-level Media Dispatcher
 * ========================================================================= */
int hle_svc_media_dispatch(HleCmifCtx *ctx) {
    if (!ctx) return 0;
    uint32_t handle = ctx->handle;

    if (handle == HLE_HANDLE_HID || handle == HLE_HANDLE_HID_SHM) {
        return media_handle_hid(ctx);
    }
    if (handle == HLE_HANDLE_HID_VIB_LIST) {
        return media_handle_hid_vib_list(ctx);
    }
    if (handle == HLE_HANDLE_AUDOUT) {
        return media_handle_audout_mgr(ctx);
    }
    if (handle == HLE_HANDLE_AUDOUT_DEV) {
        return media_handle_audout_dev(ctx);
    }
    if (handle == HLE_HANDLE_AUDREN) {
        return media_handle_audren_mgr(ctx);
    }
    if (handle == HLE_HANDLE_AUDREN_INST ||
        (handle >= MEDIA_AUDREN_HANDLE_BASE && handle < MEDIA_AUDREN_HANDLE_BASE + MEDIA_AUDREN_MAX_SLOTS)) {
        return media_handle_audren_inst(ctx);
    }
    if (handle >= MEDIA_AUDDEV_HANDLE_BASE && handle < MEDIA_AUDDEV_HANDLE_BASE + MEDIA_AUDDEV_MAX_SLOTS) {
        return media_handle_auddev(ctx);
    }
    if (handle == HLE_HANDLE_HWOPUS) {
        return media_handle_hwopus_mgr(ctx);
    }
    if (handle >= MEDIA_HWOPUS_HANDLE_BASE && handle < MEDIA_HWOPUS_HANDLE_BASE + MEDIA_HWOPUS_MAX_SLOTS) {
        return media_handle_hwopus_dec(ctx);
    }
    return 0;
}
