/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "hle_services.h"
#include "../deck_hw/deck_input.h"
#include <string.h>

/* Media CMIF services (hid, audout, audren). */
int hle_svc_media_dispatch(HleCmifCtx *ctx) {
    uint32_t handle = ctx->handle;
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (handle == HLE_HANDLE_HID) {
        if (cmd_id == 0u) *ctx->out_handle = HLE_HANDLE_HID_SHM;
        return 1;
    }

    if (handle == HLE_HANDLE_HID_SHM) {
        if (cmd_id == 0u) *ctx->out_copy_handle = HLE_HANDLE_HID_SHM;
        return 1;
    }

    if (handle == HLE_HANDLE_AUDOUT) {
        if (cmd_id == 1u || cmd_id == 3u) {
            uint32_t sr = 48000u, ch = 2u, fmt = 2u, st = 1u; /* 48kHz stereo PCM16 */
            *ctx->out_handle = HLE_HANDLE_AUDOUT_DEV;
            memcpy(payload + 0, &sr, 4);
            memcpy(payload + 4, &ch, 4);
            memcpy(payload + 8, &fmt, 4);
            memcpy(payload + 12, &st, 4);
            *ctx->payload_sz = 16u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_AUDOUT_DEV) {
        if (cmd_id == 4u) {
            *ctx->out_copy_handle = HLE_HANDLE_AUDOUT_EVENT;
        } else if (cmd_id == 3u && ctx->off + 32u <= ctx->tls_len) {
            uint8_t *gb = hle_internal_guest_base();
            uint64_t pcm_va = 0, frames = 0;
            memcpy(&pcm_va, ctx->tls_buf + ctx->off + 16u, 8);
            memcpy(&frames, ctx->tls_buf + ctx->off + 24u, 8);
            uint64_t accepted = 0;
            if ((pcm_va & 1ULL) == 0 && frames > 0 && frames <= 48000ULL &&
                hle_internal_guest_range_ok(pcm_va, frames * 4ULL)) {
                accepted = (uint64_t)deck_audio_out_submit(
                    (const int16_t *)(gb + pcm_va), (size_t)frames
                );
            }
            memcpy(payload, &accepted, 8);
            *ctx->payload_sz = 8u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_AUDREN) {
        if (cmd_id == 0u) {
            *ctx->out_handle = HLE_HANDLE_AUDREN_INST;
        } else if (cmd_id == 1u) {
            uint64_t work_sz = 0x40000ULL;
            memcpy(payload, &work_sz, 8);
            *ctx->payload_sz = 8u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_AUDREN_INST) {
        return 1;
    }

    return 0;
}
