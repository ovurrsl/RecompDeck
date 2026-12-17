/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "hle_services.h"
#include <string.h>

/* Applet Manager CMIF services (appletOE / appletAE sub-interfaces). */
int hle_svc_am_dispatch(HleCmifCtx *ctx) {
    uint32_t handle = ctx->handle;
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (handle == HLE_HANDLE_OE) {
        if (cmd_id == 0u || cmd_id == 10u || cmd_id == 350u) {
            *ctx->out_handle = HLE_HANDLE_OE_APP_PROXY;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_OE_APP_PROXY) {
        if (cmd_id == 0u) *ctx->out_handle = HLE_HANDLE_OE_COMMON_STATE;
        else if (cmd_id == 1u) *ctx->out_handle = HLE_HANDLE_OE_SELF_CTRL;
        else if (cmd_id == 2u) *ctx->out_handle = HLE_HANDLE_OE_WINDOW_CTRL;
        else if (cmd_id == 3u) *ctx->out_handle = HLE_HANDLE_OE_AUDIO_CTRL;
        else if (cmd_id == 4u) *ctx->out_handle = HLE_HANDLE_OE_DISPLAY_CTRL;
        else if (cmd_id == 10u) *ctx->out_handle = HLE_HANDLE_OE_PROCESS_WIND;
        else if (cmd_id == 11u) *ctx->out_handle = HLE_HANDLE_OE_LIB_CREATOR;
        else if (cmd_id == 20u) *ctx->out_handle = HLE_HANDLE_OE_APP_FUNCS;
        else if (cmd_id == 1000u) *ctx->out_handle = HLE_HANDLE_OE_DEBUG_FUNCS;
        return 1;
    }

    if (handle == HLE_HANDLE_OE_COMMON_STATE) {
        if (cmd_id == 0u) {
            *ctx->out_copy_handle = HLE_HANDLE_OE_EVENT;
        } else if (cmd_id == 1u) {
            uint32_t msg = 0u;
            if (ctx->tls_len >= 64u && hle_internal_oe_pop_msg(&msg)) {
                memcpy(payload, &msg, 4);
                *ctx->payload_sz = 4u;
            } else {
                *ctx->out_result = 0x680u; /* ResultNoMessages */
            }
        } else if (cmd_id == 5u) {
            uint32_t mode = 0u; /* Handheld */
            memcpy(payload, &mode, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 6u) {
            uint32_t perf = 0u; /* Normal */
            memcpy(payload, &perf, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 9u) {
            uint32_t focus = 1u; /* InFocus */
            memcpy(payload, &focus, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 13u || cmd_id == 61u || cmd_id == 63u) {
            *ctx->out_copy_handle = HLE_HANDLE_OE_SUSPEND_EVENT;
        } else if (cmd_id == 30u || cmd_id == 31u || cmd_id == 32u) {
            *ctx->out_handle = HLE_HANDLE_OE_LOCK_ACCESSOR;
        } else if (cmd_id == 60u) {
            int32_t dims[2] = { 1280, 720 };
            memcpy(payload, dims, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 91u) {
            uint32_t cfg = 0x00020003u;
            memcpy(payload, &cfg, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 130u) {
            hle_internal_oe_push_msg(95u); /* StartupLogoDisappeared */
        } else if (cmd_id == 300u) {
            uint32_t region = 1u; /* Global */
            memcpy(payload, &region, 4);
            *ctx->payload_sz = 4u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_OE_LOCK_ACCESSOR) {
        if (cmd_id == 1u) {
            uint8_t acquired = 1u;
            memcpy(payload, &acquired, 1);
            *ctx->payload_sz = 4u;
            if (ctx->off + 17u <= ctx->raw_end &&
                ctx->off + 17u <= ctx->tls_len &&
                ctx->tls_buf[ctx->off + 16u] != 0u) {
                *ctx->out_copy_handle = HLE_HANDLE_OE_LAUNCH_EVENT;
            }
        } else if (cmd_id == 3u) {
            *ctx->out_copy_handle = HLE_HANDLE_OE_LAUNCH_EVENT;
        } else if (cmd_id == 4u) {
            uint8_t locked = 0u;
            memcpy(payload, &locked, 1);
            *ctx->payload_sz = 4u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_OE_SELF_CTRL) {
        if (cmd_id == 9u) {
            *ctx->out_copy_handle = HLE_HANDLE_OE_LAUNCH_EVENT;
        } else if (cmd_id == 91u) {
            *ctx->out_copy_handle = HLE_HANDLE_OE_SUSPEND_EVENT;
        } else if (cmd_id == 40u) {
            uint64_t layer_id = 1ULL;
            memcpy(payload, &layer_id, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 41u || cmd_id == 44u) {
            uint64_t ids[2] = { 1ULL, 2ULL };
            memcpy(payload, ids, 16);
            *ctx->payload_sz = 16u;
        } else if (cmd_id == 69u) {
            uint8_t disabled = 0u;
            memcpy(payload, &disabled, 1);
            *ctx->payload_sz = 4u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_OE_WINDOW_CTRL) {
        if (cmd_id == 1u) {
            uint64_t aruid = 1ULL;
            memcpy(payload, &aruid, 8);
            *ctx->payload_sz = 8u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_OE_AUDIO_CTRL ||
        handle == HLE_HANDLE_OE_DISPLAY_CTRL ||
        handle == HLE_HANDLE_OE_PROCESS_WIND ||
        handle == HLE_HANDLE_OE_LIB_CREATOR ||
        handle == HLE_HANDLE_OE_DEBUG_FUNCS) {
        return 1;
    }

    if (handle == HLE_HANDLE_OE_APP_FUNCS) {
        if (cmd_id == 1u) {
            *ctx->out_result = 0x680u; /* NoData on cold boot */
        } else if (cmd_id == 20u) {
            uint64_t req = 0ULL;
            memcpy(payload, &req, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 21u) {
            memcpy(payload, "en-US\0\0\0", 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 40u) {
            uint32_t started = 1u;
            memcpy(payload, &started, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 50u) {
            static const uint8_t pseudo_id[16] = {
                0x52u, 0x44u, 0x65u, 0x63u, 0x6Bu, 0x50u, 0x73u, 0x65u,
                0x75u, 0x64u, 0x6Fu, 0x44u, 0x65u, 0x76u, 0x49u, 0x64u
            };
            memcpy(payload, pseudo_id, 16);
            *ctx->payload_sz = 16u;
        } else if (cmd_id == 66u || cmd_id == 67u) {
            *ctx->out_result = 0u;
        } else if (cmd_id == 130u) {
            *ctx->out_copy_handle = HLE_HANDLE_OE_GPU_ERR_EVENT;
        } else if (cmd_id == 131u || cmd_id == 140u) {
            *ctx->out_copy_handle = HLE_HANDLE_OE_EVENT;
        }
        return 1;
    }

    return 0;
}
