/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "hle_services.h"
#include <string.h>

static int g_oe_preselected_popped = 0;

void hle_svc_am_reset(void) {
    __atomic_store_n(&g_oe_preselected_popped, 0, __ATOMIC_RELEASE);
}

static const HleIpcBuf *am_first_out_buf(const HleCmifCtx *ctx) {
    for (uint32_t i = 0u; i < ctx->nb; i++) {
        if (ctx->b_bufs[i].addr != 0ULL && ctx->b_bufs[i].size > 0ULL) {
            return &ctx->b_bufs[i];
        }
    }
    for (uint32_t i = 0u; i < ctx->nc; i++) {
        if (ctx->c_bufs[i].addr != 0ULL && ctx->c_bufs[i].size > 0ULL) {
            return &ctx->c_bufs[i];
        }
    }
    return NULL;
}

/* Applet Manager CMIF services (appletOE / appletAE sub-interfaces). */
int hle_svc_am_dispatch(HleCmifCtx *ctx) {
    uint32_t handle = ctx->handle;
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (handle == HLE_HANDLE_OE) {
        if (cmd_id == 0u || cmd_id == 10u || cmd_id == 350u) {
            __atomic_store_n(&g_oe_preselected_popped, 0, __ATOMIC_RELEASE);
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
            uint32_t mode = (uint32_t)hle_internal_oe_get_operation_mode(); /* 0 Handheld, 1 Docked */
            memcpy(payload, &mode, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 6u) {
            uint32_t perf = (uint32_t)hle_internal_oe_get_performance_mode(); /* 0 Normal, 1 Boost */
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
            int docked = hle_internal_oe_get_operation_mode();
            int32_t dims[2] = { docked ? 1920 : 1280, docked ? 1080 : 720 };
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

    if (handle == HLE_HANDLE_OE_AUDIO_CTRL) {
        if (cmd_id == 1u || cmd_id == 2u) {
            float vol = 1.0f;
            memcpy(payload, &vol, 4);
            *ctx->payload_sz = 4u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_OE_DISPLAY_CTRL ||
        handle == HLE_HANDLE_OE_PROCESS_WIND ||
        handle == HLE_HANDLE_OE_LIB_CREATOR ||
        handle == HLE_HANDLE_OE_DEBUG_FUNCS) {
        return 1;
    }

    if (handle == HLE_HANDLE_OE_APP_FUNCS) {
        if (cmd_id == 1u) {
            uint32_t kind = 0u;
            if (ctx->off + 20u <= ctx->raw_end && ctx->off + 20u <= ctx->tls_len) {
                memcpy(&kind, ctx->tls_buf + ctx->off + 16u, 4);
            }
            if (kind == 2u &&
                __atomic_exchange_n(&g_oe_preselected_popped, 1, __ATOMIC_ACQ_REL) == 0) {
                *ctx->out_handle = HLE_HANDLE_OE_STORAGE;
            } else {
                *ctx->out_result = 0x480u;
            }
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

    if (handle == HLE_HANDLE_OE_STORAGE) {
        if (cmd_id == 0u) {
            *ctx->out_handle = HLE_HANDLE_OE_STORAGE_ACC;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_OE_STORAGE_ACC) {
        if (cmd_id == 0u) {
            int64_t sz = 0x88LL;
            memcpy(payload, &sz, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 11u) {
            int64_t offset = 0LL;
            if (ctx->off + 24u <= ctx->raw_end && ctx->off + 24u <= ctx->tls_len) {
                memcpy(&offset, ctx->tls_buf + ctx->off + 16u, 8);
            }
            if (offset < 0LL) {
                *ctx->out_result = 0xD201u;
                return 1;
            }
            uint8_t lp[0x88];
            uint32_t magic = 0xC79497CAu;
            uint32_t ver = 1u;
            uint64_t uid[2] = { HLE_DEFAULT_USER_UID_LO, HLE_DEFAULT_USER_UID_HI };
            memset(lp, 0, sizeof(lp));
            memcpy(lp + 0x00u, &magic, 4);
            memcpy(lp + 0x04u, &ver, 4);
            memcpy(lp + 0x08u, uid, 16);
            const HleIpcBuf *ob = am_first_out_buf(ctx);
            if (ob && (uint64_t)offset < sizeof(lp)) {
                size_t avail = sizeof(lp) - (size_t)offset;
                (void)hle_ipc_buf_write(ob, lp + (size_t)offset, avail);
            }
        }
        return 1;
    }

    return 0;
}
