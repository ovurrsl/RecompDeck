/* SPDX-License-Identifier: AGPL-3.0-or-later */
#include "hle_services.h"
#include <pthread.h>
#include <string.h>

/* Modular display compositor (vi:u / vi:s / vi:m) and binder driver service. */

#define HLE_VI_SLOTS        8u
#define HLE_VI_PREALLOC_CAP 512u
#define HLE_VI_PARCEL_CAP   1024u

extern int hle_nvdrv_lookup_nvmap(uint32_t handle_or_id, uint64_t *out_cpu_va, uint32_t *out_size);

typedef enum {
    VI_SLOT_FREE = 0,
    VI_SLOT_DEQUEUED,
    VI_SLOT_QUEUED
} HleViSlotState;

typedef struct {
    int used;
    HleViSlotState state;
    int prealloc_valid;
    size_t prealloc_len;
    uint8_t prealloc_buf[HLE_VI_PREALLOC_CAP];
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t format;
    uint32_t nvmap_handle;
    uint32_t offset;
    uint32_t kind;
    uint32_t block_height_log2;
    int64_t timestamp;
    int32_t crop[4];
    uint32_t scaling_mode;
    uint32_t transform;
} HleViSlot;

typedef struct {
    int valid;
    uint32_t slot;
    uint32_t nvmap_handle;
    uint32_t offset;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t format;
    uint32_t kind;
    uint32_t block_height_log2;
    uint64_t cpu_va;
    int64_t timestamp;
    int32_t crop[4];
    uint32_t scaling_mode;
    uint32_t transform;
} HleViQueuedFrame;

static pthread_mutex_t g_vi_mtx = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_vi_dequeue_idx = 0u;
static uint32_t g_vi_buffer_count = 3u;
static uint64_t g_vi_next_stray_id = 0x10000ULL;
static HleViSlot g_vi_slots[HLE_VI_SLOTS];
static HleViQueuedFrame g_vi_last_frame;

void hle_vi_reset(void) {
    pthread_mutex_lock(&g_vi_mtx);
    g_vi_dequeue_idx = 0u;
    g_vi_buffer_count = 3u;
    g_vi_next_stray_id = 0x10000ULL;
    memset(g_vi_slots, 0, sizeof(g_vi_slots));
    memset(&g_vi_last_frame, 0, sizeof(g_vi_last_frame));
    pthread_mutex_unlock(&g_vi_mtx);
}

int hle_vi_get_last_queued_frame(
    uint32_t *out_slot,
    uint32_t *out_nvmap_handle,
    uint32_t *out_offset,
    uint32_t *out_width,
    uint32_t *out_height,
    uint32_t *out_stride,
    uint32_t *out_format,
    uint64_t *out_cpu_va
) {
    pthread_mutex_lock(&g_vi_mtx);
    if (!g_vi_last_frame.valid) {
        pthread_mutex_unlock(&g_vi_mtx);
        return -1;
    }
    if (out_slot) *out_slot = g_vi_last_frame.slot;
    if (out_nvmap_handle) *out_nvmap_handle = g_vi_last_frame.nvmap_handle;
    if (out_offset) *out_offset = g_vi_last_frame.offset;
    if (out_width) *out_width = g_vi_last_frame.width;
    if (out_height) *out_height = g_vi_last_frame.height;
    if (out_stride) *out_stride = g_vi_last_frame.stride;
    if (out_format) *out_format = g_vi_last_frame.format;
    if (out_cpu_va) *out_cpu_va = g_vi_last_frame.cpu_va;
    pthread_mutex_unlock(&g_vi_mtx);
    return 0;
}

int hle_vi_get_last_queued_meta(
    int64_t *out_timestamp,
    int32_t out_crop[4],
    uint32_t *out_scaling_mode,
    uint32_t *out_transform
) {
    pthread_mutex_lock(&g_vi_mtx);
    if (!g_vi_last_frame.valid) {
        pthread_mutex_unlock(&g_vi_mtx);
        return -1;
    }
    if (out_timestamp) *out_timestamp = g_vi_last_frame.timestamp;
    if (out_crop) memcpy(out_crop, g_vi_last_frame.crop, sizeof(g_vi_last_frame.crop));
    if (out_scaling_mode) *out_scaling_mode = g_vi_last_frame.scaling_mode;
    if (out_transform) *out_transform = g_vi_last_frame.transform;
    pthread_mutex_unlock(&g_vi_mtx);
    return 0;
}

static void vi_signal_buffer_event(void) {
    uint64_t regs[8];
    memset(regs, 0, sizeof(regs));
    regs[0] = (uint64_t)HLE_HANDLE_VI_BUFFER_EVENT;
    (void)hle_svc_dispatch(HLE_SVC_SIGNAL_EVENT, regs);
}

static uint32_t vi_rd32(const uint8_t *p, size_t n, size_t off) {
    uint32_t v = 0u;
    if (off <= n && n - off >= 4u) memcpy(&v, p + off, 4);
    return v;
}

static const HleIpcBuf *vi_first_in_buf(const HleCmifCtx *ctx) {
    if (ctx->na > 0u && ctx->a_bufs[0].addr != 0ULL && ctx->a_bufs[0].size > 0ULL) {
        return &ctx->a_bufs[0];
    }
    if (ctx->nx > 0u && ctx->x_bufs[0].addr != 0ULL && ctx->x_bufs[0].size > 0ULL) {
        return &ctx->x_bufs[0];
    }
    return NULL;
}

static const HleIpcBuf *vi_first_out_buf(const HleCmifCtx *ctx) {
    if (ctx->nb > 0u && ctx->b_bufs[0].addr != 0ULL && ctx->b_bufs[0].size > 0ULL) {
        return &ctx->b_bufs[0];
    }
    if (ctx->nc > 0u && ctx->c_bufs[0].addr != 0ULL && ctx->c_bufs[0].size > 0ULL) {
        return &ctx->c_bufs[0];
    }
    return NULL;
}

static int64_t vi_write_native_window_parcel(const HleIpcBuf *out_buf) {
    uint8_t p[0x3Cu];
    memset(p, 0, sizeof(p));
    const uint32_t hdr_words[6] = { 0x28u, 0x10u, 4u, 0x38u, 2u, 1u };
    const uint64_t binder_id = 1ULL;
    memcpy(p + 0x00u, hdr_words, sizeof(hdr_words));
    memcpy(p + 0x18u, &binder_id, 8);
    memcpy(p + 0x28u, "dispdrv", 8);
    if (out_buf) {
        (void)hle_ipc_buf_write(out_buf, p, sizeof(p));
    }
    return (int64_t)sizeof(p);
}

typedef struct {
    const uint8_t *d;
    size_t n;
    size_t pos;
} ViParcelIn;

static uint32_t vi_pin_u32(ViParcelIn *p) {
    uint32_t v = 0u;
    if (p->pos <= p->n && p->n - p->pos >= 4u) {
        memcpy(&v, p->d + p->pos, 4);
    }
    if (p->pos <= p->n && p->n - p->pos >= 4u) {
        p->pos += 4u;
    } else {
        p->pos = p->n;
    }
    return v;
}

static uint64_t vi_pin_u64(ViParcelIn *p) {
    uint64_t lo = (uint64_t)vi_pin_u32(p);
    uint64_t hi = (uint64_t)vi_pin_u32(p);
    return lo | (hi << 32);
}

static void vi_pin_open(ViParcelIn *p, const uint8_t *buf, size_t len) {
    p->d = buf;
    p->n = len;
    uint32_t data_sz = 0u, data_off = 0u;
    if (len >= 8u) {
        memcpy(&data_sz, buf + 0u, 4);
        memcpy(&data_off, buf + 4u, 4);
    }
    if ((size_t)data_off <= len && (size_t)data_sz <= len - (size_t)data_off) {
        p->n = (size_t)data_off + (size_t)data_sz;
    }
    p->pos = (data_off < p->n) ? (size_t)data_off : p->n;
    (void)vi_pin_u32(p); /* strict mode policy */
    uint32_t tok_len = vi_pin_u32(p);
    if (tok_len < 0x100u) {
        size_t skip = (size_t)((((tok_len + 1u) * 2u) + 3u) & ~3u);
        p->pos = (skip <= p->n - p->pos) ? (p->pos + skip) : p->n;
    }
}

typedef struct {
    uint8_t data[HLE_VI_PARCEL_CAP];
    size_t len;
} ViParcelOut;

static void vi_pout_bytes(ViParcelOut *o, const void *src, size_t n) {
    if (n == 0u || o->len + n > sizeof(o->data)) return;
    memcpy(o->data + o->len, src, n);
    o->len += n;
}

static void vi_pout_u32(ViParcelOut *o, uint32_t v) {
    vi_pout_bytes(o, &v, 4u);
}

static void vi_write_reply_parcel(const HleIpcBuf *out_buf, const ViParcelOut *pout) {
    if (!out_buf) return;
    uint8_t wire[16u + HLE_VI_PARCEL_CAP];
    uint32_t data_sz = (uint32_t)pout->len;
    uint32_t hdr[4] = { data_sz, 16u, 0u, 16u + data_sz };
    memcpy(wire, hdr, 16u);
    if (data_sz > 0u) {
        memcpy(wire + 16u, pout->data, data_sz);
    }
    (void)hle_ipc_buf_write(out_buf, wire, 16u + (size_t)data_sz);
}

static void vi_parse_nv_graphic_buffer(HleViSlot *s) {
    if (!s->prealloc_valid || s->prealloc_len <= 8u) return;
    const uint8_t *gb = s->prealloc_buf + 8u;
    size_t gb_len = s->prealloc_len - 8u;
    s->nvmap_handle = 0u;
    s->offset = 0u;
    s->kind = 0u;
    s->block_height_log2 = 0u;
    if (gb_len >= 0x14u) {
        s->width = vi_rd32(gb, gb_len, 0x04u);
        s->height = vi_rd32(gb, gb_len, 0x08u);
        s->stride = vi_rd32(gb, gb_len, 0x0Cu);
        s->format = vi_rd32(gb, gb_len, 0x10u);
    }
    if (gb_len >= 0x7Cu) {
        s->nvmap_handle = vi_rd32(gb, gb_len, 0x74u);
        s->offset = vi_rd32(gb, gb_len, 0x78u);
    }
    /* Fallback to native_handle+0x10 (gb+0x2C) when surface hMem at gb+0x74 is zero or omitted. */
    if (s->nvmap_handle == 0u && gb_len >= 0x30u) {
        s->nvmap_handle = vi_rd32(gb, gb_len, 0x2Cu);
    }
    if (gb_len >= 0x84u) {
        s->kind = vi_rd32(gb, gb_len, 0x7Cu);
        s->block_height_log2 = vi_rd32(gb, gb_len, 0x80u);
    }
}

static uint32_t vi_count_prealloc_locked(void) {
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < HLE_VI_SLOTS; i++) {
        if (g_vi_slots[i].prealloc_valid) {
            cnt++;
        }
    }
    return cnt;
}

static void vi_handle_binder_transact(HleCmifCtx *ctx) {
    uint32_t code = 0u;
    if (ctx->off + 28u <= ctx->tls_len) {
        memcpy(&code, ctx->tls_buf + ctx->off + 20u, 4);
    }
    const HleIpcBuf *in_buf = vi_first_in_buf(ctx);
    const HleIpcBuf *out_buf = vi_first_out_buf(ctx);

    uint8_t in_raw[HLE_VI_PARCEL_CAP];
    size_t in_len = in_buf ? hle_ipc_buf_read(in_buf, in_raw, sizeof(in_raw)) : 0u;
    ViParcelIn pin;
    vi_pin_open(&pin, in_raw, in_len);

    ViParcelOut pout;
    memset(&pout, 0, sizeof(pout));
    uint32_t status = 0u;
    int call_present = 0;
    uint32_t present_slot = 0u;
    int signal_buf_ev = 0;

    switch (code) {
    case 1u: { /* REQUEST_BUFFER(i32 slot) */
        uint32_t slot = vi_pin_u32(&pin);
        uint8_t stored[HLE_VI_PREALLOC_CAP];
        size_t stored_len = 0u;
        int valid = 0;
        pthread_mutex_lock(&g_vi_mtx);
        if (slot < HLE_VI_SLOTS && g_vi_slots[slot].prealloc_valid) {
            valid = 1;
            stored_len = g_vi_slots[slot].prealloc_len;
            memcpy(stored, g_vi_slots[slot].prealloc_buf, stored_len);
        }
        pthread_mutex_unlock(&g_vi_mtx);
        if (valid && stored_len > 0u) {
            vi_pout_u32(&pout, 1u);
            vi_pout_bytes(&pout, stored, stored_len);
        } else {
            vi_pout_u32(&pout, 0u);
            status = (uint32_t)-19; /* NO_INIT */
        }
        vi_pout_u32(&pout, status);
        break;
    }
    case 2u: { /* SET_BUFFER_COUNT(i32 count) */
        int32_t cnt = (int32_t)vi_pin_u32(&pin);
        if (cnt < 1 || (uint32_t)cnt > HLE_VI_SLOTS) {
            status = (uint32_t)-22;
        } else {
            pthread_mutex_lock(&g_vi_mtx);
            g_vi_buffer_count = (uint32_t)cnt;
            g_vi_dequeue_idx = 0u;
            for (uint32_t i = 0u; i < HLE_VI_SLOTS; i++) {
                g_vi_slots[i].state = VI_SLOT_FREE;
            }
            pthread_mutex_unlock(&g_vi_mtx);
        }
        vi_pout_u32(&pout, status);
        break;
    }
    case 3u: { /* DEQUEUE_BUFFER -> slot, Fence(non_null=1, flat_size=0x24), status */
        uint32_t slot = 0u;
        int found = 0;
        pthread_mutex_lock(&g_vi_mtx);
        /* Once any slot is preallocated, restrict dequeue to preallocated slots. */
        uint32_t prealloc_cnt = vi_count_prealloc_locked();
        uint32_t cnt = (g_vi_buffer_count > 0u && g_vi_buffer_count <= HLE_VI_SLOTS) ? g_vi_buffer_count : 3u;
        uint32_t limit = (prealloc_cnt > 0u) ? HLE_VI_SLOTS : cnt;
        uint32_t start = g_vi_dequeue_idx % limit;
        for (uint32_t step = 0u; step < limit; step++) {
            uint32_t cand = (start + step) % limit;
            if ((prealloc_cnt == 0u || g_vi_slots[cand].prealloc_valid) &&
                g_vi_slots[cand].state == VI_SLOT_FREE) {
                slot = cand;
                g_vi_slots[cand].state = VI_SLOT_DEQUEUED;
                g_vi_slots[cand].used = 1;
                g_vi_dequeue_idx = (cand + 1u) % limit;
                found = 1;
                break;
            }
        }
        pthread_mutex_unlock(&g_vi_mtx);

        vi_pout_u32(&pout, slot);
        vi_pout_u32(&pout, 1u); /* strong pointer non-null */
        uint64_t fence_sz = 0x24ULL;
        vi_pout_bytes(&pout, &fence_sz, 8u);
        uint8_t fence_body[0x24];
        memset(fence_body, 0, sizeof(fence_body));
        uint32_t invalid_syncpt = 0xFFFFFFFFu;
        memcpy(fence_body + 4u, &invalid_syncpt, 4);
        vi_pout_bytes(&pout, fence_body, sizeof(fence_body));
        vi_pout_u32(&pout, found ? 0u : (uint32_t)-11);
        break;
    }
    case 7u: { /* QUEUE_BUFFER(i32 slot, QueueBufferInput) -> QueueBufferOutput, status */
        uint32_t slot = vi_pin_u32(&pin);
        /*
         * FlattenableHelper prepends {u32 flat_size, u32 fd_count} (8 bytes)
         * before QueueBufferInput; skip it when present while keeping
         * compatibility with legacy unprefixed short parcels.
         */
        size_t rem = (pin.pos <= pin.n) ? (pin.n - pin.pos) : 0u;
        if (rem >= 0x4Cu) {
            uint32_t flat_size = vi_rd32(pin.d, pin.n, pin.pos);
            uint32_t fd_count = vi_rd32(pin.d, pin.n, pin.pos + 4u);
            if (flat_size >= 0x24u && fd_count <= 8u && (size_t)flat_size <= rem - 8u) {
                pin.pos += 8u;
            }
        }
        int64_t ts = (pin.n - pin.pos >= 8u) ? (int64_t)vi_pin_u64(&pin) : 0LL;
        (void)vi_pin_u32(&pin); /* is_auto_timestamp */
        int32_t crop[4] = { 0, 0, 0, 0 };
        if (pin.n - pin.pos >= 16u) {
            for (int c = 0; c < 4; c++) crop[c] = (int32_t)vi_pin_u32(&pin);
        }
        uint32_t scaling = (pin.n - pin.pos >= 4u) ? vi_pin_u32(&pin) : 0u;
        uint32_t transform = (pin.n - pin.pos >= 4u) ? vi_pin_u32(&pin) : 0u;

        uint32_t q_nvmap_h = 0u;
        uint32_t q_offset = 0u;
        uint32_t out_w = 1280u;
        uint32_t out_h = 720u;
        int valid_slot = 0;

        pthread_mutex_lock(&g_vi_mtx);
        uint32_t cnt = (g_vi_buffer_count > 0u && g_vi_buffer_count <= HLE_VI_SLOTS) ? g_vi_buffer_count : 3u;
        if (slot < HLE_VI_SLOTS && (g_vi_slots[slot].prealloc_valid || slot < cnt)) {
            valid_slot = 1;
            HleViSlot *s = &g_vi_slots[slot];
            s->state = VI_SLOT_QUEUED;
            s->used = 1;
            s->timestamp = ts;
            memcpy(s->crop, crop, sizeof(crop));
            s->scaling_mode = scaling;
            s->transform = transform;
            q_nvmap_h = s->nvmap_handle;
            q_offset = s->offset;
            if (s->width > 0u) out_w = s->width;
            if (s->height > 0u) out_h = s->height;
        }
        pthread_mutex_unlock(&g_vi_mtx);

        uint64_t cpu_va = 0ULL;
        if (valid_slot && q_nvmap_h != 0u) {
            if (hle_nvdrv_lookup_nvmap(q_nvmap_h, &cpu_va, NULL) == 0 && cpu_va != 0ULL) {
                cpu_va += (uint64_t)q_offset;
            }
        }

        if (valid_slot) {
            pthread_mutex_lock(&g_vi_mtx);
            const HleViSlot *s = &g_vi_slots[slot];
            g_vi_last_frame.valid = 1;
            g_vi_last_frame.slot = slot;
            g_vi_last_frame.nvmap_handle = s->nvmap_handle;
            g_vi_last_frame.offset = s->offset;
            g_vi_last_frame.width = s->width ? s->width : 1280u;
            g_vi_last_frame.height = s->height ? s->height : 720u;
            g_vi_last_frame.stride = s->stride ? s->stride : g_vi_last_frame.width;
            g_vi_last_frame.format = s->format ? s->format : 1u;
            g_vi_last_frame.kind = s->kind;
            g_vi_last_frame.block_height_log2 = s->block_height_log2;
            g_vi_last_frame.cpu_va = cpu_va;
            g_vi_last_frame.timestamp = s->timestamp;
            memcpy(g_vi_last_frame.crop, s->crop, sizeof(s->crop));
            g_vi_last_frame.scaling_mode = s->scaling_mode;
            g_vi_last_frame.transform = s->transform;
            pthread_mutex_unlock(&g_vi_mtx);

            call_present = 1;
            present_slot = slot;
            status = 0u;
        } else {
            status = (uint32_t)-22; /* EINVAL */
        }

        vi_pout_u32(&pout, out_w);
        vi_pout_u32(&pout, out_h);
        vi_pout_u32(&pout, 0x10u);
        vi_pout_u32(&pout, 0u);
        vi_pout_u32(&pout, status);
        break;
    }
    case 8u: { /* CANCEL_BUFFER(i32 slot, Fence) -> status */
        uint32_t slot = vi_pin_u32(&pin);
        pthread_mutex_lock(&g_vi_mtx);
        if (slot < HLE_VI_SLOTS) {
            g_vi_slots[slot].state = VI_SLOT_FREE;
        }
        pthread_mutex_unlock(&g_vi_mtx);
        signal_buf_ev = 1;
        vi_pout_u32(&pout, 0u);
        break;
    }
    case 9u: { /* QUERY(u32 what) -> value, status */
        uint32_t what = vi_pin_u32(&pin);
        uint32_t val = 0u;
        pthread_mutex_lock(&g_vi_mtx);
        uint32_t prealloc_cnt = vi_count_prealloc_locked();
        uint32_t buf_cnt = (prealloc_cnt > 0u) ? prealloc_cnt : g_vi_buffer_count;
        uint32_t qw = g_vi_last_frame.width;
        uint32_t qh = g_vi_last_frame.height;
        uint32_t qfmt = g_vi_last_frame.format;
        if (qw == 0u) {
            for (uint32_t i = 0u; i < HLE_VI_SLOTS; i++) {
                if (g_vi_slots[i].prealloc_valid) {
                    if (g_vi_slots[i].width != 0u) qw = g_vi_slots[i].width;
                    if (g_vi_slots[i].height != 0u) qh = g_vi_slots[i].height;
                    if (g_vi_slots[i].format != 0u) qfmt = g_vi_slots[i].format;
                    break;
                }
            }
        }
        if (qw == 0u) qw = 1280u;
        if (qh == 0u) qh = 720u;
        if (qfmt == 0u) qfmt = 1u;
        pthread_mutex_unlock(&g_vi_mtx);
        switch (what) {
        case 0u:
        case 6u: val = qw; break;
        case 1u:
        case 7u: val = qh; break;
        case 2u: val = qfmt; break;    /* RGBA8888 */
        case 3u: val = 1u; break;      /* MinUnqueuedBuffers */
        case 4u:
        case 5u: val = 1u; break;
        case 12u: val = buf_cnt; break;
        default: val = 0u; break;
        }
        vi_pout_u32(&pout, val);
        vi_pout_u32(&pout, 0u);
        break;
    }
    case 10u: { /* CONNECT -> QueueBufferOutput, status */
        vi_pout_u32(&pout, 1280u);
        vi_pout_u32(&pout, 720u);
        vi_pout_u32(&pout, 0x10u);
        vi_pout_u32(&pout, 0u);
        vi_pout_u32(&pout, 0u);
        break;
    }
    case 11u: { /* DISCONNECT -> status */
        pthread_mutex_lock(&g_vi_mtx);
        for (uint32_t i = 0u; i < HLE_VI_SLOTS; i++) {
            g_vi_slots[i].state = VI_SLOT_FREE;
            g_vi_slots[i].prealloc_valid = 0;
            g_vi_slots[i].prealloc_len = 0;
        }
        g_vi_dequeue_idx = 0u;
        pthread_mutex_unlock(&g_vi_mtx);
        vi_pout_u32(&pout, 0u);
        break;
    }
    case 14u: { /* SET_PREALLOCATED_BUFFER(i32 slot, GraphicBuffer) */
        uint32_t slot = vi_pin_u32(&pin);
        uint32_t non_null = vi_pin_u32(&pin);
        if (slot < HLE_VI_SLOTS && non_null != 0u && pin.pos + 8u <= pin.n) {
            uint64_t flat_sz = 0ULL;
            memcpy(&flat_sz, pin.d + pin.pos, 8);
            size_t avail = pin.n - pin.pos;
            if (flat_sz > 0ULL && 8ULL + flat_sz <= avail) {
                avail = (size_t)(8ULL + flat_sz);
            }
            if (avail > HLE_VI_PREALLOC_CAP) avail = HLE_VI_PREALLOC_CAP;
            pthread_mutex_lock(&g_vi_mtx);
            g_vi_slots[slot].used = 1;
            g_vi_slots[slot].state = VI_SLOT_FREE;
            g_vi_slots[slot].prealloc_valid = 1;
            g_vi_slots[slot].prealloc_len = avail;
            memcpy(g_vi_slots[slot].prealloc_buf, pin.d + pin.pos, avail);
            vi_parse_nv_graphic_buffer(&g_vi_slots[slot]);
            pthread_mutex_unlock(&g_vi_mtx);
            signal_buf_ev = 1;
        } else if (slot < HLE_VI_SLOTS && non_null == 0u) {
            pthread_mutex_lock(&g_vi_mtx);
            g_vi_slots[slot].prealloc_valid = 0;
            g_vi_slots[slot].prealloc_len = 0;
            g_vi_slots[slot].state = VI_SLOT_FREE;
            pthread_mutex_unlock(&g_vi_mtx);
        }
        vi_pout_u32(&pout, 0u);
        break;
    }
    case 17u: { /* GET_BUFFER_HISTORY -> status, count=0 */
        vi_pout_u32(&pout, 0u);
        vi_pout_u32(&pout, 0u);
        break;
    }
    default:
        vi_pout_u32(&pout, 0u);
        break;
    }

    if (call_present) {
        (void)hle_internal_gpu_present(present_slot);
        pthread_mutex_lock(&g_vi_mtx);
        if (present_slot < HLE_VI_SLOTS) {
            g_vi_slots[present_slot].state = VI_SLOT_FREE;
        }
        pthread_mutex_unlock(&g_vi_mtx);
        signal_buf_ev = 1;
    }
    if (signal_buf_ev) {
        vi_signal_buffer_event();
    }
    vi_write_reply_parcel(out_buf, &pout);
}

int hle_svc_vi_dispatch(HleCmifCtx *ctx) {
    uint32_t handle = ctx->handle;
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (handle == HLE_HANDLE_VI) {
        if (cmd_id <= 3u) {
            *ctx->out_handle = HLE_HANDLE_VI_DISPLAY;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_VI_DISPLAY) {
        if (cmd_id == 100u || cmd_id == 103u) {
            *ctx->out_handle = HLE_HANDLE_VI_BINDER;
        } else if (cmd_id == 101u) {
            *ctx->out_handle = HLE_HANDLE_VI_SYS_DISPLAY;
        } else if (cmd_id == 102u) {
            *ctx->out_handle = HLE_HANDLE_VI_MGR_DISPLAY;
        } else if (cmd_id == 1000u) { /* ListDisplays */
            uint8_t info[0x60];
            memset(info, 0, sizeof(info));
            memcpy(info + 0x00u, "Default", 8);
            info[0x40] = 1u;
            uint64_t one = 1ULL, w = 1920ULL, h = 1080ULL;
            memcpy(info + 0x48u, &one, 8);
            memcpy(info + 0x50u, &w, 8);
            memcpy(info + 0x58u, &h, 8);
            const HleIpcBuf *ob = vi_first_out_buf(ctx);
            if (ob) (void)hle_ipc_buf_write(ob, info, sizeof(info));
            memcpy(payload, &one, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 1010u || cmd_id == 1011u) { /* OpenDisplay / OpenDefaultDisplay */
            uint64_t disp_id = 1ULL;
            memcpy(payload, &disp_id, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 1102u) { /* GetDisplayResolution */
            int64_t w = 1280LL, h = 720LL;
            memcpy(payload + 0, &w, 8);
            memcpy(payload + 8, &h, 8);
            *ctx->payload_sz = 16u;
        } else if (cmd_id == 2020u) { /* OpenLayer */
            const HleIpcBuf *ob = vi_first_out_buf(ctx);
            uint64_t out_val = ob ? (uint64_t)vi_write_native_window_parcel(ob) : 1ULL;
            memcpy(payload, &out_val, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 2030u) { /* CreateStrayLayer */
            const HleIpcBuf *ob = vi_first_out_buf(ctx);
            pthread_mutex_lock(&g_vi_mtx);
            uint64_t layer_id = g_vi_next_stray_id++;
            pthread_mutex_unlock(&g_vi_mtx);
            int64_t parcel_sz = vi_write_native_window_parcel(ob);
            memcpy(payload + 0, &layer_id, 8);
            memcpy(payload + 8, &parcel_sz, 8);
            *ctx->payload_sz = 16u;
        } else if (cmd_id == 2031u) { /* DestroyStrayLayer */
            *ctx->payload_sz = 0u;
        } else if (cmd_id == 2102u) { /* ConvertScalingMode */
            uint64_t mode = 0ULL;
            memcpy(payload, &mode, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 2460u) { /* GetIndirectLayerImageRequiredMemoryInfo */
            int64_t w = 1280LL, h = 720LL;
            if (ctx->off + 32u <= ctx->tls_len) {
                memcpy(&w, ctx->tls_buf + ctx->off + 16u, 8);
                memcpy(&h, ctx->tls_buf + ctx->off + 24u, 8);
            }
            int64_t block = 0x20000LL;
            int64_t sz = (w > 0 && h > 0) ? (((w * h * 4LL + block - 1LL) / block) * block) : 0LL;
            int64_t align = 0x1000LL;
            memcpy(payload + 0, &sz, 8);
            memcpy(payload + 8, &align, 8);
            *ctx->payload_sz = 16u;
        } else if (cmd_id == 5202u || cmd_id == 5203u) {
            *ctx->out_copy_handle = HLE_HANDLE_VI_VSYNC_EVENT;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_VI_SYS_DISPLAY) {
        if (cmd_id == 1200u) {
            int64_t min_z = 0LL;
            memcpy(payload, &min_z, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 1202u) {
            int64_t max_z = 255LL;
            memcpy(payload, &max_z, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 1203u) {
            int32_t w = 1280, h = 720;
            memcpy(payload + 0, &w, 4);
            memcpy(payload + 4, &h, 4);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 3200u) {
            uint32_t w = 1280u, h = 720u, unk = 0u;
            float hz = 60.0f;
            memcpy(payload + 0, &w, 4);
            memcpy(payload + 4, &h, 4);
            memcpy(payload + 8, &hz, 4);
            memcpy(payload + 12, &unk, 4);
            *ctx->payload_sz = 16u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_VI_MGR_DISPLAY) {
        if (cmd_id == 2010u) {
            uint64_t layer_id = 1ULL;
            memcpy(payload, &layer_id, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 2300u || cmd_id == 2302u || cmd_id == 2303u) {
            *ctx->out_copy_handle = HLE_HANDLE_VI_VSYNC_EVENT;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_VI_BINDER) {
        if (cmd_id == 0u || cmd_id == 3u) {
            vi_handle_binder_transact(ctx);
        } else if (cmd_id == 2u) {
            *ctx->out_copy_handle = HLE_HANDLE_VI_BUFFER_EVENT;
        }
        return 1;
    }

    return 0;
}
