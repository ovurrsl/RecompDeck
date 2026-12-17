/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define _POSIX_C_SOURCE 200809L
#include "hle_services.h"
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* Modular nvdrv device service (nvmap, nvhost-ctrl, nvhost-ctrl-gpu, nvhost-as-gpu, nvhost-gpu). */

#define HLE_NV_MAX_FDS     64u
#define HLE_NV_MAX_MAPS    256u
#define HLE_NV_MAX_RANGES  256u
#define HLE_NV_SYNCPT_MAX  192u

#define HLE_NV_OK          0u
#define HLE_NV_NOT_IMPL    1u
#define HLE_NV_NOT_SUPP    2u
#define HLE_NV_EINVAL      4u
#define HLE_NV_ENOMEM      6u
#define HLE_NV_ESIZE       10u
#define HLE_NV_EVAL        11u
#define HLE_NV_ENOENT_FILE 0x30003u
#define HLE_NV_ENOENT_CFG  0x30006u

typedef enum {
    NVDEV_OTHER = 0,
    NVDEV_NVMAP,
    NVDEV_CTRL,
    NVDEV_CTRL_GPU,
    NVDEV_AS_GPU,
    NVDEV_GPU
} HleNvDevType;

typedef struct {
    int active;
    uint64_t start;
    uint64_t size;
} HleNvAsRange;

typedef struct {
    int active;
    uint32_t fd;
    HleNvDevType dev;
    uint32_t syncpt;
    uint64_t user_data;
    uint64_t big_page;
} HleNvFile;

typedef struct {
    int active;
    uint32_t handle;
    uint32_t size;
    uint32_t align;
    uint32_t heap;
    uint32_t flags;
    uint32_t kind;
    uint64_t addr;
    int allocated;
    uint32_t refs;
} HleNvMapObj;

/* Lock ordering invariant: never call hle_internal_gpu_submit while holding g_nv_mtx. */
static pthread_mutex_t g_nv_mtx = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_nv_next_fd = 1u;
static uint32_t g_nv_next_handle = 1u;
static uint32_t g_nv_next_syncpt = 1u;
static HleNvFile g_nv_files[HLE_NV_MAX_FDS];
static HleNvMapObj g_nv_maps[HLE_NV_MAX_MAPS];
static HleNvAsRange g_nv_as_ranges[HLE_NV_MAX_FDS][HLE_NV_MAX_RANGES];

typedef struct {
    uint64_t start;
    uint64_t limit;
    uint64_t page;
} HleNvAsRegion;

static const HleNvAsRegion k_as_regions[2] = {
    { 0x100000000ULL,  0x400000000ULL,  0x1000ULL },
    { 0x400000000ULL,  0x2000000000ULL, 0x10000ULL }
};

void hle_nvdrv_reset(void) {
    pthread_mutex_lock(&g_nv_mtx);
    g_nv_next_fd = 1u;
    g_nv_next_handle = 1u;
    g_nv_next_syncpt = 1u;
    memset(g_nv_files, 0, sizeof(g_nv_files));
    memset(g_nv_maps, 0, sizeof(g_nv_maps));
    memset(g_nv_as_ranges, 0, sizeof(g_nv_as_ranges));
    pthread_mutex_unlock(&g_nv_mtx);
}

static uint32_t rd32(const uint8_t *p, size_t n, size_t off) {
    uint32_t v = 0u;
    if (off + 4u <= n) memcpy(&v, p + off, 4);
    return v;
}

static uint64_t rd64(const uint8_t *p, size_t n, size_t off) {
    uint64_t v = 0ULL;
    if (off + 8u <= n) memcpy(&v, p + off, 8);
    return v;
}

static void wr32(uint8_t *p, size_t n, size_t off, uint32_t v) {
    if (off + 4u <= n) memcpy(p + off, &v, 4);
}

static void wr64(uint8_t *p, size_t n, size_t off, uint64_t v) {
    if (off + 8u <= n) memcpy(p + off, &v, 8);
}

static HleNvFile *nv_find_file_locked(uint32_t fd, size_t *out_idx) {
    for (size_t i = 0; i < HLE_NV_MAX_FDS; i++) {
        if (g_nv_files[i].active && g_nv_files[i].fd == fd) {
            if (out_idx) *out_idx = i;
            return &g_nv_files[i];
        }
    }
    return NULL;
}

static HleNvMapObj *nv_find_map_locked(uint32_t h) {
    if (h == 0u) return NULL;
    for (size_t i = 0; i < HLE_NV_MAX_MAPS; i++) {
        if (g_nv_maps[i].active && g_nv_maps[i].handle == h) {
            return &g_nv_maps[i];
        }
    }
    return NULL;
}

static int nv_range_free_locked(size_t fidx, uint64_t start, uint64_t size) {
    for (size_t i = 0; i < HLE_NV_MAX_RANGES; i++) {
        if (!g_nv_as_ranges[fidx][i].active) continue;
        uint64_t s = g_nv_as_ranges[fidx][i].start;
        uint64_t e = s + g_nv_as_ranges[fidx][i].size;
        if (s < start + size && start < e) return 0;
    }
    return 1;
}

static uint64_t nv_find_gap_locked(size_t fidx, uint64_t lo, uint64_t hi, uint64_t size, uint64_t align) {
    if (align == 0ULL) align = 1ULL;
    uint64_t cand = ((lo + align - 1ULL) / align) * align;
    for (;;) {
        if (cand > hi || size > hi - cand) return 0ULL;
        uint64_t conflict_end = 0ULL;
        for (size_t i = 0; i < HLE_NV_MAX_RANGES; i++) {
            if (!g_nv_as_ranges[fidx][i].active) continue;
            uint64_t s = g_nv_as_ranges[fidx][i].start;
            uint64_t e = s + g_nv_as_ranges[fidx][i].size;
            if (s < cand + size && cand < e) {
                if (e > conflict_end) conflict_end = e;
            }
        }
        if (conflict_end == 0ULL) return cand;
        cand = ((conflict_end + align - 1ULL) / align) * align;
    }
}

static int nv_record_range_locked(size_t fidx, uint64_t start, uint64_t size) {
    for (size_t i = 0; i < HLE_NV_MAX_RANGES; i++) {
        if (!g_nv_as_ranges[fidx][i].active) {
            g_nv_as_ranges[fidx][i].active = 1;
            g_nv_as_ranges[fidx][i].start = start;
            g_nv_as_ranges[fidx][i].size = size;
            return 0;
        }
    }
    return -1;
}

static int nv_erase_range_locked(size_t fidx, uint64_t start) {
    for (size_t i = 0; i < HLE_NV_MAX_RANGES; i++) {
        if (g_nv_as_ranges[fidx][i].active && g_nv_as_ranges[fidx][i].start == start) {
            g_nv_as_ranges[fidx][i].active = 0;
            g_nv_as_ranges[fidx][i].start = 0ULL;
            g_nv_as_ranges[fidx][i].size = 0ULL;
            return 1;
        }
    }
    return 0;
}

static uint32_t nv_ioctl_nvmap_locked(uint32_t nr, uint8_t *buf, size_t sz) {
    switch (nr) {
    case 0x01u: { /* CREATE */
        uint32_t raw_sz = rd32(buf, sz, 0u);
        if (raw_sz == 0u) return HLE_NV_EVAL;
        uint32_t aligned = (uint32_t)(((uint64_t)raw_sz + 0xFFFULL) & ~0xFFFULL);
        for (size_t i = 0; i < HLE_NV_MAX_MAPS; i++) {
            if (!g_nv_maps[i].active) {
                uint32_t h = g_nv_next_handle++;
                if (g_nv_next_handle == 0u) g_nv_next_handle = 1u;
                memset(&g_nv_maps[i], 0, sizeof(g_nv_maps[i]));
                g_nv_maps[i].active = 1;
                g_nv_maps[i].handle = h;
                g_nv_maps[i].size = aligned;
                g_nv_maps[i].align = 0x1000u;
                g_nv_maps[i].refs = 1u;
                wr32(buf, sz, 4u, h);
                return HLE_NV_OK;
            }
        }
        return HLE_NV_ENOMEM;
    }
    case 0x03u: { /* FROM_ID */
        HleNvMapObj *m = nv_find_map_locked(rd32(buf, sz, 0u));
        if (!m) return HLE_NV_EVAL;
        m->refs++;
        wr32(buf, sz, 4u, m->handle);
        return HLE_NV_OK;
    }
    case 0x04u: { /* ALLOC */
        HleNvMapObj *m = nv_find_map_locked(rd32(buf, sz, 0u));
        if (!m) return HLE_NV_EVAL;
        uint32_t align = rd32(buf, sz, 12u);
        if ((align & (align - 1u)) != 0u) return HLE_NV_EVAL;
        if (align < 0x1000u) align = 0x1000u;
        if (!m->allocated) {
            m->allocated = 1;
            m->heap = rd32(buf, sz, 4u);
            m->flags = rd32(buf, sz, 8u);
            m->kind = rd32(buf, sz, 16u) & 0xFFu;
            m->addr = rd64(buf, sz, 24u);
        }
        m->align = align;
        wr32(buf, sz, 12u, align);
        return HLE_NV_OK;
    }
    case 0x05u: { /* FREE */
        HleNvMapObj *m = nv_find_map_locked(rd32(buf, sz, 0u));
        if (!m) return HLE_NV_EVAL;
        if (m->refs > 0u) m->refs--;
        int freed = (m->refs == 0u);
        wr64(buf, sz, 8u, freed ? m->addr : 0ULL);
        wr32(buf, sz, 16u, m->size);
        wr32(buf, sz, 20u, freed ? 0u : 1u);
        if (freed) memset(m, 0, sizeof(*m));
        return HLE_NV_OK;
    }
    case 0x09u: { /* PARAM */
        HleNvMapObj *m = nv_find_map_locked(rd32(buf, sz, 0u));
        if (!m) return HLE_NV_EVAL;
        uint32_t v = 0u;
        switch (rd32(buf, sz, 4u)) {
        case 1u: v = m->size; break;
        case 2u: v = m->align; break;
        case 4u: v = 0x40000000u; break;
        case 5u: v = m->kind; break;
        case 6u: v = 0u; break;
        default: return HLE_NV_EVAL;
        }
        wr32(buf, sz, 8u, v);
        return HLE_NV_OK;
    }
    case 0x0Eu: { /* GET_ID */
        uint32_t h = rd32(buf, sz, 4u);
        if (!nv_find_map_locked(h)) return HLE_NV_EVAL;
        wr32(buf, sz, 0u, h);
        return HLE_NV_OK;
    }
    default:
        return (nr <= 0x11u) ? HLE_NV_NOT_SUPP : HLE_NV_OK;
    }
}

static uint32_t nv_ioctl_ctrl_locked(uint32_t nr, uint8_t *buf, size_t sz) {
    switch (nr) {
    case 0x14u:
    case 0x1Au:
        if (rd32(buf, sz, 0u) >= HLE_NV_SYNCPT_MAX) return HLE_NV_EVAL;
        wr32(buf, sz, 4u, 0u);
        return HLE_NV_OK;
    case 0x15u:
    case 0x16u:
        if (rd32(buf, sz, 0u) >= HLE_NV_SYNCPT_MAX) return HLE_NV_EVAL;
        return HLE_NV_OK;
    case 0x19u:
        if (rd32(buf, sz, 0u) >= HLE_NV_SYNCPT_MAX) return HLE_NV_EVAL;
        wr32(buf, sz, 12u, 0u);
        return HLE_NV_OK;
    case 0x1Bu:
        return HLE_NV_ENOENT_CFG;
    case 0x1Du:
    case 0x1Eu:
        wr32(buf, sz, 12u, 0u);
        return HLE_NV_OK;
    default:
        return HLE_NV_OK;
    }
}

static void nv_write_gm20b_characteristics(uint8_t out[0xA0]) {
    static const uint32_t words[40] = {
        0x120u, 0xBu, 0xA1u, 1u,
        0x40000u, 0u, 0u, 0u,
        2u, 0x20u, 0x20000u, 0x20000u,
        0x1Bu, 0x30000u, 1u, 0x503u,
        0x503u, 0x80u, 0x28u, 0u,
        0x55u, 0u,
        0x902Du, 0xB197u, 0xB1C0u, 0xB06Fu,
        0xA140u, 0xB0B5u,
        1u, 0u, 2u, 1u,
        0u, 1u, 0x21D70u, 0u,
        0x30326D67u, 0x62u,
        0u, 0u
    };
    memcpy(out, words, sizeof(words));
}

static uint32_t nv_ioctl_ctrl_gpu(uint32_t nr, uint8_t *buf, size_t sz, const HleIpcBuf *xout_buf) {
    switch (nr) {
    case 0x01u:
        wr32(buf, sz, 0u, 1u);
        return HLE_NV_OK;
    case 0x02u: {
        static const uint32_t info[10] = { 0x20u, 0x20u, 0x400u, 0x800u, 0x20u, 0x20u, 0xC0u, 0x20u, 0x40u, 0x10u };
        for (size_t i = 0; i < 10u; i++) wr32(buf, sz, i * 4u, info[i]);
        return HLE_NV_OK;
    }
    case 0x05u: {
        uint8_t chars[0xA0];
        nv_write_gm20b_characteristics(chars);
        uint64_t gaddr = rd64(buf, sz, 8u);
        wr64(buf, sz, 0u, (uint64_t)sizeof(chars));
        if (sz >= 16u + sizeof(chars)) memcpy(buf + 16u, chars, sizeof(chars));
        if (xout_buf) (void)hle_ipc_buf_write(xout_buf, chars, sizeof(chars));
        if (gaddr != 0ULL && hle_internal_guest_range_ok(gaddr, sizeof(chars))) {
            memcpy(hle_internal_guest_base() + gaddr, chars, sizeof(chars));
        }
        return HLE_NV_OK;
    }
    case 0x06u: {
        if (rd32(buf, sz, 0u) != 0u) {
            uint32_t mask = 3u;
            uint64_t gaddr = rd64(buf, sz, 8u);
            wr32(buf, sz, 16u, mask);
            if (xout_buf) (void)hle_ipc_buf_write(xout_buf, &mask, 4u);
            if (gaddr != 0ULL && hle_internal_guest_range_ok(gaddr, 4ULL)) {
                memcpy(hle_internal_guest_base() + gaddr, &mask, 4u);
            }
        }
        return HLE_NV_OK;
    }
    case 0x1Cu: {
        struct timespec ts;
        uint64_t ns = 0ULL;
        if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
            ns = ((uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec) & 0xFFFFFFFFFFFFFFULL;
        }
        wr64(buf, sz, 0u, ns);
        return HLE_NV_OK;
    }
    default:
        return HLE_NV_OK;
    }
}

static uint32_t nv_ioctl_as_gpu_locked(size_t fidx, HleNvFile *f, uint32_t nr, uint8_t *buf, size_t sz) {
    switch (nr) {
    case 0x01u:
        return HLE_NV_OK;
    case 0x02u: { /* ALLOC_SPACE */
        uint64_t pages = rd32(buf, sz, 0u);
        uint64_t page = rd32(buf, sz, 4u);
        uint64_t size = pages * page;
        uint32_t flags = rd32(buf, sz, 8u);
        uint64_t want = rd64(buf, sz, 16u);
        if (size == 0ULL) return HLE_NV_EVAL;
        const HleNvAsRegion *rg = (page == 0x10000ULL) ? &k_as_regions[1] : &k_as_regions[0];
        uint64_t got = 0ULL;
        if (flags & 1u) {
            if (want >= rg->start && size <= rg->limit - want && nv_range_free_locked(fidx, want, size)) {
                got = want;
            }
        } else {
            got = nv_find_gap_locked(fidx, rg->start, rg->limit, size, want ? want : page);
        }
        if (got == 0ULL || nv_record_range_locked(fidx, got, size) != 0) {
            wr64(buf, sz, 16u, 0ULL);
            return HLE_NV_ENOMEM;
        }
        wr64(buf, sz, 16u, got);
        return HLE_NV_OK;
    }
    case 0x03u:
        return nv_erase_range_locked(fidx, rd64(buf, sz, 0u)) ? HLE_NV_OK : HLE_NV_EVAL;
    case 0x05u:
        (void)nv_erase_range_locked(fidx, rd64(buf, sz, 0u));
        return HLE_NV_OK;
    case 0x06u: { /* MAP_BUFFER_EX */
        uint32_t flags = rd32(buf, sz, 0u);
        uint32_t handle = rd32(buf, sz, 8u);
        uint64_t page_arg = rd32(buf, sz, 12u);
        uint64_t map_sz_arg = rd64(buf, sz, 24u);
        uint64_t want = rd64(buf, sz, 32u);
        HleNvMapObj *m = nv_find_map_locked(handle);
        if (!m) return HLE_NV_EVAL;
        uint64_t size = map_sz_arg ? map_sz_arg : m->size;
        uint64_t page = page_arg ? page_arg : (m->align ? m->align : 0x1000ULL);
        const HleNvAsRegion *rg = (page == 0x10000ULL) ? &k_as_regions[1] : &k_as_regions[0];
        uint64_t va = 0ULL;
        if (flags & 1u) {
            if (want >= rg->start && size <= rg->limit - want && nv_range_free_locked(fidx, want, size)) {
                va = want;
            }
        } else {
            va = nv_find_gap_locked(fidx, rg->start, rg->limit, size, page);
        }
        if (va == 0ULL || nv_record_range_locked(fidx, va, size) != 0) {
            wr64(buf, sz, 32u, 0ULL);
            return HLE_NV_EVAL;
        }
        wr64(buf, sz, 32u, va);
        return HLE_NV_OK;
    }
    case 0x08u: { /* GET_VA_REGIONS */
        uint32_t entries = rd32(buf, sz, 8u) / 24u;
        if (entries > 2u) entries = 2u;
        for (uint32_t i = 0; i < entries; i++) {
            size_t base = 16u + (size_t)i * 24u;
            const HleNvAsRegion *rg = &k_as_regions[i];
            wr64(buf, sz, base + 0u, rg->start);
            wr32(buf, sz, base + 8u, (uint32_t)rg->page);
            wr32(buf, sz, base + 12u, 0u);
            wr64(buf, sz, base + 16u, (rg->limit - rg->start) / rg->page);
        }
        wr32(buf, sz, 8u, 48u);
        return HLE_NV_OK;
    }
    case 0x09u: { /* INITIALIZE_EX */
        uint32_t big = rd32(buf, sz, 8u);
        f->big_page = big ? (uint64_t)big : 0x20000ULL;
        return HLE_NV_OK;
    }
    default:
        return HLE_NV_OK;
    }
}

static uint32_t nv_ioctl_gpu_locked(HleNvFile *f, uint32_t nr, uint8_t *buf, size_t sz) {
    switch (nr) {
    case 0x09u: /* ALLOC_OBJ_CTX */
        wr64(buf, sz, 8u, (uint64_t)rd32(buf, sz, 0u));
        return HLE_NV_OK;
    case 0x16u: /* GET_ERROR_NOTIFIER */
        memset(buf, 0, sz);
        return HLE_NV_OK;
    case 0x1Au: /* ALLOC_GPFIFO_EX2 */
        if (f->syncpt == 0u) f->syncpt = g_nv_next_syncpt++;
        wr32(buf, sz, 12u, f->syncpt);
        wr32(buf, sz, 16u, 0u);
        return HLE_NV_OK;
    default:
        return HLE_NV_OK;
    }
}

static uint32_t nv_handle_open(HleCmifCtx *ctx, int32_t *out_fd) {
    *out_fd = -1;
    const HleIpcBuf *ib = (ctx->na > 0u) ? &ctx->a_bufs[0] : ((ctx->nx > 0u) ? &ctx->x_bufs[0] : NULL);
    if (!ib) {
        *out_fd = 1;
        return HLE_NV_OK;
    }
    char path[128];
    memset(path, 0, sizeof(path));
    (void)hle_ipc_buf_read(ib, path, sizeof(path) - 1u);

    HleNvDevType dev = NVDEV_OTHER;
    if (strcmp(path, "/dev/nvmap") == 0) dev = NVDEV_NVMAP;
    else if (strcmp(path, "/dev/nvhost-ctrl") == 0) dev = NVDEV_CTRL;
    else if (strcmp(path, "/dev/nvhost-ctrl-gpu") == 0) dev = NVDEV_CTRL_GPU;
    else if (strcmp(path, "/dev/nvhost-as-gpu") == 0) dev = NVDEV_AS_GPU;
    else if (strcmp(path, "/dev/nvhost-gpu") == 0) dev = NVDEV_GPU;
    else if (strcmp(path, "/dev/nvhost-dbg-gpu") == 0 || strcmp(path, "/dev/nvhost-prof-gpu") == 0) {
        return HLE_NV_NOT_SUPP;
    } else if (strncmp(path, "/dev/nv", 7) != 0) {
        return HLE_NV_ENOENT_FILE;
    }

    pthread_mutex_lock(&g_nv_mtx);
    uint32_t fd = 0u;
    for (size_t i = 0; i < HLE_NV_MAX_FDS; i++) {
        if (!g_nv_files[i].active) {
            fd = g_nv_next_fd++;
            if (g_nv_next_fd == 0u) g_nv_next_fd = 1u;
            memset(&g_nv_files[i], 0, sizeof(g_nv_files[i]));
            memset(g_nv_as_ranges[i], 0, sizeof(g_nv_as_ranges[i]));
            g_nv_files[i].active = 1;
            g_nv_files[i].fd = fd;
            g_nv_files[i].dev = dev;
            g_nv_files[i].big_page = 0x20000ULL;
            break;
        }
    }
    pthread_mutex_unlock(&g_nv_mtx);
    if (fd == 0u) return HLE_NV_ENOMEM;
    *out_fd = (int32_t)fd;
    return HLE_NV_OK;
}

static uint32_t nv_handle_ioctl(HleCmifCtx *ctx) {
    uint32_t fd = 0u, ioctl_cmd = 0u;
    if (ctx->off + 24u > ctx->tls_len) return HLE_NV_EINVAL;
    memcpy(&fd, ctx->tls_buf + ctx->off + 16u, 4);
    memcpy(&ioctl_cmd, ctx->tls_buf + ctx->off + 20u, 4);

    uint32_t dir = (ioctl_cmd >> 30) & 3u;
    uint32_t size = (ioctl_cmd >> 16) & 0x3FFFu;
    uint32_t grp = (ioctl_cmd >> 8) & 0xFFu;
    uint32_t nr = ioctl_cmd & 0xFFu;

    const HleIpcBuf *in_buf = (ctx->na > 0u) ? &ctx->a_bufs[0] : ((ctx->nx > 0u) ? &ctx->x_bufs[0] : NULL);
    const HleIpcBuf *out_buf = (ctx->nb > 0u) ? &ctx->b_bufs[0] : ((ctx->nc > 0u) ? &ctx->c_bufs[0] : NULL);
    const HleIpcBuf *xout_buf = NULL;
    if (ctx->cmd_id == 12u) {
        if (ctx->nb > 1u) xout_buf = &ctx->b_bufs[1];
        else if (ctx->nb == 1u && ctx->nc > 0u) xout_buf = &ctx->c_bufs[0];
        else if (ctx->nc > 1u) xout_buf = &ctx->c_bufs[1];
    }

    uint8_t scratch[4096];
    if (size > sizeof(scratch)) return HLE_NV_ESIZE;
    if ((dir & 1u) && (!in_buf || in_buf->size < size)) return HLE_NV_ESIZE;
    if ((dir & 2u) && (!out_buf || out_buf->size < size)) return HLE_NV_ESIZE;

    memset(scratch, 0, size);
    if ((dir & 1u) && size > 0u) {
        (void)hle_ipc_buf_read(in_buf, scratch, size);
    }

    uint32_t err = HLE_NV_NOT_IMPL;
    HleNvDevType dev = NVDEV_OTHER;

    pthread_mutex_lock(&g_nv_mtx);
    size_t fidx = 0u;
    HleNvFile *f = nv_find_file_locked(fd, &fidx);
    int found = (f != NULL);
    if (f) {
        dev = f->dev;
        if (dev == NVDEV_NVMAP && grp == 0x01u) {
            err = nv_ioctl_nvmap_locked(nr, scratch, size);
        } else if (dev == NVDEV_CTRL && grp == 0x00u) {
            err = nv_ioctl_ctrl_locked(nr, scratch, size);
        } else if (dev == NVDEV_AS_GPU && grp == 0x41u) {
            err = nv_ioctl_as_gpu_locked(fidx, f, nr, scratch, size);
        } else if (dev == NVDEV_GPU && grp == 0x48u) {
            err = nv_ioctl_gpu_locked(f, nr, scratch, size);
        } else if (dev == NVDEV_GPU && grp == 0x47u && nr == 0x14u) {
            f->user_data = rd64(scratch, size, 0u);
            err = HLE_NV_OK;
        } else if (dev != NVDEV_CTRL_GPU) {
            err = HLE_NV_OK;
        }
    }
    pthread_mutex_unlock(&g_nv_mtx);

    if (found && dev == NVDEV_CTRL_GPU && grp == 0x47u) {
        err = nv_ioctl_ctrl_gpu(nr, scratch, size, xout_buf);
    }

    if ((dir & 2u) && size > 0u && out_buf) {
        (void)hle_ipc_buf_write(out_buf, scratch, size);
    }
    if (hle_internal_ipc_trace()) {
        fprintf(stderr, "[NVDRV] cmd=%u fd=%u ioctl=0x%08x dev=%d err=0x%x\n",
                ctx->cmd_id, fd, ioctl_cmd, (int)dev, err);
    }
    return err;
}

int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) {
    if (ctx->handle != HLE_HANDLE_NVDRV) return 0;

    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (cmd_id == 0u) { /* Open */
        int32_t fd = -1;
        uint32_t err = nv_handle_open(ctx, &fd);
        memcpy(payload + 0, &fd, 4);
        memcpy(payload + 4, &err, 4);
        *ctx->payload_sz = 8u;
        return 1;
    }

    if (cmd_id == 1u || cmd_id == 11u || cmd_id == 12u) {
        if (cmd_id == 1u && ctx->na == 0u && ctx->nb == 0u && ctx->nx == 0u && ctx->nc == 0u &&
            ctx->off + 32u <= ctx->tls_len) {
            /* Legacy inline pushbuffer submit test path. */
            uint8_t *gb = hle_internal_guest_base();
            uint64_t pb_va = 0ULL, pb_sz = 0ULL;
            memcpy(&pb_va, ctx->tls_buf + ctx->off + 16u, 8);
            memcpy(&pb_sz, ctx->tls_buf + ctx->off + 24u, 8);
            int32_t grc = -1;
            if (pb_sz > 0ULL && pb_sz <= (1ULL << 20) && (pb_sz & 3ULL) == 0ULL &&
                hle_internal_guest_range_ok(pb_va, pb_sz)) {
                grc = hle_internal_gpu_submit(gb + pb_va, (size_t)pb_sz);
            }
            memcpy(payload, &grc, 4);
            *ctx->payload_sz = 4u;
            return 1;
        }
        uint32_t err = nv_handle_ioctl(ctx);
        memcpy(payload, &err, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    if (cmd_id == 2u && ctx->off + 20u <= ctx->tls_len) { /* Close */
        uint32_t fd = 0u;
        memcpy(&fd, ctx->tls_buf + ctx->off + 16u, 4);
        pthread_mutex_lock(&g_nv_mtx);
        size_t fidx = 0u;
        HleNvFile *f = nv_find_file_locked(fd, &fidx);
        uint32_t err = HLE_NV_OK;
        if (f) {
            memset(f, 0, sizeof(*f));
            memset(g_nv_as_ranges[fidx], 0, sizeof(g_nv_as_ranges[fidx]));
        } else {
            err = HLE_NV_NOT_IMPL;
        }
        pthread_mutex_unlock(&g_nv_mtx);
        memcpy(payload, &err, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    if (cmd_id == 4u) { /* QueryEvent */
        uint32_t err = 0u;
        memcpy(payload, &err, 4);
        *ctx->payload_sz = 4u;
        *ctx->out_copy_handle = HLE_HANDLE_VI_VSYNC_EVENT;
        return 1;
    }

    if (cmd_id == 6u) { /* GetStatus */
        *ctx->payload_sz = 36u; /* 8 u32 status fields + u32 err=0 */
        return 1;
    }

    if (cmd_id == 3u || cmd_id == 5u || cmd_id == 7u || cmd_id == 8u || cmd_id == 10u) {
        uint32_t err = 0u;
        memcpy(payload, &err, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    /* 9 DumpStatus, 13 SetGraphicsFirmwareMemoryMarginEnabled, etc.: empty OK */
    return 1;
}
