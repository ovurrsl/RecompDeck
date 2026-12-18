/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define _POSIX_C_SOURCE 200809L
#include "hle_services.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Modular nvdrv device service (nvmap, nvhost-ctrl, nvhost-ctrl-gpu, nvhost-as-gpu, nvhost-gpu). */

#define HLE_NV_MAX_FDS          64u
#define HLE_NV_MAX_MAPS         16384u
#define HLE_NV_MAX_RANGES       16384u
#define HLE_NV_SYNCPT_MAX       192u
#define HLE_NV_MAX_EVENTS       24u
#define HLE_NV_MAX_SUBMIT_ENTS  1048576u

#define HLE_NV_DEFAULT_VA_START 0x100000000ULL
#define HLE_NV_DEFAULT_VA_SPLIT 0x400000000ULL
#define HLE_NV_DEFAULT_VA_LIMIT 0x2000000000ULL
#define HLE_NV_DEFAULT_BIG_PAGE 0x20000ULL

#define HLE_NV_OK          0u
#define HLE_NV_NOT_IMPL    1u
#define HLE_NV_NOT_SUPP    2u
#define HLE_NV_EINVAL      4u
#define HLE_NV_ETIMEDOUT   5u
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
    uint64_t gpu_va;
    uint64_t size;
    uint32_t nvmap_handle;
    uint64_t buffer_offset;
    uint64_t cpu_va;
    uint32_t page_size;
} HleNvAsMap;

typedef struct {
    uint64_t gen;
    uint64_t gpu_va;
    uint64_t size;
    uint64_t cpu_va;
} HleNvAsTlb;

typedef struct {
    int active;
    uint32_t fd;
    HleNvDevType dev;
    uint32_t syncpt;
    uint64_t user_data;
    uint64_t big_page;
    uint64_t va_start;
    uint64_t va_split;
    uint64_t va_limit;
    uint32_t bound_as_fd;
    uint32_t gpfifo_entries;
    HleNvAsRange *as_ranges;
    size_t as_ranges_hi;
    HleNvAsMap *as_maps;
    size_t as_maps_hi;
    uint64_t as_gen;
    HleNvAsTlb as_tlb[64];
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

typedef struct {
    int active;
    uint32_t fd;
    uint32_t event_id;
    uint32_t write_h;
    uint32_t read_h;
    int pending_signal;
} HleNvEventEntry;

/* Lock ordering invariant: never call hle_internal_gpu_submit or hle_svc_dispatch while holding g_nv_mtx. */
static pthread_mutex_t g_nv_mtx = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_nv_next_fd = 1u;
static uint32_t g_nv_next_handle = 1u;
static uint32_t g_nv_next_syncpt = 1u;
static uint32_t g_nv_active_as_fd = 0u;
static HleNvFile g_nv_files[HLE_NV_MAX_FDS];
static HleNvMapObj g_nv_maps[HLE_NV_MAX_MAPS];
static size_t g_nv_maps_hi = 0u;
static uint32_t g_nv_err_logs = 0u;
static uint32_t g_nv_syncpt_vals[HLE_NV_SYNCPT_MAX];
static uint32_t g_nv_syncpt_max[HLE_NV_SYNCPT_MAX];
static uint32_t g_nv_inflight_submits = 0u;
static pthread_cond_t g_nv_submit_cv = PTHREAD_COND_INITIALIZER;
static HleNvEventEntry g_nv_events[HLE_NV_MAX_EVENTS];

typedef struct {
    uint64_t start;
    uint64_t limit;
    uint64_t page;
} HleNvAsRegion;

void hle_nvdrv_reset(void) {
    pthread_mutex_lock(&g_nv_mtx);
    g_nv_next_fd = 1u;
    g_nv_next_handle = 1u;
    g_nv_next_syncpt = 1u;
    g_nv_active_as_fd = 0u;
    g_nv_err_logs = 0u;
    for (size_t i = 0; i < HLE_NV_MAX_FDS; i++) {
        free(g_nv_files[i].as_ranges);
        free(g_nv_files[i].as_maps);
    }
    memset(g_nv_files, 0, sizeof(g_nv_files));
    memset(g_nv_maps, 0, sizeof(g_nv_maps));
    g_nv_maps_hi = 0u;
    memset(g_nv_syncpt_vals, 0, sizeof(g_nv_syncpt_vals));
    memset(g_nv_syncpt_max, 0, sizeof(g_nv_syncpt_max));
    g_nv_inflight_submits = 0u;
    memset(g_nv_events, 0, sizeof(g_nv_events));
    pthread_mutex_unlock(&g_nv_mtx);
}

static void nv_wait_inflight_locked(void) {
    while (g_nv_inflight_submits > 0u) {
        pthread_cond_wait(&g_nv_submit_cv, &g_nv_mtx);
    }
}

static uint16_t rd16(const uint8_t *p, size_t n, size_t off) {
    uint16_t v = 0u;
    if (off <= n && n - off >= 2u) memcpy(&v, p + off, 2);
    return v;
}

static uint32_t rd32(const uint8_t *p, size_t n, size_t off) {
    uint32_t v = 0u;
    if (off <= n && n - off >= 4u) memcpy(&v, p + off, 4);
    return v;
}

static uint64_t rd64(const uint8_t *p, size_t n, size_t off) {
    uint64_t v = 0ULL;
    if (off <= n && n - off >= 8u) memcpy(&v, p + off, 8);
    return v;
}

static void wr32(uint8_t *p, size_t n, size_t off, uint32_t v) {
    if (off <= n && n - off >= 4u) memcpy(p + off, &v, 4);
}

static void wr64(uint8_t *p, size_t n, size_t off, uint64_t v) {
    if (off <= n && n - off >= 8u) memcpy(p + off, &v, 8);
}

static int nv_buf_valid(const HleIpcBuf *b) {
    return b != NULL && b->addr != 0ULL && b->size > 0ULL;
}

static const HleIpcBuf *nv_pick_buf(
    const HleIpcBuf *primary,
    uint32_t n_primary,
    const HleIpcBuf *fallback,
    uint32_t n_fallback,
    uint32_t idx
) {
    if (idx < n_primary && nv_buf_valid(&primary[idx])) {
        return &primary[idx];
    }
    if (idx < n_fallback && nv_buf_valid(&fallback[idx])) {
        return &fallback[idx];
    }
    return NULL;
}

static void nv_signal_kernel_event(uint32_t handle) {
    if (handle == 0u) return;
    uint64_t regs[8];
    memset(regs, 0, sizeof(regs));
    regs[0] = (uint64_t)handle;
    (void)hle_svc_dispatch(HLE_SVC_SIGNAL_EVENT, regs);
}

static void nv_close_kernel_handle(uint32_t handle) {
    if (handle == 0u) return;
    uint64_t regs[8];
    memset(regs, 0, sizeof(regs));
    regs[0] = (uint64_t)handle;
    (void)hle_svc_dispatch(HLE_SVC_CLOSE_HANDLE, regs);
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
    for (size_t i = 0; i < g_nv_maps_hi; i++) {
        if (g_nv_maps[i].active && g_nv_maps[i].handle == h) {
            return &g_nv_maps[i];
        }
    }
    return NULL;
}

static void nv_bump_all_as_gen_locked(void) {
    for (size_t i = 0; i < HLE_NV_MAX_FDS; i++) {
        if (g_nv_files[i].active && g_nv_files[i].dev == NVDEV_AS_GPU) {
            g_nv_files[i].as_gen++;
            if (g_nv_files[i].as_gen == 0ULL) g_nv_files[i].as_gen = 1ULL;
        }
    }
}

static uint32_t nv_alloc_syncpt_locked(void) {
    uint32_t sp = g_nv_next_syncpt++;
    if (g_nv_next_syncpt >= HLE_NV_SYNCPT_MAX || g_nv_next_syncpt == 0u) {
        g_nv_next_syncpt = 1u;
    }
    if (sp == 0u || sp >= HLE_NV_SYNCPT_MAX) sp = 1u;
    return sp;
}

static void nv_as_get_regions(const HleNvFile *f, HleNvAsRegion out[2]) {
    uint64_t va_start = f->va_start ? f->va_start : HLE_NV_DEFAULT_VA_START;
    uint64_t va_limit = (f->va_limit > va_start) ? f->va_limit : HLE_NV_DEFAULT_VA_LIMIT;
    uint64_t big_page = f->big_page ? f->big_page : HLE_NV_DEFAULT_BIG_PAGE;
    uint64_t split = f->va_split;
    if (split <= va_start || split >= va_limit) {
        if (HLE_NV_DEFAULT_VA_SPLIT > va_start && HLE_NV_DEFAULT_VA_SPLIT < va_limit) {
            split = HLE_NV_DEFAULT_VA_SPLIT;
        } else {
            split = va_start + ((va_limit - va_start) / 2ULL);
            split = (split + big_page - 1ULL) & ~(big_page - 1ULL);
            if (split > va_limit) split = va_limit;
        }
    }
    out[0].start = va_start;
    out[0].limit = split;
    out[0].page = 0x1000ULL;
    out[1].start = split;
    out[1].limit = va_limit;
    out[1].page = big_page;
}

static size_t nv_as_ranges_lower_bound(const HleNvAsRange *arr, size_t cnt, uint64_t start) {
    size_t lo = 0u, hi = cnt;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (arr[mid].start < start) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static size_t nv_as_maps_lower_bound(const HleNvAsMap *arr, size_t cnt, uint64_t gpu_va) {
    size_t lo = 0u, hi = cnt;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (arr[mid].gpu_va < gpu_va) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static const HleNvAsMap *nv_as_maps_find_containing(const HleNvAsMap *arr, size_t cnt, uint64_t gpu_va) {
    if (!arr || cnt == 0u) return NULL;
    size_t lo = 0u, hi = cnt;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (arr[mid].gpu_va <= gpu_va) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo > 0u) {
        const HleNvAsMap *am = &arr[lo - 1u];
        if (am->active && gpu_va >= am->gpu_va && (gpu_va - am->gpu_va) < am->size) {
            return am;
        }
    }
    return NULL;
}

static int nv_range_free_locked(size_t fidx, uint64_t start, uint64_t size, int check_resv, int check_maps) {
    if (size == 0ULL || start > UINT64_MAX - size) return 0;
    const HleNvFile *f = &g_nv_files[fidx];
    uint64_t end = start + size;
    if (check_resv && f->as_ranges && f->as_ranges_hi > 0u) {
        size_t pos = nv_as_ranges_lower_bound(f->as_ranges, f->as_ranges_hi, start);
        if (pos > 0u) {
            const HleNvAsRange *r = &f->as_ranges[pos - 1u];
            if (r->active && r->size > start - r->start) return 0;
        }
        if (pos < f->as_ranges_hi) {
            const HleNvAsRange *r = &f->as_ranges[pos];
            if (r->active && r->start < end) return 0;
        }
    }
    if (check_maps && f->as_maps && f->as_maps_hi > 0u) {
        size_t pos = nv_as_maps_lower_bound(f->as_maps, f->as_maps_hi, start);
        if (pos > 0u) {
            const HleNvAsMap *m = &f->as_maps[pos - 1u];
            if (m->active && m->size > start - m->gpu_va) return 0;
        }
        if (pos < f->as_maps_hi) {
            const HleNvAsMap *m = &f->as_maps[pos];
            if (m->active && m->gpu_va < end) return 0;
        }
    }
    return 1;
}

static uint64_t nv_find_gap_locked(size_t fidx, uint64_t lo, uint64_t hi, uint64_t size, uint64_t align) {
    if (size == 0ULL || lo >= hi || size > hi - lo) return 0ULL;
    const HleNvFile *f = &g_nv_files[fidx];
    if (align == 0ULL) align = 1ULL;
    uint64_t rem = lo % align;
    uint64_t cand = lo;
    if (rem != 0ULL) {
        uint64_t add = align - rem;
        if (lo > UINT64_MAX - add) return 0ULL;
        cand = lo + add;
    }
    if (cand > hi || size > hi - cand) return 0ULL;

    const size_t rcnt = f->as_ranges ? f->as_ranges_hi : 0u;
    const size_t mcnt = f->as_maps ? f->as_maps_hi : 0u;
    size_t ri = (rcnt > 0u) ? nv_as_ranges_lower_bound(f->as_ranges, rcnt, cand) : 0u;
    if (ri > 0u && f->as_ranges[ri - 1u].size > cand - f->as_ranges[ri - 1u].start) ri--;
    size_t mi = (mcnt > 0u) ? nv_as_maps_lower_bound(f->as_maps, mcnt, cand) : 0u;
    if (mi > 0u && f->as_maps[mi - 1u].size > cand - f->as_maps[mi - 1u].gpu_va) mi--;

    while (ri < rcnt || mi < mcnt) {
        if (cand > hi || size > hi - cand) return 0ULL;

        int pick_r;
        if (ri < rcnt && mi < mcnt) {
            pick_r = (f->as_ranges[ri].start <= f->as_maps[mi].gpu_va);
        } else {
            pick_r = (ri < rcnt);
        }

        uint64_t s, sz;
        if (pick_r) {
            s = f->as_ranges[ri].start;
            sz = f->as_ranges[ri].size;
            ri++;
        } else {
            s = f->as_maps[mi].gpu_va;
            sz = f->as_maps[mi].size;
            mi++;
        }
        uint64_t e = (sz <= UINT64_MAX - s) ? (s + sz) : UINT64_MAX;
        if (e <= cand) continue;
        if (s >= cand && s - cand >= size) return cand;

        uint64_t r = e % align;
        uint64_t next = (r == 0ULL) ? e : (e <= UINT64_MAX - (align - r) ? e + (align - r) : 0ULL);
        if (next == 0ULL) return 0ULL;
        if (next > cand) cand = next;
    }
    if (cand <= hi && size <= hi - cand) return cand;
    return 0ULL;
}

static int nv_record_range_locked(size_t fidx, uint64_t start, uint64_t size) {
    HleNvFile *f = &g_nv_files[fidx];
    if (!f->as_ranges || f->as_ranges_hi >= HLE_NV_MAX_RANGES) return -1;
    size_t pos = nv_as_ranges_lower_bound(f->as_ranges, f->as_ranges_hi, start);
    if (pos < f->as_ranges_hi) {
        memmove(&f->as_ranges[pos + 1u], &f->as_ranges[pos],
                (f->as_ranges_hi - pos) * sizeof(f->as_ranges[0]));
    }
    f->as_ranges[pos].active = 1;
    f->as_ranges[pos].start = start;
    f->as_ranges[pos].size = size;
    f->as_ranges_hi++;
    return 0;
}

static int nv_erase_range_locked(size_t fidx, uint64_t start, uint64_t *out_size) {
    if (out_size) *out_size = 0ULL;
    HleNvFile *f = &g_nv_files[fidx];
    if (!f->as_ranges || f->as_ranges_hi == 0u) return 0;
    size_t pos = nv_as_ranges_lower_bound(f->as_ranges, f->as_ranges_hi, start);
    if (pos < f->as_ranges_hi && f->as_ranges[pos].active && f->as_ranges[pos].start == start) {
        if (out_size) *out_size = f->as_ranges[pos].size;
        if (pos + 1u < f->as_ranges_hi) {
            memmove(&f->as_ranges[pos], &f->as_ranges[pos + 1u],
                    (f->as_ranges_hi - pos - 1u) * sizeof(f->as_ranges[0]));
        }
        f->as_ranges_hi--;
        memset(&f->as_ranges[f->as_ranges_hi], 0, sizeof(f->as_ranges[0]));
        return 1;
    }
    return 0;
}

static int nv_record_map_locked(
    size_t fidx,
    uint64_t gpu_va,
    uint64_t size,
    uint32_t nvmap_handle,
    uint64_t buffer_offset,
    uint64_t cpu_va,
    uint32_t page_size
) {
    HleNvFile *f = &g_nv_files[fidx];
    if (!f->as_maps || f->as_maps_hi >= HLE_NV_MAX_RANGES) return -1;
    size_t pos = nv_as_maps_lower_bound(f->as_maps, f->as_maps_hi, gpu_va);
    if (pos < f->as_maps_hi) {
        memmove(&f->as_maps[pos + 1u], &f->as_maps[pos],
                (f->as_maps_hi - pos) * sizeof(f->as_maps[0]));
    }
    f->as_maps[pos].active = 1;
    f->as_maps[pos].gpu_va = gpu_va;
    f->as_maps[pos].size = size;
    f->as_maps[pos].nvmap_handle = nvmap_handle;
    f->as_maps[pos].buffer_offset = buffer_offset;
    f->as_maps[pos].cpu_va = cpu_va;
    f->as_maps[pos].page_size = page_size;
    f->as_maps_hi++;
    f->as_gen++;
    if (f->as_gen == 0ULL) f->as_gen = 1ULL;
    return 0;
}

static int nv_erase_map_at_locked(size_t fidx, uint64_t gpu_va) {
    HleNvFile *f = &g_nv_files[fidx];
    if (!f->as_maps || f->as_maps_hi == 0u) return 0;
    size_t pos = nv_as_maps_lower_bound(f->as_maps, f->as_maps_hi, gpu_va);
    if (pos < f->as_maps_hi && f->as_maps[pos].active && f->as_maps[pos].gpu_va == gpu_va) {
        if (pos + 1u < f->as_maps_hi) {
            memmove(&f->as_maps[pos], &f->as_maps[pos + 1u],
                    (f->as_maps_hi - pos - 1u) * sizeof(f->as_maps[0]));
        }
        f->as_maps_hi--;
        memset(&f->as_maps[f->as_maps_hi], 0, sizeof(f->as_maps[0]));
        f->as_gen++;
        if (f->as_gen == 0ULL) f->as_gen = 1ULL;
        return 1;
    }
    return 0;
}

static int nv_clear_maps_overlapping_locked(size_t fidx, uint64_t start, uint64_t size) {
    HleNvFile *f = &g_nv_files[fidx];
    if (!f->as_maps || f->as_maps_hi == 0u || size == 0ULL || start > UINT64_MAX - size) return 0;
    uint64_t end = start + size;
    size_t idx = nv_as_maps_lower_bound(f->as_maps, f->as_maps_hi, start);
    if (idx > 0u && f->as_maps[idx - 1u].size > start - f->as_maps[idx - 1u].gpu_va) {
        idx--;
    }

    size_t del_first = 0u;
    size_t del_count = 0u;
    int modified = 0;

    for (; idx < f->as_maps_hi; idx++) {
        HleNvAsMap *am = &f->as_maps[idx];
        uint64_t ms = am->gpu_va;
        if (ms >= end) break;
        uint64_t me = (am->size <= UINT64_MAX - ms) ? (ms + am->size) : UINT64_MAX;
        if (me <= start) continue;

        /* Split middle punch-out: keep left prefix and insert right suffix in-place. */
        if (ms < start && end < me) {
            if (f->as_maps_hi >= HLE_NV_MAX_RANGES) return -1;
            uint64_t right_va = end;
            uint64_t right_sz = me - end;
            uint64_t right_delta = right_va - ms;
            HleNvAsMap right_entry = *am;
            right_entry.active = 1;
            right_entry.gpu_va = right_va;
            right_entry.size = right_sz;
            right_entry.buffer_offset += right_delta;
            if (right_entry.cpu_va != 0ULL) right_entry.cpu_va += right_delta;
            am->size = start - ms;
            if (idx + 1u < f->as_maps_hi) {
                memmove(&f->as_maps[idx + 2u], &f->as_maps[idx + 1u],
                        (f->as_maps_hi - idx - 1u) * sizeof(f->as_maps[0]));
            }
            f->as_maps[idx + 1u] = right_entry;
            f->as_maps_hi++;
            f->as_gen++;
            if (f->as_gen == 0ULL) f->as_gen = 1ULL;
            return 0;
        }
        /* Partial overlap on the right tail of existing map. */
        if (ms < start) {
            am->size = start - ms;
            modified = 1;
            continue;
        }
        /* Fully covered: mark contiguous span for single-memmove compaction. */
        if (me <= end) {
            if (del_count == 0u) del_first = idx;
            del_count++;
            continue;
        }
        /* Partial overlap on the left head of existing map. */
        uint64_t delta = end - ms;
        am->gpu_va = end;
        am->size = me - end;
        am->buffer_offset += delta;
        if (am->cpu_va != 0ULL) am->cpu_va += delta;
        modified = 1;
    }

    if (del_count > 0u) {
        size_t tail = del_first + del_count;
        if (tail < f->as_maps_hi) {
            memmove(&f->as_maps[del_first], &f->as_maps[tail],
                    (f->as_maps_hi - tail) * sizeof(f->as_maps[0]));
        }
        f->as_maps_hi -= del_count;
        memset(&f->as_maps[f->as_maps_hi], 0, del_count * sizeof(f->as_maps[0]));
        modified = 1;
    }
    if (modified) {
        f->as_gen++;
        if (f->as_gen == 0ULL) f->as_gen = 1ULL;
    }
    return 0;
}

static int nv_resolve_in_as_file_locked(
    HleNvFile *f,
    uint64_t gpu_va,
    uint64_t *out_cpu_va,
    uint64_t *out_avail_bytes
) {
    HleNvAsTlb *tlb = &f->as_tlb[(gpu_va >> 16) & 63u];
    if (tlb->gen == f->as_gen && gpu_va >= tlb->gpu_va && (gpu_va - tlb->gpu_va) < tlb->size) {
        uint64_t delta = gpu_va - tlb->gpu_va;
        if (out_cpu_va) *out_cpu_va = tlb->cpu_va + delta;
        if (out_avail_bytes) *out_avail_bytes = tlb->size - delta;
        return 0;
    }
    const HleNvAsMap *am = nv_as_maps_find_containing(f->as_maps, f->as_maps_hi, gpu_va);
    if (!am) return 1;

    uint64_t delta = gpu_va - am->gpu_va;
    uint64_t base_cpu = am->cpu_va;
    if (base_cpu == 0ULL) {
        HleNvMapObj *m = nv_find_map_locked(am->nvmap_handle);
        if (m && m->addr != 0ULL) {
            base_cpu = m->addr + am->buffer_offset;
        }
    }
    if (base_cpu == 0ULL) return -1;

    tlb->gen = f->as_gen;
    tlb->gpu_va = am->gpu_va;
    tlb->size = am->size;
    tlb->cpu_va = base_cpu;
    if (out_cpu_va) *out_cpu_va = base_cpu + delta;
    if (out_avail_bytes) *out_avail_bytes = am->size - delta;
    return 0;
}

int hle_nvdrv_resolve_gpu_va(uint64_t gpu_va, uint64_t *out_cpu_va, uint64_t *out_avail_bytes) {
    if (out_cpu_va) *out_cpu_va = 0ULL;
    if (out_avail_bytes) *out_avail_bytes = 0ULL;
    if (gpu_va == 0ULL) return -1;

    pthread_mutex_lock(&g_nv_mtx);
    size_t preferred = HLE_NV_MAX_FDS;
    if (g_nv_active_as_fd != 0u) {
        (void)nv_find_file_locked(g_nv_active_as_fd, &preferred);
    }
    if (preferred < HLE_NV_MAX_FDS && g_nv_files[preferred].active &&
        g_nv_files[preferred].dev == NVDEV_AS_GPU && g_nv_files[preferred].as_maps) {
        int rc = nv_resolve_in_as_file_locked(&g_nv_files[preferred], gpu_va, out_cpu_va, out_avail_bytes);
        if (rc <= 0) {
            pthread_mutex_unlock(&g_nv_mtx);
            return rc;
        }
    }
    for (size_t fidx = 0; fidx < HLE_NV_MAX_FDS; fidx++) {
        if (fidx == preferred) continue;
        if (!g_nv_files[fidx].active || g_nv_files[fidx].dev != NVDEV_AS_GPU ||
            !g_nv_files[fidx].as_maps) continue;
        int rc = nv_resolve_in_as_file_locked(&g_nv_files[fidx], gpu_va, out_cpu_va, out_avail_bytes);
        if (rc <= 0) {
            pthread_mutex_unlock(&g_nv_mtx);
            return rc;
        }
    }
    pthread_mutex_unlock(&g_nv_mtx);
    return -1;
}

int hle_nvdrv_find_gpu_va(uint32_t nvmap_handle, uint64_t offset, uint64_t *out_gpu_va) {
    if (out_gpu_va) *out_gpu_va = 0ULL;
    if (nvmap_handle == 0u) return -1;

    pthread_mutex_lock(&g_nv_mtx);
    size_t preferred = HLE_NV_MAX_FDS;
    if (g_nv_active_as_fd != 0u) {
        (void)nv_find_file_locked(g_nv_active_as_fd, &preferred);
    }
    for (int pass = 0; pass < 2; pass++) {
        for (size_t fidx = 0; fidx < HLE_NV_MAX_FDS; fidx++) {
            if (pass == 0 && fidx != preferred) continue;
            if (pass == 1 && fidx == preferred) continue;
            if (!g_nv_files[fidx].active || g_nv_files[fidx].dev != NVDEV_AS_GPU ||
                !g_nv_files[fidx].as_maps) continue;
            for (size_t i = 0; i < g_nv_files[fidx].as_maps_hi; i++) {
                const HleNvAsMap *am = &g_nv_files[fidx].as_maps[i];
                if (!am->active || am->nvmap_handle != nvmap_handle) continue;
                if (offset >= am->buffer_offset && (offset - am->buffer_offset) < am->size) {
                    if (out_gpu_va) *out_gpu_va = am->gpu_va + (offset - am->buffer_offset);
                    pthread_mutex_unlock(&g_nv_mtx);
                    return 0;
                }
            }
        }
    }
    pthread_mutex_unlock(&g_nv_mtx);
    return -1;
}

int hle_nvdrv_has_as_mappings(void) {
    int has_maps = 0;
    pthread_mutex_lock(&g_nv_mtx);
    for (size_t fidx = 0; fidx < HLE_NV_MAX_FDS && !has_maps; fidx++) {
        if (!g_nv_files[fidx].active || g_nv_files[fidx].dev != NVDEV_AS_GPU ||
            !g_nv_files[fidx].as_maps) continue;
        for (size_t i = 0; i < g_nv_files[fidx].as_maps_hi; i++) {
            if (g_nv_files[fidx].as_maps[i].active) {
                has_maps = 1;
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_nv_mtx);
    return has_maps;
}

int hle_nvdrv_lookup_nvmap(uint32_t handle_or_id, uint64_t *out_cpu_va, uint32_t *out_size) {
    if (out_cpu_va) *out_cpu_va = 0ULL;
    if (out_size) *out_size = 0u;
    if (handle_or_id == 0u) return -1;

    pthread_mutex_lock(&g_nv_mtx);
    HleNvMapObj *m = nv_find_map_locked(handle_or_id);
    if (!m) {
        pthread_mutex_unlock(&g_nv_mtx);
        return -1;
    }
    if (out_cpu_va) *out_cpu_va = m->addr;
    if (out_size) *out_size = m->size;
    pthread_mutex_unlock(&g_nv_mtx);
    return (m->addr != 0ULL) ? 0 : -1;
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
                if (i + 1u > g_nv_maps_hi) g_nv_maps_hi = i + 1u;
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
            if (m->addr != 0ULL) nv_bump_all_as_gen_locked();
        }
        m->align = align;
        wr32(buf, sz, 12u, align);
        return HLE_NV_OK;
    }
    case 0x05u: { /* FREE */
        nv_wait_inflight_locked();
        HleNvMapObj *m = nv_find_map_locked(rd32(buf, sz, 0u));
        if (!m) return HLE_NV_EVAL;
        if (m->refs > 0u) m->refs--;
        int freed = (m->refs == 0u);
        wr64(buf, sz, 8u, freed ? m->addr : 0ULL);
        wr32(buf, sz, 16u, m->size);
        wr32(buf, sz, 20u, freed ? 0u : 1u);
        if (freed) {
            memset(m, 0, sizeof(*m));
            while (g_nv_maps_hi > 0u && !g_nv_maps[g_nv_maps_hi - 1u].active) {
                g_nv_maps_hi--;
            }
            nv_bump_all_as_gen_locked();
        }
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

static uint32_t nv_syncpt_wait_locked(
    uint32_t id,
    uint32_t thresh,
    int32_t timeout,
    int allow_zero_timeout
) {
    if (id >= HLE_NV_SYNCPT_MAX) return HLE_NV_EVAL;
    if ((int32_t)(g_nv_syncpt_vals[id] - thresh) < 0) {
        if (timeout == 0 && !allow_zero_timeout) {
            if (g_nv_inflight_submits > 0u) {
                return HLE_NV_ETIMEDOUT;
            }
        } else {
            while ((int32_t)(g_nv_syncpt_vals[id] - thresh) < 0 &&
                   g_nv_inflight_submits > 0u) {
                pthread_cond_wait(&g_nv_submit_cv, &g_nv_mtx);
            }
            if ((int32_t)(g_nv_syncpt_vals[id] - thresh) < 0) {
                g_nv_syncpt_vals[id] = thresh;
                if ((int32_t)(g_nv_syncpt_vals[id] - g_nv_syncpt_max[id]) > 0) {
                    g_nv_syncpt_max[id] = g_nv_syncpt_vals[id];
                }
            }
        }
    }
    return HLE_NV_OK;
}

static uint32_t nv_ioctl_ctrl_locked(
    uint32_t fd,
    uint32_t nr,
    uint8_t *buf,
    size_t sz,
    uint32_t *out_signal_kh
) {
    if (out_signal_kh) *out_signal_kh = 0u;
    switch (nr) {
    case 0x14u: { /* SYNCPT_READ */
        uint32_t id = rd32(buf, sz, 0u);
        if (id >= HLE_NV_SYNCPT_MAX) return HLE_NV_EVAL;
        wr32(buf, sz, 4u, g_nv_syncpt_vals[id]);
        return HLE_NV_OK;
    }
    case 0x1Au: { /* SYNCPT_READ_MAX */
        uint32_t id = rd32(buf, sz, 0u);
        if (id >= HLE_NV_SYNCPT_MAX) return HLE_NV_EVAL;
        wr32(buf, sz, 4u, g_nv_syncpt_max[id]);
        return HLE_NV_OK;
    }
    case 0x15u: { /* SYNCPT_INCR */
        uint32_t id = rd32(buf, sz, 0u);
        if (id >= HLE_NV_SYNCPT_MAX) return HLE_NV_EVAL;
        g_nv_syncpt_vals[id]++;
        if ((int32_t)(g_nv_syncpt_vals[id] - g_nv_syncpt_max[id]) > 0) {
            g_nv_syncpt_max[id] = g_nv_syncpt_vals[id];
        }
        pthread_cond_broadcast(&g_nv_submit_cv);
        return HLE_NV_OK;
    }
    case 0x16u: { /* SYNCPT_WAIT */
        uint32_t id = rd32(buf, sz, 0u);
        uint32_t thresh = rd32(buf, sz, 4u);
        int32_t timeout = (int32_t)rd32(buf, sz, 8u);
        return nv_syncpt_wait_locked(id, thresh, timeout, 0);
    }
    case 0x19u: { /* SYNCPT_WAITEX */
        uint32_t id = rd32(buf, sz, 0u);
        uint32_t thresh = rd32(buf, sz, 4u);
        int32_t timeout = (int32_t)rd32(buf, sz, 8u);
        uint32_t rc = nv_syncpt_wait_locked(id, thresh, timeout, 0);
        if (rc == HLE_NV_EVAL) return rc;
        wr32(buf, sz, 12u, g_nv_syncpt_vals[id]);
        return rc;
    }
    case 0x1Bu: /* GET_CONFIG */
        return HLE_NV_ENOENT_CFG;
    case 0x1Du: /* EVENT_WAIT */
    case 0x1Eu: { /* EVENT_WAIT_ASYNC */
        uint32_t id = rd32(buf, sz, 0u);
        uint32_t thresh = rd32(buf, sz, 4u);
        int32_t timeout = (int32_t)rd32(buf, sz, 8u);
        uint32_t event_id = rd32(buf, sz, 12u);
        uint32_t rc = nv_syncpt_wait_locked(id, thresh, timeout, nr == 0x1Eu);
        if (rc == HLE_NV_EVAL) return rc;
        wr32(buf, sz, 12u, g_nv_syncpt_vals[id]);
        if (rc != HLE_NV_OK) return rc;
        if (nr == 0x1Eu && out_signal_kh) {
            for (size_t i = 0; i < HLE_NV_MAX_EVENTS; i++) {
                if (g_nv_events[i].active && g_nv_events[i].fd == fd &&
                    g_nv_events[i].event_id == event_id) {
                    *out_signal_kh = g_nv_events[i].write_h;
                    break;
                }
            }
        }
        return HLE_NV_OK;
    }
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
    case 0x13u: { /* VSMS_MAPPING */
        uint64_t gaddr = rd64(buf, sz, 0u);
        size_t n = 0u;
        if (xout_buf && xout_buf->size > 0ULL) {
            n = (xout_buf->size > 65536ULL) ? 65536u : (size_t)xout_buf->size;
        }
        size_t fill_n = (n > 0u) ? n : 4u;
        uint8_t stack_tbl[256];
        uint8_t *heap_tbl = NULL;
        uint8_t *tbl = stack_tbl;
        if (fill_n > sizeof(stack_tbl)) {
            heap_tbl = (uint8_t *)calloc(1u, fill_n);
            if (!heap_tbl) return HLE_NV_ENOMEM;
            tbl = heap_tbl;
        } else {
            memset(tbl, 0, fill_n);
        }
        size_t count = fill_n / 2u;
        for (size_t i = 0; i < count; i++) {
            tbl[i * 2u + 0u] = 0u;
            tbl[i * 2u + 1u] = (uint8_t)i;
        }
        if (xout_buf && n > 0u) (void)hle_ipc_buf_write(xout_buf, tbl, n);
        if (gaddr != 0ULL && hle_internal_guest_range_ok(gaddr, (uint64_t)fill_n)) {
            memcpy(hle_internal_guest_base() + gaddr, tbl, fill_n);
        }
        free(heap_tbl);
        return HLE_NV_OK;
    }
    case 0x14u: /* ZBC_GET_ACTIVE_SLOT_MASK */
        wr32(buf, sz, 0u, 7u);
        wr32(buf, sz, 4u, 1u);
        return HLE_NV_OK;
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

static uint64_t nv_align_up_page(uint64_t avail, uint64_t page) {
    if (page >= 0x1000ULL && (page & (page - 1ULL)) == 0ULL &&
        avail <= UINT64_MAX - (page - 1ULL)) {
        return (avail + page - 1ULL) & ~(page - 1ULL);
    }
    return avail;
}

static uint32_t nv_ioctl_as_gpu_locked(
    size_t fidx,
    HleNvFile *f,
    uint32_t nr,
    uint8_t *buf,
    size_t sz,
    const HleIpcBuf *xout_buf
) {
    HleNvAsRegion regions[2];
    nv_as_get_regions(f, regions);

    switch (nr) {
    case 0x01u: { /* BIND_CHANNEL */
        uint32_t chan_fd = rd32(buf, sz, 0u);
        HleNvFile *chan = nv_find_file_locked(chan_fd, NULL);
        if (!chan || chan->dev != NVDEV_GPU) return HLE_NV_EINVAL;
        chan->bound_as_fd = f->fd;
        g_nv_active_as_fd = f->fd;
        return HLE_NV_OK;
    }
    case 0x02u: { /* ALLOC_SPACE */
        uint64_t pages = rd32(buf, sz, 0u);
        uint64_t page = rd32(buf, sz, 4u);
        uint32_t flags = rd32(buf, sz, 8u);
        uint64_t want = rd64(buf, sz, 16u);
        if (pages == 0ULL || page == 0ULL || pages > UINT64_MAX / page) return HLE_NV_EVAL;
        uint64_t size = pages * page;
        const HleNvAsRegion *rg = (page == regions[1].page) ? &regions[1] : &regions[0];
        uint64_t va_lo = f->va_start ? f->va_start : HLE_NV_DEFAULT_VA_START;
        uint64_t va_hi = (f->va_limit > va_lo) ? f->va_limit : HLE_NV_DEFAULT_VA_LIMIT;
        uint64_t got = 0ULL;
        if (flags & 1u) {
            if (want >= va_lo && want <= va_hi && size <= va_hi - want &&
                nv_range_free_locked(fidx, want, size, 1, 1)) {
                got = want;
            }
        } else {
            got = nv_find_gap_locked(fidx, rg->start, rg->limit, size, want ? want : page);
        }
        if (got == 0ULL || nv_record_range_locked(fidx, got, size) != 0) {
            wr64(buf, sz, 16u, 0ULL);
            return HLE_NV_ENOMEM;
        }
        g_nv_active_as_fd = f->fd;
        wr64(buf, sz, 16u, got);
        return HLE_NV_OK;
    }
    case 0x03u: { /* FREE_SPACE */
        nv_wait_inflight_locked();
        uint64_t offset = rd64(buf, sz, 0u);
        uint64_t freed_sz = 0ULL;
        if (!nv_erase_range_locked(fidx, offset, &freed_sz)) {
            return HLE_NV_EVAL;
        }
        if (freed_sz == 0ULL) {
            freed_sz = (uint64_t)rd32(buf, sz, 8u) * (uint64_t)rd32(buf, sz, 12u);
        }
        (void)nv_clear_maps_overlapping_locked(fidx, offset, freed_sz);
        return HLE_NV_OK;
    }
    case 0x05u: /* UNMAP_BUFFER */
        nv_wait_inflight_locked();
        (void)nv_erase_map_at_locked(fidx, rd64(buf, sz, 0u));
        return HLE_NV_OK;
    case 0x06u: { /* MAP_BUFFER_EX */
        uint32_t flags = rd32(buf, sz, 0u);
        uint32_t handle = rd32(buf, sz, 8u);
        uint64_t page_arg = rd32(buf, sz, 12u);
        uint64_t buffer_offset = rd64(buf, sz, 16u);
        uint64_t map_sz_arg = rd64(buf, sz, 24u);
        uint64_t want = rd64(buf, sz, 32u);
        uint64_t va_lo = f->va_start ? f->va_start : HLE_NV_DEFAULT_VA_START;
        uint64_t va_hi = (f->va_limit > va_lo) ? f->va_limit : HLE_NV_DEFAULT_VA_LIMIT;

        /* In-place page-kind modify on an existing mapping passes handle=0 and non-zero GPU VA. */
        if ((flags & 0x100u) && handle == 0u && want != 0ULL) {
            if (want < va_lo || want > va_hi || map_sz_arg > va_hi - want) {
                wr64(buf, sz, 32u, 0ULL);
                return HLE_NV_EVAL;
            }
            g_nv_active_as_fd = f->fd;
            wr64(buf, sz, 32u, want);
            return HLE_NV_OK;
        }

        HleNvMapObj *m = nv_find_map_locked(handle);
        if (!m || buffer_offset > (uint64_t)m->size) {
            wr64(buf, sz, 32u, 0ULL);
            return HLE_NV_EVAL;
        }
        uint64_t page = page_arg ? page_arg : (m->align ? m->align : 0x1000ULL);
        uint64_t max_avail = (uint64_t)m->size - buffer_offset;
        uint64_t max_avail_aligned = nv_align_up_page(max_avail, page);
        uint64_t size = map_sz_arg ? map_sz_arg : max_avail;
        if (size == 0ULL || size > max_avail_aligned) {
            wr64(buf, sz, 32u, 0ULL);
            return HLE_NV_EVAL;
        }
        uint64_t cpu_va = (m->addr != 0ULL) ? (m->addr + buffer_offset) : 0ULL;
        const HleNvAsRegion *rg = (regions[1].page != 0ULL && page >= regions[1].page &&
                                   (page % regions[1].page) == 0ULL)
                                      ? &regions[1]
                                      : &regions[0];
        uint64_t va = 0ULL;

        if ((flags & 1u) || ((flags & 0x100u) && want != 0ULL)) {
            if (want >= va_lo && want <= va_hi && size <= va_hi - want) {
                nv_wait_inflight_locked();
                if (nv_clear_maps_overlapping_locked(fidx, want, size) == 0) {
                    va = want;
                }
            }
        } else {
            uint64_t align = (want > page && (want & (want - 1ULL)) == 0ULL) ? want : page;
            va = nv_find_gap_locked(fidx, rg->start, rg->limit, size, align);
        }

        if (va == 0ULL || nv_record_map_locked(fidx, va, size, handle, buffer_offset, cpu_va, (uint32_t)page) != 0) {
            wr64(buf, sz, 32u, 0ULL);
            return HLE_NV_EVAL;
        }
        g_nv_active_as_fd = f->fd;
        wr64(buf, sz, 32u, va);
        return HLE_NV_OK;
    }
    case 0x08u: { /* GET_VA_REGIONS */
        uint64_t gaddr = rd64(buf, sz, 0u);
        uint32_t req_sz = rd32(buf, sz, 8u);
        uint32_t entries = req_sz / 24u;
        if (xout_buf) {
            uint32_t xcap = (uint32_t)(xout_buf->size / 24u);
            if (entries == 0u || xcap < entries) entries = xcap;
        }
        if (entries > 2u) entries = 2u;

        uint8_t out_regs[48];
        memset(out_regs, 0, sizeof(out_regs));
        for (uint32_t i = 0; i < entries; i++) {
            size_t base = (size_t)i * 24u;
            const HleNvAsRegion *rg = &regions[i];
            wr64(out_regs, sizeof(out_regs), base + 0u, rg->start);
            wr32(out_regs, sizeof(out_regs), base + 8u, (uint32_t)rg->page);
            wr32(out_regs, sizeof(out_regs), base + 12u, 0u);
            wr64(out_regs, sizeof(out_regs), base + 16u, (rg->limit - rg->start) / rg->page);
        }
        size_t write_sz = (size_t)entries * 24u;
        if (write_sz > 0u) {
            if (sz >= 16u + write_sz) memcpy(buf + 16u, out_regs, write_sz);
            if (xout_buf) (void)hle_ipc_buf_write(xout_buf, out_regs, write_sz);
            if (gaddr != 0ULL && hle_internal_guest_range_ok(gaddr, (uint64_t)write_sz)) {
                memcpy(hle_internal_guest_base() + gaddr, out_regs, write_sz);
            }
        }
        wr32(buf, sz, 8u, 48u);
        return HLE_NV_OK;
    }
    case 0x09u: { /* INITIALIZE_EX */
        uint32_t big = rd32(buf, sz, 8u);
        uint64_t va_start = rd64(buf, sz, 16u);
        uint64_t va_end = rd64(buf, sz, 24u);
        uint64_t va_split = rd64(buf, sz, 32u);
        f->big_page = big ? (uint64_t)big : HLE_NV_DEFAULT_BIG_PAGE;
        if (va_start != 0ULL && va_end > va_start) {
            f->va_start = va_start;
            f->va_limit = va_end;
            f->va_split = (va_split > va_start && va_split < va_end) ? va_split : 0ULL;
        }
        return HLE_NV_OK;
    }
    case 0x14u: { /* REMAP */
        nv_wait_inflight_locked();
        uint64_t default_pg = f->big_page ? f->big_page : HLE_NV_DEFAULT_BIG_PAGE;
        size_t count = sz / 20u;
        for (size_t i = 0; i < count; i++) {
            size_t off = i * 20u;
            uint16_t flags = rd16(buf, sz, off + 0u);
            uint64_t pg = default_pg;
            switch (flags & 0x7000u) {
            case 0x1000u: pg = 0x1000ULL; break;
            case 0x2000u: pg = 0x10000ULL; break;
            case 0x4000u: pg = 0x20000ULL; break;
            default: break;
            }
            uint32_t mem_handle = rd32(buf, sz, off + 4u);
            uint64_t mem_off_pages = rd32(buf, sz, off + 8u);
            uint64_t as_off_pages = rd32(buf, sz, off + 12u);
            uint64_t pages = rd32(buf, sz, off + 16u);
            if (pages == 0ULL) continue;
            if (pages > UINT64_MAX / pg || as_off_pages > UINT64_MAX / pg || mem_off_pages > UINT64_MAX / pg) {
                return HLE_NV_EVAL;
            }
            uint64_t gpu_va = as_off_pages * pg;
            uint64_t map_sz = pages * pg;
            uint64_t buf_off = mem_off_pages * pg;
            if (nv_clear_maps_overlapping_locked(fidx, gpu_va, map_sz) != 0) {
                return HLE_NV_ENOMEM;
            }
            if (mem_handle != 0u) {
                HleNvMapObj *m = nv_find_map_locked(mem_handle);
                if (!m || buf_off > (uint64_t)m->size) {
                    return HLE_NV_EVAL;
                }
                uint64_t max_avail = (uint64_t)m->size - buf_off;
                uint64_t max_avail_aligned = nv_align_up_page(max_avail, pg);
                if (map_sz > max_avail_aligned) {
                    return HLE_NV_EVAL;
                }
                uint64_t cpu_va = (m->addr != 0ULL) ? (m->addr + buf_off) : 0ULL;
                if (nv_record_map_locked(fidx, gpu_va, map_sz, mem_handle, buf_off, cpu_va, (uint32_t)pg) != 0) {
                    return HLE_NV_ENOMEM;
                }
            }
        }
        g_nv_active_as_fd = f->fd;
        return HLE_NV_OK;
    }
    default:
        return HLE_NV_OK;
    }
}

typedef struct {
    int do_submit;
    uint32_t syncpt;
    uint32_t syncpt_incr;
    uint32_t target_syncpt_val;
    int inflight_counted;
    uint8_t *entries_buf;
    size_t entries_bytes;
} NvGpfifoSubmitPlan;

static uint32_t nv_prepare_gpfifo_submit_locked(
    HleNvFile *f,
    uint8_t *buf,
    size_t sz,
    const HleIpcBuf *xin_buf,
    NvGpfifoSubmitPlan *plan
) {
    memset(plan, 0, sizeof(*plan));
    if (sz < 24u) return HLE_NV_EINVAL;

    uint64_t gpfifo_ptr = rd64(buf, sz, 0u);
    uint32_t num_entries = rd32(buf, sz, 8u);
    uint32_t flags = rd32(buf, sz, 12u);
    uint32_t fence_val_in = rd32(buf, sz, 20u);

    if ((flags & 0x01u) && (flags & 0x100u)) return HLE_NV_EINVAL;
    if (num_entries > HLE_NV_MAX_SUBMIT_ENTS) return HLE_NV_EINVAL;
    if (f->syncpt == 0u) f->syncpt = nv_alloc_syncpt_locked();
    if (f->bound_as_fd != 0u) g_nv_active_as_fd = f->bound_as_fd;

    plan->syncpt = f->syncpt;
    uint32_t incr = 0u;
    if (flags & 0x02u) incr += 2u;
    if (flags & 0x100u) incr += fence_val_in;
    plan->syncpt_incr = incr;

    size_t entries_bytes = (size_t)num_entries * 8u;
    if (entries_bytes > 0u) {
        if (xin_buf) {
            if (xin_buf->size < (uint64_t)entries_bytes) return HLE_NV_ESIZE;
            uint8_t *eb = (uint8_t *)malloc(entries_bytes);
            if (!eb) return HLE_NV_ENOMEM;
            if (hle_ipc_buf_read(xin_buf, eb, entries_bytes) < entries_bytes) {
                free(eb);
                return HLE_NV_EINVAL;
            }
            plan->entries_buf = eb;
            plan->entries_bytes = entries_bytes;
        } else if (sz >= 24u + entries_bytes) {
            size_t rem = sz - entries_bytes;
            size_t hdr_off = (rem == 56u) ? 56u : 24u;
            uint8_t *eb = (uint8_t *)malloc(entries_bytes);
            if (!eb) return HLE_NV_ENOMEM;
            memcpy(eb, buf + hdr_off, entries_bytes);
            plan->entries_buf = eb;
            plan->entries_bytes = entries_bytes;
        } else if (gpfifo_ptr != 0ULL && hle_internal_guest_range_ok(gpfifo_ptr, (uint64_t)entries_bytes)) {
            uint8_t *eb = (uint8_t *)malloc(entries_bytes);
            if (!eb) return HLE_NV_ENOMEM;
            memcpy(eb, hle_internal_guest_base() + gpfifo_ptr, entries_bytes);
            plan->entries_buf = eb;
            plan->entries_bytes = entries_bytes;
        }
        if (plan->entries_buf) {
            plan->do_submit = 1;
        }
    }

    if (plan->syncpt < HLE_NV_SYNCPT_MAX) {
        g_nv_syncpt_max[plan->syncpt] += plan->syncpt_incr;
        plan->target_syncpt_val = g_nv_syncpt_max[plan->syncpt];
    }
    if (plan->do_submit) {
        g_nv_inflight_submits++;
        plan->inflight_counted = 1;
    }

    wr32(buf, sz, 12u, 0u);
    wr32(buf, sz, 16u, plan->syncpt);
    wr32(buf, sz, 20u, plan->target_syncpt_val);
    return HLE_NV_OK;
}

static uint32_t nv_ioctl_gpu_locked(
    HleNvFile *f,
    uint32_t nr,
    uint8_t *buf,
    size_t sz,
    const HleIpcBuf *xin_buf,
    NvGpfifoSubmitPlan *plan
) {
    switch (nr) {
    case 0x08u: /* SUBMIT_GPFIFO */
    case 0x1Bu: /* SUBMIT_GPFIFO_EX / KICKOFF_PB */
    case 0x1Cu: /* SUBMIT_GPFIFO_EX retry */
        return nv_prepare_gpfifo_submit_locked(f, buf, sz, xin_buf, plan);
    case 0x09u: /* ALLOC_OBJ_CTX */
        wr64(buf, sz, 8u, (uint64_t)rd32(buf, sz, 0u));
        return HLE_NV_OK;
    case 0x16u: /* GET_ERROR_NOTIFIER */
        memset(buf, 0, sz);
        return HLE_NV_OK;
    case 0x18u: /* ALLOC_GPFIFO_EX */
    case 0x1Au: /* ALLOC_GPFIFO_EX2 */
        f->gpfifo_entries = rd32(buf, sz, 0u);
        if (f->syncpt == 0u) f->syncpt = nv_alloc_syncpt_locked();
        if (sz >= 20u) {
            wr32(buf, sz, 12u, f->syncpt);
            wr32(buf, sz, 16u, g_nv_syncpt_vals[f->syncpt]);
        }
        return HLE_NV_OK;
    default:
        return HLE_NV_OK;
    }
}

static uint32_t nv_handle_open(HleCmifCtx *ctx, int32_t *out_fd) {
    *out_fd = -1;
    const HleIpcBuf *ib = nv_pick_buf(ctx->a_bufs, ctx->na, ctx->x_bufs, ctx->nx, 0u);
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

    HleNvAsRange *new_ranges = NULL;
    HleNvAsMap *new_maps = NULL;
    if (dev == NVDEV_AS_GPU) {
        new_ranges = (HleNvAsRange *)calloc(HLE_NV_MAX_RANGES, sizeof(HleNvAsRange));
        new_maps = (HleNvAsMap *)calloc(HLE_NV_MAX_RANGES, sizeof(HleNvAsMap));
        if (!new_ranges || !new_maps) {
            free(new_ranges);
            free(new_maps);
            return HLE_NV_ENOMEM;
        }
    }

    pthread_mutex_lock(&g_nv_mtx);
    uint32_t fd = 0u;
    for (size_t i = 0; i < HLE_NV_MAX_FDS; i++) {
        if (!g_nv_files[i].active) {
            fd = g_nv_next_fd++;
            if (g_nv_next_fd == 0u) g_nv_next_fd = 1u;
            memset(&g_nv_files[i], 0, sizeof(g_nv_files[i]));
            g_nv_files[i].active = 1;
            g_nv_files[i].fd = fd;
            g_nv_files[i].dev = dev;
            g_nv_files[i].big_page = HLE_NV_DEFAULT_BIG_PAGE;
            g_nv_files[i].va_start = HLE_NV_DEFAULT_VA_START;
            g_nv_files[i].va_split = HLE_NV_DEFAULT_VA_SPLIT;
            g_nv_files[i].va_limit = HLE_NV_DEFAULT_VA_LIMIT;
            g_nv_files[i].as_ranges = new_ranges;
            g_nv_files[i].as_ranges_hi = 0u;
            g_nv_files[i].as_maps = new_maps;
            g_nv_files[i].as_maps_hi = 0u;
            g_nv_files[i].as_gen = (dev == NVDEV_AS_GPU) ? 1ULL : 0ULL;
            if (dev == NVDEV_AS_GPU && g_nv_active_as_fd == 0u) {
                g_nv_active_as_fd = fd;
            }
            new_ranges = NULL;
            new_maps = NULL;
            break;
        }
    }
    pthread_mutex_unlock(&g_nv_mtx);
    free(new_ranges);
    free(new_maps);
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

    const HleIpcBuf *in_buf = nv_pick_buf(ctx->a_bufs, ctx->na, ctx->x_bufs, ctx->nx, 0u);
    const HleIpcBuf *out_buf = nv_pick_buf(ctx->b_bufs, ctx->nb, ctx->c_bufs, ctx->nc, 0u);
    const HleIpcBuf *xin_buf = NULL;
    if (ctx->cmd_id == 11u) {
        xin_buf = nv_pick_buf(ctx->a_bufs, ctx->na, ctx->x_bufs, ctx->nx, 1u);
        if (!xin_buf && ctx->na == 1u && nv_buf_valid(&ctx->a_bufs[0]) &&
            ctx->nx > 0u && nv_buf_valid(&ctx->x_bufs[0])) {
            xin_buf = &ctx->x_bufs[0];
        }
    }
    const HleIpcBuf *xout_buf = NULL;
    if (ctx->cmd_id == 12u) {
        xout_buf = nv_pick_buf(ctx->b_bufs, ctx->nb, ctx->c_bufs, ctx->nc, 1u);
        if (!xout_buf && ctx->nb == 1u && nv_buf_valid(&ctx->b_bufs[0]) &&
            ctx->nc > 0u && nv_buf_valid(&ctx->c_bufs[0])) {
            xout_buf = &ctx->c_bufs[0];
        }
    }

    if ((dir & 1u) && (!in_buf || in_buf->size < size)) return HLE_NV_ESIZE;
    if ((dir & 2u) && (!out_buf || out_buf->size < size)) return HLE_NV_ESIZE;

    uint8_t stack_scratch[4096];
    uint8_t *heap_scratch = NULL;
    uint8_t *scratch = stack_scratch;
    if (size > sizeof(stack_scratch)) {
        heap_scratch = (uint8_t *)calloc(1u, size);
        if (!heap_scratch) return HLE_NV_ENOMEM;
        scratch = heap_scratch;
    } else if (size > 0u) {
        memset(scratch, 0, size);
    }

    if ((dir & 1u) && size > 0u) {
        (void)hle_ipc_buf_read(in_buf, scratch, size);
    }

    uint32_t err = HLE_NV_NOT_IMPL;
    HleNvDevType dev = NVDEV_OTHER;
    uint32_t signal_kh = 0u;
    NvGpfifoSubmitPlan submit_plan;
    memset(&submit_plan, 0, sizeof(submit_plan));

    pthread_mutex_lock(&g_nv_mtx);
    size_t fidx = 0u;
    HleNvFile *f = nv_find_file_locked(fd, &fidx);
    int found = (f != NULL);
    if (f) {
        dev = f->dev;
        if (dev == NVDEV_NVMAP && grp == 0x01u) {
            err = nv_ioctl_nvmap_locked(nr, scratch, size);
        } else if (dev == NVDEV_CTRL && grp == 0x00u) {
            err = nv_ioctl_ctrl_locked(fd, nr, scratch, size, &signal_kh);
        } else if (dev == NVDEV_AS_GPU && grp == 0x41u) {
            err = nv_ioctl_as_gpu_locked(fidx, f, nr, scratch, size, xout_buf);
        } else if (dev == NVDEV_GPU && grp == 0x48u) {
            err = nv_ioctl_gpu_locked(f, nr, scratch, size, xin_buf, &submit_plan);
        } else if (dev == NVDEV_GPU && grp == 0x47u && nr == 0x14u) {
            f->user_data = rd64(scratch, size, 0u);
            err = HLE_NV_OK;
        } else if (dev != NVDEV_CTRL_GPU) {
            err = HLE_NV_OK;
        }
    }
    pthread_mutex_unlock(&g_nv_mtx);

    if (submit_plan.do_submit && submit_plan.entries_buf && submit_plan.entries_bytes > 0u) {
        int grc = hle_internal_gpu_submit(submit_plan.entries_buf, submit_plan.entries_bytes);
        if (grc != 0 && hle_internal_ipc_trace()) {
            fprintf(stderr, "[NVDRV] GPFIFO submit rc=%d entries=%zu\n",
                    grc, submit_plan.entries_bytes / 8u);
        }
    }
    free(submit_plan.entries_buf);

    if ((submit_plan.syncpt_incr > 0u && submit_plan.syncpt < HLE_NV_SYNCPT_MAX) ||
        submit_plan.inflight_counted) {
        pthread_mutex_lock(&g_nv_mtx);
        if (submit_plan.syncpt_incr > 0u && submit_plan.syncpt < HLE_NV_SYNCPT_MAX) {
            if ((int32_t)(submit_plan.target_syncpt_val - g_nv_syncpt_vals[submit_plan.syncpt]) > 0) {
                g_nv_syncpt_vals[submit_plan.syncpt] = submit_plan.target_syncpt_val;
            }
        }
        if (submit_plan.inflight_counted && g_nv_inflight_submits > 0u) {
            g_nv_inflight_submits--;
        }
        pthread_cond_broadcast(&g_nv_submit_cv);
        pthread_mutex_unlock(&g_nv_mtx);
    }

    if (signal_kh != 0u) {
        nv_signal_kernel_event(signal_kh);
    }

    if (found && dev == NVDEV_CTRL_GPU && grp == 0x47u) {
        err = nv_ioctl_ctrl_gpu(nr, scratch, size, xout_buf);
    }

    if ((dir & 2u) && size > 0u && out_buf) {
        (void)hle_ipc_buf_write(out_buf, scratch, size);
    }
    if (err != HLE_NV_OK && err != HLE_NV_ETIMEDOUT && err != HLE_NV_ENOENT_CFG &&
        (dev == NVDEV_NVMAP || dev == NVDEV_AS_GPU || dev == NVDEV_GPU)) {
        uint32_t log_idx = 0u;
        size_t active_maps = 0u, active_ranges = 0u;
        int do_log = 0;
        pthread_mutex_lock(&g_nv_mtx);
        if (g_nv_err_logs < 32u) {
            log_idx = ++g_nv_err_logs;
            do_log = 1;
            if (dev == NVDEV_AS_GPU) {
                const HleNvFile *ef = nv_find_file_locked(fd, NULL);
                if (ef && ef->as_maps) {
                    for (size_t i = 0; i < ef->as_maps_hi; i++) {
                        if (ef->as_maps[i].active) active_maps++;
                    }
                }
                if (ef && ef->as_ranges) {
                    for (size_t i = 0; i < ef->as_ranges_hi; i++) {
                        if (ef->as_ranges[i].active) active_ranges++;
                    }
                }
            }
        }
        pthread_mutex_unlock(&g_nv_mtx);
        if (do_log) {
            if (dev == NVDEV_AS_GPU) {
                fprintf(stderr, "[NVDRV_ERR]#%u dev=%d nr=0x%x err=%u sz=%zu maps=%zu ranges=%zu\n",
                        log_idx, (int)dev, nr, err, (size_t)size, active_maps, active_ranges);
            } else {
                fprintf(stderr, "[NVDRV_ERR]#%u dev=%d nr=0x%x err=%u sz=%zu\n",
                        log_idx, (int)dev, nr, err, (size_t)size);
            }
            fflush(stderr);
        }
    }
    if (hle_internal_ipc_trace()) {
        fprintf(stderr, "[NVDRV] cmd=%u fd=%u ioctl=0x%08x dev=%d err=0x%x\n",
                ctx->cmd_id, fd, ioctl_cmd, (int)dev, err);
    }
    free(heap_scratch);
    return err;
}

static uint32_t nv_handle_query_event(HleCmifCtx *ctx, uint32_t *out_handle) {
    *out_handle = 0u;
    uint32_t fd = 0u, event_id = 0u;
    if (ctx->off + 24u > ctx->tls_len) return HLE_NV_EINVAL;
    memcpy(&fd, ctx->tls_buf + ctx->off + 16u, 4);
    memcpy(&event_id, ctx->tls_buf + ctx->off + 20u, 4);

    pthread_mutex_lock(&g_nv_mtx);
    if (!nv_find_file_locked(fd, NULL)) {
        pthread_mutex_unlock(&g_nv_mtx);
        return HLE_NV_EINVAL;
    }
    for (size_t i = 0; i < HLE_NV_MAX_EVENTS; i++) {
        if (g_nv_events[i].active && g_nv_events[i].fd == fd && g_nv_events[i].event_id == event_id) {
            *out_handle = g_nv_events[i].read_h;
            pthread_mutex_unlock(&g_nv_mtx);
            return HLE_NV_OK;
        }
    }
    pthread_mutex_unlock(&g_nv_mtx);

    uint64_t regs[8];
    memset(regs, 0, sizeof(regs));
    if (hle_svc_dispatch(HLE_SVC_CREATE_EVENT, regs) != 0ULL) {
        *out_handle = HLE_HANDLE_VI_VSYNC_EVENT;
        return HLE_NV_OK;
    }
    uint32_t wh = (uint32_t)regs[1];
    uint32_t rh = (uint32_t)regs[2];

    uint32_t close_wh = 0u, close_rh = 0u;
    pthread_mutex_lock(&g_nv_mtx);
    if (!nv_find_file_locked(fd, NULL)) {
        close_wh = wh;
        close_rh = rh;
        pthread_mutex_unlock(&g_nv_mtx);
        nv_close_kernel_handle(close_rh);
        nv_close_kernel_handle(close_wh);
        return HLE_NV_EINVAL;
    }
    for (size_t i = 0; i < HLE_NV_MAX_EVENTS; i++) {
        if (g_nv_events[i].active && g_nv_events[i].fd == fd && g_nv_events[i].event_id == event_id) {
            *out_handle = g_nv_events[i].read_h;
            close_wh = wh;
            close_rh = rh;
            pthread_mutex_unlock(&g_nv_mtx);
            nv_close_kernel_handle(close_rh);
            nv_close_kernel_handle(close_wh);
            return HLE_NV_OK;
        }
    }
    int stored = 0;
    for (size_t i = 0; i < HLE_NV_MAX_EVENTS; i++) {
        if (!g_nv_events[i].active) {
            g_nv_events[i].active = 1;
            g_nv_events[i].fd = fd;
            g_nv_events[i].event_id = event_id;
            g_nv_events[i].write_h = wh;
            g_nv_events[i].read_h = rh;
            g_nv_events[i].pending_signal = 0;
            *out_handle = rh;
            stored = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_nv_mtx);

    if (!stored) {
        nv_close_kernel_handle(rh);
        nv_close_kernel_handle(wh);
        *out_handle = HLE_HANDLE_VI_VSYNC_EVENT;
    }
    return HLE_NV_OK;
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
                pthread_mutex_lock(&g_nv_mtx);
                g_nv_inflight_submits++;
                pthread_mutex_unlock(&g_nv_mtx);

                grc = hle_internal_gpu_submit(gb + pb_va, (size_t)pb_sz);

                pthread_mutex_lock(&g_nv_mtx);
                if (g_nv_inflight_submits > 0u) g_nv_inflight_submits--;
                pthread_cond_broadcast(&g_nv_submit_cv);
                pthread_mutex_unlock(&g_nv_mtx);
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

        uint32_t close_handles[HLE_NV_MAX_EVENTS * 2u];
        size_t close_cnt = 0u;

        pthread_mutex_lock(&g_nv_mtx);
        size_t fidx = 0u;
        HleNvFile *f = nv_find_file_locked(fd, &fidx);
        if (f && (f->dev == NVDEV_AS_GPU || f->dev == NVDEV_NVMAP)) {
            nv_wait_inflight_locked();
            f = nv_find_file_locked(fd, &fidx);
        }
        uint32_t err = HLE_NV_OK;
        if (f) {
            if (g_nv_active_as_fd == fd) {
                g_nv_active_as_fd = 0u;
            }
            for (size_t i = 0; i < HLE_NV_MAX_FDS; i++) {
                if (g_nv_files[i].active && g_nv_files[i].bound_as_fd == fd) {
                    g_nv_files[i].bound_as_fd = 0u;
                }
            }
            free(f->as_ranges);
            free(f->as_maps);
            memset(f, 0, sizeof(*f));
            for (size_t i = 0; i < HLE_NV_MAX_EVENTS; i++) {
                if (g_nv_events[i].active && g_nv_events[i].fd == fd) {
                    if (g_nv_events[i].read_h) close_handles[close_cnt++] = g_nv_events[i].read_h;
                    if (g_nv_events[i].write_h) close_handles[close_cnt++] = g_nv_events[i].write_h;
                    memset(&g_nv_events[i], 0, sizeof(g_nv_events[i]));
                }
            }
        } else {
            err = HLE_NV_NOT_IMPL;
        }
        pthread_mutex_unlock(&g_nv_mtx);

        for (size_t i = 0; i < close_cnt; i++) {
            nv_close_kernel_handle(close_handles[i]);
        }

        memcpy(payload, &err, 4);
        *ctx->payload_sz = 4u;
        return 1;
    }

    if (cmd_id == 4u) { /* QueryEvent */
        uint32_t ev_h = 0u;
        uint32_t err = nv_handle_query_event(ctx, &ev_h);
        memcpy(payload, &err, 4);
        *ctx->payload_sz = 4u;
        *ctx->out_copy_handle = ev_h;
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
