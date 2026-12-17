/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define _POSIX_C_SOURCE 200809L
#include "hle_services.h"
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#define HLE_MAX_DYN_MAPS           256
#define HLE_MAX_SINGLE_DYN_BYTES   (512ULL << 20)
#define HLE_MEM_RESULT_INVALID_ADDR 0xF401ULL
#define HLE_MEM_RESULT_INVALID_SIZE 0xCA01ULL
#define HLE_MEM_RESULT_INVALID_STATE 0xF201ULL
#define HLE_MEM_RESULT_OUT_OF_RES   0xCE01ULL

#define HLE_MEM_STATE_SHARED       0x06u
#define HLE_MEM_STATE_NORMAL       0x05u

typedef struct {
    int active;
    int own_mprotect;
    uint64_t base;
    uint64_t size;
    uint32_t state;
    uint32_t perm;
    uint32_t shmem_handle;
} HleDynMap;

/* Lock ordering invariant: never acquire any other HLE mutex while holding g_mem_mtx. */
static pthread_mutex_t g_mem_mtx = PTHREAD_MUTEX_INITIALIZER;
static uint8_t *g_mem_guest_base = NULL;
static uint64_t g_mem_arena_size = 0;
static HleDynMap g_dyn_maps[HLE_MAX_DYN_MAPS];
static uint64_t g_hid_mapped_va = 0;

static void hle_mem_write_sys_ctx(uint8_t *dst, int64_t offset, int64_t tp, const uint8_t uuid[16]) {
    memcpy(dst + 0, &offset, 8);
    memcpy(dst + 8, &tp, 8);
    memcpy(dst + 16, uuid, 16);
}

static void hle_mem_populate_time_shm(uint8_t *shm) {
    memset(shm, 0, 0x1000u);
    uint64_t steady_ns = 3600ULL * 1000000000ULL;
    time_t t = time(NULL);
    int64_t now = (t < 0) ? 1700000000LL : (int64_t)t;
    int64_t offset = now - 3600LL;
    int64_t tp = 3600LL;
    const uint8_t *uuid = hle_internal_time_source_uuid();

    /* 0x000: SteadyClockContext slots 0 & 1 (+0x008, +0x020) */
    memcpy(shm + 0x008u, &steady_ns, 8);
    memcpy(shm + 0x010u, uuid, 16);
    memcpy(shm + 0x020u, &steady_ns, 8);
    memcpy(shm + 0x028u, uuid, 16);

    /* 0x038: Local SystemClockContext slots 0 & 1 (+0x040, +0x060) */
    hle_mem_write_sys_ctx(shm + 0x040u, offset, tp, uuid);
    hle_mem_write_sys_ctx(shm + 0x060u, offset, tp, uuid);

    /* 0x080: Network SystemClockContext slots 0 & 1 (+0x088, +0x0A8) */
    hle_mem_write_sys_ctx(shm + 0x088u, offset, tp, uuid);
    hle_mem_write_sys_ctx(shm + 0x0A8u, offset, tp, uuid);

    /* 0x0D0: ContinuousAdjustmentTimePoint slots 0 & 1 (+0x0D8, +0x110) */
    int64_t mult = 1LL, div_log2 = 0LL;
    memcpy(shm + 0x0E0u, &mult, 8);
    memcpy(shm + 0x0E8u, &div_log2, 8);
    hle_mem_write_sys_ctx(shm + 0x0F0u, offset, tp, uuid);
    memcpy(shm + 0x118u, &mult, 8);
    memcpy(shm + 0x120u, &div_log2, 8);
    hle_mem_write_sys_ctx(shm + 0x128u, offset, tp, uuid);
}

void hle_mem_reset(uint8_t *guest_base, uint64_t arena_size) {
    pthread_mutex_lock(&g_mem_mtx);
    if (g_mem_guest_base != NULL && g_mem_guest_base == guest_base) {
        for (size_t i = 0; i < HLE_MAX_DYN_MAPS; i++) {
            if (g_dyn_maps[i].active && g_dyn_maps[i].own_mprotect) {
                (void)mprotect(g_mem_guest_base + g_dyn_maps[i].base,
                               (size_t)g_dyn_maps[i].size, PROT_NONE);
            }
        }
    }
    memset(g_dyn_maps, 0, sizeof(g_dyn_maps));
    g_mem_guest_base = guest_base;
    g_mem_arena_size = arena_size;
    g_hid_mapped_va = 0;
    pthread_mutex_unlock(&g_mem_mtx);
}

uint64_t hle_mem_get_hid_mapped_va(void) {
    pthread_mutex_lock(&g_mem_mtx);
    uint64_t va = g_hid_mapped_va;
    pthread_mutex_unlock(&g_mem_mtx);
    return va;
}

int hle_mem_is_mapped(uint64_t addr, uint64_t len) {
    if (len == 0) return 1;
    pthread_mutex_lock(&g_mem_mtx);
    int ok = 0;
    for (size_t i = 0; i < HLE_MAX_DYN_MAPS; i++) {
        if (!g_dyn_maps[i].active) continue;
        uint64_t b = g_dyn_maps[i].base, s = g_dyn_maps[i].size;
        if (addr >= b && (addr - b) <= s && len <= s - (addr - b)) {
            ok = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_mem_mtx);
    return ok;
}

int hle_mem_query(uint64_t addr, uint64_t *out_size, uint32_t *out_state, uint32_t *out_perm, uint64_t *next_base_out) {
    uint64_t next_b = 0;
    int found = 0;
    pthread_mutex_lock(&g_mem_mtx);
    for (size_t i = 0; i < HLE_MAX_DYN_MAPS; i++) {
        if (!g_dyn_maps[i].active) continue;
        uint64_t b = g_dyn_maps[i].base, s = g_dyn_maps[i].size;
        if (addr >= b && (addr - b) < s) {
            if (out_size) *out_size = s - (addr - b);
            if (out_state) *out_state = g_dyn_maps[i].state;
            if (out_perm) *out_perm = g_dyn_maps[i].perm;
            found = 1;
            break;
        }
        if (b > addr && (next_b == 0 || b < next_b)) {
            next_b = b;
        }
    }
    pthread_mutex_unlock(&g_mem_mtx);
    if (next_base_out) *next_base_out = next_b;
    return found;
}

static uint64_t hle_mem_map_range(uint32_t shm_h, uint64_t dst_va, uint64_t size, uint32_t state, uint32_t perm) {
    if (size == 0 || (size & 0xFFFULL) != 0 || size > HLE_MAX_SINGLE_DYN_BYTES) {
        return HLE_MEM_RESULT_INVALID_SIZE;
    }
    if ((dst_va & 0xFFFULL) != 0) {
        return HLE_MEM_RESULT_INVALID_ADDR;
    }
    if (shm_h == HLE_HANDLE_TIME_SHM && size < 0x1000ULL) {
        return HLE_MEM_RESULT_INVALID_SIZE;
    }

    int in_static = hle_internal_is_static_window(dst_va, size);
    if (!in_static && dst_va < HLE_GUEST_ASLR_BASE) {
        return HLE_MEM_RESULT_INVALID_ADDR;
    }

    /* Capture prior HID SHM pointer before updating g_hid_mapped_va or locking g_mem_mtx. */
    const uint8_t *hid_src = NULL;
    if (shm_h == HLE_HANDLE_HID_SHM && size >= HLE_HID_SHMEM_SIZE) {
        hid_src = hle_get_hid_shared_mem();
    }

    pthread_mutex_lock(&g_mem_mtx);
    uint8_t *gb = g_mem_guest_base;
    uint64_t arena_sz = g_mem_arena_size;
    if (!gb || dst_va > arena_sz || size > arena_sz - dst_va) {
        pthread_mutex_unlock(&g_mem_mtx);
        return HLE_MEM_RESULT_INVALID_ADDR;
    }

    HleDynMap *free_slot = NULL;
    uint64_t req_end = dst_va + size;
    for (size_t i = 0; i < HLE_MAX_DYN_MAPS; i++) {
        if (!g_dyn_maps[i].active) {
            if (!free_slot) free_slot = &g_dyn_maps[i];
            continue;
        }
        uint64_t sb = g_dyn_maps[i].base;
        uint64_t se = sb + g_dyn_maps[i].size;
        if (dst_va < se && sb < req_end) {
            pthread_mutex_unlock(&g_mem_mtx);
            return HLE_MEM_RESULT_INVALID_STATE;
        }
    }
    if (!free_slot) {
        pthread_mutex_unlock(&g_mem_mtx);
        return HLE_MEM_RESULT_OUT_OF_RES;
    }

    int own_prot = in_static ? 0 : 1;
    if (own_prot && mprotect(gb + dst_va, (size_t)size, PROT_READ | PROT_WRITE) != 0) {
        pthread_mutex_unlock(&g_mem_mtx);
        return HLE_MEM_RESULT_INVALID_ADDR;
    }

    free_slot->active = 1;
    free_slot->own_mprotect = own_prot;
    free_slot->base = dst_va;
    free_slot->size = size;
    free_slot->state = state;
    free_slot->perm = perm;
    free_slot->shmem_handle = shm_h;
    if (shm_h == HLE_HANDLE_HID_SHM && size >= HLE_HID_SHMEM_SIZE) {
        g_hid_mapped_va = dst_va;
    }
    pthread_mutex_unlock(&g_mem_mtx);

    if (shm_h == HLE_HANDLE_TIME_SHM) {
        hle_mem_populate_time_shm(gb + dst_va);
    } else if (shm_h == HLE_HANDLE_HID_SHM && size >= HLE_HID_SHMEM_SIZE) {
        if (hid_src && hid_src != gb + dst_va) {
            memcpy(gb + dst_va, hid_src, HLE_HID_SHMEM_SIZE);
        }
        if (size > HLE_HID_SHMEM_SIZE) {
            memset(gb + dst_va + HLE_HID_SHMEM_SIZE, 0, (size_t)(size - HLE_HID_SHMEM_SIZE));
        }
        hle_hid_write_buttons(0ULL, 0, 0, 0, 0);
    } else {
        memset(gb + dst_va, 0, (size_t)size);
    }
    return 0ULL;
}

static uint64_t hle_mem_unmap_range(uint64_t dst_va, uint64_t size, int check_shm, uint32_t shm_h) {
    if (size == 0 || (size & 0xFFFULL) != 0) {
        return HLE_MEM_RESULT_INVALID_SIZE;
    }
    if ((dst_va & 0xFFFULL) != 0) {
        return HLE_MEM_RESULT_INVALID_ADDR;
    }

    pthread_mutex_lock(&g_mem_mtx);
    uint8_t *gb = g_mem_guest_base;
    int found = 0;
    for (size_t i = 0; i < HLE_MAX_DYN_MAPS; i++) {
        if (!g_dyn_maps[i].active) continue;
        if (g_dyn_maps[i].base == dst_va && g_dyn_maps[i].size == size &&
            (!check_shm || g_dyn_maps[i].shmem_handle == shm_h)) {
            int own_prot = g_dyn_maps[i].own_mprotect;
            memset(&g_dyn_maps[i], 0, sizeof(g_dyn_maps[i]));
            if (g_hid_mapped_va == dst_va) {
                g_hid_mapped_va = 0;
            }
            if (own_prot && gb != NULL) {
                (void)mprotect(gb + dst_va, (size_t)size, PROT_NONE);
            }
            found = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_mem_mtx);
    return found ? 0ULL : HLE_MEM_RESULT_INVALID_STATE;
}

uint64_t hle_mem_map_shared(uint32_t shm_h, uint64_t dst_va, uint64_t size, uint32_t perm) {
    uint32_t eff_perm = (perm != 0u) ? (perm & 0x7u) : 0x3u;
    return hle_mem_map_range(shm_h, dst_va, size, HLE_MEM_STATE_SHARED, eff_perm);
}

uint64_t hle_mem_unmap_shared(uint32_t shm_h, uint64_t dst_va, uint64_t size) {
    return hle_mem_unmap_range(dst_va, size, 1, shm_h);
}

uint64_t hle_mem_map_physical(uint64_t dst_va, uint64_t size) {
    return hle_mem_map_range(0u, dst_va, size, HLE_MEM_STATE_NORMAL, 0x3u);
}

uint64_t hle_mem_unmap_physical(uint64_t dst_va, uint64_t size) {
    return hle_mem_unmap_range(dst_va, size, 0, 0u);
}
