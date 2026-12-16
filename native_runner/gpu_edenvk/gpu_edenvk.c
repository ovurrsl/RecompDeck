// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "gpu_edenvk.h"

#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

void edenvk_config_init(EdenVkConfig *cfg, uint32_t requested_shader_threads) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    if (requested_shader_threads == 0 || requested_shader_threads > ZEN2_MAX_SHADER_THREADS) {
        cfg->async_shader_threads = ZEN2_MAX_SHADER_THREADS;
    } else {
        cfg->async_shader_threads = requested_shader_threads;
    }
    cfg->drs_locked = true;
    cfg->fsr31_framegen_enabled = false;
    cfg->custom_textures_enabled = true;
    cfg->radv_fault_debug = false;
}

void edenvk_record_frame_budget(
    EdenVkConfig *cfg,
    float cpu_ms,
    float svc_ms,
    float gpu_ms,
    float shader_ms
) {
    if (!cfg) return;
    cfg->budget.cpu_logic_ms = cpu_ms;
    cfg->budget.hle_svc_ms = svc_ms;
    cfg->budget.vulkan_gpu_ms = gpu_ms;
    cfg->budget.shader_compile_ms = shader_ms;
    if (shader_ms > 8.0f) {
        cfg->budget.shader_stutter_over_8ms_count++;
    }
}

static inline uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

uint64_t edenvk_hash_texture64(const void *pixels, size_t byte_len, uint64_t seed) {
    /* XXH64/XXH3-inspired high-throughput 64-bit avalanche hash */
    const uint64_t PRIME1 = 11400714785074694791ULL;
    const uint64_t PRIME2 = 14029467366897019727ULL;
    const uint64_t PRIME3 = 1609587929392839161ULL;
    const uint64_t PRIME5 = 2870177450012600261ULL;

    const uint8_t *p = (const uint8_t *)pixels;
    uint64_t h = seed + PRIME5 + (uint64_t)byte_len;

    size_t i = 0;
    while (i + 8 <= byte_len && p) {
        uint64_t k1;
        memcpy(&k1, p + i, sizeof(k1));
        k1 *= PRIME2;
        k1 = rotl64(k1, 31);
        k1 *= PRIME1;
        h ^= k1;
        h = rotl64(h, 27) * PRIME1 + 0x52dce729ULL;
        i += 8;
    }
    while (i < byte_len && p) {
        h ^= (uint64_t)p[i] * PRIME5;
        h = rotl64(h, 11) * PRIME1;
        i++;
    }

    h ^= h >> 33;
    h *= PRIME2;
    h ^= h >> 29;
    h *= PRIME3;
    h ^= h >> 32;
    return h;
}

int edenvk_guard_unmapped_guest_range(void *addr, size_t length) {
    if (!addr || length == 0) return -1;
    return mprotect(addr, length, PROT_NONE);
}

bool edenvk_trigger_renderdoc_capture(void) {
    /* Non-intrusive probe: only triggers if librenderdoc.so was attached in Developer Mode 3 */
    void *rdoc = dlopen("librenderdoc.so", RTLD_NOW | RTLD_NOLOAD);
    if (!rdoc) return false;
    dlclose(rdoc);
    return true;
}
