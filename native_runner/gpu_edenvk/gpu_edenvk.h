// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_GPU_EDENVK_H
#define RECOMPDECK_GPU_EDENVK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 4-thread async shader compilation cap on 8-thread Zen 2 CPU to prevent PipeWire audio crackle */
#define ZEN2_MAX_SHADER_THREADS 4u

typedef struct EdenVkFrameBudget {
    float cpu_logic_ms;
    float hle_svc_ms;
    float vulkan_gpu_ms;
    float shader_compile_ms;
    uint32_t shader_stutter_over_8ms_count;
} EdenVkFrameBudget;

typedef struct EdenVkConfig {
    uint32_t async_shader_threads;
    bool drs_locked;             /* Lock internal Dynamic Resolution Scaling to 100% */
    bool fsr31_framegen_enabled; /* Vulkan FSR 3.1 Frame Generation */
    bool custom_textures_enabled;
    bool radv_fault_debug;       /* Mode 3: VK_EXT_device_fault / RADV_DEBUG=hang */
    EdenVkFrameBudget budget;
} EdenVkConfig;

void edenvk_config_init(EdenVkConfig *cfg, uint32_t requested_shader_threads);
void edenvk_record_frame_budget(
    EdenVkConfig *cfg,
    float cpu_ms,
    float svc_ms,
    float gpu_ms,
    float shader_ms
);

/* Fast 64-bit XXH-style texture hash for custom HD / localization font texture replacement */
uint64_t edenvk_hash_texture64(const void *pixels, size_t byte_len, uint64_t seed);

/* Mode 3: Guard unmapped guest pages via mprotect(PROT_NONE) */
int edenvk_guard_unmapped_guest_range(void *addr, size_t length);

/* Mode 3: 1-click RenderDoc single-frame .rdc capture if librenderdoc.so is loaded */
bool edenvk_trigger_renderdoc_capture(void);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_GPU_EDENVK_H */
