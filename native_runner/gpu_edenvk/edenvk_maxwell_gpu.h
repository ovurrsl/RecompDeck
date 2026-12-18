// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef RECOMPDECK_EDENVK_MAXWELL_GPU_H
#define RECOMPDECK_EDENVK_MAXWELL_GPU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gpu_edenvk.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EdenVkMaxwellGpu EdenVkMaxwellGpu;
typedef bool (*EdenVkGuestRangeOkFn)(uint64_t addr, uint64_t len);
typedef bool (*EdenVkGmmuResolveFn)(
    void *user_data,
    uint64_t gpu_va,
    uint64_t len,
    uint64_t *out_guest_va
);

EdenVkMaxwellGpu *edenvk_maxwell_gpu_create(
    EdenVkContext *vk_ctx,
    uint8_t *guest_base,
    uint64_t guest_arena_size,
    EdenVkGuestRangeOkFn range_ok
);
void edenvk_set_gmmu_resolver(
    EdenVkMaxwellGpu *gpu,
    EdenVkGmmuResolveFn fn,
    void *user_data
);
void edenvk_maxwell_gpu_destroy(EdenVkMaxwellGpu *gpu);
int edenvk_maxwell_gpu_submit(EdenVkMaxwellGpu *gpu, const void *cmd_buf, size_t cmd_size);
int edenvk_maxwell_gpu_submit_gpfifo(
    EdenVkMaxwellGpu *gpu,
    const uint64_t *entries,
    size_t entry_count
);
int edenvk_maxwell_gpu_present(EdenVkMaxwellGpu *gpu, uint32_t swapchain_idx);
int edenvk_maxwell_gpu_present_buffer(
    EdenVkMaxwellGpu *gpu,
    uint64_t buf_gpu_va,
    uint32_t width,
    uint32_t height,
    uint32_t stride,
    uint32_t format
);
void edenvk_maxwell_gpu_set_present_crop(
    EdenVkMaxwellGpu *gpu,
    int32_t left,
    int32_t top,
    int32_t right,
    int32_t bottom
);

/* Self-test: translates Maxwell VertexB + Fragment shaders to SPIR-V and executes
   a real indexed/array triangle draw pass on AMD RADV Vulkan with RGBA8 readback. */
int edenvk_run_maxwell_draw_selftest(EdenVkContext *vk_ctx);

/* 3D Self-test: verifies UBO binding (LDC), D32_SFLOAT depth test/write, multi-draw LOAD
   render pass preservation, and U16 indexed drawing (DRAW_ELEMENTS) on AMD RADV. */
int edenvk_run_maxwell_3d_selftest(EdenVkContext *vk_ctx);

/* Texture + Blend + Cull Self-test: verifies TIC/TSC texture pool upload, TEXS 2D sampling,
   alpha blending, and back-face culling on AMD RADV. */
int edenvk_run_maxwell_tex_selftest(EdenVkContext *vk_ctx);

/* Compute QMD Upload Self-test: verifies 0xB1C0 Inline-To-Memory QMD upload and 0x00AF launch
   preserve dma_generation and cached textures without triggering texture re-upload. */
int edenvk_test_compute_qmd_upload_preserves_tex_cache(EdenVkContext *vk_ctx);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_EDENVK_MAXWELL_GPU_H */
