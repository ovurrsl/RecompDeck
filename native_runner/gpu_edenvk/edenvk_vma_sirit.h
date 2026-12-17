// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_EDENVK_VMA_SIRIT_H
#define RECOMPDECK_EDENVK_VMA_SIRIT_H

#include "gpu_edenvk.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Self-test: allocates a storage buffer with VMA, emits a SPIR-V compute
   shader via Sirit, dispatches it on the Vulkan RADV queue, and verifies results. */
int edenvk_run_vma_sirit_compute_selftest(EdenVkContext *vk_ctx);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_EDENVK_VMA_SIRIT_H */
