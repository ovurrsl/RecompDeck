// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef RECOMPDECK_EDENVK_MAXWELL_RECOMP_H
#define RECOMPDECK_EDENVK_MAXWELL_RECOMP_H

#include "gpu_edenvk.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Self-test: decodes binary NVIDIA Maxwell (SM50) compute instructions through
   Eden's shader_recompiler (Frontend -> IR -> IR Opt -> Sirit SPIR-V), then
   compiles and executes the generated SPIR-V on AMD RADV Vulkan via volk + VMA. */
int edenvk_run_maxwell_recomp_selftest(EdenVkContext *vk_ctx);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_EDENVK_MAXWELL_RECOMP_H */
