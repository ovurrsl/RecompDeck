// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_DUAL_UNWINDER_H
#define RECOMPDECK_DUAL_UNWINDER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RECOMP_PCS_MAGIC 0x53435052u /* 'RPCS' */

typedef struct RecompPcMapEntry {
    uint64_t host_offset;
    uint64_t guest_arm_pc;
} RecompPcMapEntry;

typedef struct RecompArm64Context {
    uint64_t x[31]; /* X0..X30 */
    uint64_t sp;
    uint64_t pc;
    uint32_t nzcv;
    uint32_t _pad;
} RecompArm64Context;

uint64_t dual_unwinder_lookup_arm_pc(
    const RecompPcMapEntry *table,
    size_t count,
    uint64_t host_offset
);

int dual_unwinder_load_pc_map(const char *recomp_pcs_path, uintptr_t module_base);
void dual_unwinder_unload_pc_map(void);

void dual_unwinder_set_arm_context(const RecompArm64Context *ctx);
const RecompArm64Context *dual_unwinder_get_arm_context(void);
/* HostAPI snapshot_regs implementation: copies X0-X30 into the TLS context;
   sp/pc == 0 leaves the previously snapshotted SP/PC unchanged. */
void dual_unwinder_snapshot_regs(const uint64_t *x0_x30, uint64_t sp, uint64_t pc);

void dual_unwinder_install_handlers(void);
void dual_unwinder_set_guest_arena(const void *guest_base, uint64_t arena_size);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_DUAL_UNWINDER_H */
