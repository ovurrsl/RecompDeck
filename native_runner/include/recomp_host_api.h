// SPDX-License-Identifier: MIT
#ifndef RECOMP_HOST_API_H
#define RECOMP_HOST_API_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RECOMP_HOST_ABI_VERSION_1 1u
#define RECOMP_MODULE_ENTRY_SYMBOL "recomp_module_entry"

typedef struct RecompHostAPI_v1 {
    uint32_t abi_version;
    uint32_t struct_size;

    /* Non-zero guest virtual memory arena (avoids vm.mmap_min_addr=0 / sudo) */
    uint8_t *guest_base;
    uint64_t guest_arena_size;

    /* ARM64 memory barrier & cache maintenance hooks */
    void (*mem_barrier_dmb)(void);
    void (*mem_barrier_dsb)(void);
    void (*mem_barrier_isb)(void);

    /* Horizon OS SVC & HLE dispatchers */
    uint64_t (*svc_dispatch)(uint32_t svc_id, uint64_t *regs_x0_x7);
    void (*hle_log)(int level, const char *tag, const char *msg);

    /* RADV Vulkan / NVN command buffer submission */
    int (*nvn_submit_commands)(const void *cmd_buf, size_t cmd_size);
    int (*nvn_present_frame)(uint32_t swapchain_idx);

    /* Safe save-data flush (fsync) */
    int (*flush_saves)(void);

    /* Crash-forensics register snapshot (trailing v1-compatible extension;
       guests built against older headers simply never read this slot, and
       `struct_size` lets the runner report the larger size). recompiled code
       calls it on indirect branches with the full X0-X30 register file;
       sp/pc == 0 means "keep the previously snapshotted value". */
    void (*snapshot_regs)(const uint64_t *x0_x30, uint64_t sp, uint64_t pc);

    /* Per-thread guest TLS (TPIDRRO_EL0) VA accessor (trailing v1-compatible
       extension; callers guard with struct_size and fall back to 0x6FFE0000). */
    uint64_t (*get_tpidrro_el0)(void);
} RecompHostAPI_v1;

/*
 * Every compiled game (libgame.so) MUST export this single entry symbol.
 * libgame.so MUST NOT link directly against SDL3, libvulkan, or runner globals.
 */
typedef int (*recomp_module_entry_fn)(const RecompHostAPI_v1 *api);

#ifdef __cplusplus
}
#endif

#endif /* RECOMP_HOST_API_H */
