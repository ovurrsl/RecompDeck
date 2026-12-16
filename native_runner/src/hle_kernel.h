/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef RECOMP_HLE_KERNEL_H
#define RECOMP_HLE_KERNEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HLE_HID_SHMEM_SIZE  0x40000U
/* Must match GUEST_HEAP_BASE in src/main.c: this is the arena offset that the
   runner actually mprotect()s PROT_READ|PROT_WRITE for the guest heap. */
#define HLE_GUEST_HEAP_BASE 0x1000000000ULL
#define HLE_GUEST_HID_BASE  0x50000000ULL

typedef enum {
    HLE_SVC_SET_HEAP_SIZE        = 0x01,
    /* Numbers verified against sdk module thunks (bare `svc #N; ret`):
       #2 SetMemoryPermission, #3 SetProcessMemoryPermission, #4 MapMemory,
       #5 UnmapMemory, #6 QueryMemory.  #3 was previously mislabelled
       QUERY_MEMORY, which made nn::ro::ProtectRelro memset through a size
       argument and crash the runner on first real boot. */
    HLE_SVC_SET_MEMORY_PERMISSION         = 0x02,
    HLE_SVC_SET_PROCESS_MEMORY_PERMISSION = 0x03,
    HLE_SVC_MAP_MEMORY                     = 0x04,
    HLE_SVC_UNMAP_MEMORY                   = 0x05,
    HLE_SVC_QUERY_MEMORY                   = 0x06,
    HLE_SVC_EXIT_PROCESS         = 0x07,
    HLE_SVC_EXIT_THREAD          = 0x0A,
    HLE_SVC_SLEEP_THREAD         = 0x0B,
    HLE_SVC_GET_CUR_PROC         = 0x13,
    HLE_SVC_CLOSE_HANDLE         = 0x16,
    HLE_SVC_WAIT_SYNC            = 0x18,
    HLE_SVC_CONNECT_NAMED_PORT   = 0x1F,
    HLE_SVC_SEND_SYNC_REQUEST    = 0x21,
    HLE_SVC_BREAK                = 0x26,
    HLE_SVC_OUTPUT_DEBUG_STRING  = 0x27,
    HLE_SVC_GET_INFO             = 0x29
} hle_svc_id_t;

typedef enum {
    HLE_HANDLE_NONE     = 0,
    HLE_HANDLE_SM       = 0x1001,
    HLE_HANDLE_HID      = 0x1002,
    HLE_HANDLE_HID_SHM  = 0x1003,
    HLE_HANDLE_VI       = 0x1004,
    HLE_HANDLE_FSP_SRV  = 0x1005,
    HLE_HANDLE_AUDOUT   = 0x1006,
    HLE_HANDLE_PROCESS  = 0x1007
} hle_handle_t;

void hle_kernel_init(uint8_t *guest_base, uint64_t guest_arena_size);
uint64_t hle_svc_dispatch(uint32_t svc_id, uint64_t *regs_x0_x7);
uint32_t hle_service_lookup(const char *name);
uint8_t *hle_get_hid_shared_mem(void);

#ifdef __cplusplus
}
#endif

#endif
