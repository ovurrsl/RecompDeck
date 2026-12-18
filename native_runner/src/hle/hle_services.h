/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef RECOMP_HLE_SERVICES_H
#define RECOMP_HLE_SERVICES_H

#include "hle_kernel.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HLE_IPC_MAX_PAYLOAD 256u
#define HLE_IPC_MAX_BUFS    8u

#define HLE_DEFAULT_USER_UID_LO 0x5245434F4D50444BULL
#define HLE_DEFAULT_USER_UID_HI 0x0000000000000001ULL

#define HLE_FS_DYN_HANDLE_MIN 0x5000u
#define HLE_FS_DYN_HANDLE_MAX 0x5FFFu

typedef struct {
    uint64_t addr;
    uint64_t size;
} HleIpcBuf;

typedef struct {
    uint32_t handle;
    uint32_t cmd_id;
    const uint8_t *tls_buf;
    size_t off;
    size_t raw_end;
    size_t tls_len;
    HleIpcBuf x_bufs[HLE_IPC_MAX_BUFS];
    uint32_t nx;
    HleIpcBuf a_bufs[HLE_IPC_MAX_BUFS];
    uint32_t na;
    HleIpcBuf b_bufs[HLE_IPC_MAX_BUFS];
    uint32_t nb;
    HleIpcBuf c_bufs[HLE_IPC_MAX_BUFS];
    uint32_t nc;
    uint32_t *out_handle;
    uint32_t *out_copy_handle;
    uint32_t *out_result;
    uint8_t *payload;
    size_t *payload_sz;
} HleCmifCtx;

/* Safe guest IPC buffer transfer helpers implemented in hle_kernel.c. */
size_t hle_ipc_buf_read(const HleIpcBuf *b, void *dst, size_t max_len);
size_t hle_ipc_buf_write(const HleIpcBuf *b, const void *src, size_t len);

/* Internal bridge helpers implemented in hle_kernel.c (zero lock nesting). */
uint8_t *hle_internal_guest_base(void);
int hle_internal_guest_range_ok(uint64_t addr, uint64_t len);
int hle_internal_ipc_trace(void);
int hle_internal_oe_pop_msg(uint32_t *out_msg);
void hle_internal_oe_push_msg(uint32_t msg);
int hle_internal_oe_get_operation_mode(void);
int hle_internal_oe_get_performance_mode(void);
int hle_internal_gpu_submit(const void *buf, size_t sz);
int hle_internal_gpu_present(uint32_t idx);
const uint8_t *hle_internal_time_source_uuid(void);
int hle_internal_is_static_window(uint64_t addr, uint64_t len);

/* Dynamic guest ASLR/shared/physical memory tracker (hle_mem.c). */
void hle_mem_reset(uint8_t *guest_base, uint64_t arena_size);
int hle_mem_is_mapped(uint64_t addr, uint64_t len);
int hle_mem_query(uint64_t addr, uint64_t *out_size, uint32_t *out_state, uint32_t *out_perm, uint64_t *next_base_out);
uint64_t hle_mem_map_shared(uint32_t shm_h, uint64_t dst_va, uint64_t size, uint32_t perm);
uint64_t hle_mem_unmap_shared(uint32_t shm_h, uint64_t dst_va, uint64_t size);
uint64_t hle_mem_map_physical(uint64_t dst_va, uint64_t size);
uint64_t hle_mem_unmap_physical(uint64_t dst_va, uint64_t size);
uint64_t hle_mem_get_hid_mapped_va(void);

/* Modular service-family dispatchers (return 1 if handle matched, 0 otherwise). */
int hle_svc_am_dispatch(HleCmifCtx *ctx);
int hle_svc_fs_dispatch(HleCmifCtx *ctx);
int hle_svc_sys_dispatch(HleCmifCtx *ctx);
int hle_svc_vi_dispatch(HleCmifCtx *ctx);
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx);
int hle_svc_media_dispatch(HleCmifCtx *ctx);

/* Reset per-session state on hle_kernel_init. */
void hle_svc_am_reset(void);
void hle_fs_reset_state(void);
int hle_fs_close_handle(uint32_t handle);
void hle_vi_reset(void);
void hle_nvdrv_reset(void);

#ifdef __cplusplus
}
#endif

#endif /* RECOMP_HLE_SERVICES_H */
