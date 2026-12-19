/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef RECOMP_HLE_KERNEL_H
#define RECOMP_HLE_KERNEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <setjmp.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HLE_HID_SHMEM_SIZE          0x40000U
#define HLE_PL_SHMEM_SIZE           0x1100000U
#define HLE_PL_FONT_SIZE            0x1000U
/* Must match GUEST_HEAP_BASE in src/main.c: this is the arena offset that the
   runner actually mprotect()s PROT_READ|PROT_WRITE for the guest heap. */
#define HLE_GUEST_HEAP_BASE         0x1000000000ULL
#define HLE_GUEST_HEAP_MAX_SIZE     (4ULL << 30)
#define HLE_GUEST_STACK_BASE        0x70000000ULL
#define HLE_GUEST_MAIN_STACK_SIZE   (2ULL << 20)
#define HLE_GUEST_STACK_REGION_SIZE (256ULL << 20)
#define HLE_GUEST_HID_BASE          0x50000000ULL
#define HLE_GUEST_USER_EXC_VA       0x6FFDC000ULL
#define HLE_GUEST_USER_EXC_SIZE     0x1000ULL
#define HLE_GUEST_TLS_BASE          0x6FFE0000ULL
#define HLE_GUEST_ASLR_BASE         0x08000000ULL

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
    HLE_SVC_CREATE_THREAD        = 0x08,
    HLE_SVC_START_THREAD         = 0x09,
    HLE_SVC_EXIT_THREAD          = 0x0A,
    HLE_SVC_SLEEP_THREAD                  = 0x0B,
    HLE_SVC_GET_THREAD_PRIORITY           = 0x0C,
    HLE_SVC_SET_THREAD_PRIORITY           = 0x0D,
    HLE_SVC_GET_THREAD_CORE_MASK          = 0x0E,
    HLE_SVC_SET_THREAD_CORE_MASK          = 0x0F,
    HLE_SVC_GET_CURRENT_PROCESSOR_NUMBER  = 0x10,
    HLE_SVC_SIGNAL_EVENT                  = 0x11,
    HLE_SVC_CLEAR_EVENT          = 0x12,
    HLE_SVC_MAP_SHARED_MEMORY    = 0x13,
    HLE_SVC_UNMAP_SHARED_MEMORY  = 0x14,
    HLE_SVC_CREATE_TRANSFER_MEMORY = 0x15,
    HLE_SVC_CLOSE_HANDLE         = 0x16,
    HLE_SVC_RESET_SIGNAL         = 0x17,
    HLE_SVC_WAIT_SYNC            = 0x18,
    HLE_SVC_CANCEL_SYNC          = 0x19,
    HLE_SVC_ARBITRATE_LOCK       = 0x1A,
    HLE_SVC_ARBITRATE_UNLOCK     = 0x1B,
    HLE_SVC_WAIT_PROCESS_WIDE_KEY_ATOMIC = 0x1C,
    HLE_SVC_SIGNAL_PROCESS_WIDE_KEY      = 0x1D,
    HLE_SVC_GET_SYSTEM_TICK      = 0x1E,
    HLE_SVC_CONNECT_NAMED_PORT   = 0x1F,
    HLE_SVC_SEND_SYNC_REQUEST    = 0x21,
    HLE_SVC_SEND_SYNC_REQUEST_USER_BUF = 0x22,
    HLE_SVC_GET_PROCESS_ID       = 0x24,
    HLE_SVC_GET_THREAD_ID        = 0x25,
    HLE_SVC_BREAK                = 0x26,
    HLE_SVC_OUTPUT_DEBUG_STRING  = 0x27,
    HLE_SVC_GET_INFO             = 0x29,
    HLE_SVC_FLUSH_ENTIRE_DATA_CACHE = 0x2A,
    HLE_SVC_FLUSH_DATA_CACHE     = 0x2B,
    HLE_SVC_MAP_PHYSICAL_MEMORY  = 0x2C,
    HLE_SVC_UNMAP_PHYSICAL_MEMORY = 0x2D,
    HLE_SVC_WAIT_FOR_ADDRESS     = 0x34,
    HLE_SVC_SIGNAL_TO_ADDRESS    = 0x35,
    HLE_SVC_SYNCHRONIZE_PREEMPTION_STATE = 0x36,
    HLE_SVC_CREATE_EVENT         = 0x45,
    HLE_SVC_MAP_TRANSFER_MEMORY  = 0x51,
    HLE_SVC_UNMAP_TRANSFER_MEMORY = 0x52
} hle_svc_id_t;

typedef enum {
    HLE_HANDLE_NONE     = 0,
    HLE_HANDLE_SM       = 0x1001,
    HLE_HANDLE_HID      = 0x1002,
    HLE_HANDLE_HID_SHM  = 0x1003,
    HLE_HANDLE_VI       = 0x1004,
    HLE_HANDLE_FSP_SRV  = 0x1005,
    HLE_HANDLE_AUDOUT   = 0x1006,
    HLE_HANDLE_PROCESS  = 0x1007,
    HLE_HANDLE_NVDRV    = 0x1008,
    HLE_HANDLE_OE       = 0x1009,
    HLE_HANDLE_APM      = 0x100A,
    HLE_HANDLE_TIME     = 0x100B,
    HLE_HANDLE_SET      = 0x100C,
    HLE_HANDLE_ACC      = 0x100D,
    HLE_HANDLE_VI_DISPLAY = 0x100E,
    HLE_HANDLE_FS_STORAGE = 0x100F,
    HLE_HANDLE_AUDOUT_DEV = 0x1010,
    HLE_HANDLE_LM         = 0x1011,
    HLE_HANDLE_NIFM       = 0x1012,
    HLE_HANDLE_PL         = 0x1013,
    HLE_HANDLE_AOC        = 0x1014,
    HLE_HANDLE_PCTL       = 0x1015,
    HLE_HANDLE_FRIEND     = 0x1016,
    HLE_HANDLE_BCAT       = 0x1017,
    HLE_HANDLE_PREPO      = 0x1018,
    HLE_HANDLE_HWOPUS     = 0x1019,
    HLE_HANDLE_OE_APP_PROXY    = 0x1020,
    HLE_HANDLE_OE_COMMON_STATE = 0x1021,
    HLE_HANDLE_OE_SELF_CTRL    = 0x1022,
    HLE_HANDLE_OE_WINDOW_CTRL  = 0x1023,
    HLE_HANDLE_OE_AUDIO_CTRL   = 0x1024,
    HLE_HANDLE_OE_DISPLAY_CTRL = 0x1025,
    HLE_HANDLE_OE_PROCESS_WIND = 0x1026,
    HLE_HANDLE_OE_LIB_CREATOR  = 0x1027,
    HLE_HANDLE_OE_APP_FUNCS    = 0x1028,
    HLE_HANDLE_OE_DEBUG_FUNCS  = 0x1029,
    HLE_HANDLE_OE_STORAGE      = 0x102A,
    HLE_HANDLE_OE_EVENT        = 0x102B,
    HLE_HANDLE_APM_SESSION     = 0x102C,
    HLE_HANDLE_TIME_CLOCK      = 0x102D,
    HLE_HANDLE_TIME_TZ         = 0x102E,
    HLE_HANDLE_ACC_PROFILE     = 0x102F,
    HLE_HANDLE_LM_LOGGER       = 0x1030,
    HLE_HANDLE_NIFM_REQ        = 0x1031,
    HLE_HANDLE_OE_SUSPEND_EVENT = 0x1032,
    HLE_HANDLE_OE_GPU_ERR_EVENT = 0x1033,
    HLE_HANDLE_OE_LAUNCH_EVENT  = 0x1034,
    HLE_HANDLE_VI_VSYNC_EVENT   = 0x1035,
    HLE_HANDLE_AUDOUT_EVENT     = 0x1036,
    HLE_HANDLE_OE_LOCK_ACCESSOR = 0x1037,
    HLE_HANDLE_AOC_EVENT        = 0x1038,
    HLE_HANDLE_PCTL_SVC         = 0x1039,
    HLE_HANDLE_TIME_SHM         = 0x103A,
    HLE_HANDLE_TIME_STEADY      = 0x103B,
    HLE_HANDLE_PCTL_EVENT       = 0x103C,
    HLE_HANDLE_SET_SYS          = 0x103D,
    HLE_HANDLE_PSC              = 0x103E,
    HLE_HANDLE_MAIN_THREAD      = 0x103F,
    HLE_HANDLE_ACC_BAAS         = 0x1040,
    HLE_HANDLE_AUDREN           = 0x1041,
    HLE_HANDLE_AUDREN_INST      = 0x1042,
    HLE_HANDLE_VI_BINDER        = 0x1043,
    HLE_HANDLE_VI_SYS_DISPLAY   = 0x1044,
    HLE_HANDLE_VI_MGR_DISPLAY   = 0x1045,
    HLE_HANDLE_VI_BUFFER_EVENT  = 0x1046,
    HLE_HANDLE_AUDREN_EVENT     = 0x1047,
    HLE_HANDLE_OE_STORAGE_ACC   = 0x1048,
    HLE_HANDLE_PL_SHM           = 0x1049,
    HLE_HANDLE_NFP              = 0x104A,
    HLE_HANDLE_NFP_USER         = 0x104B,
    HLE_HANDLE_NFP_EVENT        = 0x104C,
    HLE_HANDLE_MM               = 0x104D,
    HLE_HANDLE_STUB_SVC         = 0x104E,
    HLE_HANDLE_HID_VIB_LIST     = 0x104F,
    HLE_HANDLE_ECTX             = 0x1050,
    HLE_HANDLE_ECTX_REG         = 0x1051
} hle_handle_t;

void hle_kernel_init(uint8_t *guest_base, uint64_t guest_arena_size);
/* Register (or clear with NULL) the jump target that ends the guest main thread on stop. */
void hle_kernel_set_main_exit(jmp_buf *exit_jmp);
void hle_kernel_signal_event(uint32_t handle);
void hle_kernel_set_program_id(uint64_t tid);
void hle_oe_set_docked_mode(bool docked);
uint64_t hle_svc_dispatch(uint32_t svc_id, uint64_t *regs_x0_x7);
uint32_t hle_service_lookup(const char *name);
uint64_t hle_get_current_tls_va(void);
uint8_t *hle_get_hid_shared_mem(void);
uint32_t hle_pl_get_font_size(void);

/* Minimal HidSharedMemory (0x40000) writer: npad[8] Handheld common + SixAxis state. */
void hle_hid_write_buttons(uint64_t buttons, int32_t lx, int32_t ly, int32_t rx, int32_t ry);
void hle_hid_write_sixaxis(
    const float gyro_tps[3],
    const float accel_g[3],
    uint64_t timestamp_ns,
    bool connected
);

/* Parse a Horizon CMIF SFCI request in tls_buf and serialize an SFCO response. */
int hle_ipc_handle_cmif(uint32_t handle, uint8_t *tls_buf, size_t tls_len);

/* RomFS & SaveData host file bridge (rejects '..' traversal). */
void hle_fs_set_romfs_root(const char *root_dir);
void hle_fs_set_save_root(const char *save_dir);
int64_t hle_fs_read_file(const char *rel_path, void *dst, uint64_t offset, size_t size);
int hle_fs_flush_all(void);

/* Host-internal thread runtime hooks for guest svcCreateThread / svcStartThread. */
typedef uint64_t (*hle_guest_fn_t)(const void *api, uint64_t *caller_x, uint64_t sp);
typedef hle_guest_fn_t (*hle_lookup_fn_t)(uint64_t pc);
void hle_set_thread_runtime(hle_lookup_fn_t lookup_fn, const void *host_api);
void hle_threads_shutdown(void);

/* Host GPU command/present hooks for nvdrv/vi CMIF IPC + guest range check. */
int hle_is_guest_range_mapped(uint64_t addr, uint64_t len);
int hle_nvdrv_resolve_gpu_va(uint64_t gpu_va, uint64_t *out_cpu_va, uint64_t *out_avail_bytes);
int hle_nvdrv_find_gpu_va(uint32_t nvmap_handle, uint64_t offset, uint64_t *out_gpu_va);
int hle_nvdrv_has_as_mappings(void);
int hle_vi_get_last_queued_frame(
    uint32_t *out_slot,
    uint32_t *out_nvmap_handle,
    uint32_t *out_offset,
    uint32_t *out_width,
    uint32_t *out_height,
    uint32_t *out_stride,
    uint32_t *out_format,
    uint64_t *out_cpu_va
);
typedef int (*hle_gpu_submit_fn_t)(const void *cmd_buf, size_t cmd_size);
typedef int (*hle_gpu_present_fn_t)(uint32_t swapchain_idx);
void hle_set_gpu_hooks(hle_gpu_submit_fn_t submit_fn, hle_gpu_present_fn_t present_fn);

#ifdef __cplusplus
}
#endif

#endif
