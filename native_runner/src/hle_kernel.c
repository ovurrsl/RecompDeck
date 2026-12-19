/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "hle_kernel.h"
#include "hle/hle_services.h"
#include "../deck_hw/deck_input.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef O_BINARY
#define O_BINARY 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

#define HLE_MAX_THREADS            60
#define HLE_MAX_EVENTS             64
#define HLE_MAX_DOMAIN_SESSIONS    32
#define HLE_MAX_DOMAIN_OBJECTS     256
#define HLE_RESULT_TIMED_OUT       0xEA01ULL
#define HLE_RESULT_CANCELLED       0xEC01ULL
#define HLE_RESULT_INVALID_ADDR    0xF401ULL
#define HLE_RESULT_INVALID_STATE   0xF201ULL
#define HLE_RESULT_INVALID_HANDLE  0xE401ULL
#define HLE_RESULT_INVALID_PARAM   0xD201ULL
#define HLE_RESULT_OUT_OF_RESOURCE 0xCE01ULL
#define HLE_WAIT_MASK              0x40000000u

typedef struct {
    int active;
    uint32_t handle;
    uint32_t peer_handle;
    int signaled;
} HleEventSlot;

typedef struct {
    uint32_t obj_id;
    uint32_t target_handle;
} HleDomainObj;

typedef struct {
    int active;
    uint32_t session_handle;
    uint32_t next_obj_id;
    HleDomainObj objs[HLE_MAX_DOMAIN_OBJECTS];
} HleDomainSession;

typedef struct {
    int in_use;
    int started;
    int exited;
    int joined;
    int closed;
    int has_pthread;
    int sync_cancelled;
    uint32_t handle;
    uint32_t thread_id;
    int32_t priority;
    int32_t ideal_core;
    uint64_t affinity_mask;
    int32_t current_core;
    uint64_t entry_pc;
    uint64_t arg;
    uint64_t stack_top;
    uint64_t tls_va;
    hle_guest_fn_t fn;
    pthread_t tid;
    jmp_buf exit_jmp;
} HleThreadSlot;

typedef struct HleWaiterNode {
    uint64_t addr;
    uint32_t self_tag;
    int woken;
    int linked;
    struct HleWaiterNode *prev;
    struct HleWaiterNode *next;
} HleWaiterNode;

static uint8_t *g_hle_guest_base = NULL;
static uint64_t g_hle_arena_size = 0;
static union {
    uint64_t align;
    uint8_t bytes[HLE_HID_SHMEM_SIZE];
} g_hid_shmem_fallback_buf;
#define g_hid_shmem_fallback (g_hid_shmem_fallback_buf.bytes)
static uint64_t g_heap_size = 0;
static uint64_t g_program_id = 0x0100000000001000ULL;
static uint32_t g_next_thread_handle = 0x2001u;
static uint32_t g_next_tmem_handle = 0x3001u;
static uint32_t g_next_dyn_event_handle = 0x4001u;
static int32_t g_main_thread_prio = 44;
static int32_t g_main_ideal_core = -1;
static uint64_t g_main_affinity_mask = 0x7ULL;
static int32_t g_main_current_core = 0;
static int g_oe_docked_mode = 0;
static uint64_t g_alias_gen = 1ULL;

#define HLE_MAX_TMEMS 64
typedef struct {
    int active;
    int mapped;
    uint32_t handle;
    uint64_t src_va;
    uint64_t size;
    uint64_t mapped_dst_va;
} HleTransferMemSlot;
static HleTransferMemSlot g_tmems[HLE_MAX_TMEMS];

#define HLE_MAX_MAPPED_ALIASES 128
typedef struct {
    int active;
    int mapped;
    uint64_t dst;
    uint64_t src;
    uint64_t size;
    uint64_t gen;
} HleMappedAlias;
static HleMappedAlias g_mapped_aliases[HLE_MAX_MAPPED_ALIASES];

static pthread_once_t g_sync_once = PTHREAD_ONCE_INIT;
/* Lock ordering invariant: never acquire g_sched_mtx while holding g_arb_mtx or vice versa;
   never acquire g_mem_mtx, g_sched_mtx, or g_arb_mtx while holding g_hid_write_mtx. */
static pthread_mutex_t g_sched_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_arb_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_ipc_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_hid_write_mtx = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_hid_sampling = 0ULL;
static uint64_t g_hid_sixaxis_sampling = 0ULL;
static uint64_t g_hid_sixaxis_last_ns = 0ULL;
static float g_hid_sixaxis_rot[3] = {0.0f, 0.0f, 0.0f};
static float g_hid_sixaxis_quat[4] = {1.0f, 0.0f, 0.0f, 0.0f}; /* w, x, y, z */
static pthread_cond_t g_wait_cv;
static pthread_cond_t g_arb_cv;
static pthread_cond_t g_vsync_cv;

static HleThreadSlot g_threads[HLE_MAX_THREADS];
static HleEventSlot g_events[HLE_MAX_EVENTS];
static __thread HleThreadSlot *g_cur_thread_slot = NULL;
/* Set only on the thread that runs the guest entry sequence (the guest main thread),
   which has no thread slot. Lets a stop unwind that thread like any other guest thread
   instead of returning a timeout the guest SDK treats as fatal. */
static __thread jmp_buf *g_main_exit_jmp = NULL;
/* Non-zero while the guest main thread can still be inside guest code or a kernel wait. */
static int g_main_guest_active = 0;

void hle_kernel_set_main_exit(jmp_buf *exit_jmp) {
    g_main_exit_jmp = exit_jmp;
    __atomic_store_n(&g_main_guest_active, exit_jmp != NULL ? 1 : 0, __ATOMIC_RELEASE);
}

static int hle_can_leave_guest_thread(void) {
    return g_cur_thread_slot != NULL || g_main_exit_jmp != NULL;
}

static void hle_leave_guest_thread(void) {
    if (g_cur_thread_slot != NULL) {
        longjmp(g_cur_thread_slot->exit_jmp, 1);
    }
    if (g_main_exit_jmp != NULL) {
        jmp_buf *exit_jmp = g_main_exit_jmp;
        g_main_exit_jmp = NULL;
        __atomic_store_n(&g_main_guest_active, 0, __ATOMIC_RELEASE);
        longjmp(*exit_jmp, 1);
    }
}
static hle_lookup_fn_t g_lookup_fn = NULL;
static const void *g_host_api = NULL;
static hle_gpu_submit_fn_t g_gpu_submit_fn = NULL;
static hle_gpu_present_fn_t g_gpu_present_fn = NULL;
static int g_shutting_down = 0;
static int g_vsync_running = 0;
static int g_vsync_stop = 0;
static pthread_t g_vsync_tid;
static int g_main_sync_cancelled = 0;
static int g_ipc_trace = 0;
static HleDomainSession g_domain_sessions[HLE_MAX_DOMAIN_SESSIONS];
#define HLE_OE_MSG_CAP 16u
static uint32_t g_oe_msgs[HLE_OE_MSG_CAP];
static size_t g_oe_msg_head = 0u;
static size_t g_oe_msg_tail = 0u;
static const uint8_t g_time_source_uuid[16] = {
    'r','e','c','o','m','p','d','e','c','k','-','c','l','k','0','1'
};

static HleWaiterNode *g_mtx_wait_head = NULL;
static HleWaiterNode *g_mtx_wait_tail = NULL;
static HleWaiterNode *g_cv_wait_head = NULL;
static HleWaiterNode *g_cv_wait_tail = NULL;
static HleWaiterNode *g_addr_wait_head = NULL;
static HleWaiterNode *g_addr_wait_tail = NULL;

static void hle_sync_init_once(void) {
    pthread_condattr_t attr;
    pthread_condattr_init(&attr);
    pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    pthread_cond_init(&g_wait_cv, &attr);
    pthread_cond_init(&g_arb_cv, &attr);
    pthread_cond_init(&g_vsync_cv, &attr);
    pthread_condattr_destroy(&attr);
}

/* Weak fallback so standalone builds without an updated hle_svc_fs.c link cleanly. */
__attribute__((weak)) int hle_fs_close_handle(uint32_t handle) {
    (void)handle;
    return 0;
}

static HleEventSlot *hle_find_event_slot_locked(uint32_t handle);

static void *hle_vsync_ticker_thread(void *arg) {
    (void)arg;
    struct timespec next_ts;
    clock_gettime(CLOCK_MONOTONIC, &next_ts);
    pthread_mutex_lock(&g_sched_mtx);
    while (!g_vsync_stop && !__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
        next_ts.tv_nsec += 16666667L;
        if (next_ts.tv_nsec >= 1000000000L) {
            next_ts.tv_sec += 1;
            next_ts.tv_nsec -= 1000000000L;
        }
        int rc = pthread_cond_timedwait(&g_vsync_cv, &g_sched_mtx, &next_ts);
        if (g_vsync_stop || __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
            break;
        }
        if (rc == ETIMEDOUT) {
            HleEventSlot *ev = hle_find_event_slot_locked(HLE_HANDLE_VI_VSYNC_EVENT);
            if (ev && !ev->signaled) {
                ev->signaled = 1;
                pthread_cond_broadcast(&g_wait_cv);
            }
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (now.tv_sec > next_ts.tv_sec ||
                (now.tv_sec == next_ts.tv_sec && now.tv_nsec > next_ts.tv_nsec + 16666667L)) {
                next_ts = now;
            }
        }
    }
    pthread_mutex_unlock(&g_sched_mtx);
    return NULL;
}

/* Caller must hold g_sched_mtx. */
static void hle_ensure_vsync_ticker_locked(void) {
    if (g_vsync_running || g_vsync_stop || __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (pthread_create(&g_vsync_tid, NULL, hle_vsync_ticker_thread, NULL) == 0) {
        g_vsync_running = 1;
    }
}

void hle_set_thread_runtime(hle_lookup_fn_t lookup_fn, const void *host_api) {
    pthread_once(&g_sync_once, hle_sync_init_once);
    pthread_mutex_lock(&g_sched_mtx);
    g_lookup_fn = lookup_fn;
    g_host_api = host_api;
    pthread_mutex_unlock(&g_sched_mtx);
}

void hle_set_gpu_hooks(hle_gpu_submit_fn_t submit_fn, hle_gpu_present_fn_t present_fn) {
    pthread_mutex_lock(&g_ipc_mtx);
    g_gpu_submit_fn = submit_fn;
    g_gpu_present_fn = present_fn;
    pthread_mutex_unlock(&g_ipc_mtx);
}

/* Serializes hle_threads_shutdown: a stop request (IPC thread) and the runner's own
   teardown (main thread) can both call it, and the second caller must not clear the
   thread table while the first is still joining threads that use it. */
static pthread_mutex_t g_shutdown_call_mtx = PTHREAD_MUTEX_INITIALIZER;

static void hle_threads_shutdown_locked(void);

void hle_threads_shutdown(void) {
    pthread_mutex_lock(&g_shutdown_call_mtx);
    hle_threads_shutdown_locked();
    pthread_mutex_unlock(&g_shutdown_call_mtx);
}

static void hle_threads_shutdown_locked(void) {
    pthread_t tids[HLE_MAX_THREADS];
    size_t count = 0;

    pthread_once(&g_sync_once, hle_sync_init_once);

    pthread_mutex_lock(&g_arb_mtx);
    __atomic_store_n(&g_shutting_down, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&g_arb_cv);
    pthread_mutex_unlock(&g_arb_mtx);

    pthread_mutex_lock(&g_sched_mtx);
    int stop_vsync = g_vsync_running;
    pthread_t vsync_tid = g_vsync_tid;
    if (stop_vsync) {
        g_vsync_stop = 1;
        pthread_cond_broadcast(&g_vsync_cv);
    }
    pthread_cond_broadcast(&g_wait_cv);
    for (size_t i = 0; i < HLE_MAX_THREADS; i++) {
        if (g_threads[i].in_use && g_threads[i].has_pthread && !g_threads[i].joined) {
            g_threads[i].joined = 1;
            tids[count++] = g_threads[i].tid;
        }
    }
    pthread_mutex_unlock(&g_sched_mtx);

    if (stop_vsync && !pthread_equal(vsync_tid, pthread_self())) {
        pthread_join(vsync_tid, NULL);
    }

    for (size_t i = 0; i < count; i++) {
        if (!pthread_equal(tids[i], pthread_self())) {
            pthread_join(tids[i], NULL);
        }
    }

    /* The guest main thread is not joined above. Keep the stop flag raised until it has
       left (or 5 s pass), so a wait it is about to re-check cannot miss the stop. A call
       from the main thread itself does not wait for itself. */
    if (g_main_exit_jmp == NULL) {
        for (int waited_ms = 0; __atomic_load_n(&g_main_guest_active, __ATOMIC_ACQUIRE); waited_ms++) {
            if (waited_ms >= 5000) {
                fprintf(stderr, "[HLE] shutdown: guest main thread did not stop within 5 s\n");
                break;
            }
            pthread_mutex_lock(&g_arb_mtx);
            pthread_cond_broadcast(&g_arb_cv);
            pthread_mutex_unlock(&g_arb_mtx);
            pthread_mutex_lock(&g_sched_mtx);
            pthread_cond_broadcast(&g_wait_cv);
            pthread_mutex_unlock(&g_sched_mtx);
            struct timespec pause_ts = { 0, 1000000L };
            nanosleep(&pause_ts, NULL);
        }
    }

    pthread_mutex_lock(&g_sched_mtx);
    g_vsync_running = 0;
    g_vsync_stop = 0;
    memset(g_threads, 0, sizeof(g_threads));
    pthread_mutex_unlock(&g_sched_mtx);

    pthread_mutex_lock(&g_arb_mtx);
    __atomic_store_n(&g_shutting_down, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_arb_mtx);
}

static void hle_event_register_locked(uint32_t handle, int initial_signaled) {
    if (handle == 0u) return;
    HleEventSlot *free_slot = NULL;
    for (size_t i = 0; i < HLE_MAX_EVENTS; i++) {
        if (g_events[i].active && g_events[i].handle == handle) {
            g_events[i].signaled = initial_signaled ? 1 : 0;
            return;
        }
        if (!g_events[i].active && !free_slot) {
            free_slot = &g_events[i];
        }
    }
    if (free_slot) {
        free_slot->active = 1;
        free_slot->handle = handle;
        free_slot->signaled = initial_signaled ? 1 : 0;
    }
}

void hle_kernel_init(uint8_t *guest_base, uint64_t guest_arena_size) {
    pthread_once(&g_sync_once, hle_sync_init_once);
    hle_threads_shutdown();
    hle_svc_am_reset();
    hle_fs_reset_state();
    hle_vi_reset();
    hle_nvdrv_reset();
    hle_mem_reset(guest_base, guest_arena_size);

    pthread_mutex_lock(&g_arb_mtx);
    g_mtx_wait_head = NULL;
    g_mtx_wait_tail = NULL;
    g_cv_wait_head = NULL;
    g_cv_wait_tail = NULL;
    g_addr_wait_head = NULL;
    g_addr_wait_tail = NULL;
    pthread_mutex_unlock(&g_arb_mtx);

    pthread_mutex_lock(&g_sched_mtx);
    g_hle_guest_base = guest_base;
    g_hle_arena_size = guest_arena_size;
    g_heap_size = 0;
    g_next_thread_handle = 0x2001u;
    g_next_tmem_handle = 0x3001u;
    g_next_dyn_event_handle = 0x4001u;
    g_main_thread_prio = 44;
    g_main_ideal_core = -1;
    g_main_affinity_mask = 0x7ULL;
    __atomic_store_n(&g_main_current_core, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_oe_docked_mode, 0, __ATOMIC_RELEASE);
    g_alias_gen = 1ULL;
    memset(g_mapped_aliases, 0, sizeof(g_mapped_aliases));
    memset(g_tmems, 0, sizeof(g_tmems));
    g_main_sync_cancelled = 0;
    memset(g_events, 0, sizeof(g_events));
    hle_event_register_locked(HLE_HANDLE_OE_EVENT, 1);
    hle_event_register_locked(HLE_HANDLE_OE_SUSPEND_EVENT, 0);
    hle_event_register_locked(HLE_HANDLE_OE_GPU_ERR_EVENT, 0);
    hle_event_register_locked(HLE_HANDLE_OE_LAUNCH_EVENT, 1);
    hle_event_register_locked(HLE_HANDLE_AOC_EVENT, 0);
    hle_event_register_locked(HLE_HANDLE_PCTL_EVENT, 0);
    hle_event_register_locked(HLE_HANDLE_VI_VSYNC_EVENT, 1);
    hle_event_register_locked(HLE_HANDLE_VI_BUFFER_EVENT, 1);
    hle_event_register_locked(HLE_HANDLE_AUDOUT_EVENT, 1);
    hle_event_register_locked(HLE_HANDLE_AUDREN_EVENT, 1);
    hle_event_register_locked(HLE_HANDLE_NFP_EVENT, 0);
    memset(g_oe_msgs, 0, sizeof(g_oe_msgs));
    g_oe_msgs[0] = 15u; /* FocusStateChanged on initial launch */
    g_oe_msgs[1] = 31u; /* PerformanceModeChanged */
    g_oe_msg_head = 0u;
    g_oe_msg_tail = 2u;
    pthread_mutex_unlock(&g_sched_mtx);

    /* Never nest g_sched_mtx and g_ipc_mtx to preserve lock ordering. */
    pthread_mutex_lock(&g_ipc_mtx);
    memset(g_domain_sessions, 0, sizeof(g_domain_sessions));
    const char *trace_env = getenv("RECOMPDECK_IPC_TRACE");
    g_ipc_trace = (trace_env && trace_env[0] != '\0' && strcmp(trace_env, "0") != 0) ? 1 : 0;
    pthread_mutex_unlock(&g_ipc_mtx);

    /* Keep g_hid_write_mtx unnested from g_mem_mtx/g_sched_mtx/g_arb_mtx/g_ipc_mtx. */
    pthread_mutex_lock(&g_hid_write_mtx);
    g_hid_sampling = 0ULL;
    g_hid_sixaxis_sampling = 0ULL;
    g_hid_sixaxis_last_ns = 0ULL;
    g_hid_sixaxis_rot[0] = 0.0f;
    g_hid_sixaxis_rot[1] = 0.0f;
    g_hid_sixaxis_rot[2] = 0.0f;
    g_hid_sixaxis_quat[0] = 1.0f;
    g_hid_sixaxis_quat[1] = 0.0f;
    g_hid_sixaxis_quat[2] = 0.0f;
    g_hid_sixaxis_quat[3] = 0.0f;
    memset(g_hid_shmem_fallback, 0, sizeof(g_hid_shmem_fallback));
    pthread_mutex_unlock(&g_hid_write_mtx);
}

uint64_t hle_get_current_tls_va(void) {
    return g_cur_thread_slot ? g_cur_thread_slot->tls_va : HLE_GUEST_TLS_BASE;
}

/* Mapped guest windows live in main.c (PROT_READ|PROT_WRITE regions inside
   the 512 GiB PROT_NONE arena reservation).  Weak symbols: harnesses that
   link hle_kernel.c without main.c fall back to arena-bounds-only checks. */
__attribute__((weak)) extern const struct { uint64_t base, size; } GUEST_WINDOWS[];
__attribute__((weak)) extern const size_t GUEST_WINDOWS_COUNT;

/* Guest pointers are arena offsets (guest_base + VA); never dereference them
   without proving the whole range lies inside a mapped window.  The arena
   reservation alone is NOT enough: most of it is PROT_NONE, so a stray
   offset like a size argument (0x1FE000) would segfault the host. */
int hle_internal_is_static_window(uint64_t addr, uint64_t len) {
    if ((const void *)GUEST_WINDOWS != NULL && &GUEST_WINDOWS_COUNT != NULL) {
        for (size_t i = 0; i < GUEST_WINDOWS_COUNT; i++) {
            uint64_t wb = GUEST_WINDOWS[i].base, ws = GUEST_WINDOWS[i].size;
            if (addr >= wb) {
                uint64_t off = addr - wb;
                if (off <= ws && len <= ws - off) return 1;
            }
        }
    }
    return 0;
}

static int hle_guest_range_ok(uint64_t addr, uint64_t len) {
    if (g_hle_guest_base == NULL || g_hle_arena_size == 0) return 0;
    if (addr > g_hle_arena_size || len > g_hle_arena_size - addr) return 0;
    if (len == 0) return 1;
    if (hle_internal_is_static_window(addr, len)) return 1;
    return hle_mem_is_mapped(addr, len);
}

int hle_is_guest_range_mapped(uint64_t addr, uint64_t len) {
    return hle_guest_range_ok(addr, len);
}

static uint8_t *hle_hid_shmem_ptr(void) {
    uint64_t mapped_va = hle_mem_get_hid_mapped_va();
    if (mapped_va != 0ULL && hle_guest_range_ok(mapped_va, HLE_HID_SHMEM_SIZE)) {
        return g_hle_guest_base + (size_t)mapped_va;
    }
    if (hle_guest_range_ok(HLE_GUEST_HID_BASE, HLE_HID_SHMEM_SIZE)) {
        return g_hle_guest_base + (size_t)HLE_GUEST_HID_BASE;
    }
    return g_hid_shmem_fallback;
}

uint8_t *hle_get_hid_shared_mem(void) {
    return hle_hid_shmem_ptr();
}

/* HidSharedMemory: npad[10] @ 0x9A00, entry 0x5000 (npad[8] = Handheld 0x20).
   In Handheld mode (GetOperationMode() == 0), only npad[8] is active;
   npad[0] (NpadId::No1) stays disconnected so games do not show a dual-controller pairing prompt.
   NpadInternalState: style_set @ +0, full_key_lifo @ +0x28,
   handheld_lifo @ +0x378, joy_dual_lifo @ +0x6C8.
   HidNpadCommonLifo: header 0x20 (unused, buffer_count, tail, count),
   followed by 17 x 0x30 AtomicStorage<HidNpadCommonState> slots. */
enum {
    HLE_HID_NPAD_OFF           = 0x9A00,
    HLE_HID_NPAD_ENTRY_SIZE    = 0x5000,
    HLE_HID_NPAD_HANDHELD_IDX  = 8,
    HLE_HID_NPAD_STYLE_OFF     = 0x000,
    HLE_HID_NPAD_FULLKEY_LIFO  = 0x028,
    HLE_HID_NPAD_HANDHELD_LIFO = 0x378,
    HLE_HID_NPAD_JOYDUAL_LIFO  = 0x6C8,
    HLE_HID_NPAD_SIXAXIS_FULLKEY_LIFO  = 0x1758,
    HLE_HID_NPAD_SIXAXIS_HANDHELD_LIFO = 0x1E60,
    HLE_HID_LIFO_HEADER_SIZE   = 0x20,
    HLE_HID_NPAD_STATE_SIZE    = 0x30,
    HLE_HID_SIXAXIS_STATE_SIZE = 0x68,
    HLE_HID_LIFO_COUNT         = 17,
    HLE_HID_STYLE_FULLKEY      = 1u << 0,
    HLE_HID_STYLE_HANDHELD     = 1u << 1,
    HLE_HID_STYLE_JOY_DUAL     = 1u << 2,
    HLE_HID_ATTR_IS_CONNECTED  = 1u << 0
};

static float hle_hid_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    float g = x;
    for (int i = 0; i < 6; i++) {
        g = 0.5f * (g + x / g);
    }
    return g;
}

static void hle_hid_write_lifo(
    uint8_t *lifo,
    uint64_t sampling,
    size_t slot,
    uint64_t buttons,
    int32_t lx,
    int32_t ly,
    int32_t rx,
    int32_t ry
) {
    uint64_t unused = 0ULL;
    uint64_t buf_count = (uint64_t)HLE_HID_LIFO_COUNT;
    uint64_t tail = (uint64_t)slot;
    uint64_t count = (sampling < buf_count) ? sampling : buf_count;
    uint32_t attributes = HLE_HID_ATTR_IS_CONNECTED;
    uint32_t reserved = 0u;
    uint8_t *state = lifo + HLE_HID_LIFO_HEADER_SIZE + slot * (size_t)HLE_HID_NPAD_STATE_SIZE;
    uint64_t *seq_word = (uint64_t *)(state + 0x00u);
    uint64_t commit_seq = sampling << 1;
    uint64_t odd_seq = commit_seq - 1ULL;

    /* AtomicStorage<HidNpadCommonState> seqlock: bit 0 is 1 while writing, commit_seq = sampling << 1. */
    __atomic_store_n(seq_word, odd_seq, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_ACQ_REL);

    /* HidNpadCommonState starts at +0x08 after AtomicStorage seqlock counter. */
    memcpy(state + 0x08u, &sampling, 8);
    memcpy(state + 0x10u, &buttons, 8);
    memcpy(state + 0x18u, &lx, 4);
    memcpy(state + 0x1Cu, &ly, 4);
    memcpy(state + 0x20u, &rx, 4);
    memcpy(state + 0x24u, &ry, 4);
    memcpy(state + 0x28u, &attributes, 4);
    memcpy(state + 0x2Cu, &reserved, 4);

    __atomic_store_n(seq_word, commit_seq, __ATOMIC_RELEASE);

    /* HidCommonLifoHeader: unused, buffer_count, tail, count published after slot commit. */
    __atomic_store_n((uint64_t *)(lifo + 0x00u), unused, __ATOMIC_RELEASE);
    __atomic_store_n((uint64_t *)(lifo + 0x08u), buf_count, __ATOMIC_RELEASE);
    __atomic_store_n((uint64_t *)(lifo + 0x10u), tail, __ATOMIC_RELEASE);
    __atomic_store_n((uint64_t *)(lifo + 0x18u), count, __ATOMIC_RELEASE);
}

void hle_hid_write_buttons(uint64_t buttons, int32_t lx, int32_t ly, int32_t rx, int32_t ry) {
    /* Resolve SHM before taking g_hid_write_mtx so g_mem_mtx is never nested inside it. */
    uint8_t *shmem = hle_hid_shmem_ptr();
    pthread_mutex_lock(&g_hid_write_mtx);
    uint8_t *npad0 = shmem + HLE_HID_NPAD_OFF;
    uint8_t *npad8 = shmem + HLE_HID_NPAD_OFF + (size_t)HLE_HID_NPAD_HANDHELD_IDX * (size_t)HLE_HID_NPAD_ENTRY_SIZE;
    /* Keep npad[0] (NpadId::No1) disconnected in Handheld mode (OperationMode == 0)
       to match GetOperationMode() and avoid triggering a dual-controller pairing prompt. */
    uint32_t style0 = 0u;
    uint32_t style8 = HLE_HID_STYLE_HANDHELD;
    uint64_t sampling = ++g_hid_sampling;
    size_t slot = (size_t)((sampling - 1ULL) % (uint64_t)HLE_HID_LIFO_COUNT);

    memcpy(npad0 + HLE_HID_NPAD_STYLE_OFF, &style0, sizeof(style0));

    memcpy(npad8 + HLE_HID_NPAD_STYLE_OFF, &style8, sizeof(style8));
    hle_hid_write_lifo(npad8 + HLE_HID_NPAD_HANDHELD_LIFO, sampling, slot, buttons, lx, ly, rx, ry);
    pthread_mutex_unlock(&g_hid_write_mtx);
}

void hle_hid_write_sixaxis(
    const float gyro_tps[3],
    const float accel_g[3],
    uint64_t timestamp_ns,
    bool connected
) {
    uint8_t *shmem = hle_hid_shmem_ptr();
    pthread_mutex_lock(&g_hid_write_mtx);
    uint8_t *npad8 = shmem + HLE_HID_NPAD_OFF + (size_t)HLE_HID_NPAD_HANDHELD_IDX * (size_t)HLE_HID_NPAD_ENTRY_SIZE;
    uint8_t *lifo = npad8 + HLE_HID_NPAD_SIXAXIS_HANDHELD_LIFO;

    uint64_t sampling = ++g_hid_sixaxis_sampling;
    size_t slot = (size_t)((sampling - 1ULL) % (uint64_t)HLE_HID_LIFO_COUNT);
    uint64_t buf_count = (uint64_t)HLE_HID_LIFO_COUNT;
    uint64_t count = (sampling < buf_count) ? sampling : buf_count;
    int64_t delta_ns = 5000000LL;
    bool have_dt = false;
    if (timestamp_ns != 0ULL && g_hid_sixaxis_last_ns != 0ULL && timestamp_ns > g_hid_sixaxis_last_ns) {
        uint64_t diff = timestamp_ns - g_hid_sixaxis_last_ns;
        if (diff <= 250000000ULL) {
            delta_ns = (int64_t)diff;
            have_dt = true;
        }
    }
    if (timestamp_ns != 0ULL) {
        g_hid_sixaxis_last_ns = timestamp_ns;
    }

    float accel[3] = {0.0f, 0.0f, -1.0f};
    float gyro[3] = {0.0f, 0.0f, 0.0f};
    if (connected) {
        if (accel_g) {
            accel[0] = accel_g[0];
            accel[1] = accel_g[1];
            accel[2] = accel_g[2];
        }
        if (gyro_tps) {
            gyro[0] = gyro_tps[0];
            gyro[1] = gyro_tps[1];
            gyro[2] = gyro_tps[2];
        }
        float dt_sec = have_dt ? ((float)delta_ns / 1000000000.0f) : 0.0f;
        if (dt_sec > 0.0f && dt_sec < 0.25f) {
            static const float k_two_pi = 6.28318530718f;
            g_hid_sixaxis_rot[0] += gyro[0] * dt_sec;
            g_hid_sixaxis_rot[1] += gyro[1] * dt_sec;
            g_hid_sixaxis_rot[2] += gyro[2] * dt_sec;
            float wx = gyro[0] * k_two_pi;
            float wy = gyro[1] * k_two_pi;
            float wz = gyro[2] * k_two_pi;
            float w = g_hid_sixaxis_quat[0];
            float x = g_hid_sixaxis_quat[1];
            float y = g_hid_sixaxis_quat[2];
            float z = g_hid_sixaxis_quat[3];
            float half_dt = 0.5f * dt_sec;
            float nw = w + (-x * wx - y * wy - z * wz) * half_dt;
            float nx = x + ( w * wx + y * wz - z * wy) * half_dt;
            float ny = y + ( w * wy - x * wz + z * wx) * half_dt;
            float nz = z + ( w * wz + x * wy - y * wx) * half_dt;
            float norm = hle_hid_sqrtf(nw * nw + nx * nx + ny * ny + nz * nz);
            if (norm > 1e-6f) {
                g_hid_sixaxis_quat[0] = nw / norm;
                g_hid_sixaxis_quat[1] = nx / norm;
                g_hid_sixaxis_quat[2] = ny / norm;
                g_hid_sixaxis_quat[3] = nz / norm;
            }
        }
    }

    float qw = g_hid_sixaxis_quat[0];
    float qx = g_hid_sixaxis_quat[1];
    float qy = g_hid_sixaxis_quat[2];
    float qz = g_hid_sixaxis_quat[3];
    float orient[9] = {
        1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy - qw * qz),        2.0f * (qx * qz + qw * qy),
        2.0f * (qx * qy + qw * qz),        1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz - qw * qx),
        2.0f * (qx * qz - qw * qy),        2.0f * (qy * qz + qw * qx),        1.0f - 2.0f * (qx * qx + qy * qy)
    };
    uint32_t attr = connected ? HLE_HID_ATTR_IS_CONNECTED : 0u;
    uint32_t reserved = 0u;
    int64_t sampling_i64 = (int64_t)sampling;

    uint8_t *entry = lifo + HLE_HID_LIFO_HEADER_SIZE + slot * (size_t)HLE_HID_SIXAXIS_STATE_SIZE;
    uint64_t *seq_word = (uint64_t *)(entry + 0x00u);
    uint64_t commit_seq = sampling << 1;
    uint64_t odd_seq = commit_seq - 1ULL;

    __atomic_store_n(seq_word, odd_seq, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_ACQ_REL);

    uint8_t *st = entry + 0x08u;
    memcpy(st + 0x00u, &delta_ns, 8);
    memcpy(st + 0x08u, &sampling_i64, 8);
    memcpy(st + 0x10u, accel, 12);
    memcpy(st + 0x1Cu, gyro, 12);
    memcpy(st + 0x28u, g_hid_sixaxis_rot, 12);
    memcpy(st + 0x34u, orient, 36);
    memcpy(st + 0x58u, &attr, 4);
    memcpy(st + 0x5Cu, &reserved, 4);

    __atomic_store_n(seq_word, commit_seq, __ATOMIC_RELEASE);

    uint64_t unused = 0ULL;
    uint64_t tail = (uint64_t)slot;
    __atomic_store_n((uint64_t *)(lifo + 0x00u), unused, __ATOMIC_RELEASE);
    __atomic_store_n((uint64_t *)(lifo + 0x08u), buf_count, __ATOMIC_RELEASE);
    __atomic_store_n((uint64_t *)(lifo + 0x10u), tail, __ATOMIC_RELEASE);
    __atomic_store_n((uint64_t *)(lifo + 0x18u), count, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_hid_write_mtx);
}

uint32_t hle_service_lookup(const char *name) {
    if (!name) return HLE_HANDLE_NONE;
    if (strcmp(name, "sm:") == 0) return HLE_HANDLE_SM;
    if (strcmp(name, "hid") == 0) return HLE_HANDLE_HID;
    if (strncmp(name, "vi:", 3) == 0 || strcmp(name, "nvnflinger") == 0) return HLE_HANDLE_VI;
    if (strcmp(name, "fsp-srv") == 0) return HLE_HANDLE_FSP_SRV;
    if (strcmp(name, "audout:u") == 0) return HLE_HANDLE_AUDOUT;
    if (strcmp(name, "audren:u") == 0) return HLE_HANDLE_AUDREN;
    if (strncmp(name, "nvdrv", 5) == 0) return HLE_HANDLE_NVDRV;
    if (strcmp(name, "oe") == 0 || strcmp(name, "appletOE") == 0 || strcmp(name, "appletAE") == 0) {
        return HLE_HANDLE_OE;
    }
    if (strcmp(name, "apm") == 0 || strcmp(name, "apm:p") == 0) return HLE_HANDLE_APM;
    if (strncmp(name, "time:", 5) == 0) return HLE_HANDLE_TIME;
    if (strcmp(name, "set") == 0) return HLE_HANDLE_SET;
    if (strcmp(name, "set:sys") == 0) return HLE_HANDLE_SET_SYS;
    if (strncmp(name, "acc:", 4) == 0) return HLE_HANDLE_ACC;
    if (strcmp(name, "lm") == 0) return HLE_HANDLE_LM;
    if (strncmp(name, "nifm:", 5) == 0) return HLE_HANDLE_NIFM;
    if (strncmp(name, "pl:", 3) == 0) return HLE_HANDLE_PL;
    if (strncmp(name, "nfp:", 4) == 0) return HLE_HANDLE_NFP;
    if (strcmp(name, "psc:m") == 0) return HLE_HANDLE_PSC;
    if (strcmp(name, "aoc:u") == 0) return HLE_HANDLE_AOC;
    if (strncmp(name, "pctl", 4) == 0) return HLE_HANDLE_PCTL;
    if (strncmp(name, "friend:", 7) == 0) return HLE_HANDLE_FRIEND;
    if (strncmp(name, "bcat:", 5) == 0) return HLE_HANDLE_BCAT;
    if (strncmp(name, "prepo:", 6) == 0) return HLE_HANDLE_PREPO;
    if (strcmp(name, "hwopus") == 0) return HLE_HANDLE_HWOPUS;
    if (strcmp(name, "mm:u") == 0) return HLE_HANDLE_MM;
    if (strncmp(name, "ectx:", 5) == 0) return HLE_HANDLE_ECTX;
    return HLE_HANDLE_NONE;
}

static HleDomainSession *hle_domain_find(uint32_t session_handle) {
    if (session_handle == 0u) return NULL;
    for (size_t i = 0; i < HLE_MAX_DOMAIN_SESSIONS; i++) {
        if (g_domain_sessions[i].active && g_domain_sessions[i].session_handle == session_handle) {
            return &g_domain_sessions[i];
        }
    }
    return NULL;
}

static uint32_t hle_domain_find_existing_id(const HleDomainSession *ds, uint32_t obj_id) {
    for (size_t i = 0; i < HLE_MAX_DOMAIN_OBJECTS; i++) {
        if (ds->objs[i].obj_id == obj_id) return 1u;
    }
    return 0u;
}

static uint32_t hle_domain_add_obj(HleDomainSession *ds, uint32_t target_handle) {
    if (!ds || target_handle == 0u) return 0u;
    size_t free_idx = HLE_MAX_DOMAIN_OBJECTS;
    for (size_t i = 0; i < HLE_MAX_DOMAIN_OBJECTS; i++) {
        if (ds->objs[i].obj_id == 0u) {
            free_idx = i;
            break;
        }
    }
    if (free_idx == HLE_MAX_DOMAIN_OBJECTS) return 0u;

    /* Avoid 0, 1 (root domain id), or any live obj_id after 32-bit wrap. */
    for (size_t attempt = 0; attempt <= HLE_MAX_DOMAIN_OBJECTS + 2u; attempt++) {
        if (ds->next_obj_id < 2u) ds->next_obj_id = 2u;
        uint32_t oid = ds->next_obj_id++;
        if (ds->next_obj_id < 2u) ds->next_obj_id = 2u;
        if (!hle_domain_find_existing_id(ds, oid)) {
            ds->objs[free_idx].obj_id = oid;
            ds->objs[free_idx].target_handle = target_handle;
            return oid;
        }
    }
    return 0u;
}

static uint32_t hle_domain_convert(uint32_t session_handle) {
    if (session_handle == 0u) return 0u;
    HleDomainSession *ds = hle_domain_find(session_handle);
    if (ds) {
        if (hle_domain_find_existing_id(ds, 1u)) return 1u;
        for (size_t i = 0; i < HLE_MAX_DOMAIN_OBJECTS; i++) {
            if (ds->objs[i].obj_id != 0u && ds->objs[i].target_handle == session_handle) {
                return ds->objs[i].obj_id;
            }
        }
        return hle_domain_add_obj(ds, session_handle);
    }
    for (size_t i = 0; i < HLE_MAX_DOMAIN_SESSIONS; i++) {
        if (!g_domain_sessions[i].active) {
            memset(&g_domain_sessions[i], 0, sizeof(g_domain_sessions[i]));
            g_domain_sessions[i].active = 1;
            g_domain_sessions[i].session_handle = session_handle;
            g_domain_sessions[i].next_obj_id = 2u;
            g_domain_sessions[i].objs[0].obj_id = 1u;
            g_domain_sessions[i].objs[0].target_handle = session_handle;
            return 1u;
        }
    }
    return 0u;
}

static uint32_t hle_domain_resolve(const HleDomainSession *ds, uint32_t obj_id) {
    if (!ds || obj_id == 0u) return HLE_HANDLE_NONE;
    for (size_t i = 0; i < HLE_MAX_DOMAIN_OBJECTS; i++) {
        if (ds->objs[i].obj_id == obj_id) {
            return ds->objs[i].target_handle;
        }
    }
    return HLE_HANDLE_NONE;
}

static void hle_domain_remove_obj(HleDomainSession *ds, uint32_t obj_id) {
    if (!ds || obj_id == 0u) return;
    for (size_t i = 0; i < HLE_MAX_DOMAIN_OBJECTS; i++) {
        if (ds->objs[i].obj_id == obj_id) {
            ds->objs[i].obj_id = 0u;
            ds->objs[i].target_handle = 0u;
            return;
        }
    }
}

static size_t hle_domain_close_session(uint32_t session_handle, uint32_t *out_closed, size_t max_closed) {
    size_t n = 0u;
    if (session_handle == 0u) return 0u;
    for (size_t i = 0; i < HLE_MAX_DOMAIN_SESSIONS; i++) {
        if (g_domain_sessions[i].active && g_domain_sessions[i].session_handle == session_handle) {
            for (size_t j = 0; j < HLE_MAX_DOMAIN_OBJECTS; j++) {
                uint32_t th = g_domain_sessions[i].objs[j].target_handle;
                if (g_domain_sessions[i].objs[j].obj_id != 0u && th != 0u &&
                    out_closed != NULL && n < max_closed) {
                    out_closed[n++] = th;
                }
            }
            memset(&g_domain_sessions[i], 0, sizeof(g_domain_sessions[i]));
        }
    }
    return n;
}

static HleEventSlot *hle_find_event_slot_locked(uint32_t handle);

static int hle_oe_pop_msg(uint32_t *out_msg) {
    int popped = 0;
    pthread_mutex_lock(&g_sched_mtx);
    if (g_oe_msg_head != g_oe_msg_tail) {
        if (out_msg) *out_msg = g_oe_msgs[g_oe_msg_head];
        g_oe_msg_head = (g_oe_msg_head + 1u) % HLE_OE_MSG_CAP;
        popped = 1;
    }
    HleEventSlot *ev = hle_find_event_slot_locked(HLE_HANDLE_OE_EVENT);
    if (ev) {
        ev->signaled = (g_oe_msg_head != g_oe_msg_tail) ? 1 : 0;
    }
    pthread_mutex_unlock(&g_sched_mtx);
    return popped;
}

static void hle_oe_push_msg(uint32_t msg) {
    pthread_mutex_lock(&g_sched_mtx);
    size_t next_tail = (g_oe_msg_tail + 1u) % HLE_OE_MSG_CAP;
    if (next_tail != g_oe_msg_head) {
        g_oe_msgs[g_oe_msg_tail] = msg;
        g_oe_msg_tail = next_tail;
        HleEventSlot *ev = hle_find_event_slot_locked(HLE_HANDLE_OE_EVENT);
        if (ev) {
            ev->signaled = 1;
            pthread_cond_broadcast(&g_wait_cv);
        }
    }
    pthread_mutex_unlock(&g_sched_mtx);
}

static int hle_emit_cmif_sfco(
    uint8_t *tls_buf,
    size_t tls_len,
    uint32_t out_handle,
    uint32_t out_copy_handle,
    uint32_t result_code,
    const uint8_t *payload,
    size_t payload_sz
) {
    if (payload_sz > HLE_IPC_MAX_PAYLOAD) return -1;
    if (out_handle != 0u && out_copy_handle != 0u) return -1;
    uint32_t any_handle = out_handle ? out_handle : out_copy_handle;
    uint32_t data_words = (uint32_t)(8u + ((payload_sz + 3u) / 4u));
    size_t clear_sz = 16u + (size_t)data_words * 4u;
    if (clear_sz > tls_len) return -1;
    memset(tls_buf, 0, clear_sz);
    uint32_t rh0 = 0u;
    uint32_t rh1 = any_handle ? ((1u << 31) | data_words) : data_words;
    memcpy(tls_buf + 0, &rh0, 4);
    memcpy(tls_buf + 4, &rh1, 4);
    if (any_handle) {
        uint32_t shdr = out_copy_handle ? (1u << 1) : (1u << 5); /* copy_cnt=1 or move_cnt=1 */
        memcpy(tls_buf + 8, &shdr, 4);
        memcpy(tls_buf + 12, &any_handle, 4);
    }
    uint32_t sfco = 0x4F434653u; /* "SFCO" */
    uint64_t res = (uint64_t)result_code;
    memcpy(tls_buf + 16, &sfco, 4);
    memcpy(tls_buf + 24, &res, 8);
    if (payload_sz > 0u) {
        memcpy(tls_buf + 32, payload, payload_sz);
    }
    return 0;
}

uint8_t *hle_internal_guest_base(void) { return g_hle_guest_base; }
int hle_internal_guest_range_ok(uint64_t addr, uint64_t len) { return hle_guest_range_ok(addr, len); }
int hle_internal_ipc_trace(void) { return g_ipc_trace; }
int hle_internal_oe_pop_msg(uint32_t *out_msg) { return hle_oe_pop_msg(out_msg); }
void hle_internal_oe_push_msg(uint32_t msg) { hle_oe_push_msg(msg); }
int hle_internal_oe_get_operation_mode(void) {
    return __atomic_load_n(&g_oe_docked_mode, __ATOMIC_ACQUIRE) ? 1 : 0;
}
int hle_internal_oe_get_performance_mode(void) {
    return __atomic_load_n(&g_oe_docked_mode, __ATOMIC_ACQUIRE) ? 1 : 0;
}
void hle_oe_set_docked_mode(bool docked) {
    int next = docked ? 1 : 0;
    int prev = __atomic_exchange_n(&g_oe_docked_mode, next, __ATOMIC_ACQ_REL);
    if (prev != next) {
        hle_oe_push_msg(30u); /* OperationModeChanged */
        hle_oe_push_msg(31u); /* PerformanceModeChanged */
    }
}
const uint8_t *hle_internal_time_source_uuid(void) { return g_time_source_uuid; }

int hle_internal_gpu_submit(const void *buf, size_t sz) {
    pthread_mutex_lock(&g_ipc_mtx);
    hle_gpu_submit_fn_t sfn = g_gpu_submit_fn;
    pthread_mutex_unlock(&g_ipc_mtx);
    return sfn ? sfn(buf, sz) : 0;
}

int hle_internal_gpu_present(uint32_t idx) {
    pthread_mutex_lock(&g_ipc_mtx);
    hle_gpu_present_fn_t pfn = g_gpu_present_fn;
    pthread_mutex_unlock(&g_ipc_mtx);
    int rc = pfn ? pfn(idx) : 0;
    hle_kernel_signal_event(HLE_HANDLE_VI_BUFFER_EVENT);
    return rc;
}

size_t hle_ipc_buf_read(const HleIpcBuf *b, void *dst, size_t max_len) {
    if (!b || !dst || b->addr == 0ULL || b->size == 0ULL || max_len == 0u) return 0u;
    size_t n = (b->size < (uint64_t)max_len) ? (size_t)b->size : max_len;
    if (!hle_guest_range_ok(b->addr, (uint64_t)n)) return 0u;
    memcpy(dst, g_hle_guest_base + b->addr, n);
    return n;
}

size_t hle_ipc_buf_write(const HleIpcBuf *b, const void *src, size_t len) {
    if (!b || !src || b->addr == 0ULL || b->size == 0ULL || len == 0u) return 0u;
    size_t n = (b->size < (uint64_t)len) ? (size_t)b->size : len;
    if (!hle_guest_range_ok(b->addr, (uint64_t)n)) return 0u;
    memcpy(g_hle_guest_base + b->addr, src, n);
    return n;
}

typedef struct {
    HleIpcBuf x_bufs[HLE_IPC_MAX_BUFS];
    uint32_t nx;
    HleIpcBuf a_bufs[HLE_IPC_MAX_BUFS];
    uint32_t na;
    HleIpcBuf b_bufs[HLE_IPC_MAX_BUFS];
    uint32_t nb;
    HleIpcBuf c_bufs[HLE_IPC_MAX_BUFS];
    uint32_t nc;
} HleParsedBufs;

static void hle_dispatch_cmif_command(
    uint32_t handle,
    uint32_t cmd_id,
    const uint8_t *tls_buf,
    size_t off,
    size_t raw_end,
    size_t tls_len,
    const HleParsedBufs *bufs,
    uint32_t *out_handle,
    uint32_t *out_copy_handle,
    uint32_t *out_result,
    uint8_t payload[HLE_IPC_MAX_PAYLOAD],
    size_t *payload_sz
) {
    *out_handle = 0u;
    *out_copy_handle = 0u;
    *out_result = 0u;
    *payload_sz = 0u;
    memset(payload, 0, HLE_IPC_MAX_PAYLOAD);

    if (handle == HLE_HANDLE_SM && cmd_id == 1u && off + 24u <= tls_len) {
        char svc_name[9];
        memcpy(svc_name, tls_buf + off + 16u, 8);
        svc_name[8] = '\0';
        uint32_t oh = hle_service_lookup(svc_name);
        if (oh == HLE_HANDLE_NONE) oh = HLE_HANDLE_STUB_SVC;
        *out_handle = oh;
        if (g_ipc_trace) {
            fprintf(stderr, "[IPC] CMIF sm:GetService('%s') -> 0x%x\n", svc_name, oh);
        }
        return;
    }

    HleCmifCtx ctx = {
        .handle = handle,
        .cmd_id = cmd_id,
        .tls_buf = tls_buf,
        .off = off,
        .raw_end = raw_end,
        .tls_len = tls_len,
        .nx = bufs ? bufs->nx : 0u,
        .na = bufs ? bufs->na : 0u,
        .nb = bufs ? bufs->nb : 0u,
        .nc = bufs ? bufs->nc : 0u,
        .out_handle = out_handle,
        .out_copy_handle = out_copy_handle,
        .out_result = out_result,
        .payload = payload,
        .payload_sz = payload_sz,
    };
    if (bufs) {
        if (bufs->nx > 0u) memcpy(ctx.x_bufs, bufs->x_bufs, sizeof(HleIpcBuf) * bufs->nx);
        if (bufs->na > 0u) memcpy(ctx.a_bufs, bufs->a_bufs, sizeof(HleIpcBuf) * bufs->na);
        if (bufs->nb > 0u) memcpy(ctx.b_bufs, bufs->b_bufs, sizeof(HleIpcBuf) * bufs->nb);
        if (bufs->nc > 0u) memcpy(ctx.c_bufs, bufs->c_bufs, sizeof(HleIpcBuf) * bufs->nc);
    }
    if (handle >= HLE_FS_DYN_HANDLE_MIN && handle <= HLE_FS_DYN_HANDLE_MAX) {
        (void)hle_svc_fs_dispatch(&ctx);
        return;
    }
    if (hle_svc_am_dispatch(&ctx)) return;
    if (hle_svc_fs_dispatch(&ctx)) return;
    if (hle_svc_sys_dispatch(&ctx)) return;
    if (hle_svc_vi_dispatch(&ctx)) return;
    if (hle_svc_nvdrv_dispatch(&ctx)) return;
    (void)hle_svc_media_dispatch(&ctx);
}

int hle_ipc_handle_cmif(uint32_t handle, uint8_t *tls_buf, size_t tls_len) {
    if (!tls_buf || tls_len < 16u) return -1;
    uint32_t hdr0 = 0, hdr1 = 0;
    memcpy(&hdr0, tls_buf + 0, 4);
    memcpy(&hdr1, tls_buf + 4, 4);
    uint16_t msg_type = (uint16_t)(hdr0 & 0xFFFFu);

    size_t off = 8;
    if ((hdr1 >> 31) & 1u) {
        if (off + 4u > tls_len) return -1;
        uint32_t shdr = 0;
        memcpy(&shdr, tls_buf + off, 4);
        off += 4u;
        uint32_t send_pid = shdr & 1u;
        uint32_t copy_cnt = (shdr >> 1) & 0xFu;
        uint32_t move_cnt = (shdr >> 5) & 0xFu;
        size_t extra = (size_t)(send_pid ? 8u : 0u) + (size_t)(copy_cnt + move_cnt) * 4u;
        if (extra > tls_len - off) return -1;
        off += extra;
    }
    uint32_t x_cnt = (hdr0 >> 16) & 0xFu;
    uint32_t a_cnt = (hdr0 >> 20) & 0xFu;
    uint32_t b_cnt = (hdr0 >> 24) & 0xFu;
    uint32_t w_cnt = (hdr0 >> 28) & 0xFu;
    /* HIPC ReceiveList / Exchange descriptors are 12 bytes (addr, size, flags). */
    size_t desc_sz = (size_t)x_cnt * 8u + (size_t)a_cnt * 12u + (size_t)b_cnt * 12u + (size_t)w_cnt * 12u;
    if (desc_sz > tls_len - off) return -1;

    HleParsedBufs bufs;
    memset(&bufs, 0, sizeof(bufs));
    size_t p_off = off;
    for (uint32_t i = 0; i < x_cnt; i++) {
        uint32_t d0 = 0, d1 = 0;
        memcpy(&d0, tls_buf + p_off + 0u, 4);
        memcpy(&d1, tls_buf + p_off + 4u, 4);
        p_off += 8u;
        if (bufs.nx < HLE_IPC_MAX_BUFS) {
            bufs.x_bufs[bufs.nx].addr = (uint64_t)d1 |
                ((uint64_t)((d0 >> 12) & 0xFu) << 32) |
                ((uint64_t)((d0 >> 6) & 0x7u) << 36);
            bufs.x_bufs[bufs.nx].size = (uint64_t)(d0 >> 16);
            bufs.nx++;
        }
    }
    for (uint32_t i = 0; i < a_cnt; i++) {
        uint32_t d0 = 0, d1 = 0, d2 = 0;
        memcpy(&d0, tls_buf + p_off + 0u, 4);
        memcpy(&d1, tls_buf + p_off + 4u, 4);
        memcpy(&d2, tls_buf + p_off + 8u, 4);
        p_off += 12u;
        if (bufs.na < HLE_IPC_MAX_BUFS) {
            bufs.a_bufs[bufs.na].addr = (uint64_t)d1 |
                ((uint64_t)(d2 >> 28) << 32) |
                ((uint64_t)((d2 >> 2) & 0x3FFFFFu) << 36);
            bufs.a_bufs[bufs.na].size = (uint64_t)d0 | ((uint64_t)((d2 >> 24) & 0xFu) << 32);
            bufs.na++;
        }
    }
    for (uint32_t i = 0; i < b_cnt; i++) {
        uint32_t d0 = 0, d1 = 0, d2 = 0;
        memcpy(&d0, tls_buf + p_off + 0u, 4);
        memcpy(&d1, tls_buf + p_off + 4u, 4);
        memcpy(&d2, tls_buf + p_off + 8u, 4);
        p_off += 12u;
        if (bufs.nb < HLE_IPC_MAX_BUFS) {
            bufs.b_bufs[bufs.nb].addr = (uint64_t)d1 |
                ((uint64_t)(d2 >> 28) << 32) |
                ((uint64_t)((d2 >> 2) & 0x3FFFFFu) << 36);
            bufs.b_bufs[bufs.nb].size = (uint64_t)d0 | ((uint64_t)((d2 >> 24) & 0xFu) << 32);
            bufs.nb++;
        }
    }
    p_off += (size_t)w_cnt * 12u;
    off = p_off;
    size_t desc_end = off;

    /* Path 1: Close (CMIF type=2, TIPC type=0x0F) */
    if (msg_type == 2u || msg_type == 0x0Fu) {
        uint32_t closed_objs[HLE_MAX_DOMAIN_OBJECTS];
        pthread_mutex_lock(&g_ipc_mtx);
        size_t n_closed = hle_domain_close_session(handle, closed_objs, HLE_MAX_DOMAIN_OBJECTS);
        pthread_mutex_unlock(&g_ipc_mtx);
        for (size_t i = 0; i < n_closed; i++) {
            (void)hle_fs_close_handle(closed_objs[i]);
        }
        (void)hle_fs_close_handle(handle);
        if (g_ipc_trace) {
            fprintf(stderr, "[IPC] Close h=0x%x type=0x%x\n", handle, msg_type);
        }
        memset(tls_buf, 0, 16u);
        uint32_t rh0 = (msg_type == 0x0Fu) ? 0x0Fu : 0u;
        uint32_t rh1 = 0u;
        memcpy(tls_buf + 0, &rh0, 4);
        memcpy(tls_buf + 4, &rh1, 4);
        return 0;
    }

    /* Path 2: TIPC (msg_type >= 0x10; no 16-byte alignment, no SFCI magic) */
    if (msg_type >= 0x10u) {
        uint32_t tipc_cmd = (uint32_t)(msg_type - 0x10u);
        uint32_t out_handle = 0u;
        uint8_t payload[64] = {0};
        size_t payload_sz = 0u;

        if (handle == HLE_HANDLE_SM && tipc_cmd == 0u) {
            /* sm::RegisterClient */
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] TIPC h=0x%x RegisterClient\n", handle);
            }
        } else if (handle == HLE_HANDLE_SM && tipc_cmd == 1u) {
            /* sm::GetServiceHandle */
            if (off + 8u <= tls_len) {
                char svc_name[9];
                memcpy(svc_name, tls_buf + off, 8);
                svc_name[8] = '\0';
                out_handle = hle_service_lookup(svc_name);
                if (out_handle == HLE_HANDLE_NONE) out_handle = HLE_HANDLE_STUB_SVC;
                if (g_ipc_trace) {
                    fprintf(stderr, "[IPC] TIPC h=0x%x GetServiceHandle('%s') -> 0x%x\n",
                            handle, svc_name, out_handle);
                }
            }
        } else if (g_ipc_trace) {
            fprintf(stderr, "[IPC] TIPC h=0x%x cmd=%u\n", handle, tipc_cmd);
        }

        uint32_t res = 0u;
        uint32_t data_words = 1u + (uint32_t)((payload_sz + 3u) / 4u);
        if (out_handle != 0u) {
            size_t resp_len = 20u + payload_sz;
            if (tls_len < resp_len) return -1;
            memset(tls_buf, 0, resp_len);
            uint32_t rh0 = (uint32_t)msg_type;
            uint32_t rh1 = (1u << 31) | data_words;
            uint32_t shdr = (1u << 5); /* move_cnt = 1 */
            memcpy(tls_buf + 0, &rh0, 4);
            memcpy(tls_buf + 4, &rh1, 4);
            memcpy(tls_buf + 8, &shdr, 4);
            memcpy(tls_buf + 12, &out_handle, 4);
            memcpy(tls_buf + 16, &res, 4);
            if (payload_sz > 0u) memcpy(tls_buf + 20, payload, payload_sz);
        } else {
            size_t resp_len = 12u + payload_sz;
            if (tls_len < resp_len) return -1;
            memset(tls_buf, 0, resp_len);
            uint32_t rh0 = (uint32_t)msg_type;
            uint32_t rh1 = data_words;
            memcpy(tls_buf + 0, &rh0, 4);
            memcpy(tls_buf + 4, &rh1, 4);
            memcpy(tls_buf + 8, &res, 4);
            if (payload_sz > 0u) memcpy(tls_buf + 12, payload, payload_sz);
        }
        return 0;
    }

    if (msg_type != 4u && msg_type != 5u && msg_type != 6u && msg_type != 7u && msg_type != 0u) {
        return -1;
    }

    off = (off + 15u) & ~(size_t)15u;
    size_t raw_words = (size_t)(hdr1 & 0x3FFu);
    size_t raw_end = (raw_words <= (tls_len - off) / 4u) ? (off + raw_words * 4u) : tls_len;
    {
        uint32_t cmode = (hdr1 >> 10) & 0xFu;
        uint32_t rloff = (hdr1 >> 20) & 0x7FFu;
        uint32_t c_total = (cmode == 2u) ? 1u : (cmode > 2u ? (cmode - 2u) : 0u);
        size_t c_off = (rloff != 0u) ? ((size_t)rloff * 4u) : (desc_end + raw_words * 4u);
        for (uint32_t i = 0; i < c_total && c_off <= tls_len && 8u <= tls_len - c_off; i++) {
            uint32_t d0 = 0, d1 = 0;
            memcpy(&d0, tls_buf + c_off + 0u, 4);
            memcpy(&d1, tls_buf + c_off + 4u, 4);
            c_off += 8u;
            if (bufs.nc < HLE_IPC_MAX_BUFS) {
                bufs.c_bufs[bufs.nc].addr = (uint64_t)d0 | ((uint64_t)(d1 & 0xFFFFu) << 32);
                bufs.c_bufs[bufs.nc].size = (uint64_t)(d1 >> 16);
                bufs.nc++;
            }
        }
    }

    /* Path 3: CMIF Control (msg_type == 5 or 7) */
    if (msg_type == 5u || msg_type == 7u) {
        if (tls_len < 32u || off + 16u > tls_len) return -1;
        uint32_t magic = 0u, cmd_id = 0u;
        memcpy(&magic, tls_buf + off, 4);
        if (magic != 0x49434653u) return -1; /* "SFCI" */
        memcpy(&cmd_id, tls_buf + off + 8u, 4);

        uint32_t out_handle = 0u;
        uint8_t payload[64];
        size_t payload_sz = 0u;
        memset(payload, 0, sizeof(payload));

        if (cmd_id == 0u) {
            /* ConvertCurrentObjectToDomain */
            pthread_mutex_lock(&g_ipc_mtx);
            uint32_t oid = hle_domain_convert(handle);
            pthread_mutex_unlock(&g_ipc_mtx);
            if (oid == 0u) return -1;
            memcpy(payload, &oid, 4);
            payload_sz = 4u;
        } else if (cmd_id == 1u) {
            /* CopyFromCurrentDomain */
            if (off + 20u > tls_len) return -1;
            uint32_t oid = 0u;
            memcpy(&oid, tls_buf + off + 16u, 4);
            pthread_mutex_lock(&g_ipc_mtx);
            HleDomainSession *ds = hle_domain_find(handle);
            uint32_t resolved = ds ? hle_domain_resolve(ds, oid) : HLE_HANDLE_NONE;
            pthread_mutex_unlock(&g_ipc_mtx);
            if (resolved == HLE_HANDLE_NONE) return -1;
            out_handle = resolved;
        } else if (cmd_id == 2u || cmd_id == 4u) {
            /* CloneCurrentObject / CloneCurrentObjectEx */
            out_handle = handle;
        } else if (cmd_id == 3u) {
            /* QueryPointerBufferSize */
            uint32_t pbsz = 0x1000u;
            memcpy(payload, &pbsz, 4);
            payload_sz = 4u;
        }

        if (g_ipc_trace) {
            fprintf(stderr, "[IPC] Control h=0x%x cmd=%u out_h=0x%x\n", handle, cmd_id, out_handle);
        }
        return hle_emit_cmif_sfco(tls_buf, tls_len, out_handle, 0u, 0u, payload, payload_sz);
    }

    /* Path 4: CMIF Request (standard or Domain session) */
    int is_domain = 0;
    uint32_t eff_handle = handle;
    pthread_mutex_lock(&g_ipc_mtx);
    HleDomainSession *ds = hle_domain_find(handle);
    if (ds != NULL) {
        is_domain = 1;
        if (off + 16u > tls_len) {
            pthread_mutex_unlock(&g_ipc_mtx);
            return -1;
        }
        uint8_t dom_cmd = tls_buf[off + 0];
        uint32_t dom_obj_id = 0u;
        memcpy(&dom_obj_id, tls_buf + off + 4u, 4);
        if (dom_cmd == 2u) {
            /* CloseVirtualHandle: valid empty CMIF domain response (56 bytes total) */
            if (tls_len < 56u) {
                pthread_mutex_unlock(&g_ipc_mtx);
                return -1;
            }
            uint32_t target_handle = hle_domain_resolve(ds, dom_obj_id);
            hle_domain_remove_obj(ds, dom_obj_id);
            pthread_mutex_unlock(&g_ipc_mtx);
            (void)hle_fs_close_handle(target_handle);
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] Domain CloseVirtualHandle h=0x%x obj=%u\n", handle, dom_obj_id);
            }
            memset(tls_buf, 0, 56u);
            uint32_t rh0 = 0u, rh1 = 12u;
            uint32_t sfco = 0x4F434653u; /* "SFCO" */
            memcpy(tls_buf + 0, &rh0, 4);
            memcpy(tls_buf + 4, &rh1, 4);
            memcpy(tls_buf + 32, &sfco, 4);
            return 0;
        }
        if (dom_cmd != 1u) {
            pthread_mutex_unlock(&g_ipc_mtx);
            return -1;
        }
        off += 16u;
        eff_handle = hle_domain_resolve(ds, dom_obj_id);
        if (eff_handle == HLE_HANDLE_NONE) {
            pthread_mutex_unlock(&g_ipc_mtx);
            return -1;
        }
    }
    pthread_mutex_unlock(&g_ipc_mtx);

    if (tls_len < 32u || off + 16u > tls_len) return -1;
    uint32_t magic = 0u, cmd_id = 0u;
    memcpy(&magic, tls_buf + off, 4);
    if (magic != 0x49434653u) return -1; /* "SFCI" */
    memcpy(&cmd_id, tls_buf + off + 8u, 4);

    uint32_t out_handle = 0u;
    uint32_t out_copy_handle = 0u;
    uint32_t out_result = 0u;
    uint8_t payload[HLE_IPC_MAX_PAYLOAD];
    size_t payload_sz = 0u;
    hle_dispatch_cmif_command(
        eff_handle, cmd_id, tls_buf, off, raw_end, tls_len, &bufs,
        &out_handle, &out_copy_handle, &out_result, payload, &payload_sz
    );

    if (is_domain) {
        if (payload_sz > HLE_IPC_MAX_PAYLOAD) return -1;
        if (out_handle != 0u && out_copy_handle != 0u) return -1;
        uint32_t out_obj_id = 0u;
        uint32_t num_out_objs = (out_handle != 0u) ? 1u : 0u;
        size_t pay_aligned = (payload_sz + 3u) & ~(size_t)3u;
        size_t pad_tail = (out_copy_handle != 0u) ? 16u : 8u;
        size_t total_end = 48u + pay_aligned + (size_t)num_out_objs * 4u + pad_tail;
        if (total_end > tls_len) return -1;
        if (out_handle != 0u) {
            pthread_mutex_lock(&g_ipc_mtx);
            HleDomainSession *ds_out = hle_domain_find(handle);
            out_obj_id = ds_out ? hle_domain_add_obj(ds_out, out_handle) : 0u;
            pthread_mutex_unlock(&g_ipc_mtx);
            if (out_obj_id == 0u) return -1;
        }
        uint32_t data_words = (uint32_t)((total_end - pad_tail) / 4u);
        memset(tls_buf, 0, total_end);
        uint32_t rh0 = 0u;
        uint32_t rh1 = out_copy_handle ? ((1u << 31) | data_words) : data_words;
        memcpy(tls_buf + 0, &rh0, 4);
        memcpy(tls_buf + 4, &rh1, 4);
        if (out_copy_handle != 0u) {
            uint32_t shdr = (1u << 1); /* copy_cnt = 1 */
            memcpy(tls_buf + 8, &shdr, 4);
            memcpy(tls_buf + 12, &out_copy_handle, 4);
        }
        memcpy(tls_buf + 16, &num_out_objs, 4);
        uint32_t sfco = 0x4F434653u; /* "SFCO" */
        uint64_t res = (uint64_t)out_result;
        memcpy(tls_buf + 32, &sfco, 4);
        memcpy(tls_buf + 40, &res, 8);
        if (payload_sz > 0u) memcpy(tls_buf + 48, payload, payload_sz);
        if (num_out_objs == 1u) memcpy(tls_buf + 48u + pay_aligned, &out_obj_id, 4);
        if (g_ipc_trace) {
            fprintf(stderr, "[IPC] Domain h=0x%x(0x%x) cmd=%u out_obj=%u out_copy=0x%x res=0x%x\n",
                    handle, eff_handle, cmd_id, out_obj_id, out_copy_handle, out_result);
        }
        return 0;
    }

    if (g_ipc_trace) {
        fprintf(stderr, "[IPC] CMIF h=0x%x cmd=%u out_h=0x%x out_copy=0x%x res=0x%x\n",
                eff_handle, cmd_id, out_handle, out_copy_handle, out_result);
    }
    return hle_emit_cmif_sfco(tls_buf, tls_len, out_handle, out_copy_handle, out_result, payload, payload_sz);
}

static void *hle_thread_trampoline(void *arg) {
    HleThreadSlot *volatile vslot = (HleThreadSlot *)arg;
    HleThreadSlot *s = vslot;

    g_cur_thread_slot = s;
    if (hle_guest_range_ok(s->tls_va, 0x800ULL)) {
        uint8_t *tls_ptr = g_hle_guest_base + s->tls_va;
        uint64_t tpidr_va = s->tls_va + 0x400ULL;
        uint64_t ctx_va = s->tls_va + 0x200ULL;
        uint32_t tid_val = s->thread_id;
        memset(tls_ptr, 0, 0x800u);
        memcpy(tls_ptr + 0x1F0u, &tpidr_va, sizeof(tpidr_va));
        memcpy(tls_ptr + 0x1F8u, &ctx_va, sizeof(ctx_va));
        memcpy(tls_ptr + 0x200u + 0x1B0u, &tid_val, sizeof(tid_val));
    }

    if (setjmp(vslot->exit_jmp) == 0) {
        HleThreadSlot *entry_slot = vslot;
        uint64_t tx[32];
        memset(tx, 0, sizeof(tx));
        tx[0] = entry_slot->arg;
        (void)entry_slot->fn(g_host_api, tx, entry_slot->stack_top);
    }

    s = vslot;
    g_cur_thread_slot = NULL;
    pthread_mutex_lock(&g_sched_mtx);
    s->exited = 1;
    pthread_cond_broadcast(&g_wait_cv);
    pthread_mutex_unlock(&g_sched_mtx);
    return NULL;
}

static void hle_compute_deadline(uint64_t timeout_ns, struct timespec *abs_ts) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    uint64_t add_sec = timeout_ns / 1000000000ULL;
    uint64_t add_nsec = timeout_ns % 1000000000ULL;
    if (add_sec > 31536000ULL) {
        add_sec = 31536000ULL;
        add_nsec = 0;
    }
    abs_ts->tv_sec = now.tv_sec + (time_t)add_sec;
    abs_ts->tv_nsec = now.tv_nsec + (long)add_nsec;
    if (abs_ts->tv_nsec >= 1000000000L) {
        abs_ts->tv_sec += 1;
        abs_ts->tv_nsec -= 1000000000L;
    }
}

static void hle_queue_push_back(HleWaiterNode **head, HleWaiterNode **tail, HleWaiterNode *node) {
    node->prev = *tail;
    node->next = NULL;
    node->linked = 1;
    if (*tail) {
        (*tail)->next = node;
    } else {
        *head = node;
    }
    *tail = node;
}

static void hle_queue_remove(HleWaiterNode **head, HleWaiterNode **tail, HleWaiterNode *node) {
    if (!node->linked) return;
    if (node->prev) {
        node->prev->next = node->next;
    } else {
        *head = node->next;
    }
    if (node->next) {
        node->next->prev = node->prev;
    } else {
        *tail = node->prev;
    }
    node->prev = NULL;
    node->next = NULL;
    node->linked = 0;
}

static HleWaiterNode *hle_queue_find_addr(HleWaiterNode *head, uint64_t addr) {
    for (HleWaiterNode *cur = head; cur != NULL; cur = cur->next) {
        if (cur->addr == addr) return cur;
    }
    return NULL;
}

/* Caller must hold g_arb_mtx and have verified (addr & 3) == 0 && hle_guest_range_ok(addr, 4). */
static void hle_arb_unlock_locked(uint64_t addr) {
    uint32_t *word = (uint32_t *)(g_hle_guest_base + addr);
    HleWaiterNode *first = hle_queue_find_addr(g_mtx_wait_head, addr);
    if (first) {
        hle_queue_remove(&g_mtx_wait_head, &g_mtx_wait_tail, first);
        int has_more = (hle_queue_find_addr(g_mtx_wait_head, addr) != NULL);
        uint32_t next_val = (first->self_tag & ~HLE_WAIT_MASK) | (has_more ? HLE_WAIT_MASK : 0u);
        __atomic_store_n(word, next_val, __ATOMIC_SEQ_CST);
        first->woken = 1;
        pthread_cond_broadcast(&g_arb_cv);
    } else {
        __atomic_store_n(word, 0u, __ATOMIC_SEQ_CST);
    }
}

/* Caller must hold g_arb_mtx. Returns number of waiters woken. */
static int hle_addr_wake_locked(uint64_t addr, int32_t count) {
    int woke = 0;
    HleWaiterNode *cur = g_addr_wait_head;
    while (cur != NULL) {
        HleWaiterNode *next = cur->next;
        if (cur->addr == addr) {
            hle_queue_remove(&g_addr_wait_head, &g_addr_wait_tail, cur);
            cur->woken = 1;
            woke++;
            if (count > 0 && woke >= count) break;
        }
        cur = next;
    }
    return woke;
}

/* Caller must hold g_sched_mtx. */
static HleTransferMemSlot *hle_find_tmem_slot_locked(uint32_t handle) {
    if (handle == 0u) return NULL;
    for (size_t i = 0; i < HLE_MAX_TMEMS; i++) {
        if (g_tmems[i].active && g_tmems[i].handle == handle) {
            return &g_tmems[i];
        }
    }
    return NULL;
}

/* Caller must hold g_sched_mtx. */
static HleThreadSlot *hle_find_thread_slot_locked(uint32_t handle) {
    if (handle == 0u) return NULL;
    for (size_t i = 0; i < HLE_MAX_THREADS; i++) {
        if (g_threads[i].in_use && g_threads[i].handle == handle) {
            return &g_threads[i];
        }
    }
    return NULL;
}

static int32_t hle_pick_core(int32_t ideal, uint64_t mask) {
    uint64_t eff = mask & 0x7ULL;
    if (eff == 0ULL) eff = 0x7ULL;
    if (ideal >= 0 && ideal <= 2 && ((eff >> (uint32_t)ideal) & 1ULL) != 0ULL) {
        return ideal;
    }
    for (int32_t c = 0; c <= 2; c++) {
        if ((eff & (1ULL << (uint32_t)c)) != 0ULL) {
            return c;
        }
    }
    return 0;
}

/* Caller must hold g_sched_mtx. */
static int hle_resolve_thread_core_ptrs_locked(
    uint32_t th,
    int32_t **out_ideal,
    uint64_t **out_mask,
    int32_t **out_core
) {
    if (th == 0xFFFF8000u) {
        if (g_cur_thread_slot) {
            *out_ideal = &g_cur_thread_slot->ideal_core;
            *out_mask = &g_cur_thread_slot->affinity_mask;
            if (out_core) *out_core = &g_cur_thread_slot->current_core;
        } else {
            *out_ideal = &g_main_ideal_core;
            *out_mask = &g_main_affinity_mask;
            if (out_core) *out_core = &g_main_current_core;
        }
        return 1;
    }
    if (th == HLE_HANDLE_MAIN_THREAD) {
        *out_ideal = &g_main_ideal_core;
        *out_mask = &g_main_affinity_mask;
        if (out_core) *out_core = &g_main_current_core;
        return 1;
    }
    HleThreadSlot *ts = hle_find_thread_slot_locked(th);
    if (!ts) return 0;
    *out_ideal = &ts->ideal_core;
    *out_mask = &ts->affinity_mask;
    if (out_core) *out_core = &ts->current_core;
    return 1;
}

/* Caller must hold g_sched_mtx. */
static HleEventSlot *hle_find_event_slot_locked(uint32_t handle) {
    if (handle == 0u) return NULL;
    for (size_t i = 0; i < HLE_MAX_EVENTS; i++) {
        if (g_events[i].active && g_events[i].handle == handle) {
            return &g_events[i];
        }
    }
    return NULL;
}

/* Caller must hold g_sched_mtx. */
static int hle_handle_is_ready_locked(uint32_t handle) {
    if (handle == HLE_HANDLE_MAIN_THREAD) return 0;
    HleThreadSlot *slot = hle_find_thread_slot_locked(handle);
    if (slot) return slot->exited != 0;
    HleEventSlot *ev = hle_find_event_slot_locked(handle);
    if (ev) return ev->signaled != 0;
    return 1;
}

static void hle_event_signal(uint32_t handle) {
    pthread_mutex_lock(&g_sched_mtx);
    HleEventSlot *ev = hle_find_event_slot_locked(handle);
    if (ev) {
        ev->signaled = 1;
        if (ev->peer_handle) {
            HleEventSlot *pev = hle_find_event_slot_locked(ev->peer_handle);
            if (pev) pev->signaled = 1;
        }
        pthread_cond_broadcast(&g_wait_cv);
    }
    pthread_mutex_unlock(&g_sched_mtx);
}

static void hle_event_clear(uint32_t handle) {
    pthread_mutex_lock(&g_sched_mtx);
    HleEventSlot *ev = hle_find_event_slot_locked(handle);
    if (ev) {
        ev->signaled = 0;
        if (ev->peer_handle) {
            HleEventSlot *pev = hle_find_event_slot_locked(ev->peer_handle);
            if (pev) pev->signaled = 0;
        }
    }
    if (handle == HLE_HANDLE_VI_VSYNC_EVENT) {
        hle_ensure_vsync_ticker_locked();
    }
    pthread_mutex_unlock(&g_sched_mtx);
}

void hle_kernel_signal_event(uint32_t handle) {
    pthread_once(&g_sync_once, hle_sync_init_once);
    hle_event_signal(handle);
}

void hle_kernel_set_program_id(uint64_t tid) {
    __atomic_store_n(&g_program_id, (tid != 0ULL) ? tid : 0x0100000000001000ULL, __ATOMIC_RELEASE);
}

static void hle_pl_wr_be16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)(v & 0xFFu);
}

static void hle_pl_wr_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static uint32_t hle_pl_ttf_checksum(const uint8_t *p, size_t len) {
    uint32_t sum = 0u;
    size_t padded = (len + 3u) & ~(size_t)3u;
    for (size_t i = 0u; i < padded; i += 4u) {
        uint32_t w = ((uint32_t)p[i + 0u] << 24) |
                     ((uint32_t)p[i + 1u] << 16) |
                     ((uint32_t)p[i + 2u] << 8) |
                     ((uint32_t)p[i + 3u]);
        sum += w;
    }
    return sum;
}

static uint32_t g_pl_font_size = HLE_PL_FONT_SIZE;

static int hle_pl_try_open_ttf(const char *path, size_t max_bytes, uint32_t *out_size, uint8_t hdr4[4]) {
    if (!path || path[0] == '\0' || !out_size || !hdr4) return -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_BINARY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < 12 ||
        (uint64_t)st.st_size > (uint64_t)max_bytes ||
        (uint64_t)st.st_size > (uint64_t)HLE_PL_SHMEM_SIZE) {
        close(fd);
        return -1;
    }
    ssize_t n = read(fd, hdr4, 4u);
    if (n != 4) {
        close(fd);
        return -1;
    }
    uint32_t magic = ((uint32_t)hdr4[0] << 24) |
                     ((uint32_t)hdr4[1] << 16) |
                     ((uint32_t)hdr4[2] << 8) |
                     (uint32_t)hdr4[3];
    /* Accept plain TrueType/OpenType sfnt only; reject BFTTF or non-font files. */
    if (magic != 0x00010000u && magic != 0x74727565u && magic != 0x4F54544Fu) {
        close(fd);
        return -1;
    }
    *out_size = (uint32_t)st.st_size;
    return fd;
}

static int hle_pl_resolve_font_fd(size_t max_bytes, uint32_t *out_size, uint8_t hdr4[4]) {
    static const char *const kSteamOsFontPaths[] = {
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    };
    const char *env_path = getenv("RECOMPDECK_SHARED_FONT_PATH");
    if (env_path != NULL) {
        if (env_path[0] == '\0' || strcmp(env_path, "none") == 0) {
            return -1;
        }
        return hle_pl_try_open_ttf(env_path, max_bytes, out_size, hdr4);
    }
    for (size_t i = 0u; i < sizeof(kSteamOsFontPaths) / sizeof(kSteamOsFontPaths[0]); i++) {
        int fd = hle_pl_try_open_ttf(kSteamOsFontPaths[i], max_bytes, out_size, hdr4);
        if (fd >= 0) {
            return fd;
        }
    }
    return -1;
}

uint32_t hle_pl_get_font_size(void) {
    uint32_t fsz = 0u;
    uint8_t hdr4[4] = {0};
    int fd = hle_pl_resolve_font_fd(HLE_PL_SHMEM_SIZE, &fsz, hdr4);
    if (fd >= 0) {
        close(fd);
        __atomic_store_n(&g_pl_font_size, fsz, __ATOMIC_RELEASE);
        return fsz;
    }
    __atomic_store_n(&g_pl_font_size, HLE_PL_FONT_SIZE, __ATOMIC_RELEASE);
    return HLE_PL_FONT_SIZE;
}

/* Seed pl:u shared memory with an installed SteamOS/Linux TTF font, or fall back to minimal stub sfnt. */
static void hle_populate_pl_shm(uint8_t *dst, size_t size) {
    if (!dst || size < HLE_PL_FONT_SIZE) return;

    uint32_t fsz = 0u;
    uint8_t hdr4[4] = {0};
    int fd = hle_pl_resolve_font_fd(size, &fsz, hdr4);
    if (fd >= 0) {
        memcpy(dst, hdr4, 4u);
        size_t pos = 4u;
        int ok = 1;
        while (pos < (size_t)fsz) {
            ssize_t got = read(fd, dst + pos, (size_t)fsz - pos);
            if (got < 0) {
                if (errno == EINTR) continue;
                ok = 0;
                break;
            }
            if (got == 0) {
                ok = 0;
                break;
            }
            pos += (size_t)got;
        }
        close(fd);
        if (ok) {
            if ((size_t)fsz < HLE_PL_FONT_SIZE) {
                memset(dst + fsz, 0, (size_t)HLE_PL_FONT_SIZE - (size_t)fsz);
            }
            __atomic_store_n(&g_pl_font_size, fsz, __ATOMIC_RELEASE);
            return;
        }
    }

    __atomic_store_n(&g_pl_font_size, HLE_PL_FONT_SIZE, __ATOMIC_RELEASE);
    memset(dst, 0, HLE_PL_FONT_SIZE);

    static const char *const tags[9] = {
        "cmap", "glyf", "head", "hhea", "hmtx", "loca", "maxp", "name", "post"
    };
    static const uint32_t lengths[9] = {
        36u, 4u, 54u, 36u, 4u, 4u, 32u, 6u, 32u
    };
    uint32_t offsets[9];
    uint32_t cur = 12u + 9u * 16u; /* sfnt header + 9 table directory records */
    for (size_t i = 0u; i < 9u; i++) {
        offsets[i] = cur;
        cur += (lengths[i] + 3u) & ~3u;
    }

    /* Offset table: sfntVersion=0x00010000, numTables=9, searchRange=128, entrySelector=3, rangeShift=16 */
    hle_pl_wr_be32(dst + 0, 0x00010000u);
    hle_pl_wr_be16(dst + 4, 9u);
    hle_pl_wr_be16(dst + 6, 128u);
    hle_pl_wr_be16(dst + 8, 3u);
    hle_pl_wr_be16(dst + 10, 16u);

    /* 0: cmap (format 4, single sentinel segment 0xFFFF..0xFFFF -> glyph 0) */
    uint8_t *cmap = dst + offsets[0];
    hle_pl_wr_be16(cmap + 0, 0u);
    hle_pl_wr_be16(cmap + 2, 1u);
    hle_pl_wr_be16(cmap + 4, 3u);
    hle_pl_wr_be16(cmap + 6, 1u);
    hle_pl_wr_be32(cmap + 8, 12u);
    hle_pl_wr_be16(cmap + 12, 4u);
    hle_pl_wr_be16(cmap + 14, 24u);
    hle_pl_wr_be16(cmap + 16, 0u);
    hle_pl_wr_be16(cmap + 18, 2u);
    hle_pl_wr_be16(cmap + 20, 2u);
    hle_pl_wr_be16(cmap + 22, 0u);
    hle_pl_wr_be16(cmap + 24, 0u);
    hle_pl_wr_be16(cmap + 26, 0xFFFFu);
    hle_pl_wr_be16(cmap + 28, 0u);
    hle_pl_wr_be16(cmap + 30, 0xFFFFu);
    hle_pl_wr_be16(cmap + 32, 1u);
    hle_pl_wr_be16(cmap + 34, 0u);

    /* 2: head */
    uint8_t *head = dst + offsets[2];
    hle_pl_wr_be32(head + 0, 0x00010000u);
    hle_pl_wr_be32(head + 4, 0x00010000u);
    hle_pl_wr_be32(head + 12, 0x5F0F3CF5u);
    hle_pl_wr_be16(head + 16, 3u);
    hle_pl_wr_be16(head + 18, 1000u);
    hle_pl_wr_be16(head + 40, 500u);
    hle_pl_wr_be16(head + 42, 700u);
    hle_pl_wr_be16(head + 46, 8u);
    hle_pl_wr_be16(head + 48, 2u);

    /* 3: hhea */
    uint8_t *hhea = dst + offsets[3];
    hle_pl_wr_be32(hhea + 0, 0x00010000u);
    hle_pl_wr_be16(hhea + 4, 800u);
    hle_pl_wr_be16(hhea + 6, (uint16_t)(int16_t)(-200));
    hle_pl_wr_be16(hhea + 10, 500u);
    hle_pl_wr_be16(hhea + 16, 500u);
    hle_pl_wr_be16(hhea + 18, 1u);
    hle_pl_wr_be16(hhea + 34, 1u);

    /* 4: hmtx */
    hle_pl_wr_be16(dst + offsets[4] + 0, 500u);

    /* 6: maxp */
    uint8_t *maxp = dst + offsets[6];
    hle_pl_wr_be32(maxp + 0, 0x00010000u);
    hle_pl_wr_be16(maxp + 4, 1u);

    /* 7: name */
    hle_pl_wr_be16(dst + offsets[7] + 4, 6u);

    /* 8: post */
    uint8_t *post = dst + offsets[8];
    hle_pl_wr_be32(post + 0, 0x00030000u);
    hle_pl_wr_be16(post + 8, (uint16_t)(int16_t)(-100));
    hle_pl_wr_be16(post + 10, 50u);

    /* Table directory + checksums */
    for (size_t i = 0u; i < 9u; i++) {
        uint8_t *rec = dst + 12u + i * 16u;
        memcpy(rec + 0, tags[i], 4);
        hle_pl_wr_be32(rec + 4, hle_pl_ttf_checksum(dst + offsets[i], lengths[i]));
        hle_pl_wr_be32(rec + 8, offsets[i]);
        hle_pl_wr_be32(rec + 12, lengths[i]);
    }
    uint32_t whole_sum = hle_pl_ttf_checksum(dst, cur);
    hle_pl_wr_be32(head + 8, (uint32_t)(0xB1B0AFBAu - whole_sum));
}

uint64_t hle_svc_dispatch(uint32_t svc_id, uint64_t *x) {
    if (!x) return 0xF001ULL;
    pthread_once(&g_sync_once, hle_sync_init_once);
    switch (svc_id) {
        case HLE_SVC_SET_HEAP_SIZE: {
            uint64_t req_size = x[1];
            if ((req_size & 0x1FFFFFULL) != 0ULL || req_size > HLE_GUEST_HEAP_MAX_SIZE) {
                x[0] = HLE_RESULT_INVALID_PARAM;
                return HLE_RESULT_INVALID_PARAM;
            }
            pthread_mutex_lock(&g_sched_mtx);
            g_heap_size = req_size;
            pthread_mutex_unlock(&g_sched_mtx);
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcSetHeapSize(size=0x%llx) -> 0x%llx\n",
                        (unsigned long long)req_size, (unsigned long long)HLE_GUEST_HEAP_BASE);
            }
            x[0] = 0;
            x[1] = HLE_GUEST_HEAP_BASE;
            return 0;
        }
        case HLE_SVC_SET_MEMORY_PERMISSION:
        case HLE_SVC_SET_PROCESS_MEMORY_PERMISSION:
            /* Guest arena windows are already PROT_READ|PROT_WRITE host-side;
               permission changes are no-ops here (nn::ro::ProtectRelro). */
            x[0] = 0;
            return 0;
        case HLE_SVC_MAP_MEMORY: {
            /* svcMapMemory(dst=x0, src=x1, size=x2): both ranges live in the
               same arena, so this is a host memmove when mapped.  For the stack
               alias region [0x70200000, 0x80000000), reserve the slot first, copy
               bytes before publishing mapped=1 so readers never observe half-copied
               alias memory, and reject overlaps cleanly. */
            uint64_t dst = x[0];
            uint64_t src = x[1];
            uint64_t sz = x[2];
            if (sz > 0ULL && sz < (1ULL << 32) &&
                hle_guest_range_ok(dst, sz) && hle_guest_range_ok(src, sz)) {
                uint64_t stack_end = HLE_GUEST_STACK_BASE + HLE_GUEST_STACK_REGION_SIZE;
                uint64_t main_end = HLE_GUEST_STACK_BASE + HLE_GUEST_MAIN_STACK_SIZE;
                uint64_t dst_end = dst + sz;
                HleMappedAlias *reserved_slot = NULL;
                uint64_t reserved_gen = 0ULL;
                if (dst >= HLE_GUEST_STACK_BASE && dst < stack_end) {
                    if (dst_end < dst || dst_end > stack_end || dst < main_end) {
                        x[0] = HLE_RESULT_INVALID_ADDR;
                        return HLE_RESULT_INVALID_ADDR;
                    }
                    pthread_mutex_lock(&g_sched_mtx);
                    int conflict = 0;
                    for (size_t i = 0; i < HLE_MAX_MAPPED_ALIASES; i++) {
                        if (g_mapped_aliases[i].active) {
                            uint64_t a_start = g_mapped_aliases[i].dst;
                            uint64_t a_end = a_start + g_mapped_aliases[i].size;
                            if (dst < a_end && a_start < dst_end) {
                                conflict = 1;
                                break;
                            }
                        } else if (!reserved_slot) {
                            reserved_slot = &g_mapped_aliases[i];
                        }
                    }
                    if (conflict || !reserved_slot) {
                        pthread_mutex_unlock(&g_sched_mtx);
                        uint64_t err = conflict ? HLE_RESULT_INVALID_ADDR : HLE_RESULT_OUT_OF_RESOURCE;
                        x[0] = err;
                        return err;
                    }
                    reserved_gen = g_alias_gen++;
                    reserved_slot->active = 1;
                    reserved_slot->mapped = 0;
                    reserved_slot->dst = dst;
                    reserved_slot->src = src;
                    reserved_slot->size = sz;
                    reserved_slot->gen = reserved_gen;
                    pthread_mutex_unlock(&g_sched_mtx);
                }
                memmove(g_hle_guest_base + dst, g_hle_guest_base + src, (size_t)sz);
                if (reserved_slot) {
                    pthread_mutex_lock(&g_sched_mtx);
                    if (reserved_slot->active && reserved_slot->gen == reserved_gen) {
                        reserved_slot->mapped = 1;
                    }
                    pthread_mutex_unlock(&g_sched_mtx);
                }
                if (g_ipc_trace) {
                    fprintf(stderr, "[IPC] svcMapMemory(dst=0x%llx, src=0x%llx, size=0x%llx) -> 0x0\n",
                            (unsigned long long)dst, (unsigned long long)src, (unsigned long long)sz);
                }
                x[0] = 0;
                return 0;
            }
            fprintf(stderr, "[HLE] svcMapMemory unmapped range dst=0x%llx src=0x%llx size=0x%llx\n",
                    (unsigned long long)dst, (unsigned long long)src, (unsigned long long)sz);
            x[0] = HLE_RESULT_INVALID_ADDR;
            return HLE_RESULT_INVALID_ADDR;
        }
        case HLE_SVC_UNMAP_MEMORY: {
            /* svcUnmapMemory(dst=x0, src=x1, size=x2): require an active mapped alias
               whose dst, src, and size all match before zeroing and freeing the slot. */
            uint64_t dst = x[0];
            uint64_t src = x[1];
            uint64_t sz = x[2];
            if (sz == 0ULL || sz >= (1ULL << 32) || !hle_guest_range_ok(dst, sz)) {
                x[0] = HLE_RESULT_INVALID_ADDR;
                return HLE_RESULT_INVALID_ADDR;
            }
            pthread_mutex_lock(&g_sched_mtx);
            HleMappedAlias *slot = NULL;
            uint64_t slot_gen = 0ULL;
            for (size_t i = 0; i < HLE_MAX_MAPPED_ALIASES; i++) {
                if (g_mapped_aliases[i].active && g_mapped_aliases[i].mapped &&
                    g_mapped_aliases[i].dst == dst && g_mapped_aliases[i].src == src &&
                    g_mapped_aliases[i].size == sz) {
                    slot = &g_mapped_aliases[i];
                    slot_gen = slot->gen;
                    slot->mapped = 0; /* Keep active=1 while zeroing so no map reuses the range early. */
                    break;
                }
            }
            pthread_mutex_unlock(&g_sched_mtx);
            if (!slot) {
                x[0] = HLE_RESULT_INVALID_ADDR;
                return HLE_RESULT_INVALID_ADDR;
            }
            memset(g_hle_guest_base + dst, 0, (size_t)sz);
            pthread_mutex_lock(&g_sched_mtx);
            if (slot->active && slot->gen == slot_gen) {
                memset(slot, 0, sizeof(*slot));
            }
            pthread_mutex_unlock(&g_sched_mtx);
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcUnmapMemory(dst=0x%llx, src=0x%llx, size=0x%llx) -> 0x0\n",
                        (unsigned long long)dst, (unsigned long long)src, (unsigned long long)sz);
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_QUERY_MEMORY: {
            /* svcQueryMemory(info*=x0, addr=x2): write the 40-byte MemoryInfo
               (base,size,state,attr,perm,type) through x0; PageInfo comes
               back in register x1 (real kernel ABI — x1 is NOT a pointer).
               The stack region [0x70000000, 0x80000000) reports main stack (2 MiB)
               as mapped and [0x70200000, 0x80000000) as Free except active aliases;
               the heap region [0x1000000000, +4 GiB) reports committed vs Free. */
            uint64_t addr = x[2] & ~0xFFFULL;
            uint64_t size = 0x1000;
            uint32_t state = 0x02, perm = 0x03; /* in-window: IPC/RW */
            uint64_t stack_end = HLE_GUEST_STACK_BASE + HLE_GUEST_STACK_REGION_SIZE;
            uint64_t main_end = HLE_GUEST_STACK_BASE + HLE_GUEST_MAIN_STACK_SIZE;
            uint64_t heap_max_end = HLE_GUEST_HEAP_BASE + HLE_GUEST_HEAP_MAX_SIZE;
            if (addr >= HLE_GUEST_STACK_BASE && addr < stack_end) {
                if (addr < main_end) {
                    size = main_end - addr;
                    state = 0x02;
                    perm = 0x03;
                } else {
                    int mapped = 0;
                    uint64_t span_end = stack_end;
                    pthread_mutex_lock(&g_sched_mtx);
                    for (size_t i = 0; i < HLE_MAX_MAPPED_ALIASES; i++) {
                        if (!g_mapped_aliases[i].active || !g_mapped_aliases[i].mapped) continue;
                        uint64_t a_start = g_mapped_aliases[i].dst;
                        uint64_t a_end = a_start + g_mapped_aliases[i].size;
                        if (addr >= a_start && addr < a_end) {
                            mapped = 1;
                            span_end = a_end;
                            break;
                        }
                        if (a_start > addr && a_start < span_end) {
                            span_end = a_start;
                        }
                    }
                    pthread_mutex_unlock(&g_sched_mtx);
                    size = span_end - addr;
                    state = mapped ? 0x02u : 0x00u;
                    perm = mapped ? 0x03u : 0x00u;
                }
            } else if (addr >= HLE_GUEST_HEAP_BASE && addr < heap_max_end) {
                pthread_mutex_lock(&g_sched_mtx);
                uint64_t committed = (g_heap_size <= HLE_GUEST_HEAP_MAX_SIZE) ? g_heap_size : HLE_GUEST_HEAP_MAX_SIZE;
                pthread_mutex_unlock(&g_sched_mtx);
                uint64_t heap_end = HLE_GUEST_HEAP_BASE + committed;
                if (addr < heap_end) {
                    size = heap_end - addr;
                    state = 0x02u;
                    perm = 0x03u;
                } else {
                    size = heap_max_end - addr;
                    state = 0x00u;
                    perm = 0x00u;
                }
            } else {
                int found = 0;
                uint64_t next = 0;
                if ((const void *)GUEST_WINDOWS != NULL && &GUEST_WINDOWS_COUNT != NULL) {
                    for (size_t wi = 0; wi < GUEST_WINDOWS_COUNT; wi++) {
                        uint64_t wb = GUEST_WINDOWS[wi].base, ws = GUEST_WINDOWS[wi].size;
                        if (addr >= wb && addr - wb < ws) { size = ws - (addr - wb); found = 1; break; }
                        if (wb > addr && (next == 0 || wb < next)) next = wb;
                    }
                }
                if (!found) {
                    uint64_t dyn_sz = 0, dyn_next = 0;
                    uint32_t dyn_st = 0, dyn_perm = 0;
                    if (hle_mem_query(addr, &dyn_sz, &dyn_st, &dyn_perm, &dyn_next)) {
                        size = dyn_sz;
                        state = dyn_st;
                        perm = dyn_perm;
                    } else {
                        if (dyn_next > addr && (next == 0 || dyn_next < next)) next = dyn_next;
                        state = 0x00; perm = 0x00;
                        size = next ? (next - addr) : 0x10000;
                    }
                }
            }
            if (x[0] && hle_guest_range_ok(x[0], 40)) {
                uint8_t *info = g_hle_guest_base + x[0];
                memset(info, 0, 40);
                memcpy(info + 0, &addr, 8);
                memcpy(info + 8, &size, 8);
                memcpy(info + 16, &state, 4);
                memcpy(info + 24, &perm, 4);
            }
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcQueryMemory(addr=0x%llx) -> state=0x%x size=0x%llx\n",
                        (unsigned long long)addr, state, (unsigned long long)size);
            }
            x[0] = 0;
            x[1] = 0; /* PageInfo register return */
            return 0;
        }
        case HLE_SVC_EXIT_PROCESS:
            /* svcExitProcess never returns to the caller. Flush stdio and exit
               the runner with success; save-data durability is the guest's job
               via api->flush_saves() (atomic_save journal) before exiting. */
            fprintf(stderr, "[HLE] svcExitProcess\n");
            fflush(stderr);
            _exit(0);
        case HLE_SVC_CREATE_THREAD: {
            pthread_mutex_lock(&g_sched_mtx);
            HleThreadSlot *slot = NULL;
            size_t slot_idx = 0;
            for (size_t i = 0; i < HLE_MAX_THREADS; i++) {
                if (!g_threads[i].in_use) {
                    slot = &g_threads[i];
                    slot_idx = i;
                    break;
                }
            }
            if (!slot) {
                /* Reclaim an exited closed/orphaned slot outside g_sched_mtx. */
                pthread_t orphan_tid = 0;
                int has_orphan = 0;
                for (size_t i = 0; i < HLE_MAX_THREADS; i++) {
                    if (g_threads[i].in_use && g_threads[i].closed && g_threads[i].exited &&
                        g_threads[i].has_pthread && !g_threads[i].joined) {
                        g_threads[i].joined = 1;
                        orphan_tid = g_threads[i].tid;
                        slot = &g_threads[i];
                        slot_idx = i;
                        has_orphan = 1;
                        break;
                    }
                }
                if (has_orphan) {
                    pthread_mutex_unlock(&g_sched_mtx);
                    if (!pthread_equal(orphan_tid, pthread_self())) {
                        pthread_join(orphan_tid, NULL);
                    }
                    pthread_mutex_lock(&g_sched_mtx);
                    if (__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                        pthread_mutex_unlock(&g_sched_mtx);
                        if (hle_can_leave_guest_thread()) {
                            hle_leave_guest_thread();
                        }
                        x[0] = HLE_RESULT_OUT_OF_RESOURCE;
                        return HLE_RESULT_OUT_OF_RESOURCE;
                    }
                }
            }
            if (!slot || __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                int shutting = __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE);
                pthread_mutex_unlock(&g_sched_mtx);
                if (shutting && hle_can_leave_guest_thread()) {
                    hle_leave_guest_thread();
                }
                x[0] = HLE_RESULT_OUT_OF_RESOURCE;
                return HLE_RESULT_OUT_OF_RESOURCE;
            }
            memset(slot, 0, sizeof(*slot));
            slot->in_use = 1;
            slot->handle = slot->thread_id = g_next_thread_handle++;
            int32_t req_prio = (int32_t)x[4];
            slot->priority = (req_prio >= 0 && req_prio <= 63) ? req_prio : 44;
            int32_t req_core = (int32_t)x[5];
            if (req_core >= 0 && req_core <= 2) {
                slot->ideal_core = req_core;
                slot->affinity_mask = (1ULL << (uint32_t)req_core);
                __atomic_store_n(&slot->current_core, req_core, __ATOMIC_RELEASE);
            } else {
                slot->ideal_core = -1;
                slot->affinity_mask = 0x7ULL;
                __atomic_store_n(&slot->current_core, 0, __ATOMIC_RELEASE);
            }
            slot->entry_pc = x[1];
            slot->arg = x[2];
            slot->stack_top = x[3];
            slot->tls_va = HLE_GUEST_TLS_BASE + 0x1000ULL + (uint64_t)slot_idx * 0x800ULL;
            uint32_t out_handle = slot->handle;
            pthread_mutex_unlock(&g_sched_mtx);
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcCreateThread(entry=0x%llx, arg=0x%llx, sp=0x%llx, prio=%lld, core=%lld) -> h=0x%x\n",
                        (unsigned long long)x[1], (unsigned long long)x[2], (unsigned long long)x[3],
                        (long long)(int32_t)x[4], (long long)(int32_t)x[5], out_handle);
            }
            x[0] = 0;
            x[1] = out_handle;
            return 0;
        }
        case HLE_SVC_START_THREAD: {
            uint32_t req_h = (uint32_t)x[0];
            pthread_mutex_lock(&g_sched_mtx);
            if (__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                pthread_mutex_unlock(&g_sched_mtx);
                if (hle_can_leave_guest_thread()) {
                    hle_leave_guest_thread();
                }
                if (g_ipc_trace) {
                    fprintf(stderr, "[IPC] svcStartThread(h=0x%x) -> res=0x%llx\n",
                            req_h, (unsigned long long)HLE_RESULT_INVALID_STATE);
                }
                x[0] = HLE_RESULT_INVALID_STATE;
                return HLE_RESULT_INVALID_STATE;
            }
            HleThreadSlot *slot = hle_find_thread_slot_locked(req_h);
            if (!slot || slot->started) {
                pthread_mutex_unlock(&g_sched_mtx);
                if (g_ipc_trace) {
                    fprintf(stderr, "[IPC] svcStartThread(h=0x%x) -> res=0x%llx\n",
                            req_h, (unsigned long long)HLE_RESULT_INVALID_STATE);
                }
                x[0] = HLE_RESULT_INVALID_STATE;
                return HLE_RESULT_INVALID_STATE;
            }
            if (slot->entry_pc == 0 || !g_lookup_fn || !g_host_api) {
                slot->started = 1;
                slot->exited = 1;
                pthread_cond_broadcast(&g_wait_cv);
                pthread_mutex_unlock(&g_sched_mtx);
                if (g_ipc_trace) {
                    fprintf(stderr, "[IPC] svcStartThread(h=0x%x) -> res=0x%llx\n", req_h, 0ULL);
                }
                x[0] = 0;
                return 0;
            }
            hle_guest_fn_t fn = g_lookup_fn(slot->entry_pc);
            if (!fn || slot->stack_top == 0) {
                pthread_mutex_unlock(&g_sched_mtx);
                if (g_ipc_trace) {
                    fprintf(stderr, "[IPC] svcStartThread(h=0x%x) -> res=0x%llx\n",
                            req_h, (unsigned long long)HLE_RESULT_INVALID_ADDR);
                }
                x[0] = HLE_RESULT_INVALID_ADDR;
                return HLE_RESULT_INVALID_ADDR;
            }
            slot->fn = fn;
            slot->started = 1;
            {
                const char *compat = getenv("RECOMPDECK_SINGLE_THREAD_TLS_COMPAT");
                if (compat && strcmp(compat, "1") == 0) {
                    slot->exited = 1;
                    pthread_cond_broadcast(&g_wait_cv);
                    pthread_mutex_unlock(&g_sched_mtx);
                    if (g_ipc_trace) {
                        fprintf(stderr, "[IPC] svcStartThread(h=0x%x, single_thread_compat=1) -> res=0x0\n",
                                req_h);
                    }
                    x[0] = 0;
                    return 0;
                }
            }
            if (pthread_create(&slot->tid, NULL, hle_thread_trampoline, slot) != 0) {
                slot->started = 0;
                slot->fn = NULL;
                pthread_mutex_unlock(&g_sched_mtx);
                if (g_ipc_trace) {
                    fprintf(stderr, "[IPC] svcStartThread(h=0x%x) -> res=0x%llx\n",
                            req_h, (unsigned long long)HLE_RESULT_OUT_OF_RESOURCE);
                }
                x[0] = HLE_RESULT_OUT_OF_RESOURCE;
                return HLE_RESULT_OUT_OF_RESOURCE;
            }
            slot->has_pthread = 1;
            pthread_mutex_unlock(&g_sched_mtx);
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcStartThread(h=0x%x) -> res=0x%llx\n", req_h, 0ULL);
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_ARBITRATE_LOCK: {
            uint32_t wait_tag = (uint32_t)x[0];
            uint64_t addr = x[1];
            uint32_t self_tag = (uint32_t)x[2];
            if (addr == 0 || (addr & 3ULL) != 0 || !hle_guest_range_ok(addr, 4ULL)) {
                x[0] = 0;
                return 0;
            }
            pthread_mutex_lock(&g_arb_mtx);
            uint32_t *word = (uint32_t *)(g_hle_guest_base + addr);
            uint32_t cur = __atomic_load_n(word, __ATOMIC_SEQ_CST);
            int should_sleep = 0;
            for (;;) {
                if ((cur & ~HLE_WAIT_MASK) != (wait_tag & ~HLE_WAIT_MASK)) {
                    break;
                }
                if ((cur & HLE_WAIT_MASK) != 0u) {
                    should_sleep = 1;
                    break;
                }
                uint32_t desired = cur | HLE_WAIT_MASK;
                if (__atomic_compare_exchange_n(word, &cur, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                    should_sleep = 1;
                    break;
                }
            }
            if (should_sleep && !__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                HleWaiterNode node;
                memset(&node, 0, sizeof(node));
                node.addr = addr;
                node.self_tag = self_tag;
                hle_queue_push_back(&g_mtx_wait_head, &g_mtx_wait_tail, &node);
                while (!node.woken && !__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                    pthread_cond_wait(&g_arb_cv, &g_arb_mtx);
                }
                hle_queue_remove(&g_mtx_wait_head, &g_mtx_wait_tail, &node);
            }
            pthread_mutex_unlock(&g_arb_mtx);
            if (__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE) && hle_can_leave_guest_thread()) {
                hle_leave_guest_thread();
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_ARBITRATE_UNLOCK: {
            uint64_t addr = x[0];
            if (addr != 0 && (addr & 3ULL) == 0 && hle_guest_range_ok(addr, 4ULL)) {
                pthread_mutex_lock(&g_arb_mtx);
                hle_arb_unlock_locked(addr);
                pthread_mutex_unlock(&g_arb_mtx);
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_WAIT_PROCESS_WIDE_KEY_ATOMIC: {
            uint64_t mutex_va = x[0];
            uint64_t cv_va = x[1];
            uint32_t self_tag = (uint32_t)x[2];
            int64_t timeout = (int64_t)x[3];
            if (mutex_va == 0 || cv_va == 0 || (mutex_va & 3ULL) != 0 || (cv_va & 3ULL) != 0 ||
                !hle_guest_range_ok(mutex_va, 4ULL) || !hle_guest_range_ok(cv_va, 4ULL)) {
                x[0] = 0;
                return 0;
            }
            pthread_mutex_lock(&g_arb_mtx);
            int shutting = __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE);
            if (timeout == 0 || shutting) {
                hle_arb_unlock_locked(mutex_va);
                pthread_mutex_unlock(&g_arb_mtx);
                if (shutting && hle_can_leave_guest_thread()) {
                    hle_leave_guest_thread();
                }
                x[0] = HLE_RESULT_TIMED_OUT;
                return HLE_RESULT_TIMED_OUT;
            }

            uint32_t *cv_word = (uint32_t *)(g_hle_guest_base + cv_va);
            HleWaiterNode cv_node;
            memset(&cv_node, 0, sizeof(cv_node));
            cv_node.addr = cv_va;
            cv_node.self_tag = self_tag;
            hle_queue_push_back(&g_cv_wait_head, &g_cv_wait_tail, &cv_node);
            /* Publish *cv_va = 1 before releasing mutex_va so userland Signal/Broadcast
               fast-paths cannot acquire mutex_va and miss the waiting thread. */
            __atomic_store_n(cv_word, 1u, __ATOMIC_SEQ_CST);
            hle_arb_unlock_locked(mutex_va);

            struct timespec abs_ts;
            if (timeout > 0) {
                hle_compute_deadline((uint64_t)timeout, &abs_ts);
            }
            int timed_out = 0;
            while (!cv_node.woken && !__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                if (timeout < 0) {
                    pthread_cond_wait(&g_arb_cv, &g_arb_mtx);
                } else {
                    int rc = pthread_cond_timedwait(&g_arb_cv, &g_arb_mtx, &abs_ts);
                    if (rc == ETIMEDOUT) {
                        if (!cv_node.woken) timed_out = 1;
                        break;
                    }
                }
            }
            hle_queue_remove(&g_cv_wait_head, &g_cv_wait_tail, &cv_node);
            __atomic_store_n(
                cv_word,
                hle_queue_find_addr(g_cv_wait_head, cv_va) != NULL ? 1u : 0u,
                __ATOMIC_SEQ_CST
            );

            shutting = __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE);
            if (!timed_out && !shutting) {
                uint32_t *mword = (uint32_t *)(g_hle_guest_base + mutex_va);
                for (;;) {
                    if (__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                        shutting = 1;
                        break;
                    }
                    uint32_t cur = __atomic_load_n(mword, __ATOMIC_SEQ_CST);
                    if ((cur & ~HLE_WAIT_MASK) == 0u) {
                        uint32_t desired = (self_tag & ~HLE_WAIT_MASK) | ((cur & HLE_WAIT_MASK) ? HLE_WAIT_MASK : 0u);
                        if (hle_queue_find_addr(g_mtx_wait_head, mutex_va) != NULL) {
                            desired |= HLE_WAIT_MASK;
                        }
                        if (__atomic_compare_exchange_n(mword, &cur, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                            break;
                        }
                        continue;
                    }
                    if ((cur & HLE_WAIT_MASK) == 0u) {
                        uint32_t desired = cur | HLE_WAIT_MASK;
                        if (!__atomic_compare_exchange_n(mword, &cur, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                            continue;
                        }
                    }
                    HleWaiterNode mnode;
                    memset(&mnode, 0, sizeof(mnode));
                    mnode.addr = mutex_va;
                    mnode.self_tag = self_tag;
                    hle_queue_push_back(&g_mtx_wait_head, &g_mtx_wait_tail, &mnode);
                    while (!mnode.woken && !__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                        pthread_cond_wait(&g_arb_cv, &g_arb_mtx);
                    }
                    hle_queue_remove(&g_mtx_wait_head, &g_mtx_wait_tail, &mnode);
                    if (mnode.woken) break;
                }
            }
            shutting = shutting || __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE);
            pthread_mutex_unlock(&g_arb_mtx);
            if (shutting && hle_can_leave_guest_thread()) {
                hle_leave_guest_thread();
            }
            x[0] = timed_out ? HLE_RESULT_TIMED_OUT : 0ULL;
            return x[0];
        }
        case HLE_SVC_SIGNAL_PROCESS_WIDE_KEY: {
            uint64_t cv_va = x[0];
            int32_t count = (int32_t)x[1];
            if (cv_va != 0 && (cv_va & 3ULL) == 0 && hle_guest_range_ok(cv_va, 4ULL)) {
                pthread_mutex_lock(&g_arb_mtx);
                int woke = 0;
                HleWaiterNode *cur = g_cv_wait_head;
                while (cur != NULL) {
                    HleWaiterNode *next = cur->next;
                    if (cur->addr == cv_va) {
                        hle_queue_remove(&g_cv_wait_head, &g_cv_wait_tail, cur);
                        cur->woken = 1;
                        woke++;
                        if (count > 0 && woke >= count) break;
                    }
                    cur = next;
                }
                __atomic_store_n(
                    (uint32_t *)(g_hle_guest_base + cv_va),
                    hle_queue_find_addr(g_cv_wait_head, cv_va) != NULL ? 1u : 0u,
                    __ATOMIC_SEQ_CST
                );
                if (woke > 0) {
                    pthread_cond_broadcast(&g_arb_cv);
                }
                pthread_mutex_unlock(&g_arb_mtx);
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_EXIT_THREAD:
            if (g_cur_thread_slot != NULL) {
                longjmp(g_cur_thread_slot->exit_jmp, 1);
            }
            /* Main thread fallback: return Result=0 so execution continues. */
            fprintf(stderr, "[HLE] svcExitThread (ignored, main thread)\n");
            x[0] = 0;
            return 0;
        case HLE_SVC_SLEEP_THREAD:
            if ((int64_t)x[0] > 0) {
                struct timespec abs_ts;
                hle_compute_deadline((uint64_t)x[0], &abs_ts);
                pthread_mutex_lock(&g_sched_mtx);
                while (!__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                    int rc = pthread_cond_timedwait(&g_wait_cv, &g_sched_mtx, &abs_ts);
                    if (rc == ETIMEDOUT) break;
                }
                int shutting = __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE);
                pthread_mutex_unlock(&g_sched_mtx);
                if (shutting && hle_can_leave_guest_thread()) {
                    hle_leave_guest_thread();
                }
            }
            x[0] = 0;
            return 0;
        case HLE_SVC_GET_THREAD_PRIORITY: {
            uint32_t th = (uint32_t)x[1];
            pthread_mutex_lock(&g_sched_mtx);
            int found = 0;
            int32_t prio = 44;
            if (th == 0xFFFF8000u) {
                prio = g_cur_thread_slot ? g_cur_thread_slot->priority : g_main_thread_prio;
                found = 1;
            } else if (th == HLE_HANDLE_MAIN_THREAD) {
                prio = g_main_thread_prio;
                found = 1;
            } else {
                HleThreadSlot *ts = hle_find_thread_slot_locked(th);
                if (ts) {
                    prio = ts->priority;
                    found = 1;
                }
            }
            pthread_mutex_unlock(&g_sched_mtx);
            if (!found) {
                x[0] = HLE_RESULT_INVALID_HANDLE;
                return HLE_RESULT_INVALID_HANDLE;
            }
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcGetThreadPriority(h=0x%x) -> %d\n", th, prio);
            }
            x[0] = 0;
            x[1] = (uint64_t)(uint32_t)prio;
            return 0;
        }
        case HLE_SVC_SET_THREAD_PRIORITY: {
            uint32_t th = (uint32_t)x[0];
            int32_t prio = (int32_t)x[1];
            if (prio < 0 || prio > 63) {
                x[0] = HLE_RESULT_INVALID_PARAM;
                return HLE_RESULT_INVALID_PARAM;
            }
            pthread_mutex_lock(&g_sched_mtx);
            int found = 0;
            if (th == HLE_HANDLE_MAIN_THREAD) {
                g_main_thread_prio = prio;
                found = 1;
            } else if (th == 0xFFFF8000u) {
                if (g_cur_thread_slot) g_cur_thread_slot->priority = prio;
                else g_main_thread_prio = prio;
                found = 1;
            } else {
                HleThreadSlot *ts = hle_find_thread_slot_locked(th);
                if (ts) {
                    ts->priority = prio;
                    found = 1;
                }
            }
            pthread_mutex_unlock(&g_sched_mtx);
            if (!found) {
                x[0] = HLE_RESULT_INVALID_HANDLE;
                return HLE_RESULT_INVALID_HANDLE;
            }
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcSetThreadPriority(h=0x%x, prio=%d) -> 0x0\n", th, prio);
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_GET_THREAD_CORE_MASK: {
            uint32_t th = (uint32_t)x[2];
            int32_t *ideal_ptr = NULL;
            uint64_t *mask_ptr = NULL;
            int32_t ideal = -1;
            uint64_t mask = 0x7ULL;
            pthread_mutex_lock(&g_sched_mtx);
            int found = hle_resolve_thread_core_ptrs_locked(th, &ideal_ptr, &mask_ptr, NULL);
            if (found) {
                ideal = *ideal_ptr;
                mask = *mask_ptr;
            }
            pthread_mutex_unlock(&g_sched_mtx);
            if (!found) {
                x[0] = HLE_RESULT_INVALID_HANDLE;
                return HLE_RESULT_INVALID_HANDLE;
            }
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcGetThreadCoreMask(h=0x%x) -> ideal=%d, mask=0x%llx\n",
                        th, (int)ideal, (unsigned long long)mask);
            }
            x[0] = 0ULL;
            x[1] = (uint64_t)(uint32_t)ideal;
            x[2] = mask;
            return 0ULL;
        }
        case HLE_SVC_SET_THREAD_CORE_MASK: {
            uint32_t th = (uint32_t)x[0];
            int32_t req_ideal = (int32_t)x[1];
            uint64_t req_mask = x[2];
            if (req_ideal < -3 || req_ideal > 2) {
                if (g_ipc_trace) {
                    fprintf(stderr, "[IPC] svcSetThreadCoreMask(h=0x%x, ideal=%d, mask=0x%llx) -> 0x%llx\n",
                            th, (int)req_ideal, (unsigned long long)req_mask,
                            (unsigned long long)HLE_RESULT_INVALID_HANDLE);
                }
                x[0] = HLE_RESULT_INVALID_HANDLE;
                return HLE_RESULT_INVALID_HANDLE;
            }
            int32_t *ideal_ptr = NULL;
            uint64_t *mask_ptr = NULL;
            int32_t *core_ptr = NULL;
            int32_t new_ideal = -1;
            uint64_t new_mask = 0x7ULL;
            int32_t new_core = 0;
            pthread_mutex_lock(&g_sched_mtx);
            int found = hle_resolve_thread_core_ptrs_locked(th, &ideal_ptr, &mask_ptr, &core_ptr);
            if (found) {
                new_ideal = *ideal_ptr;
                new_mask = *mask_ptr;
                if (req_ideal == -2) {
                    new_ideal = 0;
                    new_mask = ((req_mask & 0x7ULL) != 0ULL) ? (req_mask & 0x7ULL) : 0x7ULL;
                } else {
                    if (req_ideal != -3) {
                        new_ideal = req_ideal;
                    }
                    if ((req_mask & 0x7ULL) != 0ULL) {
                        new_mask = req_mask & 0x7ULL;
                    }
                }
                new_core = hle_pick_core(new_ideal, new_mask);
                *ideal_ptr = new_ideal;
                *mask_ptr = new_mask;
                __atomic_store_n(core_ptr, new_core, __ATOMIC_RELEASE);
            }
            pthread_mutex_unlock(&g_sched_mtx);
            if (!found) {
                if (g_ipc_trace) {
                    fprintf(stderr, "[IPC] svcSetThreadCoreMask(h=0x%x, ideal=%d, mask=0x%llx) -> 0x%llx\n",
                            th, (int)req_ideal, (unsigned long long)req_mask,
                            (unsigned long long)HLE_RESULT_INVALID_HANDLE);
                }
                x[0] = HLE_RESULT_INVALID_HANDLE;
                return HLE_RESULT_INVALID_HANDLE;
            }
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcSetThreadCoreMask(h=0x%x, ideal=%d, mask=0x%llx) -> ideal=%d, mask=0x%llx, core=%d\n",
                        th, (int)req_ideal, (unsigned long long)req_mask,
                        (int)new_ideal, (unsigned long long)new_mask, (int)new_core);
            }
            x[0] = 0ULL;
            return 0ULL;
        }
        case HLE_SVC_GET_CURRENT_PROCESSOR_NUMBER: {
            uint64_t core = (uint64_t)(uint32_t)__atomic_load_n(
                g_cur_thread_slot ? &g_cur_thread_slot->current_core : &g_main_current_core,
                __ATOMIC_ACQUIRE);
            x[0] = core;
            return core;
        }
        case HLE_SVC_SIGNAL_EVENT:
            hle_event_signal((uint32_t)x[0]);
            x[0] = 0;
            return 0;
        case HLE_SVC_CLEAR_EVENT:
        case HLE_SVC_RESET_SIGNAL:
            hle_event_clear((uint32_t)x[0]);
            x[0] = 0;
            return 0;
        case HLE_SVC_MAP_SHARED_MEMORY: {
            uint64_t rc = hle_mem_map_shared((uint32_t)x[0], x[1], x[2], (uint32_t)x[3]);
            if (rc == 0ULL && (uint32_t)x[0] == HLE_HANDLE_PL_SHM &&
                x[2] >= (uint64_t)HLE_PL_FONT_SIZE &&
                hle_guest_range_ok(x[1], x[2])) {
                hle_populate_pl_shm(g_hle_guest_base + x[1], (size_t)x[2]);
            }
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcMapSharedMemory(h=0x%x, addr=0x%llx, size=0x%llx) -> 0x%llx\n",
                        (uint32_t)x[0], (unsigned long long)x[1], (unsigned long long)x[2],
                        (unsigned long long)rc);
            }
            x[0] = rc;
            return rc;
        }
        case HLE_SVC_UNMAP_SHARED_MEMORY: {
            uint64_t rc = hle_mem_unmap_shared((uint32_t)x[0], x[1], x[2]);
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcUnmapSharedMemory(h=0x%x, addr=0x%llx, size=0x%llx) -> 0x%llx\n",
                        (uint32_t)x[0], (unsigned long long)x[1], (unsigned long long)x[2],
                        (unsigned long long)rc);
            }
            x[0] = rc;
            return rc;
        }
        case HLE_SVC_CREATE_TRANSFER_MEMORY: {
            uint64_t addr = x[1], sz = x[2];
            if (sz == 0 || (addr & 0xFFFULL) != 0 || (sz & 0xFFFULL) != 0 ||
                (g_hle_guest_base != NULL && !hle_guest_range_ok(addr, sz))) {
                x[0] = HLE_RESULT_INVALID_ADDR;
                return HLE_RESULT_INVALID_ADDR;
            }
            pthread_mutex_lock(&g_sched_mtx);
            HleTransferMemSlot *free_slot = NULL;
            for (size_t i = 0; i < HLE_MAX_TMEMS; i++) {
                if (!g_tmems[i].active) {
                    free_slot = &g_tmems[i];
                    break;
                }
            }
            if (!free_slot) {
                pthread_mutex_unlock(&g_sched_mtx);
                x[0] = HLE_RESULT_OUT_OF_RESOURCE;
                return HLE_RESULT_OUT_OF_RESOURCE;
            }
            uint32_t th = g_next_tmem_handle++;
            free_slot->active = 1;
            free_slot->mapped = 0;
            free_slot->handle = th;
            free_slot->src_va = addr;
            free_slot->size = sz;
            free_slot->mapped_dst_va = 0;
            pthread_mutex_unlock(&g_sched_mtx);
            x[0] = 0;
            x[1] = th;
            return 0;
        }
        case HLE_SVC_MAP_TRANSFER_MEMORY: {
            uint32_t th = (uint32_t)x[0];
            uint64_t dst_va = x[1];
            uint64_t sz = x[2];
            uint32_t perm = (uint32_t)x[3];
            if ((dst_va & 0xFFFULL) != 0) {
                x[0] = HLE_RESULT_INVALID_ADDR;
                return HLE_RESULT_INVALID_ADDR;
            }
            if (sz == 0 || (sz & 0xFFFULL) != 0) {
                x[0] = 0xCA01ULL;
                return 0xCA01ULL;
            }
            pthread_mutex_lock(&g_sched_mtx);
            HleTransferMemSlot *tslot = hle_find_tmem_slot_locked(th);
            if (!tslot) {
                pthread_mutex_unlock(&g_sched_mtx);
                x[0] = HLE_RESULT_INVALID_HANDLE;
                return HLE_RESULT_INVALID_HANDLE;
            }
            if (tslot->mapped) {
                pthread_mutex_unlock(&g_sched_mtx);
                x[0] = HLE_RESULT_INVALID_STATE;
                return HLE_RESULT_INVALID_STATE;
            }
            if (tslot->size != sz) {
                pthread_mutex_unlock(&g_sched_mtx);
                x[0] = 0xCA01ULL;
                return 0xCA01ULL;
            }
            tslot->mapped = 1;
            tslot->mapped_dst_va = dst_va;
            uint64_t src_va = tslot->src_va;
            pthread_mutex_unlock(&g_sched_mtx);

            uint64_t rc = hle_mem_map_shared(th, dst_va, sz, perm);
            if (rc != 0ULL) {
                pthread_mutex_lock(&g_sched_mtx);
                HleTransferMemSlot *rev = hle_find_tmem_slot_locked(th);
                if (rev && rev->mapped_dst_va == dst_va) {
                    rev->mapped = 0;
                    rev->mapped_dst_va = 0;
                }
                pthread_mutex_unlock(&g_sched_mtx);
                x[0] = rc;
                return rc;
            }
            if (hle_guest_range_ok(src_va, sz) && hle_guest_range_ok(dst_va, sz) && src_va != dst_va) {
                memmove(g_hle_guest_base + dst_va, g_hle_guest_base + src_va, (size_t)sz);
            }
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcMapTransferMemory(h=0x%x, dst=0x%llx, size=0x%llx) -> 0x0\n",
                        th, (unsigned long long)dst_va, (unsigned long long)sz);
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_UNMAP_TRANSFER_MEMORY: {
            uint32_t th = (uint32_t)x[0];
            uint64_t dst_va = x[1];
            uint64_t sz = x[2];
            if ((dst_va & 0xFFFULL) != 0) {
                x[0] = HLE_RESULT_INVALID_ADDR;
                return HLE_RESULT_INVALID_ADDR;
            }
            if (sz == 0 || (sz & 0xFFFULL) != 0) {
                x[0] = 0xCA01ULL;
                return 0xCA01ULL;
            }
            pthread_mutex_lock(&g_sched_mtx);
            HleTransferMemSlot *tslot = hle_find_tmem_slot_locked(th);
            if (!tslot) {
                pthread_mutex_unlock(&g_sched_mtx);
                x[0] = HLE_RESULT_INVALID_HANDLE;
                return HLE_RESULT_INVALID_HANDLE;
            }
            if (!tslot->mapped || tslot->mapped_dst_va != dst_va || tslot->size != sz) {
                pthread_mutex_unlock(&g_sched_mtx);
                x[0] = HLE_RESULT_INVALID_STATE;
                return HLE_RESULT_INVALID_STATE;
            }
            uint64_t src_va = tslot->src_va;
            pthread_mutex_unlock(&g_sched_mtx);

            if (hle_guest_range_ok(src_va, sz) && hle_guest_range_ok(dst_va, sz) && src_va != dst_va) {
                memmove(g_hle_guest_base + src_va, g_hle_guest_base + dst_va, (size_t)sz);
            }
            uint64_t rc = hle_mem_unmap_shared(th, dst_va, sz);
            if (rc == 0ULL) {
                pthread_mutex_lock(&g_sched_mtx);
                HleTransferMemSlot *done = hle_find_tmem_slot_locked(th);
                if (done && done->mapped_dst_va == dst_va) {
                    done->mapped = 0;
                    done->mapped_dst_va = 0;
                }
                pthread_mutex_unlock(&g_sched_mtx);
            }
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcUnmapTransferMemory(h=0x%x, dst=0x%llx, size=0x%llx) -> 0x%llx\n",
                        th, (unsigned long long)dst_va, (unsigned long long)sz, (unsigned long long)rc);
            }
            x[0] = rc;
            return rc;
        }
        case HLE_SVC_CLOSE_HANDLE: {
            uint32_t h = (uint32_t)x[0];
            pthread_t join_tid = 0;
            int do_join = 0;
            uint64_t tmem_unmap_dst = 0, tmem_unmap_src = 0, tmem_unmap_sz = 0;
            int do_tmem_unmap = 0;
            pthread_mutex_lock(&g_sched_mtx);
            HleThreadSlot *slot = hle_find_thread_slot_locked(h);
            if (slot) {
                slot->closed = 1;
                if (!slot->has_pthread) {
                    memset(slot, 0, sizeof(*slot));
                } else if (slot->exited && !slot->joined) {
                    join_tid = slot->tid;
                    slot->joined = 1;
                    slot->handle = 0;
                    do_join = 1;
                }
            }
            HleTransferMemSlot *tslot = hle_find_tmem_slot_locked(h);
            if (tslot) {
                if (tslot->mapped) {
                    tmem_unmap_dst = tslot->mapped_dst_va;
                    tmem_unmap_src = tslot->src_va;
                    tmem_unmap_sz = tslot->size;
                    do_tmem_unmap = 1;
                }
                memset(tslot, 0, sizeof(*tslot));
            }
            if (h >= 0x4001u) {
                HleEventSlot *ev = hle_find_event_slot_locked(h);
                if (ev) {
                    if (ev->peer_handle) {
                        HleEventSlot *pev = hle_find_event_slot_locked(ev->peer_handle);
                        if (pev) pev->peer_handle = 0u;
                    }
                    memset(ev, 0, sizeof(*ev));
                }
            }
            pthread_mutex_unlock(&g_sched_mtx);
            if (do_tmem_unmap) {
                if (hle_guest_range_ok(tmem_unmap_src, tmem_unmap_sz) &&
                    hle_guest_range_ok(tmem_unmap_dst, tmem_unmap_sz) &&
                    tmem_unmap_src != tmem_unmap_dst) {
                    memmove(g_hle_guest_base + tmem_unmap_src, g_hle_guest_base + tmem_unmap_dst,
                            (size_t)tmem_unmap_sz);
                }
                (void)hle_mem_unmap_shared(h, tmem_unmap_dst, tmem_unmap_sz);
            }
            if (do_join) {
                if (!pthread_equal(join_tid, pthread_self())) {
                    pthread_join(join_tid, NULL);
                }
                pthread_mutex_lock(&g_sched_mtx);
                if (slot->joined && slot->in_use) {
                    memset(slot, 0, sizeof(*slot));
                }
                pthread_mutex_unlock(&g_sched_mtx);
            }
            if (h != 0u) {
                uint32_t closed_objs[HLE_MAX_DOMAIN_OBJECTS];
                pthread_mutex_lock(&g_ipc_mtx);
                size_t n_closed = hle_domain_close_session(h, closed_objs, HLE_MAX_DOMAIN_OBJECTS);
                pthread_mutex_unlock(&g_ipc_mtx);
                for (size_t i = 0; i < n_closed; i++) {
                    (void)hle_fs_close_handle(closed_objs[i]);
                }
                (void)hle_fs_close_handle(h);
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_WAIT_SYNC: {
            uint64_t handles_va = x[1];
            int32_t count = (int32_t)x[2];
            int64_t timeout = (int64_t)x[3];
            if (count <= 0 || handles_va == 0 || count > 64 ||
                !hle_guest_range_ok(handles_va, (uint64_t)count * 4ULL)) {
                x[0] = 0;
                x[1] = 0;
                return 0;
            }
            uint32_t handles[64];
            memcpy(handles, g_hle_guest_base + handles_va, (size_t)count * 4u);
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcWaitSync(count=%d, h0=0x%x, timeout=%lld)\n",
                        count, handles[0], (long long)timeout);
            }
            struct timespec abs_ts;
            if (timeout > 0) {
                hle_compute_deadline((uint64_t)timeout, &abs_ts);
            }
            pthread_mutex_lock(&g_sched_mtx);
            if (timeout != 0) {
                for (int32_t i = 0; i < count; i++) {
                    if (handles[i] == HLE_HANDLE_VI_VSYNC_EVENT) {
                        hle_ensure_vsync_ticker_locked();
                        break;
                    }
                }
            }
            for (;;) {
                int32_t ready_idx = -1;
                for (int32_t i = 0; i < count; i++) {
                    if (hle_handle_is_ready_locked(handles[i])) {
                        ready_idx = i;
                        break;
                    }
                }
                if (ready_idx >= 0) {
                    pthread_mutex_unlock(&g_sched_mtx);
                    x[0] = 0;
                    x[1] = (uint64_t)ready_idx;
                    return 0;
                }
                if ((g_cur_thread_slot && g_cur_thread_slot->sync_cancelled) ||
                    (!g_cur_thread_slot && g_main_sync_cancelled)) {
                    if (g_cur_thread_slot) g_cur_thread_slot->sync_cancelled = 0;
                    else g_main_sync_cancelled = 0;
                    pthread_mutex_unlock(&g_sched_mtx);
                    x[0] = HLE_RESULT_CANCELLED;
                    return HLE_RESULT_CANCELLED;
                }
                if (timeout == 0 || __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                    int shutting = __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE);
                    pthread_mutex_unlock(&g_sched_mtx);
                    if (shutting && hle_can_leave_guest_thread()) {
                        hle_leave_guest_thread();
                    }
                    x[0] = HLE_RESULT_TIMED_OUT;
                    return HLE_RESULT_TIMED_OUT;
                }
                if (timeout < 0) {
                    pthread_cond_wait(&g_wait_cv, &g_sched_mtx);
                } else {
                    int rc = pthread_cond_timedwait(&g_wait_cv, &g_sched_mtx, &abs_ts);
                    if (rc != 0) {
                        int32_t final_idx = -1;
                        for (int32_t i = 0; i < count; i++) {
                            if (hle_handle_is_ready_locked(handles[i])) {
                                final_idx = i;
                                break;
                            }
                        }
                        int cancelled = (g_cur_thread_slot && g_cur_thread_slot->sync_cancelled) ||
                                        (!g_cur_thread_slot && g_main_sync_cancelled);
                        if (cancelled) {
                            if (g_cur_thread_slot) g_cur_thread_slot->sync_cancelled = 0;
                            else g_main_sync_cancelled = 0;
                        }
                        int shutting = __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE);
                        pthread_mutex_unlock(&g_sched_mtx);
                        if (final_idx >= 0) {
                            x[0] = 0;
                            x[1] = (uint64_t)final_idx;
                            return 0;
                        }
                        if (shutting && hle_can_leave_guest_thread()) {
                            hle_leave_guest_thread();
                        }
                        if (cancelled) {
                            x[0] = HLE_RESULT_CANCELLED;
                            return HLE_RESULT_CANCELLED;
                        }
                        x[0] = HLE_RESULT_TIMED_OUT;
                        return HLE_RESULT_TIMED_OUT;
                    }
                }
            }
        }
        case HLE_SVC_CANCEL_SYNC: {
            uint32_t target_h = (uint32_t)x[0];
            pthread_mutex_lock(&g_sched_mtx);
            HleThreadSlot *ts = hle_find_thread_slot_locked(target_h);
            if (ts) {
                ts->sync_cancelled = 1;
            } else {
                g_main_sync_cancelled = 1;
                if (target_h == 0u) {
                    for (size_t i = 0; i < HLE_MAX_THREADS; i++) {
                        if (g_threads[i].in_use) g_threads[i].sync_cancelled = 1;
                    }
                }
            }
            pthread_cond_broadcast(&g_wait_cv);
            pthread_mutex_unlock(&g_sched_mtx);
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_GET_SYSTEM_TICK: {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            x[0] = (uint64_t)ts.tv_sec * 19200000ULL + (uint64_t)ts.tv_nsec * 192ULL / 10000ULL;
            return x[0];
        }
        case HLE_SVC_CONNECT_NAMED_PORT: {
            /* Real Horizon ABI passes name pointer in x1 (out_handle in x0); fall back to x0 for legacy tests. */
            uint32_t handle = HLE_HANDLE_SM; /* fallback: service manager itself */
            uint64_t name_va = (x[1] && hle_guest_range_ok(x[1], 1)) ? x[1] : x[0];
            if (name_va && hle_guest_range_ok(name_va, 1)) {
                char name[64];
                size_t i = 0;
                while (i < sizeof(name) - 1 && hle_guest_range_ok(name_va + i, 1)) {
                    char c = (char)g_hle_guest_base[name_va + i];
                    name[i++] = c;
                    if (c == '\0') break;
                }
                name[i] = '\0';
                uint32_t found = hle_service_lookup(name);
                if (found != HLE_HANDLE_NONE) handle = found;
                if (g_ipc_trace) {
                    fprintf(stderr, "[IPC] ConnectToNamedPort('%s') -> 0x%x\n", name, handle);
                }
            }
            x[0] = 0;
            x[1] = handle;
            return 0;
        }
        case HLE_SVC_SEND_SYNC_REQUEST: {
            /* IPC command buffer at per-thread TLS + 0x0; dispatch CMIF SFCI -> SFCO when mapped. */
            uint64_t tls_va = hle_get_current_tls_va();
            if (hle_guest_range_ok(tls_va, 0x100u)) {
                (void)hle_ipc_handle_cmif((uint32_t)x[0], g_hle_guest_base + tls_va, 0x100u);
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_SEND_SYNC_REQUEST_USER_BUF: {
            uint64_t buf_va = x[0];
            uint64_t buf_sz = x[1];
            uint32_t sess_h = (uint32_t)x[2];
            if (buf_sz < 16ULL || buf_sz > 0x10000ULL || !hle_guest_range_ok(buf_va, buf_sz)) {
                x[0] = HLE_RESULT_INVALID_ADDR;
                return HLE_RESULT_INVALID_ADDR;
            }
            (void)hle_ipc_handle_cmif(sess_h, g_hle_guest_base + buf_va, (size_t)buf_sz);
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_GET_PROCESS_ID:
            x[0] = 0;
            x[1] = 0x50ULL;
            return 0;
        case HLE_SVC_GET_THREAD_ID:
            if (x[1] == 0xFFFF8000ULL || x[1] == 0ULL) {
                x[1] = g_cur_thread_slot ? (uint64_t)g_cur_thread_slot->thread_id : 1ULL;
            } else if (x[1] == (uint64_t)HLE_HANDLE_MAIN_THREAD) {
                x[1] = 1ULL;
            }
            x[0] = 0;
            return 0;
        case HLE_SVC_BREAK: {
            uint64_t reason = x[0];
            uint64_t addr = x[1];
            uint64_t size = x[2];
            if (addr != 0ULL && size >= 4ULL && hle_guest_range_ok(addr, 4ULL)) {
                uint32_t res = 0;
                memcpy(&res, g_hle_guest_base + addr, 4);
                uint32_t mod = res & 0x1FFu;
                uint32_t desc = (res >> 9) & 0x1FFFu;
                fprintf(stderr,
                        "[HLE] svcBreak(reason=0x%llx, addr=0x%llx, size=0x%llx, res=0x%08x, mod=%u, desc=%u)\n",
                        (unsigned long long)reason, (unsigned long long)addr,
                        (unsigned long long)size, res, mod, desc);
            } else {
                fprintf(stderr, "[HLE] svcBreak(reason=0x%llx, addr=0x%llx, size=0x%llx)\n",
                        (unsigned long long)reason, (unsigned long long)addr,
                        (unsigned long long)size);
            }
            fflush(stderr);
            if ((reason & 0x80000000ULL) == 0ULL) {
                const char *exit_on_brk = getenv("RECOMPDECK_EXIT_ON_BREAK");
                if (exit_on_brk && strcmp(exit_on_brk, "1") == 0) {
                    _exit(1);
                }
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_OUTPUT_DEBUG_STRING:
            if (x[0] && x[1] > 0 && x[1] < 4096 && hle_guest_range_ok(x[0], x[1])) {
                fprintf(stderr, "[GUEST] %.*s\n", (int)x[1], (const char *)(g_hle_guest_base + x[0]));
            }
            x[0] = 0;
            return 0;
        case HLE_SVC_GET_INFO: {
            /* Real Horizon ABI passes info_id in x1, handle in x2, sub_id in x3,
               returning value in x1. Keep x0==6 fallback when x1==0 for legacy tests. */
            uint64_t info_id = (x[1] == 0ULL && x[0] == 6ULL) ? 6ULL : x[1];
            uint64_t sub_id = x[3];
            uint64_t heap_sz = 0ULL;
            if (info_id == 7ULL || info_id == 22ULL) {
                pthread_mutex_lock(&g_sched_mtx);
                heap_sz = g_heap_size;
                pthread_mutex_unlock(&g_sched_mtx);
            }
            uint64_t value = 0ULL;
            switch (info_id) {
                case 0ULL:  value = 0x7ULL; break; /* AllowedCpuIdBitmask */
                case 1ULL:  value = 0x0FFFFFFFF0000000ULL; break; /* AllowedThreadPriorityMask */
                case 2ULL:  value = 0x2000000000ULL; break; /* AliasRegionAddress */
                case 3ULL:  value = 0x1000000000ULL; break; /* AliasRegionSize */
                case 4ULL:  value = HLE_GUEST_HEAP_BASE; break; /* HeapRegionAddress */
                case 5ULL:  value = HLE_GUEST_HEAP_MAX_SIZE; break; /* HeapRegionSize */
                case 6ULL:  value = 4ULL * 1024ULL * 1024ULL * 1024ULL; break; /* TotalMemorySize */
                case 7ULL:  value = heap_sz; break; /* UsedMemorySize */
                case 11ULL: value = 0x5245434F4D50444BULL ^ (sub_id * 0x9E3779B97F4A7C15ULL); break; /* RandomEntropy */
                case 12ULL: value = 0x08000000ULL; break; /* AslrRegionAddress */
                case 13ULL: value = 0x7FF8000000ULL; break; /* AslrRegionSize */
                case 14ULL: value = HLE_GUEST_STACK_BASE; break; /* StackRegionAddress */
                case 15ULL: value = HLE_GUEST_STACK_REGION_SIZE; break; /* StackRegionSize */
                case 16ULL: value = 0ULL; break; /* SystemResourceSizeTotal */
                case 18ULL: value = __atomic_load_n(&g_program_id, __ATOMIC_ACQUIRE); break; /* ProgramId */
                case 20ULL: value = HLE_GUEST_USER_EXC_VA; break; /* UserExceptionContextAddress */
                case 21ULL: value = 4ULL * 1024ULL * 1024ULL * 1024ULL; break; /* TotalNonSystemMemorySize */
                case 22ULL: value = heap_sz; break; /* UsedNonSystemMemorySize */
                case 23ULL: value = 1ULL; break; /* IsApplication */
                default:    value = 0ULL; break;
            }
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcGetInfo(id=%llu, handle=0x%llx, sub=%llu) -> 0x%llx\n",
                        (unsigned long long)info_id, (unsigned long long)x[2],
                        (unsigned long long)sub_id, (unsigned long long)value);
            }
            x[0] = 0;
            x[1] = value;
            return 0;
        }
        case HLE_SVC_WAIT_FOR_ADDRESS: {
            uint64_t addr = x[0];
            uint32_t arb_type = (uint32_t)x[1];
            int32_t value = (int32_t)x[2];
            int64_t timeout = (int64_t)x[3];
            if (addr == 0 || (addr & 3ULL) != 0 || !hle_guest_range_ok(addr, 4ULL)) {
                x[0] = 0xE601ULL;
                return 0xE601ULL;
            }
            if (arb_type > 2u) {
                x[0] = 0xE401ULL;
                return 0xE401ULL;
            }
            pthread_mutex_lock(&g_arb_mtx);
            int32_t *word = (int32_t *)(g_hle_guest_base + addr);
            int should_wait = 0;
            if (arb_type == 0u) {
                int32_t cur = __atomic_load_n(word, __ATOMIC_SEQ_CST);
                should_wait = (cur < value);
            } else if (arb_type == 1u) {
                int32_t cur = __atomic_load_n(word, __ATOMIC_SEQ_CST);
                for (;;) {
                    if (cur >= value) {
                        should_wait = 0;
                        break;
                    }
                    int32_t desired = (int32_t)((uint32_t)cur - 1u);
                    if (__atomic_compare_exchange_n(word, &cur, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                        should_wait = 1;
                        break;
                    }
                }
            } else {
                int32_t cur = __atomic_load_n(word, __ATOMIC_SEQ_CST);
                should_wait = (cur == value);
            }
            if (!should_wait) {
                pthread_mutex_unlock(&g_arb_mtx);
                x[0] = 0xFA01ULL;
                return 0xFA01ULL;
            }
            int timed_out = 0;
            if (timeout == 0) {
                timed_out = 1;
            } else if (!__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                struct timespec abs_ts;
                if (timeout > 0) {
                    hle_compute_deadline((uint64_t)timeout, &abs_ts);
                }
                HleWaiterNode node;
                memset(&node, 0, sizeof(node));
                node.addr = addr;
                hle_queue_push_back(&g_addr_wait_head, &g_addr_wait_tail, &node);
                while (!node.woken && !__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                    if (timeout < 0) {
                        pthread_cond_wait(&g_arb_cv, &g_arb_mtx);
                    } else {
                        int rc = pthread_cond_timedwait(&g_arb_cv, &g_arb_mtx, &abs_ts);
                        if (rc == ETIMEDOUT) {
                            if (!node.woken) timed_out = 1;
                            break;
                        }
                    }
                }
                hle_queue_remove(&g_addr_wait_head, &g_addr_wait_tail, &node);
            }
            pthread_mutex_unlock(&g_arb_mtx);
            if (__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE) && hle_can_leave_guest_thread()) {
                hle_leave_guest_thread();
            }
            x[0] = timed_out ? HLE_RESULT_TIMED_OUT : 0ULL;
            return x[0];
        }
        case HLE_SVC_SIGNAL_TO_ADDRESS: {
            uint64_t addr = x[0];
            uint32_t sig_type = (uint32_t)x[1];
            int32_t value = (int32_t)x[2];
            int32_t count = (int32_t)x[3];
            if (addr == 0 || (addr & 3ULL) != 0 || !hle_guest_range_ok(addr, 4ULL)) {
                x[0] = 0xE601ULL;
                return 0xE601ULL;
            }
            if (sig_type > 2u) {
                x[0] = 0xE401ULL;
                return 0xE401ULL;
            }
            pthread_mutex_lock(&g_arb_mtx);
            int32_t *word = (int32_t *)(g_hle_guest_base + addr);
            uint64_t rc = 0ULL;
            int woke = 0;
            if (sig_type == 0u) {
                woke = hle_addr_wake_locked(addr, count);
            } else if (sig_type == 1u) {
                int32_t expected = value;
                int32_t next_val = (int32_t)((uint32_t)value + 1u);
                if (!__atomic_compare_exchange_n(word, &expected, next_val, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                    rc = 0xFA01ULL;
                } else {
                    woke = hle_addr_wake_locked(addr, count);
                }
            } else {
                int32_t num_waiters = 0;
                for (HleWaiterNode *cur = g_addr_wait_head; cur != NULL; cur = cur->next) {
                    if (cur->addr == addr) num_waiters++;
                }
                int32_t next_val = value;
                if (num_waiters == 0) {
                    next_val = (int32_t)((uint32_t)value + 1u);
                } else if (count <= 0 || num_waiters <= count) {
                    next_val = (int32_t)((uint32_t)value - 1u);
                }
                int32_t expected = value;
                if (!__atomic_compare_exchange_n(word, &expected, next_val, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                    rc = 0xFA01ULL;
                } else {
                    woke = hle_addr_wake_locked(addr, count);
                }
            }
            if (woke > 0) {
                pthread_cond_broadcast(&g_arb_cv);
            }
            pthread_mutex_unlock(&g_arb_mtx);
            x[0] = rc;
            return rc;
        }
        case HLE_SVC_FLUSH_ENTIRE_DATA_CACHE:
        case HLE_SVC_FLUSH_DATA_CACHE:
        case HLE_SVC_SYNCHRONIZE_PREEMPTION_STATE:
            x[0] = 0;
            return 0;
        case HLE_SVC_MAP_PHYSICAL_MEMORY: {
            uint64_t rc = hle_mem_map_physical(x[0], x[1]);
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcMapPhysicalMemory(addr=0x%llx, size=0x%llx) -> 0x%llx\n",
                        (unsigned long long)x[0], (unsigned long long)x[1], (unsigned long long)rc);
            }
            x[0] = rc;
            return rc;
        }
        case HLE_SVC_UNMAP_PHYSICAL_MEMORY: {
            uint64_t rc = hle_mem_unmap_physical(x[0], x[1]);
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcUnmapPhysicalMemory(addr=0x%llx, size=0x%llx) -> 0x%llx\n",
                        (unsigned long long)x[0], (unsigned long long)x[1], (unsigned long long)rc);
            }
            x[0] = rc;
            return rc;
        }
        case HLE_SVC_CREATE_EVENT: {
            pthread_mutex_lock(&g_sched_mtx);
            uint32_t wh = g_next_dyn_event_handle++;
            uint32_t rh = g_next_dyn_event_handle++;
            hle_event_register_locked(wh, 0);
            hle_event_register_locked(rh, 0);
            HleEventSlot *wev = hle_find_event_slot_locked(wh);
            HleEventSlot *rev = hle_find_event_slot_locked(rh);
            if (!wev || !rev) {
                if (wev) memset(wev, 0, sizeof(*wev));
                if (rev) memset(rev, 0, sizeof(*rev));
                pthread_mutex_unlock(&g_sched_mtx);
                x[0] = HLE_RESULT_OUT_OF_RESOURCE;
                return HLE_RESULT_OUT_OF_RESOURCE;
            }
            wev->peer_handle = rh;
            rev->peer_handle = wh;
            pthread_mutex_unlock(&g_sched_mtx);
            x[0] = 0;
            x[1] = wh;
            x[2] = rh;
            return 0;
        }
        default:
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] unhandled svc=0x%x x0=0x%llx x1=0x%llx x2=0x%llx\n",
                        svc_id, (unsigned long long)x[0], (unsigned long long)x[1],
                        (unsigned long long)x[2]);
            }
            x[0] = 0;
            return 0;
    }
}
