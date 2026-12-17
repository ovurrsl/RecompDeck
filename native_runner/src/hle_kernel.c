/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "hle_kernel.h"
#include "../deck_hw/deck_input.h"

#include <errno.h>
#include <pthread.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define HLE_MAX_THREADS            60
#define HLE_MAX_EVENTS             32
#define HLE_MAX_DOMAIN_SESSIONS    32
#define HLE_MAX_DOMAIN_OBJECTS     128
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
static uint8_t g_hid_shmem_fallback[HLE_HID_SHMEM_SIZE];
static uint64_t g_heap_size = 0;
static char g_romfs_root[512] = {0};
static char g_fs_active_relpath[256] = {0};
static uint32_t g_next_thread_handle = 0x2001u;
static int32_t g_main_thread_prio = 44;
static uint64_t g_alias_gen = 1ULL;

#define HLE_MAX_MAPPED_ALIASES 64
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
/* Lock ordering invariant: never acquire g_sched_mtx while holding g_arb_mtx or vice versa. */
static pthread_mutex_t g_sched_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_arb_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_ipc_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_wait_cv;
static pthread_cond_t g_arb_cv;

static HleThreadSlot g_threads[HLE_MAX_THREADS];
static HleEventSlot g_events[HLE_MAX_EVENTS];
static __thread HleThreadSlot *g_cur_thread_slot = NULL;
static hle_lookup_fn_t g_lookup_fn = NULL;
static const void *g_host_api = NULL;
static hle_gpu_submit_fn_t g_gpu_submit_fn = NULL;
static hle_gpu_present_fn_t g_gpu_present_fn = NULL;
static int g_shutting_down = 0;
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

static void hle_sync_init_once(void) {
    pthread_condattr_t attr;
    pthread_condattr_init(&attr);
    pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    pthread_cond_init(&g_wait_cv, &attr);
    pthread_cond_init(&g_arb_cv, &attr);
    pthread_condattr_destroy(&attr);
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

void hle_threads_shutdown(void) {
    pthread_t tids[HLE_MAX_THREADS];
    size_t count = 0;

    pthread_once(&g_sync_once, hle_sync_init_once);

    pthread_mutex_lock(&g_arb_mtx);
    __atomic_store_n(&g_shutting_down, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&g_arb_cv);
    pthread_mutex_unlock(&g_arb_mtx);

    pthread_mutex_lock(&g_sched_mtx);
    pthread_cond_broadcast(&g_wait_cv);
    for (size_t i = 0; i < HLE_MAX_THREADS; i++) {
        if (g_threads[i].in_use && g_threads[i].has_pthread && !g_threads[i].joined) {
            g_threads[i].joined = 1;
            tids[count++] = g_threads[i].tid;
        }
    }
    pthread_mutex_unlock(&g_sched_mtx);

    for (size_t i = 0; i < count; i++) {
        if (!pthread_equal(tids[i], pthread_self())) {
            pthread_join(tids[i], NULL);
        }
    }

    pthread_mutex_lock(&g_sched_mtx);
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

    pthread_mutex_lock(&g_arb_mtx);
    g_mtx_wait_head = NULL;
    g_mtx_wait_tail = NULL;
    g_cv_wait_head = NULL;
    g_cv_wait_tail = NULL;
    pthread_mutex_unlock(&g_arb_mtx);

    pthread_mutex_lock(&g_sched_mtx);
    g_hle_guest_base = guest_base;
    g_hle_arena_size = guest_arena_size;
    g_heap_size = 0;
    g_next_thread_handle = 0x2001u;
    g_main_thread_prio = 44;
    g_alias_gen = 1ULL;
    memset(g_mapped_aliases, 0, sizeof(g_mapped_aliases));
    g_fs_active_relpath[0] = '\0';
    g_main_sync_cancelled = 0;
    memset(g_hid_shmem_fallback, 0, sizeof(g_hid_shmem_fallback));
    memset(g_events, 0, sizeof(g_events));
    hle_event_register_locked(HLE_HANDLE_OE_EVENT, 1);
    hle_event_register_locked(HLE_HANDLE_OE_SUSPEND_EVENT, 0);
    hle_event_register_locked(HLE_HANDLE_OE_GPU_ERR_EVENT, 0);
    hle_event_register_locked(HLE_HANDLE_OE_LAUNCH_EVENT, 1);
    hle_event_register_locked(HLE_HANDLE_AOC_EVENT, 0);
    hle_event_register_locked(HLE_HANDLE_PCTL_EVENT, 0);
    hle_event_register_locked(HLE_HANDLE_VI_VSYNC_EVENT, 1);
    hle_event_register_locked(HLE_HANDLE_AUDOUT_EVENT, 1);
    memset(g_oe_msgs, 0, sizeof(g_oe_msgs));
    g_oe_msgs[0] = 15u; /* kMsgFocusStateChanged on initial launch */
    g_oe_msg_head = 0u;
    g_oe_msg_tail = 1u;
    pthread_mutex_unlock(&g_sched_mtx);

    /* Never nest g_sched_mtx and g_ipc_mtx to preserve lock ordering. */
    pthread_mutex_lock(&g_ipc_mtx);
    memset(g_domain_sessions, 0, sizeof(g_domain_sessions));
    const char *trace_env = getenv("RECOMPDECK_IPC_TRACE");
    g_ipc_trace = (trace_env && trace_env[0] != '\0' && strcmp(trace_env, "0") != 0) ? 1 : 0;
    pthread_mutex_unlock(&g_ipc_mtx);
}

void hle_fs_set_romfs_root(const char *root_dir) {
    if (!root_dir) {
        g_romfs_root[0] = '\0';
        return;
    }
    snprintf(g_romfs_root, sizeof(g_romfs_root), "%s", root_dir);
}

static int hle_fs_build_path(const char *rel_path, char *full_path, size_t cap) {
    if (!g_romfs_root[0] || !rel_path || !full_path || cap == 0u) return -1;
    if (rel_path[0] == '/' || rel_path[0] == '\\' || strstr(rel_path, "..") != NULL) return -1;
    int n = snprintf(full_path, cap, "%s/%s", g_romfs_root, rel_path);
    if (n <= 0 || (size_t)n >= cap) return -1;
    return 0;
}

static int64_t hle_fs_file_size(const char *rel_path) {
    char full_path[1024];
    if (hle_fs_build_path(rel_path, full_path, sizeof(full_path)) != 0) return 0;
    FILE *fp = fopen(full_path, "rb");
    if (!fp) return 0;
    int64_t sz = 0;
    if (fseeko(fp, 0, SEEK_END) == 0) {
        off_t pos = ftello(fp);
        if (pos > 0) sz = (int64_t)pos;
    }
    fclose(fp);
    return sz;
}

int64_t hle_fs_read_file(const char *rel_path, void *dst, uint64_t offset, size_t size) {
    if (!dst || size == 0) return -1;
    char full_path[1024];
    if (hle_fs_build_path(rel_path, full_path, sizeof(full_path)) != 0) return -1;
    FILE *fp = fopen(full_path, "rb");
    if (!fp) return -1;
    if (fseeko(fp, (off_t)offset, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    size_t got = fread(dst, 1, size, fp);
    fclose(fp);
    return (int64_t)got;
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
static int hle_guest_range_ok(uint64_t addr, uint64_t len) {
    if (g_hle_guest_base == NULL || g_hle_arena_size == 0) return 0;
    if (addr > g_hle_arena_size || len > g_hle_arena_size - addr) return 0;
    if (len == 0) return 1;
    if ((const void *)GUEST_WINDOWS != NULL && &GUEST_WINDOWS_COUNT != NULL) {
        for (size_t i = 0; i < GUEST_WINDOWS_COUNT; i++) {
            uint64_t wb = GUEST_WINDOWS[i].base, ws = GUEST_WINDOWS[i].size;
            if (addr >= wb) {
                uint64_t off = addr - wb;
                if (off < ws && len <= ws - off) return 1;
            }
        }
        return 0;
    }
    return 0; /* fail closed: no window table linked — never deref PROT_NONE arena */
}

int hle_is_guest_range_mapped(uint64_t addr, uint64_t len) {
    return hle_guest_range_ok(addr, len);
}

uint8_t *hle_get_hid_shared_mem(void) {
    return g_hid_shmem_fallback;
}

/* switchbrew/libnx HidSharedMemory: npad[10] @ 0x9A00, entry 0x5000.
   NpadInternalState: style_set @ +0, full_key_lifo @ +0x28.
   HidNpadCommonLifo: header 0x10, then HidNpadCommonState storage[]. */
enum {
    HLE_HID_NPAD_OFF           = 0x9A00,
    HLE_HID_NPAD_STYLE_OFF     = 0x00,
    HLE_HID_NPAD_FULLKEY_LIFO  = 0x28,
    HLE_HID_LIFO_HEADER_SIZE   = 0x10,
    HLE_HID_NPAD_STATE_SIZE    = 0x28,
    HLE_HID_LIFO_COUNT         = 17,
    HLE_HID_STYLE_FULLKEY      = 1u << 0,
    HLE_HID_STYLE_HANDHELD     = 1u << 1,
    HLE_HID_STYLE_JOY_DUAL     = 1u << 2
};

static uint8_t *hle_hid_shmem_ptr(void) {
    if (hle_guest_range_ok(HLE_GUEST_HID_BASE, HLE_HID_SHMEM_SIZE))
        return g_hle_guest_base + (size_t)HLE_GUEST_HID_BASE;
    return g_hid_shmem_fallback;
}

void hle_hid_write_buttons(uint64_t buttons, int32_t lx, int32_t ly, int32_t rx, int32_t ry) {
    static uint64_t s_sampling = 0;
    uint8_t *shmem = hle_hid_shmem_ptr();
    uint8_t *npad0 = shmem + HLE_HID_NPAD_OFF;
    uint8_t *lifo = npad0 + HLE_HID_NPAD_FULLKEY_LIFO;
    uint64_t unused = 0;
    uint64_t buf_count = (uint64_t)HLE_HID_LIFO_COUNT;
    uint32_t style = HLE_HID_STYLE_FULLKEY | HLE_HID_STYLE_HANDHELD | HLE_HID_STYLE_JOY_DUAL;
    uint32_t attributes = 0;
    uint32_t reserved = 0;
    uint64_t sampling;
    size_t slot;
    uint8_t *state;

    sampling = __atomic_add_fetch(&s_sampling, 1ULL, __ATOMIC_RELAXED);
    slot = (size_t)((sampling - 1ULL) % (uint64_t)HLE_HID_LIFO_COUNT);
    state = lifo + HLE_HID_LIFO_HEADER_SIZE + slot * (size_t)HLE_HID_NPAD_STATE_SIZE;

    memcpy(npad0 + HLE_HID_NPAD_STYLE_OFF, &style, sizeof(style));
    /* HidCommonLifoHeader: unused, buffer_count */
    memcpy(lifo + 0, &unused, 8);
    memcpy(lifo + 8, &buf_count, 8);
    memcpy(state + 8, &buttons, 8);
    memcpy(state + 16, &lx, 4);
    memcpy(state + 20, &ly, 4);
    memcpy(state + 24, &rx, 4);
    memcpy(state + 28, &ry, 4);
    memcpy(state + 32, &attributes, 4);
    memcpy(state + 36, &reserved, 4);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    memcpy(state + 0, &sampling, 8);
}

uint32_t hle_service_lookup(const char *name) {
    if (!name) return HLE_HANDLE_NONE;
    if (strcmp(name, "sm:") == 0) return HLE_HANDLE_SM;
    if (strcmp(name, "hid") == 0) return HLE_HANDLE_HID;
    if (strncmp(name, "vi:", 3) == 0 || strcmp(name, "nvnflinger") == 0) return HLE_HANDLE_VI;
    if (strcmp(name, "fsp-srv") == 0) return HLE_HANDLE_FSP_SRV;
    if (strcmp(name, "audout:u") == 0 || strcmp(name, "audren:u") == 0) return HLE_HANDLE_AUDOUT;
    if (strncmp(name, "nvdrv", 5) == 0) return HLE_HANDLE_NVDRV;
    if (strcmp(name, "oe") == 0 || strcmp(name, "appletOE") == 0 || strcmp(name, "appletAE") == 0) {
        return HLE_HANDLE_OE;
    }
    if (strcmp(name, "apm") == 0 || strcmp(name, "apm:p") == 0) return HLE_HANDLE_APM;
    if (strncmp(name, "time:", 5) == 0) return HLE_HANDLE_TIME;
    if (strcmp(name, "set") == 0 || strcmp(name, "set:sys") == 0) return HLE_HANDLE_SET;
    if (strncmp(name, "acc:", 4) == 0) return HLE_HANDLE_ACC;
    if (strcmp(name, "lm") == 0) return HLE_HANDLE_LM;
    if (strncmp(name, "nifm:", 5) == 0) return HLE_HANDLE_NIFM;
    if (strncmp(name, "pl:", 3) == 0) return HLE_HANDLE_PL;
    if (strcmp(name, "aoc:u") == 0) return HLE_HANDLE_AOC;
    if (strncmp(name, "pctl", 4) == 0) return HLE_HANDLE_PCTL;
    if (strncmp(name, "friend:", 7) == 0) return HLE_HANDLE_FRIEND;
    if (strncmp(name, "bcat:", 5) == 0) return HLE_HANDLE_BCAT;
    if (strncmp(name, "prepo:", 6) == 0) return HLE_HANDLE_PREPO;
    if (strcmp(name, "hwopus") == 0) return HLE_HANDLE_HWOPUS;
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

static void hle_domain_close_session(uint32_t session_handle) {
    if (session_handle == 0u) return;
    for (size_t i = 0; i < HLE_MAX_DOMAIN_SESSIONS; i++) {
        if (g_domain_sessions[i].active && g_domain_sessions[i].session_handle == session_handle) {
            memset(&g_domain_sessions[i], 0, sizeof(g_domain_sessions[i]));
        }
    }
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
    const uint8_t payload[64],
    size_t payload_sz
) {
    if (payload_sz > 64u) return -1;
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

static void hle_dispatch_cmif_command(
    uint32_t handle,
    uint32_t cmd_id,
    const uint8_t *tls_buf,
    size_t off,
    size_t raw_end,
    size_t tls_len,
    uint32_t *out_handle,
    uint32_t *out_copy_handle,
    uint32_t *out_result,
    uint8_t payload[64],
    size_t *payload_sz
) {
    *out_handle = 0u;
    *out_copy_handle = 0u;
    *out_result = 0u;
    *payload_sz = 0u;
    memset(payload, 0, 64);

    if (handle == HLE_HANDLE_SM && cmd_id == 1u && off + 24u <= tls_len) {
        char svc_name[9];
        memcpy(svc_name, tls_buf + off + 16u, 8);
        svc_name[8] = '\0';
        uint32_t oh = hle_service_lookup(svc_name);
        if (oh == HLE_HANDLE_NONE) oh = HLE_HANDLE_SM;
        *out_handle = oh;
        if (g_ipc_trace) {
            fprintf(stderr, "[IPC] CMIF sm:GetService('%s') -> 0x%x\n", svc_name, oh);
        }
    } else if (handle == HLE_HANDLE_HID && cmd_id == 0u) {
        *out_handle = HLE_HANDLE_HID_SHM;
    } else if (handle == HLE_HANDLE_HID_SHM && cmd_id == 0u) {
        *out_copy_handle = HLE_HANDLE_HID_SHM;
    } else if (handle == HLE_HANDLE_OE && cmd_id == 0u) {
        *out_handle = HLE_HANDLE_OE_APP_PROXY;
    } else if (handle == HLE_HANDLE_OE_APP_PROXY) {
        if (cmd_id == 0u) *out_handle = HLE_HANDLE_OE_COMMON_STATE;
        else if (cmd_id == 1u) *out_handle = HLE_HANDLE_OE_SELF_CTRL;
        else if (cmd_id == 2u) *out_handle = HLE_HANDLE_OE_WINDOW_CTRL;
        else if (cmd_id == 3u) *out_handle = HLE_HANDLE_OE_AUDIO_CTRL;
        else if (cmd_id == 4u) *out_handle = HLE_HANDLE_OE_DISPLAY_CTRL;
        else if (cmd_id == 10u) *out_handle = HLE_HANDLE_OE_PROCESS_WIND;
        else if (cmd_id == 11u) *out_handle = HLE_HANDLE_OE_LIB_CREATOR;
        else if (cmd_id == 20u) *out_handle = HLE_HANDLE_OE_APP_FUNCS;
        else if (cmd_id == 1000u) *out_handle = HLE_HANDLE_OE_DEBUG_FUNCS;
    } else if (handle == HLE_HANDLE_OE_COMMON_STATE) {
        if (cmd_id == 0u) {
            *out_copy_handle = HLE_HANDLE_OE_EVENT;
        } else if (cmd_id == 1u) {
            uint32_t msg = 0u;
            if (tls_len >= 64u && hle_oe_pop_msg(&msg)) {
                memcpy(payload, &msg, 4);
                *payload_sz = 4u;
            } else {
                *out_result = 0x680u; /* ResultNoMessages */
            }
        } else if (cmd_id == 5u) {
            uint32_t mode = 0u; /* Handheld */
            memcpy(payload, &mode, 4);
            *payload_sz = 4u;
        } else if (cmd_id == 6u) {
            uint32_t perf = 0u; /* Normal */
            memcpy(payload, &perf, 4);
            *payload_sz = 4u;
        } else if (cmd_id == 9u) {
            uint32_t focus = 1u; /* InFocus */
            memcpy(payload, &focus, 4);
            *payload_sz = 4u;
        } else if (cmd_id == 13u || cmd_id == 61u || cmd_id == 63u) {
            *out_copy_handle = HLE_HANDLE_OE_SUSPEND_EVENT;
        } else if (cmd_id == 30u || cmd_id == 31u || cmd_id == 32u) {
            *out_handle = HLE_HANDLE_OE_LOCK_ACCESSOR;
        } else if (cmd_id == 60u) {
            int32_t dims[2] = { 1280, 720 };
            memcpy(payload, dims, 8);
            *payload_sz = 8u;
        } else if (cmd_id == 130u) {
            hle_oe_push_msg(95u); /* StartupLogoDisappeared */
        } else if (cmd_id == 300u) {
            uint32_t region = 1u; /* Global */
            memcpy(payload, &region, 4);
            *payload_sz = 4u;
        }
    } else if (handle == HLE_HANDLE_OE_LOCK_ACCESSOR) {
        if (cmd_id == 1u) {
            uint8_t acquired = 1u;
            memcpy(payload, &acquired, 1);
            *payload_sz = 4u;
            if (off + 17u <= raw_end && off + 17u <= tls_len && tls_buf[off + 16u] != 0u) {
                *out_copy_handle = HLE_HANDLE_OE_LAUNCH_EVENT;
            }
        } else if (cmd_id == 3u) {
            *out_copy_handle = HLE_HANDLE_OE_LAUNCH_EVENT;
        } else if (cmd_id == 4u) {
            uint8_t locked = 0u;
            memcpy(payload, &locked, 1);
            *payload_sz = 4u;
        }
    } else if (handle == HLE_HANDLE_OE_SELF_CTRL) {
        if (cmd_id == 9u) {
            *out_copy_handle = HLE_HANDLE_OE_LAUNCH_EVENT;
        } else if (cmd_id == 91u) {
            *out_copy_handle = HLE_HANDLE_OE_SUSPEND_EVENT;
        } else if (cmd_id == 40u) {
            uint64_t layer_id = 1ULL;
            memcpy(payload, &layer_id, 8);
            *payload_sz = 8u;
        } else if (cmd_id == 41u) {
            uint64_t ids[2] = { 1ULL, 2ULL };
            memcpy(payload, ids, 16);
            *payload_sz = 16u;
        }
    } else if (handle == HLE_HANDLE_OE_WINDOW_CTRL && cmd_id == 1u) {
        uint64_t aruid = 1ULL;
        memcpy(payload, &aruid, 8);
        *payload_sz = 8u;
    } else if (handle == HLE_HANDLE_OE_APP_FUNCS) {
        if (cmd_id == 1u) {
            *out_result = 0x680u; /* NoData on cold boot */
        } else if (cmd_id == 20u) {
            uint64_t req = 0ULL;
            memcpy(payload, &req, 8);
            *payload_sz = 8u;
        } else if (cmd_id == 21u) {
            memcpy(payload, "en-US\0\0\0", 8);
            *payload_sz = 8u;
        } else if (cmd_id == 40u) {
            uint32_t started = 1u;
            memcpy(payload, &started, 4);
            *payload_sz = 4u;
        } else if (cmd_id == 50u) {
            static const uint8_t pseudo_id[16] = {
                0x52u, 0x44u, 0x65u, 0x63u, 0x6Bu, 0x50u, 0x73u, 0x65u,
                0x75u, 0x64u, 0x6Fu, 0x44u, 0x65u, 0x76u, 0x49u, 0x64u
            };
            memcpy(payload, pseudo_id, 16);
            *payload_sz = 16u;
        } else if (cmd_id == 130u) {
            *out_copy_handle = HLE_HANDLE_OE_GPU_ERR_EVENT;
        } else if (cmd_id == 131u || cmd_id == 140u) {
            *out_copy_handle = HLE_HANDLE_OE_EVENT;
        }
    } else if (handle == HLE_HANDLE_APM && cmd_id == 0u) {
        *out_handle = HLE_HANDLE_APM_SESSION;
    } else if (handle == HLE_HANDLE_APM_SESSION && cmd_id == 1u) {
        uint32_t cfg = 0x00020003u;
        memcpy(payload, &cfg, 4);
        *payload_sz = 4u;
    } else if (handle == HLE_HANDLE_TIME) {
        if (cmd_id == 0u || cmd_id == 1u || cmd_id == 4u || cmd_id == 5u) {
            *out_handle = HLE_HANDLE_TIME_CLOCK;
        } else if (cmd_id == 2u) {
            *out_handle = HLE_HANDLE_TIME_STEADY;
        } else if (cmd_id == 3u) {
            *out_handle = HLE_HANDLE_TIME_TZ;
        } else if (cmd_id == 20u) {
            *out_copy_handle = HLE_HANDLE_TIME_SHM;
        }
    } else if (handle == HLE_HANDLE_TIME_STEADY && cmd_id == 0u) {
        struct timespec mts;
        int64_t secs = 3600LL;
        if (clock_gettime(CLOCK_MONOTONIC, &mts) == 0) {
            secs += (int64_t)mts.tv_sec;
        }
        memcpy(payload + 0, &secs, 8);
        memcpy(payload + 8, g_time_source_uuid, 16);
        *payload_sz = 24u;
    } else if (handle == HLE_HANDLE_TIME_CLOCK) {
        time_t t = time(NULL);
        int64_t now = (t < 0) ? 1700000000LL : (int64_t)t;
        if (cmd_id == 0u) {
            memcpy(payload, &now, 8);
            *payload_sz = 8u;
        } else if (cmd_id == 2u) {
            int64_t offset = now - 3600LL;
            int64_t tp = 3600LL;
            memcpy(payload + 0, &offset, 8);
            memcpy(payload + 8, &tp, 8);
            memcpy(payload + 16, g_time_source_uuid, 16);
            *payload_sz = 32u;
        }
    } else if (handle == HLE_HANDLE_AOC) {
        if (cmd_id <= 3u) {
            int32_t zero = 0;
            memcpy(payload, &zero, 4);
            *payload_sz = 4u;
        } else if (cmd_id == 4u || cmd_id == 5u) {
            uint64_t base_id = 0x0100000000002000ULL;
            memcpy(payload, &base_id, 8);
            *payload_sz = 8u;
        } else if (cmd_id == 8u || cmd_id == 10u) {
            *out_copy_handle = HLE_HANDLE_AOC_EVENT;
        } else if (cmd_id == 9u) {
            uint64_t ok = 0ULL;
            memcpy(payload, &ok, 8);
            *payload_sz = 8u;
        }
    } else if (handle == HLE_HANDLE_PCTL && (cmd_id == 0u || cmd_id == 1u)) {
        *out_handle = HLE_HANDLE_PCTL_SVC;
    } else if (handle == HLE_HANDLE_PCTL_SVC &&
               (cmd_id == 1207u || cmd_id == 1432u || cmd_id == 1457u || cmd_id == 1473u)) {
        *out_copy_handle = HLE_HANDLE_PCTL_EVENT;
    } else if (handle == HLE_HANDLE_SET) {
        if (cmd_id == 0u) {
            memcpy(payload, "en-US\0\0\0", 8);
            *payload_sz = 8u;
        } else if (cmd_id == 1u) {
            int32_t cnt = 1;
            memcpy(payload, &cnt, 4);
            *payload_sz = 4u;
        } else if (cmd_id == 4u) {
            int32_t reg = 1;
            memcpy(payload, &reg, 4);
            *payload_sz = 4u;
        }
    } else if (handle == HLE_HANDLE_LM && cmd_id == 0u) {
        *out_handle = HLE_HANDLE_LM_LOGGER;
    } else if (handle == HLE_HANDLE_NIFM && (cmd_id == 4u || cmd_id == 5u)) {
        *out_handle = HLE_HANDLE_NIFM_REQ;
    } else if (handle == HLE_HANDLE_VI && cmd_id == 0u) {
        *out_handle = HLE_HANDLE_VI_DISPLAY;
    } else if (handle == HLE_HANDLE_VI_DISPLAY && (cmd_id >= 100u && cmd_id <= 103u)) {
        *out_handle = HLE_HANDLE_VI_DISPLAY;
    } else if (handle == HLE_HANDLE_VI_DISPLAY && (cmd_id == 1010u || cmd_id == 2020u || cmd_id == 2030u)) {
        uint64_t id_val = 1ULL; /* display_id=1 / layer_id=1 */
        memcpy(payload, &id_val, 8);
        *payload_sz = 8u;
    } else if (handle == HLE_HANDLE_VI_DISPLAY && cmd_id == 2031u) {
        pthread_mutex_lock(&g_ipc_mtx);
        hle_gpu_present_fn_t pfn = g_gpu_present_fn;
        pthread_mutex_unlock(&g_ipc_mtx);
        int32_t prc = pfn ? pfn(0u) : 0;
        memcpy(payload, &prc, 4);
        *payload_sz = 4u;
    } else if (handle == HLE_HANDLE_VI_DISPLAY && cmd_id == 5202u) {
        *out_copy_handle = HLE_HANDLE_VI_VSYNC_EVENT;
    } else if (handle == HLE_HANDLE_NVDRV && cmd_id == 0u) {
        uint32_t fd = 1u;
        memcpy(payload, &fd, 4);
        *payload_sz = 4u;
    } else if (handle == HLE_HANDLE_NVDRV && cmd_id == 1u && off + 32u <= tls_len) {
        uint64_t pb_va = 0, pb_sz = 0;
        memcpy(&pb_va, tls_buf + off + 16u, 8);
        memcpy(&pb_sz, tls_buf + off + 24u, 8);
        int32_t grc = -1;
        if (pb_sz > 0 && pb_sz <= (1ULL << 20) && (pb_sz & 3ULL) == 0 &&
            hle_guest_range_ok(pb_va, pb_sz)) {
            pthread_mutex_lock(&g_ipc_mtx);
            hle_gpu_submit_fn_t sfn = g_gpu_submit_fn;
            pthread_mutex_unlock(&g_ipc_mtx);
            grc = sfn ? sfn(g_hle_guest_base + pb_va, (size_t)pb_sz) : 0;
        }
        memcpy(payload, &grc, 4);
        *payload_sz = 4u;
    } else if (handle == HLE_HANDLE_NVDRV && cmd_id == 2u) {
        int32_t z = 0;
        memcpy(payload, &z, 4);
        *payload_sz = 4u;
    } else if (handle == HLE_HANDLE_FSP_SRV && (cmd_id == 18u || cmd_id == 51u || cmd_id == 200u || cmd_id == 202u)) {
        *out_handle = HLE_HANDLE_FS_STORAGE;
    } else if (handle == HLE_HANDLE_FS_STORAGE && cmd_id == 1u && off + 24u <= tls_len) {
        uint64_t path_va = 0;
        memcpy(&path_va, tls_buf + off + 16u, 8);
        char relpath[sizeof(g_fs_active_relpath)];
        size_t pi = 0;
        while (pi < sizeof(relpath) - 1u && hle_guest_range_ok(path_va + pi, 1u)) {
            char c = (char)g_hle_guest_base[path_va + pi];
            relpath[pi++] = c;
            if (c == '\0') break;
        }
        relpath[pi] = '\0';
        pthread_mutex_lock(&g_ipc_mtx);
        memcpy(g_fs_active_relpath, relpath, sizeof(g_fs_active_relpath));
        pthread_mutex_unlock(&g_ipc_mtx);
    } else if (handle == HLE_HANDLE_FS_STORAGE && cmd_id == 0u && off + 40u <= tls_len) {
        uint64_t foff = 0, fsz = 0, dst_va = 0;
        memcpy(&foff, tls_buf + off + 16u, 8);
        memcpy(&fsz, tls_buf + off + 24u, 8);
        memcpy(&dst_va, tls_buf + off + 32u, 8);
        char relpath[sizeof(g_fs_active_relpath)];
        pthread_mutex_lock(&g_ipc_mtx);
        memcpy(relpath, g_fs_active_relpath, sizeof(relpath));
        pthread_mutex_unlock(&g_ipc_mtx);
        uint64_t got = 0;
        if (fsz > 0 && fsz < (1ULL << 26) && hle_guest_range_ok(dst_va, fsz)) {
            int64_t r = hle_fs_read_file(relpath, g_hle_guest_base + dst_va, foff, (size_t)fsz);
            if (r > 0) got = (uint64_t)r;
        }
        memcpy(payload, &got, 8);
        *payload_sz = 8u;
    } else if (handle == HLE_HANDLE_FS_STORAGE && cmd_id == 4u) {
        char relpath[sizeof(g_fs_active_relpath)];
        pthread_mutex_lock(&g_ipc_mtx);
        memcpy(relpath, g_fs_active_relpath, sizeof(relpath));
        pthread_mutex_unlock(&g_ipc_mtx);
        int64_t fsz = hle_fs_file_size(relpath);
        uint64_t sz_val = (fsz > 0) ? (uint64_t)fsz : 0ULL;
        memcpy(payload, &sz_val, 8);
        *payload_sz = 8u;
    } else if (handle == HLE_HANDLE_AUDOUT && (cmd_id == 1u || cmd_id == 3u)) {
        uint32_t sr = 48000u, ch = 2u, fmt = 2u, st = 1u; /* 48kHz stereo PCM16 */
        *out_handle = HLE_HANDLE_AUDOUT_DEV;
        memcpy(payload + 0, &sr, 4);
        memcpy(payload + 4, &ch, 4);
        memcpy(payload + 8, &fmt, 4);
        memcpy(payload + 12, &st, 4);
        *payload_sz = 16u;
    } else if (handle == HLE_HANDLE_AUDOUT_DEV && cmd_id == 4u) {
        *out_copy_handle = HLE_HANDLE_AUDOUT_EVENT;
    } else if (handle == HLE_HANDLE_AUDOUT_DEV && cmd_id == 3u && off + 32u <= tls_len) {
        uint64_t pcm_va = 0, frames = 0;
        memcpy(&pcm_va, tls_buf + off + 16u, 8);
        memcpy(&frames, tls_buf + off + 24u, 8);
        uint64_t accepted = 0;
        if ((pcm_va & 1ULL) == 0 && frames > 0 && frames <= 48000ULL && hle_guest_range_ok(pcm_va, frames * 4ULL)) {
            accepted = (uint64_t)deck_audio_out_submit((const int16_t *)(g_hle_guest_base + pcm_va), (size_t)frames);
        }
        memcpy(payload, &accepted, 8);
        *payload_sz = 8u;
    }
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
    off += desc_sz;

    /* Path 1: Close (CMIF type=2, TIPC type=0x0F) */
    if (msg_type == 2u || msg_type == 0x0Fu) {
        pthread_mutex_lock(&g_ipc_mtx);
        hle_domain_close_session(handle);
        pthread_mutex_unlock(&g_ipc_mtx);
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
        uint8_t payload[64];
        size_t payload_sz = 0u;
        memset(payload, 0, sizeof(payload));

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
                if (out_handle == HLE_HANDLE_NONE) out_handle = HLE_HANDLE_SM;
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
            hle_domain_remove_obj(ds, dom_obj_id);
            pthread_mutex_unlock(&g_ipc_mtx);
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
    uint8_t payload[64];
    size_t payload_sz = 0u;
    hle_dispatch_cmif_command(
        eff_handle, cmd_id, tls_buf, off, raw_end, tls_len,
        &out_handle, &out_copy_handle, &out_result, payload, &payload_sz
    );

    if (is_domain) {
        if (payload_sz > 64u) return -1;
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
    if (hle_guest_range_ok(s->tls_va, 0x400ULL)) {
        uint8_t *tls_ptr = g_hle_guest_base + s->tls_va;
        uint64_t ctx_va = s->tls_va + 0x200ULL;
        uint32_t tid_val = s->thread_id;
        memset(tls_ptr, 0, 0x400u);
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
        pthread_cond_broadcast(&g_wait_cv);
    }
    pthread_mutex_unlock(&g_sched_mtx);
}

static void hle_event_clear(uint32_t handle) {
    pthread_mutex_lock(&g_sched_mtx);
    HleEventSlot *ev = hle_find_event_slot_locked(handle);
    if (ev) {
        ev->signaled = 0;
    }
    pthread_mutex_unlock(&g_sched_mtx);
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
               alias region [0x70200000, 0x71000000), reserve the slot first, copy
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
               The stack region [0x70000000, 0x71000000) reports main stack (2 MiB)
               as mapped and [0x70200000, 0x71000000) as Free except active aliases;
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
            } else if ((const void *)GUEST_WINDOWS != NULL && &GUEST_WINDOWS_COUNT != NULL) {
                int found = 0;
                uint64_t next = 0;
                for (size_t wi = 0; wi < GUEST_WINDOWS_COUNT; wi++) {
                    uint64_t wb = GUEST_WINDOWS[wi].base, ws = GUEST_WINDOWS[wi].size;
                    if (addr >= wb && addr - wb < ws) { size = ws - (addr - wb); found = 1; break; }
                    if (wb > addr && (next == 0 || wb < next)) next = wb;
                }
                if (!found) { /* PROT_NONE gap: Free region up to the next window */
                    state = 0x00; perm = 0x00;
                    size = next ? (next - addr) : 0x10000;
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
                        if (g_cur_thread_slot != NULL) {
                            longjmp(g_cur_thread_slot->exit_jmp, 1);
                        }
                        x[0] = HLE_RESULT_OUT_OF_RESOURCE;
                        return HLE_RESULT_OUT_OF_RESOURCE;
                    }
                }
            }
            if (!slot || __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                int shutting = __atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE);
                pthread_mutex_unlock(&g_sched_mtx);
                if (shutting && g_cur_thread_slot != NULL) {
                    longjmp(g_cur_thread_slot->exit_jmp, 1);
                }
                x[0] = HLE_RESULT_OUT_OF_RESOURCE;
                return HLE_RESULT_OUT_OF_RESOURCE;
            }
            memset(slot, 0, sizeof(*slot));
            slot->in_use = 1;
            slot->handle = slot->thread_id = g_next_thread_handle++;
            int32_t req_prio = (int32_t)x[4];
            slot->priority = (req_prio >= 0 && req_prio <= 63) ? req_prio : 44;
            slot->entry_pc = x[1];
            slot->arg = x[2];
            slot->stack_top = x[3];
            slot->tls_va = HLE_GUEST_TLS_BASE + 0x1000ULL + (uint64_t)slot_idx * 0x400ULL;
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
                if (g_cur_thread_slot != NULL) {
                    longjmp(g_cur_thread_slot->exit_jmp, 1);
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
            if (__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE) && g_cur_thread_slot != NULL) {
                longjmp(g_cur_thread_slot->exit_jmp, 1);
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
            hle_arb_unlock_locked(mutex_va);
            int timed_out = 0;
            if (timeout == 0) {
                timed_out = 1;
            } else if (!__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) {
                struct timespec abs_ts;
                if (timeout > 0) {
                    hle_compute_deadline((uint64_t)timeout, &abs_ts);
                }
                HleWaiterNode cv_node;
                memset(&cv_node, 0, sizeof(cv_node));
                cv_node.addr = cv_va;
                cv_node.self_tag = self_tag;
                hle_queue_push_back(&g_cv_wait_head, &g_cv_wait_tail, &cv_node);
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
            }

            uint32_t *mword = (uint32_t *)(g_hle_guest_base + mutex_va);
            for (;;) {
                if (__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE)) break;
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
            pthread_mutex_unlock(&g_arb_mtx);
            if (__atomic_load_n(&g_shutting_down, __ATOMIC_ACQUIRE) && g_cur_thread_slot != NULL) {
                longjmp(g_cur_thread_slot->exit_jmp, 1);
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
                if (shutting && g_cur_thread_slot != NULL) {
                    longjmp(g_cur_thread_slot->exit_jmp, 1);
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
        case HLE_SVC_GET_THREAD_CORE_MASK:
            x[0] = 0;
            x[1] = 0xFFFFFFFFULL; /* IdealCoreDontCare (-1) */
            x[2] = 0x7ULL;
            return 0;
        case HLE_SVC_SET_THREAD_CORE_MASK:
            x[0] = 0;
            return 0;
        case HLE_SVC_GET_CURRENT_PROCESSOR_NUMBER:
            x[0] = 0;
            return 0;
        case HLE_SVC_SIGNAL_EVENT:
            hle_event_signal((uint32_t)x[0]);
            x[0] = 0;
            return 0;
        case HLE_SVC_CLEAR_EVENT:
        case HLE_SVC_RESET_SIGNAL:
            hle_event_clear((uint32_t)x[0]);
            x[0] = 0;
            return 0;
        case HLE_SVC_GET_CUR_PROC:
            x[0] = 0;
            x[1] = HLE_HANDLE_PROCESS;
            return 0;
        case HLE_SVC_MAP_SHARED_MEMORY: {
            /* svcMapSharedMemory(handle=x0, addr=x1, size=x2, perm=x3): populate TimeSharedMemory layout when mapped in-bounds. */
            uint32_t shm_h = (uint32_t)x[0];
            uint64_t dst_va = x[1];
            uint64_t shm_sz = x[2];
            if (g_ipc_trace) {
                fprintf(stderr, "[IPC] svcMapSharedMemory(h=0x%x, addr=0x%llx, size=0x%llx)\n",
                        shm_h, (unsigned long long)dst_va, (unsigned long long)shm_sz);
            }
            if (shm_h == HLE_HANDLE_TIME_SHM) {
                if (shm_sz < 0x1000ULL || !hle_guest_range_ok(dst_va, 0x1000ULL)) {
                    x[0] = HLE_RESULT_INVALID_ADDR;
                    return HLE_RESULT_INVALID_ADDR;
                }
                uint8_t *shm = g_hle_guest_base + dst_va;
                memset(shm, 0, 0x1000u);
                uint64_t steady_ns = 3600ULL * 1000000000ULL;
                time_t t = time(NULL);
                int64_t now = (t < 0) ? 1700000000LL : (int64_t)t;
                int64_t offset = now - 3600LL;
                int64_t tp = 3600LL;
                /* 0x008: SteadyClockContext */
                memcpy(shm + 0x008u, &steady_ns, 8);
                memcpy(shm + 0x010u, g_time_source_uuid, 16);
                /* 0x040: Local SystemClockContext */
                memcpy(shm + 0x040u, &offset, 8);
                memcpy(shm + 0x048u, &tp, 8);
                memcpy(shm + 0x050u, g_time_source_uuid, 16);
                /* 0x088: Network SystemClockContext */
                memcpy(shm + 0x088u, &offset, 8);
                memcpy(shm + 0x090u, &tp, 8);
                memcpy(shm + 0x098u, g_time_source_uuid, 16);
                /* 0x0D8: ContinuousAdjustmentTimePoint (mult=1, div_log2=0) */
                int64_t mult = 1LL, div_log2 = 0LL;
                memcpy(shm + 0x0E0u, &mult, 8);
                memcpy(shm + 0x0E8u, &div_log2, 8);
                memcpy(shm + 0x0F0u, &offset, 8);
                memcpy(shm + 0x0F8u, &tp, 8);
                memcpy(shm + 0x100u, g_time_source_uuid, 16);
            }
            x[0] = 0;
            return 0;
        }
        case HLE_SVC_CLOSE_HANDLE: {
            uint32_t h = (uint32_t)x[0];
            pthread_t join_tid = 0;
            int do_join = 0;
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
            pthread_mutex_unlock(&g_sched_mtx);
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
                pthread_mutex_lock(&g_ipc_mtx);
                hle_domain_close_session(h);
                pthread_mutex_unlock(&g_ipc_mtx);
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
                    if (shutting && g_cur_thread_slot != NULL) {
                        longjmp(g_cur_thread_slot->exit_jmp, 1);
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
                        if (shutting && g_cur_thread_slot != NULL) {
                            longjmp(g_cur_thread_slot->exit_jmp, 1);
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
        case HLE_SVC_SEND_SYNC_REQUEST:
            /* IPC command buffer at TLS + 0x0; dispatch CMIF SFCI -> SFCO when mapped. */
            if (hle_guest_range_ok(HLE_GUEST_TLS_BASE, 0x100u)) {
                (void)hle_ipc_handle_cmif((uint32_t)x[0], g_hle_guest_base + HLE_GUEST_TLS_BASE, 0x100u);
            }
            x[0] = 0;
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
                case 18ULL: value = 0x0100000000001000ULL; break; /* ProgramId */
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
