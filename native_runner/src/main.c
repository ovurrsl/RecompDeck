// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "../include/recomp_host_api.h"
#include "../deck_hw/dock_monitor.h"
#include "../deck_hw/lra_haptics.h"
#include "../deck_hw/virtual_clock.h"
#include "../deck_hw/swkbd_osk.h"
#include "../deck_hw/deck_audio_out.h"
#include "../gpu_edenvk/gpu_edenvk.h"
#include "../gpu_edenvk/edenvk_vma_sirit.h"
#include "../gpu_edenvk/edenvk_maxwell_recomp.h"
#include "../gpu_edenvk/edenvk_maxwell_gpu.h"
#include "atomic_save.h"
#include "blackbox_shm.h"
#include "dual_unwinder.h"
#include "hle_kernel.h"
#include "open_sysdata.h"
#include "nvdec_vaapi.h"
#include "uma_memory.h"

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/un.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef O_BINARY
#define O_BINARY 0
#endif

#define DEFAULT_DATA_ROOT "/home/deck/homebrew/data/RecompDeck"
#define DEFAULT_SOCK_PATH "/tmp/deck-recomp.sock"
#define GUEST_ARENA_SIZE (1ULL << 39) /* 512 GiB Horizon 39-bit VA reservation (PROT_NONE, 0 RSS) */
#define GUEST_CODE_BASE  0x7100000000ULL
#define GUEST_CODE_SIZE  (256ULL << 20)
#define GUEST_HEAP_BASE  0x1000000000ULL
#define GUEST_HEAP_SIZE  HLE_GUEST_HEAP_MAX_SIZE
#define GUEST_STACK_BASE 0x70000000ULL
#define GUEST_STACK_SIZE HLE_GUEST_STACK_REGION_SIZE
#define GUEST_TLS_BASE   0x6FFE0000ULL
#define GUEST_TLS_SIZE   0x20000ULL
/* Additional module windows for multi-module titles (sdk / subsdkN loaded
   alongside main in one merged libgame.so; bases must match the driver's
   compile-time text bases). */
#define GUEST_SDK_BASE     0x7200000000ULL
#define GUEST_SDK_SIZE     (256ULL << 20)
#define GUEST_SUBSDK_BASE  0x7300000000ULL
#define GUEST_SUBSDK_SIZE  (256ULL << 20)

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { GUEST_CODE_BASE, GUEST_CODE_SIZE }, { GUEST_HEAP_BASE, GUEST_HEAP_SIZE },
    { GUEST_STACK_BASE, GUEST_STACK_SIZE }, { GUEST_TLS_BASE, GUEST_TLS_SIZE },
    { HLE_GUEST_USER_EXC_VA, HLE_GUEST_USER_EXC_SIZE },
    { HLE_GUEST_HID_BASE, HLE_HID_SHMEM_SIZE },
    { GUEST_SDK_BASE, GUEST_SDK_SIZE }, { GUEST_SUBSDK_BASE, GUEST_SUBSDK_SIZE },
};
const size_t GUEST_WINDOWS_COUNT = sizeof(GUEST_WINDOWS) / sizeof(GUEST_WINDOWS[0]);

static volatile sig_atomic_t g_should_exit = 0;
#ifndef _WIN32
static volatile sig_atomic_t g_signal_stop_efd = -1;
#endif
static pthread_mutex_t g_save_flush_mtx = PTHREAD_MUTEX_INITIALIZER;
static char g_save_dir[512] = {0};

/* Lock-free Live HLE/SVC Spoof Table (Mode 2 real-time return-code override) */
static uint8_t g_svc_spoof_active[256] = {0};
static uint64_t g_svc_spoof_result[256] = {0};

typedef struct RunnerIpcContext {
    int ep_fd;
    int ipc_fd;
    int stop_efd;
    const char *title_id;
    pthread_mutex_t lock;
    DockState dock_state;
    EdenVkConfig gpu_cfg;
    VirtualArmClock vclock;
    int audio_latency_ms;
    bool swap_ab_glyphs;
    bool developer_mode;
    int telemetry_mode;
} RunnerIpcContext;

static RunnerIpcContext *g_live_ipc_ctx = NULL;

static uint64_t host_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void handle_signal(int sig) {
    int saved_errno = errno;
    if (g_should_exit) {
        _exit(128 + sig);
    }
    g_should_exit = 1;
#ifndef _WIN32
    int efd = (int)g_signal_stop_efd;
    if (efd >= 0) {
        uint64_t one = 1ULL;
        ssize_t w = write(efd, &one, sizeof(one));
        (void)w;
    }
#endif
    errno = saved_errno;
}

static int host_flush_saves(void) {
    pthread_mutex_lock(&g_save_flush_mtx);
    (void)hle_fs_flush_all();
    if (g_save_dir[0] == '\0') {
        pthread_mutex_unlock(&g_save_flush_mtx);
        return 0;
    }
    /* Commit every journaled staged save (including nested save subdirectories)
       via atomic rename+fsync, then fsync the save directory itself. */
    (void)atomic_save_commit_all(g_save_dir);
#ifndef _WIN32
    int dir_fd = open(g_save_dir, O_RDONLY | O_DIRECTORY);
    if (dir_fd >= 0) {
        fsync(dir_fd);
        close(dir_fd);
    }
#endif
    pthread_mutex_unlock(&g_save_flush_mtx);
    return 0;
}

static void host_poll_dock_mode(RunnerIpcContext *ipc_ctx) {
    if (!ipc_ctx) return;
    bool docked_changed = false;
    bool is_docked = false;
    uint32_t rw = 0u, rh = 0u;
    bool fsr = false, p2 = false;

    pthread_mutex_lock(&ipc_ctx->lock);
    bool polled = dock_poll_external_display(
        &ipc_ctx->dock_state,
        host_monotonic_ns(),
        ipc_ctx->dock_state.external_controller_present,
        &docked_changed
    );
    if (polled && docked_changed) {
        is_docked = ipc_ctx->dock_state.external_display_connected;
        rw = ipc_ctx->dock_state.render_width;
        rh = ipc_ctx->dock_state.render_height;
        fsr = ipc_ctx->dock_state.fsr_enabled;
        p2 = ipc_ctx->dock_state.builtin_demoted_to_p2;
    }
    pthread_mutex_unlock(&ipc_ctx->lock);

    if (polled && docked_changed) {
        hle_oe_set_docked_mode(is_docked);
        fprintf(
            stderr,
            "[deck-dock] mode changed -> %s (%ux%u, fsr=%d, builtin_p2=%d)\n",
            is_docked ? "docked" : "handheld",
            rw,
            rh,
            fsr ? 1 : 0,
            p2 ? 1 : 0
        );
    }
}

static void host_mem_barrier_dmb(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
static void host_mem_barrier_dsb(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
static void host_mem_barrier_isb(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }

static int g_crash_trace_enabled = 0;

static void log_guest_break_frames(const uint64_t *x);

static uint64_t host_svc_dispatch(uint32_t svc_id, uint64_t *regs_x0_x7) {
    uint64_t arg0 = regs_x0_x7 ? regs_x0_x7[0] : 0;
    uint64_t arg1 = regs_x0_x7 ? regs_x0_x7[1] : 0;
    /* The lifter passes the full X0-X30 register file pointer here; keep the
       crash-forensics TLS snapshot fresh at every SVC boundary when enabled. */
    if (g_crash_trace_enabled) {
        dual_unwinder_snapshot_regs(regs_x0_x7, 0, 0);
    }
    blackbox_shm_record(0, 0, 1, (uint16_t)svc_id, arg0, arg1, 0);
    if (svc_id == (uint32_t)HLE_SVC_BREAK && regs_x0_x7) {
        log_guest_break_frames(regs_x0_x7);
    }

    if (svc_id < 256u && __atomic_load_n(&g_svc_spoof_active[svc_id], __ATOMIC_ACQUIRE)) {
        return __atomic_load_n(&g_svc_spoof_result[svc_id], __ATOMIC_RELAXED);
    }
    /* Mode 2 spoof (above) wins; otherwise dispatch to the real HLE kernel. */
    return hle_svc_dispatch(svc_id, regs_x0_x7);
}

static void host_hle_log(int level, const char *tag, const char *msg) {
    fprintf(stderr, "[HLE:%d][%s] %s\n", level, tag ? tag : "CORE", msg ? msg : "");
}

static uint8_t *g_runner_guest_base = NULL;

/* Print the guest return address and frame-pointer chain when guest code breaks, so an
   abort can be traced to its caller offline (tools/symbolize_guest_pc.py). Only lifted
   code reaches host_svc_dispatch, and it always passes the full X0-X30 register file. */
static void log_guest_break_frames(const uint64_t *x) {
    enum { MAX_FRAMES = 16 };
    uint64_t fp = x[29];
    fprintf(stderr, "[HLE] svcBreak frames: lr=0x%llx", (unsigned long long)x[30]);
    for (int i = 0; i < MAX_FRAMES && g_runner_guest_base; ++i) {
        uint64_t rec[2];
        if (fp == 0ULL || (fp & 0xFULL) != 0ULL || !hle_is_guest_range_mapped(fp, sizeof(rec))) {
            break;
        }
        memcpy(rec, g_runner_guest_base + fp, sizeof(rec));
        if (rec[1] == 0ULL) {
            break;
        }
        fprintf(stderr, " 0x%llx", (unsigned long long)rec[1]);
        if (rec[0] <= fp) {
            break; /* frames must move up the stack */
        }
        fp = rec[0];
    }
    fputc('\n', stderr);
    fflush(stderr);
}
static pthread_mutex_t g_guest_gpu_mtx = PTHREAD_MUTEX_INITIALIZER;
static EdenVkContext g_guest_vk_ctx;
static bool g_guest_vk_init_tried = false;
static bool g_guest_vk_ready = false;
static EdenVkMaxwellGpu *g_guest_maxwell_gpu = NULL;
static bool g_windowed_mode = false;
static char g_window_title[128] = "RecompDeck";
#ifndef _WIN32
static volatile sig_atomic_t g_input_pump_stop = 0;
#endif
static bool g_input_pump_running = false;

static bool host_guest_range_ok_cb(uint64_t addr, uint64_t len) {
    return hle_is_guest_range_mapped(addr, len) != 0;
}

static bool host_gmmu_resolve_cb(
    void *user_data,
    uint64_t gpu_va,
    uint64_t len,
    uint64_t *out_guest_va
) {
    (void)user_data;
    uint64_t cpu_va = 0ULL;
    uint64_t avail = 0ULL;
    if (hle_nvdrv_resolve_gpu_va(gpu_va, &cpu_va, &avail) == 0) {
        if (len > avail) {
            return false;
        }
        if (out_guest_va) {
            *out_guest_va = cpu_va;
        }
        return true;
    }
    if (!hle_nvdrv_has_as_mappings() && hle_is_guest_range_mapped(gpu_va, len)) {
        if (out_guest_va) {
            *out_guest_va = gpu_va;
        }
        return true;
    }
    return false;
}

static EdenVkMaxwellGpu *host_ensure_guest_maxwell_gpu(void) {
    if (g_guest_maxwell_gpu) {
        return g_guest_maxwell_gpu;
    }
    if (g_guest_vk_init_tried || !g_runner_guest_base) {
        return NULL;
    }
    g_guest_vk_init_tried = true;
    int vk_rc = -1;
    if (g_windowed_mode) {
        vk_rc = edenvk_init_windowed_swapchain(&g_guest_vk_ctx, g_window_title, 1280, 800);
        if (vk_rc == 0) {
            fprintf(stderr, "[deck-recomp-runner] live windowed Vulkan swapchain ready (1280x800, gpu=%s)\n",
                    g_guest_vk_ctx.gpu_name);
        } else {
            fprintf(stderr, "[deck-recomp-runner] windowed swapchain unavailable; falling back to headless RADV\n");
            vk_rc = edenvk_init_device(&g_guest_vk_ctx);
        }
    } else {
        vk_rc = edenvk_init_device(&g_guest_vk_ctx);
    }
    if (vk_rc == 0) {
        g_guest_maxwell_gpu = edenvk_maxwell_gpu_create(
            &g_guest_vk_ctx,
            g_runner_guest_base,
            GUEST_ARENA_SIZE,
            host_guest_range_ok_cb
        );
        if (g_guest_maxwell_gpu) {
            edenvk_set_gmmu_resolver(g_guest_maxwell_gpu, host_gmmu_resolve_cb, NULL);
            g_guest_vk_ready = true;
        } else {
            edenvk_destroy_device(&g_guest_vk_ctx);
        }
    }
    return g_guest_maxwell_gpu;
}

static void host_shutdown_guest_maxwell_gpu(void) {
    pthread_mutex_lock(&g_guest_gpu_mtx);
    if (g_guest_maxwell_gpu) {
        edenvk_maxwell_gpu_destroy(g_guest_maxwell_gpu);
        g_guest_maxwell_gpu = NULL;
    }
    if (g_guest_vk_ready) {
        edenvk_destroy_device(&g_guest_vk_ctx);
        g_guest_vk_ready = false;
    }
    g_guest_vk_init_tried = false;
    g_runner_guest_base = NULL;
    g_input_pump_running = false;
    pthread_mutex_unlock(&g_guest_gpu_mtx);
}

#ifndef _WIN32
static void *input_pump_thread_main(void *arg) {
    (void)arg;
    struct timespec ts = { .tv_sec = 0, .tv_nsec = 16000000L }; /* 16 ms */
    while (!g_input_pump_stop && !g_should_exit) {
        uint64_t btns = 0;
        int32_t lx = 0, ly = 0, rx = 0, ry = 0;
        EdenVkSixAxisSample sixaxis;
        memset(&sixaxis, 0, sizeof(sixaxis));
        sixaxis.accel_g[2] = -1.0f;
        int poll_rc = 0;
        bool have_win = false;

        pthread_mutex_lock(&g_guest_gpu_mtx);
        have_win = g_guest_vk_ready && g_guest_vk_ctx.sdl_window != NULL;
        if (have_win) {
            poll_rc = edenvk_poll_events(&g_guest_vk_ctx);
            (void)edenvk_get_gamepad_state(&g_guest_vk_ctx, &btns, &lx, &ly, &rx, &ry);
            (void)edenvk_get_sixaxis_state(&g_guest_vk_ctx, &sixaxis);
        }
        pthread_mutex_unlock(&g_guest_gpu_mtx);

        if (have_win) {
            hle_hid_write_buttons(btns, lx, ly, rx, ry);
            hle_hid_write_sixaxis(
                sixaxis.gyro_turns_per_sec,
                sixaxis.accel_g,
                sixaxis.timestamp_ns,
                sixaxis.valid
            );
            if (poll_rc != 0) {
                g_should_exit = 1;
                (void)host_flush_saves();
                hle_threads_shutdown();
                if (g_signal_stop_efd >= 0) {
                    uint64_t one = 1ULL;
                    ssize_t w = write((int)g_signal_stop_efd, &one, sizeof(one));
                    (void)w;
                }
                break;
            }
        }
        nanosleep(&ts, NULL);
    }
    return NULL;
}
#endif

static bool host_gpu_trace_enabled(void) {
    static int cached_state = -1;
    int state = __atomic_load_n(&cached_state, __ATOMIC_ACQUIRE);
    if (state < 0) {
        const char *v = getenv("RECOMPDECK_GPU_TRACE");
        state = (v != NULL && v[0] != '\0' && strcmp(v, "0") != 0) ? 1 : 0;
        __atomic_store_n(&cached_state, state, __ATOMIC_RELEASE);
    }
    return state != 0;
}

static int host_nvn_submit_commands(const void *cmd_buf, size_t cmd_size) {
    if (!cmd_buf || cmd_size == 0) {
        return 0;
    }
    bool is_gpfifo = false;
    bool resolved = false;
    uint64_t first_entry_hex = 0ULL;
    if ((cmd_size % sizeof(uint64_t)) == 0u) {
        const uint64_t *entries = (const uint64_t *)cmd_buf;
        size_t entry_count = cmd_size / sizeof(uint64_t);
        if (host_gpu_trace_enabled() && entry_count > 0u) {
            memcpy(&first_entry_hex, cmd_buf, sizeof(first_entry_hex));
        }
        for (size_t i = 0; i < entry_count; i++) {
            uint64_t gpu_va = entries[i] & 0xFFFFFFFFFCULL;
            uint32_t word_count = (uint32_t)((entries[i] >> 42) & 0x1FFFFFULL);
            if (gpu_va != 0ULL && word_count > 0u) {
                uint64_t cpu_va = 0ULL;
                uint64_t avail = 0ULL;
                if (hle_nvdrv_resolve_gpu_va(gpu_va, &cpu_va, &avail) == 0) {
                    is_gpfifo = true;
                    resolved = true;
                }
                break;
            }
        }
    } else if (host_gpu_trace_enabled() && cmd_size >= sizeof(uint32_t)) {
        uint32_t w0 = 0u;
        memcpy(&w0, cmd_buf, sizeof(w0));
        first_entry_hex = (uint64_t)w0;
    }

    pthread_mutex_lock(&g_guest_gpu_mtx);
    EdenVkMaxwellGpu *gpu = host_ensure_guest_maxwell_gpu();
    int rc = -1;
    if (gpu) {
        if (is_gpfifo) {
            rc = edenvk_maxwell_gpu_submit_gpfifo(
                gpu,
                (const uint64_t *)cmd_buf,
                cmd_size / sizeof(uint64_t)
            );
        } else {
            rc = edenvk_maxwell_gpu_submit(gpu, cmd_buf, cmd_size);
        }
    }
    if (host_gpu_trace_enabled()) {
        static uint32_t s_submit_trace_cnt = 0u;
        if (s_submit_trace_cnt < 5u) {
            s_submit_trace_cnt++;
            fprintf(stderr,
                    "[GPU_TRACE] host_submit#%u cmd_size=%llu is_gpfifo=%d first_entry=0x%016llx resolved=%d rc=%d\n",
                    s_submit_trace_cnt,
                    (unsigned long long)cmd_size,
                    is_gpfifo ? 1 : 0,
                    (unsigned long long)first_entry_hex,
                    resolved ? 1 : 0,
                    rc);
        }
    }
    pthread_mutex_unlock(&g_guest_gpu_mtx);
    return rc;
}

int hle_vi_get_last_queued_meta(
    int64_t *out_timestamp,
    int32_t out_crop[4],
    uint32_t *out_scaling_mode,
    uint32_t *out_transform
);

static int host_nvn_present_frame(uint32_t swapchain_idx) {
    uint64_t btns = 0;
    int32_t lx = 0, ly = 0, rx = 0, ry = 0;
    EdenVkSixAxisSample sixaxis;
    memset(&sixaxis, 0, sizeof(sixaxis));
    sixaxis.accel_g[2] = -1.0f;
    int poll_rc = 0;
    bool poll_here = false;

    uint32_t vi_slot = 0u, vi_nvmap_h = 0u, vi_off = 0u;
    uint32_t vi_w = 0u, vi_h = 0u, vi_stride = 0u, vi_fmt = 0u;
    uint64_t vi_cpu_va = 0ULL;
    int64_t vi_ts = 0;
    int32_t vi_crop[4] = {0, 0, 0, 0};
    uint32_t vi_scaling = 0u, vi_transform = 0u;
    bool have_vi_frame = (hle_vi_get_last_queued_frame(
        &vi_slot, &vi_nvmap_h, &vi_off, &vi_w, &vi_h, &vi_stride, &vi_fmt, &vi_cpu_va) == 0);
    uint64_t buf_gpu_va = 0ULL;
    if (have_vi_frame && vi_nvmap_h != 0u) {
        (void)hle_nvdrv_find_gpu_va(vi_nvmap_h, (uint64_t)vi_off, &buf_gpu_va);
    }

    pthread_mutex_lock(&g_guest_gpu_mtx);
    (void)host_ensure_guest_maxwell_gpu();
    poll_here = g_guest_vk_ready && g_guest_vk_ctx.sdl_window != NULL && !g_input_pump_running;
    if (poll_here) {
        poll_rc = edenvk_poll_events_and_gamepad(&g_guest_vk_ctx, &btns, &lx, &ly, &rx, &ry);
        (void)edenvk_get_sixaxis_state(&g_guest_vk_ctx, &sixaxis);
    }
    int rc = 0;
    if (g_guest_maxwell_gpu) {
        if (have_vi_frame) {
            (void)hle_vi_get_last_queued_meta(&vi_ts, vi_crop, &vi_scaling, &vi_transform);
            edenvk_maxwell_gpu_set_present_crop(
                g_guest_maxwell_gpu, vi_crop[0], vi_crop[1], vi_crop[2], vi_crop[3]);
            rc = edenvk_maxwell_gpu_present_buffer(
                g_guest_maxwell_gpu, buf_gpu_va, vi_w, vi_h, vi_stride, vi_fmt);
        } else {
            edenvk_maxwell_gpu_set_present_crop(g_guest_maxwell_gpu, 0, 0, 0, 0);
            rc = edenvk_maxwell_gpu_present(g_guest_maxwell_gpu, swapchain_idx);
        }
    }
    if (host_gpu_trace_enabled()) {
        static uint64_t s_present_trace_cnt = 0ULL;
        s_present_trace_cnt++;
        if (s_present_trace_cnt <= 5ULL || (s_present_trace_cnt % 60ULL) == 0ULL) {
            const char *audio_backend = deck_audio_out_backend_name();
            uint64_t audio_frames = deck_audio_out_frames_played();
            fprintf(stderr,
                    "[GPU_TRACE] host_present#%llu sc=%u have_vi=%d slot=%u nvmap=0x%x off=0x%x "
                    "dim=%ux%u stride=%u fmt=0x%x buf_va=0x%llx rc=%d audio=%s(%llu) "
                    "crop=(%d,%d,%d,%d) xform=0x%x\n",
                    (unsigned long long)s_present_trace_cnt,
                    swapchain_idx,
                    have_vi_frame ? 1 : 0,
                    vi_slot,
                    vi_nvmap_h,
                    vi_off,
                    vi_w,
                    vi_h,
                    vi_stride,
                    vi_fmt,
                    (unsigned long long)buf_gpu_va,
                    rc,
                    audio_backend ? audio_backend : "none",
                    (unsigned long long)audio_frames,
                    vi_crop[0],
                    vi_crop[1],
                    vi_crop[2],
                    vi_crop[3],
                    vi_transform);
        }
    }
    pthread_mutex_unlock(&g_guest_gpu_mtx);

    if (poll_here) {
        hle_hid_write_buttons(btns, lx, ly, rx, ry);
        hle_hid_write_sixaxis(
            sixaxis.gyro_turns_per_sec,
            sixaxis.accel_g,
            sixaxis.timestamp_ns,
            sixaxis.valid
        );
        if (poll_rc != 0) {
            g_should_exit = 1;
            (void)host_flush_saves();
        }
    }
    if (rc == 0 && g_live_ipc_ctx != NULL && !g_should_exit) {
        host_poll_dock_mode(g_live_ipc_ctx);
        uint64_t now_ns = host_monotonic_ns();
        pthread_mutex_lock(&g_live_ipc_ctx->lock);
        uint64_t sleep_ns = dock_compute_pace_sleep_ns(&g_live_ipc_ctx->dock_state, now_ns);
        pthread_mutex_unlock(&g_live_ipc_ctx->lock);
        if (sleep_ns > 0ULL && sleep_ns <= 100000000ULL) {
            struct timespec pace_ts;
            pace_ts.tv_sec = (time_t)(sleep_ns / 1000000000ULL);
            pace_ts.tv_nsec = (long)(sleep_ns % 1000000000ULL);
            nanosleep(&pace_ts, NULL);
        }
        pthread_mutex_lock(&g_live_ipc_ctx->lock);
        dock_on_frame_presented(&g_live_ipc_ctx->dock_state, host_monotonic_ns());
        pthread_mutex_unlock(&g_live_ipc_ctx->lock);
    }
    if (rc != 0) {
        return rc;
    }
    return g_should_exit ? 1 : 0;
}

static void enforce_radv_and_steam_env(const char *title_id) {
#ifdef _WIN32
    (void)title_id;
#else
    /* Force Native AMD RADV Vulkan when present, completely disable OpenGL */
    const char *radv_icd_path = "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json";
    setenv("AMD_VULKAN_ICD", "RADV", 1);
    if (access(radv_icd_path, R_OK) == 0) {
        setenv("VK_ICD_FILENAMES", radv_icd_path, 0);
    }
    setenv("LIBGL_ALWAYS_SOFTWARE", "0", 1);
    if (!getenv("STEAM_GAME") && title_id) {
        setenv("STEAM_GAME", title_id, 1);
    }
#endif
}

#ifndef _WIN32
static int setup_ipc_socket(const char *sock_path) {
    unlink(sock_path);
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 8) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static long parse_json_int_field(const char *buf, const char *key, long fallback) {
    const char *p = strstr(buf, key);
    if (!p) return fallback;
    const char *colon = strchr(p, ':');
    if (!colon) return fallback;
    return strtol(colon + 1, NULL, 0);
}

static bool parse_u32_after_token(const char *p, uint32_t *out_val) {
    if (!p || !out_val) return false;
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == '=' || *p == '"') {
        p++;
    }
    if (*p == '-') {
        *out_val = 0u;
        return true;
    }
    if (!isdigit((unsigned char)*p)) {
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(p, &end, 10);
    if (end == p) return false;
    if (errno == ERANGE || v > 1000UL) {
        *out_val = 120u;
        return true;
    }
    *out_val = (uint32_t)v;
    return true;
}

static bool parse_fps_cap_command(const char *buf, uint32_t *out_val) {
    if (!buf || !out_val) return false;
    static const char *const k_keys[] = {
        "\"target_fps_cap\"",
        "\"fps_cap\"",
        "\"cap\"",
        "\"value\"",
    };
    for (size_t i = 0; i < sizeof(k_keys) / sizeof(k_keys[0]); i++) {
        const char *p = strstr(buf, k_keys[i]);
        if (p) {
            const char *colon = strchr(p + strlen(k_keys[i]), ':');
            if (colon && parse_u32_after_token(colon + 1, out_val)) {
                return true;
            }
        }
    }
    const char *cmd = strstr(buf, "set_fps_cap");
    if (cmd) {
        return parse_u32_after_token(cmd + strlen("set_fps_cap"), out_val);
    }
    return false;
}

static void handle_ipc_client(RunnerIpcContext *ctx, int client_fd) {
    char buf[512];
    ssize_t r = read(client_fd, buf, sizeof(buf) - 1);
    if (r <= 0) return;
    buf[r] = '\0';

    pthread_mutex_lock(&ctx->lock);
    (void)dock_poll_gamescope_limiter(&ctx->dock_state);
    if (strstr(buf, "set_split_joycon")) {
        dock_set_split_joycon(&ctx->dock_state, strstr(buf, "true") != NULL);
    } else if (strstr(buf, "set_audio_latency")) {
        ctx->audio_latency_ms = (parse_json_int_field(buf, "\"ms\"", 15) >= 40) ? 40 : 15;
        deck_audio_out_set_latency_ms((uint32_t)ctx->audio_latency_ms);
    } else if (strstr(buf, "set_swap_ab_glyphs")) {
        ctx->swap_ab_glyphs = (strstr(buf, "true") != NULL);
    } else if (strstr(buf, "set_drs_lock")) {
        ctx->gpu_cfg.drs_locked = (strstr(buf, "true") != NULL);
    } else if (strstr(buf, "set_fsr31_fg")) {
        ctx->gpu_cfg.fsr31_framegen_enabled = (strstr(buf, "true") != NULL);
    } else if (strstr(buf, "set_r5_turbo")) {
        long mult = parse_json_int_field(buf, "\"multiplier\"", 1);
        virtual_clock_set_r5_turbo(&ctx->vclock, (uint32_t)(mult < 1 ? 1 : (mult > 3 ? 3 : mult)));
    } else if (strstr(buf, "set_time_travel")) {
        long off_sec = parse_json_int_field(buf, "\"offset_sec\"", 0);
        virtual_clock_set_time_travel_offset(&ctx->vclock, (int64_t)off_sec);
    } else if (strstr(buf, "prepare_for_sleep")) {
        {
            uint64_t now_ns = host_monotonic_ns();
            const char *hn = strstr(buf, "\"host_ns\"");
            if (hn) {
                hn = strchr(hn, ':');
                if (hn) now_ns = strtoull(hn + 1, NULL, 10); /* Python time.monotonic_ns() == CLOCK_MONOTONIC */
            }
            virtual_clock_on_prepare_for_sleep(&ctx->vclock, strstr(buf, "\"enabled\": true") != NULL || strstr(buf, "\"enabled\":true") != NULL, now_ns);
        }
    } else if (strstr(buf, "set_developer_mode")) {
        ctx->developer_mode = (strstr(buf, "true") != NULL);
        if (!ctx->developer_mode) ctx->telemetry_mode = 0;
    } else if (strstr(buf, "set_telemetry_mode") && ctx->developer_mode) {
        long m = parse_json_int_field(buf, "\"mode\"", 0);
        ctx->telemetry_mode = (int)(m < 0 ? 0 : (m > 3 ? 3 : m));
    } else if (strstr(buf, "clear_spoof_svc") && ctx->developer_mode) {
        long svc = parse_json_int_field(buf, "\"svc_id\"", -1);
        if (svc >= 0 && svc < 256) {
            __atomic_store_n(&g_svc_spoof_active[svc], 0u, __ATOMIC_RELEASE);
        }
    } else if (strstr(buf, "spoof_svc") && ctx->developer_mode) {
        long svc = parse_json_int_field(buf, "\"svc_id\"", -1);
        long val = parse_json_int_field(buf, "\"result\"", 0);
        if (svc >= 0 && svc < 256) {
            __atomic_store_n(&g_svc_spoof_result[svc], (uint64_t)val, __ATOMIC_RELAXED);
            __atomic_store_n(&g_svc_spoof_active[svc], 1u, __ATOMIC_RELEASE);
        }
    } else if (strstr(buf, "uma_trim")) {
        uma_trim_host_heap();
    } else if (strstr(buf, "sync_gamescope_perf")) {
        dock_sync_gamescope_perf(&ctx->dock_state);
    } else if (strstr(buf, "set_fps_cap")) {
        uint32_t fps_cap = 0u;
        if (parse_fps_cap_command(buf, &fps_cap)) {
            dock_set_target_fps_cap(&ctx->dock_state, fps_cap);
        }
    }

    (void)dock_poll_steamos_telemetry(&ctx->dock_state, host_monotonic_ns());
    bool ipc_dock_changed = false;
    bool ipc_dock_now = false;
    if (dock_poll_external_display(
            &ctx->dock_state,
            host_monotonic_ns(),
            ctx->dock_state.external_controller_present,
            &ipc_dock_changed) &&
        ipc_dock_changed) {
        ipc_dock_now = ctx->dock_state.external_display_connected;
    }

    char resp[1536];
    snprintf(
        resp,
        sizeof(resp),
        "{\"running\":true,\"title_id\":\"%s\",\"fps\":60.0,\"refresh_hz\":%u,\"docked\":%s,"
        "\"split_joycon\":%s,\"audio_latency_ms\":%d,\"swap_ab_glyphs\":%s,\"drs_locked\":%s,"
        "\"fsr31_fg\":%s,\"r5_turbo\":%u,\"time_travel_sec\":%lld,\"frozen_for_sleep\":%s,"
        "\"accumulated_sleep_ns\":%llu,\"developer_mode\":%s,\"telemetry_mode\":%d,"
        "\"device_profile\":\"%s\",\"max_refresh_hz\":%u,\"target_fps_cap\":%u,"
        "\"vrr_supported\":%s,\"dynamic_fps_limiter\":%s,\"hdr_supported\":%s,"
        "\"apu_watts\":%.1f,\"temp_c\":%.1f,\"battery_pct\":%d,\"battery_charging\":%s,"
        "\"gpu_mhz\":%u,\"cpu_mhz\":%u}\n",
        ctx->title_id ? ctx->title_id : "0000000000000000",
        ctx->dock_state.gamescope_refresh_hz,
        ctx->dock_state.external_display_connected ? "true" : "false",
        ctx->dock_state.npad_mode == NPAD_MODE_SPLIT_JOYCON ? "true" : "false",
        ctx->audio_latency_ms,
        ctx->swap_ab_glyphs ? "true" : "false",
        ctx->gpu_cfg.drs_locked ? "true" : "false",
        ctx->gpu_cfg.fsr31_framegen_enabled ? "true" : "false",
        ctx->vclock.r5_turbo_multiplier,
        (long long)ctx->vclock.time_travel_offset_sec,
        ctx->vclock.frozen_for_sleep ? "true" : "false",
        (unsigned long long)ctx->vclock.accumulated_sleep_ns,
        ctx->developer_mode ? "true" : "false",
        ctx->telemetry_mode,
        dock_profile_name(ctx->dock_state.device_profile),
        ctx->dock_state.max_refresh_hz,
        ctx->dock_state.target_fps_cap,
        ctx->dock_state.vrr_supported ? "true" : "false",
        ctx->dock_state.dynamic_fps_limiter ? "true" : "false",
        ctx->dock_state.hdr_supported ? "true" : "false",
        (double)ctx->dock_state.telemetry.apu_watts,
        (double)ctx->dock_state.telemetry.temp_c,
        ctx->dock_state.telemetry.battery_pct,
        ctx->dock_state.telemetry.battery_charging ? "true" : "false",
        ctx->dock_state.telemetry.gpu_mhz,
        ctx->dock_state.telemetry.cpu_mhz
    );
    pthread_mutex_unlock(&ctx->lock);
    if (ipc_dock_changed) {
        hle_oe_set_docked_mode(ipc_dock_now);
    }

    ssize_t w = write(client_fd, resp, strlen(resp));
    (void)w;
}

static void *ipc_epoll_thread_main(void *arg) {
    RunnerIpcContext *ctx = (RunnerIpcContext *)arg;
    struct epoll_event events[4];

    /* Non-polling blocking epoll_wait (-1): 0.0% CPU while idle, instant live response mid-game */
    while (true) {
        int n = epoll_wait(ctx->ep_fd, events, 4, -1);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < n; i++) {
            if (events[i].data.fd == ctx->stop_efd) {
                if (g_should_exit) {
                    (void)host_flush_saves();
                    hle_threads_shutdown();
                }
                return NULL;
            }
            if (events[i].data.fd == ctx->ipc_fd) {
                while (true) {
                    int client = accept4(ctx->ipc_fd, NULL, NULL, SOCK_CLOEXEC);
                    if (client < 0) break;
                    handle_ipc_client(ctx, client);
                    close(client);
                }
            }
        }
    }
    return NULL;
}
#endif

static int run_guest_entry_sequence(const RecompHostAPI_v1 *api, void *handle, recomp_module_entry_fn entry);

#define MAX_INIT_ARRAY_SPECS 16

typedef struct InitArraySpec {
    uint64_t va;
    uint32_t count;
} InitArraySpec;

static InitArraySpec g_init_arrays[MAX_INIT_ARRAY_SPECS];
static size_t g_init_array_count = 0;

static bool parse_init_array_spec(const char *spec, InitArraySpec *out) {
    if (!spec || !out) {
        return false;
    }
    const char *colon = strchr(spec, ':');
    if (!colon || colon == spec || colon[1] == '\0' || strchr(colon + 1, ':') != NULL) {
        return false;
    }
    size_t va_len = (size_t)(colon - spec);
    if (va_len >= 32u) {
        return false;
    }
    char va_buf[32];
    memcpy(va_buf, spec, va_len);
    va_buf[va_len] = '\0';
    if (va_buf[0] == '-' || va_buf[0] == '+' || va_buf[0] == ' ' || va_buf[0] == '\t') {
        return false;
    }
    errno = 0;
    char *end_va = NULL;
    unsigned long long va_ull = strtoull(va_buf, &end_va, 16);
    if (errno == ERANGE || end_va == va_buf || *end_va != '\0') {
        return false;
    }
    const char *cnt_str = colon + 1;
    if (cnt_str[0] == '-' || cnt_str[0] == '+' || cnt_str[0] == ' ' || cnt_str[0] == '\t') {
        return false;
    }
    int cnt_base = (cnt_str[0] == '0' && (cnt_str[1] == 'x' || cnt_str[1] == 'X')) ? 16 : 10;
    errno = 0;
    char *end_cnt = NULL;
    unsigned long long cnt_ull = strtoull(cnt_str, &end_cnt, cnt_base);
    if (errno == ERANGE || end_cnt == cnt_str || *end_cnt != '\0' || cnt_ull > UINT32_MAX) {
        return false;
    }
    uint64_t va = (uint64_t)va_ull;
    uint32_t count = (uint32_t)cnt_ull;
    if (va > GUEST_ARENA_SIZE ||
        (count > 0u && (va > GUEST_ARENA_SIZE - 8ULL ||
                        (uint64_t)count > (GUEST_ARENA_SIZE - va) / 8ULL))) {
        return false;
    }
    out->va = va;
    out->count = count;
    return true;
}

typedef uint64_t (*recomp_fn_ptr_t)(const RecompHostAPI_v1 *, uint64_t *, uint64_t);
typedef recomp_fn_ptr_t (*recomp_lookup_fn_t)(uint64_t);

static char *trim_ascii_ws(char *s) {
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') {
        s++;
    }
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n')) {
        s[--len] = '\0';
    }
    return s;
}

static int run_init_arrays(const RecompHostAPI_v1 *api, recomp_lookup_fn_t lookup, uint64_t sp) {
    const uint8_t *guest_base = api->guest_base;
    size_t total = 0;
    for (size_t s = 0; s < g_init_array_count; s++) {
        uint64_t va = g_init_arrays[s].va;
        uint32_t count = g_init_arrays[s].count;
        for (uint32_t i = 0; i < count; i++) {
            if (g_should_exit) {
                return 0;
            }
            if (va > GUEST_ARENA_SIZE - 8ULL ||
                (uint64_t)i > (GUEST_ARENA_SIZE - 8ULL - va) / 8ULL) {
                fprintf(stderr, "[deck-recomp-runner] init_array range 0x%llX[%u] out of arena bounds\n",
                        (unsigned long long)va, i);
                return 2;
            }
            uint64_t slot_va = va + (uint64_t)i * 8ULL;
            if (!hle_is_guest_range_mapped(slot_va, sizeof(uint64_t))) {
                fprintf(stderr, "[deck-recomp-runner] init_array slot 0x%llX out of mapped guest range\n",
                        (unsigned long long)slot_va);
                return 2;
            }
            uint64_t fn_va = 0ULL;
            memcpy(&fn_va, guest_base + slot_va, sizeof(fn_va));
            if (fn_va == 0ULL) {
                continue;
            }
            recomp_fn_ptr_t fn = lookup ? lookup(fn_va) : NULL;
            if (!fn) {
                fprintf(stderr,
                        "[deck-recomp-runner] warning: init_array slot 0x%llX target 0x%llX not found\n",
                        (unsigned long long)slot_va, (unsigned long long)fn_va);
                continue;
            }
            uint64_t entry_regs[32];
            memset(entry_regs, 0, sizeof(entry_regs));
            entry_regs[0] = HLE_HANDLE_MAIN_THREAD;
            entry_regs[1] = 0ULL;
            (void)fn(api, entry_regs, sp);
            total++;
        }
    }
    fprintf(stderr, "[deck-recomp-runner] ran %llu init_array constructors\n",
            (unsigned long long)total);
    return 0;
}

static int run_guest_entry_sequence(const RecompHostAPI_v1 *api, void *handle, recomp_module_entry_fn entry) {
    /* RECOMPDECK_ENTRY_OFF=<seq>: comma-separated entry sequence of
       "va:<addr>", "init_arrays", or "<hex_off>" (GUEST_CODE_BASE + off).
       When unset/empty, call recomp_module_entry(api). */
    const char *entry_off_env = getenv("RECOMPDECK_ENTRY_OFF");
    if (!entry_off_env || !*entry_off_env) {
        return entry(api);
    }

    recomp_lookup_fn_t lookup = (recomp_lookup_fn_t)dlsym(handle, "recomp_lookup_fn");
    char *seq = strdup(entry_off_env);
    if (!seq) {
        return 1;
    }

    uint64_t sp = GUEST_STACK_BASE + HLE_GUEST_MAIN_STACK_SIZE - 0x1000;
    int rc = 0;
    bool any_token = false;
    char *saveptr = NULL;

    for (char *raw_tok = strtok_r(seq, ",", &saveptr);
         raw_tok != NULL && !g_should_exit;
         raw_tok = strtok_r(NULL, ",", &saveptr)) {
        char *tok = trim_ascii_ws(raw_tok);
        if (*tok == '\0') {
            continue;
        }
        any_token = true;

        if (strcmp(tok, "init_arrays") == 0) {
            rc = run_init_arrays(api, lookup, sp);
            if (rc != 0) {
                break;
            }
            continue;
        }

        bool is_va = (strncmp(tok, "va:", 3) == 0);
        const char *num_str = is_va ? (tok + 3) : tok;
        if (*num_str == '\0' || *num_str == '-' || *num_str == '+') {
            fprintf(stderr, "[deck-recomp-runner] invalid entry override token '%s'\n", tok);
            rc = 2;
            break;
        }
        errno = 0;
        char *end_num = NULL;
        unsigned long long parsed = strtoull(num_str, &end_num, 0);
        if (errno == ERANGE || end_num == num_str || *end_num != '\0') {
            fprintf(stderr, "[deck-recomp-runner] invalid entry override token '%s'\n", tok);
            rc = 2;
            break;
        }

        uint64_t target_va = is_va ? (uint64_t)parsed : (GUEST_CODE_BASE + (uint64_t)parsed);
        recomp_fn_ptr_t fn = lookup ? lookup(target_va) : NULL;
        if (!fn) {
            if (is_va) {
                fprintf(stderr, "[deck-recomp-runner] entry override VA 0x%llX not found\n",
                        (unsigned long long)target_va);
            } else {
                fprintf(stderr, "[deck-recomp-runner] entry override offset 0x%llX not found\n",
                        parsed);
            }
            rc = 2;
            break;
        }

        uint64_t entry_regs[32];
        memset(entry_regs, 0, sizeof(entry_regs));
        entry_regs[0] = HLE_HANDLE_MAIN_THREAD;
        entry_regs[1] = 0ULL;

        if (is_va) {
            fprintf(stderr, "[deck-recomp-runner] entry override: calling guest fn at 0x%llX\n",
                    (unsigned long long)target_va);
        } else {
            fprintf(stderr, "[deck-recomp-runner] entry override: calling guest fn at 0x%llX (off 0x%llX)\n",
                    (unsigned long long)target_va, parsed);
        }
        rc = (int)fn(api, entry_regs, sp);
        fprintf(stderr, "[deck-recomp-runner] entry override returned %d x0=0x%llX x1=0x%llX x2=0x%llX\n",
                rc, (unsigned long long)entry_regs[0], (unsigned long long)entry_regs[1],
                (unsigned long long)entry_regs[2]);
    }

    free(seq);
    if (!any_token && !g_should_exit) {
        return entry(api);
    }
    return rc;
}

#ifdef _WIN32
typedef struct GuestMainArgs {
    const RecompHostAPI_v1 *api;
    void *handle;
    recomp_module_entry_fn entry;
    int rc;
} GuestMainArgs;

static volatile int g_guest_done = 0;

static void *guest_main_thread_fn(void *arg) {
    GuestMainArgs *ga = (GuestMainArgs *)arg;
    ga->rc = run_guest_entry_sequence(ga->api, ga->handle, ga->entry);
    __atomic_store_n(&g_guest_done, 1, __ATOMIC_RELEASE);
    return NULL;
}
#endif

int main(int argc, char **argv) {
#ifdef _WIN32
    _set_fmode(_O_BINARY);
#endif
    const char *title_id = NULL;
    const char *explicit_lib = NULL;
    const char *patches_path = NULL;
    const char *romfs_arg = NULL;
    const char *save_dir_arg = NULL;
    int present_test = 0;
    int gpu_compute_test = 0;
    int gpu_maxwell_test = 0;
    int gpu_draw_test = 0;
    int gpu_3d_test = 0;
    int gpu_tex_test = 0;
    int audio_test = 0;
    bool windowed_flag = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--run") == 0 && i + 1 < argc) {
            title_id = argv[++i];
        } else if (strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
            explicit_lib = argv[++i];
        } else if (strcmp(argv[i], "--patches") == 0 && i + 1 < argc) {
            patches_path = argv[++i];
        } else if (strcmp(argv[i], "--romfs") == 0 && i + 1 < argc) {
            romfs_arg = argv[++i];
        } else if (strcmp(argv[i], "--save-dir") == 0 && i + 1 < argc) {
            save_dir_arg = argv[++i];
        } else if (strcmp(argv[i], "--title-id") == 0 && i + 1 < argc) {
            title_id = argv[++i];
        } else if (strcmp(argv[i], "--present-test") == 0) {
            present_test = 1;
        } else if (strcmp(argv[i], "--gpu-compute-test") == 0) {
            gpu_compute_test = 1;
        } else if (strcmp(argv[i], "--gpu-maxwell-test") == 0) {
            gpu_maxwell_test = 1;
        } else if (strcmp(argv[i], "--gpu-draw-test") == 0) {
            gpu_draw_test = 1;
        } else if (strcmp(argv[i], "--gpu-3d-test") == 0) {
            gpu_3d_test = 1;
        } else if (strcmp(argv[i], "--gpu-tex-test") == 0) {
            gpu_tex_test = 1;
        } else if (strcmp(argv[i], "--audio-test") == 0) {
            audio_test = 1;
        } else if (strcmp(argv[i], "--windowed") == 0) {
            windowed_flag = true;
        } else if (strcmp(argv[i], "--init-array") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for --init-array (expected <va_hex>:<count>)\n");
                return 2;
            }
            if (g_init_array_count >= MAX_INIT_ARRAY_SPECS) {
                fprintf(stderr, "too many --init-array options (max %d)\n", MAX_INIT_ARRAY_SPECS);
                return 2;
            }
            InitArraySpec spec_parsed;
            if (!parse_init_array_spec(argv[++i], &spec_parsed)) {
                fprintf(stderr, "bad --init-array spec '%s' (expected <va_hex>:<count>)\n", argv[i]);
                return 2;
            }
            g_init_arrays[g_init_array_count++] = spec_parsed;
        }
    }
    {
        const char *win_env = getenv("RECOMPDECK_WINDOWED");
        const char *headless_env = getenv("RECOMPDECK_HEADLESS");
        const char *disp_env = getenv("DISPLAY");
        const char *wayland_env = getenv("WAYLAND_DISPLAY");
        bool force_headless = (headless_env && strcmp(headless_env, "1") == 0) ||
                              (win_env && strcmp(win_env, "0") == 0);
        if (windowed_flag) {
            g_windowed_mode = true;
        } else if (force_headless) {
            g_windowed_mode = false;
        } else if ((win_env && win_env[0] != '\0' && strcmp(win_env, "0") != 0) ||
                   (disp_env && disp_env[0] != '\0') ||
                   (wayland_env && wayland_env[0] != '\0')) {
            g_windowed_mode = true;
        }
        if (title_id && title_id[0] != '\0') {
            snprintf(g_window_title, sizeof(g_window_title), "RecompDeck - %s", title_id);
        } else {
            snprintf(g_window_title, sizeof(g_window_title), "RecompDeck");
        }
    }

    if (audio_test) {
        return deck_audio_out_selftest() == 0 ? 0 : 1;
    }

    enforce_radv_and_steam_env(title_id ? title_id : "0000000000000000");

    RunnerIpcContext ipc_ctx;
    memset(&ipc_ctx, 0, sizeof(ipc_ctx));
    ipc_ctx.ep_fd = -1;
    ipc_ctx.ipc_fd = -1;
    ipc_ctx.stop_efd = -1;
    ipc_ctx.title_id = title_id;
    ipc_ctx.audio_latency_ms = 15;
    pthread_mutex_init(&ipc_ctx.lock, NULL);
    dock_state_init(&ipc_ctx.dock_state);
    (void)dock_detect_steamos_profile(&ipc_ctx.dock_state, NULL, NULL);
    dock_sync_gamescope_perf(&ipc_ctx.dock_state);
    fprintf(stderr,
            "[deck-hw] profile=%s refresh=%uHz max_refresh=%uHz fps_cap=%u vrr=%s dyn_fps=%s hdr=%s\n",
            dock_profile_name(ipc_ctx.dock_state.device_profile),
            ipc_ctx.dock_state.gamescope_refresh_hz,
            ipc_ctx.dock_state.max_refresh_hz,
            ipc_ctx.dock_state.target_fps_cap,
            ipc_ctx.dock_state.vrr_supported ? "on" : "off",
            ipc_ctx.dock_state.dynamic_fps_limiter ? "on" : "off",
            ipc_ctx.dock_state.hdr_supported ? "on" : "off");

    if (gpu_compute_test || gpu_maxwell_test || gpu_draw_test || gpu_3d_test || gpu_tex_test) {
        EdenVkContext vctx;
        memset(&vctx, 0, sizeof(vctx));
        if (edenvk_init_device(&vctx) != 0) {
            return 1;
        }
        int grc = gpu_tex_test ? edenvk_run_maxwell_tex_selftest(&vctx)
                               : (gpu_3d_test ? edenvk_run_maxwell_3d_selftest(&vctx)
                                              : (gpu_draw_test ? edenvk_run_maxwell_draw_selftest(&vctx)
                                                               : (gpu_maxwell_test ? edenvk_run_maxwell_recomp_selftest(&vctx)
                                                                                   : edenvk_run_vma_sirit_compute_selftest(&vctx))));
        edenvk_destroy_device(&vctx);
        return grc == 0 ? 0 : 1;
    }

    if (present_test) {
        EdenVkContext vctx;
        memset(&vctx, 0, sizeof(vctx));
        if (edenvk_init_windowed_swapchain(&vctx, "RecompDeck", 1280, 800) != 0) {
            return 1;
        }
        uint64_t btns = 0;
        int32_t lx = 0, ly = 0, rx = 0, ry = 0;
        EdenVkSixAxisSample sixaxis;
        memset(&sixaxis, 0, sizeof(sixaxis));
        sixaxis.accel_g[2] = -1.0f;
        (void)edenvk_poll_events_and_gamepad(&vctx, &btns, &lx, &ly, &rx, &ry);
        (void)edenvk_get_sixaxis_state(&vctx, &sixaxis);
        hle_hid_write_buttons(btns, lx, ly, rx, ry);
        hle_hid_write_sixaxis(
            sixaxis.gyro_turns_per_sec,
            sixaxis.accel_g,
            sixaxis.timestamp_ns,
            sixaxis.valid
        );
        int prc = edenvk_present_solid_color(&vctx, 0.1f, 0.4f, 0.8f);
        edenvk_destroy_device(&vctx);
        return prc == 0 ? 0 : 1;
    }

    if (!title_id && !explicit_lib) {
        fprintf(stderr, "Usage: %s --run <TitleID> | --lib <path/to/libgame.so>\n", argv[0]);
        return 2;
    }

#ifdef _WIN32
    signal(SIGTERM, handle_signal);
    signal(SIGINT, handle_signal);
#else
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_signal;
    sigfillset(&sa.sa_mask);
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
#endif

    const char *data_root = getenv("RECOMPDECK_DATA_DIR");
    if (!data_root) data_root = DEFAULT_DATA_ROOT;

    char lib_path[1024];
    if (explicit_lib) {
        snprintf(lib_path, sizeof(lib_path), "%s", explicit_lib);
    } else {
        snprintf(lib_path, sizeof(lib_path), "%s/games/%s/libgame.so", data_root, title_id);
    }
    {
        const char *save_env = getenv("RECOMPDECK_SAVE_DIR");
        const char *eff_save = (save_dir_arg && save_dir_arg[0]) ? save_dir_arg
                             : ((save_env && save_env[0]) ? save_env : NULL);
        if (eff_save) {
            snprintf(g_save_dir, sizeof(g_save_dir), "%s", eff_save);
        } else if (title_id && title_id[0]) {
            snprintf(g_save_dir, sizeof(g_save_dir), "%s/saves/%s", data_root, title_id);
        }
    }

    /* Allocate non-zero guest_base virtual memory arena (no sudo / vm.mmap_min_addr=0) */
    uint8_t *guest_base = (uint8_t *)mmap(
        NULL,
        GUEST_ARENA_SIZE,
        PROT_NONE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
        -1,
        0
    );
    if (guest_base == MAP_FAILED) {
        perror("mmap guest_base");
        return 1;
    }
    {
        for (size_t r = 0; r < sizeof(GUEST_WINDOWS) / sizeof(GUEST_WINDOWS[0]); r++) {
            if (mprotect(guest_base + GUEST_WINDOWS[r].base, GUEST_WINDOWS[r].size, PROT_READ | PROT_WRITE) != 0) {
                perror("mprotect guest region");
                return 1;
            }
        }
    }
    memset(guest_base + HLE_GUEST_USER_EXC_VA, 0, (size_t)HLE_GUEST_USER_EXC_SIZE);
    hle_kernel_init(guest_base, GUEST_ARENA_SIZE);
    {
        const char *romfs_env = getenv("RECOMPDECK_ROMFS_ROOT");
        const char *eff_romfs = (romfs_arg && romfs_arg[0]) ? romfs_arg : romfs_env;
        if (eff_romfs && eff_romfs[0]) {
            hle_fs_set_romfs_root(eff_romfs);
        }
        if (g_save_dir[0] != '\0') {
            hle_fs_set_save_root(g_save_dir);
        }
        if (title_id && title_id[0] != '\0') {
            uint64_t tid = strtoull(title_id, NULL, 16);
            if (tid != 0ULL) {
                hle_kernel_set_program_id(tid);
            }
        }
    }
    /* --load <file>@<hexaddr>: copy pre-relocated segment images into guest memory */
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--load") != 0) continue;
        char spec[1100];
        snprintf(spec, sizeof(spec), "%s", argv[++i]);
        char *at = strrchr(spec, '@');
        if (!at) { fprintf(stderr, "bad --load spec\n"); return 2; }
        *at = 0;
        uint64_t addr = strtoull(at + 1, NULL, 16);
        FILE *f = fopen(spec, "rb");
        if (!f) { perror("--load open"); return 2; }
        fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
        int in_window = 0;
        for (size_t w = 0; w < sizeof(GUEST_WINDOWS) / sizeof(GUEST_WINDOWS[0]); w++) {
            uint64_t wb = GUEST_WINDOWS[w].base, ws = GUEST_WINDOWS[w].size;
            if (addr >= wb && addr + (uint64_t)len >= addr && addr + (uint64_t)len <= wb + ws) { in_window = 1; break; }
        }
        if (!in_window) {
            fprintf(stderr, "--load out of range\n"); return 2;
        }
        if (fread(guest_base + addr, 1, (size_t)len, f) != (size_t)len) { perror("--load read"); return 2; }
        fclose(f);
    }

    /* --patch-script <file>: RDPT{u32 count}{u64 guest_addr,u32 len,bytes}...
       built by py_modules/patch_loader.py from the title's mods directory
       (.pchtxt and .ips mod files); applied into the guest arena
       (bounds-checked) before the guest entry point runs. */
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--patch-script") != 0) continue;
        const char *spec = argv[++i];
        FILE *pf = fopen(spec, "rb");
        if (!pf) { perror("--patch-script open"); return 2; }
        fseek(pf, 0, SEEK_END);
        long flen_long = ftell(pf);
        fseek(pf, 0, SEEK_SET);
        if (flen_long < 8) { fclose(pf); fprintf(stderr, "--patch-script too small\n"); return 2; }
        size_t flen = (size_t)flen_long;
        char *blob = (char *)malloc(flen);
        if (!blob) { fclose(pf); return 2; }
        if (fread(blob, 1, flen, pf) != flen) { free(blob); fclose(pf); perror("--patch-script read"); return 2; }
        fclose(pf);
        if (memcmp(blob, "RDPT", 4) != 0) { free(blob); fprintf(stderr, "--patch-script bad magic\n"); return 2; }
        uint32_t patch_count;
        memcpy(&patch_count, blob + 4, sizeof(patch_count));
        size_t cur = 8;
        int patch_ok = 1;
        for (uint32_t k = 0; k < patch_count && patch_ok; k++) {
            if (cur + 12 > flen) { patch_ok = 0; break; }
            uint64_t addr;
            uint32_t len;
            memcpy(&addr, blob + cur, sizeof(addr));
            memcpy(&len, blob + cur + 8, sizeof(len));
            cur += 12;
            if ((size_t)len > flen - cur) { patch_ok = 0; break; }
            if (addr > GUEST_ARENA_SIZE || (uint64_t)len > GUEST_ARENA_SIZE - addr) { patch_ok = 0; break; }
            memcpy(guest_base + addr, blob + cur, len);
            cur += len;
        }
        free(blob);
        if (!patch_ok) { fprintf(stderr, "--patch-script corrupt or out of arena range\n"); return 2; }
    }

    /* --patches <file>: RDPA{u32 count}{u64 slot_va, u64 value, u8 mode}[pad]
       nnrtld relocation records computed at compile time: mode 0 assigns
       *(u64 *)slot_va = value (resolved GOT/import slot), mode 1 adds
       *(u64 *)slot_va += value (RELATIVE reloc, value = module base).
       Applied after all --load segments, before the entry point runs. */
    if (patches_path) {
        FILE *pf = fopen(patches_path, "rb");
        if (!pf) { perror("--patches open"); return 2; }
        fseek(pf, 0, SEEK_END);
        long flen_long = ftell(pf);
        fseek(pf, 0, SEEK_SET);
        if (flen_long < 8) { fclose(pf); fprintf(stderr, "--patches too small\n"); return 2; }
        size_t flen = (size_t)flen_long;
        char *blob = (char *)malloc(flen);
        if (!blob) { fclose(pf); return 2; }
        if (fread(blob, 1, flen, pf) != flen) { free(blob); fclose(pf); perror("--patches read"); return 2; }
        fclose(pf);
        if (memcmp(blob, "RDPA", 4) != 0) { free(blob); fprintf(stderr, "--patches bad magic\n"); return 2; }
        uint32_t patch_count;
        memcpy(&patch_count, blob + 4, sizeof(patch_count));
        size_t cur = 8;
        int patch_ok = 1;
        for (uint32_t k = 0; k < patch_count && patch_ok; k++) {
            if (cur + 24 > flen) { patch_ok = 0; break; }
            uint64_t slot_va, value;
            uint8_t mode = (uint8_t)blob[cur + 16];
            memcpy(&slot_va, blob + cur, sizeof(slot_va));
            memcpy(&value, blob + cur + 8, sizeof(value));
            cur += 24;
            if (slot_va > GUEST_ARENA_SIZE - 8) { patch_ok = 0; break; }
            if (mode == 0) {
                memcpy(guest_base + slot_va, &value, sizeof(value));
            } else if (mode == 1) {
                uint64_t cur_v;
                memcpy(&cur_v, guest_base + slot_va, sizeof(cur_v));
                cur_v += value;
                memcpy(guest_base + slot_va, &cur_v, sizeof(cur_v));
            } else {
                patch_ok = 0;
            }
        }
        free(blob);
        if (!patch_ok) { fprintf(stderr, "--patches corrupt or out of arena range\n"); return 2; }
        fprintf(stderr, "[deck-recomp-runner] applied %u relocation patches\n", patch_count);
    }

    /* The SDK expects *(TPIDRRO_EL0 + 0x1F8) to point at its TLS context
       struct (rtld installs it at load; our lifter materializes
       TPIDRRO_EL0 as GUEST_TLS_BASE).  Point the slot at zeroed scratch
       inside the TLS window so early nn::os readers/writers stay mapped.
       The word at context+0x1B0 is the current thread id: nn::os compares
       it against mutex owner words (which start at 0), so a zero thread id
       makes every unlocked mutex look owned by this thread and SdkMutexType
       ::Lock aborts.  Seed it with a non-zero id.
       ThreadManagerImplByHorizon also loads TPIDR_EL0 from *(TPIDRRO_EL0 + 0x1F0),
       so keep main's +0x1F0 in [+0x400, +0x800) inside the 128 KB TLS window,
       strictly disjoint from worker TLS slots starting at +0x1000. */
    *(uint64_t *)(guest_base + GUEST_TLS_BASE + 0x1F0) = GUEST_TLS_BASE + 0x400;
    *(uint64_t *)(guest_base + GUEST_TLS_BASE + 0x1F8) = GUEST_TLS_BASE + 0x800;
    *(uint32_t *)(guest_base + GUEST_TLS_BASE + 0x800 + 0x1B0) = 1;

    /* nn::os heap manager free-list sentinel.  g_OsResourceManagerStorage
       (sdk BSS 0xB92018) holds the MemoryHeapManager at +0x3F0; its intrusive
       free-list head lives at manager+0x20 and must point at the sentinel node
       at manager+0x18 (which points at itself) for an empty list.  Normally the
       OsResourceManager constructor (sdk init_array) does this, but nninitStartup
       calls SetHeapSize before that runs, and a zero head makes it walk *(0+8). */
    {
        const uint64_t mgr = GUEST_SDK_BASE + 0xB92408ULL;
        const uint64_t sentinel = mgr + 0x18ULL;
        *(uint64_t *)(guest_base + sentinel + 0x00) = sentinel;
        *(uint64_t *)(guest_base + sentinel + 0x08) = sentinel;
        *(uint64_t *)(guest_base + mgr + 0x20) = sentinel;
    }
    /* ThreadManager (g_OsResourceManagerStorage+0xF0) intrusive thread list.
       ThreadManager::ThreadManager plants the sentinel at +0x1D0 and points
       +0x1D8 at it.  SdkAllocateTlsSlot walks that list before the constructor
       runs; a zero head is followed as a node and faults. */
    {
        const uint64_t tm = GUEST_SDK_BASE + 0xB92108ULL;
        const uint64_t sentinel = tm + 0x1D0ULL;
        *(uint64_t *)(guest_base + tm + 0x1D0) = sentinel;
        *(uint64_t *)(guest_base + tm + 0x1D8) = sentinel;
    }

    void *handle = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "[deck-recomp-runner] dlopen(%s) failed: %s\n", lib_path, dlerror());
        munmap(guest_base, GUEST_ARENA_SIZE);
        return 1;
    }

    recomp_module_entry_fn entry = (recomp_module_entry_fn)dlsym(handle, RECOMP_MODULE_ENTRY_SYMBOL);
    if (!entry) {
        fprintf(stderr, "[deck-recomp-runner] dlsym(%s) failed: %s\n", RECOMP_MODULE_ENTRY_SYMBOL, dlerror());
        dlclose(handle);
        munmap(guest_base, GUEST_ARENA_SIZE);
        return 1;
    }

    RecompHostAPI_v1 api = {
        .abi_version = RECOMP_HOST_ABI_VERSION_1,
        .struct_size = sizeof(RecompHostAPI_v1),
        .guest_base = guest_base,
        .guest_arena_size = GUEST_ARENA_SIZE,
        .mem_barrier_dmb = host_mem_barrier_dmb,
        .mem_barrier_dsb = host_mem_barrier_dsb,
        .mem_barrier_isb = host_mem_barrier_isb,
        .svc_dispatch = host_svc_dispatch,
        .hle_log = host_hle_log,
        .nvn_submit_commands = host_nvn_submit_commands,
        .nvn_present_frame = host_nvn_present_frame,
        .flush_saves = host_flush_saves,
        .snapshot_regs = dual_unwinder_snapshot_regs,
        .get_tpidrro_el0 = hle_get_current_tls_va,
    };
    const char *crash_trace_env = getenv("RECOMPDECK_CRASH_TRACE");
    g_crash_trace_enabled = (crash_trace_env && strcmp(crash_trace_env, "1") == 0) ? 1 : 0;
    if (!g_crash_trace_enabled) {
        api.snapshot_regs = NULL;
    }
    hle_set_thread_runtime((hle_lookup_fn_t)dlsym(handle, "recomp_lookup_fn"), &api);
    g_runner_guest_base = guest_base;
    edenvk_set_gmmu_resolver(NULL, host_gmmu_resolve_cb, NULL);
    hle_set_gpu_hooks(host_nvn_submit_commands, host_nvn_present_frame);

    dual_unwinder_set_guest_arena(guest_base, GUEST_ARENA_SIZE);
    dual_unwinder_install_handlers();
    blackbox_shm_init(getenv("RECOMPDECK_BLACKBOX_PATH"));

    char pcs_path[1040];
    snprintf(pcs_path, sizeof(pcs_path), "%s", lib_path);
    char *dot_so = strrchr(pcs_path, '.');
    if (dot_so && (strcmp(dot_so, ".so") == 0 || strcmp(dot_so, ".dll") == 0)) {
        snprintf(dot_so, sizeof(pcs_path) - (size_t)(dot_so - pcs_path), ".recomp_pcs");
        dual_unwinder_load_pc_map(pcs_path, 0);
    }

    deck_audio_out_set_latency_ms(15u);
    (void)deck_audio_out_init(48000u, 2u);

    g_live_ipc_ctx = &ipc_ctx;
    host_poll_dock_mode(&ipc_ctx);

#ifdef _WIN32
    int rc = 0;
    if (g_windowed_mode) {
        pthread_mutex_lock(&g_guest_gpu_mtx);
        (void)host_ensure_guest_maxwell_gpu();
        bool have_win = g_guest_vk_ready && g_guest_vk_ctx.sdl_window != NULL;
        if (have_win) {
            g_input_pump_running = true;
        }
        pthread_mutex_unlock(&g_guest_gpu_mtx);

        if (have_win) {
            __atomic_store_n(&g_guest_done, 0, __ATOMIC_RELEASE);
            GuestMainArgs ga = { &api, handle, entry, 0 };
            pthread_t guest_main_thread = 0;
            if (pthread_create(&guest_main_thread, NULL, guest_main_thread_fn, &ga) == 0) {
                struct timespec ts = { .tv_sec = 0, .tv_nsec = 8000000L }; /* 8 ms */
                while (!__atomic_load_n(&g_guest_done, __ATOMIC_ACQUIRE) && !g_should_exit) {
                    uint64_t btns = 0;
                    int32_t lx = 0, ly = 0, rx = 0, ry = 0;
                    EdenVkSixAxisSample sixaxis;
                    memset(&sixaxis, 0, sizeof(sixaxis));
                    sixaxis.accel_g[2] = -1.0f;
                    int poll_rc = edenvk_poll_events(&g_guest_vk_ctx);
                    (void)edenvk_get_gamepad_state(&g_guest_vk_ctx, &btns, &lx, &ly, &rx, &ry);
                    (void)edenvk_get_sixaxis_state(&g_guest_vk_ctx, &sixaxis);
                    hle_hid_write_buttons(btns, lx, ly, rx, ry);
                    hle_hid_write_sixaxis(
                        sixaxis.gyro_turns_per_sec,
                        sixaxis.accel_g,
                        sixaxis.timestamp_ns,
                        sixaxis.valid
                    );
                    if (poll_rc != 0) {
                        g_should_exit = 1;
                        (void)host_flush_saves();
                        break;
                    }
                    nanosleep(&ts, NULL);
                }
                if (g_should_exit) {
                    hle_threads_shutdown();
                }
                pthread_join(guest_main_thread, NULL);
                rc = ga.rc;
            } else {
                rc = run_guest_entry_sequence(&api, handle, entry);
            }
            pthread_mutex_lock(&g_guest_gpu_mtx);
            g_input_pump_running = false;
            pthread_mutex_unlock(&g_guest_gpu_mtx);
        } else {
            rc = run_guest_entry_sequence(&api, handle, entry);
        }
    } else {
        rc = run_guest_entry_sequence(&api, handle, entry);
    }
    hle_threads_shutdown();
#else
    edenvk_config_init(&ipc_ctx.gpu_cfg, ZEN2_MAX_SHADER_THREADS);
    virtual_clock_init(&ipc_ctx.vclock);

    const char *sock_path = getenv("RECOMPDECK_SOCK_PATH");
    if (!sock_path) sock_path = DEFAULT_SOCK_PATH;
    ipc_ctx.ipc_fd = setup_ipc_socket(sock_path);
    ipc_ctx.stop_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    ipc_ctx.ep_fd = (ipc_ctx.ipc_fd >= 0 && ipc_ctx.stop_efd >= 0) ? epoll_create1(EPOLL_CLOEXEC) : -1;

    bool ipc_thread_started = false;
    pthread_t ipc_thread;
    if (ipc_ctx.ep_fd >= 0) {
        struct epoll_event ev_sock = { .events = EPOLLIN, .data.fd = ipc_ctx.ipc_fd };
        struct epoll_event ev_stop = { .events = EPOLLIN, .data.fd = ipc_ctx.stop_efd };
        epoll_ctl(ipc_ctx.ep_fd, EPOLL_CTL_ADD, ipc_ctx.ipc_fd, &ev_sock);
        epoll_ctl(ipc_ctx.ep_fd, EPOLL_CTL_ADD, ipc_ctx.stop_efd, &ev_stop);
        if (pthread_create(&ipc_thread, NULL, ipc_epoll_thread_main, &ipc_ctx) == 0) {
            ipc_thread_started = true;
            g_signal_stop_efd = ipc_ctx.stop_efd;
            if (g_should_exit) {
                uint64_t one = 1ULL;
                ssize_t w = write(ipc_ctx.stop_efd, &one, sizeof(one));
                (void)w;
            }
        }
    }

    bool input_pump_started = false;
    pthread_t input_pump_thread;
    if (g_windowed_mode) {
        pthread_mutex_lock(&g_guest_gpu_mtx);
        (void)host_ensure_guest_maxwell_gpu();
        bool have_win = g_guest_vk_ready && g_guest_vk_ctx.sdl_window != NULL;
        if (have_win) {
            g_input_pump_stop = 0;
            g_input_pump_running = true;
            if (pthread_create(&input_pump_thread, NULL, input_pump_thread_main, NULL) == 0) {
                input_pump_started = true;
            } else {
                g_input_pump_running = false;
            }
        }
        pthread_mutex_unlock(&g_guest_gpu_mtx);
    }

    int rc = run_guest_entry_sequence(&api, handle, entry);
    hle_threads_shutdown();
    if (input_pump_started) {
        g_input_pump_stop = 1;
        pthread_join(input_pump_thread, NULL);
        pthread_mutex_lock(&g_guest_gpu_mtx);
        g_input_pump_running = false;
        pthread_mutex_unlock(&g_guest_gpu_mtx);
    }
#endif
    g_live_ipc_ctx = NULL;
    hle_set_thread_runtime(NULL, NULL);
    hle_set_gpu_hooks(NULL, NULL);
    edenvk_set_gmmu_resolver(NULL, NULL, NULL);
    host_shutdown_guest_maxwell_gpu();
    deck_audio_out_shutdown();

#ifndef _WIN32
    g_signal_stop_efd = -1;
    if (ipc_thread_started) {
        uint64_t one = 1ULL;
        ssize_t w = write(ipc_ctx.stop_efd, &one, sizeof(one));
        (void)w;
        pthread_join(ipc_thread, NULL);
    }
#endif

    host_flush_saves();
    uma_trim_host_heap();
    dual_unwinder_unload_pc_map();
    blackbox_shm_close();
    pthread_mutex_destroy(&ipc_ctx.lock);
#ifndef _WIN32
    if (ipc_ctx.ep_fd >= 0) close(ipc_ctx.ep_fd);
    if (ipc_ctx.stop_efd >= 0) close(ipc_ctx.stop_efd);
    if (ipc_ctx.ipc_fd >= 0) {
        close(ipc_ctx.ipc_fd);
        unlink(sock_path);
    }
#endif
    dlclose(handle);
    munmap(guest_base, GUEST_ARENA_SIZE);
    return rc;
}
