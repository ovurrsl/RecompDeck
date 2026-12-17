/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "hle_kernel.h"
#include "../deck_hw/deck_input.h"

#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static uint8_t *g_hle_guest_base = NULL;
static uint64_t g_hle_arena_size = 0;
static uint8_t g_hid_shmem_fallback[HLE_HID_SHMEM_SIZE];
static uint64_t g_heap_size = 0;
static char g_romfs_root[512] = {0};
static char g_fs_active_relpath[256] = {0};
static uint32_t g_next_thread_handle = 0x2001u;

void hle_kernel_init(uint8_t *guest_base, uint64_t guest_arena_size) {
    g_hle_guest_base = guest_base;
    g_hle_arena_size = guest_arena_size;
    g_heap_size = 0;
    g_next_thread_handle = 0x2001u;
    g_fs_active_relpath[0] = '\0';
    memset(g_hid_shmem_fallback, 0, sizeof(g_hid_shmem_fallback));
}

void hle_fs_set_romfs_root(const char *root_dir) {
    if (!root_dir) {
        g_romfs_root[0] = '\0';
        return;
    }
    snprintf(g_romfs_root, sizeof(g_romfs_root), "%s", root_dir);
}

int64_t hle_fs_read_file(const char *rel_path, void *dst, uint64_t offset, size_t size) {
    if (!g_romfs_root[0] || !rel_path || !dst || size == 0) return -1;
    if (rel_path[0] == '/' || strstr(rel_path, "..") != NULL) return -1;
    char full_path[1024];
    int n = snprintf(full_path, sizeof(full_path), "%s/%s", g_romfs_root, rel_path);
    if (n <= 0 || (size_t)n >= sizeof(full_path)) return -1;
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

    s_sampling++;
    sampling = s_sampling;
    slot = (size_t)((sampling - 1ULL) % (uint64_t)HLE_HID_LIFO_COUNT);
    state = lifo + HLE_HID_LIFO_HEADER_SIZE + slot * (size_t)HLE_HID_NPAD_STATE_SIZE;

    memcpy(npad0 + HLE_HID_NPAD_STYLE_OFF, &style, sizeof(style));
    /* HidCommonLifoHeader: unused, buffer_count */
    memcpy(lifo + 0, &unused, 8);
    memcpy(lifo + 8, &buf_count, 8);
    memcpy(state + 0, &sampling, 8);
    memcpy(state + 8, &buttons, 8);
    memcpy(state + 16, &lx, 4);
    memcpy(state + 20, &ly, 4);
    memcpy(state + 24, &rx, 4);
    memcpy(state + 28, &ry, 4);
    memcpy(state + 32, &attributes, 4);
    memcpy(state + 36, &reserved, 4);
}

uint32_t hle_service_lookup(const char *name) {
    if (!name) return HLE_HANDLE_NONE;
    if (strcmp(name, "sm:") == 0) return HLE_HANDLE_SM;
    if (strcmp(name, "hid") == 0) return HLE_HANDLE_HID;
    if (strncmp(name, "vi:", 3) == 0 || strcmp(name, "nvnflinger") == 0) return HLE_HANDLE_VI;
    if (strcmp(name, "fsp-srv") == 0) return HLE_HANDLE_FSP_SRV;
    if (strcmp(name, "audout:u") == 0 || strcmp(name, "audren:u") == 0) return HLE_HANDLE_AUDOUT;
    if (strcmp(name, "nvdrv") == 0) return HLE_HANDLE_NVDRV;
    if (strcmp(name, "oe") == 0) return HLE_HANDLE_OE;
    if (strcmp(name, "apm") == 0) return HLE_HANDLE_APM;
    if (strncmp(name, "time:", 5) == 0) return HLE_HANDLE_TIME;
    if (strcmp(name, "set") == 0 || strcmp(name, "set:sys") == 0) return HLE_HANDLE_SET;
    if (strncmp(name, "acc:", 4) == 0) return HLE_HANDLE_ACC;
    return HLE_HANDLE_NONE;
}

int hle_ipc_handle_cmif(uint32_t handle, uint8_t *tls_buf, size_t tls_len) {
    if (!tls_buf || tls_len < 32) return -1;
    uint32_t hdr0 = 0, hdr1 = 0;
    memcpy(&hdr0, tls_buf + 0, 4);
    memcpy(&hdr1, tls_buf + 4, 4);

    size_t off = 8;
    if ((hdr1 >> 31) & 1u) {
        if (off + 4 > tls_len) return -1;
        uint32_t shdr = 0;
        memcpy(&shdr, tls_buf + off, 4);
        off += 4;
        uint32_t send_pid = shdr & 1u;
        uint32_t copy_cnt = (shdr >> 1) & 0xFu;
        uint32_t move_cnt = (shdr >> 5) & 0xFu;
        off += (size_t)(send_pid ? 8u : 0u) + (size_t)(copy_cnt + move_cnt) * 4u;
    }
    uint32_t x_cnt = (hdr0 >> 16) & 0xFu;
    uint32_t a_cnt = (hdr0 >> 20) & 0xFu;
    uint32_t b_cnt = (hdr0 >> 24) & 0xFu;
    uint32_t w_cnt = (hdr0 >> 28) & 0xFu;
    off += (size_t)x_cnt * 8u + (size_t)a_cnt * 12u + (size_t)b_cnt * 12u + (size_t)w_cnt * 4u;
    off = (off + 15u) & ~(size_t)15u;
    if (off + 16u > tls_len) return -1;

    uint32_t magic = 0, cmd_id = 0;
    memcpy(&magic, tls_buf + off, 4);
    if (magic != 0x49434653u) return -1; /* "SFCI" */
    memcpy(&cmd_id, tls_buf + off + 8u, 4);

    uint32_t out_handle = 0;
    uint8_t payload[16];
    size_t payload_sz = 0;
    memset(payload, 0, sizeof(payload));

    if (handle == HLE_HANDLE_SM && cmd_id == 1u && off + 24u <= tls_len) {
        char svc_name[9];
        memcpy(svc_name, tls_buf + off + 16u, 8);
        svc_name[8] = '\0';
        out_handle = hle_service_lookup(svc_name);
        if (out_handle == HLE_HANDLE_NONE) out_handle = HLE_HANDLE_SM;
    } else if (handle == HLE_HANDLE_HID && cmd_id == 0u) {
        out_handle = HLE_HANDLE_HID_SHM;
    } else if (handle == HLE_HANDLE_VI && cmd_id == 0u) {
        out_handle = HLE_HANDLE_VI_DISPLAY;
    } else if (handle == HLE_HANDLE_VI_DISPLAY && (cmd_id == 1010u || cmd_id == 2020u || cmd_id == 2030u)) {
        uint64_t id_val = 1ULL; /* display_id=1 / layer_id=1 */
        memcpy(payload, &id_val, 8);
        payload_sz = 8;
    } else if (handle == HLE_HANDLE_FSP_SRV && (cmd_id == 18u || cmd_id == 200u)) {
        out_handle = HLE_HANDLE_FS_STORAGE;
    } else if (handle == HLE_HANDLE_FS_STORAGE && cmd_id == 1u && off + 24u <= tls_len) {
        uint64_t path_va = 0;
        memcpy(&path_va, tls_buf + off + 16u, 8);
        size_t pi = 0;
        while (pi < sizeof(g_fs_active_relpath) - 1u && hle_guest_range_ok(path_va + pi, 1u)) {
            char c = (char)g_hle_guest_base[path_va + pi];
            g_fs_active_relpath[pi++] = c;
            if (c == '\0') break;
        }
        g_fs_active_relpath[pi] = '\0';
    } else if (handle == HLE_HANDLE_FS_STORAGE && cmd_id == 0u && off + 40u <= tls_len) {
        uint64_t foff = 0, fsz = 0, dst_va = 0;
        memcpy(&foff, tls_buf + off + 16u, 8);
        memcpy(&fsz, tls_buf + off + 24u, 8);
        memcpy(&dst_va, tls_buf + off + 32u, 8);
        uint64_t got = 0;
        if (fsz > 0 && fsz < (1ULL << 26) && hle_guest_range_ok(dst_va, fsz)) {
            int64_t r = hle_fs_read_file(g_fs_active_relpath, g_hle_guest_base + dst_va, foff, (size_t)fsz);
            if (r > 0) got = (uint64_t)r;
        }
        memcpy(payload, &got, 8);
        payload_sz = 8;
    } else if (handle == HLE_HANDLE_AUDOUT && (cmd_id == 1u || cmd_id == 3u)) {
        uint32_t sr = 48000u, ch = 2u, fmt = 2u, st = 1u; /* 48kHz stereo PCM16 */
        out_handle = HLE_HANDLE_AUDOUT_DEV;
        memcpy(payload + 0, &sr, 4);
        memcpy(payload + 4, &ch, 4);
        memcpy(payload + 8, &fmt, 4);
        memcpy(payload + 12, &st, 4);
        payload_sz = 16;
    } else if (handle == HLE_HANDLE_AUDOUT_DEV && cmd_id == 3u && off + 32u <= tls_len) {
        uint64_t pcm_va = 0, frames = 0;
        memcpy(&pcm_va, tls_buf + off + 16u, 8);
        memcpy(&frames, tls_buf + off + 24u, 8);
        uint64_t accepted = 0;
        if ((pcm_va & 1ULL) == 0 && frames > 0 && frames <= 48000ULL && hle_guest_range_ok(pcm_va, frames * 4ULL)) {
            accepted = (uint64_t)deck_audio_out_submit((const int16_t *)(g_hle_guest_base + pcm_va), (size_t)frames);
        }
        memcpy(payload, &accepted, 8);
        payload_sz = 8;
    }

    uint32_t data_words = (payload_sz > 0 && tls_len >= 48u) ? 12u : 8u;
    size_t clear_sz = 16u + (size_t)data_words * 4u;
    if (clear_sz > tls_len) clear_sz = tls_len;
    memset(tls_buf, 0, clear_sz);
    uint32_t rh0 = 0;
    uint32_t rh1 = out_handle ? ((1u << 31) | data_words) : data_words;
    memcpy(tls_buf + 0, &rh0, 4);
    memcpy(tls_buf + 4, &rh1, 4);
    if (out_handle) {
        uint32_t shdr = (1u << 5); /* move_cnt = 1 */
        memcpy(tls_buf + 8, &shdr, 4);
        memcpy(tls_buf + 12, &out_handle, 4);
    }
    uint32_t sfco = 0x4F434653u; /* "SFCO" */
    uint64_t res = 0ULL;
    memcpy(tls_buf + 16, &sfco, 4);
    memcpy(tls_buf + 24, &res, 8);
    if (payload_sz > 0 && tls_len >= 48u) {
        memcpy(tls_buf + 32, payload, payload_sz);
    }
    return 0;
}

uint64_t hle_svc_dispatch(uint32_t svc_id, uint64_t *x) {
    if (!x) return 0xF001ULL;
    switch (svc_id) {
        case HLE_SVC_SET_HEAP_SIZE:
            g_heap_size = x[0]; /* svcSetHeapSize(size): size arrives in x0 */
            x[0] = 0;
            x[1] = HLE_GUEST_HEAP_BASE;
            return 0;
        case HLE_SVC_SET_MEMORY_PERMISSION:
        case HLE_SVC_SET_PROCESS_MEMORY_PERMISSION:
            /* Guest arena windows are already PROT_READ|PROT_WRITE host-side;
               permission changes are no-ops here (nn::ro::ProtectRelro). */
            x[0] = 0;
            return 0;
        case HLE_SVC_MAP_MEMORY:
            /* svcMapMemory(dst=x0, src=x1, size=x2): both ranges live in the
               same arena, so this is a host memcpy when fully mapped (copy,
               not alias — known limitation).  Unmapped ranges fail loudly
               instead of silently pretending the map happened. */
            if (x[2] > 0 && x[2] < (1ULL << 32) && hle_guest_range_ok(x[0], x[2]) && hle_guest_range_ok(x[1], x[2])) {
                memmove(g_hle_guest_base + x[0], g_hle_guest_base + x[1], (size_t)x[2]);
                x[0] = 0;
                return 0;
            }
            fprintf(stderr, "[HLE] svcMapMemory unmapped range dst=0x%llx src=0x%llx size=0x%llx\n",
                    (unsigned long long)x[0], (unsigned long long)x[1], (unsigned long long)x[2]);
            x[0] = 0xF401ULL;
            return 0xF401;
        case HLE_SVC_UNMAP_MEMORY:
            /* svcUnmapMemory(dst=x0, src=x1, size=x2): clear the dst alias. */
            if (x[2] > 0 && x[2] < (1ULL << 32) && hle_guest_range_ok(x[0], x[2])) {
                memset(g_hle_guest_base + x[0], 0, (size_t)x[2]);
            }
            x[0] = 0;
            return 0;
        case HLE_SVC_QUERY_MEMORY: {
            /* svcQueryMemory(info*=x0, addr=x2): write the 40-byte MemoryInfo
               (base,size,state,attr,perm,type) through x0; PageInfo comes
               back in register x1 (real kernel ABI — x1 is NOT a pointer).
               Size spans to the end of the containing mapped window so
               region walkers make progress in one step. */
            uint64_t addr = x[2] & ~0xFFFULL;
            uint64_t size = 0x1000;
            uint32_t state = 0x02, perm = 0x03; /* in-window: IPC/RW */
            int found = 0;
            if ((const void *)GUEST_WINDOWS != NULL && &GUEST_WINDOWS_COUNT != NULL) {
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
        case HLE_SVC_CREATE_THREAD:
            x[0] = 0;
            x[1] = g_next_thread_handle++;
            return 0;
        case HLE_SVC_START_THREAD:
        case HLE_SVC_ARBITRATE_LOCK:
        case HLE_SVC_ARBITRATE_UNLOCK:
        case HLE_SVC_WAIT_PROCESS_WIDE_KEY_ATOMIC:
        case HLE_SVC_SIGNAL_PROCESS_WIDE_KEY:
            x[0] = 0;
            return 0;
        case HLE_SVC_EXIT_THREAD:
            /* svcExitThread never returns; in the single-threaded model we
               log and return Result=0 so execution continues. */
            fprintf(stderr, "[HLE] svcExitThread (ignored, single-threaded)\n");
            x[0] = 0;
            return 0;
        case HLE_SVC_SLEEP_THREAD:
            if ((int64_t)x[0] > 0) {
                struct timespec ts;
                ts.tv_sec = (time_t)(x[0] / 1000000000ULL);
                ts.tv_nsec = (long)(x[0] % 1000000000ULL);
                nanosleep(&ts, NULL);
            }
            x[0] = 0;
            return 0;
        case HLE_SVC_GET_CUR_PROC:
            x[0] = 0;
            x[1] = HLE_HANDLE_PROCESS;
            return 0;
        case HLE_SVC_MAP_SHARED_MEMORY:
            /* svcMapSharedMemory: guest HID window is host-backed; succeed. */
            x[0] = 0;
            return 0;
        case HLE_SVC_CLOSE_HANDLE:
            x[0] = 0;
            return 0;
        case HLE_SVC_WAIT_SYNC:
            x[0] = 0;
            x[1] = 0;
            return 0;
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
        case HLE_SVC_BREAK:
            fprintf(stderr, "[HLE] svcBreak(reason=0x%llx)\n", (unsigned long long)x[0]);
            x[0] = 0;
            return 0;
        case HLE_SVC_OUTPUT_DEBUG_STRING:
            if (x[0] && x[1] > 0 && x[1] < 4096 && hle_guest_range_ok(x[0], x[1])) {
                fprintf(stderr, "[GUEST] %.*s\n", (int)x[1], (const char *)(g_hle_guest_base + x[0]));
            }
            x[0] = 0;
            return 0;
        case HLE_SVC_GET_INFO: {
            /* InfoType 6 (total memory) arrives in x0 with the SVC ABI; accept
               x1 as well so wrapper conventions that shift args still work. */
            uint64_t value = (x[0] == 6 || x[1] == 6) ? (4ULL * 1024ULL * 1024ULL * 1024ULL) : 0ULL;
            x[0] = 0;
            x[1] = value;
            return 0;
        }
        default:
            x[0] = 0;
            return 0;
    }
}
