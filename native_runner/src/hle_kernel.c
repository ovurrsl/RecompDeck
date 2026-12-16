/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define _POSIX_C_SOURCE 200809L
#include "hle_kernel.h"

#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static uint8_t *g_hle_guest_base = NULL;
static uint64_t g_hle_arena_size = 0;
static uint8_t g_hid_shmem_fallback[HLE_HID_SHMEM_SIZE];
static uint64_t g_heap_size = 0;

void hle_kernel_init(uint8_t *guest_base, uint64_t guest_arena_size) {
    g_hle_guest_base = guest_base;
    g_hle_arena_size = guest_arena_size;
    g_heap_size = 0;
    memset(g_hid_shmem_fallback, 0, sizeof(g_hid_shmem_fallback));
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

uint32_t hle_service_lookup(const char *name) {
    if (!name) return HLE_HANDLE_NONE;
    if (strcmp(name, "sm:") == 0) return HLE_HANDLE_SM;
    if (strcmp(name, "hid") == 0) return HLE_HANDLE_HID;
    if (strncmp(name, "vi:", 3) == 0 || strcmp(name, "nvnflinger") == 0) return HLE_HANDLE_VI;
    if (strcmp(name, "fsp-srv") == 0) return HLE_HANDLE_FSP_SRV;
    if (strcmp(name, "audout:u") == 0) return HLE_HANDLE_AUDOUT;
    return HLE_HANDLE_NONE;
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
        case HLE_SVC_CLOSE_HANDLE:
            x[0] = 0;
            return 0;
        case HLE_SVC_WAIT_SYNC:
            x[0] = 0;
            x[1] = 0;
            return 0;
        case HLE_SVC_CONNECT_NAMED_PORT: {
            /* x0 is a guest pointer to the NUL-terminated service name. */
            uint32_t handle = HLE_HANDLE_SM; /* fallback: service manager itself */
            if (x[0] && hle_guest_range_ok(x[0], 1)) {
                char name[64];
                size_t i = 0;
                while (i < sizeof(name) - 1 && hle_guest_range_ok(x[0] + i, 1)) {
                    char c = (char)g_hle_guest_base[x[0] + i];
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
            /* IPC command buffer at TLS + 0x0; return Result=0 for sm:/hid/vi/fsp-srv/audout:u */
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
