// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "blackbox_shm.h"

#ifdef _WIN32
#include <windows.h>
#include <stdbool.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__x86_64__)
static inline uint64_t read_rdtsc(void) {
    uint32_t lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}
#else
static inline uint64_t read_rdtsc(void) { return 0; }
#endif

static uint8_t *g_shm_base = NULL;
static RecompBlackboxHeader *g_hdr = NULL;
static RecompTracePacket *g_ring = NULL;
#ifdef _WIN32
static HANDLE g_shm_mapping = NULL;
static bool g_shm_is_virtual_alloc = false;
#endif

int blackbox_shm_init(const char *path_override) {
    void *map = NULL;
#ifdef _WIN32
    blackbox_shm_close();
    if (path_override && path_override[0] != '\0') {
        HANDLE hfile = CreateFileA(
            path_override,
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            NULL,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            NULL
        );
        if (hfile != INVALID_HANDLE_VALUE) {
            g_shm_mapping = CreateFileMappingA(
                hfile,
                NULL,
                PAGE_READWRITE,
                0,
                (DWORD)RECOMP_BLACKBOX_SHM_SIZE,
                NULL
            );
            CloseHandle(hfile);
        }
    }
    if (!g_shm_mapping) {
        g_shm_mapping = CreateFileMappingA(
            INVALID_HANDLE_VALUE,
            NULL,
            PAGE_READWRITE,
            0,
            (DWORD)RECOMP_BLACKBOX_SHM_SIZE,
            "Local\\RecompDeckBlackbox"
        );
    }
    if (g_shm_mapping) {
        map = MapViewOfFile(g_shm_mapping, FILE_MAP_ALL_ACCESS, 0, 0, RECOMP_BLACKBOX_SHM_SIZE);
        if (!map) {
            CloseHandle(g_shm_mapping);
            g_shm_mapping = NULL;
        }
    }
    if (!map) {
        map = VirtualAlloc(NULL, RECOMP_BLACKBOX_SHM_SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!map) return -1;
        g_shm_is_virtual_alloc = true;
    }
#else
    const char *path = path_override ? path_override : RECOMP_BLACKBOX_SHM_PATH;
    int fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return -1;

    if (ftruncate(fd, (off_t)RECOMP_BLACKBOX_SHM_SIZE) != 0) {
        close(fd);
        return -1;
    }

    map = mmap(NULL, RECOMP_BLACKBOX_SHM_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return -1;
#endif

    g_shm_base = (uint8_t *)map;
    g_hdr = (RecompBlackboxHeader *)g_shm_base;
    g_ring = (RecompTracePacket *)(g_shm_base + sizeof(RecompBlackboxHeader));

    g_hdr->magic = 0x52424258u;
    g_hdr->version = 1u;
    g_hdr->capacity = (RECOMP_BLACKBOX_SHM_SIZE - sizeof(RecompBlackboxHeader)) / sizeof(RecompTracePacket);
    __atomic_store_n(&g_hdr->write_idx, 0ULL, __ATOMIC_RELEASE);
    return 0;
}

void blackbox_shm_record(
    uint32_t guest_arm_pc,
    uint64_t host_rip,
    uint8_t channel_level,
    uint16_t event_id,
    uint64_t arg0,
    uint64_t arg1,
    uint8_t core_id
) {
    if (!g_hdr || !g_ring || g_hdr->capacity == 0) return;
    uint64_t idx = __atomic_fetch_add(&g_hdr->write_idx, 1ULL, __ATOMIC_RELAXED);
    RecompTracePacket *pkt = &g_ring[idx % g_hdr->capacity];
    pkt->rdtsc_timestamp = read_rdtsc();
    pkt->host_rip = host_rip;
    pkt->arg0 = arg0;
    pkt->arg1 = arg1;
    pkt->guest_arm_pc = guest_arm_pc;
    pkt->event_id = event_id;
    pkt->channel_level = channel_level;
    pkt->core_id = core_id;
}

void blackbox_shm_close(void) {
    if (g_shm_base) {
#ifdef _WIN32
        if (g_shm_is_virtual_alloc) {
            VirtualFree(g_shm_base, 0, MEM_RELEASE);
        } else {
            UnmapViewOfFile(g_shm_base);
        }
        g_shm_is_virtual_alloc = false;
        if (g_shm_mapping) {
            CloseHandle(g_shm_mapping);
            g_shm_mapping = NULL;
        }
#else
        munmap(g_shm_base, RECOMP_BLACKBOX_SHM_SIZE);
#endif
        g_shm_base = NULL;
        g_hdr = NULL;
        g_ring = NULL;
    }
}
