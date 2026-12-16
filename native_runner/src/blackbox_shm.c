// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "blackbox_shm.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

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

int blackbox_shm_init(const char *path_override) {
    const char *path = path_override ? path_override : RECOMP_BLACKBOX_SHM_PATH;
    int fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return -1;

    if (ftruncate(fd, (off_t)RECOMP_BLACKBOX_SHM_SIZE) != 0) {
        close(fd);
        return -1;
    }

    void *map = mmap(NULL, RECOMP_BLACKBOX_SHM_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return -1;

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
        munmap(g_shm_base, RECOMP_BLACKBOX_SHM_SIZE);
        g_shm_base = NULL;
        g_hdr = NULL;
        g_ring = NULL;
    }
}
