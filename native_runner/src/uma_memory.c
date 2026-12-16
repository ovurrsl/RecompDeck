// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "uma_memory.h"

#include <fcntl.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

int uma_query_stats(DeckUmaStats *out_stats) {
    if (!out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

    int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;

    char buf[1024];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return -1;
    buf[n] = '\0';

    const char *p_tot = strstr(buf, "MemTotal:");
    if (p_tot) {
        out_stats->mem_total_kb = strtoull(p_tot + 9, NULL, 10);
    }
    const char *p_avail = strstr(buf, "MemAvailable:");
    if (p_avail) {
        out_stats->mem_available_kb = strtoull(p_avail + 13, NULL, 10);
    }
    out_stats->under_pressure =
        (out_stats->mem_available_kb > 0 && out_stats->mem_available_kb < DECK_UMA_PRESSURE_THRESHOLD_KB);
    return 0;
}

int uma_release_guest_pages(uint8_t *guest_base, size_t arena_size, size_t offset, size_t length) {
    if (!guest_base || length == 0 || offset >= arena_size || offset + length > arena_size) {
        return -1;
    }
    long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) page_sz = 4096;
    size_t mask = (size_t)page_sz - 1u;

    /* Align inward to page boundaries so active adjacent guest allocations are untouched */
    size_t aligned_off = (offset + mask) & ~mask;
    size_t end_off = (offset + length) & ~mask;
    if (end_off <= aligned_off) return 0;

    return madvise(guest_base + aligned_off, end_off - aligned_off, MADV_DONTNEED);
}

void uma_trim_host_heap(void) {
    malloc_trim(0);
}
