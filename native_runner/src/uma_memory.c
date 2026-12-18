// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "uma_memory.h"

#ifdef _WIN32
#include <windows.h>
#endif
#include <fcntl.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <unistd.h>

int uma_query_stats(DeckUmaStats *out_stats) {
    if (!out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

#ifdef _WIN32
    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof(ms));
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return -1;
    out_stats->mem_total_kb = (uint64_t)(ms.ullTotalPhys / 1024ULL);
    out_stats->mem_available_kb = (uint64_t)(ms.ullAvailPhys / 1024ULL);
#else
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
#endif
    out_stats->under_pressure =
        (out_stats->mem_available_kb > 0 && out_stats->mem_available_kb < DECK_UMA_PRESSURE_THRESHOLD_KB);
    return 0;
}

int uma_release_guest_pages(uint8_t *guest_base, size_t arena_size, size_t offset, size_t length) {
    if (!guest_base || length == 0 || offset >= arena_size || offset + length > arena_size) {
        return -1;
    }
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    size_t page_sz = si.dwPageSize ? (size_t)si.dwPageSize : 4096u;
#else
    long p = sysconf(_SC_PAGESIZE);
    size_t page_sz = (p > 0) ? (size_t)p : 4096u;
#endif
    size_t mask = page_sz - 1u;

    /* Align inward to page boundaries so active adjacent guest allocations are untouched */
    size_t aligned_off = (offset + mask) & ~mask;
    size_t end_off = (offset + length) & ~mask;
    if (end_off <= aligned_off) return 0;

#ifdef _WIN32
    return VirtualAlloc(guest_base + aligned_off, end_off - aligned_off, MEM_RESET, PAGE_READWRITE) ? 0 : -1;
#else
    return madvise(guest_base + aligned_off, end_off - aligned_off, MADV_DONTNEED);
#endif
}

void uma_trim_host_heap(void) {
#ifdef _WIN32
    (void)_heapmin();
#else
    malloc_trim(0);
#endif
}
