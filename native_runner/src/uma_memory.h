// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_UMA_MEMORY_H
#define RECOMPDECK_UMA_MEMORY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Steam Deck 16 GB LPDDR5 UMA low-memory threshold (1.5 GiB left for RADV + Gamescope) */
#define DECK_UMA_PRESSURE_THRESHOLD_KB (1536ULL * 1024ULL)

typedef struct DeckUmaStats {
    uint64_t mem_total_kb;
    uint64_t mem_available_kb;
    bool under_pressure;
} DeckUmaStats;

/* Query /proc/meminfo to monitor Steam Deck 16 GB CPU+GPU Unified Memory pressure */
int uma_query_stats(DeckUmaStats *out_stats);

/*
 * Return decommitted Switch guest heap pages back to SteamOS/RADV immediately via
 * madvise(MADV_DONTNEED) while keeping the non-zero guest_base virtual mapping intact.
 */
int uma_release_guest_pages(uint8_t *guest_base, size_t arena_size, size_t offset, size_t length);

/* Trim glibc arenas and optionally flush unused guest pages when under UMA pressure */
void uma_trim_host_heap(void);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_UMA_MEMORY_H */
