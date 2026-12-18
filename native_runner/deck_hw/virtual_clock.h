// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_VIRTUAL_CLOCK_H
#define RECOMPDECK_VIRTUAL_CLOCK_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Horizon ARM64 CNTPCT_EL0 runs at 19.2 MHz */
#define HORIZON_CNTFRQ_HZ 19200000ULL

typedef struct VirtualArmClock {
    bool frozen_for_sleep;          /* PrepareForSleep virtual clock freeze */
    uint64_t freeze_start_ns;
    uint64_t accumulated_sleep_ns;
    uint32_t r5_turbo_multiplier;   /* 1 (normal), 2 (2x JRPG Turbo), 3 (3x JRPG Turbo) */
    int64_t time_travel_offset_sec; /* In-game Time Travel without changing SteamOS clock */
} VirtualArmClock;

void virtual_clock_init(VirtualArmClock *clk);
void virtual_clock_on_prepare_for_sleep(VirtualArmClock *clk, bool entering_sleep, uint64_t host_mono_ns);
void virtual_clock_set_r5_turbo(VirtualArmClock *clk, uint32_t multiplier);
void virtual_clock_set_time_travel_offset(VirtualArmClock *clk, int64_t offset_sec);

uint64_t virtual_clock_query_cntpct(const VirtualArmClock *clk, uint64_t host_mono_ns);
int64_t virtual_clock_query_posix_time(const VirtualArmClock *clk, int64_t host_unix_sec);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_VIRTUAL_CLOCK_H */
