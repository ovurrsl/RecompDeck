// SPDX-License-Identifier: AGPL-3.0-or-later
#include "virtual_clock.h"

void virtual_clock_init(VirtualArmClock *clk) {
    if (!clk) return;
    clk->frozen_for_sleep = false;
    clk->freeze_start_ns = 0;
    clk->accumulated_sleep_ns = 0;
    clk->r5_turbo_multiplier = 1u;
    clk->time_travel_offset_sec = 0;
}

void virtual_clock_on_prepare_for_sleep(VirtualArmClock *clk, bool entering_sleep, uint64_t host_mono_ns) {
    if (!clk) return;
    if (entering_sleep && !clk->frozen_for_sleep) {
        clk->frozen_for_sleep = true;
        clk->freeze_start_ns = host_mono_ns;
    } else if (!entering_sleep && clk->frozen_for_sleep) {
        if (host_mono_ns >= clk->freeze_start_ns) {
            clk->accumulated_sleep_ns += (host_mono_ns - clk->freeze_start_ns);
        }
        clk->frozen_for_sleep = false;
        clk->freeze_start_ns = 0;
    }
}

void virtual_clock_set_r5_turbo(VirtualArmClock *clk, uint32_t multiplier) {
    if (!clk) return;
    if (multiplier < 1u) multiplier = 1u;
    if (multiplier > 3u) multiplier = 3u;
    clk->r5_turbo_multiplier = multiplier;
}

void virtual_clock_set_time_travel_offset(VirtualArmClock *clk, int64_t offset_sec) {
    if (!clk) return;
    clk->time_travel_offset_sec = offset_sec;
}

uint64_t virtual_clock_query_cntpct(const VirtualArmClock *clk, uint64_t host_mono_ns) {
    if (!clk) return 0;
    uint64_t effective_ns = clk->frozen_for_sleep ? clk->freeze_start_ns : host_mono_ns;
    if (effective_ns > clk->accumulated_sleep_ns) {
        effective_ns -= clk->accumulated_sleep_ns;
    } else {
        effective_ns = 0;
    }
    uint64_t scaled_ns = effective_ns * (uint64_t)clk->r5_turbo_multiplier;
    /* Convert nanoseconds to 19.2 MHz ticks: ns * 192 / 10000 */
    return (scaled_ns / 10000ULL) * 192ULL + ((scaled_ns % 10000ULL) * 192ULL) / 10000ULL;
}

int64_t virtual_clock_query_posix_time(const VirtualArmClock *clk, int64_t host_unix_sec) {
    if (!clk) return host_unix_sec;
    return host_unix_sec + clk->time_travel_offset_sec;
}
