// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_DOCK_MONITOR_H
#define RECOMPDECK_DOCK_MONITOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum NpadSplitMode {
    NPAD_MODE_FULL_DUAL = 0,
    NPAD_MODE_SPLIT_JOYCON = 1 /* NpadStyleJoyLeft + NpadStyleJoyRight */
} NpadSplitMode;

typedef enum DeckDeviceProfile {
    DECK_PROFILE_DEV_HOST = 0,
    DECK_PROFILE_STEAM_DECK_LCD = 1,
    DECK_PROFILE_STEAM_DECK_OLED = 2,
    DECK_PROFILE_STEAM_MACHINE_2026 = 3
} DeckDeviceProfile;

typedef struct SteamOSTelemetry {
    float apu_watts;
    float temp_c;
    int battery_pct;         /* 0..100, or -1 if no battery is present */
    bool battery_charging;
    uint32_t gpu_mhz;
    uint32_t cpu_mhz;
} SteamOSTelemetry;

typedef struct DockState {
    bool external_display_connected;
    bool external_controller_present;
    bool builtin_demoted_to_p2;
    uint32_t render_width;
    uint32_t render_height;
    bool fsr_enabled;
    uint32_t gamescope_refresh_hz; /* 30..120 Hz */
    bool warn_fixed_timestep_60hz;
    NpadSplitMode npad_mode;
    DeckDeviceProfile device_profile;
    bool vrr_supported;
    bool dynamic_fps_limiter;
    bool hdr_supported;
    uint32_t max_refresh_hz;
    uint32_t target_fps_cap;
    bool limiter_cache_valid;
    int64_t limiter_last_mtime;
    uint64_t limiter_last_size;
    uint64_t limiter_last_path_hash;
    size_t limiter_last_path_len;
    char limiter_last_text[128];
    uint64_t last_present_ns;
    uint32_t limiter_poll_counter;
    SteamOSTelemetry telemetry;
    uint64_t telemetry_last_poll_ns;
    uint64_t dock_last_poll_ns;
    /* Debounce: a detected change must stay stable for DOCK_DEBOUNCE_NS before it is applied. */
    bool dock_pending_valid;
    bool dock_pending_state;
    uint64_t dock_pending_since_ns;
    bool dock_state_applied_once;
} DockState;

#define DOCK_DEBOUNCE_NS 2000000000ULL

typedef DockState DeckDisplayState;

void dock_state_init(DockState *state);
void dock_telemetry_init(SteamOSTelemetry *telemetry);
bool dock_poll_steamos_telemetry_from_roots(
    DockState *state,
    uint64_t now_ns,
    const char *hwmon_root,
    const char *power_supply_root,
    const char *cpu_cur_freq_path,
    const char *drm_sclk_path
);
bool dock_poll_steamos_telemetry(DockState *state, uint64_t now_ns);
void dock_update_display_and_controller(
    DockState *state,
    bool hdmi_connected,
    bool wireless_controller_connected,
    uint32_t refresh_hz,
    bool requires_60hz_physics
);
bool dock_poll_external_display_from_root(
    DockState *state,
    uint64_t now_ns,
    const char *drm_root,
    bool wireless_controller_connected,
    uint32_t refresh_hz,
    bool requires_60hz_physics,
    bool *out_docked_changed
);
bool dock_poll_external_display(
    DockState *state,
    uint64_t now_ns,
    bool wireless_controller_connected,
    bool *out_docked_changed
);
void dock_set_split_joycon(DockState *state, bool enabled);

const char *dock_profile_name(DeckDeviceProfile profile);
DeckDeviceProfile dock_detect_steamos_profile(
    DeckDisplayState *state,
    const char *board_name,
    const char *product_name
);
void dock_sync_gamescope_perf(DeckDisplayState *state);
bool dock_poll_gamescope_limiter(DockState *state);
void dock_set_target_fps_cap(DockState *state, uint32_t fps_cap);
uint64_t dock_frame_budget_ns(const DockState *state);
uint64_t dock_compute_pace_sleep_ns(DockState *state, uint64_t now_ns);
void dock_on_frame_presented(DockState *state, uint64_t now_ns);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_DOCK_MONITOR_H */
