// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_DOCK_MONITOR_H
#define RECOMPDECK_DOCK_MONITOR_H

#include <stdbool.h>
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
} DockState;

typedef DockState DeckDisplayState;

void dock_state_init(DockState *state);
void dock_update_display_and_controller(
    DockState *state,
    bool hdmi_connected,
    bool wireless_controller_connected,
    uint32_t refresh_hz,
    bool requires_60hz_physics
);
void dock_set_split_joycon(DockState *state, bool enabled);

const char *dock_profile_name(DeckDeviceProfile profile);
DeckDeviceProfile dock_detect_steamos_profile(
    DeckDisplayState *state,
    const char *board_name,
    const char *product_name
);
void dock_sync_gamescope_perf(DeckDisplayState *state);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_DOCK_MONITOR_H */
