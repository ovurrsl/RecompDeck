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

typedef struct DockState {
    bool external_display_connected;
    bool external_controller_present;
    bool builtin_demoted_to_p2;
    uint32_t render_width;
    uint32_t render_height;
    bool fsr_enabled;
    uint32_t gamescope_refresh_hz; /* 40 or 60 */
    bool warn_fixed_timestep_60hz;
    NpadSplitMode npad_mode;
} DockState;

void dock_state_init(DockState *state);
void dock_update_display_and_controller(
    DockState *state,
    bool hdmi_connected,
    bool wireless_controller_connected,
    uint32_t refresh_hz,
    bool requires_60hz_physics
);
void dock_set_split_joycon(DockState *state, bool enabled);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_DOCK_MONITOR_H */
