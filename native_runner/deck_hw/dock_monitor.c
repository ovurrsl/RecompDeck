// SPDX-License-Identifier: AGPL-3.0-or-later
#include "dock_monitor.h"

void dock_state_init(DockState *state) {
    if (!state) return;
    state->external_display_connected = false;
    state->external_controller_present = false;
    state->builtin_demoted_to_p2 = false;
    state->render_width = 1280;
    state->render_height = 800;
    state->fsr_enabled = false;
    state->gamescope_refresh_hz = 60;
    state->warn_fixed_timestep_60hz = false;
    state->npad_mode = NPAD_MODE_FULL_DUAL;
}

void dock_update_display_and_controller(
    DockState *state,
    bool hdmi_connected,
    bool wireless_controller_connected,
    uint32_t refresh_hz,
    bool requires_60hz_physics
) {
    if (!state) return;
    state->external_display_connected = hdmi_connected;
    state->external_controller_present = wireless_controller_connected;

    if (hdmi_connected) {
        /* Horizon AppletOE PerformanceMode = Docked: 1080p + FSR */
        state->render_width = 1920;
        state->render_height = 1080;
        state->fsr_enabled = true;
    } else {
        state->render_width = 1280;
        state->render_height = 800;
        state->fsr_enabled = false;
    }

    /* Demote built-in Deck controls to Player 2 when docked with an external controller */
    state->builtin_demoted_to_p2 = (hdmi_connected && wireless_controller_connected);

    state->gamescope_refresh_hz = (refresh_hz == 40) ? 40 : 60;
    state->warn_fixed_timestep_60hz = (requires_60hz_physics && state->gamescope_refresh_hz < 60);
}

void dock_set_split_joycon(DockState *state, bool enabled) {
    if (!state) return;
    state->npad_mode = enabled ? NPAD_MODE_SPLIT_JOYCON : NPAD_MODE_FULL_DUAL;
}
