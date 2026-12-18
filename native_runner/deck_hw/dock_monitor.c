// SPDX-License-Identifier: AGPL-3.0-or-later
#include "dock_monitor.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static uint64_t dock_fnv1a_64(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint32_t dock_clamp_refresh_hz(uint32_t refresh_hz) {
    if (refresh_hz == 0u) return 60u;
    if (refresh_hz < 30u) return 30u;
    if (refresh_hz > 120u) return 120u;
    return refresh_hz;
}

static bool dock_ascii_icontains(const char *haystack, const char *needle) {
    if (!haystack || !needle || needle[0] == '\0') return false;
    size_t nlen = strlen(needle);
    for (size_t i = 0; haystack[i] != '\0'; i++) {
        size_t j = 0;
        while (j < nlen && haystack[i + j] != '\0' &&
               tolower((unsigned char)haystack[i + j]) == tolower((unsigned char)needle[j])) {
            j++;
        }
        if (j == nlen) return true;
    }
    return false;
}

static bool dock_ascii_iequals(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a != '\0' && *b != '\0') {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static bool dock_read_trimmed_file(const char *path, char *out, size_t out_cap) {
    if (!path || path[0] == '\0' || !out || out_cap == 0u) return false;
    out[0] = '\0';
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    size_t n = fread(out, 1u, out_cap - 1u, f);
    fclose(f);
    out[n] = '\0';
    while (n > 0u && (out[n - 1u] == '\n' || out[n - 1u] == '\r' ||
                      out[n - 1u] == ' ' || out[n - 1u] == '\t')) {
        out[--n] = '\0';
    }
    return n > 0u;
}

static bool dock_parse_env_bool(const char *val, bool *out_bool) {
    if (!val || val[0] == '\0' || !out_bool) return false;
    if (dock_ascii_iequals(val, "1") || dock_ascii_iequals(val, "true") ||
        dock_ascii_iequals(val, "yes") || dock_ascii_iequals(val, "on")) {
        *out_bool = true;
        return true;
    }
    if (dock_ascii_iequals(val, "0") || dock_ascii_iequals(val, "false") ||
        dock_ascii_iequals(val, "no") || dock_ascii_iequals(val, "off")) {
        *out_bool = false;
        return true;
    }
    return false;
}

static bool dock_parse_u32_clamped(const char *digits, bool require_full, uint32_t *out_hz) {
    if (!digits || digits[0] == '\0' || !out_hz) return false;
    while (*digits == ' ' || *digits == '\t' || *digits == '\r' || *digits == '\n') {
        digits++;
    }
    if (!isdigit((unsigned char)*digits)) return false;
    errno = 0;
    char *end = NULL;
    unsigned long parsed = strtoul(digits, &end, 10);
    if (end == digits) return false;
    if (require_full) {
        while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') {
            end++;
        }
        if (*end != '\0') return false;
    }
    if (errno == ERANGE || parsed > 120UL) {
        *out_hz = 120u;
        return true;
    }
    if (parsed == 0UL) {
        *out_hz = 0u;
        return true;
    }
    *out_hz = dock_clamp_refresh_hz((uint32_t)parsed);
    return true;
}

static bool dock_parse_limiter_file_text(const char *text, uint32_t *out_hz) {
    if (!text || !out_hz) return false;
    for (const char *p = text; *p != '\0'; p++) {
        if (isdigit((unsigned char)*p)) {
            return dock_parse_u32_clamped(p, false, out_hz);
        }
    }
    return false;
}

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
    state->device_profile = DECK_PROFILE_DEV_HOST;
    state->vrr_supported = false;
    state->dynamic_fps_limiter = false;
    state->hdr_supported = false;
    state->max_refresh_hz = 60;
    state->target_fps_cap = 60;
    state->limiter_cache_valid = false;
    state->limiter_last_mtime = 0;
    state->limiter_last_size = 0;
    state->limiter_last_path_hash = 0;
    state->limiter_last_path_len = 0;
    memset(state->limiter_last_text, 0, sizeof(state->limiter_last_text));
    state->last_present_ns = 0u;
    state->limiter_poll_counter = 0u;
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

    state->gamescope_refresh_hz = dock_clamp_refresh_hz(refresh_hz);
    state->target_fps_cap = state->gamescope_refresh_hz;
    state->warn_fixed_timestep_60hz = (requires_60hz_physics && state->gamescope_refresh_hz < 60u);
}

void dock_set_split_joycon(DockState *state, bool enabled) {
    if (!state) return;
    state->npad_mode = enabled ? NPAD_MODE_SPLIT_JOYCON : NPAD_MODE_FULL_DUAL;
}

const char *dock_profile_name(DeckDeviceProfile profile) {
    if (profile == DECK_PROFILE_STEAM_DECK_LCD) {
        return "Steam Deck LCD (Jupiter)";
    }
    if (profile == DECK_PROFILE_STEAM_DECK_OLED) {
        return "Steam Deck OLED (Galileo)";
    }
    if (profile == DECK_PROFILE_STEAM_MACHINE_2026) {
        return "Steam Machine 2026";
    }
    return "Dev Host";
}

DeckDeviceProfile dock_detect_steamos_profile(
    DeckDisplayState *state,
    const char *board_name,
    const char *product_name
) {
    if (!state) return DECK_PROFILE_DEV_HOST;

    char board_buf[128];
    char product_buf[128];
    board_buf[0] = '\0';
    product_buf[0] = '\0';

    if (board_name != NULL) {
        snprintf(board_buf, sizeof(board_buf), "%s", board_name);
    }
#ifndef _WIN32
    else {
        (void)dock_read_trimmed_file("/sys/class/dmi/id/board_name", board_buf, sizeof(board_buf));
    }
#endif

    if (product_name != NULL) {
        snprintf(product_buf, sizeof(product_buf), "%s", product_name);
    }
#ifndef _WIN32
    else {
        (void)dock_read_trimmed_file("/sys/class/dmi/id/product_name", product_buf, sizeof(product_buf));
    }
#endif

    if (dock_ascii_icontains(board_buf, "Galileo") ||
        dock_ascii_icontains(product_buf, "Galileo") ||
        dock_ascii_icontains(product_buf, "Steam Deck OLED")) {
        state->device_profile = DECK_PROFILE_STEAM_DECK_OLED;
        state->max_refresh_hz = 90u;
        state->hdr_supported = true;
        state->vrr_supported = false;
    } else if (dock_ascii_icontains(board_buf, "Jupiter") ||
               dock_ascii_icontains(product_buf, "Jupiter") ||
               dock_ascii_icontains(product_buf, "Steam Deck")) {
        state->device_profile = DECK_PROFILE_STEAM_DECK_LCD;
        state->max_refresh_hz = 60u;
        state->hdr_supported = false;
        state->vrr_supported = false;
    } else if (dock_ascii_icontains(board_buf, "Steam Machine") ||
               dock_ascii_icontains(product_buf, "Steam Machine") ||
               dock_ascii_icontains(board_buf, "SteamMachine") ||
               dock_ascii_icontains(product_buf, "SteamMachine") ||
               dock_ascii_icontains(board_buf, "Fremont") ||
               dock_ascii_icontains(product_buf, "Fremont") ||
               dock_ascii_icontains(board_buf, "Neptune") ||
               dock_ascii_icontains(product_buf, "Neptune") ||
               dock_ascii_icontains(board_buf, "SteamOS") ||
               dock_ascii_icontains(product_buf, "SteamOS")) {
        state->device_profile = DECK_PROFILE_STEAM_MACHINE_2026;
        state->max_refresh_hz = 120u;
        state->hdr_supported = true;
        state->vrr_supported = true;
    } else {
        state->device_profile = DECK_PROFILE_DEV_HOST;
        state->max_refresh_hz = 60u;
        state->hdr_supported = false;
        state->vrr_supported = false;
    }

    state->gamescope_refresh_hz = state->max_refresh_hz;
    state->target_fps_cap = state->max_refresh_hz;
    return state->device_profile;
}

static void dock_apply_limiter_hz(DockState *state, uint32_t hz) {
    if (state->max_refresh_hz == 0u) {
        state->max_refresh_hz = 60u;
    }
    if (hz == 0u) {
        state->target_fps_cap = 0u;
        state->gamescope_refresh_hz = state->max_refresh_hz;
    } else {
        state->gamescope_refresh_hz = hz;
        state->target_fps_cap = hz;
    }
}

void dock_sync_gamescope_perf(DeckDisplayState *state) {
    if (!state) return;
    if (state->max_refresh_hz == 0u) {
        state->max_refresh_hz = 60u;
    }
    if (state->gamescope_refresh_hz == 0u) {
        state->gamescope_refresh_hz = state->max_refresh_hz;
    }

    bool flag = false;
    if (dock_parse_env_bool(getenv("STEAM_GAMESCOPE_VRR_SUPPORTED"), &flag)) {
        state->vrr_supported = flag;
    }
    if (dock_parse_env_bool(getenv("STEAM_GAMESCOPE_DYNAMIC_FPSLIMITER"), &flag)) {
        state->dynamic_fps_limiter = flag;
    }

    const char *limiter_env = getenv("GAMESCOPE_LIMITER_FILE");
    if (limiter_env && limiter_env[0] != '\0') {
        uint32_t hz = 0u;
        bool parsed = false;
        char file_buf[128];
        if (dock_read_trimmed_file(limiter_env, file_buf, sizeof(file_buf))) {
            parsed = dock_parse_limiter_file_text(file_buf, &hz);
        } else {
            parsed = dock_parse_u32_clamped(limiter_env, true, &hz);
        }
        if (parsed) {
            dock_apply_limiter_hz(state, hz);
        }
    }
}

bool dock_poll_gamescope_limiter(DockState *state) {
    if (!state) return false;
    const char *limiter_env = getenv("GAMESCOPE_LIMITER_FILE");
    if (!limiter_env || limiter_env[0] == '\0') {
        state->limiter_cache_valid = false;
        return false;
    }

    struct stat st;
    if (stat(limiter_env, &st) != 0) {
        state->limiter_cache_valid = false;
        return false;
    }
#ifdef S_ISREG
    if (!S_ISREG(st.st_mode)) {
        state->limiter_cache_valid = false;
        return false;
    }
#endif

    size_t path_len = strlen(limiter_env);
    uint64_t path_hash = dock_fnv1a_64(limiter_env, path_len);
    int64_t mtime = (int64_t)st.st_mtime;
    uint64_t fsize = (st.st_size >= 0) ? (uint64_t)st.st_size : 0u;
    time_t now = time(NULL);

    bool same_meta = state->limiter_cache_valid &&
                     state->limiter_last_path_len == path_len &&
                     state->limiter_last_path_hash == path_hash &&
                     state->limiter_last_mtime == mtime &&
                     state->limiter_last_size == fsize;
    /* Short-circuit without file I/O once mtime is strictly older than the active 1s window. */
    if (same_meta && now != (time_t)-1 && (int64_t)now > mtime + 1) {
        return false;
    }

    char file_buf[128];
    if (!dock_read_trimmed_file(limiter_env, file_buf, sizeof(file_buf))) {
        return false;
    }
    if (same_meta && strcmp(file_buf, state->limiter_last_text) == 0) {
        return false;
    }

    uint32_t hz = 0u;
    if (!dock_parse_limiter_file_text(file_buf, &hz)) {
        return false;
    }

    state->limiter_cache_valid = true;
    state->limiter_last_mtime = mtime;
    state->limiter_last_size = fsize;
    state->limiter_last_path_hash = path_hash;
    state->limiter_last_path_len = path_len;
    snprintf(state->limiter_last_text, sizeof(state->limiter_last_text), "%s", file_buf);

    dock_apply_limiter_hz(state, hz);
    return true;
}

void dock_set_target_fps_cap(DockState *state, uint32_t fps_cap) {
    if (!state) return;
    if (fps_cap == 0u) {
        dock_apply_limiter_hz(state, 0u);
        return;
    }
    uint32_t clamped = dock_clamp_refresh_hz(fps_cap);
    if (!state->vrr_supported && state->max_refresh_hz > 0u && clamped > state->max_refresh_hz) {
        clamped = state->max_refresh_hz;
    }
    dock_apply_limiter_hz(state, clamped);
}

uint64_t dock_frame_budget_ns(const DockState *state) {
    if (!state || state->target_fps_cap == 0u) return 0ULL;
    uint32_t fps = dock_clamp_refresh_hz(state->target_fps_cap);
    return 1000000000ULL / (uint64_t)fps;
}

uint64_t dock_compute_pace_sleep_ns(DockState *state, uint64_t now_ns) {
    if (!state || now_ns == 0ULL) return 0ULL;
    uint64_t budget_ns = dock_frame_budget_ns(state);
    if (budget_ns == 0ULL) {
        state->last_present_ns = now_ns;
        return 0ULL;
    }
    if (state->last_present_ns == 0ULL || now_ns <= state->last_present_ns) {
        state->last_present_ns = now_ns;
        return 0ULL;
    }
    uint64_t elapsed_ns = now_ns - state->last_present_ns;
    /* Reset pacing phase after a hitch (>250 ms) so bursts do not try to catch up. */
    if (elapsed_ns > 250000000ULL) {
        state->last_present_ns = now_ns;
        return 0ULL;
    }
    if (elapsed_ns >= budget_ns) {
        state->last_present_ns += budget_ns;
        if (now_ns - state->last_present_ns > budget_ns) {
            state->last_present_ns = now_ns;
        }
        return 0ULL;
    }
    uint64_t sleep_ns = budget_ns - elapsed_ns;
    state->last_present_ns += budget_ns;
    return sleep_ns;
}

void dock_on_frame_presented(DockState *state, uint64_t now_ns) {
    if (!state) return;
    if (now_ns != 0ULL) {
        state->last_present_ns = now_ns;
    }
    state->limiter_poll_counter++;
    if (state->limiter_poll_counter >= 30u) {
        state->limiter_poll_counter = 0u;
        (void)dock_poll_gamescope_limiter(state);
    }
}
