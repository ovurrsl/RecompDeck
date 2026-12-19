// SPDX-License-Identifier: AGPL-3.0-or-later
#include "dock_monitor.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#ifdef __linux__
#include <dirent.h>
#endif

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
    state->dock_pending_valid = false;
    state->dock_pending_state = false;
    state->dock_pending_since_ns = 0ULL;
    state->dock_state_applied_once = false;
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
    dock_telemetry_init(&state->telemetry);
    state->telemetry_last_poll_ns = 0ULL;
    state->dock_last_poll_ns = 0ULL;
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

void dock_telemetry_init(SteamOSTelemetry *telemetry) {
    if (!telemetry) return;
    telemetry->apu_watts = 0.0f;
    telemetry->temp_c = 0.0f;
    telemetry->battery_pct = -1;
    telemetry->battery_charging = false;
    telemetry->gpu_mhz = 0u;
    telemetry->cpu_mhz = 0u;
}

#ifdef __linux__
static bool dock_join_path(char *out, size_t out_cap, const char *dir, const char *leaf) {
    if (!out || out_cap == 0u || !dir || !leaf) return false;
    int written = snprintf(out, out_cap, "%s/%s", dir, leaf);
    return written > 0 && (size_t)written < out_cap;
}

static bool dock_read_u64_file(const char *path, uint64_t *out_val) {
    if (!path || !out_val) return false;
    char buf[64];
    if (!dock_read_trimmed_file(path, buf, sizeof(buf))) return false;
    errno = 0;
    char *endptr = NULL;
    unsigned long long parsed = strtoull(buf, &endptr, 10);
    if (errno != 0 || endptr == buf || *endptr != '\0') return false;
    *out_val = (uint64_t)parsed;
    return true;
}

static bool dock_parse_pp_dpm_sclk_mhz(const char *path, uint32_t *out_mhz) {
    if (!path || !out_mhz) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    char line[128];
    bool found = false;
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (strchr(line, '*') == NULL) continue;
        const char *colon = strchr(line, ':');
        if (!colon) continue;
        const char *p = colon + 1;
        while (*p && isspace((unsigned char)*p)) p++;
        char *endptr = NULL;
        unsigned long val = strtoul(p, &endptr, 10);
        if (endptr != p) {
            *out_mhz = (uint32_t)val;
            found = true;
            break;
        }
    }
    fclose(fp);
    return found;
}

static void dock_poll_hwmon_root(const char *hwmon_root, SteamOSTelemetry *out) {
    if (!hwmon_root || !hwmon_root[0] || !out) return;
    DIR *dir = opendir(hwmon_root);
    if (!dir) return;

    float k10_temp = 0.0f;
    float amdgpu_temp = 0.0f;
    float acpi_temp = 0.0f;
    bool has_k10_temp = false;
    bool has_amdgpu_temp = false;
    bool has_acpi_temp = false;

    struct dirent *ent = NULL;
    while ((ent = readdir(dir)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        char hwmon_dir[512];
        char name_path[576];
        char name_buf[64];
        if (!dock_join_path(hwmon_dir, sizeof(hwmon_dir), hwmon_root, ent->d_name)) continue;
        if (!dock_join_path(name_path, sizeof(name_path), hwmon_dir, "name")) continue;
        if (!dock_read_trimmed_file(name_path, name_buf, sizeof(name_buf))) continue;

        if (strcmp(name_buf, "amdgpu") == 0) {
            char pwr_path[576];
            char freq_path[576];
            char temp_path[576];
            uint64_t val = 0ULL;
            if (dock_join_path(pwr_path, sizeof(pwr_path), hwmon_dir, "power1_average") &&
                dock_read_u64_file(pwr_path, &val)) {
                out->apu_watts = (float)val / 1000000.0f;
            }
            if (dock_join_path(freq_path, sizeof(freq_path), hwmon_dir, "freq1_input") &&
                dock_read_u64_file(freq_path, &val)) {
                out->gpu_mhz = (uint32_t)(val / 1000000ULL);
            }
            if (dock_join_path(temp_path, sizeof(temp_path), hwmon_dir, "temp1_input") &&
                dock_read_u64_file(temp_path, &val)) {
                amdgpu_temp = (float)val / 1000.0f;
                has_amdgpu_temp = true;
            }
        } else if (strcmp(name_buf, "k10temp") == 0) {
            char temp_path[576];
            uint64_t val = 0ULL;
            if (dock_join_path(temp_path, sizeof(temp_path), hwmon_dir, "temp1_input") &&
                dock_read_u64_file(temp_path, &val)) {
                k10_temp = (float)val / 1000.0f;
                has_k10_temp = true;
            }
        } else if (strcmp(name_buf, "acpitz") == 0) {
            char temp_path[576];
            uint64_t val = 0ULL;
            if (dock_join_path(temp_path, sizeof(temp_path), hwmon_dir, "temp1_input") &&
                dock_read_u64_file(temp_path, &val)) {
                acpi_temp = (float)val / 1000.0f;
                has_acpi_temp = true;
            }
        }
    }
    closedir(dir);

    if (has_k10_temp) {
        out->temp_c = k10_temp;
    } else if (has_amdgpu_temp) {
        out->temp_c = amdgpu_temp;
    } else if (has_acpi_temp) {
        out->temp_c = acpi_temp;
    }
}

static void dock_poll_battery_root(const char *power_supply_root, SteamOSTelemetry *out) {
    if (!power_supply_root || !power_supply_root[0] || !out) return;
    DIR *dir = opendir(power_supply_root);
    if (!dir) return;

    struct dirent *ent = NULL;
    while ((ent = readdir(dir)) != NULL) {
        if (strncmp(ent->d_name, "BAT", 3) != 0) continue;
        char bat_dir[512];
        char cap_path[576];
        char status_path[576];
        uint64_t cap = 0ULL;
        if (!dock_join_path(bat_dir, sizeof(bat_dir), power_supply_root, ent->d_name)) continue;
        if (dock_join_path(cap_path, sizeof(cap_path), bat_dir, "capacity") &&
            dock_read_u64_file(cap_path, &cap)) {
            if (cap > 100ULL) cap = 100ULL;
            out->battery_pct = (int)cap;
        }
        char status_buf[64];
        if (dock_join_path(status_path, sizeof(status_path), bat_dir, "status") &&
            dock_read_trimmed_file(status_path, status_buf, sizeof(status_buf))) {
            out->battery_charging = dock_ascii_iequals(status_buf, "Charging");
        }
        if (out->battery_pct >= 0) break;
    }
    closedir(dir);
}

static void dock_poll_drm_sclk(const char *drm_sclk_path, uint32_t *out_gpu_mhz) {
    if (!drm_sclk_path || !drm_sclk_path[0] || !out_gpu_mhz) return;
    if (dock_parse_pp_dpm_sclk_mhz(drm_sclk_path, out_gpu_mhz)) return;
    DIR *dir = opendir(drm_sclk_path);
    if (!dir) return;
    struct dirent *ent = NULL;
    while ((ent = readdir(dir)) != NULL) {
        if (strncmp(ent->d_name, "card", 4) != 0) continue;
        if (strchr(ent->d_name, '-') != NULL) continue;
        char sclk_path[576];
        int written = snprintf(
            sclk_path, sizeof(sclk_path), "%s/%s/device/pp_dpm_sclk",
            drm_sclk_path, ent->d_name
        );
        if (written > 0 && (size_t)written < sizeof(sclk_path) &&
            dock_parse_pp_dpm_sclk_mhz(sclk_path, out_gpu_mhz)) {
            break;
        }
    }
    closedir(dir);
}
#endif

bool dock_poll_steamos_telemetry_from_roots(
    DockState *state,
    uint64_t now_ns,
    const char *hwmon_root,
    const char *power_supply_root,
    const char *cpu_cur_freq_path,
    const char *drm_sclk_path
) {
    if (!state) return false;
    if (state->telemetry_last_poll_ns != 0ULL &&
        now_ns >= state->telemetry_last_poll_ns &&
        (now_ns - state->telemetry_last_poll_ns) < 1000000000ULL) {
        return false;
    }
    state->telemetry_last_poll_ns = (now_ns == 0ULL) ? 1ULL : now_ns;

    SteamOSTelemetry next;
    dock_telemetry_init(&next);

#ifdef __linux__
    dock_poll_hwmon_root(hwmon_root, &next);
    dock_poll_battery_root(power_supply_root, &next);
    if (cpu_cur_freq_path && cpu_cur_freq_path[0]) {
        uint64_t khz = 0ULL;
        if (dock_read_u64_file(cpu_cur_freq_path, &khz)) {
            next.cpu_mhz = (uint32_t)(khz / 1000ULL);
        }
    }
    if (next.gpu_mhz == 0u) {
        dock_poll_drm_sclk(drm_sclk_path, &next.gpu_mhz);
    }
    state->telemetry = next;
    return true;
#else
    (void)hwmon_root;
    (void)power_supply_root;
    (void)cpu_cur_freq_path;
    (void)drm_sclk_path;
    state->telemetry = next;
    return false;
#endif
}

bool dock_poll_steamos_telemetry(DockState *state, uint64_t now_ns) {
    return dock_poll_steamos_telemetry_from_roots(
        state,
        now_ns,
        "/sys/class/hwmon",
        "/sys/class/power_supply",
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
        "/sys/class/drm"
    );
}

#ifdef __linux__
static bool dock_is_external_drm_connector(const char *name) {
    if (!name) return false;
    if (strncmp(name, "card", 4) != 0) return false;
    const char *dash = strchr(name, '-');
    if (!dash) return false;
    const char *conn = dash + 1;
    return (strncmp(conn, "HDMI-A-", 7) == 0) || (strncmp(conn, "DP-", 3) == 0);
}

static bool dock_detect_drm_external_display(const char *drm_root) {
    if (!drm_root || !drm_root[0]) return false;
    DIR *dir = opendir(drm_root);
    if (!dir) return false;
    bool connected = false;
    struct dirent *ent = NULL;
    while ((ent = readdir(dir)) != NULL) {
        if (!dock_is_external_drm_connector(ent->d_name)) continue;
        char status_path[576];
        char status_buf[64];
        if (!dock_join_path(status_path, sizeof(status_path), drm_root, ent->d_name)) continue;
        size_t len = strlen(status_path);
        if (len + sizeof("/status") > sizeof(status_path)) continue;
        memcpy(status_path + len, "/status", sizeof("/status"));
        if (dock_read_trimmed_file(status_path, status_buf, sizeof(status_buf)) &&
            dock_ascii_iequals(status_buf, "connected")) {
            connected = true;
            break;
        }
    }
    closedir(dir);
    return connected;
}
#endif

bool dock_poll_external_display_from_root(
    DockState *state,
    uint64_t now_ns,
    const char *drm_root,
    bool wireless_controller_connected,
    uint32_t refresh_hz,
    bool requires_60hz_physics,
    bool *out_docked_changed
) {
    if (out_docked_changed) *out_docked_changed = false;
    if (!state) return false;

    if (state->dock_last_poll_ns != 0ULL &&
        now_ns >= state->dock_last_poll_ns &&
        (now_ns - state->dock_last_poll_ns) < 1000000000ULL) {
        return false;
    }
    state->dock_last_poll_ns = (now_ns == 0ULL) ? 1ULL : now_ns;

    bool prev_docked = state->external_display_connected;
    bool hdmi_connected = false;
    bool immediate = false;
    const char *force_env = getenv("RECOMPDECK_FORCE_DOCKED");
    if (force_env && force_env[0] != '\0') {
        immediate = true;
        if (strcmp(force_env, "1") == 0) {
            hdmi_connected = true;
        } else if (strcmp(force_env, "0") == 0) {
            hdmi_connected = false;
        }
    } else if (state->device_profile == DECK_PROFILE_STEAM_MACHINE_2026) {
        /* No internal panel: the console always runs in docked mode. */
        (void)drm_root;
        hdmi_connected = true;
        immediate = true;
    } else {
#ifdef __linux__
        hdmi_connected = dock_detect_drm_external_display(drm_root);
#else
        (void)drm_root;
        hdmi_connected = false;
#endif
    }

    /* The first poll applies the detected state directly. Later changes must stay
     * stable for DOCK_DEBOUNCE_NS, so a loose cable or a slow display handshake does
     * not flip the guest between handheld and docked mode. */
    if (!immediate && state->dock_state_applied_once) {
        if (hdmi_connected == prev_docked) {
            state->dock_pending_valid = false;
        } else if (!state->dock_pending_valid || state->dock_pending_state != hdmi_connected) {
            state->dock_pending_valid = true;
            state->dock_pending_state = hdmi_connected;
            state->dock_pending_since_ns = now_ns;
            hdmi_connected = prev_docked;
        } else if (now_ns < state->dock_pending_since_ns) {
            /* Clock went backwards: restart the stability window from now. */
            state->dock_pending_since_ns = now_ns;
            hdmi_connected = prev_docked;
        } else if ((now_ns - state->dock_pending_since_ns) < DOCK_DEBOUNCE_NS) {
            hdmi_connected = prev_docked;
        } else {
            state->dock_pending_valid = false;
        }
    } else {
        state->dock_pending_valid = false;
    }
    state->dock_state_applied_once = true;

    uint32_t saved_cap = state->target_fps_cap;
    uint32_t eff_refresh = (refresh_hz > 0u) ? refresh_hz : state->gamescope_refresh_hz;
    dock_update_display_and_controller(
        state,
        hdmi_connected,
        wireless_controller_connected,
        eff_refresh,
        requires_60hz_physics
    );
    if (refresh_hz == 0u) {
        state->target_fps_cap = saved_cap;
    }

    if (out_docked_changed) {
        *out_docked_changed = (hdmi_connected != prev_docked);
    }
    return true;
}

bool dock_poll_external_display(
    DockState *state,
    uint64_t now_ns,
    bool wireless_controller_connected,
    bool *out_docked_changed
) {
    return dock_poll_external_display_from_root(
        state,
        now_ns,
        "/sys/class/drm",
        wireless_controller_connected,
        0u,
        false,
        out_docked_changed
    );
}
