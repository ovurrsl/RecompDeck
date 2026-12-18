// SPDX-License-Identifier: AGPL-3.0-or-later
#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "lra_haptics.h"

#include <stdlib.h>
#include <string.h>

#ifdef __linux__
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>
#endif

__attribute__((weak)) extern bool edenvk_rumble_active_gamepad(
    uint16_t low_freq_rumble,
    uint16_t high_freq_rumble,
    uint32_t duration_ms
);

static float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

float lra_bandpass_gain(float freq_hz, float raw_amp) {
    float amp = clampf(raw_amp, 0.0f, 1.0f);
    if (freq_hz < 45.0f) {
        return amp * 0.25f; /* Attenuate sub-resonant rumble */
    }
    if (freq_hz > 320.0f) {
        /* Eliminate high-pitch trackpad buzz on 669g Steam Deck LCD chassis */
        float rolloff = 1.0f - clampf((freq_hz - 320.0f) / 180.0f, 0.0f, 0.85f);
        return amp * rolloff;
    }
    return amp;
}

void lra_process_vibration(
    const NnHidVibrationValue *left,
    const NnHidVibrationValue *right,
    bool has_dualsense,
    LraActuatorFrame *out_frame
) {
    if (!out_frame) return;

    float l_low = left ? lra_bandpass_gain(left->freq_low, left->amp_low) : 0.0f;
    float l_high = left ? lra_bandpass_gain(left->freq_high, left->amp_high) : 0.0f;
    float r_low = right ? lra_bandpass_gain(right->freq_low, right->amp_low) : 0.0f;
    float r_high = right ? lra_bandpass_gain(right->freq_high, right->amp_high) : 0.0f;

    out_frame->left_gain = clampf(l_low + l_high * 0.65f, 0.0f, 1.0f);
    out_frame->left_freq_hz = (left && l_high > l_low) ? left->freq_high : (left ? left->freq_low : 160.0f);
    out_frame->right_gain = clampf(r_low + r_high * 0.65f, 0.0f, 1.0f);
    out_frame->right_freq_hz = (right && r_high > r_low) ? right->freq_high : (right ? right->freq_low : 160.0f);
    out_frame->dualsense_passthrough = has_dualsense;
}

static uint16_t freq_to_period_us(float freq_hz) {
    float clamped = clampf(freq_hz, 45.0f, 400.0f);
    return (uint16_t)(1000000.0f / clamped);
}

void lra_build_steamdeck_hid_packet(const LraActuatorFrame *frame, uint8_t out_report[64]) {
    if (!out_report) return;
    memset(out_report, 0, 64);
    if (!frame) return;

    uint16_t l_period = freq_to_period_us(frame->left_freq_hz);
    uint16_t r_period = freq_to_period_us(frame->right_freq_hz);
    uint16_t l_amp = (uint16_t)(clampf(frame->left_gain, 0.0f, 1.0f) * 32767.0f);
    uint16_t r_amp = (uint16_t)(clampf(frame->right_gain, 0.0f, 1.0f) * 32767.0f);

    out_report[0] = 0x8Fu; /* Valve Neptune Dual-LRA Haptic Command */
    out_report[1] = 0x07u; /* Payload length */
    out_report[2] = 0x00u; /* Dual pad selector */
    memcpy(&out_report[3], &l_amp, sizeof(uint16_t));
    memcpy(&out_report[5], &l_period, sizeof(uint16_t));
    memcpy(&out_report[7], &r_amp, sizeof(uint16_t));
    memcpy(&out_report[9], &r_period, sizeof(uint16_t));
}

void lra_build_dualsense_usb_report(const LraActuatorFrame *frame, uint8_t out_report[48]) {
    if (!out_report) return;
    memset(out_report, 0, 48);
    if (!frame) return;

    out_report[0] = 0x02u; /* DualSense USB Output Report ID */
    out_report[1] = 0x03u; /* Valid flag0: compatible haptics / motor control */
    out_report[2] = 0x00u;
    out_report[3] = (uint8_t)(clampf(frame->right_gain, 0.0f, 1.0f) * 255.0f);
    out_report[4] = (uint8_t)(clampf(frame->left_gain, 0.0f, 1.0f) * 255.0f);
}

#ifdef __linux__

static pthread_mutex_t g_lra_mtx = PTHREAD_MUTEX_INITIALIZER;
static int g_lra_fd = -1;
static LraDeviceKind g_lra_kind = LRA_DEVICE_NONE;
static uint64_t g_last_probe_ns = 0ULL;
static uint64_t g_last_send_ns = 0ULL;
static bool g_last_nonzero = false;
static bool g_has_test_roots = false;
static char g_test_sysfs_root[512];
static char g_test_dev_root[512];

static uint64_t lra_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool lra_contains_ci(const char *haystack, const char *needle) {
    if (!haystack || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return true;
    }
    return false;
}

static int lra_classify_uevent(const char *uevent, LraDeviceKind *out_kind) {
    /*
     * DualSense USB / Bluetooth (054C:0CE6 standard, 054C:0DF2 Edge) takes priority
     * for docked passthrough; Steam Deck Neptune (28DE:1205) prefers the vendor
     * controller interface (input2) over keyboard/mouse interfaces (input0/input1).
     */
    if (lra_contains_ci(uevent, "054C") &&
        (lra_contains_ci(uevent, "0CE6") || lra_contains_ci(uevent, "0DF2"))) {
        *out_kind = LRA_DEVICE_DUALSENSE;
        return 3;
    }
    if (lra_contains_ci(uevent, "28DE") && lra_contains_ci(uevent, "1205")) {
        *out_kind = LRA_DEVICE_STEAMDECK_NEPTUNE;
        if (lra_contains_ci(uevent, "input2")) return 2;
        if (lra_contains_ci(uevent, "input0") || lra_contains_ci(uevent, "input1")) return 0;
        return 1;
    }
    *out_kind = LRA_DEVICE_NONE;
    return 0;
}

int lra_hidraw_open_from_roots(
    const char *sysfs_hidraw_root,
    const char *dev_root,
    LraDeviceKind *out_kind
) {
    const char *sysfs = (sysfs_hidraw_root && sysfs_hidraw_root[0]) ? sysfs_hidraw_root : "/sys/class/hidraw";
    const char *dev = (dev_root && dev_root[0]) ? dev_root : "/dev";
    if (out_kind) *out_kind = LRA_DEVICE_NONE;

    DIR *dir = opendir(sysfs);
    if (!dir) return -1;

    int best_fd = -1;
    int best_prio = 0;
    LraDeviceKind best_kind = LRA_DEVICE_NONE;

    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (strncmp(ent->d_name, "hidraw", 6) != 0) continue;

        char uevent_path[1024];
        int un = snprintf(uevent_path, sizeof(uevent_path), "%s/%s/device/uevent", sysfs, ent->d_name);
        if (un <= 0 || (size_t)un >= sizeof(uevent_path)) continue;

        int ufd = open(uevent_path, O_RDONLY | O_CLOEXEC);
        if (ufd < 0) continue;
        char ubuf[1024];
        ssize_t nread = read(ufd, ubuf, sizeof(ubuf) - 1u);
        close(ufd);
        if (nread <= 0) continue;
        ubuf[nread] = '\0';

        LraDeviceKind kind = LRA_DEVICE_NONE;
        int prio = lra_classify_uevent(ubuf, &kind);
        if (prio <= best_prio) continue;

        char dev_path[1024];
        int dn = snprintf(dev_path, sizeof(dev_path), "%s/%s", dev, ent->d_name);
        if (dn <= 0 || (size_t)dn >= sizeof(dev_path)) continue;

        int fd = open(dev_path, O_WRONLY | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) continue;

        if (best_fd >= 0) close(best_fd);
        best_fd = fd;
        best_prio = prio;
        best_kind = kind;
        if (best_prio >= 3) break;
    }

    closedir(dir);
    if (best_fd >= 0 && out_kind) {
        *out_kind = best_kind;
    }
    return best_fd;
}

void lra_hidraw_close(void) {
    pthread_mutex_lock(&g_lra_mtx);
    if (g_lra_fd >= 0) {
        close(g_lra_fd);
        g_lra_fd = -1;
    }
    g_lra_kind = LRA_DEVICE_NONE;
    g_last_probe_ns = 0ULL;
    g_last_send_ns = 0ULL;
    g_last_nonzero = false;
    pthread_mutex_unlock(&g_lra_mtx);
}

void lra_set_test_roots(const char *sysfs_hidraw_root, const char *dev_root) {
    pthread_mutex_lock(&g_lra_mtx);
    if (g_lra_fd >= 0) {
        close(g_lra_fd);
        g_lra_fd = -1;
    }
    g_lra_kind = LRA_DEVICE_NONE;
    g_last_probe_ns = 0ULL;
    g_last_send_ns = 0ULL;
    g_last_nonzero = false;
    if (sysfs_hidraw_root && dev_root && sysfs_hidraw_root[0] && dev_root[0]) {
        snprintf(g_test_sysfs_root, sizeof(g_test_sysfs_root), "%s", sysfs_hidraw_root);
        snprintf(g_test_dev_root, sizeof(g_test_dev_root), "%s", dev_root);
        g_has_test_roots = true;
    } else {
        g_test_sysfs_root[0] = '\0';
        g_test_dev_root[0] = '\0';
        g_has_test_roots = false;
    }
    pthread_mutex_unlock(&g_lra_mtx);
}

bool lra_submit_live_vibration(
    const NnHidVibrationValue *left,
    const NnHidVibrationValue *right,
    uint8_t out_last_report[64]
) {
    LraActuatorFrame frame;
    memset(&frame, 0, sizeof(frame));
    uint8_t report[64];
    memset(report, 0, sizeof(report));

    pthread_mutex_lock(&g_lra_mtx);
    uint64_t now_ns = lra_monotonic_ns();
    const char *hl_env = getenv("RECOMPDECK_HEADLESS");
    bool is_headless = (!g_has_test_roots && hl_env && hl_env[0] && strcmp(hl_env, "0") != 0);

    if (!is_headless && g_lra_fd < 0) {
        if (g_last_probe_ns == 0ULL || now_ns - g_last_probe_ns >= 2000000000ULL) {
            g_last_probe_ns = now_ns;
            g_lra_fd = lra_hidraw_open_from_roots(
                g_has_test_roots ? g_test_sysfs_root : NULL,
                g_has_test_roots ? g_test_dev_root : NULL,
                &g_lra_kind
            );
        }
    }

    bool use_dualsense = (g_lra_fd >= 0 && g_lra_kind == LRA_DEVICE_DUALSENSE);
    lra_process_vibration(left, right, use_dualsense, &frame);
    if (use_dualsense) {
        lra_build_dualsense_usb_report(&frame, report);
    } else {
        lra_build_steamdeck_hid_packet(&frame, report);
    }
    if (out_last_report) {
        memcpy(out_last_report, report, sizeof(report));
    }

    bool nonzero = (frame.left_gain > 0.001f || frame.right_gain > 0.001f);
    bool edge_transition = (nonzero != g_last_nonzero);
    bool rate_ok = (g_last_send_ns == 0ULL || edge_transition || (now_ns - g_last_send_ns >= 4000000ULL));

    bool dispatched = false;
    if (!is_headless && rate_ok) {
        if (g_lra_fd >= 0) {
            size_t pkt_len = use_dualsense ? 48u : 64u;
            ssize_t nw = write(g_lra_fd, report, pkt_len);
            if (nw == (ssize_t)pkt_len) {
                g_last_send_ns = now_ns;
                g_last_nonzero = nonzero;
                dispatched = true;
            } else if (nw < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
                close(g_lra_fd);
                g_lra_fd = -1;
                g_lra_kind = LRA_DEVICE_NONE;
            }
        }
        if (!dispatched && !g_has_test_roots && edenvk_rumble_active_gamepad != NULL) {
            uint16_t low_u16 = (uint16_t)(clampf(frame.left_gain, 0.0f, 1.0f) * 65535.0f);
            uint16_t high_u16 = (uint16_t)(clampf(frame.right_gain, 0.0f, 1.0f) * 65535.0f);
            uint32_t dur_ms = nonzero ? 100u : 0u;
            if (edenvk_rumble_active_gamepad(low_u16, high_u16, dur_ms)) {
                g_last_send_ns = now_ns;
                g_last_nonzero = nonzero;
                dispatched = true;
            }
        }
    }
    pthread_mutex_unlock(&g_lra_mtx);
    return dispatched;
}

#else /* Non-Linux (Windows dev builds) */

int lra_hidraw_open_from_roots(
    const char *sysfs_hidraw_root,
    const char *dev_root,
    LraDeviceKind *out_kind
) {
    (void)sysfs_hidraw_root;
    (void)dev_root;
    if (out_kind) *out_kind = LRA_DEVICE_NONE;
    return -1;
}

void lra_hidraw_close(void) {}

void lra_set_test_roots(const char *sysfs_hidraw_root, const char *dev_root) {
    (void)sysfs_hidraw_root;
    (void)dev_root;
}

bool lra_submit_live_vibration(
    const NnHidVibrationValue *left,
    const NnHidVibrationValue *right,
    uint8_t out_last_report[64]
) {
    LraActuatorFrame frame;
    memset(&frame, 0, sizeof(frame));
    lra_process_vibration(left, right, false, &frame);
    if (out_last_report) {
        lra_build_steamdeck_hid_packet(&frame, out_last_report);
    }
    const char *hl_env = getenv("RECOMPDECK_HEADLESS");
    if (hl_env && hl_env[0] && strcmp(hl_env, "0") != 0) {
        return false;
    }
    if (edenvk_rumble_active_gamepad != NULL) {
        bool nonzero = (frame.left_gain > 0.001f || frame.right_gain > 0.001f);
        uint16_t low_u16 = (uint16_t)(clampf(frame.left_gain, 0.0f, 1.0f) * 65535.0f);
        uint16_t high_u16 = (uint16_t)(clampf(frame.right_gain, 0.0f, 1.0f) * 65535.0f);
        return edenvk_rumble_active_gamepad(low_u16, high_u16, nonzero ? 100u : 0u);
    }
    return false;
}

#endif /* __linux__ */
