// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_LRA_HAPTICS_H
#define RECOMPDECK_LRA_HAPTICS_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NnHidVibrationValue {
    float amp_low;
    float freq_low;
    float amp_high;
    float freq_high;
} NnHidVibrationValue;

typedef struct LraActuatorFrame {
    float left_gain;
    float left_freq_hz;
    float right_gain;
    float right_freq_hz;
    bool dualsense_passthrough;
} LraActuatorFrame;

typedef enum LraDeviceKind {
    LRA_DEVICE_NONE = 0,
    LRA_DEVICE_STEAMDECK_NEPTUNE = 1,
    LRA_DEVICE_DUALSENSE = 2
} LraDeviceKind;

/*
 * Resonant bandpass filter tuned for the 669g Steam Deck LCD chassis:
 * attenuates high-pitch trackpad buzz (> 320 Hz) and sub-resonant rumble (< 45 Hz).
 */
float lra_bandpass_gain(float freq_hz, float raw_amp);

void lra_process_vibration(
    const NnHidVibrationValue *left,
    const NnHidVibrationValue *right,
    bool has_dualsense,
    LraActuatorFrame *out_frame
);

/* Format 64-byte Valve Neptune Hidraw Dual-LRA actuator command packet (report ID 0x8F) */
void lra_build_steamdeck_hid_packet(const LraActuatorFrame *frame, uint8_t out_report[64]);

/* Format 48-byte DualSense hid-playstation USB HD haptics output report (report ID 0x02) */
void lra_build_dualsense_usb_report(const LraActuatorFrame *frame, uint8_t out_report[48]);

/*
 * Probe sysfs_hidraw_root (default "/sys/class/hidraw") and dev_root (default "/dev")
 * for Steam Deck Neptune (28DE:1205) or DualSense (054C:0CE6 / 054C:0DF2) hidraw devices.
 * Opens with O_WRONLY | O_NONBLOCK | O_CLOEXEC. Returns fd >= 0 or -1.
 */
int lra_hidraw_open_from_roots(
    const char *sysfs_hidraw_root,
    const char *dev_root,
    LraDeviceKind *out_kind
);

/*
 * Submit live vibration to cached Steam Deck / DualSense hidraw device (or SDL3
 * gamepad fallback when no direct hidraw fd is open). Non-blocking and rate-limited.
 * Copies the formatted packet into out_last_report (if non-NULL).
 */
bool lra_submit_live_vibration(
    const NnHidVibrationValue *left,
    const NnHidVibrationValue *right,
    uint8_t out_last_report[64]
);

/* Close any cached hidraw fd cleanly. */
void lra_hidraw_close(void);

/* Override sysfs/dev roots for isolated tests (NULL restores defaults). */
void lra_set_test_roots(const char *sysfs_hidraw_root, const char *dev_root);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_LRA_HAPTICS_H */
