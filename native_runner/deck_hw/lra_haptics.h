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

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_LRA_HAPTICS_H */
