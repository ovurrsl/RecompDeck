// SPDX-License-Identifier: AGPL-3.0-or-later
#include "lra_haptics.h"

#include <string.h>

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
