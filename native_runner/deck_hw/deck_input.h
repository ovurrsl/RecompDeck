// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_DECK_INPUT_H
#define RECOMPDECK_DECK_INPUT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TouchPoint16x10 {
    uint16_t x;
    uint16_t y;
    bool pressed;
} TouchPoint16x10;

typedef struct ImuShakeState {
    float accel_x;
    float accel_y;
    float accel_z;
    bool l4_r4_shake_active;
} ImuShakeState;

typedef struct SixAxisSensorFrame {
    float gyro_rad_s[3];
    float accel_g[3];
    float angle_integrated[3];
} SixAxisSensorFrame;

typedef struct PipewireAudioInState {
    bool active;
    uint32_t sample_rate_hz; /* Horizon nn::audio::AudioIn standard 48000 Hz */
    uint16_t channels;
    int16_t ring_pcm[1024];
    size_t write_pos;
} PipewireAudioInState;

/* Map 1280x800 (16:10) Steam Deck touch coordinates to Switch 1280x720 (16:9) */
TouchPoint16x10 deck_calibrate_touch_16x10(uint16_t deck_x, uint16_t deck_y, bool pressed);

/* Synthesize Switch Joy-Con shake impulse when L4/R4 back-grip button is pressed */
void deck_apply_l4_r4_shake(ImuShakeState *imu, bool l4_or_r4_pressed);

/* Integrate raw Steam Deck BMI160/ICM42605 IMU gyroscope + accelerometer into nn::hid::SixAxisSensorState */
void deck_imu_integrate_sixaxis(
    SixAxisSensorFrame *state,
    float gx,
    float gy,
    float gz,
    float ax,
    float ay,
    float az,
    float dt_sec,
    bool l4_r4_shake_pressed
);

/* PipeWire built-in Steam Deck microphone bridge for nn::audio::AudioIn */
void deck_audio_in_init(PipewireAudioInState *audio_in, uint32_t sample_rate_hz, uint16_t channels);
size_t deck_audio_in_push_pcm(PipewireAudioInState *audio_in, const int16_t *samples, size_t count);

/* PipeWire AudioOut bridge for audout:u (dlopen libpipewire-0.3.so.0; no system headers) */
bool deck_audio_out_probe(void);
/* 48000 Hz stereo PCM16 safe stub/ring counter; returns frames accepted */
size_t deck_audio_out_submit(const int16_t *pcm, size_t frames);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_DECK_INPUT_H */
