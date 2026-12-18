// SPDX-License-Identifier: AGPL-3.0-or-later
#include "deck_input.h"

#include <dlfcn.h>
#include <string.h>

TouchPoint16x10 deck_calibrate_touch_16x10(uint16_t deck_x, uint16_t deck_y, bool pressed) {
    TouchPoint16x10 out;
    out.pressed = pressed;
    out.x = (deck_x > 1280) ? 1280 : deck_x;

    /* 1280x800 has 40px letterbox top/bottom relative to 1280x720 */
    if (deck_y < 40) {
        out.y = 0;
    } else if (deck_y > 760) {
        out.y = 720;
    } else {
        out.y = (uint16_t)(deck_y - 40);
    }
    return out;
}

void deck_apply_l4_r4_shake(ImuShakeState *imu, bool l4_or_r4_pressed) {
    if (!imu) return;
    imu->l4_r4_shake_active = l4_or_r4_pressed;
    if (l4_or_r4_pressed) {
        imu->accel_x = 0.0f;
        imu->accel_y = 3.8f;
        imu->accel_z = 1.0f;
    } else {
        imu->accel_x = 0.0f;
        imu->accel_y = 0.0f;
        imu->accel_z = 1.0f;
    }
}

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
) {
    if (!state) return;
    state->gyro_rad_s[0] = gx;
    state->gyro_rad_s[1] = gy;
    state->gyro_rad_s[2] = gz;
    state->accel_g[0] = ax;
    state->accel_g[1] = l4_r4_shake_pressed ? (ay + 3.8f) : ay;
    state->accel_g[2] = az;

    if (dt_sec > 0.0f && dt_sec < 0.25f) {
        state->angle_integrated[0] += gx * dt_sec;
        state->angle_integrated[1] += gy * dt_sec;
        state->angle_integrated[2] += gz * dt_sec;
    }
}

void deck_audio_in_init(PipewireAudioInState *audio_in, uint32_t sample_rate_hz, uint16_t channels) {
    if (!audio_in) return;
    memset(audio_in, 0, sizeof(*audio_in));
    audio_in->active = true;
    audio_in->sample_rate_hz = sample_rate_hz ? sample_rate_hz : 48000u;
    audio_in->channels = (channels == 2u) ? 2u : 1u;
}

size_t deck_audio_in_push_pcm(PipewireAudioInState *audio_in, const int16_t *samples, size_t count) {
    if (!audio_in || !audio_in->active || !samples || count == 0) return 0;
    for (size_t i = 0; i < count; i++) {
        audio_in->ring_pcm[audio_in->write_pos % 1024u] = samples[i];
        audio_in->write_pos++;
    }
    return count;
}

bool deck_audio_out_probe(void) {
#ifdef _WIN32
    return false;
#else
    void *pw = dlopen("libpipewire-0.3.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!pw) return false;
    void *sym = dlsym(pw, "pw_init");
    dlclose(pw);
    return sym != NULL;
#endif
}

__attribute__((weak)) extern size_t deck_audio_backend_submit(const int16_t *pcm, size_t frames);

size_t deck_audio_out_submit(const int16_t *pcm, size_t frames) {
    /* Fallback ring counter when linked standalone without deck_audio_out.c */
    static int16_t ring_pcm[1024];
    static size_t write_pos;

    if (!pcm || frames == 0) return 0;
    if (deck_audio_backend_submit != NULL) {
        return deck_audio_backend_submit(pcm, frames);
    }

    for (size_t f = 0; f < frames; f++) {
        /* Interleaved L/R int16 per frame */
        ring_pcm[write_pos % 1024u] = pcm[f * 2u];
        write_pos++;
        ring_pcm[write_pos % 1024u] = pcm[f * 2u + 1u];
        write_pos++;
    }
    return frames;
}
