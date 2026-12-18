// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_DECK_AUDIO_OUT_H
#define RECOMPDECK_DECK_AUDIO_OUT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*deck_audio_progress_cb_t)(uint64_t frames_played, void *user);

bool deck_audio_out_init(uint32_t sample_rate_hz, uint32_t channels);
size_t deck_audio_backend_submit(const int16_t *pcm, size_t frames);
size_t deck_audio_out_submit_channels(const int16_t *pcm, size_t frames, uint32_t channels);
void deck_audio_out_downmix_51_to_stereo(const int16_t *src_6ch, int16_t *dst_2ch, size_t frames);
void deck_audio_out_shutdown(void);
uint64_t deck_audio_out_frames_played(void);
uint64_t deck_audio_out_underrun_events(void);
uint64_t deck_audio_out_underrun_frames(void);
void deck_audio_out_set_latency_ms(uint32_t latency_ms);
uint32_t deck_audio_out_get_latency_ms(void);
void deck_audio_out_set_event_cb(deck_audio_progress_cb_t cb, void *user);
const char *deck_audio_out_backend_name(void);
int deck_audio_out_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_DECK_AUDIO_OUT_H */
