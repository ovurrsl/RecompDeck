// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_DECK_AUDIO_OUT_H
#define RECOMPDECK_DECK_AUDIO_OUT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

size_t deck_audio_backend_submit(const int16_t *pcm, size_t frames);
void deck_audio_out_shutdown(void);
uint64_t deck_audio_out_frames_played(void);
const char *deck_audio_out_backend_name(void);
int deck_audio_out_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_DECK_AUDIO_OUT_H */
