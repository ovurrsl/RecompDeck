// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "deck_audio_out.h"
#include <miniaudio/miniaudio_cfg.h>

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define DECK_AUDIO_SAMPLE_RATE 48000u
#define DECK_AUDIO_CHANNELS 2u
#define DECK_AUDIO_FRAME_BYTES (DECK_AUDIO_CHANNELS * sizeof(int16_t))
#define DECK_AUDIO_RB_FRAMES 9600u /* 200 ms @ 48 kHz */

static pthread_mutex_t g_audio_mtx = PTHREAD_MUTEX_INITIALIZER;
static ma_context g_ctx;
static ma_device g_dev;
static ma_pcm_rb g_rb;
static bool g_ctx_ready = false;
static bool g_rb_ready = false;
static bool g_dev_ready = false;
static bool g_init_failed = false;
static uint64_t g_frames_played = 0ULL;
static char g_backend_name[64] = "none";

static void audio_data_callback(ma_device *dev, void *pOutput, const void *pInput, ma_uint32 frameCount) {
    (void)dev;
    (void)pInput;

    uint8_t *dst = (uint8_t *)pOutput;
    memset(dst, 0, (size_t)frameCount * DECK_AUDIO_FRAME_BYTES);

    ma_uint32 remaining = frameCount;
    ma_uint32 consumed = 0u;
    while (remaining > 0u) {
        ma_uint32 chunk = remaining;
        void *read_ptr = NULL;
        if (ma_pcm_rb_acquire_read(&g_rb, &chunk, &read_ptr) != MA_SUCCESS || chunk == 0u || !read_ptr) {
            break;
        }
        memcpy(dst + (size_t)consumed * DECK_AUDIO_FRAME_BYTES, read_ptr, (size_t)chunk * DECK_AUDIO_FRAME_BYTES);
        ma_pcm_rb_commit_read(&g_rb, chunk);
        consumed += chunk;
        remaining -= chunk;
    }

    if (consumed > 0u) {
        __atomic_add_fetch(&g_frames_played, (uint64_t)consumed, __ATOMIC_RELAXED);
    }
}

static void probe_runtime_dir_for_pulse(void) {
    if (getenv("XDG_RUNTIME_DIR") != NULL) {
        return;
    }
    unsigned long uid = (unsigned long)getuid();
    char runtime_dir[64];
    char pulse_sock[96];
    snprintf(runtime_dir, sizeof(runtime_dir), "/run/user/%lu", uid);
    snprintf(pulse_sock, sizeof(pulse_sock), "%s/pulse/native", runtime_dir);
    if (access(pulse_sock, F_OK) == 0) {
        setenv("XDG_RUNTIME_DIR", runtime_dir, 0);
    }
}

static bool ensure_audio_init_locked(void) {
    if (g_dev_ready) {
        return true;
    }
    if (g_init_failed) {
        return false;
    }

    probe_runtime_dir_for_pulse();

    const ma_backend backends[] = {
        ma_backend_pulseaudio,
        ma_backend_alsa,
        ma_backend_null,
    };
    if (ma_context_init(backends, sizeof(backends) / sizeof(backends[0]), NULL, &g_ctx) != MA_SUCCESS) {
        g_init_failed = true;
        return false;
    }
    g_ctx_ready = true;

    if (ma_pcm_rb_init(ma_format_s16, DECK_AUDIO_CHANNELS, DECK_AUDIO_RB_FRAMES, NULL, NULL, &g_rb) != MA_SUCCESS) {
        ma_context_uninit(&g_ctx);
        g_ctx_ready = false;
        g_init_failed = true;
        return false;
    }
    g_rb_ready = true;

    ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format = ma_format_s16;
    cfg.playback.channels = DECK_AUDIO_CHANNELS;
    cfg.sampleRate = DECK_AUDIO_SAMPLE_RATE;
    cfg.periodSizeInMilliseconds = 10u;
    cfg.dataCallback = audio_data_callback;
    cfg.pUserData = NULL;

    if (ma_device_init(&g_ctx, &cfg, &g_dev) != MA_SUCCESS) {
        ma_pcm_rb_uninit(&g_rb);
        ma_context_uninit(&g_ctx);
        g_rb_ready = false;
        g_ctx_ready = false;
        g_init_failed = true;
        return false;
    }
    g_dev_ready = true;

    const char *bname = ma_get_backend_name(g_ctx.backend);
    snprintf(g_backend_name, sizeof(g_backend_name), "%s", bname ? bname : "unknown");

    if (ma_device_start(&g_dev) != MA_SUCCESS) {
        ma_device_uninit(&g_dev);
        ma_pcm_rb_uninit(&g_rb);
        ma_context_uninit(&g_ctx);
        g_dev_ready = false;
        g_rb_ready = false;
        g_ctx_ready = false;
        g_init_failed = true;
        return false;
    }

    __atomic_store_n(&g_frames_played, 0ULL, __ATOMIC_RELAXED);
    return true;
}

size_t deck_audio_backend_submit(const int16_t *pcm, size_t frames) {
    if (!pcm || frames == 0u) {
        return 0u;
    }

    pthread_mutex_lock(&g_audio_mtx);
    if (!ensure_audio_init_locked()) {
        pthread_mutex_unlock(&g_audio_mtx);
        return 0u;
    }

    size_t written = 0u;
    while (written < frames) {
        size_t rem = frames - written;
        ma_uint32 chunk = rem > (size_t)UINT32_MAX ? UINT32_MAX : (ma_uint32)rem;
        void *write_ptr = NULL;
        if (ma_pcm_rb_acquire_write(&g_rb, &chunk, &write_ptr) != MA_SUCCESS || chunk == 0u || !write_ptr) {
            break;
        }
        memcpy(write_ptr, pcm + written * DECK_AUDIO_CHANNELS, (size_t)chunk * DECK_AUDIO_FRAME_BYTES);
        ma_pcm_rb_commit_write(&g_rb, chunk);
        written += (size_t)chunk;
    }
    pthread_mutex_unlock(&g_audio_mtx);
    return written;
}

void deck_audio_out_shutdown(void) {
    pthread_mutex_lock(&g_audio_mtx);
    if (g_dev_ready) {
        if (ma_device_is_started(&g_dev)) {
            (void)ma_device_stop(&g_dev);
        }
        ma_device_uninit(&g_dev);
        g_dev_ready = false;
    }
    if (g_rb_ready) {
        ma_pcm_rb_uninit(&g_rb);
        g_rb_ready = false;
    }
    if (g_ctx_ready) {
        ma_context_uninit(&g_ctx);
        g_ctx_ready = false;
    }
    g_init_failed = false;
    snprintf(g_backend_name, sizeof(g_backend_name), "none");
    pthread_mutex_unlock(&g_audio_mtx);
}

uint64_t deck_audio_out_frames_played(void) {
    return __atomic_load_n(&g_frames_played, __ATOMIC_RELAXED);
}

const char *deck_audio_out_backend_name(void) {
    return g_backend_name;
}

int deck_audio_out_selftest(void) {
    enum { kTestFrames = 1920 };
    int16_t pcm[kTestFrames * 2];
    const double two_pi_freq = 6.283185307179586 * 440.0 / (double)DECK_AUDIO_SAMPLE_RATE;

    for (size_t i = 0; i < (size_t)kTestFrames; i++) {
        int16_t s = (int16_t)(256.0 * sin(two_pi_freq * (double)i));
        pcm[i * 2u] = s;
        pcm[i * 2u + 1u] = s;
    }

    size_t accepted = deck_audio_backend_submit(pcm, (size_t)kTestFrames);
    if (accepted < (size_t)kTestFrames) {
        fprintf(stderr, "[audio] backend submit failed: accepted=%zu\n", accepted);
        deck_audio_out_shutdown();
        return -1;
    }

    struct timespec sleep_ts = {0, 5000000L}; /* 5 ms */
    for (int wait_step = 0; wait_step < 60; wait_step++) {
        if (deck_audio_out_frames_played() >= 960ULL) {
            break;
        }
        nanosleep(&sleep_ts, NULL);
    }

    uint64_t played = deck_audio_out_frames_played();
    char bname[64];
    snprintf(bname, sizeof(bname), "%s", deck_audio_out_backend_name());
    deck_audio_out_shutdown();

    if (played < 960ULL || strcmp(bname, "none") == 0 || bname[0] == '\0') {
        fprintf(stderr, "[audio] selftest failed: backend=%s played=%llu\n",
                bname, (unsigned long long)played);
        return -1;
    }

    printf("MINIAUDIO_DECK_OK backend=%s submitted=%u played=%llu\n",
           bname, (unsigned)kTestFrames, (unsigned long long)played);
    return 0;
}
