// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "deck_audio_out.h"
#include <miniaudio/miniaudio_cfg.h>

#include <dlfcn.h>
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
static pthread_mutex_t g_cb_mtx = PTHREAD_MUTEX_INITIALIZER;
static ma_context g_ctx;
static ma_device g_dev;
static ma_pcm_rb g_rb;
static bool g_ctx_ready = false;
static bool g_rb_ready = false;
static bool g_dev_ready = false;
static bool g_init_failed = false;
static uint64_t g_frames_played = 0ULL;
static uint64_t g_underrun_events = 0ULL;
static uint64_t g_underrun_frames = 0ULL;
static uint64_t g_last_logged_underrun_events = 0ULL;
static uint64_t g_last_underrun_log_ms = 0ULL;
static uint32_t g_audio_active = 0u;
static uint32_t g_latency_ms = 15u;
static uint32_t g_active_latency_ms = 15u;
static char g_backend_name[64] = "none";
static deck_audio_progress_cb_t g_progress_cb = NULL;
static void *g_progress_user = NULL;

static int16_t clamp_s16_f(float v) {
    if (v >= 32767.0f) return 32767;
    if (v <= -32768.0f) return -32768;
    return (int16_t)v;
}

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

    uint64_t total_played;
    if (consumed > 0u) {
        total_played = __atomic_add_fetch(&g_frames_played, (uint64_t)consumed, __ATOMIC_RELAXED);
    } else {
        total_played = __atomic_load_n(&g_frames_played, __ATOMIC_RELAXED);
    }
    if (remaining > 0u && __atomic_load_n(&g_audio_active, __ATOMIC_RELAXED) != 0u) {
        __atomic_add_fetch(&g_underrun_events, 1ULL, __ATOMIC_RELAXED);
        __atomic_add_fetch(&g_underrun_frames, (uint64_t)remaining, __ATOMIC_RELAXED);
    }

    pthread_mutex_lock(&g_cb_mtx);
    deck_audio_progress_cb_t cb = g_progress_cb;
    void *user = g_progress_user;
    pthread_mutex_unlock(&g_cb_mtx);
    if (cb != NULL) {
        cb(total_played, user);
    }
}

static uint64_t audio_monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

#ifndef _WIN32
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

/* Bound PulseAudio connection probe to ~250ms so a hung pipewire-pulse daemon
   cannot block startup or headless tests indefinitely. */
static bool pulse_server_responsive(void) {
    void *lib = dlopen("libpulse.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        return false;
    }

    typedef void *(*pa_ml_new_t)(void);
    typedef void (*pa_ml_free_t)(void *);
    typedef void *(*pa_ml_api_t)(void *);
    typedef int (*pa_ml_prep_t)(void *, int);
    typedef int (*pa_ml_poll_t)(void *);
    typedef int (*pa_ml_disp_t)(void *);
    typedef void *(*pa_ctx_new_t)(void *, const char *);
    typedef void (*pa_ctx_unref_t)(void *);
    typedef int (*pa_ctx_conn_t)(void *, const char *, int, const void *);
    typedef void (*pa_ctx_disc_t)(void *);
    typedef int (*pa_ctx_state_t)(const void *);

    pa_ml_new_t ml_new = NULL;
    pa_ml_free_t ml_free = NULL;
    pa_ml_api_t ml_api = NULL;
    pa_ml_prep_t ml_prep = NULL;
    pa_ml_poll_t ml_poll = NULL;
    pa_ml_disp_t ml_disp = NULL;
    pa_ctx_new_t ctx_new = NULL;
    pa_ctx_unref_t ctx_unref = NULL;
    pa_ctx_conn_t ctx_conn = NULL;
    pa_ctx_disc_t ctx_disc = NULL;
    pa_ctx_state_t ctx_state = NULL;

    void *s;
    s = dlsym(lib, "pa_mainloop_new"); memcpy(&ml_new, &s, sizeof(s));
    s = dlsym(lib, "pa_mainloop_free"); memcpy(&ml_free, &s, sizeof(s));
    s = dlsym(lib, "pa_mainloop_get_api"); memcpy(&ml_api, &s, sizeof(s));
    s = dlsym(lib, "pa_mainloop_prepare"); memcpy(&ml_prep, &s, sizeof(s));
    s = dlsym(lib, "pa_mainloop_poll"); memcpy(&ml_poll, &s, sizeof(s));
    s = dlsym(lib, "pa_mainloop_dispatch"); memcpy(&ml_disp, &s, sizeof(s));
    s = dlsym(lib, "pa_context_new"); memcpy(&ctx_new, &s, sizeof(s));
    s = dlsym(lib, "pa_context_unref"); memcpy(&ctx_unref, &s, sizeof(s));
    s = dlsym(lib, "pa_context_connect"); memcpy(&ctx_conn, &s, sizeof(s));
    s = dlsym(lib, "pa_context_disconnect"); memcpy(&ctx_disc, &s, sizeof(s));
    s = dlsym(lib, "pa_context_get_state"); memcpy(&ctx_state, &s, sizeof(s));

    bool ok = false;
    if (ml_new && ml_free && ml_api && ml_prep && ml_poll && ml_disp &&
        ctx_new && ctx_unref && ctx_conn && ctx_disc && ctx_state) {
        void *ml = ml_new();
        void *api = ml ? ml_api(ml) : NULL;
        void *ctx = api ? ctx_new(api, "RecompDeckProbe") : NULL;
        if (ctx && ctx_conn(ctx, NULL, 2 /* PA_CONTEXT_NOAUTOSPAWN */, NULL) >= 0) {
            uint64_t deadline = audio_monotonic_ms() + 250ULL;
            while (audio_monotonic_ms() < deadline) {
                int st = ctx_state(ctx);
                if (st == 4 /* PA_CONTEXT_READY */) {
                    ok = true;
                    break;
                }
                if (st == 5 /* PA_CONTEXT_FAILED */ || st == 6 /* PA_CONTEXT_TERMINATED */) {
                    break;
                }
                if (ml_prep(ml, 25000) < 0) break;
                if (ml_poll(ml) < 0) break;
                if (ml_disp(ml) < 0) break;
            }
            ctx_disc(ctx);
        }
        if (ctx) ctx_unref(ctx);
        if (ml) ml_free(ml);
    }
    dlclose(lib);
    return ok;
}
#else
static void probe_runtime_dir_for_pulse(void) {}
static bool pulse_server_responsive(void) { return true; }
#endif

static bool init_device_locked(uint32_t lat_ms) {
    ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format = ma_format_s16;
    cfg.playback.channels = DECK_AUDIO_CHANNELS;
    cfg.sampleRate = DECK_AUDIO_SAMPLE_RATE;
    cfg.periodSizeInMilliseconds = (lat_ms >= 40u) ? 20u : 5u;
    cfg.periods = (lat_ms >= 40u) ? 2u : 3u;
    cfg.dataCallback = audio_data_callback;
    cfg.pUserData = NULL;

    if (ma_device_init(&g_ctx, &cfg, &g_dev) != MA_SUCCESS) {
        return false;
    }
    g_dev_ready = true;
    g_active_latency_ms = lat_ms;

    if (ma_device_start(&g_dev) != MA_SUCCESS) {
        ma_device_uninit(&g_dev);
        g_dev_ready = false;
        return false;
    }
    return true;
}

static bool ensure_audio_init_locked(void) {
    uint32_t target_lat = (__atomic_load_n(&g_latency_ms, __ATOMIC_RELAXED) >= 40u) ? 40u : 15u;
    if (g_dev_ready) {
        if (target_lat != g_active_latency_ms) {
            if (ma_device_is_started(&g_dev)) {
                (void)ma_device_stop(&g_dev);
            }
            ma_device_uninit(&g_dev);
            g_dev_ready = false;
            if (!init_device_locked(target_lat)) {
                g_init_failed = true;
                return false;
            }
        }
        return true;
    }
    if (g_init_failed) {
        return false;
    }

    probe_runtime_dir_for_pulse();

#ifdef _WIN32
    const ma_backend backends_full[] = {
        ma_backend_wasapi,
        ma_backend_winmm,
        ma_backend_null,
    };
#else
    const ma_backend backends_full[] = {
        ma_backend_pulseaudio,
        ma_backend_alsa,
        ma_backend_null,
    };
#endif
    const ma_backend backends_fallback[] = {
        ma_backend_null,
    };
    bool pulse_ok = pulse_server_responsive();
    const ma_backend *backends = pulse_ok ? backends_full : backends_fallback;
    size_t backend_cnt = pulse_ok
        ? (sizeof(backends_full) / sizeof(backends_full[0]))
        : (sizeof(backends_fallback) / sizeof(backends_fallback[0]));
    if (ma_context_init(backends, backend_cnt, NULL, &g_ctx) != MA_SUCCESS) {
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

    if (!init_device_locked(target_lat)) {
        ma_pcm_rb_uninit(&g_rb);
        ma_context_uninit(&g_ctx);
        g_rb_ready = false;
        g_ctx_ready = false;
        g_init_failed = true;
        return false;
    }

    const char *bname = ma_get_backend_name(g_ctx.backend);
    snprintf(g_backend_name, sizeof(g_backend_name), "%s", bname ? bname : "unknown");

    __atomic_store_n(&g_frames_played, 0ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&g_underrun_events, 0ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&g_underrun_frames, 0ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&g_audio_active, 0u, __ATOMIC_RELAXED);
    g_last_logged_underrun_events = 0ULL;
    g_last_underrun_log_ms = 0ULL;
    return true;
}

bool deck_audio_out_init(uint32_t sample_rate_hz, uint32_t channels) {
    (void)sample_rate_hz;
    (void)channels;
    pthread_mutex_lock(&g_audio_mtx);
    bool ok = ensure_audio_init_locked();
    pthread_mutex_unlock(&g_audio_mtx);
    return ok;
}

void deck_audio_out_set_latency_ms(uint32_t latency_ms) {
    uint32_t normalized = (latency_ms >= 40u) ? 40u : 15u;
    __atomic_store_n(&g_latency_ms, normalized, __ATOMIC_RELAXED);
}

uint32_t deck_audio_out_get_latency_ms(void) {
    return __atomic_load_n(&g_latency_ms, __ATOMIC_RELAXED);
}

void deck_audio_out_set_event_cb(deck_audio_progress_cb_t cb, void *user) {
    pthread_mutex_lock(&g_cb_mtx);
    g_progress_cb = cb;
    g_progress_user = user;
    pthread_mutex_unlock(&g_cb_mtx);
}

void deck_audio_out_downmix_51_to_stereo(const int16_t *src_6ch, int16_t *dst_2ch, size_t frames) {
    if (!src_6ch || !dst_2ch || frames == 0u) {
        return;
    }
    const float c_gain = 0.70710678f;
    const float lfe_gain = 0.5f;
    for (size_t i = 0u; i < frames; i++) {
        size_t base = i * 6u;
        float fl = (float)src_6ch[base + 0u];
        float fr = (float)src_6ch[base + 1u];
        float fc = (float)src_6ch[base + 2u];
        float lfe = (float)src_6ch[base + 3u];
        float bl = (float)src_6ch[base + 4u];
        float br = (float)src_6ch[base + 5u];
        dst_2ch[i * 2u + 0u] = clamp_s16_f(fl + c_gain * fc + c_gain * bl + lfe_gain * lfe);
        dst_2ch[i * 2u + 1u] = clamp_s16_f(fr + c_gain * fc + c_gain * br + lfe_gain * lfe);
    }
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
    if (written > 0u) {
        __atomic_store_n(&g_audio_active, 1u, __ATOMIC_RELAXED);
    }
    uint64_t ur_ev = __atomic_load_n(&g_underrun_events, __ATOMIC_RELAXED);
    if (ur_ev > g_last_logged_underrun_events) {
        uint64_t now_ms = audio_monotonic_ms();
        if (g_last_underrun_log_ms == 0ULL || (now_ms - g_last_underrun_log_ms) >= 5000ULL ||
            (ur_ev - g_last_logged_underrun_events) >= 200ULL) {
            uint64_t ur_fr = __atomic_load_n(&g_underrun_frames, __ATOMIC_RELAXED);
            uint64_t played = __atomic_load_n(&g_frames_played, __ATOMIC_RELAXED);
            fprintf(stderr,
                    "[deck-audio] ringbuffer underrun: events=%llu frames=%llu played=%llu\n",
                    (unsigned long long)ur_ev, (unsigned long long)ur_fr,
                    (unsigned long long)played);
            g_last_logged_underrun_events = ur_ev;
            g_last_underrun_log_ms = now_ms;
        }
    }
    pthread_mutex_unlock(&g_audio_mtx);
    return written;
}

size_t deck_audio_out_submit_channels(const int16_t *pcm, size_t frames, uint32_t channels) {
    if (!pcm || frames == 0u) {
        return 0u;
    }
    if (channels == 2u) {
        return deck_audio_backend_submit(pcm, frames);
    }
    enum { kChunkFrames = 512u };
    int16_t stereo[kChunkFrames * 2u];
    size_t total_written = 0u;
    size_t offset = 0u;
    while (offset < frames) {
        size_t n = frames - offset;
        if (n > (size_t)kChunkFrames) {
            n = (size_t)kChunkFrames;
        }
        if (channels == 1u) {
            for (size_t i = 0u; i < n; i++) {
                int16_t s = pcm[offset + i];
                stereo[i * 2u + 0u] = s;
                stereo[i * 2u + 1u] = s;
            }
        } else if (channels == 6u) {
            deck_audio_out_downmix_51_to_stereo(pcm + offset * 6u, stereo, n);
        } else {
            return total_written;
        }
        size_t accepted = deck_audio_backend_submit(stereo, n);
        total_written += accepted;
        if (accepted < n) {
            break;
        }
        offset += n;
    }
    return total_written;
}

void deck_audio_out_shutdown(void) {
    pthread_mutex_lock(&g_audio_mtx);
    uint64_t ur_ev = __atomic_load_n(&g_underrun_events, __ATOMIC_RELAXED);
    uint64_t ur_fr = __atomic_load_n(&g_underrun_frames, __ATOMIC_RELAXED);
    uint64_t played = __atomic_load_n(&g_frames_played, __ATOMIC_RELAXED);
    __atomic_store_n(&g_audio_active, 0u, __ATOMIC_RELAXED);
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
    if (ur_ev > 0ULL) {
        fprintf(stderr,
                "[deck-audio] shutdown summary: underrun_events=%llu underrun_frames=%llu played=%llu\n",
                (unsigned long long)ur_ev, (unsigned long long)ur_fr,
                (unsigned long long)played);
    }
    pthread_mutex_unlock(&g_audio_mtx);
}

uint64_t deck_audio_out_frames_played(void) {
    return __atomic_load_n(&g_frames_played, __ATOMIC_RELAXED);
}

uint64_t deck_audio_out_underrun_events(void) {
    return __atomic_load_n(&g_underrun_events, __ATOMIC_RELAXED);
}

uint64_t deck_audio_out_underrun_frames(void) {
    return __atomic_load_n(&g_underrun_frames, __ATOMIC_RELAXED);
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
