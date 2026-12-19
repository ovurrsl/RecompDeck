// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_GPU_EDENVK_H
#define RECOMPDECK_GPU_EDENVK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 4-thread async shader compilation cap on 8-thread Zen 2 CPU to prevent PipeWire audio crackle */
#define ZEN2_MAX_SHADER_THREADS 4u

typedef struct EdenVkFrameBudget {
    float cpu_logic_ms;
    float hle_svc_ms;
    float vulkan_gpu_ms;
    float shader_compile_ms;
    uint32_t shader_stutter_over_8ms_count;
} EdenVkFrameBudget;

typedef struct EdenVkConfig {
    uint32_t async_shader_threads;
    bool drs_locked;             /* Lock internal Dynamic Resolution Scaling to 100% */
    bool fsr31_framegen_enabled; /* Vulkan FSR 3.1 Frame Generation */
    bool custom_textures_enabled;
    bool radv_fault_debug;       /* Mode 3: VK_EXT_device_fault / RADV_DEBUG=hang */
    EdenVkFrameBudget budget;
} EdenVkConfig;

void edenvk_config_init(EdenVkConfig *cfg, uint32_t requested_shader_threads);
void edenvk_record_frame_budget(
    EdenVkConfig *cfg,
    float cpu_ms,
    float svc_ms,
    float gpu_ms,
    float shader_ms
);

/* Fast 64-bit XXH-style texture hash for custom HD / localization font texture replacement */
uint64_t edenvk_hash_texture64(const void *pixels, size_t byte_len, uint64_t seed);

/* Mode 3: Guard unmapped guest pages via mprotect(PROT_NONE) */
int edenvk_guard_unmapped_guest_range(void *addr, size_t length);

/* Mode 3: 1-click RenderDoc single-frame .rdc capture if librenderdoc.so is loaded */
bool edenvk_trigger_renderdoc_capture(void);

/* Probe libvulkan.so.1 via dlopen (no system Vulkan headers required on SteamOS) */
bool edenvk_probe_vulkan_loader(void);

/* Enumerate Vulkan physical devices via dlopen; returns count (>=0) or -1 on error */
int edenvk_enumerate_vulkan_devices(char *out_first_gpu_name, size_t out_cap);

/* Probe libSDL3.so.0 via dlopen and resolve SDL_GetVersion + SDL_Vulkan_GetInstanceExtensions */
bool edenvk_probe_sdl3(char *out_ver, size_t out_cap);

typedef struct EdenVkContext {
    void *vk_lib;
    void *instance;
    void *phys_dev;
    void *device;
    void *graphics_queue;
    uint32_t graphics_queue_family;
    char gpu_name[256];
    void *sdl_lib;
    void *sdl_window;
    void *sdl_gamepad;
    void *vk_surface;
    void *vk_swapchain;
    uint32_t swapchain_image_count;
    uint32_t swapchain_width;
    uint32_t swapchain_height;
    uint32_t swapchain_format;
    uint32_t swapchain_color_space;
    uint32_t swapchain_composite_alpha;
    uint32_t swapchain_present_mode;
    uint32_t swapchain_resize_needed;
    void *sdl_syms;
    uint64_t last_buttons;
    int32_t last_lx;
    int32_t last_ly;
    int32_t last_rx;
    int32_t last_ry;
    uint32_t win_w;
    uint32_t win_h;
    bool has_gyro_sensor;
    bool has_accel_sensor;
    float last_gyro_tps[3];
    float last_accel_g[3];
    uint64_t last_sensor_ns;
    bool last_sensor_valid;
    bool mouse_relative_mode;
} EdenVkContext;

typedef struct EdenVkSixAxisSample {
    float gyro_turns_per_sec[3];
    float accel_g[3];
    uint64_t timestamp_ns;
    bool valid;
} EdenVkSixAxisSample;

int edenvk_init_device(EdenVkContext *ctx);
int edenvk_create_window_surface(EdenVkContext *ctx, const char *title, int width, int height);
int edenvk_init_windowed_swapchain(EdenVkContext *ctx, const char *title, int width, int height);
int edenvk_recreate_swapchain(EdenVkContext *ctx, int width, int height);
int edenvk_present_solid_color(EdenVkContext *ctx, float r, float g, float b);
int edenvk_poll_events(EdenVkContext *ctx);
int edenvk_get_gamepad_state(
    EdenVkContext *ctx,
    uint64_t *out_buttons,
    int32_t *out_lx,
    int32_t *out_ly,
    int32_t *out_rx,
    int32_t *out_ry
);
void edenvk_convert_sdl_sensor_to_horizon(
    const float sdl_accel_ms2[3],
    const float sdl_gyro_rad_s[3],
    float out_accel_g[3],
    float out_gyro_tps[3]
);
int edenvk_get_sixaxis_state(EdenVkContext *ctx, EdenVkSixAxisSample *out_sample);
int edenvk_poll_events_and_gamepad(
    EdenVkContext *ctx,
    uint64_t *out_buttons,
    int32_t *out_lx,
    int32_t *out_ly,
    int32_t *out_rx,
    int32_t *out_ry
);
void edenvk_destroy_device(EdenVkContext *ctx);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_GPU_EDENVK_H */
