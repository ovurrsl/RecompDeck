// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "volk/volk.h"
#include "gpu_edenvk.h"
#include "../deck_hw/deck_kbm_map.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#define EDENVK_SDL_INIT_BASE   0x00002020u /* SDL_INIT_VIDEO | SDL_INIT_GAMEPAD */
#define EDENVK_SDL_INIT_SENSOR 0x00008000u /* SDL_INIT_SENSOR */
#define EDENVK_SDL_SENSOR_ACCEL 1
#define EDENVK_SDL_SENSOR_GYRO  2

static pthread_mutex_t g_edenvk_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_edenvk_input_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_edenvk_gamepad_mtx = PTHREAD_MUTEX_INITIALIZER;
static EdenVkContext *g_active_edenvk_ctx = NULL;

void edenvk_config_init(EdenVkConfig *cfg, uint32_t requested_shader_threads) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    if (requested_shader_threads == 0 || requested_shader_threads > ZEN2_MAX_SHADER_THREADS) {
        cfg->async_shader_threads = ZEN2_MAX_SHADER_THREADS;
    } else {
        cfg->async_shader_threads = requested_shader_threads;
    }
    cfg->drs_locked = true;
    cfg->fsr31_framegen_enabled = false;
    cfg->custom_textures_enabled = true;
    cfg->radv_fault_debug = false;
}

void edenvk_record_frame_budget(
    EdenVkConfig *cfg,
    float cpu_ms,
    float svc_ms,
    float gpu_ms,
    float shader_ms
) {
    if (!cfg) return;
    cfg->budget.cpu_logic_ms = cpu_ms;
    cfg->budget.hle_svc_ms = svc_ms;
    cfg->budget.vulkan_gpu_ms = gpu_ms;
    cfg->budget.shader_compile_ms = shader_ms;
    if (shader_ms > 8.0f) {
        cfg->budget.shader_stutter_over_8ms_count++;
    }
}

static inline uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

uint64_t edenvk_hash_texture64(const void *pixels, size_t byte_len, uint64_t seed) {
    /* XXH64/XXH3-inspired high-throughput 64-bit avalanche hash */
    const uint64_t PRIME1 = 11400714785074694791ULL;
    const uint64_t PRIME2 = 14029467366897019727ULL;
    const uint64_t PRIME3 = 1609587929392839161ULL;
    const uint64_t PRIME5 = 2870177450012600261ULL;

    const uint8_t *p = (const uint8_t *)pixels;
    uint64_t h = seed + PRIME5 + (uint64_t)byte_len;

    size_t i = 0;
    while (i + 8 <= byte_len && p) {
        uint64_t k1;
        memcpy(&k1, p + i, sizeof(k1));
        k1 *= PRIME2;
        k1 = rotl64(k1, 31);
        k1 *= PRIME1;
        h ^= k1;
        h = rotl64(h, 27) * PRIME1 + 0x52dce729ULL;
        i += 8;
    }
    while (i < byte_len && p) {
        h ^= (uint64_t)p[i] * PRIME5;
        h = rotl64(h, 11) * PRIME1;
        i++;
    }

    h ^= h >> 33;
    h *= PRIME2;
    h ^= h >> 29;
    h *= PRIME3;
    h ^= h >> 32;
    return h;
}

int edenvk_guard_unmapped_guest_range(void *addr, size_t length) {
    if (!addr || length == 0) return -1;
    return mprotect(addr, length, PROT_NONE);
}

bool edenvk_trigger_renderdoc_capture(void) {
    /* Non-intrusive probe: only triggers if RenderDoc was attached in Developer Mode 3 */
#ifdef _WIN32
    void *rdoc = dlopen("renderdoc.dll", RTLD_NOW | RTLD_NOLOAD);
#else
    void *rdoc = dlopen("librenderdoc.so", RTLD_NOW | RTLD_NOLOAD);
#endif
    if (!rdoc) return false;
    dlclose(rdoc);
    return true;
}

bool edenvk_probe_vulkan_loader(void) {
    if (volkInitialize() != VK_SUCCESS) return false;
    return vkCreateInstance != NULL;
}

static uint32_t edenvk_select_queue_family(VkPhysicalDevice phys_dev) {
    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &qf_cnt, NULL);
    if (qf_cnt == 0) return 0;
    VkQueueFamilyProperties qprops[32];
    if (qf_cnt > 32u) qf_cnt = 32u;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &qf_cnt, qprops);
    for (uint32_t i = 0; i < qf_cnt; i++) {
        VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if ((qprops[i].queueFlags & want) == want) return i;
    }
    for (uint32_t i = 0; i < qf_cnt; i++) {
        if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) return i;
    }
    return 0;
}

int edenvk_enumerate_vulkan_devices(char *out_first_gpu_name, size_t out_cap) {
    if (out_first_gpu_name && out_cap > 0) out_first_gpu_name[0] = '\0';
    if (volkInitialize() != VK_SUCCESS || !vkCreateInstance) return -1;

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "RecompDeck";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS || inst == VK_NULL_HANDLE) {
        return -1;
    }
    volkLoadInstance(inst);

    int result = -1;
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices && vkGetPhysicalDeviceProperties &&
        vkEnumeratePhysicalDevices(inst, &count, NULL) == VK_SUCCESS) {
        result = (int)count;
        if (count > 0 && out_first_gpu_name && out_cap > 0) {
            VkPhysicalDevice devs[16];
            uint32_t cap = count > 16u ? 16u : count;
            VkResult er = vkEnumeratePhysicalDevices(inst, &cap, devs);
            if ((er == VK_SUCCESS || er == VK_INCOMPLETE) && cap > 0) {
                VkPhysicalDeviceProperties props;
                memset(&props, 0, sizeof(props));
                vkGetPhysicalDeviceProperties(devs[0], &props);
                snprintf(out_first_gpu_name, out_cap, "%s", props.deviceName);
            }
        }
    }

    if (vkDestroyInstance) vkDestroyInstance(inst, NULL);
    return result;
}

typedef int (*pfn_SDL_GetVersion)(void);
typedef bool (*pfn_SDL_Init)(uint32_t flags);
typedef void (*pfn_SDL_Quit)(void);
typedef void *(*pfn_SDL_CreateWindow)(const char *title, int w, int h, uint64_t flags);
typedef void (*pfn_SDL_DestroyWindow)(void *window);
typedef bool (*pfn_SDL_GetWindowSizeInPixels)(void *window, int *w, int *h);
typedef const char * const *(*pfn_SDL_Vulkan_GetInstanceExtensions)(uint32_t *count);
typedef bool (*pfn_SDL_Vulkan_CreateSurface)(void *window, VkInstance instance, const void *allocator, VkSurfaceKHR *surface);
typedef bool (*pfn_SDL_PollEvent)(void *event);
typedef uint32_t *(*pfn_SDL_GetGamepads)(int *count);
typedef void *(*pfn_SDL_OpenGamepad)(uint32_t instance_id);
typedef void (*pfn_SDL_CloseGamepad)(void *gamepad);
typedef uint32_t (*pfn_SDL_GetGamepadID)(void *gamepad);
typedef bool (*pfn_SDL_GetGamepadButton)(void *gamepad, int button);
typedef int16_t (*pfn_SDL_GetGamepadAxis)(void *gamepad, int axis);
typedef bool (*pfn_SDL_RumbleGamepad)(void *gamepad, uint16_t low_freq, uint16_t high_freq, uint32_t duration_ms);
typedef bool (*pfn_SDL_GamepadHasSensor)(void *gamepad, int type);
typedef bool (*pfn_SDL_SetGamepadSensorEnabled)(void *gamepad, int type, bool enabled);
typedef bool (*pfn_SDL_GetGamepadSensorData)(void *gamepad, int type, float *data, int num_values);
typedef const bool *(*pfn_SDL_GetKeyboardState)(int *numkeys);
typedef uint32_t (*pfn_SDL_GetMouseState)(float *x, float *y);
typedef bool (*pfn_SDL_SetWindowRelativeMouseMode)(void *window, bool enabled);
typedef void (*pfn_SDL_free)(void *mem);

typedef struct EdenVkSdlSyms {
    pfn_SDL_Init init;
    pfn_SDL_Quit quit;
    pfn_SDL_CreateWindow create_window;
    pfn_SDL_DestroyWindow destroy_window;
    pfn_SDL_GetWindowSizeInPixels get_window_size_in_pixels;
    pfn_SDL_Vulkan_GetInstanceExtensions vk_get_instance_extensions;
    pfn_SDL_Vulkan_CreateSurface vk_create_surface;
    pfn_SDL_PollEvent poll_event;
    pfn_SDL_GetGamepads get_gamepads;
    pfn_SDL_OpenGamepad open_gamepad;
    pfn_SDL_CloseGamepad close_gamepad;
    pfn_SDL_GetGamepadID get_gamepad_id;
    pfn_SDL_GetGamepadButton get_gamepad_button;
    pfn_SDL_GetGamepadAxis get_gamepad_axis;
    pfn_SDL_RumbleGamepad rumble_gamepad;
    pfn_SDL_GamepadHasSensor gamepad_has_sensor;
    pfn_SDL_SetGamepadSensorEnabled set_gamepad_sensor_enabled;
    pfn_SDL_GetGamepadSensorData get_gamepad_sensor_data;
    pfn_SDL_GetKeyboardState get_keyboard_state;
    pfn_SDL_GetMouseState get_mouse_state;
    pfn_SDL_SetWindowRelativeMouseMode set_window_relative_mouse_mode;
    pfn_SDL_free sdl_free;
} EdenVkSdlSyms;

static void *edenvk_open_sdl3(void) {
#ifdef _WIN32
    const char *env_path = getenv("RECOMPDECK_SDL3_PATH");
    if (env_path && env_path[0] != '\0') {
        void *lib = dlopen(env_path, RTLD_LAZY | RTLD_LOCAL);
        if (lib) return lib;
    }
    return dlopen("SDL3.dll", RTLD_LAZY | RTLD_LOCAL);
#else
    const char *env_path = getenv("RECOMPDECK_SDL3_PATH");
    if (env_path && env_path[0] != '\0') {
        void *lib = dlopen(env_path, RTLD_LAZY | RTLD_LOCAL);
        if (lib) return lib;
    }
    return dlopen("libSDL3.so.0", RTLD_LAZY | RTLD_LOCAL);
#endif
}

static void edenvk_load_sym(void *lib, const char *name, void *out_fn, size_t fn_sz) {
    void *sym = lib ? dlsym(lib, name) : NULL;
    memcpy(out_fn, &sym, fn_sz);
}

static EdenVkSdlSyms *edenvk_ensure_sdl_syms(EdenVkContext *ctx) {
    if (!ctx || !ctx->sdl_lib) return NULL;
    if (ctx->sdl_syms) return (EdenVkSdlSyms *)ctx->sdl_syms;

    EdenVkSdlSyms *s = (EdenVkSdlSyms *)calloc(1u, sizeof(EdenVkSdlSyms));
    if (!s) return NULL;

    edenvk_load_sym(ctx->sdl_lib, "SDL_Init", &s->init, sizeof(s->init));
    edenvk_load_sym(ctx->sdl_lib, "SDL_Quit", &s->quit, sizeof(s->quit));
    edenvk_load_sym(ctx->sdl_lib, "SDL_CreateWindow", &s->create_window, sizeof(s->create_window));
    edenvk_load_sym(ctx->sdl_lib, "SDL_DestroyWindow", &s->destroy_window, sizeof(s->destroy_window));
    edenvk_load_sym(ctx->sdl_lib, "SDL_GetWindowSizeInPixels", &s->get_window_size_in_pixels,
                    sizeof(s->get_window_size_in_pixels));
    edenvk_load_sym(ctx->sdl_lib, "SDL_Vulkan_GetInstanceExtensions", &s->vk_get_instance_extensions,
                    sizeof(s->vk_get_instance_extensions));
    edenvk_load_sym(ctx->sdl_lib, "SDL_Vulkan_CreateSurface", &s->vk_create_surface,
                    sizeof(s->vk_create_surface));
    edenvk_load_sym(ctx->sdl_lib, "SDL_PollEvent", &s->poll_event, sizeof(s->poll_event));
    edenvk_load_sym(ctx->sdl_lib, "SDL_GetGamepads", &s->get_gamepads, sizeof(s->get_gamepads));
    edenvk_load_sym(ctx->sdl_lib, "SDL_OpenGamepad", &s->open_gamepad, sizeof(s->open_gamepad));
    edenvk_load_sym(ctx->sdl_lib, "SDL_CloseGamepad", &s->close_gamepad, sizeof(s->close_gamepad));
    edenvk_load_sym(ctx->sdl_lib, "SDL_GetGamepadID", &s->get_gamepad_id, sizeof(s->get_gamepad_id));
    edenvk_load_sym(ctx->sdl_lib, "SDL_GetGamepadButton", &s->get_gamepad_button,
                    sizeof(s->get_gamepad_button));
    edenvk_load_sym(ctx->sdl_lib, "SDL_GetGamepadAxis", &s->get_gamepad_axis,
                    sizeof(s->get_gamepad_axis));
    edenvk_load_sym(ctx->sdl_lib, "SDL_RumbleGamepad", &s->rumble_gamepad,
                    sizeof(s->rumble_gamepad));
    edenvk_load_sym(ctx->sdl_lib, "SDL_GamepadHasSensor", &s->gamepad_has_sensor,
                    sizeof(s->gamepad_has_sensor));
    edenvk_load_sym(ctx->sdl_lib, "SDL_SetGamepadSensorEnabled", &s->set_gamepad_sensor_enabled,
                    sizeof(s->set_gamepad_sensor_enabled));
    edenvk_load_sym(ctx->sdl_lib, "SDL_GetGamepadSensorData", &s->get_gamepad_sensor_data,
                    sizeof(s->get_gamepad_sensor_data));
    edenvk_load_sym(ctx->sdl_lib, "SDL_GetKeyboardState", &s->get_keyboard_state,
                    sizeof(s->get_keyboard_state));
    edenvk_load_sym(ctx->sdl_lib, "SDL_GetMouseState", &s->get_mouse_state, sizeof(s->get_mouse_state));
    edenvk_load_sym(ctx->sdl_lib, "SDL_SetWindowRelativeMouseMode", &s->set_window_relative_mouse_mode,
                    sizeof(s->set_window_relative_mouse_mode));
    edenvk_load_sym(ctx->sdl_lib, "SDL_free", &s->sdl_free, sizeof(s->sdl_free));

    ctx->sdl_syms = s;
    return s;
}

static uint32_t edenvk_select_present_queue_family(VkPhysicalDevice phys_dev, VkSurfaceKHR surface) {
    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &qf_cnt, NULL);
    if (qf_cnt == 0) return 0;
    VkQueueFamilyProperties qprops[32];
    if (qf_cnt > 32u) qf_cnt = 32u;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &qf_cnt, qprops);

    if (surface != VK_NULL_HANDLE && vkGetPhysicalDeviceSurfaceSupportKHR) {
        for (uint32_t i = 0; i < qf_cnt; i++) {
            VkBool32 supported = VK_FALSE;
            VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
            if ((qprops[i].queueFlags & want) == want &&
                vkGetPhysicalDeviceSurfaceSupportKHR(phys_dev, i, surface, &supported) == VK_SUCCESS &&
                supported == VK_TRUE) {
                return i;
            }
        }
        for (uint32_t i = 0; i < qf_cnt; i++) {
            VkBool32 supported = VK_FALSE;
            if ((qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
                vkGetPhysicalDeviceSurfaceSupportKHR(phys_dev, i, surface, &supported) == VK_SUCCESS &&
                supported == VK_TRUE) {
                return i;
            }
        }
    }
    return edenvk_select_queue_family(phys_dev);
}

static uint32_t edenvk_clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) {
    if (hi < lo) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static VkCompositeAlphaFlagBitsKHR edenvk_choose_composite_alpha(VkCompositeAlphaFlagsKHR supported) {
    static const VkCompositeAlphaFlagBitsKHR prefs[] = {
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
    };
    for (size_t i = 0; i < sizeof(prefs) / sizeof(prefs[0]); i++) {
        if (supported & prefs[i]) return prefs[i];
    }
    return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
}

static VkSurfaceFormatKHR edenvk_choose_surface_format(VkPhysicalDevice phys, VkSurfaceKHR surf) {
    VkSurfaceFormatKHR chosen = {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    if (!vkGetPhysicalDeviceSurfaceFormatsKHR) return chosen;

    uint32_t fmt_cnt = 0;
    if (vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surf, &fmt_cnt, NULL) != VK_SUCCESS || fmt_cnt == 0) {
        return chosen;
    }
    VkSurfaceFormatKHR fmts[64];
    uint32_t cap = fmt_cnt > 64u ? 64u : fmt_cnt;
    VkResult fr = vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surf, &cap, fmts);
    if ((fr != VK_SUCCESS && fr != VK_INCOMPLETE) || cap == 0) return chosen;

    if (cap == 1u && fmts[0].format == VK_FORMAT_UNDEFINED) {
        return chosen;
    }

    static const VkFormat preferred[] = {
        VK_FORMAT_B8G8R8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_B8G8R8A8_SRGB,
        VK_FORMAT_R8G8B8A8_SRGB,
    };
    for (size_t p = 0; p < sizeof(preferred) / sizeof(preferred[0]); p++) {
        for (uint32_t i = 0; i < cap; i++) {
            if (fmts[i].format == preferred[p] &&
                fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                return fmts[i];
            }
        }
    }
    return fmts[0];
}

static VkPresentModeKHR edenvk_choose_present_mode(VkPhysicalDevice phys, VkSurfaceKHR surf) {
    if (!vkGetPhysicalDeviceSurfacePresentModesKHR) return VK_PRESENT_MODE_FIFO_KHR;
    uint32_t pm_cnt = 0;
    if (vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surf, &pm_cnt, NULL) != VK_SUCCESS || pm_cnt == 0) {
        return VK_PRESENT_MODE_FIFO_KHR;
    }
    VkPresentModeKHR modes[16];
    uint32_t cap = pm_cnt > 16u ? 16u : pm_cnt;
    VkResult mr = vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surf, &cap, modes);
    if ((mr != VK_SUCCESS && mr != VK_INCOMPLETE) || cap == 0) return VK_PRESENT_MODE_FIFO_KHR;
    for (uint32_t i = 0; i < cap; i++) {
        if (modes[i] == VK_PRESENT_MODE_FIFO_KHR) return VK_PRESENT_MODE_FIFO_KHR;
    }
    return modes[0];
}

static int edenvk_create_swapchain_locked(EdenVkContext *ctx, int req_width, int req_height) {
    if (!ctx || !ctx->phys_dev || !ctx->device || !ctx->vk_surface ||
        !vkCreateSwapchainKHR || !vkGetSwapchainImagesKHR) {
        return -1;
    }
    VkPhysicalDevice phys = (VkPhysicalDevice)ctx->phys_dev;
    VkDevice dev = (VkDevice)ctx->device;
    VkSurfaceKHR surf = (VkSurfaceKHR)ctx->vk_surface;
    VkSwapchainKHR old_sc = (VkSwapchainKHR)ctx->vk_swapchain;

    if (vkGetPhysicalDeviceSurfaceSupportKHR) {
        VkBool32 supported = VK_FALSE;
        if (vkGetPhysicalDeviceSurfaceSupportKHR(phys, ctx->graphics_queue_family, surf, &supported) != VK_SUCCESS ||
            supported != VK_TRUE) {
            return -1;
        }
    }

    VkSurfaceCapabilitiesKHR caps;
    memset(&caps, 0, sizeof(caps));
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR) {
        if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surf, &caps) != VK_SUCCESS) {
            return -1;
        }
    } else {
        caps.minImageCount = 2u;
        caps.maxImageCount = 8u;
        caps.currentExtent.width = UINT32_MAX;
        caps.currentExtent.height = UINT32_MAX;
        caps.minImageExtent.width = 1u;
        caps.minImageExtent.height = 1u;
        caps.maxImageExtent.width = 8192u;
        caps.maxImageExtent.height = 8192u;
        caps.supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        caps.currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        caps.supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        caps.supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }

    VkExtent2D extent = {0, 0};
    if (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.height != UINT32_MAX) {
        extent = caps.currentExtent;
    } else {
        int px_w = req_width;
        int px_h = req_height;
        if (px_w <= 0 || px_h <= 0) {
            pthread_mutex_lock(&g_edenvk_input_mtx);
            if (px_w <= 0) px_w = (int)ctx->win_w;
            if (px_h <= 0) px_h = (int)ctx->win_h;
            pthread_mutex_unlock(&g_edenvk_input_mtx);
        }
        if (px_w <= 0) px_w = ctx->swapchain_width ? (int)ctx->swapchain_width : 1280;
        if (px_h <= 0) px_h = ctx->swapchain_height ? (int)ctx->swapchain_height : 800;
        extent.width = edenvk_clamp_u32((uint32_t)px_w, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = edenvk_clamp_u32((uint32_t)px_h, caps.minImageExtent.height, caps.maxImageExtent.height);
    }

    if (extent.width == 0u || extent.height == 0u) {
        return -1;
    }

    uint32_t img_count = caps.minImageCount + 1u;
    if (caps.maxImageCount > 0u && img_count > caps.maxImageCount) {
        img_count = caps.maxImageCount;
    }
    if (img_count < caps.minImageCount) {
        img_count = caps.minImageCount;
    }
    if (img_count == 0u) img_count = 2u;

    VkSurfaceFormatKHR fmt = edenvk_choose_surface_format(phys, surf);
    VkPresentModeKHR pmode = edenvk_choose_present_mode(phys, surf);
    VkCompositeAlphaFlagBitsKHR comp_alpha = edenvk_choose_composite_alpha(caps.supportedCompositeAlpha);
    VkSurfaceTransformFlagBitsKHR pre_tx =
        (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
            ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
            : caps.currentTransform;

    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (caps.supportedUsageFlags == 0u || (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }

    VkSwapchainCreateInfoKHR sci = {0};
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = surf;
    sci.minImageCount = img_count;
    sci.imageFormat = fmt.format;
    sci.imageColorSpace = fmt.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1u;
    sci.imageUsage = usage;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = pre_tx;
    sci.compositeAlpha = comp_alpha;
    sci.presentMode = pmode;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = old_sc;

    VkSwapchainKHR new_sc = VK_NULL_HANDLE;
    if (vkCreateSwapchainKHR(dev, &sci, NULL, &new_sc) != VK_SUCCESS || new_sc == VK_NULL_HANDLE) {
        return -1;
    }

    uint32_t actual_cnt = 0;
    if (vkGetSwapchainImagesKHR(dev, new_sc, &actual_cnt, NULL) != VK_SUCCESS || actual_cnt == 0u) {
        vkDestroySwapchainKHR(dev, new_sc, NULL);
        return -1;
    }

    if (old_sc != VK_NULL_HANDLE && vkDestroySwapchainKHR) {
        vkDestroySwapchainKHR(dev, old_sc, NULL);
    }

    ctx->vk_swapchain = (void *)new_sc;
    ctx->swapchain_image_count = actual_cnt;
    ctx->swapchain_width = extent.width;
    ctx->swapchain_height = extent.height;
    ctx->swapchain_format = (uint32_t)fmt.format;
    ctx->swapchain_color_space = (uint32_t)fmt.colorSpace;
    ctx->swapchain_composite_alpha = (uint32_t)comp_alpha;
    ctx->swapchain_present_mode = (uint32_t)pmode;
    pthread_mutex_lock(&g_edenvk_input_mtx);
    ctx->swapchain_resize_needed = 0u;
    pthread_mutex_unlock(&g_edenvk_input_mtx);
    return 0;
}

static void edenvk_cache_window_pixel_size(EdenVkContext *ctx, void *win, int fallback_w, int fallback_h) {
    if (!ctx) return;
    int pw = fallback_w > 0 ? fallback_w : 0;
    int ph = fallback_h > 0 ? fallback_h : 0;
    EdenVkSdlSyms *syms = (EdenVkSdlSyms *)ctx->sdl_syms;
    if (win && syms && syms->get_window_size_in_pixels) {
        int tmp_w = 0;
        int tmp_h = 0;
        if (syms->get_window_size_in_pixels(win, &tmp_w, &tmp_h) && tmp_w > 0 && tmp_h > 0) {
            pw = tmp_w;
            ph = tmp_h;
        }
    }
    pthread_mutex_lock(&g_edenvk_input_mtx);
    ctx->win_w = (pw > 0) ? (uint32_t)pw : 0u;
    ctx->win_h = (ph > 0) ? (uint32_t)ph : 0u;
    pthread_mutex_unlock(&g_edenvk_input_mtx);
}

static VkPhysicalDevice edenvk_pick_physical_device(
    const VkPhysicalDevice *devs,
    uint32_t cap,
    VkSurfaceKHR surf
) {
    VkPhysicalDevice first_ok = VK_NULL_HANDLE;
    for (uint32_t di = 0; di < cap; di++) {
        bool dev_ok = true;
        if (surf != VK_NULL_HANDLE && vkGetPhysicalDeviceSurfaceSupportKHR) {
            dev_ok = false;
            uint32_t qf_cnt = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(devs[di], &qf_cnt, NULL);
            if (qf_cnt > 32u) qf_cnt = 32u;
            for (uint32_t qi = 0; qi < qf_cnt; qi++) {
                VkBool32 sup = VK_FALSE;
                if (vkGetPhysicalDeviceSurfaceSupportKHR(devs[di], qi, surf, &sup) == VK_SUCCESS &&
                    sup == VK_TRUE) {
                    dev_ok = true;
                    break;
                }
            }
        }
        if (!dev_ok) continue;
        if (first_ok == VK_NULL_HANDLE) {
            first_ok = devs[di];
        }
        VkPhysicalDeviceProperties props;
        memset(&props, 0, sizeof(props));
        vkGetPhysicalDeviceProperties(devs[di], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            return devs[di];
        }
    }
    return (first_ok != VK_NULL_HANDLE) ? first_ok : devs[0];
}

bool edenvk_probe_sdl3(char *out_ver, size_t out_cap) {
    if (out_ver && out_cap > 0) out_ver[0] = '\0';
    void *sdl = edenvk_open_sdl3();
    if (!sdl) return false;
    pfn_SDL_GetVersion get_ver = NULL;
    void *s_ver = dlsym(sdl, "SDL_GetVersion");
    void *s_vkext = dlsym(sdl, "SDL_Vulkan_GetInstanceExtensions");
    memcpy(&get_ver, &s_ver, sizeof(get_ver));
    bool ok = (get_ver != NULL && s_vkext != NULL);
    if (ok && out_ver && out_cap > 0) {
        int v = get_ver();
        snprintf(out_ver, out_cap, "%d.%d.%d", v / 1000000, (v / 1000) % 1000, v % 1000);
    }
    dlclose(sdl);
    return ok;
}

static void edenvk_append_host_mem_ext(
    VkPhysicalDevice phys,
    const char **dev_exts,
    uint32_t *dev_ext_count,
    uint32_t max_exts
) {
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    if (!dev_exts || !dev_ext_count || *dev_ext_count >= max_exts) return;
    uint32_t avail_ext_count = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &avail_ext_count, NULL) == VK_SUCCESS &&
        avail_ext_count > 0) {
        if (avail_ext_count > 512) avail_ext_count = 512;
        VkExtensionProperties avail_exts[512];
        if (vkEnumerateDeviceExtensionProperties(phys, NULL, &avail_ext_count, avail_exts) == VK_SUCCESS) {
            for (uint32_t i = 0; i < avail_ext_count; i++) {
                if (strcmp(avail_exts[i].extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                    dev_exts[(*dev_ext_count)++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
                    break;
                }
            }
        }
    }
#else
    (void)phys;
    (void)dev_exts;
    (void)dev_ext_count;
    (void)max_exts;
#endif
}

int edenvk_init_device(EdenVkContext *ctx) {
    if (!ctx) return -1;
    memset(ctx, 0, sizeof(*ctx));
    if (volkInitialize() != VK_SUCCESS || !vkCreateInstance) return -1;

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "RecompDeck";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS || inst == VK_NULL_HANDLE) {
        return -1;
    }
    volkLoadInstance(inst);
    ctx->vk_lib = (void *)(uintptr_t)1;
    ctx->instance = (void *)inst;

    uint32_t total_devs = 0;
    if (!vkEnumeratePhysicalDevices ||
        vkEnumeratePhysicalDevices(inst, &total_devs, NULL) != VK_SUCCESS || total_devs == 0) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    VkPhysicalDevice devs[16];
    uint32_t cap = total_devs > 16u ? 16u : total_devs;
    VkResult er = vkEnumeratePhysicalDevices(inst, &cap, devs);
    if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || cap == 0 || devs[0] == VK_NULL_HANDLE) {
        edenvk_destroy_device(ctx);
        return -1;
    }

    VkPhysicalDevice phys = edenvk_pick_physical_device(devs, cap, VK_NULL_HANDLE);
    ctx->phys_dev = (void *)phys;
    VkPhysicalDeviceProperties props;
    memset(&props, 0, sizeof(props));
    vkGetPhysicalDeviceProperties(phys, &props);
    snprintf(ctx->gpu_name, sizeof(ctx->gpu_name), "%s", props.deviceName);

    uint32_t qf_idx = edenvk_select_queue_family(phys);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf_idx;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char *dev_exts[1] = {NULL};
    uint32_t dev_ext_count = 0;
    edenvk_append_host_mem_ext(phys, dev_exts, &dev_ext_count, 1);

    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = dev_ext_count;
    dci.ppEnabledExtensionNames = dev_ext_count > 0 ? dev_exts : NULL;

    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS || dev == VK_NULL_HANDLE) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    volkLoadDevice(dev);
    ctx->device = (void *)dev;
    ctx->graphics_queue_family = qf_idx;

    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf_idx, 0, &q);
    ctx->graphics_queue = (void *)q;
    if (!ctx->graphics_queue) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    return 0;
}

static bool edenvk_init_sdl_subsystems(EdenVkSdlSyms *syms) {
    if (!syms || !syms->init) return false;
    if (syms->init(EDENVK_SDL_INIT_BASE | EDENVK_SDL_INIT_SENSOR)) {
        return true;
    }
    return syms->init(EDENVK_SDL_INIT_BASE);
}

static uint64_t edenvk_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void edenvk_enable_gamepad_sensors_locked(EdenVkSdlSyms *syms, EdenVkContext *ctx) {
    ctx->has_accel_sensor = false;
    ctx->has_gyro_sensor = false;
    if (!syms || !ctx || !ctx->sdl_gamepad) return;
    if (syms->gamepad_has_sensor && syms->set_gamepad_sensor_enabled) {
        if (syms->gamepad_has_sensor(ctx->sdl_gamepad, EDENVK_SDL_SENSOR_ACCEL)) {
            ctx->has_accel_sensor = syms->set_gamepad_sensor_enabled(
                ctx->sdl_gamepad, EDENVK_SDL_SENSOR_ACCEL, true);
        }
        if (syms->gamepad_has_sensor(ctx->sdl_gamepad, EDENVK_SDL_SENSOR_GYRO)) {
            ctx->has_gyro_sensor = syms->set_gamepad_sensor_enabled(
                ctx->sdl_gamepad, EDENVK_SDL_SENSOR_GYRO, true);
        }
    }
}

void edenvk_convert_sdl_sensor_to_horizon(
    const float sdl_accel_ms2[3],
    const float sdl_gyro_rad_s[3],
    float out_accel_g[3],
    float out_gyro_tps[3]
) {
    static const float k_gravity_ms2 = 9.80665f;
    static const float k_two_pi = 6.28318530718f;
    if (out_accel_g) {
        if (sdl_accel_ms2) {
            out_accel_g[0] = -sdl_accel_ms2[0] / k_gravity_ms2;
            out_accel_g[1] = sdl_accel_ms2[2] / k_gravity_ms2;
            out_accel_g[2] = -sdl_accel_ms2[1] / k_gravity_ms2;
        } else {
            out_accel_g[0] = 0.0f;
            out_accel_g[1] = 0.0f;
            out_accel_g[2] = -1.0f;
        }
    }
    if (out_gyro_tps) {
        if (sdl_gyro_rad_s) {
            out_gyro_tps[0] = sdl_gyro_rad_s[0] / k_two_pi;
            out_gyro_tps[1] = -sdl_gyro_rad_s[2] / k_two_pi;
            out_gyro_tps[2] = sdl_gyro_rad_s[1] / k_two_pi;
        } else {
            out_gyro_tps[0] = 0.0f;
            out_gyro_tps[1] = 0.0f;
            out_gyro_tps[2] = 0.0f;
        }
    }
}

int edenvk_create_window_surface(EdenVkContext *ctx, const char *title, int width, int height) {
    if (!ctx || !ctx->instance || width <= 0 || height <= 0) return -1;
    void *sdl = edenvk_open_sdl3();
    if (!sdl) return -1;

    ctx->sdl_lib = sdl;
    EdenVkSdlSyms *syms = edenvk_ensure_sdl_syms(ctx);
    if (!syms || !syms->init || !syms->create_window || !syms->vk_create_surface ||
        !edenvk_init_sdl_subsystems(syms)) {
        free(ctx->sdl_syms);
        ctx->sdl_syms = NULL;
        ctx->sdl_lib = NULL;
        dlclose(sdl);
        return -1;
    }

    void *win = syms->create_window(title ? title : "RecompDeck", width, height, 0x10000020ULL);
    if (!win) {
        if (syms->quit) syms->quit();
        free(ctx->sdl_syms);
        ctx->sdl_syms = NULL;
        ctx->sdl_lib = NULL;
        dlclose(sdl);
        return -1;
    }

    VkSurfaceKHR surf = VK_NULL_HANDLE;
    if (!syms->vk_create_surface(win, (VkInstance)ctx->instance, NULL, &surf) || surf == VK_NULL_HANDLE) {
        if (syms->destroy_window) syms->destroy_window(win);
        if (syms->quit) syms->quit();
        free(ctx->sdl_syms);
        ctx->sdl_syms = NULL;
        ctx->sdl_lib = NULL;
        dlclose(sdl);
        return -1;
    }

    ctx->sdl_window = win;
    ctx->vk_surface = (void *)surf;
    edenvk_cache_window_pixel_size(ctx, win, width, height);
    return 0;
}

int edenvk_init_windowed_swapchain(EdenVkContext *ctx, const char *title, int width, int height) {
    if (!ctx || width <= 0 || height <= 0) return -1;
    memset(ctx, 0, sizeof(*ctx));

    void *sdl = edenvk_open_sdl3();
    if (!sdl) return -1;

    ctx->sdl_lib = sdl;
    EdenVkSdlSyms *syms = edenvk_ensure_sdl_syms(ctx);
    if (!syms || !syms->init || !syms->create_window || !syms->vk_get_instance_extensions ||
        !syms->vk_create_surface || !edenvk_init_sdl_subsystems(syms)) {
        free(ctx->sdl_syms);
        ctx->sdl_syms = NULL;
        ctx->sdl_lib = NULL;
        dlclose(sdl);
        return -1;
    }

    ctx->sdl_window = syms->create_window(title ? title : "RecompDeck", width, height, 0x10000020ULL);
    if (!ctx->sdl_window) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    edenvk_cache_window_pixel_size(ctx, ctx->sdl_window, width, height);

    uint32_t ext_cnt = 0;
    const char * const *exts = syms->vk_get_instance_extensions(&ext_cnt);
    if (!exts || ext_cnt == 0) {
        edenvk_destroy_device(ctx);
        return -1;
    }

    if (volkInitialize() != VK_SUCCESS || !vkCreateInstance) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    ctx->vk_lib = (void *)(uintptr_t)1;

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "RecompDeck";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = ext_cnt;
    ici.ppEnabledExtensionNames = exts;

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS || inst == VK_NULL_HANDLE) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    volkLoadInstance(inst);
    ctx->instance = (void *)inst;

    VkSurfaceKHR surf = VK_NULL_HANDLE;
    if (!syms->vk_create_surface(ctx->sdl_window, inst, NULL, &surf) || surf == VK_NULL_HANDLE) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    ctx->vk_surface = (void *)surf;

    uint32_t total = 0;
    if (!vkEnumeratePhysicalDevices ||
        vkEnumeratePhysicalDevices(inst, &total, NULL) != VK_SUCCESS || total == 0) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    VkPhysicalDevice devs[16];
    uint32_t cap = total > 16u ? 16u : total;
    VkResult er = vkEnumeratePhysicalDevices(inst, &cap, devs);
    if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || cap == 0 || devs[0] == VK_NULL_HANDLE) {
        edenvk_destroy_device(ctx);
        return -1;
    }

    VkPhysicalDevice phys = edenvk_pick_physical_device(devs, cap, surf);

    ctx->phys_dev = (void *)phys;
    VkPhysicalDeviceProperties props;
    memset(&props, 0, sizeof(props));
    vkGetPhysicalDeviceProperties(phys, &props);
    snprintf(ctx->gpu_name, sizeof(ctx->gpu_name), "%s", props.deviceName);

    uint32_t qf_idx = edenvk_select_present_queue_family(phys, surf);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf_idx;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char *dev_exts[2] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, NULL};
    uint32_t dev_ext_count = 1;
    edenvk_append_host_mem_ext(phys, dev_exts, &dev_ext_count, 2);

    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = dev_ext_count;
    dci.ppEnabledExtensionNames = dev_exts;

    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS || dev == VK_NULL_HANDLE) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    volkLoadDevice(dev);
    ctx->device = (void *)dev;
    ctx->graphics_queue_family = qf_idx;

    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf_idx, 0, &q);
    ctx->graphics_queue = (void *)q;
    if (!ctx->graphics_queue) {
        edenvk_destroy_device(ctx);
        return -1;
    }

    pthread_mutex_lock(&g_edenvk_mtx);
    int sc_rc = edenvk_create_swapchain_locked(ctx, width, height);
    pthread_mutex_unlock(&g_edenvk_mtx);
    if (sc_rc != 0) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    pthread_mutex_lock(&g_edenvk_gamepad_mtx);
    g_active_edenvk_ctx = ctx;
    pthread_mutex_unlock(&g_edenvk_gamepad_mtx);
    return 0;
}

int edenvk_recreate_swapchain(EdenVkContext *ctx, int width, int height) {
    if (!ctx || !ctx->vk_lib || !ctx->instance || !ctx->phys_dev || !ctx->device || !ctx->vk_surface) {
        return -1;
    }
    pthread_mutex_lock(&g_edenvk_mtx);
    VkInstance inst = (VkInstance)ctx->instance;
    VkDevice dev = (VkDevice)ctx->device;
    volkLoadInstanceOnly(inst);
    volkLoadDevice(dev);
    if (vkDeviceWaitIdle) {
        (void)vkDeviceWaitIdle(dev);
    }
    int rc = edenvk_create_swapchain_locked(ctx, width, height);
    pthread_mutex_unlock(&g_edenvk_mtx);
    return rc;
}

int edenvk_present_solid_color(EdenVkContext *ctx, float r, float g, float b) {
    if (!ctx || !ctx->vk_lib || !ctx->instance || !ctx->device || !ctx->graphics_queue || !ctx->vk_swapchain) return -1;
    VkDevice dev = (VkDevice)ctx->device;
    VkQueue queue = (VkQueue)ctx->graphics_queue;

    volkLoadDevice(dev);
    pthread_mutex_lock(&g_edenvk_input_mtx);
    uint32_t resize_needed = ctx->swapchain_resize_needed;
    pthread_mutex_unlock(&g_edenvk_input_mtx);
    if (resize_needed) {
        (void)edenvk_recreate_swapchain(ctx, 0, 0);
    }

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkSemaphore sem_avail = VK_NULL_HANDLE, sem_done = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    VkCommandPoolCreateInfo pci = {0};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = ctx->graphics_queue_family;
    if (vkCreateCommandPool(dev, &pci, NULL, &pool) != VK_SUCCESS) return -1;

    int rc = -1;
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;

    VkSemaphoreCreateInfo sem_ci = {0};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    if (vkAllocateCommandBuffers(dev, &cbai, &cb) != VK_SUCCESS) goto cleanup;
    if (vkCreateSemaphore(dev, &sem_ci, NULL, &sem_avail) != VK_SUCCESS) goto cleanup;
    if (vkCreateSemaphore(dev, &sem_ci, NULL, &sem_done) != VK_SUCCESS) goto cleanup;
    if (vkCreateFence(dev, &fci, NULL, &fence) != VK_SUCCESS) goto cleanup;

    VkSwapchainKHR swapchain = (VkSwapchainKHR)ctx->vk_swapchain;
    uint32_t idx = 0;
    VkResult ar = vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, sem_avail, VK_NULL_HANDLE, &idx);
    if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
        if (edenvk_recreate_swapchain(ctx, 0, 0) != 0) goto cleanup;
        swapchain = (VkSwapchainKHR)ctx->vk_swapchain;
        vkDestroySemaphore(dev, sem_avail, NULL);
        sem_avail = VK_NULL_HANDLE;
        if (vkCreateSemaphore(dev, &sem_ci, NULL, &sem_avail) != VK_SUCCESS) goto cleanup;
        ar = vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, sem_avail, VK_NULL_HANDLE, &idx);
    }

    VkImage imgs[16] = {0};
    uint32_t img_cnt = ctx->swapchain_image_count > 16u ? 16u : ctx->swapchain_image_count;
    VkResult sir = vkGetSwapchainImagesKHR(dev, swapchain, &img_cnt, imgs);
    if ((sir != VK_SUCCESS && sir != VK_INCOMPLETE) || img_cnt == 0) goto cleanup;
    if ((ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) || idx >= img_cnt) goto cleanup;

    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) goto cleanup;

    VkImageSubresourceRange rng = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageMemoryBarrier b1 = {0};
    b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b1.srcAccessMask = 0;
    b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b1.image = imgs[idx];
    b1.subresourceRange = rng;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &b1);

    VkClearColorValue cc;
    cc.float32[0] = r;
    cc.float32[1] = g;
    cc.float32[2] = b;
    cc.float32[3] = 1.0f;
    vkCmdClearColorImage(cb, imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cc, 1, &rng);

    VkImageMemoryBarrier b2 = {0};
    b2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = 0;
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b2.image = imgs[idx];
    b2.subresourceRange = rng;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, NULL, 0, NULL, 1, &b2);

    if (vkEndCommandBuffer(cb) != VK_SUCCESS) goto cleanup;

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &sem_avail;
    si.pWaitDstStageMask = &wait_stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &sem_done;
    if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) goto cleanup;

    VkPresentInfoKHR pi = {0};
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &sem_done;
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain;
    pi.pImageIndices = &idx;
    VkResult pr = vkQueuePresentKHR(queue, &pi);
    (void)vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    (void)vkQueueWaitIdle(queue);
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR || ar == VK_SUBOPTIMAL_KHR) {
        (void)edenvk_recreate_swapchain(ctx, 0, 0);
        rc = 0;
        goto cleanup;
    }
    if (pr != VK_SUCCESS) {
        goto cleanup;
    }
    rc = 0;

cleanup:
    if (fence) vkDestroyFence(dev, fence, NULL);
    if (sem_done) vkDestroySemaphore(dev, sem_done, NULL);
    if (sem_avail) vkDestroySemaphore(dev, sem_avail, NULL);
    if (pool) vkDestroyCommandPool(dev, pool, NULL);
    return rc;
}

static int32_t edenvk_clamp_stick_i32(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32767) return -32767;
    return v;
}

/* Mouse-as-right-stick is opt-in: it captures the pointer (relative mode). */
static bool edenvk_mouse_stick_enabled(void) {
    const char *v = getenv("RECOMPDECK_MOUSE_STICK");
    return v != NULL && v[0] == '1';
}

static float edenvk_mouse_scale(void) {
    const char *v = getenv("RECOMPDECK_MOUSE_SCALE");
    if (v == NULL || v[0] == '\0') return DECK_KBM_DEFAULT_MOUSE_SCALE;
    float f = strtof(v, NULL);
    return (f > 0.0f && f < 100000.0f) ? f : DECK_KBM_DEFAULT_MOUSE_SCALE;
}

static int edenvk_poll_events_unlocked(
    EdenVkContext *ctx,
    uint64_t *out_buttons,
    int32_t *out_lx,
    int32_t *out_ly,
    int32_t *out_rx,
    int32_t *out_ry
) {
    if (!ctx || !ctx->sdl_lib) return 0;
    EdenVkSdlSyms *syms = edenvk_ensure_sdl_syms(ctx);
    if (!syms) return 0;

    int should_quit = 0;
    uint32_t resize_needed = 0u;
    int has_win_size = 0;
    uint32_t win_w = 0u;
    uint32_t win_h = 0u;
    float mouse_dx = 0.0f;
    float mouse_dy = 0.0f;
    const bool mouse_stick = edenvk_mouse_stick_enabled();
    if (syms->poll_event) {
        union { uint64_t align[16]; uint8_t bytes[128]; } ev;
        memset(&ev, 0, sizeof(ev));
        while (syms->poll_event(ev.bytes)) {
            uint32_t ev_type = 0;
            memcpy(&ev_type, ev.bytes, 4);
            if (ev_type == 0x100u) { /* SDL_EVENT_QUIT */
                should_quit = 1;
            } else if (ev_type == 0x206u) {
                /* SDL_EVENT_WINDOW_RESIZED */
                resize_needed = 1u;
            } else if (ev_type == 0x207u) {
                /* SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED */
                int32_t pw = 0;
                int32_t ph = 0;
                memcpy(&pw, ev.bytes + 20, 4);
                memcpy(&ph, ev.bytes + 24, 4);
                win_w = (pw > 0) ? (uint32_t)pw : 0u;
                win_h = (ph > 0) ? (uint32_t)ph : 0u;
                has_win_size = 1;
                resize_needed = 1u;
            } else if (ev_type == 0x400u) {
                /* SDL_EVENT_MOUSE_MOTION: xrel/yrel floats at offsets 36/40 */
                float xrel = 0.0f;
                float yrel = 0.0f;
                memcpy(&xrel, ev.bytes + 36, 4);
                memcpy(&yrel, ev.bytes + 40, 4);
                mouse_dx += xrel;
                mouse_dy += yrel;
            } else if (ev_type == 0x653u && syms->open_gamepad) {
                /* SDL_EVENT_GAMEPAD_ADDED: SDL_JoystickID `which` follows the u64 timestamp */
                uint32_t which = 0;
                memcpy(&which, ev.bytes + 16, 4);
                if (which != 0u) {
                    pthread_mutex_lock(&g_edenvk_gamepad_mtx);
                    if (!ctx->sdl_gamepad) {
                        ctx->sdl_gamepad = syms->open_gamepad(which);
                        if (ctx->sdl_gamepad) {
                            edenvk_enable_gamepad_sensors_locked(syms, ctx);
                        }
                    }
                    pthread_mutex_unlock(&g_edenvk_gamepad_mtx);
                }
            } else if (ev_type == 0x654u) {
                /* SDL_EVENT_GAMEPAD_REMOVED: only drop the pad we are using */
                uint32_t which = 0;
                memcpy(&which, ev.bytes + 16, 4);
                pthread_mutex_lock(&g_edenvk_gamepad_mtx);
                bool is_active = ctx->sdl_gamepad != NULL &&
                                 (!syms->get_gamepad_id || syms->get_gamepad_id(ctx->sdl_gamepad) == which);
                if (is_active) {
                    if (syms->close_gamepad) syms->close_gamepad(ctx->sdl_gamepad);
                    ctx->sdl_gamepad = NULL;
                    ctx->has_accel_sensor = false;
                    ctx->has_gyro_sensor = false;
                }
                pthread_mutex_unlock(&g_edenvk_gamepad_mtx);
            }
        }
    }

    pthread_mutex_lock(&g_edenvk_gamepad_mtx);
    if (!ctx->sdl_gamepad && syms->get_gamepads && syms->open_gamepad) {
        int cnt = 0;
        uint32_t *ids = syms->get_gamepads(&cnt);
        if (ids) {
            if (cnt > 0) {
                ctx->sdl_gamepad = syms->open_gamepad(ids[0]);
                if (ctx->sdl_gamepad) {
                    edenvk_enable_gamepad_sensors_locked(syms, ctx);
                }
            }
            if (syms->sdl_free) syms->sdl_free(ids);
        }
    }
    pthread_mutex_unlock(&g_edenvk_gamepad_mtx);

    uint64_t mask = 0;
    int32_t lx = 0, ly = 0, rx = 0, ry = 0;
    if (ctx->sdl_gamepad) {
        if (syms->get_gamepad_button) {
            /* Map SDL_GamepadButton -> Guest HidNpadButton bits */
            static const struct { int sdl_b; int guest_bit; } map[] = {
                {0, 1}, {1, 0}, {2, 3}, {3, 2},        /* A/B/X/Y */
                {4, 11}, {6, 10}, {7, 4}, {8, 5},      /* Minus/Plus/L3/R3 */
                {9, 6}, {10, 7},                       /* L/R */
                {11, 13}, {12, 15}, {13, 12}, {14, 14} /* DPad U/D/L/R */
            };
            for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); i++) {
                if (syms->get_gamepad_button(ctx->sdl_gamepad, map[i].sdl_b)) {
                    mask |= (1ULL << map[i].guest_bit);
                }
            }
        }
        if (syms->get_gamepad_axis) {
            lx = edenvk_clamp_stick_i32((int32_t)syms->get_gamepad_axis(ctx->sdl_gamepad, 0));
            ly = edenvk_clamp_stick_i32(-(int32_t)syms->get_gamepad_axis(ctx->sdl_gamepad, 1));
            rx = edenvk_clamp_stick_i32((int32_t)syms->get_gamepad_axis(ctx->sdl_gamepad, 2));
            ry = edenvk_clamp_stick_i32(-(int32_t)syms->get_gamepad_axis(ctx->sdl_gamepad, 3));
            /* SDL_GAMEPAD_AXIS_LEFT_TRIGGER (4) -> ZL bit 8, RIGHT_TRIGGER (5) -> ZR bit 9 */
            if (syms->get_gamepad_axis(ctx->sdl_gamepad, 4) > 8192) mask |= (1ULL << 8);
            if (syms->get_gamepad_axis(ctx->sdl_gamepad, 5) > 8192) mask |= (1ULL << 9);
        }
    }

    float accel_g[3] = {0.0f, 0.0f, -1.0f};
    float gyro_tps[3] = {0.0f, 0.0f, 0.0f};
    bool sensor_valid = false;
    pthread_mutex_lock(&g_edenvk_gamepad_mtx);
    if (ctx->sdl_gamepad && syms->get_gamepad_sensor_data &&
        (ctx->has_accel_sensor || ctx->has_gyro_sensor)) {
        float raw_accel[3] = {0.0f, 9.80665f, 0.0f};
        float raw_gyro[3] = {0.0f, 0.0f, 0.0f};
        bool ok_a = ctx->has_accel_sensor &&
                    syms->get_gamepad_sensor_data(ctx->sdl_gamepad, EDENVK_SDL_SENSOR_ACCEL, raw_accel, 3);
        bool ok_g = ctx->has_gyro_sensor &&
                    syms->get_gamepad_sensor_data(ctx->sdl_gamepad, EDENVK_SDL_SENSOR_GYRO, raw_gyro, 3);
        if (ok_a || ok_g) {
            edenvk_convert_sdl_sensor_to_horizon(
                ok_a ? raw_accel : NULL,
                ok_g ? raw_gyro : NULL,
                accel_g,
                gyro_tps
            );
            sensor_valid = true;
        }
    }
    pthread_mutex_unlock(&g_edenvk_gamepad_mtx);
    {
        DeckKbmPad kbm = { mask, lx, ly, rx, ry };
        if (syms->get_keyboard_state) {
            int numkeys = 0;
            const bool *kb = syms->get_keyboard_state(&numkeys);
            deck_kbm_apply_keyboard(kb, numkeys, &kbm);
        }
        if (mouse_stick) {
            if (ctx->sdl_window && syms->set_window_relative_mouse_mode && !ctx->mouse_relative_mode) {
                ctx->mouse_relative_mode = syms->set_window_relative_mouse_mode(ctx->sdl_window, true);
            }
            uint32_t mouse_buttons = syms->get_mouse_state ? syms->get_mouse_state(NULL, NULL) : 0u;
            deck_kbm_apply_mouse(mouse_dx, mouse_dy, mouse_buttons, edenvk_mouse_scale(), &kbm);
        }
        mask = kbm.buttons;
        lx = kbm.lx;
        ly = kbm.ly;
        rx = kbm.rx;
        ry = kbm.ry;
    }
    int changed = 0;
    pthread_mutex_lock(&g_edenvk_input_mtx);
    if (resize_needed) {
        ctx->swapchain_resize_needed = 1u;
    }
    if (has_win_size) {
        ctx->win_w = win_w;
        ctx->win_h = win_h;
    }
    changed = (mask != ctx->last_buttons || lx != ctx->last_lx || ly != ctx->last_ly ||
               rx != ctx->last_rx || ry != ctx->last_ry);
    ctx->last_buttons = mask;
    ctx->last_lx = lx;
    ctx->last_ly = ly;
    ctx->last_rx = rx;
    ctx->last_ry = ry;
    memcpy(ctx->last_accel_g, accel_g, sizeof(accel_g));
    memcpy(ctx->last_gyro_tps, gyro_tps, sizeof(gyro_tps));
    ctx->last_sensor_ns = edenvk_monotonic_ns();
    ctx->last_sensor_valid = sensor_valid;
    pthread_mutex_unlock(&g_edenvk_input_mtx);

    if (out_buttons) *out_buttons = mask;
    if (out_lx) *out_lx = lx;
    if (out_ly) *out_ly = ly;
    if (out_rx) *out_rx = rx;
    if (out_ry) *out_ry = ry;

    if (changed) {
        static int trace_on = -1;
        static uint32_t logged = 0;
        if (trace_on < 0) {
            const char *ev = getenv("RECOMPDECK_GPU_TRACE");
            trace_on = (ev && ev[0] && strcmp(ev, "0") != 0) ? 1 : 0;
        }
        if (trace_on == 1 && logged < 16u) {
            fprintf(stderr, "[HID_TRACE] #%u btns=0x%llx l=(%d,%d) r=(%d,%d)\n",
                    ++logged, (unsigned long long)mask, lx, ly, rx, ry);
            fflush(stderr);
        }
    }
    return should_quit;
}

int edenvk_poll_events(EdenVkContext *ctx) {
    if (!ctx || !ctx->sdl_lib) return 0;
    return edenvk_poll_events_unlocked(ctx, NULL, NULL, NULL, NULL, NULL);
}

int edenvk_get_gamepad_state(
    EdenVkContext *ctx,
    uint64_t *out_buttons,
    int32_t *out_lx,
    int32_t *out_ly,
    int32_t *out_rx,
    int32_t *out_ry
) {
    if (out_buttons) *out_buttons = 0;
    if (out_lx) *out_lx = 0;
    if (out_ly) *out_ly = 0;
    if (out_rx) *out_rx = 0;
    if (out_ry) *out_ry = 0;
    if (!ctx) return -1;

    pthread_mutex_lock(&g_edenvk_input_mtx);
    if (out_buttons) *out_buttons = ctx->last_buttons;
    if (out_lx) *out_lx = ctx->last_lx;
    if (out_ly) *out_ly = ctx->last_ly;
    if (out_rx) *out_rx = ctx->last_rx;
    if (out_ry) *out_ry = ctx->last_ry;
    pthread_mutex_unlock(&g_edenvk_input_mtx);
    return 0;
}

int edenvk_get_sixaxis_state(EdenVkContext *ctx, EdenVkSixAxisSample *out_sample) {
    if (!out_sample) return -1;
    memset(out_sample, 0, sizeof(*out_sample));
    out_sample->accel_g[2] = -1.0f;
    if (!ctx) return -1;

    pthread_mutex_lock(&g_edenvk_input_mtx);
    if (ctx->last_sensor_valid) {
        memcpy(out_sample->gyro_turns_per_sec, ctx->last_gyro_tps, sizeof(out_sample->gyro_turns_per_sec));
        memcpy(out_sample->accel_g, ctx->last_accel_g, sizeof(out_sample->accel_g));
        out_sample->timestamp_ns = ctx->last_sensor_ns;
        out_sample->valid = true;
    } else {
        out_sample->timestamp_ns = ctx->last_sensor_ns;
        out_sample->valid = false;
    }
    pthread_mutex_unlock(&g_edenvk_input_mtx);
    return 0;
}

int edenvk_poll_events_and_gamepad(
    EdenVkContext *ctx,
    uint64_t *out_buttons,
    int32_t *out_lx,
    int32_t *out_ly,
    int32_t *out_rx,
    int32_t *out_ry
) {
    if (out_buttons) *out_buttons = 0;
    if (out_lx) *out_lx = 0;
    if (out_ly) *out_ly = 0;
    if (out_rx) *out_rx = 0;
    if (out_ry) *out_ry = 0;
    if (!ctx || !ctx->sdl_lib) return 0;

    return edenvk_poll_events_unlocked(ctx, out_buttons, out_lx, out_ly, out_rx, out_ry);
}

void edenvk_destroy_device(EdenVkContext *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&g_edenvk_gamepad_mtx);
    if (g_active_edenvk_ctx == ctx) {
        g_active_edenvk_ctx = NULL;
    }
    if (ctx->sdl_lib && ctx->sdl_gamepad) {
        EdenVkSdlSyms *gp_syms = edenvk_ensure_sdl_syms(ctx);
        if (gp_syms && gp_syms->close_gamepad) {
            gp_syms->close_gamepad(ctx->sdl_gamepad);
        }
        ctx->sdl_gamepad = NULL;
    }
    pthread_mutex_unlock(&g_edenvk_gamepad_mtx);
    pthread_mutex_lock(&g_edenvk_mtx);
    if (ctx->vk_lib && ctx->instance) {
        VkInstance inst = (VkInstance)ctx->instance;
        volkLoadInstanceOnly(inst);
        if (ctx->device) {
            VkDevice dev = (VkDevice)ctx->device;
            volkLoadDevice(dev);
            if (vkDeviceWaitIdle) (void)vkDeviceWaitIdle(dev);
            if (ctx->vk_swapchain && vkDestroySwapchainKHR) {
                vkDestroySwapchainKHR(dev, (VkSwapchainKHR)ctx->vk_swapchain, NULL);
            }
            if (vkDestroyDevice) vkDestroyDevice(dev, NULL);
        }
        if (ctx->vk_surface && vkDestroySurfaceKHR) {
            vkDestroySurfaceKHR(inst, (VkSurfaceKHR)ctx->vk_surface, NULL);
        }
        if (vkDestroyInstance) vkDestroyInstance(inst, NULL);
    }
    if (ctx->sdl_lib) {
        EdenVkSdlSyms *syms = edenvk_ensure_sdl_syms(ctx);
        if (ctx->sdl_window && syms && syms->destroy_window) {
            syms->destroy_window(ctx->sdl_window);
        }
        if (syms && syms->quit) {
            syms->quit();
        }
        free(ctx->sdl_syms);
        ctx->sdl_syms = NULL;
        dlclose(ctx->sdl_lib);
    }
    memset(ctx, 0, sizeof(*ctx));
    pthread_mutex_unlock(&g_edenvk_mtx);
}

bool edenvk_rumble_active_gamepad(
    uint16_t low_freq_rumble,
    uint16_t high_freq_rumble,
    uint32_t duration_ms
) {
    bool ok = false;
    pthread_mutex_lock(&g_edenvk_gamepad_mtx);
    EdenVkContext *ctx = g_active_edenvk_ctx;
    if (ctx && ctx->sdl_lib && ctx->sdl_gamepad) {
        EdenVkSdlSyms *syms = (EdenVkSdlSyms *)ctx->sdl_syms;
        if (syms && syms->rumble_gamepad) {
            ok = syms->rumble_gamepad(ctx->sdl_gamepad, low_freq_rumble, high_freq_rumble, duration_ms);
        }
    }
    pthread_mutex_unlock(&g_edenvk_gamepad_mtx);
    return ok;
}
