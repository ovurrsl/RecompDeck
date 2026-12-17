// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "gpu_edenvk.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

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
    /* Non-intrusive probe: only triggers if librenderdoc.so was attached in Developer Mode 3 */
    void *rdoc = dlopen("librenderdoc.so", RTLD_NOW | RTLD_NOLOAD);
    if (!rdoc) return false;
    dlclose(rdoc);
    return true;
}

bool edenvk_probe_vulkan_loader(void) {
    void *vk = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!vk) return false;
    void *sym = dlsym(vk, "vkGetInstanceProcAddr");
    dlclose(vk);
    return sym != NULL;
}

typedef void *(*pfn_vkGetInstanceProcAddr)(void *instance, const char *pName);
typedef int (*pfn_vkCreateInstance)(const void *pCreateInfo, const void *pAllocator, void **pInstance);
typedef void (*pfn_vkDestroyInstance)(void *instance, const void *pAllocator);
typedef int (*pfn_vkEnumeratePhysicalDevices)(void *instance, uint32_t *pPhysicalDeviceCount, void **pPhysicalDevices);
typedef void (*pfn_vkGetPhysicalDeviceProperties)(void *physicalDevice, void *pProperties);
typedef const char * const *(*pfn_SDL_Vulkan_GetInstanceExtensions)(uint32_t *count);

typedef struct EdenVkAppInfo {
    uint32_t sType; /* VK_STRUCTURE_TYPE_APPLICATION_INFO = 0 */
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} EdenVkAppInfo;

typedef struct EdenVkInstanceCreateInfo {
    uint32_t sType; /* VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1 */
    const void *pNext;
    uint32_t flags;
    const EdenVkAppInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char * const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char * const *ppEnabledExtensionNames;
} EdenVkInstanceCreateInfo;

int edenvk_enumerate_vulkan_devices(char *out_first_gpu_name, size_t out_cap) {
    if (out_first_gpu_name && out_cap > 0) out_first_gpu_name[0] = '\0';
    void *vk = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!vk) return -1;

    pfn_vkGetInstanceProcAddr get_proc = NULL;
    void *sym = dlsym(vk, "vkGetInstanceProcAddr");
    memcpy(&get_proc, &sym, sizeof(get_proc));
    if (!get_proc) { dlclose(vk); return -1; }

    pfn_vkCreateInstance create_inst = NULL;
    void *s_ci = get_proc(NULL, "vkCreateInstance");
    memcpy(&create_inst, &s_ci, sizeof(create_inst));
    if (!create_inst) { dlclose(vk); return -1; }

    EdenVkAppInfo app = {0};
    app.sType = 0;
    app.pApplicationName = "RecompDeck";
    app.apiVersion = (1U << 22); /* VK_API_VERSION_1_0 */

    EdenVkInstanceCreateInfo ici = {0};
    ici.sType = 1;
    ici.pApplicationInfo = &app;

    void *inst = NULL;
    if (create_inst(&ici, NULL, &inst) != 0 || !inst) {
        dlclose(vk);
        return -1;
    }

    pfn_vkDestroyInstance destroy_inst = NULL;
    pfn_vkEnumeratePhysicalDevices enum_devs = NULL;
    pfn_vkGetPhysicalDeviceProperties get_props = NULL;
    void *s_di = get_proc(inst, "vkDestroyInstance");
    void *s_ed = get_proc(inst, "vkEnumeratePhysicalDevices");
    void *s_gp = get_proc(inst, "vkGetPhysicalDeviceProperties");
    memcpy(&destroy_inst, &s_di, sizeof(destroy_inst));
    memcpy(&enum_devs, &s_ed, sizeof(enum_devs));
    memcpy(&get_props, &s_gp, sizeof(get_props));

    int result = -1;
    if (enum_devs && get_props) {
        uint32_t count = 0;
        if (enum_devs(inst, &count, NULL) == 0) {
            result = (int)count;
            if (count > 0 && out_first_gpu_name && out_cap > 0) {
                void *devs[16];
                uint32_t cap = count > 16U ? 16U : count;
                if (enum_devs(inst, &cap, devs) >= 0 && cap > 0) {
                    uint8_t props[2048];
                    memset(props, 0, sizeof(props));
                    get_props(devs[0], props);
                    /* VkPhysicalDeviceProperties: 5x uint32_t (20 bytes) before char deviceName[256] */
                    size_t copy_len = out_cap - 1;
                    if (copy_len > 255) copy_len = 255;
                    memcpy(out_first_gpu_name, props + 20, copy_len);
                    out_first_gpu_name[copy_len] = '\0';
                }
            }
        }
    }

    if (destroy_inst) destroy_inst(inst, NULL);
    dlclose(vk);
    return result;
}

typedef int (*pfn_SDL_GetVersion)(void);
typedef bool (*pfn_SDL_Init)(uint32_t flags);
typedef void (*pfn_SDL_Quit)(void);
typedef void *(*pfn_SDL_CreateWindow)(const char *title, int w, int h, uint64_t flags);
typedef void (*pfn_SDL_DestroyWindow)(void *window);
typedef bool (*pfn_SDL_Vulkan_CreateSurface)(void *window, void *instance, const void *allocator, void **surface);
typedef void (*pfn_vkDestroySurfaceKHR)(void *instance, void *surface, const void *pAllocator);
typedef int (*pfn_vkCreateDevice)(void *physicalDevice, const void *pCreateInfo, const void *pAllocator, void **pDevice);
typedef void (*pfn_vkDestroyDevice)(void *device, const void *pAllocator);
typedef void (*pfn_vkGetDeviceQueue)(void *device, uint32_t queueFamilyIndex, uint32_t queueIndex, void **pQueue);

typedef struct EdenVkDeviceQueueCreateInfo {
    uint32_t sType; /* VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2 */
    const void *pNext;
    uint32_t flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float *pQueuePriorities;
} EdenVkDeviceQueueCreateInfo;

typedef struct EdenVkDeviceCreateInfo {
    uint32_t sType; /* VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3 */
    const void *pNext;
    uint32_t flags;
    uint32_t queueCreateInfoCount;
    const EdenVkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char * const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char * const *ppEnabledExtensionNames;
    const void *pEnabledFeatures;
} EdenVkDeviceCreateInfo;

bool edenvk_probe_sdl3(char *out_ver, size_t out_cap) {
    if (out_ver && out_cap > 0) out_ver[0] = '\0';
    void *sdl = dlopen("libSDL3.so.0", RTLD_LAZY | RTLD_LOCAL);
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

int edenvk_init_device(EdenVkContext *ctx) {
    if (!ctx) return -1;
    memset(ctx, 0, sizeof(*ctx));
    void *vk = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!vk) return -1;

    pfn_vkGetInstanceProcAddr get_proc = NULL;
    void *sym = dlsym(vk, "vkGetInstanceProcAddr");
    memcpy(&get_proc, &sym, sizeof(get_proc));
    if (!get_proc) { dlclose(vk); return -1; }

    pfn_vkCreateInstance create_inst = NULL;
    void *s_ci = get_proc(NULL, "vkCreateInstance");
    memcpy(&create_inst, &s_ci, sizeof(create_inst));
    if (!create_inst) { dlclose(vk); return -1; }

    EdenVkAppInfo app = {0};
    app.sType = 0;
    app.pApplicationName = "RecompDeck";
    app.apiVersion = (1U << 22);

    EdenVkInstanceCreateInfo ici = {0};
    ici.sType = 1;
    ici.pApplicationInfo = &app;

    void *inst = NULL;
    if (create_inst(&ici, NULL, &inst) != 0 || !inst) {
        dlclose(vk);
        return -1;
    }

    ctx->vk_lib = vk;
    ctx->instance = inst;

    pfn_vkEnumeratePhysicalDevices enum_devs = NULL;
    pfn_vkGetPhysicalDeviceProperties get_props = NULL;
    pfn_vkCreateDevice create_dev = NULL;
    pfn_vkGetDeviceQueue get_queue = NULL;
    void *s_ed = get_proc(inst, "vkEnumeratePhysicalDevices");
    void *s_gp = get_proc(inst, "vkGetPhysicalDeviceProperties");
    void *s_cd = get_proc(inst, "vkCreateDevice");
    void *s_gq = get_proc(inst, "vkGetDeviceQueue");
    memcpy(&enum_devs, &s_ed, sizeof(enum_devs));
    memcpy(&get_props, &s_gp, sizeof(get_props));
    memcpy(&create_dev, &s_cd, sizeof(create_dev));
    memcpy(&get_queue, &s_gq, sizeof(get_queue));

    uint32_t total_devs = 0;
    void *devs[16] = {0};
    if (!enum_devs || !get_props || !create_dev || !get_queue ||
        enum_devs(inst, &total_devs, NULL) != 0 || total_devs == 0) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    uint32_t cap = total_devs > 16U ? 16U : total_devs;
    if (enum_devs(inst, &cap, devs) < 0 || cap == 0 || !devs[0]) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    void *phys = devs[0];
    ctx->phys_dev = phys;
    uint8_t props[2048];
    memset(props, 0, sizeof(props));
    get_props(phys, props);
    memcpy(ctx->gpu_name, props + 20, 255);
    ctx->gpu_name[255] = '\0';

    float prio = 1.0f;
    EdenVkDeviceQueueCreateInfo qci = {0};
    qci.sType = 2;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    EdenVkDeviceCreateInfo dci = {0};
    dci.sType = 3;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    void *dev = NULL;
    if (create_dev(phys, &dci, NULL, &dev) != 0 || !dev) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    ctx->device = dev;
    ctx->graphics_queue_family = 0;
    get_queue(dev, 0, 0, &ctx->graphics_queue);
    if (!ctx->graphics_queue) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    return 0;
}

int edenvk_create_window_surface(EdenVkContext *ctx, const char *title, int width, int height) {
    if (!ctx || !ctx->instance || width <= 0 || height <= 0) return -1;
    void *sdl = dlopen("libSDL3.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!sdl) return -1;

    pfn_SDL_Init sdl_init = NULL;
    pfn_SDL_CreateWindow sdl_create_win = NULL;
    pfn_SDL_Vulkan_CreateSurface sdl_vk_surf = NULL;
    void *s_in = dlsym(sdl, "SDL_Init");
    void *s_cw = dlsym(sdl, "SDL_CreateWindow");
    void *s_vs = dlsym(sdl, "SDL_Vulkan_CreateSurface");
    memcpy(&sdl_init, &s_in, sizeof(sdl_init));
    memcpy(&sdl_create_win, &s_cw, sizeof(sdl_create_win));
    memcpy(&sdl_vk_surf, &s_vs, sizeof(sdl_vk_surf));

    if (!sdl_init || !sdl_create_win || !sdl_vk_surf || !sdl_init(0x00000020u)) {
        dlclose(sdl);
        return -1;
    }

    void *win = sdl_create_win(title ? title : "RecompDeck", width, height, 0x10000000ULL);
    if (!win) {
        pfn_SDL_Quit sdl_quit = NULL;
        void *s_q = dlsym(sdl, "SDL_Quit");
        memcpy(&sdl_quit, &s_q, sizeof(sdl_quit));
        if (sdl_quit) sdl_quit();
        dlclose(sdl);
        return -1;
    }

    void *surf = NULL;
    if (!sdl_vk_surf(win, ctx->instance, NULL, &surf) || !surf) {
        pfn_SDL_DestroyWindow sdl_dw = NULL;
        pfn_SDL_Quit sdl_quit = NULL;
        void *s_dw = dlsym(sdl, "SDL_DestroyWindow");
        void *s_q = dlsym(sdl, "SDL_Quit");
        memcpy(&sdl_dw, &s_dw, sizeof(sdl_dw));
        memcpy(&sdl_quit, &s_q, sizeof(sdl_quit));
        if (sdl_dw) sdl_dw(win);
        if (sdl_quit) sdl_quit();
        dlclose(sdl);
        return -1;
    }

    ctx->sdl_lib = sdl;
    ctx->sdl_window = win;
    ctx->vk_surface = surf;
    return 0;
}

typedef void *(*pfn_vkGetDeviceProcAddr)(void *device, const char *pName);
typedef int (*pfn_vkCreateSwapchainKHR)(void *device, const void *pCreateInfo, const void *pAllocator, void **pSwapchain);
typedef void (*pfn_vkDestroySwapchainKHR)(void *device, void *swapchain, const void *pAllocator);
typedef int (*pfn_vkGetSwapchainImagesKHR)(void *device, void *swapchain, uint32_t *pSwapchainImageCount, void **pSwapchainImages);

typedef struct EdenVkSwapchainCreateInfoKHR {
    uint32_t sType; /* VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR = 1000001000 */
    const void *pNext;
    uint32_t flags;
    void *surface;
    uint32_t minImageCount;
    uint32_t imageFormat;      /* 44 = VK_FORMAT_B8G8R8A8_UNORM */
    uint32_t imageColorSpace;  /* 0 = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR */
    uint32_t extent_w;
    uint32_t extent_h;
    uint32_t imageArrayLayers;
    uint32_t imageUsage;       /* 0x12 = COLOR_ATTACHMENT | TRANSFER_DST */
    uint32_t imageSharingMode; /* 0 = EXCLUSIVE */
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
    uint32_t preTransform;     /* 1 = IDENTITY */
    uint32_t compositeAlpha;   /* 1 = OPAQUE */
    uint32_t presentMode;      /* 2 = FIFO */
    uint32_t clipped;          /* 1 = VK_TRUE */
    void *oldSwapchain;
} EdenVkSwapchainCreateInfoKHR;

int edenvk_init_windowed_swapchain(EdenVkContext *ctx, const char *title, int width, int height) {
    if (!ctx || width <= 0 || height <= 0) return -1;
    memset(ctx, 0, sizeof(*ctx));

    void *sdl = dlopen("libSDL3.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!sdl) return -1;

    pfn_SDL_Init sdl_init = NULL;
    pfn_SDL_CreateWindow sdl_cw = NULL;
    pfn_SDL_Vulkan_GetInstanceExtensions sdl_exts = NULL;
    pfn_SDL_Vulkan_CreateSurface sdl_surf = NULL;
    void *s_in = dlsym(sdl, "SDL_Init");
    void *s_cw = dlsym(sdl, "SDL_CreateWindow");
    void *s_ex = dlsym(sdl, "SDL_Vulkan_GetInstanceExtensions");
    void *s_vs = dlsym(sdl, "SDL_Vulkan_CreateSurface");
    memcpy(&sdl_init, &s_in, sizeof(sdl_init));
    memcpy(&sdl_cw, &s_cw, sizeof(sdl_cw));
    memcpy(&sdl_exts, &s_ex, sizeof(sdl_exts));
    memcpy(&sdl_surf, &s_vs, sizeof(sdl_surf));
    if (!sdl_init || !sdl_cw || !sdl_exts || !sdl_surf || !sdl_init(0x00002020u)) {
        dlclose(sdl);
        return -1;
    }

    ctx->sdl_lib = sdl;
    ctx->sdl_window = sdl_cw(title ? title : "RecompDeck", width, height, 0x10000000ULL);
    if (!ctx->sdl_window) {
        edenvk_destroy_device(ctx);
        return -1;
    }

    uint32_t ext_cnt = 0;
    const char * const *exts = sdl_exts(&ext_cnt);
    if (!exts || ext_cnt == 0) {
        edenvk_destroy_device(ctx);
        return -1;
    }

    void *vk = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!vk) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    ctx->vk_lib = vk;

    pfn_vkGetInstanceProcAddr get_proc = NULL;
    void *sym = dlsym(vk, "vkGetInstanceProcAddr");
    memcpy(&get_proc, &sym, sizeof(get_proc));
    if (!get_proc) { edenvk_destroy_device(ctx); return -1; }

    pfn_vkCreateInstance create_inst = NULL;
    void *s_ci = get_proc(NULL, "vkCreateInstance");
    memcpy(&create_inst, &s_ci, sizeof(create_inst));
    if (!create_inst) { edenvk_destroy_device(ctx); return -1; }

    EdenVkAppInfo app = {0};
    app.sType = 0;
    app.pApplicationName = "RecompDeck";
    app.apiVersion = (1U << 22);

    EdenVkInstanceCreateInfo ici = {0};
    ici.sType = 1;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = ext_cnt;
    ici.ppEnabledExtensionNames = exts;

    if (create_inst(&ici, NULL, &ctx->instance) != 0 || !ctx->instance) {
        edenvk_destroy_device(ctx);
        return -1;
    }

    if (!sdl_surf(ctx->sdl_window, ctx->instance, NULL, &ctx->vk_surface) || !ctx->vk_surface) {
        edenvk_destroy_device(ctx);
        return -1;
    }

    pfn_vkEnumeratePhysicalDevices enum_devs = NULL;
    pfn_vkGetPhysicalDeviceProperties get_props = NULL;
    pfn_vkCreateDevice create_dev = NULL;
    pfn_vkGetDeviceQueue get_queue = NULL;
    pfn_vkGetDeviceProcAddr get_dev_proc = NULL;
    void *s_ed = get_proc(ctx->instance, "vkEnumeratePhysicalDevices");
    void *s_gp = get_proc(ctx->instance, "vkGetPhysicalDeviceProperties");
    void *s_cd = get_proc(ctx->instance, "vkCreateDevice");
    void *s_gq = get_proc(ctx->instance, "vkGetDeviceQueue");
    void *s_gdp = get_proc(ctx->instance, "vkGetDeviceProcAddr");
    memcpy(&enum_devs, &s_ed, sizeof(enum_devs));
    memcpy(&get_props, &s_gp, sizeof(get_props));
    memcpy(&create_dev, &s_cd, sizeof(create_dev));
    memcpy(&get_queue, &s_gq, sizeof(get_queue));
    memcpy(&get_dev_proc, &s_gdp, sizeof(get_dev_proc));

    uint32_t total = 0;
    void *devs[16] = {0};
    if (!enum_devs || !get_props || !create_dev || !get_queue || !get_dev_proc ||
        enum_devs(ctx->instance, &total, NULL) != 0 || total == 0) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    uint32_t cap = total > 16U ? 16U : total;
    if (enum_devs(ctx->instance, &cap, devs) < 0 || cap == 0 || !devs[0]) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    ctx->phys_dev = devs[0];
    uint8_t props[2048];
    memset(props, 0, sizeof(props));
    get_props(ctx->phys_dev, props);
    memcpy(ctx->gpu_name, props + 20, 255);
    ctx->gpu_name[255] = '\0';

    float prio = 1.0f;
    EdenVkDeviceQueueCreateInfo qci = {0};
    qci.sType = 2;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char *dev_exts[1] = {"VK_KHR_swapchain"};
    EdenVkDeviceCreateInfo dci = {0};
    dci.sType = 3;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dev_exts;

    if (create_dev(ctx->phys_dev, &dci, NULL, &ctx->device) != 0 || !ctx->device) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    ctx->graphics_queue_family = 0;
    get_queue(ctx->device, 0, 0, &ctx->graphics_queue);

    pfn_vkCreateSwapchainKHR create_sc = NULL;
    pfn_vkGetSwapchainImagesKHR get_sc_imgs = NULL;
    void *s_csc = get_dev_proc(ctx->device, "vkCreateSwapchainKHR");
    void *s_gsi = get_dev_proc(ctx->device, "vkGetSwapchainImagesKHR");
    memcpy(&create_sc, &s_csc, sizeof(create_sc));
    memcpy(&get_sc_imgs, &s_gsi, sizeof(get_sc_imgs));
    if (!create_sc || !get_sc_imgs) {
        edenvk_destroy_device(ctx);
        return -1;
    }

    EdenVkSwapchainCreateInfoKHR sci = {0};
    sci.sType = 1000001000u;
    sci.surface = ctx->vk_surface;
    sci.minImageCount = 2;
    sci.imageFormat = 44u;
    sci.imageColorSpace = 0u;
    sci.extent_w = (uint32_t)width;
    sci.extent_h = (uint32_t)height;
    sci.imageArrayLayers = 1;
    sci.imageUsage = 0x12u;
    sci.imageSharingMode = 0;
    sci.preTransform = 1;
    sci.compositeAlpha = 1;
    sci.presentMode = 2;
    sci.clipped = 1;

    if (create_sc(ctx->device, &sci, NULL, &ctx->vk_swapchain) != 0 || !ctx->vk_swapchain) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    if (get_sc_imgs(ctx->device, ctx->vk_swapchain, &ctx->swapchain_image_count, NULL) != 0 ||
        ctx->swapchain_image_count == 0) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    return 0;
}

typedef int (*pfn_vkDeviceWaitIdle)(void *device);
typedef int (*pfn_vkCreateCommandPool)(void *device, const void *ci, const void *alloc, void **pool);
typedef void (*pfn_vkDestroyCommandPool)(void *device, void *pool, const void *alloc);
typedef int (*pfn_vkAllocateCommandBuffers)(void *device, const void *ai, void **cbs);
typedef int (*pfn_vkBeginCommandBuffer)(void *cb, const void *bi);
typedef int (*pfn_vkEndCommandBuffer)(void *cb);
typedef void (*pfn_vkCmdPipelineBarrier)(void *cb, uint32_t srcStage, uint32_t dstStage, uint32_t depFlags, uint32_t memCnt, const void *mems, uint32_t bufCnt, const void *bufs, uint32_t imgCnt, const void *imgs);
typedef void (*pfn_vkCmdClearColorImage)(void *cb, void *image, uint32_t layout, const void *color, uint32_t rangeCnt, const void *ranges);
typedef int (*pfn_vkCreateSemaphore)(void *device, const void *ci, const void *alloc, uint64_t *sem);
typedef void (*pfn_vkDestroySemaphore)(void *device, uint64_t sem, const void *alloc);
typedef int (*pfn_vkCreateFence)(void *device, const void *ci, const void *alloc, uint64_t *fence);
typedef void (*pfn_vkDestroyFence)(void *device, uint64_t fence, const void *alloc);
typedef int (*pfn_vkWaitForFences)(void *device, uint32_t cnt, const uint64_t *fences, uint32_t waitAll, uint64_t timeout);
typedef int (*pfn_vkAcquireNextImageKHR)(void *device, void *sc, uint64_t timeout, uint64_t sem, uint64_t fence, uint32_t *idx);
typedef int (*pfn_vkQueueSubmit)(void *queue, uint32_t cnt, const void *submits, uint64_t fence);
typedef int (*pfn_vkQueuePresentKHR)(void *queue, const void *presentInfo);
typedef int (*pfn_vkQueueWaitIdle)(void *queue);

typedef struct EdenVkCmdPoolCI { uint32_t sType; const void *pNext; uint32_t flags; uint32_t queueFamilyIndex; } EdenVkCmdPoolCI;
typedef struct EdenVkCmdBufAI { uint32_t sType; const void *pNext; void *commandPool; uint32_t level; uint32_t commandBufferCount; } EdenVkCmdBufAI;
typedef struct EdenVkCmdBufBI { uint32_t sType; const void *pNext; uint32_t flags; const void *pInheritanceInfo; } EdenVkCmdBufBI;
typedef struct EdenVkSemCI { uint32_t sType; const void *pNext; uint32_t flags; } EdenVkSemCI;
typedef struct EdenVkFenceCI { uint32_t sType; const void *pNext; uint32_t flags; } EdenVkFenceCI;
typedef struct EdenVkSubRange { uint32_t aspectMask; uint32_t baseMipLevel; uint32_t levelCount; uint32_t baseArrayLayer; uint32_t layerCount; } EdenVkSubRange;
typedef struct EdenVkImgBarrier {
    uint32_t sType; const void *pNext; uint32_t srcAccessMask; uint32_t dstAccessMask;
    uint32_t oldLayout; uint32_t newLayout; uint32_t srcQueueFamilyIndex; uint32_t dstQueueFamilyIndex;
    void *image; EdenVkSubRange subresourceRange;
} EdenVkImgBarrier;
typedef struct EdenVkSubmitInfo {
    uint32_t sType; const void *pNext; uint32_t waitSemaphoreCount; const uint64_t *pWaitSemaphores;
    const uint32_t *pWaitDstStageMask; uint32_t commandBufferCount; void * const *pCommandBuffers;
    uint32_t signalSemaphoreCount; const uint64_t *pSignalSemaphores;
} EdenVkSubmitInfo;
typedef struct EdenVkPresentInfoKHR {
    uint32_t sType; const void *pNext; uint32_t waitSemaphoreCount; const uint64_t *pWaitSemaphores;
    uint32_t swapchainCount; void * const *pSwapchains; const uint32_t *pImageIndices; int *pResults;
} EdenVkPresentInfoKHR;

int edenvk_present_solid_color(EdenVkContext *ctx, float r, float g, float b) {
    if (!ctx || !ctx->vk_lib || !ctx->instance || !ctx->device || !ctx->graphics_queue || !ctx->vk_swapchain) return -1;

    pfn_vkGetInstanceProcAddr get_proc = NULL;
    void *sym = dlsym(ctx->vk_lib, "vkGetInstanceProcAddr");
    memcpy(&get_proc, &sym, sizeof(get_proc));
    if (!get_proc) return -1;

    pfn_vkGetDeviceProcAddr get_dp = NULL;
    void *s_dp = get_proc(ctx->instance, "vkGetDeviceProcAddr");
    memcpy(&get_dp, &s_dp, sizeof(get_dp));
    if (!get_dp) return -1;

    #define LOAD_DP(fn, name) fn = NULL; do { void *_s = get_dp(ctx->device, name); memcpy(&fn, &_s, sizeof(fn)); if (!fn) return -1; } while (0)
    pfn_vkGetSwapchainImagesKHR get_sc_imgs; LOAD_DP(get_sc_imgs, "vkGetSwapchainImagesKHR");
    pfn_vkCreateCommandPool create_pool;    LOAD_DP(create_pool, "vkCreateCommandPool");
    pfn_vkDestroyCommandPool destroy_pool;  LOAD_DP(destroy_pool, "vkDestroyCommandPool");
    pfn_vkAllocateCommandBuffers alloc_cbs; LOAD_DP(alloc_cbs, "vkAllocateCommandBuffers");
    pfn_vkBeginCommandBuffer begin_cb;      LOAD_DP(begin_cb, "vkBeginCommandBuffer");
    pfn_vkEndCommandBuffer end_cb;          LOAD_DP(end_cb, "vkEndCommandBuffer");
    pfn_vkCmdPipelineBarrier cmd_bar;       LOAD_DP(cmd_bar, "vkCmdPipelineBarrier");
    pfn_vkCmdClearColorImage cmd_clr;       LOAD_DP(cmd_clr, "vkCmdClearColorImage");
    pfn_vkCreateSemaphore create_sem;       LOAD_DP(create_sem, "vkCreateSemaphore");
    pfn_vkDestroySemaphore destroy_sem;     LOAD_DP(destroy_sem, "vkDestroySemaphore");
    pfn_vkCreateFence create_fen;           LOAD_DP(create_fen, "vkCreateFence");
    pfn_vkDestroyFence destroy_fen;         LOAD_DP(destroy_fen, "vkDestroyFence");
    pfn_vkWaitForFences wait_fen;           LOAD_DP(wait_fen, "vkWaitForFences");
    pfn_vkAcquireNextImageKHR acq_img;      LOAD_DP(acq_img, "vkAcquireNextImageKHR");
    pfn_vkQueueSubmit q_submit;             LOAD_DP(q_submit, "vkQueueSubmit");
    pfn_vkQueuePresentKHR q_present;        LOAD_DP(q_present, "vkQueuePresentKHR");
    pfn_vkQueueWaitIdle q_wait_idle;        LOAD_DP(q_wait_idle, "vkQueueWaitIdle");
    #undef LOAD_DP

    void *imgs[8] = {0};
    uint32_t img_cnt = ctx->swapchain_image_count > 8U ? 8U : ctx->swapchain_image_count;
    if (img_cnt == 0 || get_sc_imgs(ctx->device, ctx->vk_swapchain, &img_cnt, imgs) < 0 || img_cnt == 0) return -1;

    void *pool = NULL, *cb = NULL;
    uint64_t sem_avail = 0, sem_done = 0, fence = 0;
    EdenVkCmdPoolCI pci = {39u, NULL, 0u, ctx->graphics_queue_family};
    if (create_pool(ctx->device, &pci, NULL, &pool) != 0) return -1;

    int rc = -1;
    EdenVkCmdBufAI cbai = {40u, NULL, pool, 0u, 1u};
    EdenVkSemCI sci_s = {9u, NULL, 0u};
    EdenVkFenceCI fci = {8u, NULL, 0u};
    if (alloc_cbs(ctx->device, &cbai, &cb) != 0) goto cleanup;
    if (create_sem(ctx->device, &sci_s, NULL, &sem_avail) != 0) goto cleanup;
    if (create_sem(ctx->device, &sci_s, NULL, &sem_done) != 0) goto cleanup;
    if (create_fen(ctx->device, &fci, NULL, &fence) != 0) goto cleanup;

    uint32_t idx = 0;
    if (acq_img(ctx->device, ctx->vk_swapchain, UINT64_MAX, sem_avail, 0ULL, &idx) < 0 || idx >= img_cnt) goto cleanup;

    EdenVkCmdBufBI bi = {42u, NULL, 1u /* ONE_TIME_SUBMIT */, NULL};
    if (begin_cb(cb, &bi) != 0) goto cleanup;

    EdenVkSubRange rng = {1u /* COLOR */, 0u, 1u, 0u, 1u};
    EdenVkImgBarrier b1 = {45u, NULL, 0u, 0x1000u /* TRANSFER_WRITE */, 0u /* UNDEFINED */, 7u /* TRANSFER_DST */, ~0u, ~0u, imgs[idx], rng};
    cmd_bar(cb, 0x1000u /* TRANSFER */, 0x1000u /* TRANSFER */, 0u, 0u, NULL, 0u, NULL, 1u, &b1);

    float rgba[4] = {r, g, b, 1.0f};
    cmd_clr(cb, imgs[idx], 7u, rgba, 1u, &rng);

    EdenVkImgBarrier b2 = {45u, NULL, 0x1000u, 0u, 7u, 1000001002u /* PRESENT_SRC_KHR */, ~0u, ~0u, imgs[idx], rng};
    cmd_bar(cb, 0x1000u, 0x2000u /* BOTTOM_OF_PIPE */, 0u, 0u, NULL, 0u, NULL, 1u, &b2);

    if (end_cb(cb) != 0) goto cleanup;

    uint32_t wait_stage = 0x1000u; /* TRANSFER */
    EdenVkSubmitInfo si = {4u, NULL, 1u, &sem_avail, &wait_stage, 1u, &cb, 1u, &sem_done};
    if (q_submit(ctx->graphics_queue, 1u, &si, fence) != 0) goto cleanup;

    EdenVkPresentInfoKHR pi = {1000001001u, NULL, 1u, &sem_done, 1u, &ctx->vk_swapchain, &idx, NULL};
    if (q_present(ctx->graphics_queue, &pi) < 0) {
        (void)q_wait_idle(ctx->graphics_queue);
        goto cleanup;
    }

    (void)wait_fen(ctx->device, 1u, &fence, 1u, UINT64_MAX);
    (void)q_wait_idle(ctx->graphics_queue);
    rc = 0;

cleanup:
    if (fence) destroy_fen(ctx->device, fence, NULL);
    if (sem_done) destroy_sem(ctx->device, sem_done, NULL);
    if (sem_avail) destroy_sem(ctx->device, sem_avail, NULL);
    if (pool) destroy_pool(ctx->device, pool, NULL);
    return rc;
}

typedef bool (*pfn_SDL_PollEvent)(void *event);
typedef uint32_t *(*pfn_SDL_GetGamepads)(int *count);
typedef void *(*pfn_SDL_OpenGamepad)(uint32_t instance_id);
typedef void (*pfn_SDL_CloseGamepad)(void *gamepad);
typedef bool (*pfn_SDL_GetGamepadButton)(void *gamepad, int button);
typedef int16_t (*pfn_SDL_GetGamepadAxis)(void *gamepad, int axis);
typedef void (*pfn_SDL_free)(void *mem);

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

    pfn_SDL_PollEvent poll_ev = NULL;
    void *s_pe = dlsym(ctx->sdl_lib, "SDL_PollEvent");
    memcpy(&poll_ev, &s_pe, sizeof(poll_ev));

    int should_quit = 0;
    if (poll_ev) {
        union { uint64_t align[16]; uint8_t bytes[128]; } ev;
        memset(&ev, 0, sizeof(ev));
        while (poll_ev(ev.bytes)) {
            uint32_t ev_type = 0;
            memcpy(&ev_type, ev.bytes, 4);
            if (ev_type == 0x100u) should_quit = 1; /* SDL_EVENT_QUIT */
            if (ev_type == 0x651u && ctx->sdl_gamepad) { /* SDL_EVENT_GAMEPAD_REMOVED */
                pfn_SDL_CloseGamepad sdl_cg = NULL;
                void *s_cg = dlsym(ctx->sdl_lib, "SDL_CloseGamepad");
                memcpy(&sdl_cg, &s_cg, sizeof(sdl_cg));
                if (sdl_cg) sdl_cg(ctx->sdl_gamepad);
                ctx->sdl_gamepad = NULL;
            }
        }
    }

    if (!ctx->sdl_gamepad) {
        pfn_SDL_GetGamepads get_gps = NULL;
        pfn_SDL_OpenGamepad open_gp = NULL;
        pfn_SDL_free sdl_free = NULL;
        void *s_gg = dlsym(ctx->sdl_lib, "SDL_GetGamepads");
        void *s_og = dlsym(ctx->sdl_lib, "SDL_OpenGamepad");
        void *s_fr = dlsym(ctx->sdl_lib, "SDL_free");
        memcpy(&get_gps, &s_gg, sizeof(get_gps));
        memcpy(&open_gp, &s_og, sizeof(open_gp));
        memcpy(&sdl_free, &s_fr, sizeof(sdl_free));
        if (get_gps && open_gp) {
            int cnt = 0;
            uint32_t *ids = get_gps(&cnt);
            if (ids) {
                if (cnt > 0) ctx->sdl_gamepad = open_gp(ids[0]);
                if (sdl_free) sdl_free(ids);
            }
        }
    }

    if (ctx->sdl_gamepad) {
        pfn_SDL_GetGamepadButton get_btn = NULL;
        pfn_SDL_GetGamepadAxis get_ax = NULL;
        void *s_gb = dlsym(ctx->sdl_lib, "SDL_GetGamepadButton");
        void *s_ga = dlsym(ctx->sdl_lib, "SDL_GetGamepadAxis");
        memcpy(&get_btn, &s_gb, sizeof(get_btn));
        memcpy(&get_ax, &s_ga, sizeof(get_ax));
        if (get_btn && out_buttons) {
            /* Map SDL_GamepadButton -> Switch HidNpadButton bits */
            static const struct { int sdl_b; int sw_bit; } map[] = {
                {0, 1}, {1, 0}, {2, 3}, {3, 2},   /* A/B/X/Y */
                {4, 11}, {6, 10}, {7, 4}, {8, 5}, /* Minus/Plus/L3/R3 */
                {9, 6}, {10, 7},                  /* L/R */
                {11, 13}, {12, 15}, {13, 12}, {14, 14} /* DPad U/D/L/R */
            };
            uint64_t mask = 0;
            for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); i++) {
                if (get_btn(ctx->sdl_gamepad, map[i].sdl_b)) mask |= (1ULL << map[i].sw_bit);
            }
            *out_buttons = mask;
        }
        if (get_ax) {
            if (out_lx) *out_lx = (int32_t)get_ax(ctx->sdl_gamepad, 0);
            if (out_ly) *out_ly = -(int32_t)get_ax(ctx->sdl_gamepad, 1);
            if (out_rx) *out_rx = (int32_t)get_ax(ctx->sdl_gamepad, 2);
            if (out_ry) *out_ry = -(int32_t)get_ax(ctx->sdl_gamepad, 3);
        }
    }
    return should_quit;
}

void edenvk_destroy_device(EdenVkContext *ctx) {
    if (!ctx) return;
    if (ctx->vk_lib && ctx->instance) {
        pfn_vkGetInstanceProcAddr get_proc = NULL;
        void *sym = dlsym(ctx->vk_lib, "vkGetInstanceProcAddr");
        memcpy(&get_proc, &sym, sizeof(get_proc));
        if (get_proc) {
            if (ctx->device) {
                pfn_vkGetDeviceProcAddr get_dev_proc = NULL;
                void *s_gdp = get_proc(ctx->instance, "vkGetDeviceProcAddr");
                memcpy(&get_dev_proc, &s_gdp, sizeof(get_dev_proc));
                if (get_dev_proc) {
                    pfn_vkDeviceWaitIdle wait_idle = NULL;
                    void *s_wi = get_dev_proc(ctx->device, "vkDeviceWaitIdle");
                    memcpy(&wait_idle, &s_wi, sizeof(wait_idle));
                    if (wait_idle) (void)wait_idle(ctx->device);
                    if (ctx->vk_swapchain) {
                        pfn_vkDestroySwapchainKHR destroy_sc = NULL;
                        void *s_dsc = get_dev_proc(ctx->device, "vkDestroySwapchainKHR");
                        memcpy(&destroy_sc, &s_dsc, sizeof(destroy_sc));
                        if (destroy_sc) destroy_sc(ctx->device, ctx->vk_swapchain, NULL);
                    }
                }
            }
            if (ctx->device) {
                pfn_vkDestroyDevice destroy_dev = NULL;
                void *s_dd = get_proc(ctx->instance, "vkDestroyDevice");
                memcpy(&destroy_dev, &s_dd, sizeof(destroy_dev));
                if (destroy_dev) destroy_dev(ctx->device, NULL);
            }
            if (ctx->vk_surface) {
                pfn_vkDestroySurfaceKHR destroy_surf = NULL;
                void *s_ds = get_proc(ctx->instance, "vkDestroySurfaceKHR");
                memcpy(&destroy_surf, &s_ds, sizeof(destroy_surf));
                if (destroy_surf) destroy_surf(ctx->instance, ctx->vk_surface, NULL);
            }
            pfn_vkDestroyInstance destroy_inst = NULL;
            void *s_di = get_proc(ctx->instance, "vkDestroyInstance");
            memcpy(&destroy_inst, &s_di, sizeof(destroy_inst));
            if (destroy_inst) destroy_inst(ctx->instance, NULL);
        }
    }
    if (ctx->sdl_lib) {
        if (ctx->sdl_gamepad) {
            pfn_SDL_CloseGamepad sdl_cg = NULL;
            void *s_cg = dlsym(ctx->sdl_lib, "SDL_CloseGamepad");
            memcpy(&sdl_cg, &s_cg, sizeof(sdl_cg));
            if (sdl_cg) sdl_cg(ctx->sdl_gamepad);
        }
        if (ctx->sdl_window) {
            pfn_SDL_DestroyWindow sdl_dw = NULL;
            void *s_dw = dlsym(ctx->sdl_lib, "SDL_DestroyWindow");
            memcpy(&sdl_dw, &s_dw, sizeof(sdl_dw));
            if (sdl_dw) sdl_dw(ctx->sdl_window);
        }
        pfn_SDL_Quit sdl_quit = NULL;
        void *s_q = dlsym(ctx->sdl_lib, "SDL_Quit");
        memcpy(&sdl_quit, &s_q, sizeof(sdl_quit));
        if (sdl_quit) sdl_quit();
        dlclose(ctx->sdl_lib);
    }
    if (ctx->vk_lib) dlclose(ctx->vk_lib);
    memset(ctx, 0, sizeof(*ctx));
}
