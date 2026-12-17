// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "volk/volk.h"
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
typedef const char * const *(*pfn_SDL_Vulkan_GetInstanceExtensions)(uint32_t *count);
typedef bool (*pfn_SDL_Vulkan_CreateSurface)(void *window, VkInstance instance, const void *allocator, VkSurfaceKHR *surface);
typedef bool (*pfn_SDL_PollEvent)(void *event);
typedef uint32_t *(*pfn_SDL_GetGamepads)(int *count);
typedef void *(*pfn_SDL_OpenGamepad)(uint32_t instance_id);
typedef void (*pfn_SDL_CloseGamepad)(void *gamepad);
typedef bool (*pfn_SDL_GetGamepadButton)(void *gamepad, int button);
typedef int16_t (*pfn_SDL_GetGamepadAxis)(void *gamepad, int axis);
typedef void (*pfn_SDL_free)(void *mem);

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

    VkPhysicalDevice phys = devs[0];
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

    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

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

    VkSurfaceKHR surf = VK_NULL_HANDLE;
    if (!sdl_vk_surf(win, (VkInstance)ctx->instance, NULL, &surf) || surf == VK_NULL_HANDLE) {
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
    ctx->vk_surface = (void *)surf;
    return 0;
}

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
    if (!sdl_surf(ctx->sdl_window, inst, NULL, &surf) || surf == VK_NULL_HANDLE) {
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

    VkPhysicalDevice phys = devs[0];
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

    const char *dev_exts[1] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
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
    if (!ctx->graphics_queue || !vkCreateSwapchainKHR || !vkGetSwapchainImagesKHR) {
        edenvk_destroy_device(ctx);
        return -1;
    }

    VkSwapchainCreateInfoKHR sci = {0};
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = surf;
    sci.minImageCount = 2;
    sci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sci.imageExtent.width = (uint32_t)width;
    sci.imageExtent.height = (uint32_t)height;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;

    VkSwapchainKHR sc = VK_NULL_HANDLE;
    if (vkCreateSwapchainKHR(dev, &sci, NULL, &sc) != VK_SUCCESS || sc == VK_NULL_HANDLE) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    ctx->vk_swapchain = (void *)sc;
    ctx->swapchain_width = (uint32_t)width;
    ctx->swapchain_height = (uint32_t)height;
    if (vkGetSwapchainImagesKHR(dev, sc, &ctx->swapchain_image_count, NULL) != VK_SUCCESS ||
        ctx->swapchain_image_count == 0) {
        edenvk_destroy_device(ctx);
        return -1;
    }
    return 0;
}

int edenvk_present_solid_color(EdenVkContext *ctx, float r, float g, float b) {
    if (!ctx || !ctx->vk_lib || !ctx->instance || !ctx->device || !ctx->graphics_queue || !ctx->vk_swapchain) return -1;
    VkDevice dev = (VkDevice)ctx->device;
    VkQueue queue = (VkQueue)ctx->graphics_queue;
    VkSwapchainKHR swapchain = (VkSwapchainKHR)ctx->vk_swapchain;

    volkLoadDevice(dev);

    VkImage imgs[8] = {0};
    uint32_t img_cnt = ctx->swapchain_image_count > 8u ? 8u : ctx->swapchain_image_count;
    VkResult sir = vkGetSwapchainImagesKHR(dev, swapchain, &img_cnt, imgs);
    if ((sir != VK_SUCCESS && sir != VK_INCOMPLETE) || img_cnt == 0) return -1;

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

    uint32_t idx = 0;
    VkResult ar = vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, sem_avail, VK_NULL_HANDLE, &idx);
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
    if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) {
        (void)vkQueueWaitIdle(queue);
        goto cleanup;
    }

    (void)vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    (void)vkQueueWaitIdle(queue);
    rc = 0;

cleanup:
    if (fence) vkDestroyFence(dev, fence, NULL);
    if (sem_done) vkDestroySemaphore(dev, sem_done, NULL);
    if (sem_avail) vkDestroySemaphore(dev, sem_avail, NULL);
    if (pool) vkDestroyCommandPool(dev, pool, NULL);
    return rc;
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
    memset(ctx, 0, sizeof(*ctx));
}
