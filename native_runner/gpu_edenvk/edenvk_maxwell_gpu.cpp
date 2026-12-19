// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "volk/volk.h"
#include "vk_mem_alloc.h"
#include <sirit/sirit.h>

#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/attribute.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/program_header.h"
#include "shader_recompiler/runtime_info.h"

#include "edenvk_maxwell_gpu.h"
#if defined(__x86_64__) && !defined(_WIN32)
#include <xbyak/xbyak.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr u64 kMaxwellCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;
constexpr u32 kMaxUboSlots = 32u;
constexpr VkDeviceSize kUboSlotSize = 65536ULL;  /* Matches Eden SPIR-V OpTypeArray 65536-byte cbuf block */
constexpr VkDeviceSize kSsboSlotSize = 65536ULL; /* Per-slot staging slice for SSBO descriptors */
constexpr uint64_t kMaxShaderScanBytes = 256ULL * 1024ULL;
constexpr uint32_t kMaxMrtCount = 8u;
constexpr uint32_t kMaxVertexStreams = 16u;
constexpr uint32_t kMaxVertexAttribs = 32u;
constexpr uint32_t kMaxSubchannels = 8u;

std::mutex g_default_gmmu_mtx;
EdenVkGmmuResolveFn g_default_gmmu_fn = nullptr;
void *g_default_gmmu_user_data = nullptr;

constexpr u64 EncodeAld128(u32 dst_reg, u32 byte_offset) noexcept {
    constexpr u32 kRegZ = 255u;
    return (0xEFD8ULL << 48) | (3ULL << 47) | (u64(kRegZ) << 39) |
           (u64(byte_offset & 0x3FFu) << 20) | kPredTrue |
           (u64(kRegZ) << 8) | u64(dst_reg & 0xFFu);
}

constexpr u64 EncodeAst128(u32 byte_offset, u32 src_reg) noexcept {
    constexpr u32 kRegZ = 255u;
    return (0xEFF0ULL << 48) | (3ULL << 47) | (u64(kRegZ) << 39) |
           (u64(byte_offset & 0x3FFu) << 20) | kPredTrue |
           (u64(kRegZ) << 8) | u64(src_reg & 0xFFu);
}

constexpr u64 EncodeIpa(u32 dst_reg, u32 attr_id) noexcept {
    constexpr u32 kRegZ = 255u;
    return (0xE0ULL << 56) | (u64(attr_id & 0xFFu) << 30) | kPredTrue |
           (u64(kRegZ) << 8) | u64(dst_reg & 0xFFu);
}

constexpr u64 EncodeLdc32(u32 dst_reg, u32 cbuf_index, u32 offset) noexcept {
    constexpr u32 kRegZ = 255u;
    return (0xEF90ULL << 48) | (4ULL << 48) | (u64(cbuf_index & 0x1Fu) << 36) | kPredTrue |
           (u64(offset & 0xFFFFu) << 20) | (u64(kRegZ) << 8) | u64(dst_reg & 0xFFu);
}

constexpr u64 EncodeTexs2dRgba(u32 dest_a, u32 dest_b, u32 u_reg, u32 v_reg, u32 cbuf_word_off) noexcept {
    return (0xD850ULL << 48) | (u64(cbuf_word_off & 0x1FFFu) << 36) |
           (u64(dest_b & 0xFFu) << 28) | (u64(v_reg & 0xFFu) << 20) |
           kPredTrue | (u64(u_reg & 0xFFu) << 8) | u64(dest_a & 0xFFu);
}

constexpr u64 EncodeExitUnconditional() noexcept {
    return (0xE300ULL << 48) | kPredTrue | 15ULL; /* FlowTest::T == 15 */
}

uint64_t HashMix64(uint64_t h, const void *data, size_t len) noexcept {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    size_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p + i, 8u);
        h ^= w;
        h *= 1099511628211ULL;
    }
    for (; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct UboSlotMap {
    uint32_t binding = 0;
    uint32_t stage_idx = 0;
    uint32_t cbuf_slot = 0;
    VkShaderStageFlags vk_stage = 0;
    uint32_t used_size = kUboSlotSize;
};

struct SsboSlotMap {
    uint32_t binding = 0;
    uint32_t stage_idx = 0;
    uint32_t cbuf_index = 0;
    uint32_t cbuf_offset = 0;
    bool is_written = false;
    VkShaderStageFlags vk_stage = 0;
};

struct TexBufSlotMap {
    uint32_t binding = 0;
    uint32_t stage_idx = 0;
    uint32_t cbuf_index = 0;
    uint32_t cbuf_offset = 0;
    uint32_t count = 1;
    VkShaderStageFlags vk_stage = 0;
};

struct ImgBufSlotMap {
    uint32_t binding = 0;
    uint32_t stage_idx = 0;
    uint32_t cbuf_index = 0;
    uint32_t cbuf_offset = 0;
    uint32_t count = 1;
    VkShaderStageFlags vk_stage = 0;
};

struct TexSlotMap {
    uint32_t binding = 0;
    uint32_t stage_idx = 0;
    uint32_t cbuf_index = 0;
    uint32_t cbuf_offset = 0;
    uint32_t count = 1;
    VkShaderStageFlags vk_stage = 0;
};

struct ImgSlotMap {
    uint32_t binding = 0;
    uint32_t stage_idx = 0;
    uint32_t cbuf_index = 0;
    uint32_t cbuf_offset = 0;
    uint32_t count = 1;
    VkShaderStageFlags vk_stage = 0;
};

struct CachedPipeline {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule vs_module = VK_NULL_HANDLE;
    VkShaderModule fs_module = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    std::vector<UboSlotMap> ubo_slots;
    std::vector<SsboSlotMap> ssbo_slots;
    std::vector<TexBufSlotMap> texbuf_slots;
    std::vector<ImgBufSlotMap> imgbuf_slots;
    std::vector<TexSlotMap> tex_slots;
    std::vector<ImgSlotMap> img_slots;
    uint32_t vs_words = 0;
    uint32_t fs_words = 0;
    uint32_t vibs_count = 0u;
    uint32_t vattrs_count = 0u;
    uint16_t used_vb_stream_mask = 0u;
};

struct CachedComputePipeline {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule cs_module = VK_NULL_HANDLE;
    Shader::Info info{};
    Shader::Backend::Bindings bindings{};
    std::vector<UboSlotMap> ubo_slots;
    std::vector<SsboSlotMap> ssbo_slots;
    std::vector<TexBufSlotMap> texbuf_slots;
    std::vector<ImgBufSlotMap> imgbuf_slots;
    std::vector<TexSlotMap> tex_slots;
    std::vector<ImgSlotMap> img_slots;
    uint32_t cs_words = 0;
};

struct CachedTexture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint64_t> proxy_layer_seqs;
};

struct DepthCacheKey {
    uint64_t addr = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    VkFormat vk_format = VK_FORMAT_D32_SFLOAT;
    bool operator==(const DepthCacheKey &o) const noexcept = default;
};

struct DepthCacheKeyHash {
    size_t operator()(const DepthCacheKey &k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = HashMix64(h, &k.addr, sizeof(k.addr));
        h = HashMix64(h, &k.width, sizeof(k.width));
        h = HashMix64(h, &k.height, sizeof(k.height));
        h = HashMix64(h, &k.vk_format, sizeof(k.vk_format));
        return static_cast<size_t>(h);
    }
};

struct CachedDepthTarget {
    DepthCacheKey key{};
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool initialized = false;
    uint64_t last_use_seq = 0;
    std::unordered_map<uint64_t, CachedTexture> swizzled_proxies;
};

struct ColorCacheKey {
    uint64_t addr = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    bool operator==(const ColorCacheKey &o) const noexcept = default;
};

struct ColorCacheKeyHash {
    size_t operator()(const ColorCacheKey &k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = HashMix64(h, &k.addr, sizeof(k.addr));
        h = HashMix64(h, &k.width, sizeof(k.width));
        h = HashMix64(h, &k.height, sizeof(k.height));
        h = HashMix64(h, &k.vk_format, sizeof(k.vk_format));
        return static_cast<size_t>(h);
    }
};

struct CachedColorTarget {
    ColorCacheKey key{};
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t maxwell_format = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool initialized = false;
    uint64_t last_use_seq = 0;
    std::unordered_map<uint64_t, CachedTexture> swizzled_proxies;
};

struct RtCacheKey {
    uint64_t addr = 0;
    uint64_t depth_addr = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t format = 0;
    uint32_t mrt_count = 1;
    uint64_t mrt_fmt_hash = 0;
    bool operator==(const RtCacheKey &o) const noexcept = default;
};

struct RtCacheKeyHash {
    size_t operator()(const RtCacheKey &k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = HashMix64(h, &k.addr, sizeof(k.addr));
        h = HashMix64(h, &k.depth_addr, sizeof(k.depth_addr));
        h = HashMix64(h, &k.width, sizeof(k.width));
        h = HashMix64(h, &k.height, sizeof(k.height));
        h = HashMix64(h, &k.format, sizeof(k.format));
        h = HashMix64(h, &k.mrt_count, sizeof(k.mrt_count));
        h = HashMix64(h, &k.mrt_fmt_hash, sizeof(k.mrt_fmt_hash));
        return static_cast<size_t>(h);
    }
};

struct RtAttRef {
    RtCacheKey key{};
    int att_idx = 0;
};

struct RtAttPtr {
    struct CachedRenderTarget *rt = nullptr;
    int att_idx = 0;
};

struct CompScratchBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VmaAllocationInfo info{};
    VkDeviceSize capacity = 0;
    bool host_random = false;
};

struct HostMemChunk {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint64_t size = 0ULL;
    bool failed = false;
};

struct CachedRenderTarget {
    RtCacheKey key{};
    std::array<VkImage, kMaxMrtCount> color_images{};
    std::array<VmaAllocation, kMaxMrtCount> color_allocs{};
    std::array<VkImageView, kMaxMrtCount> color_views{};
    std::array<VkFormat, kMaxMrtCount> color_vk_formats{
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
    };
    std::array<uint64_t, kMaxMrtCount> color_addrs{};
    std::array<ColorCacheKey, kMaxMrtCount> color_keys{};
    std::array<bool, kMaxMrtCount> owns_color{
        true, true, true, true, true, true, true, true,
    };
    VkImage depth_image = VK_NULL_HANDLE;
    VmaAllocation depth_alloc = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    VkFormat depth_vk_format = VK_FORMAT_D32_SFLOAT;
    uint64_t depth_addr = 0;
    bool owns_depth = true;
    DepthCacheKey shared_depth_key{};
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    std::unordered_map<uint64_t, CachedTexture> swizzled_proxies;
    bool initialized = false;
    VkImageLayout color_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout depth_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint64_t last_use_seq = 0;
};

struct Fermi2dState {
    uint32_t dst_format = 0xCFu;
    uint32_t dst_memory_layout = 1u; /* 1=pitch, 0=blocklinear */
    uint32_t dst_block_size = 0;
    uint32_t dst_depth = 1u;
    uint32_t dst_layer = 0;
    uint32_t dst_pitch = 0;
    uint32_t dst_width = 0;
    uint32_t dst_height = 0;
    uint64_t dst_addr = 0;

    uint32_t src_format = 0xCFu;
    uint32_t src_memory_layout = 1u; /* 1=pitch, 0=blocklinear */
    uint32_t src_block_size = 0;
    uint32_t src_depth = 1u;
    uint32_t src_layer = 0;
    uint32_t src_pitch = 0;
    uint32_t src_width = 0;
    uint32_t src_height = 0;
    uint64_t src_addr = 0;

    uint32_t dst_x0 = 0;
    uint32_t dst_y0 = 0;
    uint32_t dst_rect_w = 0;
    uint32_t dst_rect_h = 0;
    uint32_t du_dx_frac = 0;
    uint32_t du_dx_int = 1u;
    uint32_t dv_dy_frac = 0;
    uint32_t dv_dy_int = 1u;
    uint32_t src_x0_frac = 0;
    uint32_t src_x0_int = 0;
    uint32_t src_y0_frac = 0;
    uint32_t src_y0_int = 0;
};

struct ShaderStageState {
    bool enabled = false;
    uint32_t type = 0;
    uint32_t offset = 0;
};

struct CbufBinding {
    bool enabled = false;
    uint64_t addr = 0;
    uint32_t size = 0;
};

struct RenderTargetDesc {
    uint64_t addr = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t format = 0;
    uint32_t tile_mode = 0;
    uint32_t array_mode = 0;
    uint32_t layer_stride = 0;
    uint32_t base_layer = 0;
};

struct BlendTargetState {
    bool enabled = false;
    bool separate_alpha = false;
    uint32_t color_op = 1u;
    uint32_t color_src = 0x4001u;
    uint32_t color_dst = 0x4000u;
    uint32_t alpha_op = 1u;
    uint32_t alpha_src = 0x4001u;
    uint32_t alpha_dst = 0x4000u;
};

struct VertexStreamState {
    bool enabled = false;
    bool is_instanced = false;
    uint32_t stride = 0;
    uint64_t addr = 0;
    uint64_t limit_addr = 0;
    uint32_t divisor = 0;
};

struct ViewportState {
    float scale_x = 0.0f;
    float scale_y = 0.0f;
    float scale_z = 0.5f;
    float translate_x = 0.0f;
    float translate_y = 0.0f;
    float translate_z = 0.5f;
    uint32_t swizzle_y = 2u;
    bool written = false;
};

struct ScissorState {
    bool enable = false;
    uint32_t min_x = 0;
    uint32_t max_x = 0;
    uint32_t min_y = 0;
    uint32_t max_y = 0;
};

struct BatchVbEntry {
    VkDeviceSize vb_off = 0u;
    uint64_t copied_bytes = 0ULL;
};

struct BatchIbKey {
    uint64_t addr = 0ULL;
    uint64_t bytes = 0ULL;
    uint32_t index_format = 0u;
    bool operator==(const BatchIbKey &o) const noexcept = default;
};

struct BatchIbKeyHash {
    size_t operator()(const BatchIbKey &k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = HashMix64(h, &k.addr, sizeof(k.addr));
        h = HashMix64(h, &k.bytes, sizeof(k.bytes));
        h = HashMix64(h, &k.index_format, sizeof(k.index_format));
        return static_cast<size_t>(h);
    }
};

struct BatchIbEntry {
    VkDeviceSize ib_off = 0u;
    uint32_t max_idx = 0u;
    bool has_max_idx = false;
};

struct BatchUboEntry {
    VkDeviceSize ubo_off = 0u;
    uint64_t copied_bytes = 0ULL;
    VkDeviceSize slice_len = 0u;
};

struct BatchStaticTexEntry {
    const CachedTexture *tex = nullptr;
    uint64_t tex_va = 0ULL;
    uint64_t tex_bytes = 0ULL;
};

struct TexL1Entry {
    uint32_t tic_idx = 0u;
    uint32_t tsc_idx = 0u;
    uint64_t gen = 0ULL;
    const CachedTexture *tex = nullptr;
    uint64_t tex_va = 0ULL;
    uint8_t is_rt = 0u;
    uint8_t valid = 0u;
};

struct TexCbufResolved {
    uint64_t addr = 0ULL;
    uint32_t size = 0u;
    uint64_t dma_gen = 0ULL;
    const uint8_t *host_ptr = nullptr;
    bool valid = false;
};

struct ResolvedTexEntry {
    VkSampler sampler = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct ActiveBufSlice {
    uint64_t src_va = 0ULL;
    uint64_t copy_sz = 0ULL;
    VkDeviceSize slice_len = 0u;
};

struct BatchDescL1Entry {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    uint64_t gen = 0ULL;
    uint64_t hash = 0ULL;
    uint32_t arena_off = 0u;
    uint16_t ubo_cnt = 0u;
    uint16_t tex_cnt = 0u;
};

struct BatchShaderHashEntry {
    uint64_t avail = 0ULL;
    uint64_t head_hash = 0ULL;
};

struct BatchPageMask {
    std::array<uint64_t, 64> bits{};
    uint64_t min_va = UINT64_MAX;
    uint64_t max_end = 0ULL;
    bool all_pages = false;

    void Reset() noexcept {
        bits.fill(0ULL);
        min_va = UINT64_MAX;
        max_end = 0ULL;
        all_pages = false;
    }

    void MarkRange(uint64_t va, uint64_t len) noexcept {
        if (len == 0ULL) {
            return;
        }
        const uint64_t end = (va > UINT64_MAX - len) ? UINT64_MAX : (va + len);
        if (va < min_va) {
            min_va = va;
        }
        if (end > max_end) {
            max_end = end;
        }
        if (all_pages) {
            return;
        }
        const uint64_t first_page = va >> 16;
        const uint64_t last_page = (va > UINT64_MAX - (len - 1ULL))
                                       ? (UINT64_MAX >> 16)
                                       : ((va + (len - 1ULL)) >> 16);
        if (last_page - first_page >= 64ULL) {
            all_pages = true;
            return;
        }
        for (uint64_t p = first_page; p <= last_page; p++) {
            const uint32_t slot = static_cast<uint32_t>(p & 4095ULL);
            bits[slot >> 6] |= (1ULL << (slot & 63u));
        }
    }

    bool Overlaps(uint64_t va, uint64_t len) const noexcept {
        if (len == 0ULL || max_end == 0ULL) {
            return false;
        }
        const uint64_t end = (va > UINT64_MAX - len) ? UINT64_MAX : (va + len);
        if (va >= max_end || end <= min_va) {
            return false;
        }
        if (all_pages) {
            return true;
        }
        const uint64_t first_page = va >> 16;
        const uint64_t last_page = (va > UINT64_MAX - (len - 1ULL))
                                       ? (UINT64_MAX >> 16)
                                       : ((va + (len - 1ULL)) >> 16);
        if (last_page - first_page >= 64ULL) {
            return true;
        }
        for (uint64_t p = first_page; p <= last_page; p++) {
            const uint32_t slot = static_cast<uint32_t>(p & 4095ULL);
            if ((bits[slot >> 6] & (1ULL << (slot & 63u))) != 0ULL) {
                return true;
            }
        }
        return false;
    }
};

struct TicDecodedFormat {
    VkFormat vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    Shader::TexturePixelFormat shader_format = Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    uint32_t block_w = 1;
    uint32_t block_h = 1;
    uint32_t block_bytes = 4;
    bool is_integer = false;
    bool compact_d32s8_to_d32 = false;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
};

} // namespace

struct MmeJitCache;
struct MmeJitCacheDeleter {
    void operator()(MmeJitCache *ptr) const noexcept;
};

struct EdenVkMaxwellGpu {
    EdenVkContext *vk_ctx = nullptr;
    uint8_t *guest_base = nullptr;
    uint64_t guest_arena_size = 0;
    EdenVkGuestRangeOkFn range_ok = nullptr;
    EdenVkGmmuResolveFn gmmu_fn = nullptr;
    void *gmmu_user_data = nullptr;

    static constexpr uint32_t kBatchRingSize = 4u;
    struct BatchRingSlot {
        VkCommandPool draw_cmd_pool = VK_NULL_HANDLE;
        VkCommandBuffer draw_cmd_buf = VK_NULL_HANDLE;
        VkDescriptorPool batch_desc_pool = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        bool in_flight = false;

        VkBuffer ssbo_buf = VK_NULL_HANDLE;
        VmaAllocation ssbo_alloc = VK_NULL_HANDLE;
        VmaAllocationInfo ssbo_info{};
        VkDeviceSize ssbo_cap = 0;
        VkBufferView fallback_texbuf_view = VK_NULL_HANDLE;

        VkBuffer vb_buf = VK_NULL_HANDLE;
        VmaAllocation vb_alloc = VK_NULL_HANDLE;
        VmaAllocationInfo vb_info{};
        VkDeviceSize vb_cap = 0;

        VkBuffer ib_buf = VK_NULL_HANDLE;
        VmaAllocation ib_alloc = VK_NULL_HANDLE;
        VmaAllocationInfo ib_info{};
        VkDeviceSize ib_cap = 0;

        VkBuffer ubo_buf = VK_NULL_HANDLE;
        VmaAllocation ubo_alloc = VK_NULL_HANDLE;
        VmaAllocationInfo ubo_info{};
        VkDeviceSize ubo_cap = 0;
    };

    VmaAllocator allocator = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
    VkCommandPool draw_cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer draw_cmd_buf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::array<BatchRingSlot, kBatchRingSize> batch_ring{};
    uint32_t batch_ring_idx = 0u;
    std::unordered_map<uint64_t, std::array<VkRenderPass, 4>> rp_cache;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> extra_desc_pools;
    VkDescriptorPool batch_desc_pool = VK_NULL_HANDLE;
    bool batch_open = false;
    bool batch_rp_open = false;
    RtCacheKey batch_rp_rt_key{};
    uint32_t batch_draw_count = 0u;
    std::vector<uint64_t> batch_written_rt_addrs;

    /* Offscreen color + depth target */
    uint32_t target_w = 0;
    uint32_t target_h = 0;
    uint32_t target_mrt_count = 1;
    bool target_initialized = false;
    std::array<VkImage, kMaxMrtCount> color_images{};
    std::array<VmaAllocation, kMaxMrtCount> color_allocs{};
    std::array<VkImageView, kMaxMrtCount> color_views{};
    VkImage depth_image = VK_NULL_HANDLE;
    VmaAllocation depth_alloc = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;

    /* Fallback resources for SSBO / texel buffer / storage image descriptors */
    VkBuffer ssbo_buf = VK_NULL_HANDLE;
    VmaAllocation ssbo_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo ssbo_info{};
    VkDeviceSize ssbo_cap = 0;
    VkDeviceSize ssbo_cursor = kSsboSlotSize;
    VkBufferView fallback_texbuf_view = VK_NULL_HANDLE;
    VkImage fallback_storage_image = VK_NULL_HANDLE;
    VmaAllocation fallback_storage_alloc = VK_NULL_HANDLE;
    VkImageView fallback_storage_view = VK_NULL_HANDLE;

    /* Host-visible staging buffer (readback / CPU graphic buffer upload) */
    VkBuffer staging_buf = VK_NULL_HANDLE;
    VmaAllocation staging_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo staging_info{};
    VkDeviceSize staging_cap = 0;

    /* Host-visible vertex buffer (shared across streams) */
    VkBuffer vb_buf = VK_NULL_HANDLE;
    VmaAllocation vb_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo vb_info{};
    VkDeviceSize vb_cap = 0;
    VkDeviceSize vb_cursor = 0u;

    /* Host-visible index buffer */
    VkBuffer ib_buf = VK_NULL_HANDLE;
    VmaAllocation ib_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo ib_info{};
    VkDeviceSize ib_cap = 0;
    VkDeviceSize ib_cursor = 0u;

    /* Shared host-visible UBO scratch buffer (ring, first kUboSlotSize bytes permanently zeroed) */
    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VmaAllocation ubo_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo ubo_info{};
    VkDeviceSize ubo_cap = 0;
    VkDeviceSize ubo_cursor = kUboSlotSize;

    /* Reusable scratch vectors for descriptor updates */
    std::vector<VkDescriptorBufferInfo> scratch_buf_infos;
    std::vector<VkDescriptorImageInfo> scratch_img_infos;
    std::vector<VkBufferView> scratch_buf_views;
    std::vector<VkWriteDescriptorSet> scratch_writes;
    std::vector<ResolvedTexEntry> scratch_resolved_texs;
    std::vector<uint8_t> scratch_ib_u8;
    std::vector<uint8_t> scratch_ib_scatter;
    std::vector<ActiveBufSlice> scratch_ssbo_plan;

    /* Per-batch deduplication & fast-path caches */
    static constexpr uint32_t kTexL1Size = 4096u;
    static constexpr uint32_t kTexL1Mask = kTexL1Size - 1u;
    static constexpr uint32_t kBatchDescL1Size = 512u;
    static constexpr uint32_t kBatchDescL1Mask = kBatchDescL1Size - 1u;
    std::array<TexL1Entry, kTexL1Size> tex_l1_cache{};
    uint64_t tex_static_gen = 1ULL;
    uint64_t tex_rt_gen = 1ULL;
    std::array<std::array<TexCbufResolved, 18>, 5> tex_cbuf_cache{};
    std::array<BatchDescL1Entry, kBatchDescL1Size> batch_desc_l1{};
    std::vector<uint64_t> batch_desc_arena;
    uint64_t batch_desc_gen = 1ULL;
    VkPipeline batch_bound_pipe = VK_NULL_HANDLE;
    VkViewport batch_bound_vp{};
    bool batch_vp_valid = false;
    VkRect2D batch_bound_sc{};
    bool batch_sc_valid = false;
    VkBuffer batch_bound_ib = VK_NULL_HANDLE;
    VkDeviceSize batch_bound_ib_off = 0u;
    VkIndexType batch_bound_ib_type = VK_INDEX_TYPE_MAX_ENUM;
    uint64_t last_pipe_key = 0ULL;
    const CachedPipeline *last_pipe = nullptr;
    std::unordered_map<uint64_t, BatchVbEntry> batch_vb_cache;
    std::unordered_map<uint64_t, std::vector<uint64_t>> batch_vb_by_page;
    std::vector<uint64_t> batch_vb_large;
    BatchPageMask batch_vb_page_mask{};
    std::unordered_map<BatchIbKey, BatchIbEntry, BatchIbKeyHash> batch_ib_cache;
    std::unordered_map<uint64_t, std::vector<BatchIbKey>> batch_ib_by_page;
    std::vector<BatchIbKey> batch_ib_large;
    BatchPageMask batch_ib_page_mask{};
    std::unordered_map<uint64_t, BatchUboEntry> batch_ubo_cache;
    std::unordered_map<uint64_t, std::vector<uint64_t>> batch_ubo_by_page;
    BatchPageMask batch_ubo_page_mask{};
    std::unordered_map<uint64_t, BatchUboEntry> batch_ssbo_cache;
    std::unordered_map<uint64_t, std::vector<uint64_t>> batch_ssbo_by_page;
    std::vector<uint64_t> batch_ssbo_large;
    BatchPageMask batch_ssbo_page_mask{};
    uint64_t batch_ring_gen = 1ULL;
    std::unordered_map<uint64_t, BatchStaticTexEntry> batch_static_tex_cache;
    std::unordered_map<uint64_t, std::vector<uint64_t>> batch_static_tex_by_page;
    std::vector<uint64_t> batch_static_tex_large;
    std::unordered_map<uint32_t, std::vector<uint64_t>> batch_static_tex_by_tic;
    std::unordered_map<uint32_t, std::vector<uint64_t>> batch_static_tex_by_tsc;
    BatchPageMask batch_static_tex_page_mask{};
    uint64_t batch_static_tex_tic_base = 0ULL;
    uint32_t batch_static_tex_tic_limit = 0u;
    uint64_t batch_static_tex_tsc_base = 0ULL;
    uint32_t batch_static_tex_tsc_limit = 0u;
    uint32_t batch_static_tex_max_tic_idx = 0u;
    uint32_t batch_static_tex_max_tsc_idx = 0u;
    uint64_t batch_static_tex_tic_buckets = 0ULL;
    uint64_t batch_static_tex_tsc_buckets = 0ULL;
    uint64_t batch_static_tex_dma_gen = 0ULL;
    std::unordered_map<uint64_t, BatchShaderHashEntry> batch_shader_hash_cache;
    std::unordered_map<uint64_t, std::vector<uint64_t>> batch_shader_hash_by_page;
    std::vector<uint64_t> batch_shader_hash_large;
    BatchPageMask batch_shader_hash_page_mask{};
    uint64_t batch_shader_hash_dma_gen = 0ULL;
    bool cb_inline_dirty = true;
    uint64_t cb_inline_dirty_end = 0ULL;
    bool i2m_dirty_range = false;
    std::vector<uint32_t> scratch_pb_words;
    std::unordered_map<uint32_t, bool> rt_fmt_support_cache;
    uint8_t d16_depth_support = 0u; /* 0=unknown, 1=no, 2=yes */

    /* Upload texture for software/VI GraphicBuffer presentation fallback */
    VkImage present_upload_img = VK_NULL_HANDLE;
    VmaAllocation present_upload_alloc = VK_NULL_HANDLE;
    uint32_t present_upload_w = 0;
    uint32_t present_upload_h = 0;
    int32_t present_crop[4]{0, 0, 0, 0};

    std::unordered_map<uint64_t, CachedPipeline> pipeline_cache;
    std::unordered_map<uint64_t, CachedComputePipeline> compute_pipeline_cache;
    VkPipelineCache vk_pipeline_cache = VK_NULL_HANDLE;
    std::string vk_pipeline_cache_path;
    size_t vk_pipeline_cache_flushed_count = 0u;
    std::chrono::steady_clock::time_point vk_pipeline_cache_last_flush{};
    std::unordered_map<uint64_t, CachedTexture> texture_cache;
    std::unordered_map<RtCacheKey, CachedRenderTarget, RtCacheKeyHash> rt_cache;
    std::unordered_map<uint64_t, RtCacheKey> rt_va_to_cache_key;
    std::unordered_map<uint64_t, RtCacheKey> rt_cpu_va_to_cache_key;
    std::unordered_map<uint64_t, RtAttRef> rt_att_va_map;
    std::unordered_map<uint64_t, RtAttRef> rt_att_cpu_va_map;
    std::unordered_map<uint64_t, std::vector<RtAttPtr>> rt_att_ptrs_by_va;
    std::unordered_map<uint64_t, std::vector<RtAttPtr>> rt_att_ptrs_by_cpu_va;
    RtCacheKey active_rt_key{};
    bool has_active_rt = false;
    bool rt_state_clean = false;
    CachedRenderTarget *active_rt_ptr = nullptr;
    uint32_t active_rt_mrt_count = 0u;
    bool active_rt_depth_only = false;
    std::unordered_map<DepthCacheKey, CachedDepthTarget, DepthCacheKeyHash> depth_cache;
    std::unordered_map<uint64_t, DepthCacheKey> depth_va_to_key;
    std::unordered_map<uint64_t, DepthCacheKey> depth_cpu_va_to_key;
    DepthCacheKey active_depth_key{};
    bool has_active_depth = false;
    std::unordered_map<ColorCacheKey, CachedColorTarget, ColorCacheKeyHash> color_cache;
    std::unordered_map<uint64_t, ColorCacheKey> color_va_to_key;
    std::unordered_map<uint64_t, ColorCacheKey> color_cpu_va_to_key;
    std::unordered_map<uint64_t, std::vector<CachedColorTarget *>> color_ptrs_by_va;
    std::unordered_map<uint64_t, std::vector<CachedColorTarget *>> color_ptrs_by_cpu_va;
    std::vector<CompScratchBuf> comp_ubo_pool;
    std::vector<CompScratchBuf> comp_ssbo_pool;
    VkDescriptorPool comp_desc_pool = VK_NULL_HANDLE;
    uint32_t comp_desc_cap = 0u;
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    PFN_vkGetMemoryHostPointerPropertiesEXT fn_get_host_mem_props = nullptr;
#endif
    bool zero_copy_enabled = false;
    bool in_invalidate_flush = false;
    VkDeviceSize min_ubo_align = 256ULL;
    VkDeviceSize min_host_import_align = 4096ULL;
    std::unordered_map<uint64_t, HostMemChunk> host_mem_chunks;
    struct HostChunkL1Entry {
        uint64_t chunk_base = ~0ULL;
        HostMemChunk *ptr = nullptr;
    };
    std::array<HostChunkL1Entry, 64> host_chunk_l1{};
    uint64_t zc_last_chunk_base = ~0ULL;
    VkBuffer zc_last_chunk_buf = VK_NULL_HANDLE;
    struct ZcMarkL1Entry {
        uint64_t page = ~0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
    };
    std::array<ZcMarkL1Entry, 64> zc_mark_l1{};
    std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, uint64_t>>> host_zc_used_by_page;
    std::vector<std::pair<uint64_t, uint64_t>> host_zc_used_large;
    uint64_t zc_last_mark_va = 0ULL;
    uint64_t zc_last_mark_len = 0ULL;
    uint64_t zc_used_min_va = ~0ULL;
    uint64_t zc_used_max_end = 0ULL;
    uint64_t zc_hot_pages[64]{};
    uint32_t zc_hot_page_count = 0u;
    uint64_t zc_flushes = 0ULL;
    uint64_t zc_hits = 0ULL;
    uint64_t zc_miss_align = 0ULL;
    uint64_t zc_miss_cross = 0ULL;
    uint64_t zc_miss_resolve = 0ULL;
    uint64_t zc_miss_import = 0ULL;
    uint32_t zc_chunks_ok = 0u;
    uint32_t zc_chunks_fail = 0u;
    int32_t zc_last_err = 0;
    uint64_t rt_use_seq = 0;
    CachedTexture fallback_white_tex{};
    std::vector<uint8_t> last_frame_rgba;
    uint64_t last_rendered_rt_addr = 0;
    uint64_t dma_generation = 0;

    /* Subchannel & Puller state */
    std::array<uint32_t, kMaxSubchannels> subchannels{
        0xB197u, 0xB1C0u, 0xA140u, 0x902Du, 0xB0B5u, 0u, 0u, 0u
    };
    uint64_t puller_sem_addr = 0;
    uint32_t puller_sem_seq = 0;
    std::array<uint32_t, 256> syncpoints{};

    /* Query / Report Semaphore state (0x06C0..0x06C3) */
    uint64_t query_addr = 0;
    uint32_t query_seq = 0;
    uint64_t query_timestamp_counter = 1;
    uint64_t render_enable_addr = 0;
    uint32_t render_enable_mode = 1u;     /* True */
    uint32_t render_enable_override = 0u; /* UseRenderEnable */

    /* InlineToMemory (0xA140 / 0xB197 Upload) state */
    uint32_t i2m_line_len = 0;
    uint32_t i2m_line_cnt = 1;
    uint64_t i2m_dst_addr = 0;
    uint32_t i2m_dst_pitch = 0;
    uint32_t i2m_dst_block_size = 0;
    uint32_t i2m_dst_width = 0;
    uint32_t i2m_dst_height = 0;
    uint32_t i2m_dst_depth = 1u;
    uint32_t i2m_dst_layer = 0;
    uint32_t i2m_dst_x = 0;
    uint32_t i2m_dst_y = 0;
    bool i2m_is_linear = true;
    uint32_t i2m_cursor = 0;

    /* DMA Copy (0xB0B5) state */
    uint64_t dma_src_addr = 0;
    uint64_t dma_dst_addr = 0;
    uint32_t dma_src_pitch = 0;
    uint32_t dma_dst_pitch = 0;
    uint32_t dma_line_len = 0;
    uint32_t dma_line_cnt = 0;
    uint32_t dma_remap_const_a = 0;
    uint32_t dma_remap_const_b = 0;
    uint32_t dma_remap_comp = 0;
    uint64_t dma_sem_addr = 0;
    uint32_t dma_sem_payload = 0;
    uint32_t dma_dst_block_size = 0;
    uint32_t dma_dst_width = 0;
    uint32_t dma_dst_height = 0;
    uint32_t dma_dst_depth = 1u;
    uint32_t dma_dst_layer = 0;
    uint32_t dma_dst_origin = 0;
    uint32_t dma_src_block_size = 0;
    uint32_t dma_src_width = 0;
    uint32_t dma_src_height = 0;
    uint32_t dma_src_depth = 1u;
    uint32_t dma_src_layer = 0;
    uint32_t dma_src_origin = 0;

    /* Fermi 2D (0x902D) and Compute (0xB1C0) state */
    Fermi2dState twod{};
    uint64_t compute_qmd_addr = 0;
    uint64_t last_compute_qmd_addr = 0;
    uint64_t compute_code_addr = 0;
    uint64_t compute_dispatch_count = 0;
    uint64_t compute_tsc_addr = 0;
    uint32_t compute_tsc_limit = 0;
    uint64_t compute_tic_addr = 0;
    uint32_t compute_tic_limit = 0;
    uint32_t compute_tex_cb_index = 0;

    /* Maxwell Macro Engine (MME) state */
    std::array<uint32_t, 8192> mme_instr_ram{};
    std::array<uint32_t, 256> mme_start_addrs{};
    uint32_t mme_instr_ptr = 0;
    uint32_t mme_start_ptr = 0;
    int32_t mme_active_macro = -1;
    std::vector<uint32_t> mme_pending_args;
    std::vector<uint32_t> mme_exec_args;
    uint64_t mme_epoch = 1ULL;
    bool mme_jit_enabled = true;
    std::unique_ptr<MmeJitCache, MmeJitCacheDeleter> mme_jit_cache{};
    std::array<uint32_t, 0x1000> mme_shadow_regs{};
    uint32_t shadow_ram_control = 0u; /* 0=Track, 1=TrackWithFilter, 2=Passthrough, 3=Replay */
    std::array<uint32_t, 0x1000> shadow_ram{};

    /* Maxwell 3D latched state */
    std::array<RenderTargetDesc, kMaxMrtCount> rts{};
    uint32_t rt_control = 1u;
    uint64_t rt_addr = 0;
    uint32_t rt_width = 0;
    uint32_t rt_height = 0;
    uint32_t rt_format = 0xC7u; /* RGBA8 */
    bool framebuffer_srgb = true;
    std::array<float, 4> clear_color{0.0f, 0.0f, 0.0f, 1.0f};
    std::array<float, 4> pending_clear_color{0.0f, 0.0f, 0.0f, 1.0f};
    float clear_depth = 1.0f;
    float pending_clear_depth = 1.0f;
    bool clear_color_pending = false;
    bool clear_depth_pending = false;
    uint32_t clear_rt_index = 0;
    uint32_t clear_control = 0u;
    bool pending_clear_use_scissor = false;
    ScissorState pending_clear_scissor{};
    uint32_t pending_clear_clip_h = 0u;
    uint32_t pending_clear_origin_mode = 0u;

    std::array<ViewportState, 16> viewports{};
    std::array<ScissorState, 16> scissors{};
    bool viewport_scale_offset_enabled = true;

    bool depth_test_enable = false;
    bool depth_write_enable = false;
    uint32_t depth_func = 0x0207u; /* Always_GL */
    bool alpha_test_enabled = false;
    uint32_t alpha_test_func = 0x0207u; /* Always_GL */
    float alpha_test_ref = 0.0f;

    uint32_t window_origin_mode = 0u;
    uint32_t window_origin_flip_y = 0u;
    uint32_t surface_clip_x = 0u;
    uint32_t surface_clip_w = 0u;
    uint32_t surface_clip_y = 0u;
    uint32_t surface_clip_h = 0u;
    bool color_mask_common = false;
    std::array<uint32_t, kMaxMrtCount> color_mask{
        0x1111u, 0x1111u, 0x1111u, 0x1111u, 0x1111u, 0x1111u, 0x1111u, 0x1111u
    };

    bool blend_per_target = false;
    bool single_rop_control_enable = false;
    BlendTargetState common_blend{};
    std::array<bool, kMaxMrtCount> blend_enable{};
    std::array<BlendTargetState, kMaxMrtCount> rt_blend{};
    std::array<float, 4> blend_constants{0.0f, 0.0f, 0.0f, 0.0f};

    bool cull_enable = false;
    uint32_t front_face = 0x0901u; /* CCW */
    uint32_t cull_face = 0x0405u;  /* BACK */

    uint64_t tic_addr = 0;
    uint32_t tic_limit = 0;
    uint64_t tsc_addr = 0;
    uint32_t tsc_limit = 0;
    uint32_t tex_cbuf_index = 0;
    bool sampler_binding_via_header = false;

    uint64_t shader_region = 0;
    std::array<ShaderStageState, 6> stages{};

    uint32_t cb_selector_size = 0;
    uint64_t cb_selector_addr = 0;
    uint32_t cb_pos = 0;
    std::array<std::array<CbufBinding, 18>, 5> cbufs{};

    uint64_t depth_addr = 0;
    uint32_t depth_format = 0;
    uint32_t depth_tile_mode = 0;
    uint32_t depth_array_mode = 0;
    uint32_t depth_layer_stride = 0;
    uint32_t depth_width = 0;
    uint32_t depth_height = 0;
    bool depth_target_enable = true;

    std::array<VertexStreamState, kMaxVertexStreams> vbs{};
    std::array<uint32_t, kMaxVertexAttribs> vertex_attrib_format{};
    std::array<bool, kMaxVertexAttribs> vertex_attrib_written{};

    uint64_t index_addr = 0;
    uint64_t index_limit = 0;
    uint32_t index_format = 1u; /* U16 */
    uint32_t index_first = 0;
    uint32_t index_count = 0;
    int32_t vb_element_base = 0;
    uint32_t base_instance = 0;
    uint32_t instance_count = 1u;
    bool depth_mode_zero_to_one = false;
    uint32_t draw_instance_offset = 0u;

    uint32_t draw_topology = 4u; /* Triangles */
    bool draw_begin_active = false;
    bool draw_indexed_in_begin = false;
    uint32_t vertex_first = 0;
    uint32_t vertex_count = 0;

    uint32_t last_vs_spirv_words = 0;
    uint32_t last_fs_spirv_words = 0;
    uint64_t draw_count = 0;

    struct GpuTraceStats {
        uint64_t submit_pb_calls = 0;
        uint64_t submit_gpfifo_calls = 0;
        uint64_t gpfifo_entries_total = 0;
        uint64_t gpfifo_copy_fail = 0;
        uint64_t pb_words_total = 0;
        uint64_t subch_bind_count = 0;
        uint64_t mme_instr_uploads = 0;
        uint64_t mme_calls = 0;
        uint64_t mme_emitted_methods = 0;
        uint64_t maxwell3d_methods = 0;
        uint64_t shadow_track_sets = 0;
        uint64_t shadow_pass_sets = 0;
        uint64_t shadow_replay_sets = 0;
        uint64_t shadow_replayed_writes = 0;
        uint64_t dma_launches = 0;
        uint64_t fermi2d_blits = 0;
        uint64_t fermi2d_gpu_hits = 0;
        uint64_t fermi2d_cpu_fallbacks = 0;
        uint64_t i2m_writes = 0;
        uint64_t compute_dispatches = 0;

        uint64_t rt0_sets = 0;
        uint64_t clear_calls = 0;
        uint64_t draw_end_calls = 0;
        uint64_t draw_idx_calls = 0;
        uint64_t shader_stage_sets = 0;
        uint64_t rp_calls = 0;
        uint64_t rp_skip_zero_dim = 0;
        uint64_t rp_skip_ensure_rt = 0;
        uint64_t rp_skip_inst0 = 0;
        uint64_t rp_skip_no_vs = 0;
        uint64_t rp_skip_ib_zero = 0;
        uint64_t rp_skip_ib_fmt = 0;
        uint64_t rp_skip_ib_copy = 0;
        uint64_t rp_skip_vb_zero = 0;
        uint64_t rp_skip_vb_copy = 0;
        uint64_t rp_skip_pipe_null = 0;
        uint64_t rp_skip_tex = 0;
        uint64_t rp_skip_nop = 0;
        uint64_t render_enable_skipped = 0;
        uint64_t rp_exec_clear_only = 0;
        uint64_t rp_exec_draw = 0;
        uint64_t rp_submit_err = 0;
        uint64_t pipe_compile_ok = 0;
        uint64_t pipe_compile_fail = 0;

        uint64_t present_calls = 0;
        uint64_t present_rt_va_hit = 0;
        uint64_t present_active_rt_hit = 0;
        uint64_t present_sw_upload = 0;
        uint64_t present_fallback_active = 0;
        uint64_t present_noop = 0;
        uint64_t blit_ok = 0;
        uint64_t blit_err = 0;
        uint64_t sw_upload_nonzero_bytes = 0;
        uint64_t tex_cache_hits = 0;
        uint64_t tex_fallback_white = 0;

        uint32_t first_mme_macros[16]{};
        uint32_t mme_unique_cnt = 0;
        uint64_t last_present_buf_va = 0;
        uint64_t last_rt0_addr = 0;
        uint32_t last_rt0_w = 0;
        uint32_t last_rt0_h = 0;
        uint32_t last_rt0_fmt = 0;
        float last_clear_rgba[4]{};
        uint64_t last_vs_va = 0;
        uint64_t last_fs_va = 0;

        uint32_t logged_gpfifo_entries = 0;
        uint32_t logged_set_object = 0;
        uint32_t logged_mme_calls = 0;
        uint32_t logged_fermi2d_blits = 0;
        uint32_t logged_rp_pipe_null = 0;
        uint32_t logged_rp_no_vs = 0;
        uint32_t logged_rp_zero_dim = 0;
        uint32_t logged_rp_exec_draw = 0;
        uint32_t logged_pipe_fail = 0;
        uint32_t logged_pipe_exc = 0;
        uint32_t logged_presents = 0;
        uint32_t logged_stage_writes = 0u;
        uint32_t logged_draw_dbg = 0;
        uint32_t logged_draw_dbg_late = 0;
        uint32_t logged_tic_indices[40]{};
        uint32_t logged_tic_cnt = 0;
        uint64_t logged_rt_keys[40]{};
        uint32_t logged_rt_cnt = 0;
        uint32_t late_unhandled_methods[24]{};
        uint32_t late_unhandled_cnt = 0;
        uint32_t late2_unhandled_methods[32]{};
        uint32_t late2_unhandled_cnt = 0;
        struct CreamPassEntry {
            uint64_t rt0 = 0;
            uint32_t fmt = 0;
            uint32_t w = 0;
            uint32_t h = 0;
            uint32_t mrt = 0;
            uint64_t vs = 0;
            uint64_t fs = 0;
            float vp_x = 0.0f;
            float vp_y = 0.0f;
            float vp_w = 0.0f;
            float vp_h = 0.0f;
            int blend_en = 0;
            uint32_t s_factor = 0;
            uint32_t d_factor = 0;
            uint32_t cm0 = 0;
            int z_test = 0;
            int z_tgt = 0;
            uint64_t tex0 = 0;
            int tex0_hit = 0;
            int ren = 0;
            uint32_t draw_count = 0;
            uint32_t min_icnt = 0;
            uint32_t max_icnt = 0;
            uint32_t first_idx = 0;
            uint32_t last_idx = 0;
        };
        struct CreamEventEntry {
            uint8_t kind = 0; /* 1=clear, 2=2d, 3=comp */
            uint32_t u32_0 = 0;
            uint32_t u32_1 = 0;
            uint32_t u32_2 = 0;
            uint32_t u32_3 = 0;
            uint64_t u64_0 = 0;
            uint64_t u64_1 = 0;
            float f[4]{};
            uint32_t count = 0;
        };
        uint32_t logged_f1500_lines = 0;
        uint32_t logged_comp_dbg = 0;
        uint32_t logged_comp_exec = 0;
        uint32_t logged_comp_img_rt = 0;
        uint32_t logged_rt_dim_mismatch = 0u;
        uint32_t logged_font_draws = 0u;
        uint32_t cream_draw_seq = 0;
        uint64_t cream_start_use_seq = 0;
        uint64_t first_3d_present = 0ULL;
        uint32_t frame_draws = 0;
        uint32_t frame_flushes = 0u;
        uint32_t frame_tex_l1_hits = 0u;
        uint32_t frame_tex_l2_hits = 0u;
        uint32_t frame_tex_misses = 0u;
        uint32_t frame_tex_rt_misses = 0u;
        uint32_t frame_tex_inval_pool = 0u;
        uint32_t frame_tex_inval_i2m = 0u;
        uint32_t frame_tex_inval_rt = 0u;
        uint32_t frame_pipes_before = 0;
        uint64_t frame_ns_pipe = 0;
        uint64_t frame_ns_vb = 0;
        uint64_t frame_ns_ubo = 0;
        uint64_t frame_ns_tex = 0;
        uint64_t frame_ns_sub = 0;
        std::chrono::steady_clock::time_point frame_start_tp{};
        bool frame_start_valid = false;
        std::vector<CreamPassEntry> cream_passes;
        std::vector<CreamEventEntry> cream_events;
    } trace{};
};

namespace {

inline const bool g_gpu_trace_enabled = []() noexcept {
    const char *v = std::getenv("RECOMPDECK_GPU_TRACE");
    return (v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0);
}();

inline bool GpuTraceEnabled() noexcept {
    return g_gpu_trace_enabled;
}

uint32_t ComputeStagesMask(const EdenVkMaxwellGpu *gpu) noexcept {
    uint32_t mask = 0u;
    for (size_t i = 0; i < gpu->stages.size(); i++) {
        if (gpu->stages[i].enabled) {
            mask |= (1u << (gpu->stages[i].type & 0x1Fu));
        }
    }
    return mask;
}

void ResolveTraceStageVas(const EdenVkMaxwellGpu *gpu, uint64_t &vs_va, uint64_t &fs_va) noexcept {
    vs_va = 0ULL;
    fs_va = 0ULL;
    for (const auto &st : gpu->stages) {
        if (!st.enabled || gpu->shader_region > UINT64_MAX - st.offset) {
            continue;
        }
        if (st.type == 1u) {
            vs_va = gpu->shader_region + st.offset;
        } else if (st.type == 5u) {
            fs_va = gpu->shader_region + st.offset;
        }
    }
}

void LogRenderPassDetail(
    const EdenVkMaxwellGpu *gpu,
    const char *tag,
    uint32_t nth,
    uint32_t target_w,
    uint32_t target_h,
    uint64_t vs_va,
    uint64_t fs_va
) {
    const uint32_t stages_mask = ComputeStagesMask(gpu);
    std::fprintf(
        stderr,
        "[GPU_TRACE] rp_%s#%u rt=0x%llx dim=%ux%u vs=0x%llx fs=0x%llx stages=0x%x "
        "clear=(%.2f,%.2f,%.2f,%.2f) topo=%u vcnt=%u icnt=%u inst=%u\n",
        tag,
        nth,
        static_cast<unsigned long long>(gpu->rt_addr),
        target_w,
        target_h,
        static_cast<unsigned long long>(vs_va),
        static_cast<unsigned long long>(fs_va),
        stages_mask,
        static_cast<double>(gpu->clear_color[0]),
        static_cast<double>(gpu->clear_color[1]),
        static_cast<double>(gpu->clear_color[2]),
        static_cast<double>(gpu->clear_color[3]),
        gpu->draw_topology,
        gpu->vertex_count,
        gpu->index_count,
        gpu->instance_count
    );
}

void PrintGpuTraceSummary(const EdenVkMaxwellGpu *gpu, const char *reason) {
    const auto &t = gpu->trace;
    char macro_list[160] = "none";
    if (t.mme_unique_cnt > 0u) {
        size_t pos = 0u;
        const uint32_t cnt = std::min<uint32_t>(t.mme_unique_cnt, 16u);
        for (uint32_t i = 0u; i < cnt && pos + 2u < sizeof(macro_list); i++) {
            const size_t rem = sizeof(macro_list) - pos;
            const int n = std::snprintf(
                macro_list + pos,
                rem,
                "%s0x%x",
                (i == 0u) ? "" : ",",
                t.first_mme_macros[i]
            );
            if (n <= 0 || static_cast<size_t>(n) >= rem) {
                break;
            }
            pos += static_cast<size_t>(n);
        }
    }
    std::fprintf(
        stderr,
        "[GPU_TRACE] sum(%s) pb=%llu gp=%llu ent=%llu gp_fail=%llu words=%llu subch=%llu "
        "mme_up=%llu mme=%llu emit=%llu uniq=%u[%s] m3d=%llu dma=%llu f2d=%llu(gpu=%llu,cpu=%llu) "
        "i2m=%llu comp=%llu\n",
        reason ? reason : "trace",
        static_cast<unsigned long long>(t.submit_pb_calls),
        static_cast<unsigned long long>(t.submit_gpfifo_calls),
        static_cast<unsigned long long>(t.gpfifo_entries_total),
        static_cast<unsigned long long>(t.gpfifo_copy_fail),
        static_cast<unsigned long long>(t.pb_words_total),
        static_cast<unsigned long long>(t.subch_bind_count),
        static_cast<unsigned long long>(t.mme_instr_uploads),
        static_cast<unsigned long long>(t.mme_calls),
        static_cast<unsigned long long>(t.mme_emitted_methods),
        t.mme_unique_cnt,
        macro_list,
        static_cast<unsigned long long>(t.maxwell3d_methods),
        static_cast<unsigned long long>(t.dma_launches),
        static_cast<unsigned long long>(t.fermi2d_blits),
        static_cast<unsigned long long>(t.fermi2d_gpu_hits),
        static_cast<unsigned long long>(t.fermi2d_cpu_fallbacks),
        static_cast<unsigned long long>(t.i2m_writes),
        static_cast<unsigned long long>(t.compute_dispatches)
    );
    std::fprintf(
        stderr,
        "[GPU_TRACE] rp=%llu(draw=%llu,clr=%llu,err=%llu) skip(z=%llu,rt=%llu,i0=%llu,vs=%llu,"
        "ib=%llu/%llu/%llu,vb=%llu/%llu,pipe=%llu,tex=%llu,nop=%llu,ren=%llu) p=%llu/%llu "
        "rt0=%llu clr=%llu de=%llu di=%llu stg=%llu pres=%llu(va=%llu,act=%llu,sw=%llu,fb=%llu,nop=%llu) "
        "blit=%llu/%llu sw_nz=%llu tex_hit=%llu tex_fb=%llu last(rt0=0x%llx %ux%u/0x%x vs=0x%llx fs=0x%llx p=0x%llx clr=%.2f,%.2f,%.2f,%.2f) shd=(%llu/%llu/%llu)\n",
        static_cast<unsigned long long>(t.rp_calls),
        static_cast<unsigned long long>(t.rp_exec_draw),
        static_cast<unsigned long long>(t.rp_exec_clear_only),
        static_cast<unsigned long long>(t.rp_submit_err),
        static_cast<unsigned long long>(t.rp_skip_zero_dim),
        static_cast<unsigned long long>(t.rp_skip_ensure_rt),
        static_cast<unsigned long long>(t.rp_skip_inst0),
        static_cast<unsigned long long>(t.rp_skip_no_vs),
        static_cast<unsigned long long>(t.rp_skip_ib_zero),
        static_cast<unsigned long long>(t.rp_skip_ib_fmt),
        static_cast<unsigned long long>(t.rp_skip_ib_copy),
        static_cast<unsigned long long>(t.rp_skip_vb_zero),
        static_cast<unsigned long long>(t.rp_skip_vb_copy),
        static_cast<unsigned long long>(t.rp_skip_pipe_null),
        static_cast<unsigned long long>(t.rp_skip_tex),
        static_cast<unsigned long long>(t.rp_skip_nop),
        static_cast<unsigned long long>(t.render_enable_skipped),
        static_cast<unsigned long long>(t.pipe_compile_ok),
        static_cast<unsigned long long>(t.pipe_compile_fail),
        static_cast<unsigned long long>(t.rt0_sets),
        static_cast<unsigned long long>(t.clear_calls),
        static_cast<unsigned long long>(t.draw_end_calls),
        static_cast<unsigned long long>(t.draw_idx_calls),
        static_cast<unsigned long long>(t.shader_stage_sets),
        static_cast<unsigned long long>(t.present_calls),
        static_cast<unsigned long long>(t.present_rt_va_hit),
        static_cast<unsigned long long>(t.present_active_rt_hit),
        static_cast<unsigned long long>(t.present_sw_upload),
        static_cast<unsigned long long>(t.present_fallback_active),
        static_cast<unsigned long long>(t.present_noop),
        static_cast<unsigned long long>(t.blit_ok),
        static_cast<unsigned long long>(t.blit_err),
        static_cast<unsigned long long>(t.sw_upload_nonzero_bytes),
        static_cast<unsigned long long>(t.tex_cache_hits),
        static_cast<unsigned long long>(t.tex_fallback_white),
        static_cast<unsigned long long>(t.last_rt0_addr),
        t.last_rt0_w,
        t.last_rt0_h,
        t.last_rt0_fmt,
        static_cast<unsigned long long>(t.last_vs_va),
        static_cast<unsigned long long>(t.last_fs_va),
        static_cast<unsigned long long>(t.last_present_buf_va),
        static_cast<double>(t.last_clear_rgba[0]),
        static_cast<double>(t.last_clear_rgba[1]),
        static_cast<double>(t.last_clear_rgba[2]),
        static_cast<double>(t.last_clear_rgba[3]),
        static_cast<unsigned long long>(t.shadow_pass_sets),
        static_cast<unsigned long long>(t.shadow_replay_sets),
        static_cast<unsigned long long>(t.shadow_replayed_writes)
    );
    std::fflush(stderr);
}

bool IsTracked3dTraceFrame(const EdenVkMaxwellGpu *gpu, uint64_t frame_num) noexcept {
    if (frame_num == 1680ULL || frame_num == 1920ULL ||
        frame_num == 2000ULL || frame_num == 2100ULL) {
        return true;
    }
    if (!gpu || gpu->trace.first_3d_present == 0ULL) {
        return false;
    }
    const uint64_t f0 = gpu->trace.first_3d_present;
    return frame_num == f0 + 2ULL || frame_num == f0 + 15ULL ||
           frame_num == f0 + 60ULL || frame_num == f0 + 120ULL ||
           frame_num == f0 + 180ULL || frame_num == f0 + 240ULL ||
           frame_num == f0 + 360ULL || frame_num == f0 + 480ULL;
}

bool IsCreamTraceCollectFrame(const EdenVkMaxwellGpu *gpu) noexcept {
    if (!gpu || !GpuTraceEnabled()) {
        return false;
    }
    return IsTracked3dTraceFrame(gpu, gpu->trace.present_calls + 1ULL);
}

void RecordCreamPass(
    EdenVkMaxwellGpu *gpu,
    uint32_t target_w,
    uint32_t target_h,
    uint32_t mrt_count,
    uint64_t vs_va,
    uint64_t fs_va,
    const VkViewport &vp,
    int ren,
    uint64_t first_tex_va,
    int first_tex_hit
) {
    if (!IsCreamTraceCollectFrame(gpu)) {
        return;
    }
    const uint32_t fmt0 = gpu->rts[0].format ? gpu->rts[0].format : gpu->rt_format;
    const BlendTargetState &bs = gpu->blend_per_target ? gpu->rt_blend[0] : gpu->common_blend;
    const int blend_en = gpu->blend_enable[0] ? 1 : 0;
    const int z_test = (gpu->depth_test_enable && gpu->depth_target_enable) ? 1 : 0;
    const int z_tgt = gpu->depth_target_enable ? 1 : 0;
    const uint32_t icnt = gpu->index_count;
    const uint32_t draw_idx = gpu->trace.cream_draw_seq++;

    for (auto &e : gpu->trace.cream_passes) {
        if (e.rt0 == gpu->rt_addr && e.fmt == fmt0 && e.w == target_w && e.h == target_h &&
            e.mrt == mrt_count && e.vs == vs_va && e.fs == fs_va &&
            e.blend_en == blend_en && e.s_factor == bs.color_src && e.d_factor == bs.color_dst &&
            e.cm0 == gpu->color_mask[0] && e.z_test == z_test && e.z_tgt == z_tgt &&
            e.tex0_hit == first_tex_hit && e.ren == ren) {
            e.draw_count++;
            e.min_icnt = std::min(e.min_icnt, icnt);
            e.max_icnt = std::max(e.max_icnt, icnt);
            e.last_idx = draw_idx;
            return;
        }
    }
    if (gpu->trace.cream_passes.size() >= 256u) {
        return;
    }
    EdenVkMaxwellGpu::GpuTraceStats::CreamPassEntry ne{};
    ne.rt0 = gpu->rt_addr;
    ne.fmt = fmt0;
    ne.w = target_w;
    ne.h = target_h;
    ne.mrt = mrt_count;
    ne.vs = vs_va;
    ne.fs = fs_va;
    ne.vp_x = vp.x;
    ne.vp_y = vp.y;
    ne.vp_w = vp.width;
    ne.vp_h = vp.height;
    ne.blend_en = blend_en;
    ne.s_factor = bs.color_src;
    ne.d_factor = bs.color_dst;
    ne.cm0 = gpu->color_mask[0];
    ne.z_test = z_test;
    ne.z_tgt = z_tgt;
    ne.tex0 = first_tex_va;
    ne.tex0_hit = first_tex_hit;
    ne.ren = ren;
    ne.draw_count = 1u;
    ne.min_icnt = icnt;
    ne.max_icnt = icnt;
    ne.first_idx = draw_idx;
    ne.last_idx = draw_idx;
    gpu->trace.cream_passes.push_back(ne);
}

void RecordCreamEvent(
    EdenVkMaxwellGpu *gpu,
    uint8_t kind,
    uint32_t u0,
    uint32_t u1,
    uint32_t u2,
    uint32_t u3,
    uint64_t a0,
    uint64_t a1,
    const float *rgba = nullptr
) {
    if (!IsCreamTraceCollectFrame(gpu)) {
        return;
    }
    float fv[4]{};
    if (rgba) {
        std::memcpy(fv, rgba, sizeof(fv));
    }
    for (auto &ev : gpu->trace.cream_events) {
        if (ev.kind == kind && ev.u32_0 == u0 && ev.u32_1 == u1 &&
            ev.u32_2 == u2 && ev.u32_3 == u3 && ev.u64_0 == a0 && ev.u64_1 == a1 &&
            std::memcmp(ev.f, fv, sizeof(fv)) == 0) {
            ev.count++;
            return;
        }
    }
    if (gpu->trace.cream_events.size() >= 64u) {
        return;
    }
    EdenVkMaxwellGpu::GpuTraceStats::CreamEventEntry ev{};
    ev.kind = kind;
    ev.u32_0 = u0;
    ev.u32_1 = u1;
    ev.u32_2 = u2;
    ev.u32_3 = u3;
    ev.u64_0 = a0;
    ev.u64_1 = a1;
    std::memcpy(ev.f, fv, sizeof(fv));
    ev.count = 1u;
    gpu->trace.cream_events.push_back(ev);
}

void FlushCreamFrameTrace(EdenVkMaxwellGpu *gpu, uint64_t frame_num) {
    if (!gpu || !GpuTraceEnabled()) {
        return;
    }
    if (!IsTracked3dTraceFrame(gpu, frame_num)) {
        return;
    }
    const size_t ev_cnt = std::min<size_t>(gpu->trace.cream_events.size(), 64u);
    for (size_t i = 0; i < ev_cnt; i++) {
        const auto &ev = gpu->trace.cream_events[i];
        if (ev.kind == 1u) {
            std::fprintf(
                stderr,
                "[GPU_TRACE] f%llu_clear(x%u) val=0x%x cc=0x%x rgba=(%.2f,%.2f,%.2f,%.2f) rt%u=0x%llx\n",
                static_cast<unsigned long long>(frame_num),
                ev.count,
                ev.u32_0,
                ev.u32_1,
                static_cast<double>(ev.f[0]),
                static_cast<double>(ev.f[1]),
                static_cast<double>(ev.f[2]),
                static_cast<double>(ev.f[3]),
                ev.u32_2,
                static_cast<unsigned long long>(ev.u64_0)
            );
        } else if (ev.kind == 2u) {
            std::fprintf(
                stderr,
                "[GPU_TRACE] f%llu_2d(x%u) src=0x%llx->dst=0x%llx %ux%u->%ux%u\n",
                static_cast<unsigned long long>(frame_num),
                ev.count,
                static_cast<unsigned long long>(ev.u64_0),
                static_cast<unsigned long long>(ev.u64_1),
                ev.u32_0,
                ev.u32_1,
                ev.u32_2,
                ev.u32_3
            );
        } else if (ev.kind == 3u) {
            std::fprintf(
                stderr,
                "[GPU_TRACE] f%llu_comp(x%u) qmd=0x%llx code=0x%llx\n",
                static_cast<unsigned long long>(frame_num),
                ev.count,
                static_cast<unsigned long long>(ev.u64_0),
                static_cast<unsigned long long>(ev.u64_1)
            );
        }
    }
    const size_t pass_cnt = std::min<size_t>(gpu->trace.cream_passes.size(), 256u);
    for (size_t i = 0; i < pass_cnt; i++) {
        const auto &p = gpu->trace.cream_passes[i];
        std::fprintf(
            stderr,
            "[GPU_TRACE] f%llu_pass#%u(x%u) rt0=0x%llx fmt=0x%x dim=%ux%u mrt=%u "
            "vs=0x%llx fs=0x%llx vp=(%.0f,%.0f,%.0fx%.0f) blend=%d(s=%u,d=%u) "
            "cm0=0x%x z=%d/%d icnt=%u..%u tex0=0x%llx(hit=%d)\n",
            static_cast<unsigned long long>(frame_num),
            static_cast<uint32_t>(i),
            p.draw_count,
            static_cast<unsigned long long>(p.rt0),
            p.fmt,
            p.w,
            p.h,
            p.mrt,
            static_cast<unsigned long long>(p.vs),
            static_cast<unsigned long long>(p.fs),
            static_cast<double>(p.vp_x),
            static_cast<double>(p.vp_y),
            static_cast<double>(p.vp_w),
            static_cast<double>(p.vp_h),
            p.blend_en,
            p.s_factor,
            p.d_factor,
            p.cm0,
            p.z_test,
            p.z_tgt,
            p.min_icnt,
            p.max_icnt,
            static_cast<unsigned long long>(p.tex0),
            p.tex0_hit
        );
    }
    gpu->trace.cream_events.clear();
    gpu->trace.cream_passes.clear();
    gpu->trace.cream_draw_seq = 0u;
    std::fflush(stderr);
}

bool RangeOk(const EdenVkMaxwellGpu *gpu, uint64_t addr, uint64_t len) {
    if (!gpu || !gpu->guest_base || len == 0) {
        return false;
    }
    if (addr > gpu->guest_arena_size || len > gpu->guest_arena_size - addr) {
        return false;
    }
    if (gpu->range_ok) {
        return gpu->range_ok(addr, len);
    }
    return true;
}

bool ResolveGpuVa(const EdenVkMaxwellGpu *gpu, uint64_t gpu_va, uint64_t len, uint64_t &out_guest_va) {
    if (!gpu || !gpu->guest_base || len == 0) {
        return false;
    }
    if (gpu->gmmu_fn) {
        uint64_t resolved = 0;
        if (!gpu->gmmu_fn(gpu->gmmu_user_data, gpu_va, len, &resolved)) {
            return false;
        }
        if (!RangeOk(gpu, resolved, len)) {
            return false;
        }
        out_guest_va = resolved;
        return true;
    }
    if (!RangeOk(gpu, gpu_va, len)) {
        return false;
    }
    out_guest_va = gpu_va;
    return true;
}

bool CopyFromGpuVa(const EdenVkMaxwellGpu *gpu, uint64_t gpu_va, void *dst, uint64_t len) {
    if (!gpu || !gpu->guest_base || !dst || len == 0) {
        return len == 0;
    }
    uint64_t guest_va = 0;
    if (ResolveGpuVa(gpu, gpu_va, len, guest_va)) {
        std::memcpy(dst, gpu->guest_base + guest_va, static_cast<size_t>(len));
        return true;
    }
    if (!gpu->gmmu_fn) {
        return false;
    }
    uint8_t *out = static_cast<uint8_t *>(dst);
    uint64_t done = 0;
    while (done < len) {
        const uint64_t cur_va = gpu_va + done;
        const uint64_t page_rem = 4096ULL - (cur_va & 0xFFFULL);
        const uint64_t chunk = std::min(page_rem, len - done);
        if (!ResolveGpuVa(gpu, cur_va, chunk, guest_va)) {
            return false;
        }
        std::memcpy(out + done, gpu->guest_base + guest_va, static_cast<size_t>(chunk));
        done += chunk;
    }
    return true;
}

bool WriteToGpuVa(const EdenVkMaxwellGpu *gpu, uint64_t gpu_va, const void *src, uint64_t len) {
    if (!gpu || !gpu->guest_base || !src || len == 0) {
        return len == 0;
    }
    uint64_t guest_va = 0;
    if (ResolveGpuVa(gpu, gpu_va, len, guest_va)) {
        std::memcpy(gpu->guest_base + guest_va, src, static_cast<size_t>(len));
        return true;
    }
    if (!gpu->gmmu_fn) {
        return false;
    }
    const uint8_t *in = static_cast<const uint8_t *>(src);
    uint64_t done = 0;
    while (done < len) {
        const uint64_t cur_va = gpu_va + done;
        const uint64_t page_rem = 4096ULL - (cur_va & 0xFFFULL);
        const uint64_t chunk = std::min(page_rem, len - done);
        if (!ResolveGpuVa(gpu, cur_va, chunk, guest_va)) {
            return false;
        }
        std::memcpy(gpu->guest_base + guest_va, in + done, static_cast<size_t>(chunk));
        done += chunk;
    }
    return true;
}

uint64_t ClampAvailableGpuBytes(const EdenVkMaxwellGpu *gpu, uint64_t gpu_va, uint64_t max_bytes) {
    uint64_t dummy = 0;
    if (!ResolveGpuVa(gpu, gpu_va, 32ULL, dummy)) {
        return 0ULL;
    }
    if (ResolveGpuVa(gpu, gpu_va, max_bytes, dummy)) {
        return max_bytes;
    }
    uint64_t lo = 32ULL;
    uint64_t hi = max_bytes;
    while (lo + 8ULL <= hi) {
        uint64_t mid = (lo + hi) / 2ULL;
        mid &= ~7ULL;
        if (mid <= lo) {
            break;
        }
        if (ResolveGpuVa(gpu, gpu_va, mid, dummy)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if (gpu->gmmu_fn && lo < max_bytes) {
        /* Handle scattered GMMU pages past a contiguous segment */
        uint64_t walk = lo & ~0xFFFULL;
        while (walk < max_bytes) {
            const uint64_t next_end = std::min<uint64_t>(walk + 4096ULL, max_bytes);
            const uint64_t step = next_end - walk;
            if (!ResolveGpuVa(gpu, gpu_va + walk, step, dummy)) {
                break;
            }
            lo = next_end;
            walk += 4096ULL;
        }
    }
    return lo & ~7ULL;
}

TicDecodedFormat DecodeTicFormat(const uint32_t tic[8]) noexcept {
    TicDecodedFormat out{};
    const uint32_t fmt = tic[0] & 0x7Fu;
    const uint32_t r_type = (tic[0] >> 7) & 7u;
    const uint32_t header_version = (tic[2] >> 21) & 7u;
    const bool is_srgb = ((tic[4] >> 22) & 1u) != 0u;

    if (fmt == 0u && header_version == 0u) {
        return out;
    }

    auto set_astc = [&](uint32_t bw, uint32_t bh, VkFormat vk_u, VkFormat vk_s,
                        Shader::TexturePixelFormat sh_u, Shader::TexturePixelFormat sh_s) {
        out.block_w = bw;
        out.block_h = bh;
        out.block_bytes = 16u;
        out.vk_format = is_srgb ? vk_s : vk_u;
        out.shader_format = is_srgb ? sh_s : sh_u;
    };

    switch (fmt) {
    case 0x01u: /* R32G32B32A32 */
        out.block_bytes = 16u;
        if (r_type == 4u) {
            out.vk_format = VK_FORMAT_R32G32B32A32_UINT;
            out.shader_format = Shader::TexturePixelFormat::R32G32B32A32_UINT;
            out.is_integer = true;
        } else if (r_type == 3u) {
            out.vk_format = VK_FORMAT_R32G32B32A32_SINT;
            out.shader_format = Shader::TexturePixelFormat::R32G32B32A32_SINT;
            out.is_integer = true;
        } else {
            out.vk_format = VK_FORMAT_R32G32B32A32_SFLOAT;
            out.shader_format = Shader::TexturePixelFormat::R32G32B32A32_FLOAT;
        }
        return out;
    case 0x03u: /* R16G16B16A16 */
        out.block_bytes = 8u;
        if (r_type == 7u) {
            out.vk_format = VK_FORMAT_R16G16B16A16_SFLOAT;
            out.shader_format = Shader::TexturePixelFormat::R16G16B16A16_FLOAT;
        } else if (r_type == 4u) {
            out.vk_format = VK_FORMAT_R16G16B16A16_UINT;
            out.shader_format = Shader::TexturePixelFormat::R16G16B16A16_UINT;
            out.is_integer = true;
        } else if (r_type == 3u) {
            out.vk_format = VK_FORMAT_R16G16B16A16_SINT;
            out.shader_format = Shader::TexturePixelFormat::R16G16B16A16_SINT;
            out.is_integer = true;
        } else if (r_type == 1u) {
            out.vk_format = VK_FORMAT_R16G16B16A16_SNORM;
            out.shader_format = Shader::TexturePixelFormat::R16G16B16A16_SNORM;
        } else {
            out.vk_format = VK_FORMAT_R16G16B16A16_UNORM;
            out.shader_format = Shader::TexturePixelFormat::R16G16B16A16_UNORM;
        }
        return out;
    case 0x04u: /* R32G32 */
        out.block_bytes = 8u;
        if (r_type == 4u) {
            out.vk_format = VK_FORMAT_R32G32_UINT;
            out.shader_format = Shader::TexturePixelFormat::R32G32_UINT;
            out.is_integer = true;
        } else if (r_type == 3u) {
            out.vk_format = VK_FORMAT_R32G32_SINT;
            out.shader_format = Shader::TexturePixelFormat::R32G32_SINT;
            out.is_integer = true;
        } else {
            out.vk_format = VK_FORMAT_R32G32_SFLOAT;
            out.shader_format = Shader::TexturePixelFormat::R32G32_FLOAT;
        }
        return out;
    case 0x07u: /* X8B8G8R8 */
    case 0x08u: /* A8B8G8R8 */
        out.block_bytes = 4u;
        if (r_type == 4u) {
            out.vk_format = VK_FORMAT_R8G8B8A8_UINT;
            out.shader_format = Shader::TexturePixelFormat::A8B8G8R8_UINT;
            out.is_integer = true;
        } else if (r_type == 3u) {
            out.vk_format = VK_FORMAT_R8G8B8A8_SINT;
            out.shader_format = Shader::TexturePixelFormat::A8B8G8R8_SINT;
            out.is_integer = true;
        } else if (r_type == 1u) {
            out.vk_format = VK_FORMAT_R8G8B8A8_SNORM;
            out.shader_format = Shader::TexturePixelFormat::A8B8G8R8_SNORM;
        } else {
            out.vk_format = is_srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
            out.shader_format = is_srgb ? Shader::TexturePixelFormat::A8B8G8R8_SRGB
                                        : Shader::TexturePixelFormat::A8B8G8R8_UNORM;
        }
        return out;
    case 0x09u: /* A2B10G10R10 */
        out.block_bytes = 4u;
        if (r_type == 4u) {
            out.vk_format = VK_FORMAT_A2B10G10R10_UINT_PACK32;
            out.shader_format = Shader::TexturePixelFormat::A2B10G10R10_UINT;
            out.is_integer = true;
        } else {
            out.vk_format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
            out.shader_format = Shader::TexturePixelFormat::A2B10G10R10_UNORM;
        }
        return out;
    case 0x0Cu: /* R16G16 */
        out.block_bytes = 4u;
        if (r_type == 7u) {
            out.vk_format = VK_FORMAT_R16G16_SFLOAT;
            out.shader_format = Shader::TexturePixelFormat::R16G16_FLOAT;
        } else if (r_type == 4u) {
            out.vk_format = VK_FORMAT_R16G16_UINT;
            out.shader_format = Shader::TexturePixelFormat::R16G16_UINT;
            out.is_integer = true;
        } else if (r_type == 3u) {
            out.vk_format = VK_FORMAT_R16G16_SINT;
            out.shader_format = Shader::TexturePixelFormat::R16G16_SINT;
            out.is_integer = true;
        } else if (r_type == 1u) {
            out.vk_format = VK_FORMAT_R16G16_SNORM;
            out.shader_format = Shader::TexturePixelFormat::R16G16_SNORM;
        } else {
            out.vk_format = VK_FORMAT_R16G16_UNORM;
            out.shader_format = Shader::TexturePixelFormat::R16G16_UNORM;
        }
        return out;
    case 0x0Du: /* G8R24 */
    case 0x0Eu: /* G24R8 */
    case 0x29u: /* Z24S8 */
    case 0x2Au: /* X8Z24 */
    case 0x2Bu: /* S8Z24 */
        out.block_bytes = 4u;
        out.vk_format = VK_FORMAT_D24_UNORM_S8_UINT;
        out.shader_format = Shader::TexturePixelFormat::D24_UNORM_S8_UINT;
        out.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        return out;
    case 0x0Fu: /* R32 */
        out.block_bytes = 4u;
        if (r_type == 4u) {
            out.vk_format = VK_FORMAT_R32_UINT;
            out.shader_format = Shader::TexturePixelFormat::R32_UINT;
            out.is_integer = true;
        } else if (r_type == 3u) {
            out.vk_format = VK_FORMAT_R32_SINT;
            out.shader_format = Shader::TexturePixelFormat::R32_SINT;
            out.is_integer = true;
        } else {
            out.vk_format = VK_FORMAT_R32_SFLOAT;
            out.shader_format = Shader::TexturePixelFormat::R32_FLOAT;
        }
        return out;
    case 0x10u: /* BC6H_S16 */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 16u;
        out.vk_format = VK_FORMAT_BC6H_SFLOAT_BLOCK;
        out.shader_format = Shader::TexturePixelFormat::BC6H_SFLOAT;
        return out;
    case 0x11u: /* BC6H_U16 */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 16u;
        out.vk_format = VK_FORMAT_BC6H_UFLOAT_BLOCK;
        out.shader_format = Shader::TexturePixelFormat::BC6H_UFLOAT;
        return out;
    case 0x12u: /* A4B4G4R4 */
        out.block_bytes = 2u;
        out.vk_format = VK_FORMAT_R4G4B4A4_UNORM_PACK16;
        out.shader_format = Shader::TexturePixelFormat::A4B4G4R4_UNORM;
        return out;
    case 0x14u: /* A1B5G5R5 */
        out.block_bytes = 2u;
        out.vk_format = VK_FORMAT_A1R5G5B5_UNORM_PACK16;
        out.shader_format = Shader::TexturePixelFormat::A1B5G5R5_UNORM;
        return out;
    case 0x15u: /* B5G6R5 */
        out.block_bytes = 2u;
        out.vk_format = VK_FORMAT_R5G6B5_UNORM_PACK16;
        out.shader_format = Shader::TexturePixelFormat::R5G6B5_UNORM;
        return out;
    case 0x17u: /* BC7U */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 16u;
        out.vk_format = is_srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
        out.shader_format = is_srgb ? Shader::TexturePixelFormat::BC7_SRGB
                                    : Shader::TexturePixelFormat::BC7_UNORM;
        return out;
    case 0x18u: /* G8R8 (R8G8) */
        out.block_bytes = 2u;
        if (r_type == 4u) {
            out.vk_format = VK_FORMAT_R8G8_UINT;
            out.shader_format = Shader::TexturePixelFormat::R8G8_UINT;
            out.is_integer = true;
        } else if (r_type == 3u) {
            out.vk_format = VK_FORMAT_R8G8_SINT;
            out.shader_format = Shader::TexturePixelFormat::R8G8_SINT;
            out.is_integer = true;
        } else if (r_type == 1u) {
            out.vk_format = VK_FORMAT_R8G8_SNORM;
            out.shader_format = Shader::TexturePixelFormat::R8G8_SNORM;
        } else {
            out.vk_format = VK_FORMAT_R8G8_UNORM;
            out.shader_format = Shader::TexturePixelFormat::R8G8_UNORM;
        }
        return out;
    case 0x1Bu: /* R16 */
        out.block_bytes = 2u;
        if (r_type == 7u) {
            out.vk_format = VK_FORMAT_R16_SFLOAT;
            out.shader_format = Shader::TexturePixelFormat::R16_FLOAT;
        } else if (r_type == 4u) {
            out.vk_format = VK_FORMAT_R16_UINT;
            out.shader_format = Shader::TexturePixelFormat::R16_UINT;
            out.is_integer = true;
        } else if (r_type == 3u) {
            out.vk_format = VK_FORMAT_R16_SINT;
            out.shader_format = Shader::TexturePixelFormat::R16_SINT;
            out.is_integer = true;
        } else if (r_type == 1u) {
            out.vk_format = VK_FORMAT_R16_SNORM;
            out.shader_format = Shader::TexturePixelFormat::R16_SNORM;
        } else {
            out.vk_format = VK_FORMAT_R16_UNORM;
            out.shader_format = Shader::TexturePixelFormat::R16_UNORM;
        }
        return out;
    case 0x1Du: /* R8 */
        out.block_bytes = 1u;
        if (r_type == 4u) {
            out.vk_format = VK_FORMAT_R8_UINT;
            out.shader_format = Shader::TexturePixelFormat::R8_UINT;
            out.is_integer = true;
        } else if (r_type == 3u) {
            out.vk_format = VK_FORMAT_R8_SINT;
            out.shader_format = Shader::TexturePixelFormat::R8_SINT;
            out.is_integer = true;
        } else if (r_type == 1u) {
            out.vk_format = VK_FORMAT_R8_SNORM;
            out.shader_format = Shader::TexturePixelFormat::R8_SNORM;
        } else {
            out.vk_format = VK_FORMAT_R8_UNORM;
            out.shader_format = Shader::TexturePixelFormat::R8_UNORM;
        }
        return out;
    case 0x20u: /* E5B9G9R9 */
        out.block_bytes = 4u;
        out.vk_format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        out.shader_format = Shader::TexturePixelFormat::E5B9G9R9_FLOAT;
        return out;
    case 0x21u: /* B10G11R11 */
        out.block_bytes = 4u;
        out.vk_format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        out.shader_format = Shader::TexturePixelFormat::B10G11R11_FLOAT;
        return out;
    case 0x24u: /* BC1 */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 8u;
        out.vk_format = is_srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        out.shader_format = is_srgb ? Shader::TexturePixelFormat::BC1_RGBA_SRGB
                                    : Shader::TexturePixelFormat::BC1_RGBA_UNORM;
        return out;
    case 0x25u: /* BC2 */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 16u;
        out.vk_format = is_srgb ? VK_FORMAT_BC2_SRGB_BLOCK : VK_FORMAT_BC2_UNORM_BLOCK;
        out.shader_format = is_srgb ? Shader::TexturePixelFormat::BC2_SRGB
                                    : Shader::TexturePixelFormat::BC2_UNORM;
        return out;
    case 0x26u: /* BC3 */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 16u;
        out.vk_format = is_srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
        out.shader_format = is_srgb ? Shader::TexturePixelFormat::BC3_SRGB
                                    : Shader::TexturePixelFormat::BC3_UNORM;
        return out;
    case 0x27u: /* BC4 */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 8u;
        out.vk_format = r_type == 1u ? VK_FORMAT_BC4_SNORM_BLOCK : VK_FORMAT_BC4_UNORM_BLOCK;
        out.shader_format = r_type == 1u ? Shader::TexturePixelFormat::BC4_SNORM
                                         : Shader::TexturePixelFormat::BC4_UNORM;
        return out;
    case 0x28u: /* BC5 */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 16u;
        out.vk_format = r_type == 1u ? VK_FORMAT_BC5_SNORM_BLOCK : VK_FORMAT_BC5_UNORM_BLOCK;
        out.shader_format = r_type == 1u ? Shader::TexturePixelFormat::BC5_SNORM
                                         : Shader::TexturePixelFormat::BC5_UNORM;
        return out;
    case 0x2Fu: /* Z32 */
        out.block_bytes = 4u;
        out.vk_format = VK_FORMAT_D32_SFLOAT;
        out.shader_format = Shader::TexturePixelFormat::D32_FLOAT;
        out.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        return out;
    case 0x30u: /* Z32_X24S8 */
        out.block_bytes = 8u;
        out.vk_format = VK_FORMAT_D32_SFLOAT;
        out.shader_format = Shader::TexturePixelFormat::D32_FLOAT_S8_UINT;
        out.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        out.compact_d32s8_to_d32 = true;
        return out;
    case 0x3Au: /* Z16 */
        out.block_bytes = 2u;
        out.vk_format = VK_FORMAT_D16_UNORM;
        out.shader_format = Shader::TexturePixelFormat::D16_UNORM;
        out.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        return out;
    case 0x40u:
        set_astc(4u, 4u, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_4X4_UNORM, Shader::TexturePixelFormat::ASTC_2D_4X4_SRGB);
        return out;
    case 0x41u:
        set_astc(5u, 5u, VK_FORMAT_ASTC_5x5_UNORM_BLOCK, VK_FORMAT_ASTC_5x5_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_5X5_UNORM, Shader::TexturePixelFormat::ASTC_2D_5X5_SRGB);
        return out;
    case 0x42u:
        set_astc(6u, 6u, VK_FORMAT_ASTC_6x6_UNORM_BLOCK, VK_FORMAT_ASTC_6x6_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_6X6_UNORM, Shader::TexturePixelFormat::ASTC_2D_6X6_SRGB);
        return out;
    case 0x44u:
        set_astc(8u, 8u, VK_FORMAT_ASTC_8x8_UNORM_BLOCK, VK_FORMAT_ASTC_8x8_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_8X8_UNORM, Shader::TexturePixelFormat::ASTC_2D_8X8_SRGB);
        return out;
    case 0x45u:
        set_astc(10u, 10u, VK_FORMAT_ASTC_10x10_UNORM_BLOCK, VK_FORMAT_ASTC_10x10_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_10X10_UNORM, Shader::TexturePixelFormat::ASTC_2D_10X10_SRGB);
        return out;
    case 0x46u:
        set_astc(12u, 12u, VK_FORMAT_ASTC_12x12_UNORM_BLOCK, VK_FORMAT_ASTC_12x12_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_12X12_UNORM, Shader::TexturePixelFormat::ASTC_2D_12X12_SRGB);
        return out;
    case 0x50u:
        set_astc(5u, 4u, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, VK_FORMAT_ASTC_5x4_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_5X4_UNORM, Shader::TexturePixelFormat::ASTC_2D_5X4_SRGB);
        return out;
    case 0x51u:
        set_astc(6u, 5u, VK_FORMAT_ASTC_6x5_UNORM_BLOCK, VK_FORMAT_ASTC_6x5_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_6X5_UNORM, Shader::TexturePixelFormat::ASTC_2D_6X5_SRGB);
        return out;
    case 0x52u:
        set_astc(8u, 6u, VK_FORMAT_ASTC_8x6_UNORM_BLOCK, VK_FORMAT_ASTC_8x6_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_8X6_UNORM, Shader::TexturePixelFormat::ASTC_2D_8X6_SRGB);
        return out;
    case 0x53u:
        set_astc(10u, 8u, VK_FORMAT_ASTC_10x8_UNORM_BLOCK, VK_FORMAT_ASTC_10x8_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_10X8_UNORM, Shader::TexturePixelFormat::ASTC_2D_10X8_SRGB);
        return out;
    case 0x54u:
        set_astc(12u, 10u, VK_FORMAT_ASTC_12x10_UNORM_BLOCK, VK_FORMAT_ASTC_12x10_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_12X10_UNORM, Shader::TexturePixelFormat::ASTC_2D_12X10_SRGB);
        return out;
    case 0x55u:
        set_astc(8u, 5u, VK_FORMAT_ASTC_8x5_UNORM_BLOCK, VK_FORMAT_ASTC_8x5_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_8X5_UNORM, Shader::TexturePixelFormat::ASTC_2D_8X5_SRGB);
        return out;
    case 0x56u:
        set_astc(10u, 5u, VK_FORMAT_ASTC_10x5_UNORM_BLOCK, VK_FORMAT_ASTC_10x5_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_10X5_UNORM, Shader::TexturePixelFormat::ASTC_2D_10X5_SRGB);
        return out;
    case 0x57u:
        set_astc(10u, 6u, VK_FORMAT_ASTC_10x6_UNORM_BLOCK, VK_FORMAT_ASTC_10x6_SRGB_BLOCK,
                 Shader::TexturePixelFormat::ASTC_2D_10X6_UNORM, Shader::TexturePixelFormat::ASTC_2D_10X6_SRGB);
        return out;
    default:
        break;
    }

    return out;
}

Shader::TextureType DecodeTicTextureType(const uint32_t tic[8]) noexcept {
    const uint32_t header_version = (tic[2] >> 21) & 7u;
    if (header_version == 0u && (tic[0] & 0x7Fu) != 0u) {
        return Shader::TextureType::Buffer;
    }
    const uint32_t ttype = (tic[4] >> 23) & 0xFu;
    switch (ttype) {
    case 0u: return Shader::TextureType::Color1D;
    case 1u:
    case 7u: return Shader::TextureType::Color2D;
    case 2u: return Shader::TextureType::Color3D;
    case 3u: return Shader::TextureType::ColorCube;
    case 4u: return Shader::TextureType::ColorArray1D;
    case 5u: return Shader::TextureType::ColorArray2D;
    case 6u: return Shader::TextureType::Buffer;
    case 8u: return Shader::TextureType::ColorArrayCube;
    default: return Shader::TextureType::Color2D;
    }
}

VkComponentSwizzle MapTicSwizzle(uint32_t src, bool is_depth) noexcept {
    switch (src & 7u) {
    case 0u: return VK_COMPONENT_SWIZZLE_ZERO;
    case 2u: return VK_COMPONENT_SWIZZLE_R;
    case 3u: return is_depth ? VK_COMPONENT_SWIZZLE_R : VK_COMPONENT_SWIZZLE_G;
    case 4u: return VK_COMPONENT_SWIZZLE_B;
    case 5u: return VK_COMPONENT_SWIZZLE_A;
    case 6u:
    case 7u: return VK_COMPONENT_SWIZZLE_ONE;
    default: return VK_COMPONENT_SWIZZLE_IDENTITY;
    }
}

class MaxwellGraphicsEnv final : public Shader::Environment {
public:
    MaxwellGraphicsEnv(const EdenVkMaxwellGpu *gpu_in,
                       uint32_t stage_idx_in,
                       Shader::Stage stage_in,
                       const Shader::ProgramHeader &sph_in,
                       uint64_t program_base_in,
                       u32 start_address_in,
                       u32 cached_base_in,
                       std::span<const u64> code_words)
        : gpu_{gpu_in},
          stage_idx_{stage_idx_in},
          program_base_{program_base_in},
          cached_base_{cached_base_in},
          code_{code_words} {
        stage = stage_in;
        sph = sph_in;
        start_address = start_address_in;
        is_proprietary_driver = (TextureBoundBuffer() == 2u);
    }

    [[nodiscard]] u64 ReadInstruction(u32 address) override {
        if (address >= cached_base_ && ((address - cached_base_) / sizeof(u64)) < code_.size()) {
            return code_[(address - cached_base_) / sizeof(u64)];
        }
        u64 insn = 0ULL;
        if (gpu_ && program_base_ <= UINT64_MAX - address) {
            (void)CopyFromGpuVa(gpu_, program_base_ + address, &insn, sizeof(insn));
        }
        return insn;
    }

    [[nodiscard]] u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override {
        if (!gpu_ || stage_idx_ >= gpu_->cbufs.size() || cbuf_index >= gpu_->cbufs[stage_idx_].size()) {
            return 0;
        }
        const auto &cb = gpu_->cbufs[stage_idx_][cbuf_index];
        if (!cb.enabled || cb.addr == 0 || static_cast<uint64_t>(cbuf_offset) + 4ULL > cb.size ||
            cb.addr > UINT64_MAX - cbuf_offset) {
            return 0;
        }
        u32 val = 0;
        (void)CopyFromGpuVa(gpu_, cb.addr + cbuf_offset, &val, sizeof(val));
        return val;
    }

    [[nodiscard]] Shader::TextureType ReadTextureType(u32 raw_handle) override {
        uint32_t tic[8]{};
        if (!ReadTicEntry(raw_handle, tic)) {
            return Shader::TextureType::Color2D;
        }
        return DecodeTicTextureType(tic);
    }

    [[nodiscard]] Shader::TexturePixelFormat ReadTexturePixelFormat(u32 raw_handle) override {
        uint32_t tic[8]{};
        if (!ReadTicEntry(raw_handle, tic)) {
            return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
        }
        return DecodeTicFormat(tic).shader_format;
    }

    [[nodiscard]] bool IsTexturePixelFormatInteger(u32 raw_handle) override {
        uint32_t tic[8]{};
        if (!ReadTicEntry(raw_handle, tic)) {
            return false;
        }
        return DecodeTicFormat(tic).is_integer;
    }

    [[nodiscard]] u32 ReadViewportTransformState() override {
        return 1u;
    }

    [[nodiscard]] u32 TextureBoundBuffer() const override {
        return gpu_ ? gpu_->tex_cbuf_index : 0u;
    }

    [[nodiscard]] u32 LocalMemorySize() const override {
        return static_cast<u32>(sph.LocalMemorySize()) + sph.common3.shader_local_memory_crs_size;
    }

    [[nodiscard]] u32 SharedMemorySize() const override {
        return 0;
    }

    [[nodiscard]] std::array<u32, 3> WorkgroupSize() const override {
        return {1, 1, 1};
    }

    [[nodiscard]] bool HasHLEMacroState() const override {
        return false;
    }

    [[nodiscard]] std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank,
                                                                               u32 offset) override {
        (void)bank;
        (void)offset;
        return std::nullopt;
    }

    void Dump(u64 pipeline_hash, u64 shader_hash) override {
        (void)pipeline_hash;
        (void)shader_hash;
    }

private:
    bool ReadTicEntry(u32 raw_handle, uint32_t out_tic[8]) const {
        if (!gpu_ || gpu_->tic_addr == 0) {
            return false;
        }
        const uint32_t tic_idx = raw_handle & 0xFFFFFu;
        if (gpu_->tic_limit != 0u && tic_idx > gpu_->tic_limit) {
            return false;
        }
        const uint64_t off = static_cast<uint64_t>(tic_idx) * 32ULL;
        if (gpu_->tic_addr > UINT64_MAX - off) {
            return false;
        }
        return CopyFromGpuVa(gpu_, gpu_->tic_addr + off, out_tic, 32ULL);
    }

    const EdenVkMaxwellGpu *gpu_;
    uint32_t stage_idx_;
    uint64_t program_base_;
    u32 cached_base_;
    std::span<const u64> code_;
};

VkFormat MapMaxwellRtFormatPure(uint32_t rt_fmt, bool framebuffer_srgb = true) noexcept {
    switch (rt_fmt) {
    case 0xC0u:
    case 0xC3u:
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 0xC6u:
        return VK_FORMAT_R16G16B16A16_UNORM;
    case 0xCAu:
    case 0xCEu:
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 0xCBu:
        return VK_FORMAT_R32G32_SFLOAT;
    case 0xD1u:
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 0xDAu:
        return VK_FORMAT_R16G16_UNORM;
    case 0xDBu:
        return VK_FORMAT_R16G16_SNORM;
    case 0xDEu:
        return VK_FORMAT_R16G16_SFLOAT;
    case 0xE0u:
        return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case 0xE5u:
        return VK_FORMAT_R32_SFLOAT;
    case 0xE8u:
        return VK_FORMAT_R5G6B5_UNORM_PACK16;
    case 0xEAu:
        return VK_FORMAT_R8G8_UNORM;
    case 0xEBu:
        return VK_FORMAT_R8G8_SNORM;
    case 0xEEu:
        return VK_FORMAT_R16_UNORM;
    case 0xEFu:
        return VK_FORMAT_R16_SNORM;
    case 0xF2u:
        return VK_FORMAT_R16_SFLOAT;
    case 0xF3u:
        return VK_FORMAT_R8_UNORM;
    case 0xF4u:
        return VK_FORMAT_R8_SNORM;
    case 0xD0u:
    case 0xD6u:
    case 0xE7u:
        return framebuffer_srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    case 0xC7u:
    case 0xCFu:
    case 0xD5u:
    case 0xE6u:
    default:
        return VK_FORMAT_R8G8B8A8_UNORM;
    }
}

uint32_t MaxwellRtFormatBpp(uint32_t rt_fmt) noexcept {
    switch (rt_fmt) {
    case 0xC0u:
    case 0xC3u:
        return 16u;
    case 0xC6u:
    case 0xCAu:
    case 0xCBu:
    case 0xCEu:
        return 8u;
    case 0xE8u:
    case 0xEAu:
    case 0xEBu:
    case 0xEEu:
    case 0xEFu:
    case 0xF2u:
        return 2u;
    case 0xF3u:
    case 0xF4u:
        return 1u;
    default:
        return 4u;
    }
}

VkFormat MapMaxwellRtFormat(
    VkPhysicalDevice phys,
    uint32_t rt_fmt,
    bool framebuffer_srgb = true,
    EdenVkMaxwellGpu *gpu = nullptr
) noexcept {
    const VkFormat fmt = MapMaxwellRtFormatPure(rt_fmt, framebuffer_srgb);
    if (fmt == VK_FORMAT_R8G8B8A8_UNORM || !phys || !vkGetPhysicalDeviceFormatProperties) {
        return fmt;
    }
    if (gpu) {
        const uint32_t fkey = static_cast<uint32_t>(fmt);
        if (auto it = gpu->rt_fmt_support_cache.find(fkey); it != gpu->rt_fmt_support_cache.end()) {
            return it->second ? fmt : VK_FORMAT_R8G8B8A8_UNORM;
        }
    }
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(phys, fmt, &fp);
    constexpr VkFormatFeatureFlags kReq =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
    const bool ok = ((fp.optimalTilingFeatures & kReq) == kReq);
    if (gpu) {
        gpu->rt_fmt_support_cache.emplace(static_cast<uint32_t>(fmt), ok);
    }
    return ok ? fmt : VK_FORMAT_R8G8B8A8_UNORM;
}

VkFormat MapMaxwellDepthFormat(
    VkPhysicalDevice phys,
    uint32_t depth_fmt,
    EdenVkMaxwellGpu *gpu = nullptr
) noexcept {
    if (depth_fmt == 0x13u) {
        if (!phys || !vkGetPhysicalDeviceFormatProperties) {
            return VK_FORMAT_D16_UNORM;
        }
        if (gpu && gpu->d16_depth_support != 0u) {
            return (gpu->d16_depth_support == 2u) ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT;
        }
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(phys, VK_FORMAT_D16_UNORM, &fp);
        constexpr VkFormatFeatureFlags kReq =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        const bool ok = ((fp.optimalTilingFeatures & kReq) == kReq);
        if (gpu) {
            gpu->d16_depth_support = ok ? 2u : 1u;
        }
        if (ok) {
            return VK_FORMAT_D16_UNORM;
        }
    }
    return VK_FORMAT_D32_SFLOAT;
}

uint64_t HashMrtFormats(
    uint32_t mrt_count,
    const VkFormat *color_fmts,
    VkFormat depth_vk_format = VK_FORMAT_D32_SFLOAT
) noexcept {
    mrt_count = std::clamp(mrt_count, 1u, kMaxMrtCount);
    uint64_t h = 14695981039346656037ULL;
    h = HashMix64(h, &mrt_count, sizeof(mrt_count));
    for (uint32_t i = 0u; i < mrt_count; i++) {
        const VkFormat fmt = color_fmts ? color_fmts[i] : VK_FORMAT_R8G8B8A8_UNORM;
        h = HashMix64(h, &fmt, sizeof(fmt));
    }
    h = HashMix64(h, &depth_vk_format, sizeof(depth_vk_format));
    return h;
}

uint64_t ComputeBlockLinearSurfaceSize(
    uint32_t width_bytes,
    uint32_t height,
    uint32_t depth,
    uint32_t gob_h_log2,
    uint32_t gob_d_log2
) noexcept {
    const uint32_t h_log2 = std::min(gob_h_log2, 5u);
    const uint32_t d_log2 = std::min(gob_d_log2, 5u);
    const uint32_t width_gobs = std::max(1u, (width_bytes + 63u) / 64u);
    const uint32_t block_h_gobs = 1u << h_log2;
    const uint32_t block_d_gobs = 1u << d_log2;
    const uint32_t height_blocks = std::max(
        1u, (std::max(1u, height) + (8u * block_h_gobs - 1u)) / (8u * block_h_gobs));
    const uint32_t depth_blocks = std::max(
        1u, (std::max(1u, depth) + (block_d_gobs - 1u)) / block_d_gobs);
    const uint64_t block_bytes = 512ULL * block_h_gobs * block_d_gobs;
    return static_cast<uint64_t>(width_gobs) * height_blocks * depth_blocks * block_bytes;
}

size_t ComputeBlockLinearOffset(
    uint32_t x_byte,
    uint32_t y,
    uint32_t z,
    uint32_t width_bytes,
    uint32_t height,
    uint32_t gob_h_log2,
    uint32_t gob_d_log2
) noexcept {
    const uint32_t h_log2 = std::min(gob_h_log2, 5u);
    const uint32_t d_log2 = std::min(gob_d_log2, 5u);
    const uint32_t block_h_gobs = 1u << h_log2;
    const uint32_t block_d_gobs = 1u << d_log2;
    const uint32_t width_gobs = std::max(1u, (width_bytes + 63u) / 64u);
    const uint32_t height_blocks = std::max(
        1u, (std::max(1u, height) + (8u * block_h_gobs - 1u)) / (8u * block_h_gobs));
    const uint32_t block_x = x_byte >> 6;
    const uint32_t block_y = y >> (3u + h_log2);
    const uint32_t block_z = z >> d_log2;
    const uint32_t gob_y = (y >> 3) & (block_h_gobs - 1u);
    const uint32_t gob_z = z & (block_d_gobs - 1u);
    const uint32_t x_in_gob = x_byte & 63u;
    const uint32_t y_in_gob = y & 7u;
    const uint32_t intra_gob = ((x_in_gob & 0x20u) << 3) |
                               ((x_in_gob & 0x10u) << 1) |
                               ((y_in_gob & 6u) << 5) |
                               ((y_in_gob & 1u) << 4) |
                               (x_in_gob & 0x0Fu);
    const size_t block_index =
        (static_cast<size_t>(block_z) * height_blocks + block_y) * width_gobs + block_x;
    const size_t block_bytes = static_cast<size_t>(512u) * block_h_gobs * block_d_gobs;
    const size_t gob_in_block = static_cast<size_t>(gob_z) * block_h_gobs + gob_y;
    return block_index * block_bytes + gob_in_block * 512u + intra_gob;
}

void DeswizzleBlockLinear2D(
    const uint8_t *src,
    size_t src_bytes,
    uint8_t *dst,
    uint32_t width_blocks,
    uint32_t height_blocks,
    uint32_t bpp_block,
    uint32_t block_height_log2
) {
    const uint32_t block_h_gobs = 1u << std::min(block_height_log2, 5u);
    const uint32_t row_bytes = width_blocks * bpp_block;
    const uint32_t width_gobs = std::max(1u, (row_bytes + 63u) / 64u);
    const uint32_t gob_stride = 512u * block_h_gobs;
    const uint32_t shift_y = 3u + std::min(block_height_log2, 5u);

    for (uint32_t y = 0; y < height_blocks; y++) {
        const uint32_t block_y = y >> shift_y;
        const uint32_t gob_y = (y >> 3) & (block_h_gobs - 1u);
        const uint32_t y_in_gob = y & 7u;
        const uint32_t y_off = ((y_in_gob & 6u) << 5) | ((y_in_gob & 1u) << 4);
        uint8_t *dst_row = dst + static_cast<size_t>(y) * row_bytes;

        for (uint32_t x_byte = 0; x_byte < row_bytes; x_byte += 16u) {
            const uint32_t chunk = std::min(16u, row_bytes - x_byte);
            const uint32_t block_x = x_byte >> 6;
            const uint32_t x_in_gob = x_byte & 63u;
            const uint32_t intra_gob = ((x_in_gob & 0x20u) << 3) |
                                       ((x_in_gob & 0x10u) << 1) |
                                       (x_in_gob & 0x0Fu) |
                                       y_off;
            const size_t src_off = static_cast<size_t>(block_y * width_gobs + block_x) * gob_stride +
                                   static_cast<size_t>(gob_y) * 512u + intra_gob;
            if (src_off + chunk <= src_bytes) {
                std::memcpy(dst_row + x_byte, src + src_off, chunk);
            }
        }
    }
}

void DestroyCachedRenderTarget(VkDevice dev, VmaAllocator alloc, CachedRenderTarget &rt) {
    for (auto &[_, proxy] : rt.swizzled_proxies) {
        if (proxy.sampler) vkDestroySampler(dev, proxy.sampler, nullptr);
        if (proxy.view) vkDestroyImageView(dev, proxy.view, nullptr);
        if (proxy.alloc != VK_NULL_HANDLE && proxy.image != VK_NULL_HANDLE && alloc) {
            vmaDestroyImage(alloc, proxy.image, proxy.alloc);
        }
    }
    rt.swizzled_proxies.clear();
    if (rt.framebuffer) {
        vkDestroyFramebuffer(dev, rt.framebuffer, nullptr);
        rt.framebuffer = VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < kMaxMrtCount; i++) {
        if (rt.owns_color[i]) {
            if (rt.color_views[i]) {
                vkDestroyImageView(dev, rt.color_views[i], nullptr);
            }
            if (rt.color_images[i] && alloc) {
                vmaDestroyImage(alloc, rt.color_images[i], rt.color_allocs[i]);
            }
        }
        rt.color_views[i] = VK_NULL_HANDLE;
        rt.color_images[i] = VK_NULL_HANDLE;
        rt.color_allocs[i] = VK_NULL_HANDLE;
        rt.owns_color[i] = true;
        rt.color_keys[i] = {};
    }
    if (rt.owns_depth) {
        if (rt.depth_view) {
            vkDestroyImageView(dev, rt.depth_view, nullptr);
        }
        if (rt.depth_image && alloc) {
            vmaDestroyImage(alloc, rt.depth_image, rt.depth_alloc);
        }
    }
    rt.depth_view = VK_NULL_HANDLE;
    rt.depth_image = VK_NULL_HANDLE;
    rt.depth_alloc = VK_NULL_HANDLE;
    rt.depth_vk_format = VK_FORMAT_D32_SFLOAT;
    rt.owns_depth = true;
    rt.shared_depth_key = {};
    rt.color_vk_formats.fill(VK_FORMAT_R8G8B8A8_UNORM);
    rt.color_addrs.fill(0ULL);
    rt.depth_addr = 0ULL;
    rt.initialized = false;
    rt.color_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    rt.depth_layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

void DestroyCachedDepthTarget(VkDevice dev, VmaAllocator alloc, CachedDepthTarget &dt) {
    for (auto &[_, proxy] : dt.swizzled_proxies) {
        if (proxy.sampler) vkDestroySampler(dev, proxy.sampler, nullptr);
        if (proxy.view) vkDestroyImageView(dev, proxy.view, nullptr);
        if (proxy.alloc != VK_NULL_HANDLE && proxy.image != VK_NULL_HANDLE && alloc) {
            vmaDestroyImage(alloc, proxy.image, proxy.alloc);
        }
    }
    dt.swizzled_proxies.clear();
    if (dt.view) {
        vkDestroyImageView(dev, dt.view, nullptr);
        dt.view = VK_NULL_HANDLE;
    }
    if (dt.image && alloc) {
        vmaDestroyImage(alloc, dt.image, dt.alloc);
        dt.image = VK_NULL_HANDLE;
        dt.alloc = VK_NULL_HANDLE;
    }
    dt.initialized = false;
    dt.layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

void DestroyCachedColorTarget(VkDevice dev, VmaAllocator alloc, CachedColorTarget &ct) {
    for (auto &[_, proxy] : ct.swizzled_proxies) {
        if (proxy.sampler) vkDestroySampler(dev, proxy.sampler, nullptr);
        if (proxy.view) vkDestroyImageView(dev, proxy.view, nullptr);
        if (proxy.alloc != VK_NULL_HANDLE && proxy.image != VK_NULL_HANDLE && alloc) {
            vmaDestroyImage(alloc, proxy.image, proxy.alloc);
        }
    }
    ct.swizzled_proxies.clear();
    if (ct.view) {
        vkDestroyImageView(dev, ct.view, nullptr);
        ct.view = VK_NULL_HANDLE;
    }
    if (ct.image && alloc) {
        vmaDestroyImage(alloc, ct.image, ct.alloc);
        ct.image = VK_NULL_HANDLE;
        ct.alloc = VK_NULL_HANDLE;
    }
    ct.initialized = false;
    ct.layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

void DestroyAllCachedRenderTargets(EdenVkMaxwellGpu *gpu) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device) {
        return;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    for (auto &[_, rt] : gpu->rt_cache) {
        DestroyCachedRenderTarget(dev, gpu->allocator, rt);
    }
    gpu->rt_cache.clear();
    gpu->rt_va_to_cache_key.clear();
    gpu->rt_cpu_va_to_cache_key.clear();
    gpu->rt_att_va_map.clear();
    gpu->rt_att_cpu_va_map.clear();
    gpu->rt_att_ptrs_by_va.clear();
    gpu->rt_att_ptrs_by_cpu_va.clear();
    for (auto &[_, dt] : gpu->depth_cache) {
        DestroyCachedDepthTarget(dev, gpu->allocator, dt);
    }
    gpu->depth_cache.clear();
    gpu->depth_va_to_key.clear();
    gpu->depth_cpu_va_to_key.clear();
    for (auto &[_, ct] : gpu->color_cache) {
        DestroyCachedColorTarget(dev, gpu->allocator, ct);
    }
    gpu->color_cache.clear();
    gpu->color_va_to_key.clear();
    gpu->color_cpu_va_to_key.clear();
    gpu->color_ptrs_by_va.clear();
    gpu->color_ptrs_by_cpu_va.clear();
    gpu->framebuffer = VK_NULL_HANDLE;
    gpu->color_images.fill(VK_NULL_HANDLE);
    gpu->color_allocs.fill(VK_NULL_HANDLE);
    gpu->color_views.fill(VK_NULL_HANDLE);
    gpu->depth_image = VK_NULL_HANDLE;
    gpu->depth_alloc = VK_NULL_HANDLE;
    gpu->depth_view = VK_NULL_HANDLE;
    gpu->target_w = 0;
    gpu->target_h = 0;
    gpu->target_mrt_count = 1;
    gpu->target_initialized = false;
    gpu->has_active_rt = false;
    gpu->active_rt_key = {};
    gpu->rt_state_clean = false;
    gpu->active_rt_ptr = nullptr;
    gpu->has_active_depth = false;
    gpu->active_depth_key = {};
    gpu->batch_static_tex_cache.clear();
    gpu->batch_static_tex_by_page.clear();
    gpu->batch_static_tex_large.clear();
    gpu->batch_static_tex_by_tic.clear();
    gpu->batch_static_tex_by_tsc.clear();
    gpu->batch_static_tex_page_mask.Reset();
    gpu->batch_static_tex_max_tic_idx = 0u;
    gpu->batch_static_tex_max_tsc_idx = 0u;
    gpu->batch_static_tex_tic_buckets = 0ULL;
    gpu->batch_static_tex_tsc_buckets = 0ULL;
    gpu->tex_static_gen++;
    gpu->tex_rt_gen++;
}

void DestroyRenderTarget(EdenVkMaxwellGpu *gpu) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device) {
        return;
    }
    DestroyAllCachedRenderTargets(gpu);
    if (gpu->staging_buf && gpu->allocator) {
        vmaDestroyBuffer(gpu->allocator, gpu->staging_buf, gpu->staging_alloc);
        gpu->staging_buf = VK_NULL_HANDLE;
        gpu->staging_alloc = VK_NULL_HANDLE;
        gpu->staging_info = {};
        gpu->staging_cap = 0;
    }
}

bool FlushPendingDraws(EdenVkMaxwellGpu *gpu);
bool EnsureBatchCmdOpen(EdenVkMaxwellGpu *gpu);
void MarkAllBatchSlotsIdle(EdenVkMaxwellGpu *gpu);

bool EnsureStagingBuffer(EdenVkMaxwellGpu *gpu, VkDeviceSize need_bytes) {
    if (!gpu || !gpu->allocator || need_bytes == 0) {
        return false;
    }
    if (gpu->staging_buf && gpu->staging_cap >= need_bytes && gpu->staging_info.pMappedData) {
        return true;
    }
    if (gpu->staging_buf) {
        (void)FlushPendingDraws(gpu);
        vkDeviceWaitIdle(static_cast<VkDevice>(gpu->vk_ctx->device));
        MarkAllBatchSlotsIdle(gpu);
        vmaDestroyBuffer(gpu->allocator, gpu->staging_buf, gpu->staging_alloc);
        gpu->staging_buf = VK_NULL_HANDLE;
        gpu->staging_alloc = VK_NULL_HANDLE;
        gpu->staging_info = {};
        gpu->staging_cap = 0;
    }
    VkDeviceSize alloc_sz = std::max<VkDeviceSize>(need_bytes, 4096ULL);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = alloc_sz;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo salloc{};
    salloc.usage = VMA_MEMORY_USAGE_AUTO;
    salloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                   VMA_ALLOCATION_CREATE_MAPPED_BIT;
    salloc.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (vmaCreateBuffer(gpu->allocator, &bci, &salloc, &gpu->staging_buf,
                        &gpu->staging_alloc, &gpu->staging_info) != VK_SUCCESS ||
        !gpu->staging_info.pMappedData) {
        if (gpu->staging_buf) {
            vmaDestroyBuffer(gpu->allocator, gpu->staging_buf, gpu->staging_alloc);
            gpu->staging_buf = VK_NULL_HANDLE;
            gpu->staging_alloc = VK_NULL_HANDLE;
        }
        return false;
    }
    gpu->staging_cap = alloc_sz;
    return true;
}

void EraseBatchWrittenAddr(EdenVkMaxwellGpu *gpu, uint64_t addr) {
    if (!gpu || addr == 0ULL) {
        return;
    }
    gpu->batch_written_rt_addrs.erase(
        std::remove(gpu->batch_written_rt_addrs.begin(),
                    gpu->batch_written_rt_addrs.end(), addr),
        gpu->batch_written_rt_addrs.end());
}

void SaveBatchSlot(EdenVkMaxwellGpu *gpu, uint32_t idx) {
    if (!gpu || idx >= EdenVkMaxwellGpu::kBatchRingSize) {
        return;
    }
    auto &slot = gpu->batch_ring[idx];
    slot.draw_cmd_pool = gpu->draw_cmd_pool;
    slot.draw_cmd_buf = gpu->draw_cmd_buf;
    slot.batch_desc_pool = gpu->batch_desc_pool;
    slot.ssbo_buf = gpu->ssbo_buf;
    slot.ssbo_alloc = gpu->ssbo_alloc;
    slot.ssbo_info = gpu->ssbo_info;
    slot.ssbo_cap = gpu->ssbo_cap;
    slot.fallback_texbuf_view = gpu->fallback_texbuf_view;
    slot.vb_buf = gpu->vb_buf;
    slot.vb_alloc = gpu->vb_alloc;
    slot.vb_info = gpu->vb_info;
    slot.vb_cap = gpu->vb_cap;
    slot.ib_buf = gpu->ib_buf;
    slot.ib_alloc = gpu->ib_alloc;
    slot.ib_info = gpu->ib_info;
    slot.ib_cap = gpu->ib_cap;
    slot.ubo_buf = gpu->ubo_buf;
    slot.ubo_alloc = gpu->ubo_alloc;
    slot.ubo_info = gpu->ubo_info;
    slot.ubo_cap = gpu->ubo_cap;
}

void LoadBatchSlot(EdenVkMaxwellGpu *gpu, uint32_t idx) {
    if (!gpu || idx >= EdenVkMaxwellGpu::kBatchRingSize) {
        return;
    }
    const auto &slot = gpu->batch_ring[idx];
    gpu->draw_cmd_pool = slot.draw_cmd_pool;
    gpu->draw_cmd_buf = slot.draw_cmd_buf;
    gpu->batch_desc_pool = slot.batch_desc_pool;
    gpu->ssbo_buf = slot.ssbo_buf;
    gpu->ssbo_alloc = slot.ssbo_alloc;
    gpu->ssbo_info = slot.ssbo_info;
    gpu->ssbo_cap = slot.ssbo_cap;
    gpu->fallback_texbuf_view = slot.fallback_texbuf_view;
    gpu->vb_buf = slot.vb_buf;
    gpu->vb_alloc = slot.vb_alloc;
    gpu->vb_info = slot.vb_info;
    gpu->vb_cap = slot.vb_cap;
    gpu->ib_buf = slot.ib_buf;
    gpu->ib_alloc = slot.ib_alloc;
    gpu->ib_info = slot.ib_info;
    gpu->ib_cap = slot.ib_cap;
    gpu->ubo_buf = slot.ubo_buf;
    gpu->ubo_alloc = slot.ubo_alloc;
    gpu->ubo_info = slot.ubo_info;
    gpu->ubo_cap = slot.ubo_cap;
}

void ClearActiveBatchSlotAliases(EdenVkMaxwellGpu *gpu) {
    if (!gpu) {
        return;
    }
    gpu->draw_cmd_pool = VK_NULL_HANDLE;
    gpu->draw_cmd_buf = VK_NULL_HANDLE;
    gpu->batch_desc_pool = VK_NULL_HANDLE;
    gpu->ssbo_buf = VK_NULL_HANDLE;
    gpu->ssbo_alloc = VK_NULL_HANDLE;
    gpu->ssbo_info = {};
    gpu->ssbo_cap = 0;
    gpu->fallback_texbuf_view = VK_NULL_HANDLE;
    gpu->vb_buf = VK_NULL_HANDLE;
    gpu->vb_alloc = VK_NULL_HANDLE;
    gpu->vb_info = {};
    gpu->vb_cap = 0;
    gpu->ib_buf = VK_NULL_HANDLE;
    gpu->ib_alloc = VK_NULL_HANDLE;
    gpu->ib_info = {};
    gpu->ib_cap = 0;
    gpu->ubo_buf = VK_NULL_HANDLE;
    gpu->ubo_alloc = VK_NULL_HANDLE;
    gpu->ubo_info = {};
    gpu->ubo_cap = 0;
}

void MarkAllBatchSlotsIdle(EdenVkMaxwellGpu *gpu) {
    if (!gpu) {
        return;
    }
    for (auto &slot : gpu->batch_ring) {
        slot.in_flight = false;
    }
}

bool WaitForBatchSlot(EdenVkMaxwellGpu *gpu, uint32_t idx) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || idx >= EdenVkMaxwellGpu::kBatchRingSize) {
        return false;
    }
    auto &slot = gpu->batch_ring[idx];
    if (!slot.in_flight || !slot.fence) {
        return true;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    const VkResult res = vkWaitForFences(dev, 1u, &slot.fence, VK_TRUE, UINT64_MAX);
    slot.in_flight = false;
    return res == VK_SUCCESS;
}

void WaitForAllBatchSlots(EdenVkMaxwellGpu *gpu) {
    if (!gpu) {
        return;
    }
    for (uint32_t i = 0u; i < EdenVkMaxwellGpu::kBatchRingSize; i++) {
        (void)WaitForBatchSlot(gpu, i);
    }
}

bool EnsureBatchCmdOpen(EdenVkMaxwellGpu *gpu) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || !gpu->draw_cmd_pool || !gpu->draw_cmd_buf) {
        return false;
    }
    if (gpu->batch_open) {
        return true;
    }
    if (!WaitForBatchSlot(gpu, gpu->batch_ring_idx)) {
        return false;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkFence slot_fence = gpu->batch_ring[gpu->batch_ring_idx].fence;
    if (!slot_fence ||
        vkResetFences(dev, 1u, &slot_fence) != VK_SUCCESS ||
        vkResetCommandPool(dev, gpu->draw_cmd_pool, 0u) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(gpu->draw_cmd_buf, &cbi) != VK_SUCCESS) {
        return false;
    }
    gpu->batch_open = true;
    gpu->batch_rp_open = false;
    gpu->batch_draw_count = 0u;
    gpu->batch_written_rt_addrs.clear();
    gpu->batch_bound_pipe = VK_NULL_HANDLE;
    gpu->batch_vp_valid = false;
    gpu->batch_sc_valid = false;
    gpu->batch_bound_ib = VK_NULL_HANDLE;
    gpu->batch_bound_ib_off = 0u;
    gpu->batch_bound_ib_type = VK_INDEX_TYPE_MAX_ENUM;
    return true;
}

CachedColorTarget *FindCachedColorByKey(EdenVkMaxwellGpu *gpu, const ColorCacheKey &k) {
    if (!gpu || k.addr == 0ULL) {
        return nullptr;
    }
    auto it = gpu->color_cache.find(k);
    if (it != gpu->color_cache.end() && it->second.image != VK_NULL_HANDLE) {
        return &it->second;
    }
    return nullptr;
}

const CachedColorTarget *FindCachedColorByKeyConst(
    const EdenVkMaxwellGpu *gpu,
    const ColorCacheKey &k
) {
    if (!gpu || k.addr == 0ULL) {
        return nullptr;
    }
    auto it = gpu->color_cache.find(k);
    if (it != gpu->color_cache.end() && it->second.image != VK_NULL_HANDLE) {
        return &it->second;
    }
    return nullptr;
}

VkImageLayout GetRtAttachmentLayout(
    const EdenVkMaxwellGpu *gpu,
    const CachedRenderTarget &rt,
    uint32_t att_idx
) noexcept {
    if (att_idx < kMaxMrtCount && !rt.owns_color[att_idx]) {
        if (const CachedColorTarget *ct = FindCachedColorByKeyConst(gpu, rt.color_keys[att_idx])) {
            return ct->layout;
        }
    }
    return rt.color_layout;
}

bool TransitionRtLayout(
    EdenVkMaxwellGpu *gpu,
    CachedRenderTarget &rt,
    VkImageLayout target_layout,
    VkPipelineStageFlags dst_stage,
    VkAccessFlags dst_access
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || !gpu->vk_ctx->graphics_queue) {
        return false;
    }
    const uint32_t cnt = std::clamp(rt.key.mrt_count, 1u, kMaxMrtCount);
    std::array<VkImageMemoryBarrier, kMaxMrtCount> barriers{};
    std::array<CachedColorTarget *, kMaxMrtCount> cts{};
    uint32_t barrier_cnt = 0u;
    for (uint32_t i = 0; i < cnt; i++) {
        if (!rt.color_images[i]) continue;
        VkImageLayout cur_layout = rt.color_layout;
        if (!rt.owns_color[i]) {
            cts[i] = FindCachedColorByKey(gpu, rt.color_keys[i]);
            if (cts[i]) {
                cur_layout = cts[i]->layout;
            }
        }
        if (cur_layout == target_layout) {
            continue;
        }
        VkImageMemoryBarrier &b = barriers[barrier_cnt++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = (cur_layout == VK_IMAGE_LAYOUT_UNDEFINED)
                              ? 0u
                              : (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        b.dstAccessMask = dst_access;
        b.oldLayout = cur_layout;
        b.newLayout = target_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = rt.color_images[i];
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    }
    if (barrier_cnt == 0u) {
        rt.color_layout = target_layout;
        return true;
    }
    if (!FlushPendingDraws(gpu)) {
        return false;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);
    if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
        vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) {
        return false;
    }
    vkCmdPipelineBarrier(gpu->cmd_buf,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         dst_stage,
                         0u, 0u, nullptr, 0u, nullptr,
                         barrier_cnt, barriers.data());
    if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) {
        return false;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
    if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS ||
        vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return false;
    }
    rt.color_layout = target_layout;
    for (uint32_t i = 0; i < cnt; i++) {
        if (cts[i]) {
            cts[i]->layout = target_layout;
        }
    }
    return true;
}

[[maybe_unused]] bool TransitionRtDepthLayout(
    EdenVkMaxwellGpu *gpu,
    CachedRenderTarget &rt,
    VkImageLayout target_layout,
    VkPipelineStageFlags dst_stage,
    VkAccessFlags dst_access
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || !gpu->vk_ctx->graphics_queue ||
        !rt.depth_image) {
        return false;
    }
    if (rt.depth_layout == target_layout) {
        return true;
    }
    if (!FlushPendingDraws(gpu)) {
        return false;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);
    if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
        vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) {
        return false;
    }
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = (rt.depth_layout == VK_IMAGE_LAYOUT_UNDEFINED)
                          ? 0u
                          : (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_SHADER_READ_BIT);
    b.dstAccessMask = dst_access;
    b.oldLayout = rt.depth_layout;
    b.newLayout = target_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = rt.depth_image;
    b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
    const VkPipelineStageFlags src_stage =
        (rt.depth_layout == VK_IMAGE_LAYOUT_UNDEFINED)
            ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
            : (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    vkCmdPipelineBarrier(gpu->cmd_buf, src_stage, dst_stage,
                         0u, 0u, nullptr, 0u, nullptr, 1u, &b);
    if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) {
        return false;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
    if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS ||
        vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return false;
    }
    rt.depth_layout = target_layout;
    return true;
}

bool TransitionRtLayoutInline(
    EdenVkMaxwellGpu *gpu,
    CachedRenderTarget &rt,
    VkImageLayout target_layout,
    VkPipelineStageFlags dst_stage,
    VkAccessFlags dst_access,
    bool force_barrier = false
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device) {
        return false;
    }
    const uint32_t cnt = std::clamp(rt.key.mrt_count, 1u, kMaxMrtCount);
    std::array<VkImageMemoryBarrier, kMaxMrtCount> barriers{};
    std::array<CachedColorTarget *, kMaxMrtCount> cts{};
    uint32_t barrier_cnt = 0u;
    bool any_non_undefined = false;
    for (uint32_t i = 0; i < cnt; i++) {
        if (!rt.color_images[i]) continue;
        VkImageLayout cur_layout = rt.color_layout;
        if (!rt.owns_color[i]) {
            cts[i] = FindCachedColorByKey(gpu, rt.color_keys[i]);
            if (cts[i]) {
                cur_layout = cts[i]->layout;
            }
        }
        if (cur_layout == target_layout && !force_barrier) {
            continue;
        }
        if (cur_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            any_non_undefined = true;
        }
        VkImageMemoryBarrier &b = barriers[barrier_cnt++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = (cur_layout == VK_IMAGE_LAYOUT_UNDEFINED)
                              ? 0u
                              : (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_SHADER_READ_BIT);
        b.dstAccessMask = dst_access;
        b.oldLayout = cur_layout;
        b.newLayout = target_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = rt.color_images[i];
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    }
    if (barrier_cnt == 0u) {
        rt.color_layout = target_layout;
        return true;
    }
    if (!EnsureBatchCmdOpen(gpu)) {
        return false;
    }
    if (gpu->batch_rp_open) {
        vkCmdEndRenderPass(gpu->draw_cmd_buf);
        gpu->batch_rp_open = false;
    }
    const VkPipelineStageFlags src_stage =
        any_non_undefined ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    vkCmdPipelineBarrier(gpu->draw_cmd_buf, src_stage, dst_stage,
                         0u, 0u, nullptr, 0u, nullptr,
                         barrier_cnt, barriers.data());
    rt.color_layout = target_layout;
    if (target_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        gpu->tex_rt_gen++;
    }
    EraseBatchWrittenAddr(gpu, rt.key.addr);
    for (uint32_t i = 0; i < cnt; i++) {
        if (cts[i]) {
            cts[i]->layout = target_layout;
            EraseBatchWrittenAddr(gpu, cts[i]->key.addr);
        }
        EraseBatchWrittenAddr(gpu, rt.color_addrs[i]);
    }
    return true;
}

bool TransitionColorTargetLayout(
    EdenVkMaxwellGpu *gpu,
    CachedColorTarget &ct,
    VkImageLayout target_layout,
    VkPipelineStageFlags dst_stage,
    VkAccessFlags dst_access
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || !gpu->vk_ctx->graphics_queue ||
        !ct.image) {
        return false;
    }
    if (ct.layout == target_layout) {
        return true;
    }
    if (!FlushPendingDraws(gpu)) {
        return false;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);
    if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
        vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) {
        return false;
    }
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = (ct.layout == VK_IMAGE_LAYOUT_UNDEFINED)
                          ? 0u
                          : (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    b.dstAccessMask = dst_access;
    b.oldLayout = ct.layout;
    b.newLayout = target_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = ct.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    vkCmdPipelineBarrier(gpu->cmd_buf,
                         (ct.layout == VK_IMAGE_LAYOUT_UNDEFINED)
                             ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                             : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         dst_stage,
                         0u, 0u, nullptr, 0u, nullptr, 1u, &b);
    if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) {
        return false;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
    if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS ||
        vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return false;
    }
    ct.layout = target_layout;
    if (target_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        gpu->tex_rt_gen++;
    }
    return true;
}

bool TransitionColorTargetLayoutInline(
    EdenVkMaxwellGpu *gpu,
    CachedColorTarget &ct,
    VkImageLayout target_layout,
    VkPipelineStageFlags dst_stage,
    VkAccessFlags dst_access,
    bool force_barrier = false
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || !ct.image) {
        return false;
    }
    if (ct.layout == target_layout && !force_barrier) {
        return true;
    }
    if (!EnsureBatchCmdOpen(gpu)) {
        return false;
    }
    if (gpu->batch_rp_open) {
        vkCmdEndRenderPass(gpu->draw_cmd_buf);
        gpu->batch_rp_open = false;
    }
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = (ct.layout == VK_IMAGE_LAYOUT_UNDEFINED)
                          ? 0u
                          : (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                             VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_SHADER_READ_BIT);
    b.dstAccessMask = dst_access;
    b.oldLayout = ct.layout;
    b.newLayout = target_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = ct.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    const VkPipelineStageFlags src_stage =
        (ct.layout == VK_IMAGE_LAYOUT_UNDEFINED)
            ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
            : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    vkCmdPipelineBarrier(gpu->draw_cmd_buf, src_stage, dst_stage,
                         0u, 0u, nullptr, 0u, nullptr, 1u, &b);
    ct.layout = target_layout;
    if (target_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        gpu->tex_rt_gen++;
    }
    EraseBatchWrittenAddr(gpu, ct.key.addr);
    return true;
}

bool TransitionRtDepthLayoutInline(
    EdenVkMaxwellGpu *gpu,
    CachedRenderTarget &rt,
    VkImageLayout target_layout,
    VkPipelineStageFlags dst_stage,
    VkAccessFlags dst_access,
    bool force_barrier = false
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || !rt.depth_image) {
        return false;
    }
    if (rt.depth_layout == target_layout && !force_barrier) {
        return true;
    }
    if (!EnsureBatchCmdOpen(gpu)) {
        return false;
    }
    if (gpu->batch_rp_open) {
        vkCmdEndRenderPass(gpu->draw_cmd_buf);
        gpu->batch_rp_open = false;
    }
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = (rt.depth_layout == VK_IMAGE_LAYOUT_UNDEFINED)
                          ? 0u
                          : (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_SHADER_READ_BIT);
    b.dstAccessMask = dst_access;
    b.oldLayout = rt.depth_layout;
    b.newLayout = target_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = rt.depth_image;
    b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
    const VkPipelineStageFlags src_stage =
        (rt.depth_layout == VK_IMAGE_LAYOUT_UNDEFINED)
            ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
            : (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    vkCmdPipelineBarrier(gpu->draw_cmd_buf, src_stage, dst_stage,
                         0u, 0u, nullptr, 0u, nullptr, 1u, &b);
    rt.depth_layout = target_layout;
    if (target_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        gpu->tex_rt_gen++;
    }
    EraseBatchWrittenAddr(gpu, rt.depth_addr);
    return true;
}

bool TransitionDepthTargetLayoutInline(
    EdenVkMaxwellGpu *gpu,
    CachedDepthTarget &dt,
    VkImageLayout target_layout,
    VkPipelineStageFlags dst_stage,
    VkAccessFlags dst_access,
    bool force_barrier = false
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || !dt.image) {
        return false;
    }
    if (dt.layout == target_layout && !force_barrier) {
        return true;
    }
    if (!EnsureBatchCmdOpen(gpu)) {
        return false;
    }
    if (gpu->batch_rp_open) {
        vkCmdEndRenderPass(gpu->draw_cmd_buf);
        gpu->batch_rp_open = false;
    }
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = (dt.layout == VK_IMAGE_LAYOUT_UNDEFINED)
                          ? 0u
                          : (VK_ACCESS_TRANSFER_READ_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_SHADER_READ_BIT);
    b.dstAccessMask = dst_access;
    b.oldLayout = dt.layout;
    b.newLayout = target_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = dt.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
    const VkPipelineStageFlags src_stage =
        (dt.layout == VK_IMAGE_LAYOUT_UNDEFINED)
            ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
            : (VK_PIPELINE_STAGE_TRANSFER_BIT |
               VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    vkCmdPipelineBarrier(gpu->draw_cmd_buf, src_stage, dst_stage,
                         0u, 0u, nullptr, 0u, nullptr, 1u, &b);
    dt.layout = target_layout;
    if (target_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        gpu->tex_rt_gen++;
    }
    EraseBatchWrittenAddr(gpu, dt.key.addr);
    return true;
}

uint32_t ComputeActiveMrtCount(const EdenVkMaxwellGpu *gpu) noexcept {
    if (!gpu) return 1u;
    uint32_t cnt = std::clamp(gpu->rt_control & 0xFu, 1u, kMaxMrtCount);
    uint32_t highest = 1u;
    for (uint32_t i = 1u; i < cnt; i++) {
        if (gpu->rts[i].format != 0u && gpu->rts[i].width > 0u && gpu->rts[i].height > 0u) {
            highest = i + 1u;
        }
    }
    return highest;
}

VkRenderPass CreateRenderPassVariant(
    VkDevice device,
    uint32_t mrt_count,
    const VkFormat *color_fmts,
    bool clear_color,
    bool clear_depth,
    VkFormat depth_vk_format = VK_FORMAT_D32_SFLOAT
) {
    mrt_count = std::clamp(mrt_count, 1u, kMaxMrtCount);
    std::vector<VkAttachmentDescription> atts(mrt_count + 1u);
    std::vector<VkAttachmentReference> color_refs(mrt_count);

    for (uint32_t i = 0; i < mrt_count; i++) {
        atts[i].format = color_fmts ? color_fmts[i] : VK_FORMAT_R8G8B8A8_UNORM;
        atts[i].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[i].loadOp = clear_color ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[i].initialLayout = clear_color ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        atts[i].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        color_refs[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }

    atts[mrt_count].format = depth_vk_format;
    atts[mrt_count].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[mrt_count].loadOp = clear_depth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[mrt_count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[mrt_count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[mrt_count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[mrt_count].initialLayout = clear_depth ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    atts[mrt_count].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference depth_ref{mrt_count, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = mrt_count;
    sub.pColorAttachments = color_refs.data();
    sub.pDepthStencilAttachment = &depth_ref;

    std::array<VkSubpassDependency, 2> deps{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0u;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    deps[1].srcSubpass = 0u;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo rp_ci{};
    rp_ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rp_ci.attachmentCount = static_cast<uint32_t>(atts.size());
    rp_ci.pAttachments = atts.data();
    rp_ci.subpassCount = 1u;
    rp_ci.pSubpasses = &sub;
    rp_ci.dependencyCount = static_cast<uint32_t>(deps.size());
    rp_ci.pDependencies = deps.data();

    VkRenderPass rp = VK_NULL_HANDLE;
    if (vkCreateRenderPass(device, &rp_ci, nullptr, &rp) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return rp;
}

bool EnsureMrtRenderPasses(
    EdenVkMaxwellGpu *gpu,
    uint32_t mrt_count,
    const VkFormat *color_fmts,
    VkRenderPass *out_clear,
    VkRenderPass *out_load,
    VkFormat depth_vk_format = VK_FORMAT_D32_SFLOAT
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device) return false;
    mrt_count = std::clamp(mrt_count, 1u, kMaxMrtCount);
    const uint64_t rp_key = HashMrtFormats(mrt_count, color_fmts, depth_vk_format);
    auto it = gpu->rp_cache.find(rp_key);
    if (it != gpu->rp_cache.end() &&
        it->second[0] != VK_NULL_HANDLE && it->second[1] != VK_NULL_HANDLE &&
        it->second[2] != VK_NULL_HANDLE && it->second[3] != VK_NULL_HANDLE) {
        if (out_clear) *out_clear = it->second[3];
        if (out_load) *out_load = it->second[0];
        return true;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    std::array<VkRenderPass, 4> arr{};
    for (uint32_t idx = 0u; idx < 4u; idx++) {
        const bool cc = (idx & 1u) != 0u;
        const bool cd = (idx & 2u) != 0u;
        arr[idx] = CreateRenderPassVariant(dev, mrt_count, color_fmts, cc, cd, depth_vk_format);
        if (arr[idx] == VK_NULL_HANDLE) {
            for (VkRenderPass rp : arr) {
                if (rp) vkDestroyRenderPass(dev, rp, nullptr);
            }
            return false;
        }
    }
    if (it != gpu->rp_cache.end()) {
        for (VkRenderPass rp : it->second) {
            if (rp) vkDestroyRenderPass(dev, rp, nullptr);
        }
        it->second = arr;
    } else {
        gpu->rp_cache.emplace(rp_key, arr);
    }
    if (out_clear) *out_clear = arr[3];
    if (out_load) *out_load = arr[0];
    return true;
}

VkRenderPass EnsureMrtRenderPassVariant(
    EdenVkMaxwellGpu *gpu,
    uint32_t mrt_count,
    const VkFormat *color_fmts,
    bool clear_color,
    bool clear_depth,
    VkFormat depth_vk_format = VK_FORMAT_D32_SFLOAT
) {
    if (!EnsureMrtRenderPasses(gpu, mrt_count, color_fmts, nullptr, nullptr, depth_vk_format)) {
        return VK_NULL_HANDLE;
    }
    mrt_count = std::clamp(mrt_count, 1u, kMaxMrtCount);
    const uint64_t rp_key = HashMrtFormats(mrt_count, color_fmts, depth_vk_format);
    auto it = gpu->rp_cache.find(rp_key);
    if (it == gpu->rp_cache.end()) {
        return VK_NULL_HANDLE;
    }
    const uint32_t idx = (clear_color ? 1u : 0u) | (clear_depth ? 2u : 0u);
    return it->second[idx];
}

bool IsDepthOnlyCachedRt(const CachedRenderTarget &rt) noexcept {
    if (rt.key.format != 0u || rt.depth_addr == 0ULL) {
        return false;
    }
    const uint32_t cnt = std::clamp(rt.key.mrt_count, 1u, kMaxMrtCount);
    for (uint32_t i = 0u; i < cnt; i++) {
        if (rt.color_addrs[i] != 0ULL) {
            return false;
        }
    }
    return true;
}

void PushUniqueRtAttPtr(std::vector<RtAttPtr> &vec, CachedRenderTarget *rt, int att_idx) {
    for (size_t i = 0u; i < vec.size(); i++) {
        if (vec[i].rt == rt && vec[i].att_idx == att_idx) {
            if (i + 1u < vec.size()) {
                RtAttPtr tmp = vec[i];
                vec.erase(vec.begin() + static_cast<ptrdiff_t>(i));
                vec.push_back(tmp);
            }
            return;
        }
    }
    vec.push_back({rt, att_idx});
}

void PushUniqueColorPtr(std::vector<CachedColorTarget *> &vec, CachedColorTarget *ct) {
    for (size_t i = 0u; i < vec.size(); i++) {
        if (vec[i] == ct) {
            if (i + 1u < vec.size()) {
                vec.erase(vec.begin() + static_cast<ptrdiff_t>(i));
                vec.push_back(ct);
            }
            return;
        }
    }
    vec.push_back(ct);
}

void RegisterRtCacheAlias(EdenVkMaxwellGpu *gpu, CachedRenderTarget &rt) {
    if (!gpu) {
        return;
    }
    const RtCacheKey &key = rt.key;
    if (key.addr != 0ULL && !IsDepthOnlyCachedRt(rt)) {
        gpu->rt_va_to_cache_key[key.addr] = key;
        uint64_t cpu_va = 0ULL;
        if (ResolveGpuVa(gpu, key.addr, 1ULL, cpu_va) && cpu_va != 0ULL) {
            gpu->rt_cpu_va_to_cache_key[cpu_va] = key;
        }
    }
    const uint32_t cnt = std::clamp(key.mrt_count, 1u, kMaxMrtCount);
    for (uint32_t i = 0u; i < cnt; i++) {
        const uint64_t va = rt.color_addrs[i];
        if (va == 0ULL) continue;
        const RtAttRef ref{key, static_cast<int>(i)};
        gpu->rt_att_va_map[va] = ref;
        PushUniqueRtAttPtr(gpu->rt_att_ptrs_by_va[va], &rt, static_cast<int>(i));
        uint64_t cpu_va = 0ULL;
        if (ResolveGpuVa(gpu, va, 1ULL, cpu_va) && cpu_va != 0ULL) {
            gpu->rt_att_cpu_va_map[cpu_va] = ref;
            PushUniqueRtAttPtr(gpu->rt_att_ptrs_by_cpu_va[cpu_va], &rt, static_cast<int>(i));
        }
    }
}

void EraseRtCacheAlias(EdenVkMaxwellGpu *gpu, const RtCacheKey &key) {
    if (!gpu) {
        return;
    }
    if (key.addr != 0ULL) {
        auto va_it = gpu->rt_va_to_cache_key.find(key.addr);
        if (va_it != gpu->rt_va_to_cache_key.end() && va_it->second == key) {
            gpu->rt_va_to_cache_key.erase(va_it);
        }
        uint64_t cpu_va = 0ULL;
        if (ResolveGpuVa(gpu, key.addr, 1ULL, cpu_va) && cpu_va != 0ULL) {
            auto cpu_it = gpu->rt_cpu_va_to_cache_key.find(cpu_va);
            if (cpu_it != gpu->rt_cpu_va_to_cache_key.end() && cpu_it->second == key) {
                gpu->rt_cpu_va_to_cache_key.erase(cpu_it);
            }
        }
    }
    for (auto it = gpu->rt_cpu_va_to_cache_key.begin(); it != gpu->rt_cpu_va_to_cache_key.end();) {
        if (it->second == key) {
            it = gpu->rt_cpu_va_to_cache_key.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = gpu->rt_att_va_map.begin(); it != gpu->rt_att_va_map.end();) {
        if (it->second.key == key) {
            it = gpu->rt_att_va_map.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = gpu->rt_att_cpu_va_map.begin(); it != gpu->rt_att_cpu_va_map.end();) {
        if (it->second.key == key) {
            it = gpu->rt_att_cpu_va_map.erase(it);
        } else {
            ++it;
        }
    }
    auto erase_rt_ptrs = [&](auto &map) {
        for (auto it = map.begin(); it != map.end();) {
            auto &vec = it->second;
            for (size_t i = 0u; i < vec.size();) {
                if (!vec[i].rt || vec[i].rt->key == key) {
                    vec[i] = vec.back();
                    vec.pop_back();
                } else {
                    i++;
                }
            }
            if (vec.empty()) {
                it = map.erase(it);
            } else {
                ++it;
            }
        }
    };
    erase_rt_ptrs(gpu->rt_att_ptrs_by_va);
    erase_rt_ptrs(gpu->rt_att_ptrs_by_cpu_va);
}

struct LazyGpuVa {
    uint64_t cpu_va = 0ULL;
    bool resolved = false;
    uint64_t Get(const EdenVkMaxwellGpu *gpu, uint64_t gpu_va) noexcept {
        if (!resolved) {
            resolved = true;
            if (!ResolveGpuVa(gpu, gpu_va, 1ULL, cpu_va)) {
                cpu_va = 0ULL;
            }
        }
        return cpu_va;
    }
};

bool RangesOverlap(uint64_t a, uint64_t alen, uint64_t b, uint64_t blen) noexcept {
    if (alen == 0ULL || blen == 0ULL) {
        return false;
    }
    const uint64_t a_end = (a > UINT64_MAX - alen) ? UINT64_MAX : (a + alen);
    const uint64_t b_end = (b > UINT64_MAX - blen) ? UINT64_MAX : (b + blen);
    return (a < b_end) && (b < a_end);
}

inline uint32_t ComputeTexL1Index(uint32_t tic_idx, uint32_t tsc_idx) noexcept {
    return (tic_idx ^ (tsc_idx * 0x9E3779B1u)) & EdenVkMaxwellGpu::kTexL1Mask;
}

inline void StoreTexL1Cache(
    EdenVkMaxwellGpu *gpu,
    uint32_t tic_idx,
    uint32_t tsc_idx,
    const CachedTexture *tex,
    uint64_t tex_va,
    bool is_rt
) noexcept {
    if (!gpu || !tex) {
        return;
    }
    TexL1Entry &slot = gpu->tex_l1_cache[ComputeTexL1Index(tic_idx, tsc_idx)];
    slot.tic_idx = tic_idx;
    slot.tsc_idx = tsc_idx;
    slot.gen = is_rt ? gpu->tex_rt_gen : gpu->tex_static_gen;
    slot.tex = tex;
    slot.tex_va = tex_va;
    slot.is_rt = is_rt ? 1u : 0u;
    slot.valid = 1u;
}

void ClearBatchStaticTexCache(EdenVkMaxwellGpu *gpu) noexcept {
    if (!gpu) {
        return;
    }
    gpu->batch_static_tex_cache.clear();
    gpu->batch_static_tex_by_page.clear();
    gpu->batch_static_tex_large.clear();
    gpu->batch_static_tex_by_tic.clear();
    gpu->batch_static_tex_by_tsc.clear();
    gpu->batch_static_tex_page_mask.Reset();
    gpu->batch_static_tex_max_tic_idx = 0u;
    gpu->batch_static_tex_max_tsc_idx = 0u;
    gpu->batch_static_tex_tic_buckets = 0ULL;
    gpu->batch_static_tex_tsc_buckets = 0ULL;
    gpu->tex_static_gen++;
}

void ClearBatchShaderHashCache(EdenVkMaxwellGpu *gpu) noexcept {
    if (!gpu) {
        return;
    }
    gpu->batch_shader_hash_cache.clear();
    gpu->batch_shader_hash_by_page.clear();
    gpu->batch_shader_hash_large.clear();
    gpu->batch_shader_hash_page_mask.Reset();
}

void InsertBatchUboCache(
    EdenVkMaxwellGpu *gpu,
    uint64_t src_va,
    const BatchUboEntry &entry
) {
    auto [it, inserted] = gpu->batch_ubo_cache.insert_or_assign(src_va, entry);
    (void)it;
    if (entry.copied_bytes == 0ULL) {
        return;
    }
    gpu->batch_ubo_page_mask.MarkRange(src_va, entry.copied_bytes);
    const uint64_t first_page = src_va >> 16;
    const uint64_t last_page = (src_va > UINT64_MAX - (entry.copied_bytes - 1ULL))
                                   ? (UINT64_MAX >> 16)
                                   : ((src_va + (entry.copied_bytes - 1ULL)) >> 16);
    for (uint64_t p = first_page; p <= last_page; p++) {
        auto &vec = gpu->batch_ubo_by_page[p];
        if (inserted || std::find(vec.begin(), vec.end(), src_va) == vec.end()) {
            vec.push_back(src_va);
        }
    }
}

template <typename KeyT>
void IndexRangeByPage(
    std::unordered_map<uint64_t, std::vector<KeyT>> &by_page,
    std::vector<KeyT> &large,
    uint64_t va,
    uint64_t len,
    const KeyT &key
) {
    if (va == 0ULL || len == 0ULL) {
        return;
    }
    const uint64_t first_page = va >> 16;
    const uint64_t last_page = (va > UINT64_MAX - (len - 1ULL))
                                   ? (UINT64_MAX >> 16)
                                   : ((va + (len - 1ULL)) >> 16);
    if (last_page - first_page >= 64ULL) {
        large.push_back(key);
        return;
    }
    for (uint64_t p = first_page; p <= last_page; p++) {
        by_page[p].push_back(key);
    }
}

void InsertBatchStaticTexCache(
    EdenVkMaxwellGpu *gpu,
    uint32_t tic_idx,
    uint32_t tsc_idx,
    const CachedTexture *tex,
    uint64_t tex_va,
    uint64_t tex_bytes
) {
    const uint64_t bkey = (static_cast<uint64_t>(tic_idx) << 32) | static_cast<uint64_t>(tsc_idx);
    const bool is_new = (gpu->batch_static_tex_cache.find(bkey) == gpu->batch_static_tex_cache.end());
    gpu->batch_static_tex_cache[bkey] = {tex, tex_va, tex_bytes};
    if (tex_va != 0ULL && tex_bytes > 0ULL) {
        gpu->batch_static_tex_page_mask.MarkRange(tex_va, tex_bytes);
        IndexRangeByPage(gpu->batch_static_tex_by_page, gpu->batch_static_tex_large, tex_va, tex_bytes, bkey);
    }
    if (is_new) {
        gpu->batch_static_tex_by_tic[tic_idx].push_back(bkey);
        gpu->batch_static_tex_by_tsc[tsc_idx].push_back(bkey);
    }
    if (tic_idx > gpu->batch_static_tex_max_tic_idx) {
        gpu->batch_static_tex_max_tic_idx = tic_idx;
    }
    if (tsc_idx > gpu->batch_static_tex_max_tsc_idx) {
        gpu->batch_static_tex_max_tsc_idx = tsc_idx;
    }
    gpu->batch_static_tex_tic_buckets |= (1ULL << ((tic_idx >> 2) & 63u));
    gpu->batch_static_tex_tsc_buckets |= (1ULL << ((tsc_idx >> 2) & 63u));
    StoreTexL1Cache(gpu, tic_idx, tsc_idx, tex, tex_va, false);
}

void InvalidateBatchRingCaches(EdenVkMaxwellGpu *gpu) noexcept {
    if (!gpu) {
        return;
    }
    gpu->batch_vb_cache.clear();
    gpu->batch_vb_by_page.clear();
    gpu->batch_vb_large.clear();
    gpu->batch_vb_page_mask.Reset();
    gpu->batch_ib_cache.clear();
    gpu->batch_ib_by_page.clear();
    gpu->batch_ib_large.clear();
    gpu->batch_ib_page_mask.Reset();
    gpu->batch_ubo_cache.clear();
    gpu->batch_ubo_by_page.clear();
    gpu->batch_ubo_page_mask.Reset();
    gpu->batch_ssbo_cache.clear();
    gpu->batch_ssbo_by_page.clear();
    gpu->batch_ssbo_large.clear();
    gpu->batch_ssbo_page_mask.Reset();
    gpu->host_zc_used_by_page.clear();
    gpu->host_zc_used_large.clear();
    gpu->zc_mark_l1.fill({});
    gpu->zc_last_mark_va = 0ULL;
    gpu->zc_last_mark_len = 0ULL;
    gpu->zc_used_min_va = ~0ULL;
    gpu->zc_used_max_end = 0ULL;
    gpu->batch_ring_gen++;
    gpu->cb_inline_dirty = true;
    gpu->cb_inline_dirty_end = 0ULL;
}

void InvalidateAllBatchCaches(EdenVkMaxwellGpu *gpu) noexcept {
    if (!gpu) {
        return;
    }
    InvalidateBatchRingCaches(gpu);
    ClearBatchStaticTexCache(gpu);
    ClearBatchShaderHashCache(gpu);
    gpu->tex_rt_gen++;
}

template <typename MapT, typename KeyT, typename RangeFn>
void InvalidateCacheByPage(
    MapT &cache,
    std::unordered_map<uint64_t, std::vector<KeyT>> &by_page,
    std::vector<KeyT> &large,
    BatchPageMask &mask,
    uint64_t start_va,
    uint64_t len,
    RangeFn &&overlaps_fn
) {
    if (cache.empty() || !mask.Overlaps(start_va, len)) {
        return;
    }
    const uint64_t first_page = start_va >> 16;
    const uint64_t last_page = (start_va > UINT64_MAX - (len - 1ULL))
                                   ? (UINT64_MAX >> 16)
                                   : ((start_va + (len - 1ULL)) >> 16);
    if (last_page - first_page < 64ULL) {
        for (uint64_t p = first_page; p <= last_page; p++) {
            auto pit = by_page.find(p);
            if (pit == by_page.end()) {
                continue;
            }
            auto &keys = pit->second;
            for (size_t i = 0u; i < keys.size();) {
                auto it = cache.find(keys[i]);
                if (it == cache.end()) {
                    keys[i] = keys.back();
                    keys.pop_back();
                    continue;
                }
                if (overlaps_fn(it)) {
                    cache.erase(it);
                    keys[i] = keys.back();
                    keys.pop_back();
                } else {
                    i++;
                }
            }
            if (keys.empty()) {
                by_page.erase(pit);
            }
        }
        for (size_t i = 0u; i < large.size();) {
            auto it = cache.find(large[i]);
            if (it == cache.end()) {
                large[i] = large.back();
                large.pop_back();
                continue;
            }
            if (overlaps_fn(it)) {
                cache.erase(it);
                large[i] = large.back();
                large.pop_back();
            } else {
                i++;
            }
        }
    } else {
        for (auto it = cache.begin(); it != cache.end();) {
            if (overlaps_fn(it)) {
                it = cache.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (cache.empty()) {
        by_page.clear();
        large.clear();
        mask.Reset();
    }
}

inline void MarkHostZcRange(EdenVkMaxwellGpu *gpu, uint64_t va, uint64_t len) {
    if (!gpu || va == 0ULL || len == 0ULL) return;
    if (gpu->zc_last_mark_va == va && gpu->zc_last_mark_len == len) return;
    const uint64_t end_va = (UINT64_MAX - va >= len) ? (va + len) : UINT64_MAX;
    gpu->zc_last_mark_va = va;
    gpu->zc_last_mark_len = len;
    if (va < gpu->zc_used_min_va) gpu->zc_used_min_va = va;
    if (end_va > gpu->zc_used_max_end) gpu->zc_used_max_end = end_va;
    const uint64_t p0 = va >> 16;
    const uint64_t p1 = (end_va - 1ULL) >> 16;
    if (p1 - p0 >= 64ULL) {
        gpu->host_zc_used_large.emplace_back(va, len);
        return;
    }
    for (uint64_t p = p0; p <= p1; ++p) {
        const size_t l1_idx = static_cast<size_t>((p ^ (p >> 6)) & 63ULL);
        auto &l1 = gpu->zc_mark_l1[l1_idx];
        const uint64_t p_lo = (p == p0) ? va : (p << 16);
        const uint64_t p_hi = (p == p1) ? end_va : ((p + 1ULL) << 16);
        if (l1.page == p && p_lo >= l1.lo && p_hi <= l1.hi) continue;
        auto &vec = gpu->host_zc_used_by_page[p];
        if (!vec.empty() && vec.back().first == va && vec.back().second == len) {
            if (l1.page == p && p_lo <= l1.hi && p_hi >= l1.lo) {
                if (p_lo < l1.lo) l1.lo = p_lo;
                if (p_hi > l1.hi) l1.hi = p_hi;
            } else {
                l1 = {p, p_lo, p_hi};
            }
            continue;
        }
        vec.emplace_back(va, len);
        if (l1.page == p && p_lo <= l1.hi && p_hi >= l1.lo) {
            if (p_lo < l1.lo) l1.lo = p_lo;
            if (p_hi > l1.hi) l1.hi = p_hi;
        } else {
            l1 = {p, p_lo, p_hi};
        }
    }
}

inline bool HostZcOverlapsRange(const EdenVkMaxwellGpu *gpu, uint64_t start_va, uint64_t len) {
    if (!gpu || start_va == 0ULL || len == 0ULL) return false;
    if (gpu->zc_used_min_va == ~0ULL) return false;
    const uint64_t end_va = (UINT64_MAX - start_va >= len) ? (start_va + len) : UINT64_MAX;
    if (end_va <= gpu->zc_used_min_va || start_va >= gpu->zc_used_max_end) return false;
    for (const auto &r : gpu->host_zc_used_large) {
        if (RangesOverlap(r.first, r.second, start_va, len)) return true;
    }
    const uint64_t p0 = start_va >> 16;
    const uint64_t p1 = (end_va - 1ULL) >> 16;
    if (p1 - p0 >= 64ULL) {
        for (const auto &[_, vec] : gpu->host_zc_used_by_page) {
            for (const auto &r : vec) {
                if (RangesOverlap(r.first, r.second, start_va, len)) return true;
            }
        }
        return false;
    }
    for (uint64_t p = p0; p <= p1; ++p) {
        auto it = gpu->host_zc_used_by_page.find(p);
        if (it == gpu->host_zc_used_by_page.end()) continue;
        for (const auto &r : it->second) {
            if (RangesOverlap(r.first, r.second, start_va, len)) return true;
        }
    }
    return false;
}

inline void MarkHostZcHotPages(EdenVkMaxwellGpu *gpu, uint64_t start_va, uint64_t len) {
    if (!gpu || start_va == 0ULL || len == 0ULL || gpu->zc_hot_page_count >= 64u) return;
    const uint64_t end_va = (UINT64_MAX - start_va >= len) ? (start_va + len) : UINT64_MAX;
    const uint64_t p0 = start_va >> 16;
    const uint64_t p1 = (end_va - 1ULL) >> 16;
    if (p1 - p0 >= 16ULL) return;
    for (uint64_t p = p0; p <= p1 && gpu->zc_hot_page_count < 64u; ++p) {
        bool exists = false;
        for (uint32_t i = 0; i < gpu->zc_hot_page_count; ++i) {
            if (gpu->zc_hot_pages[i] == p) { exists = true; break; }
        }
        if (!exists) gpu->zc_hot_pages[gpu->zc_hot_page_count++] = p;
    }
}

void InvalidateBatchCachesForRange(EdenVkMaxwellGpu *gpu, uint64_t start_va, uint64_t len) {
    if (!gpu || start_va == 0ULL || len == 0ULL) {
        return;
    }
    if (gpu->zero_copy_enabled && gpu->batch_open && !gpu->in_invalidate_flush &&
        HostZcOverlapsRange(gpu, start_va, len)) {
        if (GpuTraceEnabled()) gpu->zc_flushes++;
        MarkHostZcHotPages(gpu, start_va, len);
        gpu->in_invalidate_flush = true;
        (void)FlushPendingDraws(gpu);
        gpu->in_invalidate_flush = false;
    }
    InvalidateCacheByPage(
        gpu->batch_vb_cache, gpu->batch_vb_by_page, gpu->batch_vb_large, gpu->batch_vb_page_mask,
        start_va, len,
        [&](const auto &it) { return RangesOverlap(it->first, it->second.copied_bytes, start_va, len); }
    );
    InvalidateCacheByPage(
        gpu->batch_ib_cache, gpu->batch_ib_by_page, gpu->batch_ib_large, gpu->batch_ib_page_mask,
        start_va, len,
        [&](const auto &it) { return RangesOverlap(it->first.addr, it->first.bytes, start_va, len); }
    );
    if (!gpu->batch_ubo_cache.empty() && gpu->batch_ubo_page_mask.Overlaps(start_va, len)) {
        const uint64_t first_page = start_va >> 16;
        const uint64_t last_page = (start_va > UINT64_MAX - (len - 1ULL))
                                       ? (UINT64_MAX >> 16)
                                       : ((start_va + (len - 1ULL)) >> 16);
        if (last_page - first_page < 64ULL) {
            for (uint64_t p = first_page; p <= last_page; p++) {
                auto pit = gpu->batch_ubo_by_page.find(p);
                if (pit == gpu->batch_ubo_by_page.end()) {
                    continue;
                }
                auto &keys = pit->second;
                for (size_t i = 0u; i < keys.size();) {
                    const uint64_t ubo_va = keys[i];
                    auto uit = gpu->batch_ubo_cache.find(ubo_va);
                    if (uit == gpu->batch_ubo_cache.end()) {
                        keys[i] = keys.back();
                        keys.pop_back();
                        continue;
                    }
                    if (RangesOverlap(uit->first, uit->second.copied_bytes, start_va, len)) {
                        gpu->batch_ubo_cache.erase(uit);
                        keys[i] = keys.back();
                        keys.pop_back();
                    } else {
                        i++;
                    }
                }
                if (keys.empty()) {
                    gpu->batch_ubo_by_page.erase(pit);
                }
            }
        } else {
            for (auto it = gpu->batch_ubo_cache.begin(); it != gpu->batch_ubo_cache.end();) {
                if (RangesOverlap(it->first, it->second.copied_bytes, start_va, len)) {
                    it = gpu->batch_ubo_cache.erase(it);
                } else {
                    ++it;
                }
            }
        }
        if (gpu->batch_ubo_cache.empty()) {
            gpu->batch_ubo_by_page.clear();
            gpu->batch_ubo_page_mask.Reset();
        }
    }
    InvalidateCacheByPage(
        gpu->batch_ssbo_cache, gpu->batch_ssbo_by_page, gpu->batch_ssbo_large, gpu->batch_ssbo_page_mask,
        start_va, len,
        [&](const auto &it) { return RangesOverlap(it->first, it->second.copied_bytes, start_va, len); }
    );
    const uint64_t active_tic_span =
        (gpu->tic_limit != 0u)
            ? (static_cast<uint64_t>(gpu->tic_limit) + 1ULL) * 32ULL
            : (static_cast<uint64_t>(gpu->batch_static_tex_max_tic_idx) + 1ULL) * 32ULL;
    const uint64_t active_tsc_span =
        (gpu->tsc_limit != 0u)
            ? (static_cast<uint64_t>(gpu->tsc_limit) + 1ULL) * 32ULL
            : (static_cast<uint64_t>(gpu->batch_static_tex_max_tsc_idx) + 1ULL) * 32ULL;
    const bool active_tic_overlap =
        (gpu->tic_addr != 0ULL) && RangesOverlap(gpu->tic_addr, active_tic_span, start_va, len);
    const bool active_tsc_overlap =
        (gpu->tsc_addr != 0ULL) && RangesOverlap(gpu->tsc_addr, active_tsc_span, start_va, len);
    if (active_tic_overlap || active_tsc_overlap) {
        gpu->tex_rt_gen++;
        if (GpuTraceEnabled()) gpu->trace.frame_tex_inval_i2m++;
    }
    if (!gpu->batch_static_tex_cache.empty()) {
        const uint64_t tic_span =
            (gpu->batch_static_tex_tic_limit != 0u)
                ? (static_cast<uint64_t>(gpu->batch_static_tex_tic_limit) + 1ULL) * 32ULL
                : (static_cast<uint64_t>(gpu->batch_static_tex_max_tic_idx) + 1ULL) * 32ULL;
        const uint64_t tsc_span =
            (gpu->batch_static_tex_tsc_limit != 0u)
                ? (static_cast<uint64_t>(gpu->batch_static_tex_tsc_limit) + 1ULL) * 32ULL
                : (static_cast<uint64_t>(gpu->batch_static_tex_max_tsc_idx) + 1ULL) * 32ULL;
        auto range_hits_buckets = [&](uint64_t base, uint64_t span, uint64_t buckets) -> bool {
            if (base == 0ULL || buckets == 0ULL || !RangesOverlap(base, span, start_va, len)) {
                return false;
            }
            const uint64_t ov_lo = std::max<uint64_t>(base, start_va) - base;
            const uint64_t ov_hi_raw = (start_va > UINT64_MAX - (len - 1ULL))
                                           ? (base + span - 1ULL)
                                           : (start_va + (len - 1ULL));
            const uint64_t ov_hi = std::min<uint64_t>(base + span - 1ULL, ov_hi_raw) - base;
            const uint64_t first_b = ov_lo >> 7;
            const uint64_t last_b = ov_hi >> 7;
            if (last_b - first_b >= 64ULL) {
                return true;
            }
            uint64_t qmask = 0ULL;
            for (uint64_t b = first_b; b <= last_b; b++) {
                qmask |= (1ULL << (b & 63u));
            }
            return (buckets & qmask) != 0ULL;
        };
        const bool tic_overlap = range_hits_buckets(
            gpu->batch_static_tex_tic_base, tic_span, gpu->batch_static_tex_tic_buckets
        );
        const bool tsc_overlap = range_hits_buckets(
            gpu->batch_static_tex_tsc_base, tsc_span, gpu->batch_static_tex_tsc_buckets
        );
        const bool data_overlap = gpu->batch_static_tex_page_mask.Overlaps(start_va, len);
        if (tic_overlap || tsc_overlap || data_overlap) {
            bool erased_any = false;
            auto erase_tex_bucket = [&](auto &map, uint32_t idx) {
                auto mit = map.find(idx);
                if (mit == map.end()) return;
                for (uint64_t bkey : mit->second) {
                    if (gpu->batch_static_tex_cache.erase(bkey) > 0u) {
                        erased_any = true;
                    }
                }
                map.erase(mit);
            };
            auto invalidate_desc_table = [&](uint64_t base, uint64_t span, auto &by_idx) {
                if (base == 0ULL || !RangesOverlap(base, span, start_va, len)) return;
                const uint64_t ov_lo = std::max<uint64_t>(base, start_va) - base;
                const uint64_t ov_hi_raw = (start_va > UINT64_MAX - (len - 1ULL))
                                               ? (base + span - 1ULL)
                                               : (start_va + (len - 1ULL));
                const uint64_t ov_hi = std::min<uint64_t>(base + span - 1ULL, ov_hi_raw) - base;
                const uint32_t idx_lo = static_cast<uint32_t>(ov_lo >> 5);
                const uint32_t idx_hi = static_cast<uint32_t>(ov_hi >> 5);
                if (idx_hi - idx_lo <= 64u) {
                    for (uint32_t idx = idx_lo; idx <= idx_hi; idx++) {
                        erase_tex_bucket(by_idx, idx);
                    }
                } else {
                    for (auto it = by_idx.begin(); it != by_idx.end();) {
                        if (it->first >= idx_lo && it->first <= idx_hi) {
                            for (uint64_t bkey : it->second) {
                                if (gpu->batch_static_tex_cache.erase(bkey) > 0u) {
                                    erased_any = true;
                                }
                            }
                            it = by_idx.erase(it);
                        } else {
                            ++it;
                        }
                    }
                }
            };
            if (tic_overlap) {
                invalidate_desc_table(gpu->batch_static_tex_tic_base, tic_span, gpu->batch_static_tex_by_tic);
            }
            if (tsc_overlap) {
                invalidate_desc_table(gpu->batch_static_tex_tsc_base, tsc_span, gpu->batch_static_tex_by_tsc);
            }
            if (data_overlap && !gpu->batch_static_tex_cache.empty()) {
                const uint64_t first_page = start_va >> 16;
                const uint64_t last_page = (start_va > UINT64_MAX - (len - 1ULL))
                                               ? (UINT64_MAX >> 16)
                                               : ((start_va + (len - 1ULL)) >> 16);
                if (last_page - first_page < 64ULL) {
                    for (uint64_t p = first_page; p <= last_page; p++) {
                        auto pit = gpu->batch_static_tex_by_page.find(p);
                        if (pit == gpu->batch_static_tex_by_page.end()) continue;
                        auto &keys = pit->second;
                        for (size_t i = 0u; i < keys.size();) {
                            auto it = gpu->batch_static_tex_cache.find(keys[i]);
                            if (it == gpu->batch_static_tex_cache.end()) {
                                keys[i] = keys.back();
                                keys.pop_back();
                                continue;
                            }
                            if (RangesOverlap(it->second.tex_va, it->second.tex_bytes, start_va, len)) {
                                gpu->batch_static_tex_cache.erase(it);
                                keys[i] = keys.back();
                                keys.pop_back();
                                erased_any = true;
                            } else {
                                i++;
                            }
                        }
                        if (keys.empty()) {
                            gpu->batch_static_tex_by_page.erase(pit);
                        }
                    }
                    for (size_t i = 0u; i < gpu->batch_static_tex_large.size();) {
                        auto it = gpu->batch_static_tex_cache.find(gpu->batch_static_tex_large[i]);
                        if (it == gpu->batch_static_tex_cache.end()) {
                            gpu->batch_static_tex_large[i] = gpu->batch_static_tex_large.back();
                            gpu->batch_static_tex_large.pop_back();
                            continue;
                        }
                        if (RangesOverlap(it->second.tex_va, it->second.tex_bytes, start_va, len)) {
                            gpu->batch_static_tex_cache.erase(it);
                            gpu->batch_static_tex_large[i] = gpu->batch_static_tex_large.back();
                            gpu->batch_static_tex_large.pop_back();
                            erased_any = true;
                        } else {
                            i++;
                        }
                    }
                } else {
                    for (auto it = gpu->batch_static_tex_cache.begin(); it != gpu->batch_static_tex_cache.end();) {
                        if (RangesOverlap(it->second.tex_va, it->second.tex_bytes, start_va, len)) {
                            it = gpu->batch_static_tex_cache.erase(it);
                            erased_any = true;
                        } else {
                            ++it;
                        }
                    }
                }
            }
            if (gpu->batch_static_tex_cache.empty()) {
                ClearBatchStaticTexCache(gpu);
                if (GpuTraceEnabled()) gpu->trace.frame_tex_inval_i2m++;
            } else if (erased_any) {
                gpu->tex_static_gen++;
                if (GpuTraceEnabled()) gpu->trace.frame_tex_inval_i2m++;
            }
        }
    }
    InvalidateCacheByPage(
        gpu->batch_shader_hash_cache, gpu->batch_shader_hash_by_page,
        gpu->batch_shader_hash_large, gpu->batch_shader_hash_page_mask,
        start_va, len,
        [&](const auto &it) { return RangesOverlap(it->first, it->second.avail, start_va, len); }
    );
}

CachedRenderTarget *FindCachedRtByGpuVa(
    EdenVkMaxwellGpu *gpu,
    uint64_t gpu_va,
    LazyGpuVa *lazy_cpu_va = nullptr
) {
    if (!gpu || gpu_va == 0ULL) {
        return nullptr;
    }
    auto va_it = gpu->rt_va_to_cache_key.find(gpu_va);
    if (va_it != gpu->rt_va_to_cache_key.end()) {
        auto rt_it = gpu->rt_cache.find(va_it->second);
        if (rt_it != gpu->rt_cache.end() && rt_it->second.color_images[0] != VK_NULL_HANDLE) {
            return &rt_it->second;
        }
    }
    LazyGpuVa local_lazy;
    LazyGpuVa &lva = lazy_cpu_va ? *lazy_cpu_va : local_lazy;
    const uint64_t cpu_va = lva.Get(gpu, gpu_va);
    if (cpu_va != 0ULL) {
        auto cpu_it = gpu->rt_cpu_va_to_cache_key.find(cpu_va);
        if (cpu_it != gpu->rt_cpu_va_to_cache_key.end()) {
            auto rt_it = gpu->rt_cache.find(cpu_it->second);
            if (rt_it != gpu->rt_cache.end() && rt_it->second.color_images[0] != VK_NULL_HANDLE) {
                return &rt_it->second;
            }
        }
    }
    return nullptr;
}

CachedRenderTarget *FindCachedRtAttachmentByGpuVa(
    EdenVkMaxwellGpu *gpu,
    uint64_t gpu_va,
    int &att_idx,
    uint32_t expected_w = 0u,
    uint32_t expected_h = 0u,
    LazyGpuVa *lazy_cpu_va = nullptr
) {
    att_idx = 0;
    if (!gpu || gpu_va == 0ULL) {
        return nullptr;
    }
    int fast_att = 0;

    CachedRenderTarget *fast_rt = nullptr;
    const std::vector<RtAttPtr> *va_cands = nullptr;
    if (auto va_it = gpu->rt_att_ptrs_by_va.find(gpu_va);
        va_it != gpu->rt_att_ptrs_by_va.end() && !va_it->second.empty()) {
        va_cands = &va_it->second;
        for (auto rit = va_cands->rbegin(); rit != va_cands->rend(); ++rit) {
            if (rit->rt && rit->att_idx >= 0 && static_cast<uint32_t>(rit->att_idx) < kMaxMrtCount &&
                rit->rt->color_images[rit->att_idx] != VK_NULL_HANDLE) {
                fast_rt = rit->rt;
                fast_att = rit->att_idx;
                break;
            }
        }
    }
    LazyGpuVa local_lazy;
    LazyGpuVa &lva = lazy_cpu_va ? *lazy_cpu_va : local_lazy;
    const std::vector<RtAttPtr> *cpu_cands = nullptr;
    if (!fast_rt) {
        const uint64_t resolved = lva.Get(gpu, gpu_va);
        if (resolved != 0ULL) {
            if (auto cpu_it = gpu->rt_att_ptrs_by_cpu_va.find(resolved);
                cpu_it != gpu->rt_att_ptrs_by_cpu_va.end() && !cpu_it->second.empty()) {
                cpu_cands = &cpu_it->second;
                for (auto rit = cpu_cands->rbegin(); rit != cpu_cands->rend(); ++rit) {
                    if (rit->rt && rit->att_idx >= 0 && static_cast<uint32_t>(rit->att_idx) < kMaxMrtCount &&
                        rit->rt->color_images[rit->att_idx] != VK_NULL_HANDLE) {
                        fast_rt = rit->rt;
                        fast_att = rit->att_idx;
                        break;
                    }
                }
            }
        }
    }
    if (!fast_rt) {
        if (CachedRenderTarget *rt = FindCachedRtByGpuVa(gpu, gpu_va, &lva)) {
            fast_att = 0;
            fast_rt = rt;
        }
    }

    if (!fast_rt) {
        return nullptr;
    }

    const bool need_dim_scan =
        expected_w > 0u && expected_h > 0u &&
        (!fast_rt->initialized ||
         (gpu->has_active_rt && fast_rt->key == gpu->active_rt_key) ||
         fast_rt->key.width != expected_w || fast_rt->key.height != expected_h);
    if (need_dim_scan) {
        CachedRenderTarget *best_rt = nullptr;
        int best_att = 0;
        auto consider_rt_cands = [&](const std::vector<RtAttPtr> *cands) {
            if (!cands) return;
            for (const auto &e : *cands) {
                CachedRenderTarget *cand = e.rt;
                if (!cand || e.att_idx < 0 || static_cast<uint32_t>(e.att_idx) >= kMaxMrtCount) {
                    continue;
                }
                if (!cand->initialized || (gpu->has_active_rt && cand->key == gpu->active_rt_key) ||
                    cand->key.width != expected_w || cand->key.height != expected_h ||
                    cand->color_images[e.att_idx] == VK_NULL_HANDLE) {
                    continue;
                }
                if (!best_rt || cand->last_use_seq > best_rt->last_use_seq) {
                    best_rt = cand;
                    best_att = e.att_idx;
                }
            }
        };
        consider_rt_cands(va_cands);
        if (!cpu_cands) {
            const uint64_t target_cpu_va = lva.Get(gpu, gpu_va);
            if (target_cpu_va != 0ULL) {
                if (auto cpu_it = gpu->rt_att_ptrs_by_cpu_va.find(target_cpu_va);
                    cpu_it != gpu->rt_att_ptrs_by_cpu_va.end()) {
                    cpu_cands = &cpu_it->second;
                }
            }
        }
        consider_rt_cands(cpu_cands);
        if (best_rt) {
            att_idx = best_att;
            return best_rt;
        }
    }

    att_idx = fast_att;
    return fast_rt;
}

uint32_t ResolveLogicalDepthWidth(const EdenVkMaxwellGpu *gpu, uint32_t raw_w) noexcept {
    if (!gpu || raw_w == 0u) {
        return raw_w;
    }
    const uint32_t gob_w = 16u;
    if ((raw_w % gob_w) == 0u && gpu->surface_clip_x == 0u && gpu->surface_clip_w > 0u &&
        gpu->surface_clip_w < raw_w && (raw_w - gpu->surface_clip_w) <= gob_w) {
        return gpu->surface_clip_w;
    }
    return raw_w;
}

CachedDepthTarget *FindCachedDepthByKey(EdenVkMaxwellGpu *gpu, const DepthCacheKey &k) {
    if (!gpu || k.addr == 0ULL) {
        return nullptr;
    }
    auto it = gpu->depth_cache.find(k);
    if (it != gpu->depth_cache.end() && it->second.image != VK_NULL_HANDLE) {
        return &it->second;
    }
    return nullptr;
}

CachedDepthTarget *FindCachedDepthTarget(
    EdenVkMaxwellGpu *gpu,
    uint64_t gpu_va,
    uint32_t want_w,
    uint32_t want_h,
    LazyGpuVa *lazy_cpu_va = nullptr
) {
    if (!gpu || gpu_va == 0ULL) {
        return nullptr;
    }
    CachedDepthTarget *fast_dt = nullptr;
    if (auto va_it = gpu->depth_va_to_key.find(gpu_va); va_it != gpu->depth_va_to_key.end()) {
        fast_dt = FindCachedDepthByKey(gpu, va_it->second);
    }
    LazyGpuVa local_lazy;
    LazyGpuVa &lva = lazy_cpu_va ? *lazy_cpu_va : local_lazy;
    if (!fast_dt) {
        const uint64_t resolved = lva.Get(gpu, gpu_va);
        if (resolved != 0ULL) {
            if (auto cpu_it = gpu->depth_cpu_va_to_key.find(resolved);
                cpu_it != gpu->depth_cpu_va_to_key.end()) {
                fast_dt = FindCachedDepthByKey(gpu, cpu_it->second);
            }
        }
    }
    if (!fast_dt) {
        return nullptr;
    }
    const bool need_dim_scan =
        want_w > 0u && want_h > 0u &&
        (!fast_dt->initialized ||
         (gpu->has_active_depth && fast_dt->key == gpu->active_depth_key) ||
         fast_dt->key.width != want_w || fast_dt->key.height != want_h);
    if (need_dim_scan) {
        const uint64_t target_cpu_va = lva.Get(gpu, gpu_va);
        CachedDepthTarget *best_dt = nullptr;
        for (auto &[cand_key, cand] : gpu->depth_cache) {
            if (cand.image == VK_NULL_HANDLE || !cand.initialized ||
                (gpu->has_active_depth && cand_key == gpu->active_depth_key) ||
                cand_key.width != want_w || cand_key.height != want_h) {
                continue;
            }
            bool match = (cand_key.addr == gpu_va);
            if (!match && target_cpu_va != 0ULL) {
                uint64_t cand_cpu_va = 0ULL;
                if (ResolveGpuVa(gpu, cand_key.addr, 1ULL, cand_cpu_va) &&
                    cand_cpu_va == target_cpu_va) {
                    match = true;
                }
            }
            if (match && (!best_dt || cand.last_use_seq > best_dt->last_use_seq)) {
                best_dt = &cand;
            }
        }
        if (best_dt) {
            return best_dt;
        }
    }
    return fast_dt;
}

CachedDepthTarget *EnsureSharedDepthTarget(
    EdenVkMaxwellGpu *gpu,
    uint64_t depth_addr,
    uint32_t width,
    uint32_t height,
    VkFormat depth_vk_format = VK_FORMAT_D32_SFLOAT
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || !gpu->allocator ||
        depth_addr == 0ULL || width == 0u || height == 0u || width > 4096u || height > 4096u) {
        return nullptr;
    }
    const DepthCacheKey key{depth_addr, width, height, depth_vk_format};
    auto register_depth_aliases = [&]() {
        gpu->depth_va_to_key[depth_addr] = key;
        uint64_t cpu_va = 0ULL;
        if (ResolveGpuVa(gpu, depth_addr, 1ULL, cpu_va) && cpu_va != 0ULL) {
            gpu->depth_cpu_va_to_key[cpu_va] = key;
        }
    };
    if (auto it = gpu->depth_cache.find(key);
        it != gpu->depth_cache.end() && it->second.image != VK_NULL_HANDLE) {
        it->second.last_use_seq = ++gpu->rt_use_seq;
        register_depth_aliases();
        return &it->second;
    }
    if (!FlushPendingDraws(gpu)) {
        return nullptr;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    if (gpu->depth_cache.size() >= 128u) {
        vkDeviceWaitIdle(dev);
        MarkAllBatchSlotsIdle(gpu);
        DestroyAllCachedRenderTargets(gpu);
    }

    CachedDepthTarget dt{};
    dt.key = key;
    dt.last_use_seq = ++gpu->rt_use_seq;

    VmaAllocationCreateInfo vaci{};
    vaci.usage = VMA_MEMORY_USAGE_AUTO;
    vaci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;

    VkImageCreateInfo dici{};
    dici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    dici.imageType = VK_IMAGE_TYPE_2D;
    dici.format = depth_vk_format;
    dici.extent = {width, height, 1u};
    dici.mipLevels = 1u;
    dici.arrayLayers = 1u;
    dici.samples = VK_SAMPLE_COUNT_1_BIT;
    dici.tiling = VK_IMAGE_TILING_OPTIMAL;
    dici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT;
    dici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    dici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vmaCreateImage(gpu->allocator, &dici, &vaci, &dt.image, &dt.alloc, nullptr) != VK_SUCCESS) {
        DestroyCachedDepthTarget(dev, gpu->allocator, dt);
        return nullptr;
    }

    VkImageViewCreateInfo divci{};
    divci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    divci.image = dt.image;
    divci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    divci.format = depth_vk_format;
    divci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
    if (vkCreateImageView(dev, &divci, nullptr, &dt.view) != VK_SUCCESS) {
        DestroyCachedDepthTarget(dev, gpu->allocator, dt);
        return nullptr;
    }

    auto [ins, ins_ok] = gpu->depth_cache.emplace(key, std::move(dt));
    (void)ins_ok;
    register_depth_aliases();
    ClearBatchStaticTexCache(gpu);
    gpu->tex_rt_gen++;
    return &ins->second;
}

bool IsColorTargetActiveInRt(const EdenVkMaxwellGpu *gpu, const ColorCacheKey &ck) noexcept {
    if (!gpu || !gpu->has_active_rt || ck.addr == 0ULL) {
        return false;
    }
    const CachedRenderTarget *act = gpu->active_rt_ptr;
    if (!act || !(act->key == gpu->active_rt_key)) {
        auto act_it = gpu->rt_cache.find(gpu->active_rt_key);
        if (act_it == gpu->rt_cache.end()) {
            return false;
        }
        act = &act_it->second;
    }
    const uint32_t act_mrt = std::clamp(act->key.mrt_count, 1u, kMaxMrtCount);
    for (uint32_t i = 0u; i < act_mrt; i++) {
        if (!act->owns_color[i] && act->color_keys[i] == ck) {
            return true;
        }
    }
    return false;
}

CachedColorTarget *FindCachedColorTarget(
    EdenVkMaxwellGpu *gpu,
    uint64_t gpu_va,
    uint32_t expected_w = 0u,
    uint32_t expected_h = 0u,
    LazyGpuVa *lazy_cpu_va = nullptr
) {
    if (!gpu || gpu_va == 0ULL) {
        return nullptr;
    }
    CachedColorTarget *fast_ct = nullptr;
    const std::vector<CachedColorTarget *> *va_cands = nullptr;
    if (auto va_it = gpu->color_ptrs_by_va.find(gpu_va);
        va_it != gpu->color_ptrs_by_va.end() && !va_it->second.empty()) {
        va_cands = &va_it->second;
        for (auto rit = va_cands->rbegin(); rit != va_cands->rend(); ++rit) {
            if (*rit && (*rit)->image != VK_NULL_HANDLE) {
                fast_ct = *rit;
                break;
            }
        }
    }
    LazyGpuVa local_lazy;
    LazyGpuVa &lva = lazy_cpu_va ? *lazy_cpu_va : local_lazy;
    const std::vector<CachedColorTarget *> *cpu_cands = nullptr;
    if (!fast_ct) {
        const uint64_t resolved = lva.Get(gpu, gpu_va);
        if (resolved != 0ULL) {
            if (auto cpu_it = gpu->color_ptrs_by_cpu_va.find(resolved);
                cpu_it != gpu->color_ptrs_by_cpu_va.end() && !cpu_it->second.empty()) {
                cpu_cands = &cpu_it->second;
                for (auto rit = cpu_cands->rbegin(); rit != cpu_cands->rend(); ++rit) {
                    if (*rit && (*rit)->image != VK_NULL_HANDLE) {
                        fast_ct = *rit;
                        break;
                    }
                }
            }
        }
    }

    if (!fast_ct) {
        return nullptr;
    }

    const bool need_dim_scan =
        expected_w > 0u && expected_h > 0u &&
        (!fast_ct->initialized || IsColorTargetActiveInRt(gpu, fast_ct->key) ||
         fast_ct->key.width != expected_w || fast_ct->key.height != expected_h);
    if (need_dim_scan) {
        CachedColorTarget *best_ct = nullptr;
        auto consider_ct_cands = [&](const std::vector<CachedColorTarget *> *cands) {
            if (!cands) return;
            for (CachedColorTarget *cand : *cands) {
                if (!cand || cand->image == VK_NULL_HANDLE || !cand->initialized ||
                    IsColorTargetActiveInRt(gpu, cand->key) ||
                    cand->key.width != expected_w || cand->key.height != expected_h) {
                    continue;
                }
                if (!best_ct || cand->last_use_seq > best_ct->last_use_seq) {
                    best_ct = cand;
                }
            }
        };
        consider_ct_cands(va_cands);
        if (!cpu_cands) {
            const uint64_t target_cpu_va = lva.Get(gpu, gpu_va);
            if (target_cpu_va != 0ULL) {
                if (auto cpu_it = gpu->color_ptrs_by_cpu_va.find(target_cpu_va);
                    cpu_it != gpu->color_ptrs_by_cpu_va.end()) {
                    cpu_cands = &cpu_it->second;
                }
            }
        }
        consider_ct_cands(cpu_cands);
        if (best_ct) {
            return best_ct;
        }
    }

    return fast_ct;
}

CachedColorTarget *EnsureSharedColorTarget(
    EdenVkMaxwellGpu *gpu,
    uint64_t addr,
    uint32_t width,
    uint32_t height,
    uint32_t maxwell_fmt,
    VkFormat vk_fmt
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || !gpu->allocator ||
        addr == 0ULL || width == 0u || height == 0u || width > 4096u || height > 4096u ||
        vk_fmt == VK_FORMAT_UNDEFINED) {
        return nullptr;
    }
    const ColorCacheKey key{addr, width, height, vk_fmt};
    auto register_color_aliases = [&](CachedColorTarget *ct_ptr) {
        gpu->color_va_to_key[addr] = key;
        PushUniqueColorPtr(gpu->color_ptrs_by_va[addr], ct_ptr);
        uint64_t cpu_va = 0ULL;
        if (ResolveGpuVa(gpu, addr, 1ULL, cpu_va) && cpu_va != 0ULL) {
            gpu->color_cpu_va_to_key[cpu_va] = key;
            PushUniqueColorPtr(gpu->color_ptrs_by_cpu_va[cpu_va], ct_ptr);
        }
    };
    if (auto it = gpu->color_cache.find(key);
        it != gpu->color_cache.end() && it->second.image != VK_NULL_HANDLE) {
        it->second.last_use_seq = ++gpu->rt_use_seq;
        if (maxwell_fmt != 0u) {
            it->second.maxwell_format = maxwell_fmt;
        }
        register_color_aliases(&it->second);
        return &it->second;
    }
    if (!FlushPendingDraws(gpu)) {
        return nullptr;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    if (gpu->color_cache.size() >= 512u) {
        auto victim = gpu->color_cache.end();
        for (auto it = gpu->color_cache.begin(); it != gpu->color_cache.end(); ++it) {
            if (IsColorTargetActiveInRt(gpu, it->first)) {
                continue;
            }
            if (victim == gpu->color_cache.end() || it->second.last_use_seq < victim->second.last_use_seq) {
                victim = it;
            }
        }
        if (victim != gpu->color_cache.end()) {
            vkDeviceWaitIdle(dev);
            MarkAllBatchSlotsIdle(gpu);
            gpu->tex_rt_gen++;
            const ColorCacheKey victim_key = victim->first;
            for (auto rt_it = gpu->rt_cache.begin(); rt_it != gpu->rt_cache.end();) {
                bool uses_victim = false;
                const uint32_t rt_mrt = std::clamp(rt_it->second.key.mrt_count, 1u, kMaxMrtCount);
                for (uint32_t i = 0u; i < rt_mrt; i++) {
                    if (!rt_it->second.owns_color[i] && rt_it->second.color_keys[i] == victim_key) {
                        uses_victim = true;
                        break;
                    }
                }
                if (uses_victim) {
                    EraseRtCacheAlias(gpu, rt_it->first);
                    if (gpu->active_rt_ptr == &rt_it->second) {
                        gpu->rt_state_clean = false;
                        gpu->active_rt_ptr = nullptr;
                    }
                    DestroyCachedRenderTarget(dev, gpu->allocator, rt_it->second);
                    rt_it = gpu->rt_cache.erase(rt_it);
                } else {
                    ++rt_it;
                }
            }
            for (auto it = gpu->color_va_to_key.begin(); it != gpu->color_va_to_key.end();) {
                if (it->second == victim_key) {
                    it = gpu->color_va_to_key.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = gpu->color_cpu_va_to_key.begin(); it != gpu->color_cpu_va_to_key.end();) {
                if (it->second == victim_key) {
                    it = gpu->color_cpu_va_to_key.erase(it);
                } else {
                    ++it;
                }
            }
            auto erase_color_ptrs = [&](auto &map) {
                for (auto it = map.begin(); it != map.end();) {
                    auto &vec = it->second;
                    for (size_t i = 0u; i < vec.size();) {
                        if (!vec[i] || vec[i]->key == victim_key) {
                            vec[i] = vec.back();
                            vec.pop_back();
                        } else {
                            i++;
                        }
                    }
                    if (vec.empty()) {
                        it = map.erase(it);
                    } else {
                        ++it;
                    }
                }
            };
            erase_color_ptrs(gpu->color_ptrs_by_va);
            erase_color_ptrs(gpu->color_ptrs_by_cpu_va);
            DestroyCachedColorTarget(dev, gpu->allocator, victim->second);
            gpu->color_cache.erase(victim);
        }
    }

    CachedColorTarget ct{};
    ct.key = key;
    ct.maxwell_format = maxwell_fmt;
    ct.last_use_seq = ++gpu->rt_use_seq;

    VmaAllocationCreateInfo vaci{};
    vaci.usage = VMA_MEMORY_USAGE_AUTO;
    vaci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = vk_fmt;
    ici.extent = {width, height, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vmaCreateImage(gpu->allocator, &ici, &vaci, &ct.image, &ct.alloc, nullptr) != VK_SUCCESS) {
        DestroyCachedColorTarget(dev, gpu->allocator, ct);
        return nullptr;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = ct.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = vk_fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    if (vkCreateImageView(dev, &ivci, nullptr, &ct.view) != VK_SUCCESS) {
        DestroyCachedColorTarget(dev, gpu->allocator, ct);
        return nullptr;
    }

    auto [ins, ins_ok] = gpu->color_cache.emplace(key, std::move(ct));
    (void)ins_ok;
    register_color_aliases(&ins->second);
    ClearBatchStaticTexCache(gpu);
    gpu->tex_rt_gen++;
    return &ins->second;
}

bool EnsureRenderTarget(
    EdenVkMaxwellGpu *gpu,
    uint32_t width,
    uint32_t height,
    uint32_t mrt_count,
    bool depth_only = false
) {
    if (!gpu || width == 0 || height == 0 || width > 4096u || height > 4096u) {
        return false;
    }
    mrt_count = std::clamp(mrt_count, 1u, kMaxMrtCount);
    if (gpu->rt_state_clean && gpu->has_active_rt && gpu->active_rt_ptr &&
        gpu->active_rt_depth_only == depth_only &&
        gpu->active_rt_mrt_count == mrt_count &&
        gpu->target_w == width && gpu->target_h == height &&
        !gpu->clear_color_pending && !gpu->clear_depth_pending &&
        gpu->framebuffer && gpu->color_images[0] && gpu->depth_image) {
        gpu->active_rt_ptr->last_use_seq = ++gpu->rt_use_seq;
        gpu->target_initialized = gpu->active_rt_ptr->initialized;
        return true;
    }
    VkPhysicalDevice phys = (gpu->vk_ctx && gpu->vk_ctx->phys_dev)
                                ? static_cast<VkPhysicalDevice>(gpu->vk_ctx->phys_dev)
                                : VK_NULL_HANDLE;
    const VkFormat depth_vk_fmt = MapMaxwellDepthFormat(phys, gpu->depth_format, gpu);
    std::array<VkFormat, kMaxMrtCount> color_fmts{};
    std::array<uint32_t, kMaxMrtCount> color_raw_fmts{};
    std::array<uint64_t, kMaxMrtCount> eff_color_addrs{};
    uint32_t bound_slot_mask = 0u;
    color_fmts.fill(VK_FORMAT_R8G8B8A8_UNORM);
    if (!depth_only) {
        for (uint32_t i = 0; i < mrt_count; i++) {
            uint32_t raw_fmt = gpu->rts[i].format;
            if (i == 0u && raw_fmt == 0u) {
                raw_fmt = gpu->rt_format;
            }
            color_raw_fmts[i] = raw_fmt;
            color_fmts[i] = MapMaxwellRtFormat(phys, raw_fmt, gpu->framebuffer_srgb, gpu);

            uint64_t addr = gpu->rts[i].addr;
            if (i == 0u && addr == 0ULL) {
                addr = gpu->rt_addr;
            }
            const uint32_t cm = gpu->color_mask[gpu->color_mask_common ? 0u : i];
            const bool slot_bound =
                (raw_fmt != 0u && addr != 0ULL &&
                 (cm != 0u || (gpu->clear_color_pending && gpu->clear_rt_index == i)));
            if (slot_bound) {
                eff_color_addrs[i] = addr;
                bound_slot_mask |= (1u << i);
            }
        }
    }
    uint64_t mrt_fmt_hash = HashMrtFormats(mrt_count, color_fmts.data(), depth_vk_fmt);
    mrt_fmt_hash = HashMix64(mrt_fmt_hash, &bound_slot_mask, sizeof(bound_slot_mask));
    const uint64_t key_addr = depth_only ? gpu->depth_addr : eff_color_addrs[0];
    const uint32_t key_fmt = depth_only ? 0u : color_raw_fmts[0];
    uint64_t shared_depth_addr = 0ULL;
    if (depth_only) {
        shared_depth_addr = gpu->depth_addr;
    } else if (gpu->depth_addr != 0ULL && gpu->depth_target_enable &&
               (gpu->depth_test_enable || gpu->clear_depth_pending)) {
        const uint32_t dw = ResolveLogicalDepthWidth(gpu, gpu->depth_width);
        const uint32_t dh = gpu->depth_height;
        if (dw == 0u || dh == 0u || (dw == width && dh == height)) {
            shared_depth_addr = gpu->depth_addr;
        }
    }
    const RtCacheKey key{key_addr, shared_depth_addr, width, height, key_fmt, mrt_count, mrt_fmt_hash};
    const VkDeviceSize need_bytes = static_cast<VkDeviceSize>(width) * height * 4ULL;

    auto sync_active = [&](CachedRenderTarget &rt, bool bump_rt_gen) {
        rt.last_use_seq = ++gpu->rt_use_seq;
        const bool switched = !gpu->has_active_rt || !(gpu->active_rt_key == key) ||
                              !(gpu->active_depth_key == rt.shared_depth_key);
        gpu->active_rt_key = key;
        gpu->has_active_rt = true;
        gpu->active_rt_ptr = &rt;
        gpu->active_rt_mrt_count = mrt_count;
        gpu->active_rt_depth_only = depth_only;
        gpu->rt_state_clean = (!gpu->clear_color_pending && !gpu->clear_depth_pending);
        if (!switched && !bump_rt_gen) {
            gpu->target_w = width;
            gpu->target_h = height;
            gpu->target_mrt_count = mrt_count;
            gpu->target_initialized = rt.initialized;
            return;
        }
        gpu->tex_rt_gen++;
        if (GpuTraceEnabled()) gpu->trace.frame_tex_inval_rt++;
        gpu->color_images = rt.color_images;
        gpu->color_allocs = rt.color_allocs;
        gpu->color_views = rt.color_views;
        gpu->depth_image = rt.depth_image;
        gpu->depth_alloc = rt.depth_alloc;
        gpu->depth_view = rt.depth_view;
        gpu->framebuffer = rt.framebuffer;
        gpu->target_w = width;
        gpu->target_h = height;
        gpu->target_mrt_count = mrt_count;
        gpu->target_initialized = rt.initialized;
        gpu->has_active_depth = (rt.shared_depth_key.addr != 0ULL);
        gpu->active_depth_key = rt.shared_depth_key;
        if (gpu->has_active_depth) {
            if (CachedDepthTarget *dt = FindCachedDepthByKey(gpu, rt.shared_depth_key)) {
                dt->last_use_seq = gpu->rt_use_seq;
            }
            gpu->depth_va_to_key[rt.shared_depth_key.addr] = rt.shared_depth_key;
            uint64_t cpu_va = 0ULL;
            if (ResolveGpuVa(gpu, rt.shared_depth_key.addr, 1ULL, cpu_va) && cpu_va != 0ULL) {
                gpu->depth_cpu_va_to_key[cpu_va] = rt.shared_depth_key;
            }
        }
        const uint32_t rt_mrt = std::clamp(rt.key.mrt_count, 1u, kMaxMrtCount);
        for (uint32_t i = 0u; i < rt_mrt; i++) {
            if (!rt.owns_color[i] && rt.color_keys[i].addr != 0ULL) {
                CachedColorTarget *ct = FindCachedColorByKey(gpu, rt.color_keys[i]);
                if (ct) {
                    ct->last_use_seq = gpu->rt_use_seq;
                }
                gpu->color_va_to_key[rt.color_keys[i].addr] = rt.color_keys[i];
                if (ct) {
                    PushUniqueColorPtr(gpu->color_ptrs_by_va[rt.color_keys[i].addr], ct);
                }
                uint64_t cpu_va = 0ULL;
                if (ResolveGpuVa(gpu, rt.color_keys[i].addr, 1ULL, cpu_va) && cpu_va != 0ULL) {
                    gpu->color_cpu_va_to_key[cpu_va] = rt.color_keys[i];
                    if (ct) {
                        PushUniqueColorPtr(gpu->color_ptrs_by_cpu_va[cpu_va], ct);
                    }
                }
            }
        }
    };

    auto rt_color_attachments_match = [&](const CachedRenderTarget &rt) -> bool {
        if (depth_only) {
            return true;
        }
        for (uint32_t i = 0u; i < mrt_count; i++) {
            if (rt.color_addrs[i] != eff_color_addrs[i]) {
                return false;
            }
            if (!rt.owns_color[i] && !FindCachedColorByKey(gpu, rt.color_keys[i])) {
                return false;
            }
        }
        return true;
    };

    auto sync_rt_addrs = [&](CachedRenderTarget &rt) {
        bool changed = false;
        if (depth_only) {
            for (uint64_t &ca : rt.color_addrs) {
                if (ca != 0ULL) {
                    ca = 0ULL;
                    changed = true;
                }
            }
        } else {
            for (uint32_t i = 0u; i < mrt_count; i++) {
                if (rt.color_addrs[i] != eff_color_addrs[i]) {
                    rt.color_addrs[i] = eff_color_addrs[i];
                    changed = true;
                }
            }
        }
        if (rt.depth_addr != shared_depth_addr) {
            rt.depth_addr = shared_depth_addr;
            changed = true;
        }
        return changed;
    };

    if (gpu->has_active_rt && gpu->active_rt_key == key &&
        gpu->framebuffer && gpu->color_images[0] && gpu->depth_image) {
        if (!EnsureStagingBuffer(gpu, need_bytes)) {
            return false;
        }
        auto it = gpu->rt_cache.find(key);
        if (it != gpu->rt_cache.end() && rt_color_attachments_match(it->second)) {
            const bool addrs_changed = sync_rt_addrs(it->second);
            if (addrs_changed) {
                EraseRtCacheAlias(gpu, key);
                RegisterRtCacheAlias(gpu, it->second);
            }
            sync_active(it->second, addrs_changed);
            return true;
        }
    }

    VkRenderPass clear_rp = VK_NULL_HANDLE;
    VkRenderPass load_rp = VK_NULL_HANDLE;
    if (!EnsureMrtRenderPasses(gpu, mrt_count, color_fmts.data(), &clear_rp, &load_rp, depth_vk_fmt) ||
        !EnsureStagingBuffer(gpu, need_bytes)) {
        return false;
    }

    auto existing = gpu->rt_cache.find(key);
    if (existing != gpu->rt_cache.end()) {
        if (rt_color_attachments_match(existing->second)) {
            const bool addrs_changed = sync_rt_addrs(existing->second);
            if (addrs_changed) {
                EraseRtCacheAlias(gpu, key);
            }
            RegisterRtCacheAlias(gpu, existing->second);
            sync_active(existing->second, addrs_changed);
            return true;
        }
        if (!FlushPendingDraws(gpu)) {
            return false;
        }
        vkDeviceWaitIdle(static_cast<VkDevice>(gpu->vk_ctx->device));
        MarkAllBatchSlotsIdle(gpu);
        EraseRtCacheAlias(gpu, key);
        if (gpu->active_rt_ptr == &existing->second) {
            gpu->rt_state_clean = false;
            gpu->active_rt_ptr = nullptr;
        }
        DestroyCachedRenderTarget(static_cast<VkDevice>(gpu->vk_ctx->device), gpu->allocator, existing->second);
        gpu->rt_cache.erase(existing);
        if (gpu->has_active_rt && gpu->active_rt_key == key) {
            gpu->has_active_rt = false;
            gpu->active_rt_key = {};
            gpu->rt_state_clean = false;
            gpu->active_rt_ptr = nullptr;
            gpu->has_active_depth = false;
            gpu->active_depth_key = {};
            gpu->framebuffer = VK_NULL_HANDLE;
            gpu->color_images.fill(VK_NULL_HANDLE);
            gpu->color_allocs.fill(VK_NULL_HANDLE);
            gpu->color_views.fill(VK_NULL_HANDLE);
            gpu->depth_image = VK_NULL_HANDLE;
            gpu->depth_alloc = VK_NULL_HANDLE;
            gpu->depth_view = VK_NULL_HANDLE;
            gpu->target_initialized = false;
        }
    }

    if (!FlushPendingDraws(gpu)) {
        return false;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);

    /* Cap RT cache at 512 entries to bound VRAM usage */
    if (gpu->rt_cache.size() >= 512u) {
        auto victim = gpu->rt_cache.begin();
        for (auto it = gpu->rt_cache.begin(); it != gpu->rt_cache.end(); ++it) {
            if (it->second.last_use_seq < victim->second.last_use_seq) {
                victim = it;
            }
        }
        if (victim != gpu->rt_cache.end()) {
            vkDeviceWaitIdle(dev);
            MarkAllBatchSlotsIdle(gpu);
            gpu->tex_rt_gen++;
            const RtCacheKey victim_key = victim->first;
            const bool victim_depth_only = IsDepthOnlyCachedRt(victim->second);
            EraseRtCacheAlias(gpu, victim_key);
            if (gpu->active_rt_ptr == &victim->second) {
                gpu->rt_state_clean = false;
                gpu->active_rt_ptr = nullptr;
            }
            DestroyCachedRenderTarget(dev, gpu->allocator, victim->second);
            gpu->rt_cache.erase(victim);
            if (gpu->has_active_rt && gpu->active_rt_key == victim_key) {
                gpu->has_active_rt = false;
                gpu->active_rt_key = {};
                gpu->rt_state_clean = false;
                gpu->active_rt_ptr = nullptr;
                gpu->has_active_depth = false;
                gpu->active_depth_key = {};
                gpu->framebuffer = VK_NULL_HANDLE;
                gpu->color_images.fill(VK_NULL_HANDLE);
                gpu->color_views.fill(VK_NULL_HANDLE);
                gpu->depth_image = VK_NULL_HANDLE;
                gpu->depth_view = VK_NULL_HANDLE;
                gpu->target_initialized = false;
            }
            if (!victim_depth_only && victim_key.addr != 0ULL) {
                uint64_t victim_cpu_va = 0ULL;
                if (ResolveGpuVa(gpu, victim_key.addr, 1ULL, victim_cpu_va) && victim_cpu_va != 0ULL &&
                    gpu->rt_cpu_va_to_cache_key.find(victim_cpu_va) == gpu->rt_cpu_va_to_cache_key.end()) {
                    const RtCacheKey *best_alias = nullptr;
                    uint64_t best_seq = 0;
                    for (const auto &[cand_key, cand_rt] : gpu->rt_cache) {
                        if (cand_key.addr == 0ULL || IsDepthOnlyCachedRt(cand_rt)) {
                            continue;
                        }
                        uint64_t cand_cpu_va = 0ULL;
                        if (ResolveGpuVa(gpu, cand_key.addr, 1ULL, cand_cpu_va) &&
                            cand_cpu_va == victim_cpu_va &&
                            (!best_alias || cand_rt.last_use_seq >= best_seq)) {
                            best_alias = &cand_key;
                            best_seq = cand_rt.last_use_seq;
                        }
                    }
                    if (best_alias) {
                        gpu->rt_cpu_va_to_cache_key[victim_cpu_va] = *best_alias;
                    }
                }
            }
        }
    }

    CachedRenderTarget rt{};
    rt.key = key;
    rt.color_vk_formats = color_fmts;
    rt.depth_vk_format = depth_vk_fmt;
    rt.color_addrs = eff_color_addrs;
    rt.depth_addr = shared_depth_addr;

    VmaAllocationCreateInfo vaci{};
    vaci.usage = VMA_MEMORY_USAGE_AUTO;
    vaci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;

    std::vector<VkImageView> fb_atts;
    fb_atts.reserve(mrt_count + 1u);

    for (uint32_t i = 0; i < mrt_count; i++) {
        const uint64_t caddr = eff_color_addrs[i];
        if (caddr != 0ULL) {
            CachedColorTarget *ct = EnsureSharedColorTarget(
                gpu, caddr, width, height, color_raw_fmts[i], color_fmts[i]
            );
            if (!ct) {
                DestroyCachedRenderTarget(dev, gpu->allocator, rt);
                return false;
            }
            rt.owns_color[i] = false;
            rt.color_keys[i] = ct->key;
            rt.color_images[i] = ct->image;
            rt.color_views[i] = ct->view;
            rt.color_allocs[i] = VK_NULL_HANDLE;
            fb_atts.push_back(ct->view);
        } else {
            rt.owns_color[i] = true;
            rt.color_keys[i] = {};
            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = color_fmts[i];
            ici.extent = {width, height, 1u};
            ici.mipLevels = 1u;
            ici.arrayLayers = 1u;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        VK_IMAGE_USAGE_SAMPLED_BIT;
            ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vmaCreateImage(gpu->allocator, &ici, &vaci, &rt.color_images[i], &rt.color_allocs[i], nullptr) != VK_SUCCESS) {
                DestroyCachedRenderTarget(dev, gpu->allocator, rt);
                return false;
            }

            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = rt.color_images[i];
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = color_fmts[i];
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            if (vkCreateImageView(dev, &ivci, nullptr, &rt.color_views[i]) != VK_SUCCESS) {
                DestroyCachedRenderTarget(dev, gpu->allocator, rt);
                return false;
            }
            fb_atts.push_back(rt.color_views[i]);
        }
    }

    if (shared_depth_addr != 0ULL) {
        CachedDepthTarget *dt = EnsureSharedDepthTarget(gpu, shared_depth_addr, width, height, depth_vk_fmt);
        if (!dt) {
            DestroyCachedRenderTarget(dev, gpu->allocator, rt);
            return false;
        }
        rt.owns_depth = false;
        rt.shared_depth_key = dt->key;
        rt.depth_addr = shared_depth_addr;
        rt.depth_image = dt->image;
        rt.depth_alloc = dt->alloc;
        rt.depth_view = dt->view;
        fb_atts.push_back(dt->view);
    } else {
        rt.owns_depth = true;
        rt.shared_depth_key = {};
        rt.depth_addr = 0ULL;

        VkImageCreateInfo dici{};
        dici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        dici.imageType = VK_IMAGE_TYPE_2D;
        dici.format = depth_vk_fmt;
        dici.extent = {width, height, 1u};
        dici.mipLevels = 1u;
        dici.arrayLayers = 1u;
        dici.samples = VK_SAMPLE_COUNT_1_BIT;
        dici.tiling = VK_IMAGE_TILING_OPTIMAL;
        dici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT;
        dici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        dici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vmaCreateImage(gpu->allocator, &dici, &vaci, &rt.depth_image, &rt.depth_alloc, nullptr) != VK_SUCCESS) {
            DestroyCachedRenderTarget(dev, gpu->allocator, rt);
            return false;
        }

        VkImageViewCreateInfo divci{};
        divci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        divci.image = rt.depth_image;
        divci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        divci.format = depth_vk_fmt;
        divci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
        if (vkCreateImageView(dev, &divci, nullptr, &rt.depth_view) != VK_SUCCESS) {
            DestroyCachedRenderTarget(dev, gpu->allocator, rt);
            return false;
        }
        fb_atts.push_back(rt.depth_view);
    }

    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = clear_rp;
    fbci.attachmentCount = static_cast<uint32_t>(fb_atts.size());
    fbci.pAttachments = fb_atts.data();
    fbci.width = width;
    fbci.height = height;
    fbci.layers = 1u;
    if (vkCreateFramebuffer(dev, &fbci, nullptr, &rt.framebuffer) != VK_SUCCESS) {
        DestroyCachedRenderTarget(dev, gpu->allocator, rt);
        return false;
    }

    auto [ins, ins_ok] = gpu->rt_cache.emplace(key, std::move(rt));
    (void)ins_ok;
    RegisterRtCacheAlias(gpu, ins->second);
    sync_active(ins->second, true);
    ClearBatchStaticTexCache(gpu);
    gpu->tex_rt_gen++;
    return true;
}

bool TryBindHostZeroCopy(
    EdenVkMaxwellGpu *gpu,
    uint64_t gpu_va,
    uint64_t byte_len,
    VkDeviceSize align_req,
    VkBuffer &out_buf,
    VkDeviceSize &out_off
) {
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    if (!gpu || !gpu->zero_copy_enabled || !gpu->fn_get_host_mem_props ||
        !gpu->guest_base || !gpu->vk_ctx || !gpu->vk_ctx->device ||
        !gpu->vk_ctx->phys_dev || gpu_va == 0ULL || byte_len == 0ULL) {
        return false;
    }
    constexpr uint64_t kChunkSize = 1ULL * 1024ULL * 1024ULL;
    if (byte_len > kChunkSize) {
        if (GpuTraceEnabled()) gpu->zc_miss_cross++;
        return false;
    }
    if (gpu->zc_hot_page_count > 0u) {
        const uint64_t end_va = (UINT64_MAX - gpu_va >= byte_len) ? (gpu_va + byte_len) : UINT64_MAX;
        const uint64_t p0 = gpu_va >> 16;
        const uint64_t p1 = (end_va - 1ULL) >> 16;
        for (uint32_t i = 0; i < gpu->zc_hot_page_count; ++i) {
            const uint64_t hp = gpu->zc_hot_pages[i];
            if (hp >= p0 && hp <= p1) {
                if (GpuTraceEnabled()) gpu->zc_miss_import++;
                return false;
            }
        }
    }
    uint64_t guest_va = 0ULL;
    if (!ResolveGpuVa(gpu, gpu_va, byte_len, guest_va)) {
        if (GpuTraceEnabled()) gpu->zc_miss_resolve++;
        return false;
    }
    const uintptr_t host_addr = reinterpret_cast<uintptr_t>(gpu->guest_base + guest_va);
    if (align_req > 1ULL && (host_addr & (static_cast<uintptr_t>(align_req) - 1u)) != 0u) {
        if (GpuTraceEnabled()) gpu->zc_miss_align++;
        return false;
    }
    const uint64_t chunk_base = guest_va & ~(kChunkSize - 1ULL);
    const uint64_t chunk_off = guest_va - chunk_base;
    if (chunk_off + byte_len > kChunkSize) {
        if (GpuTraceEnabled()) gpu->zc_miss_cross++;
        return false;
    }
    if (chunk_base + kChunkSize > gpu->guest_arena_size) {
        if (GpuTraceEnabled()) gpu->zc_miss_import++;
        return false;
    }

    if (gpu->zc_last_chunk_base == chunk_base && gpu->zc_last_chunk_buf != VK_NULL_HANDLE) {
        if (GpuTraceEnabled()) gpu->zc_hits++;
        out_buf = gpu->zc_last_chunk_buf;
        out_off = static_cast<VkDeviceSize>(chunk_off);
        return true;
    }
    const size_t ch_l1_idx = static_cast<size_t>(((chunk_base >> 20) ^ (chunk_base >> 26)) & 63ULL);
    auto &ch_l1 = gpu->host_chunk_l1[ch_l1_idx];
    if (ch_l1.chunk_base == chunk_base && ch_l1.ptr != nullptr) {
        if (ch_l1.ptr->failed) {
            if (GpuTraceEnabled()) gpu->zc_miss_import++;
            return false;
        }
        if (ch_l1.ptr->buf != VK_NULL_HANDLE) {
            if (GpuTraceEnabled()) gpu->zc_hits++;
            gpu->zc_last_chunk_base = chunk_base;
            gpu->zc_last_chunk_buf = ch_l1.ptr->buf;
            out_buf = ch_l1.ptr->buf;
            out_off = static_cast<VkDeviceSize>(chunk_off);
            return true;
        }
    }
    auto &chunk = gpu->host_mem_chunks[chunk_base];
    ch_l1 = {chunk_base, &chunk};
    if (chunk.failed) {
        if (GpuTraceEnabled()) gpu->zc_miss_import++;
        return false;
    }
    if (chunk.buf == VK_NULL_HANDLE) {
        VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
        VkPhysicalDevice phys = static_cast<VkPhysicalDevice>(gpu->vk_ctx->phys_dev);
        void *import_ptr = gpu->guest_base + chunk_base;
        const VkDeviceSize import_align = std::max<VkDeviceSize>(4096ULL, gpu->min_host_import_align);
        if ((reinterpret_cast<uintptr_t>(import_ptr) & (static_cast<uintptr_t>(import_align) - 1u)) != 0u) {
            chunk.failed = true;
            gpu->zc_chunks_fail++;
            gpu->zc_last_err = -1;
            if (GpuTraceEnabled()) gpu->zc_miss_import++;
            return false;
        }
        VkMemoryHostPointerPropertiesEXT hp_props{};
        hp_props.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        VkResult hpr = gpu->fn_get_host_mem_props(
            dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, import_ptr, &hp_props);
        if (hpr != VK_SUCCESS || hp_props.memoryTypeBits == 0u) {
            chunk.failed = true;
            gpu->zc_chunks_fail++;
            gpu->zc_last_err = static_cast<int32_t>(hpr);
            if (GpuTraceEnabled()) gpu->zc_miss_import++;
            return false;
        }
        VkPhysicalDeviceMemoryProperties mem_props{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
        uint32_t chosen_type = UINT32_MAX;
        for (uint32_t i = 0u; i < mem_props.memoryTypeCount; i++) {
            if ((hp_props.memoryTypeBits & (1u << i)) == 0u) continue;
            const VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
            if ((f & (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
                chosen_type = i;
                break;
            }
            if (chosen_type == UINT32_MAX && (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                chosen_type = i;
            }
        }
        if (chosen_type == UINT32_MAX) {
            for (uint32_t i = 0u; i < 32u; i++) {
                if ((hp_props.memoryTypeBits & (1u << i)) != 0u) {
                    chosen_type = i;
                    break;
                }
            }
        }

        VkExternalMemoryBufferCreateInfo ext_bci{};
        ext_bci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_bci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &ext_bci;
        bci.size = kChunkSize;
        bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &chunk.buf) != VK_SUCCESS) {
            chunk.buf = VK_NULL_HANDLE;
            chunk.failed = true;
            return false;
        }

        VkImportMemoryHostPointerInfoEXT imp_info{};
        imp_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        imp_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp_info.pHostPointer = import_ptr;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &imp_info;
        mai.allocationSize = kChunkSize;
        mai.memoryTypeIndex = chosen_type;
        VkResult mar = vkAllocateMemory(dev, &mai, nullptr, &chunk.mem);
        VkResult bbr = (mar == VK_SUCCESS) ? vkBindBufferMemory(dev, chunk.buf, chunk.mem, 0u) : mar;
        if (mar != VK_SUCCESS || bbr != VK_SUCCESS) {
            if (chunk.mem) vkFreeMemory(dev, chunk.mem, nullptr);
            vkDestroyBuffer(dev, chunk.buf, nullptr);
            chunk = {};
            chunk.failed = true;
            gpu->zc_chunks_fail++;
            gpu->zc_last_err = static_cast<int32_t>(mar != VK_SUCCESS ? mar : bbr);
            if (GpuTraceEnabled()) gpu->zc_miss_import++;
            return false;
        }
        chunk.size = kChunkSize;
        gpu->zc_chunks_ok++;
    }

    if (GpuTraceEnabled()) gpu->zc_hits++;
    gpu->zc_last_chunk_base = chunk_base;
    gpu->zc_last_chunk_buf = chunk.buf;
    out_buf = chunk.buf;
    out_off = static_cast<VkDeviceSize>(chunk_off);
    return true;
#else
    (void)gpu; (void)gpu_va; (void)byte_len; (void)align_req; (void)out_buf; (void)out_off;
    return false;
#endif
}

bool EnsureHostVisibleBuffer(
    EdenVkMaxwellGpu *gpu,
    VkBuffer &buf,
    VmaAllocation &alloc,
    VmaAllocationInfo &info,
    VkDeviceSize &cap,
    VkBufferUsageFlags usage,
    VkDeviceSize bytes_needed
) {
    if (!gpu || bytes_needed == 0) {
        return false;
    }
    if (buf && cap >= bytes_needed) {
        return true;
    }
    const VkDeviceSize alloc_sz =
        std::max<VkDeviceSize>(bytes_needed, std::max<VkDeviceSize>(cap * 2ULL, 65536ULL));
    const bool is_ubo_buf = (&buf == &gpu->ubo_buf);
    const bool is_ssbo_buf = (&buf == &gpu->ssbo_buf);
    bool recreate_texbuf_view = false;
    if (buf && gpu->allocator) {
        (void)FlushPendingDraws(gpu);
        vkDeviceWaitIdle(static_cast<VkDevice>(gpu->vk_ctx->device));
        MarkAllBatchSlotsIdle(gpu);
        if (is_ssbo_buf && gpu->fallback_texbuf_view && gpu->vk_ctx && gpu->vk_ctx->device) {
            vkDestroyBufferView(static_cast<VkDevice>(gpu->vk_ctx->device), gpu->fallback_texbuf_view, nullptr);
            gpu->fallback_texbuf_view = VK_NULL_HANDLE;
            recreate_texbuf_view = true;
        }
        vmaDestroyBuffer(gpu->allocator, buf, alloc);
        buf = VK_NULL_HANDLE;
        alloc = VK_NULL_HANDLE;
        info = {};
        cap = 0;
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = alloc_sz;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo vaci{};
    vaci.usage = VMA_MEMORY_USAGE_AUTO;
    vaci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                 VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                 VMA_ALLOCATION_CREATE_MAPPED_BIT;
    vaci.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (vmaCreateBuffer(gpu->allocator, &bci, &vaci, &buf, &alloc, &info) != VK_SUCCESS || !info.pMappedData) {
        if (buf) {
            vmaDestroyBuffer(gpu->allocator, buf, alloc);
            buf = VK_NULL_HANDLE;
            alloc = VK_NULL_HANDLE;
            info = {};
        }
        return false;
    }
    cap = alloc_sz;
    if (is_ubo_buf && info.pMappedData) {
        const VkDeviceSize zero_sz = std::min<VkDeviceSize>(kUboSlotSize, cap);
        std::memset(info.pMappedData, 0, static_cast<size_t>(zero_sz));
        vmaFlushAllocation(gpu->allocator, alloc, 0u, zero_sz);
    }
    if (is_ssbo_buf && info.pMappedData) {
        const VkDeviceSize zero_sz = std::min<VkDeviceSize>(kSsboSlotSize, cap);
        std::memset(info.pMappedData, 0, static_cast<size_t>(zero_sz));
        vmaFlushAllocation(gpu->allocator, alloc, 0u, zero_sz);
    }
    if (is_ssbo_buf && recreate_texbuf_view && gpu->vk_ctx && gpu->vk_ctx->device) {
        VkBufferViewCreateInfo bv_ci{};
        bv_ci.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
        bv_ci.buffer = gpu->ssbo_buf;
        bv_ci.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        bv_ci.offset = 0;
        bv_ci.range = kSsboSlotSize;
        if (vkCreateBufferView(static_cast<VkDevice>(gpu->vk_ctx->device), &bv_ci, nullptr,
                               &gpu->fallback_texbuf_view) != VK_SUCCESS) {
            return false;
        }
    }
    return true;
}

VkPrimitiveTopology MapMaxwellTopology(uint32_t maxwell_topo) noexcept {
    switch (maxwell_topo & 0xFFFFu) {
    case 0u: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case 1u: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case 3u: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case 5u: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    case 6u: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case 10u: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
    case 11u: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
    case 12u: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
    case 13u: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
    case 14u: return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    case 4u:
    default:
        return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }
}

VkCompareOp MapMaxwellCompareOp(uint32_t val) noexcept {
    switch (val) {
    case 1u:
    case 0x0200u:
        return VK_COMPARE_OP_NEVER;
    case 2u:
    case 0x0201u:
        return VK_COMPARE_OP_LESS;
    case 3u:
    case 0x0202u:
        return VK_COMPARE_OP_EQUAL;
    case 4u:
    case 0x0203u:
        return VK_COMPARE_OP_LESS_OR_EQUAL;
    case 5u:
    case 0x0204u:
        return VK_COMPARE_OP_GREATER;
    case 6u:
    case 0x0205u:
        return VK_COMPARE_OP_NOT_EQUAL;
    case 7u:
    case 0x0206u:
        return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case 8u:
    case 0x0207u:
    default:
        return VK_COMPARE_OP_ALWAYS;
    }
}

VkBlendFactor MapMaxwellBlendFactor(uint32_t val) noexcept {
    switch (val & 0xFFFFu) {
    case 0x0000u:
    case 0x0001u:
    case 0x4000u:
        return VK_BLEND_FACTOR_ZERO;
    case 0x0002u:
    case 0x4001u:
        return VK_BLEND_FACTOR_ONE;
    case 0x0003u:
    case 0x0300u:
    case 0x4300u:
        return VK_BLEND_FACTOR_SRC_COLOR;
    case 0x0004u:
    case 0x0301u:
    case 0x4301u:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 0x0005u:
    case 0x0302u:
    case 0x4302u:
        return VK_BLEND_FACTOR_SRC_ALPHA;
    case 0x0006u:
    case 0x0303u:
    case 0x4303u:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 0x0007u:
    case 0x0304u:
    case 0x4304u:
        return VK_BLEND_FACTOR_DST_ALPHA;
    case 0x0008u:
    case 0x0305u:
    case 0x4305u:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 0x0009u:
    case 0x0306u:
    case 0x4306u:
        return VK_BLEND_FACTOR_DST_COLOR;
    case 0x000Au:
    case 0x0307u:
    case 0x4307u:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 0x000Bu:
    case 0x0308u:
    case 0x4308u:
        return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 0x000Cu:
    case 0x8003u:
    case 0xC003u:
        return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 0x000Du:
    case 0x8004u:
    case 0xC004u:
        return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    case 0x000Eu:
    case 0x8001u:
    case 0xC001u:
        return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 0x000Fu:
    case 0x8002u:
    case 0xC002u:
        return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 0x0010u:
    case 0xC900u:
        return VK_BLEND_FACTOR_SRC1_COLOR;
    case 0x0011u:
    case 0xC901u:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case 0x0012u:
    case 0xC902u:
        return VK_BLEND_FACTOR_SRC1_ALPHA;
    case 0x0013u:
    case 0xC903u:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    default:
        return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp MapMaxwellBlendOp(uint32_t val) noexcept {
    switch (val & 0xFFFFu) {
    case 2u:
    case 0x800Au: /* GL_FUNC_SUBTRACT */
        return VK_BLEND_OP_SUBTRACT;
    case 3u:
    case 0x800Bu: /* GL_FUNC_REVERSE_SUBTRACT */
        return VK_BLEND_OP_REVERSE_SUBTRACT;
    case 4u:
    case 0x8007u: /* GL_MIN */
        return VK_BLEND_OP_MIN;
    case 5u:
    case 0x8008u: /* GL_MAX */
        return VK_BLEND_OP_MAX;
    case 1u:
    case 0x8006u: /* GL_FUNC_ADD */
    default:
        return VK_BLEND_OP_ADD;
    }
}

VkCullModeFlags MapMaxwellCullMode(bool enabled, uint32_t face) noexcept {
    if (!enabled) {
        return VK_CULL_MODE_NONE;
    }
    switch (face) {
    case 0x0404u: return VK_CULL_MODE_FRONT_BIT;
    case 0x0408u: return VK_CULL_MODE_FRONT_AND_BACK;
    case 0x0405u:
    default:
        return VK_CULL_MODE_BACK_BIT;
    }
}

VkFrontFace MapMaxwellFrontFace(uint32_t face) noexcept {
    return face == 0x0900u ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
}

VkSamplerAddressMode MapMaxwellWrapMode(uint32_t mode) noexcept {
    switch (mode & 7u) {
    case 0u: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case 1u: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case 2u:
    default:
        return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

Shader::CompareFunction MapMaxwellCompareToShader(uint32_t op) noexcept {
    switch (op) {
    case 1u:
    case 0x0200u:
        return Shader::CompareFunction::Never;
    case 2u:
    case 0x0201u:
        return Shader::CompareFunction::Less;
    case 3u:
    case 0x0202u:
        return Shader::CompareFunction::Equal;
    case 4u:
    case 0x0203u:
        return Shader::CompareFunction::LessThanEqual;
    case 5u:
    case 0x0204u:
        return Shader::CompareFunction::Greater;
    case 6u:
    case 0x0205u:
        return Shader::CompareFunction::NotEqual;
    case 7u:
    case 0x0206u:
        return Shader::CompareFunction::GreaterThanEqual;
    case 8u:
    case 0x0207u:
    default:
        return Shader::CompareFunction::Always;
    }
}

VkFormat MapMaxwellVertexAttribFormat(
    uint32_t size,
    uint32_t type,
    VkPhysicalDevice phys = VK_NULL_HANDLE,
    bool bgra = false
) noexcept {
    auto pick_vb_fmt = [&](VkFormat fmt3, VkFormat fmt4) noexcept -> VkFormat {
        if (!phys || !vkGetPhysicalDeviceFormatProperties) {
            return fmt3;
        }
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(phys, fmt3, &fp);
        return ((fp.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) != 0u) ? fmt3 : fmt4;
    };

    /* type: 1=SNORM, 2=UNORM, 3=SINT, 4=UINT, 5=USCALED, 6=SSCALED, 7=FLOAT */
    switch (size) {
    case 0x01u: /* 32_32_32_32 */
        if (type == 3u) return VK_FORMAT_R32G32B32A32_SINT;
        if (type == 4u) return VK_FORMAT_R32G32B32A32_UINT;
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 0x02u: /* 32_32_32 */
        if (type == 3u) return VK_FORMAT_R32G32B32_SINT;
        if (type == 4u) return VK_FORMAT_R32G32B32_UINT;
        return VK_FORMAT_R32G32B32_SFLOAT;
    case 0x03u: /* 16_16_16_16 */
        if (type == 1u) return VK_FORMAT_R16G16B16A16_SNORM;
        if (type == 2u) return VK_FORMAT_R16G16B16A16_UNORM;
        if (type == 3u) return VK_FORMAT_R16G16B16A16_SINT;
        if (type == 4u) return VK_FORMAT_R16G16B16A16_UINT;
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 0x04u: /* 32_32 */
        if (type == 3u) return VK_FORMAT_R32G32_SINT;
        if (type == 4u) return VK_FORMAT_R32G32_UINT;
        return VK_FORMAT_R32G32_SFLOAT;
    case 0x05u: /* 16_16_16 */
        if (type == 1u) return pick_vb_fmt(VK_FORMAT_R16G16B16_SNORM, VK_FORMAT_R16G16B16A16_SNORM);
        if (type == 2u) return pick_vb_fmt(VK_FORMAT_R16G16B16_UNORM, VK_FORMAT_R16G16B16A16_UNORM);
        if (type == 3u) return pick_vb_fmt(VK_FORMAT_R16G16B16_SINT, VK_FORMAT_R16G16B16A16_SINT);
        if (type == 4u) return pick_vb_fmt(VK_FORMAT_R16G16B16_UINT, VK_FORMAT_R16G16B16A16_UINT);
        return pick_vb_fmt(VK_FORMAT_R16G16B16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT);
    case 0x0Au: /* 8_8_8_8 */
    case 0x33u: /* X8_B8_G8_R8 */
        if (size == 0x0Au && bgra && type == 2u) return VK_FORMAT_B8G8R8A8_UNORM;
        if (type == 1u) return VK_FORMAT_R8G8B8A8_SNORM;
        if (type == 3u) return VK_FORMAT_R8G8B8A8_SINT;
        if (type == 4u) return VK_FORMAT_R8G8B8A8_UINT;
        return VK_FORMAT_R8G8B8A8_UNORM;
    case 0x0Fu: /* 16_16 */
        if (type == 1u) return VK_FORMAT_R16G16_SNORM;
        if (type == 2u) return VK_FORMAT_R16G16_UNORM;
        if (type == 3u) return VK_FORMAT_R16G16_SINT;
        if (type == 4u) return VK_FORMAT_R16G16_UINT;
        return VK_FORMAT_R16G16_SFLOAT;
    case 0x12u: /* 32 */
        if (type == 3u) return VK_FORMAT_R32_SINT;
        if (type == 4u) return VK_FORMAT_R32_UINT;
        return VK_FORMAT_R32_SFLOAT;
    case 0x13u: /* 8_8_8 */
        if (type == 1u) return pick_vb_fmt(VK_FORMAT_R8G8B8_SNORM, VK_FORMAT_R8G8B8A8_SNORM);
        if (type == 3u) return pick_vb_fmt(VK_FORMAT_R8G8B8_SINT, VK_FORMAT_R8G8B8A8_SINT);
        if (type == 4u) return pick_vb_fmt(VK_FORMAT_R8G8B8_UINT, VK_FORMAT_R8G8B8A8_UINT);
        return pick_vb_fmt(VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8A8_UNORM);
    case 0x18u: /* R8_G8 */
    case 0x1Au: /* legacy alias */
    case 0x32u: /* G8_R8 */
        if (type == 1u) return VK_FORMAT_R8G8_SNORM;
        if (type == 3u) return VK_FORMAT_R8G8_SINT;
        if (type == 4u) return VK_FORMAT_R8G8_UINT;
        return VK_FORMAT_R8G8_UNORM;
    case 0x1Bu: /* 16 */
        if (type == 1u) return VK_FORMAT_R16_SNORM;
        if (type == 2u) return VK_FORMAT_R16_UNORM;
        if (type == 3u) return VK_FORMAT_R16_SINT;
        if (type == 4u) return VK_FORMAT_R16_UINT;
        return VK_FORMAT_R16_SFLOAT;
    case 0x1Du: /* 8 */
    case 0x34u: /* A8 */
        if (type == 1u) return VK_FORMAT_R8_SNORM;
        if (type == 3u) return VK_FORMAT_R8_SINT;
        if (type == 4u) return VK_FORMAT_R8_UINT;
        return VK_FORMAT_R8_UNORM;
    case 0x30u: /* 10_10_10_2 */
        return type == 1u ? VK_FORMAT_A2B10G10R10_SNORM_PACK32
                          : VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 0x31u: /* B10_G11_R11 */
        return (type == 7u) ? VK_FORMAT_B10G11R11_UFLOAT_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    default:
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    }
}

void DestroyCachedTexture(VkDevice dev, VmaAllocator alloc, CachedTexture &tex) {
    if (tex.sampler) vkDestroySampler(dev, tex.sampler, nullptr);
    if (tex.view) vkDestroyImageView(dev, tex.view, nullptr);
    if (tex.image && alloc) vmaDestroyImage(alloc, tex.image, tex.alloc);
    tex = {};
}

void ConfigureSamplerLodFromTsc(
    VkSamplerCreateInfo &sci,
    const uint32_t tsc[8],
    const uint32_t tic[8],
    bool has_tsc,
    bool synthetic_tic0
) noexcept {
    if (!has_tsc) {
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.mipLodBias = 0.0f;
        sci.minLod = 0.0f;
        sci.maxLod = 1.0f;
        return;
    }
    const uint32_t mip_flt = (tsc[1] >> 6) & 3u;
    sci.mipmapMode = (mip_flt == 3u)
                         ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                         : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.mipLodBias = static_cast<float>(static_cast<int32_t>(tsc[1] << 7) >> 19) / 256.0f;
    if (mip_flt == 1u) {
        sci.minLod = 0.0f;
        sci.maxLod = 0.0f;
    } else {
        const float tsc_min_lod = static_cast<float>(tsc[2] & 0xFFFu) / 256.0f;
        const float tic_min_mip = synthetic_tic0 ? 0.0f : static_cast<float>(tic[7] & 0xFu);
        const float tsc_max_lod = static_cast<float>((tsc[2] >> 12) & 0xFFFu) / 256.0f;
        sci.minLod = std::max(tsc_min_lod, tic_min_mip);
        sci.maxLod = std::max(sci.minLod, tsc_max_lod);
    }
}

const CachedTexture *GetOrUploadTextureWithPool(
    EdenVkMaxwellGpu *gpu,
    uint32_t tic_idx,
    uint32_t tsc_idx,
    uint64_t tic_base,
    uint32_t tic_limit,
    uint64_t tsc_base,
    uint32_t tsc_limit,
    bool is_compute,
    uint64_t *out_tex_va = nullptr,
    int *out_rt_hit = nullptr
) {
    if (out_tex_va) *out_tex_va = 0ULL;
    if (out_rt_hit) *out_rt_hit = 0;
    if (!gpu || tic_base == 0ULL) {
        return nullptr;
    }
    if (tic_limit != 0u && tic_idx > tic_limit) {
        return nullptr;
    }
    if (!is_compute) {
        if (gpu->batch_static_tex_tic_base != tic_base ||
            gpu->batch_static_tex_tic_limit != tic_limit ||
            gpu->batch_static_tex_tsc_base != tsc_base ||
            gpu->batch_static_tex_tsc_limit != tsc_limit ||
            gpu->batch_static_tex_dma_gen != gpu->dma_generation) {
            ClearBatchStaticTexCache(gpu);
            gpu->tex_rt_gen++;
            if (GpuTraceEnabled()) gpu->trace.frame_tex_inval_pool++;
            gpu->batch_static_tex_tic_base = tic_base;
            gpu->batch_static_tex_tic_limit = tic_limit;
            gpu->batch_static_tex_tsc_base = tsc_base;
            gpu->batch_static_tex_tsc_limit = tsc_limit;
            gpu->batch_static_tex_dma_gen = gpu->dma_generation;
        }
        const TexL1Entry &l1 = gpu->tex_l1_cache[ComputeTexL1Index(tic_idx, tsc_idx)];
        if (l1.valid && l1.tic_idx == tic_idx && l1.tsc_idx == tsc_idx) {
            const uint64_t expected_gen = l1.is_rt ? gpu->tex_rt_gen : gpu->tex_static_gen;
            if (l1.gen == expected_gen) {
                if (GpuTraceEnabled()) gpu->trace.frame_tex_l1_hits++;
                if (out_tex_va) *out_tex_va = l1.tex_va;
                if (out_rt_hit) *out_rt_hit = static_cast<int>(l1.is_rt);
                return l1.tex;
            }
        }
        const uint64_t bkey = (static_cast<uint64_t>(tic_idx) << 32) | static_cast<uint64_t>(tsc_idx);
        if (auto bit = gpu->batch_static_tex_cache.find(bkey); bit != gpu->batch_static_tex_cache.end()) {
            if (GpuTraceEnabled()) gpu->trace.frame_tex_l2_hits++;
            StoreTexL1Cache(gpu, tic_idx, tsc_idx, bit->second.tex, bit->second.tex_va, false);
            if (out_tex_va) *out_tex_va = bit->second.tex_va;
            if (out_rt_hit) *out_rt_hit = 0;
            return bit->second.tex;
        }
        if (GpuTraceEnabled()) gpu->trace.frame_tex_misses++;
    }
    const uint64_t tic_off = static_cast<uint64_t>(tic_idx) * 32ULL;
    if (tic_base > UINT64_MAX - tic_off) {
        return nullptr;
    }
    const uint64_t tic_va = tic_base + tic_off;
    uint32_t tic[8]{};
    if (!CopyFromGpuVa(gpu, tic_va, tic, sizeof(tic))) {
        return nullptr;
    }

    const uint64_t tex_va = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | static_cast<uint64_t>(tic[1]);
    if (out_tex_va) *out_tex_va = tex_va;

    auto log_tic_once = [&](bool rt_hit, bool fb_rgba, bool ok) {
        if (!GpuTraceEnabled()) return;
        for (uint32_t i = 0u; i < gpu->trace.logged_tic_cnt; i++) {
            if (gpu->trace.logged_tic_indices[i] == tic_idx) return;
        }
        const uint32_t max_tic_log = (gpu->trace.present_calls >= 1200ULL) ? 40u : 24u;
        if (gpu->trace.logged_tic_cnt >= max_tic_log) return;
        gpu->trace.logged_tic_indices[gpu->trace.logged_tic_cnt++] = tic_idx;
        std::fprintf(
            stderr,
            "[GPU_TRACE] tic_dbg#%u idx=%u fmt=0x%02x rt=%u hv=%u swiz=(%u,%u,%u,%u) "
            "dim=%ux%ux%u bl_h=%u tt=%u va=0x%llx rthit=%u fb=%u ok=%u\n",
            gpu->trace.logged_tic_cnt,
            tic_idx,
            tic[0] & 0x7Fu,
            (tic[0] >> 7) & 7u,
            (tic[2] >> 21) & 7u,
            (tic[0] >> 19) & 7u,
            (tic[0] >> 22) & 7u,
            (tic[0] >> 25) & 7u,
            (tic[0] >> 28) & 7u,
            (tic[4] & 0xFFFFu) + 1u,
            (tic[5] & 0xFFFFu) + 1u,
            ((tic[5] >> 16) & 0x3FFFu) + 1u,
            (tic[3] >> 3) & 7u,
            (tic[4] >> 23) & 0xFu,
            static_cast<unsigned long long>(tex_va),
            rt_hit ? 1u : 0u,
            fb_rgba ? 1u : 0u,
            ok ? 1u : 0u
        );
    };

    uint32_t tsc[8]{};
    bool has_tsc = false;
    if (tsc_base != 0ULL) {
        if (tsc_limit == 0u || tsc_idx <= tsc_limit) {
            const uint64_t tsc_off = static_cast<uint64_t>(tsc_idx) * 32ULL;
            if (tsc_base <= UINT64_MAX - tsc_off &&
                CopyFromGpuVa(gpu, tsc_base + tsc_off, tsc, sizeof(tsc))) {
                has_tsc = true;
            } else {
                std::memset(tsc, 0, sizeof(tsc));
            }
        }
    }

    const uint32_t header_version = (tic[2] >> 21) & 7u;
    const bool synthetic_tic0 = ((tic[0] & 0x7Fu) == 0u && header_version == 0u);
    const Shader::TextureType ttype =
        synthetic_tic0 ? Shader::TextureType::Color2D : DecodeTicTextureType(tic);

    /* Multi-pass RT / shared depth cache hit: expose rendered MRT/depth attachment directly as a sampled texture */
    if (tex_va != 0u && ttype != Shader::TextureType::Color3D) {
        const uint32_t tic_w = (tic[4] & 0xFFFFu) + 1u;
        const uint32_t tic_h = (tic[5] & 0xFFFFu) + 1u;

        LazyGpuVa tex_cpu_va{};
        CachedDepthTarget *dt = FindCachedDepthTarget(gpu, tex_va, tic_w, tic_h, &tex_cpu_va);
        if (dt && (!dt->initialized || (gpu->has_active_depth && dt->key == gpu->active_depth_key))) {
            dt = nullptr;
        }
        CachedColorTarget *ct = FindCachedColorTarget(gpu, tex_va, tic_w, tic_h, &tex_cpu_va);
        if (ct && (!ct->initialized || IsColorTargetActiveInRt(gpu, ct->key))) {
            ct = nullptr;
        }
        int att_idx = 0;
        CachedRenderTarget *rt = nullptr;
        if (!ct) {
            rt = FindCachedRtAttachmentByGpuVa(gpu, tex_va, att_idx, tic_w, tic_h, &tex_cpu_va);
            if (rt && (!rt->initialized || (gpu->has_active_rt && rt->key == gpu->active_rt_key) ||
                       att_idx < 0 || att_idx >= static_cast<int>(kMaxMrtCount) ||
                       (!rt->owns_color[att_idx] && IsColorTargetActiveInRt(gpu, rt->color_keys[att_idx])))) {
                rt = nullptr;
            }
        }
        const uint32_t tic_raw_fmt = tic[0] & 0x7Fu;
        const bool tic_is_depth =
            (tic_raw_fmt == 0x29u || tic_raw_fmt == 0x2Au || tic_raw_fmt == 0x2Bu ||
             tic_raw_fmt == 0x2Eu || tic_raw_fmt == 0x2Fu || tic_raw_fmt == 0x30u ||
             tic_raw_fmt == 0x3Au);
        if (dt && ct) {
            const bool dt_exact = (dt->key.width == tic_w && dt->key.height == tic_h);
            const bool ct_exact = (ct->key.width == tic_w && ct->key.height == tic_h);
            if (tic_is_depth && dt_exact) {
                ct = nullptr;
            } else if (!tic_is_depth && ct_exact) {
                dt = nullptr;
            } else if (dt_exact != ct_exact) {
                if (dt_exact) {
                    ct = nullptr;
                } else {
                    dt = nullptr;
                }
            } else if (dt->last_use_seq >= ct->last_use_seq) {
                ct = nullptr;
            } else {
                dt = nullptr;
            }
        } else if (dt && rt) {
            const bool dt_exact = (dt->key.width == tic_w && dt->key.height == tic_h);
            const bool rt_exact = (rt->key.width == tic_w && rt->key.height == tic_h);
            if (tic_is_depth && dt_exact) {
                rt = nullptr;
            } else if (!tic_is_depth && rt_exact) {
                dt = nullptr;
            } else if (dt_exact != rt_exact) {
                if (dt_exact) {
                    rt = nullptr;
                } else {
                    dt = nullptr;
                }
            } else if (dt->last_use_seq >= rt->last_use_seq) {
                rt = nullptr;
            } else {
                dt = nullptr;
            }
        }

        auto has_addr = [&](uint64_t a) -> bool {
            return a != 0ULL &&
                   std::find(gpu->batch_written_rt_addrs.begin(),
                             gpu->batch_written_rt_addrs.end(), a) !=
                       gpu->batch_written_rt_addrs.end();
        };

        const VkPipelineStageFlags sample_dst_stage =
            is_compute
                ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                : (VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

        auto compute_tic_layout = [&](
            uint32_t w,
            uint32_t h,
            std::vector<uint64_t> *out_mip_offs,
            std::vector<std::pair<uint32_t, uint32_t>> *out_mip_dims
        ) -> uint64_t {
            if (out_mip_offs) out_mip_offs->clear();
            if (out_mip_dims) out_mip_dims->clear();
            const TicDecodedFormat dfmt = DecodeTicFormat(tic);
            const uint32_t hv = header_version;
            const bool bl = (hv == 3u || hv == 4u);
            const uint32_t bl_h_log2 = std::min((tic[3] >> 3) & 7u, 5u);
            const uint32_t max_mip = synthetic_tic0 ? 0u : ((tic[3] >> 28) & 0xFu);

            auto mip_level_bytes = [&](uint32_t mw, uint32_t mh, uint32_t &out_bh_log2) -> uint64_t {
                const uint32_t bx = (std::max(1u, mw) + dfmt.block_w - 1u) / dfmt.block_w;
                const uint32_t by = (std::max(1u, mh) + dfmt.block_h - 1u) / dfmt.block_h;
                const uint64_t rbytes = static_cast<uint64_t>(bx) * dfmt.block_bytes;
                if (!bl) {
                    out_bh_log2 = 0u;
                    uint64_t p = rbytes;
                    if (hv == 0u) {
                        p = tic[3] ? static_cast<uint64_t>(tic[3]) : rbytes;
                    } else {
                        const uint64_t enc_p = static_cast<uint64_t>(tic[3] & 0xFFFFu) << 5;
                        p = enc_p ? enc_p : rbytes;
                    }
                    return static_cast<uint64_t>(by) * std::max(p, rbytes);
                }
                uint32_t bh_log2 = bl_h_log2;
                if (max_mip > 0u) {
                    while (bh_log2 > 0u && (8u << (bh_log2 - 1u)) >= by) {
                        bh_log2--;
                    }
                }
                out_bh_log2 = bh_log2;
                const uint32_t bh_gobs = 1u << bh_log2;
                const uint32_t wgobs = std::max(1u, static_cast<uint32_t>((rbytes + 63ULL) / 64ULL));
                const uint32_t aby = ((by + (8u * bh_gobs - 1u)) / (8u * bh_gobs)) * (8u * bh_gobs);
                return static_cast<uint64_t>(wgobs) * (aby / 8u) * 512ULL;
            };

            uint32_t mip0_bh_log2 = 0u;
            uint64_t total = mip_level_bytes(w, h, mip0_bh_log2);
            if (out_mip_offs) out_mip_offs->push_back(0ULL);
            if (out_mip_dims) out_mip_dims->push_back({w, h});
            if (max_mip > 0u) {
                uint32_t mw = w;
                uint32_t mh = h;
                for (uint32_t m = 1u; m <= max_mip; m++) {
                    const bool prev_one = (mw == 1u && mh == 1u);
                    mw = std::max(1u, mw >> 1);
                    mh = std::max(1u, mh >> 1);
                    if (!prev_one) {
                        if (out_mip_offs) out_mip_offs->push_back(total);
                        if (out_mip_dims) out_mip_dims->push_back({mw, mh});
                    }
                    uint32_t dummy_bh = 0u;
                    total += mip_level_bytes(mw, mh, dummy_bh);
                    if (mw == 1u && mh == 1u && m == max_mip) {
                        break;
                    }
                }
                if (bl) {
                    const uint64_t block_align = 512ULL << mip0_bh_log2;
                    total = ((total + block_align - 1ULL) / block_align) * block_align;
                }
            }
            return total;
        };

        auto get_or_create_rt_proxy = [&](
            std::unordered_map<uint64_t, CachedTexture> &proxies,
            VkImage img,
            uint32_t w,
            uint32_t h,
            VkFormat fmt,
            bool is_depth,
            int key_att_idx,
            uint64_t &last_use_seq
        ) -> const CachedTexture * {
            const uint32_t swiz_bits = (tic[0] >> 19) & 0xFFFu;
            const uint32_t tsc0_val = has_tsc ? tsc[0] : 0u;
            const uint32_t tsc1_val = has_tsc ? tsc[1] : 0u;
            const uint32_t tsc2_val = has_tsc ? tsc[2] : 0u;
            const uint8_t has_tsc_u8 = has_tsc ? 1u : 0u;
            const uint32_t tic_ttype = synthetic_tic0 ? 1u : ((tic[4] >> 23) & 0xFu);
            const uint32_t tic_depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
            const uint32_t tic_max_mip = synthetic_tic0 ? 0u : ((tic[3] >> 28) & 0xFu);
            const uint32_t tic_res_min_mip = synthetic_tic0 ? 0u : (tic[7] & 0xFu);

            const bool is_cube = (tic_ttype == 3u && w == h);
            const bool is_array2d = (tic_ttype == 5u);
            const bool need_multilayer_proxy = (is_cube || (is_array2d && tic_depth > 1u));
            const uint32_t layer_cnt = is_cube ? 6u : (is_array2d ? std::clamp(tic_depth, 1u, 8u) : 1u);
            const VkImageAspectFlags aspect =
                is_depth ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT)
                         : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);

            auto create_proxy_view_and_sampler = [&](CachedTexture &out_proxy, uint32_t view_mip_cnt) -> bool {
                VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
                VkImageViewCreateInfo ivci{};
                ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                ivci.image = out_proxy.image;
                if (is_cube) {
                    ivci.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
                } else if (is_array2d) {
                    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                } else {
                    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                }
                ivci.format = fmt;
                if (!synthetic_tic0) {
                    ivci.components.r = MapTicSwizzle((tic[0] >> 19) & 7u, is_depth);
                    ivci.components.g = MapTicSwizzle((tic[0] >> 22) & 7u, is_depth);
                    ivci.components.b = MapTicSwizzle((tic[0] >> 25) & 7u, is_depth);
                    ivci.components.a = MapTicSwizzle((tic[0] >> 28) & 7u, is_depth);
                }
                ivci.subresourceRange = {aspect, 0u, view_mip_cnt, 0u, layer_cnt};
                if (vkCreateImageView(dev, &ivci, nullptr, &out_proxy.view) != VK_SUCCESS) {
                    return false;
                }
                VkSamplerCreateInfo sci{};
                sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                sci.magFilter = has_tsc
                                    ? (((tsc[1] & 3u) == 2u) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST)
                                    : (is_depth ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
                sci.minFilter = has_tsc
                                    ? ((((tsc[1] >> 4) & 3u) == 2u) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST)
                                    : (is_depth ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
                sci.addressModeU = MapMaxwellWrapMode(has_tsc ? (tsc[0] & 7u) : 2u);
                sci.addressModeV = MapMaxwellWrapMode(has_tsc ? ((tsc[0] >> 3) & 7u) : 2u);
                sci.addressModeW = MapMaxwellWrapMode(has_tsc ? ((tsc[0] >> 6) & 7u) : 2u);
                if (has_tsc && ((tsc[0] >> 9) & 1u) != 0u) {
                    sci.compareEnable = VK_TRUE;
                    sci.compareOp = MapMaxwellCompareOp(((tsc[0] >> 10) & 7u) + 1u);
                }
                ConfigureSamplerLodFromTsc(sci, tsc, tic, has_tsc, synthetic_tic0);
                if (vkCreateSampler(dev, &sci, nullptr, &out_proxy.sampler) != VK_SUCCESS) {
                    vkDestroyImageView(dev, out_proxy.view, nullptr);
                    out_proxy.view = VK_NULL_HANDLE;
                    return false;
                }
                return true;
            };

            auto make_proxy_key = [&](uint32_t key_mip_cnt) noexcept -> uint64_t {
                uint64_t pk = 14695981039346656037ULL;
                pk = HashMix64(pk, &key_att_idx, sizeof(key_att_idx));
                pk = HashMix64(pk, &swiz_bits, sizeof(swiz_bits));
                pk = HashMix64(pk, &tsc0_val, sizeof(tsc0_val));
                pk = HashMix64(pk, &tsc1_val, sizeof(tsc1_val));
                pk = HashMix64(pk, &tsc2_val, sizeof(tsc2_val));
                pk = HashMix64(pk, &has_tsc_u8, sizeof(has_tsc_u8));
                pk = HashMix64(pk, &tic_ttype, sizeof(tic_ttype));
                pk = HashMix64(pk, &tic_depth, sizeof(tic_depth));
                pk = HashMix64(pk, &tic_max_mip, sizeof(tic_max_mip));
                pk = HashMix64(pk, &tic_res_min_mip, sizeof(tic_res_min_mip));
                pk = HashMix64(pk, &key_mip_cnt, sizeof(key_mip_cnt));
                return pk;
            };

            /* Zero-alloc fast path for single-layer, single-mip RT proxy */
            if (!need_multilayer_proxy && tic_max_mip == 0u) {
                const uint64_t proxy_key = make_proxy_key(1u);
                if (auto pit = proxies.find(proxy_key); pit != proxies.end()) {
                    last_use_seq = ++gpu->rt_use_seq;
                    log_tic_once(true, false, true);
                    if (out_rt_hit) *out_rt_hit = 1;
                    return &pit->second;
                }
                CachedTexture proxy{};
                proxy.width = w;
                proxy.height = h;
                proxy.image = img;
                if (create_proxy_view_and_sampler(proxy, 1u)) {
                    last_use_seq = ++gpu->rt_use_seq;
                    auto [proxy_ins, proxy_ok] = proxies.emplace(proxy_key, std::move(proxy));
                    (void)proxy_ok;
                    log_tic_once(true, false, true);
                    if (out_rt_hit) *out_rt_hit = 1;
                    return &proxy_ins->second;
                }
                return nullptr;
            }

            struct SubSrc {
                VkImage image = VK_NULL_HANDLE;
                uint64_t seq = 0ULL;
                uint64_t va = 0ULL;
                CachedDepthTarget *dt_ptr = nullptr;
                CachedColorTarget *ct_ptr = nullptr;
                CachedRenderTarget *rt_ptr = nullptr;
                bool uses_base_img = false;
            };

            std::vector<uint64_t> mip_offs(1u, 0ULL);
            std::vector<std::pair<uint32_t, uint32_t>> mip_dims(1u, {w, h});
            const uint64_t layer_stride = compute_tic_layout(w, h, &mip_offs, &mip_dims);
            const uint32_t raw_mip_cnt = static_cast<uint32_t>(mip_offs.size());
            std::vector<SubSrc> raw_subs(static_cast<size_t>(layer_cnt) * raw_mip_cnt);
            bool any_mip_resolved = false;

            {
                for (uint32_t lay = 0u; lay < layer_cnt; lay++) {
                    for (uint32_t m = 0u; m < raw_mip_cnt; m++) {
                        SubSrc &ss = raw_subs[static_cast<size_t>(lay) * raw_mip_cnt + m];
                        if (lay == 0u && m == 0u) {
                            ss.image = img;
                            ss.seq = last_use_seq;
                            ss.va = tex_va;
                            ss.dt_ptr = is_depth ? dt : nullptr;
                            ss.ct_ptr = !is_depth ? ct : nullptr;
                            ss.rt_ptr = (!is_depth && !ct) ? rt : nullptr;
                            ss.uses_base_img = true;
                            continue;
                        }
                        if (m == 0u) {
                            ss.image = img;
                            ss.seq = last_use_seq;
                            ss.va = tex_va;
                            ss.uses_base_img = true;
                        }
                        if (lay > 0u &&
                            (layer_stride == 0ULL ||
                             tex_va > UINT64_MAX - static_cast<uint64_t>(lay) * layer_stride)) {
                            continue;
                        }
                        const uint64_t lay_base = tex_va + static_cast<uint64_t>(lay) * layer_stride;
                        if (lay_base > UINT64_MAX - mip_offs[m]) {
                            continue;
                        }
                        const uint64_t sub_va = lay_base + mip_offs[m];
                        const uint32_t mw = mip_dims[m].first;
                        const uint32_t mh = mip_dims[m].second;
                        if (is_depth) {
                            CachedDepthTarget *sub_dt = FindCachedDepthTarget(gpu, sub_va, mw, mh);
                            if (sub_dt && sub_dt->initialized &&
                                !(gpu->has_active_depth && sub_dt->key == gpu->active_depth_key) &&
                                sub_dt->key.width == mw && sub_dt->key.height == mh &&
                                sub_dt->key.vk_format == fmt) {
                                ss.image = sub_dt->image;
                                ss.seq = sub_dt->last_use_seq;
                                ss.va = sub_va;
                                ss.dt_ptr = sub_dt;
                                ss.uses_base_img = false;
                                if (m >= 1u) any_mip_resolved = true;
                            }
                        } else {
                            CachedColorTarget *sub_ct = FindCachedColorTarget(gpu, sub_va, mw, mh);
                            if (sub_ct && sub_ct->initialized &&
                                !IsColorTargetActiveInRt(gpu, sub_ct->key) &&
                                sub_ct->key.width == mw && sub_ct->key.height == mh &&
                                sub_ct->key.vk_format == fmt) {
                                ss.image = sub_ct->image;
                                ss.seq = sub_ct->last_use_seq;
                                ss.va = sub_va;
                                ss.ct_ptr = sub_ct;
                                ss.uses_base_img = false;
                                if (m >= 1u) any_mip_resolved = true;
                            } else {
                                int sub_att = 0;
                                CachedRenderTarget *sub_rt =
                                    FindCachedRtAttachmentByGpuVa(gpu, sub_va, sub_att, mw, mh);
                                if (sub_rt && sub_rt->initialized &&
                                    !(gpu->has_active_rt && sub_rt->key == gpu->active_rt_key) &&
                                    sub_rt->key.width == mw && sub_rt->key.height == mh &&
                                    sub_att >= 0 && sub_att < static_cast<int>(kMaxMrtCount) &&
                                    (sub_rt->owns_color[sub_att] ||
                                     !IsColorTargetActiveInRt(gpu, sub_rt->color_keys[sub_att])) &&
                                    sub_rt->color_vk_formats[sub_att] == fmt &&
                                    sub_rt->color_images[sub_att] != VK_NULL_HANDLE) {
                                    ss.image = sub_rt->color_images[sub_att];
                                    ss.seq = sub_rt->last_use_seq;
                                    ss.va = sub_va;
                                    ss.rt_ptr = sub_rt;
                                    ss.uses_base_img = false;
                                    if (m >= 1u) any_mip_resolved = true;
                                }
                            }
                        }
                    }
                }
            }

            const uint32_t mip_cnt = any_mip_resolved ? raw_mip_cnt : 1u;
            const bool need_proxy_copy = (need_multilayer_proxy || mip_cnt > 1u);
            const uint64_t proxy_key = make_proxy_key(mip_cnt);

            auto sync_proxy = [&](CachedTexture &dst_proxy, bool initial_undef) -> bool {
                if (!EnsureBatchCmdOpen(gpu)) {
                    return false;
                }
                if (gpu->batch_rp_open) {
                    vkCmdEndRenderPass(gpu->draw_cmd_buf);
                    gpu->batch_rp_open = false;
                }
                std::vector<VkImage> transitioned_imgs;
                transitioned_imgs.reserve(static_cast<size_t>(layer_cnt) * mip_cnt);
                for (uint32_t lay = 0u; lay < layer_cnt; lay++) {
                    for (uint32_t m = 0u; m < mip_cnt; m++) {
                        const SubSrc &ss = raw_subs[static_cast<size_t>(lay) * raw_mip_cnt + m];
                        if (ss.image == VK_NULL_HANDLE) {
                            continue;
                        }
                        if ((lay > 0u || m > 0u) && ss.uses_base_img) {
                            continue;
                        }
                        if (std::find(transitioned_imgs.begin(), transitioned_imgs.end(), ss.image) !=
                            transitioned_imgs.end()) {
                            continue;
                        }
                        transitioned_imgs.push_back(ss.image);
                        const bool force_b =
                            gpu->batch_open && !gpu->batch_written_rt_addrs.empty() &&
                            (has_addr(ss.va) || has_addr(tex_va) ||
                             (ss.ct_ptr && has_addr(ss.ct_ptr->key.addr)) ||
                             (ss.dt_ptr && has_addr(ss.dt_ptr->key.addr)));
                        if (ss.dt_ptr) {
                            if (!TransitionDepthTargetLayoutInline(
                                    gpu, *ss.dt_ptr, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, force_b)) {
                                return false;
                            }
                        } else if (ss.ct_ptr) {
                            if (!TransitionColorTargetLayoutInline(
                                    gpu, *ss.ct_ptr, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, force_b)) {
                                return false;
                            }
                        } else if (ss.rt_ptr) {
                            if (!TransitionRtLayoutInline(
                                    gpu, *ss.rt_ptr, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, force_b)) {
                                return false;
                            }
                        }
                    }
                }
                const VkImageSubresourceRange dst_rng{aspect, 0u, mip_cnt, 0u, layer_cnt};
                VkImageMemoryBarrier b_dst{};
                b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b_dst.srcAccessMask = initial_undef ? 0u : VK_ACCESS_SHADER_READ_BIT;
                b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b_dst.oldLayout = initial_undef ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b_dst.image = dst_proxy.image;
                b_dst.subresourceRange = dst_rng;
                vkCmdPipelineBarrier(
                    gpu->draw_cmd_buf,
                    initial_undef ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0u, 0u, nullptr, 0u, nullptr, 1u, &b_dst
                );
                for (uint32_t lay = 0u; lay < layer_cnt; lay++) {
                    for (uint32_t m = 0u; m < mip_cnt; m++) {
                        const SubSrc &ss = raw_subs[static_cast<size_t>(lay) * raw_mip_cnt + m];
                        const size_t idx = static_cast<size_t>(lay) * mip_cnt + m;
                        if (ss.image != VK_NULL_HANDLE) {
                            VkImageCopy copy_reg{};
                            copy_reg.srcSubresource = {aspect, 0u, 0u, 1u};
                            copy_reg.srcOffset = {0, 0, 0};
                            copy_reg.dstSubresource = {aspect, m, lay, 1u};
                            copy_reg.dstOffset = {0, 0, 0};
                            copy_reg.extent = {mip_dims[m].first, mip_dims[m].second, 1u};
                            vkCmdCopyImage(
                                gpu->draw_cmd_buf,
                                ss.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                dst_proxy.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                1u, &copy_reg
                            );
                            dst_proxy.proxy_layer_seqs[idx] = ss.seq;
                        } else {
                            if (initial_undef && !is_depth) {
                                const VkClearColorValue zero_cc{};
                                const VkImageSubresourceRange clr_rng{aspect, m, 1u, lay, 1u};
                                vkCmdClearColorImage(
                                    gpu->draw_cmd_buf,
                                    dst_proxy.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    &zero_cc, 1u, &clr_rng
                                );
                            }
                            dst_proxy.proxy_layer_seqs[idx] = 0ULL;
                        }
                    }
                }
                VkImageMemoryBarrier b_read{};
                b_read.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                b_read.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                b_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b_read.image = dst_proxy.image;
                b_read.subresourceRange = dst_rng;
                vkCmdPipelineBarrier(
                    gpu->draw_cmd_buf,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    sample_dst_stage,
                    0u, 0u, nullptr, 0u, nullptr, 1u, &b_read
                );
                return true;
            };

            if (auto pit = proxies.find(proxy_key); pit != proxies.end()) {
                if (need_proxy_copy) {
                    const size_t need_sz = static_cast<size_t>(layer_cnt) * mip_cnt;
                    bool need_sync = (pit->second.proxy_layer_seqs.size() != need_sz);
                    if (need_sync) {
                        pit->second.proxy_layer_seqs.assign(need_sz, 0ULL);
                    }
                    for (uint32_t lay = 0u; lay < layer_cnt && !need_sync; lay++) {
                        for (uint32_t m = 0u; m < mip_cnt; m++) {
                            const SubSrc &ss = raw_subs[static_cast<size_t>(lay) * raw_mip_cnt + m];
                            const size_t idx = static_cast<size_t>(lay) * mip_cnt + m;
                            if (ss.seq != pit->second.proxy_layer_seqs[idx]) {
                                need_sync = true;
                                break;
                            }
                        }
                    }
                    if (need_sync && !sync_proxy(pit->second, false)) {
                        return nullptr;
                    }
                }
                last_use_seq = ++gpu->rt_use_seq;
                if (need_proxy_copy) {
                    for (uint32_t lay = 0u; lay < layer_cnt; lay++) {
                        for (uint32_t m = 0u; m < mip_cnt; m++) {
                            const SubSrc &ss = raw_subs[static_cast<size_t>(lay) * raw_mip_cnt + m];
                            if (ss.uses_base_img) {
                                pit->second.proxy_layer_seqs[static_cast<size_t>(lay) * mip_cnt + m] = last_use_seq;
                            }
                        }
                    }
                }
                log_tic_once(true, false, true);
                if (out_rt_hit) *out_rt_hit = 1;
                return &pit->second;
            }

            CachedTexture proxy{};
            proxy.width = w;
            proxy.height = h;
            if (need_proxy_copy) {
                proxy.proxy_layer_seqs.assign(static_cast<size_t>(layer_cnt) * mip_cnt, 0ULL);
                VkImageCreateInfo pici{};
                pici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                pici.flags = is_cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0u;
                pici.imageType = VK_IMAGE_TYPE_2D;
                pici.format = fmt;
                pici.extent = {w, h, 1u};
                pici.mipLevels = mip_cnt;
                pici.arrayLayers = layer_cnt;
                pici.samples = VK_SAMPLE_COUNT_1_BIT;
                pici.tiling = VK_IMAGE_TILING_OPTIMAL;
                pici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                pici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                pici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VmaAllocationCreateInfo pvaci{};
                pvaci.usage = VMA_MEMORY_USAGE_AUTO;
                pvaci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
                if (!gpu->allocator ||
                    vmaCreateImage(gpu->allocator, &pici, &pvaci, &proxy.image, &proxy.alloc, nullptr) != VK_SUCCESS) {
                    return nullptr;
                }
                if (!sync_proxy(proxy, true)) {
                    vmaDestroyImage(gpu->allocator, proxy.image, proxy.alloc);
                    return nullptr;
                }
            } else {
                proxy.image = img;
            }

            if (create_proxy_view_and_sampler(proxy, mip_cnt)) {
                last_use_seq = ++gpu->rt_use_seq;
                if (need_proxy_copy) {
                    for (uint32_t lay = 0u; lay < layer_cnt; lay++) {
                        for (uint32_t m = 0u; m < mip_cnt; m++) {
                            const SubSrc &ss = raw_subs[static_cast<size_t>(lay) * raw_mip_cnt + m];
                            if (ss.uses_base_img) {
                                proxy.proxy_layer_seqs[static_cast<size_t>(lay) * mip_cnt + m] = last_use_seq;
                            }
                        }
                    }
                }
                auto [proxy_ins, proxy_ok] = proxies.emplace(proxy_key, std::move(proxy));
                (void)proxy_ok;
                log_tic_once(true, false, true);
                if (out_rt_hit) *out_rt_hit = 1;
                return &proxy_ins->second;
            }
            if (proxy.alloc != VK_NULL_HANDLE && proxy.image != VK_NULL_HANDLE && gpu->allocator) {
                vmaDestroyImage(gpu->allocator, proxy.image, proxy.alloc);
            }
            return nullptr;
        };

        if (dt) {
            const bool sampled_written_in_batch =
                gpu->batch_open && !gpu->batch_written_rt_addrs.empty() &&
                (has_addr(dt->key.addr) || has_addr(tex_va));
            if (TransitionDepthTargetLayoutInline(
                    gpu, *dt, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    sample_dst_stage,
                    VK_ACCESS_SHADER_READ_BIT, sampled_written_in_batch)) {
                if (GpuTraceEnabled() &&
                    gpu->trace.logged_rt_dim_mismatch < 16u &&
                    (tic_w != dt->key.width || tic_h != dt->key.height)) {
                    gpu->trace.logged_rt_dim_mismatch++;
                    std::fprintf(
                        stderr,
                        "[GPU_TRACE] rt_dim_mismatch#%u pres=%llu va=0x%llx att=-1 tic=%ux%u rt=%ux%u fmt=0x0\n",
                        gpu->trace.logged_rt_dim_mismatch,
                        static_cast<unsigned long long>(gpu->trace.present_calls),
                        static_cast<unsigned long long>(tex_va),
                        tic_w,
                        tic_h,
                        dt->key.width,
                        dt->key.height
                    );
                }
                if (const CachedTexture *proxy = get_or_create_rt_proxy(
                        dt->swizzled_proxies, dt->image, dt->key.width, dt->key.height,
                        dt->key.vk_format, true, -1, dt->last_use_seq)) {
                    if (!is_compute) {
                        if (GpuTraceEnabled()) gpu->trace.frame_tex_rt_misses++;
                        StoreTexL1Cache(gpu, tic_idx, tsc_idx, proxy, tex_va, true);
                    }
                    return proxy;
                }
            }
        } else if (ct) {
            const bool sampled_written_in_batch =
                gpu->batch_open && !gpu->batch_written_rt_addrs.empty() &&
                (has_addr(ct->key.addr) || has_addr(tex_va));
            if (TransitionColorTargetLayoutInline(
                    gpu, *ct, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    sample_dst_stage,
                    VK_ACCESS_SHADER_READ_BIT, sampled_written_in_batch)) {
                if (GpuTraceEnabled() &&
                    gpu->trace.logged_rt_dim_mismatch < 16u &&
                    (tic_w != ct->key.width || tic_h != ct->key.height)) {
                    gpu->trace.logged_rt_dim_mismatch++;
                    std::fprintf(
                        stderr,
                        "[GPU_TRACE] rt_dim_mismatch#%u pres=%llu va=0x%llx att=0 tic=%ux%u rt=%ux%u fmt=0x%x\n",
                        gpu->trace.logged_rt_dim_mismatch,
                        static_cast<unsigned long long>(gpu->trace.present_calls),
                        static_cast<unsigned long long>(tex_va),
                        tic_w,
                        tic_h,
                        ct->key.width,
                        ct->key.height,
                        ct->maxwell_format
                    );
                }
                if (const CachedTexture *proxy = get_or_create_rt_proxy(
                        ct->swizzled_proxies, ct->image, ct->key.width, ct->key.height,
                        ct->key.vk_format, false, 0, ct->last_use_seq)) {
                    if (!is_compute) {
                        if (GpuTraceEnabled()) gpu->trace.frame_tex_rt_misses++;
                        StoreTexL1Cache(gpu, tic_idx, tsc_idx, proxy, tex_va, true);
                    }
                    return proxy;
                }
            }
        } else if (rt) {
            const uint64_t sampled_addr =
                (rt->color_addrs[att_idx] != 0ULL) ? rt->color_addrs[att_idx] : rt->key.addr;
            const bool sampled_written_in_batch =
                gpu->batch_open && !gpu->batch_written_rt_addrs.empty() &&
                (has_addr(sampled_addr) || has_addr(tex_va));
            if (TransitionRtLayoutInline(
                    gpu, *rt, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    sample_dst_stage,
                    VK_ACCESS_SHADER_READ_BIT, sampled_written_in_batch)) {
                if (GpuTraceEnabled() &&
                    gpu->trace.logged_rt_dim_mismatch < 16u &&
                    (tic_w != rt->key.width || tic_h != rt->key.height)) {
                    gpu->trace.logged_rt_dim_mismatch++;
                    std::fprintf(
                        stderr,
                        "[GPU_TRACE] rt_dim_mismatch#%u pres=%llu va=0x%llx att=%d tic=%ux%u rt=%ux%u fmt=0x%x\n",
                        gpu->trace.logged_rt_dim_mismatch,
                        static_cast<unsigned long long>(gpu->trace.present_calls),
                        static_cast<unsigned long long>(tex_va),
                        att_idx,
                        tic_w,
                        tic_h,
                        rt->key.width,
                        rt->key.height,
                        rt->key.format
                    );
                }
                if (const CachedTexture *proxy = get_or_create_rt_proxy(
                        rt->swizzled_proxies, rt->color_images[att_idx], rt->key.width, rt->key.height,
                        rt->color_vk_formats[att_idx], false, att_idx, rt->last_use_seq)) {
                    if (!is_compute) {
                        if (GpuTraceEnabled()) gpu->trace.frame_tex_rt_misses++;
                        StoreTexL1Cache(gpu, tic_idx, tsc_idx, proxy, tex_va, true);
                    }
                    return proxy;
                }
            }
        }
    }

    const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
    const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
    if (tex_va == 0 || width == 0 || height == 0 || width > 4096u || height > 4096u) {
        log_tic_once(false, false, false);
        return nullptr;
    }

    TicDecodedFormat dfmt = DecodeTicFormat(tic);
    const uint32_t blocks_x = (width + dfmt.block_w - 1u) / dfmt.block_w;
    const uint32_t blocks_y = (height + dfmt.block_h - 1u) / dfmt.block_h;
    const uint64_t row_bytes = static_cast<uint64_t>(blocks_x) * dfmt.block_bytes;
    const uint64_t packed_bytes = static_cast<uint64_t>(blocks_y) * row_bytes;
    if (packed_bytes == 0 || packed_bytes > 128ULL * 1024ULL * 1024ULL) {
        log_tic_once(false, false, false);
        return nullptr;
    }

    const bool is_block_linear = (header_version == 3u || header_version == 4u);
    const uint32_t block_height_log2 = (tic[3] >> 3) & 7u;
    const uint32_t max_mip_level = (tic[3] >> 28) & 0xFu;
    uint32_t eff_bh_log2 = std::min(block_height_log2, 5u);
    if (max_mip_level > 0u) {
        while (eff_bh_log2 > 0u && (8u << (eff_bh_log2 - 1u)) >= blocks_y) {
            eff_bh_log2--;
        }
    }

    uint64_t pitch = row_bytes;
    uint64_t total_guest_bytes = packed_bytes;
    if (!is_block_linear) {
        if (header_version == 0u) {
            pitch = tic[3] ? static_cast<uint64_t>(tic[3]) : row_bytes;
        } else {
            const uint64_t encoded_pitch = static_cast<uint64_t>(tic[3] & 0xFFFFu) << 5;
            pitch = encoded_pitch ? encoded_pitch : row_bytes;
        }
        if (pitch < row_bytes || blocks_y > UINT64_MAX / pitch) {
            log_tic_once(false, false, false);
            return nullptr;
        }
        total_guest_bytes = static_cast<uint64_t>(blocks_y) * pitch;
    } else {
        const uint32_t block_h_gobs = 1u << eff_bh_log2;
        const uint32_t width_gobs = std::max(1u, static_cast<uint32_t>((row_bytes + 63ULL) / 64ULL));
        const uint32_t aligned_blocks_y = ((blocks_y + (8u * block_h_gobs - 1u)) / (8u * block_h_gobs)) * (8u * block_h_gobs);
        total_guest_bytes = static_cast<uint64_t>(width_gobs) * (aligned_blocks_y / 8u) * 512ULL;
        if (total_guest_bytes < packed_bytes) total_guest_bytes = packed_bytes;
    }

    /* Fast O(1) texture cache key: TIC + TSC + dma_generation + 32-byte head/tail fingerprint */
    uint8_t sample_bytes[32]{};
    const uint64_t head_sz = std::min<uint64_t>(16ULL, total_guest_bytes);
    if (!CopyFromGpuVa(gpu, tex_va, sample_bytes, head_sz)) {
        log_tic_once(false, false, false);
        return nullptr;
    }
    if (total_guest_bytes > 16ULL) {
        const uint64_t tail_sz = std::min<uint64_t>(16ULL, total_guest_bytes - 16ULL);
        (void)CopyFromGpuVa(gpu, tex_va + total_guest_bytes - tail_sz, sample_bytes + 16u, tail_sz);
    }

    uint64_t key = 14695981039346656037ULL;
    key = HashMix64(key, tic, sizeof(tic));
    key = HashMix64(key, tsc, sizeof(tsc));
    key = HashMix64(key, &gpu->dma_generation, sizeof(gpu->dma_generation));
    key = HashMix64(key, sample_bytes, sizeof(sample_bytes));

    auto it = gpu->texture_cache.find(key);
    if (it != gpu->texture_cache.end()) {
        log_tic_once(false, false, true);
        if (!is_compute) {
            InsertBatchStaticTexCache(gpu, tic_idx, tsc_idx, &it->second, tex_va, total_guest_bytes);
        }
        return &it->second;
    }

    VkPhysicalDevice phys = static_cast<VkPhysicalDevice>(gpu->vk_ctx->phys_dev);
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);

    /* Ensure host physical device supports the decoded VkFormat for optimal sampled images */
    bool format_fallback_rgba = false;
    if (vkGetPhysicalDeviceFormatProperties) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(phys, dfmt.vk_format, &fp);
        constexpr VkFormatFeatureFlags kReqFeatures =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if ((fp.optimalTilingFeatures & kReqFeatures) != kReqFeatures) {
            dfmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
            dfmt.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            format_fallback_rgba = true;
        }
    }

    const uint32_t raw_depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;

    VkImageType img_type = VK_IMAGE_TYPE_2D;
    VkImageCreateFlags img_flags = 0u;
    VkExtent3D img_extent = {width, height, 1u};
    uint32_t img_layers = 1u;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;

    switch (ttype) {
    case Shader::TextureType::Color1D:
        img_type = VK_IMAGE_TYPE_1D;
        img_extent = {width, 1u, 1u};
        img_layers = 1u;
        view_type = VK_IMAGE_VIEW_TYPE_1D;
        break;
    case Shader::TextureType::ColorArray1D:
        img_type = VK_IMAGE_TYPE_1D;
        img_extent = {width, 1u, 1u};
        img_layers = std::clamp(raw_depth, 1u, 256u);
        view_type = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        break;
    case Shader::TextureType::ColorArray2D:
        img_type = VK_IMAGE_TYPE_2D;
        img_extent = {width, height, 1u};
        img_layers = std::clamp(raw_depth, 1u, 256u);
        view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        break;
    case Shader::TextureType::ColorCube:
        if (width == height) {
            img_type = VK_IMAGE_TYPE_2D;
            img_flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            img_extent = {width, height, 1u};
            img_layers = 6u;
            view_type = VK_IMAGE_VIEW_TYPE_CUBE;
        }
        break;
    case Shader::TextureType::ColorArrayCube:
        if (width == height) {
            img_type = VK_IMAGE_TYPE_2D;
            img_flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            img_extent = {width, height, 1u};
            img_layers = 6u * std::clamp(raw_depth, 1u, 32u);
            view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        }
        break;
    case Shader::TextureType::Color3D:
        img_type = VK_IMAGE_TYPE_3D;
        img_extent = {width, height, std::clamp(raw_depth, 1u, 64u)};
        img_layers = 1u;
        view_type = VK_IMAGE_VIEW_TYPE_3D;
        break;
    case Shader::TextureType::Color2D:
    case Shader::TextureType::Buffer:
    default:
        break;
    }

    const bool do_compact_d32s8 = dfmt.compact_d32s8_to_d32 && !format_fallback_rgba;
    const bool upload_multi_layer =
        (img_layers > 1u && img_type != VK_IMAGE_TYPE_3D && max_mip_level == 0u &&
         !format_fallback_rgba && !do_compact_d32s8 &&
         static_cast<uint64_t>(img_layers) * packed_bytes <= 32ULL * 1024ULL * 1024ULL);
    const bool upload_multi_depth_3d =
        (img_type == VK_IMAGE_TYPE_3D && img_extent.depth > 1u &&
         !format_fallback_rgba && !do_compact_d32s8 &&
         static_cast<uint64_t>(img_extent.depth) * packed_bytes <= 32ULL * 1024ULL * 1024ULL);

    VkDeviceSize staging_size = packed_bytes;
    if (format_fallback_rgba) {
        staging_size = static_cast<VkDeviceSize>(img_extent.width) * img_extent.height * 4ULL;
    } else if (do_compact_d32s8) {
        staging_size = static_cast<VkDeviceSize>(width) * height * 4ULL;
    } else if (upload_multi_layer) {
        staging_size = static_cast<VkDeviceSize>(img_layers) * packed_bytes;
    } else if (upload_multi_depth_3d) {
        staging_size = static_cast<VkDeviceSize>(img_extent.depth) * packed_bytes;
    }

    VkBuffer src_buf = VK_NULL_HANDLE;
    VmaAllocation src_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo src_info{};
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = staging_size;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo vaci{};
    vaci.usage = VMA_MEMORY_USAGE_AUTO;
    vaci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                 VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                 VMA_ALLOCATION_CREATE_MAPPED_BIT;
    vaci.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (vmaCreateBuffer(gpu->allocator, &bci, &vaci, &src_buf, &src_alloc, &src_info) != VK_SUCCESS ||
        !src_info.pMappedData) {
        if (src_buf) vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
        log_tic_once(false, format_fallback_rgba, false);
        return nullptr;
    }

    auto read_2d_slice = [&](uint64_t slice_va, uint8_t *out_dst) -> bool {
        if (is_block_linear) {
            std::vector<uint8_t> raw_bl(static_cast<size_t>(total_guest_bytes), 0u);
            if (!CopyFromGpuVa(gpu, slice_va, raw_bl.data(), total_guest_bytes)) {
                return false;
            }
            DeswizzleBlockLinear2D(raw_bl.data(), raw_bl.size(), out_dst,
                                   blocks_x, blocks_y, dfmt.block_bytes, eff_bh_log2);
            return true;
        }
        if (pitch == row_bytes) {
            return CopyFromGpuVa(gpu, slice_va, out_dst, packed_bytes);
        }
        for (uint32_t y = 0; y < blocks_y; y++) {
            if (!CopyFromGpuVa(gpu, slice_va + static_cast<uint64_t>(y) * pitch,
                               out_dst + static_cast<size_t>(y) * row_bytes, row_bytes)) {
                return false;
            }
        }
        return true;
    };

    uint8_t *dst_px = static_cast<uint8_t *>(src_info.pMappedData);
    uint32_t copy_layers = 1u;
    uint32_t copy_depth = 1u;

    if (format_fallback_rgba) {
        std::memset(dst_px, 0xFF, static_cast<size_t>(staging_size));
        copy_layers = img_layers;
        copy_depth = img_extent.depth;
    } else if (do_compact_d32s8) {
        std::vector<uint8_t> raw_d32s8(static_cast<size_t>(packed_bytes), 0u);
        if (!read_2d_slice(tex_va, raw_d32s8.data())) {
            vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
            log_tic_once(false, format_fallback_rgba, false);
            return nullptr;
        }
        const uint64_t texel_cnt = static_cast<uint64_t>(width) * height;
        for (uint64_t i = 0; i < texel_cnt; i++) {
            std::memcpy(dst_px + i * 4ULL, raw_d32s8.data() + i * 8ULL, 4u);
        }
    } else if (upload_multi_layer) {
        if (!read_2d_slice(tex_va, dst_px)) {
            vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
            log_tic_once(false, format_fallback_rgba, false);
            return nullptr;
        }
        for (uint32_t l = 1u; l < img_layers; l++) {
            uint8_t *layer_dst = dst_px + static_cast<size_t>(l) * packed_bytes;
            const uint64_t layer_off = static_cast<uint64_t>(l) * total_guest_bytes;
            if (tex_va > UINT64_MAX - layer_off || !read_2d_slice(tex_va + layer_off, layer_dst)) {
                std::memset(layer_dst, 0, static_cast<size_t>(packed_bytes));
            }
        }
        copy_layers = img_layers;
    } else if (upload_multi_depth_3d) {
        const uint32_t gob_d_log2 = (tic[3] >> 6) & 7u;
        if (is_block_linear && gob_d_log2 > 0u) {
            uint32_t eff_bd_log2 = std::min(gob_d_log2, 5u);
            if (max_mip_level > 0u) {
                while (eff_bd_log2 > 0u && (1u << (eff_bd_log2 - 1u)) >= img_extent.depth) {
                    eff_bd_log2--;
                }
            }
            const uint64_t total_3d_bytes = ComputeBlockLinearSurfaceSize(
                static_cast<uint32_t>(row_bytes), blocks_y, img_extent.depth, eff_bh_log2, eff_bd_log2);
            std::vector<uint8_t> raw_3d(static_cast<size_t>(total_3d_bytes), 0u);
            if (CopyFromGpuVa(gpu, tex_va, raw_3d.data(), total_3d_bytes)) {
                for (uint32_t z = 0; z < img_extent.depth; z++) {
                    uint8_t *slice_dst = dst_px + static_cast<size_t>(z) * packed_bytes;
                    for (uint32_t y = 0; y < blocks_y; y++) {
                        uint8_t *row_dst = slice_dst + static_cast<size_t>(y) * row_bytes;
                        for (uint32_t x_byte = 0; x_byte < row_bytes; x_byte += 16u) {
                            const uint32_t chunk = std::min<uint32_t>(16u, static_cast<uint32_t>(row_bytes - x_byte));
                            const size_t src_off = ComputeBlockLinearOffset(
                                x_byte, y, z, static_cast<uint32_t>(row_bytes), blocks_y,
                                eff_bh_log2, eff_bd_log2);
                            if (src_off + chunk <= raw_3d.size()) {
                                std::memcpy(row_dst + x_byte, raw_3d.data() + src_off, chunk);
                            }
                        }
                    }
                }
                copy_depth = img_extent.depth;
            } else {
                if (!read_2d_slice(tex_va, dst_px)) {
                    vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
                    log_tic_once(false, format_fallback_rgba, false);
                    return nullptr;
                }
                copy_depth = 1u;
            }
        } else {
            if (!read_2d_slice(tex_va, dst_px)) {
                vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
                log_tic_once(false, format_fallback_rgba, false);
                return nullptr;
            }
            for (uint32_t z = 1u; z < img_extent.depth; z++) {
                uint8_t *slice_dst = dst_px + static_cast<size_t>(z) * packed_bytes;
                const uint64_t slice_off = static_cast<uint64_t>(z) * total_guest_bytes;
                if (tex_va > UINT64_MAX - slice_off || !read_2d_slice(tex_va + slice_off, slice_dst)) {
                    std::memset(slice_dst, 0, static_cast<size_t>(packed_bytes));
                }
            }
            copy_depth = img_extent.depth;
        }
    } else {
        if (!read_2d_slice(tex_va, dst_px)) {
            vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
            log_tic_once(false, format_fallback_rgba, false);
            return nullptr;
        }
    }
    vmaFlushAllocation(gpu->allocator, src_alloc, 0, VK_WHOLE_SIZE);

    CachedTexture tex{};
    tex.width = width;
    tex.height = height;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = img_flags;
    ici.imageType = img_type;
    ici.format = dfmt.vk_format;
    ici.extent = img_extent;
    ici.mipLevels = 1u;
    ici.arrayLayers = img_layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo ivaci{};
    ivaci.usage = VMA_MEMORY_USAGE_AUTO;
    if (vmaCreateImage(gpu->allocator, &ici, &ivaci, &tex.image, &tex.alloc, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
        log_tic_once(false, format_fallback_rgba, false);
        return nullptr;
    }

    bool upload_ok = false;
    do {
        if (!FlushPendingDraws(gpu)) {
            break;
        }
        if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
            vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
            break;
        }
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) {
            break;
        }

        VkImageSubresourceRange rng{dfmt.aspect, 0u, 1u, 0u, img_layers};
        VkImageMemoryBarrier b1{};
        b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.image = tex.image;
        b1.subresourceRange = rng;
        vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b1);

        if (format_fallback_rgba && (copy_layers > 1u || copy_depth > 1u)) {
            std::vector<VkBufferImageCopy> regs;
            regs.reserve(static_cast<size_t>(copy_layers) * copy_depth);
            for (uint32_t l = 0u; l < copy_layers; l++) {
                for (uint32_t z = 0u; z < copy_depth; z++) {
                    VkBufferImageCopy reg{};
                    reg.imageSubresource = {dfmt.aspect, 0u, l, 1u};
                    reg.imageOffset = {0, 0, static_cast<int32_t>(z)};
                    reg.imageExtent = {img_extent.width, img_extent.height, 1u};
                    regs.push_back(reg);
                }
            }
            vkCmdCopyBufferToImage(gpu->cmd_buf, src_buf, tex.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   static_cast<uint32_t>(regs.size()), regs.data());
        } else {
            VkBufferImageCopy reg{};
            reg.imageSubresource = {dfmt.aspect, 0u, 0u, copy_layers};
            reg.imageExtent = {img_extent.width, img_extent.height, copy_depth};
            vkCmdCopyBufferToImage(gpu->cmd_buf, src_buf, tex.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &reg);
        }

        VkImageMemoryBarrier b2{};
        b2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.image = tex.image;
        b2.subresourceRange = rng;
        const VkPipelineStageFlags upload_dst_stage =
            is_compute
                ? (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
                : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             upload_dst_stage, 0u, 0u, nullptr, 0u, nullptr, 1u, &b2);

        if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) {
            break;
        }
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
        if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS) {
            break;
        }
        if (vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            (void)vkQueueWaitIdle(queue);
            break;
        }
        upload_ok = true;
    } while (false);

    vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
    if (!upload_ok) {
        DestroyCachedTexture(dev, gpu->allocator, tex);
        log_tic_once(false, format_fallback_rgba, false);
        return nullptr;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = tex.image;
    ivci.viewType = view_type;
    ivci.format = dfmt.vk_format;
    if (!synthetic_tic0 && !format_fallback_rgba) {
        const bool is_depth = (dfmt.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0u;
        ivci.components.r = MapTicSwizzle((tic[0] >> 19) & 7u, is_depth);
        ivci.components.g = MapTicSwizzle((tic[0] >> 22) & 7u, is_depth);
        ivci.components.b = MapTicSwizzle((tic[0] >> 25) & 7u, is_depth);
        ivci.components.a = MapTicSwizzle((tic[0] >> 28) & 7u, is_depth);
    }
    ivci.subresourceRange = {dfmt.aspect, 0u, 1u, 0u, img_layers};
    if (vkCreateImageView(dev, &ivci, nullptr, &tex.view) != VK_SUCCESS) {
        DestroyCachedTexture(dev, gpu->allocator, tex);
        log_tic_once(false, format_fallback_rgba, false);
        return nullptr;
    }

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = (tsc[1] & 3u) == 2u ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.minFilter = ((tsc[1] >> 4) & 3u) == 2u ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.addressModeU = MapMaxwellWrapMode(has_tsc ? (tsc[0] & 7u) : 2u);
    sci.addressModeV = MapMaxwellWrapMode(has_tsc ? ((tsc[0] >> 3) & 7u) : 2u);
    sci.addressModeW = MapMaxwellWrapMode(has_tsc ? ((tsc[0] >> 6) & 7u) : 2u);
    if (has_tsc && ((tsc[0] >> 9) & 1u) != 0u) {
        sci.compareEnable = VK_TRUE;
        sci.compareOp = MapMaxwellCompareOp(((tsc[0] >> 10) & 7u) + 1u);
    }
    ConfigureSamplerLodFromTsc(sci, tsc, tic, has_tsc, synthetic_tic0);
    if (vkCreateSampler(dev, &sci, nullptr, &tex.sampler) != VK_SUCCESS) {
        DestroyCachedTexture(dev, gpu->allocator, tex);
        log_tic_once(false, format_fallback_rgba, false);
        return nullptr;
    }

    log_tic_once(false, format_fallback_rgba, true);
    auto [inserted, _] = gpu->texture_cache.emplace(key, tex);
    if (!is_compute) {
        InsertBatchStaticTexCache(gpu, tic_idx, tsc_idx, &inserted->second, tex_va, total_guest_bytes);
    }
    return &inserted->second;
}

const CachedTexture *GetOrUploadTexture(
    EdenVkMaxwellGpu *gpu,
    uint32_t tic_idx,
    uint32_t tsc_idx,
    uint64_t *out_tex_va = nullptr,
    int *out_rt_hit = nullptr
) {
    if (!gpu) {
        if (out_tex_va) *out_tex_va = 0ULL;
        if (out_rt_hit) *out_rt_hit = 0;
        return nullptr;
    }
    return GetOrUploadTextureWithPool(
        gpu, tic_idx, tsc_idx,
        gpu->tic_addr, gpu->tic_limit,
        gpu->tsc_addr, gpu->tsc_limit,
        false, out_tex_va, out_rt_hit
    );
}

const CachedTexture *GetOrCreateFallbackWhiteTexture(EdenVkMaxwellGpu *gpu) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device || !gpu->vk_ctx->graphics_queue || !gpu->allocator) {
        return nullptr;
    }
    if (gpu->fallback_white_tex.image && gpu->fallback_white_tex.view && gpu->fallback_white_tex.sampler) {
        return &gpu->fallback_white_tex;
    }
    if (!FlushPendingDraws(gpu)) {
        return nullptr;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);

    VkBuffer src_buf = VK_NULL_HANDLE;
    VmaAllocation src_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo src_info{};
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 4ULL;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo b_vaci{};
    b_vaci.usage = VMA_MEMORY_USAGE_AUTO;
    b_vaci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                   VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                   VMA_ALLOCATION_CREATE_MAPPED_BIT;
    b_vaci.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (vmaCreateBuffer(gpu->allocator, &bci, &b_vaci, &src_buf, &src_alloc, &src_info) != VK_SUCCESS ||
        !src_info.pMappedData) {
        if (src_buf) vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
        return nullptr;
    }
    const uint8_t white_px[4] = {255u, 255u, 255u, 255u};
    std::memcpy(src_info.pMappedData, white_px, 4u);
    vmaFlushAllocation(gpu->allocator, src_alloc, 0, VK_WHOLE_SIZE);

    CachedTexture tex{};
    tex.width = 1u;
    tex.height = 1u;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {1u, 1u, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo i_vaci{};
    i_vaci.usage = VMA_MEMORY_USAGE_AUTO;
    if (vmaCreateImage(gpu->allocator, &ici, &i_vaci, &tex.image, &tex.alloc, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
        return nullptr;
    }

    bool ok = false;
    do {
        if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
            vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
            break;
        }
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                     VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) break;

        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        VkImageMemoryBarrier b1{};
        b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.image = tex.image;
        b1.subresourceRange = rng;
        vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b1);

        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        reg.imageExtent = {1u, 1u, 1u};
        vkCmdCopyBufferToImage(gpu->cmd_buf, src_buf, tex.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &reg);

        VkImageMemoryBarrier b2{};
        b2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.image = tex.image;
        b2.subresourceRange = rng;
        vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0u, 0u, nullptr, 0u, nullptr, 1u, &b2);

        if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) break;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
        if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS ||
            vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            break;
        }
        ok = true;
    } while (false);

    vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
    if (!ok) {
        DestroyCachedTexture(dev, gpu->allocator, tex);
        return nullptr;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = tex.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    if (vkCreateImageView(dev, &ivci, nullptr, &tex.view) != VK_SUCCESS) {
        DestroyCachedTexture(dev, gpu->allocator, tex);
        return nullptr;
    }

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 1.0f;
    if (vkCreateSampler(dev, &sci, nullptr, &tex.sampler) != VK_SUCCESS) {
        DestroyCachedTexture(dev, gpu->allocator, tex);
        return nullptr;
    }

    gpu->fallback_white_tex = tex;
    return &gpu->fallback_white_tex;
}

void RecordStageDescriptors(
    uint32_t stage_idx,
    VkShaderStageFlags vk_stage,
    const Shader::Info &info,
    u32 base_binding,
    std::vector<UboSlotMap> &ubo_slots,
    std::vector<SsboSlotMap> &ssbo_slots,
    std::vector<TexBufSlotMap> &texbuf_slots,
    std::vector<ImgBufSlotMap> &imgbuf_slots,
    std::vector<TexSlotMap> &tex_slots,
    std::vector<ImgSlotMap> &img_slots
) {
    u32 b = base_binding;
    for (const auto &desc : info.constant_buffer_descriptors) {
        for (u32 c = 0; c < desc.count; c++) {
            uint32_t used_sz = static_cast<uint32_t>(kUboSlotSize);
            const u32 slot_idx = desc.index + c;
            if (desc.count == 1u && slot_idx < info.constant_buffer_used_sizes.size()) {
                const u32 raw_used = info.constant_buffer_used_sizes[slot_idx];
                if (raw_used > 0u && raw_used < kUboSlotSize) {
                    used_sz = raw_used;
                }
            }
            ubo_slots.push_back({b++, stage_idx, slot_idx, vk_stage, used_sz});
        }
    }
    for (const auto &desc : info.storage_buffers_descriptors) {
        for (u32 c = 0; c < desc.count; c++) {
            ssbo_slots.push_back({b++, stage_idx, desc.cbuf_index, desc.cbuf_offset + c * 16u,
                                  desc.is_written, vk_stage});
        }
    }
    for (const auto &desc : info.texture_buffer_descriptors) {
        texbuf_slots.push_back({b++, stage_idx, desc.cbuf_index, desc.cbuf_offset, desc.count, vk_stage});
    }
    for (const auto &desc : info.image_buffer_descriptors) {
        imgbuf_slots.push_back({b++, stage_idx, desc.cbuf_index, desc.cbuf_offset, desc.count, vk_stage});
    }
    for (const auto &desc : info.texture_descriptors) {
        tex_slots.push_back({b++, stage_idx, desc.cbuf_index, desc.cbuf_offset, desc.count, vk_stage});
    }
    for (const auto &desc : info.image_descriptors) {
        img_slots.push_back({b++, stage_idx, desc.cbuf_index, desc.cbuf_offset, desc.count, vk_stage});
    }
}

bool AllocatePipelineDescriptorSet(EdenVkMaxwellGpu *gpu, CachedPipeline &cached) {
    if (!cached.dsl) return true;
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);

    auto try_alloc = [&](VkDescriptorPool pool) -> bool {
        VkDescriptorSetAllocateInfo ds_ai{};
        ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_ai.descriptorPool = pool;
        ds_ai.descriptorSetCount = 1u;
        ds_ai.pSetLayouts = &cached.dsl;
        if (vkAllocateDescriptorSets(dev, &ds_ai, &cached.desc_set) == VK_SUCCESS) {
            cached.desc_pool = pool;
            return true;
        }
        return false;
    };

    if (try_alloc(gpu->desc_pool)) return true;
    for (VkDescriptorPool p : gpu->extra_desc_pools) {
        if (try_alloc(p)) return true;
    }

    std::array<VkDescriptorPoolSize, 6> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4096u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048u},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 512u},
        {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 512u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4096u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 512u},
    }};
    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dp_ci.maxSets = 2048u;
    dp_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dp_ci.pPoolSizes = pool_sizes.data();
    VkDescriptorPool extra = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(dev, &dp_ci, nullptr, &extra) != VK_SUCCESS || !extra) {
        return false;
    }
    gpu->extra_desc_pools.push_back(extra);
    return try_alloc(extra);
}

std::vector<uint32_t> BuildPassthroughFragmentSpirv() {
    Sirit::Module m(0x00010300u);
    m.AddCapability(spv::Capability::Shader);
    m.SetMemoryModel(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);
    const Sirit::Id void_ty = m.TypeVoid();
    const Sirit::Id fn_ty = m.TypeFunction(void_ty);
    const Sirit::Id main_fn = m.OpFunction(void_ty, spv::FunctionControlMask::MaskNone, fn_ty);
    m.AddLabel();
    m.OpReturn();
    m.OpFunctionEnd();
    m.AddEntryPoint(spv::ExecutionModel::Fragment, main_fn, "main");
    m.AddExecutionMode(main_fn, spv::ExecutionMode::OriginUpperLeft);
    return m.Assemble();
}

const CachedPipeline *GetOrCompileGraphicsPipeline(
    EdenVkMaxwellGpu *gpu,
    uint64_t vs_va,
    uint64_t fs_va,
    VkPrimitiveTopology topology,
    uint32_t mrt_count,
    const VkFormat *color_fmts,
    VkFormat depth_vk_format = VK_FORMAT_D32_SFLOAT
) {
    auto fail_pipe = [&](const char *reason, int32_t detail, bool already_printed) -> const CachedPipeline * {
        if (GpuTraceEnabled()) {
            gpu->trace.pipe_compile_fail++;
            if (!already_printed && gpu->trace.logged_pipe_fail < 3u) {
                gpu->trace.logged_pipe_fail++;
                std::fprintf(
                    stderr,
                    "[GPU_TRACE] pipe_fail#%u reason=%s detail=%d vs=0x%llx fs=0x%llx mrt=%u\n",
                    gpu->trace.logged_pipe_fail,
                    reason,
                    detail,
                    static_cast<unsigned long long>(vs_va),
                    static_cast<unsigned long long>(fs_va),
                    mrt_count
                );
            }
        }
        return nullptr;
    };

    const bool has_fs = (fs_va != 0u);
    if (gpu->batch_shader_hash_dma_gen != gpu->dma_generation) {
        ClearBatchShaderHashCache(gpu);
        gpu->batch_shader_hash_dma_gen = gpu->dma_generation;
    }
    auto get_shader_sig = [&](uint64_t va, uint64_t &out_avail, uint64_t &out_head_hash,
                              const char *fail_tag, bool &out_unmapped) -> bool {
        out_unmapped = false;
        if (auto sit = gpu->batch_shader_hash_cache.find(va);
            sit != gpu->batch_shader_hash_cache.end()) {
            out_avail = sit->second.avail;
            out_head_hash = sit->second.head_hash;
            return true;
        }
        const uint64_t avail = ClampAvailableGpuBytes(gpu, va, kMaxShaderScanBytes);
        if (avail < sizeof(Shader::ProgramHeader) + 32ULL) {
            out_avail = avail;
            out_unmapped = true;
            return false;
        }
        const uint64_t hash_sz = std::min<uint64_t>(avail, 4096ULL);
        uint64_t head_hash = 14695981039346656037ULL;
        uint64_t guest_va = 0ULL;
        if (ResolveGpuVa(gpu, va, hash_sz, guest_va)) {
            head_hash = HashMix64(head_hash, gpu->guest_base + guest_va, static_cast<size_t>(hash_sz));
        } else {
            uint8_t hash_tmp[4096];
            if (!CopyFromGpuVa(gpu, va, hash_tmp, hash_sz)) {
                (void)fail_pipe(fail_tag, static_cast<int32_t>(avail), false);
                return false;
            }
            head_hash = HashMix64(head_hash, hash_tmp, static_cast<size_t>(hash_sz));
        }
        gpu->batch_shader_hash_cache[va] = {avail, head_hash};
        gpu->batch_shader_hash_page_mask.MarkRange(va, avail);
        IndexRangeByPage(gpu->batch_shader_hash_by_page, gpu->batch_shader_hash_large, va, avail, va);
        out_avail = avail;
        out_head_hash = head_hash;
        return true;
    };

    uint64_t vs_avail = 0ULL, vs_head_hash = 0ULL;
    uint64_t fs_avail = 0ULL, fs_head_hash = 0ULL;
    bool vs_unmapped = false, fs_unmapped = false;
    if (!get_shader_sig(vs_va, vs_avail, vs_head_hash, "CopyFromGpuVa(vs)", vs_unmapped)) {
        if (vs_unmapped) {
            std::fprintf(stderr, "[edenvk] unmapped shader VA vs=0x%llx fs=0x%llx\n",
                         static_cast<unsigned long long>(vs_va),
                         static_cast<unsigned long long>(fs_va));
            return fail_pipe("unmapped_shader_va", 0, true);
        }
        return nullptr;
    }
    if (has_fs && !get_shader_sig(fs_va, fs_avail, fs_head_hash, "CopyFromGpuVa(fs)", fs_unmapped)) {
        if (fs_unmapped) {
            std::fprintf(stderr, "[edenvk] unmapped shader VA vs=0x%llx fs=0x%llx\n",
                         static_cast<unsigned long long>(vs_va),
                         static_cast<unsigned long long>(fs_va));
            return fail_pipe("unmapped_shader_va", 0, true);
        }
        return nullptr;
    }

    const bool y_negate = (gpu->window_origin_mode != 0u);
    const bool convert_depth_mode = !gpu->depth_mode_zero_to_one;
    const bool eff_depth_test = gpu->depth_test_enable && gpu->depth_target_enable;
    const bool eff_depth_write = gpu->depth_write_enable && gpu->depth_target_enable;
    const VkCompareOp depth_op = MapMaxwellCompareOp(gpu->depth_func);
    const VkCullModeFlags cull_mode = MapMaxwellCullMode(gpu->cull_enable, gpu->cull_face);
    VkFrontFace front_face = MapMaxwellFrontFace(gpu->front_face);
    if (gpu->window_origin_flip_y != 0u) {
        front_face = (front_face == VK_FRONT_FACE_CLOCKWISE)
                         ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                         : VK_FRONT_FACE_CLOCKWISE;
    }

    uint64_t key = 14695981039346656037ULL;
    const uint64_t va_words[2] = {vs_va, fs_va};
    key = HashMix64(key, va_words, sizeof(va_words));
    const uint64_t head_words[2] = {vs_head_hash, fs_head_hash};
    key = HashMix64(key, head_words, sizeof(head_words));
    const uint64_t sz_words[2] = {vs_avail, fs_avail};
    key = HashMix64(key, sz_words, sizeof(sz_words));
    uint32_t alpha_test_ref_bits = 0u;
    std::memcpy(&alpha_test_ref_bits, &gpu->alpha_test_ref, sizeof(alpha_test_ref_bits));
    uint32_t state_words[21] = {
        static_cast<uint32_t>(topology),
        mrt_count,
        gpu->depth_test_enable ? 1u : 0u,
        gpu->depth_write_enable ? 1u : 0u,
        static_cast<uint32_t>(depth_op),
        gpu->blend_per_target ? 1u : 0u,
        gpu->common_blend.separate_alpha ? 1u : 0u,
        gpu->common_blend.color_op,
        gpu->common_blend.color_src,
        gpu->common_blend.color_dst,
        static_cast<uint32_t>(cull_mode),
        static_cast<uint32_t>(front_face),
        has_fs ? 1u : 0u,
        convert_depth_mode ? 1u : 0u,
        y_negate ? 1u : 0u,
        gpu->window_origin_flip_y,
        gpu->color_mask_common ? 1u : 0u,
        gpu->alpha_test_enabled ? 1u : 0u,
        gpu->alpha_test_enabled ? gpu->alpha_test_func : 0u,
        gpu->alpha_test_enabled ? alpha_test_ref_bits : 0u,
        gpu->depth_target_enable ? 1u : 0u,
    };
    key = HashMix64(key, state_words, sizeof(state_words));
    key = HashMix64(key, gpu->blend_enable.data(), sizeof(gpu->blend_enable));
    key = HashMix64(key, gpu->rt_blend.data(), sizeof(gpu->rt_blend));
    key = HashMix64(key, gpu->blend_constants.data(), sizeof(gpu->blend_constants));
    key = HashMix64(key, gpu->color_mask.data(), sizeof(gpu->color_mask));
    for (uint32_t s = 0; s < kMaxVertexStreams; s++) {
        uint32_t sw[3] = {
            gpu->vbs[s].stride,
            gpu->vbs[s].divisor,
            gpu->vbs[s].is_instanced ? 1u : 0u,
        };
        key = HashMix64(key, sw, sizeof(sw));
    }
    key = HashMix64(key, gpu->vertex_attrib_format.data(), sizeof(gpu->vertex_attrib_format));
    key = HashMix64(key, gpu->vertex_attrib_written.data(), sizeof(gpu->vertex_attrib_written));
    const uint32_t clamped_mrt = std::clamp(mrt_count, 1u, kMaxMrtCount);
    for (uint32_t i = 0u; i < clamped_mrt; i++) {
        const VkFormat fmt = color_fmts ? color_fmts[i] : VK_FORMAT_R8G8B8A8_UNORM;
        key = HashMix64(key, &fmt, sizeof(fmt));
    }
    key = HashMix64(key, &depth_vk_format, sizeof(depth_vk_format));

    if (gpu->last_pipe && gpu->last_pipe_key == key) {
        gpu->last_vs_spirv_words = gpu->last_pipe->vs_words;
        gpu->last_fs_spirv_words = gpu->last_pipe->fs_words;
        return gpu->last_pipe;
    }

    auto it = gpu->pipeline_cache.find(key);
    if (it != gpu->pipeline_cache.end()) {
        gpu->last_pipe_key = key;
        gpu->last_pipe = &it->second;
        gpu->last_vs_spirv_words = it->second.vs_words;
        gpu->last_fs_spirv_words = it->second.fs_words;
        return &it->second;
    }

    std::vector<uint8_t> vs_raw(static_cast<size_t>(vs_avail), 0u);
    if (!CopyFromGpuVa(gpu, vs_va, vs_raw.data(), vs_avail)) {
        return fail_pipe("CopyFromGpuVa(vs)", static_cast<int32_t>(vs_avail), false);
    }
    std::vector<uint8_t> fs_raw;
    if (has_fs) {
        fs_raw.resize(static_cast<size_t>(fs_avail), 0u);
        if (!CopyFromGpuVa(gpu, fs_va, fs_raw.data(), fs_avail)) {
            return fail_pipe("CopyFromGpuVa(fs)", static_cast<int32_t>(fs_avail), false);
        }
    }

    struct PreparedStageCode {
        Shader::ProgramHeader sph{};
        uint64_t program_base = 0ULL;
        u32 start_addr = 0u;
        u32 cached_base = 0u;
        u32 cfg_offset = 0u;
        std::vector<u64> words;
    };
    auto prepare_stage_code = [&](uint64_t va, const std::vector<uint8_t> &raw) -> PreparedStageCode {
        PreparedStageCode out{};
        std::memcpy(&out.sph, raw.data(), sizeof(out.sph));
        const bool use_region =
            (gpu->shader_region != 0ULL && va >= gpu->shader_region &&
             (va - gpu->shader_region) <= 0xFFFFFF00ULL &&
             (((va - gpu->shader_region) + sizeof(Shader::ProgramHeader)) % 32ULL) == 0ULL);
        if (use_region) {
            out.program_base = gpu->shader_region;
            out.start_addr = static_cast<u32>(va - gpu->shader_region);
            out.cached_base = out.start_addr;
            out.cfg_offset = out.start_addr + static_cast<u32>(sizeof(Shader::ProgramHeader));
            const size_t word_count = raw.size() / sizeof(u64);
            out.words.resize(word_count);
            std::memcpy(out.words.data(), raw.data(), word_count * sizeof(u64));
        } else {
            out.program_base = va + sizeof(Shader::ProgramHeader);
            out.start_addr = 0u;
            out.cached_base = 0u;
            out.cfg_offset = 0u;
            const size_t word_count = (raw.size() - sizeof(Shader::ProgramHeader)) / sizeof(u64);
            out.words.resize(word_count);
            std::memcpy(out.words.data(), raw.data() + sizeof(Shader::ProgramHeader),
                        word_count * sizeof(u64));
        }
        return out;
    };
    const PreparedStageCode vs_prep = prepare_stage_code(vs_va, vs_raw);

    std::vector<uint32_t> vs_spirv;
    std::vector<uint32_t> fs_spirv;
    Shader::VaryingState vs_loads{};
    std::vector<UboSlotMap> ubo_slots;
    std::vector<SsboSlotMap> ssbo_slots;
    std::vector<TexBufSlotMap> texbuf_slots;
    std::vector<ImgBufSlotMap> imgbuf_slots;
    std::vector<TexSlotMap> tex_slots;
    std::vector<ImgSlotMap> img_slots;

    const char *exc_stage = "VS";
    try {
        Shader::Profile profile{};
        profile.supported_spirv = 0x00010300u;
        profile.unified_descriptor_binding = true;
        profile.min_ssbo_alignment = 16;

        Shader::HostTranslateInfo host_info{};
        host_info.min_ssbo_alignment = 16;
        host_info.ApplyDescriptorLimitPolicy();

        MaxwellGraphicsEnv vs_env{
            gpu, 0u, Shader::Stage::VertexB, vs_prep.sph,
            vs_prep.program_base, vs_prep.start_addr, vs_prep.cached_base, vs_prep.words
        };
        Shader::ObjectPool<Shader::IR::Inst> vs_inst_pool;
        Shader::ObjectPool<Shader::IR::Block> vs_block_pool;
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> vs_flow_pool;
        Shader::Maxwell::Flow::CFG vs_cfg{vs_env, vs_flow_pool, vs_prep.cfg_offset};
        Shader::IR::Program vs_program{
            Shader::Maxwell::TranslateProgram(vs_inst_pool, vs_block_pool, vs_env, vs_cfg, host_info)
        };
        vs_loads = vs_program.info.loads;

        Shader::RuntimeInfo vs_rt{};
        vs_rt.previous_stage_stores.mask.set();
        vs_rt.convert_depth_mode = convert_depth_mode;
        vs_rt.y_negate = y_negate;
        vs_rt.generic_input_types.fill(Shader::AttributeType::Float);
        Shader::Backend::Bindings shared_bindings{};
        RecordStageDescriptors(0u, VK_SHADER_STAGE_VERTEX_BIT, vs_program.info,
                               shared_bindings.unified,
                               ubo_slots, ssbo_slots, texbuf_slots, imgbuf_slots, tex_slots, img_slots);
        vs_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, vs_rt, vs_program, shared_bindings);

        if (has_fs) {
            exc_stage = "FS";
            const PreparedStageCode fs_prep = prepare_stage_code(fs_va, fs_raw);

            MaxwellGraphicsEnv fs_env{
                gpu, 4u, Shader::Stage::Fragment, fs_prep.sph,
                fs_prep.program_base, fs_prep.start_addr, fs_prep.cached_base, fs_prep.words
            };
            Shader::ObjectPool<Shader::IR::Inst> fs_inst_pool;
            Shader::ObjectPool<Shader::IR::Block> fs_block_pool;
            Shader::ObjectPool<Shader::Maxwell::Flow::Block> fs_flow_pool;
            Shader::Maxwell::Flow::CFG fs_cfg{fs_env, fs_flow_pool, fs_prep.cfg_offset};
            Shader::IR::Program fs_program{
                Shader::Maxwell::TranslateProgram(fs_inst_pool, fs_block_pool, fs_env, fs_cfg, host_info)
            };

            Shader::RuntimeInfo fs_rt{};
            fs_rt.previous_stage_stores = vs_program.info.stores;
            fs_rt.y_negate = y_negate;
            fs_rt.generic_input_types.fill(Shader::AttributeType::Float);
            fs_rt.color_output_types.fill(Shader::AttributeType::Float);
            if (gpu->alpha_test_enabled) {
                fs_rt.alpha_test_func = MapMaxwellCompareToShader(gpu->alpha_test_func);
                fs_rt.alpha_test_reference = gpu->alpha_test_ref;
            }
            RecordStageDescriptors(4u, VK_SHADER_STAGE_FRAGMENT_BIT, fs_program.info,
                                   shared_bindings.unified,
                                   ubo_slots, ssbo_slots, texbuf_slots, imgbuf_slots, tex_slots, img_slots);
            fs_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, fs_rt, fs_program, shared_bindings);
        } else {
            fs_spirv = BuildPassthroughFragmentSpirv();
        }
    } catch (const std::exception &ex) {
        if (GpuTraceEnabled() && gpu->trace.logged_pipe_exc < 16u) {
            gpu->trace.logged_pipe_exc++;
            uint64_t vs_cpu = 0ULL, fs_cpu = 0ULL;
            (void)ResolveGpuVa(gpu, vs_va, 8ULL, vs_cpu);
            if (has_fs) {
                (void)ResolveGpuVa(gpu, fs_va, 8ULL, fs_cpu);
            }
            uint64_t vs0 = 0ULL, vs50 = 0ULL, fs0 = 0ULL, fs50 = 0ULL;
            if (vs_raw.size() >= 8u) std::memcpy(&vs0, vs_raw.data(), 8u);
            if (vs_raw.size() >= 0x58u) std::memcpy(&vs50, vs_raw.data() + 0x50u, 8u);
            if (fs_raw.size() >= 8u) std::memcpy(&fs0, fs_raw.data(), 8u);
            if (fs_raw.size() >= 0x58u) std::memcpy(&fs50, fs_raw.data() + 0x50u, 8u);
            std::fprintf(
                stderr,
                "[GPU_TRACE] pipe_exc stage=%s sreg=0x%llx vs=0x%llx(cpu=0x%llx:%016llx/%016llx) fs=0x%llx(cpu=0x%llx:%016llx/%016llx) msg=%s\n",
                exc_stage,
                static_cast<unsigned long long>(gpu->shader_region),
                static_cast<unsigned long long>(vs_va),
                static_cast<unsigned long long>(vs_cpu),
                static_cast<unsigned long long>(vs0),
                static_cast<unsigned long long>(vs50),
                static_cast<unsigned long long>(fs_va),
                static_cast<unsigned long long>(fs_cpu),
                static_cast<unsigned long long>(fs0),
                static_cast<unsigned long long>(fs50),
                ex.what()
            );
            std::fflush(stderr);
        }
        std::fprintf(stderr, "[edenvk] Maxwell graphics shader recompile failed: %s\n", ex.what());
        return fail_pipe("TranslateOrEmitSPIRV_exception", -1, true);
    }

    if (vs_spirv.empty() || fs_spirv.empty() || ubo_slots.size() > kMaxUboSlots) {
        return fail_pipe("EmitSPIRV_empty_or_ubo_overflow", static_cast<int32_t>(ubo_slots.size()), false);
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    CachedPipeline cached{};
    cached.vs_words = static_cast<uint32_t>(vs_spirv.size());
    cached.fs_words = static_cast<uint32_t>(fs_spirv.size());
    cached.ubo_slots = std::move(ubo_slots);
    cached.ssbo_slots = std::move(ssbo_slots);
    cached.texbuf_slots = std::move(texbuf_slots);
    cached.imgbuf_slots = std::move(imgbuf_slots);
    cached.tex_slots = std::move(tex_slots);
    cached.img_slots = std::move(img_slots);

    auto cleanup_cached = [&]() {
        if (cached.pipeline) vkDestroyPipeline(dev, cached.pipeline, nullptr);
        if (cached.desc_set && cached.desc_pool) vkFreeDescriptorSets(dev, cached.desc_pool, 1u, &cached.desc_set);
        if (cached.layout) vkDestroyPipelineLayout(dev, cached.layout, nullptr);
        if (cached.dsl) vkDestroyDescriptorSetLayout(dev, cached.dsl, nullptr);
        if (cached.vs_module) vkDestroyShaderModule(dev, cached.vs_module, nullptr);
        if (cached.fs_module) vkDestroyShaderModule(dev, cached.fs_module, nullptr);
    };

    VkShaderModuleCreateInfo vsm_ci{};
    vsm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsm_ci.codeSize = vs_spirv.size() * sizeof(uint32_t);
    vsm_ci.pCode = vs_spirv.data();
    if (const VkResult vr = vkCreateShaderModule(dev, &vsm_ci, nullptr, &cached.vs_module); vr != VK_SUCCESS) {
        cleanup_cached();
        return fail_pipe("vkCreateShaderModule(vs)", static_cast<int32_t>(vr), false);
    }

    VkShaderModuleCreateInfo fsm_ci{};
    fsm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    fsm_ci.codeSize = fs_spirv.size() * sizeof(uint32_t);
    fsm_ci.pCode = fs_spirv.data();
    if (const VkResult vr = vkCreateShaderModule(dev, &fsm_ci, nullptr, &cached.fs_module); vr != VK_SUCCESS) {
        cleanup_cached();
        return fail_pipe("vkCreateShaderModule(fs)", static_cast<int32_t>(vr), false);
    }

    const bool has_descriptors = !cached.ubo_slots.empty() || !cached.ssbo_slots.empty() ||
                                 !cached.texbuf_slots.empty() || !cached.imgbuf_slots.empty() ||
                                 !cached.tex_slots.empty() || !cached.img_slots.empty();
    if (has_descriptors) {
        std::vector<VkDescriptorSetLayoutBinding> layout_bindings;
        for (const auto &slot : cached.ubo_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, slot.vk_stage, nullptr});
        }
        for (const auto &slot : cached.ssbo_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, slot.vk_stage, nullptr});
        }
        for (const auto &slot : cached.texbuf_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, slot.count, slot.vk_stage, nullptr});
        }
        for (const auto &slot : cached.imgbuf_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, slot.count, slot.vk_stage, nullptr});
        }
        for (const auto &slot : cached.tex_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, slot.count, slot.vk_stage, nullptr});
        }
        for (const auto &slot : cached.img_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, slot.count, slot.vk_stage, nullptr});
        }
        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = static_cast<uint32_t>(layout_bindings.size());
        dsl_ci.pBindings = layout_bindings.data();
        if (const VkResult vr = vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &cached.dsl); vr != VK_SUCCESS) {
            cleanup_cached();
            return fail_pipe("vkCreateDescriptorSetLayout", static_cast<int32_t>(vr), false);
        }
    }

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = cached.dsl ? 1u : 0u;
    pl_ci.pSetLayouts = cached.dsl ? &cached.dsl : nullptr;
    if (const VkResult vr = vkCreatePipelineLayout(dev, &pl_ci, nullptr, &cached.layout); vr != VK_SUCCESS) {
        cleanup_cached();
        return fail_pipe("vkCreatePipelineLayout", static_cast<int32_t>(vr), false);
    }

    VkPipelineShaderStageCreateInfo stages_ci[2]{};
    stages_ci[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages_ci[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages_ci[0].module = cached.vs_module;
    stages_ci[0].pName = "main";
    stages_ci[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages_ci[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages_ci[1].module = cached.fs_module;
    stages_ci[1].pName = "main";

    bool any_attrib_written = false;
    for (uint32_t loc = 0; loc < kMaxVertexAttribs; loc++) {
        if (gpu->vertex_attrib_written[loc]) {
            any_attrib_written = true;
            break;
        }
    }

    std::vector<VkVertexInputBindingDescription> vibs;
    std::vector<VkVertexInputAttributeDescription> vattrs;
    std::array<bool, kMaxVertexStreams> stream_used{};

    if (any_attrib_written) {
        for (uint32_t loc = 0; loc < kMaxVertexAttribs; loc++) {
            if (!vs_loads.Generic(loc) || !gpu->vertex_attrib_written[loc]) {
                continue;
            }
            const uint32_t raw_attr = gpu->vertex_attrib_format[loc];
            const bool is_const = ((raw_attr >> 6) & 1u) != 0u;
            if (is_const) {
                continue;
            }
            const uint32_t stream_idx = raw_attr & 0x1Fu;
            if (stream_idx >= kMaxVertexStreams || gpu->vbs[stream_idx].stride == 0u) {
                continue;
            }
            const uint32_t offset = (raw_attr >> 7) & 0x3FFFu;
            const uint32_t attr_size = (raw_attr >> 21) & 0x3Fu;
            const uint32_t attr_type = (raw_attr >> 27) & 0x7u;
            const bool attr_bgra = (raw_attr >> 31) != 0u;
            VkPhysicalDevice phys = (gpu->vk_ctx && gpu->vk_ctx->phys_dev)
                                        ? static_cast<VkPhysicalDevice>(gpu->vk_ctx->phys_dev)
                                        : VK_NULL_HANDLE;
            VkVertexInputAttributeDescription vad{};
            vad.location = loc;
            vad.binding = stream_idx;
            vad.format = MapMaxwellVertexAttribFormat(attr_size, attr_type, phys, attr_bgra);
            vad.offset = offset;
            vattrs.push_back(vad);
            stream_used[stream_idx] = true;
        }
        for (uint32_t s = 0; s < kMaxVertexStreams; s++) {
            if (!stream_used[s]) continue;
            VkVertexInputBindingDescription vib{};
            vib.binding = s;
            vib.stride = gpu->vbs[s].stride;
            vib.inputRate = gpu->vbs[s].is_instanced
                                ? VK_VERTEX_INPUT_RATE_INSTANCE
                                : VK_VERTEX_INPUT_RATE_VERTEX;
            vibs.push_back(vib);
        }
    } else if (gpu->vbs[0].stride > 0u) {
        uint32_t attr_offset = 0u;
        for (uint32_t loc = 0u; loc < kMaxVertexAttribs; loc++) {
            if (!vs_loads.Generic(loc)) {
                continue;
            }
            if (attr_offset + 16u > gpu->vbs[0].stride) {
                break;
            }
            VkVertexInputAttributeDescription vad{};
            vad.location = loc;
            vad.binding = 0u;
            vad.format = VK_FORMAT_R32G32B32A32_SFLOAT;
            vad.offset = attr_offset;
            vattrs.push_back(vad);
            attr_offset += 16u;
        }
        if (!vattrs.empty()) {
            vibs.push_back({0u, gpu->vbs[0].stride, VK_VERTEX_INPUT_RATE_VERTEX});
        }
    }

    cached.vibs_count = static_cast<uint32_t>(vibs.size());
    cached.vattrs_count = static_cast<uint32_t>(vattrs.size());
    cached.used_vb_stream_mask = 0u;
    for (const auto &vib : vibs) {
        if (vib.binding < kMaxVertexStreams) {
            cached.used_vb_stream_mask |= static_cast<uint16_t>(1u << vib.binding);
        }
    }

    VkPipelineVertexInputStateCreateInfo vi_ci{};
    vi_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi_ci.vertexBindingDescriptionCount = static_cast<uint32_t>(vibs.size());
    vi_ci.pVertexBindingDescriptions = vibs.data();
    vi_ci.vertexAttributeDescriptionCount = static_cast<uint32_t>(vattrs.size());
    vi_ci.pVertexAttributeDescriptions = vattrs.data();

    VkPipelineInputAssemblyStateCreateInfo ia_ci{};
    ia_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia_ci.topology = topology;

    VkPipelineViewportStateCreateInfo vp_ci{};
    vp_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp_ci.viewportCount = 1u;
    vp_ci.scissorCount = 1u;

    const std::array<VkDynamicState, 2> dyn_states = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };
    VkPipelineDynamicStateCreateInfo dyn_ci{};
    dyn_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn_ci.dynamicStateCount = static_cast<uint32_t>(dyn_states.size());
    dyn_ci.pDynamicStates = dyn_states.data();

    VkPipelineRasterizationStateCreateInfo rs_ci{};
    rs_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs_ci.polygonMode = VK_POLYGON_MODE_FILL;
    rs_ci.cullMode = cull_mode;
    rs_ci.frontFace = front_face;
    rs_ci.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms_ci{};
    ms_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms_ci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds_ci{};
    ds_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds_ci.depthTestEnable = eff_depth_test ? VK_TRUE : VK_FALSE;
    ds_ci.depthWriteEnable = eff_depth_write ? VK_TRUE : VK_FALSE;
    ds_ci.depthCompareOp = depth_op;

    std::vector<VkPipelineColorBlendAttachmentState> cb_atts(mrt_count);
    for (uint32_t i = 0; i < mrt_count; i++) {
        const BlendTargetState &bs = gpu->blend_per_target ? gpu->rt_blend[i] : gpu->common_blend;
        const bool en = gpu->blend_per_target
                            ? gpu->blend_enable[i]
                            : (gpu->single_rop_control_enable ? gpu->blend_enable[0] : gpu->blend_enable[i]);
        cb_atts[i].blendEnable = en ? VK_TRUE : VK_FALSE;
        cb_atts[i].srcColorBlendFactor = MapMaxwellBlendFactor(bs.color_src);
        cb_atts[i].dstColorBlendFactor = MapMaxwellBlendFactor(bs.color_dst);
        cb_atts[i].colorBlendOp = MapMaxwellBlendOp(bs.color_op);
        if (bs.separate_alpha) {
            cb_atts[i].srcAlphaBlendFactor = MapMaxwellBlendFactor(bs.alpha_src);
            cb_atts[i].dstAlphaBlendFactor = MapMaxwellBlendFactor(bs.alpha_dst);
            cb_atts[i].alphaBlendOp = MapMaxwellBlendOp(bs.alpha_op);
        } else {
            cb_atts[i].srcAlphaBlendFactor = cb_atts[i].srcColorBlendFactor;
            cb_atts[i].dstAlphaBlendFactor = cb_atts[i].dstColorBlendFactor;
            cb_atts[i].alphaBlendOp = cb_atts[i].colorBlendOp;
        }
        if (has_fs) {
            const uint32_t cm = gpu->color_mask[gpu->color_mask_common ? 0u : i];
            VkColorComponentFlags mask = 0u;
            if (cm & 0x1u) mask |= VK_COLOR_COMPONENT_R_BIT;
            if (cm & 0x10u) mask |= VK_COLOR_COMPONENT_G_BIT;
            if (cm & 0x100u) mask |= VK_COLOR_COMPONENT_B_BIT;
            if (cm & 0x1000u) mask |= VK_COLOR_COMPONENT_A_BIT;
            cb_atts[i].colorWriteMask = mask;
        } else {
            cb_atts[i].colorWriteMask = 0u;
        }
    }

    VkPipelineColorBlendStateCreateInfo cb_ci{};
    cb_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb_ci.attachmentCount = static_cast<uint32_t>(cb_atts.size());
    cb_ci.pAttachments = cb_atts.data();
    std::memcpy(cb_ci.blendConstants, gpu->blend_constants.data(), sizeof(cb_ci.blendConstants));

    VkRenderPass pipe_rp = VK_NULL_HANDLE;
    if (!EnsureMrtRenderPasses(gpu, mrt_count, color_fmts, &pipe_rp, nullptr, depth_vk_format)) {
        cleanup_cached();
        return fail_pipe("EnsureMrtRenderPasses", static_cast<int32_t>(mrt_count), false);
    }

    VkGraphicsPipelineCreateInfo gp_ci{};
    gp_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp_ci.stageCount = 2u;
    gp_ci.pStages = stages_ci;
    gp_ci.pVertexInputState = &vi_ci;
    gp_ci.pInputAssemblyState = &ia_ci;
    gp_ci.pViewportState = &vp_ci;
    gp_ci.pRasterizationState = &rs_ci;
    gp_ci.pMultisampleState = &ms_ci;
    gp_ci.pDepthStencilState = &ds_ci;
    gp_ci.pColorBlendState = &cb_ci;
    gp_ci.pDynamicState = &dyn_ci;
    gp_ci.layout = cached.layout;
    gp_ci.renderPass = pipe_rp;
    gp_ci.subpass = 0u;

    if (const VkResult vr = vkCreateGraphicsPipelines(dev, gpu->vk_pipeline_cache, 1u, &gp_ci, nullptr, &cached.pipeline);
        vr != VK_SUCCESS) {
        cleanup_cached();
        return fail_pipe("vkCreateGraphicsPipelines", static_cast<int32_t>(vr), false);
    }

    if (!AllocatePipelineDescriptorSet(gpu, cached)) {
        cleanup_cached();
        return fail_pipe("AllocatePipelineDescriptorSet", 0, false);
    }

    if (GpuTraceEnabled()) {
        gpu->trace.pipe_compile_ok++;
    }
    auto [inserted, _] = gpu->pipeline_cache.emplace(key, std::move(cached));
    gpu->last_pipe_key = key;
    gpu->last_pipe = &inserted->second;
    gpu->last_vs_spirv_words = inserted->second.vs_words;
    gpu->last_fs_spirv_words = inserted->second.fs_words;
    return &inserted->second;
}

uint32_t ReadCbufU32(const EdenVkMaxwellGpu *gpu, uint32_t stage_idx, uint32_t cbuf_index, uint32_t cbuf_offset) {
    if (!gpu || stage_idx >= gpu->cbufs.size() || cbuf_index >= gpu->cbufs[stage_idx].size()) {
        return 0u;
    }
    const auto &cb = gpu->cbufs[stage_idx][cbuf_index];
    if (!cb.enabled || cb.addr == 0 || static_cast<uint64_t>(cbuf_offset) + 4ULL > cb.size ||
        cb.addr > UINT64_MAX - cbuf_offset) {
        return 0u;
    }
    uint32_t v = 0u;
    (void)CopyFromGpuVa(gpu, cb.addr + cbuf_offset, &v, sizeof(v));
    return v;
}

uint64_t ReadCbufU64(const EdenVkMaxwellGpu *gpu, uint32_t stage_idx, uint32_t cbuf_index, uint32_t cbuf_offset) {
    const uint64_t lo = ReadCbufU32(gpu, stage_idx, cbuf_index, cbuf_offset);
    const uint64_t hi = ReadCbufU32(gpu, stage_idx, cbuf_index, cbuf_offset + 4u);
    return lo | (hi << 32);
}

VkRect2D ComputeMaxwellScissorRect(
    const ScissorState &s,
    uint32_t surface_clip_h,
    uint32_t window_origin_mode,
    uint32_t target_w,
    uint32_t target_h
) noexcept {
    VkRect2D sc{};
    if (!s.enable) {
        sc.offset = {0, 0};
        sc.extent = {target_w, target_h};
        return sc;
    }
    const int32_t clip_h = static_cast<int32_t>(surface_clip_h ? surface_clip_h : target_h);
    const bool lower_left = (window_origin_mode != 0u);
    const int32_t raw_min_x = static_cast<int32_t>(s.min_x);
    const int32_t raw_max_x = static_cast<int32_t>(s.max_x);
    int32_t raw_min_y = lower_left
                            ? (clip_h - static_cast<int32_t>(s.max_y))
                            : static_cast<int32_t>(s.min_y);
    int32_t raw_max_y = lower_left
                            ? (clip_h - static_cast<int32_t>(s.min_y))
                            : static_cast<int32_t>(s.max_y);
    raw_min_y = std::max<int32_t>(raw_min_y, 0);
    raw_max_y = std::max<int32_t>(raw_max_y, 0);

    const int32_t tw = static_cast<int32_t>(target_w);
    const int32_t th = static_cast<int32_t>(target_h);
    const int32_t sx = std::clamp(raw_min_x, 0, tw);
    const int32_t ex = std::clamp(raw_max_x, 0, tw);
    const int32_t sy = std::clamp(raw_min_y, 0, th);
    const int32_t ey = std::clamp(raw_max_y, 0, th);
    if (ex > sx && ey > sy) {
        sc.offset = {sx, sy};
        sc.extent = {static_cast<uint32_t>(ex - sx), static_cast<uint32_t>(ey - sy)};
    } else {
        sc.offset = {0, 0};
        sc.extent = {0u, 0u};
    }
    return sc;
}

void TracePostTonemapRtSample(EdenVkMaxwellGpu *gpu, CachedRenderTarget &rt, uint32_t w, uint32_t h);

bool EvaluateRenderEnable(const EdenVkMaxwellGpu *gpu) noexcept {
    if (!gpu) {
        return true;
    }
    switch (gpu->render_enable_override) {
    case 1u: /* AlwaysRender */
        return true;
    case 2u: /* NeverRender */
        return false;
    case 0u: /* UseRenderEnable */
    default:
        break;
    }
    switch (gpu->render_enable_mode) {
    case 0u: /* False */
        return false;
    case 1u: /* True */
        return true;
    case 2u: /* Conditional */
    case 3u: /* IfEqual */
    case 4u: /* IfNotEqual */ {
        if (gpu->render_enable_addr == 0ULL) {
            return true;
        }
        uint32_t cmp[6]{}; /* Maxwell ReportSemaphore::Compare is 24 bytes */
        if (!CopyFromGpuVa(gpu, gpu->render_enable_addr, cmp, sizeof(cmp))) {
            return true;
        }
        const uint32_t initial_seq = cmp[0];
        const uint32_t initial_mode = cmp[1];
        const uint32_t current_seq = cmp[4];
        const uint32_t current_mode = cmp[5];
        if (gpu->render_enable_mode == 2u) {
            return initial_seq != 0u && initial_mode != 0u;
        }
        if (gpu->render_enable_mode == 3u) {
            return initial_seq == current_seq && initial_mode == current_mode;
        }
        return initial_seq != current_seq || initial_mode != current_mode;
    }
    default:
        return true;
    }
}

bool FlushPendingDraws(EdenVkMaxwellGpu *gpu) {
    if (!gpu || !gpu->batch_open) {
        return true;
    }
    if (!gpu->vk_ctx || !gpu->vk_ctx->device || !gpu->vk_ctx->graphics_queue) {
        gpu->batch_open = false;
        gpu->batch_rp_open = false;
        gpu->batch_draw_count = 0u;
        gpu->batch_written_rt_addrs.clear();
        gpu->vb_cursor = 0u;
        gpu->ib_cursor = 0u;
        gpu->ubo_cursor = kUboSlotSize;
        gpu->ssbo_cursor = kSsboSlotSize;
        gpu->batch_desc_gen++;
        gpu->batch_desc_arena.clear();
        gpu->batch_bound_pipe = VK_NULL_HANDLE;
        gpu->batch_vp_valid = false;
        gpu->batch_sc_valid = false;
        gpu->batch_bound_ib = VK_NULL_HANDLE;
        InvalidateBatchRingCaches(gpu);
        return false;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);

    if (gpu->batch_rp_open) {
        vkCmdEndRenderPass(gpu->draw_cmd_buf);
        gpu->batch_rp_open = false;
    }
    const bool end_ok = (vkEndCommandBuffer(gpu->draw_cmd_buf) == VK_SUCCESS);

    if (gpu->allocator) {
        if (gpu->vb_alloc && gpu->vb_cursor > 0u && gpu->vb_cap > 0u) {
            const VkDeviceSize flush_sz = std::min<VkDeviceSize>(gpu->vb_cursor, gpu->vb_cap);
            if (flush_sz > 0u) {
                vmaFlushAllocation(gpu->allocator, gpu->vb_alloc, 0u, flush_sz);
            }
        }
        if (gpu->ib_alloc && gpu->ib_cursor > 0u && gpu->ib_cap > 0u) {
            const VkDeviceSize flush_sz = std::min<VkDeviceSize>(gpu->ib_cursor, gpu->ib_cap);
            if (flush_sz > 0u) {
                vmaFlushAllocation(gpu->allocator, gpu->ib_alloc, 0u, flush_sz);
            }
        }
        if (gpu->ubo_alloc && gpu->ubo_cursor > kUboSlotSize && gpu->ubo_cap > kUboSlotSize) {
            const VkDeviceSize flush_sz = std::min<VkDeviceSize>(
                gpu->ubo_cursor - kUboSlotSize, gpu->ubo_cap - kUboSlotSize);
            if (flush_sz > 0u) {
                vmaFlushAllocation(gpu->allocator, gpu->ubo_alloc, kUboSlotSize, flush_sz);
            }
        }
        if (gpu->ssbo_alloc && gpu->ssbo_cursor > kSsboSlotSize && gpu->ssbo_cap > kSsboSlotSize) {
            const VkDeviceSize flush_sz = std::min<VkDeviceSize>(
                gpu->ssbo_cursor - kSsboSlotSize, gpu->ssbo_cap - kSsboSlotSize);
            if (flush_sz > 0u) {
                vmaFlushAllocation(gpu->allocator, gpu->ssbo_alloc, kSsboSlotSize, flush_sz);
            }
        }
    }

    bool sub_ok = false;
    if (end_ok) {
        const bool perf_3d = GpuTraceEnabled() && (gpu->trace.first_3d_present != 0ULL);
        std::chrono::steady_clock::time_point tp_sub_start{};
        if (perf_3d) {
            tp_sub_start = std::chrono::steady_clock::now();
        }
        const uint32_t cur_idx = gpu->batch_ring_idx;
        auto &cur_slot = gpu->batch_ring[cur_idx];
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &gpu->draw_cmd_buf;
        sub_ok = (cur_slot.fence != VK_NULL_HANDLE) &&
                 (vkQueueSubmit(queue, 1u, &si, cur_slot.fence) == VK_SUCCESS);
        if (sub_ok) {
            cur_slot.in_flight = true;
            SaveBatchSlot(gpu, cur_idx);
            const uint32_t next_idx = (cur_idx + 1u) % EdenVkMaxwellGpu::kBatchRingSize;
            gpu->batch_ring_idx = next_idx;
            LoadBatchSlot(gpu, next_idx);
            if (!WaitForBatchSlot(gpu, next_idx)) {
                sub_ok = false;
            }
        }
        if (perf_3d) {
            gpu->trace.frame_flushes++;
            const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - tp_sub_start).count();
            if (dt > 0) {
                gpu->trace.frame_ns_sub += static_cast<uint64_t>(dt);
            }
        }
    }
    if (!sub_ok && GpuTraceEnabled()) {
        gpu->trace.rp_submit_err++;
    }

    if (gpu->batch_desc_pool) {
        (void)vkResetDescriptorPool(dev, gpu->batch_desc_pool, 0u);
    }

    gpu->batch_open = false;
    gpu->batch_rp_open = false;
    gpu->batch_draw_count = 0u;
    gpu->batch_written_rt_addrs.clear();
    gpu->vb_cursor = 0u;
    gpu->ib_cursor = 0u;
    gpu->ubo_cursor = kUboSlotSize;
    gpu->ssbo_cursor = kSsboSlotSize;
    gpu->batch_desc_gen++;
    gpu->batch_desc_arena.clear();
    gpu->batch_bound_pipe = VK_NULL_HANDLE;
    gpu->batch_vp_valid = false;
    gpu->batch_sc_valid = false;
    gpu->batch_bound_ib = VK_NULL_HANDLE;
    InvalidateBatchRingCaches(gpu);
    return sub_ok;
}

uint32_t ResolveLogicalRtWidth(const EdenVkMaxwellGpu *gpu, uint32_t raw_w, bool depth_only) noexcept {
    if (!gpu || raw_w == 0u) {
        return raw_w;
    }
    if (depth_only) {
        return ResolveLogicalDepthWidth(gpu, raw_w);
    }
    uint32_t first_slot = 0u;
    const uint32_t rt_ctrl_cnt = std::min(gpu->rt_control & 0xFu, kMaxMrtCount);
    for (uint32_t i = 0u; i < rt_ctrl_cnt; i++) {
        uint32_t slot_fmt = gpu->rts[i].format;
        if (i == 0u && slot_fmt == 0u) {
            slot_fmt = gpu->rt_format;
        }
        if (slot_fmt != 0u) {
            first_slot = i;
            break;
        }
    }
    uint32_t fmt = gpu->rts[first_slot].format;
    if (first_slot == 0u && fmt == 0u) {
        fmt = gpu->rt_format;
    }
    const uint32_t bpp = MaxwellRtFormatBpp(fmt);
    const bool is_pitch = (gpu->rts[first_slot].tile_mode & 0x1000u) != 0u;

    uint32_t vp_end_x = 0u;
    if (gpu->viewport_scale_offset_enabled && gpu->viewports[0].written) {
        const float vp_end_f = gpu->viewports[0].translate_x + std::fabs(gpu->viewports[0].scale_x);
        vp_end_x = (vp_end_f >= 1.0f && vp_end_f <= 16384.0f)
                       ? static_cast<uint32_t>(std::lround(vp_end_f))
                       : 0u;
    }

    if (is_pitch) {
        const uint32_t max_px = std::max(1u, raw_w / bpp);
        if (gpu->surface_clip_w > 0u && gpu->surface_clip_x + gpu->surface_clip_w <= max_px) {
            return gpu->surface_clip_x + gpu->surface_clip_w;
        }
        if (vp_end_x > 0u && vp_end_x <= max_px) {
            return vp_end_x;
        }
        return max_px;
    }

    const uint32_t gob_w = std::max(1u, 64u / bpp);
    if ((raw_w % gob_w) == 0u) {
        if (gpu->surface_clip_x == 0u && gpu->surface_clip_w > 0u &&
            gpu->surface_clip_w < raw_w && (raw_w - gpu->surface_clip_w) < gob_w) {
            return gpu->surface_clip_w;
        }
        if (raw_w <= 64u && vp_end_x > 0u && vp_end_x < raw_w && (raw_w - vp_end_x) < gob_w) {
            return vp_end_x;
        }
    }
    return raw_w;
}

int ExecuteRenderPass(EdenVkMaxwellGpu *gpu, bool with_draw, bool indexed) {
    if (!gpu) {
        return -1;
    }
    if (GpuTraceEnabled()) {
        gpu->trace.rp_calls++;
    }
    const bool perf_3d = GpuTraceEnabled() && (gpu->trace.first_3d_present != 0ULL);
    using SteadyClock = std::chrono::steady_clock;
    auto add_elapsed_ns = [](uint64_t &acc, SteadyClock::time_point start) noexcept {
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
            SteadyClock::now() - start).count();
        if (dt > 0) {
            acc += static_cast<uint64_t>(dt);
        }
    };
    const uint32_t rt_ctrl_cnt = std::min(gpu->rt_control & 0xFu, kMaxMrtCount);
    int first_active_slot = -1;
    for (uint32_t i = 0u; i < rt_ctrl_cnt; i++) {
        uint32_t slot_fmt = gpu->rts[i].format;
        if (i == 0u && slot_fmt == 0u) {
            slot_fmt = gpu->rt_format;
        }
        if (slot_fmt != 0u) {
            first_active_slot = static_cast<int>(i);
            break;
        }
    }
    const bool depth_only = (gpu->depth_addr != 0u) && (first_active_slot < 0);
    const uint32_t mrt_count = depth_only ? 1u : ComputeActiveMrtCount(gpu);
    uint32_t target_w = depth_only ? gpu->depth_width : gpu->rt_width;
    uint32_t target_h = depth_only ? gpu->depth_height : gpu->rt_height;
    if (!depth_only && first_active_slot >= 0) {
        const auto &first_rt = gpu->rts[first_active_slot];
        if (first_rt.width > 0u && first_rt.height > 0u) {
            target_w = first_rt.width;
            target_h = first_rt.height;
        }
    }
    if (target_w == 0u || target_h == 0u) {
        target_w = depth_only ? gpu->rt_width : gpu->depth_width;
        target_h = depth_only ? gpu->rt_height : gpu->depth_height;
    }
    if (target_w == 0u || target_h == 0u) {
        if (with_draw && gpu->depth_addr != 0u) {
            target_w = 1280u;
            target_h = 720u;
        } else {
            if (GpuTraceEnabled()) {
                gpu->trace.rp_skip_zero_dim++;
                if (gpu->trace.logged_rp_zero_dim < 3u) {
                    gpu->trace.logged_rp_zero_dim++;
                    uint64_t z_vs = 0ULL, z_fs = 0ULL;
                    ResolveTraceStageVas(gpu, z_vs, z_fs);
                    LogRenderPassDetail(gpu, "zero_dim", gpu->trace.logged_rp_zero_dim,
                                        target_w, target_h, z_vs, z_fs);
                }
            }
            return 0;
        }
    }

    /* Step 1: Ensure RT, resolve pipeline, scan IB/VB sizes, and resolve ALL textures FIRST */
    target_w = ResolveLogicalRtWidth(gpu, target_w, depth_only);
    if (!EnsureRenderTarget(gpu, target_w, target_h, mrt_count, depth_only)) {
        if (GpuTraceEnabled()) {
            gpu->trace.rp_skip_ensure_rt++;
        }
        return 0;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);

    const CachedPipeline *pipe = nullptr;
    VkIndexType vk_index_type = VK_INDEX_TYPE_UINT16;
    auto &ib_u8 = gpu->scratch_ib_u8;
    auto &ib_scatter_tmp = gpu->scratch_ib_scatter;
    ib_u8.clear();
    ib_scatter_tmp.clear();
    const uint8_t *ib_src_ptr = nullptr;
    uint64_t ib_write_bytes = 0ULL;
    uint64_t slice_src_va = 0ULL;
    uint64_t slice_bytes = 0ULL;
    BatchIbKey ib_key{};
    bool ib_cached_hit = false;
    bool ib_zc_hit = false;
    VkBuffer ib_zc_buf = VK_NULL_HANDLE;
    VkDeviceSize ib_zc_off = 0u;
    VkBuffer bound_ib_buf = gpu->ib_buf;
    const uint64_t start_ring_gen = gpu->batch_ring_gen;
    VkDeviceSize ib_cached_off = 0u;
    std::array<VkDeviceSize, kMaxVertexStreams> vb_cached_off{};
    std::array<VkBuffer, kMaxVertexStreams> vb_zc_bufs{};
    std::array<VkDeviceSize, kMaxVertexStreams> vb_zc_offs{};
    uint32_t vb_zc_mask = 0u;
    uint32_t vb_hit_mask = 0u;
    uint32_t vb_had_entry_mask = 0u;
    bool ib_scanned_max = false;
    uint32_t max_idx = 0u;
    uint64_t total_vb_bytes = 0ULL;
    uint64_t raw_total_vb_bytes = 0ULL;
    std::array<uint64_t, kMaxVertexStreams> stream_raw_sizes{};
    std::array<uint64_t, kMaxVertexStreams> stream_copy_sizes{};
    uint32_t active_streams = 0u;
    auto &resolved_texs = gpu->scratch_resolved_texs;
    resolved_texs.clear();

    std::array<VkBuffer, kMaxVertexStreams> bound_vbs{};
    std::array<VkDeviceSize, kMaxVertexStreams> bound_vb_offsets{};
    uint32_t num_bound_vbs = 0u;
    uint64_t vs_va = 0u, fs_va = 0u;
    uint32_t first_tex_handle = 0u;
    bool has_first_tex_handle = false;
    uint64_t first_tex_va = 0ULL;
    int first_tex_rt_hit = 0;
    const uint32_t first_inst = gpu->base_instance + gpu->draw_instance_offset;
    bool draw_skip_recorded = false;
    bool do_draw = with_draw;

    if (do_draw) {
        do {
            if (!EvaluateRenderEnable(gpu)) {
                if (GpuTraceEnabled()) {
                    gpu->trace.render_enable_skipped++;
                    uint64_t r_vs = 0ULL, r_fs = 0ULL;
                    if (gpu->trace.present_calls == 1499ULL && gpu->trace.logged_f1500_lines < 150u) {
                        gpu->trace.logged_f1500_lines++;
                        ResolveTraceStageVas(gpu, r_vs, r_fs);
                        const uint32_t fmt0 = gpu->rts[0].format ? gpu->rts[0].format : gpu->rt_format;
                        std::fprintf(
                            stderr,
                            "[GPU_TRACE] f1500_draw rt0=0x%llx fmt=0x%x dim=%ux%u mrt=%u "
                            "vs=0x%llx fs=0x%llx vp=(0,0,0x0) sc=(0,0,0x0) blend=%d cm0=0x%x "
                            "vcnt=%u icnt=%u ren=0 clear_c=%d z_en=%d vso=%d\n",
                            static_cast<unsigned long long>(gpu->rt_addr),
                            fmt0,
                            target_w,
                            target_h,
                            mrt_count,
                            static_cast<unsigned long long>(r_vs),
                            static_cast<unsigned long long>(r_fs),
                            gpu->blend_enable[0] ? 1 : 0,
                            gpu->color_mask[0],
                            gpu->vertex_count,
                            gpu->index_count,
                            gpu->clear_color_pending ? 1 : 0,
                            gpu->depth_test_enable ? 1 : 0,
                            gpu->viewport_scale_offset_enabled ? 1 : 0
                        );
                        std::fflush(stderr);
                    }
                    if (IsCreamTraceCollectFrame(gpu)) {
                        ResolveTraceStageVas(gpu, r_vs, r_fs);
                        const VkViewport zero_vp{};
                        RecordCreamPass(gpu, target_w, target_h, mrt_count,
                                        r_vs, r_fs, zero_vp, 0, 0ULL, 0);
                    }
                }
                draw_skip_recorded = true;
                do_draw = false;
                break;
            }
            if (gpu->instance_count == 0u) {
                if (GpuTraceEnabled()) {
                    gpu->trace.rp_skip_inst0++;
                }
                draw_skip_recorded = true;
                do_draw = false;
                break;
            }
            bool has_vs = false, has_fs = false;
            for (const auto &st : gpu->stages) {
                if (!st.enabled) continue;
                if (gpu->shader_region > UINT64_MAX - st.offset) {
                    has_vs = false;
                    break;
                }
                if (st.type == 1u) {
                    vs_va = gpu->shader_region + st.offset;
                    has_vs = true;
                } else if (st.type == 5u) {
                    fs_va = gpu->shader_region + st.offset;
                    has_fs = true;
                }
            }
            if (!has_fs) {
                fs_va = 0u; /* Depth-only pass */
            }
            if (GpuTraceEnabled()) {
                gpu->trace.last_vs_va = has_vs ? vs_va : 0ULL;
                gpu->trace.last_fs_va = fs_va;
            }
            if (!has_vs) {
                if (GpuTraceEnabled()) {
                    gpu->trace.rp_skip_no_vs++;
                    if (gpu->trace.logged_rp_no_vs < 3u) {
                        gpu->trace.logged_rp_no_vs++;
                        LogRenderPassDetail(gpu, "no_vs", gpu->trace.logged_rp_no_vs,
                                            target_w, target_h, 0ULL, fs_va);
                    }
                }
                draw_skip_recorded = true;
                do_draw = false;
                break;
            }

            if (indexed) {
                if (gpu->index_count == 0u) {
                    if (GpuTraceEnabled()) {
                        gpu->trace.rp_skip_ib_zero++;
                    }
                    draw_skip_recorded = true;
                    do_draw = false;
                    break;
                }
                size_t elem_sz = 0;
                if (gpu->index_format == 0u) {
                    vk_index_type = VK_INDEX_TYPE_UINT16;
                    elem_sz = 1u;
                } else if (gpu->index_format == 1u) {
                    vk_index_type = VK_INDEX_TYPE_UINT16;
                    elem_sz = 2u;
                } else if (gpu->index_format == 2u) {
                    vk_index_type = VK_INDEX_TYPE_UINT32;
                    elem_sz = 4u;
                } else {
                    if (GpuTraceEnabled()) {
                        gpu->trace.rp_skip_ib_fmt++;
                    }
                    draw_skip_recorded = true;
                    do_draw = false;
                    break;
                }
                const uint64_t total_idx = static_cast<uint64_t>(gpu->index_first) + gpu->index_count;
                const uint64_t first_byte_off = static_cast<uint64_t>(gpu->index_first) * elem_sz;
                slice_bytes = static_cast<uint64_t>(gpu->index_count) * elem_sz;
                if (gpu->index_addr == 0u || total_idx > UINT64_MAX / elem_sz ||
                    gpu->index_addr > UINT64_MAX - first_byte_off) {
                    if (GpuTraceEnabled()) {
                        gpu->trace.rp_skip_ib_copy++;
                    }
                    draw_skip_recorded = true;
                    do_draw = false;
                    break;
                }
                const uint64_t need_ib_bytes = total_idx * elem_sz;
                uint64_t limit_bytes = 0ULL;
                if (gpu->index_limit == 0u) {
                    limit_bytes = need_ib_bytes;
                } else if (gpu->index_limit >= gpu->index_addr) {
                    const uint64_t diff = gpu->index_limit - gpu->index_addr;
                    limit_bytes = (diff < UINT64_MAX) ? (diff + 1ULL) : UINT64_MAX;
                } else {
                    limit_bytes = gpu->index_limit;
                }
                slice_src_va = gpu->index_addr + first_byte_off;
                if (limit_bytes < need_ib_bytes) {
                    if (GpuTraceEnabled()) {
                        gpu->trace.rp_skip_ib_copy++;
                    }
                    draw_skip_recorded = true;
                    do_draw = false;
                    break;
                }
                ib_write_bytes = (gpu->index_format == 0u)
                                     ? (static_cast<uint64_t>(gpu->index_count) * 2ULL)
                                     : slice_bytes;
                ib_key = {slice_src_va, slice_bytes, gpu->index_format};
            } else if (gpu->vertex_count == 0u) {
                if (GpuTraceEnabled()) {
                    gpu->trace.rp_skip_vb_zero++;
                }
                draw_skip_recorded = true;
                do_draw = false;
                break;
            }

            std::array<VkFormat, kMaxMrtCount> active_color_fmts{};
            active_color_fmts.fill(VK_FORMAT_R8G8B8A8_UNORM);
            VkFormat active_depth_fmt = VK_FORMAT_D32_SFLOAT;
            CachedRenderTarget *pipe_rt_ptr = gpu->active_rt_ptr;
            if (!pipe_rt_ptr) {
                if (auto rt_it = gpu->rt_cache.find(gpu->active_rt_key); rt_it != gpu->rt_cache.end()) {
                    pipe_rt_ptr = &rt_it->second;
                }
            }
            if (pipe_rt_ptr) {
                active_color_fmts = pipe_rt_ptr->color_vk_formats;
                active_depth_fmt = pipe_rt_ptr->depth_vk_format;
            }
            SteadyClock::time_point tp_pipe_start{};
            if (perf_3d) {
                tp_pipe_start = SteadyClock::now();
            }
            pipe = GetOrCompileGraphicsPipeline(
                gpu, vs_va, fs_va, MapMaxwellTopology(gpu->draw_topology), mrt_count,
                active_color_fmts.data(), active_depth_fmt
            );
            if (perf_3d) {
                add_elapsed_ns(gpu->trace.frame_ns_pipe, tp_pipe_start);
            }
            if (!pipe) {
                if (GpuTraceEnabled()) {
                    gpu->trace.rp_skip_pipe_null++;
                    if (gpu->trace.logged_rp_pipe_null < 3u) {
                        gpu->trace.logged_rp_pipe_null++;
                        LogRenderPassDetail(gpu, "pipe_null", gpu->trace.logged_rp_pipe_null,
                                            target_w, target_h, vs_va, fs_va);
                    }
                }
                draw_skip_recorded = true;
                do_draw = false;
                break;
            }

            SteadyClock::time_point tp_vb_start{};
            if (perf_3d) {
                tp_vb_start = SteadyClock::now();
            }
            bool need_non_instanced_vb = false;
            for (uint32_t s = 0u; s < kMaxVertexStreams; s++) {
                if ((pipe->used_vb_stream_mask & (1u << s)) == 0u) {
                    continue;
                }
                const auto &vs = gpu->vbs[s];
                if (vs.stride > 0u && vs.addr != 0u && !vs.is_instanced) {
                    need_non_instanced_vb = true;
                    break;
                }
            }

            uint64_t max_vert_needed = 0;
            if (indexed) {
                auto scan_max_idx = [](const uint8_t *ptr, uint32_t count, uint32_t fmt) noexcept -> uint32_t {
                    uint32_t m = 0u;
                    if (fmt == 0u) {
                        for (uint32_t k = 0u; k < count; k++) {
                            if (ptr[k] > m) m = ptr[k];
                        }
                    } else if (fmt == 1u) {
                        if ((reinterpret_cast<uintptr_t>(ptr) & 1u) == 0u) {
                            const uint16_t *p16 = reinterpret_cast<const uint16_t *>(ptr);
                            for (uint32_t k = 0u; k < count; k++) {
                                if (p16[k] > m) m = p16[k];
                            }
                        } else {
                            for (uint32_t k = 0u; k < count; k++) {
                                uint16_t idx_val = 0u;
                                std::memcpy(&idx_val, ptr + static_cast<size_t>(k) * sizeof(uint16_t),
                                            sizeof(uint16_t));
                                if (idx_val > m) m = idx_val;
                            }
                        }
                    } else {
                        if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
                            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(ptr);
                            for (uint32_t k = 0u; k < count; k++) {
                                if (p32[k] > m) m = p32[k];
                            }
                        } else {
                            for (uint32_t k = 0u; k < count; k++) {
                                uint32_t idx_val = 0u;
                                std::memcpy(&idx_val, ptr + static_cast<size_t>(k) * sizeof(uint32_t),
                                            sizeof(uint32_t));
                                if (idx_val > m) m = idx_val;
                            }
                        }
                    }
                    return m;
                };
                auto read_guest_ib = [&]() -> bool {
                    if (gpu->index_format == 0u) {
                        ib_u8.resize(gpu->index_count);
                        return CopyFromGpuVa(gpu, slice_src_va, ib_u8.data(), slice_bytes);
                    }
                    uint64_t guest_va = 0ULL;
                    if (ResolveGpuVa(gpu, slice_src_va, slice_bytes, guest_va)) {
                        ib_src_ptr = gpu->guest_base + guest_va;
                        return true;
                    }
                    if (gpu->gmmu_fn) {
                        ib_scatter_tmp.resize(static_cast<size_t>(slice_bytes));
                        if (CopyFromGpuVa(gpu, slice_src_va, ib_scatter_tmp.data(), slice_bytes)) {
                            ib_src_ptr = ib_scatter_tmp.data();
                            return true;
                        }
                    }
                    return false;
                };

                bool ib_ok = true;
                if (gpu->index_format != 0u &&
                    TryBindHostZeroCopy(gpu, slice_src_va, ib_write_bytes, 4ULL, ib_zc_buf, ib_zc_off)) {
                    ib_zc_hit = true;
                    ib_cached_hit = true;
                    if (need_non_instanced_vb) {
                        if (!read_guest_ib()) {
                            ib_ok = false;
                        } else {
                            const uint8_t *scan_ptr = ib_src_ptr;
                            max_idx = scan_max_idx(scan_ptr, gpu->index_count, gpu->index_format);
                            ib_scanned_max = true;
                        }
                    }
                } else if (auto ibit = gpu->batch_ib_cache.find(ib_key); ibit != gpu->batch_ib_cache.end()) {
                    ib_cached_hit = true;
                    ib_cached_off = ibit->second.ib_off;
                    if (need_non_instanced_vb) {
                        if (ibit->second.has_max_idx) {
                            max_idx = ibit->second.max_idx;
                            ib_scanned_max = true;
                        } else if (!read_guest_ib()) {
                            ib_ok = false;
                        } else {
                            const uint8_t *scan_ptr = (gpu->index_format == 0u) ? ib_u8.data() : ib_src_ptr;
                            max_idx = scan_max_idx(scan_ptr, gpu->index_count, gpu->index_format);
                            ib_scanned_max = true;
                            ibit->second.max_idx = max_idx;
                            ibit->second.has_max_idx = true;
                        }
                    }
                } else {
                    if (!read_guest_ib()) {
                        ib_ok = false;
                    } else if (need_non_instanced_vb) {
                        const uint8_t *scan_ptr = (gpu->index_format == 0u) ? ib_u8.data() : ib_src_ptr;
                        max_idx = scan_max_idx(scan_ptr, gpu->index_count, gpu->index_format);
                        ib_scanned_max = true;
                    }
                }
                if (!ib_ok) {
                    if (perf_3d) {
                        add_elapsed_ns(gpu->trace.frame_ns_vb, tp_vb_start);
                    }
                    if (GpuTraceEnabled()) {
                        gpu->trace.rp_skip_ib_copy++;
                    }
                    draw_skip_recorded = true;
                    do_draw = false;
                    break;
                }
                if (need_non_instanced_vb) {
                    const int64_t biased = static_cast<int64_t>(max_idx) + static_cast<int64_t>(gpu->vb_element_base);
                    max_vert_needed = static_cast<uint64_t>(std::max<int64_t>(0, biased)) + 1ULL;
                }
            } else {
                max_vert_needed = static_cast<uint64_t>(gpu->vertex_first) + gpu->vertex_count;
            }

            /* Compute active vertex stream sizes (only streams in pipe->used_vb_stream_mask) */
            const uint64_t inst_cnt = std::max<uint64_t>(1u, gpu->instance_count);
            bool vb_ok = true;
            for (uint32_t s = 0; s < kMaxVertexStreams; s++) {
                if ((pipe->used_vb_stream_mask & (1u << s)) == 0u) {
                    continue;
                }
                const auto &vs = gpu->vbs[s];
                if (vs.stride == 0u || vs.addr == 0u) {
                    continue;
                }
                const uint32_t eff_div = vs.divisor ? vs.divisor : 1u;
                const uint64_t elem_needed = vs.is_instanced
                                                 ? (static_cast<uint64_t>(first_inst) +
                                                    (inst_cnt + eff_div - 1ULL) / eff_div)
                                                 : max_vert_needed;
                if (vs.stride > UINT64_MAX / std::max<uint64_t>(1ULL, elem_needed)) {
                    vb_ok = false;
                    break;
                }
                const uint64_t need = std::max<uint64_t>(1ULL, elem_needed) * vs.stride;
                uint64_t limit_sz = 0;
                if (vs.limit_addr >= vs.addr && vs.limit_addr != 0u) {
                    limit_sz = vs.limit_addr - vs.addr + 1ULL;
                }
                const uint64_t raw_sbytes = need;
                stream_raw_sizes[s] = raw_sbytes;
                raw_total_vb_bytes = ((raw_total_vb_bytes + 15ULL) & ~15ULL) + raw_sbytes;

                uint64_t copy_sbytes = raw_sbytes;
                VkBuffer zc_vb = VK_NULL_HANDLE;
                VkDeviceSize zc_vb_off = 0u;
                if (TryBindHostZeroCopy(gpu, vs.addr, raw_sbytes, 4ULL, zc_vb, zc_vb_off)) {
                    copy_sbytes = 0ULL;
                    vb_zc_bufs[s] = zc_vb;
                    vb_zc_offs[s] = zc_vb_off;
                    vb_zc_mask |= (1u << s);
                } else if (auto vbit = gpu->batch_vb_cache.find(vs.addr); vbit != gpu->batch_vb_cache.end()) {
                    vb_had_entry_mask |= (1u << s);
                    if (vbit->second.copied_bytes >= raw_sbytes) {
                        copy_sbytes = 0ULL;
                        vb_cached_off[s] = vbit->second.vb_off;
                        vb_hit_mask |= (1u << s);
                    } else {
                        uint64_t grow_sz = std::max<uint64_t>(raw_sbytes, vbit->second.copied_bytes * 2ULL);
                        if (limit_sz != 0u) {
                            grow_sz = std::max<uint64_t>(raw_sbytes, std::min<uint64_t>(limit_sz, grow_sz));
                        }
                        if (grow_sz > raw_sbytes) {
                            uint64_t dummy = 0ULL;
                            if (!ResolveGpuVa(gpu, vs.addr, grow_sz, dummy)) {
                                grow_sz = raw_sbytes;
                            }
                        }
                        copy_sbytes = grow_sz;
                    }
                }
                stream_copy_sizes[s] = copy_sbytes;
                if (copy_sbytes > 0ULL) {
                    total_vb_bytes = ((total_vb_bytes + 15ULL) & ~15ULL) + copy_sbytes;
                }
                active_streams = s + 1u;
            }
            if (perf_3d) {
                add_elapsed_ns(gpu->trace.frame_ns_vb, tp_vb_start);
            }
            if (!vb_ok) {
                if (GpuTraceEnabled()) {
                    gpu->trace.rp_skip_vb_copy++;
                }
                draw_skip_recorded = true;
                do_draw = false;
                break;
            }

            /* Resolve ALL textures BEFORE allocating staging ring slices or descriptor set */
            if (pipe->desc_set && !pipe->tex_slots.empty()) {
                SteadyClock::time_point tp_tex_start{};
                if (perf_3d) {
                    tp_tex_start = SteadyClock::now();
                }
                size_t total_tex_entries = 0u;
                for (const auto &slot : pipe->tex_slots) {
                    total_tex_entries += slot.count;
                }
                resolved_texs.reserve(total_tex_entries);
                struct CachedTexCbufBase {
                    uint32_t stage_idx = 0u;
                    uint32_t cbuf_index = 0u;
                    const uint8_t *host_ptr = nullptr;
                    uint32_t size = 0u;
                    bool contiguous_ok = false;
                };
                std::array<CachedTexCbufBase, 8> tex_cbuf_bases{};
                uint32_t tex_cbuf_cnt = 0u;
                auto get_tex_cbuf_base = [&](uint32_t st, uint32_t ci) -> const CachedTexCbufBase * {
                    for (uint32_t i = 0u; i < tex_cbuf_cnt; i++) {
                        if (tex_cbuf_bases[i].stage_idx == st && tex_cbuf_bases[i].cbuf_index == ci) {
                            return &tex_cbuf_bases[i];
                        }
                    }
                    if (tex_cbuf_cnt >= tex_cbuf_bases.size()) {
                        return nullptr;
                    }
                    CachedTexCbufBase entry{};
                    entry.stage_idx = st;
                    entry.cbuf_index = ci;
                    if (st < gpu->cbufs.size() && ci < gpu->cbufs[st].size()) {
                        const auto &cb = gpu->cbufs[st][ci];
                        if (cb.enabled && cb.addr != 0u && cb.size > 0u) {
                            const uint64_t resolve_sz = std::min<uint64_t>(cb.size, kUboSlotSize);
                            entry.size = static_cast<uint32_t>(resolve_sz);
                            TexCbufResolved &cached_cb = gpu->tex_cbuf_cache[st][ci];
                            if (cached_cb.valid &&
                                cached_cb.addr == cb.addr &&
                                cached_cb.size == entry.size &&
                                cached_cb.dma_gen == gpu->dma_generation) {
                                entry.host_ptr = cached_cb.host_ptr;
                                entry.contiguous_ok = (entry.host_ptr != nullptr);
                            } else {
                                uint64_t guest_va = 0ULL;
                                if (ResolveGpuVa(gpu, cb.addr, resolve_sz, guest_va)) {
                                    entry.host_ptr = gpu->guest_base + guest_va;
                                    entry.contiguous_ok = true;
                                }
                                cached_cb.addr = cb.addr;
                                cached_cb.size = entry.size;
                                cached_cb.dma_gen = gpu->dma_generation;
                                cached_cb.host_ptr = entry.host_ptr;
                                cached_cb.valid = entry.contiguous_ok;
                            }
                        }
                    }
                    tex_cbuf_bases[tex_cbuf_cnt] = entry;
                    return &tex_cbuf_bases[tex_cbuf_cnt++];
                };
                bool tex_ok = true;
                for (const auto &slot : pipe->tex_slots) {
                    const CachedTexCbufBase *cb_base = get_tex_cbuf_base(slot.stage_idx, slot.cbuf_index);
                    for (uint32_t c = 0; c < slot.count; c++) {
                        const uint32_t off = slot.cbuf_offset + c * 4u;
                        uint32_t raw_handle = 0u;
                        if (cb_base && cb_base->contiguous_ok) {
                            if (static_cast<uint64_t>(off) + 4ULL <= cb_base->size) {
                                std::memcpy(&raw_handle, cb_base->host_ptr + off, sizeof(raw_handle));
                            }
                        } else {
                            raw_handle = ReadCbufU32(gpu, slot.stage_idx, slot.cbuf_index, off);
                        }
                        const bool capture_first_tex = !has_first_tex_handle;
                        if (capture_first_tex) {
                            first_tex_handle = raw_handle;
                            has_first_tex_handle = true;
                        }
                        const uint32_t tic_idx = raw_handle & 0xFFFFFu;
                        const uint32_t tsc_idx = gpu->sampler_binding_via_header ? tic_idx : ((raw_handle >> 20) & 0xFFFu);
                        uint64_t tex_va_tmp = 0ULL;
                        int tex_hit_tmp = 0;
                        const CachedTexture *tex = GetOrUploadTexture(
                            gpu, tic_idx, tsc_idx,
                            capture_first_tex ? &tex_va_tmp : nullptr,
                            capture_first_tex ? &tex_hit_tmp : nullptr
                        );
                        if (capture_first_tex) {
                            first_tex_va = tex_va_tmp;
                            first_tex_rt_hit = tex_hit_tmp;
                        }
                        if (tex) {
                            if (GpuTraceEnabled()) {
                                gpu->trace.tex_cache_hits++;
                            }
                        } else {
                            if (GpuTraceEnabled()) {
                                gpu->trace.tex_fallback_white++;
                            }
                            tex = GetOrCreateFallbackWhiteTexture(gpu);
                        }
                        if (!tex) {
                            tex_ok = false;
                            break;
                        }
                        resolved_texs.push_back({tex->sampler, tex->view});
                    }
                    if (!tex_ok) {
                        break;
                    }
                }
                if (perf_3d) {
                    add_elapsed_ns(gpu->trace.frame_ns_tex, tp_tex_start);
                }
                if (!tex_ok) {
                    if (GpuTraceEnabled()) {
                        gpu->trace.rp_skip_tex++;
                    }
                    draw_skip_recorded = true;
                    do_draw = false;
                    break;
                }
            }
        } while (false);
    }

    if (!do_draw && !gpu->clear_color_pending && !gpu->clear_depth_pending) {
        if (!draw_skip_recorded && GpuTraceEnabled()) {
            gpu->trace.rp_skip_nop++;
        }
        return 0;
    }

    /* Transition active RT / shared depth BEFORE allocating batch slices if initialized & layout differs */
    CachedRenderTarget *active_rt_ptr = gpu->active_rt_ptr;
    if (!active_rt_ptr) {
        if (auto rt_it = gpu->rt_cache.find(gpu->active_rt_key); rt_it != gpu->rt_cache.end()) {
            active_rt_ptr = &rt_it->second;
            gpu->active_rt_ptr = active_rt_ptr;
        }
    }
    CachedDepthTarget *active_dt =
        (active_rt_ptr && active_rt_ptr->shared_depth_key.addr != 0ULL)
            ? FindCachedDepthByKey(gpu, active_rt_ptr->shared_depth_key)
            : nullptr;
    bool shared_color_init = false;
    if (active_rt_ptr) {
        const uint32_t rt_mrt = std::clamp(active_rt_ptr->key.mrt_count, 1u, kMaxMrtCount);
        for (uint32_t i = 0u; i < rt_mrt; i++) {
            if (!active_rt_ptr->owns_color[i]) {
                if (CachedColorTarget *ct = FindCachedColorByKey(gpu, active_rt_ptr->color_keys[i])) {
                    if (ct->initialized) {
                        shared_color_init = true;
                        break;
                    }
                }
            }
        }
    }
    const bool color_init = active_rt_ptr && (active_rt_ptr->initialized || shared_color_init);
    const bool depth_init = active_dt ? active_dt->initialized : color_init;
    if (active_rt_ptr) {
        if (color_init) {
            (void)TransitionRtLayoutInline(gpu, *active_rt_ptr,
                                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                           VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        }
        if (active_dt) {
            if (depth_init && active_dt->layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                (void)TransitionDepthTargetLayoutInline(
                    gpu, *active_dt,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            }
        } else if (color_init &&
                   active_rt_ptr->depth_layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
            (void)TransitionRtDepthLayoutInline(
                gpu, *active_rt_ptr,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        }
    }

    /* Step 2: Compute 256-byte-aligned staging bytes needed for this draw */
    auto align256 = [](uint64_t x) noexcept -> VkDeviceSize {
        return static_cast<VkDeviceSize>((x + 255ULL) & ~255ULL);
    };
    VkDeviceSize need_ib = 0u;
    VkDeviceSize raw_need_ib = 0u;
    VkDeviceSize need_vb = 0u;
    VkDeviceSize raw_need_vb = 0u;
    VkDeviceSize need_ubo = 0u;
    VkDeviceSize raw_need_ubo = 0u;
    VkDeviceSize need_ssbo = 0u;
    std::array<ActiveBufSlice, kMaxUboSlots> ubo_plan{};
    std::array<uint32_t, kMaxUboSlots> ubo_owner{};
    std::array<VkBuffer, kMaxUboSlots> ubo_cached_buf{};
    ubo_cached_buf.fill(gpu->ubo_buf);
    std::array<VkDeviceSize, kMaxUboSlots> ubo_cached_off{};
    std::array<VkDeviceSize, kMaxUboSlots> ubo_cached_range{};
    ubo_cached_range.fill(kUboSlotSize);
    uint32_t ubo_zc_mask = 0u;
    uint32_t ubo_hit_mask = 0u;
    uint32_t ssbo_hit_mask = 0u;
    std::array<VkDeviceSize, 32> ssbo_cached_off{};
    std::array<VkDeviceSize, 32> ssbo_cached_range{};
    size_t ubo_cnt = 0u;
    auto &ssbo_plan = gpu->scratch_ssbo_plan;
    ssbo_plan.clear();

    if (do_draw) {
        if (indexed) {
            raw_need_ib = align256(ib_write_bytes);
            need_ib = ib_cached_hit ? 0u : raw_need_ib;
        }
        if (active_streams > 0u) {
            raw_need_vb = align256(std::max(raw_total_vb_bytes, total_vb_bytes));
            need_vb = (total_vb_bytes > 0ULL) ? align256(total_vb_bytes) : 0u;
        }
        if (pipe && pipe->desc_set) {
            SteadyClock::time_point tp_ubo_plan_start{};
            if (perf_3d) {
                tp_ubo_plan_start = SteadyClock::now();
            }
            ubo_cnt = std::min(pipe->ubo_slots.size(), ubo_plan.size());
            for (size_t s = 0; s < ubo_cnt; s++) {
                ubo_owner[s] = static_cast<uint32_t>(s);
                const auto &slot = pipe->ubo_slots[s];
                if (slot.stage_idx < gpu->cbufs.size() && slot.cbuf_slot < gpu->cbufs[slot.stage_idx].size()) {
                    const auto &cb = gpu->cbufs[slot.stage_idx][slot.cbuf_slot];
                    if (cb.enabled && cb.addr != 0u && cb.size > 0u) {
                        const uint64_t copy_sz = std::min<uint64_t>({
                            static_cast<uint64_t>(cb.size),
                            static_cast<uint64_t>(slot.used_size),
                            static_cast<uint64_t>(kUboSlotSize),
                        });
                        const VkDeviceSize slice_len =
                            std::min<VkDeviceSize>(kUboSlotSize, std::max<VkDeviceSize>(256ULL, align256(copy_sz)));
                        ubo_plan[s] = {cb.addr, copy_sz, slice_len};
                        for (size_t p = 0; p < s; p++) {
                            if (ubo_plan[p].slice_len > 0u && ubo_plan[p].src_va == cb.addr) {
                                ubo_owner[s] = static_cast<uint32_t>(p);
                                if (copy_sz > ubo_plan[p].copy_sz) {
                                    ubo_plan[p].copy_sz = copy_sz;
                                    ubo_plan[p].slice_len = std::max(ubo_plan[p].slice_len, slice_len);
                                }
                                break;
                            }
                        }
                    }
                }
            }
            for (size_t s = 0; s < ubo_cnt; s++) {
                if (ubo_plan[s].slice_len == 0u || ubo_owner[s] != s) {
                    continue;
                }
                raw_need_ubo += ubo_plan[s].slice_len;
                VkBuffer zc_ubo = VK_NULL_HANDLE;
                VkDeviceSize zc_ubo_off = 0u;
                if (s < 32u &&
                    TryBindHostZeroCopy(gpu, ubo_plan[s].src_va, ubo_plan[s].slice_len,
                                        gpu->min_ubo_align, zc_ubo, zc_ubo_off)) {
                    ubo_cached_buf[s] = zc_ubo;
                    ubo_cached_off[s] = zc_ubo_off;
                    ubo_cached_range[s] = ubo_plan[s].slice_len;
                    ubo_zc_mask |= (1u << s);
                    ubo_hit_mask |= (1u << s);
                    continue;
                }
                const auto ubit = gpu->batch_ubo_cache.find(ubo_plan[s].src_va);
                if (ubit == gpu->batch_ubo_cache.end() || ubit->second.copied_bytes < ubo_plan[s].copy_sz) {
                    need_ubo += ubo_plan[s].slice_len;
                } else {
                    ubo_cached_buf[s] = gpu->ubo_buf;
                    ubo_cached_off[s] = ubit->second.ubo_off;
                    ubo_cached_range[s] = ubit->second.slice_len;
                    if (s < 32u) ubo_hit_mask |= (1u << s);
                }
            }
            if (!pipe->ssbo_slots.empty()) {
                ssbo_plan.resize(pipe->ssbo_slots.size());
                for (size_t s = 0; s < pipe->ssbo_slots.size(); s++) {
                    const auto &slot = pipe->ssbo_slots[s];
                    const uint64_t ssbo_va = ReadCbufU64(gpu, slot.stage_idx, slot.cbuf_index, slot.cbuf_offset);
                    const uint64_t next_qword = ReadCbufU64(gpu, slot.stage_idx, slot.cbuf_index, slot.cbuf_offset + 8u);
                    const uint32_t ssbo_sz_lo = static_cast<uint32_t>(next_qword & 0xFFFFFFFFULL);
                    const uint32_t ssbo_sz_hi = static_cast<uint32_t>(next_qword >> 32);
                    const uint64_t req_sz = (ssbo_sz_hi == 0u && ssbo_sz_lo != 0u)
                                                ? std::min<uint64_t>(ssbo_sz_lo, kSsboSlotSize)
                                                : kSsboSlotSize;
                    if (ssbo_va != 0u) {
                        const uint64_t avail = ClampAvailableGpuBytes(gpu, ssbo_va, req_sz);
                        if (avail > 0u) {
                            const VkDeviceSize slice_len =
                                std::min<VkDeviceSize>(kSsboSlotSize, std::max<VkDeviceSize>(256ULL, align256(avail)));
                            ssbo_plan[s] = {ssbo_va, avail, slice_len};
                            if (!slot.is_written && s < 32u) {
                                if (auto sit = gpu->batch_ssbo_cache.find(ssbo_va);
                                    sit != gpu->batch_ssbo_cache.end() && sit->second.copied_bytes >= avail) {
                                    ssbo_cached_off[s] = sit->second.ubo_off;
                                    ssbo_cached_range[s] = sit->second.slice_len;
                                    ssbo_hit_mask |= (1u << s);
                                    continue;
                                }
                            }
                            need_ssbo += slice_len;
                        }
                    }
                }
            }
            if (perf_3d) {
                add_elapsed_ns(gpu->trace.frame_ns_ubo, tp_ubo_plan_start);
            }
        }
    }

    /* Step 3: Flush-before-alloc check and oversized single-draw growth */
    if (gpu->batch_open &&
        (gpu->batch_draw_count >= 4096u ||
         gpu->ib_cursor + need_ib > gpu->ib_cap ||
         gpu->vb_cursor + need_vb > gpu->vb_cap ||
         gpu->ubo_cursor + need_ubo > gpu->ubo_cap ||
         gpu->ssbo_cursor + need_ssbo > gpu->ssbo_cap)) {
        if (!FlushPendingDraws(gpu)) {
            return -1;
        }
    }
    if (raw_need_ib > gpu->ib_cap) {
        if (gpu->batch_open && !FlushPendingDraws(gpu)) {
            return -1;
        }
        InvalidateBatchRingCaches(gpu);
        if (!EnsureHostVisibleBuffer(gpu, gpu->ib_buf, gpu->ib_alloc, gpu->ib_info, gpu->ib_cap,
                                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT, raw_need_ib)) {
            if (GpuTraceEnabled()) {
                gpu->trace.rp_skip_ib_copy++;
            }
            return -1;
        }
    }
    if (raw_need_vb > gpu->vb_cap) {
        if (gpu->batch_open && !FlushPendingDraws(gpu)) {
            return -1;
        }
        InvalidateBatchRingCaches(gpu);
        if (!EnsureHostVisibleBuffer(gpu, gpu->vb_buf, gpu->vb_alloc, gpu->vb_info, gpu->vb_cap,
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, raw_need_vb)) {
            if (GpuTraceEnabled()) {
                gpu->trace.rp_skip_vb_copy++;
            }
            return -1;
        }
    }
    if (kUboSlotSize + raw_need_ubo > gpu->ubo_cap) {
        if (gpu->batch_open && !FlushPendingDraws(gpu)) {
            return -1;
        }
        InvalidateBatchRingCaches(gpu);
        if (!EnsureHostVisibleBuffer(gpu, gpu->ubo_buf, gpu->ubo_alloc, gpu->ubo_info, gpu->ubo_cap,
                                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, kUboSlotSize + raw_need_ubo)) {
            if (GpuTraceEnabled()) {
                gpu->trace.rp_submit_err++;
            }
            return -1;
        }
        gpu->ubo_cursor = kUboSlotSize;
    }
    if (kSsboSlotSize + need_ssbo > gpu->ssbo_cap) {
        if (gpu->batch_open && !FlushPendingDraws(gpu)) {
            return -1;
        }
        InvalidateBatchRingCaches(gpu);
        if (!EnsureHostVisibleBuffer(gpu, gpu->ssbo_buf, gpu->ssbo_alloc, gpu->ssbo_info, gpu->ssbo_cap,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                         VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                                         VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
                                     kSsboSlotSize + need_ssbo)) {
            if (GpuTraceEnabled()) {
                gpu->trace.rp_submit_err++;
            }
            return -1;
        }
        gpu->ssbo_cursor = kSsboSlotSize;
    }

    /* Step 4: Allocate (or reuse cached) VkDescriptorSet draw_ds BEFORE bumping staging cursors */
    VkDescriptorSet draw_ds = VK_NULL_HANDLE;
    bool draw_ds_cached = false;
    uint64_t desc_l1_hash = 0ULL;
    const bool desc_cache_eligible =
        do_draw && pipe && pipe->desc_set &&
        pipe->ssbo_slots.empty() && pipe->texbuf_slots.empty() &&
        pipe->imgbuf_slots.empty() && pipe->img_slots.empty() &&
        ubo_cnt == pipe->ubo_slots.size() &&
        resolved_texs.size() <= 128u;
    if (desc_cache_eligible && need_ubo == 0u) {
        uint64_t h = 14695981039346656037ULL;
        const uintptr_t dsl_val = reinterpret_cast<uintptr_t>(pipe->dsl);
        h = HashMix64(h, &dsl_val, sizeof(dsl_val));
        for (size_t s = 0; s < ubo_cnt; s++) {
            VkBuffer bbuf = gpu->ubo_buf;
            VkDeviceSize boff = 0u;
            VkDeviceSize brng = kUboSlotSize;
            if (ubo_plan[s].slice_len > 0u) {
                const uint32_t owner = ubo_owner[s];
                bbuf = ubo_cached_buf[owner];
                boff = ubo_cached_off[owner];
                brng = ubo_cached_range[owner];
            }
            const uintptr_t bptr = reinterpret_cast<uintptr_t>(bbuf);
            h = HashMix64(h, &bptr, sizeof(bptr));
            h = HashMix64(h, &boff, sizeof(boff));
            h = HashMix64(h, &brng, sizeof(brng));
        }
        if (!resolved_texs.empty()) {
            h = HashMix64(h, resolved_texs.data(), resolved_texs.size() * sizeof(ResolvedTexEntry));
        }
        desc_l1_hash = h;
        const BatchDescL1Entry &dl1 =
            gpu->batch_desc_l1[static_cast<uint32_t>(h) & EdenVkMaxwellGpu::kBatchDescL1Mask];
        const size_t want_words = ubo_cnt * 3u + resolved_texs.size() * 2u;
        if (dl1.gen == gpu->batch_desc_gen && dl1.dsl == pipe->dsl &&
            dl1.hash == h && dl1.ubo_cnt == ubo_cnt &&
            dl1.tex_cnt == resolved_texs.size() &&
            static_cast<size_t>(dl1.arena_off) + want_words <= gpu->batch_desc_arena.size()) {
            const uint64_t *aw = gpu->batch_desc_arena.data() + dl1.arena_off;
            bool match = true;
            size_t wi = 0u;
            for (size_t s = 0; s < ubo_cnt; s++) {
                VkBuffer bbuf = gpu->ubo_buf;
                VkDeviceSize boff = 0u;
                VkDeviceSize brng = kUboSlotSize;
                if (ubo_plan[s].slice_len > 0u) {
                    const uint32_t owner = ubo_owner[s];
                    bbuf = ubo_cached_buf[owner];
                    boff = ubo_cached_off[owner];
                    brng = ubo_cached_range[owner];
                }
                if (aw[wi++] != reinterpret_cast<uintptr_t>(bbuf) ||
                    aw[wi++] != static_cast<uint64_t>(boff) ||
                    aw[wi++] != static_cast<uint64_t>(brng)) {
                    match = false;
                    break;
                }
            }
            if (match) {
                for (const auto &rt_tex : resolved_texs) {
                    if (aw[wi++] != reinterpret_cast<uintptr_t>(rt_tex.sampler) ||
                        aw[wi++] != reinterpret_cast<uintptr_t>(rt_tex.view)) {
                        match = false;
                        break;
                    }
                }
            }
            if (match) {
                draw_ds = dl1.ds;
                draw_ds_cached = true;
            }
        }
    }
    if (do_draw && pipe && pipe->desc_set && !draw_ds_cached) {
        VkDescriptorSetAllocateInfo ds_ai{};
        ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_ai.descriptorPool = gpu->batch_desc_pool;
        ds_ai.descriptorSetCount = 1u;
        ds_ai.pSetLayouts = &pipe->dsl;
        VkResult ds_res = vkAllocateDescriptorSets(dev, &ds_ai, &draw_ds);
        if (ds_res == VK_ERROR_OUT_OF_POOL_MEMORY || ds_res == VK_ERROR_FRAGMENTED_POOL) {
            if (!FlushPendingDraws(gpu)) {
                return -1;
            }
            ds_ai.descriptorPool = gpu->batch_desc_pool;
            ds_res = vkAllocateDescriptorSets(dev, &ds_ai, &draw_ds);
        }
        if (ds_res != VK_SUCCESS || draw_ds == VK_NULL_HANDLE) {
            if (GpuTraceEnabled()) {
                gpu->trace.rp_submit_err++;
            }
            return -1;
        }
    }

    /* Step 5: Allocate staging slices from cursors and copy IB, VB, UBO, SSBO + update draw_ds */
    VkDeviceSize ib_base = 0u;
    if (do_draw) {
        if (active_streams > 0u) {
            SteadyClock::time_point tp_vb_copy_start{};
            if (perf_3d) {
                tp_vb_copy_start = SteadyClock::now();
            }
            VkDeviceSize cur_vb = gpu->vb_cursor;
            uint8_t *vb_base_ptr = static_cast<uint8_t *>(gpu->vb_info.pMappedData);
            bool vb_copy_ok = true;
            struct PendingVbCachePut {
                uint64_t addr = 0ULL;
                VkDeviceSize off = 0u;
                uint64_t copied = 0ULL;
            };
            std::array<PendingVbCachePut, kMaxVertexStreams> vb_puts{};
            uint32_t vb_put_cnt = 0u;
            for (uint32_t s = 0; s < active_streams; s++) {
                if ((pipe->used_vb_stream_mask & (1u << s)) == 0u || stream_raw_sizes[s] == 0u) {
                    continue;
                }
                const auto &vs = gpu->vbs[s];
                const bool ring_valid = (gpu->batch_ring_gen == start_ring_gen);
                if ((vb_zc_mask & (1u << s)) != 0u) {
                    bound_vbs[s] = vb_zc_bufs[s];
                    bound_vb_offsets[s] = vb_zc_offs[s];
                    MarkHostZcRange(gpu, vs.addr, stream_raw_sizes[s]);
                    continue;
                }
                if (ring_valid && (vb_hit_mask & (1u << s)) != 0u) {
                    bound_vbs[s] = gpu->vb_buf;
                    bound_vb_offsets[s] = vb_cached_off[s];
                    continue;
                }
                const uint64_t copy_len =
                    (ring_valid && (vb_had_entry_mask & (1u << s)) != 0u)
                        ? stream_copy_sizes[s]
                        : stream_raw_sizes[s];
                cur_vb = (cur_vb + 15ULL) & ~15ULL;
                if (!CopyFromGpuVa(gpu, vs.addr, vb_base_ptr + cur_vb, copy_len)) {
                    vb_copy_ok = false;
                    break;
                }
                bound_vbs[s] = gpu->vb_buf;
                bound_vb_offsets[s] = cur_vb;
                vb_puts[vb_put_cnt++] = {vs.addr, cur_vb, copy_len};
                cur_vb += copy_len;
            }
            if (perf_3d) {
                add_elapsed_ns(gpu->trace.frame_ns_vb, tp_vb_copy_start);
            }
            if (!vb_copy_ok) {
                if (GpuTraceEnabled()) {
                    gpu->trace.rp_skip_vb_copy++;
                }
                draw_skip_recorded = true;
                do_draw = false;
            } else {
                for (uint32_t i = 0u; i < vb_put_cnt; i++) {
                    auto &e = gpu->batch_vb_cache[vb_puts[i].addr];
                    if (vb_puts[i].copied > e.copied_bytes) {
                        e = {vb_puts[i].off, vb_puts[i].copied};
                        gpu->batch_vb_page_mask.MarkRange(vb_puts[i].addr, vb_puts[i].copied);
                        IndexRangeByPage(gpu->batch_vb_by_page, gpu->batch_vb_large,
                                         vb_puts[i].addr, vb_puts[i].copied, vb_puts[i].addr);
                    }
                }
                if (vb_put_cnt > 0u) {
                    gpu->vb_cursor = align256(cur_vb);
                }
                for (uint32_t s = 0; s < active_streams; s++) {
                    if (!bound_vbs[s]) {
                        bound_vbs[s] = gpu->vb_buf;
                        bound_vb_offsets[s] = 0u;
                    }
                }
                num_bound_vbs = active_streams;
            }
        }
        bound_ib_buf = gpu->ib_buf;
        if (do_draw && indexed) {
            SteadyClock::time_point tp_ib_copy_start{};
            if (perf_3d) {
                tp_ib_copy_start = SteadyClock::now();
            }
            if (ib_zc_hit) {
                bound_ib_buf = ib_zc_buf;
                ib_base = ib_zc_off;
                MarkHostZcRange(gpu, slice_src_va, ib_write_bytes);
            } else if (gpu->batch_ring_gen == start_ring_gen && ib_cached_hit) {
                ib_base = ib_cached_off;
            } else {
                ib_base = gpu->ib_cursor;
                uint8_t *ib_dst = static_cast<uint8_t *>(gpu->ib_info.pMappedData) + ib_base;
                bool ib_write_ok = true;
                if (gpu->index_format == 0u) {
                    if (ib_u8.size() != gpu->index_count) {
                        ib_u8.resize(gpu->index_count);
                        ib_write_ok = CopyFromGpuVa(gpu, slice_src_va, ib_u8.data(), slice_bytes);
                    }
                    if (ib_write_ok) {
                        uint16_t *dst16 = reinterpret_cast<uint16_t *>(ib_dst);
                        for (uint32_t k = 0; k < gpu->index_count; k++) {
                            dst16[k] = ib_u8[k];
                        }
                    }
                } else if (ib_src_ptr) {
                    std::memcpy(ib_dst, ib_src_ptr, static_cast<size_t>(ib_write_bytes));
                } else {
                    ib_write_ok = CopyFromGpuVa(gpu, slice_src_va, ib_dst, ib_write_bytes);
                }
                if (!ib_write_ok) {
                    if (GpuTraceEnabled()) {
                        gpu->trace.rp_skip_ib_copy++;
                    }
                    draw_skip_recorded = true;
                    do_draw = false;
                } else {
                    gpu->batch_ib_cache[ib_key] = {ib_base, max_idx, ib_scanned_max};
                    gpu->batch_ib_page_mask.MarkRange(ib_key.addr, ib_key.bytes);
                    IndexRangeByPage(gpu->batch_ib_by_page, gpu->batch_ib_large,
                                     ib_key.addr, ib_key.bytes, ib_key);
                    gpu->ib_cursor += raw_need_ib;
                }
            }
            if (perf_3d) {
                add_elapsed_ns(gpu->trace.frame_ns_vb, tp_ib_copy_start);
            }
        }
    }

    if (!do_draw && !gpu->clear_color_pending && !gpu->clear_depth_pending) {
        if (!draw_skip_recorded && GpuTraceEnabled()) {
            gpu->trace.rp_skip_nop++;
        }
        return 0;
    }

    if (do_draw && draw_ds && !draw_ds_cached) {
        SteadyClock::time_point tp_ubo_start{};
        if (perf_3d) {
            tp_ubo_start = SteadyClock::now();
        }
        gpu->scratch_buf_infos.clear();
        gpu->scratch_img_infos.clear();
        gpu->scratch_buf_views.clear();
        gpu->scratch_writes.clear();

        size_t total_buf_views = 0u;
        for (const auto &slot : pipe->texbuf_slots) total_buf_views += slot.count;
        for (const auto &slot : pipe->imgbuf_slots) total_buf_views += slot.count;
        size_t total_img_infos = resolved_texs.size();
        for (const auto &slot : pipe->img_slots) total_img_infos += slot.count;

        gpu->scratch_buf_infos.reserve(pipe->ubo_slots.size() + pipe->ssbo_slots.size());
        gpu->scratch_img_infos.reserve(total_img_infos);
        gpu->scratch_buf_views.reserve(total_buf_views);
        gpu->scratch_writes.reserve(
            pipe->ubo_slots.size() + pipe->ssbo_slots.size() +
            pipe->texbuf_slots.size() + pipe->imgbuf_slots.size() +
            pipe->tex_slots.size() + pipe->img_slots.size()
        );

        std::array<VkBuffer, kMaxUboSlots> ubo_bound_buf{};
        ubo_bound_buf.fill(gpu->ubo_buf);
        std::array<VkDeviceSize, kMaxUboSlots> ubo_bound_off{};
        std::array<VkDeviceSize, kMaxUboSlots> ubo_bound_range{};
        ubo_bound_range.fill(kUboSlotSize);
        uint8_t *ubo_base = static_cast<uint8_t *>(gpu->ubo_info.pMappedData);
        for (size_t s = 0; s < pipe->ubo_slots.size(); s++) {
            const auto &slot = pipe->ubo_slots[s];
            const ActiveBufSlice plan = (s < ubo_plan.size()) ? ubo_plan[s] : ActiveBufSlice{};
            VkBuffer bind_buf = gpu->ubo_buf;
            VkDeviceSize bind_off = 0u;
            VkDeviceSize bind_range = kUboSlotSize;
            if (plan.slice_len > 0u) {
                const uint32_t owner = (s < ubo_owner.size()) ? ubo_owner[s] : static_cast<uint32_t>(s);
                if (owner != s) {
                    bind_buf = ubo_bound_buf[owner];
                    bind_off = ubo_bound_off[owner];
                    bind_range = ubo_bound_range[owner];
                } else if (s < 32u && (ubo_zc_mask & (1u << s)) != 0u) {
                    bind_buf = ubo_cached_buf[s];
                    bind_off = ubo_cached_off[s];
                    bind_range = ubo_cached_range[s];
                    MarkHostZcRange(gpu, plan.src_va, plan.slice_len);
                } else if (gpu->batch_ring_gen == start_ring_gen && s < 32u && (ubo_hit_mask & (1u << s)) != 0u) {
                    bind_buf = gpu->ubo_buf;
                    bind_off = ubo_cached_off[s];
                    bind_range = ubo_cached_range[s];
                } else {
                    const VkDeviceSize ubo_off = gpu->ubo_cursor;
                    uint8_t *dst_slice = ubo_base + ubo_off;
                    uint64_t copied = 0ULL;
                    if (plan.copy_sz > 0ULL && CopyFromGpuVa(gpu, plan.src_va, dst_slice, plan.copy_sz)) {
                        copied = plan.copy_sz;
                    }
                    if (copied > 0ULL) {
                        if (copied < plan.slice_len) {
                            std::memset(dst_slice + copied, 0, static_cast<size_t>(plan.slice_len - copied));
                        }
                        gpu->ubo_cursor += plan.slice_len;
                        bind_buf = gpu->ubo_buf;
                        bind_off = ubo_off;
                        bind_range = plan.slice_len;
                        InsertBatchUboCache(gpu, plan.src_va, {ubo_off, copied, plan.slice_len});
                    }
                }
            }
            if (s < ubo_bound_off.size()) {
                ubo_bound_buf[s] = bind_buf;
                ubo_bound_off[s] = bind_off;
                ubo_bound_range[s] = bind_range;
            }
            gpu->scratch_buf_infos.push_back({bind_buf, bind_off, bind_range});
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = draw_ds;
            w.dstBinding = slot.binding;
            w.descriptorCount = 1u;
            w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            w.pBufferInfo = &gpu->scratch_buf_infos.back();
            gpu->scratch_writes.push_back(w);
        }

        if (!pipe->ssbo_slots.empty() && gpu->ssbo_buf && gpu->ssbo_info.pMappedData) {
            uint8_t *ssbo_base = static_cast<uint8_t *>(gpu->ssbo_info.pMappedData);
            for (size_t s = 0; s < pipe->ssbo_slots.size(); s++) {
                const auto &slot = pipe->ssbo_slots[s];
                const ActiveBufSlice plan = (s < ssbo_plan.size()) ? ssbo_plan[s] : ActiveBufSlice{};
                VkDeviceSize bind_off = 0u;
                VkDeviceSize bind_range = kSsboSlotSize;
                if (plan.slice_len > 0u) {
                    if (gpu->batch_ring_gen == start_ring_gen && !slot.is_written && s < 32u && (ssbo_hit_mask & (1u << s)) != 0u) {
                        bind_off = ssbo_cached_off[s];
                        bind_range = ssbo_cached_range[s];
                    } else {
                        const VkDeviceSize ssbo_off = gpu->ssbo_cursor;
                        uint8_t *dst_slice = ssbo_base + ssbo_off;
                        uint64_t copied = 0ULL;
                        if (plan.copy_sz > 0ULL && CopyFromGpuVa(gpu, plan.src_va, dst_slice, plan.copy_sz)) {
                            copied = plan.copy_sz;
                        }
                        if (copied > 0ULL) {
                            if (copied < plan.slice_len) {
                                std::memset(dst_slice + copied, 0, static_cast<size_t>(plan.slice_len - copied));
                            }
                            gpu->ssbo_cursor += plan.slice_len;
                            bind_off = ssbo_off;
                            bind_range = plan.slice_len;
                            if (!slot.is_written) {
                                gpu->batch_ssbo_cache.insert_or_assign(plan.src_va, BatchUboEntry{ssbo_off, copied, plan.slice_len});
                                gpu->batch_ssbo_page_mask.MarkRange(plan.src_va, copied);
                                IndexRangeByPage(gpu->batch_ssbo_by_page, gpu->batch_ssbo_large,
                                                 plan.src_va, copied, plan.src_va);
                            }
                        }
                    }
                }
                gpu->scratch_buf_infos.push_back({gpu->ssbo_buf, bind_off, bind_range});
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = draw_ds;
                w.dstBinding = slot.binding;
                w.descriptorCount = 1u;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo = &gpu->scratch_buf_infos.back();
                gpu->scratch_writes.push_back(w);
            }
        }

        for (const auto &slot : pipe->texbuf_slots) {
            for (uint32_t c = 0; c < slot.count; c++) {
                gpu->scratch_buf_views.push_back(gpu->fallback_texbuf_view);
            }
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = draw_ds;
            w.dstBinding = slot.binding;
            w.descriptorCount = slot.count;
            w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
            w.pTexelBufferView = &gpu->scratch_buf_views[gpu->scratch_buf_views.size() - slot.count];
            gpu->scratch_writes.push_back(w);
        }
        for (const auto &slot : pipe->imgbuf_slots) {
            for (uint32_t c = 0; c < slot.count; c++) {
                gpu->scratch_buf_views.push_back(gpu->fallback_texbuf_view);
            }
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = draw_ds;
            w.dstBinding = slot.binding;
            w.descriptorCount = slot.count;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
            w.pTexelBufferView = &gpu->scratch_buf_views[gpu->scratch_buf_views.size() - slot.count];
            gpu->scratch_writes.push_back(w);
        }

        size_t tex_cursor = 0u;
        for (const auto &slot : pipe->tex_slots) {
            const size_t first_img = gpu->scratch_img_infos.size();
            for (uint32_t c = 0; c < slot.count; c++) {
                const auto &rt_tex = resolved_texs[tex_cursor++];
                gpu->scratch_img_infos.push_back({rt_tex.sampler, rt_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            }
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = draw_ds;
            w.dstBinding = slot.binding;
            w.descriptorCount = slot.count;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &gpu->scratch_img_infos[first_img];
            gpu->scratch_writes.push_back(w);
        }

        for (const auto &slot : pipe->img_slots) {
            const size_t first_img = gpu->scratch_img_infos.size();
            for (uint32_t c = 0; c < slot.count; c++) {
                gpu->scratch_img_infos.push_back({VK_NULL_HANDLE, gpu->fallback_storage_view, VK_IMAGE_LAYOUT_GENERAL});
            }
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = draw_ds;
            w.dstBinding = slot.binding;
            w.descriptorCount = slot.count;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w.pImageInfo = &gpu->scratch_img_infos[first_img];
            gpu->scratch_writes.push_back(w);
        }

        if (!gpu->scratch_writes.empty()) {
            vkUpdateDescriptorSets(dev, static_cast<uint32_t>(gpu->scratch_writes.size()),
                                   gpu->scratch_writes.data(), 0u, nullptr);
        }
        if (desc_cache_eligible) {
            if (desc_l1_hash == 0ULL) {
                uint64_t h = 14695981039346656037ULL;
                const uintptr_t dsl_val = reinterpret_cast<uintptr_t>(pipe->dsl);
                h = HashMix64(h, &dsl_val, sizeof(dsl_val));
                for (size_t s = 0; s < ubo_cnt; s++) {
                    const uintptr_t bptr = reinterpret_cast<uintptr_t>(ubo_bound_buf[s]);
                    h = HashMix64(h, &bptr, sizeof(bptr));
                    h = HashMix64(h, &ubo_bound_off[s], sizeof(ubo_bound_off[s]));
                    h = HashMix64(h, &ubo_bound_range[s], sizeof(ubo_bound_range[s]));
                }
                if (!resolved_texs.empty()) {
                    h = HashMix64(h, resolved_texs.data(), resolved_texs.size() * sizeof(ResolvedTexEntry));
                }
                desc_l1_hash = h;
            }
            if (gpu->batch_desc_arena.size() < 262144u) {
                const uint32_t arena_off = static_cast<uint32_t>(gpu->batch_desc_arena.size());
                for (size_t s = 0; s < ubo_cnt; s++) {
                    gpu->batch_desc_arena.push_back(reinterpret_cast<uintptr_t>(ubo_bound_buf[s]));
                    gpu->batch_desc_arena.push_back(static_cast<uint64_t>(ubo_bound_off[s]));
                    gpu->batch_desc_arena.push_back(static_cast<uint64_t>(ubo_bound_range[s]));
                }
                for (const auto &rt_tex : resolved_texs) {
                    gpu->batch_desc_arena.push_back(reinterpret_cast<uintptr_t>(rt_tex.sampler));
                    gpu->batch_desc_arena.push_back(reinterpret_cast<uintptr_t>(rt_tex.view));
                }
                BatchDescL1Entry &dl1 =
                    gpu->batch_desc_l1[static_cast<uint32_t>(desc_l1_hash) & EdenVkMaxwellGpu::kBatchDescL1Mask];
                dl1.dsl = pipe->dsl;
                dl1.ds = draw_ds;
                dl1.gen = gpu->batch_desc_gen;
                dl1.hash = desc_l1_hash;
                dl1.arena_off = arena_off;
                dl1.ubo_cnt = static_cast<uint16_t>(ubo_cnt);
                dl1.tex_cnt = static_cast<uint16_t>(resolved_texs.size());
            }
        }
        if (perf_3d) {
            add_elapsed_ns(gpu->trace.frame_ns_ubo, tp_ubo_start);
        }
    }

    const uint32_t max_rt_log = (gpu->trace.present_calls >= 1200ULL) ? 40u : 20u;
    if (GpuTraceEnabled() && gpu->trace.logged_rt_cnt < max_rt_log) {
        const uint32_t rt0_fmt = gpu->rts[0].format ? gpu->rts[0].format : gpu->rt_format;
        const uint32_t has_z = (gpu->depth_addr != 0u) ? 1u : 0u;
        const VkFormat vk0 = active_rt_ptr
                                 ? active_rt_ptr->color_vk_formats[0]
                                 : VK_FORMAT_R8G8B8A8_UNORM;
        uint64_t dbg_h = 14695981039346656037ULL;
        dbg_h = HashMix64(dbg_h, &rt0_fmt, sizeof(rt0_fmt));
        dbg_h = HashMix64(dbg_h, &mrt_count, sizeof(mrt_count));
        dbg_h = HashMix64(dbg_h, &target_w, sizeof(target_w));
        dbg_h = HashMix64(dbg_h, &target_h, sizeof(target_h));
        dbg_h = HashMix64(dbg_h, &has_z, sizeof(has_z));
        bool seen = false;
        for (uint32_t i = 0u; i < gpu->trace.logged_rt_cnt; i++) {
            if (gpu->trace.logged_rt_keys[i] == dbg_h) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            gpu->trace.logged_rt_keys[gpu->trace.logged_rt_cnt++] = dbg_h;
            std::fprintf(
                stderr,
                "[GPU_TRACE] rt_dbg#%u fmt=0x%x vk=%d mrt=%u dim=%ux%u has_z=%u\n",
                gpu->trace.logged_rt_cnt,
                rt0_fmt,
                static_cast<int>(vk0),
                mrt_count,
                target_w,
                target_h,
                has_z
            );
        }
    }

    const bool need_new_rp =
        !gpu->batch_rp_open ||
        !(gpu->batch_rp_rt_key == gpu->active_rt_key) ||
        !color_init ||
        !depth_init ||
        gpu->clear_color_pending ||
        gpu->clear_depth_pending;

    VkRenderPass selected_rp = VK_NULL_HANDLE;
    if (need_new_rp) {
        std::array<VkFormat, kMaxMrtCount> rp_fmts{};
        rp_fmts.fill(VK_FORMAT_R8G8B8A8_UNORM);
        VkFormat rp_depth_fmt = VK_FORMAT_D32_SFLOAT;
        if (active_rt_ptr) {
            rp_fmts = active_rt_ptr->color_vk_formats;
            rp_depth_fmt = active_rt_ptr->depth_vk_format;
        }
        selected_rp = EnsureMrtRenderPassVariant(gpu, mrt_count, rp_fmts.data(), !color_init, !depth_init, rp_depth_fmt);
        if (selected_rp == VK_NULL_HANDLE) {
            if (GpuTraceEnabled()) {
                gpu->trace.rp_submit_err++;
            }
            return -1;
        }
    }

    /* Step 6: Begin batch command buffer if !gpu->batch_open */
    if (!EnsureBatchCmdOpen(gpu)) {
        if (GpuTraceEnabled()) {
            gpu->trace.rp_submit_err++;
        }
        return -1;
    }

    /* Step 7: Render pass coalescing on gpu->draw_cmd_buf */
    if (gpu->batch_rp_open && need_new_rp) {
        vkCmdEndRenderPass(gpu->draw_cmd_buf);
        gpu->batch_rp_open = false;
    }
    if (!gpu->batch_rp_open) {
        const auto &cc = gpu->clear_color_pending ? gpu->pending_clear_color : gpu->clear_color;
        const float cd = gpu->clear_depth_pending ? gpu->pending_clear_depth : gpu->clear_depth;
        VkRect2D clear_rect{{0, 0}, {gpu->target_w, gpu->target_h}};
        if ((gpu->clear_color_pending || gpu->clear_depth_pending) &&
            gpu->pending_clear_use_scissor && gpu->pending_clear_scissor.enable) {
            clear_rect = ComputeMaxwellScissorRect(
                gpu->pending_clear_scissor,
                gpu->pending_clear_clip_h,
                gpu->pending_clear_origin_mode,
                gpu->target_w,
                gpu->target_h
            );
        }
        const bool clear_covers_full_rt =
            (clear_rect.offset.x == 0 && clear_rect.offset.y == 0 &&
             clear_rect.extent.width >= gpu->target_w &&
             clear_rect.extent.height >= gpu->target_h);
        const bool clear_nonempty = (clear_rect.extent.width > 0u && clear_rect.extent.height > 0u);
        const bool scissored_partial_clear =
            (gpu->clear_color_pending || gpu->clear_depth_pending) &&
            gpu->pending_clear_use_scissor && !clear_covers_full_rt;

        std::array<VkClearValue, kMaxMrtCount + 1u> clear_vals{};
        const uint32_t clear_cnt = mrt_count + 1u;
        for (uint32_t i = 0; i < mrt_count; i++) {
            if (scissored_partial_clear) {
                clear_vals[i].color.float32[0] = 0.0f;
                clear_vals[i].color.float32[1] = 0.0f;
                clear_vals[i].color.float32[2] = 0.0f;
                clear_vals[i].color.float32[3] = 0.0f;
            } else {
                clear_vals[i].color.float32[0] = cc[0];
                clear_vals[i].color.float32[1] = cc[1];
                clear_vals[i].color.float32[2] = cc[2];
                clear_vals[i].color.float32[3] = cc[3];
            }
        }
        clear_vals[mrt_count].depthStencil.depth = scissored_partial_clear ? 1.0f : cd;
        clear_vals[mrt_count].depthStencil.stencil = 0u;

        VkRenderPassBeginInfo rp_bi{};
        rp_bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp_bi.renderPass = selected_rp;
        rp_bi.framebuffer = gpu->framebuffer;
        rp_bi.renderArea.offset = {0, 0};
        rp_bi.renderArea.extent = {gpu->target_w, gpu->target_h};
        rp_bi.clearValueCount = clear_cnt;
        rp_bi.pClearValues = clear_vals.data();

        vkCmdBeginRenderPass(gpu->draw_cmd_buf, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);

        if (clear_nonempty && (gpu->clear_color_pending || gpu->clear_depth_pending)) {
            std::array<VkClearAttachment, 2u> catts{};
            uint32_t catt_cnt = 0u;
            if (gpu->clear_color_pending && (color_init || scissored_partial_clear)) {
                if (gpu->clear_rt_index < mrt_count) {
                    VkClearAttachment &ca = catts[catt_cnt++];
                    ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    ca.colorAttachment = gpu->clear_rt_index;
                    ca.clearValue.color.float32[0] = cc[0];
                    ca.clearValue.color.float32[1] = cc[1];
                    ca.clearValue.color.float32[2] = cc[2];
                    ca.clearValue.color.float32[3] = cc[3];
                }
            }
            if (gpu->clear_depth_pending && (depth_init || scissored_partial_clear)) {
                VkClearAttachment &ca = catts[catt_cnt++];
                ca.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                ca.clearValue.depthStencil.depth = cd;
                ca.clearValue.depthStencil.stencil = 0u;
            }
            if (catt_cnt > 0u) {
                VkClearRect crect{};
                crect.rect = clear_rect;
                crect.baseArrayLayer = 0u;
                crect.layerCount = 1u;
                vkCmdClearAttachments(gpu->draw_cmd_buf, catt_cnt, catts.data(), 1u, &crect);
            }
        }
        gpu->batch_rp_open = true;
        gpu->batch_rp_rt_key = gpu->active_rt_key;
    }

    auto track_written_addr = [&](uint64_t a) {
        if (a != 0ULL &&
            std::find(gpu->batch_written_rt_addrs.begin(),
                      gpu->batch_written_rt_addrs.end(), a) == gpu->batch_written_rt_addrs.end()) {
            gpu->batch_written_rt_addrs.push_back(a);
            gpu->tex_rt_gen++;
        }
    };
    if (!depth_only) {
        if (active_rt_ptr) {
            for (uint32_t i = 0u; i < mrt_count; i++) {
                track_written_addr(active_rt_ptr->color_addrs[i]);
            }
        } else {
            track_written_addr(gpu->rt_addr);
            for (uint32_t i = 0u; i < mrt_count; i++) {
                track_written_addr(gpu->rts[i].addr);
            }
        }
    }
    if (gpu->depth_write_enable || gpu->clear_depth_pending) {
        track_written_addr(active_dt ? active_dt->key.addr : gpu->depth_addr);
    }

    /* Step 8: Record draw commands into gpu->draw_cmd_buf */
    if (do_draw && pipe) {
        VkViewport vp{};
        if (!gpu->viewport_scale_offset_enabled) {
            const uint32_t clip_w = gpu->surface_clip_w ? gpu->surface_clip_w : gpu->target_w;
            const uint32_t clip_h = gpu->surface_clip_h ? gpu->surface_clip_h : gpu->target_h;
            vp.x = static_cast<float>(gpu->surface_clip_x);
            vp.y = static_cast<float>(gpu->surface_clip_y);
            vp.width = std::max(1.0f, static_cast<float>(clip_w));
            vp.height = std::max(1.0f, static_cast<float>(clip_h));
            if (gpu->window_origin_mode != 0u) {
                vp.y += vp.height;
                vp.height = -vp.height;
            }
            vp.minDepth = 0.0f;
            vp.maxDepth = 1.0f;
        } else if (gpu->viewports[0].written) {
            const auto &v = gpu->viewports[0];
            const float half_w = std::fabs(v.scale_x);
            const float w = 2.0f * half_w;
            vp.x = v.translate_x - half_w;
            vp.width = (w != 0.0f) ? w : 1.0f;
            vp.y = v.translate_y - v.scale_y;
            vp.height = 2.0f * v.scale_y;
            if (gpu->window_origin_mode != 0u) {
                const float clip_h = gpu->surface_clip_h
                                         ? static_cast<float>(gpu->surface_clip_h)
                                         : static_cast<float>(gpu->target_h);
                const float flip_h = (vp.height < clip_h) ? vp.height : clip_h;
                vp.y += flip_h;
                vp.height = -vp.height;
            }
            if (v.swizzle_y == 3u) {
                vp.y += vp.height;
                vp.height = -vp.height;
            }
            if (vp.height == 0.0f) {
                vp.height = 1.0f;
            }
            const float reduce_z = gpu->depth_mode_zero_to_one ? 0.0f : 1.0f;
            vp.minDepth = std::clamp(v.translate_z - v.scale_z * reduce_z, 0.0f, 1.0f);
            vp.maxDepth = std::clamp(v.translate_z + v.scale_z, 0.0f, 1.0f);
        } else {
            vp.x = 0.0f;
            vp.y = 0.0f;
            vp.width = static_cast<float>(gpu->target_w);
            vp.height = static_cast<float>(gpu->target_h);
            vp.minDepth = 0.0f;
            vp.maxDepth = 1.0f;
        }
        if (!gpu->batch_vp_valid || std::memcmp(&gpu->batch_bound_vp, &vp, sizeof(vp)) != 0) {
            vkCmdSetViewport(gpu->draw_cmd_buf, 0u, 1u, &vp);
            gpu->batch_bound_vp = vp;
            gpu->batch_vp_valid = true;
        }

        VkRect2D sc{};
        if (!gpu->viewport_scale_offset_enabled) {
            const int32_t tw = static_cast<int32_t>(gpu->target_w);
            const int32_t th = static_cast<int32_t>(gpu->target_h);
            const int32_t cx = static_cast<int32_t>(gpu->surface_clip_x);
            const int32_t cw = static_cast<int32_t>(gpu->surface_clip_w ? gpu->surface_clip_w : gpu->target_w);
            const int32_t ch = static_cast<int32_t>(gpu->surface_clip_h ? gpu->surface_clip_h : gpu->target_h);
            int32_t cy = static_cast<int32_t>(gpu->surface_clip_y);
            if (gpu->window_origin_mode != 0u && gpu->surface_clip_h != 0u) {
                cy = std::max<int32_t>(0, th - (cy + ch));
            }
            const int32_t sx = std::clamp(cx, 0, tw);
            const int32_t ex = std::clamp(cx + cw, 0, tw);
            const int32_t sy = std::clamp(cy, 0, th);
            const int32_t ey = std::clamp(cy + ch, 0, th);
            if (ex > sx && ey > sy) {
                sc.offset = {sx, sy};
                sc.extent = {static_cast<uint32_t>(ex - sx), static_cast<uint32_t>(ey - sy)};
            } else {
                sc.offset = {0, 0};
                sc.extent = {0u, 0u};
            }
        } else {
            sc = ComputeMaxwellScissorRect(
                gpu->scissors[0],
                gpu->surface_clip_h,
                gpu->window_origin_mode,
                gpu->target_w,
                gpu->target_h
            );
        }
        if (!gpu->batch_sc_valid || std::memcmp(&gpu->batch_bound_sc, &sc, sizeof(sc)) != 0) {
            vkCmdSetScissor(gpu->draw_cmd_buf, 0u, 1u, &sc);
            gpu->batch_bound_sc = sc;
            gpu->batch_sc_valid = true;
        }

        if (gpu->batch_bound_pipe != pipe->pipeline) {
            vkCmdBindPipeline(gpu->draw_cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe->pipeline);
            gpu->batch_bound_pipe = pipe->pipeline;
        }
        if (draw_ds) {
            vkCmdBindDescriptorSets(gpu->draw_cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    pipe->layout, 0u, 1u, &draw_ds, 0u, nullptr);
        }
        if (num_bound_vbs > 0u) {
            vkCmdBindVertexBuffers(gpu->draw_cmd_buf, 0u, num_bound_vbs, bound_vbs.data(), bound_vb_offsets.data());
        }
        const uint32_t inst_cnt = std::max(1u, gpu->instance_count);
        if (indexed) {
            if (gpu->batch_bound_ib != bound_ib_buf || gpu->batch_bound_ib_off != ib_base ||
                gpu->batch_bound_ib_type != vk_index_type) {
                vkCmdBindIndexBuffer(gpu->draw_cmd_buf, bound_ib_buf, ib_base, vk_index_type);
                gpu->batch_bound_ib = bound_ib_buf;
                gpu->batch_bound_ib_off = ib_base;
                gpu->batch_bound_ib_type = vk_index_type;
            }
            vkCmdDrawIndexed(gpu->draw_cmd_buf, gpu->index_count, inst_cnt,
                             0u, gpu->vb_element_base, first_inst);
        } else {
            vkCmdDraw(gpu->draw_cmd_buf, gpu->vertex_count, inst_cnt,
                      gpu->vertex_first, first_inst);
        }
        gpu->batch_draw_count++;
        gpu->cb_inline_dirty = true;
        gpu->cb_inline_dirty_end = 0ULL;
        if (GpuTraceEnabled() &&
            (gpu->trace.logged_draw_dbg < 3u ||
             (gpu->trace.present_calls >= 500u && gpu->trace.logged_draw_dbg_late < 4u))) {
            if (gpu->trace.logged_draw_dbg < 3u) {
                gpu->trace.logged_draw_dbg++;
            } else {
                gpu->trace.logged_draw_dbg_late++;
            }
            const uint32_t cm0 = gpu->color_mask[0];
            std::fprintf(
                stderr,
                "[GPU_TRACE] draw_dbg(p=%llu,idx=%d) rt=0x%llx dim=%ux%u mrt=%u "
                "vp=(%.1f,%.1f,%.1fx%.1f,z=%.2f..%.2f) sc=(%d,%d,%ux%u) "
                "win=(%u,%u) z01=%d ds=(%d,%d,0x%x) cull=(%d,0x%x,0x%x) "
                "blend=(%d,pt=%d) cm0=0x%x vi=(%u,%u) desc=(u=%zu,s=%zu,t=%zu) "
                "tex_cbuf=%u tic=(0x%llx,%u) h0=%s0x%x vso=%d\n",
                static_cast<unsigned long long>(gpu->trace.present_calls),
                indexed ? 1 : 0,
                static_cast<unsigned long long>(gpu->rt_addr),
                target_w,
                target_h,
                mrt_count,
                static_cast<double>(vp.x),
                static_cast<double>(vp.y),
                static_cast<double>(vp.width),
                static_cast<double>(vp.height),
                static_cast<double>(vp.minDepth),
                static_cast<double>(vp.maxDepth),
                sc.offset.x,
                sc.offset.y,
                sc.extent.width,
                sc.extent.height,
                gpu->window_origin_mode,
                gpu->window_origin_flip_y,
                gpu->depth_mode_zero_to_one ? 1 : 0,
                gpu->depth_test_enable ? 1 : 0,
                gpu->depth_write_enable ? 1 : 0,
                gpu->depth_func,
                gpu->cull_enable ? 1 : 0,
                gpu->front_face,
                gpu->cull_face,
                gpu->blend_enable[0] ? 1 : 0,
                gpu->blend_per_target ? 1 : 0,
                cm0,
                pipe->vibs_count,
                pipe->vattrs_count,
                pipe->ubo_slots.size(),
                pipe->ssbo_slots.size(),
                pipe->tex_slots.size(),
                gpu->tex_cbuf_index,
                static_cast<unsigned long long>(gpu->tic_addr),
                gpu->tic_limit,
                has_first_tex_handle ? "" : "none/",
                first_tex_handle,
                gpu->viewport_scale_offset_enabled ? 1 : 0
            );
        }
        if (GpuTraceEnabled() && gpu->trace.present_calls == 1499ULL &&
            gpu->trace.logged_f1500_lines < 150u) {
            gpu->trace.logged_f1500_lines++;
            const uint32_t fmt0 = gpu->rts[0].format ? gpu->rts[0].format : gpu->rt_format;
            std::fprintf(
                stderr,
                "[GPU_TRACE] f1500_draw rt0=0x%llx fmt=0x%x dim=%ux%u mrt=%u "
                "vs=0x%llx fs=0x%llx vp=(%.0f,%.0f,%.0fx%.0f) sc=(%d,%d,%ux%u) "
                "blend=%d cm0=0x%x vcnt=%u icnt=%u ren=1 clear_c=%d z_en=%d vso=%d\n",
                static_cast<unsigned long long>(gpu->rt_addr),
                fmt0,
                target_w,
                target_h,
                mrt_count,
                static_cast<unsigned long long>(vs_va),
                static_cast<unsigned long long>(fs_va),
                static_cast<double>(vp.x),
                static_cast<double>(vp.y),
                static_cast<double>(vp.width),
                static_cast<double>(vp.height),
                sc.offset.x,
                sc.offset.y,
                sc.extent.width,
                sc.extent.height,
                gpu->blend_enable[0] ? 1 : 0,
                gpu->color_mask[0],
                gpu->vertex_count,
                gpu->index_count,
                gpu->clear_color_pending ? 1 : 0,
                gpu->depth_test_enable ? 1 : 0,
                gpu->viewport_scale_offset_enabled ? 1 : 0
            );
            std::fflush(stderr);
        }
        if (GpuTraceEnabled() && vs_va == 0x402290030ULL && gpu->trace.logged_font_draws < 6u) {
            gpu->trace.logged_font_draws++;
            const uint64_t cb0_va = gpu->cbufs[0][0].enabled ? gpu->cbufs[0][0].addr : 0ULL;
            const uint64_t cb1_va = gpu->cbufs[0][1].enabled ? gpu->cbufs[0][1].addr : 0ULL;
            const uint64_t cb2_va = gpu->cbufs[0][2].enabled ? gpu->cbufs[0][2].addr : 0ULL;
            std::fprintf(
                stderr,
                "[GPU_TRACE] font_draw_dbg#%u pres=%llu draw=%llu fi=%u bi=%u dio=%u icnt=%u "
                "ifirst=%u icount=%u vbeb=%d vb0=(0x%llx,%u,%u) vb1=(0x%llx,%u,%u) "
                "cb=(0x%llx,0x%llx,0x%llx)\n",
                gpu->trace.logged_font_draws,
                static_cast<unsigned long long>(gpu->trace.present_calls),
                static_cast<unsigned long long>(gpu->draw_count),
                first_inst,
                gpu->base_instance,
                gpu->draw_instance_offset,
                inst_cnt,
                gpu->index_first,
                gpu->index_count,
                gpu->vb_element_base,
                static_cast<unsigned long long>(gpu->vbs[0].addr),
                gpu->vbs[0].stride,
                gpu->vbs[0].is_instanced ? 1u : 0u,
                static_cast<unsigned long long>(gpu->vbs[1].addr),
                gpu->vbs[1].stride,
                gpu->vbs[1].is_instanced ? 1u : 0u,
                static_cast<unsigned long long>(cb0_va),
                static_cast<unsigned long long>(cb1_va),
                static_cast<unsigned long long>(cb2_va)
            );
        }
        RecordCreamPass(gpu, target_w, target_h, mrt_count,
                        vs_va, fs_va, vp, 1, first_tex_va, first_tex_rt_hit);
    }

    /* Step 9: Mark RT initialized/layouts and clear pending flags (do NOT flush per draw!) */
    if (active_rt_ptr) {
        bool newly_initialized = !active_rt_ptr->initialized;
        active_rt_ptr->initialized = true;
        active_rt_ptr->color_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        const uint32_t rt_mrt = std::clamp(active_rt_ptr->key.mrt_count, 1u, kMaxMrtCount);
        for (uint32_t i = 0u; i < rt_mrt; i++) {
            if (!active_rt_ptr->owns_color[i]) {
                if (CachedColorTarget *ct = FindCachedColorByKey(gpu, active_rt_ptr->color_keys[i])) {
                    if (!ct->initialized) {
                        newly_initialized = true;
                    }
                    ct->initialized = true;
                    ct->layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    ct->last_use_seq = ++gpu->rt_use_seq;
                }
            }
        }
        if (active_dt) {
            if (!active_dt->initialized) {
                newly_initialized = true;
            }
            active_dt->initialized = true;
            active_dt->layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            active_dt->last_use_seq = ++gpu->rt_use_seq;
        } else {
            active_rt_ptr->depth_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        }
        if (newly_initialized) {
            ClearBatchStaticTexCache(gpu);
            gpu->tex_rt_gen++;
        }
        active_rt_ptr->last_use_seq = ++gpu->rt_use_seq;
        /* Step 10: Post-tonemap sample trace only on exact matching pass */
        if (GpuTraceEnabled() && IsCreamTraceCollectFrame(gpu) && do_draw &&
            gpu->rt_addr == 0x5185c0000ULL && fs_va == 0x401996630ULL) {
            if (FlushPendingDraws(gpu)) {
                TracePostTonemapRtSample(gpu, *active_rt_ptr, target_w, target_h);
            }
        }
    }
    gpu->target_initialized = true;
    gpu->clear_color_pending = false;
    gpu->clear_depth_pending = false;
    gpu->pending_clear_use_scissor = false;
    if (!depth_only && gpu->rt_addr != 0u) {
        gpu->last_rendered_rt_addr = gpu->rt_addr;
    }
    if (do_draw) {
        gpu->draw_count++;
        if (GpuTraceEnabled()) {
            gpu->trace.rp_exec_draw++;
            if (gpu->trace.first_3d_present != 0ULL) {
                gpu->trace.frame_draws++;
            }
            if (gpu->trace.logged_rp_exec_draw < 3u) {
                gpu->trace.logged_rp_exec_draw++;
                LogRenderPassDetail(gpu, "exec_draw", gpu->trace.logged_rp_exec_draw,
                                    target_w, target_h, vs_va, fs_va);
            }
        }
    } else if (GpuTraceEnabled()) {
        gpu->trace.rp_exec_clear_only++;
    }
    return 0;
}

bool ShouldSkipHeadlessReadback() noexcept {
    const char *headless = std::getenv("RECOMPDECK_HEADLESS");
    if (!headless || headless[0] != '1' || headless[1] != '\0') {
        return false;
    }
    const char *rb = std::getenv("RECOMPDECK_HEADLESS_READBACK");
    return !(rb && rb[0] == '1' && rb[1] == '\0');
}

int ReadbackRenderTargetToGuest(EdenVkMaxwellGpu *gpu) {
    if (!gpu) {
        return -1;
    }
    (void)FlushPendingDraws(gpu);
    if (!gpu->target_initialized || !gpu->color_images[0] || !gpu->staging_buf) {
        return -1;
    }
    auto active_rt_it = gpu->rt_cache.find(gpu->active_rt_key);
    if (active_rt_it != gpu->rt_cache.end() &&
        ((active_rt_it->second.color_vk_formats[0] != VK_FORMAT_R8G8B8A8_UNORM &&
          active_rt_it->second.color_vk_formats[0] != VK_FORMAT_R8G8B8A8_SRGB) ||
         IsDepthOnlyCachedRt(active_rt_it->second))) {
        return 0;
    }
    WaitForAllBatchSlots(gpu);
    if (active_rt_it != gpu->rt_cache.end() &&
        GetRtAttachmentLayout(gpu, active_rt_it->second, 0u) != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        if (!TransitionRtLayout(gpu, active_rt_it->second,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_ACCESS_TRANSFER_READ_BIT)) {
            return -1;
        }
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);

    if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
        vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
        return -1;
    }
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) {
        return -1;
    }

    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    copy.imageExtent = {gpu->target_w, gpu->target_h, 1u};
    vkCmdCopyImageToBuffer(gpu->cmd_buf, gpu->color_images[0],
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, gpu->staging_buf, 1u, &copy);

    VkBufferMemoryBarrier bmb{};
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bmb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = gpu->staging_buf;
    bmb.offset = 0;
    bmb.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0u, 0u, nullptr, 1u, &bmb, 0u, nullptr);

    if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) {
        return -1;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
    if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS ||
        vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return -1;
    }

    const size_t rt_bytes = static_cast<size_t>(gpu->target_w) * gpu->target_h * 4u;
    vmaInvalidateAllocation(gpu->allocator, gpu->staging_alloc, 0, VK_WHOLE_SIZE);
    if (gpu->rt_addr != 0) {
        (void)WriteToGpuVa(gpu, gpu->rt_addr, gpu->staging_info.pMappedData, rt_bytes);
    }
    return 0;
}

bool IsSupportedRtReadbackFormat(VkFormat fmt) noexcept {
    return fmt == VK_FORMAT_R8G8B8A8_UNORM ||
           fmt == VK_FORMAT_R8G8B8A8_SRGB ||
           fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
           fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
           fmt == VK_FORMAT_R16G16B16A16_SFLOAT;
}

uint64_t RtReadbackBytesPerPixel(VkFormat fmt) noexcept {
    return (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8ULL : 4ULL;
}

float UFloatToFloat(uint32_t raw, uint32_t mant_bits) noexcept {
    const uint32_t mant_mask = (1u << mant_bits) - 1u;
    const uint32_t exp = (raw >> mant_bits) & 0x1Fu;
    const uint32_t mant = raw & mant_mask;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            return 0.0f;
        }
        uint32_t m = mant;
        uint32_t e = 127u - 14u;
        const uint32_t implicit_bit = 1u << mant_bits;
        while ((m & implicit_bit) == 0u) {
            m <<= 1u;
            e--;
        }
        bits = (e << 23) | ((m & mant_mask) << (23u - mant_bits));
    } else if (exp == 31u) {
        bits = 0x7F800000u | (mant << (23u - mant_bits));
    } else {
        bits = ((exp + (127u - 15u)) << 23) | (mant << (23u - mant_bits));
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float HalfToFloat(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                e--;
            }
            bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint8_t FloatToU8(float v) noexcept {
    if (!(v > 0.0f)) {
        return 0u;
    }
    if (v >= 1.0f) {
        return 255u;
    }
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}

void DecodeStagingPixel(
    const uint8_t *px,
    VkFormat fmt,
    uint64_t idx,
    uint8_t &r,
    uint8_t &g,
    uint8_t &b,
    uint8_t &a,
    float *out_f = nullptr,
    uint32_t *out_raw10 = nullptr
) noexcept {
    if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        uint32_t v = 0u;
        std::memcpy(&v, px + idx * 4ULL, sizeof(v));
        const uint32_t r10 = v & 0x3FFu;
        const uint32_t g10 = (v >> 10) & 0x3FFu;
        const uint32_t b10 = (v >> 20) & 0x3FFu;
        const uint32_t a2 = (v >> 30) & 0x3u;
        r = static_cast<uint8_t>((r10 * 255u + 511u) / 1023u);
        g = static_cast<uint8_t>((g10 * 255u + 511u) / 1023u);
        b = static_cast<uint8_t>((b10 * 255u + 511u) / 1023u);
        a = static_cast<uint8_t>(a2 * 85u);
        if (out_raw10) {
            out_raw10[0] = r10;
            out_raw10[1] = g10;
            out_raw10[2] = b10;
            out_raw10[3] = a2;
        }
        if (out_f) {
            out_f[0] = static_cast<float>(r10) / 1023.0f;
            out_f[1] = static_cast<float>(g10) / 1023.0f;
            out_f[2] = static_cast<float>(b10) / 1023.0f;
            out_f[3] = static_cast<float>(a2) / 3.0f;
        }
        return;
    }
    if (fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        uint32_t v = 0u;
        std::memcpy(&v, px + idx * 4ULL, sizeof(v));
        const float f0 = UFloatToFloat(v & 0x7FFu, 6u);
        const float f1 = UFloatToFloat((v >> 11) & 0x7FFu, 6u);
        const float f2 = UFloatToFloat((v >> 22) & 0x3FFu, 5u);
        r = FloatToU8(f0);
        g = FloatToU8(f1);
        b = FloatToU8(f2);
        a = 255u;
        if (out_f) {
            out_f[0] = f0;
            out_f[1] = f1;
            out_f[2] = f2;
            out_f[3] = 1.0f;
        }
        return;
    }
    if (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
        uint16_t h4[4]{};
        std::memcpy(h4, px + idx * 8ULL, sizeof(h4));
        const float f0 = HalfToFloat(h4[0]);
        const float f1 = HalfToFloat(h4[1]);
        const float f2 = HalfToFloat(h4[2]);
        const float f3 = HalfToFloat(h4[3]);
        r = FloatToU8(f0);
        g = FloatToU8(f1);
        b = FloatToU8(f2);
        a = FloatToU8(f3);
        if (out_f) {
            out_f[0] = f0;
            out_f[1] = f1;
            out_f[2] = f2;
            out_f[3] = f3;
        }
        return;
    }
    r = px[idx * 4ULL + 0ULL];
    g = px[idx * 4ULL + 1ULL];
    b = px[idx * 4ULL + 2ULL];
    a = px[idx * 4ULL + 3ULL];
    if (out_f) {
        out_f[0] = static_cast<float>(r) / 255.0f;
        out_f[1] = static_cast<float>(g) / 255.0f;
        out_f[2] = static_cast<float>(b) / 255.0f;
        out_f[3] = static_cast<float>(a) / 255.0f;
    }
}

bool CopyImageToStagingAndWait(
    EdenVkMaxwellGpu *gpu,
    VkImage src_image,
    uint32_t w,
    uint32_t h,
    VkDeviceSize need_bytes
) {
    if (!gpu || !src_image || w == 0u || h == 0u) {
        return false;
    }
    if (!FlushPendingDraws(gpu) || !EnsureStagingBuffer(gpu, need_bytes)) {
        return false;
    }
    WaitForAllBatchSlots(gpu);
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);
    if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
        vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) {
        return false;
    }

    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    copy.imageExtent = {w, h, 1u};
    vkCmdCopyImageToBuffer(gpu->cmd_buf, src_image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, gpu->staging_buf, 1u, &copy);

    VkBufferMemoryBarrier bmb{};
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bmb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = gpu->staging_buf;
    bmb.offset = 0;
    bmb.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0u, 0u, nullptr, 1u, &bmb, 0u, nullptr);

    if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) {
        return false;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
    if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS ||
        vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return false;
    }
    vmaInvalidateAllocation(gpu->allocator, gpu->staging_alloc, 0, VK_WHOLE_SIZE);
    return true;
}

void ResolveLayoutRestoreSync(
    VkImageLayout prev_layout,
    VkPipelineStageFlags &stage,
    VkAccessFlags &access
) noexcept {
    stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    if (prev_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        access = VK_ACCESS_SHADER_READ_BIT;
    } else if (prev_layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    } else if (prev_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        access = VK_ACCESS_TRANSFER_WRITE_BIT;
    } else if (prev_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        access = VK_ACCESS_TRANSFER_READ_BIT;
    }
}

void RestoreRtLayout(EdenVkMaxwellGpu *gpu, CachedRenderTarget &rt, VkImageLayout prev_layout) {
    if (!gpu || prev_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        return;
    }
    VkPipelineStageFlags stage = 0u;
    VkAccessFlags access = 0u;
    ResolveLayoutRestoreSync(prev_layout, stage, access);
    (void)TransitionRtLayout(gpu, rt, prev_layout, stage, access);
}

void RestoreColorTargetLayout(EdenVkMaxwellGpu *gpu, CachedColorTarget &ct, VkImageLayout prev_layout) {
    if (!gpu || prev_layout == VK_IMAGE_LAYOUT_UNDEFINED || prev_layout == ct.layout) {
        return;
    }
    VkPipelineStageFlags stage = 0u;
    VkAccessFlags access = 0u;
    ResolveLayoutRestoreSync(prev_layout, stage, access);
    (void)TransitionColorTargetLayout(gpu, ct, prev_layout, stage, access);
}

void LogRtSampleFromStaging(
    const uint8_t *px,
    uint32_t w,
    uint32_t h,
    uint64_t pres,
    uint64_t rt_va,
    uint32_t rt_fmt,
    VkFormat vk_fmt,
    const char *tag = "rt_sample"
) {
    if (!px || w == 0u || h == 0u) {
        return;
    }
    const char *label = tag ? tag : "rt_sample";
    const uint64_t tl_idx = 0ULL;
    const uint64_t c_idx = static_cast<uint64_t>(h / 2u) * w + (w / 2u);
    const uint64_t br_idx = static_cast<uint64_t>(h - 1u) * w + (w - 1u);

    uint8_t tl_r = 0, tl_g = 0, tl_b = 0, tl_a = 0;
    uint8_t c_r = 0, c_g = 0, c_b = 0, c_a = 0;
    uint8_t br_r = 0, br_g = 0, br_b = 0, br_a = 0;
    float tl_f[4]{}, c_f[4]{}, br_f[4]{};
    uint32_t c_raw10[4]{};

    DecodeStagingPixel(px, vk_fmt, tl_idx, tl_r, tl_g, tl_b, tl_a, tl_f, nullptr);
    DecodeStagingPixel(px, vk_fmt, c_idx, c_r, c_g, c_b, c_a, c_f, c_raw10);
    DecodeStagingPixel(px, vk_fmt, br_idx, br_r, br_g, br_b, br_a, br_f, nullptr);

    if (vk_fmt == VK_FORMAT_R16G16B16A16_SFLOAT ||
        vk_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        std::fprintf(
            stderr,
            "[GPU_TRACE] %s#%llu rt=0x%llx fmt=0x%x vk=%d dim=%ux%u "
            "c=(%u,%u,%u,%u|f:%.3f,%.3f,%.3f,%.3f) "
            "tl=(%u,%u,%u,%u|f:%.3f,%.3f,%.3f) "
            "br=(%u,%u,%u,%u|f:%.3f,%.3f,%.3f)\n",
            label,
            static_cast<unsigned long long>(pres),
            static_cast<unsigned long long>(rt_va),
            rt_fmt,
            static_cast<int>(vk_fmt),
            w, h,
            c_r, c_g, c_b, c_a,
            static_cast<double>(c_f[0]), static_cast<double>(c_f[1]),
            static_cast<double>(c_f[2]), static_cast<double>(c_f[3]),
            tl_r, tl_g, tl_b, tl_a,
            static_cast<double>(tl_f[0]), static_cast<double>(tl_f[1]), static_cast<double>(tl_f[2]),
            br_r, br_g, br_b, br_a,
            static_cast<double>(br_f[0]), static_cast<double>(br_f[1]), static_cast<double>(br_f[2])
        );
    } else if (vk_fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        std::fprintf(
            stderr,
            "[GPU_TRACE] %s#%llu rt=0x%llx fmt=0x%x vk=%d dim=%ux%u "
            "c=(%u,%u,%u,%u|10b:%u,%u,%u) tl=(%u,%u,%u,%u) br=(%u,%u,%u,%u)\n",
            label,
            static_cast<unsigned long long>(pres),
            static_cast<unsigned long long>(rt_va),
            rt_fmt,
            static_cast<int>(vk_fmt),
            w, h,
            c_r, c_g, c_b, c_a, c_raw10[0], c_raw10[1], c_raw10[2],
            tl_r, tl_g, tl_b, tl_a,
            br_r, br_g, br_b, br_a
        );
    } else {
        std::fprintf(
            stderr,
            "[GPU_TRACE] %s#%llu rt=0x%llx fmt=0x%x vk=%d dim=%ux%u "
            "c=(%u,%u,%u,%u) tl=(%u,%u,%u,%u) br=(%u,%u,%u,%u)\n",
            label,
            static_cast<unsigned long long>(pres),
            static_cast<unsigned long long>(rt_va),
            rt_fmt,
            static_cast<int>(vk_fmt),
            w, h,
            c_r, c_g, c_b, c_a,
            tl_r, tl_g, tl_b, tl_a,
            br_r, br_g, br_b, br_a
        );
    }
}

void WriteStagingPpmIfEnabled(
    const char *prefix,
    uint64_t frame_num,
    const uint8_t *px,
    uint32_t w,
    uint32_t h,
    VkFormat src_format
) {
    if (!prefix || !px || w == 0u || h == 0u) {
        return;
    }
    const char *dump_dir = std::getenv("RECOMPDECK_GPU_DUMP_DIR");
    if (dump_dir == nullptr || dump_dir[0] == '\0') {
        return;
    }
    char path_buf[1024]{};
    const int n = std::snprintf(
        path_buf,
        sizeof(path_buf),
        "%s/%s%llu.ppm",
        dump_dir,
        prefix,
        static_cast<unsigned long long>(frame_num)
    );
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(path_buf)) {
        return;
    }
    FILE *fp = std::fopen(path_buf, "wb");
    if (!fp) {
        return;
    }
    std::fprintf(fp, "P6\n%u %u\n255\n", w, h);
    std::vector<uint8_t> rgb_row(static_cast<size_t>(w) * 3u);
    for (uint32_t y = 0u; y < h; y++) {
        const uint64_t row_off = static_cast<uint64_t>(y) * w;
        for (uint32_t x = 0u; x < w; x++) {
            uint8_t r = 0u, g = 0u, b = 0u, a = 0u;
            DecodeStagingPixel(px, src_format, row_off + x, r, g, b, a);
            rgb_row[x * 3u + 0u] = r;
            rgb_row[x * 3u + 1u] = g;
            rgb_row[x * 3u + 2u] = b;
        }
        std::fwrite(rgb_row.data(), 1u, rgb_row.size(), fp);
    }
    std::fclose(fp);
}

void TracePostTonemapRtSample(EdenVkMaxwellGpu *gpu, CachedRenderTarget &rt, uint32_t w, uint32_t h) {
    if (!gpu || w == 0u || h == 0u || w > 4096u || h > 4096u ||
        rt.color_images[0] == VK_NULL_HANDLE) {
        return;
    }
    (void)FlushPendingDraws(gpu);
    const VkFormat vk_fmt = rt.color_vk_formats[0];
    if (!IsSupportedRtReadbackFormat(vk_fmt)) {
        return;
    }
    const uint64_t bpp = RtReadbackBytesPerPixel(vk_fmt);
    const VkDeviceSize need_bytes = static_cast<VkDeviceSize>(w) * h * bpp;
    if (!CopyImageToStagingAndWait(gpu, rt.color_images[0], w, h, need_bytes)) {
        return;
    }
    const uint8_t *px = static_cast<const uint8_t *>(gpu->staging_info.pMappedData);
    const uint64_t pres = gpu->trace.present_calls + 1ULL;
    LogRtSampleFromStaging(px, w, h, pres, gpu->rt_addr, rt.key.format, vk_fmt, "rt_tonemap");
    std::fflush(stderr);
    WriteStagingPpmIfEnabled("rt_tonemap_", pres, px, w, h, vk_fmt);

    static uint32_t gbuf_hdr_dumps = 0u;
    if (pres >= 3900ULL && gbuf_hdr_dumps < 2u) {
        gbuf_hdr_dumps++;
        struct DiagTarget {
            uint64_t va;
            const char *label;
            const char *ppm_prefix;
        };
        static constexpr DiagTarget kDiagTargets[] = {
            {0x5125d0000ULL, "rt_gbuf", "rt_gbuf_"},
            {0x511a60000ULL, "rt_hdr", "rt_hdr_"},
        };
        for (const DiagTarget &target : kDiagTargets) {
            CachedColorTarget *dct = FindCachedColorTarget(gpu, target.va, 1280u, 720u);
            if (!dct) {
                dct = FindCachedColorTarget(gpu, target.va);
            }
            if (dct) {
                if (!dct->initialized || dct->key.width == 0u || dct->key.height == 0u ||
                    dct->key.width > 4096u || dct->key.height > 4096u ||
                    dct->layout == VK_IMAGE_LAYOUT_UNDEFINED ||
                    !IsSupportedRtReadbackFormat(dct->key.vk_format)) {
                    continue;
                }
                const VkImageLayout prev_layout = dct->layout;
                if (!TransitionColorTargetLayout(gpu, *dct, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT)) {
                    continue;
                }
                const uint64_t dbpp = RtReadbackBytesPerPixel(dct->key.vk_format);
                const VkDeviceSize dneed = static_cast<VkDeviceSize>(dct->key.width) * dct->key.height * dbpp;
                if (CopyImageToStagingAndWait(gpu, dct->image, dct->key.width, dct->key.height, dneed)) {
                    const uint8_t *dpx = static_cast<const uint8_t *>(gpu->staging_info.pMappedData);
                    LogRtSampleFromStaging(dpx, dct->key.width, dct->key.height, pres, target.va,
                                           dct->maxwell_format, dct->key.vk_format, target.label);
                    std::fflush(stderr);
                    WriteStagingPpmIfEnabled(target.ppm_prefix, pres, dpx, dct->key.width, dct->key.height,
                                             dct->key.vk_format);
                }
                RestoreColorTargetLayout(gpu, *dct, prev_layout);
                continue;
            }
            int att_idx = 0;
            CachedRenderTarget *drt = FindCachedRtAttachmentByGpuVa(gpu, target.va, att_idx, 1280u, 720u);
            if (!drt) {
                drt = FindCachedRtAttachmentByGpuVa(gpu, target.va, att_idx);
            }
            if (!drt || att_idx < 0 || static_cast<uint32_t>(att_idx) >= kMaxMrtCount ||
                !drt->initialized || drt->key.width == 0u || drt->key.height == 0u ||
                drt->key.width > 4096u || drt->key.height > 4096u ||
                GetRtAttachmentLayout(gpu, *drt, static_cast<uint32_t>(att_idx)) == VK_IMAGE_LAYOUT_UNDEFINED) {
                continue;
            }
            VkImage dimg = drt->color_images[att_idx];
            if (dimg == VK_NULL_HANDLE) {
                continue;
            }
            const VkFormat dv_fmt = drt->color_vk_formats[att_idx];
            if (!IsSupportedRtReadbackFormat(dv_fmt)) {
                continue;
            }
            const VkImageLayout prev_layout = GetRtAttachmentLayout(gpu, *drt, static_cast<uint32_t>(att_idx));
            if (!TransitionRtLayout(gpu, *drt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT)) {
                continue;
            }
            const uint64_t dbpp = RtReadbackBytesPerPixel(dv_fmt);
            const VkDeviceSize dneed = static_cast<VkDeviceSize>(drt->key.width) * drt->key.height * dbpp;
            if (CopyImageToStagingAndWait(gpu, dimg, drt->key.width, drt->key.height, dneed)) {
                const uint8_t *dpx = static_cast<const uint8_t *>(gpu->staging_info.pMappedData);
                LogRtSampleFromStaging(dpx, drt->key.width, drt->key.height, pres, target.va,
                                       drt->key.format, dv_fmt, target.label);
                std::fflush(stderr);
                WriteStagingPpmIfEnabled(target.ppm_prefix, pres, dpx, drt->key.width, drt->key.height, dv_fmt);
            }
            RestoreRtLayout(gpu, *drt, prev_layout);
        }
    }
}

void TraceReadbackRtPixels(
    EdenVkMaxwellGpu *gpu,
    VkImage src_image,
    uint32_t w,
    uint32_t h,
    uint64_t present_num,
    VkFormat src_format = VK_FORMAT_R8G8B8A8_UNORM,
    uint64_t rt_va = 0ULL,
    uint32_t rt_fmt = 0u
) {
    if (!gpu || !src_image || w == 0u || h == 0u || w > 4096u || h > 4096u ||
        !gpu->vk_ctx || !gpu->vk_ctx->device || !gpu->vk_ctx->graphics_queue) {
        return;
    }
    if (!IsSupportedRtReadbackFormat(src_format)) {
        if (GpuTraceEnabled()) {
            std::fprintf(
                stderr,
                "[GPU_TRACE] rt_pixels#%llu skipped format=%d dim=%ux%u\n",
                static_cast<unsigned long long>(present_num),
                static_cast<int>(src_format),
                w,
                h
            );
        }
        return;
    }
    const uint64_t bpp = RtReadbackBytesPerPixel(src_format);
    const VkDeviceSize need_bytes = static_cast<VkDeviceSize>(w) * h * bpp;
    if (!CopyImageToStagingAndWait(gpu, src_image, w, h, need_bytes)) {
        return;
    }

    const uint8_t *px = static_cast<const uint8_t *>(gpu->staging_info.pMappedData);
    const uint64_t total_px = static_cast<uint64_t>(w) * h;
    uint64_t nz_px = 0ULL;
    uint8_t max_r = 0u, max_g = 0u, max_b = 0u;
    for (uint64_t i = 0ULL; i < total_px; i++) {
        uint8_t r = 0u, g = 0u, b = 0u, a = 0u;
        DecodeStagingPixel(px, src_format, i, r, g, b, a);
        if (r > max_r) max_r = r;
        if (g > max_g) max_g = g;
        if (b > max_b) max_b = b;
        if (r > 4u || g > 4u || b > 4u) {
            nz_px++;
        }
    }
    std::fprintf(
        stderr,
        "[GPU_TRACE] rt_pixels#%llu dim=%ux%u total=%llu nz_px=%llu max_rgb=(%u,%u,%u)\n",
        static_cast<unsigned long long>(present_num),
        w,
        h,
        static_cast<unsigned long long>(total_px),
        static_cast<unsigned long long>(nz_px),
        max_r,
        max_g,
        max_b
    );
    if (IsTracked3dTraceFrame(gpu, present_num) ||
        src_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
        src_format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
        src_format == VK_FORMAT_R16G16B16A16_SFLOAT) {
        LogRtSampleFromStaging(px, w, h, present_num, rt_va, rt_fmt, src_format);
    }

    WriteStagingPpmIfEnabled("rt_present_", present_num, px, w, h, src_format);
}

void TraceLateFrameRtSamples(EdenVkMaxwellGpu *gpu, VkImage presented_img, uint64_t pres) {
    if (!gpu || !GpuTraceEnabled() || !IsTracked3dTraceFrame(gpu, pres)) {
        return;
    }
    std::vector<VkImage> sampled;
    if (presented_img != VK_NULL_HANDLE) {
        sampled.push_back(presented_img);
    }
    auto sample_ct = [&](CachedColorTarget &ct, uint64_t va_hint) {
        if (!ct.initialized || ct.key.width == 0u || ct.key.height == 0u ||
            ct.key.width > 4096u || ct.key.height > 4096u ||
            ct.layout == VK_IMAGE_LAYOUT_UNDEFINED || ct.image == VK_NULL_HANDLE) {
            return;
        }
        for (VkImage s : sampled) {
            if (s == ct.image) {
                return;
            }
        }
        if (!IsSupportedRtReadbackFormat(ct.key.vk_format)) {
            return;
        }
        const VkImageLayout prev_layout = ct.layout;
        if (!TransitionColorTargetLayout(gpu, ct, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT)) {
            return;
        }
        const uint64_t bpp = RtReadbackBytesPerPixel(ct.key.vk_format);
        const VkDeviceSize need_bytes = static_cast<VkDeviceSize>(ct.key.width) * ct.key.height * bpp;
        if (CopyImageToStagingAndWait(gpu, ct.image, ct.key.width, ct.key.height, need_bytes)) {
            const uint8_t *px = static_cast<const uint8_t *>(gpu->staging_info.pMappedData);
            const uint64_t va = (va_hint != 0ULL) ? va_hint : ct.key.addr;
            LogRtSampleFromStaging(px, ct.key.width, ct.key.height, pres, va,
                                   ct.maxwell_format, ct.key.vk_format);
        }
        RestoreColorTargetLayout(gpu, ct, prev_layout);
        sampled.push_back(ct.image);
    };
    auto sample_rt = [&](CachedRenderTarget &rt, uint32_t att_idx, uint64_t va_hint) {
        if (att_idx < kMaxMrtCount && !rt.owns_color[att_idx]) {
            if (CachedColorTarget *ct = FindCachedColorByKey(gpu, rt.color_keys[att_idx])) {
                sample_ct(*ct, (va_hint != 0ULL) ? va_hint : ct->key.addr);
                return;
            }
        }
        if (!rt.initialized || att_idx >= kMaxMrtCount ||
            rt.key.width == 0u || rt.key.height == 0u ||
            rt.key.width > 4096u || rt.key.height > 4096u ||
            rt.color_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            return;
        }
        VkImage img = rt.color_images[att_idx];
        if (img == VK_NULL_HANDLE) {
            return;
        }
        for (VkImage s : sampled) {
            if (s == img) {
                return;
            }
        }
        const VkFormat vk_fmt = rt.color_vk_formats[att_idx];
        if (!IsSupportedRtReadbackFormat(vk_fmt)) {
            return;
        }
        const VkImageLayout prev_layout = rt.color_layout;
        if (!TransitionRtLayout(gpu, rt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT)) {
            return;
        }
        const uint64_t bpp = RtReadbackBytesPerPixel(vk_fmt);
        const VkDeviceSize need_bytes = static_cast<VkDeviceSize>(rt.key.width) * rt.key.height * bpp;
        if (CopyImageToStagingAndWait(gpu, img, rt.key.width, rt.key.height, need_bytes)) {
            const uint8_t *px = static_cast<const uint8_t *>(gpu->staging_info.pMappedData);
            const uint64_t va = (va_hint != 0ULL) ? va_hint : rt.key.addr;
            LogRtSampleFromStaging(px, rt.key.width, rt.key.height, pres, va, rt.key.format, vk_fmt);
        }
        RestoreRtLayout(gpu, rt, prev_layout);
        sampled.push_back(img);
    };

    static constexpr uint64_t kPriorityRtVas[] = {
        0x5185c0000ULL,
        0x5125d0000ULL,
        0x511a60000ULL,
        0x511e30000ULL,
        0x512200000ULL,
    };
    for (uint64_t va : kPriorityRtVas) {
        if (CachedColorTarget *ct = FindCachedColorTarget(gpu, va)) {
            sample_ct(*ct, va);
            continue;
        }
        int att_idx = 0;
        if (CachedRenderTarget *rt = FindCachedRtAttachmentByGpuVa(gpu, va, att_idx);
            rt && att_idx >= 0) {
            sample_rt(*rt, static_cast<uint32_t>(att_idx), va);
        }
    }
    uint32_t extra_cnt = 0u;
    for (auto &[key, rt] : gpu->rt_cache) {
        if (extra_cnt >= 8u) {
            break;
        }
        if (rt.last_use_seq > gpu->trace.cream_start_use_seq &&
            !IsDepthOnlyCachedRt(rt) && key.format != 0u &&
            key.width > 64u && key.height > 64u) {
            const size_t before = sampled.size();
            sample_rt(rt, 0u, key.addr);
            if (sampled.size() > before) {
                extra_cnt++;
            }
        }
    }
    std::fflush(stderr);
}

int ApplyUploadMethod(EdenVkMaxwellGpu *gpu, uint32_t method, uint32_t value, bool bump_dma_gen = true) {
    switch (method) {
    case 0x0060u: gpu->i2m_line_len = value; return 0;
    case 0x0061u: gpu->i2m_line_cnt = value ? value : 1u; return 0;
    case 0x0062u:
        gpu->i2m_dst_addr = (gpu->i2m_dst_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        gpu->i2m_dirty_range = true;
        return 0;
    case 0x0063u:
        gpu->i2m_dst_addr = (gpu->i2m_dst_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        gpu->i2m_dirty_range = true;
        return 0;
    case 0x0064u: gpu->i2m_dst_pitch = value; return 0;
    case 0x0065u: gpu->i2m_dst_block_size = value; return 0;
    case 0x0066u: gpu->i2m_dst_width = value; return 0;
    case 0x0067u: gpu->i2m_dst_height = value; return 0;
    case 0x0068u: gpu->i2m_dst_depth = value ? value : 1u; return 0;
    case 0x0069u: gpu->i2m_dst_layer = value; return 0;
    case 0x006Au: gpu->i2m_dst_x = value; return 0;
    case 0x006Bu: gpu->i2m_dst_y = value; return 0;
    case 0x006Cu:
        gpu->i2m_cursor = 0u;
        gpu->i2m_is_linear = (value & 1u) != 0u;
        if (bump_dma_gen) {
            gpu->dma_generation++;
        }
        if (gpu->i2m_dst_addr != 0ULL) {
            uint64_t est_len = 0ULL;
            const uint32_t line_cnt = gpu->i2m_line_cnt ? gpu->i2m_line_cnt : 1u;
            if (gpu->i2m_is_linear) {
                if (gpu->i2m_line_len > 0u) {
                    const uint32_t pitch = gpu->i2m_dst_pitch ? gpu->i2m_dst_pitch : gpu->i2m_line_len;
                    est_len = (line_cnt > 1u && pitch > gpu->i2m_line_len)
                                  ? (static_cast<uint64_t>(line_cnt - 1u) * pitch + gpu->i2m_line_len)
                                  : (static_cast<uint64_t>(gpu->i2m_line_len) * line_cnt);
                }
            } else if (gpu->i2m_dst_width > 0u && gpu->i2m_dst_height > 0u) {
                const uint32_t gob_h = (gpu->i2m_dst_block_size >> 4) & 0xFu;
                const uint32_t gob_d = (gpu->i2m_dst_block_size >> 8) & 0xFu;
                est_len = ComputeBlockLinearSurfaceSize(
                    gpu->i2m_dst_width, gpu->i2m_dst_height, gpu->i2m_dst_depth, gob_h, gob_d);
            }
            if (est_len > 0ULL) {
                InvalidateBatchCachesForRange(gpu, gpu->i2m_dst_addr, est_len);
            } else {
                InvalidateAllBatchCaches(gpu);
            }
        }
        gpu->i2m_dirty_range = false;
        return 0;
    case 0x006Du: {
        if (gpu->i2m_dst_addr == 0u) {
            return 0;
        }
        if (gpu->i2m_dirty_range) {
            InvalidateBatchCachesForRange(gpu, gpu->i2m_dst_addr, 65536ULL);
            gpu->i2m_dirty_range = false;
        }
        const uint32_t line_len = gpu->i2m_line_len;
        const uint32_t line_cnt = gpu->i2m_line_cnt ? gpu->i2m_line_cnt : 1u;
        if (!gpu->i2m_is_linear && gpu->i2m_dst_width > 0u && gpu->i2m_dst_height > 0u) {
            const uint32_t eff_len = line_len ? line_len : gpu->i2m_dst_width;
            const uint64_t total_bytes = static_cast<uint64_t>(eff_len) * line_cnt;
            if (gpu->i2m_cursor >= total_bytes) {
                return 0;
            }
            const uint32_t nbytes = static_cast<uint32_t>(
                std::min<uint64_t>(4ULL, total_bytes - gpu->i2m_cursor));
            const uint32_t gob_h = (gpu->i2m_dst_block_size >> 4) & 0xFu;
            const uint32_t gob_d = (gpu->i2m_dst_block_size >> 8) & 0xFu;
            const uint32_t line = gpu->i2m_cursor / eff_len;
            const uint32_t col = gpu->i2m_cursor % eff_len;
            if (((gpu->i2m_dst_x + col) & 3u) == 0u && col + nbytes <= eff_len) {
                const size_t bl_off = ComputeBlockLinearOffset(
                    gpu->i2m_dst_x + col, gpu->i2m_dst_y + line, gpu->i2m_dst_layer,
                    gpu->i2m_dst_width, gpu->i2m_dst_height, gob_h, gob_d);
                (void)WriteToGpuVa(gpu, gpu->i2m_dst_addr + bl_off, &value, nbytes);
            } else {
                const uint8_t *bytes = reinterpret_cast<const uint8_t *>(&value);
                for (uint32_t b = 0u; b < nbytes; b++) {
                    const uint32_t pos = gpu->i2m_cursor + b;
                    const uint32_t bl_line = pos / eff_len;
                    const uint32_t bl_col = pos % eff_len;
                    const size_t bl_off = ComputeBlockLinearOffset(
                        gpu->i2m_dst_x + bl_col, gpu->i2m_dst_y + bl_line, gpu->i2m_dst_layer,
                        gpu->i2m_dst_width, gpu->i2m_dst_height, gob_h, gob_d);
                    (void)WriteToGpuVa(gpu, gpu->i2m_dst_addr + bl_off, &bytes[b], 1u);
                }
            }
            gpu->i2m_cursor += nbytes;
        } else {
            if (line_len == 0u) {
                (void)WriteToGpuVa(gpu, gpu->i2m_dst_addr + gpu->i2m_cursor, &value, sizeof(value));
                gpu->i2m_cursor += 4u;
            } else {
                const uint64_t total_bytes = static_cast<uint64_t>(line_len) * line_cnt;
                if (gpu->i2m_cursor >= total_bytes) {
                    return 0;
                }
                const uint32_t nbytes = static_cast<uint32_t>(
                    std::min<uint64_t>(4ULL, total_bytes - gpu->i2m_cursor));
                const uint32_t pitch = gpu->i2m_dst_pitch ? gpu->i2m_dst_pitch : line_len;
                if (line_cnt <= 1u || pitch == line_len) {
                    (void)WriteToGpuVa(gpu, gpu->i2m_dst_addr + gpu->i2m_cursor, &value, nbytes);
                } else {
                    const uint32_t line = gpu->i2m_cursor / line_len;
                    const uint32_t col = gpu->i2m_cursor % line_len;
                    if (col + nbytes <= line_len) {
                        const uint64_t off = static_cast<uint64_t>(line) * pitch + col;
                        (void)WriteToGpuVa(gpu, gpu->i2m_dst_addr + off, &value, nbytes);
                    } else {
                        const uint8_t *bytes = reinterpret_cast<const uint8_t *>(&value);
                        for (uint32_t b = 0u; b < nbytes; b++) {
                            const uint32_t pos = gpu->i2m_cursor + b;
                            const uint32_t pline = pos / line_len;
                            const uint32_t pcol = pos % line_len;
                            const uint64_t off = static_cast<uint64_t>(pline) * pitch + pcol;
                            (void)WriteToGpuVa(gpu, gpu->i2m_dst_addr + off, &bytes[b], 1u);
                        }
                    }
                }
                gpu->i2m_cursor += nbytes;
            }
        }
        if (GpuTraceEnabled()) {
            gpu->trace.i2m_writes++;
        }
        return 0;
    }
    default:
        return 0;
    }
}

void InitMaxwellDefaultRegs(EdenVkMaxwellGpu *gpu) noexcept {
    if (!gpu) {
        return;
    }
    auto set_default = [gpu](uint32_t method, uint32_t value) noexcept {
        if (method < gpu->shadow_ram.size()) {
            gpu->shadow_ram[method] = value;
        }
        if (method < gpu->mme_shadow_regs.size()) {
            gpu->mme_shadow_regs[method] = value;
        }
    };
    set_default(0x0487u, 1u);      /* rt_control */
    set_default(0x04C3u, 0x0207u); /* depth_func */
    set_default(0x04C5u, 0x0207u); /* alpha_test_func */
    set_default(0x054Eu, 1u);      /* zeta_enable */
    set_default(0x0556u, 1u);      /* render_enable.mode */
    set_default(0x056Eu, 1u);      /* framebuffer_srgb */
    set_default(0x0647u, 0x0901u); /* front_face */
    set_default(0x0648u, 0x0405u); /* cull_face */
    set_default(0x064Bu, 1u);      /* viewport_scale_offset_enabled */
    for (uint32_t i = 0u; i < kMaxMrtCount; i++) {
        set_default(0x0680u + i, 0x1111u); /* color_mask[0..7] */
    }
}

int ApplyMaxwellMethod(EdenVkMaxwellGpu *gpu, uint32_t method, uint32_t value) {
    const bool trace_on = GpuTraceEnabled();
    if (trace_on) {
        gpu->trace.maxwell3d_methods++;
    }
    if (method == 0x0049u) {
        gpu->shadow_ram_control = value & 3u;
        gpu->mme_shadow_regs[0x0049u] = value;
        if (trace_on) {
            switch (gpu->shadow_ram_control) {
            case 0u:
            case 1u:
                gpu->trace.shadow_track_sets++;
                break;
            case 2u:
                gpu->trace.shadow_pass_sets++;
                break;
            case 3u:
                gpu->trace.shadow_replay_sets++;
                break;
            default:
                break;
            }
        }
        return 0;
    }
    if (method < gpu->shadow_ram.size()) {
        if (gpu->shadow_ram_control == 0u || gpu->shadow_ram_control == 1u) {
            gpu->shadow_ram[method] = value;
        } else if (gpu->shadow_ram_control == 3u) {
            value = gpu->shadow_ram[method];
            if (trace_on) {
                gpu->trace.shadow_replayed_writes++;
            }
        }
    }
    if (method < gpu->mme_shadow_regs.size()) {
        gpu->mme_shadow_regs[method] = value;
    }

    /* Maxwell 3D Inline-To-Memory Upload: 0x0060..0x006D */
    if (method >= 0x0060u && method <= 0x006Du) {
        return ApplyUploadMethod(gpu, method, value);
    }

    /* MRT descriptors: 0x0200..0x027F (8 targets x 16 methods) */
    if (method >= 0x0200u && method < 0x0280u) {
        const uint32_t rt_idx = (method - 0x0200u) >> 4;
        const uint32_t field = (method - 0x0200u) & 0xFu;
        if (rt_idx < kMaxMrtCount) {
            if ((gpu->clear_color_pending || gpu->clear_depth_pending) && field <= 8u) {
                (void)ExecuteRenderPass(gpu, false, false);
            }
            auto &rt = gpu->rts[rt_idx];
            bool rt_changed = false;
            switch (field) {
            case 0u: {
                const uint64_t next = (rt.addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
                rt_changed = (next != rt.addr);
                rt.addr = next;
                break;
            }
            case 1u: {
                const uint64_t next = (rt.addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
                rt_changed = (next != rt.addr);
                rt.addr = next;
                break;
            }
            case 2u: rt_changed = (value != rt.width); rt.width = value; break;
            case 3u: rt_changed = (value != rt.height); rt.height = value; break;
            case 4u: rt_changed = (value != rt.format); rt.format = value; break;
            case 5u: rt.tile_mode = value; break;
            case 6u: rt.array_mode = value; break;
            case 7u: rt.layer_stride = value; break;
            case 8u: rt.base_layer = value; break;
            default: break;
            }
            if (rt_idx == 0u) {
                gpu->rt_addr = rt.addr;
                gpu->rt_width = rt.width;
                gpu->rt_height = rt.height;
                gpu->rt_format = rt.format;
                if (trace_on) {
                    gpu->trace.rt0_sets++;
                    gpu->trace.last_rt0_addr = rt.addr;
                    gpu->trace.last_rt0_w = rt.width;
                    gpu->trace.last_rt0_h = rt.height;
                    gpu->trace.last_rt0_fmt = rt.format;
                }
            }
            if (rt_changed && field <= 4u) {
                gpu->rt_state_clean = false;
            }
        }
        return 0;
    }

    /* Viewports: 0x0280..0x02FF (16 viewports x 8 methods) */
    if (method >= 0x0280u && method < 0x0300u) {
        const uint32_t vp_idx = (method - 0x0280u) >> 3;
        const uint32_t field = (method - 0x0280u) & 7u;
        if (vp_idx < gpu->viewports.size() && field <= 6u) {
            auto &vp = gpu->viewports[vp_idx];
            if (field == 6u) {
                vp.swizzle_y = (value >> 4) & 7u;
            } else {
                float f = 0.0f;
                std::memcpy(&f, &value, sizeof(f));
                switch (field) {
                case 0u: vp.scale_x = f; break;
                case 1u: vp.scale_y = f; break;
                case 2u: vp.scale_z = f; break;
                case 3u: vp.translate_x = f; break;
                case 4u: vp.translate_y = f; break;
                case 5u: vp.translate_z = f; break;
                default: break;
                }
                vp.written = true;
            }
        }
        return 0;
    }

    /* Scissors: 0x0380..0x03BF (16 scissors x 4 methods) */
    if (method >= 0x0380u && method < 0x03C0u) {
        const uint32_t sc_idx = (method - 0x0380u) >> 2;
        const uint32_t field = (method - 0x0380u) & 3u;
        if (sc_idx < gpu->scissors.size()) {
            auto &sc = gpu->scissors[sc_idx];
            if (field == 0u) {
                sc.enable = (value & 1u) != 0u;
            } else if (field == 1u) {
                sc.min_x = value & 0xFFFFu;
                sc.max_x = (value >> 16) & 0xFFFFu;
            } else if (field == 2u) {
                sc.min_y = value & 0xFFFFu;
                sc.max_y = (value >> 16) & 0xFFFFu;
            }
        }
        return 0;
    }

    /* Vertex attribute formats: 0x0458..0x0477 (32 attributes) */
    if (method >= 0x0458u && method <= 0x0477u) {
        const uint32_t loc = method - 0x0458u;
        gpu->vertex_attrib_format[loc] = value;
        gpu->vertex_attrib_written[loc] = true;
        return 0;
    }

    /* Per-RT blend enable: 0x04D8..0x04DF */
    if (method >= 0x04D8u && method <= 0x04DFu) {
        gpu->blend_enable[method - 0x04D8u] = (value & 1u) != 0u;
        return 0;
    }

    /* Vertex stream instancing: 0x0620..0x062F (16 streams) */
    if (method >= 0x0620u && method <= 0x062Fu) {
        gpu->vbs[method - 0x0620u].is_instanced = (value != 0u);
        return 0;
    }

    /* Per-RT color write masks: 0x0680..0x0687 (8 render targets) */
    if (method >= 0x0680u && method <= 0x0687u) {
        const uint32_t rt_i = method - 0x0680u;
        if (gpu->color_mask[rt_i] != value) {
            gpu->color_mask[rt_i] = value;
            gpu->rt_state_clean = false;
        }
        return 0;
    }

    /* 16 vertex streams: 0x0700..0x073F (stride/enable, addr_hi, addr_lo, frequency/divisor) */
    if (method >= 0x0700u && method < 0x0740u) {
        const uint32_t stream = (method - 0x0700u) >> 2;
        const uint32_t field = (method - 0x0700u) & 3u;
        auto &vs = gpu->vbs[stream];
        switch (field) {
        case 0u:
            vs.stride = value & 0xFFFu;
            vs.enabled = ((value & (1u << 12)) != 0u) || (vs.stride != 0u);
            break;
        case 1u:
            vs.addr = (vs.addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
            break;
        case 2u:
            vs.addr = (vs.addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
            break;
        case 3u:
            vs.divisor = value; /* frequency, NOT buffer limit */
            break;
        default:
            break;
        }
        return 0;
    }

    /* Per-RT blend states: 0x0780..0x07BF (8 targets x 8 words) */
    if (method >= 0x0780u && method < 0x07C0u) {
        const uint32_t rt = (method - 0x0780u) >> 3;
        const uint32_t field = (method - 0x0780u) & 7u;
        auto &rb = gpu->rt_blend[rt];
        switch (field) {
        case 0u: rb.separate_alpha = (value & 1u) != 0u; break;
        case 1u: rb.color_op = value; break;
        case 2u: rb.color_src = value; break;
        case 3u: rb.color_dst = value; break;
        case 4u: rb.alpha_op = value; break;
        case 5u: rb.alpha_src = value; break;
        case 6u: rb.alpha_dst = value; break;
        default: break;
        }
        return 0;
    }

    /* 16 vertex stream limits: 0x07C0..0x07DF (limit_hi, limit_lo) */
    if (method >= 0x07C0u && method < 0x07E0u) {
        const uint32_t stream = (method - 0x07C0u) >> 1;
        const uint32_t field = (method - 0x07C0u) & 1u;
        auto &vs = gpu->vbs[stream];
        if (field == 0u) {
            vs.limit_addr = (vs.limit_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        } else {
            vs.limit_addr = (vs.limit_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        }
        return 0;
    }

    /* Shader program slots: 0x0800..0x085F */
    if (method >= 0x0800u && method < 0x0860u && ((method - 0x0800u) & 0xFu) <= 1u) {
        const uint32_t slot = (method - 0x0800u) >> 4;
        const uint32_t field = (method - 0x0800u) & 0xFu;
        if (slot < gpu->stages.size()) {
            if (field == 0u) {
                gpu->stages[slot].enabled = (slot == 1u) ? true : ((value & 1u) != 0u);
                const uint32_t raw_type = (value >> 4) & 0xFu;
                gpu->stages[slot].type = (raw_type != 0u || slot == 0u) ? raw_type : slot;
            } else {
                gpu->stages[slot].offset = value;
                if (slot == 1u) {
                    gpu->stages[1].enabled = true;
                    gpu->stages[1].type = 1u;
                }
            }
            if (trace_on) {
                gpu->trace.shader_stage_sets++;
                if (gpu->trace.logged_stage_writes < 16u) {
                    gpu->trace.logged_stage_writes++;
                    std::fprintf(
                        stderr,
                        "[GPU_TRACE] stg#%u m=0x%x slot=%u field=%u val=0x%08x\n",
                        gpu->trace.logged_stage_writes,
                        method,
                        slot,
                        field,
                        value
                    );
                }
            }
        }
        return 0;
    }

    switch (method) {
    case 0x00B2u: { /* INCREMENT_SYNCPOINT */
        const uint32_t sp_id = value & 0xFFu;
        if (sp_id < gpu->syncpoints.size()) {
            gpu->syncpoints[sp_id]++;
        }
        return 0;
    }
    case 0x035Du:
        gpu->vertex_first = value;
        return 0;
    case 0x035Eu:
        gpu->vertex_count = value;
        return 0;
    case 0x035Fu:
        gpu->depth_mode_zero_to_one = (value & 1u) != 0u;
        return 0;
    case 0x0360u:
    case 0x0361u:
    case 0x0362u:
    case 0x0363u: {
        float f = 0.0f;
        std::memcpy(&f, &value, sizeof(f));
        gpu->clear_color[method - 0x0360u] = f;
        return 0;
    }
    case 0x0364u: {
        float d = 1.0f;
        std::memcpy(&d, &value, sizeof(d));
        gpu->clear_depth = d;
        return 0;
    }
    case 0x03E4u: {
        const bool next_common = (value & 1u) != 0u;
        if (gpu->color_mask_common != next_common) {
            gpu->color_mask_common = next_common;
            gpu->rt_state_clean = false;
        }
        return 0;
    }
    case 0x03F8u: {
        if (gpu->clear_color_pending || gpu->clear_depth_pending) {
            (void)ExecuteRenderPass(gpu, false, false);
        }
        const uint64_t next_da = (gpu->depth_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        if (gpu->depth_addr != next_da) {
            gpu->depth_addr = next_da;
            gpu->rt_state_clean = false;
        }
        return 0;
    }
    case 0x03F9u: {
        if (gpu->clear_color_pending || gpu->clear_depth_pending) {
            (void)ExecuteRenderPass(gpu, false, false);
        }
        const uint64_t next_da = (gpu->depth_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        if (gpu->depth_addr != next_da) {
            gpu->depth_addr = next_da;
            gpu->rt_state_clean = false;
        }
        return 0;
    }
    case 0x03FAu:
        if (gpu->clear_color_pending || gpu->clear_depth_pending) {
            (void)ExecuteRenderPass(gpu, false, false);
        }
        if (gpu->depth_format != value) {
            gpu->depth_format = value;
            gpu->rt_state_clean = false;
        }
        return 0;
    case 0x03FBu:
        gpu->depth_tile_mode = value;
        return 0;
    case 0x03FCu:
        gpu->depth_array_mode = value;
        return 0;
    case 0x03FDu:
        gpu->surface_clip_x = value & 0xFFFFu;
        gpu->surface_clip_w = (value >> 16) & 0xFFFFu;
        return 0;
    case 0x03FEu:
        gpu->surface_clip_y = value & 0xFFFFu;
        gpu->surface_clip_h = (value >> 16) & 0xFFFFu;
        return 0;
    case 0x043Eu:
        gpu->clear_control = value;
        return 0;
    case 0x0487u:
        if (value != gpu->rt_control) {
            if (gpu->clear_color_pending || gpu->clear_depth_pending) {
                (void)ExecuteRenderPass(gpu, false, false);
            }
            gpu->rt_control = value;
            gpu->rt_state_clean = false;
        }
        return 0;
    case 0x048Au:
        if (gpu->clear_color_pending || gpu->clear_depth_pending) {
            (void)ExecuteRenderPass(gpu, false, false);
        }
        if (gpu->depth_width != value) {
            gpu->depth_width = value;
            gpu->rt_state_clean = false;
        }
        return 0;
    case 0x048Bu:
        if (gpu->clear_color_pending || gpu->clear_depth_pending) {
            (void)ExecuteRenderPass(gpu, false, false);
        }
        if (gpu->depth_height != value) {
            gpu->depth_height = value;
            gpu->rt_state_clean = false;
        }
        return 0;
    case 0x048Du:
        gpu->sampler_binding_via_header = (value & 1u) != 0u;
        return 0;
    case 0x04B3u: {
        const bool next_dte = (value & 1u) != 0u;
        if (gpu->depth_test_enable != next_dte) {
            gpu->depth_test_enable = next_dte;
            gpu->rt_state_clean = false;
        }
        return 0;
    }
    case 0x04B9u:
        gpu->blend_per_target = (value & 1u) != 0u;
        return 0;
    case 0x04BAu:
        gpu->depth_write_enable = (value & 1u) != 0u;
        return 0;
    case 0x04BBu:
        gpu->alpha_test_enabled = (value != 0u);
        return 0;
    case 0x04C3u:
        gpu->depth_func = value;
        return 0;
    case 0x04C4u:
        std::memcpy(&gpu->alpha_test_ref, &value, sizeof(float));
        return 0;
    case 0x04C5u:
        gpu->alpha_test_func = value;
        return 0;
    case 0x04C7u:
    case 0x04C8u:
    case 0x04C9u:
    case 0x04CAu: {
        float f = 0.0f;
        std::memcpy(&f, &value, sizeof(f));
        gpu->blend_constants[method - 0x04C7u] = f;
        return 0;
    }
    case 0x04CFu:
        gpu->common_blend.separate_alpha = (value & 1u) != 0u;
        return 0;
    case 0x04D0u:
        gpu->common_blend.color_op = value;
        return 0;
    case 0x04D1u:
        gpu->common_blend.color_src = value;
        return 0;
    case 0x04D2u:
        gpu->common_blend.color_dst = value;
        return 0;
    case 0x04D3u:
        gpu->common_blend.alpha_op = value;
        return 0;
    case 0x04D4u:
        gpu->common_blend.alpha_src = value;
        return 0;
    case 0x04D6u:
        gpu->common_blend.alpha_dst = value;
        return 0;
    case 0x04D7u:
        gpu->single_rop_control_enable = (value & 1u) != 0u;
        return 0;
    case 0x04EBu:
        gpu->window_origin_mode = value & 1u;
        gpu->window_origin_flip_y = (value >> 4) & 1u;
        return 0;
    case 0x04ECu: /* line_width_smooth */
        return 0;
    case 0x050Du:
        gpu->vb_element_base = static_cast<int32_t>(value);
        return 0;
    case 0x050Eu:
        gpu->base_instance = value;
        return 0;
    case 0x054Eu: { /* zeta_enable */
        const bool next_ze = (value & 1u) != 0u;
        if (gpu->depth_target_enable != next_ze) {
            gpu->depth_target_enable = next_ze;
            gpu->rt_state_clean = false;
        }
        return 0;
    }
    case 0x0554u:
        gpu->render_enable_addr = (gpu->render_enable_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x0555u:
        gpu->render_enable_addr = (gpu->render_enable_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x0556u:
        gpu->render_enable_mode = value;
        return 0;
    case 0x0557u:
        gpu->tsc_addr = (gpu->tsc_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x0558u:
        gpu->tsc_addr = (gpu->tsc_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x0559u:
        gpu->tsc_limit = value;
        return 0;
    case 0x055Du:
        gpu->tic_addr = (gpu->tic_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x055Eu:
        gpu->tic_addr = (gpu->tic_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x055Fu:
        gpu->tic_limit = value;
        return 0;
    case 0x056Eu: {
        const bool next_srgb = (value != 0u);
        if (gpu->framebuffer_srgb != next_srgb) {
            gpu->framebuffer_srgb = next_srgb;
            gpu->rt_state_clean = false;
        }
        return 0;
    }
    case 0x0582u:
        gpu->shader_region = (gpu->shader_region & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x0583u:
        gpu->shader_region = (gpu->shader_region & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x0585u: /* vertex_end_gl (draw.end) */
        if (GpuTraceEnabled()) {
            gpu->trace.draw_end_calls++;
        }
        if (gpu->draw_begin_active && !gpu->draw_indexed_in_begin) {
            gpu->draw_begin_active = false;
            return ExecuteRenderPass(gpu, true, false);
        }
        gpu->draw_begin_active = false;
        gpu->draw_indexed_in_begin = false;
        return 0;
    case 0x0586u: { /* vertex_begin_gl (draw.begin with topology) */
        gpu->draw_topology = value & 0xFFFFu;
        gpu->draw_begin_active = true;
        gpu->draw_indexed_in_begin = false;
        const bool inst_next = ((value >> 26) & 1u) != 0u;
        const bool inst_cont = ((value >> 27) & 1u) != 0u;
        if (inst_next) {
            gpu->draw_instance_offset++;
        } else if (!inst_cont) {
            gpu->draw_instance_offset = 0u;
        }
        return 0;
    }
    case 0x05F2u:
        gpu->index_addr = (gpu->index_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x05F3u:
        gpu->index_addr = (gpu->index_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x05F4u:
        gpu->index_limit = (gpu->index_limit & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x05F5u:
        gpu->index_limit = (gpu->index_limit & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x05F6u:
        gpu->index_format = value;
        return 0;
    case 0x05F7u:
        gpu->index_first = value;
        return 0;
    case 0x05F8u:
        if (GpuTraceEnabled()) {
            gpu->trace.draw_idx_calls++;
        }
        gpu->index_count = value;
        gpu->draw_indexed_in_begin = true;
        return ExecuteRenderPass(gpu, true, true);
    case 0x0646u:
        gpu->cull_enable = (value & 1u) != 0u;
        return 0;
    case 0x0647u:
        gpu->front_face = value;
        return 0;
    case 0x0648u:
        gpu->cull_face = value;
        return 0;
    case 0x064Bu:
        gpu->viewport_scale_offset_enabled = (value != 0u);
        return 0;
    case 0x0651u:
        gpu->render_enable_override = value;
        return 0;
    case 0x0674u: {
        const bool want_color = (value & 0x3Cu) != 0u;
        const bool want_depth = (value & 0x01u) != 0u;
        const bool use_scissor_now =
            ((gpu->clear_control & (1u << 8)) != 0u) && gpu->scissors[0].enable;
        const bool scissor_differs =
            (gpu->clear_color_pending || gpu->clear_depth_pending) &&
            (use_scissor_now != gpu->pending_clear_use_scissor ||
             (use_scissor_now &&
              (gpu->scissors[0].min_x != gpu->pending_clear_scissor.min_x ||
               gpu->scissors[0].max_x != gpu->pending_clear_scissor.max_x ||
               gpu->scissors[0].min_y != gpu->pending_clear_scissor.min_y ||
               gpu->scissors[0].max_y != gpu->pending_clear_scissor.max_y)));
        if ((gpu->clear_color_pending && want_color) ||
            (gpu->clear_depth_pending && want_depth) ||
            scissor_differs) {
            if (ExecuteRenderPass(gpu, false, false) != 0) {
                return -1;
            }
        }
        if (want_color) {
            gpu->clear_color_pending = true;
            gpu->clear_rt_index = (value >> 6) & 0xFu;
            gpu->pending_clear_color = gpu->clear_color;
        }
        if (want_depth) {
            gpu->clear_depth_pending = true;
            gpu->pending_clear_depth = gpu->clear_depth;
        }
        if (want_color || want_depth) {
            gpu->pending_clear_use_scissor = use_scissor_now;
            gpu->pending_clear_scissor = gpu->scissors[0];
            gpu->pending_clear_clip_h = gpu->surface_clip_h;
            gpu->pending_clear_origin_mode = gpu->window_origin_mode;
        }
        if (GpuTraceEnabled()) {
            gpu->trace.clear_calls++;
            for (size_t ci = 0u; ci < 4u; ci++) {
                gpu->trace.last_clear_rgba[ci] = gpu->clear_color[ci];
            }
            const uint32_t rt_i = (value >> 6) & 0xFu;
            uint64_t rt_va = 0ULL;
            if (rt_i < kMaxMrtCount) {
                rt_va = (rt_i == 0u && gpu->rts[0].addr == 0ULL) ? gpu->rt_addr : gpu->rts[rt_i].addr;
            }
            if (gpu->trace.present_calls == 1499ULL && gpu->trace.logged_f1500_lines < 150u) {
                gpu->trace.logged_f1500_lines++;
                std::fprintf(
                    stderr,
                    "[GPU_TRACE] f1500_clear val=0x%x cc=0x%x rgba=(%.2f,%.2f,%.2f,%.2f) rt%u=0x%llx\n",
                    value,
                    gpu->clear_control,
                    static_cast<double>(gpu->clear_color[0]),
                    static_cast<double>(gpu->clear_color[1]),
                    static_cast<double>(gpu->clear_color[2]),
                    static_cast<double>(gpu->clear_color[3]),
                    rt_i,
                    static_cast<unsigned long long>(rt_va)
                );
                std::fflush(stderr);
            }
            RecordCreamEvent(gpu, 1u, value, gpu->clear_control, rt_i, 0u,
                             rt_va, 0ULL, gpu->clear_color.data());
        }
        return 0;
    }
    case 0x06C0u:
        gpu->query_addr = (gpu->query_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x06C1u:
        gpu->query_addr = (gpu->query_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x06C2u:
        gpu->query_seq = value;
        return 0;
    case 0x06C3u: {
        const uint32_t mode = value & 3u;
        if (mode == 0u && gpu->query_addr != 0u) {
            const bool is_short = ((value >> 28) & 1u) != 0u;
            if (is_short) {
                (void)WriteToGpuVa(gpu, gpu->query_addr, &gpu->query_seq, sizeof(gpu->query_seq));
                InvalidateBatchCachesForRange(gpu, gpu->query_addr, sizeof(gpu->query_seq));
            } else {
                const uint64_t ts = gpu->query_timestamp_counter++;
                const uint32_t payload[4] = {
                    gpu->query_seq,
                    0u,
                    static_cast<uint32_t>(ts & 0xFFFFFFFFULL),
                    static_cast<uint32_t>(ts >> 32),
                };
                (void)WriteToGpuVa(gpu, gpu->query_addr, payload, sizeof(payload));
                InvalidateBatchCachesForRange(gpu, gpu->query_addr, sizeof(payload));
            }
        }
        return 0;
    }
    case 0x08E0u:
        gpu->cb_selector_size = value;
        return 0;
    case 0x08E1u:
        gpu->cb_selector_addr = (gpu->cb_selector_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        gpu->cb_inline_dirty = true;
        return 0;
    case 0x08E2u:
        gpu->cb_selector_addr = (gpu->cb_selector_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        gpu->cb_inline_dirty = true;
        return 0;
    case 0x08E3u: /* CB_POS */
        gpu->cb_pos = value;
        gpu->cb_inline_dirty = true;
        return 0;
    case 0x08E4u:
    case 0x08E5u:
    case 0x08E6u:
    case 0x08E7u:
    case 0x08E8u:
    case 0x08E9u:
    case 0x08EAu:
    case 0x08EBu:
    case 0x08ECu:
    case 0x08EDu:
    case 0x08EEu:
    case 0x08EFu:
    case 0x08F0u:
    case 0x08F1u:
    case 0x08F2u:
    case 0x08F3u: /* LOAD_INLINE_DATA */
        if (gpu->cb_selector_addr != 0u && gpu->cb_selector_addr <= UINT64_MAX - gpu->cb_pos) {
            const uint64_t dst_va = gpu->cb_selector_addr + gpu->cb_pos;
            if (gpu->cb_inline_dirty || dst_va + sizeof(value) > gpu->cb_inline_dirty_end) {
                const uint64_t span = gpu->cb_selector_size
                                          ? std::min<uint64_t>(gpu->cb_selector_size, kUboSlotSize)
                                          : 4096ULL;
                InvalidateBatchCachesForRange(gpu, dst_va, span);
                gpu->cb_inline_dirty = false;
                gpu->cb_inline_dirty_end =
                    (dst_va > UINT64_MAX - span) ? UINT64_MAX : (dst_va + span);
            }
            (void)WriteToGpuVa(gpu, dst_va, &value, sizeof(value));
            gpu->cb_pos += 4u;
        }
        return 0;
    case 0x0904u:
    case 0x090Cu:
    case 0x0914u:
    case 0x091Cu:
    case 0x0924u: {
        const uint32_t st = (method - 0x0904u) >> 3;
        const uint32_t slot = (value >> 4) & 0x1Fu;
        if (st < gpu->cbufs.size() && slot < gpu->cbufs[st].size()) {
            auto &cb = gpu->cbufs[st][slot];
            const bool en = (value & 1u) != 0u;
            if (cb.enabled != en || cb.addr != gpu->cb_selector_addr || cb.size != gpu->cb_selector_size) {
                cb.enabled = en;
                cb.addr = gpu->cb_selector_addr;
                cb.size = gpu->cb_selector_size;
                gpu->tex_cbuf_cache[st][slot].valid = false;
            }
        }
        return 0;
    }
    case 0x0982u:
        gpu->tex_cbuf_index = value & 0x1Fu;
        return 0;
    default:
        if (GpuTraceEnabled() && gpu->trace.present_calls >= 1200ULL &&
            gpu->trace.late_unhandled_cnt < 24u) {
            bool seen = false;
            for (uint32_t ui = 0u; ui < gpu->trace.late_unhandled_cnt; ui++) {
                if (gpu->trace.late_unhandled_methods[ui] == method) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                gpu->trace.late_unhandled_methods[gpu->trace.late_unhandled_cnt++] = method;
                std::fprintf(
                    stderr,
                    "[GPU_TRACE] late_unhandled_3d m=0x%04x val=0x%x pres=%llu\n",
                    method,
                    value,
                    static_cast<unsigned long long>(gpu->trace.present_calls)
                );
            }
        }
        if (GpuTraceEnabled() && gpu->trace.present_calls >= 1700ULL &&
            gpu->trace.late2_unhandled_cnt < 32u) {
            bool seen2 = false;
            for (uint32_t ui = 0u; ui < gpu->trace.late2_unhandled_cnt; ui++) {
                if (gpu->trace.late2_unhandled_methods[ui] == method) {
                    seen2 = true;
                    break;
                }
            }
            if (!seen2) {
                gpu->trace.late2_unhandled_methods[gpu->trace.late2_unhandled_cnt++] = method;
                std::fprintf(
                    stderr,
                    "[GPU_TRACE] late2_unhandled_3d m=0x%04x val=0x%x pres=%llu\n",
                    method,
                    value,
                    static_cast<unsigned long long>(gpu->trace.present_calls)
                );
                std::fflush(stderr);
            }
        }
        return 0;
    }
}

uint32_t MmeAlu(uint32_t op, uint32_t a, uint32_t b) noexcept {
    switch (op & 0x1Fu) {
    case 0u: return a + b;
    case 1u: return a + b + 1u;
    case 2u: return a - b;
    case 3u: return a - b - 1u;
    case 8u: return a ^ b;
    case 9u: return a | b;
    case 10u: return a & b;
    case 11u: return a & ~b;   /* AndNot */
    case 12u: return ~(a & b); /* Nand */
    default: return a;
    }
}

struct MmeCoalescedDraw {
    bool active = false;
    bool in_begin = false;
    bool indexed = false;
    bool got_count = false;
    uint32_t topology = 0u;
    uint32_t index_first = 0u;
    uint32_t index_count = 0u;
    uint32_t vertex_first = 0u;
    uint32_t vertex_count = 0u;
    uint32_t instances = 0u;
    uint32_t start_offset = 0u;
};

int MmeFlushCoalesced(EdenVkMaxwellGpu *gpu, MmeCoalescedDraw &coal) {
    if (!coal.active || coal.instances == 0u) {
        coal = {};
        return 0;
    }
    const uint32_t prev_inst_cnt = gpu->instance_count;
    gpu->draw_topology = coal.topology;
    gpu->draw_instance_offset = coal.start_offset;
    gpu->instance_count = coal.instances;
    gpu->draw_begin_active = false;
    gpu->draw_indexed_in_begin = false;
    if (coal.indexed) {
        gpu->index_first = coal.index_first;
        gpu->index_count = coal.index_count;
    } else {
        gpu->vertex_first = coal.vertex_first;
        gpu->vertex_count = coal.vertex_count;
    }
    const int rc = ExecuteRenderPass(gpu, true, coal.indexed);
    gpu->instance_count = prev_inst_cnt;
    gpu->draw_instance_offset = coal.start_offset + coal.instances - 1u;
    coal = {};
    return rc;
}

int MmeSendMethod(
    EdenVkMaxwellGpu *gpu,
    MmeCoalescedDraw &coal,
    uint32_t m,
    uint32_t val,
    uint32_t &emitted_here,
    bool trace_on
) {
    if (trace_on) {
        gpu->trace.mme_emitted_methods++;
        emitted_here++;
    }

    auto fallback_from_begin = [&]() -> int {
        const uint32_t saved_topo = coal.topology;
        const bool had_insts = (coal.instances > 0u);
        const uint32_t saved_dio = coal.start_offset + coal.instances;
        if (int rc = MmeFlushCoalesced(gpu, coal); rc != 0) {
            return rc;
        }
        gpu->draw_topology = saved_topo;
        gpu->draw_begin_active = true;
        gpu->draw_indexed_in_begin = false;
        gpu->draw_instance_offset = had_insts ? saved_dio : gpu->draw_instance_offset;
        return 0;
    };

    if (m == 0x0586u) {
        const uint32_t topo = val & 0xFFFFu;
        const bool inst_next = ((val >> 26) & 1u) != 0u;
        const bool inst_cont = ((val >> 27) & 1u) != 0u;
        if (coal.active && !coal.in_begin && inst_next && topo == coal.topology) {
            coal.in_begin = true;
            coal.got_count = false;
            return 0;
        }
        if (int rc = MmeFlushCoalesced(gpu, coal); rc != 0) {
            return rc;
        }
        const uint32_t next_dio = inst_next
            ? (gpu->draw_instance_offset + 1u)
            : (inst_cont ? gpu->draw_instance_offset : 0u);
        coal = {};
        coal.active = true;
        coal.in_begin = true;
        coal.topology = topo;
        coal.start_offset = next_dio;
        gpu->draw_topology = topo;
        gpu->draw_instance_offset = next_dio;
        return 0;
    }

    if (coal.active && coal.in_begin) {
        if (m == 0x05F7u) {
            if (coal.instances == 0u) {
                coal.index_first = val;
                gpu->index_first = val;
                return 0;
            }
            if (coal.indexed && val == coal.index_first) {
                return 0;
            }
            if (int rc = fallback_from_begin(); rc != 0) {
                return rc;
            }
            return ApplyMaxwellMethod(gpu, m, val);
        }
        if (m == 0x05F8u) {
            if (coal.instances == 0u && !coal.got_count) {
                coal.indexed = true;
                coal.index_first = gpu->index_first;
                coal.index_count = val;
                coal.got_count = true;
                gpu->index_count = val;
                if (trace_on) {
                    gpu->trace.draw_idx_calls++;
                }
                return 0;
            }
            if (coal.indexed && !coal.got_count &&
                val == coal.index_count && gpu->index_first == coal.index_first) {
                coal.got_count = true;
                if (trace_on) {
                    gpu->trace.draw_idx_calls++;
                }
                return 0;
            }
            if (int rc = fallback_from_begin(); rc != 0) {
                return rc;
            }
            return ApplyMaxwellMethod(gpu, m, val);
        }
        if (m == 0x035Du) {
            if (coal.instances == 0u) {
                coal.vertex_first = val;
                gpu->vertex_first = val;
                return 0;
            }
            if (!coal.indexed && val == coal.vertex_first) {
                return 0;
            }
            if (int rc = fallback_from_begin(); rc != 0) {
                return rc;
            }
            return ApplyMaxwellMethod(gpu, m, val);
        }
        if (m == 0x035Eu) {
            if (coal.instances == 0u && !coal.got_count) {
                coal.indexed = false;
                coal.vertex_first = gpu->vertex_first;
                coal.vertex_count = val;
                coal.got_count = true;
                gpu->vertex_count = val;
                return 0;
            }
            if (!coal.indexed && !coal.got_count &&
                val == coal.vertex_count && gpu->vertex_first == coal.vertex_first) {
                coal.got_count = true;
                return 0;
            }
            if (int rc = fallback_from_begin(); rc != 0) {
                return rc;
            }
            return ApplyMaxwellMethod(gpu, m, val);
        }
        if (m == 0x0585u) {
            if (trace_on) {
                gpu->trace.draw_end_calls++;
            }
            coal.in_begin = false;
            if (coal.got_count) {
                coal.instances++;
                coal.got_count = false;
                return 0;
            }
            if (!coal.indexed &&
                (coal.instances == 0u
                     ? (gpu->vertex_count > 0u)
                     : (gpu->vertex_count == coal.vertex_count &&
                        gpu->vertex_first == coal.vertex_first))) {
                if (coal.instances == 0u) {
                    coal.vertex_first = gpu->vertex_first;
                    coal.vertex_count = gpu->vertex_count;
                }
                coal.instances++;
                return 0;
            }
            return MmeFlushCoalesced(gpu, coal);
        }
    }

    if (coal.active) {
        if (coal.in_begin) {
            if (int rc = fallback_from_begin(); rc != 0) {
                return rc;
            }
        } else {
            if (int rc = MmeFlushCoalesced(gpu, coal); rc != 0) {
                return rc;
            }
        }
    }
    return ApplyMaxwellMethod(gpu, m, val);
}

void RecordMmeEntryTrace(EdenVkMaxwellGpu *gpu, uint32_t macro_id) {
    gpu->trace.mme_calls++;
    bool seen = false;
    for (uint32_t ui = 0u; ui < gpu->trace.mme_unique_cnt && ui < 16u; ui++) {
        if (gpu->trace.first_mme_macros[ui] == macro_id) {
            seen = true;
            break;
        }
    }
    if (!seen && gpu->trace.mme_unique_cnt < 16u) {
        gpu->trace.first_mme_macros[gpu->trace.mme_unique_cnt++] = macro_id;
    }
}

int FinishMmeMacro(
    EdenVkMaxwellGpu *gpu,
    MmeCoalescedDraw &coal,
    uint32_t macro_id,
    uint32_t start_pc,
    size_t arg_cnt,
    uint32_t emitted_here,
    bool trace_on,
    int rc
) {
    if (rc == 0 && coal.active) {
        rc = MmeFlushCoalesced(gpu, coal);
    }
    if (trace_on && gpu->trace.logged_mme_calls < 5u) {
        gpu->trace.logged_mme_calls++;
        std::fprintf(
            stderr,
            "[GPU_TRACE] mme#%u macro=0x%x start_pc=%u args=%zu emitted=%u rc=%d\n",
            gpu->trace.logged_mme_calls,
            macro_id,
            start_pc,
            arg_cnt,
            emitted_here,
            rc
        );
    }
    return rc;
}

int ExecuteMmeMacro(EdenVkMaxwellGpu *gpu, uint32_t macro_id, const std::vector<uint32_t> &args) {
    if (!gpu || macro_id >= gpu->mme_start_addrs.size() || args.empty()) {
        return 0;
    }
    uint32_t pc = gpu->mme_start_addrs[macro_id];
    const uint32_t * __restrict instr_ram = gpu->mme_instr_ram.data();
    const size_t instr_sz = gpu->mme_instr_ram.size();
    if (pc >= instr_sz) {
        return 0;
    }

    const bool trace_on = GpuTraceEnabled();
    const uint32_t start_pc = pc;
    uint32_t emitted_here = 0u;
    if (trace_on) {
        RecordMmeEntryTrace(gpu, macro_id);
    }

    std::array<uint32_t, 8> regs{};
    const uint32_t * __restrict arg_ptr = args.data();
    const size_t arg_cnt = args.size();
    regs[1] = arg_ptr[0];
    size_t arg_idx = 1u;
    uint32_t mme_method = 0u;
    uint32_t mme_inc = 0u;

    auto fetch_arg = [&]() noexcept -> uint32_t {
        if (arg_idx < arg_cnt) {
            return arg_ptr[arg_idx++];
        }
        return 0u;
    };

    auto set_method = [&](uint32_t val) {
        mme_method = val & 0xFFFu;
        mme_inc = (val >> 12) & 0x3Fu;
    };

    MmeCoalescedDraw coal{};

    auto send_method = [&](uint32_t val) -> int {
        const uint32_t m = mme_method;
        mme_method = (mme_method + mme_inc) & 0xFFFu;
        return MmeSendMethod(gpu, coal, m, val, emitted_here, trace_on);
    };

    auto finish_mme = [&](int rc) -> int {
        return FinishMmeMacro(gpu, coal, macro_id, start_pc, arg_cnt, emitted_here, trace_on, rc);
    };

    uint32_t next_pc = pc + 1u;
    bool exit_pending = false;
    bool skip_delay = false;

    for (uint32_t step = 0; step < 65536u && pc < instr_sz; step++) {
        const uint32_t insn = instr_ram[pc];
        const uint32_t op = insn & 7u;
        const uint32_t res_op = (insn >> 4) & 7u;
        const bool is_exit = ((insn >> 7) & 1u) != 0u;
        const uint32_t dst = (insn >> 8) & 7u;
        const uint32_t src0 = (insn >> 11) & 7u;
        const uint32_t src1 = (insn >> 14) & 7u;

        if (skip_delay) {
            skip_delay = false;
            pc = next_pc;
            next_pc = pc + 1u;
            continue;
        }

        const bool was_exit_pending = exit_pending;
        uint32_t cur_next_pc = next_pc;
        bool take_branch = false;
        uint32_t branch_target = 0;
        uint32_t result = 0;

        const int32_t imm18 = static_cast<int32_t>(insn) >> 14;

        if (op == 7u) { /* Branch */
            const bool not_zero = ((insn >> 4) & 1u) != 0u;
            const bool no_delay = ((insn >> 5) & 1u) != 0u;
            const uint32_t cond = regs[src0];
            const bool taken = not_zero ? (cond != 0u) : (cond == 0u);
            if (taken) {
                branch_target = static_cast<uint32_t>(static_cast<int32_t>(pc) + imm18);
                take_branch = true;
                if (no_delay) {
                    skip_delay = true;
                }
            }
        } else {
            switch (op) {
            case 0u: /* ALU */
                result = MmeAlu((insn >> 17) & 0x1Fu, regs[src0], regs[src1]);
                break;
            case 1u: /* AddImmediate */
                result = static_cast<uint32_t>(static_cast<int32_t>(regs[src0]) + imm18);
                break;
            case 2u: { /* Merge (BitfieldInsert) */
                const uint32_t src_bit = (insn >> 17) & 0x1Fu;
                const uint32_t size = (insn >> 22) & 0x1Fu;
                const uint32_t dst_bit = (insn >> 27) & 0x1Fu;
                const uint64_t mask = size ? ((1ULL << size) - 1ULL) : 0ULL;
                const uint64_t extracted = (static_cast<uint64_t>(regs[src1]) >> src_bit) & mask;
                const uint64_t cleared = static_cast<uint64_t>(regs[src0]) & ~(mask << dst_bit);
                result = static_cast<uint32_t>(cleared | (extracted << dst_bit));
                break;
            }
            case 3u: { /* ExtractShiftLeftBoth (src_bit=regs[src0]&31, dst_bit=imm) */
                const uint32_t src_bit = regs[src0] & 0x1Fu;
                const uint32_t size = (insn >> 22) & 0x1Fu;
                const uint32_t dst_bit = (insn >> 27) & 0x1Fu;
                const uint64_t mask = size ? ((1ULL << size) - 1ULL) : 0ULL;
                const uint64_t extracted = (static_cast<uint64_t>(regs[src1]) >> src_bit) & mask;
                result = static_cast<uint32_t>(extracted << dst_bit);
                break;
            }
            case 4u: { /* ExtractShiftLeftDst (src_bit=imm, dst_bit=regs[src0]&31) */
                const uint32_t src_bit = (insn >> 17) & 0x1Fu;
                const uint32_t size = (insn >> 22) & 0x1Fu;
                const uint32_t dst_bit = regs[src0] & 0x1Fu;
                const uint64_t mask = size ? ((1ULL << size) - 1ULL) : 0ULL;
                const uint64_t extracted = (static_cast<uint64_t>(regs[src1]) >> src_bit) & mask;
                result = static_cast<uint32_t>(extracted << dst_bit);
                break;
            }
            case 5u: { /* Read Maxwell 3D register */
                const uint32_t reg_addr = static_cast<uint32_t>(static_cast<int32_t>(regs[src0]) + imm18) & 0xFFFu;
                result = gpu->mme_shadow_regs[reg_addr];
                break;
            }
            default:
                result = regs[src0];
                break;
            }

            switch (res_op) {
            case 0u: { /* IgnoreAndFetch */
                const uint32_t f = fetch_arg();
                if (dst != 0u) regs[dst] = f;
                break;
            }
            case 1u: /* Move */
                if (dst != 0u) regs[dst] = result;
                break;
            case 2u: /* MoveAndSetMethod */
                if (dst != 0u) regs[dst] = result;
                set_method(result);
                break;
            case 3u: { /* FetchAndSend */
                const uint32_t f = fetch_arg();
                if (dst != 0u) regs[dst] = f;
                if (send_method(result) != 0) return finish_mme(-1);
                break;
            }
            case 4u: /* MoveAndSend */
                if (dst != 0u) regs[dst] = result;
                if (send_method(result) != 0) return finish_mme(-1);
                break;
            case 5u: { /* FetchAndSetMethod */
                const uint32_t f = fetch_arg();
                if (dst != 0u) regs[dst] = f;
                set_method(result);
                break;
            }
            case 6u: { /* MoveAndSetMethodFetchAndSend */
                if (dst != 0u) regs[dst] = result;
                set_method(result);
                if (send_method(fetch_arg()) != 0) return finish_mme(-1);
                break;
            }
            case 7u: /* MoveAndSetMethodSend */
                if (dst != 0u) regs[dst] = result;
                set_method(result);
                if (send_method((result >> 12) & 0x3Fu) != 0) return finish_mme(-1);
                break;
            default:
                break;
            }
        }

        if (was_exit_pending) {
            break;
        }
        if (is_exit && !take_branch) {
            exit_pending = true;
        }
        pc = cur_next_pc;
        next_pc = take_branch ? branch_target : (pc + 1u);
    }
    return finish_mme(0);
}

bool TryExecuteMmeMacroJit(
    EdenVkMaxwellGpu *gpu,
    uint32_t macro_id,
    const std::vector<uint32_t> &args,
    int &out_rc
);

int FlushPendingMmeSlow(EdenVkMaxwellGpu *gpu);

inline int FlushPendingMme(EdenVkMaxwellGpu *gpu) {
    if (!gpu || gpu->mme_active_macro < 0) {
        return 0;
    }
    return FlushPendingMmeSlow(gpu);
}

int FlushPendingMmeSlow(EdenVkMaxwellGpu *gpu) {
    const uint32_t macro_id = static_cast<uint32_t>(gpu->mme_active_macro);
    gpu->mme_active_macro = -1;
    gpu->mme_exec_args.swap(gpu->mme_pending_args);
    gpu->mme_pending_args.clear();
    int jit_rc = 0;
    if (TryExecuteMmeMacroJit(gpu, macro_id, gpu->mme_exec_args, jit_rc)) {
        return jit_rc;
    }
    return ExecuteMmeMacro(gpu, macro_id, gpu->mme_exec_args);
}

#if defined(__x86_64__) && !defined(_WIN32)
struct MmeJitState {
    EdenVkMaxwellGpu *gpu;
    MmeCoalescedDraw *coal;
    const uint32_t *mme_shadow_regs;
    uint32_t regs[8];
    uint32_t emitted_here;
    uint8_t trace_on;
};
static_assert(std::is_standard_layout_v<MmeJitState>, "MmeJitState must have standard layout");

int MmeJitSendCallback(MmeJitState *st, uint32_t method, uint32_t val) {
    return MmeSendMethod(st->gpu, *st->coal, method, val, st->emitted_here, st->trace_on != 0u);
}

using MmeJitFn = int (*)(MmeJitState *st, const uint32_t *arg_ptr, const uint32_t *arg_end);

class MmeJitProgram final : public Xbyak::CodeGenerator {
public:
    MmeJitProgram(size_t cap) : Xbyak::CodeGenerator(cap) {}

    bool Compile(const uint32_t *instr_ram, size_t instr_sz, uint32_t start_pc) {
        constexpr size_t kMaxMacroInsns = 1024u;
        std::vector<uint32_t> worklist{start_pc};
        std::unordered_map<uint32_t, Xbyak::Label> pc_labels;
        pc_labels.reserve(64u);
        pc_labels[start_pc];

        while (!worklist.empty()) {
            const uint32_t pc = worklist.back();
            worklist.pop_back();
            if (pc >= instr_sz || pc_labels.size() > kMaxMacroInsns) {
                return false;
            }
            const uint32_t insn = instr_ram[pc];
            const uint32_t op = insn & 7u;
            const bool is_exit = ((insn >> 7) & 1u) != 0u;
            if (op == 7u) {
                const bool no_delay = ((insn >> 5) & 1u) != 0u;
                const int32_t rel = static_cast<int32_t>(insn) >> 14;
                const int64_t tgt64 = static_cast<int64_t>(pc) + static_cast<int64_t>(rel);
                if (tgt64 < 0 || static_cast<size_t>(tgt64) >= instr_sz) {
                    return false;
                }
                if (!no_delay) {
                    if (pc + 1u >= instr_sz) {
                        return false;
                    }
                    const uint32_t d_insn = instr_ram[pc + 1u];
                    if ((d_insn & 7u) == 7u || ((d_insn >> 7) & 1u) != 0u) {
                        return false;
                    }
                }
                const uint32_t target = static_cast<uint32_t>(tgt64);
                if (pc_labels.find(target) == pc_labels.end()) {
                    pc_labels[target];
                    worklist.push_back(target);
                }
                if (pc + 1u >= instr_sz) {
                    return false;
                }
                if (is_exit) {
                    const uint32_t d_insn = instr_ram[pc + 1u];
                    if ((d_insn & 7u) == 7u || ((d_insn >> 7) & 1u) != 0u) {
                        return false;
                    }
                } else if (pc_labels.find(pc + 1u) == pc_labels.end()) {
                    pc_labels[pc + 1u];
                    worklist.push_back(pc + 1u);
                }
            } else if (is_exit) {
                if (pc + 1u >= instr_sz) {
                    return false;
                }
                const uint32_t d_insn = instr_ram[pc + 1u];
                if ((d_insn & 7u) == 7u || ((d_insn >> 7) & 1u) != 0u) {
                    return false;
                }
            } else {
                if (pc + 1u >= instr_sz) {
                    return false;
                }
                if (pc_labels.find(pc + 1u) == pc_labels.end()) {
                    pc_labels[pc + 1u];
                    worklist.push_back(pc + 1u);
                }
            }
        }

        std::vector<uint32_t> sorted_pcs;
        sorted_pcs.reserve(pc_labels.size());
        for (const auto &kv : pc_labels) {
            sorted_pcs.push_back(kv.first);
        }
        std::sort(sorted_pcs.begin(), sorted_pcs.end());

        Xbyak::Label l_finish, l_abort, l_epilogue;

        push(rbp);
        push(rbx);
        push(r12);
        push(r13);
        push(r14);
        push(r15);
        sub(rsp, 8);

        mov(rbx, rdi);  /* st */
        mov(r12, rsi);  /* arg_ptr */
        mov(r13, rdx);  /* arg_end */
        xor_(r14d, r14d); /* mme_method */
        xor_(r15d, r15d); /* mme_inc */
        mov(ebp, 65536u); /* step budget matching step < 65536u */

        constexpr size_t kOffShadow = offsetof(MmeJitState, mme_shadow_regs);
        constexpr size_t kOffRegs = offsetof(MmeJitState, regs);

        auto load_reg = [&](Xbyak::Reg32 dst32, uint32_t reg_idx) {
            if (reg_idx == 0u) {
                xor_(dst32, dst32);
            } else {
                mov(dst32, dword[rbx + kOffRegs + static_cast<size_t>(reg_idx) * 4u]);
            }
        };
        auto store_reg = [&](uint32_t reg_idx, Xbyak::Reg32 src32) {
            if (reg_idx != 0u) {
                mov(dword[rbx + kOffRegs + static_cast<size_t>(reg_idx) * 4u], src32);
            }
        };
        auto emit_fetch_arg = [&](Xbyak::Reg32 out32) {
            Xbyak::Label l_empty, l_done;
            cmp(r12, r13);
            jae(l_empty);
            mov(out32, dword[r12]);
            add(r12, 4);
            jmp(l_done);
            L(l_empty);
            xor_(out32, out32);
            L(l_done);
        };
        auto emit_set_method = [&](Xbyak::Reg32 val32) {
            mov(r14d, val32);
            and_(r14d, 0xFFFu);
            mov(r15d, val32);
            shr(r15d, 12);
            and_(r15d, 0x3Fu);
        };
        auto emit_send = [&](Xbyak::Reg32 val32) {
            mov(edx, val32);
            mov(esi, r14d);
            mov(rdi, rbx);
            add(r14d, r15d);
            and_(r14d, 0xFFFu);
            mov(rax, reinterpret_cast<uintptr_t>(&MmeJitSendCallback));
            call(rax);
            test(eax, eax);
            jnz(l_abort, T_NEAR);
        };

        auto emit_non_branch_insn = [&](uint32_t insn) {
            sub(ebp, 1);
            jc(l_finish, T_NEAR);

            const uint32_t op = insn & 7u;
            const uint32_t res_op = (insn >> 4) & 7u;
            const uint32_t dst = (insn >> 8) & 7u;
            const uint32_t src0 = (insn >> 11) & 7u;
            const uint32_t src1 = (insn >> 14) & 7u;
            const int32_t imm18 = static_cast<int32_t>(insn) >> 14;

            switch (op) {
            case 0u: { /* ALU */
                const uint32_t alu_op = (insn >> 17) & 0x1Fu;
                switch (alu_op) {
                case 0u:
                    load_reg(eax, src0);
                    if (src1 != 0u) add(eax, dword[rbx + kOffRegs + static_cast<size_t>(src1) * 4u]);
                    break;
                case 1u:
                    load_reg(eax, src0);
                    if (src1 != 0u) add(eax, dword[rbx + kOffRegs + static_cast<size_t>(src1) * 4u]);
                    add(eax, 1);
                    break;
                case 2u:
                    load_reg(eax, src0);
                    if (src1 != 0u) sub(eax, dword[rbx + kOffRegs + static_cast<size_t>(src1) * 4u]);
                    break;
                case 3u:
                    load_reg(eax, src0);
                    if (src1 != 0u) sub(eax, dword[rbx + kOffRegs + static_cast<size_t>(src1) * 4u]);
                    sub(eax, 1);
                    break;
                case 8u:
                    load_reg(eax, src0);
                    if (src1 != 0u) xor_(eax, dword[rbx + kOffRegs + static_cast<size_t>(src1) * 4u]);
                    break;
                case 9u:
                    load_reg(eax, src0);
                    if (src1 != 0u) or_(eax, dword[rbx + kOffRegs + static_cast<size_t>(src1) * 4u]);
                    break;
                case 10u:
                    if (src1 == 0u) {
                        xor_(eax, eax);
                    } else {
                        load_reg(eax, src0);
                        and_(eax, dword[rbx + kOffRegs + static_cast<size_t>(src1) * 4u]);
                    }
                    break;
                case 11u:
                    load_reg(edx, src1);
                    not_(edx);
                    load_reg(eax, src0);
                    and_(eax, edx);
                    break;
                case 12u:
                    if (src1 == 0u) {
                        mov(eax, 0xFFFFFFFFu);
                    } else {
                        load_reg(eax, src0);
                        and_(eax, dword[rbx + kOffRegs + static_cast<size_t>(src1) * 4u]);
                        not_(eax);
                    }
                    break;
                default:
                    load_reg(eax, src0);
                    break;
                }
                break;
            }
            case 1u: /* AddImmediate */
                load_reg(eax, src0);
                if (imm18 != 0) {
                    add(eax, imm18);
                }
                break;
            case 2u: { /* Merge (BitfieldInsert) */
                const uint32_t src_bit = (insn >> 17) & 0x1Fu;
                const uint32_t size = (insn >> 22) & 0x1Fu;
                const uint32_t dst_bit = (insn >> 27) & 0x1Fu;
                if (size == 0u) {
                    load_reg(eax, src0);
                } else {
                    const uint64_t mask64 = (1ULL << size) - 1ULL;
                    const uint32_t mask32 = static_cast<uint32_t>(mask64);
                    const uint32_t clr_mask32 =
                        ~static_cast<uint32_t>((mask64 << dst_bit) & 0xFFFFFFFFULL);
                    load_reg(edx, src1);
                    if (src_bit != 0u) shr(edx, src_bit);
                    if (mask32 != 0xFFFFFFFFu) and_(edx, mask32);
                    if (dst_bit != 0u) shl(edx, dst_bit);
                    load_reg(eax, src0);
                    if (clr_mask32 != 0xFFFFFFFFu) and_(eax, clr_mask32);
                    or_(eax, edx);
                }
                break;
            }
            case 3u: { /* ExtractShiftLeftBoth */
                const uint32_t size = (insn >> 22) & 0x1Fu;
                const uint32_t dst_bit = (insn >> 27) & 0x1Fu;
                if (size == 0u) {
                    xor_(eax, eax);
                } else {
                    const uint32_t mask32 = static_cast<uint32_t>((1ULL << size) - 1ULL);
                    load_reg(ecx, src0);
                    load_reg(eax, src1);
                    shr(eax, cl);
                    if (mask32 != 0xFFFFFFFFu) and_(eax, mask32);
                    if (dst_bit != 0u) shl(eax, dst_bit);
                }
                break;
            }
            case 4u: { /* ExtractShiftLeftDst */
                const uint32_t src_bit = (insn >> 17) & 0x1Fu;
                const uint32_t size = (insn >> 22) & 0x1Fu;
                if (size == 0u) {
                    xor_(eax, eax);
                } else {
                    const uint32_t mask32 = static_cast<uint32_t>((1ULL << size) - 1ULL);
                    load_reg(ecx, src0);
                    load_reg(eax, src1);
                    if (src_bit != 0u) shr(eax, src_bit);
                    if (mask32 != 0xFFFFFFFFu) and_(eax, mask32);
                    shl(eax, cl);
                }
                break;
            }
            case 5u: /* Read Maxwell 3D register */
                load_reg(eax, src0);
                if (imm18 != 0) add(eax, imm18);
                and_(eax, 0xFFFu);
                mov(rdx, qword[rbx + kOffShadow]);
                mov(eax, dword[rdx + rax * 4]);
                break;
            default:
                load_reg(eax, src0);
                break;
            }

            switch (res_op) {
            case 0u: /* IgnoreAndFetch */
                if (dst != 0u) {
                    emit_fetch_arg(ecx);
                    store_reg(dst, ecx);
                } else {
                    emit_fetch_arg(ecx);
                }
                break;
            case 1u: /* Move */
                store_reg(dst, eax);
                break;
            case 2u: /* MoveAndSetMethod */
                store_reg(dst, eax);
                emit_set_method(eax);
                break;
            case 3u: /* FetchAndSend */
                mov(ecx, eax);
                emit_fetch_arg(edx);
                store_reg(dst, edx);
                emit_send(ecx);
                break;
            case 4u: /* MoveAndSend */
                store_reg(dst, eax);
                emit_send(eax);
                break;
            case 5u: /* FetchAndSetMethod */
                mov(ecx, eax);
                emit_fetch_arg(edx);
                store_reg(dst, edx);
                emit_set_method(ecx);
                break;
            case 6u: /* MoveAndSetMethodFetchAndSend */
                store_reg(dst, eax);
                emit_set_method(eax);
                emit_fetch_arg(ecx);
                emit_send(ecx);
                break;
            case 7u: /* MoveAndSetMethodSend */
                store_reg(dst, eax);
                emit_set_method(eax);
                shr(eax, 12);
                and_(eax, 0x3Fu);
                emit_send(eax);
                break;
            default:
                break;
            }
        };

        for (size_t idx = 0u; idx < sorted_pcs.size(); idx++) {
            const uint32_t pc = sorted_pcs[idx];
            const uint32_t insn = instr_ram[pc];
            const uint32_t op = insn & 7u;
            const bool is_exit = ((insn >> 7) & 1u) != 0u;
            const bool falls_through =
                (idx + 1u < sorted_pcs.size()) && (sorted_pcs[idx + 1u] == pc + 1u);

            L(pc_labels[pc]);

            if (op == 7u) {
                sub(ebp, 1);
                jc(l_finish, T_NEAR);

                const uint32_t src0 = (insn >> 11) & 7u;
                const bool not_zero = ((insn >> 4) & 1u) != 0u;
                const bool no_delay = ((insn >> 5) & 1u) != 0u;
                const int32_t rel = static_cast<int32_t>(insn) >> 14;
                const uint32_t target = static_cast<uint32_t>(static_cast<int32_t>(pc) + rel);

                load_reg(eax, src0);
                test(eax, eax);
                Xbyak::Label l_not_taken;
                if (not_zero) {
                    jz(l_not_taken, T_NEAR);
                } else {
                    jnz(l_not_taken, T_NEAR);
                }
                if (!no_delay) {
                    emit_non_branch_insn(instr_ram[pc + 1u]);
                }
                jmp(pc_labels[target], T_NEAR);

                L(l_not_taken);
                if (is_exit) {
                    emit_non_branch_insn(instr_ram[pc + 1u]);
                    jmp(l_finish, T_NEAR);
                } else if (!falls_through) {
                    jmp(pc_labels[pc + 1u], T_NEAR);
                }
            } else {
                emit_non_branch_insn(insn);
                if (is_exit) {
                    emit_non_branch_insn(instr_ram[pc + 1u]);
                    jmp(l_finish, T_NEAR);
                } else if (!falls_through) {
                    jmp(pc_labels[pc + 1u], T_NEAR);
                }
            }
        }

        L(l_finish);
        xor_(eax, eax);
        jmp(l_epilogue);

        L(l_abort);
        mov(eax, -1);

        L(l_epilogue);
        add(rsp, 8);
        pop(r15);
        pop(r14);
        pop(r13);
        pop(r12);
        pop(rbx);
        pop(rbp);
        ret();

        ready();
        return getSize() > 0u;
    }

    MmeJitFn Entry() const noexcept {
        return getCode<MmeJitFn>();
    }
};
#endif

uint32_t Fermi2dFormatBytesPerPixel(uint32_t fmt) noexcept {
    switch (fmt) {
    case 0xBFu:
    case 0xC0u:
    case 0xC1u:
    case 0xC2u:
    case 0xC3u:
        return 16u;
    case 0xC4u:
    case 0xC5u:
    case 0xC6u:
    case 0xCAu:
    case 0xCBu:
        return 8u;
    case 0xE8u:
    case 0xE9u:
    case 0xEAu:
    case 0xF1u:
        return 2u;
    case 0xF3u:
    case 0xF4u:
        return 1u;
    default:
        return 4u;
    }
}

void CopyGuestRect2D(
    const EdenVkMaxwellGpu *gpu,
    uint64_t src_addr,
    bool src_pitch_layout,
    uint32_t src_pitch,
    uint32_t src_w_px,
    uint32_t src_h_px,
    uint32_t src_gob_h_log2,
    uint32_t src_layer,
    uint32_t src_x_px,
    uint32_t src_y_px,
    uint64_t dst_addr,
    bool dst_pitch_layout,
    uint32_t dst_pitch,
    uint32_t dst_w_px,
    uint32_t dst_h_px,
    uint32_t dst_gob_h_log2,
    uint32_t dst_layer,
    uint32_t dst_x_px,
    uint32_t dst_y_px,
    uint32_t copy_w_px,
    uint32_t copy_h_px,
    uint32_t bpp
) {
    if (!gpu || copy_w_px == 0u || copy_h_px == 0u || bpp == 0u ||
        src_addr == 0u || dst_addr == 0u) {
        return;
    }
    const uint64_t row_bytes64 = static_cast<uint64_t>(copy_w_px) * bpp;
    if (row_bytes64 == 0u || row_bytes64 > 64ULL * 1024ULL * 1024ULL || copy_h_px > 16384u) {
        return;
    }
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    const uint64_t linear_total = row_bytes64 * copy_h_px;
    if (linear_total > 128ULL * 1024ULL * 1024ULL) {
        return;
    }

    std::vector<uint8_t> linear(static_cast<size_t>(linear_total), 0u);
    const uint32_t sx_off = src_x_px * bpp;
    if (src_pitch_layout) {
        const uint32_t sp = src_pitch ? src_pitch : (std::max(src_w_px, src_x_px + copy_w_px) * bpp);
        for (uint32_t y = 0; y < copy_h_px; y++) {
            (void)CopyFromGpuVa(gpu, src_addr + static_cast<uint64_t>(src_y_px + y) * sp + sx_off,
                                linear.data() + static_cast<size_t>(y) * row_bytes, row_bytes);
        }
    } else {
        const uint32_t sw_bytes = std::max(src_w_px, src_x_px + copy_w_px) * bpp;
        const uint32_t sh = std::max(src_h_px, src_y_px + copy_h_px);
        const uint64_t s_total = ComputeBlockLinearSurfaceSize(sw_bytes, sh, std::max(1u, src_layer + 1u), src_gob_h_log2, 0u);
        if (s_total == 0u || s_total > 128ULL * 1024ULL * 1024ULL) return;
        std::vector<uint8_t> bl_src(static_cast<size_t>(s_total), 0u);
        if (!CopyFromGpuVa(gpu, src_addr, bl_src.data(), s_total)) {
            const uint64_t avail = ClampAvailableGpuBytes(gpu, src_addr, s_total);
            if (avail == 0u || !CopyFromGpuVa(gpu, src_addr, bl_src.data(), avail)) return;
        }
        for (uint32_t y = 0; y < copy_h_px; y++) {
            uint8_t *dst_row = linear.data() + static_cast<size_t>(y) * row_bytes;
            for (uint32_t x = 0; x < row_bytes;) {
                const uint32_t sx = sx_off + x;
                const uint32_t chunk = std::min(16u - (sx & 15u), row_bytes - x);
                const size_t off = ComputeBlockLinearOffset(sx, src_y_px + y, src_layer, sw_bytes, sh, src_gob_h_log2, 0u);
                if (off + chunk <= bl_src.size()) {
                    std::memcpy(dst_row + x, bl_src.data() + off, chunk);
                }
                x += chunk;
            }
        }
    }

    const uint32_t dx_off = dst_x_px * bpp;
    if (dst_pitch_layout) {
        const uint32_t dp = dst_pitch ? dst_pitch : (std::max(dst_w_px, dst_x_px + copy_w_px) * bpp);
        for (uint32_t y = 0; y < copy_h_px; y++) {
            (void)WriteToGpuVa(gpu, dst_addr + static_cast<uint64_t>(dst_y_px + y) * dp + dx_off,
                               linear.data() + static_cast<size_t>(y) * row_bytes, row_bytes);
        }
    } else {
        const uint32_t dw_bytes = std::max(dst_w_px, dst_x_px + copy_w_px) * bpp;
        const uint32_t dh = std::max(dst_h_px, dst_y_px + copy_h_px);
        const uint64_t d_total = ComputeBlockLinearSurfaceSize(dw_bytes, dh, std::max(1u, dst_layer + 1u), dst_gob_h_log2, 0u);
        if (d_total == 0u || d_total > 128ULL * 1024ULL * 1024ULL) return;
        std::vector<uint8_t> bl_dst(static_cast<size_t>(d_total), 0u);
        if (dx_off != 0u || dst_y_px != 0u || row_bytes < dw_bytes || copy_h_px < dh) {
            (void)CopyFromGpuVa(gpu, dst_addr, bl_dst.data(), d_total);
        }
        for (uint32_t y = 0; y < copy_h_px; y++) {
            const uint8_t *src_row = linear.data() + static_cast<size_t>(y) * row_bytes;
            for (uint32_t x = 0; x < row_bytes;) {
                const uint32_t dx = dx_off + x;
                const uint32_t chunk = std::min(16u - (dx & 15u), row_bytes - x);
                const size_t off = ComputeBlockLinearOffset(dx, dst_y_px + y, dst_layer, dw_bytes, dh, dst_gob_h_log2, 0u);
                if (off + chunk <= bl_dst.size()) {
                    std::memcpy(bl_dst.data() + off, src_row + x, chunk);
                }
                x += chunk;
            }
        }
        if (!WriteToGpuVa(gpu, dst_addr, bl_dst.data(), d_total)) {
            const uint64_t avail = ClampAvailableGpuBytes(gpu, dst_addr, d_total);
            if (avail > 0u) {
                (void)WriteToGpuVa(gpu, dst_addr, bl_dst.data(), avail);
            }
        }
    }
}

void ExecuteDmaCopyLaunch(EdenVkMaxwellGpu *gpu, uint32_t launch_val) {
    if (gpu) {
        (void)FlushPendingDraws(gpu);
    }
    const bool is_pitch_src = ((launch_val >> 7) & 1u) != 0u;
    const bool is_pitch_dst = ((launch_val >> 8) & 1u) != 0u;
    const bool is_remap = ((launch_val >> 10) & 1u) != 0u;
    const uint32_t sem_type = (launch_val >> 3) & 3u;

    const uint32_t lines = gpu->dma_line_cnt ? gpu->dma_line_cnt : 1u;
    if (gpu->dma_line_len > 0u && gpu->dma_dst_addr != 0u && lines <= 16384u) {
        const uint32_t src_origin_x = gpu->dma_src_origin & 0xFFFFu;
        const uint32_t src_origin_y = (gpu->dma_src_origin >> 16) & 0xFFFFu;
        const uint32_t dst_origin_x = gpu->dma_dst_origin & 0xFFFFu;
        const uint32_t dst_origin_y = (gpu->dma_dst_origin >> 16) & 0xFFFFu;

        if (is_pitch_src && is_pitch_dst && !is_remap &&
            src_origin_x == 0u && src_origin_y == 0u &&
            dst_origin_x == 0u && dst_origin_y == 0u) {
            if (gpu->dma_src_addr != 0u) {
                const uint32_t spitch = gpu->dma_src_pitch ? gpu->dma_src_pitch : gpu->dma_line_len;
                const uint32_t dpitch = gpu->dma_dst_pitch ? gpu->dma_dst_pitch : gpu->dma_line_len;
                std::vector<uint8_t> tmp(gpu->dma_line_len);
                for (uint32_t y = 0; y < lines; y++) {
                    if (CopyFromGpuVa(gpu, gpu->dma_src_addr + static_cast<uint64_t>(y) * spitch,
                                      tmp.data(), gpu->dma_line_len)) {
                        (void)WriteToGpuVa(gpu, gpu->dma_dst_addr + static_cast<uint64_t>(y) * dpitch,
                                           tmp.data(), gpu->dma_line_len);
                    }
                }
                gpu->dma_generation++;
            }
        } else {
            const uint32_t comp_bytes = is_remap ? (((gpu->dma_remap_comp >> 16) & 3u) + 1u) : 1u;
            const uint32_t src_comps = is_remap ? (((gpu->dma_remap_comp >> 20) & 3u) + 1u) : 1u;
            const uint32_t dst_comps = is_remap ? (((gpu->dma_remap_comp >> 24) & 3u) + 1u) : 1u;
            const uint32_t src_bpp = comp_bytes * src_comps;
            const uint32_t dst_bpp = comp_bytes * dst_comps;
            const uint64_t src_row_bytes64 = static_cast<uint64_t>(gpu->dma_line_len) * src_bpp;
            const uint64_t dst_row_bytes64 = static_cast<uint64_t>(gpu->dma_line_len) * dst_bpp;
            const uint64_t src_lin_total = src_row_bytes64 * lines;
            const uint64_t dst_lin_total = dst_row_bytes64 * lines;

            bool uses_src = !is_remap;
            if (is_remap) {
                for (uint32_t c = 0; c < dst_comps; c++) {
                    const uint32_t sel = (gpu->dma_remap_comp >> (c * 4u)) & 7u;
                    if (sel < 4u) uses_src = true;
                }
            }

            if (src_row_bytes64 <= 64ULL * 1024ULL * 1024ULL &&
                dst_row_bytes64 <= 64ULL * 1024ULL * 1024ULL &&
                src_lin_total <= 128ULL * 1024ULL * 1024ULL &&
                dst_lin_total <= 128ULL * 1024ULL * 1024ULL &&
                (!uses_src || gpu->dma_src_addr != 0u)) {
                const uint32_t src_row_bytes = static_cast<uint32_t>(src_row_bytes64);
                const uint32_t dst_row_bytes = static_cast<uint32_t>(dst_row_bytes64);
                const uint32_t sx_off_bytes = src_origin_x * src_bpp;
                const uint32_t dx_off_bytes = dst_origin_x * dst_bpp;

                std::vector<uint8_t> linear_src(static_cast<size_t>(src_lin_total), 0u);
                if (uses_src) {
                    if (is_pitch_src) {
                        const uint32_t spitch = gpu->dma_src_pitch ? gpu->dma_src_pitch : src_row_bytes;
                        for (uint32_t y = 0; y < lines; y++) {
                            (void)CopyFromGpuVa(
                                gpu,
                                gpu->dma_src_addr + static_cast<uint64_t>(src_origin_y + y) * spitch + sx_off_bytes,
                                linear_src.data() + static_cast<size_t>(y) * src_row_bytes,
                                src_row_bytes);
                        }
                    } else {
                        const uint32_t gob_h = (gpu->dma_src_block_size >> 4) & 0xFu;
                        const uint32_t gob_d = (gpu->dma_src_block_size >> 8) & 0xFu;
                        const uint32_t sw_bytes = gpu->dma_src_width
                                                      ? (is_remap ? gpu->dma_src_width * src_bpp : gpu->dma_src_width)
                                                      : (sx_off_bytes + src_row_bytes);
                        const uint32_t sh = gpu->dma_src_height ? gpu->dma_src_height : (src_origin_y + lines);
                        const uint32_t sd = gpu->dma_src_depth ? gpu->dma_src_depth : 1u;
                        const uint64_t bl_sz = ComputeBlockLinearSurfaceSize(sw_bytes, sh, sd, gob_h, gob_d);
                        if (bl_sz > 0u && bl_sz <= 128ULL * 1024ULL * 1024ULL) {
                            std::vector<uint8_t> bl_src(static_cast<size_t>(bl_sz), 0u);
                            bool read_ok = CopyFromGpuVa(gpu, gpu->dma_src_addr, bl_src.data(), bl_sz);
                            if (!read_ok) {
                                const uint64_t avail = ClampAvailableGpuBytes(gpu, gpu->dma_src_addr, bl_sz);
                                read_ok = (avail > 0u) && CopyFromGpuVa(gpu, gpu->dma_src_addr, bl_src.data(), avail);
                            }
                            if (read_ok) {
                                for (uint32_t y = 0; y < lines; y++) {
                                    uint8_t *dst_row = linear_src.data() + static_cast<size_t>(y) * src_row_bytes;
                                    for (uint32_t x = 0; x < src_row_bytes;) {
                                        const uint32_t sx = sx_off_bytes + x;
                                        const uint32_t chunk = std::min(16u - (sx & 15u), src_row_bytes - x);
                                        const size_t off = ComputeBlockLinearOffset(
                                            sx, src_origin_y + y, gpu->dma_src_layer, sw_bytes, sh, gob_h, gob_d);
                                        if (off + chunk <= bl_src.size()) {
                                            std::memcpy(dst_row + x, bl_src.data() + off, chunk);
                                        }
                                        x += chunk;
                                    }
                                }
                            }
                        }
                    }
                }

                std::vector<uint8_t> linear_dst;
                const std::vector<uint8_t> *out_linear = &linear_src;
                if (is_remap) {
                    linear_dst.assign(static_cast<size_t>(dst_lin_total), 0u);
                    for (uint32_t y = 0; y < lines; y++) {
                        for (uint32_t px = 0; px < gpu->dma_line_len; px++) {
                            const size_t s_base = static_cast<size_t>(y) * src_row_bytes + static_cast<size_t>(px) * src_bpp;
                            const size_t d_base = static_cast<size_t>(y) * dst_row_bytes + static_cast<size_t>(px) * dst_bpp;
                            for (uint32_t c = 0; c < dst_comps; c++) {
                                const uint32_t sel = (gpu->dma_remap_comp >> (c * 4u)) & 7u;
                                if (sel < 4u) {
                                    if (sel < src_comps) {
                                        std::memcpy(&linear_dst[d_base + c * comp_bytes],
                                                    &linear_src[s_base + sel * comp_bytes],
                                                    comp_bytes);
                                    }
                                } else if (sel == 4u) {
                                    std::memcpy(&linear_dst[d_base + c * comp_bytes],
                                                &gpu->dma_remap_const_a, comp_bytes);
                                } else if (sel == 5u) {
                                    std::memcpy(&linear_dst[d_base + c * comp_bytes],
                                                &gpu->dma_remap_const_b, comp_bytes);
                                }
                            }
                        }
                    }
                    out_linear = &linear_dst;
                }

                if (is_pitch_dst) {
                    const uint32_t dpitch = gpu->dma_dst_pitch ? gpu->dma_dst_pitch : dst_row_bytes;
                    for (uint32_t y = 0; y < lines; y++) {
                        (void)WriteToGpuVa(
                            gpu,
                            gpu->dma_dst_addr + static_cast<uint64_t>(dst_origin_y + y) * dpitch + dx_off_bytes,
                            out_linear->data() + static_cast<size_t>(y) * dst_row_bytes,
                            dst_row_bytes);
                    }
                } else {
                    const uint32_t gob_h = (gpu->dma_dst_block_size >> 4) & 0xFu;
                    const uint32_t gob_d = (gpu->dma_dst_block_size >> 8) & 0xFu;
                    const uint32_t dw_bytes = gpu->dma_dst_width
                                                  ? (is_remap ? gpu->dma_dst_width * dst_bpp : gpu->dma_dst_width)
                                                  : (dx_off_bytes + dst_row_bytes);
                    const uint32_t dh = gpu->dma_dst_height ? gpu->dma_dst_height : (dst_origin_y + lines);
                    const uint32_t dd = gpu->dma_dst_depth ? gpu->dma_dst_depth : 1u;
                    const uint64_t bl_sz = ComputeBlockLinearSurfaceSize(dw_bytes, dh, dd, gob_h, gob_d);
                    if (bl_sz > 0u && bl_sz <= 128ULL * 1024ULL * 1024ULL) {
                        std::vector<uint8_t> bl_dst(static_cast<size_t>(bl_sz), 0u);
                        if (dx_off_bytes != 0u || dst_origin_y != 0u || dst_row_bytes < dw_bytes ||
                            lines < dh || dd > 1u) {
                            (void)CopyFromGpuVa(gpu, gpu->dma_dst_addr, bl_dst.data(), bl_sz);
                        }
                        for (uint32_t y = 0; y < lines; y++) {
                            const uint8_t *src_row = out_linear->data() + static_cast<size_t>(y) * dst_row_bytes;
                            for (uint32_t x = 0; x < dst_row_bytes;) {
                                const uint32_t dx = dx_off_bytes + x;
                                const uint32_t chunk = std::min(16u - (dx & 15u), dst_row_bytes - x);
                                const size_t off = ComputeBlockLinearOffset(
                                    dx, dst_origin_y + y, gpu->dma_dst_layer, dw_bytes, dh, gob_h, gob_d);
                                if (off + chunk <= bl_dst.size()) {
                                    std::memcpy(bl_dst.data() + off, src_row + x, chunk);
                                }
                                x += chunk;
                            }
                        }
                        if (!WriteToGpuVa(gpu, gpu->dma_dst_addr, bl_dst.data(), bl_sz)) {
                            const uint64_t avail = ClampAvailableGpuBytes(gpu, gpu->dma_dst_addr, bl_sz);
                            if (avail > 0u) {
                                (void)WriteToGpuVa(gpu, gpu->dma_dst_addr, bl_dst.data(), avail);
                            }
                        }
                    }
                }
                gpu->dma_generation++;
            }
        }
    }

    if (sem_type != 0u && gpu->dma_sem_addr != 0u) {
        if (sem_type == 1u) {
            (void)WriteToGpuVa(gpu, gpu->dma_sem_addr, &gpu->dma_sem_payload, sizeof(gpu->dma_sem_payload));
        } else {
            const uint64_t ts = gpu->query_timestamp_counter++;
            const uint32_t payload[4] = {
                gpu->dma_sem_payload,
                0u,
                static_cast<uint32_t>(ts & 0xFFFFFFFFULL),
                static_cast<uint32_t>(ts >> 32),
            };
            (void)WriteToGpuVa(gpu, gpu->dma_sem_addr, payload, sizeof(payload));
        }
    }
}

void ExecuteFermi2DBlit(EdenVkMaxwellGpu *gpu) {
    if (!gpu) {
        return;
    }
    const auto &t = gpu->twod;
    if (t.dst_rect_w == 0u || t.dst_rect_h == 0u || t.src_addr == 0u || t.dst_addr == 0u) {
        return;
    }
    (void)FlushPendingDraws(gpu);

    auto find_rt = [&](uint64_t va) -> CachedRenderTarget * {
        return FindCachedRtByGpuVa(gpu, va);
    };

    CachedRenderTarget *src_rt = find_rt(t.src_addr);
    CachedRenderTarget *dst_rt = find_rt(t.dst_addr);
    if (GpuTraceEnabled()) {
        gpu->trace.fermi2d_blits++;
        if (gpu->trace.logged_fermi2d_blits < 5u) {
            gpu->trace.logged_fermi2d_blits++;
            std::fprintf(
                stderr,
                "[GPU_TRACE] fermi2d#%u src=0x%llx dst=0x%llx src_rt=%d dst_rt=%d rect=%ux%u\n",
                gpu->trace.logged_fermi2d_blits,
                static_cast<unsigned long long>(t.src_addr),
                static_cast<unsigned long long>(t.dst_addr),
                src_rt != nullptr ? 1 : 0,
                dst_rt != nullptr ? 1 : 0,
                t.dst_rect_w,
                t.dst_rect_h
            );
        }
    }
    const uint32_t src_w_rect = std::max(1u, t.du_dx_int ? (t.dst_rect_w * t.du_dx_int) : t.dst_rect_w);
    const uint32_t src_h_rect = std::max(1u, t.dv_dy_int ? (t.dst_rect_h * t.dv_dy_int) : t.dst_rect_h);
    if (GpuTraceEnabled() && gpu->trace.present_calls == 1499ULL &&
        gpu->trace.logged_f1500_lines < 150u) {
        gpu->trace.logged_f1500_lines++;
        std::fprintf(
            stderr,
            "[GPU_TRACE] f1500_2d src=0x%llx->dst=0x%llx %ux%u->%ux%u\n",
            static_cast<unsigned long long>(t.src_addr),
            static_cast<unsigned long long>(t.dst_addr),
            src_w_rect,
            src_h_rect,
            t.dst_rect_w,
            t.dst_rect_h
        );
        std::fflush(stderr);
    }
    RecordCreamEvent(gpu, 2u, src_w_rect, src_h_rect, t.dst_rect_w, t.dst_rect_h,
                     t.src_addr, t.dst_addr);

    if (src_rt && dst_rt && src_rt->initialized && src_rt != dst_rt &&
        gpu->vk_ctx && gpu->vk_ctx->device && gpu->vk_ctx->graphics_queue) {
        VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
        VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);
        if (TransitionRtLayout(gpu, *src_rt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT) &&
            TransitionRtLayout(gpu, *dst_rt, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT)) {
            if (vkResetFences(dev, 1u, &gpu->fence) == VK_SUCCESS &&
                vkResetCommandPool(dev, gpu->cmd_pool, 0u) == VK_SUCCESS) {
                VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                             VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) == VK_SUCCESS) {
                    const uint32_t sx0 = std::min(t.src_x0_int, src_rt->key.width);
                    const uint32_t sy0 = std::min(t.src_y0_int, src_rt->key.height);
                    const uint32_t sx1 = std::min(sx0 + src_w_rect, src_rt->key.width);
                    const uint32_t sy1 = std::min(sy0 + src_h_rect, src_rt->key.height);
                    const uint32_t dx0 = std::min(t.dst_x0, dst_rt->key.width);
                    const uint32_t dy0 = std::min(t.dst_y0, dst_rt->key.height);
                    const uint32_t dx1 = std::min(dx0 + t.dst_rect_w, dst_rt->key.width);
                    const uint32_t dy1 = std::min(dy0 + t.dst_rect_h, dst_rt->key.height);
                    if (sx1 > sx0 && sy1 > sy0 && dx1 > dx0 && dy1 > dy0) {
                        VkImageBlit blit{};
                        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                        blit.srcOffsets[0] = {static_cast<int32_t>(sx0), static_cast<int32_t>(sy0), 0};
                        blit.srcOffsets[1] = {static_cast<int32_t>(sx1), static_cast<int32_t>(sy1), 1};
                        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                        blit.dstOffsets[0] = {static_cast<int32_t>(dx0), static_cast<int32_t>(dy0), 0};
                        blit.dstOffsets[1] = {static_cast<int32_t>(dx1), static_cast<int32_t>(dy1), 1};
                        vkCmdBlitImage(gpu->cmd_buf,
                                       src_rt->color_images[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       dst_rt->color_images[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1u, &blit, VK_FILTER_LINEAR);
                    }
                    if (vkEndCommandBuffer(gpu->cmd_buf) == VK_SUCCESS) {
                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
                        if (vkQueueSubmit(queue, 1u, &si, gpu->fence) == VK_SUCCESS) {
                            (void)vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX);
                        }
                    }
                }
            }
            (void)TransitionRtLayout(gpu, *dst_rt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            if (!dst_rt->initialized) {
                ClearBatchStaticTexCache(gpu);
            }
            dst_rt->initialized = true;
            dst_rt->last_use_seq = ++gpu->rt_use_seq;
            gpu->tex_rt_gen++;
            if (!dst_rt->owns_color[0]) {
                if (CachedColorTarget *ct0 = FindCachedColorByKey(gpu, dst_rt->color_keys[0])) {
                    ct0->initialized = true;
                    ct0->last_use_seq = dst_rt->last_use_seq;
                }
            }
            if (gpu->has_active_rt && gpu->active_rt_key == dst_rt->key) {
                gpu->target_initialized = true;
            }
            if (GpuTraceEnabled()) {
                gpu->trace.fermi2d_gpu_hits++;
            }
            return;
        }
    }

    const uint32_t bpp = Fermi2dFormatBytesPerPixel(t.src_format);
    const bool src_pitch_layout = (t.src_memory_layout != 0u);
    const bool dst_pitch_layout = (t.dst_memory_layout != 0u);
    const uint32_t src_gob_h = (t.src_block_size >> 4) & 0xFu;
    const uint32_t dst_gob_h = (t.dst_block_size >> 4) & 0xFu;

    /* If src is a live GPU RT, read back its pixels into guest RAM before guest-side CopyRect */
    if (src_rt && src_rt->initialized &&
        EnsureStagingBuffer(gpu, static_cast<VkDeviceSize>(src_rt->key.width) * src_rt->key.height * 4ULL)) {
        WaitForAllBatchSlots(gpu);
        VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
        VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);
        if (TransitionRtLayout(gpu, *src_rt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT) &&
            vkResetFences(dev, 1u, &gpu->fence) == VK_SUCCESS &&
            vkResetCommandPool(dev, gpu->cmd_pool, 0u) == VK_SUCCESS) {
            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                         VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) == VK_SUCCESS) {
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                copy.imageExtent = {src_rt->key.width, src_rt->key.height, 1u};
                vkCmdCopyImageToBuffer(gpu->cmd_buf, src_rt->color_images[0],
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, gpu->staging_buf, 1u, &copy);
                VkBufferMemoryBarrier bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                                          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                          gpu->staging_buf, 0u, VK_WHOLE_SIZE};
                vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_HOST_BIT, 0u, 0u, nullptr, 1u, &bmb, 0u, nullptr);
                if (vkEndCommandBuffer(gpu->cmd_buf) == VK_SUCCESS) {
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
                    if (vkQueueSubmit(queue, 1u, &si, gpu->fence) == VK_SUCCESS &&
                        vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
                        vmaInvalidateAllocation(gpu->allocator, gpu->staging_alloc, 0, VK_WHOLE_SIZE);
                        const uint32_t sx0 = std::min(t.src_x0_int, src_rt->key.width);
                        const uint32_t sy0 = std::min(t.src_y0_int, src_rt->key.height);
                        const uint32_t cw = std::min(t.dst_rect_w, src_rt->key.width - sx0);
                        const uint32_t ch = std::min(t.dst_rect_h, src_rt->key.height - sy0);
                        const uint8_t *rgba = static_cast<const uint8_t *>(gpu->staging_info.pMappedData);
                        const uint32_t row_b = cw * 4u;
                        const uint32_t dp = t.dst_pitch ? t.dst_pitch : (std::max(t.dst_width, t.dst_x0 + cw) * 4u);
                        for (uint32_t y = 0; y < ch; y++) {
                            const uint8_t *src_row = rgba + (static_cast<size_t>(sy0 + y) * src_rt->key.width + sx0) * 4u;
                            if (dst_pitch_layout) {
                                (void)WriteToGpuVa(gpu, t.dst_addr + static_cast<uint64_t>(t.dst_y0 + y) * dp + t.dst_x0 * 4u,
                                                   src_row, row_b);
                            }
                        }
                        if (!dst_pitch_layout && cw > 0u && ch > 0u) {
                            const uint32_t dw_b = std::max(t.dst_width, t.dst_x0 + cw) * 4u;
                            const uint32_t dh = std::max(t.dst_height, t.dst_y0 + ch);
                            const uint64_t bl_sz = ComputeBlockLinearSurfaceSize(dw_b, dh, 1u, dst_gob_h, 0u);
                            if (bl_sz > 0u && bl_sz <= 128ULL * 1024ULL * 1024ULL) {
                                std::vector<uint8_t> bl_dst(static_cast<size_t>(bl_sz), 0u);
                                (void)CopyFromGpuVa(gpu, t.dst_addr, bl_dst.data(), bl_sz);
                                for (uint32_t y = 0; y < ch; y++) {
                                    const uint8_t *src_row = rgba + (static_cast<size_t>(sy0 + y) * src_rt->key.width + sx0) * 4u;
                                    for (uint32_t x = 0; x < row_b;) {
                                        const uint32_t dx = t.dst_x0 * 4u + x;
                                        const uint32_t chunk = std::min(16u - (dx & 15u), row_b - x);
                                        const size_t off = ComputeBlockLinearOffset(dx, t.dst_y0 + y, t.dst_layer, dw_b, dh, dst_gob_h, 0u);
                                        if (off + chunk <= bl_dst.size()) std::memcpy(bl_dst.data() + off, src_row + x, chunk);
                                        x += chunk;
                                    }
                                }
                                (void)WriteToGpuVa(gpu, t.dst_addr, bl_dst.data(), bl_sz);
                            }
                        }
                        gpu->dma_generation++;
                        if (GpuTraceEnabled()) {
                            gpu->trace.fermi2d_gpu_hits++;
                        }
                        return;
                    }
                }
            }
        }
    }

    if (!src_rt && dst_rt && dst_rt->color_images[0] && bpp == 4u &&
        gpu->vk_ctx && gpu->vk_ctx->device && gpu->vk_ctx->graphics_queue) {
        const uint32_t dx0 = std::min(t.dst_x0, dst_rt->key.width);
        const uint32_t dy0 = std::min(t.dst_y0, dst_rt->key.height);
        const uint32_t cw = std::min(t.dst_rect_w, dst_rt->key.width - dx0);
        const uint32_t ch = std::min(t.dst_rect_h, dst_rt->key.height - dy0);
        const VkDeviceSize upload_bytes = static_cast<VkDeviceSize>(cw) * ch * 4ULL;
        if (cw > 0u && ch > 0u && EnsureStagingBuffer(gpu, upload_bytes)) {
            uint8_t *dst_px = static_cast<uint8_t *>(gpu->staging_info.pMappedData);
            const uint32_t row_b = cw * 4u;
            if (src_pitch_layout) {
                const uint32_t sp = t.src_pitch ? t.src_pitch : (std::max(t.src_width, t.src_x0_int + cw) * 4u);
                for (uint32_t y = 0; y < ch; y++) {
                    (void)CopyFromGpuVa(gpu, t.src_addr + static_cast<uint64_t>(t.src_y0_int + y) * sp + t.src_x0_int * 4u,
                                        dst_px + static_cast<size_t>(y) * row_b, row_b);
                }
            } else {
                const uint32_t sw_b = std::max(t.src_width, t.src_x0_int + cw) * 4u;
                const uint32_t sh = std::max(t.src_height, t.src_y0_int + ch);
                const uint64_t bl_sz = ComputeBlockLinearSurfaceSize(sw_b, sh, 1u, src_gob_h, 0u);
                if (bl_sz > 0u && bl_sz <= 128ULL * 1024ULL * 1024ULL) {
                    std::vector<uint8_t> bl_src(static_cast<size_t>(bl_sz), 0u);
                    if (CopyFromGpuVa(gpu, t.src_addr, bl_src.data(), bl_sz)) {
                        for (uint32_t y = 0; y < ch; y++) {
                            uint8_t *dst_row = dst_px + static_cast<size_t>(y) * row_b;
                            for (uint32_t x = 0; x < row_b;) {
                                const uint32_t sx = t.src_x0_int * 4u + x;
                                const uint32_t chunk = std::min(16u - (sx & 15u), row_b - x);
                                const size_t off = ComputeBlockLinearOffset(sx, t.src_y0_int + y, t.src_layer, sw_b, sh, src_gob_h, 0u);
                                if (off + chunk <= bl_src.size()) std::memcpy(dst_row + x, bl_src.data() + off, chunk);
                                x += chunk;
                            }
                        }
                    }
                }
            }
            vmaFlushAllocation(gpu->allocator, gpu->staging_alloc, 0, VK_WHOLE_SIZE);
            VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
            VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);
            if (TransitionRtLayout(gpu, *dst_rt, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT) &&
                vkResetFences(dev, 1u, &gpu->fence) == VK_SUCCESS &&
                vkResetCommandPool(dev, gpu->cmd_pool, 0u) == VK_SUCCESS) {
                VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                             VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) == VK_SUCCESS) {
                    VkBufferImageCopy reg{};
                    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                    reg.imageOffset = {static_cast<int32_t>(dx0), static_cast<int32_t>(dy0), 0};
                    reg.imageExtent = {cw, ch, 1u};
                    vkCmdCopyBufferToImage(gpu->cmd_buf, gpu->staging_buf, dst_rt->color_images[0],
                                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &reg);
                    if (vkEndCommandBuffer(gpu->cmd_buf) == VK_SUCCESS) {
                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
                        if (vkQueueSubmit(queue, 1u, &si, gpu->fence) == VK_SUCCESS) {
                            (void)vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX);
                        }
                    }
                }
                (void)TransitionRtLayout(gpu, *dst_rt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                if (!dst_rt->initialized) {
                    ClearBatchStaticTexCache(gpu);
                }
                dst_rt->initialized = true;
                dst_rt->last_use_seq = ++gpu->rt_use_seq;
                gpu->tex_rt_gen++;
                if (!dst_rt->owns_color[0]) {
                    if (CachedColorTarget *ct0 = FindCachedColorByKey(gpu, dst_rt->color_keys[0])) {
                        ct0->initialized = true;
                        ct0->last_use_seq = dst_rt->last_use_seq;
                    }
                }
                if (gpu->has_active_rt && gpu->active_rt_key == dst_rt->key) {
                    gpu->target_initialized = true;
                }
                if (GpuTraceEnabled()) {
                    gpu->trace.fermi2d_gpu_hits++;
                }
                return;
            }
        }
    }

    if (GpuTraceEnabled()) {
        gpu->trace.fermi2d_cpu_fallbacks++;
    }
    CopyGuestRect2D(
        gpu,
        t.src_addr, src_pitch_layout, t.src_pitch, t.src_width, t.src_height, src_gob_h, t.src_layer, t.src_x0_int, t.src_y0_int,
        t.dst_addr, dst_pitch_layout, t.dst_pitch, t.dst_width, t.dst_height, dst_gob_h, t.dst_layer, t.dst_x0, t.dst_y0,
        t.dst_rect_w, t.dst_rect_h, bpp);
    gpu->dma_generation++;
}

struct ComputeCbDesc {
    uint64_t addr = 0ULL;
    uint32_t size = 0u;
    bool enabled = false;
};

class ComputeEnvironment final : public Shader::Environment {
public:
    ComputeEnvironment(const EdenVkMaxwellGpu *gpu_in,
                       uint64_t program_base_in,
                       u32 start_address_in,
                       u32 cached_base_in,
                       std::span<const u64> code_words,
                       uint32_t bx_in,
                       uint32_t by_in,
                       uint32_t bz_in,
                       uint32_t shmem_size_in,
                       uint32_t local_mem_size_in,
                       const std::array<ComputeCbDesc, 8> &cbs_in,
                       uint64_t tic_addr_in,
                       uint32_t tic_limit_in)
        : gpu_{gpu_in},
          program_base_{program_base_in},
          cached_base_{cached_base_in},
          code_{code_words},
          bx_{bx_in},
          by_{by_in},
          bz_{bz_in},
          shmem_size_{shmem_size_in},
          local_mem_size_{local_mem_size_in},
          cbs_{cbs_in},
          tic_addr_{tic_addr_in},
          tic_limit_{tic_limit_in} {
        stage = Shader::Stage::Compute;
        start_address = start_address_in;
        is_proprietary_driver = (TextureBoundBuffer() == 2u);
    }

    [[nodiscard]] u64 ReadInstruction(u32 address) override {
        if (address >= cached_base_ && ((address - cached_base_) / sizeof(u64)) < code_.size()) {
            return code_[(address - cached_base_) / sizeof(u64)];
        }
        u64 insn = 0ULL;
        if (!gpu_ || program_base_ > UINT64_MAX - address ||
            !CopyFromGpuVa(gpu_, program_base_ + address, &insn, sizeof(insn))) {
            throw Shader::LogicError("Compute ReadInstruction out of bounds at 0x{:x}", address);
        }
        return insn;
    }

    [[nodiscard]] u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override {
        if (!gpu_ || cbuf_index >= cbs_.size()) {
            return 0u;
        }
        const auto &cb = cbs_[cbuf_index];
        if (!cb.enabled || cb.addr == 0ULL ||
            static_cast<uint64_t>(cbuf_offset) + 4ULL > cb.size ||
            cb.addr > UINT64_MAX - cbuf_offset) {
            return 0u;
        }
        u32 val = 0u;
        (void)CopyFromGpuVa(gpu_, cb.addr + cbuf_offset, &val, sizeof(val));
        return val;
    }

    [[nodiscard]] Shader::TextureType ReadTextureType(u32 raw_handle) override {
        uint32_t tic[8]{};
        if (!ReadTicEntry(raw_handle, tic)) {
            return Shader::TextureType::Color2D;
        }
        return DecodeTicTextureType(tic);
    }

    [[nodiscard]] Shader::TexturePixelFormat ReadTexturePixelFormat(u32 raw_handle) override {
        uint32_t tic[8]{};
        if (!ReadTicEntry(raw_handle, tic)) {
            return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
        }
        return DecodeTicFormat(tic).shader_format;
    }

    [[nodiscard]] bool IsTexturePixelFormatInteger(u32 raw_handle) override {
        uint32_t tic[8]{};
        if (!ReadTicEntry(raw_handle, tic)) {
            return false;
        }
        return DecodeTicFormat(tic).is_integer;
    }

    [[nodiscard]] u32 ReadViewportTransformState() override {
        return 1u;
    }

    [[nodiscard]] u32 TextureBoundBuffer() const override {
        return gpu_ ? gpu_->compute_tex_cb_index : 0u;
    }

    [[nodiscard]] u32 LocalMemorySize() const override {
        return local_mem_size_;
    }

    [[nodiscard]] u32 SharedMemorySize() const override {
        return shmem_size_;
    }

    [[nodiscard]] std::array<u32, 3> WorkgroupSize() const override {
        return {bx_, by_, bz_};
    }

    [[nodiscard]] bool HasHLEMacroState() const override {
        return false;
    }

    [[nodiscard]] std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank,
                                                                               u32 offset) override {
        (void)bank;
        (void)offset;
        return std::nullopt;
    }

    void Dump(u64 pipeline_hash, u64 shader_hash) override {
        (void)pipeline_hash;
        (void)shader_hash;
    }

private:
    bool ReadTicEntry(u32 raw_handle, uint32_t out_tic[8]) const {
        if (!gpu_ || tic_addr_ == 0ULL) {
            return false;
        }
        const uint32_t tic_idx = raw_handle & 0xFFFFFu;
        if (tic_limit_ != 0u && tic_idx > tic_limit_) {
            return false;
        }
        const uint64_t off = static_cast<uint64_t>(tic_idx) * 32ULL;
        if (tic_addr_ > UINT64_MAX - off) {
            return false;
        }
        return CopyFromGpuVa(gpu_, tic_addr_ + off, out_tic, 32ULL);
    }

    const EdenVkMaxwellGpu *gpu_;
    uint64_t program_base_;
    u32 cached_base_;
    std::span<const u64> code_;
    uint32_t bx_;
    uint32_t by_;
    uint32_t bz_;
    uint32_t shmem_size_;
    uint32_t local_mem_size_;
    std::array<ComputeCbDesc, 8> cbs_;
    uint64_t tic_addr_;
    uint32_t tic_limit_;
};

const CachedComputePipeline *GetOrCreateComputePipeline(
    EdenVkMaxwellGpu *gpu,
    uint64_t shader_va,
    uint32_t prog_start,
    uint32_t bx,
    uint32_t by,
    uint32_t bz,
    uint32_t shmem_size,
    uint32_t local_mem_size,
    const std::array<ComputeCbDesc, 8> &cbs,
    uint64_t eff_tic_addr,
    uint32_t eff_tic_limit
) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device) {
        return nullptr;
    }
    const uint64_t avail = ClampAvailableGpuBytes(gpu, shader_va, kMaxShaderScanBytes);
    if (avail < 16ULL) {
        return nullptr;
    }

    const uint64_t hash_sz = std::min<uint64_t>(avail, 4096ULL);
    std::vector<uint8_t> hash_tmp(static_cast<size_t>(hash_sz), 0u);
    if (!CopyFromGpuVa(gpu, shader_va, hash_tmp.data(), hash_sz)) {
        return nullptr;
    }
    uint64_t head0 = 0ULL;
    uint64_t head1 = 0ULL;
    std::memcpy(&head0, hash_tmp.data(), sizeof(head0));
    std::memcpy(&head1, hash_tmp.data() + sizeof(head0), sizeof(head1));
    if (head0 == 0ULL && head1 == 0ULL) {
        return nullptr;
    }

    uint64_t key = 14695981039346656037ULL;
    key = HashMix64(key, &shader_va, sizeof(shader_va));
    key = HashMix64(key, &avail, sizeof(avail));
    key = HashMix64(key, hash_tmp.data(), hash_tmp.size());
    const uint32_t state_words[6] = {
        bx, by, bz, shmem_size, local_mem_size, gpu->compute_tex_cb_index
    };
    key = HashMix64(key, state_words, sizeof(state_words));

    if (auto it = gpu->compute_pipeline_cache.find(key); it != gpu->compute_pipeline_cache.end()) {
        return &it->second;
    }

    std::vector<uint8_t> code_raw(static_cast<size_t>(avail), 0u);
    if (!CopyFromGpuVa(gpu, shader_va, code_raw.data(), avail)) {
        return nullptr;
    }
    const size_t word_count = code_raw.size() / sizeof(u64);
    std::vector<u64> code_words(word_count);
    std::memcpy(code_words.data(), code_raw.data(), word_count * sizeof(u64));

    Shader::Info program_info{};
    Shader::Backend::Bindings bindings{};
    std::vector<uint32_t> spirv;
    std::vector<UboSlotMap> ubo_slots;
    std::vector<SsboSlotMap> ssbo_slots;
    std::vector<TexBufSlotMap> texbuf_slots;
    std::vector<ImgBufSlotMap> imgbuf_slots;
    std::vector<TexSlotMap> tex_slots;
    std::vector<ImgSlotMap> img_slots;

    try {
        Shader::Profile profile{};
        profile.supported_spirv = 0x00010300u;
        profile.unified_descriptor_binding = true;
        profile.min_ssbo_alignment = 16;

        Shader::HostTranslateInfo host_info{};
        host_info.min_ssbo_alignment = 16;
        host_info.ApplyDescriptorLimitPolicy();

        ComputeEnvironment env{
            gpu, gpu->compute_code_addr, prog_start, prog_start, code_words,
            bx, by, bz, shmem_size, local_mem_size, cbs, eff_tic_addr, eff_tic_limit
        };
        Shader::ObjectPool<Shader::IR::Inst> inst_pool;
        Shader::ObjectPool<Shader::IR::Block> block_pool;
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool;
        Shader::Maxwell::Flow::CFG cfg{env, flow_pool, env.StartAddress()};
        Shader::IR::Program program{
            Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg, host_info)
        };

        RecordStageDescriptors(0u, VK_SHADER_STAGE_COMPUTE_BIT, program.info,
                               bindings.unified,
                               ubo_slots, ssbo_slots, texbuf_slots, imgbuf_slots, tex_slots, img_slots);
        Shader::RuntimeInfo rt_info{};
        spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, rt_info, program, bindings);
        program_info = std::move(program.info);
    } catch (const std::exception &ex) {
        if (GpuTraceEnabled() && gpu->trace.logged_pipe_exc < 16u) {
            gpu->trace.logged_pipe_exc++;
            std::fprintf(
                stderr,
                "[GPU_TRACE] comp_exc va=0x%llx blk=(%ux%ux%u) shmem=0x%x msg=%s\n",
                static_cast<unsigned long long>(shader_va),
                bx, by, bz, shmem_size, ex.what()
            );
            std::fflush(stderr);
        }
        return nullptr;
    }

    if (spirv.empty() || ubo_slots.size() > kMaxUboSlots) {
        return nullptr;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    CachedComputePipeline cached{};
    cached.info = std::move(program_info);
    cached.bindings = bindings;
    cached.ubo_slots = std::move(ubo_slots);
    cached.ssbo_slots = std::move(ssbo_slots);
    cached.texbuf_slots = std::move(texbuf_slots);
    cached.imgbuf_slots = std::move(imgbuf_slots);
    cached.tex_slots = std::move(tex_slots);
    cached.img_slots = std::move(img_slots);
    cached.cs_words = static_cast<uint32_t>(spirv.size());

    auto cleanup_cached = [&]() {
        if (cached.pipeline) vkDestroyPipeline(dev, cached.pipeline, nullptr);
        if (cached.layout) vkDestroyPipelineLayout(dev, cached.layout, nullptr);
        if (cached.dsl) vkDestroyDescriptorSetLayout(dev, cached.dsl, nullptr);
        if (cached.cs_module) vkDestroyShaderModule(dev, cached.cs_module, nullptr);
    };

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spirv.size() * sizeof(uint32_t);
    sm_ci.pCode = spirv.data();
    if (vkCreateShaderModule(dev, &sm_ci, nullptr, &cached.cs_module) != VK_SUCCESS) {
        cleanup_cached();
        return nullptr;
    }

    const bool has_descriptors = !cached.ubo_slots.empty() || !cached.ssbo_slots.empty() ||
                                 !cached.texbuf_slots.empty() || !cached.imgbuf_slots.empty() ||
                                 !cached.tex_slots.empty() || !cached.img_slots.empty();
    if (has_descriptors) {
        std::vector<VkDescriptorSetLayoutBinding> layout_bindings;
        for (const auto &slot : cached.ubo_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
        for (const auto &slot : cached.ssbo_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
        for (const auto &slot : cached.texbuf_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, slot.count, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
        for (const auto &slot : cached.imgbuf_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, slot.count, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
        for (const auto &slot : cached.tex_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, slot.count, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
        for (const auto &slot : cached.img_slots) {
            layout_bindings.push_back({slot.binding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, slot.count, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = static_cast<uint32_t>(layout_bindings.size());
        dsl_ci.pBindings = layout_bindings.data();
        if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &cached.dsl) != VK_SUCCESS) {
            cleanup_cached();
            return nullptr;
        }
    }

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = cached.dsl ? 1u : 0u;
    pl_ci.pSetLayouts = cached.dsl ? &cached.dsl : nullptr;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &cached.layout) != VK_SUCCESS) {
        cleanup_cached();
        return nullptr;
    }

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = cached.cs_module;
    cp_ci.stage.pName = "main";
    cp_ci.layout = cached.layout;
    if (vkCreateComputePipelines(dev, gpu->vk_pipeline_cache, 1u, &cp_ci, nullptr, &cached.pipeline) != VK_SUCCESS) {
        cleanup_cached();
        return nullptr;
    }

    auto [ins, ok] = gpu->compute_pipeline_cache.emplace(key, std::move(cached));
    (void)ok;
    return &ins->second;
}

void ExecuteComputeDispatch(EdenVkMaxwellGpu *gpu) {
    if (!gpu) {
        return;
    }
    (void)FlushPendingDraws(gpu);
    WaitForAllBatchSlots(gpu);
    if (!gpu->vk_ctx || !gpu->vk_ctx->device || !gpu->vk_ctx->graphics_queue ||
        !gpu->allocator || gpu->compute_qmd_addr == 0ULL) {
        return;
    }

    uint32_t qmd[64]{};
    if (!CopyFromGpuVa(gpu, gpu->compute_qmd_addr, qmd, sizeof(qmd))) {
        return;
    }

    const uint32_t prog_start = qmd[0x8];
    const bool linked_tsc = ((qmd[0xB] >> 30) & 1u) != 0u;
    const uint32_t gx = qmd[0xC] & 0x7FFFFFFFu;
    const uint32_t gy = qmd[0xD] & 0xFFFFu;
    const uint32_t gz = (qmd[0xD] >> 16) & 0xFFFFu;
    const uint32_t shmem_size = qmd[0x11] & 0x3FFFFu;
    const uint32_t bx = (qmd[0x12] >> 16) & 0xFFFFu;
    const uint32_t by = qmd[0x13] & 0xFFFFu;
    const uint32_t bz = (qmd[0x13] >> 16) & 0xFFFFu;
    if (gx == 0u || gy == 0u || gz == 0u || bx == 0u || by == 0u || bz == 0u) {
        return;
    }

    const uint32_t cb_valid_mask = qmd[0x14] & 0xFFu;
    std::array<ComputeCbDesc, 8> cbs{};
    for (uint32_t i = 0u; i < 8u; i++) {
        const uint32_t w0 = qmd[0x1D + 2u * i];
        const uint32_t w1 = qmd[0x1E + 2u * i];
        cbs[i].addr = (static_cast<uint64_t>(w1 & 0xFFu) << 32) | static_cast<uint64_t>(w0);
        cbs[i].size = (w1 >> 15) & 0x1FFFFu;
        cbs[i].enabled = ((cb_valid_mask >> i) & 1u) != 0u && cbs[i].addr != 0ULL;
    }

    const uint32_t local_pos = qmd[0x2D] & 0xFFFFFu;
    const uint32_t local_neg = qmd[0x2E] & 0xFFFFFu;
    const uint32_t local_mem_size = (local_pos + local_neg > 0u) ? (local_pos + local_neg) : 0x1000u;

    if (gpu->compute_code_addr > UINT64_MAX - prog_start) {
        return;
    }
    const uint64_t shader_va = gpu->compute_code_addr + prog_start;

    const uint64_t eff_tic_addr = gpu->compute_tic_addr ? gpu->compute_tic_addr : gpu->tic_addr;
    const uint32_t eff_tic_limit = gpu->compute_tic_addr ? gpu->compute_tic_limit : gpu->tic_limit;
    const uint64_t eff_tsc_addr = gpu->compute_tsc_addr ? gpu->compute_tsc_addr : gpu->tsc_addr;
    const uint32_t eff_tsc_limit = gpu->compute_tsc_addr ? gpu->compute_tsc_limit : gpu->tsc_limit;

    const CachedComputePipeline *pipe = GetOrCreateComputePipeline(
        gpu, shader_va, prog_start, bx, by, bz, shmem_size, local_mem_size,
        cbs, eff_tic_addr, eff_tic_limit
    );
    if (!pipe) {
        if (GpuTraceEnabled() && gpu->trace.logged_comp_exec < 16u) {
            gpu->trace.logged_comp_exec++;
            std::fprintf(
                stderr,
                "[GPU_TRACE] comp_exec#%u va=0x%llx grid=(%ux%ux%u) ssbo=0 ubo=0 tex=0 ok=0\n",
                gpu->trace.logged_comp_exec,
                static_cast<unsigned long long>(shader_va),
                gx, gy, gz
            );
            std::fflush(stderr);
        }
        return;
    }

    auto read_cb_u32 = [&](uint32_t cbuf_idx, uint32_t offset) -> uint32_t {
        if (cbuf_idx >= cbs.size()) return 0u;
        const auto &cb = cbs[cbuf_idx];
        if (!cb.enabled || cb.addr == 0ULL ||
            static_cast<uint64_t>(offset) + 4ULL > cb.size ||
            cb.addr > UINT64_MAX - offset) {
            return 0u;
        }
        uint32_t v = 0u;
        (void)CopyFromGpuVa(gpu, cb.addr + offset, &v, sizeof(v));
        return v;
    };
    auto read_cb_u64 = [&](uint32_t cbuf_idx, uint32_t offset) -> uint64_t {
        if (cbuf_idx >= cbs.size()) return 0ULL;
        const auto &cb = cbs[cbuf_idx];
        if (!cb.enabled || cb.addr == 0ULL ||
            static_cast<uint64_t>(offset) + 8ULL > cb.size ||
            cb.addr > UINT64_MAX - offset) {
            return 0ULL;
        }
        uint64_t v = 0ULL;
        (void)CopyFromGpuVa(gpu, cb.addr + offset, &v, sizeof(v));
        return v;
    };
    auto clamp_bytes = [&](uint64_t va, uint64_t max_bytes) -> uint64_t {
        if (va == 0ULL || max_bytes == 0ULL) return 0ULL;
        if (max_bytes < 32ULL) {
            uint64_t dummy = 0ULL;
            if (ResolveGpuVa(gpu, va, max_bytes, dummy)) {
                return max_bytes;
            }
            for (uint64_t n = max_bytes; n >= 4ULL; n -= 4ULL) {
                if (ResolveGpuVa(gpu, va, n, dummy)) {
                    return n;
                }
            }
            return 0ULL;
        }
        return ClampAvailableGpuBytes(gpu, va, max_bytes);
    };

    if (!pipe->info.image_descriptors.empty() && eff_tic_addr != 0ULL) {
        for (const auto &img_desc : pipe->info.image_descriptors) {
            for (uint32_t c = 0u; c < img_desc.count; c++) {
                const uint32_t raw_handle = read_cb_u32(
                    img_desc.cbuf_index,
                    img_desc.cbuf_offset + (c << img_desc.size_shift)
                );
                const uint32_t tic_idx = raw_handle & 0xFFFFFu;
                if (eff_tic_limit != 0u && tic_idx > eff_tic_limit) {
                    continue;
                }
                const uint64_t tic_off = static_cast<uint64_t>(tic_idx) * 32ULL;
                if (eff_tic_addr > UINT64_MAX - tic_off) {
                    continue;
                }
                uint32_t tic[8]{};
                if (!CopyFromGpuVa(gpu, eff_tic_addr + tic_off, tic, sizeof(tic))) {
                    continue;
                }
                const uint64_t img_va =
                    (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | static_cast<uint64_t>(tic[1]);
                int att_idx = 0;
                if (img_va != 0ULL && FindCachedRtAttachmentByGpuVa(gpu, img_va, att_idx) != nullptr) {
                    if (GpuTraceEnabled() && gpu->trace.logged_comp_img_rt < 16u) {
                        gpu->trace.logged_comp_img_rt++;
                        std::fprintf(
                            stderr,
                            "[GPU_TRACE] comp_img_rt#%u va=0x%llx img_va=0x%llx att=%d written=%d\n",
                            gpu->trace.logged_comp_img_rt,
                            static_cast<unsigned long long>(shader_va),
                            static_cast<unsigned long long>(img_va),
                            att_idx,
                            img_desc.is_written ? 1 : 0
                        );
                        std::fflush(stderr);
                    }
                }
            }
        }
    }

    struct TempCompBuffer {
        VkBuffer buf = VK_NULL_HANDLE;
        VmaAllocation alloc = VK_NULL_HANDLE;
        VmaAllocationInfo info{};
        VkDeviceSize size = 0;
        uint64_t guest_va = 0;
        uint64_t copy_bytes = 0;
        bool readback = false;
    };

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);

    std::vector<TempCompBuffer> temp_ubos;
    std::vector<TempCompBuffer> temp_ssbos;
    std::vector<std::pair<VkSampler, VkImageView>> resolved_texs;
    VkDescriptorPool temp_pool = VK_NULL_HANDLE;
    VkDescriptorSet temp_ds = VK_NULL_HANDLE;
    bool ok = false;

    auto acquire_comp_buf = [&](std::vector<CompScratchBuf> &pool,
                                size_t slot_idx,
                                VkDeviceSize buf_sz,
                                VkBufferUsageFlags usage,
                                bool host_random,
                                TempCompBuffer &out) -> bool {
        if (pool.size() <= slot_idx) {
            pool.resize(slot_idx + 1u);
        }
        CompScratchBuf &entry = pool[slot_idx];
        if (entry.buf != VK_NULL_HANDLE &&
            (entry.capacity < buf_sz || (host_random && !entry.host_random))) {
            vmaDestroyBuffer(gpu->allocator, entry.buf, entry.alloc);
            entry = {};
        }
        if (entry.buf == VK_NULL_HANDLE) {
            const VkDeviceSize alloc_sz = std::max<VkDeviceSize>(buf_sz, 64ULL * 1024ULL);
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = alloc_sz;
            bci.usage = usage;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo vaci{};
            vaci.usage = VMA_MEMORY_USAGE_AUTO;
            vaci.flags = host_random
                             ? (VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT)
                             : (VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                                VMA_ALLOCATION_CREATE_MAPPED_BIT);
            vaci.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            if (vmaCreateBuffer(gpu->allocator, &bci, &vaci, &entry.buf, &entry.alloc, &entry.info) != VK_SUCCESS ||
                !entry.info.pMappedData) {
                if (entry.buf) {
                    vmaDestroyBuffer(gpu->allocator, entry.buf, entry.alloc);
                    entry = {};
                }
                return false;
            }
            entry.capacity = alloc_sz;
            entry.host_random = host_random;
        }
        out.buf = entry.buf;
        out.alloc = entry.alloc;
        out.info = entry.info;
        out.size = buf_sz;
        return true;
    };

    auto cleanup_temp = [&]() {
        (void)temp_pool;
    };

    do {
        /* 1. Prepare UBO buffers */
        temp_ubos.resize(pipe->ubo_slots.size());
        bool alloc_ok = true;
        for (size_t s = 0; s < pipe->ubo_slots.size(); s++) {
            const auto &slot = pipe->ubo_slots[s];
            const ComputeCbDesc cb = (slot.cbuf_slot < cbs.size()) ? cbs[slot.cbuf_slot] : ComputeCbDesc{};
            uint64_t copy_sz = 0ULL;
            if (cb.enabled && cb.addr != 0ULL && cb.size > 0u) {
                const uint64_t req_sz = std::min<uint64_t>(cb.size, kUboSlotSize);
                copy_sz = clamp_bytes(cb.addr, req_sz);
            }
            const VkDeviceSize buf_sz = std::max<VkDeviceSize>(
                16ULL, static_cast<VkDeviceSize>((std::max<uint64_t>(copy_sz, 16ULL) + 15ULL) & ~15ULL)
            );
            if (!acquire_comp_buf(gpu->comp_ubo_pool, s, buf_sz, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, false, temp_ubos[s])) {
                alloc_ok = false;
                break;
            }
            if (copy_sz > 0ULL &&
                CopyFromGpuVa(gpu, cb.addr, temp_ubos[s].info.pMappedData, copy_sz)) {
                if (buf_sz > copy_sz) {
                    std::memset(static_cast<uint8_t *>(temp_ubos[s].info.pMappedData) + copy_sz,
                                0, static_cast<size_t>(buf_sz - copy_sz));
                }
            } else {
                std::memset(temp_ubos[s].info.pMappedData, 0, static_cast<size_t>(buf_sz));
            }
            vmaFlushAllocation(gpu->allocator, temp_ubos[s].alloc, 0u, buf_sz);
        }
        if (!alloc_ok) break;

        /* 2. Prepare SSBO buffers */
        constexpr uint64_t kMaxCompSsboBytes = 16ULL * 1024ULL * 1024ULL;
        temp_ssbos.resize(pipe->ssbo_slots.size());
        for (size_t s = 0; s < pipe->ssbo_slots.size(); s++) {
            const auto &slot = pipe->ssbo_slots[s];
            const uint64_t ssbo_va = read_cb_u64(slot.cbuf_index, slot.cbuf_offset);
            const uint64_t next_qword = read_cb_u64(slot.cbuf_index, slot.cbuf_offset + 8u);
            const uint32_t ssbo_sz_lo = static_cast<uint32_t>(next_qword & 0xFFFFFFFFULL);
            const uint32_t ssbo_sz_hi = static_cast<uint32_t>(next_qword >> 32);
            const uint64_t req_sz = (ssbo_sz_hi == 0u && ssbo_sz_lo != 0u)
                                        ? std::min<uint64_t>(ssbo_sz_lo, kMaxCompSsboBytes)
                                        : kMaxCompSsboBytes;
            const uint64_t avail = (ssbo_va != 0ULL) ? clamp_bytes(ssbo_va, req_sz) : 0ULL;
            const VkDeviceSize buf_sz = (avail > 0ULL)
                                            ? static_cast<VkDeviceSize>((avail + 15ULL) & ~15ULL)
                                            : 256ULL;
            if (!acquire_comp_buf(gpu->comp_ssbo_pool, s, buf_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                  slot.is_written && avail > 0ULL, temp_ssbos[s])) {
                alloc_ok = false;
                break;
            }
            if (avail > 0ULL && CopyFromGpuVa(gpu, ssbo_va, temp_ssbos[s].info.pMappedData, avail)) {
                if (buf_sz > avail) {
                    std::memset(static_cast<uint8_t *>(temp_ssbos[s].info.pMappedData) + avail,
                                0, static_cast<size_t>(buf_sz - avail));
                }
                temp_ssbos[s].guest_va = ssbo_va;
                temp_ssbos[s].copy_bytes = avail;
                temp_ssbos[s].readback = slot.is_written;
            } else {
                std::memset(temp_ssbos[s].info.pMappedData, 0, static_cast<size_t>(buf_sz));
            }
            vmaFlushAllocation(gpu->allocator, temp_ssbos[s].alloc, 0u, buf_sz);
        }
        if (!alloc_ok) break;

        /* 3. Resolve textures */
        if (!pipe->tex_slots.empty()) {
            size_t total_tex = 0u;
            for (const auto &slot : pipe->tex_slots) {
                total_tex += slot.count;
            }
            resolved_texs.reserve(total_tex);

            const bool saved_active_rt = gpu->has_active_rt;
            const bool saved_active_depth = gpu->has_active_depth;
            gpu->has_active_rt = false;
            gpu->has_active_depth = false;
            gpu->rt_state_clean = false;
            gpu->tex_rt_gen++;

            bool tex_ok = true;
            for (size_t ti = 0u; ti < pipe->tex_slots.size(); ti++) {
                const auto &slot = pipe->tex_slots[ti];
                const Shader::TextureDescriptor *tdesc =
                    (ti < pipe->info.texture_descriptors.size()) ? &pipe->info.texture_descriptors[ti] : nullptr;
                for (uint32_t c = 0u; c < slot.count; c++) {
                    const uint32_t shift = tdesc ? tdesc->size_shift : 2u;
                    const uint32_t off = slot.cbuf_offset + (c << shift);
                    uint32_t raw_handle = read_cb_u32(slot.cbuf_index, off);
                    if (tdesc && tdesc->has_secondary) {
                        const uint32_t sec_raw = read_cb_u32(
                            tdesc->secondary_cbuf_index, tdesc->secondary_cbuf_offset
                        );
                        raw_handle = (raw_handle << tdesc->shift_left) |
                                     (sec_raw << tdesc->secondary_shift_left);
                    }
                    const uint32_t tic_idx = raw_handle & 0xFFFFFu;
                    const uint32_t tsc_idx = linked_tsc ? tic_idx : ((raw_handle >> 20) & 0xFFFu);
                    const CachedTexture *tex = GetOrUploadTextureWithPool(
                        gpu, tic_idx, tsc_idx,
                        eff_tic_addr, eff_tic_limit,
                        eff_tsc_addr, eff_tsc_limit,
                        true
                    );
                    if (!tex) {
                        tex = GetOrCreateFallbackWhiteTexture(gpu);
                    }
                    if (!tex) {
                        tex_ok = false;
                        break;
                    }
                    resolved_texs.push_back({tex->sampler, tex->view});
                }
                if (!tex_ok) break;
            }

            gpu->has_active_rt = saved_active_rt;
            gpu->has_active_depth = saved_active_depth;
            gpu->tex_rt_gen++;
            if (!tex_ok) break;

            if (gpu->batch_open && !FlushPendingDraws(gpu)) {
                break;
            }
        }

        /* 4. Allocate & populate temporary descriptor set if needed */
        if (pipe->dsl != VK_NULL_HANDLE) {
            std::vector<VkDescriptorPoolSize> pool_sizes;
            if (!pipe->ubo_slots.empty()) {
                pool_sizes.push_back({VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, static_cast<uint32_t>(pipe->ubo_slots.size())});
            }
            if (!pipe->ssbo_slots.empty()) {
                pool_sizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<uint32_t>(pipe->ssbo_slots.size())});
            }
            uint32_t texbuf_cnt = 0u;
            for (const auto &s : pipe->texbuf_slots) texbuf_cnt += s.count;
            if (texbuf_cnt > 0u) {
                pool_sizes.push_back({VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, texbuf_cnt});
            }
            uint32_t imgbuf_cnt = 0u;
            for (const auto &s : pipe->imgbuf_slots) imgbuf_cnt += s.count;
            if (imgbuf_cnt > 0u) {
                pool_sizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, imgbuf_cnt});
            }
            if (!resolved_texs.empty()) {
                pool_sizes.push_back({VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, static_cast<uint32_t>(resolved_texs.size())});
            }
            uint32_t img_cnt = 0u;
            for (const auto &s : pipe->img_slots) img_cnt += s.count;
            if (img_cnt > 0u) {
                pool_sizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, img_cnt});
            }

            uint32_t max_desc_need = 1u;
            for (const auto &ps : pool_sizes) {
                if (ps.descriptorCount > max_desc_need) {
                    max_desc_need = ps.descriptorCount;
                }
            }
            if (gpu->comp_desc_pool == VK_NULL_HANDLE || gpu->comp_desc_cap < max_desc_need) {
                if (gpu->comp_desc_pool != VK_NULL_HANDLE) {
                    vkDestroyDescriptorPool(dev, gpu->comp_desc_pool, nullptr);
                    gpu->comp_desc_pool = VK_NULL_HANDLE;
                }
                const uint32_t cap = std::max<uint32_t>(64u, max_desc_need * 2u);
                const std::array<VkDescriptorPoolSize, 6> fixed_sizes{{
                    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, cap},
                    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, cap},
                    {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, cap},
                    {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, cap},
                    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, cap},
                    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, cap},
                }};
                VkDescriptorPoolCreateInfo dp_ci{};
                dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                dp_ci.maxSets = 8u;
                dp_ci.poolSizeCount = static_cast<uint32_t>(fixed_sizes.size());
                dp_ci.pPoolSizes = fixed_sizes.data();
                if (vkCreateDescriptorPool(dev, &dp_ci, nullptr, &gpu->comp_desc_pool) != VK_SUCCESS) {
                    gpu->comp_desc_cap = 0u;
                    break;
                }
                gpu->comp_desc_cap = cap;
            } else {
                (void)vkResetDescriptorPool(dev, gpu->comp_desc_pool, 0u);
            }
            temp_pool = gpu->comp_desc_pool;

            VkDescriptorSetAllocateInfo ds_ai{};
            ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ds_ai.descriptorPool = temp_pool;
            ds_ai.descriptorSetCount = 1u;
            ds_ai.pSetLayouts = &pipe->dsl;
            if (vkAllocateDescriptorSets(dev, &ds_ai, &temp_ds) != VK_SUCCESS) {
                break;
            }

            gpu->scratch_buf_infos.clear();
            gpu->scratch_img_infos.clear();
            gpu->scratch_buf_views.clear();
            gpu->scratch_writes.clear();
            gpu->scratch_buf_infos.reserve(temp_ubos.size() + temp_ssbos.size());
            gpu->scratch_img_infos.reserve(resolved_texs.size() + img_cnt);
            gpu->scratch_buf_views.reserve(texbuf_cnt + imgbuf_cnt);

            for (size_t s = 0; s < pipe->ubo_slots.size(); s++) {
                gpu->scratch_buf_infos.push_back({temp_ubos[s].buf, 0u, temp_ubos[s].size});
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = temp_ds;
                w.dstBinding = pipe->ubo_slots[s].binding;
                w.descriptorCount = 1u;
                w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                w.pBufferInfo = &gpu->scratch_buf_infos.back();
                gpu->scratch_writes.push_back(w);
            }
            for (size_t s = 0; s < pipe->ssbo_slots.size(); s++) {
                gpu->scratch_buf_infos.push_back({temp_ssbos[s].buf, 0u, temp_ssbos[s].size});
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = temp_ds;
                w.dstBinding = pipe->ssbo_slots[s].binding;
                w.descriptorCount = 1u;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo = &gpu->scratch_buf_infos.back();
                gpu->scratch_writes.push_back(w);
            }
            for (const auto &slot : pipe->texbuf_slots) {
                const size_t first_bv = gpu->scratch_buf_views.size();
                for (uint32_t c = 0u; c < slot.count; c++) {
                    gpu->scratch_buf_views.push_back(gpu->fallback_texbuf_view);
                }
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = temp_ds;
                w.dstBinding = slot.binding;
                w.descriptorCount = slot.count;
                w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
                w.pTexelBufferView = &gpu->scratch_buf_views[first_bv];
                gpu->scratch_writes.push_back(w);
            }
            for (const auto &slot : pipe->imgbuf_slots) {
                const size_t first_bv = gpu->scratch_buf_views.size();
                for (uint32_t c = 0u; c < slot.count; c++) {
                    gpu->scratch_buf_views.push_back(gpu->fallback_texbuf_view);
                }
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = temp_ds;
                w.dstBinding = slot.binding;
                w.descriptorCount = slot.count;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                w.pTexelBufferView = &gpu->scratch_buf_views[first_bv];
                gpu->scratch_writes.push_back(w);
            }
            size_t tex_cursor = 0u;
            for (const auto &slot : pipe->tex_slots) {
                const size_t first_img = gpu->scratch_img_infos.size();
                for (uint32_t c = 0u; c < slot.count; c++) {
                    const auto &tv = resolved_texs[tex_cursor++];
                    gpu->scratch_img_infos.push_back({tv.first, tv.second, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
                }
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = temp_ds;
                w.dstBinding = slot.binding;
                w.descriptorCount = slot.count;
                w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                w.pImageInfo = &gpu->scratch_img_infos[first_img];
                gpu->scratch_writes.push_back(w);
            }
            for (const auto &slot : pipe->img_slots) {
                const size_t first_img = gpu->scratch_img_infos.size();
                for (uint32_t c = 0u; c < slot.count; c++) {
                    gpu->scratch_img_infos.push_back({VK_NULL_HANDLE, gpu->fallback_storage_view, VK_IMAGE_LAYOUT_GENERAL});
                }
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = temp_ds;
                w.dstBinding = slot.binding;
                w.descriptorCount = slot.count;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w.pImageInfo = &gpu->scratch_img_infos[first_img];
                gpu->scratch_writes.push_back(w);
            }
            if (!gpu->scratch_writes.empty()) {
                vkUpdateDescriptorSets(dev, static_cast<uint32_t>(gpu->scratch_writes.size()),
                                       gpu->scratch_writes.data(), 0u, nullptr);
            }
        }

        /* 5. Record & submit compute dispatch */
        if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
            vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
            break;
        }
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) {
            break;
        }

        vkCmdBindPipeline(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
        if (pipe->dsl != VK_NULL_HANDLE && temp_ds != VK_NULL_HANDLE) {
            vkCmdBindDescriptorSets(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout,
                                    0u, 1u, &temp_ds, 0u, nullptr);
        }
        vkCmdDispatch(gpu->cmd_buf, gx, gy, gz);

        VkMemoryBarrier mem_barrier{};
        mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mem_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mem_barrier.dstAccessMask =
            VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
            VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(
            gpu->cmd_buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0u, 1u, &mem_barrier, 0u, nullptr, 0u, nullptr
        );

        if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) {
            break;
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &gpu->cmd_buf;
        if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS) {
            break;
        }
        if (vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            (void)vkQueueWaitIdle(queue);
            break;
        }

        /* 6. Read back written SSBOs to guest RAM */
        bool wrote_guest = false;
        for (const auto &ssbo : temp_ssbos) {
            if (!ssbo.readback || ssbo.guest_va == 0ULL || ssbo.copy_bytes == 0ULL) {
                continue;
            }
            vmaInvalidateAllocation(gpu->allocator, ssbo.alloc, 0u, ssbo.size);
            if (WriteToGpuVa(gpu, ssbo.guest_va, ssbo.info.pMappedData, ssbo.copy_bytes)) {
                InvalidateBatchCachesForRange(gpu, ssbo.guest_va, ssbo.copy_bytes);
                wrote_guest = true;
            }
        }
        if (wrote_guest) {
            gpu->dma_generation++;
        }
        ok = true;
    } while (false);

    cleanup_temp();

    if (GpuTraceEnabled() && gpu->trace.logged_comp_exec < 16u) {
        gpu->trace.logged_comp_exec++;
        std::fprintf(
            stderr,
            "[GPU_TRACE] comp_exec#%u va=0x%llx grid=(%ux%ux%u) ssbo=%zu ubo=%zu tex=%zu ok=%d\n",
            gpu->trace.logged_comp_exec,
            static_cast<unsigned long long>(shader_va),
            gx, gy, gz,
            pipe->ssbo_slots.size(),
            pipe->ubo_slots.size(),
            resolved_texs.size(),
            ok ? 1 : 0
        );
        std::fflush(stderr);
    }
}

int ApplyPullerOrSubchannelMethod(EdenVkMaxwellGpu *gpu, uint32_t subch, uint32_t method, uint32_t value) {
    /* Puller methods < 0x40 */
    if (method < 0x40u) {
        if (FlushPendingMme(gpu) != 0) return -1;
        switch (method) {
        case 0x00u: /* SET_OBJECT / BindObject */
            if (subch < kMaxSubchannels) {
                gpu->subchannels[subch] = value & 0xFFFFu;
            }
            if (GpuTraceEnabled()) {
                gpu->trace.subch_bind_count++;
                if (gpu->trace.logged_set_object < 8u) {
                    gpu->trace.logged_set_object++;
                    std::fprintf(
                        stderr,
                        "[GPU_TRACE] SET_OBJECT#%u subch=%u cls=0x%04x raw=0x%08x\n",
                        gpu->trace.logged_set_object,
                        subch,
                        value & 0xFFFFu,
                        value
                    );
                }
            }
            return 0;
        case 0x04u: /* SEMAPHORE_ADDRESS_HIGH */
            gpu->puller_sem_addr = (gpu->puller_sem_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
            return 0;
        case 0x05u: /* SEMAPHORE_ADDRESS_LOW */
            gpu->puller_sem_addr = (gpu->puller_sem_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
            return 0;
        case 0x06u: /* SEMAPHORE_SEQUENCE */
            gpu->puller_sem_seq = value;
            return 0;
        case 0x07u: /* SEMAPHORE_TRIGGER */
            if ((value & 0xFu) == 1u && gpu->puller_sem_addr != 0u) {
                uint32_t payload[4] = {gpu->puller_sem_seq, 0u, 0u, 0u};
                (void)WriteToGpuVa(gpu, gpu->puller_sem_addr, payload, sizeof(payload));
                InvalidateBatchCachesForRange(gpu, gpu->puller_sem_addr, sizeof(payload));
            }
            return 0;
        case 0x1Du: { /* SYNCPOINT_ACTION */
            const uint32_t sp_id = value & 0xFFFFu;
            if (sp_id < gpu->syncpoints.size() && ((value >> 16) & 1u) != 0u) {
                gpu->syncpoints[sp_id]++;
            }
            return 0;
        }
        default:
            return 0;
        }
    }

    const uint32_t cls = (subch < kMaxSubchannels) ? (gpu->subchannels[subch] & 0xFFFFu) : 0xB197u;

    /* InlineToMemory (0xA140) */
    if (cls == 0xA140u) {
        if (FlushPendingMme(gpu) != 0) return -1;
        return ApplyUploadMethod(gpu, method, value);
    }

    /* Maxwell DMA Copy (0xB0B5) */
    if (cls == 0xB0B5u) {
        if (FlushPendingMme(gpu) != 0) return -1;
        switch (method) {
        case 0x0090u: gpu->dma_sem_addr = (gpu->dma_sem_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32); return 0;
        case 0x0091u: gpu->dma_sem_addr = (gpu->dma_sem_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value); return 0;
        case 0x0092u: gpu->dma_sem_payload = value; return 0;
        case 0x0100u: gpu->dma_src_addr = (gpu->dma_src_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32); return 0;
        case 0x0101u: gpu->dma_src_addr = (gpu->dma_src_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value); return 0;
        case 0x0102u: gpu->dma_dst_addr = (gpu->dma_dst_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32); return 0;
        case 0x0103u: gpu->dma_dst_addr = (gpu->dma_dst_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value); return 0;
        case 0x0104u: gpu->dma_src_pitch = value; return 0;
        case 0x0105u: gpu->dma_dst_pitch = value; return 0;
        case 0x0106u: gpu->dma_line_len = value; return 0;
        case 0x0107u: gpu->dma_line_cnt = value; return 0;
        case 0x01C0u: gpu->dma_remap_const_a = value; return 0;
        case 0x01C1u: gpu->dma_remap_const_b = value; return 0;
        case 0x01C2u: gpu->dma_remap_comp = value; return 0;
        case 0x01C3u: gpu->dma_dst_block_size = value; return 0;
        case 0x01C4u: gpu->dma_dst_width = value; return 0;
        case 0x01C5u: gpu->dma_dst_height = value; return 0;
        case 0x01C6u: gpu->dma_dst_depth = value ? value : 1u; return 0;
        case 0x01C7u: gpu->dma_dst_layer = value; return 0;
        case 0x01C8u: gpu->dma_dst_origin = value; return 0;
        case 0x01CAu: gpu->dma_src_block_size = value; return 0;
        case 0x01CBu: gpu->dma_src_width = value; return 0;
        case 0x01CCu: gpu->dma_src_height = value; return 0;
        case 0x01CDu: gpu->dma_src_depth = value ? value : 1u; return 0;
        case 0x01CEu: gpu->dma_src_layer = value; return 0;
        case 0x01CFu: gpu->dma_src_origin = value; return 0;
        case 0x00C0u: /* LAUNCH_DMA */
            if (GpuTraceEnabled()) {
                gpu->trace.dma_launches++;
            }
            ExecuteDmaCopyLaunch(gpu, value);
            return 0;
        default:
            return 0;
        }
    }

    /* Fermi 2D (0x902D) */
    if (cls == 0x902Du) {
        if (FlushPendingMme(gpu) != 0) return -1;
        switch (method) {
        case 0x0080u: gpu->twod.dst_format = value; return 0;
        case 0x0081u: gpu->twod.dst_memory_layout = value; return 0;
        case 0x0082u: gpu->twod.dst_block_size = value; return 0;
        case 0x0083u: gpu->twod.dst_depth = value ? value : 1u; return 0;
        case 0x0084u: gpu->twod.dst_layer = value; return 0;
        case 0x0085u: gpu->twod.dst_pitch = value; return 0;
        case 0x0086u: gpu->twod.dst_width = value; return 0;
        case 0x0087u: gpu->twod.dst_height = value; return 0;
        case 0x0088u: gpu->twod.dst_addr = (gpu->twod.dst_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32); return 0;
        case 0x0089u: gpu->twod.dst_addr = (gpu->twod.dst_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value); return 0;
        case 0x008Cu: gpu->twod.src_format = value; return 0;
        case 0x008Du: gpu->twod.src_memory_layout = value; return 0;
        case 0x008Eu: gpu->twod.src_block_size = value; return 0;
        case 0x008Fu: gpu->twod.src_depth = value ? value : 1u; return 0;
        case 0x0090u: gpu->twod.src_layer = value; return 0;
        case 0x0091u: gpu->twod.src_pitch = value; return 0;
        case 0x0092u: gpu->twod.src_width = value; return 0;
        case 0x0093u: gpu->twod.src_height = value; return 0;
        case 0x0094u: gpu->twod.src_addr = (gpu->twod.src_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32); return 0;
        case 0x0095u: gpu->twod.src_addr = (gpu->twod.src_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value); return 0;
        case 0x022Cu: gpu->twod.dst_x0 = value; return 0;
        case 0x022Du: gpu->twod.dst_y0 = value; return 0;
        case 0x022Eu: gpu->twod.dst_rect_w = value; return 0;
        case 0x022Fu: gpu->twod.dst_rect_h = value; return 0;
        case 0x0230u: gpu->twod.du_dx_frac = value; return 0;
        case 0x0231u: gpu->twod.du_dx_int = value; return 0;
        case 0x0232u: gpu->twod.dv_dy_frac = value; return 0;
        case 0x0233u: gpu->twod.dv_dy_int = value; return 0;
        case 0x0234u: gpu->twod.src_x0_frac = value; return 0;
        case 0x0235u: gpu->twod.src_x0_int = value; return 0;
        case 0x0236u: gpu->twod.src_y0_frac = value; return 0;
        case 0x0237u:
            gpu->twod.src_y0_int = value;
            ExecuteFermi2DBlit(gpu);
            return 0;
        default:
            return 0;
        }
    }

    /* Maxwell Compute (0xB1C0) */
    if (cls == 0xB1C0u) {
        if (FlushPendingMme(gpu) != 0) return -1;
        switch (method) {
        case 0x0060u:
        case 0x0061u:
        case 0x0062u:
        case 0x0063u:
        case 0x0064u:
        case 0x0065u:
        case 0x0066u:
        case 0x0067u:
        case 0x0068u:
        case 0x0069u:
        case 0x006Au:
        case 0x006Bu:
        case 0x006Cu:
        case 0x006Du:
            return ApplyUploadMethod(gpu, method, value, false);
        case 0x0557u:
            gpu->compute_tsc_addr =
                (gpu->compute_tsc_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
            return 0;
        case 0x0558u:
            gpu->compute_tsc_addr =
                (gpu->compute_tsc_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
            return 0;
        case 0x0559u:
            gpu->compute_tsc_limit = value;
            return 0;
        case 0x055Du:
            gpu->compute_tic_addr =
                (gpu->compute_tic_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
            return 0;
        case 0x055Eu:
            gpu->compute_tic_addr =
                (gpu->compute_tic_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
            return 0;
        case 0x055Fu:
            gpu->compute_tic_limit = value;
            return 0;
        case 0x0982u:
            gpu->compute_tex_cb_index = value & 0x1Fu;
            return 0;
        case 0x0582u:
            gpu->compute_code_addr =
                (gpu->compute_code_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
            return 0;
        case 0x0583u:
            gpu->compute_code_addr =
                (gpu->compute_code_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
            return 0;
        case 0x00ADu: /* SEND_PCAS_A */
            gpu->compute_qmd_addr = static_cast<uint64_t>(value) << 8;
            return 0;
        case 0x00AFu: /* launch */
            gpu->last_compute_qmd_addr = gpu->compute_qmd_addr;
            gpu->compute_dispatch_count++;
            if (GpuTraceEnabled()) {
                gpu->trace.compute_dispatches++;
                if (gpu->trace.first_3d_present == 0ULL) {
                    gpu->trace.first_3d_present = gpu->trace.present_calls;
                }
                if (gpu->trace.logged_comp_dbg < 24u) {
                    uint32_t qmd[64]{};
                    if (gpu->compute_qmd_addr != 0ULL) {
                        (void)CopyFromGpuVa(gpu, gpu->compute_qmd_addr, qmd, sizeof(qmd));
                    }
                    const uint32_t prog_start = qmd[0x8];
                    const uint32_t gx = qmd[0xC] & 0x7FFFFFFFu;
                    const uint32_t gy = qmd[0xD] & 0xFFFFu;
                    const uint32_t gz = (qmd[0xD] >> 16) & 0xFFFFu;
                    const uint32_t sh = qmd[0x11] & 0x3FFFFu;
                    const uint32_t bx = (qmd[0x12] >> 16) & 0xFFFFu;
                    const uint32_t by = qmd[0x13] & 0xFFFFu;
                    const uint32_t bz = (qmd[0x13] >> 16) & 0xFFFFu;
                    const uint32_t cbmask = qmd[0x14] & 0xFFu;
                    const uint64_t cb0 =
                        (static_cast<uint64_t>(qmd[0x1E] & 0xFFu) << 32) | qmd[0x1D];
                    gpu->trace.logged_comp_dbg++;
                    char cb_extra[128] = "";
                    if (gpu->trace.logged_comp_dbg <= 3u) {
                        size_t pos = 0u;
                        for (uint32_t i = 1u; i <= 4u && pos + 2u < sizeof(cb_extra); i++) {
                            if ((cbmask & (1u << i)) == 0u) {
                                continue;
                            }
                            const uint64_t cb_i =
                                (static_cast<uint64_t>(qmd[0x1Eu + 2u * i] & 0xFFu) << 32) |
                                qmd[0x1Du + 2u * i];
                            const int n = std::snprintf(
                                cb_extra + pos,
                                sizeof(cb_extra) - pos,
                                " cb%u=0x%llx",
                                i,
                                static_cast<unsigned long long>(cb_i)
                            );
                            if (n <= 0 || static_cast<size_t>(n) >= sizeof(cb_extra) - pos) {
                                break;
                            }
                            pos += static_cast<size_t>(n);
                        }
                    }
                    std::fprintf(
                        stderr,
                        "[GPU_TRACE] comp_dbg#%u pres=%llu qmd=0x%llx code=0x%llx+0x%x "
                        "grid=(%ux%ux%u) blk=(%ux%ux%u) shmem=0x%x cbmask=0x%x cb0=0x%llx%s\n",
                        gpu->trace.logged_comp_dbg,
                        static_cast<unsigned long long>(gpu->trace.present_calls),
                        static_cast<unsigned long long>(gpu->compute_qmd_addr),
                        static_cast<unsigned long long>(gpu->compute_code_addr),
                        prog_start,
                        gx,
                        gy,
                        gz,
                        bx,
                        by,
                        bz,
                        sh,
                        cbmask,
                        static_cast<unsigned long long>(cb0),
                        cb_extra
                    );
                    std::fflush(stderr);
                }
                if (gpu->trace.present_calls == 1499ULL && gpu->trace.logged_f1500_lines < 150u) {
                    gpu->trace.logged_f1500_lines++;
                    std::fprintf(
                        stderr,
                        "[GPU_TRACE] f1500_comp qmd=0x%llx\n",
                        static_cast<unsigned long long>(gpu->compute_qmd_addr)
                    );
                    std::fflush(stderr);
                }
                RecordCreamEvent(gpu, 3u, 0u, 0u, 0u, 0u,
                                 gpu->compute_qmd_addr, gpu->compute_code_addr);
            }
            {
                /* Opt-in until compute dispatch stops draining the GPU on every call:
                 * on device it took 3D frame times from about 30 ms to 340-415 ms (#181). */
                const char *comp_env = std::getenv("RECOMPDECK_ENABLE_COMPUTE");
                if (comp_env && std::strcmp(comp_env, "1") == 0) {
                    ExecuteComputeDispatch(gpu);
                }
            }
            return 0;
        case 0x00B2u:
        case 0x06C0u:
        case 0x06C1u:
        case 0x06C2u:
        case 0x06C3u:
            return ApplyMaxwellMethod(gpu, method, value);
        default:
            return 0;
        }
    }

    /* Maxwell 3D (0xB197 / 0xB097 / 0xA097 / 0xB297) */
    if (method >= 0x0045u && method <= 0x0048u) {
        if (FlushPendingMme(gpu) != 0) return -1;
        switch (method) {
        case 0x0045u: gpu->mme_instr_ptr = value; break;
        case 0x0046u:
            if (gpu->mme_instr_ptr < gpu->mme_instr_ram.size()) {
                gpu->mme_instr_ram[gpu->mme_instr_ptr++] = value;
                gpu->mme_epoch++;
                if (GpuTraceEnabled()) {
                    gpu->trace.mme_instr_uploads++;
                }
            }
            break;
        case 0x0047u: gpu->mme_start_ptr = value; break;
        case 0x0048u:
            if (gpu->mme_start_ptr < gpu->mme_start_addrs.size()) {
                gpu->mme_start_addrs[gpu->mme_start_ptr++] = value;
                gpu->mme_epoch++;
            }
            break;
        default:
            break;
        }
        return 0;
    }

    if (method >= 0x0E00u) {
        const uint32_t macro_id = (method - 0x0E00u) >> 1;
        const bool is_data = (method & 1u) != 0u;
        if (!is_data) {
            if (FlushPendingMme(gpu) != 0) return -1;
            gpu->mme_active_macro = static_cast<int32_t>(macro_id);
            gpu->mme_pending_args.clear();
            gpu->mme_pending_args.push_back(value);
        } else if (gpu->mme_active_macro == static_cast<int32_t>(macro_id)) {
            gpu->mme_pending_args.push_back(value);
        }
        return 0;
    }

    if (FlushPendingMme(gpu) != 0) return -1;
    return ApplyMaxwellMethod(gpu, method, value);
}

bool TryFastInlineDataBurst(
    EdenVkMaxwellGpu *gpu,
    uint32_t subch,
    uint32_t method,
    const uint32_t *data,
    uint32_t count
) {
    if (!gpu || !data || count < 2u || gpu->mme_active_macro >= 0 ||
        gpu->shadow_ram_control == 3u || gpu->cb_selector_addr == 0ULL ||
        method < 0x08E4u || method > 0x08F3u ||
        gpu->cb_selector_addr > UINT64_MAX - gpu->cb_pos) {
        return false;
    }
    const uint32_t subch_cls = (subch < kMaxSubchannels) ? gpu->subchannels[subch] : 0u;
    if (subch_cls == 0xB1C0u || subch_cls == 0xA140u ||
        subch_cls == 0x902Du || subch_cls == 0xB0B5u) {
        return false;
    }
    const uint64_t byte_len = static_cast<uint64_t>(count) * 4ULL;
    const uint64_t dst_va = gpu->cb_selector_addr + gpu->cb_pos;
    if (dst_va > UINT64_MAX - byte_len) {
        return false;
    }
    if (gpu->cb_inline_dirty || dst_va + byte_len > gpu->cb_inline_dirty_end) {
        const uint64_t base_span = gpu->cb_selector_size
            ? std::min<uint64_t>(gpu->cb_selector_size, kUboSlotSize)
            : 4096ULL;
        const uint64_t span = std::max<uint64_t>(base_span, byte_len);
        InvalidateBatchCachesForRange(gpu, dst_va, span);
        gpu->cb_inline_dirty = false;
        gpu->cb_inline_dirty_end =
            (dst_va > UINT64_MAX - span) ? UINT64_MAX : (dst_va + span);
    }
    (void)WriteToGpuVa(gpu, dst_va, data, byte_len);
    gpu->cb_pos += static_cast<uint32_t>(byte_len);
    const uint32_t last_val = data[count - 1u];
    if (gpu->shadow_ram_control <= 1u && method < gpu->shadow_ram.size()) {
        gpu->shadow_ram[method] = last_val;
    }
    if (method < gpu->mme_shadow_regs.size()) {
        gpu->mme_shadow_regs[method] = last_val;
    }
    if (GpuTraceEnabled()) {
        gpu->trace.maxwell3d_methods += count;
    }
    return true;
}

int ExecutePushbufferWords(EdenVkMaxwellGpu *gpu, const uint32_t *words, size_t word_count) {
    if (!gpu || !words) return -1;
    size_t i = 0;
    while (i < word_count) {
        const uint32_t hdr = words[i++];
        const uint32_t mode = hdr >> 29;
        const uint32_t subch = (hdr >> 13) & 7u;

        if (mode == 4u) { /* Inline */
            const uint32_t arg = (hdr >> 16) & 0x1FFFu;
            const uint32_t method = hdr & 0x1FFFu;
            if (ApplyPullerOrSubchannelMethod(gpu, subch, method, arg) != 0) {
                return -1;
            }
        } else if (mode == 1u || mode == 3u || mode == 5u) {
            const uint32_t arg = (hdr >> 16) & 0x1FFFu;
            const uint32_t method = hdr & 0x1FFFu;
            const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(arg, word_count - i));
            if (((mode == 3u) || (mode == 1u && avail <= 0x08F4u - method)) &&
                TryFastInlineDataBurst(gpu, subch, method, words + i, avail)) {
                i += avail;
                continue;
            }
            for (uint32_t k = 0; k < avail; k++) {
                uint32_t m = method;
                if (mode == 1u) {
                    m = method + k;
                } else if (mode == 5u && k > 0u) {
                    m = method + 1u;
                }
                (void)ApplyPullerOrSubchannelMethod(gpu, subch, m, words[i + k]);
            }
            i += avail;
        } else if (mode == 0u || mode == 2u) {
            /* IncreasingOld (0) and NonIncreasingOld (2) */
            const uint32_t count = (hdr >> 18) & 0x7FFu;
            const uint32_t method = (hdr >> 2) & 0x7FFu;
            const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(count, word_count - i));
            if (mode == 2u && TryFastInlineDataBurst(gpu, subch, method, words + i, avail)) {
                i += avail;
                continue;
            }
            for (uint32_t k = 0; k < avail; k++) {
                const uint32_t m = (mode == 0u) ? (method + k) : method;
                (void)ApplyPullerOrSubchannelMethod(gpu, subch, m, words[i + k]);
            }
            i += avail;
        } else {
            /* Unknown/padding command header: do not abort stream */
            continue;
        }
    }
    return FlushPendingMme(gpu);
}

int BlitImageToSwapchain(EdenVkMaxwellGpu *gpu, VkImage src_image, uint32_t src_w, uint32_t src_h) {
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);

    if (gpu->vk_ctx->swapchain_resize_needed) {
        (void)edenvk_recreate_swapchain(gpu->vk_ctx, 0, 0);
    }

    VkSemaphore sem_avail = VK_NULL_HANDLE;
    VkSemaphore sem_done = VK_NULL_HANDLE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0u};
    if (vkCreateSemaphore(dev, &sci, nullptr, &sem_avail) != VK_SUCCESS ||
        vkCreateSemaphore(dev, &sci, nullptr, &sem_done) != VK_SUCCESS) {
        if (sem_done) vkDestroySemaphore(dev, sem_done, nullptr);
        if (sem_avail) vkDestroySemaphore(dev, sem_avail, nullptr);
        if (GpuTraceEnabled()) {
            gpu->trace.blit_err++;
        }
        return -1;
    }

    int rc = -1;
    uint32_t idx = 0;
    do {
        constexpr uint64_t kAcquireTimeoutNs = 2ULL * 1000000000ULL;
        VkSwapchainKHR swapchain = static_cast<VkSwapchainKHR>(gpu->vk_ctx->vk_swapchain);
        VkResult ar = vkAcquireNextImageKHR(dev, swapchain, kAcquireTimeoutNs, sem_avail, VK_NULL_HANDLE, &idx);
        if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
            if (edenvk_recreate_swapchain(gpu->vk_ctx, 0, 0) != 0) {
                break;
            }
            swapchain = static_cast<VkSwapchainKHR>(gpu->vk_ctx->vk_swapchain);
            vkDestroySemaphore(dev, sem_avail, nullptr);
            sem_avail = VK_NULL_HANDLE;
            if (vkCreateSemaphore(dev, &sci, nullptr, &sem_avail) != VK_SUCCESS) {
                break;
            }
            ar = vkAcquireNextImageKHR(dev, swapchain, kAcquireTimeoutNs, sem_avail, VK_NULL_HANDLE, &idx);
        }

        if (ar == VK_TIMEOUT || ar == VK_NOT_READY) {
            rc = 0;
            break;
        }
        VkImage imgs[16]{};
        uint32_t img_cnt = gpu->vk_ctx->swapchain_image_count > 16u ? 16u : gpu->vk_ctx->swapchain_image_count;
        VkResult sir = vkGetSwapchainImagesKHR(dev, swapchain, &img_cnt, imgs);
        if ((sir != VK_SUCCESS && sir != VK_INCOMPLETE) || img_cnt == 0) {
            break;
        }
        if ((ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) || idx >= img_cnt) {
            break;
        }

        if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
            vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
            break;
        }
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) {
            break;
        }

        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        VkImageMemoryBarrier b_dst{};
        b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_dst.image = imgs[idx];
        b_dst.subresourceRange = rng;
        vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b_dst);

        const int32_t sc_w = static_cast<int32_t>(gpu->vk_ctx->swapchain_width ? gpu->vk_ctx->swapchain_width : src_w);
        const int32_t sc_h = static_cast<int32_t>(gpu->vk_ctx->swapchain_height ? gpu->vk_ctx->swapchain_height : src_h);
        int32_t sx0 = 0;
        int32_t sy0 = 0;
        int32_t sx1 = static_cast<int32_t>(src_w);
        int32_t sy1 = static_cast<int32_t>(src_h);
        if (gpu->present_crop[2] > gpu->present_crop[0] &&
            gpu->present_crop[3] > gpu->present_crop[1] &&
            gpu->present_crop[0] >= 0 &&
            gpu->present_crop[1] >= 0 &&
            gpu->present_crop[2] <= static_cast<int32_t>(src_w) &&
            gpu->present_crop[3] <= static_cast<int32_t>(src_h)) {
            sx0 = gpu->present_crop[0];
            sy0 = gpu->present_crop[1];
            sx1 = gpu->present_crop[2];
            sy1 = gpu->present_crop[3];
        }
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.srcOffsets[0] = {sx0, sy0, 0};
        blit.srcOffsets[1] = {sx1, sy1, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.dstOffsets[1] = {sc_w, sc_h, 1};
        vkCmdBlitImage(gpu->cmd_buf,
                       src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1u, &blit, VK_FILTER_LINEAR);

        VkImageMemoryBarrier b_pres{};
        b_pres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_pres.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b_pres.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        b_pres.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_pres.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b_pres.image = imgs[idx];
        b_pres.subresourceRange = rng;
        vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b_pres);

        if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) {
            break;
        }

        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.waitSemaphoreCount = 1u;
        si.pWaitSemaphores = &sem_avail;
        si.pWaitDstStageMask = &wait_stage;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &gpu->cmd_buf;
        si.signalSemaphoreCount = 1u;
        si.pSignalSemaphores = &sem_done;
        if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS) {
            break;
        }

        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1u;
        pi.pWaitSemaphores = &sem_done;
        pi.swapchainCount = 1u;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &idx;
        VkResult pr = vkQueuePresentKHR(queue, &pi);
        (void)vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX);
        (void)vkQueueWaitIdle(queue);
        if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR || ar == VK_SUBOPTIMAL_KHR) {
            (void)edenvk_recreate_swapchain(gpu->vk_ctx, 0, 0);
            rc = 0;
            break;
        }
        if (pr != VK_SUCCESS) {
            break;
        }
        rc = 0;
    } while (false);

    vkDestroySemaphore(dev, sem_done, nullptr);
    vkDestroySemaphore(dev, sem_avail, nullptr);
    if (GpuTraceEnabled()) {
        if (rc == 0) {
            gpu->trace.blit_ok++;
        } else {
            gpu->trace.blit_err++;
        }
    }
    return rc;
}

bool PixelNear(const uint8_t *px, uint8_t er, uint8_t eg, uint8_t eb, uint8_t ea) {
    auto diff = [](uint8_t a, uint8_t b) { return a > b ? (a - b) : (b - a); };
    return diff(px[0], er) <= 3 && diff(px[1], eg) <= 3 && diff(px[2], eb) <= 3 && diff(px[3], ea) <= 3;
}

std::string ResolvePersistentPipelineCachePath() {
    if (const char *explicit_path = std::getenv("RECOMPDECK_PIPELINE_CACHE_PATH");
        explicit_path != nullptr && explicit_path[0] != '\0') {
        return std::string(explicit_path);
    }
    if (const char *data_dir = std::getenv("RECOMPDECK_DATA_DIR");
        data_dir != nullptr && data_dir[0] != '\0') {
        return (std::filesystem::path(data_dir) / "vk_pipeline_cache.bin").string();
    }
    return {};
}

std::vector<uint8_t> LoadPersistentPipelineCacheBytes(const std::string &path) {
    if (path.empty()) {
        return {};
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return {};
    }
    const std::streamoff end_pos = in.tellg();
    constexpr std::streamoff kMaxCacheBytes = 256LL * 1024LL * 1024LL;
    if (end_pos <= 0 || end_pos > kMaxCacheBytes) {
        return {};
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(end_pos));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char *>(bytes.data()), end_pos)) {
        return {};
    }
    return bytes;
}

void SavePersistentPipelineCache(EdenVkMaxwellGpu *gpu, bool force) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device ||
        gpu->vk_pipeline_cache == VK_NULL_HANDLE ||
        vkGetPipelineCacheData == nullptr ||
        gpu->vk_pipeline_cache_path.empty()) {
        return;
    }
    const size_t cur_total = gpu->pipeline_cache.size() + gpu->compute_pipeline_cache.size();
    const auto now = std::chrono::steady_clock::now();
    if (!force) {
        if (cur_total <= gpu->vk_pipeline_cache_flushed_count) {
            return;
        }
        const size_t delta = cur_total - gpu->vk_pipeline_cache_flushed_count;
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
            now - gpu->vk_pipeline_cache_last_flush);
        if (delta < 64u && elapsed.count() < 2) {
            return;
        }
    } else if (cur_total == 0u && gpu->vk_pipeline_cache_flushed_count == 0u) {
        return;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    size_t cache_sz = 0u;
    if (vkGetPipelineCacheData(dev, gpu->vk_pipeline_cache, &cache_sz, nullptr) != VK_SUCCESS ||
        cache_sz == 0u) {
        return;
    }
    std::vector<uint8_t> blob(cache_sz);
    const VkResult gr = vkGetPipelineCacheData(dev, gpu->vk_pipeline_cache, &cache_sz, blob.data());
    if ((gr != VK_SUCCESS && gr != VK_INCOMPLETE) || cache_sz == 0u) {
        return;
    }
    blob.resize(cache_sz);

    std::error_code ec;
    const std::filesystem::path final_path(gpu->vk_pipeline_cache_path);
    const std::filesystem::path parent = final_path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
    }
    const std::filesystem::path tmp_path(gpu->vk_pipeline_cache_path + ".tmp");
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            return;
        }
        out.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blob.size()));
        out.flush();
        if (!out.good()) {
            out.close();
            std::filesystem::remove(tmp_path, ec);
            return;
        }
    }
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return;
    }
    gpu->vk_pipeline_cache_flushed_count = cur_total;
    gpu->vk_pipeline_cache_last_flush = now;
    if (GpuTraceEnabled()) {
        std::fprintf(
            stderr,
            "[GPU_TRACE] pipe_cache save=%s bytes=%zu pipes=%zu\n",
            gpu->vk_pipeline_cache_path.c_str(),
            blob.size(),
            cur_total
        );
    }
}

} // namespace

struct MmeJitSlot {
    uint64_t epoch = 0ULL;
    uint32_t start_pc = 0u;
    bool rejected = false;
#if defined(__x86_64__) && !defined(_WIN32)
    std::unique_ptr<MmeJitProgram> prog;
    MmeJitFn fn = nullptr;
#endif
};

struct MmeJitCache {
    std::array<MmeJitSlot, 256> slots{};
};

void MmeJitCacheDeleter::operator()(MmeJitCache *ptr) const noexcept {
    delete ptr;
}

namespace {
bool TryExecuteMmeMacroJit(
    EdenVkMaxwellGpu *gpu,
    uint32_t macro_id,
    const std::vector<uint32_t> &args,
    int &out_rc
) {
#if defined(__x86_64__) && !defined(_WIN32)
    if (!gpu || !gpu->mme_jit_enabled || macro_id >= gpu->mme_start_addrs.size() || args.empty()) {
        return false;
    }
    const uint32_t start_pc = gpu->mme_start_addrs[macro_id];
    const size_t instr_sz = gpu->mme_instr_ram.size();
    if (start_pc >= instr_sz) {
        return false;
    }
    if (!gpu->mme_jit_cache) {
        gpu->mme_jit_cache.reset(new (std::nothrow) MmeJitCache{});
        if (!gpu->mme_jit_cache) {
            return false;
        }
    }
    MmeJitSlot &slot = gpu->mme_jit_cache->slots[macro_id];
    if (slot.epoch != gpu->mme_epoch || slot.start_pc != start_pc) {
        slot.epoch = gpu->mme_epoch;
        slot.start_pc = start_pc;
        slot.rejected = false;
        slot.fn = nullptr;
        slot.prog.reset();
        try {
            auto p = std::make_unique<MmeJitProgram>(65536u);
            if (p->Compile(gpu->mme_instr_ram.data(), instr_sz, start_pc)) {
                slot.fn = p->Entry();
                slot.prog = std::move(p);
            } else {
                slot.rejected = true;
            }
        } catch (...) {
            slot.rejected = true;
        }
    }
    if (slot.rejected || !slot.fn) {
        return false;
    }

    const bool trace_on = GpuTraceEnabled();
    if (trace_on) {
        RecordMmeEntryTrace(gpu, macro_id);
    }
    MmeCoalescedDraw coal{};
    MmeJitState st{};
    st.gpu = gpu;
    st.coal = &coal;
    st.mme_shadow_regs = gpu->mme_shadow_regs.data();
    st.regs[1] = args[0];
    st.trace_on = trace_on ? 1u : 0u;

    const uint32_t *arg_begin = args.data() + 1u;
    const uint32_t *arg_end = args.data() + args.size();
    const int exec_rc = slot.fn(&st, arg_begin, arg_end);
    out_rc = FinishMmeMacro(gpu, coal, macro_id, start_pc, args.size(), st.emitted_here, trace_on, exec_rc);
    return true;
#else
    (void)gpu;
    (void)macro_id;
    (void)args;
    (void)out_rc;
    return false;
#endif
}
} // namespace

extern "C" void edenvk_set_gmmu_resolver(
    EdenVkMaxwellGpu *gpu,
    EdenVkGmmuResolveFn fn,
    void *user_data
) {
    if (gpu) {
        gpu->gmmu_fn = fn;
        gpu->gmmu_user_data = user_data;
        return;
    }
    std::lock_guard<std::mutex> lk(g_default_gmmu_mtx);
    g_default_gmmu_fn = fn;
    g_default_gmmu_user_data = user_data;
}

extern "C" EdenVkMaxwellGpu *edenvk_maxwell_gpu_create(
    EdenVkContext *vk_ctx,
    uint8_t *guest_base,
    uint64_t guest_arena_size,
    EdenVkGuestRangeOkFn range_ok
) {
    if (!vk_ctx || !vk_ctx->instance || !vk_ctx->phys_dev || !vk_ctx->device || !vk_ctx->graphics_queue || !guest_base) {
        return nullptr;
    }

    VkInstance instance = static_cast<VkInstance>(vk_ctx->instance);
    VkPhysicalDevice phys_dev = static_cast<VkPhysicalDevice>(vk_ctx->phys_dev);
    VkDevice device = static_cast<VkDevice>(vk_ctx->device);
    volkLoadInstance(instance);
    volkLoadDevice(device);
    if (!vkGetInstanceProcAddr || !vkGetDeviceProcAddr) {
        return nullptr;
    }

    auto *gpu = new (std::nothrow) EdenVkMaxwellGpu{};
    if (!gpu) {
        return nullptr;
    }
    InitMaxwellDefaultRegs(gpu);
    {
        const char *mme_jit_env = std::getenv("RECOMPDECK_MME_JIT");
        gpu->mme_jit_enabled = !(mme_jit_env && mme_jit_env[0] == '0' && mme_jit_env[1] == '\0');
    }
    {
        VkPhysicalDeviceProperties dev_props{};
        vkGetPhysicalDeviceProperties(phys_dev, &dev_props);
        gpu->min_ubo_align = std::max<VkDeviceSize>(1ULL, dev_props.limits.minUniformBufferOffsetAlignment);
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
        if (vkGetPhysicalDeviceProperties2 != nullptr && vkGetDeviceProcAddr != nullptr) {
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT ext_hp{};
            ext_hp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props2.pNext = &ext_hp;
            vkGetPhysicalDeviceProperties2(phys_dev, &props2);
            if (ext_hp.minImportedHostPointerAlignment > 0ULL) {
                gpu->min_host_import_align = ext_hp.minImportedHostPointerAlignment;
            }
            gpu->fn_get_host_mem_props = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr(device, "vkGetMemoryHostPointerPropertiesEXT"));
            const char *zc_env = std::getenv("RECOMPDECK_ZERO_COPY");
            gpu->zero_copy_enabled =
                (gpu->fn_get_host_mem_props != nullptr) &&
                (gpu->min_host_import_align <= 4096ULL) &&
                !(zc_env && zc_env[0] == '0' && zc_env[1] == '\0');
            if (GpuTraceEnabled()) {
                std::fprintf(
                    stderr,
                    "[GPU_TRACE] zero_copy init en=%d fn=%d imp_align=%llu ubo_align=%llu\n",
                    gpu->zero_copy_enabled ? 1 : 0,
                    gpu->fn_get_host_mem_props != nullptr ? 1 : 0,
                    static_cast<unsigned long long>(gpu->min_host_import_align),
                    static_cast<unsigned long long>(gpu->min_ubo_align)
                );
                std::fflush(stderr);
            }
        }
#endif
    }
    gpu->vk_ctx = vk_ctx;
    gpu->guest_base = guest_base;
    gpu->guest_arena_size = guest_arena_size;
    gpu->range_ok = range_ok;
    {
        std::lock_guard<std::mutex> lk(g_default_gmmu_mtx);
        gpu->gmmu_fn = g_default_gmmu_fn;
        gpu->gmmu_user_data = g_default_gmmu_user_data;
    }
    gpu->vk_pipeline_cache_path = ResolvePersistentPipelineCachePath();
    gpu->vk_pipeline_cache_last_flush = std::chrono::steady_clock::now();
    if (vkCreatePipelineCache != nullptr) {
        const std::vector<uint8_t> init_bytes = LoadPersistentPipelineCacheBytes(gpu->vk_pipeline_cache_path);
        VkPipelineCacheCreateInfo pc_ci{};
        pc_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        pc_ci.initialDataSize = init_bytes.size();
        pc_ci.pInitialData = init_bytes.empty() ? nullptr : init_bytes.data();
        VkResult pcr = vkCreatePipelineCache(device, &pc_ci, nullptr, &gpu->vk_pipeline_cache);
        if (pcr != VK_SUCCESS && !init_bytes.empty()) {
            pc_ci.initialDataSize = 0u;
            pc_ci.pInitialData = nullptr;
            pcr = vkCreatePipelineCache(device, &pc_ci, nullptr, &gpu->vk_pipeline_cache);
        }
        if (pcr != VK_SUCCESS) {
            gpu->vk_pipeline_cache = VK_NULL_HANDLE;
        }
        if (GpuTraceEnabled() && !gpu->vk_pipeline_cache_path.empty()) {
            std::fprintf(
                stderr,
                "[GPU_TRACE] pipe_cache load=%s bytes=%zu ok=%d\n",
                gpu->vk_pipeline_cache_path.c_str(),
                init_bytes.size(),
                gpu->vk_pipeline_cache != VK_NULL_HANDLE ? 1 : 0
            );
        }
    }

    VmaVulkanFunctions vma_funcs{};
    vma_funcs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vma_funcs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo alloc_ci{};
    alloc_ci.vulkanApiVersion = VK_API_VERSION_1_2;
    alloc_ci.physicalDevice = phys_dev;
    alloc_ci.device = device;
    alloc_ci.instance = instance;
    alloc_ci.pVulkanFunctions = &vma_funcs;
    if (vmaCreateAllocator(&alloc_ci, &gpu->allocator) != VK_SUCCESS || !gpu->allocator) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

    const std::array<VkFormat, kMaxMrtCount> default_fmts{
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
    };
    VkRenderPass init_clear_rp = VK_NULL_HANDLE;
    VkRenderPass init_load_rp = VK_NULL_HANDLE;
    if (!EnsureMrtRenderPasses(gpu, 1u, default_fmts.data(), &init_clear_rp, &init_load_rp)) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

    std::array<VkDescriptorPoolSize, 6> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4096u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048u},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 512u},
        {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 512u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4096u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 512u},
    }};
    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dp_ci.maxSets = 2048u;
    dp_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dp_ci.pPoolSizes = pool_sizes.data();
    if (vkCreateDescriptorPool(device, &dp_ci, nullptr, &gpu->desc_pool) != VK_SUCCESS) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

    std::array<VkDescriptorPoolSize, 6> batch_pool_sizes{{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32768u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 65536u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4096u},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4096u},
        {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 4096u},
    }};
    constexpr VkDeviceSize kInitUboBytes = 32ULL * 1024ULL * 1024ULL;
    constexpr VkDeviceSize kInitSsboBytes = 8ULL * 1024ULL * 1024ULL;
    constexpr VkDeviceSize kInitVbBytes = 32ULL * 1024ULL * 1024ULL;
    constexpr VkDeviceSize kInitIbBytes = 4ULL * 1024ULL * 1024ULL;

    for (uint32_t s = 0u; s < EdenVkMaxwellGpu::kBatchRingSize; s++) {
        gpu->batch_ring_idx = s;
        ClearActiveBatchSlotAliases(gpu);

        VkDescriptorPoolCreateInfo bdp_ci{};
        bdp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        bdp_ci.flags = 0u;
        bdp_ci.maxSets = 4096u;
        bdp_ci.poolSizeCount = static_cast<uint32_t>(batch_pool_sizes.size());
        bdp_ci.pPoolSizes = batch_pool_sizes.data();
        if (vkCreateDescriptorPool(device, &bdp_ci, nullptr, &gpu->batch_desc_pool) != VK_SUCCESS) {
            SaveBatchSlot(gpu, s);
            edenvk_maxwell_gpu_destroy(gpu);
            return nullptr;
        }

        if (!EnsureHostVisibleBuffer(gpu, gpu->ubo_buf, gpu->ubo_alloc, gpu->ubo_info, gpu->ubo_cap,
                                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, kInitUboBytes)) {
            SaveBatchSlot(gpu, s);
            edenvk_maxwell_gpu_destroy(gpu);
            return nullptr;
        }

        if (!EnsureHostVisibleBuffer(gpu, gpu->ssbo_buf, gpu->ssbo_alloc, gpu->ssbo_info, gpu->ssbo_cap,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                         VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                                         VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
                                     kInitSsboBytes)) {
            SaveBatchSlot(gpu, s);
            edenvk_maxwell_gpu_destroy(gpu);
            return nullptr;
        }

        if (!EnsureHostVisibleBuffer(gpu, gpu->vb_buf, gpu->vb_alloc, gpu->vb_info, gpu->vb_cap,
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kInitVbBytes)) {
            SaveBatchSlot(gpu, s);
            edenvk_maxwell_gpu_destroy(gpu);
            return nullptr;
        }

        if (!EnsureHostVisibleBuffer(gpu, gpu->ib_buf, gpu->ib_alloc, gpu->ib_info, gpu->ib_cap,
                                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT, kInitIbBytes)) {
            SaveBatchSlot(gpu, s);
            edenvk_maxwell_gpu_destroy(gpu);
            return nullptr;
        }

        VkBufferViewCreateInfo bv_ci{};
        bv_ci.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
        bv_ci.buffer = gpu->ssbo_buf;
        bv_ci.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        bv_ci.offset = 0;
        bv_ci.range = kSsboSlotSize;
        if (vkCreateBufferView(device, &bv_ci, nullptr, &gpu->fallback_texbuf_view) != VK_SUCCESS) {
            SaveBatchSlot(gpu, s);
            edenvk_maxwell_gpu_destroy(gpu);
            return nullptr;
        }

        VkCommandPoolCreateInfo dcp_ci{};
        dcp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        dcp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        dcp_ci.queueFamilyIndex = vk_ctx->graphics_queue_family;
        if (vkCreateCommandPool(device, &dcp_ci, nullptr, &gpu->draw_cmd_pool) != VK_SUCCESS) {
            SaveBatchSlot(gpu, s);
            edenvk_maxwell_gpu_destroy(gpu);
            return nullptr;
        }

        VkCommandBufferAllocateInfo dcb_ai{};
        dcb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        dcb_ai.commandPool = gpu->draw_cmd_pool;
        dcb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        dcb_ai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(device, &dcb_ai, &gpu->draw_cmd_buf) != VK_SUCCESS) {
            SaveBatchSlot(gpu, s);
            edenvk_maxwell_gpu_destroy(gpu);
            return nullptr;
        }

        VkFenceCreateInfo sf_ci{};
        sf_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device, &sf_ci, nullptr, &gpu->batch_ring[s].fence) != VK_SUCCESS) {
            SaveBatchSlot(gpu, s);
            edenvk_maxwell_gpu_destroy(gpu);
            return nullptr;
        }
        gpu->batch_ring[s].in_flight = false;
        SaveBatchSlot(gpu, s);
    }

    gpu->batch_ring_idx = 0u;
    LoadBatchSlot(gpu, 0u);
    gpu->ubo_cursor = kUboSlotSize;
    gpu->ssbo_cursor = kSsboSlotSize;
    gpu->vb_cursor = 0u;
    gpu->ib_cursor = 0u;

    VkImageCreateInfo fici{};
    fici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    fici.imageType = VK_IMAGE_TYPE_2D;
    fici.format = VK_FORMAT_R8G8B8A8_UNORM;
    fici.extent = {1u, 1u, 1u};
    fici.mipLevels = 1u;
    fici.arrayLayers = 1u;
    fici.samples = VK_SAMPLE_COUNT_1_BIT;
    fici.tiling = VK_IMAGE_TILING_OPTIMAL;
    fici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    fici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    fici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo fvaci{};
    fvaci.usage = VMA_MEMORY_USAGE_AUTO;
    if (vmaCreateImage(gpu->allocator, &fici, &fvaci, &gpu->fallback_storage_image,
                       &gpu->fallback_storage_alloc, nullptr) != VK_SUCCESS) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }
    VkImageViewCreateInfo fivci{};
    fivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    fivci.image = gpu->fallback_storage_image;
    fivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    fivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    fivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    if (vkCreateImageView(device, &fivci, nullptr, &gpu->fallback_storage_view) != VK_SUCCESS) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = vk_ctx->graphics_queue_family;
    if (vkCreateCommandPool(device, &cp_ci, nullptr, &gpu->cmd_pool) != VK_SUCCESS) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = gpu->cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1u;
    if (vkAllocateCommandBuffers(device, &cb_ai, &gpu->cmd_buf) != VK_SUCCESS) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

    VkFenceCreateInfo f_ci{};
    f_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(device, &f_ci, nullptr, &gpu->fence) != VK_SUCCESS) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

    return gpu;
}

extern "C" void edenvk_maxwell_gpu_destroy(EdenVkMaxwellGpu *gpu) {
    if (!gpu) {
        return;
    }
    if (GpuTraceEnabled() && (gpu->trace.present_calls > 0u || gpu->trace.submit_gpfifo_calls > 0u)) {
        PrintGpuTraceSummary(gpu, "destroy");
    }
    if (gpu->vk_ctx && gpu->vk_ctx->device) {
        VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
        volkLoadDevice(dev);
        (void)FlushPendingDraws(gpu);
        WaitForAllBatchSlots(gpu);
        if (vkDeviceWaitIdle) {
            (void)vkDeviceWaitIdle(dev);
        }
        MarkAllBatchSlotsIdle(gpu);
        SaveBatchSlot(gpu, gpu->batch_ring_idx);
        ClearActiveBatchSlotAliases(gpu);
        SavePersistentPipelineCache(gpu, true);
        for (auto &[_, cached] : gpu->pipeline_cache) {
            if (cached.pipeline) vkDestroyPipeline(dev, cached.pipeline, nullptr);
            if (cached.desc_set && cached.desc_pool) vkFreeDescriptorSets(dev, cached.desc_pool, 1u, &cached.desc_set);
            if (cached.layout) vkDestroyPipelineLayout(dev, cached.layout, nullptr);
            if (cached.dsl) vkDestroyDescriptorSetLayout(dev, cached.dsl, nullptr);
            if (cached.vs_module) vkDestroyShaderModule(dev, cached.vs_module, nullptr);
            if (cached.fs_module) vkDestroyShaderModule(dev, cached.fs_module, nullptr);
        }
        gpu->pipeline_cache.clear();
        gpu->last_pipe_key = 0ULL;
        gpu->last_pipe = nullptr;
        for (auto &[_, cached] : gpu->compute_pipeline_cache) {
            if (cached.pipeline) vkDestroyPipeline(dev, cached.pipeline, nullptr);
            if (cached.layout) vkDestroyPipelineLayout(dev, cached.layout, nullptr);
            if (cached.dsl) vkDestroyDescriptorSetLayout(dev, cached.dsl, nullptr);
            if (cached.cs_module) vkDestroyShaderModule(dev, cached.cs_module, nullptr);
        }
        gpu->compute_pipeline_cache.clear();
        if (gpu->comp_desc_pool) {
            vkDestroyDescriptorPool(dev, gpu->comp_desc_pool, nullptr);
            gpu->comp_desc_pool = VK_NULL_HANDLE;
            gpu->comp_desc_cap = 0u;
        }
        for (auto &b : gpu->comp_ssbo_pool) {
            if (b.buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, b.buf, b.alloc);
        }
        gpu->comp_ssbo_pool.clear();
        for (auto &b : gpu->comp_ubo_pool) {
            if (b.buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, b.buf, b.alloc);
        }
        gpu->comp_ubo_pool.clear();
        if (GpuTraceEnabled() && gpu->zero_copy_enabled) {
            std::fprintf(
                stderr,
                "[GPU_TRACE] zero_copy stats hit=%llu miss(align=%llu,cross=%llu,res=%llu,imp=%llu) fl=%llu hot=%u chunks(ok=%u,fail=%u,err=%d)\n",
                static_cast<unsigned long long>(gpu->zc_hits),
                static_cast<unsigned long long>(gpu->zc_miss_align),
                static_cast<unsigned long long>(gpu->zc_miss_cross),
                static_cast<unsigned long long>(gpu->zc_miss_resolve),
                static_cast<unsigned long long>(gpu->zc_miss_import),
                static_cast<unsigned long long>(gpu->zc_flushes),
                gpu->zc_hot_page_count,
                gpu->zc_chunks_ok,
                gpu->zc_chunks_fail,
                gpu->zc_last_err
            );
            std::fflush(stderr);
        }
        for (auto &[_, ch] : gpu->host_mem_chunks) {
            if (ch.buf) vkDestroyBuffer(dev, ch.buf, nullptr);
            if (ch.mem) vkFreeMemory(dev, ch.mem, nullptr);
        }
        gpu->host_mem_chunks.clear();
        gpu->host_chunk_l1.fill({});
        gpu->zc_last_chunk_base = ~0ULL;
        gpu->zc_last_chunk_buf = VK_NULL_HANDLE;
        for (auto &[_, tex] : gpu->texture_cache) {
            DestroyCachedTexture(dev, gpu->allocator, tex);
        }
        gpu->texture_cache.clear();
        DestroyCachedTexture(dev, gpu->allocator, gpu->fallback_white_tex);
        for (auto &slot : gpu->batch_ring) {
            if (slot.batch_desc_pool) vkDestroyDescriptorPool(dev, slot.batch_desc_pool, nullptr);
            if (slot.fallback_texbuf_view) vkDestroyBufferView(dev, slot.fallback_texbuf_view, nullptr);
            if (slot.ssbo_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, slot.ssbo_buf, slot.ssbo_alloc);
            if (slot.vb_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, slot.vb_buf, slot.vb_alloc);
            if (slot.ib_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, slot.ib_buf, slot.ib_alloc);
            if (slot.ubo_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, slot.ubo_buf, slot.ubo_alloc);
            if (slot.fence) vkDestroyFence(dev, slot.fence, nullptr);
            if (slot.draw_cmd_pool) vkDestroyCommandPool(dev, slot.draw_cmd_pool, nullptr);
            slot = {};
        }
        if (gpu->desc_pool) vkDestroyDescriptorPool(dev, gpu->desc_pool, nullptr);
        for (VkDescriptorPool p : gpu->extra_desc_pools) {
            if (p) vkDestroyDescriptorPool(dev, p, nullptr);
        }
        gpu->extra_desc_pools.clear();
        DestroyRenderTarget(gpu);
        if (gpu->present_upload_img && gpu->allocator) {
            vmaDestroyImage(gpu->allocator, gpu->present_upload_img, gpu->present_upload_alloc);
        }
        if (gpu->fallback_storage_view) vkDestroyImageView(dev, gpu->fallback_storage_view, nullptr);
        if (gpu->fallback_storage_image && gpu->allocator) {
            vmaDestroyImage(gpu->allocator, gpu->fallback_storage_image, gpu->fallback_storage_alloc);
        }
        if (gpu->fence) vkDestroyFence(dev, gpu->fence, nullptr);
        if (gpu->cmd_pool) vkDestroyCommandPool(dev, gpu->cmd_pool, nullptr);
        for (auto &[_, rps] : gpu->rp_cache) {
            for (VkRenderPass rp : rps) {
                if (rp) vkDestroyRenderPass(dev, rp, nullptr);
            }
        }
        gpu->rp_cache.clear();
        if (gpu->vk_pipeline_cache != VK_NULL_HANDLE && vkDestroyPipelineCache != nullptr) {
            vkDestroyPipelineCache(dev, gpu->vk_pipeline_cache, nullptr);
            gpu->vk_pipeline_cache = VK_NULL_HANDLE;
        }
    }
    if (gpu->allocator) {
        vmaDestroyAllocator(gpu->allocator);
    }
    delete gpu;
}

extern "C" int edenvk_maxwell_gpu_submit(EdenVkMaxwellGpu *gpu, const void *cmd_buf, size_t cmd_size) {
    if (!gpu || !cmd_buf || cmd_size == 0 || (cmd_size & 3u) != 0) {
        return -1;
    }
    ClearBatchStaticTexCache(gpu);
    ClearBatchShaderHashCache(gpu);
    gpu->tex_rt_gen++;
    gpu->rt_state_clean = false;
    const size_t word_count = cmd_size / sizeof(uint32_t);
    if (GpuTraceEnabled()) {
        gpu->trace.submit_pb_calls++;
        gpu->trace.pb_words_total += word_count;
    }
    const uint32_t *words = static_cast<const uint32_t *>(cmd_buf);
    if (ExecutePushbufferWords(gpu, words, word_count) != 0) {
        (void)FlushPendingDraws(gpu);
        return -1;
    }
    if (!FlushPendingDraws(gpu)) {
        return -1;
    }
    if (!ShouldSkipHeadlessReadback() && gpu->vk_ctx && gpu->vk_ctx->vk_swapchain == nullptr &&
        gpu->target_initialized && gpu->rt_addr != 0) {
        return ReadbackRenderTargetToGuest(gpu);
    }
    return 0;
}

extern "C" int edenvk_maxwell_gpu_submit_gpfifo(
    EdenVkMaxwellGpu *gpu,
    const uint64_t *entries,
    size_t entry_count
) {
    if (!gpu || !entries) {
        return -1;
    }
    ClearBatchStaticTexCache(gpu);
    ClearBatchShaderHashCache(gpu);
    gpu->tex_rt_gen++;
    gpu->rt_state_clean = false;
    if (GpuTraceEnabled()) {
        gpu->trace.submit_gpfifo_calls++;
        gpu->trace.gpfifo_entries_total += entry_count;
    }
    bool had_copy_fail = false;
    for (size_t e = 0; e < entry_count; e++) {
        const uint64_t hdr = entries[e];
        const uint64_t gpu_va = hdr & 0xFFFFFFFFFCULL;
        const uint32_t word_count = static_cast<uint32_t>((hdr >> 42) & 0x1FFFFFULL);
        if (word_count == 0u || gpu_va == 0u) {
            continue;
        }
        const uint64_t byte_len = static_cast<uint64_t>(word_count) * sizeof(uint32_t);
        gpu->scratch_pb_words.resize(word_count);
        const bool copy_ok = CopyFromGpuVa(gpu, gpu_va, gpu->scratch_pb_words.data(), byte_len);
        if (GpuTraceEnabled()) {
            if (!copy_ok) {
                gpu->trace.gpfifo_copy_fail++;
                if (gpu->trace.gpfifo_copy_fail <= 12ULL) {
                    const uint64_t prev_hdr = (e > 0u) ? entries[e - 1u] : 0ULL;
                    const uint64_t next_hdr = (e + 1u < entry_count) ? entries[e + 1u] : 0ULL;
                    std::fprintf(
                        stderr,
                        "[GPU_TRACE] gpfifo_fail#%u pres=%llu idx=%zu/%zu prev=0x%016llx hdr=0x%016llx next=0x%016llx gpu_va=0x%llx words=%u\n",
                        static_cast<unsigned>(gpu->trace.gpfifo_copy_fail),
                        static_cast<unsigned long long>(gpu->trace.present_calls),
                        e,
                        entry_count,
                        static_cast<unsigned long long>(prev_hdr),
                        static_cast<unsigned long long>(hdr),
                        static_cast<unsigned long long>(next_hdr),
                        static_cast<unsigned long long>(gpu_va),
                        word_count
                    );
                    std::fflush(stderr);
                }
            } else {
                gpu->trace.pb_words_total += word_count;
            }
            if (gpu->trace.logged_gpfifo_entries < 3u) {
                gpu->trace.logged_gpfifo_entries++;
                std::fprintf(
                    stderr,
                    "[GPU_TRACE] gpfifo#%u hdr=0x%016llx gpu_va=0x%llx words=%u copy_ok=%d\n",
                    gpu->trace.logged_gpfifo_entries,
                    static_cast<unsigned long long>(hdr),
                    static_cast<unsigned long long>(gpu_va),
                    word_count,
                    copy_ok ? 1 : 0
                );
            }
        }
        if (!copy_ok) {
            had_copy_fail = true;
            continue;
        }
        if (ExecutePushbufferWords(gpu, gpu->scratch_pb_words.data(), word_count) != 0) {
            (void)FlushPendingDraws(gpu);
            return -1;
        }
    }
    if (!FlushPendingDraws(gpu)) {
        return -1;
    }
    if (!ShouldSkipHeadlessReadback() && gpu->vk_ctx && gpu->vk_ctx->vk_swapchain == nullptr &&
        gpu->target_initialized && gpu->rt_addr != 0) {
        if (ReadbackRenderTargetToGuest(gpu) != 0) {
            return -1;
        }
    }
    return had_copy_fail ? -1 : 0;
}

extern "C" int edenvk_maxwell_gpu_present_buffer(
    EdenVkMaxwellGpu *gpu,
    uint64_t buf_gpu_va,
    uint32_t width,
    uint32_t height,
    uint32_t stride,
    uint32_t format
) {
    (void)format;
    if (!gpu) {
        return -1;
    }
    (void)FlushPendingDraws(gpu);
    if (GpuTraceEnabled()) {
        gpu->trace.present_calls++;
        gpu->trace.last_present_buf_va = buf_gpu_va;
        if (IsTracked3dTraceFrame(gpu, gpu->trace.present_calls)) {
            FlushCreamFrameTrace(gpu, gpu->trace.present_calls);
        }
    }
    const bool force_present_log =
        (gpu->trace.present_calls == 1500ULL || gpu->trace.present_calls == 1800ULL ||
         gpu->trace.present_calls == 1950ULL || IsTracked3dTraceFrame(gpu, gpu->trace.present_calls));
    auto should_dump_rt_pixels = [gpu](uint64_t pres) noexcept -> bool {
        return pres == 60ULL || pres == 300ULL || pres == 600ULL ||
               pres == 900ULL || pres == 1200ULL || pres == 1500ULL ||
               pres == 1800ULL || pres == 1950ULL ||
               IsTracked3dTraceFrame(gpu, pres);
    };
    uint64_t dbg_buf_cpu = 0ULL;
    uint64_t dbg_rt_cpu = 0ULL;
    int dbg_hit = 0;
    int dbg_init = 0;
    auto capture_present_dbg = [&]() {
        if (GpuTraceEnabled() && (gpu->trace.logged_presents < 5u || force_present_log)) {
            dbg_buf_cpu = 0ULL;
            dbg_rt_cpu = 0ULL;
            (void)ResolveGpuVa(gpu, buf_gpu_va, 1ULL, dbg_buf_cpu);
            (void)ResolveGpuVa(gpu, gpu->rt_addr, 1ULL, dbg_rt_cpu);
            CachedRenderTarget *dbg_rt =
                (buf_gpu_va != 0ULL) ? FindCachedRtByGpuVa(gpu, buf_gpu_va) : nullptr;
            dbg_hit = (dbg_rt != nullptr) ? 1 : 0;
            dbg_init = (dbg_rt && dbg_rt->initialized) ? 1 : 0;
        }
    };
    auto finish_present = [&](const char *branch, int rc) -> int {
        if (GpuTraceEnabled()) {
            if (gpu->trace.logged_presents < 5u || force_present_log) {
                if (gpu->trace.logged_presents < 5u) {
                    gpu->trace.logged_presents++;
                }
                std::fprintf(
                    stderr,
                    "[GPU_TRACE] present#%llu buf_va=0x%llx dim=%ux%u stride=%u fmt=0x%x branch=%s "
                    "rt_cache=%zu va_map=%zu last_rt=0x%llx rt_addr=0x%llx "
                    "buf_cpu=0x%llx rt_cpu=0x%llx hit=%d init=%d rc=%d\n",
                    static_cast<unsigned long long>(gpu->trace.present_calls),
                    static_cast<unsigned long long>(buf_gpu_va),
                    width,
                    height,
                    stride,
                    format,
                    branch,
                    gpu->rt_cache.size(),
                    gpu->rt_va_to_cache_key.size(),
                    static_cast<unsigned long long>(gpu->last_rendered_rt_addr),
                    static_cast<unsigned long long>(gpu->rt_addr),
                    static_cast<unsigned long long>(dbg_buf_cpu),
                    static_cast<unsigned long long>(dbg_rt_cpu),
                    dbg_hit,
                    dbg_init,
                    rc
                );
                if (force_present_log) {
                    std::fflush(stderr);
                }
            }
            if ((gpu->trace.present_calls % 60ULL) == 0ULL) {
                PrintGpuTraceSummary(gpu, "present60");
            }
            const auto now_tp = std::chrono::steady_clock::now();
            if (gpu->trace.first_3d_present != 0ULL &&
                gpu->trace.present_calls >= gpu->trace.first_3d_present) {
                const uint64_t f3d = gpu->trace.present_calls - gpu->trace.first_3d_present;
                if (f3d == 1ULL || f3d == 2ULL || f3d == 5ULL || f3d == 10ULL ||
                    f3d == 15ULL || f3d == 20ULL || f3d == 40ULL || f3d == 60ULL ||
                    f3d == 120ULL || f3d == 180ULL || f3d == 240ULL ||
                    (f3d > 0ULL && (f3d % 300ULL) == 0ULL)) {
                    const double ms_tot = gpu->trace.frame_start_valid
                        ? std::chrono::duration<double, std::milli>(now_tp - gpu->trace.frame_start_tp).count()
                        : 0.0;
                    const uint32_t cur_pipes = static_cast<uint32_t>(gpu->pipeline_cache.size());
                    const uint32_t pipes_new = (cur_pipes >= gpu->trace.frame_pipes_before)
                        ? (cur_pipes - gpu->trace.frame_pipes_before)
                        : 0u;
                    std::fprintf(
                        stderr,
                        "[GPU_TRACE] frame3d_perf#%llu pres=%llu draws=%u flushes=%u pipes_new=%u "
                        "ms_tot=%.1f ms_pipe=%.1f ms_vb=%.1f ms_ubo=%.1f ms_tex=%.1f ms_sub=%.1f "
                        "tex_l1=%u tex_l2=%u tex_miss=%u(rt=%u) inv=(pool=%u,i2m=%u,rt=%u)\n",
                        static_cast<unsigned long long>(f3d),
                        static_cast<unsigned long long>(gpu->trace.present_calls),
                        gpu->trace.frame_draws,
                        gpu->trace.frame_flushes,
                        pipes_new,
                        ms_tot,
                        static_cast<double>(gpu->trace.frame_ns_pipe) / 1e6,
                        static_cast<double>(gpu->trace.frame_ns_vb) / 1e6,
                        static_cast<double>(gpu->trace.frame_ns_ubo) / 1e6,
                        static_cast<double>(gpu->trace.frame_ns_tex) / 1e6,
                        static_cast<double>(gpu->trace.frame_ns_sub) / 1e6,
                        gpu->trace.frame_tex_l1_hits,
                        gpu->trace.frame_tex_l2_hits,
                        gpu->trace.frame_tex_misses,
                        gpu->trace.frame_tex_rt_misses,
                        gpu->trace.frame_tex_inval_pool,
                        gpu->trace.frame_tex_inval_i2m,
                        gpu->trace.frame_tex_inval_rt
                    );
                    std::fflush(stderr);
                    if (gpu->zero_copy_enabled && (f3d == 10u || (f3d % 300u) == 0u)) {
                        std::fprintf(
                            stderr,
                            "[GPU_TRACE] zero_copy stats#%llu hit=%llu miss(align=%llu,cross=%llu,res=%llu,imp=%llu) fl=%llu hot=%u chunks(ok=%u,fail=%u,err=%d)\n",
                            static_cast<unsigned long long>(f3d),
                            static_cast<unsigned long long>(gpu->zc_hits),
                            static_cast<unsigned long long>(gpu->zc_miss_align),
                            static_cast<unsigned long long>(gpu->zc_miss_cross),
                            static_cast<unsigned long long>(gpu->zc_miss_resolve),
                            static_cast<unsigned long long>(gpu->zc_miss_import),
                            static_cast<unsigned long long>(gpu->zc_flushes),
                            gpu->zc_hot_page_count,
                            gpu->zc_chunks_ok,
                            gpu->zc_chunks_fail,
                            gpu->zc_last_err
                        );
                        std::fflush(stderr);
                    }
                }
            }
            gpu->trace.frame_draws = 0u;
            gpu->trace.frame_flushes = 0u;
            gpu->trace.frame_tex_l1_hits = 0u;
            gpu->trace.frame_tex_l2_hits = 0u;
            gpu->trace.frame_tex_misses = 0u;
            gpu->trace.frame_tex_rt_misses = 0u;
            gpu->trace.frame_tex_inval_pool = 0u;
            gpu->trace.frame_tex_inval_i2m = 0u;
            gpu->trace.frame_tex_inval_rt = 0u;
            gpu->trace.frame_ns_pipe = 0ULL;
            gpu->trace.frame_ns_vb = 0ULL;
            gpu->trace.frame_ns_ubo = 0ULL;
            gpu->trace.frame_ns_tex = 0ULL;
            gpu->trace.frame_ns_sub = 0ULL;
            gpu->trace.frame_pipes_before = static_cast<uint32_t>(gpu->pipeline_cache.size());
            gpu->trace.frame_start_tp = now_tp;
            gpu->trace.frame_start_valid = true;
            if (IsTracked3dTraceFrame(gpu, gpu->trace.present_calls + 1ULL)) {
                gpu->trace.cream_start_use_seq = gpu->rt_use_seq;
            }
        }
        SavePersistentPipelineCache(gpu, false);
        return rc;
    };

    if (gpu->clear_color_pending || gpu->clear_depth_pending) {
        if (ExecuteRenderPass(gpu, false, false) != 0 || !FlushPendingDraws(gpu)) {
            capture_present_dbg();
            return finish_present("clear_err", -1);
        }
    }
    capture_present_dbg();
    if (buf_gpu_va != 0ULL) {
        CachedRenderTarget *rt = FindCachedRtByGpuVa(gpu, buf_gpu_va);
        if (rt && rt->initialized) {
            if (gpu->vk_ctx->vk_swapchain == nullptr) {
                if (ShouldSkipHeadlessReadback()) {
                    if (gpu->batch_open && !FlushPendingDraws(gpu)) {
                        return finish_present("rt_va_hit", -1);
                    }
                    rt->last_use_seq = ++gpu->rt_use_seq;
                    if (GpuTraceEnabled()) {
                        gpu->trace.present_rt_va_hit++;
                    }
                    return finish_present("rt_va_hit", 0);
                }
                gpu->active_rt_key = rt->key;
                gpu->has_active_rt = true;
                gpu->active_rt_ptr = rt;
                gpu->rt_state_clean = false;
                gpu->has_active_depth = (rt->shared_depth_key.addr != 0ULL);
                gpu->active_depth_key = rt->shared_depth_key;
                gpu->tex_rt_gen++;
                gpu->color_images = rt->color_images;
                gpu->color_allocs = rt->color_allocs;
                gpu->color_views = rt->color_views;
                gpu->depth_image = rt->depth_image;
                gpu->depth_alloc = rt->depth_alloc;
                gpu->depth_view = rt->depth_view;
                gpu->framebuffer = rt->framebuffer;
                gpu->target_w = rt->key.width;
                gpu->target_h = rt->key.height;
                gpu->target_mrt_count = rt->key.mrt_count;
                gpu->target_initialized = true;
                gpu->rt_addr = rt->key.addr;
                rt->last_use_seq = ++gpu->rt_use_seq;
                if (GpuTraceEnabled()) {
                    gpu->trace.present_rt_va_hit++;
                }
                return finish_present("rt_va_hit", ReadbackRenderTargetToGuest(gpu));
            }
            if (TransitionRtLayout(gpu, *rt,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT)) {
                rt->last_use_seq = ++gpu->rt_use_seq;
                if (GpuTraceEnabled()) {
                    gpu->trace.present_rt_va_hit++;
                    if (should_dump_rt_pixels(gpu->trace.present_calls)) {
                        TraceReadbackRtPixels(gpu, rt->color_images[0], rt->key.width, rt->key.height,
                                              gpu->trace.present_calls, rt->color_vk_formats[0],
                                              rt->key.addr, rt->key.format);
                    }
                    TraceLateFrameRtSamples(gpu, rt->color_images[0], gpu->trace.present_calls);
                }
                const int brc = BlitImageToSwapchain(gpu, rt->color_images[0],
                                                     rt->key.width, rt->key.height);
                return finish_present("rt_va_hit", brc);
            }
        }
    }

    if (gpu->vk_ctx->vk_swapchain == nullptr) {
        if (gpu->target_initialized && gpu->rt_addr != 0) {
            if (GpuTraceEnabled()) {
                gpu->trace.present_active_rt_hit++;
            }
            if (ShouldSkipHeadlessReadback()) {
                if (gpu->batch_open && !FlushPendingDraws(gpu)) {
                    return finish_present("active_rt_hit", -1);
                }
                return finish_present("active_rt_hit", 0);
            }
            return finish_present("active_rt_hit", ReadbackRenderTargetToGuest(gpu));
        }
        if (GpuTraceEnabled()) {
            gpu->trace.present_noop++;
        }
        return finish_present("noop", 0);
    }

    if (gpu->target_initialized && gpu->color_images[0] != VK_NULL_HANDLE &&
        (buf_gpu_va == 0ULL || buf_gpu_va == gpu->last_rendered_rt_addr || buf_gpu_va == gpu->rt_addr)) {
        auto active_rt_it = gpu->rt_cache.find(gpu->active_rt_key);
        if (active_rt_it != gpu->rt_cache.end()) {
            (void)TransitionRtLayout(gpu, active_rt_it->second,
                                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_ACCESS_TRANSFER_READ_BIT);
        }
        if (GpuTraceEnabled()) {
            gpu->trace.present_active_rt_hit++;
            if (should_dump_rt_pixels(gpu->trace.present_calls)) {
                const VkFormat rt0_vk = (active_rt_it != gpu->rt_cache.end())
                                            ? active_rt_it->second.color_vk_formats[0]
                                            : VK_FORMAT_R8G8B8A8_UNORM;
                const uint64_t rt0_va = (active_rt_it != gpu->rt_cache.end())
                                            ? active_rt_it->second.key.addr
                                            : gpu->rt_addr;
                const uint32_t rt0_fmt = (active_rt_it != gpu->rt_cache.end())
                                             ? active_rt_it->second.key.format
                                             : gpu->rt_format;
                TraceReadbackRtPixels(gpu, gpu->color_images[0], gpu->target_w, gpu->target_h,
                                      gpu->trace.present_calls, rt0_vk, rt0_va, rt0_fmt);
            }
            TraceLateFrameRtSamples(gpu, gpu->color_images[0], gpu->trace.present_calls);
        }
        const int brc = BlitImageToSwapchain(gpu, gpu->color_images[0], gpu->target_w, gpu->target_h);
        return finish_present("active_rt_hit", brc);
    }

    /* Fallback: software-rendered GraphicBuffer in guest memory -> upload & blit */
    if (buf_gpu_va != 0ULL && width > 0u && height > 0u && width <= 4096u && height <= 4096u) {
        if (GpuTraceEnabled()) {
            gpu->trace.present_sw_upload++;
        }
        const uint32_t row_px = stride ? stride : width;
        const uint64_t row_bytes = static_cast<uint64_t>(width) * 4ULL;
        const uint64_t src_pitch = static_cast<uint64_t>(row_px) * 4ULL;
        const uint64_t packed_bytes = static_cast<uint64_t>(height) * row_bytes;
        if (src_pitch < row_bytes) return finish_present("sw_upload", -1);

        if (!EnsureHostVisibleBuffer(gpu, gpu->staging_buf, gpu->staging_alloc, gpu->staging_info,
                                     gpu->staging_cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     packed_bytes)) {
            return finish_present("sw_upload", -1);
        }
        uint8_t *dst = static_cast<uint8_t *>(gpu->staging_info.pMappedData);
        for (uint32_t y = 0; y < height; y++) {
            if (!CopyFromGpuVa(gpu, buf_gpu_va + static_cast<uint64_t>(y) * src_pitch,
                               dst + static_cast<size_t>(y) * row_bytes, row_bytes)) {
                return finish_present("sw_upload", -1);
            }
        }
        if (GpuTraceEnabled()) {
            const uint64_t scan_bytes = std::min<uint64_t>(packed_bytes, 65536ULL);
            uint64_t nz = 0ULL;
            for (uint64_t bi = 0ULL; bi < scan_bytes; bi++) {
                if (dst[bi] != 0u) {
                    nz++;
                }
            }
            gpu->trace.sw_upload_nonzero_bytes += nz;
        }
        vmaFlushAllocation(gpu->allocator, gpu->staging_alloc, 0, VK_WHOLE_SIZE);

        VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
        VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);
        if (gpu->present_upload_img == VK_NULL_HANDLE ||
            gpu->present_upload_w != width || gpu->present_upload_h != height) {
            if (gpu->present_upload_img) {
                vkDeviceWaitIdle(dev);
                vmaDestroyImage(gpu->allocator, gpu->present_upload_img, gpu->present_upload_alloc);
                gpu->present_upload_img = VK_NULL_HANDLE;
                gpu->present_upload_alloc = VK_NULL_HANDLE;
            }
            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = VK_FORMAT_R8G8B8A8_UNORM;
            ici.extent = {width, height, 1u};
            ici.mipLevels = 1u;
            ici.arrayLayers = 1u;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VmaAllocationCreateInfo vaci{};
            vaci.usage = VMA_MEMORY_USAGE_AUTO;
            if (vmaCreateImage(gpu->allocator, &ici, &vaci, &gpu->present_upload_img,
                               &gpu->present_upload_alloc, nullptr) != VK_SUCCESS) {
                return finish_present("sw_upload", -1);
            }
            gpu->present_upload_w = width;
            gpu->present_upload_h = height;
        }

        if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
            vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
            return finish_present("sw_upload", -1);
        }
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                     VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) return finish_present("sw_upload", -1);

        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        VkImageMemoryBarrier b1{};
        b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.image = gpu->present_upload_img;
        b1.subresourceRange = rng;
        vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b1);

        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        reg.imageExtent = {width, height, 1u};
        vkCmdCopyBufferToImage(gpu->cmd_buf, gpu->staging_buf, gpu->present_upload_img,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &reg);

        VkImageMemoryBarrier b2{};
        b2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b2.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.image = gpu->present_upload_img;
        b2.subresourceRange = rng;
        vkCmdPipelineBarrier(gpu->cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b2);
        if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) return finish_present("sw_upload", -1);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
        if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS ||
            vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            return finish_present("sw_upload", -1);
        }
        const int brc = BlitImageToSwapchain(gpu, gpu->present_upload_img, width, height);
        return finish_present("sw_upload", brc);
    }

    if (gpu->target_initialized && gpu->color_images[0] != VK_NULL_HANDLE) {
        if (GpuTraceEnabled()) {
            gpu->trace.present_fallback_active++;
            if (force_present_log) {
                auto active_rt_it = gpu->rt_cache.find(gpu->active_rt_key);
                if (active_rt_it != gpu->rt_cache.end()) {
                    (void)TransitionRtLayout(gpu, active_rt_it->second,
                                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_ACCESS_TRANSFER_READ_BIT);
                }
                const VkFormat rt0_vk = (active_rt_it != gpu->rt_cache.end())
                                            ? active_rt_it->second.color_vk_formats[0]
                                            : VK_FORMAT_R8G8B8A8_UNORM;
                const uint64_t rt0_va = (active_rt_it != gpu->rt_cache.end())
                                            ? active_rt_it->second.key.addr
                                            : gpu->rt_addr;
                const uint32_t rt0_fmt = (active_rt_it != gpu->rt_cache.end())
                                             ? active_rt_it->second.key.format
                                             : gpu->rt_format;
                TraceReadbackRtPixels(gpu, gpu->color_images[0], gpu->target_w, gpu->target_h,
                                      gpu->trace.present_calls, rt0_vk, rt0_va, rt0_fmt);
            }
            TraceLateFrameRtSamples(gpu, gpu->color_images[0], gpu->trace.present_calls);
        }
        const int brc = BlitImageToSwapchain(gpu, gpu->color_images[0], gpu->target_w, gpu->target_h);
        return finish_present("fallback_active", brc);
    }
    if (GpuTraceEnabled()) {
        gpu->trace.present_noop++;
    }
    return finish_present("noop", 0);
}

extern "C" void edenvk_maxwell_gpu_set_present_crop(
    EdenVkMaxwellGpu *gpu,
    int32_t left,
    int32_t top,
    int32_t right,
    int32_t bottom
) {
    if (!gpu) {
        return;
    }
    gpu->present_crop[0] = left;
    gpu->present_crop[1] = top;
    gpu->present_crop[2] = right;
    gpu->present_crop[3] = bottom;
}

extern "C" int edenvk_maxwell_gpu_present(EdenVkMaxwellGpu *gpu, uint32_t swapchain_idx) {
    (void)swapchain_idx;
    if (gpu) {
        (void)FlushPendingDraws(gpu);
    }
    return edenvk_maxwell_gpu_present_buffer(gpu, 0ULL, 0u, 0u, 0u, 0u);
}

extern "C" int edenvk_run_maxwell_draw_selftest(EdenVkContext *vk_ctx) {
    if (!vk_ctx || !vk_ctx->device || !vk_ctx->graphics_queue) {
        return -1;
    }

    constexpr size_t kScratchSize = 256u * 1024u;
    std::vector<uint8_t> scratch(kScratchSize, 0u);

    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(scratch.data() + 0x0000, &vs_sph, sizeof(vs_sph));

    const std::array<u64, 8> vs_words = {
        kMaxwellCtrlNoDep,
        EncodeAld128(0u, 0x80u),
        EncodeAld128(4u, 0x90u),
        EncodeAst128(0x70u, 0u),
        kMaxwellCtrlNoDep,
        EncodeAst128(0x80u, 4u),
        EncodeExitUnconditional(),
        0ULL,
    };
    std::memcpy(scratch.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(scratch.data() + 0x1000, &fs_sph, sizeof(fs_sph));

    const std::array<u64, 8> fs_words = {
        kMaxwellCtrlNoDep,
        EncodeIpa(0u, 32u),
        EncodeIpa(1u, 33u),
        EncodeIpa(2u, 34u),
        kMaxwellCtrlNoDep,
        EncodeIpa(3u, 35u),
        EncodeExitUnconditional(),
        0ULL,
    };
    std::memcpy(scratch.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    struct Vertex {
        float pos[4];
        float col[4];
    };
    const std::array<Vertex, 3> verts = {{
        {{-0.5f, -0.5f, 0.0f, 1.0f}, {1.0f, 0.25f, 0.0f, 1.0f}},
        {{0.5f, -0.5f, 0.0f, 1.0f}, {1.0f, 0.25f, 0.0f, 1.0f}},
        {{0.0f, 0.5f, 0.0f, 1.0f}, {1.0f, 0.25f, 0.0f, 1.0f}},
    }};
    std::memcpy(scratch.data() + 0x2000, verts.data(), sizeof(verts));

    auto pb_inc = [](uint32_t method, uint32_t count) -> uint32_t {
        return (1u << 29) | ((count & 0x1FFFu) << 16) | (method & 0x1FFFu);
    };
    auto pb_imm = [](uint32_t method, uint32_t val) -> uint32_t {
        return (4u << 29) | ((val & 0x1FFFu) << 16) | (method & 0x1FFFu);
    };
    auto fbits = [](float f) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        return u;
    };

    const uint32_t pushbuf[] = {
        pb_inc(0x0200u, 5u), 0u, 0x10000u, 64u, 64u, 0xC7u,
        pb_inc(0x0360u, 4u), fbits(0.1f), fbits(0.2f), fbits(0.8f), fbits(1.0f),
        pb_imm(0x0674u, 0x3Fu),
        pb_imm(0x035Fu, 0u),
        pb_inc(0x0582u, 2u), 0u, 0u,
        pb_inc(0x0810u, 2u), 0x10u, 0x0000u,
        pb_inc(0x0850u, 2u), 0x51u, 0x1000u,
        pb_inc(0x0700u, 4u), (1u << 12) | 32u, 0u, 0x2000u, 0u,
        pb_inc(0x07C0u, 2u), 0u, static_cast<uint32_t>(0x2000u + sizeof(verts) - 1u),
        pb_imm(0x0586u, 4u),
        pb_inc(0x035Du, 2u), 0u, 3u,
        pb_imm(0x0585u, 0u),
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(vk_ctx, scratch.data(), kScratchSize, nullptr);
    if (!gpu) {
        return -1;
    }
    edenvk_set_gmmu_resolver(gpu, nullptr, nullptr);

    int rc = -1;
    if (edenvk_maxwell_gpu_submit(gpu, pushbuf, sizeof(pushbuf)) == 0 &&
        edenvk_maxwell_gpu_present(gpu, 0u) == 0) {
        const uint8_t *rt = scratch.data() + 0x10000u;
        const uint8_t *bg = rt + (2u * 64u + 2u) * 4u;
        const uint8_t *tri = rt + (32u * 64u + 32u) * 4u;
        if (PixelNear(bg, 26u, 51u, 204u, 255u) && PixelNear(tri, 255u, 64u, 0u, 255u)) {
            std::printf(
                "MAXWELL_DRAW_RADV_OK vs_words=%u fs_words=%u bg=%u,%u,%u,%u tri=%u,%u,%u,%u gpu=%s\n",
                gpu->last_vs_spirv_words,
                gpu->last_fs_spirv_words,
                bg[0], bg[1], bg[2], bg[3],
                tri[0], tri[1], tri[2], tri[3],
                vk_ctx->gpu_name
            );
            rc = 0;
        } else {
            std::fprintf(
                stderr,
                "[edenvk] pixel mismatch bg=%u,%u,%u,%u tri=%u,%u,%u,%u\n",
                bg[0], bg[1], bg[2], bg[3],
                tri[0], tri[1], tri[2], tri[3]
            );
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    return rc;
}

extern "C" int edenvk_run_maxwell_3d_selftest(EdenVkContext *vk_ctx) {
    if (!vk_ctx || !vk_ctx->device || !vk_ctx->graphics_queue) {
        return -1;
    }

    constexpr size_t kScratchSize = 256u * 1024u;
    std::vector<uint8_t> scratch(kScratchSize, 0u);

    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(scratch.data() + 0x0000, &vs_sph, sizeof(vs_sph));

    const std::array<u64, 4> vs_words = {
        kMaxwellCtrlNoDep,
        EncodeAld128(0u, 0x80u),
        EncodeAst128(0x70u, 0u),
        EncodeExitUnconditional(),
    };
    std::memcpy(scratch.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    std::memcpy(scratch.data() + 0x1000, &fs_sph, sizeof(fs_sph));

    const std::array<u64, 8> fs_words = {
        kMaxwellCtrlNoDep,
        EncodeLdc32(0u, 1u, 0x0u),
        EncodeLdc32(1u, 1u, 0x4u),
        EncodeLdc32(2u, 1u, 0x8u),
        kMaxwellCtrlNoDep,
        EncodeLdc32(3u, 1u, 0xCu),
        EncodeExitUnconditional(),
        0ULL,
    };
    std::memcpy(scratch.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    const float q_far[16] = {
        -0.8f, -0.8f, 0.75f, 1.0f,
         0.8f, -0.8f, 0.75f, 1.0f,
         0.8f,  0.8f, 0.75f, 1.0f,
        -0.8f,  0.8f, 0.75f, 1.0f,
    };
    const float q_near[16] = {
        -0.4f, -0.4f, 0.25f, 1.0f,
         0.4f, -0.4f, 0.25f, 1.0f,
         0.4f,  0.4f, 0.25f, 1.0f,
        -0.4f,  0.4f, 0.25f, 1.0f,
    };
    const float q_behind[16] = {
        -0.4f, -0.4f, 0.90f, 1.0f,
         0.4f, -0.4f, 0.90f, 1.0f,
         0.4f,  0.4f, 0.90f, 1.0f,
        -0.4f,  0.4f, 0.90f, 1.0f,
    };
    std::memcpy(scratch.data() + 0x2000, q_far, sizeof(q_far));
    std::memcpy(scratch.data() + 0x2100, q_near, sizeof(q_near));
    std::memcpy(scratch.data() + 0x2200, q_behind, sizeof(q_behind));

    const uint16_t u16_idx[6] = {0u, 1u, 2u, 0u, 2u, 3u};
    std::memcpy(scratch.data() + 0x2400, u16_idx, sizeof(u16_idx));

    const float ubo_green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    const float ubo_red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    const float ubo_yellow[4] = {1.0f, 1.0f, 0.0f, 1.0f};
    std::memcpy(scratch.data() + 0x3000, ubo_green, sizeof(ubo_green));
    std::memcpy(scratch.data() + 0x3100, ubo_red, sizeof(ubo_red));
    std::memcpy(scratch.data() + 0x3200, ubo_yellow, sizeof(ubo_yellow));

    auto pb_inc = [](uint32_t method, uint32_t count) -> uint32_t {
        return (1u << 29) | ((count & 0x1FFFu) << 16) | (method & 0x1FFFu);
    };
    auto pb_imm = [](uint32_t method, uint32_t val) -> uint32_t {
        return (4u << 29) | ((val & 0x1FFFu) << 16) | (method & 0x1FFFu);
    };
    auto fbits = [](float f) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        return u;
    };

    const uint32_t pushbuf[] = {
        pb_inc(0x0200u, 5u), 0u, 0x10000u, 64u, 64u, 0xC7u,
        pb_inc(0x0360u, 5u), fbits(0.0f), fbits(0.0f), fbits(0.5f), fbits(1.0f), fbits(1.0f),
        pb_imm(0x0674u, 0x3Fu),
        pb_imm(0x04B3u, 1u),
        pb_imm(0x04BAu, 1u),
        pb_imm(0x04C3u, 0x0201u),
        pb_inc(0x0582u, 2u), 0u, 0u,
        pb_inc(0x0810u, 2u), 0x11u, 0x0000u,
        pb_inc(0x0850u, 2u), 0x51u, 0x1000u,

        pb_inc(0x08E0u, 3u), 256u, 0u, 0x3000u,
        pb_imm(0x0924u, (1u << 4) | 1u),
        pb_inc(0x0700u, 4u), (1u << 12) | 16u, 0u, 0x2000u, 0u,
        pb_inc(0x07C0u, 2u), 0u, static_cast<uint32_t>(0x2000u + sizeof(q_far) - 1u),
        pb_imm(0x0586u, 4u),
        pb_inc(0x05F2u, 7u), 0u, 0x2400u, 0u, sizeof(u16_idx), 1u, 0u, 6u,
        pb_imm(0x0585u, 0u),

        pb_inc(0x08E0u, 3u), 256u, 0u, 0x3100u,
        pb_imm(0x0924u, (1u << 4) | 1u),
        pb_inc(0x0700u, 4u), (1u << 12) | 16u, 0u, 0x2100u, 0u,
        pb_inc(0x07C0u, 2u), 0u, static_cast<uint32_t>(0x2100u + sizeof(q_near) - 1u),
        pb_imm(0x0586u, 4u),
        pb_inc(0x05F2u, 7u), 0u, 0x2400u, 0u, sizeof(u16_idx), 1u, 0u, 6u,
        pb_imm(0x0585u, 0u),

        pb_inc(0x08E0u, 3u), 256u, 0u, 0x3200u,
        pb_imm(0x0924u, (1u << 4) | 1u),
        pb_inc(0x0700u, 4u), (1u << 12) | 16u, 0u, 0x2200u, 0u,
        pb_inc(0x07C0u, 2u), 0u, static_cast<uint32_t>(0x2200u + sizeof(q_behind) - 1u),
        pb_imm(0x0586u, 4u),
        pb_inc(0x05F2u, 7u), 0u, 0x2400u, 0u, sizeof(u16_idx), 1u, 0u, 6u,
        pb_imm(0x0585u, 0u),
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(vk_ctx, scratch.data(), kScratchSize, nullptr);
    if (!gpu) {
        return -1;
    }
    edenvk_set_gmmu_resolver(gpu, nullptr, nullptr);

    int rc = -1;
    if (edenvk_maxwell_gpu_submit(gpu, pushbuf, sizeof(pushbuf)) == 0 &&
        edenvk_maxwell_gpu_present(gpu, 0u) == 0) {
        const uint8_t *rt = scratch.data() + 0x10000u;
        const uint8_t *bg = rt + (2u * 64u + 2u) * 4u;
        const uint8_t *far_px = rt + (32u * 64u + 14u) * 4u;
        const uint8_t *near_px = rt + (32u * 64u + 32u) * 4u;
        if (PixelNear(bg, 0u, 0u, 128u, 255u) &&
            PixelNear(far_px, 0u, 255u, 0u, 255u) &&
            PixelNear(near_px, 255u, 0u, 0u, 255u)) {
            std::printf(
                "MAXWELL_3D_DEPTH_UBO_OK vs_words=%u fs_words=%u bg=%u,%u,%u,%u far=%u,%u,%u,%u near=%u,%u,%u,%u gpu=%s\n",
                gpu->last_vs_spirv_words,
                gpu->last_fs_spirv_words,
                bg[0], bg[1], bg[2], bg[3],
                far_px[0], far_px[1], far_px[2], far_px[3],
                near_px[0], near_px[1], near_px[2], near_px[3],
                vk_ctx->gpu_name
            );
            rc = 0;
        } else {
            std::fprintf(
                stderr,
                "[edenvk] 3D pixel mismatch bg=%u,%u,%u,%u far=%u,%u,%u,%u near=%u,%u,%u,%u\n",
                bg[0], bg[1], bg[2], bg[3],
                far_px[0], far_px[1], far_px[2], far_px[3],
                near_px[0], near_px[1], near_px[2], near_px[3]
            );
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    return rc;
}

extern "C" int edenvk_run_maxwell_tex_selftest(EdenVkContext *vk_ctx) {
    if (!vk_ctx || !vk_ctx->device || !vk_ctx->graphics_queue) {
        return -1;
    }

    constexpr size_t kScratchSize = 256u * 1024u;
    std::vector<uint8_t> scratch(kScratchSize, 0u);

    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(scratch.data() + 0x0000, &vs_sph, sizeof(vs_sph));

    const std::array<u64, 8> vs_words = {
        kMaxwellCtrlNoDep,
        EncodeAld128(0u, 0x80u),
        EncodeAld128(4u, 0x90u),
        EncodeAst128(0x70u, 0u),
        kMaxwellCtrlNoDep,
        EncodeAst128(0x80u, 4u),
        EncodeExitUnconditional(),
        0ULL,
    };
    std::memcpy(scratch.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(scratch.data() + 0x1000, &fs_sph, sizeof(fs_sph));

    const std::array<u64, 8> fs_words = {
        kMaxwellCtrlNoDep,
        EncodeIpa(4u, 32u),
        EncodeIpa(5u, 33u),
        EncodeTexs2dRgba(0u, 2u, 4u, 5u, 0u),
        kMaxwellCtrlNoDep,
        EncodeExitUnconditional(),
        0ULL,
        0ULL,
    };
    std::memcpy(scratch.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    /* 2x2 RGBA8 texture at 0x5000: (0,0)=Red, (1,0)=Green, (0,1)=Blue, (1,1)=SemiWhite */
    const uint8_t tex_pixels[16] = {
        255u, 0u, 0u, 255u,
        0u, 255u, 0u, 255u,
        0u, 0u, 255u, 255u,
        255u, 255u, 255u, 128u,
    };
    std::memcpy(scratch.data() + 0x5000, tex_pixels, sizeof(tex_pixels));

    /* TIC[0] at 0x4000 (tex_va=0x5000, 2x2, pitch=8) + TSC[0] at 0x4100 (Nearest, Clamp) */
    const uint32_t tic0[8] = {0u, 0x5000u, 0u, 8u, 1u, 1u, 0u, 0u};
    const uint32_t tsc0[8] = {(2u << 3) | 2u, (1u << 4) | 1u, 0u, 0u, 0u, 0u, 0u, 0u};
    std::memcpy(scratch.data() + 0x4000, tic0, sizeof(tic0));
    std::memcpy(scratch.data() + 0x4100, tsc0, sizeof(tsc0));

    /* Fragment c[0][0] handle = 0 (TIC 0, TSC 0) */
    const uint32_t c0_handles[4] = {0u, 0u, 0u, 0u};
    std::memcpy(scratch.data() + 0x3000, c0_handles, sizeof(c0_handles));

    /* Front-facing CCW fullscreen quad + back-facing CW quad */
    struct TexVert {
        float pos[4];
        float uv[4];
    };
    const std::array<TexVert, 4> q_front = {{
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 0.0f}},
        {{-1.0f,  1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.0f}},
    }};
    const std::array<TexVert, 4> q_culled = {{
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {0.75f, 0.25f, 0.0f, 0.0f}},
        {{-1.0f,  0.0f, 0.0f, 1.0f}, {0.75f, 0.25f, 0.0f, 0.0f}},
        {{ 0.0f,  0.0f, 0.0f, 1.0f}, {0.75f, 0.25f, 0.0f, 0.0f}},
        {{ 0.0f, -1.0f, 0.0f, 1.0f}, {0.75f, 0.25f, 0.0f, 0.0f}},
    }};
    std::memcpy(scratch.data() + 0x2000, q_front.data(), sizeof(q_front));
    std::memcpy(scratch.data() + 0x2100, q_culled.data(), sizeof(q_culled));

    const uint16_t idx_ccw[6] = {0u, 1u, 2u, 0u, 2u, 3u};
    const uint16_t idx_cw[6] = {0u, 2u, 1u, 0u, 3u, 2u};
    std::memcpy(scratch.data() + 0x2400, idx_ccw, sizeof(idx_ccw));
    std::memcpy(scratch.data() + 0x2420, idx_cw, sizeof(idx_cw));

    auto pb_inc = [](uint32_t method, uint32_t count) -> uint32_t {
        return (1u << 29) | ((count & 0x1FFFu) << 16) | (method & 0x1FFFu);
    };
    auto pb_imm = [](uint32_t method, uint32_t val) -> uint32_t {
        return (4u << 29) | ((val & 0x1FFFu) << 16) | (method & 0x1FFFu);
    };
    auto fbits = [](float f) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        return u;
    };

    const uint32_t pushbuf[] = {
        pb_inc(0x0200u, 5u), 0u, 0x10000u, 64u, 64u, 0xC7u,
        pb_inc(0x0360u, 4u), fbits(0.0f), fbits(0.0f), fbits(0.0f), fbits(1.0f),
        pb_imm(0x0674u, 0x3Fu),

        pb_imm(0x04D8u, 1u),
        pb_imm(0x04CFu, 1u),
        pb_imm(0x04D0u, 1u),
        pb_imm(0x04D1u, 0x0302u), /* SRC_ALPHA */
        pb_imm(0x04D2u, 0x0303u), /* ONE_MINUS_SRC_ALPHA */
        pb_imm(0x04D3u, 1u),
        pb_imm(0x04D4u, 0x0302u),
        pb_imm(0x04D6u, 0x0303u),

        pb_imm(0x0646u, 1u),
        pb_imm(0x0647u, 0x0901u), /* CCW */
        pb_imm(0x0648u, 0x0405u), /* BACK */

        pb_inc(0x0557u, 3u), 0u, 0x4100u, 1u,
        pb_inc(0x055Du, 3u), 0u, 0x4000u, 1u,
        pb_inc(0x0582u, 2u), 0u, 0u,
        pb_inc(0x0810u, 2u), 0x11u, 0x0000u,
        pb_inc(0x0850u, 2u), 0x51u, 0x1000u,
        pb_inc(0x08E0u, 3u), 256u, 0u, 0x3000u,
        pb_imm(0x0924u, (0u << 4) | 1u),

        /* Draw 1: CCW textured fullscreen quad */
        pb_inc(0x0700u, 4u), (1u << 12) | 32u, 0u, 0x2000u, 0u,
        pb_inc(0x07C0u, 2u), 0u, static_cast<uint32_t>(0x2000u + sizeof(q_front) - 1u),
        pb_imm(0x0586u, 4u),
        pb_inc(0x05F2u, 7u), 0u, 0x2400u, 0u, sizeof(idx_ccw), 1u, 0u, 6u,
        pb_imm(0x0585u, 0u),

        /* Draw 2: CW back-facing quad over top-left (must be culled) */
        pb_inc(0x0700u, 4u), (1u << 12) | 32u, 0u, 0x2100u, 0u,
        pb_inc(0x07C0u, 2u), 0u, static_cast<uint32_t>(0x2100u + sizeof(q_culled) - 1u),
        pb_imm(0x0586u, 4u),
        pb_inc(0x05F2u, 7u), 0u, 0x2420u, 0u, sizeof(idx_cw), 1u, 0u, 6u,
        pb_imm(0x0585u, 0u),
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(vk_ctx, scratch.data(), kScratchSize, nullptr);
    if (!gpu) {
        return -1;
    }
    edenvk_set_gmmu_resolver(gpu, nullptr, nullptr);

    int rc = -1;
    if (edenvk_maxwell_gpu_submit(gpu, pushbuf, sizeof(pushbuf)) == 0 &&
        edenvk_maxwell_gpu_present(gpu, 0u) == 0) {
        const uint8_t *rt = scratch.data() + 0x10000u;
        const uint8_t *tl = rt + (16u * 64u + 16u) * 4u;
        const uint8_t *tr = rt + (16u * 64u + 48u) * 4u;
        const uint8_t *bl = rt + (48u * 64u + 16u) * 4u;
        const uint8_t *br = rt + (48u * 64u + 48u) * 4u;
        auto diff = [](uint8_t a, uint8_t b) { return a > b ? (a - b) : (b - a); };
        const bool br_blend_ok = (diff(br[0], 128u) <= 4 && diff(br[1], 128u) <= 4 && diff(br[2], 128u) <= 4);
        if (PixelNear(tl, 255u, 0u, 0u, 255u) &&
            PixelNear(tr, 0u, 255u, 0u, 255u) &&
            PixelNear(bl, 0u, 0u, 255u, 255u) &&
            br_blend_ok) {
            std::printf(
                "MAXWELL_TEX_BLEND_CULL_OK vs_words=%u fs_words=%u tl=%u,%u,%u,%u tr=%u,%u,%u,%u bl=%u,%u,%u,%u br=%u,%u,%u,%u gpu=%s\n",
                gpu->last_vs_spirv_words,
                gpu->last_fs_spirv_words,
                tl[0], tl[1], tl[2], tl[3],
                tr[0], tr[1], tr[2], tr[3],
                bl[0], bl[1], bl[2], bl[3],
                br[0], br[1], br[2], br[3],
                vk_ctx->gpu_name
            );
            rc = 0;
        } else {
            std::fprintf(
                stderr,
                "[edenvk] tex/blend/cull mismatch tl=%u,%u,%u,%u tr=%u,%u,%u,%u bl=%u,%u,%u,%u br=%u,%u,%u,%u\n",
                tl[0], tl[1], tl[2], tl[3],
                tr[0], tr[1], tr[2], tr[3],
                bl[0], bl[1], bl[2], bl[3],
                br[0], br[1], br[2], br[3]
            );
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    return rc;
}

extern "C" int edenvk_test_compute_qmd_upload_preserves_tex_cache(EdenVkContext *vk_ctx) {
    if (!vk_ctx || !vk_ctx->device || !vk_ctx->graphics_queue) {
        return -1;
    }

    constexpr size_t kScratchSize = 256u * 1024u;
    std::vector<uint8_t> scratch(kScratchSize, 0u);

    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(scratch.data() + 0x0000, &vs_sph, sizeof(vs_sph));

    const std::array<u64, 8> vs_words = {
        kMaxwellCtrlNoDep,
        EncodeAld128(0u, 0x80u),
        EncodeAld128(4u, 0x90u),
        EncodeAst128(0x70u, 0u),
        kMaxwellCtrlNoDep,
        EncodeAst128(0x80u, 4u),
        EncodeExitUnconditional(),
        0ULL,
    };
    std::memcpy(scratch.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(scratch.data() + 0x1000, &fs_sph, sizeof(fs_sph));

    const std::array<u64, 8> fs_words = {
        kMaxwellCtrlNoDep,
        EncodeIpa(4u, 32u),
        EncodeIpa(5u, 33u),
        EncodeTexs2dRgba(0u, 2u, 4u, 5u, 0u),
        kMaxwellCtrlNoDep,
        EncodeExitUnconditional(),
        0ULL,
        0ULL,
    };
    std::memcpy(scratch.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    const uint8_t tex_pixels[16] = {
        255u, 0u, 0u, 255u,
        0u, 255u, 0u, 255u,
        0u, 0u, 255u, 255u,
        255u, 255u, 255u, 255u,
    };
    std::memcpy(scratch.data() + 0x5000, tex_pixels, sizeof(tex_pixels));

    const uint32_t tic0[8] = {0u, 0x5000u, 0u, 8u, 1u, 1u, 0u, 0u};
    const uint32_t tsc0[8] = {(2u << 3) | 2u, (1u << 4) | 1u, 0u, 0u, 0u, 0u, 0u, 0u};
    std::memcpy(scratch.data() + 0x4000, tic0, sizeof(tic0));
    std::memcpy(scratch.data() + 0x4100, tsc0, sizeof(tsc0));

    const uint32_t c0_handles[4] = {0u, 0u, 0u, 0u};
    std::memcpy(scratch.data() + 0x3000, c0_handles, sizeof(c0_handles));

    struct TexVert {
        float pos[4];
        float uv[4];
    };
    const std::array<TexVert, 4> q_front = {{
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 0.0f}},
        {{-1.0f,  1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.0f}},
    }};
    std::memcpy(scratch.data() + 0x2000, q_front.data(), sizeof(q_front));
    const uint16_t idx_ccw[6] = {0u, 1u, 2u, 0u, 2u, 3u};
    std::memcpy(scratch.data() + 0x2400, idx_ccw, sizeof(idx_ccw));

    auto pb_inc = [](uint32_t method, uint32_t count, uint32_t sub = 0u) -> uint32_t {
        return (1u << 29) | ((count & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (method & 0x1FFFu);
    };
    auto pb_noninc = [](uint32_t method, uint32_t count, uint32_t sub = 0u) -> uint32_t {
        return (3u << 29) | ((count & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (method & 0x1FFFu);
    };
    auto pb_imm = [](uint32_t method, uint32_t val, uint32_t sub = 0u) -> uint32_t {
        return (4u << 29) | ((val & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (method & 0x1FFFu);
    };
    auto fbits = [](float f) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        return u;
    };

    const uint32_t draw_pb[] = {
        pb_inc(0x0200u, 5u), 0u, 0x10000u, 64u, 64u, 0xC7u,
        pb_inc(0x0360u, 4u), fbits(0.0f), fbits(0.0f), fbits(0.0f), fbits(1.0f),
        pb_imm(0x0674u, 0x3Fu),
        pb_inc(0x0557u, 3u), 0u, 0x4100u, 1u,
        pb_inc(0x055Du, 3u), 0u, 0x4000u, 1u,
        pb_inc(0x0582u, 2u), 0u, 0u,
        pb_inc(0x0810u, 2u), 0x11u, 0x0000u,
        pb_inc(0x0850u, 2u), 0x51u, 0x1000u,
        pb_inc(0x08E0u, 3u), 256u, 0u, 0x3000u,
        pb_imm(0x0924u, (0u << 4) | 1u),
        pb_inc(0x0700u, 4u), (1u << 12) | 32u, 0u, 0x2000u, 0u,
        pb_inc(0x07C0u, 2u), 0u, static_cast<uint32_t>(0x2000u + sizeof(q_front) - 1u),
        pb_imm(0x0586u, 4u),
        pb_inc(0x05F2u, 7u), 0u, 0x2400u, 0u, sizeof(idx_ccw), 1u, 0u, 6u,
        pb_imm(0x0585u, 0u),
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(vk_ctx, scratch.data(), kScratchSize, nullptr);
    if (!gpu) {
        return -1;
    }
    edenvk_set_gmmu_resolver(gpu, nullptr, nullptr);

    int rc = -1;
    do {
        if (edenvk_maxwell_gpu_submit(gpu, draw_pb, sizeof(draw_pb)) != 0) {
            break;
        }
        const CachedTexture *tex_before = GetOrUploadTexture(gpu, 0u, 0u);
        if (!tex_before || gpu->texture_cache.size() != 1u) {
            break;
        }
        const uint64_t dma_gen_before = gpu->dma_generation;
        const uint64_t disp_before = gpu->compute_dispatch_count;

        /* Verify 0x00AE / 0x00B0 do not falsely trigger compute launch */
        const uint32_t non_launch_pb[] = {
            pb_imm(0x00AEu, 0u, 1u),
            pb_imm(0x00B0u, 0u, 1u),
        };
        if (edenvk_maxwell_gpu_submit(gpu, non_launch_pb, sizeof(non_launch_pb)) != 0 ||
            gpu->compute_dispatch_count != disp_before ||
            gpu->dma_generation != dma_gen_before) {
            break;
        }

        constexpr uint64_t kQmdVa = 0x6000ULL;
        std::array<uint32_t, 64> qmd_words{};
        for (uint32_t i = 0u; i < 64u; i++) {
            qmd_words[i] = 0xA5000000u | i;
        }
        qmd_words[0x8] = 0x1230u;
        qmd_words[0xC] = 4u;
        qmd_words[0xD] = 2u | (1u << 16);
        qmd_words[0x12] = 8u << 16;
        qmd_words[0x13] = 8u | (1u << 16);

        std::vector<uint32_t> comp_pb;
        comp_pb.push_back(pb_inc(0x0060u, 4u, 1u));
        comp_pb.push_back(256u);
        comp_pb.push_back(1u);
        comp_pb.push_back(static_cast<uint32_t>(kQmdVa >> 32));
        comp_pb.push_back(static_cast<uint32_t>(kQmdVa & 0xFFFFFFFFULL));
        comp_pb.push_back(pb_imm(0x006Cu, 1u, 1u));
        comp_pb.push_back(pb_noninc(0x006Du, 64u, 1u));
        for (uint32_t w : qmd_words) {
            comp_pb.push_back(w);
        }
        comp_pb.push_back(pb_inc(0x0557u, 2u, 1u));
        comp_pb.push_back(0u);
        comp_pb.push_back(0x4100u);
        comp_pb.push_back(pb_inc(0x055Du, 2u, 1u));
        comp_pb.push_back(0u);
        comp_pb.push_back(0x4000u);
        comp_pb.push_back(pb_imm(0x0982u, 2u, 1u));
        comp_pb.push_back(pb_inc(0x0582u, 2u, 1u));
        comp_pb.push_back(0u);
        comp_pb.push_back(0x8000u);
        comp_pb.push_back(pb_inc(0x00ADu, 1u, 1u));
        comp_pb.push_back(static_cast<uint32_t>(kQmdVa >> 8));
        comp_pb.push_back(pb_imm(0x00AFu, 0u, 1u));

        if (edenvk_maxwell_gpu_submit(gpu, comp_pb.data(), comp_pb.size() * sizeof(uint32_t)) != 0) {
            break;
        }
        if (std::memcmp(scratch.data() + kQmdVa, qmd_words.data(), sizeof(qmd_words)) != 0) {
            break;
        }
        if (gpu->compute_dispatch_count != disp_before + 1u ||
            gpu->last_compute_qmd_addr != kQmdVa ||
            gpu->compute_code_addr != 0x8000ULL ||
            gpu->compute_tsc_addr != 0x4100ULL ||
            gpu->compute_tic_addr != 0x4000ULL ||
            gpu->compute_tex_cb_index != 2u ||
            gpu->dma_generation != dma_gen_before) {
            break;
        }

        const CachedTexture *tex_after = GetOrUploadTexture(gpu, 0u, 0u);
        if (tex_after != tex_before || gpu->texture_cache.size() != 1u) {
            break;
        }

        /* Second textured draw must reuse the cached texture without re-upload */
        const uint32_t redraw_pb[] = {
            pb_imm(0x0674u, 0x3Fu),
            pb_imm(0x0586u, 4u),
            pb_inc(0x05F2u, 7u), 0u, 0x2400u, 0u, sizeof(idx_ccw), 1u, 0u, 6u,
            pb_imm(0x0585u, 0u),
        };
        if (edenvk_maxwell_gpu_submit(gpu, redraw_pb, sizeof(redraw_pb)) != 0 ||
            edenvk_maxwell_gpu_present(gpu, 0u) != 0) {
            break;
        }
        if (gpu->texture_cache.size() != 1u || gpu->dma_generation != dma_gen_before) {
            break;
        }
        const uint8_t *rt = scratch.data() + 0x10000u;
        const uint8_t *tl = rt + (16u * 64u + 16u) * 4u;
        const uint8_t *tr = rt + (16u * 64u + 48u) * 4u;
        const uint8_t *bl = rt + (48u * 64u + 16u) * 4u;
        if (!PixelNear(tl, 255u, 0u, 0u, 255u) ||
            !PixelNear(tr, 0u, 255u, 0u, 255u) ||
            !PixelNear(bl, 0u, 0u, 255u, 255u)) {
            break;
        }

        std::printf(
            "COMPUTE_QMD_UPLOAD_PRESERVES_TEX_CACHE_OK disp=%llu dma_gen=%llu tex_cache=%zu\n",
            static_cast<unsigned long long>(gpu->compute_dispatch_count),
            static_cast<unsigned long long>(gpu->dma_generation),
            gpu->texture_cache.size()
        );
        rc = 0;
    } while (false);

    edenvk_maxwell_gpu_destroy(gpu);
    return rc;
}
