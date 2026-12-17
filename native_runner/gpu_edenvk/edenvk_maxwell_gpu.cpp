// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "volk/volk.h"
#include "vk_mem_alloc.h"

#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace {

constexpr u64 kMaxwellCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;
constexpr u32 kMaxUboSlots = 16u;
constexpr VkDeviceSize kUboSlotSize = 65536ULL; /* Matches Eden SPIR-V OpTypeArray 65536-byte cbuf block */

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
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

class MaxwellGraphicsEnv final : public Shader::Environment {
public:
    MaxwellGraphicsEnv(Shader::Stage stage_in,
                       const Shader::ProgramHeader &sph_in,
                       std::span<const u64> code_words)
        : code_{code_words} {
        stage = stage_in;
        sph = sph_in;
        start_address = 0;
        is_proprietary_driver = false;
    }

    [[nodiscard]] u64 ReadInstruction(u32 address) override {
        const size_t idx = address / sizeof(u64);
        return idx < code_.size() ? code_[idx] : 0ULL;
    }

    [[nodiscard]] u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override {
        (void)cbuf_index;
        (void)cbuf_offset;
        return 0;
    }

    [[nodiscard]] Shader::TextureType ReadTextureType(u32 raw_handle) override {
        (void)raw_handle;
        return Shader::TextureType::Color2D;
    }

    [[nodiscard]] Shader::TexturePixelFormat ReadTexturePixelFormat(u32 raw_handle) override {
        (void)raw_handle;
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }

    [[nodiscard]] bool IsTexturePixelFormatInteger(u32 raw_handle) override {
        (void)raw_handle;
        return false;
    }

    [[nodiscard]] u32 ReadViewportTransformState() override {
        return 1u;
    }

    [[nodiscard]] u32 TextureBoundBuffer() const override {
        return 0;
    }

    [[nodiscard]] u32 LocalMemorySize() const override {
        return static_cast<u32>(sph.LocalMemorySize());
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
    std::span<const u64> code_;
};

struct UboSlotMap {
    uint32_t binding = 0;
    uint32_t stage_idx = 0; /* 0 = Vertex, 4 = Fragment */
    uint32_t cbuf_slot = 0;
    VkShaderStageFlags vk_stage = 0;
};

struct TexSlotMap {
    uint32_t binding = 0;
    uint32_t stage_idx = 0;
    uint32_t cbuf_index = 0;
    uint32_t cbuf_offset = 0;
    VkShaderStageFlags vk_stage = 0;
};

struct CachedPipeline {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule vs_module = VK_NULL_HANDLE;
    VkShaderModule fs_module = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    std::vector<UboSlotMap> ubo_slots;
    std::vector<TexSlotMap> tex_slots;
    uint32_t vs_words = 0;
    uint32_t fs_words = 0;
};

struct CachedTexture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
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

} // namespace

struct EdenVkMaxwellGpu {
    EdenVkContext *vk_ctx = nullptr;
    uint8_t *guest_base = nullptr;
    uint64_t guest_arena_size = 0;
    EdenVkGuestRangeOkFn range_ok = nullptr;

    VmaAllocator allocator = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkRenderPass render_pass_clear = VK_NULL_HANDLE;
    VkRenderPass render_pass_load = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;

    /* Offscreen color + depth target */
    uint32_t target_w = 0;
    uint32_t target_h = 0;
    bool target_initialized = false;
    VkImage color_image = VK_NULL_HANDLE;
    VmaAllocation color_alloc = VK_NULL_HANDLE;
    VkImageView color_view = VK_NULL_HANDLE;
    VkImage depth_image = VK_NULL_HANDLE;
    VmaAllocation depth_alloc = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;

    /* Host-visible staging buffer for readback */
    VkBuffer staging_buf = VK_NULL_HANDLE;
    VmaAllocation staging_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo staging_info{};
    VkDeviceSize staging_cap = 0;

    /* Host-visible vertex buffer */
    VkBuffer vb_buf = VK_NULL_HANDLE;
    VmaAllocation vb_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo vb_info{};
    VkDeviceSize vb_cap = 0;

    /* Host-visible index buffer */
    VkBuffer ib_buf = VK_NULL_HANDLE;
    VmaAllocation ib_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo ib_info{};
    VkDeviceSize ib_cap = 0;

    /* Shared host-visible UBO scratch buffer (kMaxUboSlots * 64 KB) */
    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VmaAllocation ubo_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo ubo_info{};

    std::unordered_map<uint64_t, CachedPipeline> pipeline_cache;
    std::unordered_map<uint64_t, CachedTexture> texture_cache;
    std::vector<uint8_t> last_frame_rgba;

    /* Maxwell 3D latched state */
    uint64_t rt_addr = 0;
    uint32_t rt_width = 0;
    uint32_t rt_height = 0;
    uint32_t rt_format = 0xC7u; /* RGBA8 */
    std::array<float, 4> clear_color{0.0f, 0.0f, 0.0f, 1.0f};
    float clear_depth = 1.0f;
    bool clear_pending = false;

    bool depth_test_enable = false;
    bool depth_write_enable = false;
    uint32_t depth_func = 1u; /* LESS */

    bool blend_enable = false;
    uint32_t blend_color_op = 1u;
    uint32_t blend_color_src = 1u;
    uint32_t blend_color_dst = 0u;
    uint32_t blend_alpha_op = 1u;
    uint32_t blend_alpha_src = 1u;
    uint32_t blend_alpha_dst = 0u;

    bool cull_enable = false;
    uint32_t front_face = 0x0901u; /* CCW */
    uint32_t cull_face = 0x0405u;  /* BACK */

    uint64_t tic_addr = 0;
    uint32_t tic_limit = 0;
    uint64_t tsc_addr = 0;
    uint32_t tsc_limit = 0;

    uint64_t shader_region = 0;
    std::array<ShaderStageState, 6> stages{};

    uint32_t cb_selector_size = 0;
    uint64_t cb_selector_addr = 0;
    std::array<std::array<CbufBinding, 18>, 5> cbufs{};

    uint32_t vb_stride = 0;
    uint64_t vb_addr = 0;
    uint32_t vb_limit = 0;

    uint64_t index_addr = 0;
    uint64_t index_limit = 0;
    uint32_t index_format = 1u; /* U16 */
    uint32_t index_first = 0;
    uint32_t index_count = 0;

    uint32_t draw_topology = 4; /* Triangles */
    uint32_t vertex_first = 0;
    uint32_t vertex_count = 0;

    uint32_t last_vs_spirv_words = 0;
    uint32_t last_fs_spirv_words = 0;
    uint64_t draw_count = 0;
};

static bool RangeOk(const EdenVkMaxwellGpu *gpu, uint64_t addr, uint64_t len) {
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

static uint64_t ClampAvailableBytes(const EdenVkMaxwellGpu *gpu, uint64_t addr, uint64_t max_bytes) {
    uint64_t hi = max_bytes;
    if (!RangeOk(gpu, addr, 32ULL)) {
        return 0ULL;
    }
    if (RangeOk(gpu, addr, hi)) {
        return hi;
    }
    uint64_t lo = 32ULL;
    while (lo + 8ULL <= hi) {
        uint64_t mid = (lo + hi) / 2ULL;
        mid &= ~7ULL;
        if (mid <= lo) {
            break;
        }
        if (RangeOk(gpu, addr, mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo & ~7ULL;
}

static void DestroyRenderTarget(EdenVkMaxwellGpu *gpu) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device) {
        return;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    if (gpu->framebuffer) {
        vkDestroyFramebuffer(dev, gpu->framebuffer, nullptr);
        gpu->framebuffer = VK_NULL_HANDLE;
    }
    if (gpu->color_view) {
        vkDestroyImageView(dev, gpu->color_view, nullptr);
        gpu->color_view = VK_NULL_HANDLE;
    }
    if (gpu->color_image && gpu->allocator) {
        vmaDestroyImage(gpu->allocator, gpu->color_image, gpu->color_alloc);
        gpu->color_image = VK_NULL_HANDLE;
        gpu->color_alloc = VK_NULL_HANDLE;
    }
    if (gpu->depth_view) {
        vkDestroyImageView(dev, gpu->depth_view, nullptr);
        gpu->depth_view = VK_NULL_HANDLE;
    }
    if (gpu->depth_image && gpu->allocator) {
        vmaDestroyImage(gpu->allocator, gpu->depth_image, gpu->depth_alloc);
        gpu->depth_image = VK_NULL_HANDLE;
        gpu->depth_alloc = VK_NULL_HANDLE;
    }
    if (gpu->staging_buf && gpu->allocator) {
        vmaDestroyBuffer(gpu->allocator, gpu->staging_buf, gpu->staging_alloc);
        gpu->staging_buf = VK_NULL_HANDLE;
        gpu->staging_alloc = VK_NULL_HANDLE;
        gpu->staging_info = {};
        gpu->staging_cap = 0;
    }
    gpu->target_w = 0;
    gpu->target_h = 0;
    gpu->target_initialized = false;
}

static bool EnsureRenderTarget(EdenVkMaxwellGpu *gpu, uint32_t width, uint32_t height) {
    if (!gpu || width == 0 || height == 0 || width > 4096u || height > 4096u) {
        return false;
    }
    if (gpu->target_w == width && gpu->target_h == height &&
        gpu->framebuffer && gpu->color_image && gpu->depth_image && gpu->staging_buf) {
        return true;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    vkDeviceWaitIdle(dev);
    DestroyRenderTarget(gpu);

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {width, height, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo vaci{};
    vaci.usage = VMA_MEMORY_USAGE_AUTO;
    vaci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    if (vmaCreateImage(gpu->allocator, &ici, &vaci, &gpu->color_image, &gpu->color_alloc, nullptr) != VK_SUCCESS) {
        DestroyRenderTarget(gpu);
        return false;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = gpu->color_image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    if (vkCreateImageView(dev, &ivci, nullptr, &gpu->color_view) != VK_SUCCESS) {
        DestroyRenderTarget(gpu);
        return false;
    }

    VkImageCreateInfo dici{};
    dici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    dici.imageType = VK_IMAGE_TYPE_2D;
    dici.format = VK_FORMAT_D32_SFLOAT;
    dici.extent = {width, height, 1u};
    dici.mipLevels = 1u;
    dici.arrayLayers = 1u;
    dici.samples = VK_SAMPLE_COUNT_1_BIT;
    dici.tiling = VK_IMAGE_TILING_OPTIMAL;
    dici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    dici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    dici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vmaCreateImage(gpu->allocator, &dici, &vaci, &gpu->depth_image, &gpu->depth_alloc, nullptr) != VK_SUCCESS) {
        DestroyRenderTarget(gpu);
        return false;
    }

    VkImageViewCreateInfo divci{};
    divci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    divci.image = gpu->depth_image;
    divci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    divci.format = VK_FORMAT_D32_SFLOAT;
    divci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
    if (vkCreateImageView(dev, &divci, nullptr, &gpu->depth_view) != VK_SUCCESS) {
        DestroyRenderTarget(gpu);
        return false;
    }

    std::array<VkImageView, 2> atts = {gpu->color_view, gpu->depth_view};
    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = gpu->render_pass_clear;
    fbci.attachmentCount = static_cast<uint32_t>(atts.size());
    fbci.pAttachments = atts.data();
    fbci.width = width;
    fbci.height = height;
    fbci.layers = 1u;
    if (vkCreateFramebuffer(dev, &fbci, nullptr, &gpu->framebuffer) != VK_SUCCESS) {
        DestroyRenderTarget(gpu);
        return false;
    }

    VkDeviceSize need_bytes = static_cast<VkDeviceSize>(width) * height * 4ULL;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = need_bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo salloc{};
    salloc.usage = VMA_MEMORY_USAGE_AUTO;
    salloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                   VMA_ALLOCATION_CREATE_MAPPED_BIT;
    salloc.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (vmaCreateBuffer(gpu->allocator, &bci, &salloc, &gpu->staging_buf, &gpu->staging_alloc, &gpu->staging_info) != VK_SUCCESS ||
        !gpu->staging_info.pMappedData) {
        DestroyRenderTarget(gpu);
        return false;
    }

    gpu->staging_cap = need_bytes;
    gpu->target_w = width;
    gpu->target_h = height;
    return true;
}

static bool EnsureHostVisibleBuffer(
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
    if (buf && gpu->allocator) {
        vkDeviceWaitIdle(static_cast<VkDevice>(gpu->vk_ctx->device));
        vmaDestroyBuffer(gpu->allocator, buf, alloc);
        buf = VK_NULL_HANDLE;
        alloc = VK_NULL_HANDLE;
        info = {};
        cap = 0;
    }

    VkDeviceSize alloc_sz = std::max<VkDeviceSize>(bytes_needed, 4096ULL);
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
        return false;
    }
    cap = alloc_sz;
    return true;
}

static VkPrimitiveTopology MapMaxwellTopology(uint32_t maxwell_topo) noexcept {
    switch (maxwell_topo) {
    case 0:
        return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case 1:
        return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case 3:
        return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case 5:
        return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    case 6:
        return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case 4:
    default:
        return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }
}

static VkCompareOp MapMaxwellCompareOp(uint32_t val) noexcept {
    uint32_t op = val;
    if (val >= 0x0200u && val <= 0x0207u) {
        op = val - 0x0200u;
    }
    switch (op & 7u) {
    case 0u: return VK_COMPARE_OP_NEVER;
    case 1u: return VK_COMPARE_OP_LESS;
    case 2u: return VK_COMPARE_OP_EQUAL;
    case 3u: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case 4u: return VK_COMPARE_OP_GREATER;
    case 5u: return VK_COMPARE_OP_NOT_EQUAL;
    case 6u: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case 7u:
    default:
        return VK_COMPARE_OP_ALWAYS;
    }
}

static VkBlendFactor MapMaxwellBlendFactor(uint32_t val) noexcept {
    switch (val & 0xFFFFu) {
    case 0x0000u:
    case 0x4000u:
        return VK_BLEND_FACTOR_ZERO;
    case 0x0001u:
    case 0x4001u:
        return VK_BLEND_FACTOR_ONE;
    case 0x0300u:
    case 0x4300u:
        return VK_BLEND_FACTOR_SRC_COLOR;
    case 0x0301u:
    case 0x4301u:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 0x0302u:
    case 0x4302u:
        return VK_BLEND_FACTOR_SRC_ALPHA;
    case 0x0303u:
    case 0x4303u:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 0x0304u:
    case 0x4304u:
        return VK_BLEND_FACTOR_DST_ALPHA;
    case 0x0305u:
    case 0x4305u:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 0x0306u:
    case 0x4306u:
        return VK_BLEND_FACTOR_DST_COLOR;
    case 0x0307u:
    case 0x4307u:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    default:
        return VK_BLEND_FACTOR_ONE;
    }
}

static VkBlendOp MapMaxwellBlendOp(uint32_t val) noexcept {
    switch (val) {
    case 2u: return VK_BLEND_OP_SUBTRACT;
    case 3u: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case 4u: return VK_BLEND_OP_MIN;
    case 5u: return VK_BLEND_OP_MAX;
    case 1u:
    default:
        return VK_BLEND_OP_ADD;
    }
}

static VkCullModeFlags MapMaxwellCullMode(bool enabled, uint32_t face) noexcept {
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

static VkFrontFace MapMaxwellFrontFace(uint32_t face) noexcept {
    return face == 0x0900u ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
}

static VkSamplerAddressMode MapMaxwellWrapMode(uint32_t mode) noexcept {
    switch (mode & 7u) {
    case 0u: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case 1u: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case 2u:
    default:
        return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

static void DestroyCachedTexture(VkDevice dev, VmaAllocator alloc, CachedTexture &tex) {
    if (tex.sampler) vkDestroySampler(dev, tex.sampler, nullptr);
    if (tex.view) vkDestroyImageView(dev, tex.view, nullptr);
    if (tex.image && alloc) vmaDestroyImage(alloc, tex.image, tex.alloc);
    tex = {};
}

static const CachedTexture *GetOrUploadTexture(EdenVkMaxwellGpu *gpu, uint32_t tic_idx, uint32_t tsc_idx) {
    if (!gpu || gpu->tic_addr == 0) {
        return nullptr;
    }
    if (gpu->tic_limit != 0u && tic_idx >= gpu->tic_limit) {
        return nullptr;
    }
    const uint64_t tic_off = static_cast<uint64_t>(tic_idx) * 32ULL;
    if (gpu->tic_addr > UINT64_MAX - tic_off) {
        return nullptr;
    }
    const uint64_t tic_va = gpu->tic_addr + tic_off;
    if (!RangeOk(gpu, tic_va, 32ULL)) {
        return nullptr;
    }

    uint32_t tic[8]{};
    std::memcpy(tic, gpu->guest_base + tic_va, sizeof(tic));
    const uint64_t tex_va = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | static_cast<uint64_t>(tic[1]);
    const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
    const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
    if (tex_va == 0 || width == 0 || height == 0 || width > 4096u || height > 4096u) {
        return nullptr;
    }
    const uint64_t row_bytes = static_cast<uint64_t>(width) * 4ULL;
    const uint64_t pitch = tic[3] ? static_cast<uint64_t>(tic[3]) : row_bytes;
    if (pitch < row_bytes || height > UINT64_MAX / pitch) {
        return nullptr;
    }
    const uint64_t total_guest_bytes = static_cast<uint64_t>(height) * pitch;
    if (!RangeOk(gpu, tex_va, total_guest_bytes)) {
        return nullptr;
    }

    uint32_t tsc[8]{};
    bool has_tsc = false;
    if (gpu->tsc_addr != 0) {
        if (gpu->tsc_limit != 0u && tsc_idx >= gpu->tsc_limit) {
            return nullptr;
        }
        const uint64_t tsc_off = static_cast<uint64_t>(tsc_idx) * 32ULL;
        if (gpu->tsc_addr > UINT64_MAX - tsc_off || !RangeOk(gpu, gpu->tsc_addr + tsc_off, 32ULL)) {
            return nullptr;
        }
        std::memcpy(tsc, gpu->guest_base + gpu->tsc_addr + tsc_off, sizeof(tsc));
        has_tsc = true;
    }

    uint64_t key = 14695981039346656037ULL;
    key = HashMix64(key, tic, sizeof(tic));
    key = HashMix64(key, tsc, sizeof(tsc));
    const uint64_t packed_bytes = static_cast<uint64_t>(height) * row_bytes;
    for (uint32_t y = 0; y < height; y++) {
        key = HashMix64(key, gpu->guest_base + tex_va + static_cast<uint64_t>(y) * pitch,
                        static_cast<size_t>(row_bytes));
    }

    auto it = gpu->texture_cache.find(key);
    if (it != gpu->texture_cache.end()) {
        return &it->second;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);

    VkBuffer src_buf = VK_NULL_HANDLE;
    VmaAllocation src_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo src_info{};
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = packed_bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo vaci{};
    vaci.usage = VMA_MEMORY_USAGE_AUTO;
    vaci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                 VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                 VMA_ALLOCATION_CREATE_MAPPED_BIT;
    vaci.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (vmaCreateBuffer(gpu->allocator, &bci, &vaci, &src_buf, &src_alloc, &src_info) != VK_SUCCESS) {
        return nullptr;
    }
    if (!src_info.pMappedData) {
        vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
        return nullptr;
    }

    uint8_t *dst_px = static_cast<uint8_t *>(src_info.pMappedData);
    for (uint32_t y = 0; y < height; y++) {
        std::memcpy(dst_px + static_cast<size_t>(y) * row_bytes,
                    gpu->guest_base + tex_va + static_cast<uint64_t>(y) * pitch,
                    static_cast<size_t>(row_bytes));
    }
    vmaFlushAllocation(gpu->allocator, src_alloc, 0, VK_WHOLE_SIZE);

    CachedTexture tex{};
    tex.width = width;
    tex.height = height;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {width, height, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo ivaci{};
    ivaci.usage = VMA_MEMORY_USAGE_AUTO;
    if (vmaCreateImage(gpu->allocator, &ici, &ivaci, &tex.image, &tex.alloc, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
        return nullptr;
    }

    bool upload_ok = false;
    do {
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
        reg.imageExtent = {width, height, 1u};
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
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b2);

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
    sci.magFilter = (tsc[1] & 3u) == 2u ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.minFilter = ((tsc[1] >> 4) & 3u) == 2u ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = MapMaxwellWrapMode(has_tsc ? (tsc[0] & 7u) : 2u);
    sci.addressModeV = MapMaxwellWrapMode(has_tsc ? ((tsc[0] >> 3) & 7u) : 2u);
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 1.0f;
    if (vkCreateSampler(dev, &sci, nullptr, &tex.sampler) != VK_SUCCESS) {
        DestroyCachedTexture(dev, gpu->allocator, tex);
        return nullptr;
    }

    auto [inserted, _] = gpu->texture_cache.emplace(key, tex);
    return &inserted->second;
}

static void RecordStageDescriptors(
    uint32_t stage_idx,
    VkShaderStageFlags vk_stage,
    const Shader::Info &info,
    u32 base_binding,
    std::vector<UboSlotMap> &ubo_slots,
    std::vector<TexSlotMap> &tex_slots
) {
    u32 b = base_binding;
    for (const auto &desc : info.constant_buffer_descriptors) {
        for (u32 c = 0; c < desc.count; c++) {
            ubo_slots.push_back({b++, stage_idx, desc.index + c, vk_stage});
        }
    }
    for (const auto &desc : info.storage_buffers_descriptors) {
        b += desc.count;
    }
    b += static_cast<u32>(info.texture_buffer_descriptors.size());
    b += static_cast<u32>(info.image_buffer_descriptors.size());
    for (const auto &desc : info.texture_descriptors) {
        tex_slots.push_back({b++, stage_idx, desc.cbuf_index, desc.cbuf_offset, vk_stage});
    }
}

static const CachedPipeline *GetOrCompileGraphicsPipeline(
    EdenVkMaxwellGpu *gpu,
    uint64_t vs_va,
    uint64_t fs_va,
    VkPrimitiveTopology topology,
    uint32_t stride
) {
    constexpr uint64_t kMaxShaderScanBytes = 8192ULL;
    const uint64_t vs_avail = ClampAvailableBytes(gpu, vs_va, kMaxShaderScanBytes);
    const uint64_t fs_avail = ClampAvailableBytes(gpu, fs_va, kMaxShaderScanBytes);
    if (vs_avail < sizeof(Shader::ProgramHeader) + 32ULL ||
        fs_avail < sizeof(Shader::ProgramHeader) + 32ULL) {
        std::fprintf(stderr, "[edenvk] unmapped shader VA vs=0x%llx fs=0x%llx\n",
                     static_cast<unsigned long long>(vs_va),
                     static_cast<unsigned long long>(fs_va));
        return nullptr;
    }

    const VkCompareOp depth_op = MapMaxwellCompareOp(gpu->depth_func);
    const VkCullModeFlags cull_mode = MapMaxwellCullMode(gpu->cull_enable, gpu->cull_face);
    const VkFrontFace front_face = MapMaxwellFrontFace(gpu->front_face);
    uint64_t key = 14695981039346656037ULL;
    key = HashMix64(key, gpu->guest_base + vs_va, static_cast<size_t>(vs_avail));
    key = HashMix64(key, gpu->guest_base + fs_va, static_cast<size_t>(fs_avail));
    uint32_t state_words[16] = {
        static_cast<uint32_t>(topology),
        stride,
        gpu->target_w,
        gpu->target_h,
        gpu->depth_test_enable ? 1u : 0u,
        gpu->depth_write_enable ? 1u : 0u,
        static_cast<uint32_t>(depth_op),
        gpu->blend_enable ? 1u : 0u,
        gpu->blend_color_op,
        gpu->blend_color_src,
        gpu->blend_color_dst,
        gpu->blend_alpha_op,
        gpu->blend_alpha_src,
        gpu->blend_alpha_dst,
        static_cast<uint32_t>(cull_mode),
        static_cast<uint32_t>(front_face),
    };
    key = HashMix64(key, state_words, sizeof(state_words));

    auto it = gpu->pipeline_cache.find(key);
    if (it != gpu->pipeline_cache.end()) {
        gpu->last_vs_spirv_words = it->second.vs_words;
        gpu->last_fs_spirv_words = it->second.fs_words;
        return &it->second;
    }

    Shader::ProgramHeader vs_sph{};
    Shader::ProgramHeader fs_sph{};
    std::memcpy(&vs_sph, gpu->guest_base + vs_va, sizeof(vs_sph));
    std::memcpy(&fs_sph, gpu->guest_base + fs_va, sizeof(fs_sph));

    const size_t vs_word_count = static_cast<size_t>((vs_avail - sizeof(Shader::ProgramHeader)) / sizeof(u64));
    const size_t fs_word_count = static_cast<size_t>((fs_avail - sizeof(Shader::ProgramHeader)) / sizeof(u64));
    std::vector<u64> vs_words(vs_word_count);
    std::vector<u64> fs_words(fs_word_count);
    std::memcpy(vs_words.data(), gpu->guest_base + vs_va + sizeof(Shader::ProgramHeader), vs_word_count * sizeof(u64));
    std::memcpy(fs_words.data(), gpu->guest_base + fs_va + sizeof(Shader::ProgramHeader), fs_word_count * sizeof(u64));

    std::vector<uint32_t> vs_spirv;
    std::vector<uint32_t> fs_spirv;
    Shader::VaryingState vs_loads{};
    std::vector<UboSlotMap> ubo_slots;
    std::vector<TexSlotMap> tex_slots;

    try {
        Shader::Profile profile{};
        profile.supported_spirv = 0x00010300u;
        profile.unified_descriptor_binding = true;
        profile.min_ssbo_alignment = 16;

        Shader::HostTranslateInfo host_info{};
        host_info.min_ssbo_alignment = 16;
        host_info.ApplyDescriptorLimitPolicy();

        MaxwellGraphicsEnv vs_env{Shader::Stage::VertexB, vs_sph, vs_words};
        Shader::ObjectPool<Shader::IR::Inst> vs_inst_pool;
        Shader::ObjectPool<Shader::IR::Block> vs_block_pool;
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> vs_flow_pool;
        Shader::Maxwell::Flow::CFG vs_cfg{vs_env, vs_flow_pool, vs_env.StartAddress()};
        Shader::IR::Program vs_program{
            Shader::Maxwell::TranslateProgram(vs_inst_pool, vs_block_pool, vs_env, vs_cfg, host_info)
        };
        vs_loads = vs_program.info.loads;

        Shader::RuntimeInfo vs_rt{};
        vs_rt.previous_stage_stores.mask.set();
        vs_rt.generic_input_types.fill(Shader::AttributeType::Float);
        Shader::Backend::Bindings shared_bindings{};
        RecordStageDescriptors(0u, VK_SHADER_STAGE_VERTEX_BIT, vs_program.info,
                               shared_bindings.unified, ubo_slots, tex_slots);
        vs_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, vs_rt, vs_program, shared_bindings);

        MaxwellGraphicsEnv fs_env{Shader::Stage::Fragment, fs_sph, fs_words};
        Shader::ObjectPool<Shader::IR::Inst> fs_inst_pool;
        Shader::ObjectPool<Shader::IR::Block> fs_block_pool;
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> fs_flow_pool;
        Shader::Maxwell::Flow::CFG fs_cfg{fs_env, fs_flow_pool, fs_env.StartAddress()};
        Shader::IR::Program fs_program{
            Shader::Maxwell::TranslateProgram(fs_inst_pool, fs_block_pool, fs_env, fs_cfg, host_info)
        };

        Shader::RuntimeInfo fs_rt{};
        fs_rt.previous_stage_stores = vs_program.info.stores;
        fs_rt.generic_input_types.fill(Shader::AttributeType::Float);
        fs_rt.color_output_types.fill(Shader::AttributeType::Float);
        RecordStageDescriptors(4u, VK_SHADER_STAGE_FRAGMENT_BIT, fs_program.info,
                               shared_bindings.unified, ubo_slots, tex_slots);
        fs_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, fs_rt, fs_program, shared_bindings);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "[edenvk] Maxwell graphics shader recompile failed: %s\n", ex.what());
        return nullptr;
    }

    if (vs_spirv.empty() || fs_spirv.empty() || ubo_slots.size() > kMaxUboSlots) {
        return nullptr;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    CachedPipeline cached{};
    cached.vs_words = static_cast<uint32_t>(vs_spirv.size());
    cached.fs_words = static_cast<uint32_t>(fs_spirv.size());
    cached.ubo_slots = std::move(ubo_slots);
    cached.tex_slots = std::move(tex_slots);

    auto cleanup_cached = [&]() {
        if (cached.pipeline) vkDestroyPipeline(dev, cached.pipeline, nullptr);
        if (cached.desc_set && gpu->desc_pool) vkFreeDescriptorSets(dev, gpu->desc_pool, 1u, &cached.desc_set);
        if (cached.layout) vkDestroyPipelineLayout(dev, cached.layout, nullptr);
        if (cached.dsl) vkDestroyDescriptorSetLayout(dev, cached.dsl, nullptr);
        if (cached.vs_module) vkDestroyShaderModule(dev, cached.vs_module, nullptr);
        if (cached.fs_module) vkDestroyShaderModule(dev, cached.fs_module, nullptr);
    };

    VkShaderModuleCreateInfo vsm_ci{};
    vsm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsm_ci.codeSize = vs_spirv.size() * sizeof(uint32_t);
    vsm_ci.pCode = vs_spirv.data();
    if (vkCreateShaderModule(dev, &vsm_ci, nullptr, &cached.vs_module) != VK_SUCCESS) {
        cleanup_cached();
        return nullptr;
    }

    VkShaderModuleCreateInfo fsm_ci{};
    fsm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    fsm_ci.codeSize = fs_spirv.size() * sizeof(uint32_t);
    fsm_ci.pCode = fs_spirv.data();
    if (vkCreateShaderModule(dev, &fsm_ci, nullptr, &cached.fs_module) != VK_SUCCESS) {
        cleanup_cached();
        return nullptr;
    }

    if (!cached.ubo_slots.empty() || !cached.tex_slots.empty()) {
        std::vector<VkDescriptorSetLayoutBinding> layout_bindings;
        layout_bindings.reserve(cached.ubo_slots.size() + cached.tex_slots.size());
        for (const auto &slot : cached.ubo_slots) {
            VkDescriptorSetLayoutBinding b{};
            b.binding = slot.binding;
            b.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            b.descriptorCount = 1u;
            b.stageFlags = slot.vk_stage;
            layout_bindings.push_back(b);
        }
        for (const auto &slot : cached.tex_slots) {
            VkDescriptorSetLayoutBinding b{};
            b.binding = slot.binding;
            b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            b.descriptorCount = 1u;
            b.stageFlags = slot.vk_stage;
            layout_bindings.push_back(b);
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

    VkPipelineShaderStageCreateInfo stages_ci[2]{};
    stages_ci[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages_ci[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages_ci[0].module = cached.vs_module;
    stages_ci[0].pName = "main";
    stages_ci[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages_ci[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages_ci[1].module = cached.fs_module;
    stages_ci[1].pName = "main";

    VkVertexInputBindingDescription vib{};
    vib.binding = 0u;
    vib.stride = stride;
    vib.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::vector<VkVertexInputAttributeDescription> vattrs;
    uint32_t attr_offset = 0u;
    for (uint32_t loc = 0u; loc < 32u; loc++) {
        if (!vs_loads.Generic(loc)) {
            continue;
        }
        if (attr_offset + 16u > stride) {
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

    VkPipelineVertexInputStateCreateInfo vi_ci{};
    vi_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi_ci.vertexBindingDescriptionCount = vattrs.empty() ? 0u : 1u;
    vi_ci.pVertexBindingDescriptions = vattrs.empty() ? nullptr : &vib;
    vi_ci.vertexAttributeDescriptionCount = static_cast<uint32_t>(vattrs.size());
    vi_ci.pVertexAttributeDescriptions = vattrs.data();

    VkPipelineInputAssemblyStateCreateInfo ia_ci{};
    ia_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia_ci.topology = topology;

    VkViewport vp{};
    vp.x = 0.0f;
    vp.y = 0.0f;
    vp.width = static_cast<float>(gpu->target_w);
    vp.height = static_cast<float>(gpu->target_h);
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;

    VkRect2D scissor{};
    scissor.offset = {0, 0};
    scissor.extent = {gpu->target_w, gpu->target_h};

    VkPipelineViewportStateCreateInfo vp_ci{};
    vp_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp_ci.viewportCount = 1u;
    vp_ci.pViewports = &vp;
    vp_ci.scissorCount = 1u;
    vp_ci.pScissors = &scissor;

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
    ds_ci.depthTestEnable = gpu->depth_test_enable ? VK_TRUE : VK_FALSE;
    ds_ci.depthWriteEnable = gpu->depth_write_enable ? VK_TRUE : VK_FALSE;
    ds_ci.depthCompareOp = depth_op;

    VkPipelineColorBlendAttachmentState cb_att{};
    cb_att.blendEnable = gpu->blend_enable ? VK_TRUE : VK_FALSE;
    cb_att.srcColorBlendFactor = MapMaxwellBlendFactor(gpu->blend_color_src);
    cb_att.dstColorBlendFactor = MapMaxwellBlendFactor(gpu->blend_color_dst);
    cb_att.colorBlendOp = MapMaxwellBlendOp(gpu->blend_color_op);
    cb_att.srcAlphaBlendFactor = MapMaxwellBlendFactor(gpu->blend_alpha_src);
    cb_att.dstAlphaBlendFactor = MapMaxwellBlendFactor(gpu->blend_alpha_dst);
    cb_att.alphaBlendOp = MapMaxwellBlendOp(gpu->blend_alpha_op);
    cb_att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo cb_ci{};
    cb_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb_ci.attachmentCount = 1u;
    cb_ci.pAttachments = &cb_att;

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
    gp_ci.layout = cached.layout;
    gp_ci.renderPass = gpu->render_pass_clear;
    gp_ci.subpass = 0u;

    if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1u, &gp_ci, nullptr, &cached.pipeline) != VK_SUCCESS) {
        cleanup_cached();
        return nullptr;
    }

    if (cached.dsl) {
        VkDescriptorSetAllocateInfo ds_ai{};
        ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_ai.descriptorPool = gpu->desc_pool;
        ds_ai.descriptorSetCount = 1u;
        ds_ai.pSetLayouts = &cached.dsl;
        if (vkAllocateDescriptorSets(dev, &ds_ai, &cached.desc_set) != VK_SUCCESS) {
            cleanup_cached();
            return nullptr;
        }
    }

    auto [inserted, _] = gpu->pipeline_cache.emplace(key, std::move(cached));
    gpu->last_vs_spirv_words = inserted->second.vs_words;
    gpu->last_fs_spirv_words = inserted->second.fs_words;
    return &inserted->second;
}

static int ExecuteRenderPass(EdenVkMaxwellGpu *gpu, bool with_draw, bool indexed) {
    if (!gpu || !EnsureRenderTarget(gpu, gpu->rt_width, gpu->rt_height)) {
        return -1;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);

    const CachedPipeline *pipe = nullptr;
    VkIndexType vk_index_type = VK_INDEX_TYPE_UINT16;

    if (with_draw) {
        uint64_t vs_va = 0, fs_va = 0;
        bool has_vs = false, has_fs = false;
        for (const auto &st : gpu->stages) {
            if (!st.enabled) continue;
            if (gpu->shader_region > UINT64_MAX - st.offset) {
                return -1;
            }
            if (st.type == 1u) {
                vs_va = gpu->shader_region + st.offset;
                has_vs = true;
            } else if (st.type == 5u) {
                fs_va = gpu->shader_region + st.offset;
                has_fs = true;
            }
        }
        if (!has_vs || !has_fs || gpu->vb_stride == 0u) {
            return -1;
        }

        uint64_t max_vert_needed = 0;
        if (indexed) {
            if (gpu->index_count == 0u) {
                return -1;
            }
            size_t elem_sz = 0;
            if (gpu->index_format == 1u) {
                vk_index_type = VK_INDEX_TYPE_UINT16;
                elem_sz = 2u;
            } else if (gpu->index_format == 2u) {
                vk_index_type = VK_INDEX_TYPE_UINT32;
                elem_sz = 4u;
            } else {
                return -1;
            }
            const uint64_t total_idx = static_cast<uint64_t>(gpu->index_first) + gpu->index_count;
            const uint64_t need_ib = total_idx * elem_sz;
            const uint64_t ib_bytes = gpu->index_limit ? gpu->index_limit : need_ib;
            if (ib_bytes < need_ib || !RangeOk(gpu, gpu->index_addr, ib_bytes)) {
                return -1;
            }
            if (!EnsureHostVisibleBuffer(gpu, gpu->ib_buf, gpu->ib_alloc, gpu->ib_info, gpu->ib_cap,
                                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ib_bytes)) {
                return -1;
            }
            std::memcpy(gpu->ib_info.pMappedData, gpu->guest_base + gpu->index_addr, static_cast<size_t>(ib_bytes));
            vmaFlushAllocation(gpu->allocator, gpu->ib_alloc, 0, VK_WHOLE_SIZE);

            uint32_t max_idx = 0;
            for (uint64_t k = gpu->index_first; k < total_idx; k++) {
                uint32_t idx_val = 0;
                if (elem_sz == 2u) {
                    const uint16_t *p16 = static_cast<const uint16_t *>(gpu->ib_info.pMappedData);
                    idx_val = p16[k];
                } else {
                    const uint32_t *p32 = static_cast<const uint32_t *>(gpu->ib_info.pMappedData);
                    idx_val = p32[k];
                }
                if (idx_val > max_idx) {
                    max_idx = idx_val;
                }
            }
            max_vert_needed = static_cast<uint64_t>(max_idx) + 1ULL;
        } else {
            if (gpu->vertex_count == 0u) {
                return -1;
            }
            max_vert_needed = static_cast<uint64_t>(gpu->vertex_first) + gpu->vertex_count;
        }

        if (max_vert_needed == 0u || gpu->vb_stride > UINT64_MAX / max_vert_needed) {
            return -1;
        }
        const uint64_t need_vb = max_vert_needed * gpu->vb_stride;
        const VkDeviceSize vb_bytes = gpu->vb_limit ? gpu->vb_limit : need_vb;
        if (vb_bytes < need_vb || !RangeOk(gpu, gpu->vb_addr, vb_bytes)) {
            return -1;
        }
        if (!EnsureHostVisibleBuffer(gpu, gpu->vb_buf, gpu->vb_alloc, gpu->vb_info, gpu->vb_cap,
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb_bytes)) {
            return -1;
        }
        std::memcpy(gpu->vb_info.pMappedData, gpu->guest_base + gpu->vb_addr, static_cast<size_t>(vb_bytes));
        vmaFlushAllocation(gpu->allocator, gpu->vb_alloc, 0, VK_WHOLE_SIZE);

        pipe = GetOrCompileGraphicsPipeline(
            gpu, vs_va, fs_va, MapMaxwellTopology(gpu->draw_topology), gpu->vb_stride
        );
        if (!pipe) {
            return -1;
        }

        if (!pipe->ubo_slots.empty() || !pipe->tex_slots.empty()) {
            std::vector<VkDescriptorBufferInfo> buf_infos;
            std::vector<VkDescriptorImageInfo> img_infos;
            std::vector<VkWriteDescriptorSet> writes;
            buf_infos.reserve(pipe->ubo_slots.size());
            img_infos.reserve(pipe->tex_slots.size());
            writes.reserve(pipe->ubo_slots.size() + pipe->tex_slots.size());

            uint8_t *ubo_base = static_cast<uint8_t *>(gpu->ubo_info.pMappedData);
            for (size_t s = 0; s < pipe->ubo_slots.size(); s++) {
                const auto &slot = pipe->ubo_slots[s];
                uint8_t *dst_slice = ubo_base + s * static_cast<size_t>(kUboSlotSize);
                std::memset(dst_slice, 0, static_cast<size_t>(kUboSlotSize));
                if (slot.stage_idx < gpu->cbufs.size() && slot.cbuf_slot < gpu->cbufs[slot.stage_idx].size()) {
                    const auto &cb = gpu->cbufs[slot.stage_idx][slot.cbuf_slot];
                    if (cb.enabled && cb.addr != 0 && cb.size > 0) {
                        const uint64_t copy_sz = std::min<uint64_t>(cb.size, kUboSlotSize);
                        if (RangeOk(gpu, cb.addr, copy_sz)) {
                            std::memcpy(dst_slice, gpu->guest_base + cb.addr, static_cast<size_t>(copy_sz));
                        }
                    }
                }
                buf_infos.push_back({gpu->ubo_buf, static_cast<VkDeviceSize>(s) * kUboSlotSize, kUboSlotSize});
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe->desc_set;
                w.dstBinding = slot.binding;
                w.descriptorCount = 1u;
                w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                w.pBufferInfo = &buf_infos.back();
                writes.push_back(w);
            }
            if (!pipe->ubo_slots.empty()) {
                vmaFlushAllocation(gpu->allocator, gpu->ubo_alloc, 0, VK_WHOLE_SIZE);
            }

            /* Resolve & upload all textures before recording the draw command buffer */
            for (const auto &slot : pipe->tex_slots) {
                uint32_t raw_handle = 0u;
                if (slot.stage_idx < gpu->cbufs.size() && slot.cbuf_index < gpu->cbufs[slot.stage_idx].size()) {
                    const auto &cb = gpu->cbufs[slot.stage_idx][slot.cbuf_index];
                    if (cb.enabled && cb.addr != 0 && static_cast<uint64_t>(slot.cbuf_offset) + 4ULL <= cb.size &&
                        cb.addr <= UINT64_MAX - slot.cbuf_offset &&
                        RangeOk(gpu, cb.addr + slot.cbuf_offset, 4ULL)) {
                        std::memcpy(&raw_handle, gpu->guest_base + cb.addr + slot.cbuf_offset, 4u);
                    }
                }
                const uint32_t tic_idx = raw_handle & 0xFFFFFu;
                const uint32_t tsc_idx = (raw_handle >> 20) & 0xFFFu;
                const CachedTexture *tex = GetOrUploadTexture(gpu, tic_idx, tsc_idx);
                if (!tex) {
                    return -1;
                }
                img_infos.push_back({tex->sampler, tex->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe->desc_set;
                w.dstBinding = slot.binding;
                w.descriptorCount = 1u;
                w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                w.pImageInfo = &img_infos.back();
                writes.push_back(w);
            }
            vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
        }
    }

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

    std::array<VkClearValue, 2> clear_vals{};
    clear_vals[0].color.float32[0] = gpu->clear_color[0];
    clear_vals[0].color.float32[1] = gpu->clear_color[1];
    clear_vals[0].color.float32[2] = gpu->clear_color[2];
    clear_vals[0].color.float32[3] = gpu->clear_color[3];
    clear_vals[1].depthStencil.depth = gpu->clear_depth;
    clear_vals[1].depthStencil.stencil = 0u;

    const bool use_clear = !gpu->target_initialized || gpu->clear_pending;
    VkRenderPass rp = use_clear ? gpu->render_pass_clear : gpu->render_pass_load;

    VkRenderPassBeginInfo rp_bi{};
    rp_bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp_bi.renderPass = rp;
    rp_bi.framebuffer = gpu->framebuffer;
    rp_bi.renderArea.offset = {0, 0};
    rp_bi.renderArea.extent = {gpu->target_w, gpu->target_h};
    rp_bi.clearValueCount = static_cast<uint32_t>(clear_vals.size());
    rp_bi.pClearValues = clear_vals.data();

    vkCmdBeginRenderPass(gpu->cmd_buf, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);
    if (with_draw && pipe) {
        vkCmdBindPipeline(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe->pipeline);
        if (pipe->desc_set) {
            vkCmdBindDescriptorSets(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    pipe->layout, 0u, 1u, &pipe->desc_set, 0u, nullptr);
        }
        VkDeviceSize vb_off = 0;
        vkCmdBindVertexBuffers(gpu->cmd_buf, 0u, 1u, &gpu->vb_buf, &vb_off);
        if (indexed) {
            vkCmdBindIndexBuffer(gpu->cmd_buf, gpu->ib_buf, 0u, vk_index_type);
            vkCmdDrawIndexed(gpu->cmd_buf, gpu->index_count, 1u, gpu->index_first, 0, 0u);
        } else {
            vkCmdDraw(gpu->cmd_buf, gpu->vertex_count, 1u, gpu->vertex_first, 0u);
        }
    }
    vkCmdEndRenderPass(gpu->cmd_buf);

    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    copy.imageExtent = {gpu->target_w, gpu->target_h, 1u};
    vkCmdCopyImageToBuffer(
        gpu->cmd_buf,
        gpu->color_image,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        gpu->staging_buf,
        1u,
        &copy
    );

    VkBufferMemoryBarrier bmb{};
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bmb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = gpu->staging_buf;
    bmb.offset = 0;
    bmb.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(
        gpu->cmd_buf,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0u,
        0u,
        nullptr,
        1u,
        &bmb,
        0u,
        nullptr
    );

    if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) {
        return -1;
    }

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &gpu->cmd_buf;
    if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS ||
        vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return -1;
    }

    const size_t rt_bytes = static_cast<size_t>(gpu->target_w) * gpu->target_h * 4u;
    vmaInvalidateAllocation(gpu->allocator, gpu->staging_alloc, 0, VK_WHOLE_SIZE);
    gpu->last_frame_rgba.resize(rt_bytes);
    std::memcpy(gpu->last_frame_rgba.data(), gpu->staging_info.pMappedData, rt_bytes);
    if (gpu->rt_addr != 0 && RangeOk(gpu, gpu->rt_addr, rt_bytes)) {
        std::memcpy(gpu->guest_base + gpu->rt_addr, gpu->last_frame_rgba.data(), rt_bytes);
    }

    gpu->target_initialized = true;
    gpu->clear_pending = false;
    if (with_draw) {
        gpu->draw_count++;
    }
    return 0;
}

static int ApplyMaxwellMethod(EdenVkMaxwellGpu *gpu, uint32_t method, uint32_t value) {
    if (method >= 0x0800u && method < 0x0860u && ((method - 0x0800u) & 0xFu) <= 1u) {
        const uint32_t slot = (method - 0x0800u) >> 4;
        const uint32_t field = (method - 0x0800u) & 0xFu;
        if (slot < gpu->stages.size()) {
            if (field == 0u) {
                gpu->stages[slot].enabled = (value & 1u) != 0u;
                gpu->stages[slot].type = (value >> 4) & 0xFu;
            } else {
                gpu->stages[slot].offset = value;
            }
        }
        return 0;
    }

    switch (method) {
    case 0x0200u:
        gpu->rt_addr = (gpu->rt_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x0201u:
        gpu->rt_addr = (gpu->rt_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x0202u:
        gpu->rt_width = value;
        return 0;
    case 0x0203u:
        gpu->rt_height = value;
        return 0;
    case 0x0204u:
        gpu->rt_format = value;
        return 0;
    case 0x035Du:
        gpu->vertex_first = value;
        return 0;
    case 0x035Eu:
        gpu->vertex_count = value;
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
    case 0x048Cu:
        gpu->depth_test_enable = (value & 1u) != 0u;
        return 0;
    case 0x04B3u:
        gpu->depth_write_enable = (value & 1u) != 0u;
        return 0;
    case 0x04C3u:
        gpu->depth_func = value;
        return 0;
    case 0x04D7u:
        gpu->blend_enable = (value & 1u) != 0u;
        return 0;
    case 0x04DCu:
        gpu->blend_color_op = value;
        return 0;
    case 0x04DDu:
        gpu->blend_color_src = value;
        return 0;
    case 0x04DEu:
        gpu->blend_color_dst = value;
        return 0;
    case 0x04DFu:
        gpu->blend_alpha_op = value;
        return 0;
    case 0x04E0u:
        gpu->blend_alpha_src = value;
        return 0;
    case 0x04E2u:
        gpu->blend_alpha_dst = value;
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
    case 0x0582u:
        gpu->shader_region = (gpu->shader_region & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x0583u:
        gpu->shader_region = (gpu->shader_region & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x0585u:
        gpu->draw_topology = value;
        return 0;
    case 0x0586u:
        return ExecuteRenderPass(gpu, true, false);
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
        gpu->index_count = value;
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
    case 0x0674u:
        gpu->clear_pending = true;
        return 0;
    case 0x0700u:
        gpu->vb_stride = value;
        return 0;
    case 0x0701u:
        gpu->vb_addr = (gpu->vb_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x0702u:
        gpu->vb_addr = (gpu->vb_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x0703u:
        gpu->vb_limit = value;
        return 0;
    case 0x08E0u:
        gpu->cb_selector_size = value;
        return 0;
    case 0x08E1u:
        gpu->cb_selector_addr = (gpu->cb_selector_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32);
        return 0;
    case 0x08E2u:
        gpu->cb_selector_addr = (gpu->cb_selector_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value);
        return 0;
    case 0x0904u:
    case 0x0924u: {
        const uint32_t st = (method == 0x0904u) ? 0u : 4u;
        const uint32_t slot = (value >> 4) & 0x1Fu;
        if (slot < gpu->cbufs[st].size()) {
            gpu->cbufs[st][slot].enabled = (value & 1u) != 0u;
            gpu->cbufs[st][slot].addr = gpu->cb_selector_addr;
            gpu->cbufs[st][slot].size = gpu->cb_selector_size;
        }
        return 0;
    }
    default:
        return 0;
    }
}

static VkRenderPass CreateRenderPassVariant(VkDevice device, bool clear_attachments) {
    std::array<VkAttachmentDescription, 2> atts{};
    atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[0].loadOp = clear_attachments ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[0].initialLayout = clear_attachments ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    atts[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    atts[1].format = VK_FORMAT_D32_SFLOAT;
    atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[1].loadOp = clear_attachments ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[1].initialLayout = clear_attachments ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference color_ref{0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref{1u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1u;
    sub.pColorAttachments = &color_ref;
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
    gpu->vk_ctx = vk_ctx;
    gpu->guest_base = guest_base;
    gpu->guest_arena_size = guest_arena_size;
    gpu->range_ok = range_ok;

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

    gpu->render_pass_clear = CreateRenderPassVariant(device, true);
    gpu->render_pass_load = CreateRenderPassVariant(device, false);
    if (!gpu->render_pass_clear || !gpu->render_pass_load) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

    std::array<VkDescriptorPoolSize, 2> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 128u},
    }};
    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dp_ci.maxSets = 64u;
    dp_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dp_ci.pPoolSizes = pool_sizes.data();
    if (vkCreateDescriptorPool(device, &dp_ci, nullptr, &gpu->desc_pool) != VK_SUCCESS) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

    VkDeviceSize ubo_cap_unused = 0;
    if (!EnsureHostVisibleBuffer(gpu, gpu->ubo_buf, gpu->ubo_alloc, gpu->ubo_info, ubo_cap_unused,
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                 static_cast<VkDeviceSize>(kMaxUboSlots) * kUboSlotSize)) {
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
    if (gpu->vk_ctx && gpu->vk_ctx->device) {
        VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
        volkLoadDevice(dev);
        if (vkDeviceWaitIdle) {
            (void)vkDeviceWaitIdle(dev);
        }
        for (auto &[_, cached] : gpu->pipeline_cache) {
            if (cached.pipeline) vkDestroyPipeline(dev, cached.pipeline, nullptr);
            if (cached.desc_set && gpu->desc_pool) vkFreeDescriptorSets(dev, gpu->desc_pool, 1u, &cached.desc_set);
            if (cached.layout) vkDestroyPipelineLayout(dev, cached.layout, nullptr);
            if (cached.dsl) vkDestroyDescriptorSetLayout(dev, cached.dsl, nullptr);
            if (cached.vs_module) vkDestroyShaderModule(dev, cached.vs_module, nullptr);
            if (cached.fs_module) vkDestroyShaderModule(dev, cached.fs_module, nullptr);
        }
        gpu->pipeline_cache.clear();
        for (auto &[_, tex] : gpu->texture_cache) {
            DestroyCachedTexture(dev, gpu->allocator, tex);
        }
        gpu->texture_cache.clear();
        if (gpu->desc_pool) vkDestroyDescriptorPool(dev, gpu->desc_pool, nullptr);
        DestroyRenderTarget(gpu);
        if (gpu->vb_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, gpu->vb_buf, gpu->vb_alloc);
        if (gpu->ib_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, gpu->ib_buf, gpu->ib_alloc);
        if (gpu->ubo_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, gpu->ubo_buf, gpu->ubo_alloc);
        if (gpu->fence) vkDestroyFence(dev, gpu->fence, nullptr);
        if (gpu->cmd_pool) vkDestroyCommandPool(dev, gpu->cmd_pool, nullptr);
        if (gpu->render_pass_clear) vkDestroyRenderPass(dev, gpu->render_pass_clear, nullptr);
        if (gpu->render_pass_load) vkDestroyRenderPass(dev, gpu->render_pass_load, nullptr);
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
    const size_t word_count = cmd_size / sizeof(uint32_t);
    const uint32_t *words = static_cast<const uint32_t *>(cmd_buf);

    size_t i = 0;
    while (i < word_count) {
        const uint32_t hdr = words[i++];
        const uint32_t mode = hdr >> 29;
        const uint32_t arg = (hdr >> 16) & 0x1FFFu;
        const uint32_t method = hdr & 0x1FFFu;

        if (mode == 4u) {
            if (ApplyMaxwellMethod(gpu, method, arg) != 0) {
                return -1;
            }
        } else if (mode == 1u || mode == 3u || mode == 5u) {
            if (arg > word_count - i) {
                return -1;
            }
            for (uint32_t k = 0; k < arg; k++) {
                uint32_t m = method;
                if (mode == 1u) {
                    m = method + k;
                } else if (mode == 5u && k > 0u) {
                    m = method + 1u;
                }
                if (ApplyMaxwellMethod(gpu, m, words[i + k]) != 0) {
                    return -1;
                }
            }
            i += arg;
        } else if (mode == 0u) {
            if (arg > word_count - i) {
                return -1;
            }
            i += arg;
        } else {
            return -1;
        }
    }
    return 0;
}

static int BlitToSwapchain(EdenVkMaxwellGpu *gpu) {
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);
    VkSwapchainKHR swapchain = static_cast<VkSwapchainKHR>(gpu->vk_ctx->vk_swapchain);

    VkImage imgs[8]{};
    uint32_t img_cnt = gpu->vk_ctx->swapchain_image_count > 8u ? 8u : gpu->vk_ctx->swapchain_image_count;
    VkResult sir = vkGetSwapchainImagesKHR(dev, swapchain, &img_cnt, imgs);
    if ((sir != VK_SUCCESS && sir != VK_INCOMPLETE) || img_cnt == 0) {
        return -1;
    }

    VkSemaphore sem_avail = VK_NULL_HANDLE;
    VkSemaphore sem_done = VK_NULL_HANDLE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0u};
    if (vkCreateSemaphore(dev, &sci, nullptr, &sem_avail) != VK_SUCCESS ||
        vkCreateSemaphore(dev, &sci, nullptr, &sem_done) != VK_SUCCESS) {
        if (sem_done) vkDestroySemaphore(dev, sem_done, nullptr);
        if (sem_avail) vkDestroySemaphore(dev, sem_avail, nullptr);
        return -1;
    }

    int rc = -1;
    uint32_t idx = 0;
    do {
        VkResult ar = vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, sem_avail, VK_NULL_HANDLE, &idx);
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

        const int32_t sc_w = static_cast<int32_t>(gpu->vk_ctx->swapchain_width ? gpu->vk_ctx->swapchain_width : gpu->target_w);
        const int32_t sc_h = static_cast<int32_t>(gpu->vk_ctx->swapchain_height ? gpu->vk_ctx->swapchain_height : gpu->target_h);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.srcOffsets[1] = {static_cast<int32_t>(gpu->target_w), static_cast<int32_t>(gpu->target_h), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.dstOffsets[1] = {sc_w, sc_h, 1};
        vkCmdBlitImage(gpu->cmd_buf,
                       gpu->color_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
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
        if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) {
            (void)vkQueueWaitIdle(queue);
            break;
        }
        (void)vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX);
        (void)vkQueueWaitIdle(queue);
        rc = 0;
    } while (false);

    vkDestroySemaphore(dev, sem_done, nullptr);
    vkDestroySemaphore(dev, sem_avail, nullptr);
    return rc;
}

extern "C" int edenvk_maxwell_gpu_present(EdenVkMaxwellGpu *gpu, uint32_t swapchain_idx) {
    (void)swapchain_idx;
    if (!gpu) {
        return -1;
    }
    if (gpu->clear_pending) {
        if (ExecuteRenderPass(gpu, false, false) != 0) {
            return -1;
        }
    }
    if (gpu->vk_ctx->vk_swapchain != nullptr && gpu->target_initialized && gpu->color_image != VK_NULL_HANDLE) {
        return BlitToSwapchain(gpu);
    }
    return 0;
}

static bool PixelNear(const uint8_t *px, uint8_t er, uint8_t eg, uint8_t eb, uint8_t ea) {
    auto diff = [](uint8_t a, uint8_t b) { return a > b ? (a - b) : (b - a); };
    return diff(px[0], er) <= 3 && diff(px[1], eg) <= 3 && diff(px[2], eb) <= 3 && diff(px[3], ea) <= 3;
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
        pb_inc(0x0582u, 2u), 0u, 0u,
        pb_inc(0x0810u, 2u), 0x11u, 0x0000u,
        pb_inc(0x0850u, 2u), 0x51u, 0x1000u,
        pb_inc(0x0700u, 4u), 32u, 0u, 0x2000u, sizeof(verts),
        pb_imm(0x0585u, 4u),
        pb_inc(0x035Du, 2u), 0u, 3u,
        pb_imm(0x0586u, 0u),
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(vk_ctx, scratch.data(), kScratchSize, nullptr);
    if (!gpu) {
        return -1;
    }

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
        pb_imm(0x048Cu, 1u),
        pb_imm(0x04B3u, 1u),
        pb_imm(0x04C3u, 0x0201u),
        pb_inc(0x0582u, 2u), 0u, 0u,
        pb_inc(0x0810u, 2u), 0x11u, 0x0000u,
        pb_inc(0x0850u, 2u), 0x51u, 0x1000u,

        pb_inc(0x08E0u, 3u), 256u, 0u, 0x3000u,
        pb_imm(0x0924u, (1u << 4) | 1u),
        pb_inc(0x0700u, 4u), 16u, 0u, 0x2000u, sizeof(q_far),
        pb_imm(0x0585u, 4u),
        pb_inc(0x05F2u, 7u), 0u, 0x2400u, 0u, sizeof(u16_idx), 1u, 0u, 6u,

        pb_inc(0x08E0u, 3u), 256u, 0u, 0x3100u,
        pb_imm(0x0924u, (1u << 4) | 1u),
        pb_inc(0x0700u, 4u), 16u, 0u, 0x2100u, sizeof(q_near),
        pb_inc(0x05F2u, 7u), 0u, 0x2400u, 0u, sizeof(u16_idx), 1u, 0u, 6u,

        pb_inc(0x08E0u, 3u), 256u, 0u, 0x3200u,
        pb_imm(0x0924u, (1u << 4) | 1u),
        pb_inc(0x0700u, 4u), 16u, 0u, 0x2200u, sizeof(q_behind),
        pb_inc(0x05F2u, 7u), 0u, 0x2400u, 0u, sizeof(u16_idx), 1u, 0u, 6u,
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(vk_ctx, scratch.data(), kScratchSize, nullptr);
    if (!gpu) {
        return -1;
    }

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

        pb_imm(0x04D7u, 1u),
        pb_imm(0x04DCu, 1u),
        pb_imm(0x04DDu, 0x0302u), /* SRC_ALPHA */
        pb_imm(0x04DEu, 0x0303u), /* ONE_MINUS_SRC_ALPHA */
        pb_imm(0x04DFu, 1u),
        pb_imm(0x04E0u, 0x0302u),
        pb_imm(0x04E2u, 0x0303u),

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
        pb_inc(0x0700u, 4u), 32u, 0u, 0x2000u, sizeof(q_front),
        pb_imm(0x0585u, 4u),
        pb_inc(0x05F2u, 7u), 0u, 0x2400u, 0u, sizeof(idx_ccw), 1u, 0u, 6u,

        /* Draw 2: CW back-facing quad over top-left (must be culled) */
        pb_inc(0x0700u, 4u), 32u, 0u, 0x2100u, sizeof(q_culled),
        pb_inc(0x05F2u, 7u), 0u, 0x2420u, 0u, sizeof(idx_cw), 1u, 0u, 6u,
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(vk_ctx, scratch.data(), kScratchSize, nullptr);
    if (!gpu) {
        return -1;
    }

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
