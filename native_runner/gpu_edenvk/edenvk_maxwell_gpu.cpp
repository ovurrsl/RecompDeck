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

struct CachedPipeline {
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule vs_module = VK_NULL_HANDLE;
    VkShaderModule fs_module = VK_NULL_HANDLE;
    uint32_t vs_words = 0;
    uint32_t fs_words = 0;
};

struct ShaderStageState {
    bool enabled = false;
    uint32_t type = 0;
    uint32_t offset = 0;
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
    VkRenderPass render_pass = VK_NULL_HANDLE;

    /* Offscreen color target (RGBA8_UNORM) */
    uint32_t target_w = 0;
    uint32_t target_h = 0;
    VkImage color_image = VK_NULL_HANDLE;
    VmaAllocation color_alloc = VK_NULL_HANDLE;
    VkImageView color_view = VK_NULL_HANDLE;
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

    std::unordered_map<uint64_t, CachedPipeline> pipeline_cache;
    std::vector<uint8_t> last_frame_rgba;

    /* Maxwell 3D latched state */
    uint64_t rt_addr = 0;
    uint32_t rt_width = 0;
    uint32_t rt_height = 0;
    uint32_t rt_format = 0xC7u; /* RGBA8 */
    std::array<float, 4> clear_color{0.0f, 0.0f, 0.0f, 1.0f};
    bool clear_pending = false;

    uint64_t shader_region = 0;
    std::array<ShaderStageState, 6> stages{};

    uint32_t vb_stride = 0;
    uint64_t vb_addr = 0;
    uint32_t vb_limit = 0;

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
    if (gpu->range_ok) {
        return gpu->range_ok(addr, len);
    }
    if (addr > gpu->guest_arena_size || len > gpu->guest_arena_size - addr) {
        return false;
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
    if (gpu->staging_buf && gpu->allocator) {
        vmaDestroyBuffer(gpu->allocator, gpu->staging_buf, gpu->staging_alloc);
        gpu->staging_buf = VK_NULL_HANDLE;
        gpu->staging_alloc = VK_NULL_HANDLE;
        gpu->staging_info = {};
        gpu->staging_cap = 0;
    }
    gpu->target_w = 0;
    gpu->target_h = 0;
}

static bool EnsureRenderTarget(EdenVkMaxwellGpu *gpu, uint32_t width, uint32_t height) {
    if (!gpu || width == 0 || height == 0 || width > 4096u || height > 4096u) {
        return false;
    }
    if (gpu->target_w == width && gpu->target_h == height &&
        gpu->framebuffer && gpu->color_image && gpu->staging_buf) {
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

    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = gpu->render_pass;
    fbci.attachmentCount = 1u;
    fbci.pAttachments = &gpu->color_view;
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

static bool EnsureVertexBuffer(EdenVkMaxwellGpu *gpu, VkDeviceSize bytes_needed) {
    if (!gpu || bytes_needed == 0) {
        return false;
    }
    if (gpu->vb_buf && gpu->vb_cap >= bytes_needed) {
        return true;
    }
    if (gpu->vb_buf && gpu->allocator) {
        vkDeviceWaitIdle(static_cast<VkDevice>(gpu->vk_ctx->device));
        vmaDestroyBuffer(gpu->allocator, gpu->vb_buf, gpu->vb_alloc);
        gpu->vb_buf = VK_NULL_HANDLE;
        gpu->vb_alloc = VK_NULL_HANDLE;
        gpu->vb_info = {};
        gpu->vb_cap = 0;
    }

    VkDeviceSize alloc_sz = std::max<VkDeviceSize>(bytes_needed, 4096ULL);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = alloc_sz;
    bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo vaci{};
    vaci.usage = VMA_MEMORY_USAGE_AUTO;
    vaci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                 VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                 VMA_ALLOCATION_CREATE_MAPPED_BIT;
    vaci.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (vmaCreateBuffer(gpu->allocator, &bci, &vaci, &gpu->vb_buf, &gpu->vb_alloc, &gpu->vb_info) != VK_SUCCESS ||
        !gpu->vb_info.pMappedData) {
        return false;
    }
    gpu->vb_cap = alloc_sz;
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

    uint64_t key = 14695981039346656037ULL;
    key = HashMix64(key, gpu->guest_base + vs_va, static_cast<size_t>(vs_avail));
    key = HashMix64(key, gpu->guest_base + fs_va, static_cast<size_t>(fs_avail));
    uint32_t topo_u32 = static_cast<uint32_t>(topology);
    key = HashMix64(key, &topo_u32, sizeof(topo_u32));
    key = HashMix64(key, &stride, sizeof(stride));
    key = HashMix64(key, &gpu->target_w, sizeof(gpu->target_w));
    key = HashMix64(key, &gpu->target_h, sizeof(gpu->target_h));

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
        Shader::Backend::Bindings vs_bindings{};
        vs_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, vs_rt, vs_program, vs_bindings);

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
        Shader::Backend::Bindings fs_bindings{};
        fs_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, fs_rt, fs_program, fs_bindings);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "[edenvk] Maxwell graphics shader recompile failed: %s\n", ex.what());
        return nullptr;
    }

    if (vs_spirv.empty() || fs_spirv.empty()) {
        return nullptr;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    CachedPipeline cached{};
    cached.vs_words = static_cast<uint32_t>(vs_spirv.size());
    cached.fs_words = static_cast<uint32_t>(fs_spirv.size());

    auto cleanup_cached = [&]() {
        if (cached.pipeline) vkDestroyPipeline(dev, cached.pipeline, nullptr);
        if (cached.layout) vkDestroyPipelineLayout(dev, cached.layout, nullptr);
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

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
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
    rs_ci.cullMode = VK_CULL_MODE_NONE;
    rs_ci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs_ci.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms_ci{};
    ms_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms_ci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cb_att{};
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
    gp_ci.pColorBlendState = &cb_ci;
    gp_ci.layout = cached.layout;
    gp_ci.renderPass = gpu->render_pass;
    gp_ci.subpass = 0u;

    if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1u, &gp_ci, nullptr, &cached.pipeline) != VK_SUCCESS) {
        cleanup_cached();
        return nullptr;
    }

    auto [inserted, _] = gpu->pipeline_cache.emplace(key, cached);
    gpu->last_vs_spirv_words = cached.vs_words;
    gpu->last_fs_spirv_words = cached.fs_words;
    return &inserted->second;
}

static int ExecuteRenderPass(EdenVkMaxwellGpu *gpu, bool with_draw) {
    if (!gpu || !EnsureRenderTarget(gpu, gpu->rt_width, gpu->rt_height)) {
        return -1;
    }

    const CachedPipeline *pipe = nullptr;
    VkDeviceSize vb_bytes = 0;
    if (with_draw) {
        uint64_t vs_va = 0, fs_va = 0;
        bool has_vs = false, has_fs = false;
        for (const auto &st : gpu->stages) {
            if (!st.enabled) continue;
            if (st.type == 1u) {
                vs_va = gpu->shader_region + st.offset;
                has_vs = true;
            } else if (st.type == 5u) {
                fs_va = gpu->shader_region + st.offset;
                has_fs = true;
            }
        }
        if (!has_vs || !has_fs || gpu->vb_stride == 0u || gpu->vertex_count == 0u) {
            return -1;
        }
        const uint64_t total_verts = static_cast<uint64_t>(gpu->vertex_first) + gpu->vertex_count;
        vb_bytes = gpu->vb_limit ? gpu->vb_limit : (total_verts * gpu->vb_stride);
        if (vb_bytes < total_verts * gpu->vb_stride || !RangeOk(gpu, gpu->vb_addr, vb_bytes)) {
            return -1;
        }
        if (!EnsureVertexBuffer(gpu, vb_bytes)) {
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

    VkClearValue clear_val{};
    clear_val.color.float32[0] = gpu->clear_color[0];
    clear_val.color.float32[1] = gpu->clear_color[1];
    clear_val.color.float32[2] = gpu->clear_color[2];
    clear_val.color.float32[3] = gpu->clear_color[3];

    VkRenderPassBeginInfo rp_bi{};
    rp_bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp_bi.renderPass = gpu->render_pass;
    rp_bi.framebuffer = gpu->framebuffer;
    rp_bi.renderArea.offset = {0, 0};
    rp_bi.renderArea.extent = {gpu->target_w, gpu->target_h};
    rp_bi.clearValueCount = 1u;
    rp_bi.pClearValues = &clear_val;

    vkCmdBeginRenderPass(gpu->cmd_buf, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);
    if (with_draw && pipe) {
        vkCmdBindPipeline(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe->pipeline);
        VkDeviceSize vb_off = 0;
        vkCmdBindVertexBuffers(gpu->cmd_buf, 0u, 1u, &gpu->vb_buf, &vb_off);
        vkCmdDraw(gpu->cmd_buf, gpu->vertex_count, 1u, gpu->vertex_first, 0u);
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
        return ExecuteRenderPass(gpu, true);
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
    default:
        return 0;
    }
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

    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    VkAttachmentReference ref{};
    ref.attachment = 0u;
    ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1u;
    sub.pColorAttachments = &ref;

    VkSubpassDependency dep{};
    dep.srcSubpass = 0u;
    dep.dstSubpass = VK_SUBPASS_EXTERNAL;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

    VkRenderPassCreateInfo rp_ci{};
    rp_ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rp_ci.attachmentCount = 1u;
    rp_ci.pAttachments = &att;
    rp_ci.subpassCount = 1u;
    rp_ci.pSubpasses = &sub;
    rp_ci.dependencyCount = 1u;
    rp_ci.pDependencies = &dep;
    if (vkCreateRenderPass(device, &rp_ci, nullptr, &gpu->render_pass) != VK_SUCCESS) {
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
            if (cached.layout) vkDestroyPipelineLayout(dev, cached.layout, nullptr);
            if (cached.vs_module) vkDestroyShaderModule(dev, cached.vs_module, nullptr);
            if (cached.fs_module) vkDestroyShaderModule(dev, cached.fs_module, nullptr);
        }
        gpu->pipeline_cache.clear();
        DestroyRenderTarget(gpu);
        if (gpu->vb_buf && gpu->allocator) {
            vmaDestroyBuffer(gpu->allocator, gpu->vb_buf, gpu->vb_alloc);
        }
        if (gpu->fence) vkDestroyFence(dev, gpu->fence, nullptr);
        if (gpu->cmd_pool) vkDestroyCommandPool(dev, gpu->cmd_pool, nullptr);
        if (gpu->render_pass) vkDestroyRenderPass(dev, gpu->render_pass, nullptr);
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
            /* NOP / secondary subchannel ignored cleanly */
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

extern "C" int edenvk_maxwell_gpu_present(EdenVkMaxwellGpu *gpu, uint32_t swapchain_idx) {
    (void)swapchain_idx;
    if (!gpu) {
        return -1;
    }
    if (gpu->clear_pending) {
        return ExecuteRenderPass(gpu, false);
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

    /* VertexB SPH + SM50 instructions at 0x0000 */
    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(scratch.data() + 0x0000, &vs_sph, sizeof(vs_sph));

    const std::array<u64, 8> vs_words = {
        kMaxwellCtrlNoDep,
        EncodeAld128(0u, 0x80u), /* Generic0 (pos) -> R0..R3 */
        EncodeAld128(4u, 0x90u), /* Generic1 (col) -> R4..R7 */
        EncodeAst128(0x70u, 0u), /* Position <- R0..R3 */
        kMaxwellCtrlNoDep,
        EncodeAst128(0x80u, 4u), /* Generic0 <- R4..R7 */
        EncodeExitUnconditional(),
        0ULL,
    };
    std::memcpy(scratch.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    /* Fragment SPH + SM50 instructions at 0x1000 */
    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu; /* ScreenLinear x,y,z,w */
    std::memcpy(scratch.data() + 0x1000, &fs_sph, sizeof(fs_sph));

    const std::array<u64, 8> fs_words = {
        kMaxwellCtrlNoDep,
        EncodeIpa(0u, 32u), /* Generic0X -> R0 */
        EncodeIpa(1u, 33u), /* Generic0Y -> R1 */
        EncodeIpa(2u, 34u), /* Generic0Z -> R2 */
        kMaxwellCtrlNoDep,
        EncodeIpa(3u, 35u), /* Generic0W -> R3 */
        EncodeExitUnconditional(),
        0ULL,
    };
    std::memcpy(scratch.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    /* Vertex buffer at 0x2000: 3 vertices, stride 32 (vec4 pos, vec4 color) */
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
        pb_inc(0x0810u, 2u), 0x11u, 0x0000u, /* VertexB enable + off */
        pb_inc(0x0850u, 2u), 0x51u, 0x1000u, /* Fragment enable + off */
        pb_inc(0x0700u, 4u), 32u, 0u, 0x2000u, sizeof(verts),
        pb_imm(0x0585u, 4u), /* Triangles */
        pb_inc(0x035Du, 2u), 0u, 3u,
        pb_imm(0x0586u, 0u), /* Draw end */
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
