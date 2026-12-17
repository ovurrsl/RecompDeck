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
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace {

constexpr u64 kMaxwellCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;
constexpr u32 kMaxUboSlots = 32u;
constexpr u32 kMaxSsboSlots = 32u;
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
    for (size_t i = 0; i < len; i++) {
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
    uint32_t color_src = 1u;
    uint32_t color_dst = 0u;
    uint32_t alpha_op = 1u;
    uint32_t alpha_src = 1u;
    uint32_t alpha_dst = 0u;
};

struct VertexStreamState {
    bool enabled = false;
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
    bool written = false;
};

struct ScissorState {
    bool enable = false;
    uint32_t min_x = 0;
    uint32_t max_x = 0;
    uint32_t min_y = 0;
    uint32_t max_y = 0;
};

struct TicDecodedFormat {
    VkFormat vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    Shader::TexturePixelFormat shader_format = Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    uint32_t block_w = 1;
    uint32_t block_h = 1;
    uint32_t block_bytes = 4;
    bool is_integer = false;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
};

} // namespace

struct EdenVkMaxwellGpu {
    EdenVkContext *vk_ctx = nullptr;
    uint8_t *guest_base = nullptr;
    uint64_t guest_arena_size = 0;
    EdenVkGuestRangeOkFn range_ok = nullptr;
    EdenVkGmmuResolveFn gmmu_fn = nullptr;
    void *gmmu_user_data = nullptr;

    VmaAllocator allocator = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkRenderPass render_pass_clear = VK_NULL_HANDLE;
    VkRenderPass render_pass_load = VK_NULL_HANDLE;
    std::array<VkRenderPass, kMaxMrtCount> mrt_render_passes_clear{};
    std::array<VkRenderPass, kMaxMrtCount> mrt_render_passes_load{};
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> extra_desc_pools;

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

    /* Host-visible index buffer */
    VkBuffer ib_buf = VK_NULL_HANDLE;
    VmaAllocation ib_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo ib_info{};
    VkDeviceSize ib_cap = 0;

    /* Shared host-visible UBO scratch buffer (kMaxUboSlots * 64 KB) */
    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VmaAllocation ubo_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo ubo_info{};

    /* Upload texture for software/VI GraphicBuffer presentation fallback */
    VkImage present_upload_img = VK_NULL_HANDLE;
    VmaAllocation present_upload_alloc = VK_NULL_HANDLE;
    uint32_t present_upload_w = 0;
    uint32_t present_upload_h = 0;

    std::unordered_map<uint64_t, CachedPipeline> pipeline_cache;
    std::unordered_map<uint64_t, CachedTexture> texture_cache;
    std::vector<uint8_t> last_frame_rgba;
    uint64_t last_rendered_rt_addr = 0;
    uint64_t dma_generation = 0;

    /* Subchannel & Puller state */
    std::array<uint32_t, kMaxSubchannels> subchannels{
        0xB197u, 0xB1C0u, 0xA140u, 0x902Du, 0xB0B5u, 0u, 0u, 0u
    };
    uint64_t puller_sem_addr = 0;
    uint32_t puller_sem_seq = 0;
    std::array<uint32_t, 64> syncpoints{};

    /* InlineToMemory (0xA140) state */
    uint32_t i2m_line_len = 0;
    uint32_t i2m_line_cnt = 1;
    uint64_t i2m_dst_addr = 0;
    uint32_t i2m_dst_pitch = 0;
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

    /* Maxwell Macro Engine (MME) state */
    std::array<uint32_t, 8192> mme_instr_ram{};
    std::array<uint32_t, 256> mme_start_addrs{};
    uint32_t mme_instr_ptr = 0;
    uint32_t mme_start_ptr = 0;
    int32_t mme_active_macro = -1;
    std::vector<uint32_t> mme_pending_args;
    std::array<uint32_t, 0x1000> mme_shadow_regs{};

    /* Maxwell 3D latched state */
    std::array<RenderTargetDesc, kMaxMrtCount> rts{};
    uint32_t rt_control = 1u;
    uint64_t rt_addr = 0;
    uint32_t rt_width = 0;
    uint32_t rt_height = 0;
    uint32_t rt_format = 0xC7u; /* RGBA8 */
    std::array<float, 4> clear_color{0.0f, 0.0f, 0.0f, 1.0f};
    float clear_depth = 1.0f;
    bool clear_color_pending = false;
    bool clear_depth_pending = false;
    uint32_t clear_rt_index = 0;

    std::array<ViewportState, 16> viewports{};
    std::array<ScissorState, 16> scissors{};

    bool depth_test_enable = false;
    bool depth_write_enable = false;
    uint32_t depth_func = 1u; /* LESS */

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

    uint64_t shader_region = 0;
    std::array<ShaderStageState, 6> stages{};

    uint32_t cb_selector_size = 0;
    uint64_t cb_selector_addr = 0;
    std::array<std::array<CbufBinding, 18>, 5> cbufs{};

    std::array<VertexStreamState, kMaxVertexStreams> vbs{};
    std::array<uint32_t, kMaxVertexAttribs> vertex_attrib_format{};
    std::array<bool, kMaxVertexAttribs> vertex_attrib_written{};

    uint64_t index_addr = 0;
    uint64_t index_limit = 0;
    uint32_t index_format = 1u; /* U16 */
    uint32_t index_first = 0;
    uint32_t index_count = 0;

    uint32_t draw_topology = 4u; /* Triangles */
    bool draw_begin_active = false;
    bool draw_indexed_in_begin = false;
    uint32_t vertex_first = 0;
    uint32_t vertex_count = 0;

    uint32_t last_vs_spirv_words = 0;
    uint32_t last_fs_spirv_words = 0;
    uint64_t draw_count = 0;
};

namespace {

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
    const uint32_t x_src = (tic[0] >> 19) & 7u;
    const uint32_t z_src = (tic[0] >> 25) & 7u;
    const uint32_t header_version = (tic[2] >> 21) & 7u;
    const bool is_srgb = ((tic[4] >> 22) & 1u) != 0u;
    const bool is_bgra = (x_src == 3u && z_src == 1u);

    if (fmt == 0u && header_version == 0u) {
        return out;
    }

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
    case 0x08u: /* A8B8G8R8 */
        out.block_bytes = 4u;
        if (is_bgra) {
            out.vk_format = is_srgb ? VK_FORMAT_B8G8R8A8_SRGB : VK_FORMAT_B8G8R8A8_UNORM;
            out.shader_format = is_srgb ? Shader::TexturePixelFormat::B8G8R8A8_SRGB
                                        : Shader::TexturePixelFormat::B8G8R8A8_UNORM;
        } else if (r_type == 4u) {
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
    case 0x0Du: /* R8G8 */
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
    case 0x0Fu: /* R16 */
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
    case 0x14u: /* R32 */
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
    case 0x15u: /* B5G6R5 */
        out.block_bytes = 2u;
        out.vk_format = VK_FORMAT_R5G6B5_UNORM_PACK16;
        out.shader_format = Shader::TexturePixelFormat::R5G6B5_UNORM;
        return out;
    case 0x18u: /* R8 */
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
    case 0x20u: /* B10G11R11 */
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
    case 0x29u: /* BC6H_SFLOAT */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 16u;
        out.vk_format = VK_FORMAT_BC6H_SFLOAT_BLOCK;
        out.shader_format = Shader::TexturePixelFormat::BC6H_SFLOAT;
        return out;
    case 0x2Au: /* BC6H_UFLOAT */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 16u;
        out.vk_format = VK_FORMAT_BC6H_UFLOAT_BLOCK;
        out.shader_format = Shader::TexturePixelFormat::BC6H_UFLOAT;
        return out;
    case 0x2Bu: /* BC7 */
        out.block_w = 4u; out.block_h = 4u; out.block_bytes = 16u;
        out.vk_format = is_srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
        out.shader_format = is_srgb ? Shader::TexturePixelFormat::BC7_SRGB
                                    : Shader::TexturePixelFormat::BC7_UNORM;
        return out;
    case 0x2Fu: /* D24S8 */
        out.block_bytes = 4u;
        out.vk_format = VK_FORMAT_D24_UNORM_S8_UINT;
        out.shader_format = Shader::TexturePixelFormat::D24_UNORM_S8_UINT;
        out.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        return out;
    case 0x32u: /* D32_FLOAT */
        out.block_bytes = 4u;
        out.vk_format = VK_FORMAT_D32_SFLOAT;
        out.shader_format = Shader::TexturePixelFormat::D32_FLOAT;
        out.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        return out;
    case 0x33u: /* D16_UNORM */
        out.block_bytes = 2u;
        out.vk_format = VK_FORMAT_D16_UNORM;
        out.shader_format = Shader::TexturePixelFormat::D16_UNORM;
        out.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        return out;
    default:
        break;
    }

    if (fmt >= 0x40u && fmt <= 0x4Du) {
        struct AstcInfo {
            uint32_t bw;
            uint32_t bh;
            VkFormat unorm;
            VkFormat srgb;
            Shader::TexturePixelFormat sh_unorm;
            Shader::TexturePixelFormat sh_srgb;
        };
        static const AstcInfo astc_tbl[] = {
            {4, 4, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_ASTC_4x4_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_4X4_UNORM, Shader::TexturePixelFormat::ASTC_2D_4X4_SRGB},
            {5, 4, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, VK_FORMAT_ASTC_5x4_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_5X4_UNORM, Shader::TexturePixelFormat::ASTC_2D_5X4_SRGB},
            {5, 5, VK_FORMAT_ASTC_5x5_UNORM_BLOCK, VK_FORMAT_ASTC_5x5_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_5X5_UNORM, Shader::TexturePixelFormat::ASTC_2D_5X5_SRGB},
            {6, 5, VK_FORMAT_ASTC_6x5_UNORM_BLOCK, VK_FORMAT_ASTC_6x5_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_6X5_UNORM, Shader::TexturePixelFormat::ASTC_2D_6X5_SRGB},
            {6, 6, VK_FORMAT_ASTC_6x6_UNORM_BLOCK, VK_FORMAT_ASTC_6x6_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_6X6_UNORM, Shader::TexturePixelFormat::ASTC_2D_6X6_SRGB},
            {8, 5, VK_FORMAT_ASTC_8x5_UNORM_BLOCK, VK_FORMAT_ASTC_8x5_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_8X5_UNORM, Shader::TexturePixelFormat::ASTC_2D_8X5_SRGB},
            {8, 6, VK_FORMAT_ASTC_8x6_UNORM_BLOCK, VK_FORMAT_ASTC_8x6_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_8X6_UNORM, Shader::TexturePixelFormat::ASTC_2D_8X6_SRGB},
            {8, 8, VK_FORMAT_ASTC_8x8_UNORM_BLOCK, VK_FORMAT_ASTC_8x8_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_8X8_UNORM, Shader::TexturePixelFormat::ASTC_2D_8X8_SRGB},
            {10, 5, VK_FORMAT_ASTC_10x5_UNORM_BLOCK, VK_FORMAT_ASTC_10x5_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_10X5_UNORM, Shader::TexturePixelFormat::ASTC_2D_10X5_SRGB},
            {10, 6, VK_FORMAT_ASTC_10x6_UNORM_BLOCK, VK_FORMAT_ASTC_10x6_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_10X6_UNORM, Shader::TexturePixelFormat::ASTC_2D_10X6_SRGB},
            {10, 8, VK_FORMAT_ASTC_10x8_UNORM_BLOCK, VK_FORMAT_ASTC_10x8_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_10X8_UNORM, Shader::TexturePixelFormat::ASTC_2D_10X8_SRGB},
            {10, 10, VK_FORMAT_ASTC_10x10_UNORM_BLOCK, VK_FORMAT_ASTC_10x10_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_10X10_UNORM, Shader::TexturePixelFormat::ASTC_2D_10X10_SRGB},
            {12, 10, VK_FORMAT_ASTC_12x10_UNORM_BLOCK, VK_FORMAT_ASTC_12x10_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_12X10_UNORM, Shader::TexturePixelFormat::ASTC_2D_12X10_SRGB},
            {12, 12, VK_FORMAT_ASTC_12x12_UNORM_BLOCK, VK_FORMAT_ASTC_12x12_SRGB_BLOCK, Shader::TexturePixelFormat::ASTC_2D_12X12_UNORM, Shader::TexturePixelFormat::ASTC_2D_12X12_SRGB},
        };
        const auto &a = astc_tbl[fmt - 0x40u];
        out.block_w = a.bw;
        out.block_h = a.bh;
        out.block_bytes = 16u;
        out.vk_format = is_srgb ? a.srgb : a.unorm;
        out.shader_format = is_srgb ? a.sh_srgb : a.sh_unorm;
        return out;
    }

    return out;
}

Shader::TextureType DecodeTicTextureType(const uint32_t tic[8]) noexcept {
    const uint32_t header_version = (tic[2] >> 21) & 7u;
    if (header_version == 1u) {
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

class MaxwellGraphicsEnv final : public Shader::Environment {
public:
    MaxwellGraphicsEnv(const EdenVkMaxwellGpu *gpu_in,
                       uint32_t stage_idx_in,
                       Shader::Stage stage_in,
                       const Shader::ProgramHeader &sph_in,
                       std::span<const u64> code_words)
        : gpu_{gpu_in}, stage_idx_{stage_idx_in}, code_{code_words} {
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
    bool ReadTicEntry(u32 raw_handle, uint32_t out_tic[8]) const {
        if (!gpu_ || gpu_->tic_addr == 0) {
            return false;
        }
        const uint32_t tic_idx = raw_handle & 0xFFFFFu;
        if (gpu_->tic_limit != 0u && tic_idx >= gpu_->tic_limit) {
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
    std::span<const u64> code_;
};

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

void DestroyRenderTarget(EdenVkMaxwellGpu *gpu) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device) {
        return;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    if (gpu->framebuffer) {
        vkDestroyFramebuffer(dev, gpu->framebuffer, nullptr);
        gpu->framebuffer = VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < kMaxMrtCount; i++) {
        if (gpu->color_views[i]) {
            vkDestroyImageView(dev, gpu->color_views[i], nullptr);
            gpu->color_views[i] = VK_NULL_HANDLE;
        }
        if (gpu->color_images[i] && gpu->allocator) {
            vmaDestroyImage(gpu->allocator, gpu->color_images[i], gpu->color_allocs[i]);
            gpu->color_images[i] = VK_NULL_HANDLE;
            gpu->color_allocs[i] = VK_NULL_HANDLE;
        }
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
    gpu->target_mrt_count = 1;
    gpu->target_initialized = false;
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

VkRenderPass CreateRenderPassVariant(VkDevice device, uint32_t mrt_count, bool clear_attachments) {
    mrt_count = std::clamp(mrt_count, 1u, kMaxMrtCount);
    std::vector<VkAttachmentDescription> atts(mrt_count + 1u);
    std::vector<VkAttachmentReference> color_refs(mrt_count);

    for (uint32_t i = 0; i < mrt_count; i++) {
        atts[i].format = VK_FORMAT_R8G8B8A8_UNORM;
        atts[i].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[i].loadOp = clear_attachments ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[i].initialLayout = clear_attachments ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        atts[i].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        color_refs[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }

    atts[mrt_count].format = VK_FORMAT_D32_SFLOAT;
    atts[mrt_count].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[mrt_count].loadOp = clear_attachments ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[mrt_count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[mrt_count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[mrt_count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[mrt_count].initialLayout = clear_attachments ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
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

bool EnsureMrtRenderPasses(EdenVkMaxwellGpu *gpu, uint32_t mrt_count) {
    if (!gpu || !gpu->vk_ctx || !gpu->vk_ctx->device) return false;
    mrt_count = std::clamp(mrt_count, 1u, kMaxMrtCount);
    const uint32_t idx = mrt_count - 1u;
    if (gpu->mrt_render_passes_clear[idx] && gpu->mrt_render_passes_load[idx]) {
        return true;
    }
    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    if (!gpu->mrt_render_passes_clear[idx]) {
        gpu->mrt_render_passes_clear[idx] = CreateRenderPassVariant(dev, mrt_count, true);
    }
    if (!gpu->mrt_render_passes_load[idx]) {
        gpu->mrt_render_passes_load[idx] = CreateRenderPassVariant(dev, mrt_count, false);
    }
    return gpu->mrt_render_passes_clear[idx] != VK_NULL_HANDLE &&
           gpu->mrt_render_passes_load[idx] != VK_NULL_HANDLE;
}

bool EnsureRenderTarget(EdenVkMaxwellGpu *gpu, uint32_t width, uint32_t height, uint32_t mrt_count) {
    if (!gpu || width == 0 || height == 0 || width > 4096u || height > 4096u) {
        return false;
    }
    mrt_count = std::clamp(mrt_count, 1u, kMaxMrtCount);
    if (gpu->target_w == width && gpu->target_h == height && gpu->target_mrt_count == mrt_count &&
        gpu->framebuffer && gpu->color_images[0] && gpu->depth_image && gpu->staging_buf) {
        return true;
    }

    if (!EnsureMrtRenderPasses(gpu, mrt_count)) {
        return false;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    vkDeviceWaitIdle(dev);
    DestroyRenderTarget(gpu);

    VmaAllocationCreateInfo vaci{};
    vaci.usage = VMA_MEMORY_USAGE_AUTO;
    vaci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;

    std::vector<VkImageView> fb_atts;
    fb_atts.reserve(mrt_count + 1u);

    for (uint32_t i = 0; i < mrt_count; i++) {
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
        if (vmaCreateImage(gpu->allocator, &ici, &vaci, &gpu->color_images[i], &gpu->color_allocs[i], nullptr) != VK_SUCCESS) {
            DestroyRenderTarget(gpu);
            return false;
        }

        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = gpu->color_images[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        if (vkCreateImageView(dev, &ivci, nullptr, &gpu->color_views[i]) != VK_SUCCESS) {
            DestroyRenderTarget(gpu);
            return false;
        }
        fb_atts.push_back(gpu->color_views[i]);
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
    fb_atts.push_back(gpu->depth_view);

    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = gpu->mrt_render_passes_clear[mrt_count - 1u];
    fbci.attachmentCount = static_cast<uint32_t>(fb_atts.size());
    fbci.pAttachments = fb_atts.data();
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
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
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
    gpu->target_mrt_count = mrt_count;
    return true;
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

VkBlendFactor MapMaxwellBlendFactor(uint32_t val) noexcept {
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
    case 0x0308u:
    case 0x4308u:
        return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 0x8001u:
    case 0xC001u:
        return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 0x8002u:
    case 0xC002u:
        return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 0x8003u:
    case 0xC003u:
        return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 0x8004u:
    case 0xC004u:
        return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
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

VkFormat MapMaxwellVertexAttribFormat(uint32_t raw_attr) noexcept {
    const uint32_t size = (raw_attr >> 21) & 0x3Fu;
    const uint32_t type = (raw_attr >> 27) & 0x7u;
    const bool bgra = (raw_attr >> 31) != 0u;

    /* type: 1=SNORM, 2=UNORM, 3=SINT, 4=UINT, 5=SSCALED, 6=USCALED, 7=FLOAT */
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
    case 0x0Au: /* 8_8_8_8 */
        if (bgra && type == 2u) return VK_FORMAT_B8G8R8A8_UNORM;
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
    case 0x1Au: /* 8_8 */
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
        if (type == 1u) return VK_FORMAT_R8_SNORM;
        if (type == 3u) return VK_FORMAT_R8_SINT;
        if (type == 4u) return VK_FORMAT_R8_UINT;
        return VK_FORMAT_R8_UNORM;
    case 0x30u: /* 10_10_10_2 */
        return type == 1u ? VK_FORMAT_A2B10G10R10_SNORM_PACK32
                          : VK_FORMAT_A2B10G10R10_UNORM_PACK32;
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

const CachedTexture *GetOrUploadTexture(EdenVkMaxwellGpu *gpu, uint32_t tic_idx, uint32_t tsc_idx) {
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
    uint32_t tic[8]{};
    if (!CopyFromGpuVa(gpu, tic_va, tic, sizeof(tic))) {
        return nullptr;
    }

    const uint64_t tex_va = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | static_cast<uint64_t>(tic[1]);
    const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
    const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
    if (tex_va == 0 || width == 0 || height == 0 || width > 4096u || height > 4096u) {
        return nullptr;
    }

    TicDecodedFormat dfmt = DecodeTicFormat(tic);
    const uint32_t blocks_x = (width + dfmt.block_w - 1u) / dfmt.block_w;
    const uint32_t blocks_y = (height + dfmt.block_h - 1u) / dfmt.block_h;
    const uint64_t row_bytes = static_cast<uint64_t>(blocks_x) * dfmt.block_bytes;
    const uint64_t packed_bytes = static_cast<uint64_t>(blocks_y) * row_bytes;
    if (packed_bytes == 0 || packed_bytes > 128ULL * 1024ULL * 1024ULL) {
        return nullptr;
    }

    const uint32_t header_version = (tic[2] >> 21) & 7u;
    const bool is_block_linear = (header_version == 2u || header_version == 5u);
    const uint32_t block_height_log2 = (tic[3] >> 3) & 7u;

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
            return nullptr;
        }
        total_guest_bytes = static_cast<uint64_t>(blocks_y) * pitch;
    } else {
        const uint32_t block_h_gobs = 1u << std::min(block_height_log2, 5u);
        const uint32_t width_gobs = std::max(1u, static_cast<uint32_t>((row_bytes + 63ULL) / 64ULL));
        const uint32_t aligned_blocks_y = ((blocks_y + (8u * block_h_gobs - 1u)) / (8u * block_h_gobs)) * (8u * block_h_gobs);
        total_guest_bytes = static_cast<uint64_t>(width_gobs) * (aligned_blocks_y / 8u) * 512ULL;
        if (total_guest_bytes < packed_bytes) total_guest_bytes = packed_bytes;
    }

    uint32_t tsc[8]{};
    bool has_tsc = false;
    if (gpu->tsc_addr != 0) {
        if (gpu->tsc_limit != 0u && tsc_idx >= gpu->tsc_limit) {
            return nullptr;
        }
        const uint64_t tsc_off = static_cast<uint64_t>(tsc_idx) * 32ULL;
        if (gpu->tsc_addr > UINT64_MAX - tsc_off ||
            !CopyFromGpuVa(gpu, gpu->tsc_addr + tsc_off, tsc, sizeof(tsc))) {
            return nullptr;
        }
        has_tsc = true;
    }

    /* Fast O(1) texture cache key: TIC + TSC + dma_generation + 32-byte head/tail fingerprint */
    uint8_t sample_bytes[32]{};
    const uint64_t head_sz = std::min<uint64_t>(16ULL, total_guest_bytes);
    if (!CopyFromGpuVa(gpu, tex_va, sample_bytes, head_sz)) {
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
        if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0u) {
            dfmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
            dfmt.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            format_fallback_rgba = true;
        }
    }

    VkBuffer src_buf = VK_NULL_HANDLE;
    VmaAllocation src_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo src_info{};
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = format_fallback_rgba ? (static_cast<VkDeviceSize>(width) * height * 4ULL) : packed_bytes;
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
        return nullptr;
    }

    uint8_t *dst_px = static_cast<uint8_t *>(src_info.pMappedData);
    if (format_fallback_rgba) {
        std::memset(dst_px, 0xFF, static_cast<size_t>(width) * height * 4u);
    } else if (is_block_linear) {
        std::vector<uint8_t> raw_bl(static_cast<size_t>(total_guest_bytes), 0u);
        if (!CopyFromGpuVa(gpu, tex_va, raw_bl.data(), total_guest_bytes)) {
            vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
            return nullptr;
        }
        DeswizzleBlockLinear2D(raw_bl.data(), raw_bl.size(), dst_px,
                               blocks_x, blocks_y, dfmt.block_bytes, block_height_log2);
    } else if (pitch == row_bytes) {
        if (!CopyFromGpuVa(gpu, tex_va, dst_px, packed_bytes)) {
            vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
            return nullptr;
        }
    } else {
        for (uint32_t y = 0; y < blocks_y; y++) {
            if (!CopyFromGpuVa(gpu, tex_va + static_cast<uint64_t>(y) * pitch,
                               dst_px + static_cast<size_t>(y) * row_bytes, row_bytes)) {
                vmaDestroyBuffer(gpu->allocator, src_buf, src_alloc);
                return nullptr;
            }
        }
    }
    vmaFlushAllocation(gpu->allocator, src_alloc, 0, VK_WHOLE_SIZE);

    CachedTexture tex{};
    tex.width = width;
    tex.height = height;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = dfmt.vk_format;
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

        VkImageSubresourceRange rng{dfmt.aspect, 0u, 1u, 0u, 1u};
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
        reg.imageSubresource = {dfmt.aspect, 0u, 0u, 1u};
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
    ivci.format = dfmt.vk_format;
    ivci.subresourceRange = {dfmt.aspect, 0u, 1u, 0u, 1u};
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
            ubo_slots.push_back({b++, stage_idx, desc.index + c, vk_stage});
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

const CachedPipeline *GetOrCompileGraphicsPipeline(
    EdenVkMaxwellGpu *gpu,
    uint64_t vs_va,
    uint64_t fs_va,
    VkPrimitiveTopology topology,
    uint32_t mrt_count
) {
    const uint64_t vs_avail = ClampAvailableGpuBytes(gpu, vs_va, kMaxShaderScanBytes);
    const uint64_t fs_avail = ClampAvailableGpuBytes(gpu, fs_va, kMaxShaderScanBytes);
    if (vs_avail < sizeof(Shader::ProgramHeader) + 32ULL ||
        fs_avail < sizeof(Shader::ProgramHeader) + 32ULL) {
        std::fprintf(stderr, "[edenvk] unmapped shader VA vs=0x%llx fs=0x%llx\n",
                     static_cast<unsigned long long>(vs_va),
                     static_cast<unsigned long long>(fs_va));
        return nullptr;
    }

    std::vector<uint8_t> vs_raw(static_cast<size_t>(vs_avail), 0u);
    std::vector<uint8_t> fs_raw(static_cast<size_t>(fs_avail), 0u);
    if (!CopyFromGpuVa(gpu, vs_va, vs_raw.data(), vs_avail) ||
        !CopyFromGpuVa(gpu, fs_va, fs_raw.data(), fs_avail)) {
        return nullptr;
    }

    const VkCompareOp depth_op = MapMaxwellCompareOp(gpu->depth_func);
    const VkCullModeFlags cull_mode = MapMaxwellCullMode(gpu->cull_enable, gpu->cull_face);
    const VkFrontFace front_face = MapMaxwellFrontFace(gpu->front_face);

    uint64_t key = 14695981039346656037ULL;
    key = HashMix64(key, vs_raw.data(), std::min<size_t>(vs_raw.size(), 4096u));
    key = HashMix64(key, fs_raw.data(), std::min<size_t>(fs_raw.size(), 4096u));
    const uint64_t sz_words[2] = {vs_avail, fs_avail};
    key = HashMix64(key, sz_words, sizeof(sz_words));
    uint32_t state_words[12] = {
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
    };
    key = HashMix64(key, state_words, sizeof(state_words));
    key = HashMix64(key, gpu->blend_enable.data(), sizeof(gpu->blend_enable));
    key = HashMix64(key, gpu->rt_blend.data(), sizeof(gpu->rt_blend));
    for (uint32_t s = 0; s < kMaxVertexStreams; s++) {
        uint32_t sw[2] = {gpu->vbs[s].stride, gpu->vbs[s].divisor};
        key = HashMix64(key, sw, sizeof(sw));
    }
    key = HashMix64(key, gpu->vertex_attrib_format.data(), sizeof(gpu->vertex_attrib_format));
    key = HashMix64(key, gpu->vertex_attrib_written.data(), sizeof(gpu->vertex_attrib_written));

    auto it = gpu->pipeline_cache.find(key);
    if (it != gpu->pipeline_cache.end()) {
        gpu->last_vs_spirv_words = it->second.vs_words;
        gpu->last_fs_spirv_words = it->second.fs_words;
        return &it->second;
    }

    Shader::ProgramHeader vs_sph{};
    Shader::ProgramHeader fs_sph{};
    std::memcpy(&vs_sph, vs_raw.data(), sizeof(vs_sph));
    std::memcpy(&fs_sph, fs_raw.data(), sizeof(fs_sph));

    const size_t vs_word_count = (vs_raw.size() - sizeof(Shader::ProgramHeader)) / sizeof(u64);
    const size_t fs_word_count = (fs_raw.size() - sizeof(Shader::ProgramHeader)) / sizeof(u64);
    std::vector<u64> vs_words(vs_word_count);
    std::vector<u64> fs_words(fs_word_count);
    std::memcpy(vs_words.data(), vs_raw.data() + sizeof(Shader::ProgramHeader), vs_word_count * sizeof(u64));
    std::memcpy(fs_words.data(), fs_raw.data() + sizeof(Shader::ProgramHeader), fs_word_count * sizeof(u64));

    std::vector<uint32_t> vs_spirv;
    std::vector<uint32_t> fs_spirv;
    Shader::VaryingState vs_loads{};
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

        MaxwellGraphicsEnv vs_env{gpu, 0u, Shader::Stage::VertexB, vs_sph, vs_words};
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
                               shared_bindings.unified,
                               ubo_slots, ssbo_slots, texbuf_slots, imgbuf_slots, tex_slots, img_slots);
        vs_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, vs_rt, vs_program, shared_bindings);

        MaxwellGraphicsEnv fs_env{gpu, 4u, Shader::Stage::Fragment, fs_sph, fs_words};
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
                               shared_bindings.unified,
                               ubo_slots, ssbo_slots, texbuf_slots, imgbuf_slots, tex_slots, img_slots);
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
            VkVertexInputAttributeDescription vad{};
            vad.location = loc;
            vad.binding = stream_idx;
            vad.format = MapMaxwellVertexAttribFormat(raw_attr);
            vad.offset = offset;
            vattrs.push_back(vad);
            stream_used[stream_idx] = true;
        }
        for (uint32_t s = 0; s < kMaxVertexStreams; s++) {
            if (!stream_used[s]) continue;
            VkVertexInputBindingDescription vib{};
            vib.binding = s;
            vib.stride = gpu->vbs[s].stride;
            vib.inputRate = gpu->vbs[s].divisor > 0u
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
    ds_ci.depthTestEnable = gpu->depth_test_enable ? VK_TRUE : VK_FALSE;
    ds_ci.depthWriteEnable = gpu->depth_write_enable ? VK_TRUE : VK_FALSE;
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
        cb_atts[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                    VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }

    VkPipelineColorBlendStateCreateInfo cb_ci{};
    cb_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb_ci.attachmentCount = static_cast<uint32_t>(cb_atts.size());
    cb_ci.pAttachments = cb_atts.data();
    std::memcpy(cb_ci.blendConstants, gpu->blend_constants.data(), sizeof(cb_ci.blendConstants));

    if (!EnsureMrtRenderPasses(gpu, mrt_count)) {
        cleanup_cached();
        return nullptr;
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
    gp_ci.renderPass = gpu->mrt_render_passes_clear[mrt_count - 1u];
    gp_ci.subpass = 0u;

    if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1u, &gp_ci, nullptr, &cached.pipeline) != VK_SUCCESS) {
        cleanup_cached();
        return nullptr;
    }

    if (!AllocatePipelineDescriptorSet(gpu, cached)) {
        cleanup_cached();
        return nullptr;
    }

    auto [inserted, _] = gpu->pipeline_cache.emplace(key, std::move(cached));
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

int ExecuteRenderPass(EdenVkMaxwellGpu *gpu, bool with_draw, bool indexed) {
    const uint32_t mrt_count = ComputeActiveMrtCount(gpu);
    if (!gpu || !EnsureRenderTarget(gpu, gpu->rt_width, gpu->rt_height, mrt_count)) {
        return -1;
    }

    VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(gpu->vk_ctx->graphics_queue);

    const CachedPipeline *pipe = nullptr;
    VkIndexType vk_index_type = VK_INDEX_TYPE_UINT16;
    std::array<VkBuffer, kMaxVertexStreams> bound_vbs{};
    std::array<VkDeviceSize, kMaxVertexStreams> bound_vb_offsets{};
    uint32_t num_bound_vbs = 0;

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
        if (!has_vs || !has_fs) {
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
            if (ib_bytes < need_ib) {
                return -1;
            }
            if (!EnsureHostVisibleBuffer(gpu, gpu->ib_buf, gpu->ib_alloc, gpu->ib_info, gpu->ib_cap,
                                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ib_bytes)) {
                return -1;
            }
            if (!CopyFromGpuVa(gpu, gpu->index_addr, gpu->ib_info.pMappedData, ib_bytes)) {
                return -1;
            }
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

        /* Upload active vertex streams (0..15) into shared host-visible VB */
        uint64_t total_vb_bytes = 0;
        std::array<uint64_t, kMaxVertexStreams> stream_sizes{};
        std::array<uint64_t, kMaxVertexStreams> stream_offsets{};
        uint32_t active_streams = 0;
        for (uint32_t s = 0; s < kMaxVertexStreams; s++) {
            const auto &vs = gpu->vbs[s];
            if (vs.stride == 0u || vs.addr == 0u) {
                continue;
            }
            if (vs.stride > UINT64_MAX / max_vert_needed) {
                return -1;
            }
            const uint64_t need = max_vert_needed * vs.stride;
            uint64_t limit_sz = 0;
            if (vs.limit_addr >= vs.addr && vs.limit_addr != 0u) {
                limit_sz = vs.limit_addr - vs.addr + 1ULL;
            }
            uint64_t sbytes = limit_sz ? std::min<uint64_t>(limit_sz, std::max<uint64_t>(need, 4096ULL)) : need;
            if (sbytes < need) sbytes = need;
            const uint64_t aligned_off = (total_vb_bytes + 15ULL) & ~15ULL;
            stream_offsets[s] = aligned_off;
            stream_sizes[s] = sbytes;
            total_vb_bytes = aligned_off + sbytes;
            active_streams = s + 1u;
        }

        if (active_streams > 0u) {
            if (!EnsureHostVisibleBuffer(gpu, gpu->vb_buf, gpu->vb_alloc, gpu->vb_info, gpu->vb_cap,
                                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, total_vb_bytes)) {
                return -1;
            }
            uint8_t *vb_dst = static_cast<uint8_t *>(gpu->vb_info.pMappedData);
            for (uint32_t s = 0; s < active_streams; s++) {
                if (stream_sizes[s] == 0) continue;
                if (!CopyFromGpuVa(gpu, gpu->vbs[s].addr, vb_dst + stream_offsets[s], stream_sizes[s])) {
                    return -1;
                }
                bound_vbs[s] = gpu->vb_buf;
                bound_vb_offsets[s] = stream_offsets[s];
            }
            for (uint32_t s = 0; s < active_streams; s++) {
                if (!bound_vbs[s]) {
                    bound_vbs[s] = gpu->vb_buf;
                    bound_vb_offsets[s] = 0;
                }
            }
            num_bound_vbs = active_streams;
            vmaFlushAllocation(gpu->allocator, gpu->vb_alloc, 0, VK_WHOLE_SIZE);
        }

        pipe = GetOrCompileGraphicsPipeline(
            gpu, vs_va, fs_va, MapMaxwellTopology(gpu->draw_topology), mrt_count
        );
        if (!pipe) {
            return -1;
        }

        if (pipe->desc_set) {
            std::vector<VkDescriptorBufferInfo> buf_infos;
            std::vector<VkDescriptorImageInfo> img_infos;
            std::vector<VkBufferView> buf_views;
            std::vector<VkWriteDescriptorSet> writes;
            buf_infos.reserve(pipe->ubo_slots.size() + pipe->ssbo_slots.size());
            img_infos.reserve(pipe->tex_slots.size() * 4u + pipe->img_slots.size());
            buf_views.reserve(pipe->texbuf_slots.size() + pipe->imgbuf_slots.size());
            writes.reserve(pipe->ubo_slots.size() + pipe->ssbo_slots.size() +
                           pipe->texbuf_slots.size() + pipe->imgbuf_slots.size() +
                           pipe->tex_slots.size() + pipe->img_slots.size());

            uint8_t *ubo_base = static_cast<uint8_t *>(gpu->ubo_info.pMappedData);
            for (size_t s = 0; s < pipe->ubo_slots.size(); s++) {
                const auto &slot = pipe->ubo_slots[s];
                uint8_t *dst_slice = ubo_base + s * static_cast<size_t>(kUboSlotSize);
                std::memset(dst_slice, 0, static_cast<size_t>(kUboSlotSize));
                if (slot.stage_idx < gpu->cbufs.size() && slot.cbuf_slot < gpu->cbufs[slot.stage_idx].size()) {
                    const auto &cb = gpu->cbufs[slot.stage_idx][slot.cbuf_slot];
                    if (cb.enabled && cb.addr != 0 && cb.size > 0) {
                        const uint64_t copy_sz = std::min<uint64_t>(cb.size, kUboSlotSize);
                        (void)CopyFromGpuVa(gpu, cb.addr, dst_slice, copy_sz);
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

            /* Bind SSBO slots */
            if (!pipe->ssbo_slots.empty() && gpu->ssbo_buf && gpu->ssbo_info.pMappedData) {
                uint8_t *ssbo_base = static_cast<uint8_t *>(gpu->ssbo_info.pMappedData);
                for (size_t s = 0; s < pipe->ssbo_slots.size(); s++) {
                    const auto &slot = pipe->ssbo_slots[s];
                    const size_t slice_idx = s % kMaxSsboSlots;
                    uint8_t *dst_slice = ssbo_base + slice_idx * static_cast<size_t>(kSsboSlotSize);
                    std::memset(dst_slice, 0, static_cast<size_t>(kSsboSlotSize));
                    const uint64_t ssbo_va = ReadCbufU64(gpu, slot.stage_idx, slot.cbuf_index, slot.cbuf_offset);
                    uint32_t ssbo_sz = ReadCbufU32(gpu, slot.stage_idx, slot.cbuf_index, slot.cbuf_offset + 8u);
                    if (ssbo_va != 0u) {
                        const uint64_t avail = ClampAvailableGpuBytes(
                            gpu, ssbo_va, ssbo_sz ? std::min<uint64_t>(ssbo_sz, kSsboSlotSize) : kSsboSlotSize);
                        if (avail > 0u) {
                            (void)CopyFromGpuVa(gpu, ssbo_va, dst_slice, avail);
                        }
                    }
                    buf_infos.push_back({gpu->ssbo_buf, static_cast<VkDeviceSize>(slice_idx) * kSsboSlotSize, kSsboSlotSize});
                    VkWriteDescriptorSet w{};
                    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    w.dstSet = pipe->desc_set;
                    w.dstBinding = slot.binding;
                    w.descriptorCount = 1u;
                    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    w.pBufferInfo = &buf_infos.back();
                    writes.push_back(w);
                }
                vmaFlushAllocation(gpu->allocator, gpu->ssbo_alloc, 0, VK_WHOLE_SIZE);
            }

            /* Bind TexBuf & ImgBuf fallback views */
            for (const auto &slot : pipe->texbuf_slots) {
                for (uint32_t c = 0; c < slot.count; c++) {
                    buf_views.push_back(gpu->fallback_texbuf_view);
                }
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe->desc_set;
                w.dstBinding = slot.binding;
                w.descriptorCount = slot.count;
                w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
                w.pTexelBufferView = &buf_views[buf_views.size() - slot.count];
                writes.push_back(w);
            }
            for (const auto &slot : pipe->imgbuf_slots) {
                for (uint32_t c = 0; c < slot.count; c++) {
                    buf_views.push_back(gpu->fallback_texbuf_view);
                }
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe->desc_set;
                w.dstBinding = slot.binding;
                w.descriptorCount = slot.count;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                w.pTexelBufferView = &buf_views[buf_views.size() - slot.count];
                writes.push_back(w);
            }

            /* Resolve & upload all textures before recording the draw command buffer */
            for (const auto &slot : pipe->tex_slots) {
                const size_t first_img = img_infos.size();
                for (uint32_t c = 0; c < slot.count; c++) {
                    const uint32_t raw_handle = ReadCbufU32(gpu, slot.stage_idx, slot.cbuf_index,
                                                            slot.cbuf_offset + c * 4u);
                    const uint32_t tic_idx = raw_handle & 0xFFFFFu;
                    const uint32_t tsc_idx = (raw_handle >> 20) & 0xFFFu;
                    const CachedTexture *tex = GetOrUploadTexture(gpu, tic_idx, tsc_idx);
                    if (!tex) {
                        return -1;
                    }
                    img_infos.push_back({tex->sampler, tex->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
                }
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe->desc_set;
                w.dstBinding = slot.binding;
                w.descriptorCount = slot.count;
                w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                w.pImageInfo = &img_infos[first_img];
                writes.push_back(w);
            }

            for (const auto &slot : pipe->img_slots) {
                const size_t first_img = img_infos.size();
                for (uint32_t c = 0; c < slot.count; c++) {
                    img_infos.push_back({VK_NULL_HANDLE, gpu->fallback_storage_view, VK_IMAGE_LAYOUT_GENERAL});
                }
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe->desc_set;
                w.dstBinding = slot.binding;
                w.descriptorCount = slot.count;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w.pImageInfo = &img_infos[first_img];
                writes.push_back(w);
            }

            if (!writes.empty()) {
                vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
            }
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

    std::vector<VkClearValue> clear_vals(mrt_count + 1u);
    for (uint32_t i = 0; i < mrt_count; i++) {
        clear_vals[i].color.float32[0] = gpu->clear_color[0];
        clear_vals[i].color.float32[1] = gpu->clear_color[1];
        clear_vals[i].color.float32[2] = gpu->clear_color[2];
        clear_vals[i].color.float32[3] = gpu->clear_color[3];
    }
    clear_vals[mrt_count].depthStencil.depth = gpu->clear_depth;
    clear_vals[mrt_count].depthStencil.stencil = 0u;

    const bool first_pass = !gpu->target_initialized;
    const uint32_t rp_idx = mrt_count - 1u;
    VkRenderPass rp = first_pass ? gpu->mrt_render_passes_clear[rp_idx] : gpu->mrt_render_passes_load[rp_idx];

    VkRenderPassBeginInfo rp_bi{};
    rp_bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp_bi.renderPass = rp;
    rp_bi.framebuffer = gpu->framebuffer;
    rp_bi.renderArea.offset = {0, 0};
    rp_bi.renderArea.extent = {gpu->target_w, gpu->target_h};
    rp_bi.clearValueCount = static_cast<uint32_t>(clear_vals.size());
    rp_bi.pClearValues = clear_vals.data();

    vkCmdBeginRenderPass(gpu->cmd_buf, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);

    if (!first_pass && (gpu->clear_color_pending || gpu->clear_depth_pending)) {
        std::vector<VkClearAttachment> catts;
        if (gpu->clear_color_pending) {
            const uint32_t rt_i = std::min(gpu->clear_rt_index, mrt_count - 1u);
            VkClearAttachment ca{};
            ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            ca.colorAttachment = rt_i;
            ca.clearValue.color = clear_vals[0].color;
            catts.push_back(ca);
        }
        if (gpu->clear_depth_pending) {
            VkClearAttachment ca{};
            ca.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            ca.clearValue.depthStencil = clear_vals[mrt_count].depthStencil;
            catts.push_back(ca);
        }
        VkClearRect crect{};
        crect.rect = {{0, 0}, {gpu->target_w, gpu->target_h}};
        crect.baseArrayLayer = 0u;
        crect.layerCount = 1u;
        vkCmdClearAttachments(gpu->cmd_buf, static_cast<uint32_t>(catts.size()), catts.data(), 1u, &crect);
    }

    if (with_draw && pipe) {
        VkViewport vp{};
        if (gpu->viewports[0].written && gpu->viewports[0].scale_x != 0.0f && gpu->viewports[0].scale_y != 0.0f) {
            const auto &v = gpu->viewports[0];
            vp.x = v.translate_x - v.scale_x;
            vp.y = v.translate_y - v.scale_y;
            vp.width = 2.0f * v.scale_x;
            vp.height = 2.0f * v.scale_y;
            vp.minDepth = std::clamp(v.translate_z - std::fabs(v.scale_z), 0.0f, 1.0f);
            vp.maxDepth = std::clamp(v.translate_z + std::fabs(v.scale_z), 0.0f, 1.0f);
        } else {
            vp.x = 0.0f;
            vp.y = 0.0f;
            vp.width = static_cast<float>(gpu->target_w);
            vp.height = static_cast<float>(gpu->target_h);
            vp.minDepth = 0.0f;
            vp.maxDepth = 1.0f;
        }
        vkCmdSetViewport(gpu->cmd_buf, 0u, 1u, &vp);

        VkRect2D sc{};
        if (gpu->scissors[0].enable && gpu->scissors[0].max_x > gpu->scissors[0].min_x &&
            gpu->scissors[0].max_y > gpu->scissors[0].min_y) {
            const uint32_t sx = std::min(gpu->scissors[0].min_x, gpu->target_w);
            const uint32_t sy = std::min(gpu->scissors[0].min_y, gpu->target_h);
            const uint32_t ex = std::min(gpu->scissors[0].max_x, gpu->target_w);
            const uint32_t ey = std::min(gpu->scissors[0].max_y, gpu->target_h);
            sc.offset = {static_cast<int32_t>(sx), static_cast<int32_t>(sy)};
            sc.extent = {ex - sx, ey - sy};
        } else {
            sc.offset = {0, 0};
            sc.extent = {gpu->target_w, gpu->target_h};
        }
        vkCmdSetScissor(gpu->cmd_buf, 0u, 1u, &sc);

        vkCmdBindPipeline(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe->pipeline);
        if (pipe->desc_set) {
            vkCmdBindDescriptorSets(gpu->cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    pipe->layout, 0u, 1u, &pipe->desc_set, 0u, nullptr);
        }
        if (num_bound_vbs > 0u) {
            vkCmdBindVertexBuffers(gpu->cmd_buf, 0u, num_bound_vbs, bound_vbs.data(), bound_vb_offsets.data());
        }
        if (indexed) {
            vkCmdBindIndexBuffer(gpu->cmd_buf, gpu->ib_buf, 0u, vk_index_type);
            vkCmdDrawIndexed(gpu->cmd_buf, gpu->index_count, 1u, gpu->index_first, 0, 0u);
        } else {
            vkCmdDraw(gpu->cmd_buf, gpu->vertex_count, 1u, gpu->vertex_first, 0u);
        }
    }
    vkCmdEndRenderPass(gpu->cmd_buf);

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

    gpu->target_initialized = true;
    gpu->clear_color_pending = false;
    gpu->clear_depth_pending = false;
    gpu->last_rendered_rt_addr = gpu->rt_addr;
    if (with_draw) {
        gpu->draw_count++;
    }
    return 0;
}

int ReadbackRenderTargetToGuest(EdenVkMaxwellGpu *gpu) {
    if (!gpu || !gpu->target_initialized || !gpu->color_images[0] || !gpu->staging_buf) {
        return -1;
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
    gpu->last_frame_rgba.resize(rt_bytes);
    std::memcpy(gpu->last_frame_rgba.data(), gpu->staging_info.pMappedData, rt_bytes);
    if (gpu->rt_addr != 0) {
        (void)WriteToGpuVa(gpu, gpu->rt_addr, gpu->last_frame_rgba.data(), rt_bytes);
    }
    return 0;
}

int ApplyMaxwellMethod(EdenVkMaxwellGpu *gpu, uint32_t method, uint32_t value) {
    if (method < gpu->mme_shadow_regs.size()) {
        gpu->mme_shadow_regs[method] = value;
    }

    /* MRT descriptors: 0x0200..0x027F (8 targets x 16 methods) */
    if (method >= 0x0200u && method < 0x0280u) {
        const uint32_t rt_idx = (method - 0x0200u) >> 4;
        const uint32_t field = (method - 0x0200u) & 0xFu;
        if (rt_idx < kMaxMrtCount) {
            auto &rt = gpu->rts[rt_idx];
            switch (field) {
            case 0u: rt.addr = (rt.addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32); break;
            case 1u: rt.addr = (rt.addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value); break;
            case 2u: rt.width = value; break;
            case 3u: rt.height = value; break;
            case 4u: rt.format = value; break;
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
            }
        }
        return 0;
    }

    /* Viewports: 0x0280..0x02FF (16 viewports x 8 methods) */
    if (method >= 0x0280u && method < 0x0300u) {
        const uint32_t vp_idx = (method - 0x0280u) >> 3;
        const uint32_t field = (method - 0x0280u) & 7u;
        if (vp_idx < gpu->viewports.size() && field <= 5u) {
            float f = 0.0f;
            std::memcpy(&f, &value, sizeof(f));
            auto &vp = gpu->viewports[vp_idx];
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
        case 7u: rb.alpha_dst = value; break;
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
                gpu->stages[slot].enabled = (value & 1u) != 0u;
                gpu->stages[slot].type = (value >> 4) & 0xFu;
            } else {
                gpu->stages[slot].offset = value;
            }
        }
        return 0;
    }

    switch (method) {
    case 0x0260u:
    case 0x0261u:
    case 0x0262u:
    case 0x0263u: {
        float f = 0.0f;
        std::memcpy(&f, &value, sizeof(f));
        gpu->blend_constants[method - 0x0260u] = f;
        return 0;
    }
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
    case 0x0487u:
        gpu->rt_control = value;
        return 0;
    case 0x04B3u:
        gpu->depth_test_enable = (value & 1u) != 0u;
        return 0;
    case 0x04B9u:
        gpu->blend_per_target = (value & 1u) != 0u;
        return 0;
    case 0x04BAu:
        gpu->depth_write_enable = (value & 1u) != 0u;
        return 0;
    case 0x04C3u:
        gpu->depth_func = value;
        return 0;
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
    case 0x0585u: /* vertex_end_gl (draw.end) */
        if (gpu->draw_begin_active && !gpu->draw_indexed_in_begin && gpu->vertex_count > 0u) {
            gpu->draw_begin_active = false;
            return ExecuteRenderPass(gpu, true, false);
        }
        gpu->draw_begin_active = false;
        gpu->draw_indexed_in_begin = false;
        return 0;
    case 0x0586u: /* vertex_begin_gl (draw.begin with topology) */
        gpu->draw_topology = value & 0xFFFFu;
        gpu->draw_begin_active = true;
        gpu->draw_indexed_in_begin = false;
        return 0;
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
    case 0x0674u:
        if (value & 0x3Cu) gpu->clear_color_pending = true;
        if (value & 0x01u) gpu->clear_depth_pending = true;
        gpu->clear_rt_index = (value >> 6) & 0xFu;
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
    case 0x090Cu:
    case 0x0914u:
    case 0x091Cu:
    case 0x0924u: {
        const uint32_t st = (method - 0x0904u) >> 3;
        const uint32_t slot = (value >> 4) & 0x1Fu;
        if (st < gpu->cbufs.size() && slot < gpu->cbufs[st].size()) {
            gpu->cbufs[st][slot].enabled = (value & 1u) != 0u;
            gpu->cbufs[st][slot].addr = gpu->cb_selector_addr;
            gpu->cbufs[st][slot].size = gpu->cb_selector_size;
        }
        return 0;
    }
    case 0x0982u:
        gpu->tex_cbuf_index = value & 0x1Fu;
        return 0;
    default:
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
    case 11u: return ~(a & b);
    case 12u: return ~(a | b);
    default: return a;
    }
}

int ExecuteMmeMacro(EdenVkMaxwellGpu *gpu, uint32_t macro_id, const std::vector<uint32_t> &args) {
    if (!gpu || macro_id >= gpu->mme_start_addrs.size() || args.empty()) {
        return 0;
    }
    uint32_t pc = gpu->mme_start_addrs[macro_id];
    if (pc >= gpu->mme_instr_ram.size()) {
        return 0;
    }

    std::array<uint32_t, 8> regs{};
    regs[1] = args[0];
    size_t arg_idx = 1u;
    uint32_t mme_method = 0u;
    uint32_t mme_inc = 0u;

    auto fetch_arg = [&]() -> uint32_t {
        if (arg_idx < args.size()) {
            return args[arg_idx++];
        }
        return 0u;
    };

    auto set_method = [&](uint32_t val) {
        mme_method = val & 0xFFFu;
        mme_inc = (val >> 12) & 0x3Fu;
    };

    auto send_method = [&](uint32_t val) -> int {
        const uint32_t m = mme_method;
        mme_method = (mme_method + mme_inc) & 0xFFFu;
        return ApplyMaxwellMethod(gpu, m, val);
    };

    uint32_t next_pc = pc + 1u;
    bool exit_pending = false;
    bool skip_delay = false;

    for (uint32_t step = 0; step < 65536u && pc < gpu->mme_instr_ram.size(); step++) {
        const uint32_t insn = gpu->mme_instr_ram[pc];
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

        auto sext18 = [](uint32_t v) -> int32_t {
            v &= 0x3FFFFu;
            if (v & 0x20000u) v |= 0xFFFC0000u;
            return static_cast<int32_t>(v);
        };

        if (op == 7u) { /* Branch */
            const bool not_zero = ((insn >> 4) & 1u) != 0u;
            const bool no_delay = ((insn >> 5) & 1u) != 0u;
            const uint32_t cond = regs[src0];
            const bool taken = not_zero ? (cond != 0u) : (cond == 0u);
            if (taken) {
                const int32_t rel = sext18(insn >> 14);
                branch_target = static_cast<uint32_t>(static_cast<int32_t>(pc) + rel);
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
                result = static_cast<uint32_t>(static_cast<int32_t>(regs[src0]) + sext18(insn >> 14));
                break;
            case 2u: { /* ExtractInsert */
                const uint32_t src_bit = (insn >> 17) & 0x1Fu;
                const uint32_t dst_bit = (insn >> 22) & 0x1Fu;
                const uint32_t size = ((insn >> 27) & 0x1Fu) + 1u;
                const uint32_t mask = (size >= 32u) ? 0xFFFFFFFFu : ((1u << size) - 1u);
                const uint32_t extracted = (regs[src1] >> src_bit) & mask;
                result = (regs[src0] & ~(mask << dst_bit)) | (extracted << dst_bit);
                break;
            }
            case 3u: { /* ExtractShiftLeftImmediate */
                const uint32_t dst_bit = (insn >> 22) & 0x1Fu;
                const uint32_t size = ((insn >> 27) & 0x1Fu) + 1u;
                const uint32_t mask = (size >= 32u) ? 0xFFFFFFFFu : ((1u << size) - 1u);
                result = ((regs[src1] >> (regs[src0] & 0x1Fu)) & mask) << dst_bit;
                break;
            }
            case 4u: { /* ExtractShiftLeftRegister */
                const uint32_t src_bit = (insn >> 17) & 0x1Fu;
                const uint32_t size = ((insn >> 27) & 0x1Fu) + 1u;
                const uint32_t mask = (size >= 32u) ? 0xFFFFFFFFu : ((1u << size) - 1u);
                result = ((regs[src1] >> src_bit) & mask) << (regs[src0] & 0x1Fu);
                break;
            }
            case 5u: { /* Read Maxwell 3D register */
                const uint32_t reg_addr = static_cast<uint32_t>(static_cast<int32_t>(regs[src0]) + sext18(insn >> 14)) & 0xFFFu;
                result = gpu->mme_shadow_regs[reg_addr];
                break;
            }
            default:
                result = regs[src0];
                break;
            }

            switch (res_op) {
            case 0u: /* IgnoreAndFetch / store only */
                if (dst != 0u) regs[dst] = result;
                break;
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
                if (send_method(result) != 0) return -1;
                break;
            }
            case 4u: /* MoveAndSend */
                if (dst != 0u) regs[dst] = result;
                if (send_method(result) != 0) return -1;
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
                if (send_method(fetch_arg()) != 0) return -1;
                break;
            }
            case 7u: /* MoveAndSetMethodSend */
                if (dst != 0u) regs[dst] = result;
                set_method(result);
                if (send_method((result >> 12) & 0x3Fu) != 0) return -1;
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
    return 0;
}

int FlushPendingMme(EdenVkMaxwellGpu *gpu) {
    if (!gpu || gpu->mme_active_macro < 0) {
        return 0;
    }
    const uint32_t macro_id = static_cast<uint32_t>(gpu->mme_active_macro);
    std::vector<uint32_t> args = std::move(gpu->mme_pending_args);
    gpu->mme_active_macro = -1;
    gpu->mme_pending_args.clear();
    return ExecuteMmeMacro(gpu, macro_id, args);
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
        switch (method) {
        case 0x0060u: gpu->i2m_line_len = value; return 0;
        case 0x0061u: gpu->i2m_line_cnt = value ? value : 1u; return 0;
        case 0x0062u: gpu->i2m_dst_addr = (gpu->i2m_dst_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32); return 0;
        case 0x0063u: gpu->i2m_dst_addr = (gpu->i2m_dst_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value); return 0;
        case 0x0064u: gpu->i2m_dst_pitch = value; return 0;
        case 0x006Cu: gpu->i2m_cursor = 0u; return 0;
        case 0x006Du:
            if (gpu->i2m_dst_addr != 0u) {
                (void)WriteToGpuVa(gpu, gpu->i2m_dst_addr + gpu->i2m_cursor, &value, sizeof(value));
                gpu->i2m_cursor += 4u;
                gpu->dma_generation++;
            }
            return 0;
        default:
            return 0;
        }
    }

    /* Maxwell DMA Copy (0xB0B5) */
    if (cls == 0xB0B5u) {
        if (FlushPendingMme(gpu) != 0) return -1;
        switch (method) {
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
        case 0x00C0u: { /* LAUNCH_DMA */
            const bool is_pitch_src = ((value >> 7) & 1u) != 0u;
            const bool is_pitch_dst = ((value >> 8) & 1u) != 0u;
            const bool is_remap = ((value >> 10) & 1u) != 0u;
            if (is_pitch_src && is_pitch_dst && !is_remap &&
                gpu->dma_src_addr != 0u && gpu->dma_dst_addr != 0u && gpu->dma_line_len > 0u) {
                const uint32_t lines = gpu->dma_line_cnt ? gpu->dma_line_cnt : 1u;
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
            return 0;
        }
        default:
            return 0;
        }
    }

    /* Fermi 2D (0x902D) and Maxwell Compute (0xB1C0) */
    if (cls == 0x902Du || cls == 0xB1C0u) {
        if (FlushPendingMme(gpu) != 0) return -1;
        return 0;
    }

    /* Maxwell 3D (0xB197 / 0xB097 / 0xA097 / 0xB297) */
    if (method >= 0x0045u && method <= 0x0048u) {
        if (FlushPendingMme(gpu) != 0) return -1;
        switch (method) {
        case 0x0045u: gpu->mme_instr_ptr = value; break;
        case 0x0046u:
            if (gpu->mme_instr_ptr < gpu->mme_instr_ram.size()) {
                gpu->mme_instr_ram[gpu->mme_instr_ptr++] = value;
            }
            break;
        case 0x0047u: gpu->mme_start_ptr = value; break;
        case 0x0048u:
            if (gpu->mme_start_ptr < gpu->mme_start_addrs.size()) {
                gpu->mme_start_addrs[gpu->mme_start_ptr++] = value;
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
                if (ApplyPullerOrSubchannelMethod(gpu, subch, m, words[i + k]) != 0) {
                    return -1;
                }
            }
            i += arg;
        } else if (mode == 0u || mode == 2u) {
            /* IncreasingOld (0) and NonIncreasingOld (2) */
            const uint32_t count = (hdr >> 18) & 0x7FFu;
            const uint32_t method = (hdr >> 2) & 0x7FFu;
            const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(count, word_count - i));
            for (uint32_t k = 0; k < avail; k++) {
                const uint32_t m = (mode == 0u) ? (method + k) : method;
                if (ApplyPullerOrSubchannelMethod(gpu, subch, m, words[i + k]) != 0) {
                    return -1;
                }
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
        return -1;
    }

    int rc = -1;
    uint32_t idx = 0;
    do {
        VkSwapchainKHR swapchain = static_cast<VkSwapchainKHR>(gpu->vk_ctx->vk_swapchain);
        VkResult ar = vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, sem_avail, VK_NULL_HANDLE, &idx);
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
            ar = vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, sem_avail, VK_NULL_HANDLE, &idx);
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
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.srcOffsets[1] = {static_cast<int32_t>(src_w), static_cast<int32_t>(src_h), 1};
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
    return rc;
}

bool PixelNear(const uint8_t *px, uint8_t er, uint8_t eg, uint8_t eb, uint8_t ea) {
    auto diff = [](uint8_t a, uint8_t b) { return a > b ? (a - b) : (b - a); };
    return diff(px[0], er) <= 3 && diff(px[1], eg) <= 3 && diff(px[2], eb) <= 3 && diff(px[3], ea) <= 3;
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
    gpu->vk_ctx = vk_ctx;
    gpu->guest_base = guest_base;
    gpu->guest_arena_size = guest_arena_size;
    gpu->range_ok = range_ok;
    {
        std::lock_guard<std::mutex> lk(g_default_gmmu_mtx);
        gpu->gmmu_fn = g_default_gmmu_fn;
        gpu->gmmu_user_data = g_default_gmmu_user_data;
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

    gpu->render_pass_clear = CreateRenderPassVariant(device, 1u, true);
    gpu->render_pass_load = CreateRenderPassVariant(device, 1u, false);
    gpu->mrt_render_passes_clear[0] = gpu->render_pass_clear;
    gpu->mrt_render_passes_load[0] = gpu->render_pass_load;
    if (!gpu->render_pass_clear || !gpu->render_pass_load) {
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

    VkDeviceSize ubo_cap_unused = 0;
    if (!EnsureHostVisibleBuffer(gpu, gpu->ubo_buf, gpu->ubo_alloc, gpu->ubo_info, ubo_cap_unused,
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                 static_cast<VkDeviceSize>(kMaxUboSlots) * kUboSlotSize)) {
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

    if (!EnsureHostVisibleBuffer(gpu, gpu->ssbo_buf, gpu->ssbo_alloc, gpu->ssbo_info, gpu->ssbo_cap,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                                     VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
                                 static_cast<VkDeviceSize>(kMaxSsboSlots) * kSsboSlotSize)) {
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
        edenvk_maxwell_gpu_destroy(gpu);
        return nullptr;
    }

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
    if (gpu->vk_ctx && gpu->vk_ctx->device) {
        VkDevice dev = static_cast<VkDevice>(gpu->vk_ctx->device);
        volkLoadDevice(dev);
        if (vkDeviceWaitIdle) {
            (void)vkDeviceWaitIdle(dev);
        }
        for (auto &[_, cached] : gpu->pipeline_cache) {
            if (cached.pipeline) vkDestroyPipeline(dev, cached.pipeline, nullptr);
            if (cached.desc_set && cached.desc_pool) vkFreeDescriptorSets(dev, cached.desc_pool, 1u, &cached.desc_set);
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
        if (gpu->fallback_texbuf_view) vkDestroyBufferView(dev, gpu->fallback_texbuf_view, nullptr);
        if (gpu->ssbo_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, gpu->ssbo_buf, gpu->ssbo_alloc);
        if (gpu->vb_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, gpu->vb_buf, gpu->vb_alloc);
        if (gpu->ib_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, gpu->ib_buf, gpu->ib_alloc);
        if (gpu->ubo_buf && gpu->allocator) vmaDestroyBuffer(gpu->allocator, gpu->ubo_buf, gpu->ubo_alloc);
        if (gpu->fence) vkDestroyFence(dev, gpu->fence, nullptr);
        if (gpu->cmd_pool) vkDestroyCommandPool(dev, gpu->cmd_pool, nullptr);
        for (uint32_t i = 0; i < kMaxMrtCount; i++) {
            if (gpu->mrt_render_passes_clear[i]) vkDestroyRenderPass(dev, gpu->mrt_render_passes_clear[i], nullptr);
            if (gpu->mrt_render_passes_load[i]) vkDestroyRenderPass(dev, gpu->mrt_render_passes_load[i], nullptr);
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
    const size_t word_count = cmd_size / sizeof(uint32_t);
    const uint32_t *words = static_cast<const uint32_t *>(cmd_buf);
    if (ExecutePushbufferWords(gpu, words, word_count) != 0) {
        return -1;
    }
    if (gpu->vk_ctx && gpu->vk_ctx->vk_swapchain == nullptr &&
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
    for (size_t e = 0; e < entry_count; e++) {
        const uint64_t hdr = entries[e];
        const uint64_t gpu_va = hdr & 0xFFFFFFFFFCULL;
        const uint32_t word_count = static_cast<uint32_t>((hdr >> 42) & 0x1FFFFFULL);
        if (word_count == 0u || gpu_va == 0u) {
            continue;
        }
        const uint64_t byte_len = static_cast<uint64_t>(word_count) * sizeof(uint32_t);
        std::vector<uint32_t> pb(word_count);
        if (!CopyFromGpuVa(gpu, gpu_va, pb.data(), byte_len)) {
            return -1;
        }
        if (ExecutePushbufferWords(gpu, pb.data(), word_count) != 0) {
            return -1;
        }
    }
    if (gpu->vk_ctx && gpu->vk_ctx->vk_swapchain == nullptr &&
        gpu->target_initialized && gpu->rt_addr != 0) {
        return ReadbackRenderTargetToGuest(gpu);
    }
    return 0;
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
    if (gpu->clear_color_pending || gpu->clear_depth_pending) {
        if (ExecuteRenderPass(gpu, false, false) != 0) {
            return -1;
        }
    }
    if (gpu->vk_ctx->vk_swapchain == nullptr) {
        if (gpu->target_initialized && gpu->rt_addr != 0) {
            return ReadbackRenderTargetToGuest(gpu);
        }
        return 0;
    }

    if (gpu->target_initialized && gpu->color_images[0] != VK_NULL_HANDLE &&
        (buf_gpu_va == 0ULL || buf_gpu_va == gpu->last_rendered_rt_addr || buf_gpu_va == gpu->rt_addr)) {
        return BlitImageToSwapchain(gpu, gpu->color_images[0], gpu->target_w, gpu->target_h);
    }

    /* Fallback: software-rendered GraphicBuffer in guest memory -> upload & blit */
    if (buf_gpu_va != 0ULL && width > 0u && height > 0u && width <= 4096u && height <= 4096u) {
        const uint32_t row_px = stride ? stride : width;
        const uint64_t row_bytes = static_cast<uint64_t>(width) * 4ULL;
        const uint64_t src_pitch = static_cast<uint64_t>(row_px) * 4ULL;
        const uint64_t packed_bytes = static_cast<uint64_t>(height) * row_bytes;
        if (src_pitch < row_bytes) return -1;

        if (!EnsureHostVisibleBuffer(gpu, gpu->staging_buf, gpu->staging_alloc, gpu->staging_info,
                                     gpu->staging_cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     packed_bytes)) {
            return -1;
        }
        uint8_t *dst = static_cast<uint8_t *>(gpu->staging_info.pMappedData);
        for (uint32_t y = 0; y < height; y++) {
            if (!CopyFromGpuVa(gpu, buf_gpu_va + static_cast<uint64_t>(y) * src_pitch,
                               dst + static_cast<size_t>(y) * row_bytes, row_bytes)) {
                return -1;
            }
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
                return -1;
            }
            gpu->present_upload_w = width;
            gpu->present_upload_h = height;
        }

        if (vkResetFences(dev, 1u, &gpu->fence) != VK_SUCCESS ||
            vkResetCommandPool(dev, gpu->cmd_pool, 0u) != VK_SUCCESS) {
            return -1;
        }
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                     VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        if (vkBeginCommandBuffer(gpu->cmd_buf, &cbi) != VK_SUCCESS) return -1;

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
        if (vkEndCommandBuffer(gpu->cmd_buf) != VK_SUCCESS) return -1;

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &gpu->cmd_buf, 0u, nullptr};
        if (vkQueueSubmit(queue, 1u, &si, gpu->fence) != VK_SUCCESS ||
            vkWaitForFences(dev, 1u, &gpu->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            return -1;
        }
        return BlitImageToSwapchain(gpu, gpu->present_upload_img, width, height);
    }

    if (gpu->target_initialized && gpu->color_images[0] != VK_NULL_HANDLE) {
        return BlitImageToSwapchain(gpu, gpu->color_images[0], gpu->target_w, gpu->target_h);
    }
    return 0;
}

extern "C" int edenvk_maxwell_gpu_present(EdenVkMaxwellGpu *gpu, uint32_t swapchain_idx) {
    (void)swapchain_idx;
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
        pb_inc(0x0582u, 2u), 0u, 0u,
        pb_inc(0x0810u, 2u), 0x11u, 0x0000u,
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
