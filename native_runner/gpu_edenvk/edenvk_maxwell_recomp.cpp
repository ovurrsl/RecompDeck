// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "volk/volk.h"
#include "vk_mem_alloc.h"

#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"

#include "edenvk_maxwell_recomp.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <optional>
#include <span>
#include <vector>

namespace {

constexpr u64 kMaxwellCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;

constexpr u64 EncodeS2R(u32 dst, u32 sr) noexcept {
    return (0xF0C8ULL << 48) | kPredTrue | (u64(sr & 0xFFu) << 20) | u64(dst & 0xFFu);
}

constexpr u64 EncodeShlImm(u32 dst, u32 src, u32 imm) noexcept {
    return (0x3848ULL << 48) | kPredTrue | (u64(imm & 0x7FFFFu) << 20) |
           (u64(src & 0xFFu) << 8) | u64(dst & 0xFFu);
}

constexpr u64 EncodeLdc64(u32 dst, u32 src_reg, u32 index, u32 offset) noexcept {
    return (0xEF90ULL << 48) | (5ULL << 48) | (u64(index & 0x1Fu) << 36) | kPredTrue |
           (u64(offset & 0xFFFFu) << 20) | (u64(src_reg & 0xFFu) << 8) | u64(dst & 0xFFu);
}

constexpr u64 EncodeIaddReg(u32 dst, u32 src_a, u32 src_b) noexcept {
    return (0x5C10ULL << 48) | kPredTrue | (u64(src_b & 0xFFu) << 20) |
           (u64(src_a & 0xFFu) << 8) | u64(dst & 0xFFu);
}

constexpr u64 EncodeIadd32i(u32 dst, u32 src_a, u32 imm32) noexcept {
    return (0x1C00ULL << 48) | kPredTrue | (u64(imm32) << 20) |
           (u64(src_a & 0xFFu) << 8) | u64(dst & 0xFFu);
}

constexpr u64 EncodeLdgE32(u32 dst, u32 addr_reg) noexcept {
    return (0xEED0ULL << 48) | (4ULL << 48) | (1ULL << 45) | kPredTrue |
           (u64(addr_reg & 0xFFu) << 8) | u64(dst & 0xFFu);
}

constexpr u64 EncodeStgE32(u32 addr_reg, u32 data_reg) noexcept {
    return (0xEED8ULL << 48) | (4ULL << 48) | (1ULL << 45) | kPredTrue |
           (u64(addr_reg & 0xFFu) << 8) | u64(data_reg & 0xFFu);
}

constexpr u64 EncodeExitUnconditional() noexcept {
    return (0xE300ULL << 48) | kPredTrue | 15ULL; /* FlowTest::T == 15 */
}

class MaxwellComputeEnv final : public Shader::Environment {
public:
    explicit MaxwellComputeEnv(std::span<const u64> words) : code_{words} {
        stage = Shader::Stage::Compute;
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
        return 0;
    }

    [[nodiscard]] u32 TextureBoundBuffer() const override {
        return 0;
    }

    [[nodiscard]] u32 LocalMemorySize() const override {
        return 0;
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

} // namespace

extern "C" int edenvk_run_maxwell_recomp_selftest(EdenVkContext *vk_ctx) {
    if (!vk_ctx || !vk_ctx->instance || !vk_ctx->phys_dev || !vk_ctx->device || !vk_ctx->graphics_queue) {
        return -1;
    }

    /* Binary Maxwell SM50 compute shader:
         R0 = SR_CTAID.X
         R4 = R0 << 2
         R2:R3 = c[0][0x310] (64-bit SSBO base)
         R2 = R2 + R4
         R5 = *global32(R2:R3)
         R6 = R5 + R5
         R5 = R6 + R5
         R5 = R5 + 5   (= R5 * 3 + 5)
         *global32(R2:R3) = R5
         EXIT */
    constexpr u32 kRegZ = 255;
    constexpr u32 kSrCtaidX = 37;
    const std::array<u64, 16> maxwell_words = {
        kMaxwellCtrlNoDep,
        EncodeS2R(0, kSrCtaidX),
        EncodeShlImm(4, 0, 2),
        EncodeLdc64(2, kRegZ, 0, 0x310),

        kMaxwellCtrlNoDep,
        EncodeIaddReg(2, 2, 4),
        EncodeLdgE32(5, 2),
        EncodeIaddReg(6, 5, 5),

        kMaxwellCtrlNoDep,
        EncodeIaddReg(5, 6, 5),
        EncodeIadd32i(5, 5, 5),
        EncodeStgE32(2, 5),

        kMaxwellCtrlNoDep,
        EncodeExitUnconditional(),
        0ULL,
        0ULL,
    };

    std::vector<uint32_t> spirv;
    u32 ubo_count = 0;
    u32 ssbo_count = 0;
    try {
        MaxwellComputeEnv env{maxwell_words};
        Shader::ObjectPool<Shader::IR::Inst> inst_pool;
        Shader::ObjectPool<Shader::IR::Block> block_pool;
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool;

        Shader::Maxwell::Flow::CFG cfg{env, flow_pool, env.StartAddress()};
        Shader::HostTranslateInfo host_info{};
        host_info.min_ssbo_alignment = 16;
        host_info.ApplyDescriptorLimitPolicy();

        Shader::IR::Program program{Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg, host_info)};

        Shader::Profile profile{};
        profile.supported_spirv = 0x00010300u;
        profile.unified_descriptor_binding = true;
        profile.min_ssbo_alignment = 16;

        Shader::RuntimeInfo runtime_info{};
        Shader::Backend::Bindings bindings{};
        spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, program, bindings);

        ubo_count = static_cast<u32>(program.info.constant_buffer_descriptors.size());
        ssbo_count = static_cast<u32>(program.info.storage_buffers_descriptors.size());
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "[edenvk] Maxwell recompiler failed: %s\n", ex.what());
        return -1;
    }

    if (spirv.empty() || ssbo_count == 0u) {
        std::fprintf(stderr, "[edenvk] Unexpected Maxwell recompiler output (words=%zu, ssbo=%u)\n",
                     spirv.size(), ssbo_count);
        return -1;
    }

    VkInstance instance = static_cast<VkInstance>(vk_ctx->instance);
    VkPhysicalDevice phys_dev = static_cast<VkPhysicalDevice>(vk_ctx->phys_dev);
    VkDevice device = static_cast<VkDevice>(vk_ctx->device);
    VkQueue queue = static_cast<VkQueue>(vk_ctx->graphics_queue);

    volkLoadInstance(instance);
    volkLoadDevice(device);
    if (!vkGetInstanceProcAddr || !vkGetDeviceProcAddr) {
        return -1;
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

    VmaAllocator allocator = VK_NULL_HANDLE;
    if (vmaCreateAllocator(&alloc_ci, &allocator) != VK_SUCCESS || allocator == VK_NULL_HANDLE) {
        return -1;
    }

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VmaAllocation ubo_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo ubo_info{};
    VkBuffer ssbo_buf = VK_NULL_HANDLE;
    VmaAllocation ssbo_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo ssbo_info{};
    VkShaderModule shader_mod = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    int rc = -1;
    constexpr uint32_t kElemCount = 16u;
    constexpr VkDeviceSize kSsboSize = kElemCount * sizeof(uint32_t);
    constexpr VkDeviceSize kUboSize = 0x1000u;

    do {
        if (ubo_count > 0u) {
            VkBufferCreateInfo ubo_ci{};
            ubo_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            ubo_ci.size = kUboSize;
            ubo_ci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
            ubo_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo uvma{};
            uvma.usage = VMA_MEMORY_USAGE_AUTO;
            uvma.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                         VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                         VMA_ALLOCATION_CREATE_MAPPED_BIT;
            uvma.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            if (vmaCreateBuffer(allocator, &ubo_ci, &uvma, &ubo_buf, &ubo_alloc, &ubo_info) != VK_SUCCESS ||
                !ubo_info.pMappedData) {
                break;
            }
            std::memset(ubo_info.pMappedData, 0, static_cast<size_t>(kUboSize));
            vmaFlushAllocation(allocator, ubo_alloc, 0, VK_WHOLE_SIZE);
        }

        VkBufferCreateInfo buf_ci{};
        buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf_ci.size = kSsboSize;
        buf_ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo vma_ci{};
        vma_ci.usage = VMA_MEMORY_USAGE_AUTO;
        vma_ci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                       VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
                       VMA_ALLOCATION_CREATE_MAPPED_BIT;
        vma_ci.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        if (vmaCreateBuffer(allocator, &buf_ci, &vma_ci, &ssbo_buf, &ssbo_alloc, &ssbo_info) != VK_SUCCESS ||
            !ssbo_info.pMappedData) {
            break;
        }

        uint32_t *host_data = static_cast<uint32_t *>(ssbo_info.pMappedData);
        for (uint32_t i = 0; i < kElemCount; i++) {
            host_data[i] = i + 1u;
        }
        vmaFlushAllocation(allocator, ssbo_alloc, 0, VK_WHOLE_SIZE);

        VkShaderModuleCreateInfo sm_ci{};
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = spirv.size() * sizeof(uint32_t);
        sm_ci.pCode = spirv.data();
        if (vkCreateShaderModule(device, &sm_ci, nullptr, &shader_mod) != VK_SUCCESS) {
            break;
        }

        std::vector<VkDescriptorSetLayoutBinding> layout_bindings;
        u32 next_binding = 0u;
        for (u32 i = 0; i < ubo_count; i++) {
            VkDescriptorSetLayoutBinding b{};
            b.binding = next_binding++;
            b.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            b.descriptorCount = 1u;
            b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            layout_bindings.push_back(b);
        }
        const u32 first_ssbo_binding = next_binding;
        for (u32 i = 0; i < ssbo_count; i++) {
            VkDescriptorSetLayoutBinding b{};
            b.binding = next_binding++;
            b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b.descriptorCount = 1u;
            b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            layout_bindings.push_back(b);
        }

        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = static_cast<uint32_t>(layout_bindings.size());
        dsl_ci.pBindings = layout_bindings.data();
        if (vkCreateDescriptorSetLayout(device, &dsl_ci, nullptr, &dsl) != VK_SUCCESS) {
            break;
        }

        VkPipelineLayoutCreateInfo pl_ci{};
        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.setLayoutCount = 1u;
        pl_ci.pSetLayouts = &dsl;
        if (vkCreatePipelineLayout(device, &pl_ci, nullptr, &pipe_layout) != VK_SUCCESS) {
            break;
        }

        VkComputePipelineCreateInfo cp_ci{};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = shader_mod;
        cp_ci.stage.pName = "main";
        cp_ci.layout = pipe_layout;
        if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u, &cp_ci, nullptr, &pipeline) != VK_SUCCESS) {
            break;
        }

        std::vector<VkDescriptorPoolSize> pool_sizes;
        if (ubo_count > 0u) {
            pool_sizes.push_back({VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, ubo_count});
        }
        pool_sizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ssbo_count});

        VkDescriptorPoolCreateInfo dp_ci{};
        dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp_ci.maxSets = 1u;
        dp_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
        dp_ci.pPoolSizes = pool_sizes.data();
        if (vkCreateDescriptorPool(device, &dp_ci, nullptr, &desc_pool) != VK_SUCCESS) {
            break;
        }

        VkDescriptorSetAllocateInfo ds_ai{};
        ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_ai.descriptorPool = desc_pool;
        ds_ai.descriptorSetCount = 1u;
        ds_ai.pSetLayouts = &dsl;
        if (vkAllocateDescriptorSets(device, &ds_ai, &desc_set) != VK_SUCCESS) {
            break;
        }

        std::vector<VkWriteDescriptorSet> writes;
        VkDescriptorBufferInfo ubo_db{ubo_buf, 0u, kUboSize};
        VkDescriptorBufferInfo ssbo_db{ssbo_buf, 0u, kSsboSize};
        for (u32 i = 0; i < ubo_count; i++) {
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = desc_set;
            w.dstBinding = i;
            w.descriptorCount = 1u;
            w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            w.pBufferInfo = &ubo_db;
            writes.push_back(w);
        }
        for (u32 i = 0; i < ssbo_count; i++) {
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = desc_set;
            w.dstBinding = first_ssbo_binding + i;
            w.descriptorCount = 1u;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &ssbo_db;
            writes.push_back(w);
        }
        vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);

        VkCommandPoolCreateInfo cmdp_ci{};
        cmdp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cmdp_ci.queueFamilyIndex = vk_ctx->graphics_queue_family;
        if (vkCreateCommandPool(device, &cmdp_ci, nullptr, &cmd_pool) != VK_SUCCESS) {
            break;
        }

        VkCommandBufferAllocateInfo cmd_ai{};
        cmd_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmd_ai.commandPool = cmd_pool;
        cmd_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmd_ai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(device, &cmd_ai, &cmd_buf) != VK_SUCCESS) {
            break;
        }

        VkFenceCreateInfo fence_ci{};
        fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device, &fence_ci, nullptr, &fence) != VK_SUCCESS) {
            break;
        }

        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd_buf, &cbi) != VK_SUCCESS) {
            break;
        }

        vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0u, 1u, &desc_set, 0u, nullptr);
        vkCmdDispatch(cmd_buf, kElemCount, 1u, 1u);

        VkMemoryBarrier mem_bar{};
        mem_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mem_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mem_bar.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(
            cmd_buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0u,
            1u,
            &mem_bar,
            0u,
            nullptr,
            0u,
            nullptr
        );
        if (vkEndCommandBuffer(cmd_buf) != VK_SUCCESS) {
            break;
        }

        VkSubmitInfo sub_info{};
        sub_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub_info.commandBufferCount = 1u;
        sub_info.pCommandBuffers = &cmd_buf;
        if (vkQueueSubmit(queue, 1u, &sub_info, fence) != VK_SUCCESS) {
            break;
        }
        if (vkWaitForFences(device, 1u, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            break;
        }
        if (vkQueueWaitIdle(queue) != VK_SUCCESS) {
            break;
        }

        vmaInvalidateAllocation(allocator, ssbo_alloc, 0, VK_WHOLE_SIZE);
        bool all_ok = true;
        for (uint32_t i = 0; i < kElemCount; i++) {
            const uint32_t expected = (i + 1u) * 3u + 5u;
            if (host_data[i] != expected) {
                std::fprintf(stderr, "[edenvk] maxwell compute mismatch at %u: got %u expected %u\n",
                             i, host_data[i], expected);
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            std::printf("MAXWELL_SPIRV_RADV_OK words=%zu gpu=%s\n", spirv.size(), vk_ctx->gpu_name);
            rc = 0;
        }
    } while (false);

    if (fence) vkDestroyFence(device, fence, nullptr);
    if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
    if (desc_pool) vkDestroyDescriptorPool(device, desc_pool, nullptr);
    if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
    if (pipe_layout) vkDestroyPipelineLayout(device, pipe_layout, nullptr);
    if (dsl) vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    if (shader_mod) vkDestroyShaderModule(device, shader_mod, nullptr);
    if (ssbo_buf) vmaDestroyBuffer(allocator, ssbo_buf, ssbo_alloc);
    if (ubo_buf) vmaDestroyBuffer(allocator, ubo_buf, ubo_alloc);
    if (allocator) vmaDestroyAllocator(allocator);
    return rc;
}
