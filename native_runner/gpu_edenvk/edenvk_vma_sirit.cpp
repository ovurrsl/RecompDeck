// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "volk/volk.h"

#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include "vk_mem_alloc.h"

#include <sirit/sirit.h>
#include "edenvk_vma_sirit.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

std::vector<uint32_t> build_double_plus_one_compute_spirv() {
    using namespace Sirit;

    Module m(0x00010300u); /* SPIR-V 1.3 (StorageBuffer storage class) */
    m.AddCapability(spv::Capability::Shader);
    m.SetMemoryModel(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);

    const Id void_ty = m.TypeVoid();
    const Id u32_ty = m.TypeUInt(32);
    const Id v3u32_ty = m.TypeVector(u32_ty, 3);
    const Id fn_void_ty = m.TypeFunction(void_ty);

    const Id runtime_arr_ty = m.TypeRuntimeArray(u32_ty);
    m.Decorate(runtime_arr_ty, spv::Decoration::ArrayStride, 4u);

    const Id buf_struct_ty = m.TypeStruct(runtime_arr_ty);
    m.Decorate(buf_struct_ty, spv::Decoration::Block);
    m.MemberDecorate(buf_struct_ty, 0u, spv::Decoration::Offset, 0u);

    const Id ptr_ssbo_struct = m.TypePointer(spv::StorageClass::StorageBuffer, buf_struct_ty);
    const Id ssbo_var = m.AddGlobalVariable(ptr_ssbo_struct, spv::StorageClass::StorageBuffer);
    m.Decorate(ssbo_var, spv::Decoration::DescriptorSet, 0u);
    m.Decorate(ssbo_var, spv::Decoration::Binding, 0u);

    const Id ptr_ssbo_u32 = m.TypePointer(spv::StorageClass::StorageBuffer, u32_ty);
    const Id ptr_in_v3u32 = m.TypePointer(spv::StorageClass::Input, v3u32_ty);
    const Id gid_var = m.AddGlobalVariable(ptr_in_v3u32, spv::StorageClass::Input);
    m.Decorate(gid_var, spv::Decoration::BuiltIn, spv::BuiltIn::GlobalInvocationId);

    const Id zero = m.Constant(u32_ty, 0u);
    const Id one = m.Constant(u32_ty, 1u);
    const Id two = m.Constant(u32_ty, 2u);

    const Id main_fn = m.OpFunction(void_ty, spv::FunctionControlMask::MaskNone, fn_void_ty);
    m.AddLabel();
    const Id gid_vec = m.OpLoad(v3u32_ty, gid_var);
    const Id gid_x = m.OpCompositeExtract(u32_ty, gid_vec, 0u);
    const Id elem_ptr = m.OpAccessChain(ptr_ssbo_u32, ssbo_var, zero, gid_x);
    const Id cur_val = m.OpLoad(u32_ty, elem_ptr);
    const Id scaled = m.OpIMul(u32_ty, cur_val, two);
    const Id next_val = m.OpIAdd(u32_ty, scaled, one);
    m.OpStore(elem_ptr, next_val);
    m.OpReturn();
    m.OpFunctionEnd();

    m.AddEntryPoint(spv::ExecutionModel::GLCompute, main_fn, "main", gid_var);
    m.AddExecutionMode(main_fn, spv::ExecutionMode::LocalSize, 1u, 1u, 1u);
    return m.Assemble();
}

} // namespace

extern "C" int edenvk_run_vma_sirit_compute_selftest(EdenVkContext *vk_ctx) {
    if (!vk_ctx || !vk_ctx->instance || !vk_ctx->phys_dev || !vk_ctx->device || !vk_ctx->graphics_queue) {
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

    VmaAllocator allocator = VK_NULL_HANDLE;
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
    constexpr VkDeviceSize kBufSize = kElemCount * sizeof(uint32_t);

    VmaVulkanFunctions vma_funcs{};
    vma_funcs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vma_funcs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo alloc_ci{};
    alloc_ci.vulkanApiVersion = VK_API_VERSION_1_2;
    alloc_ci.physicalDevice = phys_dev;
    alloc_ci.device = device;
    alloc_ci.instance = instance;
    alloc_ci.pVulkanFunctions = &vma_funcs;
    if (vmaCreateAllocator(&alloc_ci, &allocator) != VK_SUCCESS || allocator == VK_NULL_HANDLE) {
        return -1;
    }

    do {
        VkBufferCreateInfo buf_ci{};
        buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf_ci.size = kBufSize;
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

        const std::vector<uint32_t> spirv = build_double_plus_one_compute_spirv();
        if (spirv.empty()) {
            break;
        }

        VkShaderModuleCreateInfo sm_ci{};
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = spirv.size() * sizeof(uint32_t);
        sm_ci.pCode = spirv.data();
        if (vkCreateShaderModule(device, &sm_ci, nullptr, &shader_mod) != VK_SUCCESS) {
            break;
        }

        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0u;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binding.descriptorCount = 1u;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = 1u;
        dsl_ci.pBindings = &binding;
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

        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = 1u;

        VkDescriptorPoolCreateInfo dp_ci{};
        dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp_ci.maxSets = 1u;
        dp_ci.poolSizeCount = 1u;
        dp_ci.pPoolSizes = &pool_size;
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

        VkDescriptorBufferInfo db_info{};
        db_info.buffer = ssbo_buf;
        db_info.offset = 0u;
        db_info.range = kBufSize;

        VkWriteDescriptorSet write_ds{};
        write_ds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write_ds.dstSet = desc_set;
        write_ds.dstBinding = 0u;
        write_ds.descriptorCount = 1u;
        write_ds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write_ds.pBufferInfo = &db_info;
        vkUpdateDescriptorSets(device, 1u, &write_ds, 0u, nullptr);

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
            const uint32_t expected = (i + 1u) * 2u + 1u;
            if (host_data[i] != expected) {
                std::fprintf(stderr, "[edenvk] compute mismatch at %u: got %u expected %u\n",
                             i, host_data[i], expected);
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            std::printf("VMA_SIRIT_COMPUTE_OK gpu=%s\n", vk_ctx->gpu_name);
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
    if (allocator) vmaDestroyAllocator(allocator);
    return rc;
}
