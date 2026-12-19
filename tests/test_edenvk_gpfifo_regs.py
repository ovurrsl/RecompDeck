# SPDX-License-Identifier: MIT
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_DIR = REPO_ROOT / "native_runner"
GPU_DIR = RUNNER_DIR / "gpu_edenvk"


class TestEdenVkGpfifoAndMaxwellRegs(unittest.TestCase):
    def test_static_c_and_cpp_invariants(self) -> None:
        h_text = (GPU_DIR / "gpu_edenvk.h").read_text(encoding="utf-8")
        c_text = (GPU_DIR / "gpu_edenvk.c").read_text(encoding="utf-8")
        mgpu_h = (GPU_DIR / "edenvk_maxwell_gpu.h").read_text(encoding="utf-8")
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")

        for sym in (
            "edenvk_recreate_swapchain",
            "edenvk_poll_events",
            "edenvk_get_gamepad_state",
        ):
            self.assertIn(sym, h_text)
            self.assertIn(sym, c_text)

        for vk_wsi in (
            "vkGetPhysicalDeviceSurfaceSupportKHR",
            "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
            "vkGetPhysicalDeviceSurfaceFormatsKHR",
            "VK_ERROR_OUT_OF_DATE_KHR",
            "VK_SUBOPTIMAL_KHR",
        ):
            self.assertIn(vk_wsi, c_text)

        for sdl_fix in (
            "edenvk_ensure_sdl_syms",
            "edenvk_clamp_stick_i32",
            "(1ULL << 8)",
            "(1ULL << 9)",
        ):
            self.assertIn(sdl_fix, c_text)

        for gpu_api in (
            "edenvk_set_gmmu_resolver",
            "edenvk_maxwell_gpu_submit_gpfifo",
            "edenvk_maxwell_gpu_present_buffer",
            "edenvk_maxwell_gpu_set_present_crop",
        ):
            self.assertIn(gpu_api, mgpu_h)
            self.assertIn(gpu_api, mgpu_cpp)

        for req_sym in (
            "0x06C0u",
            "0x06C3u",
            "0x00B2u",
            "0x08E3u",
            "0x08E4u",
            "0x050Eu",
            "0x050Du",
            "0x0620u",
            "0x04EBu",
            "0x04C7u",
            "ApplyUploadMethod",
            "0x035Fu",
            "0x03F8u",
            "rt_cache",
            "GetOrCreateFallbackWhiteTexture",
            "BuildPassthroughFragmentSpirv",
            "ExecuteDmaCopyLaunch",
            "ExecuteFermi2DBlit",
            "0xB1C0u",
            "MapTicSwizzle",
            "0x048Du",
            "sampler_binding_via_header",
            "case 6u: rb.alpha_dst = value;",
            "MapMaxwellRtFormat",
            "TransitionRtDepthLayout",
            "swizzled_proxies",
            "bool depth_only = false",
            "rt_cache.size() >= 512u",
            "vkCreatePipelineCache",
            "vkDestroyPipelineCache",
            "compute_tsc_addr",
            "compute_tic_addr",
            "compute_tex_cb_index",
            "VK_FORMAT_B10G11R11_UFLOAT_PACK32",
            "edenvk_test_compute_qmd_upload_preserves_tex_cache",
            "MapMaxwellCompareToShader",
            "EvaluateRenderEnable",
            "0x056Eu",
            "0x04BBu",
            "0x064Bu",
            "0x043Eu",
            "0x0554u",
            "0x0651u",
            "shadow_ram_control",
            "0x0049u",
            "InitMaxwellDefaultRegs",
            "0x054Eu",
            "depth_target_enable",
            "compute_code_addr",
            "comp_dbg#",
            "IsTracked3dTraceFrame",
            "f0 + 240ULL",
            "frame3d_perf#",
            "first_3d_present",
            "FlushPendingDraws",
            "draw_cmd_buf",
            "batch_desc_pool",
            "batch_rp_open",
            "VK_ERROR_OUT_OF_POOL_MEMORY",
            "frame_ns_pipe",
            "frame_ns_vb",
            "frame_ns_ubo",
            "frame_ns_tex",
            "frame_ns_sub",
            "gpfifo_fail#",
            "had_copy_fail",
            "pipe_exc stage=%s",
            "MapMaxwellDepthFormat",
            "VK_FORMAT_D16_UNORM",
            "VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT",
            "VK_IMAGE_VIEW_TYPE_CUBE",
            "VK_IMAGE_VIEW_TYPE_2D_ARRAY",
            "proxy.alloc != VK_NULL_HANDLE",
            "bound_slot_mask",
            "tic_is_depth",
            "ConfigureSamplerLodFromTsc",
            "tic_max_mip",
            "tic_res_min_mip",
            "gpu->clear_rt_index < mrt_count",
            "ttype != Shader::TextureType::Color3D",
            "used_vb_stream_mask",
            "batch_vb_cache",
            "batch_ib_cache",
            "batch_ubo_cache",
            "batch_static_tex_cache",
            "batch_shader_hash_cache",
            "batch_draw_count >= 4096u",
            "InvalidateBatchCachesForRange",
        ):
            self.assertIn(req_sym, mgpu_cpp)

        self.assertNotIn("IgnoreAndFetch / store only", mgpu_cpp)

        # Verify zero-WC-read IB scan, scoped flushes, batched staging rings, and geometric growth
        ensure_s = mgpu_cpp.index("bool EnsureHostVisibleBuffer(")
        ensure_e = mgpu_cpp.index("VkPrimitiveTopology MapMaxwellTopology(", ensure_s)
        ensure_fn = mgpu_cpp[ensure_s:ensure_e]
        self.assertIn("cap * 2ULL", ensure_fn)
        self.assertIn("65536ULL", ensure_fn)
        self.assertLess(ensure_fn.index("cap * 2ULL"), ensure_fn.index("cap = 0;"))
        self.assertIn("is_ubo_buf", ensure_fn)
        self.assertIn("kUboSlotSize", ensure_fn)
        self.assertIn("kSsboSlotSize", ensure_fn)

        flush_s = mgpu_cpp.index("bool FlushPendingDraws(EdenVkMaxwellGpu *gpu) {")
        flush_e = mgpu_cpp.index("int ExecuteRenderPass(EdenVkMaxwellGpu *gpu, bool with_draw, bool indexed) {", flush_s)
        flush_fn = mgpu_cpp[flush_s:flush_e]
        self.assertNotIn("VK_WHOLE_SIZE", flush_fn)
        self.assertIn("std::min<VkDeviceSize>(gpu->vb_cursor, gpu->vb_cap)", flush_fn)
        self.assertIn("std::min<VkDeviceSize>(gpu->ib_cursor, gpu->ib_cap)", flush_fn)
        self.assertIn("gpu->ubo_cursor - kUboSlotSize, gpu->ubo_cap - kUboSlotSize", flush_fn)
        self.assertIn("gpu->ssbo_cursor - kSsboSlotSize, gpu->ssbo_cap - kSsboSlotSize", flush_fn)
        self.assertIn("vkResetDescriptorPool(dev, gpu->batch_desc_pool, 0u)", flush_fn)

        rp_s = mgpu_cpp.index("int ExecuteRenderPass(EdenVkMaxwellGpu *gpu, bool with_draw, bool indexed) {")
        rp_e = mgpu_cpp.index("int ReadbackRenderTargetToGuest(", rp_s)
        rp_fn = mgpu_cpp[rp_s:rp_e]
        self.assertNotIn("static_cast<const uint16_t *>(gpu->ib_info.pMappedData)", rp_fn)
        self.assertNotIn("static_cast<const uint32_t *>(gpu->ib_info.pMappedData)", rp_fn)
        self.assertIn("ResolveGpuVa(gpu, slice_src_va, slice_bytes, guest_va)", rp_fn)
        self.assertIn("gpu->guest_base + guest_va", rp_fn)
        self.assertNotIn("VK_WHOLE_SIZE", rp_fn)
        self.assertIn("VK_ERROR_OUT_OF_POOL_MEMORY", rp_fn)
        self.assertIn("gpu->batch_rp_open", rp_fn)
        self.assertIn("gpu->draw_cmd_buf", rp_fn)

        create_s = mgpu_cpp.index('extern "C" EdenVkMaxwellGpu *edenvk_maxwell_gpu_create(')
        create_e = mgpu_cpp.index('extern "C" void edenvk_maxwell_gpu_destroy(', create_s)
        create_fn = mgpu_cpp[create_s:create_e]
        self.assertIn("gpu->batch_desc_pool", create_fn)
        self.assertIn("gpu->draw_cmd_pool", create_fn)
        self.assertIn("gpu->ubo_cursor = kUboSlotSize", create_fn)
        self.assertIn("gpu->ssbo_cursor = kSsboSlotSize", create_fn)
        self.assertIn("bdp_ci.maxSets = 4096u;", create_fn)
        self.assertIn("kInitVbBytes = 32ULL * 1024ULL * 1024ULL;", create_fn)

        decode_cpp = (
            RUNNER_DIR / "third_party" / "shader_recompiler" / "frontend" / "maxwell" / "decode.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn('throw Shader::InvalidArgument("Invalid insn {:#016x}", insn);', decode_cpp)
        self.assertNotIn("ASSERT_MSG(false,", decode_cpp)

        env_s = mgpu_cpp.index("class MaxwellGraphicsEnv final : public Shader::Environment {")
        env_e = mgpu_cpp.index("VkFormat MapMaxwellRtFormatPure(", env_s)
        env_cls = mgpu_cpp[env_s:env_e]
        self.assertIn("program_base_in", env_cls)
        self.assertIn("start_address_in", env_cls)
        self.assertIn("cached_base_in", env_cls)
        self.assertIn("is_proprietary_driver = (TextureBoundBuffer() == 2u);", env_cls)
        self.assertIn("sph.common3.shader_local_memory_crs_size", env_cls)
        self.assertIn("CopyFromGpuVa(gpu_, program_base_ + address, &insn, sizeof(insn))", env_cls)

        pipe_s = mgpu_cpp.index("const CachedPipeline *GetOrCompileGraphicsPipeline(")
        pipe_e = mgpu_cpp.index("uint32_t ReadCbufU32(", pipe_s)
        pipe_fn = mgpu_cpp[pipe_s:pipe_e]
        self.assertLess(pipe_fn.index("gpu->pipeline_cache.find(key)"), pipe_fn.index("std::vector<uint8_t> vs_raw"))
        self.assertLess(pipe_fn.index("gpu->pipeline_cache.find(key)"), pipe_fn.index("std::vector<uint8_t> fs_raw"))
        self.assertIn("ResolveGpuVa(gpu, va, hash_sz, guest_va)", pipe_fn)
        self.assertIn("gpu->shader_region", pipe_fn)
        self.assertIn("sizeof(Shader::ProgramHeader)", pipe_fn)
        self.assertIn("[GPU_TRACE] pipe_exc", pipe_fn)

        self.assertIn("rt_tonemap_", mgpu_cpp)
        self.assertIn("TracePostTonemapRtSample(gpu, *active_rt_ptr, target_w, target_h)", rp_fn)

    @staticmethod
    def _find_msvc_vcvars() -> Path | None:
        for base in (
            Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
            Path(r"C:\Program Files\Microsoft Visual Studio"),
        ):
            if not base.exists():
                continue
            for p in base.rglob("vcvars64.bat"):
                return p
        return None

    def test_edenvk_maxwell_gpu_msvc_syntax_check(self) -> None:
        if sys.platform != "win32":
            self.skipTest("MSVC syntax check is Windows-only")
        vcvars = self._find_msvc_vcvars()
        if not vcvars:
            self.skipTest("MSVC vcvars64.bat not found")
        cmd = (
            f'"{vcvars}" >nul && cl /nologo /Zs /std:c++20 /utf-8 /EHsc /W4 '
            f'/DFMT_HEADER_ONLY /DVK_NO_PROTOTYPES '
            f'/I"{RUNNER_DIR / "include"}" '
            f'/I"{RUNNER_DIR / "deck_hw"}" '
            f'/I"{GPU_DIR}" '
            f'/I"{RUNNER_DIR / "src"}" '
            f'/I"{RUNNER_DIR / "third_party"}" '
            f'/I"{RUNNER_DIR / "third_party" / "vma"}" '
            f'/I"{RUNNER_DIR / "third_party" / "sirit" / "include"}" '
            f'/I"{RUNNER_DIR / "third_party" / "sirit" / "externals" / "SPIRV-Headers" / "include"}" '
            f'/I"{RUNNER_DIR / "third_party" / "eden_common"}" '
            f'/I"{RUNNER_DIR / "third_party" / "fmt"}" '
            f'/I"{RUNNER_DIR / "third_party" / "boost"}" '
            f'/I"{RUNNER_DIR / "third_party" / "xbyak"}" '
            f'"{GPU_DIR / "edenvk_maxwell_gpu.cpp"}"'
        )
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)

    def test_mme_blocklinear_query_inline_cb_host_cpp(self) -> None:
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")

        def slice_between(start_marker: str, end_marker: str) -> str:
            s = mgpu_cpp.index(start_marker)
            e = mgpu_cpp.index(end_marker, s)
            return mgpu_cpp[s:e]

        va_helpers = slice_between(
            "bool RangeOk(const EdenVkMaxwellGpu *gpu, uint64_t addr, uint64_t len) {",
            "TicDecodedFormat DecodeTicFormat",
        )
        bl_helpers = slice_between(
            "uint64_t ComputeBlockLinearSurfaceSize(",
            "void DestroyCachedRenderTarget(",
        )
        mme_helpers = slice_between(
            "uint32_t MmeAlu(uint32_t op, uint32_t a, uint32_t b) noexcept {",
            "int FlushPendingMme(EdenVkMaxwellGpu *gpu) {",
        )
        dma_helpers = slice_between(
            "void ExecuteDmaCopyLaunch(EdenVkMaxwellGpu *gpu, uint32_t launch_val) {",
            "void ExecuteFermi2DBlit(EdenVkMaxwellGpu *gpu) {",
        )
        cmp_blend_helpers = slice_between(
            "VkCompareOp MapMaxwellCompareOp(uint32_t val) noexcept {",
            "VkBlendOp MapMaxwellBlendOp(uint32_t val) noexcept {",
        )
        render_enable_helpers = slice_between(
            "bool EvaluateRenderEnable(const EdenVkMaxwellGpu *gpu) noexcept {",
            "bool FlushPendingDraws(",
        )

        # Python reference check for MME encodings: 0xC2014312, 0x06111B12, 0x84008212
        def decode_merge_fields(insn: int) -> tuple[int, int, int]:
            return ((insn >> 17) & 0x1F, (insn >> 22) & 0x1F, (insn >> 27) & 0x1F)

        self.assertEqual(decode_merge_fields(0xC2014312), (0, 8, 24))
        self.assertEqual(decode_merge_fields(0x06111B12), (8, 24, 0))
        self.assertEqual(decode_merge_fields(0x84008212), (0, 16, 16))

        harness_head = r"""
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "vulkan/vulkan_core.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct EdenVkMaxwellGpu {
    uint8_t *guest_base = nullptr;
    uint64_t guest_arena_size = 0;
    bool (*range_ok)(uint64_t, uint64_t) = nullptr;
    bool (*gmmu_fn)(void *, uint64_t, uint64_t, uint64_t *) = nullptr;
    void *gmmu_user_data = nullptr;

    std::array<uint32_t, 8192> mme_instr_ram{};
    std::array<uint32_t, 256> mme_start_addrs{};
    std::array<uint32_t, 0x1000> mme_shadow_regs{};
    std::array<uint32_t, 256> syncpoints{};

    uint32_t rt_control = 1u;
    uint64_t query_addr = 0;
    uint32_t query_seq = 0;
    uint64_t query_timestamp_counter = 1;
    uint64_t render_enable_addr = 0;
    uint32_t render_enable_mode = 1u;
    uint32_t render_enable_override = 0u;
    uint32_t cb_selector_size = 0;
    uint64_t cb_selector_addr = 0;
    uint32_t cb_pos = 0;
    uint32_t index_first = 0;
    uint32_t index_count = 0;
    int32_t vb_element_base = 0;
    uint32_t base_instance = 0;
    uint32_t instance_count = 1u;
    bool depth_mode_zero_to_one = false;
    uint32_t draw_instance_offset = 0u;
    uint32_t draw_topology = 4u;
    bool draw_begin_active = false;
    bool draw_indexed_in_begin = false;
    uint32_t vertex_first = 0;
    uint32_t vertex_count = 0;
    uint64_t depth_addr = 0;
    uint32_t depth_format = 0;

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
    uint64_t dma_generation = 0;

    struct {
        uint64_t mme_calls = 0;
        uint64_t mme_emitted_methods = 0;
        uint32_t first_mme_macros[16]{};
        uint32_t mme_unique_cnt = 0;
        uint32_t logged_mme_calls = 0;
        uint64_t draw_end_calls = 0;
        uint64_t draw_idx_calls = 0;
    } trace{};
};

static inline bool GpuTraceEnabled() noexcept { return false; }
static inline bool FlushPendingDraws(EdenVkMaxwellGpu *) noexcept { return true; }
static inline int ExecuteRenderPass(EdenVkMaxwellGpu *, bool, bool) noexcept { return 0; }

int ApplyMaxwellMethod(EdenVkMaxwellGpu *gpu, uint32_t method, uint32_t value);
"""
        harness_tail = r"""
int ApplyMaxwellMethod(EdenVkMaxwellGpu *gpu, uint32_t method, uint32_t value) {
    if (method < gpu->mme_shadow_regs.size()) {
        gpu->mme_shadow_regs[method] = value;
    }
    if (method >= 0x08E4u && method <= 0x08F3u) {
        if (gpu->cb_selector_addr != 0u && gpu->cb_selector_addr <= UINT64_MAX - gpu->cb_pos) {
            (void)WriteToGpuVa(gpu, gpu->cb_selector_addr + gpu->cb_pos, &value, sizeof(value));
            gpu->cb_pos += 4u;
        }
        return 0;
    }
    switch (method) {
    case 0x00B2u: {
        const uint32_t sp_id = value & 0xFFu;
        if (sp_id < gpu->syncpoints.size()) gpu->syncpoints[sp_id]++;
        return 0;
    }
    case 0x035Fu: gpu->depth_mode_zero_to_one = (value & 1u) != 0u; return 0;
    case 0x03F8u: gpu->depth_addr = (gpu->depth_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32); return 0;
    case 0x03F9u: gpu->depth_addr = (gpu->depth_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value); return 0;
    case 0x03FAu: gpu->depth_format = value; return 0;
    case 0x0487u: gpu->rt_control = value; return 0;
    case 0x050Du: gpu->vb_element_base = static_cast<int32_t>(value); return 0;
    case 0x050Eu: gpu->base_instance = value; return 0;
    case 0x06C0u: gpu->query_addr = (gpu->query_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32); return 0;
    case 0x06C1u: gpu->query_addr = (gpu->query_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value); return 0;
    case 0x06C2u: gpu->query_seq = value; return 0;
    case 0x06C3u: {
        if ((value & 3u) == 0u && gpu->query_addr != 0u) {
            const bool is_short = ((value >> 28) & 1u) != 0u;
            if (is_short) {
                (void)WriteToGpuVa(gpu, gpu->query_addr, &gpu->query_seq, sizeof(gpu->query_seq));
            } else {
                const uint64_t ts = gpu->query_timestamp_counter++;
                const uint32_t payload[4] = {
                    gpu->query_seq, 0u,
                    static_cast<uint32_t>(ts & 0xFFFFFFFFULL),
                    static_cast<uint32_t>(ts >> 32),
                };
                (void)WriteToGpuVa(gpu, gpu->query_addr, payload, sizeof(payload));
            }
        }
        return 0;
    }
    case 0x08E0u: gpu->cb_selector_size = value; return 0;
    case 0x08E1u: gpu->cb_selector_addr = (gpu->cb_selector_addr & 0xFFFFFFFFULL) | (static_cast<uint64_t>(value) << 32); return 0;
    case 0x08E2u: gpu->cb_selector_addr = (gpu->cb_selector_addr & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(value); return 0;
    case 0x08E3u: gpu->cb_pos = value; return 0;
    default: return 0;
    }
}

static uint32_t MmeEnc(uint32_t op, uint32_t res_op, bool exit_bit, uint32_t dst, uint32_t s0, uint32_t s1, uint32_t imm) {
    return (op & 7u) | ((res_op & 7u) << 4) | ((exit_bit ? 1u : 0u) << 7) |
           ((dst & 7u) << 8) | ((s0 & 7u) << 11) | ((s1 & 7u) << 14) | ((imm & 0x3FFFFu) << 14);
}
static uint32_t MmeEncBit(uint32_t op, uint32_t res_op, bool exit_bit, uint32_t dst, uint32_t s0, uint32_t s1,
                          uint32_t src_bit, uint32_t size, uint32_t dst_bit) {
    return (op & 7u) | ((res_op & 7u) << 4) | ((exit_bit ? 1u : 0u) << 7) |
           ((dst & 7u) << 8) | ((s0 & 7u) << 11) | ((s1 & 7u) << 14) |
           ((src_bit & 0x1Fu) << 17) | ((size & 0x1Fu) << 22) | ((dst_bit & 0x1Fu) << 27);
}

int main() {
    std::vector<uint8_t> arena(128u * 1024u, 0u);
    EdenVkMaxwellGpu gpu{};
    gpu.guest_base = arena.data();
    gpu.guest_arena_size = arena.size();

    /* 1. MME: IgnoreAndFetch (res_op=0) + Merge (op=2) + ExtractShiftLeftBoth (op=3) + ExtractShiftLeftDst (op=4) */
    /* Macro 0 constructs RT_CONTROL = 0x0FAC6881 using IgnoreAndFetch + Merge + op3 + op4 */
    gpu.mme_start_addrs[0] = 0u;
    uint32_t pc = 0u;
    /* r2 = arg1 via IgnoreAndFetch (0x00000201 -> dst=2, res_op=0, op=1) */
    gpu.mme_instr_ram[pc++] = 0x00000201u;
    /* r3 = arg2 via IgnoreAndFetch (dst=3, res_op=0, op=1) */
    gpu.mme_instr_ram[pc++] = 0x00000301u;
    /* r4 = 16 (src_bit for op3) */
    gpu.mme_instr_ram[pc++] = MmeEnc(1u, 1u, false, 4u, 0u, 0u, 16u);
    /* r5 = ExtractShiftLeftBoth (op=3): extract 16 bits at r4(16) from r2, shift left by 16 -> upper 16 bits */
    gpu.mme_instr_ram[pc++] = MmeEncBit(3u, 1u, false, 5u, 4u, 2u, 0u, 16u, 16u);
    /* r6 = 0 (dst_bit for op4), ExtractShiftLeftDst (op=4): extract 16 bits at bit 0 from r3, shift left by r6(0) */
    gpu.mme_instr_ram[pc++] = MmeEncBit(4u, 1u, false, 6u, 0u, 3u, 0u, 16u, 0u);
    /* r5 = r5 | r6 (op=0 ALU OR=9) */
    gpu.mme_instr_ram[pc++] = MmeEncBit(0u, 1u, false, 5u, 5u, 6u, 9u, 0u, 0u);
    /* Verify Merge (op=2): insert top 8 bits (0x0F) from r1 at src_bit=24 into r5 at dst_bit=24 */
    gpu.mme_instr_ram[pc++] = MmeEncBit(2u, 1u, false, 5u, 5u, 1u, 24u, 8u, 24u);
    /* SetMethod 0x0487 (RT_CONTROL) and Send r5 */
    gpu.mme_instr_ram[pc++] = MmeEnc(1u, 2u, false, 0u, 0u, 0u, 0x0487u);
    gpu.mme_instr_ram[pc++] = MmeEnc(1u, 4u, true,  0u, 5u, 0u, 0u);
    gpu.mme_instr_ram[pc++] = MmeEnc(1u, 1u, false, 0u, 0u, 0u, 0u);

    const std::vector<uint32_t> mme_args = {0x0F000000u, 0x00AC0000u, 0x00006881u};
    if (ExecuteMmeMacro(&gpu, 0u, mme_args) != 0 || gpu.rt_control != 0x0FAC6881u) {
        std::fprintf(stderr, "MME RT_CONTROL mismatch: 0x%08x\n", gpu.rt_control);
        return 1;
    }

    /* Also test exact NVN Merge instructions 0xC2014312, 0x06111B12, 0x84008212 */
    gpu.mme_start_addrs[1] = 100u;
    pc = 100u;
    gpu.mme_instr_ram[pc++] = 0x00000401u; /* IgnoreAndFetch -> r4 = arg1 */
    gpu.mme_instr_ram[pc++] = 0x00000501u; /* IgnoreAndFetch -> r5 = arg2 */
    gpu.mme_instr_ram[pc++] = 0x00000201u; /* IgnoreAndFetch -> r2 = arg3 */
    gpu.mme_instr_ram[pc++] = 0xC2014312u; /* r3 = (r0 & ~0xFF000000) | ((r5 & 0xFF) << 24) */
    gpu.mme_instr_ram[pc++] = 0x06111B12u; /* r3 = (r3 & ~0x00FFFFFF) | ((r4 >> 8) & 0x00FFFFFF) */
    gpu.mme_instr_ram[pc++] = 0x84008212u; /* r2 = (r0 & ~0xFFFF0000) | ((r2 & 0xFFFF) << 16) */
    gpu.mme_instr_ram[pc++] = MmeEnc(1u, 2u, false, 0u, 0u, 0u, 0x08E1u); /* CB_ADDR_HI */
    gpu.mme_instr_ram[pc++] = MmeEnc(1u, 4u, false, 0u, 2u, 0u, 0u);
    gpu.mme_instr_ram[pc++] = MmeEnc(1u, 2u, false, 0u, 0u, 0u, 0x08E2u); /* CB_ADDR_LO */
    gpu.mme_instr_ram[pc++] = MmeEnc(1u, 4u, true,  0u, 3u, 0u, 0u);
    gpu.mme_instr_ram[pc++] = MmeEnc(1u, 1u, false, 0u, 0u, 0u, 0u);
    const std::vector<uint32_t> cb_args = {0u, 0x12345600u, 0x000000ABu, 0x00010002u};
    if (ExecuteMmeMacro(&gpu, 1u, cb_args) != 0 ||
        gpu.cb_selector_addr != 0x00020000AB123456ULL) {
        std::fprintf(stderr, "MME Merge CB mismatch: 0x%llx\n",
                     static_cast<unsigned long long>(gpu.cb_selector_addr));
        return 2;
    }

    /* 2. QUERY_* (0x06C0..0x06C3) Short & Long + 0x00B2 syncpoint */
    ApplyMaxwellMethod(&gpu, 0x06C0u, 0u);
    ApplyMaxwellMethod(&gpu, 0x06C1u, 0x1000u);
    ApplyMaxwellMethod(&gpu, 0x06C2u, 0xBEEF0001u);
    ApplyMaxwellMethod(&gpu, 0x06C3u, 0x1000F010u); /* Short (bit 28=1) */
    uint32_t q_short = 0;
    std::memcpy(&q_short, arena.data() + 0x1000u, 4u);
    if (q_short != 0xBEEF0001u) return 3;

    ApplyMaxwellMethod(&gpu, 0x06C1u, 0x1020u);
    ApplyMaxwellMethod(&gpu, 0x06C2u, 0xBEEF0002u);
    ApplyMaxwellMethod(&gpu, 0x06C3u, 0x0000F010u); /* Long (bit 28=0) */
    uint32_t q_long[4]{};
    std::memcpy(q_long, arena.data() + 0x1020u, sizeof(q_long));
    if (q_long[0] != 0xBEEF0002u || (q_long[2] == 0u && q_long[3] == 0u)) return 4;

    ApplyMaxwellMethod(&gpu, 0x00B2u, 7u);
    ApplyMaxwellMethod(&gpu, 0x00B2u, 7u);
    if (gpu.syncpoints[7] != 2u) return 5;

    /* 3. CB_POS (0x08E3) + LOAD_INLINE_DATA (0x08E4..0x08F3) */
    ApplyMaxwellMethod(&gpu, 0x08E1u, 0u);
    ApplyMaxwellMethod(&gpu, 0x08E2u, 0x2000u);
    ApplyMaxwellMethod(&gpu, 0x08E3u, 0x10u);
    ApplyMaxwellMethod(&gpu, 0x08E4u, 0x11223344u);
    ApplyMaxwellMethod(&gpu, 0x08E4u, 0x55667788u);
    uint32_t cb_w[2]{};
    std::memcpy(cb_w, arena.data() + 0x2010u, sizeof(cb_w));
    if (cb_w[0] != 0x11223344u || cb_w[1] != 0x55667788u || gpu.cb_pos != 0x18u) return 6;

    /* 4. Base-vertex, base-instance, depth-mode, depth target, compare/blend mapping */
    ApplyMaxwellMethod(&gpu, 0x050Du, static_cast<uint32_t>(-4));
    ApplyMaxwellMethod(&gpu, 0x050Eu, 3u);
    ApplyMaxwellMethod(&gpu, 0x035Fu, 1u);
    ApplyMaxwellMethod(&gpu, 0x03F8u, 1u);
    ApplyMaxwellMethod(&gpu, 0x03F9u, 0x00040000u);
    ApplyMaxwellMethod(&gpu, 0x03FAu, 0x0Au);
    if (gpu.vb_element_base != -4 || gpu.base_instance != 3u || !gpu.depth_mode_zero_to_one ||
        gpu.depth_addr != 0x0000000100040000ULL || gpu.depth_format != 0x0Au) {
        return 7;
    }
    if (MapMaxwellCompareOp(8u) != VK_COMPARE_OP_ALWAYS ||
        MapMaxwellCompareOp(4u) != VK_COMPARE_OP_LESS_OR_EQUAL ||
        MapMaxwellCompareOp(0x0201u) != VK_COMPARE_OP_LESS ||
        MapMaxwellBlendFactor(1u) != VK_BLEND_FACTOR_ZERO ||
        MapMaxwellBlendFactor(2u) != VK_BLEND_FACTOR_ONE ||
        MapMaxwellBlendFactor(0x4000u) != VK_BLEND_FACTOR_ZERO ||
        MapMaxwellBlendFactor(0x4001u) != VK_BLEND_FACTOR_ONE) {
        return 10;
    }

    /* 5. 0xB0B5 DMA Copy Pitch -> BlockLinear -> Pitch round-trip (32x16 RGBA8, gob_h_log2=1) */
    const uint32_t W = 32u, H = 16u, BPP = 4u;
    const uint32_t row_b = W * BPP;
    std::vector<uint8_t> expected(row_b * H, 0u);
    for (uint32_t y = 0; y < H; y++) {
        for (uint32_t x = 0; x < row_b; x++) {
            expected[y * row_b + x] = static_cast<uint8_t>((y * 37u + x * 13u) & 0xFFu);
        }
    }
    std::memcpy(arena.data() + 0x10000u, expected.data(), expected.size());

    gpu.dma_src_addr = 0x10000u;
    gpu.dma_dst_addr = 0x14000u;
    gpu.dma_src_pitch = row_b;
    gpu.dma_line_len = row_b;
    gpu.dma_line_cnt = H;
    gpu.dma_dst_block_size = (1u << 4); /* gob_h_log2 = 1 */
    gpu.dma_dst_width = row_b;
    gpu.dma_dst_height = H;
    gpu.dma_dst_depth = 1u;
    gpu.dma_dst_origin = 0u;
    ExecuteDmaCopyLaunch(&gpu, (1u << 7) | (0u << 8)); /* Pitch -> BL */

    /* Deswizzle with DeswizzleBlockLinear2D and verify exact match */
    std::vector<uint8_t> check_deswizzle(expected.size(), 0u);
    DeswizzleBlockLinear2D(arena.data() + 0x14000u, 8192u, check_deswizzle.data(), W, H, BPP, 1u);
    if (check_deswizzle != expected) return 8;

    /* Copy back BL -> Pitch via ExecuteDmaCopyLaunch */
    gpu.dma_src_addr = 0x14000u;
    gpu.dma_dst_addr = 0x18000u;
    gpu.dma_dst_pitch = row_b;
    gpu.dma_src_block_size = (1u << 4);
    gpu.dma_src_width = row_b;
    gpu.dma_src_height = H;
    gpu.dma_src_depth = 1u;
    gpu.dma_src_origin = 0u;
    ExecuteDmaCopyLaunch(&gpu, (0u << 7) | (1u << 8)); /* BL -> Pitch */
    if (std::memcmp(arena.data() + 0x18000u, expected.data(), expected.size()) != 0) return 9;

    /* 6. EvaluateRenderEnable (overrides, modes 0..4, 24-byte ReportSemaphore::Compare) */
    gpu.render_enable_addr = 0x1C000u;
    gpu.render_enable_override = 1u;
    gpu.render_enable_mode = 0u;
    if (!EvaluateRenderEnable(&gpu)) return 11;
    gpu.render_enable_override = 2u;
    gpu.render_enable_mode = 1u;
    if (EvaluateRenderEnable(&gpu)) return 12;
    gpu.render_enable_override = 0u;
    gpu.render_enable_mode = 0u;
    if (EvaluateRenderEnable(&gpu)) return 13;
    gpu.render_enable_mode = 1u;
    if (!EvaluateRenderEnable(&gpu)) return 14;

    uint32_t cmp_words[6]{10u, 1u, 0xDEADu, 0xBEEFu, 10u, 1u};
    std::memcpy(arena.data() + 0x1C000u, cmp_words, sizeof(cmp_words));
    gpu.render_enable_mode = 2u; /* Conditional */
    if (!EvaluateRenderEnable(&gpu)) return 15;
    cmp_words[1] = 0u;
    std::memcpy(arena.data() + 0x1C000u, cmp_words, sizeof(cmp_words));
    if (EvaluateRenderEnable(&gpu)) return 16;

    cmp_words[0] = 42u; cmp_words[1] = 2u;
    cmp_words[4] = 42u; cmp_words[5] = 2u;
    std::memcpy(arena.data() + 0x1C000u, cmp_words, sizeof(cmp_words));
    gpu.render_enable_mode = 3u; /* IfEqual */
    if (!EvaluateRenderEnable(&gpu)) return 17;
    gpu.render_enable_mode = 4u; /* IfNotEqual */
    if (EvaluateRenderEnable(&gpu)) return 18;

    cmp_words[4] = 43u;
    std::memcpy(arena.data() + 0x1C000u, cmp_words, sizeof(cmp_words));
    gpu.render_enable_mode = 3u;
    if (EvaluateRenderEnable(&gpu)) return 19;
    gpu.render_enable_mode = 4u;
    if (!EvaluateRenderEnable(&gpu)) return 20;

    std::printf("HOST_CPP_MME_BL_QUERY_OK\n");
    return 0;
}
"""
        cpp_src = harness_head + "\n" + cmp_blend_helpers + "\n" + va_helpers + "\n" + bl_helpers + "\n" + mme_helpers + "\n" + dma_helpers + "\n" + render_enable_helpers + "\n" + harness_tail

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "host_mme_dma_test.cpp"
            cpp_path.write_text(cpp_src, encoding="utf-8")

            if sys.platform == "win32":
                vcvars = self._find_msvc_vcvars()
                if not vcvars:
                    self.skipTest("MSVC vcvars64.bat not found")
                exe_path = tdp / "host_mme_dma_test.exe"
                build_cmd = (
                    f'"{vcvars}" >nul && cl /nologo /std:c++20 /utf-8 /EHsc /W4 '
                    f'/DVK_NO_PROTOTYPES /I"{RUNNER_DIR / "third_party"}" '
                    f'"{cpp_path}" /Fe:"{exe_path}"'
                )
                subprocess.check_call(build_cmd, shell=True, cwd=td)
                out = subprocess.check_output([str(exe_path)], text=True)
                self.assertIn("HOST_CPP_MME_BL_QUERY_OK", out)
            else:
                cxx = shutil.which("g++") or shutil.which("c++")
                if not cxx:
                    self.skipTest("No C++ compiler available")
                bin_path = tdp / "host_mme_dma_test"
                subprocess.check_call([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-DVK_NO_PROTOTYPES", f"-isystem{RUNNER_DIR / 'third_party'}", str(cpp_path), "-o", str(bin_path)])
                out = subprocess.check_output([str(bin_path)], text=True)
                self.assertIn("HOST_CPP_MME_BL_QUERY_OK", out)

    @unittest.skipIf(sys.platform == "win32", "Linux/SteamOS Vulkan RADV runtime test only")
    def test_wsi_poll_events_and_gamepad_c_api(self) -> None:
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")
        src = r"""
#include <stdint.h>
#include <string.h>
#include "gpu_edenvk.h"

int main(void) {
    EdenVkContext ctx;
    memset(&ctx, 0, sizeof(ctx));

    /* Callable safely without an active window or present */
    if (edenvk_poll_events(&ctx) != 0) return 1;
    uint64_t btns = 0xDEADULL;
    int32_t lx = 1, ly = 1, rx = 1, ry = 1;
    if (edenvk_get_gamepad_state(&ctx, &btns, &lx, &ly, &rx, &ry) != 0) return 2;
    if (btns != 0 || lx != 0 || ly != 0 || rx != 0 || ry != 0) return 3;
    if (edenvk_recreate_swapchain(&ctx, 1280, 800) != -1) return 4;
    if (edenvk_poll_events_and_gamepad(&ctx, &btns, &lx, &ly, &rx, &ry) != 0) return 5;
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_path = tdp / "wsi_probe.c"
            bin_path = tdp / "wsi_probe"
            c_path.write_text(src, encoding="utf-8")
            subprocess.check_call(
                [
                    cc,
                    "-std=c99",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DVK_NO_PROTOTYPES",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-I{GPU_DIR}",
                    str(c_path),
                    str(GPU_DIR / "gpu_edenvk.c"),
                    str(RUNNER_DIR / "third_party" / "volk" / "volk.c"),
                    "-ldl",
                    "-lm",
                    "-o",
                    str(bin_path),
                ]
            )
            subprocess.check_call([str(bin_path)])

    @unittest.skipIf(sys.platform == "win32", "Linux/SteamOS Vulkan RADV runtime test only")
    def test_gpfifo_gmmu_mme_streams_tic_scissor_on_radv(self) -> None:
        cxx = shutil.which("g++") or shutil.which("c++")
        if not cxx:
            self.skipTest("No C++ compiler available")
        obj_dir = RUNNER_DIR / "build_obj"
        if not obj_dir.exists():
            self.skipTest("native_runner/build_obj not built yet")

        harness = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"
#include "shader_recompiler/program_header.h"

namespace {
constexpr u64 kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;

constexpr u64 EncAld128(u32 dst, u32 off) {
    return (0xEFD8ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncAst128(u32 off, u32 src) {
    return (0xEFF0ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | src;
}
constexpr u64 EncIpa(u32 dst, u32 attr) {
    return (0xE0ULL << 56) | (u64(attr & 0xFFu) << 30) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncTexs2d(u32 da, u32 db, u32 u, u32 v, u32 cbuf_off_w) {
    return (0xD850ULL << 48) | (u64(cbuf_off_w & 0x1FFFu) << 36) |
           (u64(db & 0xFFu) << 28) | (u64(v & 0xFFu) << 20) |
           kPredTrue | (u64(u & 0xFFu) << 8) | da;
}
constexpr u64 EncExit() {
    return (0xE300ULL << 48) | kPredTrue | 15ULL;
}
uint32_t PbInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v, uint32_t sub = 0) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbOldInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (0u << 29) | ((c & 0x7FFu) << 18) | ((sub & 7u) << 13) | ((m & 0x7FFu) << 2);
}
uint32_t FBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
uint32_t PackAttr(uint32_t stream, uint32_t off, uint32_t sz, uint32_t type) {
    return (stream & 0x1Fu) | ((off & 0x3FFFu) << 7) | ((sz & 0x3Fu) << 21) | ((type & 7u) << 27);
}
uint64_t MakeGpfifoEntry(uint64_t gpu_va, uint32_t words) {
    return (gpu_va & 0xFFFFFFFFFCULL) | (static_cast<uint64_t>(words & 0x1FFFFFu) << 42);
}

struct GmmuMap {
    uint64_t gpu_base;
    uint64_t guest_base_off;
    uint64_t size;
};

bool TestGmmuResolve(void *ud, uint64_t gpu_va, uint64_t len, uint64_t *out_guest_va) {
    auto *maps = static_cast<std::vector<GmmuMap> *>(ud);
    for (const auto &m : *maps) {
        if (gpu_va >= m.gpu_base && len <= m.size && (gpu_va - m.gpu_base) <= m.size - len) {
            *out_guest_va = m.guest_base_off + (gpu_va - m.gpu_base);
            return true;
        }
    }
    return false;
}
} // namespace

int main() {
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;

    constexpr size_t kArenaSize = 512u * 1024u;
    std::vector<uint8_t> arena(kArenaSize, 0u);

    /* Map high 36-bit GPU VA 0x400000000ULL -> guest offset 0x0 */
    std::vector<GmmuMap> gmmu_maps = {
        {0x400000000ULL, 0x0ULL, kArenaSize},
    };
    const uint64_t G = 0x400000000ULL;

    /* Vertex shader at +0x0000: reads pos from attr0, uv from attr1 */
    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(arena.data() + 0x0000, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 8> vs_words = {
        kCtrlNoDep, EncAld128(0, 0x80), EncAld128(4, 0x90), EncAst128(0x70, 0),
        kCtrlNoDep, EncAst128(0x80, 4), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    /* Fragment shader at +0x1000: TEXS.2D from c[0] (or TextureBoundBuffer c[2]) */
    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(arena.data() + 0x1000, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_words = {
        kCtrlNoDep, EncIpa(4, 32), EncIpa(5, 33), EncTexs2d(0, 2, 4, 5, 0),
        kCtrlNoDep, EncExit(), 0ULL, 0ULL,
    };
    std::memcpy(arena.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    /* Dual vertex streams: stream 0 = positions (+0x2000), stream 1 = uvs (+0x2200) */
    const float pos_v[16] = {
        -1.0f, -1.0f, 0.0f, 1.0f,
        -1.0f,  1.0f, 0.0f, 1.0f,
         1.0f,  1.0f, 0.0f, 1.0f,
         1.0f, -1.0f, 0.0f, 1.0f,
    };
    const float uv_v[16] = {
        0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        1.0f, 1.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
    };
    std::memcpy(arena.data() + 0x2000, pos_v, sizeof(pos_v));
    std::memcpy(arena.data() + 0x2200, uv_v, sizeof(uv_v));
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    std::memcpy(arena.data() + 0x2400, idx, sizeof(idx));

    /* BlockLinear 2x2 RGBA8 texture at +0x5000 (1 GOB = 512B):
       (0,0)=Red, (1,0)=Green, (0,1)=Blue, (1,1)=Yellow */
    uint8_t *bl = arena.data() + 0x5000;
    const uint8_t px00[4] = {255, 0, 0, 255};
    const uint8_t px10[4] = {0, 255, 0, 255};
    const uint8_t px01[4] = {0, 0, 255, 255};
    const uint8_t px11[4] = {255, 255, 0, 255};
    std::memcpy(bl + 0, px00, 4);
    std::memcpy(bl + 4, px10, 4);
    std::memcpy(bl + 16, px01, 4);
    std::memcpy(bl + 20, px11, 4);

    /* TIC[0] at +0x4000: format=0x08 (A8B8G8R8), r/g/b/a=UNORM(2), swizzle RGBA (2,3,4,5),
       header_version=3 (BlockLinear), block_height_log2=0, 2x2 */
    const uint32_t tic0[8] = {
        0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) |
            (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28),
        static_cast<uint32_t>((G + 0x5000ULL) & 0xFFFFFFFFULL),
        static_cast<uint32_t>(((G + 0x5000ULL) >> 32) & 0xFFFFu) | (3u << 21),
        0u,
        1u | (1u << 23), /* width=2, 2D */
        1u,              /* height=2 */
        0u,
        0u,
    };
    const uint32_t tsc0[8] = {(2u << 3) | 2u, (1u << 4) | 1u, 0u, 0u, 0u, 0u, 0u, 0u};
    std::memcpy(arena.data() + 0x4000, tic0, sizeof(tic0));
    std::memcpy(arena.data() + 0x4100, tsc0, sizeof(tsc0));

    /* MME macro 0: sets clear_color.r = arg0, emits method 0x0360 */
    auto mme_insn = [](uint32_t op, uint32_t res_op, bool exit_bit, uint32_t dst, uint32_t s0, uint32_t s1, uint32_t imm) -> uint32_t {
        return (op & 7u) | ((res_op & 7u) << 4) | ((exit_bit ? 1u : 0u) << 7) |
               ((dst & 7u) << 8) | ((s0 & 7u) << 11) | ((s1 & 7u) << 14) | ((imm & 0x3FFFFu) << 14);
    };
    /* Macro 0:
       0: MoveAndSetMethod (res_op=2): dst=2, src0=0 (0), imm=0x0360 -> method=0x0360, inc=0
       1: MoveAndSend (res_op=4, exit=1): dst=0, src0=1 (arg0) -> writes clear_color[0] = arg0
       2: NOP delay slot (op=1, res_op=1, dst=0) */
    const uint32_t mme0 = mme_insn(1u, 2u, false, 2u, 0u, 0u, 0x0360u);
    const uint32_t mme1 = mme_insn(1u, 4u, true,  0u, 1u, 0u, 0u);
    const uint32_t mme2 = mme_insn(1u, 1u, false, 0u, 0u, 0u, 0u);

    /* Pushbuffer at +0x6000 (using GPU VAs, MME, I2M, Puller, OldInc, Scissor, Blend, Dual Streams) */
    std::vector<uint32_t> pb;
    auto push = [&](uint32_t w) { pb.push_back(w); };

    /* Puller BindObject subchannels + semaphore write at +0x7000 */
    push(PbInc(0x0000u, 1u, 0)); push(0xB197u);
    push(PbInc(0x0000u, 1u, 2)); push(0xA140u);
    push(PbInc(0x0000u, 1u, 4)); push(0xB0B5u);
    push(PbInc(0x0004u, 4u, 0));
    push(static_cast<uint32_t>((G + 0x7000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x7000ULL) & 0xFFFFFFFFULL));
    push(0xCAFE1234u);
    push(1u); /* Release semaphore */

    /* Subchannel 2 (0xA140 I2M) uploads c[2][0] = 0 at +0x3000 */
    push(PbInc(0x0060u, 5u, 2));
    push(16u); push(1u);
    push(static_cast<uint32_t>((G + 0x3000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x3000ULL) & 0xFFFFFFFFULL));
    push(16u);
    push(PbImm(0x006Cu, 0u, 2));
    push(PbInc(0x006Du, 1u, 2)); push(0u); /* TIC0/TSC0 */

    /* Subchannel 4 (0xB0B5 DMA) copies 16 bytes from +0x3000 to +0x3100 */
    push(PbInc(0x0100u, 8u, 4));
    push(static_cast<uint32_t>((G + 0x3000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x3000ULL) & 0xFFFFFFFFULL));
    push(static_cast<uint32_t>((G + 0x3100ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x3100ULL) & 0xFFFFFFFFULL));
    push(16u); push(16u); push(16u); push(1u);
    push(PbInc(0x00C0u, 1u, 4)); push((1u << 7) | (1u << 8));

    /* Load MME macro 0 and call it to set clear_color.r = 0.0f */
    push(PbInc(0x0045u, 4u)); push(0u); push(mme0); push(0u); push(0u);
    push(PbInc(0x0045u, 2u)); push(1u); push(mme1);
    push(PbInc(0x0045u, 2u)); push(2u); push(mme2);
    push(PbInc(0x0E00u, 1u)); push(FBits(0.0f));

    /* mode == 0 (IncreasingOld) for RT0 at +0x10000, 64x64 */
    push(PbOldInc(0x0200u, 5u));
    push(static_cast<uint32_t>((G + 0x10000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x10000ULL) & 0xFFFFFFFFULL));
    push(64u); push(64u); push(0xC7u);

    /* Clear color G=0, B=0.5, A=1, clear surface */
    push(PbInc(0x0361u, 3u)); push(FBits(0.0f)); push(FBits(0.5f)); push(FBits(1.0f));
    push(PbImm(0x0674u, 0x3Fu));

    /* Scissor: only right half x in [32, 64), y in [0, 64) */
    push(PbInc(0x0380u, 3u));
    push(1u);
    push(32u | (64u << 16));
    push(0u | (64u << 16));

    /* Blend via GL enum 0x8006 (GL_FUNC_ADD), 0x04D8 enable[0]=1 */
    push(PbImm(0x04D8u, 1u));
    push(PbImm(0x04CFu, 1u));
    push(PbInc(0x04D0u, 1u)); push(0x8006u);
    push(PbImm(0x04D1u, 0x0302u));
    push(PbImm(0x04D2u, 0x0303u));
    push(PbInc(0x04D3u, 1u)); push(0x8006u);
    push(PbImm(0x04D4u, 0x0302u));
    push(PbImm(0x04D6u, 0x0303u));

    /* Texture cbuf index = 2 (0x0982), bind c[2] to +0x3100 */
    push(PbImm(0x0982u, 2u));
    push(PbInc(0x0557u, 3u));
    push(static_cast<uint32_t>((G + 0x4100ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4100ULL) & 0xFFFFFFFFULL));
    push(1u);
    push(PbInc(0x055Du, 3u));
    push(static_cast<uint32_t>((G + 0x4000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4000ULL) & 0xFFFFFFFFULL));
    push(1u);
    push(PbInc(0x0582u, 2u));
    push(static_cast<uint32_t>((G + 0x0000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x0000ULL) & 0xFFFFFFFFULL));
    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0000u);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);
    push(PbInc(0x08E0u, 3u)); push(256u);
    push(static_cast<uint32_t>((G + 0x3100ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x3100ULL) & 0xFFFFFFFFULL));
    push(PbImm(0x0924u, (2u << 4) | 1u));

    /* Vertex attribs 0 & 1 across streams 0 & 1 */
    push(PbInc(0x0458u, 2u));
    push(PackAttr(0u, 0u, 0x01u, 7u)); /* stream 0 RGBA32F */
    push(PackAttr(1u, 0u, 0x01u, 7u)); /* stream 1 RGBA32F */
    push(PbInc(0x0700u, 4u));
    push((1u << 12) | 16u);
    push(static_cast<uint32_t>((G + 0x2000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x2000ULL) & 0xFFFFFFFFULL));
    push(0u); /* frequency */
    push(PbInc(0x0704u, 4u));
    push((1u << 12) | 16u);
    push(static_cast<uint32_t>((G + 0x2200ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x2200ULL) & 0xFFFFFFFFULL));
    push(0u);
    push(PbInc(0x07C0u, 4u));
    push(static_cast<uint32_t>((G + 0x2000ULL + sizeof(pos_v) - 1u) >> 32));
    push(static_cast<uint32_t>((G + 0x2000ULL + sizeof(pos_v) - 1u) & 0xFFFFFFFFULL));
    push(static_cast<uint32_t>((G + 0x2200ULL + sizeof(uv_v) - 1u) >> 32));
    push(static_cast<uint32_t>((G + 0x2200ULL + sizeof(uv_v) - 1u) & 0xFFFFFFFFULL));

    /* Draw begin (0x0586) -> indexed draw (0x05F2..0x05F8) -> draw end (0x0585) */
    push(PbImm(0x0586u, 4u));
    push(PbInc(0x05F2u, 7u));
    push(static_cast<uint32_t>((G + 0x2400ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x2400ULL) & 0xFFFFFFFFULL));
    push(0u);
    push(sizeof(idx));
    push(1u);
    push(0u);
    push(6u);
    push(PbImm(0x0585u, 0u));

    std::memcpy(arena.data() + 0x6000, pb.data(), pb.size() * sizeof(uint32_t));
    const uint64_t gpfifo[1] = {
        MakeGpfifoEntry(G + 0x6000ULL, static_cast<uint32_t>(pb.size())),
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) return 11;
    edenvk_set_gmmu_resolver(gpu, TestGmmuResolve, &gmmu_maps);

    int rc = 12;
    if (edenvk_maxwell_gpu_submit_gpfifo(gpu, gpfifo, 1u) == 0 &&
        edenvk_maxwell_gpu_present(gpu, 0u) == 0) {
        uint32_t sem_val = 0;
        std::memcpy(&sem_val, arena.data() + 0x7000, 4);
        const uint8_t *rt = arena.data() + 0x10000;
        /* Left half scissored out -> clear color (0, 0, 128, 255) */
        const uint8_t *left = rt + (16u * 64u + 16u) * 4u;
        /* Top-right (x=48, y=16) -> Green (0, 255, 0, 255); Bottom-right (x=48, y=48) -> Yellow (255, 255, 0, 255) */
        const uint8_t *tr = rt + (16u * 64u + 48u) * 4u;
        const uint8_t *br = rt + (52u * 64u + 48u) * 4u;
        const uint8_t *t2_low = rt + (36u * 64u + 48u) * 4u;
        auto diff = [](uint8_t a, uint8_t b) { return a > b ? a - b : b - a; };
        if (sem_val == 0xCAFE1234u &&
            diff(left[0], 0) <= 3 && diff(left[1], 0) <= 3 && diff(left[2], 128) <= 3 &&
            diff(tr[0], 0) <= 3 && diff(tr[1], 255) <= 3 && diff(tr[2], 0) <= 3 &&
            diff(br[0], 255) <= 3 && diff(br[1], 255) <= 3 && diff(br[2], 0) <= 3) {
            std::printf("GPFIFO_GMMU_MME_BL_SCISSOR_OK\n");
            rc = 0;
        } else {
            for (int yy = 8; yy < 64; yy += 16) {
                for (int xx = 8; xx < 64; xx += 16) {
                    const uint8_t *p = rt + (yy * 64 + xx) * 4;
                    std::fprintf(stderr, "(%d,%d)=%u,%u,%u,%u ", xx, yy, p[0], p[1], p[2], p[3]);
                }
                std::fprintf(stderr, "\n");
            }
            std::fprintf(stderr, "Mismatch sem=0x%x left=%u,%u,%u,%u tr=%u,%u,%u,%u br=%u,%u,%u,%u t2_low=%u,%u,%u,%u\n",
                         sem_val, left[0], left[1], left[2], left[3],
                         tr[0], tr[1], tr[2], tr[3],
                         br[0], br[1], br[2], br[3],
                         t2_low[0], t2_low[1], t2_low[2], t2_low[3]);
            rc = 13;
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "gpfifo_test.cpp"
            bin_path = tdp / "gpfifo_test"
            cpp_path.write_text(harness, encoding="utf-8")

            objs = [
                str(p)
                for p in sorted(obj_dir.rglob("*.o"))
                if p.name not in ("main.o",)
            ]
            subprocess.check_call(
                [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    *objs,
                    "-ldl",
                    "-lm",
                    "-o",
                    str(bin_path),
                ]
            )
            subprocess.check_call([str(bin_path)])

    def test_tic_format_type_swizzle_host_cpp(self) -> None:
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")

        def slice_between(start_marker: str, end_marker: str) -> str:
            s = mgpu_cpp.index(start_marker)
            e = mgpu_cpp.index(end_marker, s)
            return mgpu_cpp[s:e]

        tic_struct = slice_between("struct TicDecodedFormat {", "} // namespace")
        tic_funcs = slice_between("TicDecodedFormat DecodeTicFormat(", "class MaxwellGraphicsEnv")
        rt_fmt_func = slice_between("VkFormat MapMaxwellRtFormatPure(", "VkFormat MapMaxwellRtFormat(")
        cmp_shader_func = slice_between(
            "Shader::CompareFunction MapMaxwellCompareToShader(",
            "VkFormat MapMaxwellVertexAttribFormat(",
        )
        vfmt_func = slice_between(
            "VkFormat MapMaxwellVertexAttribFormat(",
            "void DestroyCachedTexture(",
        )

        harness_head = r"""
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "vulkan/vulkan_core.h"
#include "shader_recompiler/shader_info.h"
#include "shader_recompiler/runtime_info.h"
#include <array>
#include <cstdint>
#include <cstdio>

static constexpr PFN_vkGetPhysicalDeviceFormatProperties vkGetPhysicalDeviceFormatProperties = nullptr;

namespace {
"""
        harness_tail = r"""
} // namespace

int main() {
    auto make_tic = [](uint32_t fmt, uint32_t r_type, uint32_t hv, bool srgb, uint32_t tt,
                       uint32_t x_src = 2u, uint32_t z_src = 4u) {
        std::array<uint32_t, 8> tic{};
        tic[0] = (fmt & 0x7Fu) | ((r_type & 7u) << 7) | ((r_type & 7u) << 10) |
                 ((r_type & 7u) << 13) | ((r_type & 7u) << 16) |
                 ((x_src & 7u) << 19) | (3u << 22) | ((z_src & 7u) << 25) | (5u << 28);
        tic[2] = (hv & 7u) << 21;
        tic[4] = (srgb ? (1u << 22) : 0u) | ((tt & 0xFu) << 23);
        return tic;
    };

    /* Synthetic --gpu-tex-test TIC (fmt=0, hv=0) */
    {
        uint32_t tic[8]{};
        const auto d = DecodeTicFormat(tic);
        if (d.vk_format != VK_FORMAT_R8G8B8A8_UNORM || d.block_bytes != 4u) return 1;
    }

    /* 0x07 X8B8G8R8 & 0x08 A8B8G8R8 must ignore old bogus BGRA swizzle hack */
    for (uint32_t fmt : {0x07u, 0x08u}) {
        const auto t_unorm = make_tic(fmt, 2u, 3u, false, 1u, 3u, 1u);
        const auto d_unorm = DecodeTicFormat(t_unorm.data());
        if (d_unorm.vk_format != VK_FORMAT_R8G8B8A8_UNORM ||
            d_unorm.shader_format != Shader::TexturePixelFormat::A8B8G8R8_UNORM) return 2;

        const auto t_srgb = make_tic(fmt, 2u, 3u, true, 1u, 3u, 1u);
        const auto d_srgb = DecodeTicFormat(t_srgb.data());
        if (d_srgb.vk_format != VK_FORMAT_R8G8B8A8_SRGB ||
            d_srgb.shader_format != Shader::TexturePixelFormat::A8B8G8R8_SRGB) return 3;

        const auto t_uint = make_tic(fmt, 4u, 3u, false, 1u);
        if (DecodeTicFormat(t_uint.data()).vk_format != VK_FORMAT_R8G8B8A8_UINT ||
            !DecodeTicFormat(t_uint.data()).is_integer) return 4;
    }

    /* Depth/stencil formats & D32S8 compaction */
    for (uint32_t fmt : {0x0Du, 0x0Eu, 0x29u, 0x2Au, 0x2Bu}) {
        const auto d = DecodeTicFormat(make_tic(fmt, 2u, 3u, false, 1u).data());
        if (d.vk_format != VK_FORMAT_D24_UNORM_S8_UINT || d.aspect != VK_IMAGE_ASPECT_DEPTH_BIT) return 5;
    }
    if (DecodeTicFormat(make_tic(0x2Fu, 7u, 3u, false, 1u).data()).vk_format != VK_FORMAT_D32_SFLOAT) return 6;
    {
        const auto d = DecodeTicFormat(make_tic(0x30u, 7u, 3u, false, 1u).data());
        if (d.vk_format != VK_FORMAT_D32_SFLOAT || d.block_bytes != 8u ||
            !d.compact_d32s8_to_d32 || d.aspect != VK_IMAGE_ASPECT_DEPTH_BIT) return 7;
    }
    if (DecodeTicFormat(make_tic(0x3Au, 2u, 3u, false, 1u).data()).vk_format != VK_FORMAT_D16_UNORM) return 8;

    /* R32, BC6H, 16-bit packed, BC7, G8R8, R16, R8, E5B9G9R9, B10G11R11 */
    if (DecodeTicFormat(make_tic(0x0Fu, 7u, 3u, false, 1u).data()).vk_format != VK_FORMAT_R32_SFLOAT) return 9;
    if (DecodeTicFormat(make_tic(0x0Fu, 4u, 3u, false, 1u).data()).vk_format != VK_FORMAT_R32_UINT) return 10;
    if (DecodeTicFormat(make_tic(0x10u, 7u, 3u, false, 1u).data()).vk_format != VK_FORMAT_BC6H_SFLOAT_BLOCK) return 11;
    if (DecodeTicFormat(make_tic(0x11u, 7u, 3u, false, 1u).data()).vk_format != VK_FORMAT_BC6H_UFLOAT_BLOCK) return 12;
    if (DecodeTicFormat(make_tic(0x12u, 2u, 3u, false, 1u).data()).vk_format != VK_FORMAT_R4G4B4A4_UNORM_PACK16) return 13;
    if (DecodeTicFormat(make_tic(0x14u, 2u, 3u, false, 1u).data()).vk_format != VK_FORMAT_A1R5G5B5_UNORM_PACK16) return 14;
    if (DecodeTicFormat(make_tic(0x15u, 2u, 3u, false, 1u).data()).vk_format != VK_FORMAT_R5G6B5_UNORM_PACK16) return 15;
    if (DecodeTicFormat(make_tic(0x17u, 2u, 3u, true, 1u).data()).vk_format != VK_FORMAT_BC7_SRGB_BLOCK) return 16;
    if (DecodeTicFormat(make_tic(0x18u, 2u, 3u, false, 1u).data()).vk_format != VK_FORMAT_R8G8_UNORM) return 17;
    if (DecodeTicFormat(make_tic(0x1Bu, 7u, 3u, false, 1u).data()).vk_format != VK_FORMAT_R16_SFLOAT) return 18;
    if (DecodeTicFormat(make_tic(0x1Du, 2u, 3u, false, 1u).data()).vk_format != VK_FORMAT_R8_UNORM ||
        DecodeTicFormat(make_tic(0x1Du, 2u, 3u, false, 1u).data()).block_bytes != 1u) return 19;
    if (DecodeTicFormat(make_tic(0x20u, 7u, 3u, false, 1u).data()).vk_format != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) return 20;
    if (DecodeTicFormat(make_tic(0x21u, 7u, 3u, false, 1u).data()).vk_format != VK_FORMAT_B10G11R11_UFLOAT_PACK32) return 21;

    /* ASTC exact format code table (0x40..0x46, 0x50..0x57) */
    struct AstcExpect { uint32_t fmt; uint32_t bw; uint32_t bh; VkFormat unorm; VkFormat srgb; };
    const AstcExpect astc_cases[] = {
        {0x40u, 4u, 4u, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_ASTC_4x4_SRGB_BLOCK},
        {0x41u, 5u, 5u, VK_FORMAT_ASTC_5x5_UNORM_BLOCK, VK_FORMAT_ASTC_5x5_SRGB_BLOCK},
        {0x42u, 6u, 6u, VK_FORMAT_ASTC_6x6_UNORM_BLOCK, VK_FORMAT_ASTC_6x6_SRGB_BLOCK},
        {0x44u, 8u, 8u, VK_FORMAT_ASTC_8x8_UNORM_BLOCK, VK_FORMAT_ASTC_8x8_SRGB_BLOCK},
        {0x45u, 10u, 10u, VK_FORMAT_ASTC_10x10_UNORM_BLOCK, VK_FORMAT_ASTC_10x10_SRGB_BLOCK},
        {0x46u, 12u, 12u, VK_FORMAT_ASTC_12x12_UNORM_BLOCK, VK_FORMAT_ASTC_12x12_SRGB_BLOCK},
        {0x50u, 5u, 4u, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, VK_FORMAT_ASTC_5x4_SRGB_BLOCK},
        {0x51u, 6u, 5u, VK_FORMAT_ASTC_6x5_UNORM_BLOCK, VK_FORMAT_ASTC_6x5_SRGB_BLOCK},
        {0x52u, 8u, 6u, VK_FORMAT_ASTC_8x6_UNORM_BLOCK, VK_FORMAT_ASTC_8x6_SRGB_BLOCK},
        {0x53u, 10u, 8u, VK_FORMAT_ASTC_10x8_UNORM_BLOCK, VK_FORMAT_ASTC_10x8_SRGB_BLOCK},
        {0x54u, 12u, 10u, VK_FORMAT_ASTC_12x10_UNORM_BLOCK, VK_FORMAT_ASTC_12x10_SRGB_BLOCK},
        {0x55u, 8u, 5u, VK_FORMAT_ASTC_8x5_UNORM_BLOCK, VK_FORMAT_ASTC_8x5_SRGB_BLOCK},
        {0x56u, 10u, 5u, VK_FORMAT_ASTC_10x5_UNORM_BLOCK, VK_FORMAT_ASTC_10x5_SRGB_BLOCK},
        {0x57u, 10u, 6u, VK_FORMAT_ASTC_10x6_UNORM_BLOCK, VK_FORMAT_ASTC_10x6_SRGB_BLOCK},
    };
    for (const auto &c : astc_cases) {
        const auto du = DecodeTicFormat(make_tic(c.fmt, 2u, 3u, false, 1u).data());
        const auto ds = DecodeTicFormat(make_tic(c.fmt, 2u, 3u, true, 1u).data());
        if (du.block_w != c.bw || du.block_h != c.bh || du.block_bytes != 16u ||
            du.vk_format != c.unorm || ds.vk_format != c.srgb) return 22;
    }

    /* DecodeTicTextureType + MapTicSwizzle */
    if (DecodeTicTextureType(make_tic(0x08u, 2u, 0u, false, 1u).data()) != Shader::TextureType::Buffer) return 23;
    if (DecodeTicTextureType(make_tic(0x00u, 0u, 0u, false, 0u).data()) != Shader::TextureType::Color1D) return 24;
    if (DecodeTicTextureType(make_tic(0x08u, 2u, 3u, false, 3u).data()) != Shader::TextureType::ColorCube) return 25;
    if (DecodeTicTextureType(make_tic(0x08u, 2u, 3u, false, 8u).data()) != Shader::TextureType::ColorArrayCube) return 26;

    if (MapTicSwizzle(0u, false) != VK_COMPONENT_SWIZZLE_ZERO ||
        MapTicSwizzle(2u, false) != VK_COMPONENT_SWIZZLE_R ||
        MapTicSwizzle(3u, false) != VK_COMPONENT_SWIZZLE_G ||
        MapTicSwizzle(3u, true) != VK_COMPONENT_SWIZZLE_R ||
        MapTicSwizzle(4u, false) != VK_COMPONENT_SWIZZLE_B ||
        MapTicSwizzle(5u, false) != VK_COMPONENT_SWIZZLE_A ||
        MapTicSwizzle(6u, false) != VK_COMPONENT_SWIZZLE_ONE ||
        MapTicSwizzle(7u, false) != VK_COMPONENT_SWIZZLE_ONE) return 27;

    if (MapMaxwellRtFormatPure(0xCAu) != VK_FORMAT_R16G16B16A16_SFLOAT ||
        MapMaxwellRtFormatPure(0xE0u) != VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
        MapMaxwellRtFormatPure(0xD1u) != VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
        MapMaxwellRtFormatPure(0xF2u) != VK_FORMAT_R16_SFLOAT ||
        MapMaxwellRtFormatPure(0xEEu) != VK_FORMAT_R16_UNORM ||
        MapMaxwellRtFormatPure(0xC7u) != VK_FORMAT_R8G8B8A8_UNORM ||
        MapMaxwellRtFormatPure(0xD6u) != VK_FORMAT_R8G8B8A8_SRGB ||
        MapMaxwellRtFormatPure(0xD6u, true) != VK_FORMAT_R8G8B8A8_SRGB ||
        MapMaxwellRtFormatPure(0xD6u, false) != VK_FORMAT_R8G8B8A8_UNORM ||
        MapMaxwellRtFormatPure(0xD0u, true) != VK_FORMAT_R8G8B8A8_SRGB ||
        MapMaxwellRtFormatPure(0xD0u, false) != VK_FORMAT_R8G8B8A8_UNORM ||
        MapMaxwellRtFormatPure(0xE7u, true) != VK_FORMAT_R8G8B8A8_SRGB ||
        MapMaxwellRtFormatPure(0xE7u, false) != VK_FORMAT_R8G8B8A8_UNORM ||
        MapMaxwellRtFormatPure(0xC0u) != VK_FORMAT_R32G32B32A32_SFLOAT ||
        MapMaxwellRtFormatPure(0xCBu) != VK_FORMAT_R32G32_SFLOAT ||
        MapMaxwellRtFormatPure(0xDEu) != VK_FORMAT_R16G16_SFLOAT ||
        MapMaxwellRtFormatPure(0xE5u) != VK_FORMAT_R32_SFLOAT ||
        MapMaxwellRtFormatPure(0xE8u) != VK_FORMAT_R5G6B5_UNORM_PACK16 ||
        MapMaxwellRtFormatPure(0xF3u) != VK_FORMAT_R8_UNORM) return 28;

    /* MaxwellRtFormatBpp (16, 8, 4, 2, 1 byte-per-pixel RT formats) */
    if (MaxwellRtFormatBpp(0xC0u) != 16u ||
        MaxwellRtFormatBpp(0xC3u) != 16u ||
        MaxwellRtFormatBpp(0xCAu) != 8u ||
        MaxwellRtFormatBpp(0xCBu) != 8u ||
        MaxwellRtFormatBpp(0xE8u) != 2u ||
        MaxwellRtFormatBpp(0xEEu) != 2u ||
        MaxwellRtFormatBpp(0xF2u) != 2u ||
        MaxwellRtFormatBpp(0xF3u) != 1u ||
        MaxwellRtFormatBpp(0xC7u) != 4u ||
        MaxwellRtFormatBpp(0xD6u) != 4u) return 31;

    /* MapMaxwellCompareToShader D3D (1..8) + GL (0x0200..0x0207) */
    const Shader::CompareFunction cmp_expected[8] = {
        Shader::CompareFunction::Never,
        Shader::CompareFunction::Less,
        Shader::CompareFunction::Equal,
        Shader::CompareFunction::LessThanEqual,
        Shader::CompareFunction::Greater,
        Shader::CompareFunction::NotEqual,
        Shader::CompareFunction::GreaterThanEqual,
        Shader::CompareFunction::Always,
    };
    for (uint32_t i = 0u; i < 8u; i++) {
        if (MapMaxwellCompareToShader(1u + i) != cmp_expected[i] ||
            MapMaxwellCompareToShader(0x0200u + i) != cmp_expected[i]) {
            return 29;
        }
    }

    /* MapMaxwellVertexAttribFormat 0x18u, 0x31u..0x34u, 0x13u, 0x05u */
    if (MapMaxwellVertexAttribFormat(0x18u, 0u) != VK_FORMAT_R8G8_UNORM ||
        MapMaxwellVertexAttribFormat(0x18u, 1u) != VK_FORMAT_R8G8_SNORM ||
        MapMaxwellVertexAttribFormat(0x18u, 3u) != VK_FORMAT_R8G8_SINT ||
        MapMaxwellVertexAttribFormat(0x18u, 4u) != VK_FORMAT_R8G8_UINT ||
        MapMaxwellVertexAttribFormat(0x18u, 7u) != VK_FORMAT_R8G8_UNORM ||
        MapMaxwellVertexAttribFormat(0x32u, 0u) != VK_FORMAT_R8G8_UNORM ||
        MapMaxwellVertexAttribFormat(0x31u, 7u) != VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
        MapMaxwellVertexAttribFormat(0x31u, 2u) != VK_FORMAT_R8G8B8A8_UNORM ||
        MapMaxwellVertexAttribFormat(0x34u, 0u) != VK_FORMAT_R8_UNORM ||
        MapMaxwellVertexAttribFormat(0x33u, 1u) != VK_FORMAT_R8G8B8A8_SNORM ||
        MapMaxwellVertexAttribFormat(0x13u, 2u) != VK_FORMAT_R8G8B8_UNORM ||
        MapMaxwellVertexAttribFormat(0x05u, 7u) != VK_FORMAT_R16G16B16_SFLOAT) {
        return 30;
    }

    std::printf("HOST_CPP_TIC_FMT_SWIZZLE_OK\n");
    return 0;
}
"""
        cpp_src = harness_head + "\n" + tic_struct + "\n" + tic_funcs + "\n" + rt_fmt_func + "\n" + cmp_shader_func + "\n" + vfmt_func + "\n" + harness_tail

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "host_tic_test.cpp"
            cpp_path.write_text(cpp_src, encoding="utf-8")

            if sys.platform == "win32":
                vcvars = self._find_msvc_vcvars()
                if not vcvars:
                    self.skipTest("MSVC vcvars64.bat not found")
                exe_path = tdp / "host_tic_test.exe"
                build_cmd = (
                    f'"{vcvars}" >nul && cl /nologo /std:c++20 /utf-8 /EHsc /W4 '
                    f'/DFMT_HEADER_ONLY /DVK_NO_PROTOTYPES '
                    f'/I"{RUNNER_DIR / "third_party"}" '
                    f'/I"{RUNNER_DIR / "third_party" / "eden_common"}" '
                    f'/I"{RUNNER_DIR / "third_party" / "fmt"}" '
                    f'/I"{RUNNER_DIR / "third_party" / "boost"}" '
                    f'"{cpp_path}" /Fe:"{exe_path}"'
                )
                subprocess.check_call(build_cmd, shell=True, cwd=td)
                out = subprocess.check_output([str(exe_path)], text=True)
                self.assertIn("HOST_CPP_TIC_FMT_SWIZZLE_OK", out)
            else:
                cxx = shutil.which("g++") or shutil.which("c++")
                if not cxx:
                    self.skipTest("No C++ compiler available")
                bin_path = tdp / "host_tic_test"
                subprocess.check_call([
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-DFMT_HEADER_ONLY", "-DVK_NO_PROTOTYPES",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path), "-o", str(bin_path),
                ])
                out = subprocess.check_output([str(bin_path)], text=True)
                self.assertIn("HOST_CPP_TIC_FMT_SWIZZLE_OK", out)

    def test_r8_blocklinear_swizzle_blend_sampler_binding_on_gpu(self) -> None:
        if sys.platform == "win32":
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            try:
                zig_bin = mod.discover_zig()
            except FileNotFoundError:
                self.skipTest("Zig not found on Windows")
            obj_dir = RUNNER_DIR / "build_obj_win"
        else:
            cxx = shutil.which("g++") or shutil.which("c++")
            if not cxx:
                self.skipTest("No C++ compiler available")
            obj_dir = RUNNER_DIR / "build_obj"

        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")

        objs = [
            str(p)
            for p in sorted(obj_dir.rglob("*.o"))
            if p.name != "main.o"
        ]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        harness = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"
#include "shader_recompiler/program_header.h"

namespace {
constexpr u64 kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;

constexpr u64 EncAld128(u32 dst, u32 off) {
    return (0xEFD8ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncAst128(u32 off, u32 src) {
    return (0xEFF0ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | src;
}
constexpr u64 EncIpa(u32 dst, u32 attr) {
    return (0xE0ULL << 56) | (u64(attr & 0xFFu) << 30) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncTexs2d(u32 da, u32 db, u32 u, u32 v, u32 cbuf_off_w) {
    return (0xD850ULL << 48) | (u64(cbuf_off_w & 0x1FFFu) << 36) |
           (u64(db & 0xFFu) << 28) | (u64(v & 0xFFu) << 20) |
           kPredTrue | (u64(u & 0xFFu) << 8) | da;
}
constexpr u64 EncExit() {
    return (0xE300ULL << 48) | kPredTrue | 15ULL;
}
uint32_t PbInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v, uint32_t sub = 0) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t FBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
uint32_t PackAttr(uint32_t stream, uint32_t off, uint32_t sz, uint32_t type) {
    return (stream & 0x1Fu) | ((off & 0x3FFFu) << 7) | ((sz & 0x3Fu) << 21) | ((type & 7u) << 27);
}
uint64_t MakeGpfifoEntry(uint64_t gpu_va, uint32_t words) {
    return (gpu_va & 0xFFFFFFFFFCULL) | (static_cast<uint64_t>(words & 0x1FFFFFu) << 42);
}

struct GmmuMap {
    uint64_t gpu_base;
    uint64_t guest_base_off;
    uint64_t size;
};

bool TestGmmuResolve(void *ud, uint64_t gpu_va, uint64_t len, uint64_t *out_guest_va) {
    auto *maps = static_cast<std::vector<GmmuMap> *>(ud);
    for (const auto &m : *maps) {
        if (gpu_va >= m.gpu_base && len <= m.size && (gpu_va - m.gpu_base) <= m.size - len) {
            *out_guest_va = m.guest_base_off + (gpu_va - m.gpu_base);
            return true;
        }
    }
    return false;
}
} // namespace

int main() {
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;

    constexpr size_t kArenaSize = 512u * 1024u;
    std::vector<uint8_t> arena(kArenaSize, 0u);
    std::vector<GmmuMap> gmmu_maps = {
        {0x400000000ULL, 0x0ULL, kArenaSize},
    };
    const uint64_t G = 0x400000000ULL;

    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(arena.data() + 0x0000, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 8> vs_words = {
        kCtrlNoDep, EncAld128(0, 0x80), EncAld128(4, 0x90), EncAst128(0x70, 0),
        kCtrlNoDep, EncAst128(0x80, 4), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(arena.data() + 0x1000, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_words = {
        kCtrlNoDep, EncIpa(4, 32), EncIpa(5, 33), EncTexs2d(0, 2, 4, 5, 0),
        kCtrlNoDep, EncExit(), 0ULL, 0ULL,
    };
    std::memcpy(arena.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    struct Vert { float pos[4]; float uv[4]; };
    /* Left half: u = 0.25 -> texel x=0 (0xC8); Right half: u = 1.25 -> Repeat wraps to x=0 (0xC8), Clamp gives x=1 (0x00) */
    const std::array<Vert, 4> q_left = {{
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {0.25f, 0.25f, 0.0f, 0.0f}},
        {{-1.0f,  1.0f, 0.0f, 1.0f}, {0.25f, 0.25f, 0.0f, 0.0f}},
        {{ 0.0f,  1.0f, 0.0f, 1.0f}, {0.25f, 0.25f, 0.0f, 0.0f}},
        {{ 0.0f, -1.0f, 0.0f, 1.0f}, {0.25f, 0.25f, 0.0f, 0.0f}},
    }};
    const std::array<Vert, 4> q_right = {{
        {{ 0.0f, -1.0f, 0.0f, 1.0f}, {1.25f, 0.25f, 0.0f, 0.0f}},
        {{ 0.0f,  1.0f, 0.0f, 1.0f}, {1.25f, 0.25f, 0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1.25f, 0.25f, 0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1.25f, 0.25f, 0.0f, 0.0f}},
    }};
    std::memcpy(arena.data() + 0x2000, q_left.data(), sizeof(q_left));
    std::memcpy(arena.data() + 0x2100, q_right.data(), sizeof(q_right));
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    std::memcpy(arena.data() + 0x2400, idx, sizeof(idx));

    /* 2x2 R8 BlockLinear texture at +0x5000 (GOB offsets: (0,0)=0, (1,0)=1, (0,1)=16, (1,1)=17) */
    uint8_t *bl = arena.data() + 0x5000;
    bl[0] = 0xC8u;
    bl[1] = 0x00u;
    bl[16] = 0xC8u;
    bl[17] = 0x00u;

    /* TIC[1] at +0x4020: fmt=0x1D (R8), UNORM(2), Swizzle=(R=2,R=2,R=2,ONE_FLOAT=7), hv=3 (BlockLinear), 2x2 */
    const uint32_t tic1[8] = {
        0x1Du | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) |
            (2u << 19) | (2u << 22) | (2u << 25) | (7u << 28),
        static_cast<uint32_t>((G + 0x5000ULL) & 0xFFFFFFFFULL),
        static_cast<uint32_t>(((G + 0x5000ULL) >> 32) & 0xFFFFu) | (3u << 21),
        0u,
        1u | (1u << 23),
        1u,
        0u,
        0u,
    };
    /* TSC[0] = ClampToEdge(2), TSC[1] = Repeat(0) */
    const uint32_t tsc0[8] = {(2u << 6) | (2u << 3) | 2u, (1u << 4) | 1u, 0u, 0u, 0u, 0u, 0u, 0u};
    const uint32_t tsc1[8] = {0u, (1u << 4) | 1u, 0u, 0u, 0u, 0u, 0u, 0u};
    std::memcpy(arena.data() + 0x4020, tic1, sizeof(tic1));
    std::memcpy(arena.data() + 0x4100, tsc0, sizeof(tsc0));
    std::memcpy(arena.data() + 0x4120, tsc1, sizeof(tsc1));

    /* Handle at c[2][0]: tic_idx=1, handle bits [31:20]=0 (would hit Clamp TSC[0] unless 0x048D=1) */
    const uint32_t handle = 1u;
    std::memcpy(arena.data() + 0x3000, &handle, sizeof(handle));

    std::vector<uint32_t> pb;
    auto push = [&](uint32_t w) { pb.push_back(w); };

    push(PbInc(0x0200u, 5u));
    push(static_cast<uint32_t>((G + 0x10000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x10000ULL) & 0xFFFFFFFFULL));
    push(64u); push(64u); push(0xC7u);
    /* Clear color (0, 0, 0, 0.5) */
    push(PbInc(0x0360u, 4u)); push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(0.5f));
    push(PbImm(0x0674u, 0x3Fu));

    /* SamplerBinding = ViaHeaderBinding (0x048D = 1), BlendPerTarget = 1 (0x04B9 = 1) */
    push(PbImm(0x048Du, 1u));
    push(PbImm(0x04B9u, 1u));
    push(PbImm(0x04D8u, 1u));

    push(PbImm(0x0982u, 2u));
    push(PbInc(0x0557u, 3u));
    push(static_cast<uint32_t>((G + 0x4100ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4100ULL) & 0xFFFFFFFFULL));
    push(2u);
    push(PbInc(0x055Du, 3u));
    push(static_cast<uint32_t>((G + 0x4000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4000ULL) & 0xFFFFFFFFULL));
    push(2u);
    push(PbInc(0x0582u, 2u));
    push(static_cast<uint32_t>((G + 0x0000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x0000ULL) & 0xFFFFFFFFULL));
    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0000u);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);
    push(PbInc(0x08E0u, 3u)); push(256u);
    push(static_cast<uint32_t>((G + 0x3000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x3000ULL) & 0xFFFFFFFFULL));
    push(PbImm(0x0924u, (2u << 4) | 1u));

    push(PbInc(0x0458u, 2u));
    push(PackAttr(0u, 0u, 0x01u, 7u));
    push(PackAttr(0u, 16u, 0x01u, 7u));

    /* Draw 1 (left half): BlendPerTarget RT0 alpha_src=ZERO(0x4000), alpha_dst=ONE(0x4001) via 0x0786 -> A=128 */
    push(PbInc(0x0780u, 7u));
    push(1u);      /* separate_alpha */
    push(1u);      /* color_op = ADD */
    push(0x4001u); /* color_src = ONE */
    push(0x4000u); /* color_dst = ZERO */
    push(1u);      /* alpha_op = ADD */
    push(0x4000u); /* alpha_src = ZERO */
    push(0x4001u); /* alpha_dst = ONE (0x0786) */

    push(PbInc(0x0700u, 4u));
    push((1u << 12) | 32u);
    push(static_cast<uint32_t>((G + 0x2000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x2000ULL) & 0xFFFFFFFFULL));
    push(0u);
    push(PbInc(0x07C0u, 2u));
    push(static_cast<uint32_t>((G + 0x2000ULL + sizeof(q_left) - 1u) >> 32));
    push(static_cast<uint32_t>((G + 0x2000ULL + sizeof(q_left) - 1u) & 0xFFFFFFFFULL));
    push(PbImm(0x0586u, 4u));
    push(PbInc(0x05F2u, 7u));
    push(static_cast<uint32_t>((G + 0x2400ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x2400ULL) & 0xFFFFFFFFULL));
    push(0u); push(sizeof(idx)); push(1u); push(0u); push(6u);
    push(PbImm(0x0585u, 0u));

    /* Draw 2 (right half): BlendPerTarget RT0 alpha_dst=ZERO(0x4000) via 0x0786 -> A=0, UV=1.25 tests TSC[1] */
    push(PbInc(0x0786u, 1u));
    push(0x4000u); /* alpha_dst = ZERO */
    push(PbInc(0x0700u, 4u));
    push((1u << 12) | 32u);
    push(static_cast<uint32_t>((G + 0x2100ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x2100ULL) & 0xFFFFFFFFULL));
    push(0u);
    push(PbInc(0x07C0u, 2u));
    push(static_cast<uint32_t>((G + 0x2100ULL + sizeof(q_right) - 1u) >> 32));
    push(static_cast<uint32_t>((G + 0x2100ULL + sizeof(q_right) - 1u) & 0xFFFFFFFFULL));
    push(PbImm(0x0586u, 4u));
    push(PbInc(0x05F2u, 7u));
    push(static_cast<uint32_t>((G + 0x2400ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x2400ULL) & 0xFFFFFFFFULL));
    push(0u); push(sizeof(idx)); push(1u); push(0u); push(6u);
    push(PbImm(0x0585u, 0u));

    std::memcpy(arena.data() + 0x6000, pb.data(), pb.size() * sizeof(uint32_t));
    const uint64_t gpfifo[1] = {
        MakeGpfifoEntry(G + 0x6000ULL, static_cast<uint32_t>(pb.size())),
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) return 11;
    edenvk_set_gmmu_resolver(gpu, TestGmmuResolve, &gmmu_maps);

    int rc = 12;
    if (edenvk_maxwell_gpu_submit_gpfifo(gpu, gpfifo, 1u) == 0 &&
        edenvk_maxwell_gpu_present(gpu, 0u) == 0) {
        const uint8_t *rt = arena.data() + 0x10000;
        const uint8_t *pl = rt + (32u * 64u + 16u) * 4u;
        const uint8_t *pr = rt + (32u * 64u + 48u) * 4u;
        auto diff = [](uint8_t a, uint8_t b) -> uint32_t {
            return static_cast<uint32_t>(a > b ? (a - b) : (b - a));
        };
        const bool left_grey = (pl[0] >= 180u && pl[1] >= 180u && pl[2] >= 180u &&
                                diff(pl[0], pl[1]) <= 3u && diff(pl[1], pl[2]) <= 3u);
        const bool right_grey = (pr[0] >= 180u && pr[1] >= 180u && pr[2] >= 180u &&
                                 diff(pr[0], pr[1]) <= 3u && diff(pr[1], pr[2]) <= 3u);
        const bool alpha_one_ok = diff(pl[3], 128u) <= 3u;
        const bool alpha_zero_ok = pr[3] <= 3u;
        if (left_grey && right_grey && alpha_one_ok && alpha_zero_ok) {
            std::printf("R8_BL_SWIZZLE_BLEND_SAMPLER_OK pl=%u,%u,%u,%u pr=%u,%u,%u,%u\n",
                        pl[0], pl[1], pl[2], pl[3], pr[0], pr[1], pr[2], pr[3]);
            rc = 0;
        } else {
            std::fprintf(stderr, "Mismatch pl=%u,%u,%u,%u pr=%u,%u,%u,%u\n",
                         pl[0], pl[1], pl[2], pl[3], pr[0], pr[1], pr[2], pr[3]);
            rc = 13;
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "r8_swizzle_blend_sampler_test.cpp"
            cpp_path.write_text(harness, encoding="utf-8")

            if sys.platform == "win32":
                rsp_path = tdp / "objs.rsp"
                rsp_path.write_text(
                    "\n".join(Path(p).as_posix() for p in objs) + "\n",
                    encoding="utf-8",
                )
                bin_path = tdp / "r8_swizzle_blend_sampler_test.exe"
                cmd = [
                    str(zig_bin),
                    "c++",
                    "-target", "x86_64-windows-gnu",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN",
                    "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    f"@{rsp_path.as_posix()}",
                    "-luser32", "-lkernel32", "-lole32", "-lwinmm", "-luuid", "-lgdi32",
                    "-o", str(bin_path),
                ]
            else:
                bin_path = tdp / "r8_swizzle_blend_sampler_test"
                cmd = [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    *objs,
                    "-ldl", "-lm",
                    "-o", str(bin_path),
                ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_path)], text=True)
            self.assertIn("R8_BL_SWIZZLE_BLEND_SAMPLER_OK", out)

    def test_depth_only_rt_and_sequential_mrt_clear_on_gpu(self) -> None:
        if sys.platform == "win32":
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            try:
                zig_bin = mod.discover_zig()
            except FileNotFoundError:
                self.skipTest("Zig not found on Windows")
            obj_dir = RUNNER_DIR / "build_obj_win"
        else:
            cxx = shutil.which("g++") or shutil.which("c++")
            if not cxx:
                self.skipTest("No C++ compiler available")
            obj_dir = RUNNER_DIR / "build_obj"

        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")

        objs = [
            str(p)
            for p in sorted(obj_dir.rglob("*.o"))
            if p.name != "main.o"
        ]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        harness = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"
#include "shader_recompiler/program_header.h"

namespace {
constexpr u64 kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;

constexpr u64 EncAld128(u32 dst, u32 off) {
    return (0xEFD8ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncAst128(u32 off, u32 src) {
    return (0xEFF0ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | src;
}
constexpr u64 EncIpa(u32 dst, u32 attr) {
    return (0xE0ULL << 56) | (u64(attr & 0xFFu) << 30) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncTexs2d(u32 da, u32 db, u32 u, u32 v, u32 cbuf_off_w) {
    return (0xD850ULL << 48) | (u64(cbuf_off_w & 0x1FFFu) << 36) |
           (u64(db & 0xFFu) << 28) | (u64(v & 0xFFu) << 20) |
           kPredTrue | (u64(u & 0xFFu) << 8) | da;
}
constexpr u64 EncExit() {
    return (0xE300ULL << 48) | kPredTrue | 15ULL;
}
uint32_t PbInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v, uint32_t sub = 0) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t FBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
uint32_t PackAttr(uint32_t stream, uint32_t off, uint32_t sz, uint32_t type) {
    return (stream & 0x1Fu) | ((off & 0x3FFFu) << 7) | ((sz & 0x3Fu) << 21) | ((type & 7u) << 27);
}
uint64_t MakeGpfifoEntry(uint64_t gpu_va, uint32_t words) {
    return (gpu_va & 0xFFFFFFFFFCULL) | (static_cast<uint64_t>(words & 0x1FFFFFu) << 42);
}

struct GmmuMap {
    uint64_t gpu_base;
    uint64_t guest_base_off;
    uint64_t size;
};

bool TestGmmuResolve(void *ud, uint64_t gpu_va, uint64_t len, uint64_t *out_guest_va) {
    auto *maps = static_cast<std::vector<GmmuMap> *>(ud);
    for (const auto &m : *maps) {
        if (gpu_va >= m.gpu_base && len <= m.size && (gpu_va - m.gpu_base) <= m.size - len) {
            *out_guest_va = m.guest_base_off + (gpu_va - m.gpu_base);
            return true;
        }
    }
    return false;
}
} // namespace

int main() {
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;

    constexpr size_t kArenaSize = 512u * 1024u;
    std::vector<uint8_t> arena(kArenaSize, 0u);
    std::vector<GmmuMap> gmmu_maps = {
        {0x400000000ULL, 0x0ULL, kArenaSize},
    };
    const uint64_t G = 0x400000000ULL;

    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(arena.data() + 0x0000, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 8> vs_words = {
        kCtrlNoDep, EncAld128(0, 0x80), EncAld128(4, 0x90), EncAst128(0x70, 0),
        kCtrlNoDep, EncAst128(0x80, 4), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(arena.data() + 0x1000, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_words = {
        kCtrlNoDep, EncIpa(4, 32), EncIpa(5, 33), EncTexs2d(0, 2, 4, 5, 0),
        kCtrlNoDep, EncExit(), 0ULL, 0ULL,
    };
    std::memcpy(arena.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    struct Vert { float pos[4]; float uv[4]; };
    const std::array<Vert, 4> q_left = {{
        {{-1.0f, -1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{-1.0f,  1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 0.0f,  1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 0.0f, -1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
    }};
    const std::array<Vert, 4> q_right = {{
        {{ 0.0f, -1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 0.0f,  1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
    }};
    const std::array<Vert, 4> q_full = {{
        {{-1.0f, -1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{-1.0f,  1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.25f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
    }};
    std::memcpy(arena.data() + 0x2000, q_left.data(), sizeof(q_left));
    std::memcpy(arena.data() + 0x2100, q_right.data(), sizeof(q_right));
    std::memcpy(arena.data() + 0x2200, q_full.data(), sizeof(q_full));
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    std::memcpy(arena.data() + 0x2400, idx, sizeof(idx));

    auto make_tic_rt = [&](uint64_t va, uint32_t fmt, uint32_t type, uint32_t a_swiz, uint32_t g_swiz, uint32_t b_swiz) {
        std::array<uint32_t, 8> tic{};
        tic[0] = fmt | (type << 7) | (type << 10) | (type << 13) | (type << 16) |
                 (2u << 19) | (g_swiz << 22) | (b_swiz << 25) | (a_swiz << 28);
        tic[1] = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        tic[2] = static_cast<uint32_t>((va >> 32) & 0xFFFFu) | (3u << 21);
        tic[4] = 63u | (1u << 23);
        tic[5] = 63u;
        return tic;
    };
    const auto tic0 = make_tic_rt(G + 0x10000ULL, 0x08u, 2u, 5u, 3u, 4u); /* RT0 RGBA8 */
    const auto tic1 = make_tic_rt(G + 0x18000ULL, 0x08u, 2u, 5u, 3u, 4u); /* RT1 RGBA8 */
    const auto tic2 = make_tic_rt(G + 0x30000ULL, 0x2Fu, 7u, 7u, 2u, 2u); /* Depth D32F -> (R,R,R,1) */
    std::memcpy(arena.data() + 0x4000, tic0.data(), sizeof(tic0));
    std::memcpy(arena.data() + 0x4020, tic1.data(), sizeof(tic1));
    std::memcpy(arena.data() + 0x4040, tic2.data(), sizeof(tic2));

    const uint32_t tsc[8] = {(2u << 6) | (2u << 3) | 2u, (1u << 4) | 1u, 0u, 0u, 0u, 0u, 0u, 0u};
    std::memcpy(arena.data() + 0x4100, tsc, sizeof(tsc));
    std::memcpy(arena.data() + 0x4120, tsc, sizeof(tsc));
    std::memcpy(arena.data() + 0x4140, tsc, sizeof(tsc));

    const uint32_t h0 = 0u, h1 = 1u, h2 = 2u;
    std::memcpy(arena.data() + 0x3000, &h0, sizeof(h0));
    std::memcpy(arena.data() + 0x3100, &h1, sizeof(h1));
    std::memcpy(arena.data() + 0x3200, &h2, sizeof(h2));

    std::vector<uint32_t> pb;
    auto push = [&](uint32_t w) { pb.push_back(w); };
    auto emit_draw = [&](uint64_t vb_va, uint32_t vb_sz) {
        push(PbInc(0x0700u, 4u));
        push((1u << 12) | 32u);
        push(static_cast<uint32_t>(vb_va >> 32));
        push(static_cast<uint32_t>(vb_va & 0xFFFFFFFFULL));
        push(0u);
        push(PbInc(0x07C0u, 2u));
        push(static_cast<uint32_t>((vb_va + vb_sz - 1u) >> 32));
        push(static_cast<uint32_t>((vb_va + vb_sz - 1u) & 0xFFFFFFFFULL));
        push(PbImm(0x0586u, 4u));
        push(PbInc(0x05F2u, 7u));
        push(static_cast<uint32_t>((G + 0x2400ULL) >> 32));
        push(static_cast<uint32_t>((G + 0x2400ULL) & 0xFFFFFFFFULL));
        push(0u); push(sizeof(idx)); push(1u); push(0u); push(6u);
        push(PbImm(0x0585u, 0u));
    };

    /* 1. Sequential MRT clear: RT0=Red, RT1=Green */
    push(PbInc(0x0200u, 5u));
    push(static_cast<uint32_t>((G + 0x10000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x10000ULL) & 0xFFFFFFFFULL));
    push(64u); push(64u); push(0xC7u);
    push(PbInc(0x0210u, 5u));
    push(static_cast<uint32_t>((G + 0x18000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x18000ULL) & 0xFFFFFFFFULL));
    push(64u); push(64u); push(0xC7u);
    push(PbImm(0x0487u, 2u));
    push(PbInc(0x0360u, 4u)); push(FBits(1.0f)); push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(1.0f));
    push(PbImm(0x0674u, (0u << 6) | 0x3Cu));
    push(PbInc(0x0360u, 4u)); push(FBits(0.0f)); push(FBits(1.0f)); push(FBits(0.0f)); push(FBits(1.0f));
    push(PbImm(0x0674u, (1u << 6) | 0x3Cu));

    /* 2. Composite RT0 & RT1 into RT2 (+0x20000) via RT cache attachment sampling */
    push(PbImm(0x048Du, 1u));
    push(PbImm(0x0982u, 2u));
    push(PbInc(0x0557u, 3u));
    push(static_cast<uint32_t>((G + 0x4100ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4100ULL) & 0xFFFFFFFFULL));
    push(3u);
    push(PbInc(0x055Du, 3u));
    push(static_cast<uint32_t>((G + 0x4000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4000ULL) & 0xFFFFFFFFULL));
    push(3u);
    push(PbInc(0x0582u, 2u));
    push(static_cast<uint32_t>((G + 0x0000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x0000ULL) & 0xFFFFFFFFULL));
    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0000u);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);
    push(PbInc(0x0458u, 2u));
    push(PackAttr(0u, 0u, 0x01u, 7u));
    push(PackAttr(0u, 16u, 0x01u, 7u));

    push(PbInc(0x0200u, 5u));
    push(static_cast<uint32_t>((G + 0x20000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x20000ULL) & 0xFFFFFFFFULL));
    push(64u); push(64u); push(0xC7u);
    push(PbImm(0x0487u, 1u));
    push(PbInc(0x0360u, 4u)); push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(1.0f));
    push(PbImm(0x0674u, 0x3Cu));

    push(PbInc(0x08E0u, 3u)); push(256u);
    push(static_cast<uint32_t>((G + 0x3000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x3000ULL) & 0xFFFFFFFFULL));
    push(PbImm(0x0924u, (2u << 4) | 1u));
    emit_draw(G + 0x2000ULL, sizeof(q_left));

    push(PbInc(0x08E0u, 3u)); push(256u);
    push(static_cast<uint32_t>((G + 0x3100ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x3100ULL) & 0xFFFFFFFFULL));
    push(PbImm(0x0924u, (2u << 4) | 1u));
    emit_draw(G + 0x2100ULL, sizeof(q_right));

    /* 3. Depth-only pass at +0x30000 (rt_control=0 while stale rt_addr=+0x20000 stays untouched) */
    push(PbImm(0x0487u, 0u));
    push(PbImm(0x035Fu, 1u));
    push(PbInc(0x03F8u, 3u));
    push(static_cast<uint32_t>((G + 0x30000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x30000ULL) & 0xFFFFFFFFULL));
    push(0x0Au);
    push(PbInc(0x048Au, 2u)); push(64u); push(64u);
    push(PbInc(0x0364u, 1u)); push(FBits(1.0f));
    push(PbImm(0x0674u, 0x01u));
    push(PbImm(0x04B3u, 1u));
    push(PbImm(0x04BAu, 1u));
    push(PbImm(0x04C3u, 0x0207u));
    push(PbInc(0x0850u, 1u)); push(0u);
    emit_draw(G + 0x2200ULL, sizeof(q_full));

    /* 4. Sample depth-only RT (+0x30000) into RT3 (+0x40000) */
    push(PbInc(0x0200u, 5u));
    push(static_cast<uint32_t>((G + 0x40000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x40000ULL) & 0xFFFFFFFFULL));
    push(64u); push(64u); push(0xC7u);
    push(PbImm(0x0487u, 1u));
    push(PbInc(0x03F8u, 2u)); push(0u); push(0u);
    push(PbImm(0x04B3u, 0u));
    push(PbImm(0x04BAu, 0u));
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);
    push(PbInc(0x0360u, 4u)); push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(1.0f));
    push(PbImm(0x0674u, 0x3Cu));
    push(PbInc(0x08E0u, 3u)); push(256u);
    push(static_cast<uint32_t>((G + 0x3200ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x3200ULL) & 0xFFFFFFFFULL));
    push(PbImm(0x0924u, (2u << 4) | 1u));
    emit_draw(G + 0x2200ULL, sizeof(q_full));

    std::memcpy(arena.data() + 0x6000, pb.data(), pb.size() * sizeof(uint32_t));
    const uint64_t gpfifo[1] = {
        MakeGpfifoEntry(G + 0x6000ULL, static_cast<uint32_t>(pb.size())),
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) return 11;
    edenvk_set_gmmu_resolver(gpu, TestGmmuResolve, &gmmu_maps);

    int rc = 12;
    if (edenvk_maxwell_gpu_submit_gpfifo(gpu, gpfifo, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, G + 0x20000ULL, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, G + 0x40000ULL, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, G + 0x30000ULL, 64u, 64u, 64u, 1u) == 0) {
        const uint8_t *rt2 = arena.data() + 0x20000;
        const uint8_t *rt3 = arena.data() + 0x40000;
        const uint8_t *depth_mem = arena.data() + 0x30000;
        const uint8_t *left = rt2 + (32u * 64u + 16u) * 4u;
        const uint8_t *right = rt2 + (32u * 64u + 48u) * 4u;
        const uint8_t *depth_px = rt3 + (32u * 64u + 32u) * 4u;
        auto diff = [](uint8_t a, uint8_t b) -> uint32_t {
            return static_cast<uint32_t>(a > b ? (a - b) : (b - a));
        };
        const bool mrt_ok =
            (diff(left[0], 255u) <= 3u && left[1] <= 3u && left[2] <= 3u &&
             right[0] <= 3u && diff(right[1], 255u) <= 3u && right[2] <= 3u);
        const bool depth_ok = (diff(depth_px[0], 64u) <= 6u && diff(depth_px[1], 64u) <= 6u && diff(depth_px[2], 64u) <= 6u);
        bool depth_va_untouched = true;
        for (size_t bi = 0; bi < 64u; bi++) {
            if (depth_mem[bi] != 0u) depth_va_untouched = false;
        }
        if (mrt_ok && depth_ok && depth_va_untouched) {
            std::printf("DEPTH_ONLY_AND_MRT_CLEAR_OK left=%u,%u,%u right=%u,%u,%u depth=%u,%u,%u\n",
                        left[0], left[1], left[2], right[0], right[1], right[2],
                        depth_px[0], depth_px[1], depth_px[2]);
            rc = 0;
        } else {
            std::fprintf(stderr, "Mismatch left=%u,%u,%u right=%u,%u,%u depth=%u,%u,%u untouched=%d\n",
                         left[0], left[1], left[2], right[0], right[1], right[2],
                         depth_px[0], depth_px[1], depth_px[2], depth_va_untouched ? 1 : 0);
            rc = 13;
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "depth_only_mrt_clear_test.cpp"
            cpp_path.write_text(harness, encoding="utf-8")

            if sys.platform == "win32":
                rsp_path = tdp / "objs.rsp"
                rsp_path.write_text(
                    "\n".join(Path(p).as_posix() for p in objs) + "\n",
                    encoding="utf-8",
                )
                bin_path = tdp / "depth_only_mrt_clear_test.exe"
                cmd = [
                    str(zig_bin),
                    "c++",
                    "-target", "x86_64-windows-gnu",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN",
                    "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    f"@{rsp_path.as_posix()}",
                    "-luser32", "-lkernel32", "-lole32", "-lwinmm", "-luuid", "-lgdi32",
                    "-o", str(bin_path),
                ]
            else:
                bin_path = tdp / "depth_only_mrt_clear_test"
                cmd = [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    *objs,
                    "-ldl", "-lm",
                    "-o", str(bin_path),
                ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_path)], text=True)
            self.assertIn("DEPTH_ONLY_AND_MRT_CLEAR_OK", out)

    def test_shadow_ram_control_restores_vso_on_gpu(self) -> None:
        if sys.platform == "win32":
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            try:
                zig_bin = mod.discover_zig()
            except FileNotFoundError:
                self.skipTest("Zig not found on Windows")
            obj_dir = RUNNER_DIR / "build_obj_win"
        else:
            cxx = shutil.which("g++") or shutil.which("c++")
            if not cxx:
                self.skipTest("No C++ compiler available")
            obj_dir = RUNNER_DIR / "build_obj"

        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")

        objs = [
            str(p)
            for p in sorted(obj_dir.rglob("*.o"))
            if p.name != "main.o"
        ]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        harness = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"
#include "shader_recompiler/program_header.h"

namespace {
constexpr u64 kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;

constexpr u64 EncAld128(u32 dst, u32 off) {
    return (0xEFD8ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncAst128(u32 off, u32 src) {
    return (0xEFF0ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | src;
}
constexpr u64 EncIpa(u32 dst, u32 attr) {
    return (0xE0ULL << 56) | (u64(attr & 0xFFu) << 30) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncExit() {
    return (0xE300ULL << 48) | kPredTrue | 15ULL;
}
uint32_t PbInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v, uint32_t sub = 0) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t FBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
uint32_t PackAttr(uint32_t stream, uint32_t off, uint32_t sz, uint32_t type) {
    return (stream & 0x1Fu) | ((off & 0x3FFFu) << 7) | ((sz & 0x3Fu) << 21) | ((type & 7u) << 27);
}
uint64_t MakeGpfifoEntry(uint64_t gpu_va, uint32_t words) {
    return (gpu_va & 0xFFFFFFFFFCULL) | (static_cast<uint64_t>(words & 0x1FFFFFu) << 42);
}

struct GmmuMap {
    uint64_t gpu_base;
    uint64_t guest_base_off;
    uint64_t size;
};

bool TestGmmuResolve(void *ud, uint64_t gpu_va, uint64_t len, uint64_t *out_guest_va) {
    auto *maps = static_cast<std::vector<GmmuMap> *>(ud);
    for (const auto &m : *maps) {
        if (gpu_va >= m.gpu_base && len <= m.size && (gpu_va - m.gpu_base) <= m.size - len) {
            *out_guest_va = m.guest_base_off + (gpu_va - m.gpu_base);
            return true;
        }
    }
    return false;
}
} // namespace

int main() {
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;

    constexpr size_t kArenaSize = 512u * 1024u;
    std::vector<uint8_t> arena(kArenaSize, 0u);
    std::vector<GmmuMap> gmmu_maps = {
        {0x400000000ULL, 0x0ULL, kArenaSize},
    };
    const uint64_t G = 0x400000000ULL;

    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(arena.data() + 0x0000, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 8> vs_words = {
        kCtrlNoDep, EncAld128(0, 0x80), EncAld128(4, 0x90), EncAst128(0x70, 0),
        kCtrlNoDep, EncAst128(0x80, 4), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(arena.data() + 0x1000, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_words = {
        kCtrlNoDep, EncIpa(0, 32), EncIpa(1, 33), EncIpa(2, 34),
        kCtrlNoDep, EncIpa(3, 35), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    struct Vert { float pos[4]; float col[4]; };
    const std::array<Vert, 4> quad = {{
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{ 1.0f, -1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{-1.0f,  1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
    }};
    std::memcpy(arena.data() + 0x2000, quad.data(), sizeof(quad));
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    std::memcpy(arena.data() + 0x2400, idx, sizeof(idx));

    std::vector<uint32_t> pb;
    auto push = [&](uint32_t w) { pb.push_back(w); };
    auto emit_rt_clear_blue = [&](uint64_t rt_va) {
        push(PbInc(0x0200u, 5u));
        push(static_cast<uint32_t>(rt_va >> 32));
        push(static_cast<uint32_t>(rt_va & 0xFFFFFFFFULL));
        push(64u); push(64u); push(0xC7u);
        push(PbInc(0x0360u, 4u));
        push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(1.0f)); push(FBits(1.0f));
        push(PbImm(0x0674u, 0x3Cu));
    };
    auto emit_draw = [&]() {
        push(PbInc(0x0700u, 4u));
        push((1u << 12) | 32u);
        push(static_cast<uint32_t>((G + 0x2000ULL) >> 32));
        push(static_cast<uint32_t>((G + 0x2000ULL) & 0xFFFFFFFFULL));
        push(0u);
        push(PbInc(0x07C0u, 2u));
        push(static_cast<uint32_t>((G + 0x2000ULL + sizeof(quad) - 1u) >> 32));
        push(static_cast<uint32_t>((G + 0x2000ULL + sizeof(quad) - 1u) & 0xFFFFFFFFULL));
        push(PbImm(0x0586u, 4u));
        push(PbInc(0x05F2u, 7u));
        push(static_cast<uint32_t>((G + 0x2400ULL) >> 32));
        push(static_cast<uint32_t>((G + 0x2400ULL) & 0xFFFFFFFFULL));
        push(0u); push(sizeof(idx)); push(1u); push(0u); push(6u);
        push(PbImm(0x0585u, 0u));
    };

    /* Common shader + vertex format + negative-height viewport (swizzle_y=3) + cull=BACK, CCW */
    push(PbInc(0x0582u, 2u));
    push(static_cast<uint32_t>((G + 0x0000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x0000ULL) & 0xFFFFFFFFULL));
    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0000u);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);
    push(PbInc(0x0458u, 2u));
    push(PackAttr(0u, 0u, 0x01u, 7u));
    push(PackAttr(0u, 16u, 0x01u, 7u));
    push(PbInc(0x0280u, 7u));
    push(FBits(32.0f)); push(FBits(32.0f)); push(FBits(0.5f));
    push(FBits(32.0f)); push(FBits(32.0f)); push(FBits(0.5f));
    push(3u << 4); /* swizzle_y = 3 -> vp.height = -64 when vso=1 */
    push(PbImm(0x0646u, 1u)); /* cull_enable = true (front_face=CCW, cull_face=BACK from boot defaults) */

    /* 1. Passthrough (0x0049=2) + 0x064B=0: leaves shadow_ram[0x064B]=1, sets vso=0 -> quad culled */
    emit_rt_clear_blue(G + 0x10000ULL);
    push(PbImm(0x0049u, 2u));
    push(PbImm(0x064Bu, 0u));
    emit_draw();

    /* 2. Replay (0x0049=3) + dummy writes: restores vso=1, front_face=CCW, cull_face=BACK -> quad visible */
    push(PbImm(0x0049u, 0u));
    emit_rt_clear_blue(G + 0x20000ULL);
    push(PbImm(0x0049u, 3u));
    push(PbImm(0x064Bu, 0u));
    push(PbImm(0x0647u, 0x0900u));
    push(PbImm(0x0648u, 0x0404u));
    push(PbImm(0x0049u, 0u)); /* verifies 0x0049 itself uses raw nonshadow_argument */
    emit_draw();

    /* 3. Track (0x0049=0) + 0x064B=0, then Replay (0x0049=3) + dummy 0x064B=1 -> replays 0 -> quad culled */
    emit_rt_clear_blue(G + 0x30000ULL);
    push(PbImm(0x064Bu, 0u));
    push(PbImm(0x0049u, 3u));
    push(PbImm(0x064Bu, 1u));
    push(PbImm(0x0049u, 0u));
    emit_draw();

    std::memcpy(arena.data() + 0x6000, pb.data(), pb.size() * sizeof(uint32_t));
    const uint64_t gpfifo[1] = {
        MakeGpfifoEntry(G + 0x6000ULL, static_cast<uint32_t>(pb.size())),
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) return 11;
    edenvk_set_gmmu_resolver(gpu, TestGmmuResolve, &gmmu_maps);

    int rc = 12;
    if (edenvk_maxwell_gpu_submit_gpfifo(gpu, gpfifo, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, G + 0x10000ULL, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, G + 0x20000ULL, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, G + 0x30000ULL, 64u, 64u, 64u, 1u) == 0) {
        const size_t px_off = (32u * 64u + 32u) * 4u;
        const uint8_t *p0 = arena.data() + 0x10000 + px_off;
        const uint8_t *p1 = arena.data() + 0x20000 + px_off;
        const uint8_t *p2 = arena.data() + 0x30000 + px_off;
        auto diff = [](uint8_t a, uint8_t b) -> uint32_t {
            return static_cast<uint32_t>(a > b ? (a - b) : (b - a));
        };
        const bool rt0_culled_blue = (p0[0] <= 3u && p0[1] <= 3u && diff(p0[2], 255u) <= 3u);
        const bool rt1_visible_green = (p1[0] <= 3u && diff(p1[1], 255u) <= 3u && p1[2] <= 3u);
        const bool rt2_replayed_zero_blue = (p2[0] <= 3u && p2[1] <= 3u && diff(p2[2], 255u) <= 3u);
        if (rt0_culled_blue && rt1_visible_green && rt2_replayed_zero_blue) {
            std::printf("SHADOW_RAM_CONTROL_VSO_OK p0=%u,%u,%u p1=%u,%u,%u p2=%u,%u,%u\n",
                        p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]);
            rc = 0;
        } else {
            std::fprintf(stderr, "Mismatch p0=%u,%u,%u p1=%u,%u,%u p2=%u,%u,%u\n",
                         p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]);
            rc = 13;
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "shadow_ram_vso_test.cpp"
            cpp_path.write_text(harness, encoding="utf-8")

            if sys.platform == "win32":
                rsp_path = tdp / "objs.rsp"
                rsp_path.write_text(
                    "\n".join(Path(p).as_posix() for p in objs) + "\n",
                    encoding="utf-8",
                )
                bin_path = tdp / "shadow_ram_vso_test.exe"
                cmd = [
                    str(zig_bin),
                    "c++",
                    "-target", "x86_64-windows-gnu",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN",
                    "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    f"@{rsp_path.as_posix()}",
                    "-luser32", "-lkernel32", "-lole32", "-lwinmm", "-luuid", "-lgdi32",
                    "-o", str(bin_path),
                ]
            else:
                bin_path = tdp / "shadow_ram_vso_test"
                cmd = [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    *objs,
                    "-ldl", "-lm",
                    "-o", str(bin_path),
                ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_path)], text=True)
            self.assertIn("SHADOW_RAM_CONTROL_VSO_OK", out)

    def test_zeta_enable_vs_line_width_smooth_on_gpu(self) -> None:
        if sys.platform == "win32":
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            try:
                zig_bin = mod.discover_zig()
            except FileNotFoundError:
                self.skipTest("Zig not found on Windows")
            obj_dir = RUNNER_DIR / "build_obj_win"
        else:
            cxx = shutil.which("g++") or shutil.which("c++")
            if not cxx:
                self.skipTest("No C++ compiler available")
            obj_dir = RUNNER_DIR / "build_obj"

        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")

        objs = [
            str(p)
            for p in sorted(obj_dir.rglob("*.o"))
            if p.name != "main.o"
        ]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        harness = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"
#include "shader_recompiler/program_header.h"

namespace {
constexpr u64 kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;

constexpr u64 EncAld128(u32 dst, u32 off) {
    return (0xEFD8ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncAst128(u32 off, u32 src) {
    return (0xEFF0ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | src;
}
constexpr u64 EncIpa(u32 dst, u32 attr) {
    return (0xE0ULL << 56) | (u64(attr & 0xFFu) << 30) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncExit() {
    return (0xE300ULL << 48) | kPredTrue | 15ULL;
}
uint32_t PbInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v, uint32_t sub = 0) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t FBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
uint32_t PackAttr(uint32_t stream, uint32_t off, uint32_t sz, uint32_t type) {
    return (stream & 0x1Fu) | ((off & 0x3FFFu) << 7) | ((sz & 0x3Fu) << 21) | ((type & 7u) << 27);
}
uint64_t MakeGpfifoEntry(uint64_t gpu_va, uint32_t words) {
    return (gpu_va & 0xFFFFFFFFFCULL) | (static_cast<uint64_t>(words & 0x1FFFFFu) << 42);
}

struct GmmuMap {
    uint64_t gpu_base;
    uint64_t guest_base_off;
    uint64_t size;
};

bool TestGmmuResolve(void *ud, uint64_t gpu_va, uint64_t len, uint64_t *out_guest_va) {
    auto *maps = static_cast<std::vector<GmmuMap> *>(ud);
    for (const auto &m : *maps) {
        if (gpu_va >= m.gpu_base && len <= m.size && (gpu_va - m.gpu_base) <= m.size - len) {
            *out_guest_va = m.guest_base_off + (gpu_va - m.gpu_base);
            return true;
        }
    }
    return false;
}
} // namespace

int main() {
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;

    constexpr size_t kArenaSize = 512u * 1024u;
    std::vector<uint8_t> arena(kArenaSize, 0u);
    std::vector<GmmuMap> gmmu_maps = {
        {0x400000000ULL, 0x0ULL, kArenaSize},
    };
    const uint64_t G = 0x400000000ULL;

    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(arena.data() + 0x0000, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 8> vs_words = {
        kCtrlNoDep, EncAld128(0, 0x80), EncAld128(4, 0x90), EncAst128(0x70, 0),
        kCtrlNoDep, EncAst128(0x80, 4), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(arena.data() + 0x1000, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_words = {
        kCtrlNoDep, EncIpa(0, 32), EncIpa(1, 33), EncIpa(2, 34),
        kCtrlNoDep, EncIpa(3, 35), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    struct Vert { float pos[4]; float col[4]; };
    const std::array<Vert, 4> near_green = {{
        {{-1.0f, -1.0f, 0.25f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{ 1.0f, -1.0f, 0.25f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{ 1.0f,  1.0f, 0.25f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{-1.0f,  1.0f, 0.25f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
    }};
    const std::array<Vert, 4> far_red = {{
        {{-1.0f, -1.0f, 0.75f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{ 1.0f, -1.0f, 0.75f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{ 1.0f,  1.0f, 0.75f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{-1.0f,  1.0f, 0.75f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
    }};
    std::memcpy(arena.data() + 0x2000, near_green.data(), sizeof(near_green));
    std::memcpy(arena.data() + 0x2100, far_red.data(), sizeof(far_red));
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    std::memcpy(arena.data() + 0x2400, idx, sizeof(idx));

    std::vector<uint32_t> pb;
    auto push = [&](uint32_t w) { pb.push_back(w); };
    auto emit_rt_and_clear = [&](uint64_t rt_va) {
        push(PbInc(0x0200u, 5u));
        push(static_cast<uint32_t>(rt_va >> 32));
        push(static_cast<uint32_t>(rt_va & 0xFFFFFFFFULL));
        push(64u); push(64u); push(0xC7u);
        push(PbInc(0x0360u, 4u));
        push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(1.0f)); push(FBits(1.0f));
        push(PbInc(0x0364u, 1u)); push(FBits(1.0f));
        push(PbImm(0x0674u, 0x3Du)); /* clear color + depth */
    };
    auto emit_draw = [&](uint64_t vb_va, uint32_t vb_sz) {
        push(PbInc(0x0700u, 4u));
        push((1u << 12) | 32u);
        push(static_cast<uint32_t>(vb_va >> 32));
        push(static_cast<uint32_t>(vb_va & 0xFFFFFFFFULL));
        push(0u);
        push(PbInc(0x07C0u, 2u));
        push(static_cast<uint32_t>((vb_va + vb_sz - 1u) >> 32));
        push(static_cast<uint32_t>((vb_va + vb_sz - 1u) & 0xFFFFFFFFULL));
        push(PbImm(0x0586u, 4u));
        push(PbInc(0x05F2u, 7u));
        push(static_cast<uint32_t>((G + 0x2400ULL) >> 32));
        push(static_cast<uint32_t>((G + 0x2400ULL) & 0xFFFFFFFFULL));
        push(0u); push(sizeof(idx)); push(1u); push(0u); push(6u);
        push(PbImm(0x0585u, 0u));
    };

    push(PbInc(0x0582u, 2u));
    push(static_cast<uint32_t>((G + 0x0000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x0000ULL) & 0xFFFFFFFFULL));
    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0000u);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);
    push(PbInc(0x0458u, 2u));
    push(PackAttr(0u, 0u, 0x01u, 7u));
    push(PackAttr(0u, 16u, 0x01u, 7u));
    push(PbInc(0x0280u, 6u));
    push(FBits(32.0f)); push(FBits(32.0f)); push(FBits(0.5f));
    push(FBits(32.0f)); push(FBits(32.0f)); push(FBits(0.5f));
    push(PbImm(0x035Fu, 1u)); /* depth_mode_zero_to_one = true */
    push(PbInc(0x03F8u, 3u));
    push(static_cast<uint32_t>((G + 0x30000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x30000ULL) & 0xFFFFFFFFULL));
    push(0x0Au);
    push(PbInc(0x048Au, 2u)); push(64u); push(64u);
    push(PbImm(0x04B3u, 1u)); /* depth_test_enable = true */
    push(PbImm(0x04BAu, 1u)); /* depth_write_enable = true */
    push(PbImm(0x04C3u, 0x0201u)); /* VK_COMPARE_OP_LESS */

    /* 1. Write 0x04EC (line_width_smooth = 1.0f, LSB=0): depth test MUST stay active -> near green occludes far red */
    emit_rt_and_clear(G + 0x10000ULL);
    push(PbInc(0x04ECu, 1u)); push(0x3F800000u);
    emit_draw(G + 0x2000ULL, sizeof(near_green));
    emit_draw(G + 0x2100ULL, sizeof(far_red));

    /* 2. Write 0x054E = 0 (zeta_enable = 0) while 0x04B3 = 1: depth test MUST be disabled -> far red overwrites near green */
    emit_rt_and_clear(G + 0x20000ULL);
    push(PbImm(0x054Eu, 0u));
    emit_draw(G + 0x2000ULL, sizeof(near_green));
    emit_draw(G + 0x2100ULL, sizeof(far_red));

    /* 3. Re-enable 0x054E = 1: pipeline hash includes depth_target_enable so near green occludes far red again */
    emit_rt_and_clear(G + 0x40000ULL);
    push(PbImm(0x054Eu, 1u));
    emit_draw(G + 0x2000ULL, sizeof(near_green));
    emit_draw(G + 0x2100ULL, sizeof(far_red));

    std::memcpy(arena.data() + 0x6000, pb.data(), pb.size() * sizeof(uint32_t));
    const uint64_t gpfifo[1] = {
        MakeGpfifoEntry(G + 0x6000ULL, static_cast<uint32_t>(pb.size())),
    };

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) return 11;
    edenvk_set_gmmu_resolver(gpu, TestGmmuResolve, &gmmu_maps);

    int rc = 12;
    if (edenvk_maxwell_gpu_submit_gpfifo(gpu, gpfifo, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, G + 0x10000ULL, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, G + 0x20000ULL, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, G + 0x40000ULL, 64u, 64u, 64u, 1u) == 0) {
        const size_t px_off = (32u * 64u + 32u) * 4u;
        const uint8_t *p0 = arena.data() + 0x10000 + px_off;
        const uint8_t *p1 = arena.data() + 0x20000 + px_off;
        const uint8_t *p2 = arena.data() + 0x40000 + px_off;
        auto diff = [](uint8_t a, uint8_t b) -> uint32_t {
            return static_cast<uint32_t>(a > b ? (a - b) : (b - a));
        };
        const bool lw_keeps_z_green = (p0[0] <= 3u && diff(p0[1], 255u) <= 3u && p0[2] <= 3u);
        const bool zeta0_disables_z_red = (diff(p1[0], 255u) <= 3u && p1[1] <= 3u && p1[2] <= 3u);
        const bool zeta1_restores_z_green = (p2[0] <= 3u && diff(p2[1], 255u) <= 3u && p2[2] <= 3u);
        if (lw_keeps_z_green && zeta0_disables_z_red && zeta1_restores_z_green) {
            std::printf("ZETA_ENABLE_VS_LINE_WIDTH_OK p0=%u,%u,%u p1=%u,%u,%u p2=%u,%u,%u\n",
                        p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]);
            rc = 0;
        } else {
            std::fprintf(stderr, "Mismatch p0=%u,%u,%u p1=%u,%u,%u p2=%u,%u,%u\n",
                         p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]);
            rc = 13;
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "zeta_enable_test.cpp"
            cpp_path.write_text(harness, encoding="utf-8")

            if sys.platform == "win32":
                rsp_path = tdp / "objs.rsp"
                rsp_path.write_text(
                    "\n".join(Path(p).as_posix() for p in objs) + "\n",
                    encoding="utf-8",
                )
                bin_path = tdp / "zeta_enable_test.exe"
                cmd = [
                    str(zig_bin),
                    "c++",
                    "-target", "x86_64-windows-gnu",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN",
                    "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    f"@{rsp_path.as_posix()}",
                    "-luser32", "-lkernel32", "-lole32", "-lwinmm", "-luuid", "-lgdi32",
                    "-o", str(bin_path),
                ]
            else:
                bin_path = tdp / "zeta_enable_test"
                cmd = [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    *objs,
                    "-ldl", "-lm",
                    "-o", str(bin_path),
                ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_path)], text=True)
            self.assertIn("ZETA_ENABLE_VS_LINE_WIDTH_OK", out)

    def test_compute_qmd_upload_preserves_tex_cache(self) -> None:
        if sys.platform == "win32":
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            try:
                zig_bin = mod.discover_zig()
            except FileNotFoundError:
                self.skipTest("Zig not found on Windows")
            obj_dir = RUNNER_DIR / "build_obj_win"
        else:
            cxx = shutil.which("g++") or shutil.which("c++")
            if not cxx:
                self.skipTest("No C++ compiler available")
            obj_dir = RUNNER_DIR / "build_obj"

        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")

        objs = [
            str(p)
            for p in sorted(obj_dir.rglob("*.o"))
            if p.name != "main.o"
        ]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        harness = r"""
#include <cstdio>
#include <cstring>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"

int main() {
    EdenVkContext vctx{};
    std::memset(&vctx, 0, sizeof(vctx));
    if (edenvk_init_device(&vctx) != 0) {
        return 10;
    }
    const int rc = edenvk_test_compute_qmd_upload_preserves_tex_cache(&vctx);
    edenvk_destroy_device(&vctx);
    return rc == 0 ? 0 : 11;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "compute_qmd_tex_cache_test.cpp"
            cpp_path.write_text(harness, encoding="utf-8")

            if sys.platform == "win32":
                rsp_path = tdp / "objs.rsp"
                rsp_path.write_text(
                    "\n".join(Path(p).as_posix() for p in objs) + "\n",
                    encoding="utf-8",
                )
                bin_path = tdp / "compute_qmd_tex_cache_test.exe"
                cmd = [
                    str(zig_bin),
                    "c++",
                    "-target", "x86_64-windows-gnu",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN",
                    "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    str(cpp_path),
                    f"@{rsp_path.as_posix()}",
                    "-luser32", "-lkernel32", "-lole32", "-lwinmm", "-luuid", "-lgdi32",
                    "-o", str(bin_path),
                ]
            else:
                bin_path = tdp / "compute_qmd_tex_cache_test"
                cmd = [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    str(cpp_path),
                    *objs,
                    "-ldl", "-lm",
                    "-o", str(bin_path),
                ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_path)], text=True)
            self.assertIn("COMPUTE_QMD_UPLOAD_PRESERVES_TEX_CACHE_OK", out)

    def test_wc_opt_and_3d_trace_host_cpp(self) -> None:
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        s = mgpu_cpp.index("bool IsTracked3dTraceFrame(const EdenVkMaxwellGpu *gpu, uint64_t frame_num) noexcept {")
        e = mgpu_cpp.index("bool IsCreamTraceCollectFrame(", s)
        tracked_fn = mgpu_cpp[s:e]

        cpp_src = (
            r"""
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct EdenVkMaxwellGpu {
    struct {
        uint64_t first_3d_present = 0ULL;
    } trace{};
};
"""
            + tracked_fn
            + r"""
int main() {
    EdenVkMaxwellGpu gpu{};
    if (!IsTracked3dTraceFrame(&gpu, 1680ULL) ||
        !IsTracked3dTraceFrame(&gpu, 1920ULL) ||
        !IsTracked3dTraceFrame(&gpu, 2000ULL) ||
        !IsTracked3dTraceFrame(&gpu, 2100ULL) ||
        IsTracked3dTraceFrame(&gpu, 100ULL)) {
        return 1;
    }
    gpu.trace.first_3d_present = 420ULL;
    if (!IsTracked3dTraceFrame(&gpu, 422ULL) ||
        !IsTracked3dTraceFrame(&gpu, 435ULL) ||
        !IsTracked3dTraceFrame(&gpu, 480ULL) ||
        !IsTracked3dTraceFrame(&gpu, 540ULL) ||
        !IsTracked3dTraceFrame(&gpu, 600ULL) ||
        !IsTracked3dTraceFrame(&gpu, 660ULL) ||
        !IsTracked3dTraceFrame(&gpu, 780ULL) ||
        !IsTracked3dTraceFrame(&gpu, 900ULL) ||
        IsTracked3dTraceFrame(&gpu, 421ULL)) {
        return 2;
    }

    auto next_cap = [](uint64_t cap, uint64_t need) -> uint64_t {
        return std::max<uint64_t>(need, std::max<uint64_t>(cap * 2ULL, 65536ULL));
    };
    if (next_cap(0ULL, 1024ULL) != 65536ULL ||
        next_cap(65536ULL, 70000ULL) != 131072ULL ||
        next_cap(65536ULL, 500000ULL) != 500000ULL) {
        return 3;
    }

    std::vector<uint8_t> slot(256u, 0u);
    uint32_t prev_sz = 0u;
    auto write_slot = [&](uint32_t len, uint8_t fill) {
        if (len > 0u) std::memset(slot.data(), fill, len);
        if (len < prev_sz) std::memset(slot.data() + len, 0, prev_sz - len);
        prev_sz = len;
    };
    write_slot(64u, 0xAAu);
    write_slot(16u, 0xBBu);
    for (size_t i = 0; i < 16u; i++) if (slot[i] != 0xBBu) return 4;
    for (size_t i = 16u; i < 256u; i++) if (slot[i] != 0u) return 5;

    std::printf("WC_OPT_AND_3D_TRACE_OK\n");
    return 0;
}
"""
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "wc_opt_trace_test.cpp"
            cpp_path.write_text(cpp_src, encoding="utf-8")
            if sys.platform == "win32":
                vcvars = self._find_msvc_vcvars()
                if not vcvars:
                    self.skipTest("MSVC vcvars64.bat not found")
                exe_path = tdp / "wc_opt_trace_test.exe"
                build_cmd = (
                    f'"{vcvars}" >nul && cl /nologo /std:c++20 /utf-8 /EHsc /W4 '
                    f'"{cpp_path}" /Fe:"{exe_path}"'
                )
                subprocess.check_call(build_cmd, shell=True, cwd=td)
                out = subprocess.check_output([str(exe_path)], text=True)
            else:
                cxx = shutil.which("g++") or shutil.which("c++")
                if not cxx:
                    self.skipTest("No C++ compiler available")
                bin_path = tdp / "wc_opt_trace_test"
                subprocess.check_call([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(bin_path)])
                out = subprocess.check_output([str(bin_path)], text=True)
            self.assertIn("WC_OPT_AND_3D_TRACE_OK", out)

    def test_b1c0_compute_dispatch_ssbo_on_gpu(self) -> None:
        if sys.platform == "win32":
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            try:
                zig_bin = mod.discover_zig()
            except FileNotFoundError:
                self.skipTest("Zig not found on Windows")
            obj_dir = RUNNER_DIR / "build_obj_win"
        else:
            cxx = shutil.which("g++") or shutil.which("c++")
            if not cxx:
                self.skipTest("No C++ compiler available")
            obj_dir = RUNNER_DIR / "build_obj"

        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")

        objs = [
            str(p)
            for p in sorted(obj_dir.rglob("*.o"))
            if p.name != "main.o"
        ]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        harness = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"

namespace {
constexpr uint64_t kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr uint64_t kPredTrue = 7ULL << 16;

constexpr uint64_t EncodeS2R(uint32_t dst, uint32_t sr) noexcept {
    return (0xF0C8ULL << 48) | kPredTrue | (uint64_t(sr & 0xFFu) << 20) | uint64_t(dst & 0xFFu);
}
constexpr uint64_t EncodeShlImm(uint32_t dst, uint32_t src, uint32_t imm) noexcept {
    return (0x3848ULL << 48) | kPredTrue | (uint64_t(imm & 0x7FFFFu) << 20) |
           (uint64_t(src & 0xFFu) << 8) | uint64_t(dst & 0xFFu);
}
constexpr uint64_t EncodeLdc64(uint32_t dst, uint32_t src_reg, uint32_t index, uint32_t offset) noexcept {
    return (0xEF90ULL << 48) | (5ULL << 48) | (uint64_t(index & 0x1Fu) << 36) | kPredTrue |
           (uint64_t(offset & 0xFFFFu) << 20) | (uint64_t(src_reg & 0xFFu) << 8) | uint64_t(dst & 0xFFu);
}
constexpr uint64_t EncodeIaddReg(uint32_t dst, uint32_t src_a, uint32_t src_b) noexcept {
    return (0x5C10ULL << 48) | kPredTrue | (uint64_t(src_b & 0xFFu) << 20) |
           (uint64_t(src_a & 0xFFu) << 8) | uint64_t(dst & 0xFFu);
}
constexpr uint64_t EncodeIadd32i(uint32_t dst, uint32_t src_a, uint32_t imm32) noexcept {
    return (0x1C00ULL << 48) | kPredTrue | (uint64_t(imm32) << 20) |
           (uint64_t(src_a & 0xFFu) << 8) | uint64_t(dst & 0xFFu);
}
constexpr uint64_t EncodeLdgE32(uint32_t dst, uint32_t addr_reg) noexcept {
    return (0xEED0ULL << 48) | (4ULL << 48) | (1ULL << 45) | kPredTrue |
           (uint64_t(addr_reg & 0xFFu) << 8) | uint64_t(dst & 0xFFu);
}
constexpr uint64_t EncodeStgE32(uint32_t addr_reg, uint32_t data_reg) noexcept {
    return (0xEED8ULL << 48) | (4ULL << 48) | (1ULL << 45) | kPredTrue |
           (uint64_t(addr_reg & 0xFFu) << 8) | uint64_t(data_reg & 0xFFu);
}
constexpr uint64_t EncodeExitUnconditional() noexcept {
    return (0xE300ULL << 48) | kPredTrue | 15ULL;
}
} // namespace

int main() {
    EdenVkContext vctx{};
    std::memset(&vctx, 0, sizeof(vctx));
    if (edenvk_init_device(&vctx) != 0) {
        return 10;
    }

    constexpr size_t kScratchSize = 256u * 1024u;
    std::vector<uint8_t> scratch(kScratchSize, 0u);

    constexpr uint64_t kCodeBase = 0x8000ULL;
    constexpr uint32_t kProgStart = 0x100u;
    constexpr uint64_t kCb0Va = 0x4000ULL;
    constexpr uint64_t kQmdVa = 0x6000ULL;
    constexpr uint64_t kSsboVa = 0x10000ULL;
    constexpr uint32_t kElemCount = 16u;

    const std::array<uint64_t, 16> shader_words = {
        kCtrlNoDep,
        EncodeS2R(0u, 37u),
        EncodeShlImm(4u, 0u, 2u),
        EncodeLdc64(2u, 255u, 0u, 0x310u),
        kCtrlNoDep,
        EncodeIaddReg(2u, 2u, 4u),
        EncodeLdgE32(5u, 2u),
        EncodeIaddReg(6u, 5u, 5u),
        kCtrlNoDep,
        EncodeIaddReg(5u, 6u, 5u),
        EncodeIadd32i(5u, 5u, 5u),
        EncodeStgE32(2u, 5u),
        kCtrlNoDep,
        EncodeExitUnconditional(),
        0ULL,
        0ULL,
    };
    std::memcpy(scratch.data() + kCodeBase + kProgStart, shader_words.data(), sizeof(shader_words));

    const uint64_t ssbo_desc_va = kSsboVa;
    const uint32_t ssbo_desc_sz = kElemCount * sizeof(uint32_t);
    std::memcpy(scratch.data() + kCb0Va + 0x310u, &ssbo_desc_va, sizeof(ssbo_desc_va));
    std::memcpy(scratch.data() + kCb0Va + 0x318u, &ssbo_desc_sz, sizeof(ssbo_desc_sz));

    uint32_t *ssbo_host = reinterpret_cast<uint32_t *>(scratch.data() + kSsboVa);
    for (uint32_t i = 0u; i < kElemCount; i++) {
        ssbo_host[i] = i + 1u;
    }

    std::array<uint32_t, 64> qmd{};
    qmd[0x8] = kProgStart;
    qmd[0xC] = kElemCount;
    qmd[0xD] = 1u | (1u << 16);
    qmd[0x12] = 1u << 16;
    qmd[0x13] = 1u | (1u << 16);
    qmd[0x14] = 1u; /* cb0 valid */
    qmd[0x1D] = static_cast<uint32_t>(kCb0Va & 0xFFFFFFFFULL);
    qmd[0x1E] = static_cast<uint32_t>(kCb0Va >> 32) | (0x400u << 15);
    std::memcpy(scratch.data() + kQmdVa, qmd.data(), sizeof(qmd));

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, scratch.data(), kScratchSize, nullptr);
    if (!gpu) {
        edenvk_destroy_device(&vctx);
        return 11;
    }
    edenvk_set_gmmu_resolver(gpu, nullptr, nullptr);

    auto pb_inc = [](uint32_t method, uint32_t count, uint32_t subch) -> uint32_t {
        return (1u << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0x1FFFu);
    };
    auto pb_imm = [](uint32_t method, uint32_t val, uint32_t subch) -> uint32_t {
        return (4u << 29) | ((val & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0x1FFFu);
    };

    const uint32_t pb[] = {
        pb_inc(0x0582u, 2u, 1u),
        static_cast<uint32_t>(kCodeBase >> 32),
        static_cast<uint32_t>(kCodeBase & 0xFFFFFFFFULL),
        pb_inc(0x00ADu, 1u, 1u),
        static_cast<uint32_t>(kQmdVa >> 8),
        pb_imm(0x00AFu, 0u, 1u),
    };

    int rc = 12;
    if (edenvk_maxwell_gpu_submit(gpu, pb, sizeof(pb)) == 0) {
        bool ok = true;
        for (uint32_t i = 0u; i < kElemCount; i++) {
            const uint32_t expected = (i + 1u) * 3u + 5u;
            if (ssbo_host[i] != expected) {
                std::fprintf(stderr, "first dispatch mismatch[%u]: got=%u exp=%u\n",
                             i, ssbo_host[i], expected);
                ok = false;
                break;
            }
        }
        /* Second dispatch exercises cached compute pipeline */
        const uint32_t pb2[] = {
            pb_imm(0x00AFu, 0u, 1u),
        };
        if (ok && edenvk_maxwell_gpu_submit(gpu, pb2, sizeof(pb2)) == 0) {
            for (uint32_t i = 0u; i < kElemCount; i++) {
                const uint32_t first = (i + 1u) * 3u + 5u;
                const uint32_t expected2 = first * 3u + 5u;
                if (ssbo_host[i] != expected2) {
                    std::fprintf(stderr, "second dispatch mismatch[%u]: got=%u exp=%u\n",
                                 i, ssbo_host[i], expected2);
                    ok = false;
                    break;
                }
            }
            if (ok) {
                std::printf("B1C0_COMPUTE_DISPATCH_SSBO_OK\n");
                rc = 0;
            }
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "b1c0_compute_dispatch_test.cpp"
            cpp_path.write_text(harness, encoding="utf-8")

            if sys.platform == "win32":
                rsp_path = tdp / "objs.rsp"
                rsp_path.write_text(
                    "\n".join(Path(p).as_posix() for p in objs) + "\n",
                    encoding="utf-8",
                )
                bin_path = tdp / "b1c0_compute_dispatch_test.exe"
                cmd = [
                    str(zig_bin),
                    "c++",
                    "-target", "x86_64-windows-gnu",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN",
                    "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    str(cpp_path),
                    f"@{rsp_path.as_posix()}",
                    "-luser32", "-lkernel32", "-lole32", "-lwinmm", "-luuid", "-lgdi32",
                    "-o", str(bin_path),
                ]
            else:
                bin_path = tdp / "b1c0_compute_dispatch_test"
                cmd = [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    str(cpp_path),
                    *objs,
                    "-ldl", "-lm",
                    "-o", str(bin_path),
                ]
            subprocess.check_call(cmd)
            env = dict(os.environ)
            env.pop("RECOMPDECK_ENABLE_COMPUTE", None)
            out = subprocess.check_output([str(bin_path)], text=True, env=env)
            self.assertIn("B1C0_COMPUTE_DISPATCH_SSBO_OK", out)

    def test_z16_sparse_mrt_cube_and_depth_disambig(self) -> None:
        if sys.platform == "win32":
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            try:
                zig_bin = mod.discover_zig()
            except FileNotFoundError:
                self.skipTest("Zig not found on Windows")
            obj_dir = RUNNER_DIR / "build_obj_win"
        else:
            cxx = shutil.which("g++") or shutil.which("c++")
            if not cxx:
                self.skipTest("No C++ compiler available")
            obj_dir = RUNNER_DIR / "build_obj"

        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")

        objs = [
            str(p)
            for p in sorted(obj_dir.rglob("*.o"))
            if p.name != "main.o"
        ]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        harness = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"
#include "shader_recompiler/program_header.h"

namespace {
constexpr u64 kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;

constexpr u64 EncAld128(u32 dst, u32 off) {
    return (0xEFD8ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncAst128(u32 off, u32 src) {
    return (0xEFF0ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | src;
}
constexpr u64 EncIpa(u32 dst, u32 attr) {
    return (0xE0ULL << 56) | (u64(attr & 0xFFu) << 30) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncLdc32(u32 dst, u32 cbuf_idx, u32 off) {
    return (0xEF90ULL << 48) | (4ULL << 48) | (u64(cbuf_idx & 0x1Fu) << 36) | kPredTrue |
           (u64(off & 0xFFFFu) << 20) | (255ULL << 8) | dst;
}
constexpr u64 EncTexs2dRgba(u32 da, u32 db, u32 ua, u32 vb, u32 cb_word) {
    return (0xD850ULL << 48) | (u64(cb_word & 0x1FFFu) << 36) |
           (u64(db & 0xFFu) << 28) | (u64(vb & 0xFFu) << 20) |
           kPredTrue | (u64(ua & 0xFFu) << 8) | da;
}
constexpr u64 EncTexsArr2dLzRgba(u32 da, u32 db, u32 idx_u_base, u32 v_reg, u32 cb_word) {
    return (0xD910ULL << 48) | (u64(cb_word & 0x1FFFu) << 36) |
           (u64(db & 0xFFu) << 28) | (u64(v_reg & 0xFFu) << 20) |
           kPredTrue | (u64(idx_u_base & 0xFFu) << 8) | da;
}
constexpr u64 EncTexsCubeRgba(u32 da, u32 db, u32 xy_base, u32 z_reg, u32 cb_word) {
    return (0xD990ULL << 48) | (u64(cb_word & 0x1FFFu) << 36) |
           (u64(db & 0xFFu) << 28) | (u64(z_reg & 0xFFu) << 20) |
           kPredTrue | (u64(xy_base & 0xFFu) << 8) | da;
}
constexpr u64 EncExit() {
    return (0xE300ULL << 48) | kPredTrue | 15ULL;
}
uint32_t PbInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v, uint32_t sub = 0) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t FBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
uint32_t PackAttr(uint32_t stream, uint32_t off, uint32_t sz, uint32_t type) {
    return (stream & 0x1Fu) | ((off & 0x3FFFu) << 7) | ((sz & 0x3Fu) << 21) | ((type & 7u) << 27);
}
uint64_t MakeGpfifoEntry(uint64_t gpu_va, uint32_t words) {
    return (gpu_va & 0xFFFFFFFFFCULL) | (static_cast<uint64_t>(words & 0x1FFFFFu) << 42);
}

struct GmmuMap {
    uint64_t gpu_base;
    uint64_t guest_base_off;
    uint64_t size;
};

bool TestGmmuResolve(void *ud, uint64_t gpu_va, uint64_t len, uint64_t *out_guest_va) {
    auto *maps = static_cast<std::vector<GmmuMap> *>(ud);
    for (const auto &m : *maps) {
        if (gpu_va >= m.gpu_base && len <= m.size && (gpu_va - m.gpu_base) <= m.size - len) {
            *out_guest_va = m.guest_base_off + (gpu_va - m.gpu_base);
            return true;
        }
    }
    return false;
}

uint32_t MakeSwizBits(uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    return (r << 19) | (g << 22) | (b << 25) | (a << 28);
}
} // namespace

int main() {
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;

    constexpr size_t kArenaSize = 1024u * 1024u;
    std::vector<uint8_t> arena(kArenaSize, 0u);
    std::vector<GmmuMap> gmmu_maps = {{0x400000000ULL, 0x0ULL, kArenaSize}};
    const uint64_t G = 0x400000000ULL;

    // VS @ 0x0000: reads pos (attr 0x80) and color/uv (attr 0x90) -> outputs 0x70 and 0x80
    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(arena.data() + 0x0000, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 8> vs_words = {
        kCtrlNoDep, EncAld128(0, 0x80), EncAld128(4, 0x90), EncAst128(0x70, 0),
        kCtrlNoDep, EncAst128(0x80, 4), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    // FS0 @ 0x1000: flat passthrough color from attr 0x80..0x8C
    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(arena.data() + 0x1000, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_pass_words = {
        kCtrlNoDep, EncIpa(0, 32), EncIpa(1, 33), EncIpa(2, 34),
        kCtrlNoDep, EncIpa(3, 35), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x1050, fs_pass_words.data(), sizeof(fs_pass_words));

    // FS1 @ 0x1200: TEXS 2D.LZ from c[0][0] using uv=(0.5, 0.5)
    std::memcpy(arena.data() + 0x1200, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_tex2d_words = {
        kCtrlNoDep, EncIpa(4, 32), EncIpa(5, 33), EncTexs2dRgba(0u, 2u, 4u, 5u, 0u),
        kCtrlNoDep, EncExit(), 0ULL, 0ULL,
    };
    std::memcpy(arena.data() + 0x1250, fs_tex2d_words.data(), sizeof(fs_tex2d_words));

    // FS2 @ 0x1400: TEXS ARRAY_2D.LZ from c[0][0], array_idx=c[0][4] (1u), uv=(0.5, 0.5)
    // Note: reg_a=R4 (aligned 2): R4=array_idx, R5=u, reg_b=R6=v
    std::memcpy(arena.data() + 0x1400, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_arr2d_words = {
        kCtrlNoDep, EncLdc32(4u, 0u, 4u), EncIpa(5u, 32u), EncIpa(6u, 33u),
        kCtrlNoDep, EncTexsArr2dLzRgba(0u, 2u, 4u, 6u, 0u), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x1450, fs_arr2d_words.data(), sizeof(fs_arr2d_words));

    // FS3 @ 0x1600: TEXS CUBE from c[0][0], dir = (+1, 0, 0) from attr0..2 (R4=x, R5=y, R6=z)
    std::memcpy(arena.data() + 0x1600, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_cube_words = {
        kCtrlNoDep, EncIpa(4u, 32u), EncIpa(5u, 33u), EncIpa(6u, 34u),
        kCtrlNoDep, EncTexsCubeRgba(0u, 2u, 4u, 6u, 0u), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x1650, fs_cube_words.data(), sizeof(fs_cube_words));

    struct Vert { float pos[4]; float col[4]; };
    const float z_base = 4.0f / 255.0f;
    const float z_ulp_off = z_base + 1.0e-7f; // 1-2 ULP off in float32, identical in D16_UNORM
    const std::array<Vert, 4> q_z_red = {{
        {{-1.0f, -1.0f, z_base, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{ 1.0f, -1.0f, z_base, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{ 1.0f,  1.0f, z_base, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{-1.0f,  1.0f, z_base, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
    }};
    const std::array<Vert, 4> q_z_green = {{
        {{-1.0f, -1.0f, z_ulp_off, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{ 1.0f, -1.0f, z_ulp_off, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{ 1.0f,  1.0f, z_ulp_off, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{-1.0f,  1.0f, z_ulp_off, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
    }};
    const std::array<Vert, 4> q_uv_half = {{
        {{-1.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{-1.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
    }};
    const std::array<Vert, 4> q_cube_px = {{
        {{-1.0f, -1.0f, 0.5f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.5f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.5f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.0f}},
        {{-1.0f,  1.0f, 0.5f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.0f}},
    }};
    std::memcpy(arena.data() + 0x2000, q_z_red.data(), sizeof(q_z_red));
    std::memcpy(arena.data() + 0x2100, q_z_green.data(), sizeof(q_z_green));
    std::memcpy(arena.data() + 0x2200, q_uv_half.data(), sizeof(q_uv_half));
    std::memcpy(arena.data() + 0x2300, q_cube_px.data(), sizeof(q_cube_px));
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    std::memcpy(arena.data() + 0x2400, idx, sizeof(idx));

    // Cbuf0 entries @ 0x3000..0x3300: [0]=tex_handle, [1]=layer_idx=1
    const uint32_t cb_depth[4] = {0u, 0u, 0u, 0u};
    const uint32_t cb_arr[4] = {1u, 1u, 0u, 0u};
    const uint32_t cb_cube[4] = {2u, 0u, 0u, 0u};
    const uint32_t cb_rt5[4] = {3u, 0u, 0u, 0u};
    std::memcpy(arena.data() + 0x3000, cb_depth, sizeof(cb_depth));
    std::memcpy(arena.data() + 0x3100, cb_arr, sizeof(cb_arr));
    std::memcpy(arena.data() + 0x3200, cb_cube, sizeof(cb_cube));
    std::memcpy(arena.data() + 0x3300, cb_rt5, sizeof(cb_rt5));

    // TSC @ 0x4100 (Clamp, Nearest)
    const uint32_t tsc0[8] = {(2u << 6) | (2u << 3) | 2u, (1u << 4) | 1u, 0u, 0u, 0u, 0u, 0u, 0u};
    std::memcpy(arena.data() + 0x4100, tsc0, sizeof(tsc0));

    // Target GPU VAs (all within 1MB arena):
    const uint64_t kRtZ16Out = G + 0x10000ULL;
    const uint64_t kZ16Va     = G + 0x20000ULL;
    const uint64_t kRt5Va     = G + 0x30000ULL;
    const uint64_t kArr0Va    = G + 0x40000ULL;
    const uint64_t kArr1Va    = G + 0x44000ULL; // 64x64 block-linear bl_h=3 max_mip=0 -> stride 0x4000
    const uint64_t kOutArrVa  = G + 0x50000ULL;
    const uint64_t kCube0Va   = G + 0x60000ULL; // 64x64 mipped Cube (bl_h=3, max_mip=6) -> stride 0x6000
    const uint64_t kOutCubeVa = G + 0x90000ULL;
    const uint64_t kOutDepthS = G + 0xA0000ULL;

    // TIC[0] @ 0x4000: depth Z16 (fmt=0x3A, 64x64, swiz=(R,R,R,1))
    const uint32_t tic_z16[8] = {
        0x3Au | MakeSwizBits(2u, 2u, 2u, 6u),
        static_cast<uint32_t>(kZ16Va & 0xFFFFFFFFULL),
        static_cast<uint32_t>(kZ16Va >> 32) | (3u << 21),
        (3u << 3),
        (1u << 23) | 63u,
        63u,
        0u, 0u,
    };
    // TIC[1] @ 0x4020: 2DArray (fmt=0x08 RGBA8, ttype=5, 64x64x2, bl_h=3, max_mip=0)
    const uint32_t tic_arr[8] = {
        0x08u | MakeSwizBits(2u, 3u, 4u, 5u),
        static_cast<uint32_t>(kArr0Va & 0xFFFFFFFFULL),
        static_cast<uint32_t>(kArr0Va >> 32) | (3u << 21),
        (3u << 3),
        (5u << 23) | 63u,
        (1u << 16) | 63u,
        0u, 0u,
    };
    // TIC[2] @ 0x4040: Cube (fmt=0x08 RGBA8, ttype=3, 64x64, bl_h=3, max_mip=6 -> stride 0x6000)
    const uint32_t tic_cube[8] = {
        0x08u | MakeSwizBits(2u, 3u, 4u, 5u),
        static_cast<uint32_t>(kCube0Va & 0xFFFFFFFFULL),
        static_cast<uint32_t>(kCube0Va >> 32) | (3u << 21),
        (3u << 3) | (6u << 28),
        (3u << 23) | 63u,
        63u,
        0u, 0u,
    };
    // TIC[3] @ 0x4060: 2D RGBA8 for kRt5Va
    const uint32_t tic_rt5[8] = {
        0x08u | MakeSwizBits(2u, 3u, 4u, 5u),
        static_cast<uint32_t>(kRt5Va & 0xFFFFFFFFULL),
        static_cast<uint32_t>(kRt5Va >> 32) | (3u << 21),
        (3u << 3),
        (1u << 23) | 63u,
        63u,
        0u, 0u,
    };
    std::memcpy(arena.data() + 0x4000, tic_z16, sizeof(tic_z16));
    std::memcpy(arena.data() + 0x4020, tic_arr, sizeof(tic_arr));
    std::memcpy(arena.data() + 0x4040, tic_cube, sizeof(tic_cube));
    std::memcpy(arena.data() + 0x4060, tic_rt5, sizeof(tic_rt5));

    std::vector<uint32_t> pb;
    auto push = [&](uint32_t w) { pb.push_back(w); };
    auto set_rt0 = [&](uint64_t va, uint32_t fmt) {
        push(PbImm(0x0487u, 1u));
        push(PbInc(0x0200u, 5u));
        push(static_cast<uint32_t>(va >> 32));
        push(static_cast<uint32_t>(va & 0xFFFFFFFFULL));
        push(64u); push(64u); push(fmt);
    };
    auto clear_rt = [&](float r, float g, float b, float a, uint32_t mask, uint32_t rt_idx = 0u) {
        push(PbInc(0x0360u, 4u));
        push(FBits(r)); push(FBits(g)); push(FBits(b)); push(FBits(a));
        push(PbImm(0x0674u, (rt_idx << 6) | mask));
    };
    auto bind_fs_cb0 = [&](uint64_t cb_va) {
        push(PbInc(0x08E0u, 3u));
        push(256u);
        push(static_cast<uint32_t>(cb_va >> 32));
        push(static_cast<uint32_t>(cb_va & 0xFFFFFFFFULL));
        push(PbImm(0x0924u, (0u << 4) | 1u));
    };
    auto emit_draw = [&](uint64_t vb_va, uint32_t vb_sz) {
        push(PbInc(0x0700u, 4u));
        push((1u << 12) | 32u);
        push(static_cast<uint32_t>(vb_va >> 32));
        push(static_cast<uint32_t>(vb_va & 0xFFFFFFFFULL));
        push(0u);
        push(PbInc(0x07C0u, 2u));
        push(static_cast<uint32_t>((vb_va + vb_sz - 1u) >> 32));
        push(static_cast<uint32_t>((vb_va + vb_sz - 1u) & 0xFFFFFFFFULL));
        push(PbImm(0x0586u, 4u));
        push(PbInc(0x05F2u, 7u));
        push(static_cast<uint32_t>((G + 0x2400ULL) >> 32));
        push(static_cast<uint32_t>((G + 0x2400ULL) & 0xFFFFFFFFULL));
        push(0u); push(sizeof(idx)); push(1u); push(0u); push(6u);
        push(PbImm(0x0585u, 0u));
    };

    // Common pipeline setup
    push(PbInc(0x0582u, 2u));
    push(static_cast<uint32_t>((G + 0x0000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x0000ULL) & 0xFFFFFFFFULL));
    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0000u);
    push(PbInc(0x0458u, 2u));
    push(PackAttr(0u, 0u, 0x01u, 7u));
    push(PackAttr(0u, 16u, 0x01u, 7u));
    push(PbInc(0x0280u, 6u));
    push(FBits(32.0f)); push(FBits(32.0f)); push(FBits(0.5f));
    push(FBits(32.0f)); push(FBits(32.0f)); push(FBits(0.5f));
    push(PbImm(0x035Fu, 1u)); /* depth_mode_zero_to_one = true */
    push(PbInc(0x0557u, 3u));
    push(static_cast<uint32_t>((G + 0x4100ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4100ULL) & 0xFFFFFFFFULL));
    push(15u);
    push(PbInc(0x055Du, 3u));
    push(static_cast<uint32_t>((G + 0x4000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4000ULL) & 0xFFFFFFFFULL));
    push(15u);
    push(PbImm(0x0924u, (0u << 4) | 1u));

    // === 1. Bug A: Z16_UNORM (0x13) ULP-identical quantization for EQUAL ===
    push(PbInc(0x03F8u, 3u));
    push(static_cast<uint32_t>(kZ16Va >> 32));
    push(static_cast<uint32_t>(kZ16Va & 0xFFFFFFFFULL));
    push(0x13u); /* Z16_UNORM */
    push(PbInc(0x048Au, 2u)); push(64u); push(64u);
    push(PbImm(0x054Eu, 1u)); /* depth_target_enable = 1 */
    set_rt0(kRtZ16Out, 0xD5u);
    push(PbInc(0x0364u, 1u)); push(FBits(1.0f));
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0x3Du);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);
    push(PbImm(0x04B3u, 1u)); /* depth_test_enable = 1 */
    push(PbImm(0x04BAu, 1u)); /* depth_write_enable = 1 */
    push(PbImm(0x04C3u, 0x0207u)); /* ALWAYS */
    emit_draw(G + 0x2000ULL, sizeof(q_z_red));
    push(PbImm(0x04BAu, 0u));
    push(PbImm(0x04C3u, 0x0202u)); /* EQUAL */
    emit_draw(G + 0x2100ULL, sizeof(q_z_green));

    // === 2. Bug D: depth_target_enable=1, depth_test_enable=0 does NOT block sampling kZ16Va ===
    // kZ16Va currently holds z_base = 4.0f/255.0f (~4/255); clear it to 0.25f first so it's unmistakable (~64)
    push(PbInc(0x0364u, 1u)); push(FBits(0.25f));
    push(PbImm(0x0674u, 0x01u)); /* clear depth only */
    set_rt0(kOutDepthS, 0xD5u);
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0x3Cu); /* clear color only */
    push(PbImm(0x04B3u, 0u)); /* depth_test_enable = 0 -> must not alias kZ16Va! */
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1200u);
    bind_fs_cb0(G + 0x3000ULL);
    emit_draw(G + 0x2200ULL, sizeof(q_uv_half));

    // === 3. Bug B: Sparse MRT (rts[0].format=0, rts[5].format=0xD5) + inactive slot (cm[5]=0) ===
    const uint64_t kOutRt5SampleVa = G + 0xB0000ULL;
    push(PbImm(0x054Eu, 0u));
    push(PbImm(0x03E4u, 0u)); /* color_mask_common = 0 */
    push(PbInc(0x0680u, 6u)); push(0u); push(0u); push(0u); push(0u); push(0u); push(0x1111u);
    push(PbImm(0x0487u, 6u)); /* rt_control = 6 */
    push(PbInc(0x0200u, 5u)); push(0u); push(0u); push(0u); push(0u); push(0u); /* rts[0] fmt=0 */
    push(PbInc(0x0200u + 5u * 16u, 5u));
    push(static_cast<uint32_t>(kRt5Va >> 32));
    push(static_cast<uint32_t>(kRt5Va & 0xFFFFFFFFULL));
    push(64u); push(64u); push(0xD5u);
    clear_rt(0.0f, 1.0f, 0.0f, 1.0f, 0x3Cu, 5u);
    // Now set rts[0]=kOutRt5SampleVa (cm[0]=0x1111) while rts[5]=kRt5Va stays set with cm[5]=0 -> must NOT block sampling kRt5Va!
    push(PbInc(0x0680u, 6u)); push(0x1111u); push(0u); push(0u); push(0u); push(0u); push(0u);
    push(PbInc(0x0200u, 5u));
    push(static_cast<uint32_t>(kOutRt5SampleVa >> 32));
    push(static_cast<uint32_t>(kOutRt5SampleVa & 0xFFFFFFFFULL));
    push(64u); push(64u); push(0xD5u);
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0x3Cu, 0u);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1200u);
    bind_fs_cb0(G + 0x3300ULL);
    emit_draw(G + 0x2200ULL, sizeof(q_uv_half));
    // Restore common color_mask
    push(PbImm(0x03E4u, 1u));
    push(PbImm(0x0680u, 0x1111u));
    push(PbImm(0x0487u, 1u));
    push(PbInc(0x0200u + 5u * 16u, 5u)); push(0u); push(0u); push(0u); push(0u); push(0u);

    // === 4. Bug C: 2DArray (ttype=5, 2 layers) + re-copy on last_use_seq advance ===
    set_rt0(kArr0Va, 0xD5u);
    clear_rt(1.0f, 0.0f, 0.0f, 1.0f, 0x3Cu); // layer 0 = red
    set_rt0(kArr1Va, 0xD5u);
    clear_rt(0.0f, 0.0f, 1.0f, 1.0f, 0x3Cu); // layer 1 = blue
    set_rt0(kOutArrVa, 0xD5u);
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0x3Cu);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1400u);
    bind_fs_cb0(G + 0x3100ULL);
    emit_draw(G + 0x2200ULL, sizeof(q_uv_half));

    // === 5. Bug C: Cube (ttype=3, 6 faces) ===
    set_rt0(kCube0Va, 0xD5u);
    clear_rt(0.0f, 1.0f, 1.0f, 1.0f, 0x3Cu); // face 0 (+X) = cyan
    set_rt0(kOutCubeVa, 0xD5u);
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0x3Cu);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1600u);
    bind_fs_cb0(G + 0x3200ULL);
    emit_draw(G + 0x2300ULL, sizeof(q_cube_px));

    std::memcpy(arena.data() + 0x6000, pb.data(), pb.size() * sizeof(uint32_t));
    const uint64_t gpfifo1[1] = {MakeGpfifoEntry(G + 0x6000ULL, static_cast<uint32_t>(pb.size()))};

    // Second submission updates kArr1Va to green and re-samples TIC[1] into kOutArrVa
    std::vector<uint32_t> pb2;
    auto push2 = [&](uint32_t w) { pb2.push_back(w); };
    push2(PbImm(0x0487u, 1u));
    push2(PbInc(0x0200u, 5u));
    push2(static_cast<uint32_t>(kArr1Va >> 32)); push2(static_cast<uint32_t>(kArr1Va & 0xFFFFFFFFULL));
    push2(64u); push2(64u); push2(0xD5u);
    push2(PbInc(0x0360u, 4u));
    push2(FBits(0.0f)); push2(FBits(1.0f)); push2(FBits(0.0f)); push2(FBits(1.0f));
    push2(PbImm(0x0674u, 0x3Cu));
    push2(PbInc(0x0200u, 5u));
    push2(static_cast<uint32_t>(kOutArrVa >> 32)); push2(static_cast<uint32_t>(kOutArrVa & 0xFFFFFFFFULL));
    push2(64u); push2(64u); push2(0xD5u);
    push2(PbInc(0x0850u, 2u)); push2(0x51u); push2(0x1400u);
    push2(PbInc(0x08E0u, 3u)); push2(256u); push2(static_cast<uint32_t>((G + 0x3100ULL) >> 32)); push2(static_cast<uint32_t>((G + 0x3100ULL) & 0xFFFFFFFFULL));
    push2(PbImm(0x0924u, (0u << 4) | 1u));
    push2(PbInc(0x0700u, 4u));
    push2((1u << 12) | 32u);
    push2(static_cast<uint32_t>((G + 0x2200ULL) >> 32));
    push2(static_cast<uint32_t>((G + 0x2200ULL) & 0xFFFFFFFFULL));
    push2(0u);
    push2(PbInc(0x07C0u, 2u));
    push2(static_cast<uint32_t>((G + 0x2200ULL + sizeof(q_uv_half) - 1u) >> 32));
    push2(static_cast<uint32_t>((G + 0x2200ULL + sizeof(q_uv_half) - 1u) & 0xFFFFFFFFULL));
    push2(PbImm(0x0586u, 4u));
    push2(PbInc(0x05F2u, 7u));
    push2(static_cast<uint32_t>((G + 0x2400ULL) >> 32));
    push2(static_cast<uint32_t>((G + 0x2400ULL) & 0xFFFFFFFFULL));
    push2(0u); push2(sizeof(idx)); push2(1u); push2(0u); push2(6u);
    push2(PbImm(0x0585u, 0u));
    std::memcpy(arena.data() + 0x7000, pb2.data(), pb2.size() * sizeof(uint32_t));
    const uint64_t gpfifo2[1] = {MakeGpfifoEntry(G + 0x7000ULL, static_cast<uint32_t>(pb2.size()))};

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) return 11;
    edenvk_set_gmmu_resolver(gpu, TestGmmuResolve, &gmmu_maps);

    int rc = 12;
    const size_t px_off = (32u * 64u + 32u) * 4u;
    if (edenvk_maxwell_gpu_submit_gpfifo(gpu, gpfifo1, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kRtZ16Out, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutDepthS, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutRt5SampleVa, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutArrVa, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutCubeVa, 64u, 64u, 64u, 1u) == 0) {
        const uint8_t *p_z16  = arena.data() + 0x10000 + px_off;
        const uint8_t *p_rt5  = arena.data() + 0xB0000 + px_off;
        const uint8_t *p_arr1 = arena.data() + 0x50000 + px_off;
        const uint8_t *p_cube = arena.data() + 0x90000 + px_off;
        const uint8_t *p_ds   = arena.data() + 0xA0000 + px_off;

        auto near_u8 = [](uint8_t a, uint8_t b, uint32_t tol = 4u) -> bool {
            return static_cast<uint32_t>(a > b ? (a - b) : (b - a)) <= tol;
        };
        const bool ok_z16  = (p_z16[0] <= 4u && near_u8(p_z16[1], 255u) && p_z16[2] <= 4u);
        const bool ok_ds   = (near_u8(p_ds[0], 64u, 6u) && near_u8(p_ds[1], 64u, 6u) && near_u8(p_ds[2], 64u, 6u));
        const bool ok_rt5  = (p_rt5[0] <= 4u && near_u8(p_rt5[1], 255u) && p_rt5[2] <= 4u);
        const bool ok_arr1 = (p_arr1[0] <= 4u && p_arr1[1] <= 4u && near_u8(p_arr1[2], 255u));
        const bool ok_cube = (p_cube[0] <= 4u && near_u8(p_cube[1], 255u) && near_u8(p_cube[2], 255u));

        bool ok_arr2 = false;
        if (edenvk_maxwell_gpu_submit_gpfifo(gpu, gpfifo2, 1u) == 0 &&
            edenvk_maxwell_gpu_present_buffer(gpu, kOutArrVa, 64u, 64u, 64u, 1u) == 0) {
            ok_arr2 = (p_arr1[0] <= 4u && near_u8(p_arr1[1], 255u) && p_arr1[2] <= 4u);
        }

        if (ok_z16 && ok_ds && ok_rt5 && ok_arr1 && ok_arr2 && ok_cube) {
            std::printf("Z16_SPARSE_MRT_CUBE_DEPTH_DISAMBIG_OK\n");
            rc = 0;
        } else {
            std::fprintf(stderr,
                         "FAIL z16=%d(%u,%u,%u) ds=%d(%u,%u,%u) rt5=%d(%u,%u,%u) "
                         "arr1=%d arr2=%d(%u,%u,%u) cube=%d(%u,%u,%u)\n",
                         ok_z16, p_z16[0], p_z16[1], p_z16[2],
                         ok_ds, p_ds[0], p_ds[1], p_ds[2],
                         ok_rt5, p_rt5[0], p_rt5[1], p_rt5[2],
                         ok_arr1, ok_arr2, p_arr1[0], p_arr1[1], p_arr1[2],
                         ok_cube, p_cube[0], p_cube[1], p_cube[2]);
            rc = 13;
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "z16_sparse_mrt_cube_test.cpp"
            cpp_path.write_text(harness, encoding="utf-8")

            if sys.platform == "win32":
                rsp_path = tdp / "objs.rsp"
                rsp_path.write_text(
                    "\n".join(Path(p).as_posix() for p in objs) + "\n",
                    encoding="utf-8",
                )
                bin_path = tdp / "z16_sparse_mrt_cube_test.exe"
                cmd = [
                    str(zig_bin),
                    "c++",
                    "-target", "x86_64-windows-gnu",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN",
                    "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    f"@{rsp_path.as_posix()}",
                    "-luser32", "-lkernel32", "-lole32", "-lwinmm", "-luuid", "-lgdi32",
                    "-o", str(bin_path),
                ]
            else:
                bin_path = tdp / "z16_sparse_mrt_cube_test"
                cmd = [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    *objs,
                    "-ldl", "-lm",
                    "-o", str(bin_path),
                ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_path)], text=True)
            self.assertIn("Z16_SPARSE_MRT_CUBE_DEPTH_DISAMBIG_OK", out)

    def test_clear_flush_multimip_proxy_and_color3d(self) -> None:
        if sys.platform == "win32":
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            try:
                zig_bin = mod.discover_zig()
            except FileNotFoundError:
                self.skipTest("Zig not found on Windows")
            obj_dir = RUNNER_DIR / "build_obj_win"
        else:
            cxx = shutil.which("g++") or shutil.which("c++")
            if not cxx:
                self.skipTest("No C++ compiler available")
            obj_dir = RUNNER_DIR / "build_obj"

        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")

        objs = [
            str(p)
            for p in sorted(obj_dir.rglob("*.o"))
            if p.name != "main.o"
        ]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        harness = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"
#include "shader_recompiler/program_header.h"

namespace {
constexpr u64 kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;

constexpr u64 EncAld128(u32 dst, u32 off) {
    return (0xEFD8ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncAst128(u32 off, u32 src) {
    return (0xEFF0ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | src;
}
constexpr u64 EncIpa(u32 dst, u32 attr) {
    return (0xE0ULL << 56) | (u64(attr & 0xFFu) << 30) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncTexs2dImplicitRgba(u32 da, u32 db, u32 ua, u32 vb, u32 cb_word) {
    return (0xD830ULL << 48) | (u64(cb_word & 0x1FFFu) << 36) |
           (u64(db & 0xFFu) << 28) | (u64(vb & 0xFFu) << 20) |
           kPredTrue | (u64(ua & 0xFFu) << 8) | da;
}
constexpr u64 EncTexs3dImplicitRgba(u32 da, u32 db, u32 uv_base, u32 w_reg, u32 cb_word) {
    return (0xD950ULL << 48) | (u64(cb_word & 0x1FFFu) << 36) |
           (u64(db & 0xFFu) << 28) | (u64(w_reg & 0xFFu) << 20) |
           kPredTrue | (u64(uv_base & 0xFFu) << 8) | da;
}
constexpr u64 EncExit() {
    return (0xE300ULL << 48) | kPredTrue | 15ULL;
}
uint32_t PbInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v, uint32_t sub = 0) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t FBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
uint32_t PackAttr(uint32_t stream, uint32_t off, uint32_t sz, uint32_t type) {
    return (stream & 0x1Fu) | ((off & 0x3FFFu) << 7) | ((sz & 0x3Fu) << 21) | ((type & 7u) << 27);
}
uint64_t MakeGpfifoEntry(uint64_t gpu_va, uint32_t words) {
    return (gpu_va & 0xFFFFFFFFFCULL) | (static_cast<uint64_t>(words & 0x1FFFFFu) << 42);
}
struct GmmuMap {
    uint64_t gpu_base;
    uint64_t guest_base_off;
    uint64_t size;
};
bool TestGmmuResolve(void *ud, uint64_t gpu_va, uint64_t len, uint64_t *out_guest_va) {
    auto *maps = static_cast<std::vector<GmmuMap> *>(ud);
    for (const auto &m : *maps) {
        if (gpu_va >= m.gpu_base && len <= m.size && (gpu_va - m.gpu_base) <= m.size - len) {
            *out_guest_va = m.guest_base_off + (gpu_va - m.gpu_base);
            return true;
        }
    }
    return false;
}
uint32_t MakeSwizBits(uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    return (r << 19) | (g << 22) | (b << 25) | (a << 28);
}
} // namespace

int main() {
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;

    constexpr size_t kArenaSize = 2u * 1024u * 1024u;
    std::vector<uint8_t> arena(kArenaSize, 0u);
    std::vector<GmmuMap> gmmu_maps = {{0x400000000ULL, 0x0ULL, kArenaSize}};
    const uint64_t G = 0x400000000ULL;

    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(arena.data() + 0x0000, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 8> vs_words = {
        kCtrlNoDep, EncAld128(0, 0x80), EncAld128(4, 0x90), EncAst128(0x70, 0),
        kCtrlNoDep, EncAst128(0x80, 4), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(arena.data() + 0x1000, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_tex2d_words = {
        kCtrlNoDep, EncIpa(4, 32), EncIpa(5, 33), EncTexs2dImplicitRgba(0u, 2u, 4u, 5u, 0u),
        kCtrlNoDep, EncExit(), 0ULL, 0ULL,
    };
    std::memcpy(arena.data() + 0x1050, fs_tex2d_words.data(), sizeof(fs_tex2d_words));

    std::memcpy(arena.data() + 0x1200, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_tex3d_words = {
        kCtrlNoDep, EncIpa(4, 32), EncIpa(5, 33), EncIpa(6, 34),
        kCtrlNoDep, EncTexs3dImplicitRgba(0u, 2u, 4u, 6u, 0u), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x1250, fs_tex3d_words.data(), sizeof(fs_tex3d_words));

    struct Vert { float pos[4]; float uv[4]; };
    const std::array<Vert, 4> q_uv_half = {{
        {{-1.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{-1.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
    }};
    const std::array<Vert, 4> q_3d_z1 = {{
        {{-1.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.75f, 0.0f}},
        {{ 1.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.75f, 0.0f}},
        {{ 1.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.75f, 0.0f}},
        {{-1.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.75f, 0.0f}},
    }};
    std::memcpy(arena.data() + 0x2000, q_uv_half.data(), sizeof(q_uv_half));
    std::memcpy(arena.data() + 0x2100, q_3d_z1.data(), sizeof(q_3d_z1));
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    std::memcpy(arena.data() + 0x2400, idx, sizeof(idx));

    auto write_cb = [&](uint32_t off, uint32_t tic_idx, uint32_t tsc_idx) {
        const uint32_t h[4] = {(tsc_idx << 20) | tic_idx, 0u, 0u, 0u};
        std::memcpy(arena.data() + off, h, sizeof(h));
    };
    write_cb(0x3000u, 0u, 0u);
    write_cb(0x3100u, 1u, 0u);
    write_cb(0x3200u, 2u, 0u);
    write_cb(0x3300u, 3u, 0u);
    write_cb(0x3400u, 4u, 1u);
    write_cb(0x3500u, 4u, 2u);
    write_cb(0x3600u, 5u, 0u);

    // TSC[0]: NEAREST, mip_filter=NONE(1)
    // TSC[1]: NEAREST, mip_filter=LINEAR(3), minLod=1.0, maxLod=1.0
    // TSC[2]: NEAREST, mip_filter=LINEAR(3), minLod=2.0, maxLod=2.0
    const uint32_t tsc0[8] = {(2u << 6) | (2u << 3) | 2u, (1u << 6) | (1u << 4) | 1u, 0u, 0u, 0u, 0u, 0u, 0u};
    const uint32_t tsc1[8] = {(2u << 6) | (2u << 3) | 2u, (3u << 6) | (1u << 4) | 1u, 0x00100100u, 0u, 0u, 0u, 0u, 0u};
    const uint32_t tsc2[8] = {(2u << 6) | (2u << 3) | 2u, (3u << 6) | (1u << 4) | 1u, 0x00200200u, 0u, 0u, 0u, 0u, 0u};
    std::memcpy(arena.data() + 0x4100u, tsc0, sizeof(tsc0));
    std::memcpy(arena.data() + 0x4120u, tsc1, sizeof(tsc1));
    std::memcpy(arena.data() + 0x4140u, tsc2, sizeof(tsc2));

    const uint64_t kA1_0      = G + 0x10000ULL;
    const uint64_t kA1_1      = G + 0x18000ULL;
    const uint64_t kA1_2      = G + 0x20000ULL;
    const uint64_t kA1_3      = G + 0x28000ULL;
    const uint64_t kA2_rt0    = G + 0x30000ULL;
    const uint64_t kA2_rt1    = G + 0x38000ULL;
    const uint64_t kA2_rt1_b  = G + 0x40000ULL;
    const uint64_t kA3_rt0    = G + 0x48000ULL;
    const uint64_t kA3_rt1    = G + 0x50000ULL;
    const uint64_t kMipBaseVa = G + 0x60000ULL; // +0x0 (64x64), +0x4000 (32x32), +0x5000 (16x16)
    const uint64_t kVol3dVa   = G + 0x70000ULL; // 16x8x2 RGBA8 (z=0 red, z=1 cyan) + stale 4x4 2D RT

    const uint64_t kOutA1_1   = G + 0x80000ULL;
    const uint64_t kOutA1_3   = G + 0x88000ULL;
    const uint64_t kOutA2     = G + 0x90000ULL;
    const uint64_t kOutA3     = G + 0x98000ULL;
    const uint64_t kOutMip1   = G + 0xA0000ULL;
    const uint64_t kOutMip2   = G + 0xA8000ULL;
    const uint64_t kOut3d     = G + 0xB0000ULL;

    // Populate 3D texture memory at 0x70000: 16x8x2 RGBA8, hv=3, bl_h=0, gob_d=0 -> 512 bytes per slice
    for (uint32_t i = 0u; i < 128u; i++) {
        uint8_t *p0 = arena.data() + 0x70000u + i * 4u;
        p0[0] = 255u; p0[1] = 0u; p0[2] = 0u; p0[3] = 255u;
        uint8_t *p1 = arena.data() + 0x70200u + i * 4u;
        p1[0] = 0u; p1[1] = 255u; p1[2] = 255u; p1[3] = 255u;
    }

    auto write_tic_2d = [&](uint32_t idx_slot, uint64_t va, uint32_t w, uint32_t h, uint32_t bl_h, uint32_t max_mip) {
        const uint32_t tic[8] = {
            0x08u | MakeSwizBits(2u, 3u, 4u, 5u),
            static_cast<uint32_t>(va & 0xFFFFFFFFULL),
            static_cast<uint32_t>(va >> 32) | (3u << 21),
            (bl_h << 3) | (max_mip << 28),
            (1u << 23) | (w - 1u),
            (h - 1u),
            0u, 0u,
        };
        std::memcpy(arena.data() + 0x4000u + idx_slot * 32u, tic, sizeof(tic));
    };
    write_tic_2d(0u, kA1_1, 64u, 64u, 3u, 0u);
    write_tic_2d(1u, kA1_3, 64u, 64u, 3u, 0u);
    write_tic_2d(2u, kA2_rt1, 64u, 64u, 3u, 0u);
    write_tic_2d(3u, kA3_rt1, 64u, 64u, 3u, 0u);
    write_tic_2d(4u, kMipBaseVa, 64u, 64u, 3u, 2u);
    const uint32_t tic5_3d[8] = {
        0x08u | MakeSwizBits(2u, 3u, 4u, 5u),
        static_cast<uint32_t>(kVol3dVa & 0xFFFFFFFFULL),
        static_cast<uint32_t>(kVol3dVa >> 32) | (3u << 21),
        (1u << 28), // max_mip = 1, bl_h = 0, gob_d = 0
        (2u << 23) | 15u, // Color3D (ttype=2), w=16
        (1u << 16) | 7u,  // depth=2, h=8
        0u, 0u,
    };
    std::memcpy(arena.data() + 0x4000u + 5u * 32u, tic5_3d, sizeof(tic5_3d));

    std::vector<uint32_t> pb;
    auto push = [&](uint32_t w) { pb.push_back(w); };
    auto set_rt_slot = [&](uint32_t slot, uint64_t va, uint32_t w, uint32_t h, uint32_t fmt) {
        push(PbInc(0x0200u + slot * 16u, 5u));
        push(static_cast<uint32_t>(va >> 32));
        push(static_cast<uint32_t>(va & 0xFFFFFFFFULL));
        push(w); push(h); push(fmt);
    };
    auto clear_rt = [&](float r, float g, float b, float a, uint32_t rt_idx = 0u) {
        push(PbInc(0x0360u, 4u));
        push(FBits(r)); push(FBits(g)); push(FBits(b)); push(FBits(a));
        push(PbImm(0x0674u, (rt_idx << 6) | 0x3Cu));
    };
    auto bind_fs_cb0 = [&](uint64_t cb_va) {
        push(PbInc(0x08E0u, 3u));
        push(256u);
        push(static_cast<uint32_t>(cb_va >> 32));
        push(static_cast<uint32_t>(cb_va & 0xFFFFFFFFULL));
        push(PbImm(0x0924u, (0u << 4) | 1u));
    };
    auto emit_draw = [&](uint64_t vb_va, uint32_t vb_sz) {
        push(PbInc(0x0700u, 4u));
        push((1u << 12) | 32u);
        push(static_cast<uint32_t>(vb_va >> 32));
        push(static_cast<uint32_t>(vb_va & 0xFFFFFFFFULL));
        push(0u);
        push(PbInc(0x07C0u, 2u));
        push(static_cast<uint32_t>((vb_va + vb_sz - 1u) >> 32));
        push(static_cast<uint32_t>((vb_va + vb_sz - 1u) & 0xFFFFFFFFULL));
        push(PbImm(0x0586u, 4u));
        push(PbInc(0x05F2u, 7u));
        push(static_cast<uint32_t>((G + 0x2400ULL) >> 32));
        push(static_cast<uint32_t>((G + 0x2400ULL) & 0xFFFFFFFFULL));
        push(0u); push(sizeof(idx)); push(1u); push(0u); push(6u);
        push(PbImm(0x0585u, 0u));
    };

    // Common setup
    push(PbImm(0x048Du, 0u)); // sampler_binding_via_header = 0 (TSC in handle[31:20])
    push(PbInc(0x0582u, 2u));
    push(static_cast<uint32_t>((G + 0x0000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x0000ULL) & 0xFFFFFFFFULL));
    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0000u);
    push(PbInc(0x0458u, 2u));
    push(PackAttr(0u, 0u, 0x01u, 7u));
    push(PackAttr(0u, 16u, 0x01u, 7u));
    push(PbInc(0x0557u, 3u));
    push(static_cast<uint32_t>((G + 0x4100ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4100ULL) & 0xFFFFFFFFULL));
    push(15u);
    push(PbInc(0x055Du, 3u));
    push(static_cast<uint32_t>((G + 0x4000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4000ULL) & 0xFFFFFFFFULL));
    push(15u);

    // (a1) rt_control shrink (4 -> 2) flushes rt_idx=3 clear BEFORE rt_control shrinks
    push(PbImm(0x0487u, 4u));
    set_rt_slot(0u, kA1_0, 64u, 64u, 0xD5u);
    set_rt_slot(1u, kA1_1, 64u, 64u, 0xD5u);
    set_rt_slot(2u, kA1_2, 64u, 64u, 0xD5u);
    set_rt_slot(3u, kA1_3, 64u, 64u, 0xD5u);
    clear_rt(1.0f, 0.0f, 0.0f, 1.0f, 0u);
    clear_rt(0.0f, 1.0f, 0.0f, 1.0f, 1u);
    clear_rt(0.0f, 0.0f, 1.0f, 1.0f, 3u); // pending on rt_idx=3
    push(PbImm(0x0487u, 2u));             // must flush rt_idx=3 Blue into kA1_3!
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0u);

    // (a2) rts[1] mutation flushes rt_idx=1 Yellow clear into kA2_rt1
    push(PbImm(0x0487u, 2u));
    set_rt_slot(0u, kA2_rt0, 64u, 64u, 0xD5u);
    set_rt_slot(1u, kA2_rt1, 64u, 64u, 0xD5u);
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0u);
    clear_rt(0.0f, 1.0f, 0.0f, 1.0f, 1u);
    clear_rt(1.0f, 1.0f, 0.0f, 1.0f, 1u); // pending Yellow on kA2_rt1
    set_rt_slot(1u, kA2_rt1_b, 64u, 64u, 0xD5u); // mutating rts[1] must flush Yellow into kA2_rt1
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0u);

    // (a3) clear_rt_index >= mrt_count (3 >= 2) must NOT clamp to rt_idx=1
    push(PbImm(0x0487u, 2u));
    set_rt_slot(0u, kA3_rt0, 64u, 64u, 0xD5u);
    set_rt_slot(1u, kA3_rt1, 64u, 64u, 0xD5u);
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0u);
    clear_rt(0.0f, 1.0f, 0.0f, 1.0f, 1u);
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0u); // flushes Green into kA3_rt1; MRT2 now initialized
    clear_rt(1.0f, 0.0f, 0.0f, 1.0f, 3u); // out-of-range rt_idx=3 -> must NOT wipe kA3_rt1!

    // (b) Multi-mip RT pyramid: mip0=Red(64x64), mip1=Green(32x32), mip2=Blue(16x16)
    push(PbImm(0x0487u, 1u));
    set_rt_slot(0u, kMipBaseVa + 0x0000ULL, 64u, 64u, 0xD5u);
    clear_rt(1.0f, 0.0f, 0.0f, 1.0f, 0u);
    set_rt_slot(0u, kMipBaseVa + 0x4000ULL, 32u, 32u, 0xD5u);
    clear_rt(0.0f, 1.0f, 0.0f, 1.0f, 0u);
    set_rt_slot(0u, kMipBaseVa + 0x5000ULL, 16u, 16u, 0xD5u);
    clear_rt(0.0f, 0.0f, 1.0f, 1.0f, 0u);

    // (c) Stale 4x4 2D RT at kVol3dVa (Red)
    set_rt_slot(0u, kVol3dVa, 4u, 4u, 0xD5u);
    clear_rt(1.0f, 0.0f, 0.0f, 1.0f, 0u);

    // Sample all targets into 64x64 outputs
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);
    auto sample_2d_to = [&](uint64_t out_va, uint64_t cb_va) {
        set_rt_slot(0u, out_va, 64u, 64u, 0xD5u);
        clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0u);
        bind_fs_cb0(cb_va);
        emit_draw(G + 0x2000ULL, sizeof(q_uv_half));
    };
    sample_2d_to(kOutA1_1, G + 0x3000ULL);
    sample_2d_to(kOutA1_3, G + 0x3100ULL);
    sample_2d_to(kOutA2,   G + 0x3200ULL);
    sample_2d_to(kOutA3,   G + 0x3300ULL);
    sample_2d_to(kOutMip1, G + 0x3400ULL);
    sample_2d_to(kOutMip2, G + 0x3500ULL);

    // Sample Color3D (z=1 -> Cyan)
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1200u);
    set_rt_slot(0u, kOut3d, 64u, 64u, 0xD5u);
    clear_rt(0.0f, 0.0f, 0.0f, 1.0f, 0u);
    bind_fs_cb0(G + 0x3600ULL);
    emit_draw(G + 0x2100ULL, sizeof(q_3d_z1));

    std::memcpy(arena.data() + 0x6000u, pb.data(), pb.size() * sizeof(uint32_t));
    const uint64_t gpfifo[1] = {MakeGpfifoEntry(G + 0x6000ULL, static_cast<uint32_t>(pb.size()))};

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) return 11;
    edenvk_set_gmmu_resolver(gpu, TestGmmuResolve, &gmmu_maps);

    int rc = 12;
    const size_t px_off = (32u * 64u + 32u) * 4u;
    if (edenvk_maxwell_gpu_submit_gpfifo(gpu, gpfifo, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutA1_1, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutA1_3, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutA2,   64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutA3,   64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutMip1, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutMip2, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOut3d,   64u, 64u, 64u, 1u) == 0) {
        const uint8_t *p_a1_1 = arena.data() + 0x80000u + px_off;
        const uint8_t *p_a1_3 = arena.data() + 0x88000u + px_off;
        const uint8_t *p_a2   = arena.data() + 0x90000u + px_off;
        const uint8_t *p_a3   = arena.data() + 0x98000u + px_off;
        const uint8_t *p_mip1 = arena.data() + 0xA0000u + px_off;
        const uint8_t *p_mip2 = arena.data() + 0xA8000u + px_off;
        const uint8_t *p_3d   = arena.data() + 0xB0000u + px_off;

        auto near_u8 = [](uint8_t a, uint8_t b, uint32_t tol = 4u) -> bool {
            return static_cast<uint32_t>(a > b ? (a - b) : (b - a)) <= tol;
        };
        const bool ok_a1_1 = (p_a1_1[0] <= 4u && near_u8(p_a1_1[1], 255u) && p_a1_1[2] <= 4u);
        const bool ok_a1_3 = (p_a1_3[0] <= 4u && p_a1_3[1] <= 4u && near_u8(p_a1_3[2], 255u));
        const bool ok_a2   = (near_u8(p_a2[0], 255u) && near_u8(p_a2[1], 255u) && p_a2[2] <= 4u);
        const bool ok_a3   = (p_a3[0] <= 4u && near_u8(p_a3[1], 255u) && p_a3[2] <= 4u);
        const bool ok_mip1 = (p_mip1[0] <= 4u && near_u8(p_mip1[1], 255u) && p_mip1[2] <= 4u);
        const bool ok_mip2 = (p_mip2[0] <= 4u && p_mip2[1] <= 4u && near_u8(p_mip2[2], 255u));
        const bool ok_3d   = (p_3d[0] <= 4u && near_u8(p_3d[1], 255u) && near_u8(p_3d[2], 255u));

        if (ok_a1_1 && ok_a1_3 && ok_a2 && ok_a3 && ok_mip1 && ok_mip2 && ok_3d) {
            std::printf("CLEAR_FLUSH_MULTIMIP_PROXY_COLOR3D_OK\n");
            rc = 0;
        } else {
            std::fprintf(
                stderr,
                "FAIL a1_1=%d(%u,%u,%u) a1_3=%d(%u,%u,%u) a2=%d(%u,%u,%u) a3=%d(%u,%u,%u) "
                "mip1=%d(%u,%u,%u) mip2=%d(%u,%u,%u) d3=%d(%u,%u,%u)\n",
                ok_a1_1, p_a1_1[0], p_a1_1[1], p_a1_1[2],
                ok_a1_3, p_a1_3[0], p_a1_3[1], p_a1_3[2],
                ok_a2,   p_a2[0],   p_a2[1],   p_a2[2],
                ok_a3,   p_a3[0],   p_a3[1],   p_a3[2],
                ok_mip1, p_mip1[0], p_mip1[1], p_mip1[2],
                ok_mip2, p_mip2[0], p_mip2[1], p_mip2[2],
                ok_3d,   p_3d[0],   p_3d[1],   p_3d[2]
            );
            rc = 13;
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "clear_flush_multimip_color3d_test.cpp"
            cpp_path.write_text(harness, encoding="utf-8")

            if sys.platform == "win32":
                rsp_path = tdp / "objs.rsp"
                rsp_path.write_text(
                    "\n".join(Path(p).as_posix() for p in objs) + "\n",
                    encoding="utf-8",
                )
                bin_path = tdp / "clear_flush_multimip_color3d_test.exe"
                cmd = [
                    str(zig_bin),
                    "c++",
                    "-target", "x86_64-windows-gnu",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN",
                    "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    f"@{rsp_path.as_posix()}",
                    "-luser32", "-lkernel32", "-lole32", "-lwinmm", "-luuid", "-lgdi32",
                    "-o", str(bin_path),
                ]
            else:
                bin_path = tdp / "clear_flush_multimip_color3d_test"
                cmd = [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    *objs,
                    "-ldl", "-lm",
                    "-o", str(bin_path),
                ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_path)], text=True)
            self.assertIn("CLEAR_FLUSH_MULTIMIP_PROXY_COLOR3D_OK", out)

    def test_batch_dedup_invalidation_stream_mask_and_depth_dim_on_gpu(self) -> None:
        if sys.platform == "win32":
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            try:
                zig_bin = mod.discover_zig()
            except FileNotFoundError:
                self.skipTest("Zig not found on Windows")
            obj_dir = RUNNER_DIR / "build_obj_win"
        else:
            cxx = shutil.which("g++") or shutil.which("c++")
            if not cxx:
                self.skipTest("No C++ compiler available")
            obj_dir = RUNNER_DIR / "build_obj"

        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")

        objs = [
            str(p)
            for p in sorted(obj_dir.rglob("*.o"))
            if p.name != "main.o"
        ]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        harness = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

using u32 = uint32_t;
using u64 = uint64_t;

namespace {
constexpr u64 kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;

constexpr u64 EncAld128(u32 dst, u32 off) {
    return (0xEFD8ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncAst128(u32 off, u32 src) {
    return (0xEFF0ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | src;
}
constexpr u64 EncLdc32(u32 dst, u32 cbuf_idx, u32 off) {
    return (0xEF90ULL << 48) | (4ULL << 48) | (u64(cbuf_idx & 0x1Fu) << 36) | kPredTrue |
           (u64(off & 0xFFFFu) << 20) | (255ULL << 8) | dst;
}
constexpr u64 EncIpa(u32 dst, u32 attr) {
    return (0xE0ULL << 56) | (u64(attr & 0xFFu) << 30) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncTexs2dImplicitRgba(u32 da, u32 db, u32 ua, u32 vb, u32 cb_word) {
    return (0xD830ULL << 48) | (u64(cb_word & 0x1FFFu) << 36) |
           (u64(db & 0xFFu) << 28) | (u64(vb & 0xFFu) << 20) |
           kPredTrue | (u64(ua & 0xFFu) << 8) | da;
}
constexpr u64 EncExit() {
    return (0xE300ULL << 48) | kPredTrue | 15ULL;
}
uint32_t PbInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbNonInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (3u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v, uint32_t sub = 0) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t FBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
uint32_t PackAttr(uint32_t stream, uint32_t off, uint32_t sz, uint32_t type) {
    return (stream & 0x1Fu) | ((off & 0x3FFFu) << 7) | ((sz & 0x3Fu) << 21) | ((type & 7u) << 27);
}
uint64_t MakeGpfifoEntry(uint64_t gpu_va, uint32_t words) {
    return (gpu_va & 0xFFFFFFFFFCULL) | (static_cast<uint64_t>(words & 0x1FFFFFu) << 42);
}
struct GmmuMap {
    uint64_t gpu_base;
    uint64_t guest_base_off;
    uint64_t size;
};
bool TestGmmuResolve(void *ud, uint64_t gpu_va, uint64_t len, uint64_t *out_guest_va) {
    auto *maps = static_cast<std::vector<GmmuMap> *>(ud);
    for (const auto &m : *maps) {
        if (gpu_va >= m.gpu_base && len <= m.size && (gpu_va - m.gpu_base) <= m.size - len) {
            *out_guest_va = m.guest_base_off + (gpu_va - m.gpu_base);
            return true;
        }
    }
    return false;
}
uint32_t MakeSwizBits(uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    return (r << 19) | (g << 22) | (b << 25) | (a << 28);
}
} // namespace

int main() {
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;

    constexpr size_t kArenaSize = 2u * 1024u * 1024u;
    std::vector<uint8_t> arena(kArenaSize, 0u);
    std::vector<GmmuMap> gmmu_maps = {{0x400000000ULL, 0x0ULL, kArenaSize}};
    const uint64_t G = 0x400000000ULL;

    // VS @ 0x0000: reads attr0 (pos) + attr1 (uv), writes pos + generic0
    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(arena.data() + 0x0000, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 8> vs_words = {
        kCtrlNoDep, EncAld128(0, 0x80), EncAld128(4, 0x90), EncAst128(0x70, 0),
        kCtrlNoDep, EncAst128(0x80, 4), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    // FS0 @ 0x1000: outputs cbuf0[0..3]
    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    fs_sph.ps.imap_generic_vector[0].raw = 0xFFu;
    std::memcpy(arena.data() + 0x1000, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_cbuf_words = {
        kCtrlNoDep, EncLdc32(0, 0u, 0u), EncLdc32(1, 0u, 4u), EncLdc32(2, 0u, 8u),
        kCtrlNoDep, EncLdc32(3, 0u, 12u), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x1050, fs_cbuf_words.data(), sizeof(fs_cbuf_words));

    // FS1 @ 0x1200: samples 2D texture from cbuf0[0]
    std::memcpy(arena.data() + 0x1200, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_tex2d_words = {
        kCtrlNoDep, EncIpa(4, 32), EncIpa(5, 33), EncTexs2dImplicitRgba(0u, 2u, 4u, 5u, 0u),
        kCtrlNoDep, EncExit(), 0ULL, 0ULL,
    };
    std::memcpy(arena.data() + 0x1250, fs_tex2d_words.data(), sizeof(fs_tex2d_words));

    // VS_pos_only @ 0x0200: reads ONLY attr0 (stream 0)
    std::memcpy(arena.data() + 0x0200, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 8> vs_pos_words = {
        kCtrlNoDep, EncAld128(0, 0x80), EncAst128(0x70, 0), EncExit(),
        0ULL, 0ULL, 0ULL, 0ULL,
    };
    std::memcpy(arena.data() + 0x0250, vs_pos_words.data(), sizeof(vs_pos_words));

    struct Vert { float pos[4]; float uv[4]; };
    const std::array<Vert, 4> q_left = {{
        {{-1.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 0.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 0.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{-1.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
    }};
    const std::array<Vert, 4> q_right = {{
        {{ 0.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 0.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
    }};
    const std::array<Vert, 4> q_full = {{
        {{-1.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f, -1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{ 1.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
        {{-1.0f,  1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.0f, 0.0f}},
    }};
    std::memcpy(arena.data() + 0x2000, q_left.data(), sizeof(q_left));
    std::memcpy(arena.data() + 0x2100, q_right.data(), sizeof(q_right));
    std::memcpy(arena.data() + 0x2200, q_left.data(), sizeof(q_left)); // kVbB initially left
    std::memcpy(arena.data() + 0x2300, q_full.data(), sizeof(q_full));
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    std::memcpy(arena.data() + 0x2400, idx, sizeof(idx));

    // UBOs & Texture data
    // 0x3000: UBO for (a), initially Red
    // 0x3100: UBO for (b) sampling TIC[0], TSC[0]
    // 0x3200: UBO for (d) sampling TIC[1] (32x32 depth), TSC[0]
    // 0x3300: UBO for (d) sampling TIC[2] (64x64 depth), TSC[0]
    const uint32_t h_tex_b[4] = {(0u << 20) | 0u, 0u, 0u, 0u};
    const uint32_t h_depth_32[4] = {(0u << 20) | 1u, 0u, 0u, 0u};
    const uint32_t h_depth_64[4] = {(0u << 20) | 2u, 0u, 0u, 0u};
    const float cb_green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    std::memcpy(arena.data() + 0x3100, h_tex_b, sizeof(h_tex_b));
    std::memcpy(arena.data() + 0x3200, h_depth_32, sizeof(h_depth_32));
    std::memcpy(arena.data() + 0x3300, h_depth_64, sizeof(h_depth_64));
    std::memcpy(arena.data() + 0x3400, cb_green, sizeof(cb_green));

    // Static pitch RGBA8 4x4 texture @ 0x5000 (pitch = 32 bytes, 4 rows = 128 bytes), initially Red
    for (uint32_t y = 0u; y < 4u; y++) {
        for (uint32_t x = 0u; x < 4u; x++) {
            uint8_t *p = arena.data() + 0x5000 + y * 32u + x * 4u;
            p[0] = 255u; p[1] = 0u; p[2] = 0u; p[3] = 255u;
        }
    }
    std::vector<uint8_t> blue_tex(128u, 0u);
    for (uint32_t y = 0u; y < 4u; y++) {
        for (uint32_t x = 0u; x < 4u; x++) {
            uint8_t *p = blue_tex.data() + y * 32u + x * 4u;
            p[0] = 0u; p[1] = 0u; p[2] = 255u; p[3] = 255u;
        }
    }

    // TSC[0]: NEAREST, mip_filter=NONE(1)
    const uint32_t tsc0[8] = {(2u << 6) | (2u << 3) | 2u, (1u << 6) | (1u << 4) | 1u, 0u, 0u, 0u, 0u, 0u, 0u};
    std::memcpy(arena.data() + 0x4100u, tsc0, sizeof(tsc0));

    const uint64_t kSharedDepthVa = G + 0x60000ULL;
    const uint64_t kOtherDepthVa  = G + 0x68000ULL;

    // TIC[0]: pitch 4x4 RGBA8 @ G+0x5000 (hv=2, pitch=32 => encoded_pitch=1)
    const uint32_t tic0[8] = {
        0x08u | MakeSwizBits(2u, 3u, 4u, 5u),
        static_cast<uint32_t>((G + 0x5000ULL) & 0xFFFFFFFFULL),
        static_cast<uint32_t>((G + 0x5000ULL) >> 32) | (2u << 21),
        1u,
        (1u << 23) | 3u,
        3u,
        0u, 0u,
    };
    std::memcpy(arena.data() + 0x4000u + 0u * 32u, tic0, sizeof(tic0));

    auto write_depth_tic = [&](uint32_t slot, uint32_t w, uint32_t h) {
        const uint32_t tic[8] = {
            0x2Au | MakeSwizBits(2u, 2u, 2u, 7u),
            static_cast<uint32_t>(kSharedDepthVa & 0xFFFFFFFFULL),
            static_cast<uint32_t>(kSharedDepthVa >> 32) | (3u << 21),
            0u,
            (1u << 23) | (w - 1u),
            (h - 1u),
            0u, 0u,
        };
        std::memcpy(arena.data() + 0x4000u + slot * 32u, tic, sizeof(tic));
    };
    write_depth_tic(1u, 32u, 32u);
    write_depth_tic(2u, 64u, 64u);

    const uint64_t kOutA    = G + 0x80000ULL;
    const uint64_t kOutB    = G + 0x88000ULL;
    const uint64_t kOutC    = G + 0x90000ULL;
    const uint64_t kOutD_32 = G + 0x98000ULL;
    const uint64_t kOutD_64 = G + 0xA0000ULL;
    const uint64_t kDummyRt = G + 0xA8000ULL;

    std::vector<uint32_t> pb;
    auto push = [&](uint32_t w) { pb.push_back(w); };
    auto set_rt0 = [&](uint64_t va, uint32_t w, uint32_t h, uint64_t d_va = 0ULL) {
        push(PbInc(0x0200u, 5u));
        push(static_cast<uint32_t>(va >> 32));
        push(static_cast<uint32_t>(va & 0xFFFFFFFFULL));
        push(w); push(h); push(0xD5u);
        push(PbInc(0x03F8u, 3u));
        push(static_cast<uint32_t>(d_va >> 32));
        push(static_cast<uint32_t>(d_va & 0xFFFFFFFFULL));
        push(d_va ? 0x0Au : 0u);
        push(PbInc(0x048Au, 2u));
        push(w); push(h);
        push(PbImm(0x054Eu, d_va ? 1u : 0u));
    };
    auto clear_color = [&](float r, float g, float b, float a) {
        push(PbInc(0x0360u, 4u));
        push(FBits(r)); push(FBits(g)); push(FBits(b)); push(FBits(a));
        push(PbImm(0x0674u, 0x3Cu));
    };
    auto clear_depth = [&](float d) {
        push(PbInc(0x0364u, 1u));
        push(FBits(d));
        push(PbImm(0x0674u, 0x01u));
    };
    auto bind_fs_cb0 = [&](uint64_t cb_va) {
        push(PbInc(0x08E0u, 3u));
        push(256u);
        push(static_cast<uint32_t>(cb_va >> 32));
        push(static_cast<uint32_t>(cb_va & 0xFFFFFFFFULL));
        push(PbImm(0x0924u, (0u << 4) | 1u));
    };
    auto emit_draw = [&](uint64_t vb_va, uint32_t vb_sz) {
        push(PbInc(0x0700u, 4u));
        push((1u << 12) | 32u);
        push(static_cast<uint32_t>(vb_va >> 32));
        push(static_cast<uint32_t>(vb_va & 0xFFFFFFFFULL));
        push(0u);
        push(PbInc(0x07C0u, 2u));
        push(static_cast<uint32_t>((vb_va + vb_sz - 1u) >> 32));
        push(static_cast<uint32_t>((vb_va + vb_sz - 1u) & 0xFFFFFFFFULL));
        push(PbImm(0x0586u, 4u));
        push(PbInc(0x05F2u, 7u));
        push(static_cast<uint32_t>((G + 0x2400ULL) >> 32));
        push(static_cast<uint32_t>((G + 0x2400ULL) & 0xFFFFFFFFULL));
        push(0u); push(sizeof(idx)); push(1u); push(0u); push(6u);
        push(PbImm(0x0585u, 0u));
    };
    auto emit_i2m_linear = [&](uint64_t dst_va, const void *data, uint32_t nbytes) {
        const uint32_t words = nbytes / 4u;
        push(PbInc(0x0060u, 4u));
        push(nbytes);
        push(1u);
        push(static_cast<uint32_t>(dst_va >> 32));
        push(static_cast<uint32_t>(dst_va & 0xFFFFFFFFULL));
        push(PbImm(0x006Cu, 1u));
        push(PbNonInc(0x006Du, words));
        const uint32_t *wptr = static_cast<const uint32_t *>(data);
        for (uint32_t i = 0u; i < words; i++) {
            push(wptr[i]);
        }
    };

    // Common setup
    push(PbImm(0x048Du, 0u));
    push(PbImm(0x0487u, 1u));
    push(PbInc(0x0582u, 2u));
    push(static_cast<uint32_t>(G >> 32));
    push(static_cast<uint32_t>(G & 0xFFFFFFFFULL));
    push(PbInc(0x0557u, 3u));
    push(static_cast<uint32_t>((G + 0x4100ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4100ULL) & 0xFFFFFFFFULL));
    push(15u);
    push(PbInc(0x055Du, 3u));
    push(static_cast<uint32_t>((G + 0x4000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x4000ULL) & 0xFFFFFFFFULL));
    push(15u);
    push(PbInc(0x0458u, 2u));
    push(PackAttr(0u, 0u, 0x01u, 7u));
    push(PackAttr(0u, 16u, 0x01u, 7u));

    // (a) LOAD_INLINE_DATA between two draws in the SAME batch invalidates batch_ubo_cache
    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0000u);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);
    set_rt0(kOutA, 64u, 64u);
    clear_color(0.0f, 0.0f, 0.0f, 1.0f);
    push(PbInc(0x08E0u, 4u));
    push(256u);
    push(static_cast<uint32_t>((G + 0x3000ULL) >> 32));
    push(static_cast<uint32_t>((G + 0x3000ULL) & 0xFFFFFFFFULL));
    push(0u);
    push(PbNonInc(0x08E4u, 4u));
    push(FBits(1.0f)); push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(1.0f)); // Red
    push(PbImm(0x0924u, (0u << 4) | 1u));
    emit_draw(G + 0x2000ULL, sizeof(q_left));
    // Mutate same UBO via LOAD_INLINE_DATA without changing RT / without flushing batch
    push(PbImm(0x08E3u, 0u));
    push(PbNonInc(0x08E4u, 4u));
    push(FBits(0.0f)); push(FBits(1.0f)); push(FBits(0.0f)); push(FBits(1.0f)); // Green
    emit_draw(G + 0x2100ULL, sizeof(q_right));

    // (b) I2M 0x006C invalidates batch_vb_cache and batch_static_tex_cache in the SAME batch
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1200u);
    set_rt0(kOutB, 64u, 64u);
    clear_color(0.0f, 0.0f, 0.0f, 1.0f);
    bind_fs_cb0(G + 0x3100ULL);
    emit_draw(G + 0x2200ULL, sizeof(q_left)); // Draw 1: left half, Red texture
    emit_i2m_linear(G + 0x2200ULL, q_right.data(), sizeof(q_right));
    emit_i2m_linear(G + 0x5000ULL, blue_tex.data(), static_cast<uint32_t>(blue_tex.size()));
    emit_draw(G + 0x2200ULL, sizeof(q_right)); // Draw 2: right half, Blue texture

    // (c) Unused stale vertex stream excluded by used_vb_stream_mask is NOT copied/bound
    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0200u);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);
    bind_fs_cb0(G + 0x3400ULL);
    push(PbInc(0x0458u, 2u));
    push(PackAttr(0u, 0u, 0x01u, 7u));
    push(PackAttr(1u, 16u, 0x01u, 7u)); // stream 1 attribute, NOT read by vs_pos_only
    // Bind stream 1 to unmapped VA 0xDEAD0000
    push(PbInc(0x0704u, 4u));
    push((1u << 12) | 32u);
    push(0u);
    push(0xDEAD0000u);
    push(0u);
    push(PbInc(0x07C2u, 2u));
    push(0u);
    push(0xDEAD0FFFu);
    set_rt0(kOutC, 64u, 64u);
    clear_color(0.0f, 0.0f, 0.0f, 1.0f);
    emit_draw(G + 0x2300ULL, sizeof(q_full));
    // Clear stream 1 and restore attr1 -> stream 0
    push(PbInc(0x0704u, 4u));
    push(0u); push(0u); push(0u); push(0u);
    push(PbInc(0x0458u, 2u));
    push(PackAttr(0u, 0u, 0x01u, 7u));
    push(PackAttr(0u, 16u, 0x01u, 7u));

    // (d) FindCachedDepthTarget disambiguates two depth targets sharing kSharedDepthVa by exact dims
    set_rt0(kDummyRt, 32u, 32u, kSharedDepthVa);
    clear_depth(0.25f);
    set_rt0(kDummyRt, 64u, 64u, kSharedDepthVa);
    clear_depth(0.75f);

    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0000u);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1200u);
    set_rt0(kOutD_32, 64u, 64u, kOtherDepthVa);
    clear_color(0.0f, 0.0f, 0.0f, 1.0f);
    bind_fs_cb0(G + 0x3200ULL); // TIC[1] = 32x32
    emit_draw(G + 0x2300ULL, sizeof(q_full));

    set_rt0(kOutD_64, 64u, 64u, kOtherDepthVa);
    clear_color(0.0f, 0.0f, 0.0f, 1.0f);
    bind_fs_cb0(G + 0x3300ULL); // TIC[2] = 64x64
    emit_draw(G + 0x2300ULL, sizeof(q_full));

    std::memcpy(arena.data() + 0x6000u, pb.data(), pb.size() * sizeof(uint32_t));
    const uint64_t gpfifo[1] = {MakeGpfifoEntry(G + 0x6000ULL, static_cast<uint32_t>(pb.size()))};

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) return 11;
    edenvk_set_gmmu_resolver(gpu, TestGmmuResolve, &gmmu_maps);

    int rc = 12;
    const size_t px_left  = (32u * 64u + 16u) * 4u;
    const size_t px_right = (32u * 64u + 48u) * 4u;
    const size_t px_mid   = (32u * 64u + 32u) * 4u;
    if (edenvk_maxwell_gpu_submit_gpfifo(gpu, gpfifo, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutA,    64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutB,    64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutC,    64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutD_32, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutD_64, 64u, 64u, 64u, 1u) == 0) {
        const uint8_t *pA_l = arena.data() + 0x80000u + px_left;
        const uint8_t *pA_r = arena.data() + 0x80000u + px_right;
        const uint8_t *pB_l = arena.data() + 0x88000u + px_left;
        const uint8_t *pB_r = arena.data() + 0x88000u + px_right;
        const uint8_t *pC   = arena.data() + 0x90000u + px_mid;
        const uint8_t *pD32 = arena.data() + 0x98000u + px_mid;
        const uint8_t *pD64 = arena.data() + 0xA0000u + px_mid;

        auto near_u8 = [](uint8_t a, uint8_t b, uint32_t tol = 6u) -> bool {
            return static_cast<uint32_t>(a > b ? (a - b) : (b - a)) <= tol;
        };
        const bool ok_a = near_u8(pA_l[0], 255u) && pA_l[1] <= 4u && pA_l[2] <= 4u &&
                          pA_r[0] <= 4u && near_u8(pA_r[1], 255u) && pA_r[2] <= 4u;
        const bool ok_b = near_u8(pB_l[0], 255u) && pB_l[1] <= 4u && pB_l[2] <= 4u &&
                          pB_r[0] <= 4u && pB_r[1] <= 4u && near_u8(pB_r[2], 255u);
        const bool ok_c = pC[0] <= 4u && near_u8(pC[1], 255u) && pC[2] <= 4u;
        const bool ok_d = near_u8(pD32[0], 64u) && near_u8(pD64[0], 191u);

        if (ok_a && ok_b && ok_c && ok_d) {
            std::printf("BATCH_DEDUP_INVALIDATION_STREAM_MASK_DEPTH_DIM_OK\n");
            rc = 0;
        } else {
            std::fprintf(
                stderr,
                "FAIL a=%d(%u,%u,%u|%u,%u,%u) b=%d(%u,%u,%u|%u,%u,%u) c=%d(%u,%u,%u) d=%d(%u|%u)\n",
                ok_a, pA_l[0], pA_l[1], pA_l[2], pA_r[0], pA_r[1], pA_r[2],
                ok_b, pB_l[0], pB_l[1], pB_l[2], pB_r[0], pB_r[1], pB_r[2],
                ok_c, pC[0], pC[1], pC[2],
                ok_d, pD32[0], pD64[0]
            );
            rc = 13;
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "batch_dedup_test.cpp"
            cpp_path.write_text(harness, encoding="utf-8")

            if sys.platform == "win32":
                rsp_path = tdp / "objs.rsp"
                rsp_path.write_text(
                    "\n".join(Path(p).as_posix() for p in objs) + "\n",
                    encoding="utf-8",
                )
                bin_path = tdp / "batch_dedup_test.exe"
                cmd = [
                    str(zig_bin),
                    "c++",
                    "-target", "x86_64-windows-gnu",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN",
                    "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    f"@{rsp_path.as_posix()}",
                    "-luser32", "-lkernel32", "-lole32", "-lwinmm", "-luuid", "-lgdi32",
                    "-o", str(bin_path),
                ]
            else:
                bin_path = tdp / "batch_dedup_test"
                cmd = [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    *objs,
                    "-ldl", "-lm",
                    "-o", str(bin_path),
                ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_path)], text=True)
            self.assertIn("BATCH_DEDUP_INVALIDATION_STREAM_MASK_DEPTH_DIM_OK", out)

    def test_probe55_source_invariants(self) -> None:
        c_text = (GPU_DIR / "gpu_edenvk.c").read_text(encoding="utf-8")
        h_text = (GPU_DIR / "gpu_edenvk.h").read_text(encoding="utf-8")
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")

        for sym in (
            "struct BatchPageMask",
            "batch_vb_page_mask",
            "batch_ib_page_mask",
            "batch_ubo_page_mask",
            "batch_ubo_by_page",
            "batch_static_tex_page_mask",
            "batch_shader_hash_page_mask",
            "const uint64_t raw_sbytes = need;",
            "entry.size = static_cast<uint32_t>(resolve_sz);",
            "2ULL * 1000000000ULL",
            "VK_TIMEOUT",
        ):
            self.assertIn(sym, mgpu_cpp)

        self.assertIn("uint32_t win_w;", h_text)
        self.assertIn("uint32_t win_h;", h_text)
        self.assertIn("g_edenvk_input_mtx", c_text)
        self.assertIn("0x207u", c_text)

        # Ensure SDL_PollEvent / event polling never acquires g_edenvk_mtx
        poll_s = c_text.index("static int edenvk_poll_events_unlocked(")
        poll_e = c_text.index("void edenvk_destroy_device(", poll_s)
        poll_block = c_text[poll_s:poll_e]
        self.assertNotIn("g_edenvk_mtx", poll_block)
        self.assertIn("g_edenvk_input_mtx", poll_block)
        self.assertIn("syms->poll_event", poll_block)

        # Ensure edenvk_create_swapchain_locked never calls SDL_GetWindowSizeInPixels
        sc_s = c_text.index("static int edenvk_create_swapchain_locked(")
        sc_e = c_text.index("static void edenvk_cache_window_pixel_size(", sc_s)
        sc_fn = c_text[sc_s:sc_e]
        self.assertNotIn("get_window_size_in_pixels", sc_fn)
        self.assertIn("ctx->win_w", sc_fn)
        self.assertIn("ctx->win_h", sc_fn)
        self.assertIn("1280", sc_fn)
        self.assertIn("800", sc_fn)

    def test_batch_page_mask_and_wsi_unlocked_poll_unit(self) -> None:
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        mask_s = mgpu_cpp.index("struct BatchPageMask {")
        mask_e = mgpu_cpp.index("struct TicDecodedFormat {", mask_s)
        mask_code = mgpu_cpp[mask_s:mask_e]

        cpp_src = f"""
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>

{mask_code}

int main() {{
    BatchPageMask m;
    assert(!m.Overlaps(0x10000000ULL, 4096ULL));
    assert(!m.Overlaps(0x10000000ULL, 0ULL));

    // Mark a slice spanning page boundary 0x1000 and 0x1001
    m.MarkRange(0x1000FFF0ULL, 32ULL);
    assert(m.Overlaps(0x10000000ULL, 16ULL));
    assert(m.Overlaps(0x10010000ULL, 16ULL));
    assert(!m.Overlaps(0x10020000ULL, 65536ULL));
    assert(!m.Overlaps(0x0FFF0000ULL, 65536ULL));

    // Modulo-4096 page aliasing (page + 4096 maps to same slot safely)
    assert(m.Overlaps(0x10000000ULL + (4096ULL << 16), 4ULL));

    // Reset clears all bits and all_pages
    m.Reset();
    assert(!m.Overlaps(0x10000000ULL, 65536ULL));

    // Span > 64 pages sets all_pages = true
    m.MarkRange(0x20000000ULL, 65ULL * 65536ULL);
    assert(m.all_pages);
    assert(m.Overlaps(0x99990000ULL, 4ULL));

    // Large Overlaps query (> 64 pages) conservatively returns true on non-empty mask
    m.Reset();
    m.MarkRange(0x30000000ULL, 4096ULL);
    assert(m.Overlaps(0x40000000ULL, 65ULL * 65536ULL));
    assert(!m.Overlaps(UINT64_MAX - 15ULL, 16ULL));

    // Mark near UINT64_MAX safely
    m.MarkRange(UINT64_MAX - 15ULL, 16ULL);
    assert(m.Overlaps(UINT64_MAX - 15ULL, 16ULL));

    std::printf("BATCH_PAGE_MASK_OK\\n");
    return 0;
}}
"""
        c_src = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "gpu_edenvk.c"

static int g_mock_event_idx = 0;
static bool mock_poll_event(void *ev_ptr) {
    uint8_t *b = (uint8_t *)ev_ptr;
    if (g_mock_event_idx == 0) {
        g_mock_event_idx++;
        memset(b, 0, 128);
        uint32_t ty = 0x207u; /* SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED */
        int32_t pw = 1920;
        int32_t ph = 1080;
        memcpy(b + 0, &ty, 4);
        memcpy(b + 20, &pw, 4);
        memcpy(b + 24, &ph, 4);
        return true;
    }
    return false;
}

int main(void) {
    EdenVkContext ctx;
    memset(&ctx, 0, sizeof(ctx));
    EdenVkSdlSyms syms;
    memset(&syms, 0, sizeof(syms));
    syms.poll_event = mock_poll_event;
    ctx.sdl_lib = (void *)(uintptr_t)1;
    ctx.sdl_syms = &syms;

    /* Hold g_edenvk_mtx across poll_events + get_gamepad_state: must NOT deadlock */
    pthread_mutex_lock(&g_edenvk_mtx);
    int rc = edenvk_poll_events(&ctx);
    uint64_t btns = 1u;
    int32_t lx = 1, ly = 1, rx = 1, ry = 1;
    int grc = edenvk_get_gamepad_state(&ctx, &btns, &lx, &ly, &rx, &ry);
    pthread_mutex_unlock(&g_edenvk_mtx);

    if (rc != 0 || grc != 0) return 1;
    if (ctx.swapchain_resize_needed != 1u) return 2;
    if (ctx.win_w != 1920u || ctx.win_h != 1080u) return 3;
    printf("WSI_UNLOCKED_POLL_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "batch_page_mask_test.cpp"
            c_path = tdp / "wsi_unlocked_poll_test.c"
            cpp_path.write_text(cpp_src, encoding="utf-8")
            c_path.write_text(c_src, encoding="utf-8")

            if sys.platform == "win32":
                import importlib.util
                spec = importlib.util.spec_from_file_location(
                    "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
                )
                mod = importlib.util.module_from_spec(spec)
                assert spec.loader is not None
                spec.loader.exec_module(mod)
                try:
                    zig_bin = mod.discover_zig()
                except FileNotFoundError:
                    self.skipTest("Zig not found on Windows")

                cpp_bin = tdp / "batch_page_mask_test.exe"
                c_bin = tdp / "wsi_unlocked_poll_test.exe"
                subprocess.check_call([
                    str(zig_bin), "c++", "-target", "x86_64-windows-gnu", "-std=c++20",
                    "-O2", "-Wall", "-Wextra", "-Werror",
                    str(cpp_path), "-o", str(cpp_bin),
                ])
                subprocess.check_call([
                    str(zig_bin), "cc", "-target", "x86_64-windows-gnu", "-std=c99",
                    "-O2", "-Wall", "-Wextra", "-Werror", "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-I{GPU_DIR}",
                    str(c_path),
                    str(RUNNER_DIR / "third_party" / "volk" / "volk.c"),
                    "-o", str(c_bin),
                ])
            else:
                cxx = shutil.which("g++") or shutil.which("c++")
                cc = shutil.which("gcc") or shutil.which("cc")
                if not cxx or not cc:
                    self.skipTest("C/C++ compiler not available")
                cpp_bin = tdp / "batch_page_mask_test"
                c_bin = tdp / "wsi_unlocked_poll_test"
                subprocess.check_call([
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(cpp_path), "-o", str(cpp_bin),
                ])
                subprocess.check_call([
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                    "-DVK_NO_PROTOTYPES",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-I{GPU_DIR}",
                    str(c_path),
                    str(RUNNER_DIR / "third_party" / "volk" / "volk.c"),
                    "-ldl", "-lm", "-o", str(c_bin),
                ])

            self.assertIn("BATCH_PAGE_MASK_OK", subprocess.check_output([str(cpp_bin)], text=True))
            self.assertIn("WSI_UNLOCKED_POLL_OK", subprocess.check_output([str(c_bin)], text=True))

    def test_probe55_ubo_inline_and_vb_bounds_on_gpu(self) -> None:
        if sys.platform == "win32":
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "build_win_runner", REPO_ROOT / "scripts" / "build_win_runner.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            try:
                zig_bin = mod.discover_zig()
            except FileNotFoundError:
                self.skipTest("Zig not found on Windows")
            obj_dir = RUNNER_DIR / "build_obj_win"
        else:
            cxx = shutil.which("g++") or shutil.which("c++")
            if not cxx:
                self.skipTest("No C++ compiler available")
            obj_dir = RUNNER_DIR / "build_obj"

        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")

        objs = [
            str(p)
            for p in sorted(obj_dir.rglob("*.o"))
            if p.name != "main.o"
        ]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        harness = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_edenvk.h"
#include "edenvk_maxwell_gpu.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

using u32 = uint32_t;
using u64 = uint64_t;

namespace {
constexpr u64 kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = 7ULL << 16;

constexpr u64 EncAld128(u32 dst, u32 off) {
    return (0xEFD8ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncAst128(u32 off, u32 src) {
    return (0xEFF0ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | src;
}
constexpr u64 EncLdc32(u32 dst, u32 cbuf_idx, u32 off) {
    return (0xEF90ULL << 48) | (4ULL << 48) | (u64(cbuf_idx & 0x1Fu) << 36) | kPredTrue |
           (u64(off & 0xFFFFu) << 20) | (255ULL << 8) | dst;
}
constexpr u64 EncExit() {
    return (0xE300ULL << 48) | kPredTrue | 15ULL;
}
uint32_t PbInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v, uint32_t sub = 0) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t FBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
uint32_t PackAttr(uint32_t stream, uint32_t off, uint32_t sz, uint32_t type) {
    return (stream & 0x1Fu) | ((off & 0x3FFFu) << 7) | ((sz & 0x3Fu) << 21) | ((type & 7u) << 27);
}
uint64_t MakeGpfifoEntry(uint64_t gpu_va, uint32_t words) {
    return (gpu_va & 0xFFFFFFFFFCULL) | (static_cast<uint64_t>(words & 0x1FFFFFu) << 42);
}
struct GmmuMap {
    uint64_t gpu_base;
    uint64_t guest_base_off;
    uint64_t size;
};
bool TestGmmuResolve(void *ud, uint64_t gpu_va, uint64_t len, uint64_t *out_guest_va) {
    auto *maps = static_cast<std::vector<GmmuMap> *>(ud);
    for (const auto &m : *maps) {
        if (gpu_va >= m.gpu_base && len <= m.size && (gpu_va - m.gpu_base) <= m.size - len) {
            *out_guest_va = m.guest_base_off + (gpu_va - m.gpu_base);
            return true;
        }
    }
    return false;
}
} // namespace

int main() {
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;

    constexpr size_t kArenaSize = 0x100000u;
    constexpr u64 G = 0x200000000ULL;
    std::vector<uint8_t> arena(kArenaSize, 0u);
    std::vector<GmmuMap> gmmu_maps{{G, 0ULL, kArenaSize}};

    // VS at 0x0000: reads attr0 (0x80) -> pos (0x70)
    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(arena.data() + 0x0000, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 4> vs_words = {
        kCtrlNoDep, EncAld128(0u, 0x80u), EncAst128(0x70u, 0u), EncExit(),
    };
    std::memcpy(arena.data() + 0x0050, vs_words.data(), sizeof(vs_words));

    // FS at 0x1000: outputs cbuf[0][0..3]
    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    std::memcpy(arena.data() + 0x1000, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 8> fs_words = {
        kCtrlNoDep, EncLdc32(0u, 0u, 0u), EncLdc32(1u, 0u, 4u), EncLdc32(2u, 0u, 8u),
        kCtrlNoDep, EncLdc32(3u, 0u, 12u), EncExit(), 0ULL,
    };
    std::memcpy(arena.data() + 0x1050, fs_words.data(), sizeof(fs_words));

    struct Vtx { float x, y, z, w; };
    auto make_quad = [](float x0, float x1) -> std::array<Vtx, 6> {
        return {{
            {x0, -1.0f, 0.5f, 1.0f}, {x1, -1.0f, 0.5f, 1.0f}, {x1, 1.0f, 0.5f, 1.0f},
            {x0, -1.0f, 0.5f, 1.0f}, {x1,  1.0f, 0.5f, 1.0f}, {x0, 1.0f, 0.5f, 1.0f},
        }};
    };
    const auto q_left = make_quad(-1.0f, 0.0f);
    const auto q_right = make_quad(0.0f, 1.0f);
    const auto q_full = make_quad(-1.0f, 1.0f);
    std::memcpy(arena.data() + 0x2000u, q_left.data(), sizeof(q_left));
    std::memcpy(arena.data() + 0x2200u, q_right.data(), sizeof(q_right));
    std::memcpy(arena.data() + 0x2400u, q_full.data(), sizeof(q_full));

    // UBO at 0x4000: initial Red
    const float ubo_red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    std::memcpy(arena.data() + 0x4000u, ubo_red, sizeof(ubo_red));

    constexpr u64 kOutInline = G + 0x80000ULL;
    constexpr u64 kOutBounds = G + 0x88000ULL;

    std::vector<uint32_t> pb;
    auto push = [&](uint32_t w) { pb.push_back(w); };
    auto set_rt0 = [&](u64 addr, uint32_t w, uint32_t h) {
        push(PbInc(0x0200u, 5u));
        push(static_cast<uint32_t>(addr >> 32));
        push(static_cast<uint32_t>(addr & 0xFFFFFFFFULL));
        push(w); push(h); push(0xD5u);
        push(PbInc(0x048Au, 2u));
        push(w); push(h);
        push(PbImm(0x054Eu, 0u));
    };
    auto bind_fs_cb0 = [&](u64 addr, uint32_t sz = 256u) {
        push(PbInc(0x08E0u, 3u));
        push(sz);
        push(static_cast<uint32_t>(addr >> 32));
        push(static_cast<uint32_t>(addr));
        push(PbImm(0x0924u, 0x01u));
    };
    auto emit_draw = [&](u64 vb_addr, u64 vb_limit_addr) {
        push(PbInc(0x0700u, 4u));
        push((1u << 12) | 16u);
        push(static_cast<uint32_t>(vb_addr >> 32));
        push(static_cast<uint32_t>(vb_addr));
        push(0u);
        push(PbInc(0x07C0u, 2u));
        push(static_cast<uint32_t>(vb_limit_addr >> 32));
        push(static_cast<uint32_t>(vb_limit_addr));
        push(PbInc(0x035Du, 2u));
        push(0u);
        push(6u);
        push(PbImm(0x0586u, 4u));
        push(PbImm(0x0585u, 0u));
    };

    push(PbImm(0x0487u, 1u));
    push(PbInc(0x0582u, 2u));
    push(static_cast<uint32_t>(G >> 32));
    push(static_cast<uint32_t>(G));
    push(PbImm(0x054Eu, 0u));
    push(PbImm(0x0646u, 0u));
    push(PbInc(0x0458u, 1u)); push(PackAttr(0u, 0u, 0x01u, 7u));
    push(PbInc(0x0810u, 2u)); push(0x11u); push(0x0000u);
    push(PbInc(0x0850u, 2u)); push(0x51u); push(0x1000u);

    // (1) LOAD_INLINE_DATA with cb_selector_size=256 invalidates batch_ubo_by_page
    set_rt0(kOutInline, 64u, 64u);
    push(PbInc(0x0360u, 4u));
    push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(1.0f));
    push(PbInc(0x0674u, 1u)); push(0x3Cu);
    bind_fs_cb0(G + 0x4000ULL, 256u);
    emit_draw(G + 0x2000ULL, G + 0x20FFULL); // left half = Red

    // Update UBO at G+0x4000 via LOAD_INLINE_DATA to Green
    push(PbInc(0x08E0u, 4u));
    push(256u);
    push(static_cast<uint32_t>((G + 0x4000ULL) >> 32));
    push(static_cast<uint32_t>(G + 0x4000ULL));
    push(0u);
    push(PbInc(0x08E4u, 4u));
    push(FBits(0.0f)); push(FBits(1.0f)); push(FBits(0.0f)); push(FBits(1.0f));
    emit_draw(G + 0x2200ULL, G + 0x22FFULL); // right half = Green

    // (2) Stale smaller vs.limit_addr (only 4 bytes!) must NOT truncate VB copy < need
    set_rt0(kOutBounds, 64u, 64u);
    push(PbInc(0x0360u, 4u));
    push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(0.0f)); push(FBits(1.0f));
    push(PbInc(0x0674u, 1u)); push(0x3Cu);
    emit_draw(G + 0x2400ULL, G + 0x2403ULL); // full quad = Green despite 4-byte limit!

    std::memcpy(arena.data() + 0x6000u, pb.data(), pb.size() * sizeof(uint32_t));
    const uint64_t gpfifo[1] = {MakeGpfifoEntry(G + 0x6000ULL, static_cast<uint32_t>(pb.size()))};

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) return 11;
    edenvk_set_gmmu_resolver(gpu, TestGmmuResolve, &gmmu_maps);

    int rc = 12;
    const size_t px_left = (32u * 64u + 16u) * 4u;
    const size_t px_right = (32u * 64u + 48u) * 4u;
    const size_t px_mid = (32u * 64u + 32u) * 4u;
    if (edenvk_maxwell_gpu_submit_gpfifo(gpu, gpfifo, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutInline, 64u, 64u, 64u, 1u) == 0 &&
        edenvk_maxwell_gpu_present_buffer(gpu, kOutBounds, 64u, 64u, 64u, 1u) == 0) {
        const uint8_t *pL = arena.data() + 0x80000u + px_left;
        const uint8_t *pR = arena.data() + 0x80000u + px_right;
        const uint8_t *pB = arena.data() + 0x88000u + px_mid;
        auto near_u8 = [](uint8_t a, uint8_t b, uint32_t tol = 6u) -> bool {
            return static_cast<uint32_t>(a > b ? (a - b) : (b - a)) <= tol;
        };
        const bool ok_inline = near_u8(pL[0], 255u) && pL[1] <= 4u && pL[2] <= 4u &&
                               pR[0] <= 4u && near_u8(pR[1], 255u) && pR[2] <= 4u;
        const bool ok_bounds = pB[0] <= 4u && near_u8(pB[1], 255u) && pB[2] <= 4u;
        if (ok_inline && ok_bounds) {
            std::printf("PROBE55_UBO_BY_PAGE_AND_VB_BOUNDS_OK\n");
            rc = 0;
        } else {
            std::fprintf(stderr, "FAIL inline=%d(%u,%u,%u|%u,%u,%u) bounds=%d(%u,%u,%u)\n",
                         ok_inline, pL[0], pL[1], pL[2], pR[0], pR[1], pR[2],
                         ok_bounds, pB[0], pB[1], pB[2]);
            rc = 13;
        }
    }

    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "probe55_gpu_test.cpp"
            cpp_path.write_text(harness, encoding="utf-8")

            if sys.platform == "win32":
                rsp_path = tdp / "objs.rsp"
                rsp_path.write_text(
                    "\n".join(Path(p).as_posix() for p in objs) + "\n",
                    encoding="utf-8",
                )
                bin_path = tdp / "probe55_gpu_test.exe"
                cmd = [
                    str(zig_bin),
                    "c++",
                    "-target", "x86_64-windows-gnu",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    "-DWIN32_LEAN_AND_MEAN",
                    "-DNOMINMAX",
                    f"-I{RUNNER_DIR / 'include' / 'win32_compat'}",
                    "-include", "win32_posix_shim.h",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    f"@{rsp_path.as_posix()}",
                    "-luser32", "-lkernel32", "-lole32", "-lwinmm", "-luuid", "-lgdi32",
                    "-o", str(bin_path),
                ]
            else:
                bin_path = tdp / "probe55_gpu_test"
                cmd = [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    "-DFMT_HEADER_ONLY",
                    "-DVK_NO_PROTOTYPES",
                    f"-I{RUNNER_DIR / 'include'}",
                    f"-I{GPU_DIR}",
                    f"-isystem{RUNNER_DIR / 'third_party'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                    f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                    str(cpp_path),
                    *objs,
                    "-ldl", "-lm",
                    "-o", str(bin_path),
                ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_path)], text=True)
            self.assertIn("PROBE55_UBO_BY_PAGE_AND_VB_BOUNDS_OK", out)

    def test_ring_submit_source_invariants(self) -> None:
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        for sym in (
            "kBatchRingSize = 4u",
            "struct BatchRingSlot",
            "WaitForBatchSlot",
            "WaitForAllBatchSlots",
            "SaveBatchSlot",
            "LoadBatchSlot",
        ):
            self.assertIn(sym, mgpu_cpp)

        flush_s = mgpu_cpp.index("bool FlushPendingDraws(EdenVkMaxwellGpu *gpu) {")
        flush_e = mgpu_cpp.index("uint32_t ResolveLogicalRtWidth(", flush_s)
        flush_fn = mgpu_cpp[flush_s:flush_e]
        # FlushPendingDraws submits cur_slot asynchronously and only waits on next_idx if in_flight
        self.assertIn("cur_slot.fence", flush_fn)
        self.assertIn("cur_slot.in_flight = true", flush_fn)
        self.assertIn("WaitForBatchSlot(gpu, next_idx)", flush_fn)
        self.assertNotIn("vkWaitForFences", flush_fn)

    def test_tex_fastpath_source_invariants(self) -> None:
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        for sym in (
            "struct TexL1Entry",
            "struct TexCbufResolved",
            "kTexL1Size = 4096u",
            "tex_l1_cache",
            "tex_static_gen",
            "tex_rt_gen",
            "tex_cbuf_cache",
            "scratch_resolved_texs",
            "StoreTexL1Cache",
            "InvalidateBatchRingCaches",
        ):
            self.assertIn(sym, mgpu_cpp)

        flush_s = mgpu_cpp.index("bool FlushPendingDraws(EdenVkMaxwellGpu *gpu) {")
        flush_e = mgpu_cpp.index("uint32_t ResolveLogicalRtWidth(", flush_s)
        flush_fn = mgpu_cpp[flush_s:flush_e]
        self.assertIn("InvalidateBatchRingCaches(gpu)", flush_fn)
        self.assertNotIn("InvalidateAllBatchCaches(gpu)", flush_fn)
        self.assertNotIn("ClearBatchStaticTexCache(gpu)", flush_fn)

        get_tex_s = mgpu_cpp.index("const CachedTexture *GetOrUploadTextureWithPool(")
        get_tex_e = mgpu_cpp.index("const CachedTexture *GetOrUploadTexture(", get_tex_s)
        get_tex_fn = mgpu_cpp[get_tex_s:get_tex_e]
        self.assertIn("gpu->tex_l1_cache[ComputeTexL1Index(tic_idx, tsc_idx)]", get_tex_fn)
        self.assertIn("StoreTexL1Cache(gpu, tic_idx, tsc_idx, proxy, tex_va, true)", get_tex_fn)

        ensure_rt_s = mgpu_cpp.index("bool EnsureRenderTarget(")
        ensure_rt_e = mgpu_cpp.index("bool EnsureHostVisibleBuffer(", ensure_rt_s)
        ensure_rt_fn = mgpu_cpp[ensure_rt_s:ensure_rt_e]
        self.assertIn("if (!switched && !bump_rt_gen)", ensure_rt_fn)
        self.assertIn("sync_active(it->second, addrs_changed)", ensure_rt_fn)

        for entry_sym in (
            'extern "C" int edenvk_maxwell_gpu_submit(',
            'extern "C" int edenvk_maxwell_gpu_submit_gpfifo(',
        ):
            sub_s = mgpu_cpp.index(entry_sym)
            sub_fn = mgpu_cpp[sub_s:sub_s + 500]
            self.assertIn("ClearBatchStaticTexCache(gpu)", sub_fn)
            self.assertIn("gpu->tex_rt_gen++", sub_fn)

    def test_host_overhead_fastpath_source_invariants(self) -> None:
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        for sym in (
            "struct BatchDescL1Entry",
            "batch_desc_l1",
            "batch_desc_arena",
            "batch_desc_gen",
            "rt_state_clean",
            "active_rt_ptr",
            "batch_bound_pipe",
            "batch_bound_vp",
            "batch_bound_sc",
            "batch_bound_ib",
            "last_pipe_key",
            "scratch_ib_u8",
            "scratch_ssbo_plan",
        ):
            self.assertIn(sym, mgpu_cpp)

        ring_s = mgpu_cpp.index("void InvalidateBatchRingCaches(EdenVkMaxwellGpu *gpu) noexcept {")
        ring_e = mgpu_cpp.index("void InvalidateAllBatchCaches(EdenVkMaxwellGpu *gpu) noexcept {", ring_s)
        ring_fn = mgpu_cpp[ring_s:ring_e]
        self.assertNotIn("ClearBatchShaderHashCache(gpu)", ring_fn)

        ensure_rt_s = mgpu_cpp.index("bool EnsureRenderTarget(")
        ensure_rt_e = mgpu_cpp.index("bool EnsureHostVisibleBuffer(", ensure_rt_s)
        ensure_rt_fn = mgpu_cpp[ensure_rt_s:ensure_rt_e]
        self.assertIn("if (gpu->rt_state_clean && gpu->has_active_rt && gpu->active_rt_ptr", ensure_rt_fn)
        self.assertIn("if (!switched && !bump_rt_gen)", ensure_rt_fn)

    def test_memcpy_elim_source_invariants(self) -> None:
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        self.assertIn("bool ShouldSkipHeadlessReadback() noexcept", mgpu_cpp)
        self.assertIn("RECOMPDECK_HEADLESS", mgpu_cpp)
        self.assertIn("RECOMPDECK_HEADLESS_READBACK", mgpu_cpp)

        rb_s = mgpu_cpp.index("int ReadbackRenderTargetToGuest(EdenVkMaxwellGpu *gpu) {")
        rb_e = mgpu_cpp.index("bool IsSupportedRtReadbackFormat(", rb_s)
        rb_fn = mgpu_cpp[rb_s:rb_e]
        self.assertIn("WriteToGpuVa(gpu, gpu->rt_addr, gpu->staging_info.pMappedData, rt_bytes)", rb_fn)
        self.assertNotIn("gpu->last_frame_rgba.resize(rt_bytes)", rb_fn)

        for entry_sym in (
            'extern "C" int edenvk_maxwell_gpu_submit(',
            'extern "C" int edenvk_maxwell_gpu_submit_gpfifo(',
            'extern "C" int edenvk_maxwell_gpu_present_buffer(',
        ):
            fn_s = mgpu_cpp.index(entry_sym)
            fn_e = mgpu_cpp.index("\nextern \"C\"", fn_s + 20) if "\nextern \"C\"" in mgpu_cpp[fn_s + 20:] else len(mgpu_cpp)
            fn_body = mgpu_cpp[fn_s:fn_e]
            self.assertIn("ShouldSkipHeadlessReadback()", fn_body)

    def test_snapshot_gate_and_mme_fastpath_source_invariants(self) -> None:
        main_c = (RUNNER_DIR / "src" / "main.c").read_text(encoding="utf-8")
        self.assertIn("g_crash_trace_enabled", main_c)
        self.assertIn("RECOMPDECK_CRASH_TRACE", main_c)
        self.assertIn("api.snapshot_regs = NULL;", main_c)

        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        self.assertIn("g_gpu_trace_enabled", mgpu_cpp)
        self.assertIn("mme_exec_args", mgpu_cpp)
        self.assertIn("FlushPendingMmeSlow", mgpu_cpp)
        self.assertIn("gpu->mme_exec_args.swap(gpu->mme_pending_args)", mgpu_cpp)
        self.assertIn("TryFastInlineDataBurst", mgpu_cpp)

    def test_persistent_vk_pipeline_cache_source_invariants(self) -> None:
        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        for sym in (
            "vk_pipeline_cache_path",
            "vk_pipeline_cache_flushed_count",
            "ResolvePersistentPipelineCachePath",
            "LoadPersistentPipelineCacheBytes",
            "SavePersistentPipelineCache",
            "vk_pipeline_cache.bin",
            "RECOMPDECK_PIPELINE_CACHE_PATH",
            "RECOMPDECK_DATA_DIR",
            "vkGetPipelineCacheData",
            "std::filesystem::rename(tmp_path, final_path",
        ):
            self.assertIn(sym, mgpu_cpp)

        create_s = mgpu_cpp.index('extern "C" EdenVkMaxwellGpu *edenvk_maxwell_gpu_create(')
        create_e = mgpu_cpp.index("VmaVulkanFunctions vma_funcs", create_s)
        create_fn = mgpu_cpp[create_s:create_e]
        self.assertIn("LoadPersistentPipelineCacheBytes", create_fn)
        self.assertIn("pc_ci.initialDataSize = 0u;", create_fn)

        destroy_s = mgpu_cpp.index('extern "C" void edenvk_maxwell_gpu_destroy(')
        destroy_e = mgpu_cpp.index('extern "C" int edenvk_maxwell_gpu_submit(', destroy_s)
        destroy_fn = mgpu_cpp[destroy_s:destroy_e]
        self.assertLess(destroy_fn.index("SavePersistentPipelineCache(gpu, true)"), destroy_fn.index("gpu->pipeline_cache.clear()"))
        self.assertLess(destroy_fn.index("SavePersistentPipelineCache(gpu, true)"), destroy_fn.index("vkDestroyPipelineCache"))

    def test_persistent_vk_pipeline_cache_on_gpu(self) -> None:
        if sys.platform == "win32":
            self.skipTest("Linux RADV GPU test")
        cxx = shutil.which("g++") or shutil.which("c++")
        if not cxx:
            self.skipTest("No C++ compiler available")
        obj_dir = RUNNER_DIR / "build_obj"
        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")
        objs = [str(p) for p in sorted(obj_dir.rglob("*.o")) if p.name != "main.o"]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")
        cpp_src = r"""
#include "edenvk_maxwell_gpu.h"
#include "gpu_edenvk.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>
#include "shader_recompiler/program_header.h"

namespace {
using u32 = uint32_t;
using u64 = uint64_t;
constexpr u64 kCtrlNoDep = 0x001FC000FC0007E0ULL;
constexpr u64 kPredTrue = (7ULL << 16);
constexpr u64 EncAld128(u32 dst, u32 off) {
    return (0xEFD8ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | dst;
}
constexpr u64 EncAst128(u32 off, u32 src) {
    return (0xEFF0ULL << 48) | (3ULL << 47) | (255ULL << 39) |
           (u64(off & 0x3FFu) << 20) | kPredTrue | (255ULL << 8) | src;
}
constexpr u64 EncExit() { return (0xE300ULL << 48) | kPredTrue | 15ULL; }
uint32_t PbInc(uint32_t m, uint32_t c, uint32_t sub = 0) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v, uint32_t sub = 0) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | ((sub & 7u) << 13) | (m & 0x1FFFu);
}
uint32_t FBits(float f) { uint32_t u = 0; std::memcpy(&u, &f, sizeof(u)); return u; }
uint32_t PackAttr(uint32_t stream, uint32_t off, uint32_t sz, uint32_t type) {
    return (stream & 0x1Fu) | ((off & 0x3FFFu) << 7) | ((sz & 0x3Fu) << 21) | ((type & 7u) << 27);
}
int RunDrawPass(const std::string &data_dir) {
    setenv("RECOMPDECK_DATA_DIR", data_dir.c_str(), 1);
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;
    constexpr size_t kArenaSize = 0x100000u;
    std::vector<uint8_t> arena(kArenaSize, 0u);

    Shader::ProgramHeader vs_sph{};
    vs_sph.common0.sph_type.Assign(1u);
    vs_sph.common0.version.Assign(3u);
    vs_sph.common0.shader_type.Assign(1u);
    std::memcpy(arena.data() + 0x10000, &vs_sph, sizeof(vs_sph));
    const std::array<u64, 4> vs_words = {kCtrlNoDep, EncAld128(0u, 0x80u), EncAst128(0x70u, 0u), EncExit()};
    std::memcpy(arena.data() + 0x10050, vs_words.data(), sizeof(vs_words));

    Shader::ProgramHeader fs_sph{};
    fs_sph.common0.sph_type.Assign(1u);
    fs_sph.common0.version.Assign(3u);
    fs_sph.common0.shader_type.Assign(5u);
    fs_sph.ps.omap.target = 0xFu;
    std::memcpy(arena.data() + 0x11000, &fs_sph, sizeof(fs_sph));
    const std::array<u64, 2> fs_words = {kCtrlNoDep, EncExit()};
    std::memcpy(arena.data() + 0x11050, fs_words.data(), sizeof(fs_words));

    const std::array<float, 12> verts = {
        -1.0f, -1.0f, 0.5f, 1.0f,
         3.0f, -1.0f, 0.5f, 1.0f,
        -1.0f,  3.0f, 0.5f, 1.0f,
    };
    std::memcpy(arena.data() + 0x12000, verts.data(), sizeof(verts));

    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) { edenvk_destroy_device(&vctx); return 11; }

    std::vector<uint32_t> pb = {
        PbInc(0x0200u, 5u), 0u, 0x40000u, 64u, 64u, 0xD5u,
        PbInc(0x048Au, 2u), 64u, 64u,
        PbImm(0x054Eu, 0u),
        PbImm(0x0487u, 1u),
        PbImm(0x0646u, 0u),
        PbInc(0x0582u, 2u), 0u, 0x10000u,
        PbInc(0x03FDu, 2u), (64u << 16), (64u << 16),
        PbInc(0x0280u, 6u), FBits(32.0f), FBits(32.0f), FBits(0.5f), FBits(32.0f), FBits(32.0f), FBits(0.5f),
        PbImm(0x064Bu, 1u),
        PbInc(0x0360u, 4u), FBits(0.0f), FBits(0.0f), FBits(0.0f), FBits(1.0f),
        PbImm(0x0674u, 0x3Cu),
        PbInc(0x0458u, 1u), PackAttr(0u, 0u, 0x01u, 7u),
        PbInc(0x0700u, 4u), (1u << 12) | 16u, 0u, 0x12000u, 0u,
        PbInc(0x07C0u, 2u), 0u, 0x12100u,
        PbInc(0x0810u, 2u), 0x11u, 0x0000u,
        PbInc(0x0850u, 2u), 0x51u, 0x1000u,
        PbInc(0x035Du, 2u), 0u, 3u,
        PbImm(0x0586u, 4u),
        PbImm(0x0585u, 0u),
    };
    const int rc = edenvk_maxwell_gpu_submit(gpu, pb.data(), pb.size() * sizeof(uint32_t));
    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    return rc == 0 ? 0 : 12;
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    const std::string dir = argv[1];
    const std::filesystem::path cache_file = std::filesystem::path(dir) / "vk_pipeline_cache.bin";
    if (RunDrawPass(dir) != 0) return 2;
    if (!std::filesystem::exists(cache_file) || std::filesystem::file_size(cache_file) == 0u) return 3;
    if (RunDrawPass(dir) != 0) return 4;
    {
        std::ofstream bad(cache_file, std::ios::binary | std::ios::trunc);
        bad << "CORRUPT_HEADER";
    }
    if (RunDrawPass(dir) != 0) return 5;
    if (std::filesystem::file_size(cache_file) <= 14u) return 6;
    std::printf("PERSISTENT_VK_PIPELINE_CACHE_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cpp_path = td_path / "pipe_cache_test.cpp"
            bin_path = td_path / "pipe_cache_test"
            cache_dir = td_path / "data_dir"
            cpp_path.write_text(cpp_src, encoding="utf-8")
            cxx = shutil.which("g++") or shutil.which("clang++") or "g++"
            cmd = [
                cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                "-DFMT_HEADER_ONLY", "-DVK_NO_PROTOTYPES",
                f"-I{RUNNER_DIR / 'include'}", f"-I{GPU_DIR}",
                f"-isystem{RUNNER_DIR / 'third_party'}",
                f"-isystem{RUNNER_DIR / 'third_party' / 'vma'}",
                f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'include'}",
                f"-isystem{RUNNER_DIR / 'third_party' / 'sirit' / 'externals' / 'SPIRV-Headers' / 'include'}",
                f"-isystem{RUNNER_DIR / 'third_party' / 'eden_common'}",
                f"-isystem{RUNNER_DIR / 'third_party' / 'fmt'}",
                f"-isystem{RUNNER_DIR / 'third_party' / 'boost'}",
                str(cpp_path), *objs, "-ldl", "-lm", "-o", str(bin_path),
            ]
            subprocess.check_call(cmd)
            out = subprocess.check_output([str(bin_path), str(cache_dir)], text=True)
            self.assertIn("PERSISTENT_VK_PIPELINE_CACHE_OK", out)

    def test_mme_macro_jit_source_invariants(self) -> None:
        makefile = (RUNNER_DIR / "Makefile").read_text(encoding="utf-8")
        self.assertIn("-isystem third_party/xbyak", makefile)
        self.assertTrue((RUNNER_DIR / "third_party" / "xbyak" / "xbyak" / "xbyak.h").is_file())

        mgpu_cpp = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        for sym in (
            "#include <xbyak/xbyak.h>",
            "struct MmeCoalescedDraw",
            "MmeFlushCoalesced(",
            "MmeSendMethod(",
            "class MmeJitProgram",
            "struct MmeJitCache",
            "TryExecuteMmeMacroJit(",
            "gpu->mme_epoch++;",
            "RECOMPDECK_MME_JIT",
        ):
            self.assertIn(sym, mgpu_cpp)

    def test_mme_macro_jit_vs_interpreter_on_gpu(self) -> None:
        if sys.platform == "win32":
            self.skipTest("Linux x86-64 MME JIT test")
        cxx = shutil.which("g++") or shutil.which("c++")
        if not cxx:
            self.skipTest("No C++ compiler available")
        obj_dir = RUNNER_DIR / "build_obj"
        if not obj_dir.exists():
            self.skipTest(f"{obj_dir} not built yet")
        objs = [str(p) for p in sorted(obj_dir.rglob("*.o")) if p.name != "main.o"]
        if not objs:
            self.skipTest(f"No object files in {obj_dir}")

        cpp_src = r"""
#include "edenvk_maxwell_gpu.h"
#include "gpu_edenvk.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr uint32_t EncInsn(
    uint32_t op, uint32_t res_op, bool is_exit, uint32_t dst,
    uint32_t src0, uint32_t src1, uint32_t extra_bits
) {
    return (op & 7u) | ((res_op & 7u) << 4) | (is_exit ? (1u << 7) : 0u) |
           ((dst & 7u) << 8) | ((src0 & 7u) << 11) | ((src1 & 7u) << 14) |
           (extra_bits << 17);
}
constexpr uint32_t EncImm18(
    uint32_t op, uint32_t res_op, bool is_exit, uint32_t dst,
    uint32_t src0, int32_t imm18
) {
    return (op & 7u) | ((res_op & 7u) << 4) | (is_exit ? (1u << 7) : 0u) |
           ((dst & 7u) << 8) | ((src0 & 7u) << 11) |
           ((static_cast<uint32_t>(imm18) & 0x3FFFFu) << 14);
}
constexpr uint32_t EncBranch(uint32_t src0, bool not_zero, bool no_delay, bool is_exit, int32_t rel) {
    return 7u | (not_zero ? (1u << 4) : 0u) | (no_delay ? (1u << 5) : 0u) |
           (is_exit ? (1u << 7) : 0u) | ((src0 & 7u) << 11) |
           ((static_cast<uint32_t>(rel) & 0x3FFFFu) << 14);
}
constexpr uint32_t EncBit(
    uint32_t op, uint32_t res_op, bool is_exit, uint32_t dst,
    uint32_t src0, uint32_t src1, uint32_t src_bit, uint32_t size, uint32_t dst_bit
) {
    return EncInsn(op, res_op, is_exit, dst, src0, src1,
                   (src_bit & 0x1Fu) | ((size & 0x1Fu) << 5) | ((dst_bit & 0x1Fu) << 10));
}
uint32_t PbInc(uint32_t m, uint32_t c) {
    return (1u << 29) | ((c & 0x1FFFu) << 16) | (m & 0x1FFFu);
}
uint32_t PbImm(uint32_t m, uint32_t v) {
    return (4u << 29) | ((v & 0x1FFFu) << 16) | (m & 0x1FFFu);
}
uint32_t PbNonInc(uint32_t m, uint32_t c) {
    return (3u << 29) | ((c & 0x1FFFu) << 16) | (m & 0x1FFFu);
}
} // namespace

int main() {
    EdenVkContext vctx{};
    if (edenvk_init_device(&vctx) != 0) return 10;
    constexpr size_t kArenaSize = 0x100000u;
    std::vector<uint8_t> arena(kArenaSize, 0u);
    EdenVkMaxwellGpu *gpu = edenvk_maxwell_gpu_create(&vctx, arena.data(), kArenaSize, nullptr);
    if (!gpu) { edenvk_destroy_device(&vctx); return 11; }

    // Macro 0 at PC 0: tests ALU ops, AddImmediate (1, 2, -3), Merge, ExtractBoth, ExtractDst, Read, res_op 0..7, exit delay slot
    const std::vector<uint32_t> m0 = {
        EncInsn(0u, 0u, false, 2u, 0u, 0u, 0u),                      // IgnoreAndFetch -> r2 = arg1
        EncInsn(0u, 0u, false, 3u, 0u, 0u, 0u),                      // IgnoreAndFetch -> r3 = arg2
        EncImm18(1u, 2u, false, 4u, 0u, (1 << 12) | 0x08E4),         // r4 = mthd(0x08E4, inc=1), SetMethod
        EncImm18(1u, 5u, false, 5u, 0u, 0x08E4),                     // FetchAndSetMethod: r5 = arg3, method=0x08E4 (inc=0)
        EncInsn(0u, 4u, false, 6u, 1u, 2u, 0u),                      // Add r1+r2 -> r6 & send
        EncInsn(0u, 4u, false, 6u, 1u, 2u, 1u),                      // AddWithCarry (a+b+1)
        EncInsn(0u, 4u, false, 6u, 1u, 2u, 2u),                      // Sub
        EncInsn(0u, 4u, false, 6u, 1u, 2u, 3u),                      // SubWithBorrow (a-b-1)
        EncInsn(0u, 4u, false, 6u, 1u, 2u, 8u),                      // Xor
        EncInsn(0u, 4u, false, 6u, 1u, 2u, 9u),                      // Or
        EncInsn(0u, 4u, false, 6u, 1u, 2u, 10u),                     // And
        EncInsn(0u, 4u, false, 6u, 1u, 2u, 11u),                     // AndNot
        EncInsn(0u, 4u, false, 6u, 1u, 2u, 12u),                     // Nand
        EncImm18(1u, 4u, false, 6u, 5u, 1),                          // AddImmediate +1
        EncImm18(1u, 4u, false, 6u, 5u, 2),                          // AddImmediate +2 (regression guard!)
        EncImm18(1u, 4u, false, 6u, 5u, -3),                         // AddImmediate -3
        EncBit(2u, 4u, false, 6u, 1u, 2u, 4u, 8u, 12u),              // Merge
        EncImm18(1u, 1u, false, 7u, 0u, 4),                          // r7 = 4
        EncBit(3u, 4u, false, 6u, 7u, 2u, 0u, 12u, 8u),              // ExtractShiftLeftBoth
        EncBit(4u, 4u, false, 6u, 7u, 2u, 4u, 8u, 0u),               // ExtractShiftLeftDst
        EncImm18(5u, 4u, false, 6u, 0u, 0x0487),                     // Read mme_shadow_regs[0x0487]
        EncImm18(1u, 7u, false, 6u, 0u, (0x02u << 12) | 0x08E4),     // MoveAndSetMethodSend (sends 0x02 to 0x08E4, method->0x08E6)
        EncImm18(1u, 6u, false, 6u, 0u, 0x08E4),                     // MoveAndSetMethodFetchAndSend (resets method=0x08E4, inc=0, sends arg4)
        EncImm18(1u, 3u, true, 6u, 1u, 99),                          // FetchAndSend (r1+99), r6=arg5, IS_EXIT!
        EncInsn(0u, 4u, false, 0u, 6u, 3u, 0u),                      // Exit delay slot: send r6+r3, dst=0 ignored
    };

    // Macro 1 at PC 64: tests backward loop, delay slot, no_delay skip, untaken exit branch
    const std::vector<uint32_t> m1 = {
        EncImm18(1u, 5u, false, 2u, 0u, 0x08E4),                     // PC64: SetMethod 0x08E4, r2 = arg1 (loop count = 4)
        EncInsn(0u, 4u, false, 0u, 2u, 0u, 0u),                      // PC65: send r2
        EncImm18(1u, 1u, false, 2u, 2u, -1),                         // PC66: r2--
        EncBranch(2u, true, false, false, -2),                       // PC67: if (r2 != 0) delay(PC68) -> PC65
        EncImm18(1u, 4u, false, 0u, 0u, 0x777),                      // PC68 (delay slot): send 0x777
        EncBranch(1u, true, true, false, 2),                         // PC69: if (r1 != 0) NO_DELAY -> PC71
        EncImm18(1u, 4u, false, 0u, 0u, 0xBAD),                      // PC70: skipped by no_delay
        EncBranch(0u, true, false, true, 3),                         // PC71: untaken branch with is_exit -> exec PC72 then exit
        EncImm18(1u, 4u, false, 0u, 0u, 0x555),                      // PC72: exit delay slot
        EncImm18(1u, 4u, false, 0u, 0u, 0xBAD2),                     // PC73: must never run
    };

    std::vector<uint32_t> pb;
    auto push = [&](uint32_t w) { pb.push_back(w); };
    // Set mme_shadow_regs[0x0487] = 0xCAFEBABE
    push(PbInc(0x0487u, 1u)); push(0xCAFEBABEu);
    // Point CB_ADDR = 0x50000, CB_POS = 0
    push(PbInc(0x08E0u, 4u)); push(4096u); push(0u); push(0x50000u); push(0u);
    // Upload m0 at PC 0 (macro 0)
    push(PbImm(0x0045u, 0u));
    push(PbNonInc(0x0046u, static_cast<uint32_t>(m0.size())));
    for (uint32_t w : m0) push(w);
    push(PbImm(0x0047u, 0u)); push(PbImm(0x0048u, 0u));
    // Upload m1 at PC 64 (macro 1)
    push(PbImm(0x0045u, 64u));
    push(PbNonInc(0x0046u, static_cast<uint32_t>(m1.size())));
    for (uint32_t w : m1) push(w);
    push(PbImm(0x0047u, 1u)); push(PbImm(0x0048u, 64u));

    // Call macro 0 twice + macro 1 + re-alias macro 2 -> PC 0 (epoch invalidation test)
    for (int run = 0; run < 2; run++) {
        push(PbInc(0x0E00u, 6u));
        push(0x12345678u); push(0x9ABCDEF0u); push(0x00000042u);
        push(100u); push(0x11112222u); push(0x33334444u);
    }
    push(PbInc(0x0E02u, 2u));
    push(1u); push(4u);
    push(PbImm(0x0047u, 2u)); push(PbImm(0x0048u, 0u));
    push(PbInc(0x0E04u, 6u));
    push(0x10203040u); push(0x01020304u); push(0x00000010u);
    push(77u); push(0x0000AAAAu); push(0x00005555u);

    const int rc = edenvk_maxwell_gpu_submit(gpu, pb.data(), pb.size() * sizeof(uint32_t));
    edenvk_maxwell_gpu_destroy(gpu);
    edenvk_destroy_device(&vctx);
    if (rc != 0) return 12;

    const uint32_t *out_w = reinterpret_cast<const uint32_t *>(arena.data() + 0x50000u);
    for (size_t i = 0; i < 80u; i++) {
        std::printf("%08X%c", out_w[i], (i + 1u == 80u) ? '\n' : ' ');
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cpp_path = tdp / "mme_jit_test.cpp"
            bin_path = tdp / "mme_jit_test"
            cpp_path.write_text(cpp_src, encoding="utf-8")
            cmd = [
                cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                "-DFMT_HEADER_ONLY", "-DVK_NO_PROTOTYPES",
                f"-I{RUNNER_DIR / 'include'}", f"-I{GPU_DIR}",
                f"-isystem{RUNNER_DIR / 'third_party'}",
                str(cpp_path), *objs, "-ldl", "-lm", "-o", str(bin_path),
            ]
            subprocess.check_call(cmd)
            env0 = os.environ.copy()
            env0["RECOMPDECK_MME_JIT"] = "0"
            out_interp = subprocess.check_output([str(bin_path)], env=env0, text=True).strip()
            env1 = os.environ.copy()
            env1["RECOMPDECK_MME_JIT"] = "1"
            out_jit = subprocess.check_output([str(bin_path)], env=env1, text=True).strip()
            self.assertEqual(out_jit, out_interp)
            words = out_jit.split()
            self.assertEqual(len(words), 80)
            self.assertGreater(sum(1 for w in words if w != "00000000"), 60)

    def test_cache_index_bucket_and_compute_pool_invariants(self):
        src = Path("native_runner/gpu_edenvk/edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        # O(1) active RT pointer fast path in IsColorTargetActiveInRt
        self.assertIn("const CachedRenderTarget *act = gpu->active_rt_ptr;", src)
        # Per-VA pointer candidate indices replacing full cache linear scans
        self.assertIn("rt_att_ptrs_by_va", src)
        self.assertIn("rt_att_ptrs_by_cpu_va", src)
        self.assertIn("color_ptrs_by_va", src)
        self.assertIn("color_ptrs_by_cpu_va", src)
        self.assertIn("erase_rt_ptrs(gpu->rt_att_ptrs_by_va);", src)
        self.assertIn("erase_color_ptrs(gpu->color_ptrs_by_va);", src)
        # TIC/TSC bucket filtering in InvalidateBatchCachesForRange
        self.assertIn("batch_static_tex_tic_buckets", src)
        self.assertIn("batch_static_tex_tsc_buckets", src)
        self.assertIn("range_hits_buckets", src)
        # Persistent compute scratch buffer & descriptor pool reuse + targeted invalidation
        self.assertIn("comp_ubo_pool", src)
        self.assertIn("comp_ssbo_pool", src)
        self.assertIn("comp_desc_pool", src)
        self.assertIn("vkResetDescriptorPool(dev, gpu->comp_desc_pool, 0u)", src)
        self.assertIn("InvalidateBatchCachesForRange(gpu, ssbo.guest_va, ssbo.copy_bytes);", src)
        self.assertNotIn("InvalidateAllBatchCaches(gpu);\n        }\n        ok = true;", src)

    def test_renderpass_dedup_and_ssbo_cache_invariants(self):
        src = Path("native_runner/gpu_edenvk/edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        # Single-lookup reuse inside ExecuteRenderPass guarded by batch_ring_gen
        self.assertIn("const uint64_t start_ring_gen = gpu->batch_ring_gen;", src)
        self.assertIn("VkDeviceSize ib_cached_off = 0u;", src)
        self.assertIn("uint32_t vb_hit_mask = 0u;", src)
        self.assertIn("uint32_t ubo_hit_mask = 0u;", src)
        self.assertIn("if (gpu->batch_ring_gen == start_ring_gen && ib_cached_hit)", src)
        self.assertIn("if (ring_valid && (vb_hit_mask & (1u << s)) != 0u)", src)
        self.assertIn("else if (gpu->batch_ring_gen == start_ring_gen && s < 32u && (ubo_hit_mask & (1u << s)) != 0u)", src)
        # Read-only SSBO batch cache
        self.assertIn("batch_ssbo_cache", src)
        self.assertIn("batch_ssbo_page_mask", src)
        self.assertIn("if (!slot.is_written && s < 32u)", src)

    def test_page_indexed_invalidation_and_bbox_invariants(self):
        src = Path("native_runner/gpu_edenvk/edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        self.assertIn("uint64_t min_va = UINT64_MAX;", src)
        self.assertIn("uint64_t max_end = 0ULL;", src)
        self.assertIn("if (va >= max_end || end <= min_va)", src)
        self.assertIn("IndexRangeByPage(", src)
        self.assertIn("InvalidateCacheByPage(", src)
        for name in (
            "batch_vb_by_page",
            "batch_ib_by_page",
            "batch_ssbo_by_page",
            "batch_static_tex_by_page",
            "batch_static_tex_by_tic",
            "batch_static_tex_by_tsc",
            "batch_shader_hash_by_page",
        ):
            self.assertIn(name, src)

    def test_host_zero_copy_source_invariants(self):
        c_src = (GPU_DIR / "gpu_edenvk.c").read_text(encoding="utf-8")
        cpp_src = (GPU_DIR / "edenvk_maxwell_gpu.cpp").read_text(encoding="utf-8")
        self.assertIn("VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME", c_src)
        self.assertGreaterEqual(c_src.count("edenvk_append_host_mem_ext("), 3)
        self.assertIn("TryBindHostZeroCopy(", cpp_src)
        self.assertIn("VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT", cpp_src)
        self.assertIn("RECOMPDECK_ZERO_COPY", cpp_src)
        self.assertIn("HostZcOverlapsRange(gpu, start_va, len)", cpp_src)
        self.assertIn("MarkHostZcRange(gpu,", cpp_src)
        self.assertIn("MarkHostZcHotPages(gpu, start_va, len)", cpp_src)
        self.assertIn("zc_last_chunk_base", cpp_src)
        self.assertIn("host_chunk_l1", cpp_src)
        self.assertIn("zc_mark_l1", cpp_src)
        self.assertIn("host_mem_chunks", cpp_src)
        self.assertIn("zero_copy init en=%d fn=%d", cpp_src)
        self.assertIn("zero_copy stats#", cpp_src)


if __name__ == "__main__":
    unittest.main()
