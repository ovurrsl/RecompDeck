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
        ):
            self.assertIn(gpu_api, mgpu_h)
            self.assertIn(gpu_api, mgpu_cpp)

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

    /* TIC[0] at +0x4000: format=0x08 (A8B8G8R8), r/g/b/a=UNORM(2), swizzle RGBA,
       header_version=2 (BlockLinear), block_height_log2=0, 2x2 */
    const uint32_t tic0[8] = {
        0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) |
            (1u << 19) | (2u << 22) | (3u << 25) | (4u << 28),
        static_cast<uint32_t>((G + 0x5000ULL) & 0xFFFFFFFFULL),
        static_cast<uint32_t>(((G + 0x5000ULL) >> 32) & 0xFFFFu) | (2u << 21),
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


if __name__ == "__main__":
    unittest.main()
