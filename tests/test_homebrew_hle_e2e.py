# SPDX-License-Identifier: MIT
import asyncio
import os
import re
import sys
import tempfile
import unittest
from gpu_support import requires_gpu
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from py_modules.a64_lifter import lift_arm64_text_to_c
from py_modules.compiler_pipeline import compile_chunks_to_shared_lib, partition_functions_to_chunks
from py_modules.nro_loader import find_code_pointers, load_nro

RUNNER = ROOT / "native_runner" / "deck-recomp-runner"
INC = ROOT / "native_runner" / "include"


class TestHomebrewHleE2E(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    def test_svc_sm_and_audout_cmif_ipc_roundtrip(self):
        from tools.nrotest.build_nro import BASE, build

        src = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

static inline u64 svc_connect_port(const char *name, u32 *out_handle) {
    register u64 x0 __asm__("x0") = (u64)name;
    register u64 x1 __asm__("x1");
    __asm__ volatile("svc #0x1F" : "+r"(x0), "=r"(x1) : : "memory");
    *out_handle = (u32)x1;
    return x0;
}

static inline u64 svc_send_sync(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

int _start(void) {
    volatile u32 *tls = (volatile u32 *)0x6FFE0000ULL;
    u32 sm_h = 0;
    if (svc_connect_port("sm:", &sm_h) != 0 || sm_h == 0) return 1;

    /* sm:GetService("audout:u") -> cmd_id=1 */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u;
    tls[1] = 8u;
    tls[4] = 0x49434653u; /* SFCI */
    tls[6] = 1u;          /* GetService */
    const char svc_name[8] = {'a','u','d','o','u','t',':','u'};
    volatile char *dst = (volatile char *)&tls[8];
    for (int i = 0; i < 8; i++) dst[i] = svc_name[i];
    if (svc_send_sync(sm_h) != 0) return 2;
    if (tls[4] != 0x4F434653u) return 3; /* SFCO */
    u32 aud_h = tls[3];
    if (aud_h == 0) return 4;

    /* audout:u OpenAudioOut -> cmd_id=1 -> 48000 Hz */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u;
    tls[1] = 8u;
    tls[4] = 0x49434653u;
    tls[6] = 1u;
    if (svc_send_sync(aud_h) != 0) return 5;
    if (tls[4] != 0x4F434653u) return 6;
    u32 aud_dev = tls[3];
    u32 sr = tls[8];
    if (aud_dev == 0) return 7;

    /* audout:u AppendAudioOutBuffer (cmd_id=3) with 2 stereo PCM16 frames */
    volatile unsigned short *pcm = (volatile unsigned short *)0x1000000000ULL;
    pcm[0] = 100; pcm[1] = 200; pcm[2] = 300; pcm[3] = 400;
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 10u; tls[4] = 0x49434653u; tls[6] = 3u;
    volatile u64 *ap = (volatile u64 *)&tls[8];
    ap[0] = (u64)pcm;
    ap[1] = 2ULL;
    if (svc_send_sync(aud_dev) != 0 || tls[4] != 0x4F434653u) return 8;
    if (ap[0] != 2ULL) return 9;
    return (int)(sr / 1000u); /* Expect 48 */
}
"""
        img = load_nro(build(src, "-O1"), BASE)
        lifted = lift_arm64_text_to_c(img.code, BASE + 0x80, extra_starts=find_code_pointers(img))
        joined = "\n".join(lifted.c_functions)
        unh = re.findall(r"unhandled a64 0x\w+ @ 0x\w+", joined)
        self.assertEqual(unh, [], f"Unexpected unhandled instructions: {unh}")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "img.bin").write_bytes(bytes(img.image))
            chunks = partition_functions_to_chunks(lifted.c_functions, root / "chunks")
            so = asyncio.run(
                compile_chunks_to_shared_lib(
                    chunk_files=chunks,
                    cache_dir=root / "cache",
                    output_so=root / "libgame.so",
                    include_dir=INC,
                )
            )
            env = dict(
                os.environ,
                RECOMPDECK_SOCK_PATH=str(root / "s.sock"),
                RECOMPDECK_BLACKBOX_PATH=str(root / "bb"),
            )
            env.setdefault("RECOMPDECK_HEADLESS", "1")

            async def _run():
                proc = await asyncio.create_subprocess_exec(
                    str(RUNNER),
                    "--lib",
                    str(so),
                    "--load",
                    f"{root / 'img.bin'}@{BASE:X}",
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await asyncio.wait_for(proc.communicate(), 10)
                return proc.returncode

            rc = asyncio.run(_run())
            self.assertEqual(rc, 48)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    def test_svc_hid_shmem_and_vi_display_roundtrip(self):
        from tools.nrotest.build_nro import BASE, build

        src = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

static inline u64 svc_connect_port(const char *name, u32 *out_handle) {
    register u64 x0 __asm__("x0") = (u64)name;
    register u64 x1 __asm__("x1");
    __asm__ volatile("svc #0x1F" : "+r"(x0), "=r"(x1) : : "memory");
    *out_handle = (u32)x1;
    return x0;
}

static inline u64 svc_send_sync(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

static inline u64 svc_map_shmem(u32 handle, u64 addr, u64 size) {
    register u64 x0 __asm__("x0") = (u64)handle;
    register u64 x1 __asm__("x1") = addr;
    register u64 x2 __asm__("x2") = size;
    __asm__ volatile("svc #0x13" : "+r"(x0) : "r"(x1), "r"(x2) : "memory");
    return x0;
}

int _start(void) {
    volatile u32 *tls = (volatile u32 *)0x6FFE0000ULL;
    u32 sm_h = 0;
    if (svc_connect_port("sm:", &sm_h) != 0 || sm_h == 0) return 1;

    /* 1) sm:GetService("hid") -> GetSharedMemoryHandle -> MapSharedMemory -> RW test @ 0x50000000 */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 1u;
    volatile char *dst = (volatile char *)&tls[8];
    dst[0] = 'h'; dst[1] = 'i'; dst[2] = 'd'; dst[3] = '\0';
    if (svc_send_sync(sm_h) != 0 || tls[4] != 0x4F434653u) return 2;
    u32 hid_h = tls[3];
    if (hid_h == 0) return 3;

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 0u;
    if (svc_send_sync(hid_h) != 0 || tls[4] != 0x4F434653u) return 4;
    u32 shm_h = tls[3];
    if (svc_map_shmem(shm_h, 0x50000000ULL, 0x40000ULL) != 0) return 5;

    volatile u32 *hid_mem = (volatile u32 *)0x50009A00ULL;
    hid_mem[0] = 0xCAFEBABEu;
    if (hid_mem[0] != 0xCAFEBABEu) return 6;

    /* 2) sm:GetService("vi:u") -> GetDisplayService (0) -> OpenDisplay (1010) */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 1u;
    dst[0] = 'v'; dst[1] = 'i'; dst[2] = ':'; dst[3] = 'u'; dst[4] = '\0';
    if (svc_send_sync(sm_h) != 0 || tls[4] != 0x4F434653u) return 7;
    u32 vi_h = tls[3];
    if (vi_h == 0) return 8;

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 0u;
    if (svc_send_sync(vi_h) != 0 || tls[4] != 0x4F434653u) return 9;
    u32 disp_svc = tls[3];
    if (disp_svc == 0) return 10;

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 1010u;
    if (svc_send_sync(disp_svc) != 0 || tls[4] != 0x4F434653u) return 11;
    volatile u64 *disp_id = (volatile u64 *)&tls[8];
    if (*disp_id != 1ULL) return 12;

    return 42;
}
"""
        img = load_nro(build(src, "-O1"), BASE)
        lifted = lift_arm64_text_to_c(img.code, BASE + 0x80, extra_starts=find_code_pointers(img))
        joined = "\n".join(lifted.c_functions)
        unh = re.findall(r"unhandled a64 0x\w+ @ 0x\w+", joined)
        self.assertEqual(unh, [], f"Unexpected unhandled instructions: {unh}")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "img.bin").write_bytes(bytes(img.image))
            chunks = partition_functions_to_chunks(lifted.c_functions, root / "chunks")
            so = asyncio.run(
                compile_chunks_to_shared_lib(
                    chunk_files=chunks,
                    cache_dir=root / "cache",
                    output_so=root / "libgame.so",
                    include_dir=INC,
                )
            )
            env = dict(
                os.environ,
                RECOMPDECK_SOCK_PATH=str(root / "s.sock"),
                RECOMPDECK_BLACKBOX_PATH=str(root / "bb"),
            )
            env.setdefault("RECOMPDECK_HEADLESS", "1")

            async def _run():
                proc = await asyncio.create_subprocess_exec(
                    str(RUNNER),
                    "--lib",
                    str(so),
                    "--load",
                    f"{root / 'img.bin'}@{BASE:X}",
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await asyncio.wait_for(proc.communicate(), 10)
                return proc.returncode

            rc = asyncio.run(_run())
            self.assertEqual(rc, 42)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    def test_svc_fsp_srv_romfs_read_roundtrip(self):
        from tools.nrotest.build_nro import BASE, build

        src = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

static inline u64 svc_connect_port(const char *name, u32 *out_handle) {
    register u64 x0 __asm__("x0") = (u64)name;
    register u64 x1 __asm__("x1");
    __asm__ volatile("svc #0x1F" : "+r"(x0), "=r"(x1) : : "memory");
    *out_handle = (u32)x1;
    return x0;
}

static inline u64 svc_send_sync(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

int _start(void) {
    volatile u32 *tls = (volatile u32 *)0x6FFE0000ULL;
    u32 sm_h = 0;
    if (svc_connect_port("sm:", &sm_h) != 0 || sm_h == 0) return 1;

    /* sm:GetService("fsp-srv") */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 1u;
    const char sname[8] = {'f','s','p','-','s','r','v','\0'};
    volatile char *dst = (volatile char *)&tls[8];
    for (int i = 0; i < 8; i++) dst[i] = sname[i];
    if (svc_send_sync(sm_h) != 0 || tls[4] != 0x4F434653u) return 2;
    u32 fsp_h = tls[3];
    if (fsp_h == 0) return 3;

    /* OpenDataStorageByCurrentProcess (cmd_id=200) -> HLE_HANDLE_FS_STORAGE */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 200u;
    if (svc_send_sync(fsp_h) != 0 || tls[4] != 0x4F434653u) return 4;
    u32 st_h = tls[3];
    if (st_h == 0) return 5;

    /* OpenFile("hello.txt") -> cmd_id=1, path_va @ tls+32 */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 1u;
    volatile u64 *p64 = (volatile u64 *)&tls[8];
    p64[0] = (u64)"hello.txt";
    if (svc_send_sync(st_h) != 0 || tls[4] != 0x4F434653u) return 6;

    /* Read(offset=2, size=5, dst=guest_heap) -> cmd_id=0 */
    volatile char *heap_buf = (volatile char *)0x1000000000ULL;
    heap_buf[0] = 0;
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 12u; tls[4] = 0x49434653u; tls[6] = 0u;
    p64[0] = 2ULL;
    p64[1] = 5ULL;
    p64[2] = (u64)heap_buf;
    if (svc_send_sync(st_h) != 0 || tls[4] != 0x4F434653u) return 7;
    if (p64[0] != 5ULL) return 8;
    return (int)(unsigned char)heap_buf[0]; /* 'l' == 108 */
}
"""
        img = load_nro(build(src, "-O1"), BASE)
        lifted = lift_arm64_text_to_c(img.code, BASE + 0x80, extra_starts=find_code_pointers(img))
        joined = "\n".join(lifted.c_functions)
        unh = re.findall(r"unhandled a64 0x\w+ @ 0x\w+", joined)
        self.assertEqual(unh, [], f"Unexpected unhandled instructions: {unh}")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rom_dir = root / "romfs"
            rom_dir.mkdir()
            (rom_dir / "hello.txt").write_bytes(b"hello_recompdeck")
            (root / "img.bin").write_bytes(bytes(img.image))
            chunks = partition_functions_to_chunks(lifted.c_functions, root / "chunks")
            so = asyncio.run(
                compile_chunks_to_shared_lib(
                    chunk_files=chunks,
                    cache_dir=root / "cache",
                    output_so=root / "libgame.so",
                    include_dir=INC,
                )
            )
            env = dict(
                os.environ,
                RECOMPDECK_SOCK_PATH=str(root / "s.sock"),
                RECOMPDECK_BLACKBOX_PATH=str(root / "bb"),
                RECOMPDECK_ROMFS_ROOT=str(rom_dir),
            )

            async def _run():
                proc = await asyncio.create_subprocess_exec(
                    str(RUNNER),
                    "--lib",
                    str(so),
                    "--load",
                    f"{root / 'img.bin'}@{BASE:X}",
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await asyncio.wait_for(proc.communicate(), 10)
                return proc.returncode

            rc = asyncio.run(_run())
            self.assertEqual(rc, 108)

    def _run_aarch64_nro(self, src: str, extra_args: tuple[str, ...] = ()) -> int:
        from tools.nrotest.build_nro import BASE, build

        img = load_nro(build(src, "-O1"), BASE)
        lifted = lift_arm64_text_to_c(img.code, BASE + 0x80, extra_starts=find_code_pointers(img))
        joined = "\n".join(lifted.c_functions)
        unh = re.findall(r"unhandled a64 0x\w+ @ 0x\w+", joined)
        self.assertEqual(unh, [], f"Unexpected unhandled instructions: {unh}")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "img.bin").write_bytes(bytes(img.image))
            chunks = partition_functions_to_chunks(lifted.c_functions, root / "chunks")
            so = asyncio.run(
                compile_chunks_to_shared_lib(
                    chunk_files=chunks,
                    cache_dir=root / "cache",
                    output_so=root / "libgame.so",
                    include_dir=INC,
                )
            )
            env = dict(
                os.environ,
                RECOMPDECK_SOCK_PATH=str(root / "s.sock"),
                RECOMPDECK_BLACKBOX_PATH=str(root / "bb"),
            )
            if "--windowed" not in extra_args:
                env.setdefault("RECOMPDECK_HEADLESS", "1")

            async def _run():
                proc = await asyncio.create_subprocess_exec(
                    str(RUNNER),
                    *extra_args,
                    "--lib",
                    str(so),
                    "--load",
                    f"{root / 'img.bin'}@{BASE:X}",
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await asyncio.wait_for(proc.communicate(), 15)
                return proc.returncode

            return asyncio.run(_run())

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    def test_svc_multithread_mutex_arbitration_e2e(self):
        src = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

typedef struct {
    volatile u32 mtx;
    volatile u32 counter;
} SharedState;

#define SHARED ((SharedState *)0x1000000000ULL)

static inline u64 svc_create_thread(u32 *out, u64 entry, u64 arg, u64 stack_top) {
    register u64 x0 __asm__("x0") = 0;
    register u64 x1 __asm__("x1") = entry;
    register u64 x2 __asm__("x2") = arg;
    register u64 x3 __asm__("x3") = stack_top;
    register u64 x4 __asm__("x4") = 0x2C;
    register u64 x5 __asm__("x5") = 0;
    __asm__ volatile("svc #0x08" : "+r"(x0), "+r"(x1) : "r"(x2), "r"(x3), "r"(x4), "r"(x5) : "memory");
    *out = (u32)x1;
    return x0;
}

static inline u64 svc_start_thread(u32 handle) {
    register u64 x0 __asm__("x0") = handle;
    __asm__ volatile("svc #0x09" : "+r"(x0) : : "memory");
    return x0;
}

__attribute__((noinline))
static void nested_exit_thread(void) {
    __asm__ volatile("svc #0x0A" : : : "memory");
}

static inline u64 svc_close_handle(u32 handle) {
    register u64 x0 __asm__("x0") = handle;
    __asm__ volatile("svc #0x16" : "+r"(x0) : : "memory");
    return x0;
}

static inline u64 svc_wait_sync(u32 *out_idx, const u32 *handles, int count, long long timeout) {
    register u64 x0 __asm__("x0") = 0;
    register u64 x1 __asm__("x1") = (u64)handles;
    register u64 x2 __asm__("x2") = (u64)(long long)count;
    register u64 x3 __asm__("x3") = (u64)timeout;
    __asm__ volatile("svc #0x18" : "+r"(x0), "+r"(x1) : "r"(x2), "r"(x3) : "memory");
    *out_idx = (u32)x1;
    return x0;
}

static inline u32 svc_get_cur_thread_id(void) {
    register u64 x0 __asm__("x0") = 0;
    register u64 x1 __asm__("x1") = 0xFFFF8000ULL;
    __asm__ volatile("svc #0x25" : "+r"(x0), "+r"(x1) : : "memory");
    return (u32)x1;
}

static inline void svc_arb_lock(u32 owner, volatile u32 *mtx, u32 self_tag) {
    register u64 x0 __asm__("x0") = owner;
    register u64 x1 __asm__("x1") = (u64)mtx;
    register u64 x2 __asm__("x2") = self_tag;
    __asm__ volatile("svc #0x1A" : "+r"(x0) : "r"(x1), "r"(x2) : "memory");
}

static inline void svc_arb_unlock(volatile u32 *mtx) {
    register u64 x0 __asm__("x0") = (u64)mtx;
    __asm__ volatile("svc #0x1B" : "+r"(x0) : : "memory");
}

static void mtx_lock(volatile u32 *mtx, u32 self_tag) {
    for (;;) {
        u32 exp = 0;
        if (__atomic_compare_exchange_n((u32 *)mtx, &exp, self_tag, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            return;
        }
        svc_arb_lock(exp, mtx, self_tag);
        if ((__atomic_load_n((u32 *)mtx, __ATOMIC_SEQ_CST) & ~0x40000000u) == self_tag) {
            return;
        }
    }
}

static void mtx_unlock(volatile u32 *mtx, u32 self_tag) {
    u32 exp = self_tag;
    if (!__atomic_compare_exchange_n((u32 *)mtx, &exp, 0u, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
        svc_arb_unlock(mtx);
    }
}

__attribute__((noinline, used))
static void worker_main(u64 arg) {
    (void)arg;
    u32 tid = svc_get_cur_thread_id();
    for (int i = 0; i < 1000; i++) {
        mtx_lock(&SHARED->mtx, tid);
        SHARED->counter = SHARED->counter + 1u;
        mtx_unlock(&SHARED->mtx, tid);
    }
    nested_exit_thread();
}

static void (* volatile g_worker_entry)(u64) = worker_main;

__attribute__((section(".text.start")))
int _start(void) {
    SHARED->mtx = 0;
    SHARED->counter = 0;
    u32 th[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; i++) {
        u64 stack_top = 0x1000100000ULL + (u64)(i + 1) * 0x10000ULL;
        if (svc_create_thread(&th[i], (u64)g_worker_entry, (u64)i, stack_top) != 0 || th[i] == 0) {
            return 1;
        }
    }
    for (int i = 0; i < 4; i++) {
        if (svc_start_thread(th[i]) != 0) return 2;
    }
    for (int i = 0; i < 4; i++) {
        u32 idx = 99;
        if (svc_wait_sync(&idx, &th[i], 1, -1LL) != 0 || idx != 0) return 3;
        if (svc_close_handle(th[i]) != 0) return 4;
    }
    if (SHARED->counter != 4000u) return 5;
    return 42;
}
"""
        self.assertEqual(self._run_aarch64_nro(src), 42)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    def test_svc_condvar_process_wide_key_e2e(self):
        src = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

typedef struct {
    volatile u32 mtx;
    volatile u32 cv;
    volatile u32 ready;
    volatile u32 shared_val;
} SyncState;

#define STATE ((SyncState *)0x1000000000ULL)

static inline u64 svc_create_thread(u32 *out, u64 entry, u64 arg, u64 stack_top) {
    register u64 x0 __asm__("x0") = 0;
    register u64 x1 __asm__("x1") = entry;
    register u64 x2 __asm__("x2") = arg;
    register u64 x3 __asm__("x3") = stack_top;
    register u64 x4 __asm__("x4") = 0x2C;
    register u64 x5 __asm__("x5") = 0;
    __asm__ volatile("svc #0x08" : "+r"(x0), "+r"(x1) : "r"(x2), "r"(x3), "r"(x4), "r"(x5) : "memory");
    *out = (u32)x1;
    return x0;
}

static inline u64 svc_start_thread(u32 handle) {
    register u64 x0 __asm__("x0") = handle;
    __asm__ volatile("svc #0x09" : "+r"(x0) : : "memory");
    return x0;
}

static inline void svc_sleep_thread(u64 ns) {
    register u64 x0 __asm__("x0") = ns;
    __asm__ volatile("svc #0x0B" : "+r"(x0) : : "memory");
}

static inline u64 svc_wait_sync(u32 *out_idx, const u32 *handles, int count, long long timeout) {
    register u64 x0 __asm__("x0") = 0;
    register u64 x1 __asm__("x1") = (u64)handles;
    register u64 x2 __asm__("x2") = (u64)(long long)count;
    register u64 x3 __asm__("x3") = (u64)timeout;
    __asm__ volatile("svc #0x18" : "+r"(x0), "+r"(x1) : "r"(x2), "r"(x3) : "memory");
    *out_idx = (u32)x1;
    return x0;
}

static inline u32 svc_get_cur_thread_id(void) {
    register u64 x0 __asm__("x0") = 0;
    register u64 x1 __asm__("x1") = 0xFFFF8000ULL;
    __asm__ volatile("svc #0x25" : "+r"(x0), "+r"(x1) : : "memory");
    return (u32)x1;
}

static inline void svc_arb_lock(u32 owner, volatile u32 *mtx, u32 self_tag) {
    register u64 x0 __asm__("x0") = owner;
    register u64 x1 __asm__("x1") = (u64)mtx;
    register u64 x2 __asm__("x2") = self_tag;
    __asm__ volatile("svc #0x1A" : "+r"(x0) : "r"(x1), "r"(x2) : "memory");
}

static inline void svc_arb_unlock(volatile u32 *mtx) {
    register u64 x0 __asm__("x0") = (u64)mtx;
    __asm__ volatile("svc #0x1B" : "+r"(x0) : : "memory");
}

static inline u64 svc_wait_cv(volatile u32 *mtx, volatile u32 *cv, u32 self_tag, long long timeout) {
    register u64 x0 __asm__("x0") = (u64)mtx;
    register u64 x1 __asm__("x1") = (u64)cv;
    register u64 x2 __asm__("x2") = self_tag;
    register u64 x3 __asm__("x3") = (u64)timeout;
    __asm__ volatile("svc #0x1C" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x3) : "memory");
    return x0;
}

static inline void svc_signal_cv(volatile u32 *cv, int count) {
    register u64 x0 __asm__("x0") = (u64)cv;
    register u64 x1 __asm__("x1") = (u64)(long long)count;
    __asm__ volatile("svc #0x1D" : "+r"(x0) : "r"(x1) : "memory");
}

static void mtx_lock(volatile u32 *mtx, u32 self_tag) {
    for (;;) {
        u32 exp = 0;
        if (__atomic_compare_exchange_n((u32 *)mtx, &exp, self_tag, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            return;
        }
        svc_arb_lock(exp, mtx, self_tag);
        if ((__atomic_load_n((u32 *)mtx, __ATOMIC_SEQ_CST) & ~0x40000000u) == self_tag) {
            return;
        }
    }
}

static void mtx_unlock(volatile u32 *mtx, u32 self_tag) {
    u32 exp = self_tag;
    if (!__atomic_compare_exchange_n((u32 *)mtx, &exp, 0u, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
        svc_arb_unlock(mtx);
    }
}

__attribute__((noinline, used))
static void producer_main(u64 arg) {
    (void)arg;
    svc_sleep_thread(10000000ULL);
    u32 tid = svc_get_cur_thread_id();
    mtx_lock(&STATE->mtx, tid);
    STATE->shared_val = 77u;
    STATE->ready = 1u;
    mtx_unlock(&STATE->mtx, tid);
    svc_signal_cv(&STATE->cv, 1);
}

static void (* volatile g_producer_entry)(u64) = producer_main;

__attribute__((section(".text.start")))
int _start(void) {
    STATE->mtx = 0;
    STATE->cv = 0;
    STATE->ready = 0;
    STATE->shared_val = 0;

    u32 main_tid = svc_get_cur_thread_id();
    u32 prod_h = 0;
    if (svc_create_thread(&prod_h, (u64)g_producer_entry, 0ULL, 0x1000120000ULL) != 0 || prod_h == 0) {
        return 1;
    }

    /* Verify timed condvar wait returns 0xEA01 with mutex left unlocked; userland re-acquires. */
    mtx_lock(&STATE->mtx, main_tid);
    u64 to_res = svc_wait_cv(&STATE->mtx, &STATE->cv, main_tid, 5000000LL);
    if (to_res != 0xEA01ULL) return 2;
    if (__atomic_load_n((u32 *)&STATE->mtx, __ATOMIC_SEQ_CST) != 0u) return 3;
    mtx_lock(&STATE->mtx, main_tid);

    if (svc_start_thread(prod_h) != 0) return 4;
    while (!STATE->ready) {
        if (svc_wait_cv(&STATE->mtx, &STATE->cv, main_tid, -1LL) != 0) return 5;
    }
    u32 got = STATE->shared_val;
    mtx_unlock(&STATE->mtx, main_tid);

    u32 idx = 99;
    if (svc_wait_sync(&idx, &prod_h, 1, -1LL) != 0 || idx != 0) return 6;
    return (int)got; /* Expect 77 */
}
"""
        self.assertEqual(self._run_aarch64_nro(src), 77)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    @requires_gpu
    def test_guest_nro_nvdrv_maxwell_draw_e2e(self):
        src = r"""
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

static inline u64 svc_connect_port(const char *name, u32 *out_handle) {
    register u64 x0 __asm__("x0") = (u64)name;
    register u64 x1 __asm__("x1");
    __asm__ volatile("svc #0x1F" : "+r"(x0), "=r"(x1) : : "memory");
    *out_handle = (u32)x1;
    return x0;
}

static inline u64 svc_send_sync(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

static inline u32 pb_inc(u32 method, u32 count) {
    return (1u << 29) | ((count & 0x1FFFu) << 16) | (method & 0x1FFFu);
}

static inline u32 pb_imm(u32 method, u32 val) {
    return (4u << 29) | ((val & 0x1FFFu) << 16) | (method & 0x1FFFu);
}

static inline int abs_diff(int a, int b) {
    return a > b ? (a - b) : (b - a);
}

__attribute__((section(".text.start")))
int _start(void) {
    volatile u32 *tls = (volatile u32 *)0x6FFE0000ULL;
    u64 heap = 0x1000000000ULL;

    /* Connect sm: -> nvdrv */
    u32 sm_h = 0;
    if (svc_connect_port("sm:", &sm_h) != 0 || sm_h == 0) return 1;

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u;
    tls[1] = 8u;
    tls[4] = 0x49434653u;
    tls[6] = 1u;
    tls[8] = 0x7264766Eu; /* "nvdr" */
    tls[9] = 0x00000076u; /* "v\0\0\0" */
    if (svc_send_sync(sm_h) != 0 || tls[4] != 0x4F434653u) return 2;
    u32 nvdrv_h = tls[3];
    if (nvdrv_h == 0) return 3;

    /* Zero shader + vertex + pushbuffer region (0x4000 bytes) */
    volatile u32 *zptr = (volatile u32 *)heap;
    for (u32 i = 0; i < 0x1000u; i++) zptr[i] = 0u;

    /* VertexB SPH at heap + 0x0000: common0 = (1<<10)|(3<<5)|1 = 0x461 */
    volatile u32 *vs_sph = (volatile u32 *)(heap + 0x0000ULL);
    vs_sph[0] = 0x461u;
    volatile u64 *vs_code = (volatile u64 *)(heap + 0x0050ULL);
    u64 ctrl = 0x001FC000FC0007E0ULL;
    u64 pred = 7ULL << 16;
    u64 regz = 255ULL;
    vs_code[0] = ctrl;
    vs_code[1] = (0xEFD8ULL << 48) | (3ULL << 47) | (regz << 39) | (0x80ULL << 20) | pred | (regz << 8) | 0ULL;
    vs_code[2] = (0xEFD8ULL << 48) | (3ULL << 47) | (regz << 39) | (0x90ULL << 20) | pred | (regz << 8) | 4ULL;
    vs_code[3] = (0xEFF0ULL << 48) | (3ULL << 47) | (regz << 39) | (0x70ULL << 20) | pred | (regz << 8) | 0ULL;
    vs_code[4] = ctrl;
    vs_code[5] = (0xEFF0ULL << 48) | (3ULL << 47) | (regz << 39) | (0x80ULL << 20) | pred | (regz << 8) | 4ULL;
    vs_code[6] = (0xE300ULL << 48) | pred | 15ULL;
    vs_code[7] = 0ULL;

    /* Fragment SPH at heap + 0x1000: common0 = (5<<10)|(3<<5)|1 = 0x1461 */
    volatile u32 *fs_sph = (volatile u32 *)(heap + 0x1000ULL);
    fs_sph[0] = 0x1461u;
    /* SPH ps.imap_generic_vector[0] lives at offset 0x18, omap.target at 0x48 */
    volatile u8 *fs_sph_bytes = (volatile u8 *)(heap + 0x1000ULL);
    fs_sph_bytes[0x18] = 0xFFu;
    fs_sph[0x48 / 4] = 0xFu;
    volatile u64 *fs_code = (volatile u64 *)(heap + 0x1050ULL);
    fs_code[0] = ctrl;
    fs_code[1] = (0xE0ULL << 56) | (32ULL << 30) | pred | (regz << 8) | 0ULL;
    fs_code[2] = (0xE0ULL << 56) | (33ULL << 30) | pred | (regz << 8) | 1ULL;
    fs_code[3] = (0xE0ULL << 56) | (34ULL << 30) | pred | (regz << 8) | 2ULL;
    fs_code[4] = ctrl;
    fs_code[5] = (0xE0ULL << 56) | (35ULL << 30) | pred | (regz << 8) | 3ULL;
    fs_code[6] = (0xE300ULL << 48) | pred | 15ULL;
    fs_code[7] = 0ULL;

    /* Vertex buffer at heap + 0x2000: 3 vertices x 8 floats */
    volatile u32 *vb = (volatile u32 *)(heap + 0x2000ULL);
    u32 f_neg_half = 0xBF000000u, f_half = 0x3F000000u, f_zero = 0x00000000u, f_one = 0x3F800000u, f_qtr = 0x3E800000u;
    vb[0]  = f_neg_half; vb[1]  = f_neg_half; vb[2]  = f_zero; vb[3]  = f_one;
    vb[4]  = f_one;      vb[5]  = f_qtr;      vb[6]  = f_zero; vb[7]  = f_one;
    vb[8]  = f_half;     vb[9]  = f_neg_half; vb[10] = f_zero; vb[11] = f_one;
    vb[12] = f_one;      vb[13] = f_qtr;      vb[14] = f_zero; vb[15] = f_one;
    vb[16] = f_zero;     vb[17] = f_half;     vb[18] = f_zero; vb[19] = f_one;
    vb[20] = f_one;      vb[21] = f_qtr;      vb[22] = f_zero; vb[23] = f_one;

    /* Pushbuffer at heap + 0x3000 */
    volatile u32 *pb = (volatile u32 *)(heap + 0x3000ULL);
    u32 n = 0;
    pb[n++] = pb_inc(0x0200u, 5u);
    pb[n++] = 0x10u; pb[n++] = 0x10000u; pb[n++] = 64u; pb[n++] = 64u; pb[n++] = 0xC7u;
    pb[n++] = pb_inc(0x0360u, 4u);
    pb[n++] = 0x3DCCCCCDu; pb[n++] = 0x3E4CCCCDu; pb[n++] = 0x3F4CCCCDu; pb[n++] = 0x3F800000u;
    pb[n++] = pb_imm(0x0674u, 0x3Fu);
    pb[n++] = pb_inc(0x0582u, 2u);
    pb[n++] = 0x10u; pb[n++] = 0u;
    pb[n++] = pb_inc(0x0810u, 2u);
    pb[n++] = 0x11u; pb[n++] = 0x0000u;
    pb[n++] = pb_inc(0x0850u, 2u);
    pb[n++] = 0x51u; pb[n++] = 0x1000u;
    pb[n++] = pb_inc(0x0700u, 4u);
    pb[n++] = (1u << 12) | 32u; pb[n++] = 0x10u; pb[n++] = 0x2000u; pb[n++] = 0u;
    pb[n++] = pb_inc(0x07C0u, 2u);
    pb[n++] = 0x10u; pb[n++] = 0x2000u + 96u - 1u;
    pb[n++] = pb_imm(0x0586u, 4u);
    pb[n++] = pb_inc(0x035Du, 2u);
    pb[n++] = 0u; pb[n++] = 3u;
    pb[n++] = pb_imm(0x0585u, 0u);

    /* Submit via nvdrv cmd_id=1 (submit pushbuffer) */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u;
    tls[1] = 12u;
    tls[4] = 0x49434653u;
    tls[6] = 1u;
    volatile u64 *args = (volatile u64 *)&tls[8];
    args[0] = heap + 0x3000ULL;
    args[1] = (u64)(n * 4u);
    if (svc_send_sync(nvdrv_h) != 0 || tls[4] != 0x4F434653u) return 4;
    if ((int)tls[8] != 0) return 5;

    /* Check rendered pixels in guest RT0 (heap + 0x10000) */
    volatile u8 *rt = (volatile u8 *)(heap + 0x10000ULL);
    u32 bg_off = (2u * 64u + 2u) * 4u;
    u32 tri_off = (32u * 64u + 32u) * 4u;
    if (abs_diff(rt[bg_off + 0], 26) > 3 || abs_diff(rt[bg_off + 1], 51) > 3 ||
        abs_diff(rt[bg_off + 2], 204) > 3 || abs_diff(rt[bg_off + 3], 255) > 3) {
        return 6;
    }
    if (abs_diff(rt[tri_off + 0], 255) > 3 || abs_diff(rt[tri_off + 1], 64) > 3 ||
        abs_diff(rt[tri_off + 2], 0) > 3 || abs_diff(rt[tri_off + 3], 255) > 3) {
        return 7;
    }
    return 82;
}
"""
        self.assertEqual(self._run_aarch64_nro(src), 82)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    @requires_gpu
    def test_guest_nro_nvdrv_3d_depth_ubo_indexed_e2e(self):
        src = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

static inline u64 svc_connect_port(const char *name, u32 *out_handle) {
    register u64 x0 __asm__("x0") = (u64)name;
    register u64 x1 __asm__("x1");
    __asm__ volatile("svc #0x1F" : "+r"(x0), "=r"(x1) : : "memory");
    *out_handle = (u32)x1;
    return x0;
}

static inline u64 svc_send_sync(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

static inline u32 pb_inc(u32 method, u32 count) {
    return (1u << 29) | ((count & 0x1FFFu) << 16) | (method & 0x1FFFu);
}

static inline u32 pb_imm(u32 method, u32 val) {
    return (4u << 29) | ((val & 0x1FFFu) << 16) | (method & 0x1FFFu);
}

static inline int abs_diff(int a, int b) {
    return a > b ? (a - b) : (b - a);
}

static void write_quad(volatile u32 *dst, u32 neg_xy, u32 pos_xy, u32 z, u32 one) {
    dst[0]  = neg_xy; dst[1]  = neg_xy; dst[2]  = z; dst[3]  = one;
    dst[4]  = pos_xy; dst[5]  = neg_xy; dst[6]  = z; dst[7]  = one;
    dst[8]  = pos_xy; dst[9]  = pos_xy; dst[10] = z; dst[11] = one;
    dst[12] = neg_xy; dst[13] = pos_xy; dst[14] = z; dst[15] = one;
}

__attribute__((section(".text.start")))
int _start(void) {
    volatile u32 *tls = (volatile u32 *)0x6FFE0000ULL;
    u64 heap = 0x1000000000ULL;

    u32 sm_h = 0;
    if (svc_connect_port("sm:", &sm_h) != 0 || sm_h == 0) return 1;

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 1u;
    tls[8] = 0x7264766Eu; tls[9] = 0x00000076u;
    if (svc_send_sync(sm_h) != 0 || tls[4] != 0x4F434653u) return 2;
    u32 nvdrv_h = tls[3];
    if (nvdrv_h == 0) return 3;

    volatile u32 *zptr = (volatile u32 *)heap;
    for (u32 i = 0; i < 0x1200u; i++) zptr[i] = 0u;

    /* VertexB pass-through shader at heap + 0x0000 */
    volatile u32 *vs_sph = (volatile u32 *)(heap + 0x0000ULL);
    vs_sph[0] = 0x461u;
    volatile u64 *vs_code = (volatile u64 *)(heap + 0x0050ULL);
    u64 ctrl = 0x001FC000FC0007E0ULL;
    u64 pred = 7ULL << 16;
    u64 regz = 255ULL;
    vs_code[0] = ctrl;
    vs_code[1] = (0xEFD8ULL << 48) | (3ULL << 47) | (regz << 39) | (0x80ULL << 20) | pred | (regz << 8) | 0ULL;
    vs_code[2] = (0xEFF0ULL << 48) | (3ULL << 47) | (regz << 39) | (0x70ULL << 20) | pred | (regz << 8) | 0ULL;
    vs_code[3] = (0xE300ULL << 48) | pred | 15ULL;

    /* Fragment shader (LDC c[1][0..C] -> FragColor0) at heap + 0x1000 */
    volatile u32 *fs_sph = (volatile u32 *)(heap + 0x1000ULL);
    fs_sph[0] = 0x1461u;
    fs_sph[0x48 / 4] = 0xFu;
    volatile u64 *fs_code = (volatile u64 *)(heap + 0x1050ULL);
    fs_code[0] = ctrl;
    fs_code[1] = (0xEF90ULL << 48) | (4ULL << 48) | (1ULL << 36) | pred | (0x0ULL << 20) | (regz << 8) | 0ULL;
    fs_code[2] = (0xEF90ULL << 48) | (4ULL << 48) | (1ULL << 36) | pred | (0x4ULL << 20) | (regz << 8) | 1ULL;
    fs_code[3] = (0xEF90ULL << 48) | (4ULL << 48) | (1ULL << 36) | pred | (0x8ULL << 20) | (regz << 8) | 2ULL;
    fs_code[4] = ctrl;
    fs_code[5] = (0xEF90ULL << 48) | (4ULL << 48) | (1ULL << 36) | pred | (0xCULL << 20) | (regz << 8) | 3ULL;
    fs_code[6] = (0xE300ULL << 48) | pred | 15ULL;
    fs_code[7] = 0ULL;

    u32 f_zero = 0x00000000u, f_half = 0x3F000000u, f_one = 0x3F800000u;
    u32 f_p08 = 0x3F4CCCCDu, f_n08 = 0xBF4CCCCDu;
    u32 f_p04 = 0x3ECCCCCDu, f_n04 = 0xBECCCCCDu;
    u32 f_z75 = 0x3F400000u, f_z25 = 0x3E800000u, f_z90 = 0x3F666666u;

    write_quad((volatile u32 *)(heap + 0x2000ULL), f_n08, f_p08, f_z75, f_one);
    write_quad((volatile u32 *)(heap + 0x2100ULL), f_n04, f_p04, f_z25, f_one);
    write_quad((volatile u32 *)(heap + 0x2200ULL), f_n04, f_p04, f_z90, f_one);

    volatile u16 *idx = (volatile u16 *)(heap + 0x2400ULL);
    idx[0] = 0u; idx[1] = 1u; idx[2] = 2u; idx[3] = 0u; idx[4] = 2u; idx[5] = 3u;

    volatile u32 *ubo0 = (volatile u32 *)(heap + 0x3000ULL);
    ubo0[0] = f_zero; ubo0[1] = f_one; ubo0[2] = f_zero; ubo0[3] = f_one;
    volatile u32 *ubo1 = (volatile u32 *)(heap + 0x3100ULL);
    ubo1[0] = f_one; ubo1[1] = f_zero; ubo1[2] = f_zero; ubo1[3] = f_one;
    volatile u32 *ubo2 = (volatile u32 *)(heap + 0x3200ULL);
    ubo2[0] = f_one; ubo2[1] = f_one; ubo2[2] = f_zero; ubo2[3] = f_one;

    volatile u32 *pb = (volatile u32 *)(heap + 0x4000ULL);
    u32 n = 0;
    pb[n++] = pb_inc(0x0200u, 5u);
    pb[n++] = 0x10u; pb[n++] = 0x10000u; pb[n++] = 64u; pb[n++] = 64u; pb[n++] = 0xC7u;
    pb[n++] = pb_inc(0x0360u, 5u);
    pb[n++] = f_zero; pb[n++] = f_zero; pb[n++] = f_half; pb[n++] = f_one; pb[n++] = f_one;
    pb[n++] = pb_imm(0x0674u, 0x3Fu);
    pb[n++] = pb_imm(0x04B3u, 1u);
    pb[n++] = pb_imm(0x04BAu, 1u);
    pb[n++] = pb_imm(0x04C3u, 0x0201u);
    pb[n++] = pb_inc(0x0582u, 2u);
    pb[n++] = 0x10u; pb[n++] = 0u;
    pb[n++] = pb_inc(0x0810u, 2u);
    pb[n++] = 0x11u; pb[n++] = 0x0000u;
    pb[n++] = pb_inc(0x0850u, 2u);
    pb[n++] = 0x51u; pb[n++] = 0x1000u;

    /* Quad 1: Far Green */
    pb[n++] = pb_inc(0x08E0u, 3u); pb[n++] = 256u; pb[n++] = 0x10u; pb[n++] = 0x3000u;
    pb[n++] = pb_imm(0x0924u, (1u << 4) | 1u);
    pb[n++] = pb_inc(0x0700u, 4u); pb[n++] = (1u << 12) | 16u; pb[n++] = 0x10u; pb[n++] = 0x2000u; pb[n++] = 0u;
    pb[n++] = pb_inc(0x07C0u, 2u); pb[n++] = 0x10u; pb[n++] = 0x2000u + 64u - 1u;
    pb[n++] = pb_imm(0x0586u, 4u);
    pb[n++] = pb_inc(0x05F2u, 7u); pb[n++] = 0x10u; pb[n++] = 0x2400u; pb[n++] = 0u; pb[n++] = 12u; pb[n++] = 1u; pb[n++] = 0u; pb[n++] = 6u;
    pb[n++] = pb_imm(0x0585u, 0u);

    /* Quad 2: Near Red */
    pb[n++] = pb_inc(0x08E0u, 3u); pb[n++] = 256u; pb[n++] = 0x10u; pb[n++] = 0x3100u;
    pb[n++] = pb_imm(0x0924u, (1u << 4) | 1u);
    pb[n++] = pb_inc(0x0700u, 4u); pb[n++] = (1u << 12) | 16u; pb[n++] = 0x10u; pb[n++] = 0x2100u; pb[n++] = 0u;
    pb[n++] = pb_inc(0x07C0u, 2u); pb[n++] = 0x10u; pb[n++] = 0x2100u + 64u - 1u;
    pb[n++] = pb_imm(0x0586u, 4u);
    pb[n++] = pb_inc(0x05F2u, 7u); pb[n++] = 0x10u; pb[n++] = 0x2400u; pb[n++] = 0u; pb[n++] = 12u; pb[n++] = 1u; pb[n++] = 0u; pb[n++] = 6u;
    pb[n++] = pb_imm(0x0585u, 0u);

    /* Quad 3: Behind Yellow (rejected by depth test) */
    pb[n++] = pb_inc(0x08E0u, 3u); pb[n++] = 256u; pb[n++] = 0x10u; pb[n++] = 0x3200u;
    pb[n++] = pb_imm(0x0924u, (1u << 4) | 1u);
    pb[n++] = pb_inc(0x0700u, 4u); pb[n++] = (1u << 12) | 16u; pb[n++] = 0x10u; pb[n++] = 0x2200u; pb[n++] = 0u;
    pb[n++] = pb_inc(0x07C0u, 2u); pb[n++] = 0x10u; pb[n++] = 0x2200u + 64u - 1u;
    pb[n++] = pb_imm(0x0586u, 4u);
    pb[n++] = pb_inc(0x05F2u, 7u); pb[n++] = 0x10u; pb[n++] = 0x2400u; pb[n++] = 0u; pb[n++] = 12u; pb[n++] = 1u; pb[n++] = 0u; pb[n++] = 6u;
    pb[n++] = pb_imm(0x0585u, 0u);

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 12u; tls[4] = 0x49434653u; tls[6] = 1u;
    volatile u64 *args = (volatile u64 *)&tls[8];
    args[0] = heap + 0x4000ULL;
    args[1] = (u64)(n * 4u);
    if (svc_send_sync(nvdrv_h) != 0 || tls[4] != 0x4F434653u) return 4;
    if ((int)tls[8] != 0) return 5;

    volatile u8 *rt = (volatile u8 *)(heap + 0x10000ULL);
    u32 bg_off = (2u * 64u + 2u) * 4u;
    u32 far_off = (32u * 64u + 14u) * 4u;
    u32 near_off = (32u * 64u + 32u) * 4u;
    if (abs_diff(rt[bg_off + 0], 0) > 3 || abs_diff(rt[bg_off + 1], 0) > 3 ||
        abs_diff(rt[bg_off + 2], 128) > 3 || abs_diff(rt[bg_off + 3], 255) > 3) {
        return 6;
    }
    if (abs_diff(rt[far_off + 0], 0) > 3 || abs_diff(rt[far_off + 1], 255) > 3 ||
        abs_diff(rt[far_off + 2], 0) > 3 || abs_diff(rt[far_off + 3], 255) > 3) {
        return 7;
    }
    if (abs_diff(rt[near_off + 0], 255) > 3 || abs_diff(rt[near_off + 1], 0) > 3 ||
        abs_diff(rt[near_off + 2], 0) > 3 || abs_diff(rt[near_off + 3], 255) > 3) {
        return 8;
    }
    return 91;
}
"""
        self.assertEqual(self._run_aarch64_nro(src), 91)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    @requires_gpu
    def test_guest_nro_nvdrv_texture_blend_cull_e2e(self):
        src = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

static inline u64 svc_connect_port(const char *name, u32 *out_handle) {
    register u64 x0 __asm__("x0") = (u64)name;
    register u64 x1 __asm__("x1");
    __asm__ volatile("svc #0x1F" : "+r"(x0), "=r"(x1) : : "memory");
    *out_handle = (u32)x1;
    return x0;
}

static inline u64 svc_send_sync(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

static inline u32 pb_inc(u32 method, u32 count) {
    return (1u << 29) | ((count & 0x1FFFu) << 16) | (method & 0x1FFFu);
}

static inline u32 pb_imm(u32 method, u32 val) {
    return (4u << 29) | ((val & 0x1FFFu) << 16) | (method & 0x1FFFu);
}

static inline int abs_diff(int a, int b) {
    return a > b ? (a - b) : (b - a);
}

static void write_tex_vert(volatile u32 *dst, u32 px, u32 py, u32 u, u32 v, u32 one) {
    dst[0] = px; dst[1] = py; dst[2] = 0u; dst[3] = one;
    dst[4] = u;  dst[5] = v;  dst[6] = 0u; dst[7] = 0u;
}

__attribute__((section(".text.start")))
int _start(void) {
    volatile u32 *tls = (volatile u32 *)0x6FFE0000ULL;
    u64 heap = 0x1000000000ULL;

    u32 sm_h = 0;
    if (svc_connect_port("sm:", &sm_h) != 0 || sm_h == 0) return 1;

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 1u;
    tls[8] = 0x7264766Eu; tls[9] = 0x00000076u;
    if (svc_send_sync(sm_h) != 0 || tls[4] != 0x4F434653u) return 2;
    u32 nvdrv_h = tls[3];
    if (nvdrv_h == 0) return 3;

    volatile u32 *zptr = (volatile u32 *)heap;
    for (u32 i = 0; i < 0x1800u; i++) zptr[i] = 0u;

    /* VertexB SPH + pass pos + uv at heap + 0x0000 */
    volatile u32 *vs_sph = (volatile u32 *)(heap + 0x0000ULL);
    vs_sph[0] = 0x461u;
    volatile u64 *vs_code = (volatile u64 *)(heap + 0x0050ULL);
    u64 ctrl = 0x001FC000FC0007E0ULL;
    u64 pred = 7ULL << 16;
    u64 regz = 255ULL;
    vs_code[0] = ctrl;
    vs_code[1] = (0xEFD8ULL << 48) | (3ULL << 47) | (regz << 39) | (0x80ULL << 20) | pred | (regz << 8) | 0ULL;
    vs_code[2] = (0xEFD8ULL << 48) | (3ULL << 47) | (regz << 39) | (0x90ULL << 20) | pred | (regz << 8) | 4ULL;
    vs_code[3] = (0xEFF0ULL << 48) | (3ULL << 47) | (regz << 39) | (0x70ULL << 20) | pred | (regz << 8) | 0ULL;
    vs_code[4] = ctrl;
    vs_code[5] = (0xEFF0ULL << 48) | (3ULL << 47) | (regz << 39) | (0x80ULL << 20) | pred | (regz << 8) | 4ULL;
    vs_code[6] = (0xE300ULL << 48) | pred | 15ULL;

    /* Fragment SPH + TEXS.2D.LZ.F32 at heap + 0x1000 */
    volatile u32 *fs_sph = (volatile u32 *)(heap + 0x1000ULL);
    fs_sph[0] = 0x1461u;
    ((volatile u8 *)(heap + 0x1000ULL))[0x18] = 0xFFu;
    fs_sph[0x48 / 4] = 0xFu;
    volatile u64 *fs_code = (volatile u64 *)(heap + 0x1050ULL);
    fs_code[0] = ctrl;
    fs_code[1] = (0xE0ULL << 56) | (32ULL << 30) | pred | (regz << 8) | 4ULL;
    fs_code[2] = (0xE0ULL << 56) | (33ULL << 30) | pred | (regz << 8) | 5ULL;
    fs_code[3] = (0xD850ULL << 48) | (2ULL << 28) | (5ULL << 20) | pred | (4ULL << 8) | 0ULL;
    fs_code[4] = ctrl;
    fs_code[5] = (0xE300ULL << 48) | pred | 15ULL;

    /* 2x2 RGBA8 texture at heap + 0x5000 */
    volatile u32 *tex = (volatile u32 *)(heap + 0x5000ULL);
    tex[0] = 0xFF0000FFu; /* Red */
    tex[1] = 0xFF00FF00u; /* Green */
    tex[2] = 0xFFFF0000u; /* Blue */
    tex[3] = 0x80FFFFFFu; /* SemiWhite alpha=128 */

    volatile u32 *tic = (volatile u32 *)(heap + 0x4000ULL);
    tic[1] = 0x5000u; tic[2] = 0x10u; tic[3] = 8u; tic[4] = 1u; tic[5] = 1u;
    volatile u32 *tsc = (volatile u32 *)(heap + 0x4100ULL);
    tsc[0] = (2u << 3) | 2u; tsc[1] = (1u << 4) | 1u;

    u32 f_zero = 0x00000000u, f_one = 0x3F800000u, f_neg1 = 0xBF800000u;
    u32 f_075 = 0x3F400000u, f_025 = 0x3E800000u;

    volatile u32 *v0 = (volatile u32 *)(heap + 0x2000ULL);
    write_tex_vert(v0 + 0,  f_neg1, f_neg1, f_zero, f_zero, f_one);
    write_tex_vert(v0 + 8,  f_neg1, f_one,  f_zero, f_one,  f_one);
    write_tex_vert(v0 + 16, f_one,  f_one,  f_one,  f_one,  f_one);
    write_tex_vert(v0 + 24, f_one,  f_neg1, f_one,  f_zero, f_one);

    volatile u32 *v1 = (volatile u32 *)(heap + 0x2100ULL);
    write_tex_vert(v1 + 0,  f_neg1, f_neg1, f_075, f_025, f_one);
    write_tex_vert(v1 + 8,  f_neg1, f_zero, f_075, f_025, f_one);
    write_tex_vert(v1 + 16, f_zero, f_zero, f_075, f_025, f_one);
    write_tex_vert(v1 + 24, f_zero, f_neg1, f_075, f_025, f_one);

    volatile u16 *i_ccw = (volatile u16 *)(heap + 0x2400ULL);
    i_ccw[0] = 0u; i_ccw[1] = 1u; i_ccw[2] = 2u; i_ccw[3] = 0u; i_ccw[4] = 2u; i_ccw[5] = 3u;
    volatile u16 *i_cw = (volatile u16 *)(heap + 0x2420ULL);
    i_cw[0] = 0u; i_cw[1] = 2u; i_cw[2] = 1u; i_cw[3] = 0u; i_cw[4] = 3u; i_cw[5] = 2u;

    volatile u32 *pb = (volatile u32 *)(heap + 0x4400ULL);
    u32 n = 0;
    pb[n++] = pb_inc(0x0200u, 5u);
    pb[n++] = 0x10u; pb[n++] = 0x10000u; pb[n++] = 64u; pb[n++] = 64u; pb[n++] = 0xC7u;
    pb[n++] = pb_inc(0x0360u, 4u);
    pb[n++] = f_zero; pb[n++] = f_zero; pb[n++] = f_zero; pb[n++] = f_one;
    pb[n++] = pb_imm(0x0674u, 0x3Fu);

    pb[n++] = pb_imm(0x04D8u, 1u);
    pb[n++] = pb_imm(0x04CFu, 1u);
    pb[n++] = pb_imm(0x04D0u, 1u);
    pb[n++] = pb_imm(0x04D1u, 0x0302u);
    pb[n++] = pb_imm(0x04D2u, 0x0303u);
    pb[n++] = pb_imm(0x04D3u, 1u);
    pb[n++] = pb_imm(0x04D4u, 0x0302u);
    pb[n++] = pb_imm(0x04D6u, 0x0303u);

    pb[n++] = pb_imm(0x0646u, 1u);
    pb[n++] = pb_imm(0x0647u, 0x0901u);
    pb[n++] = pb_imm(0x0648u, 0x0405u);

    pb[n++] = pb_inc(0x0557u, 3u); pb[n++] = 0x10u; pb[n++] = 0x4100u; pb[n++] = 1u;
    pb[n++] = pb_inc(0x055Du, 3u); pb[n++] = 0x10u; pb[n++] = 0x4000u; pb[n++] = 1u;
    pb[n++] = pb_inc(0x0582u, 2u); pb[n++] = 0x10u; pb[n++] = 0u;
    pb[n++] = pb_inc(0x0810u, 2u); pb[n++] = 0x11u; pb[n++] = 0x0000u;
    pb[n++] = pb_inc(0x0850u, 2u); pb[n++] = 0x51u; pb[n++] = 0x1000u;
    pb[n++] = pb_inc(0x08E0u, 3u); pb[n++] = 256u; pb[n++] = 0x10u; pb[n++] = 0x3000u;
    pb[n++] = pb_imm(0x0924u, 1u);

    pb[n++] = pb_inc(0x0700u, 4u); pb[n++] = (1u << 12) | 32u; pb[n++] = 0x10u; pb[n++] = 0x2000u; pb[n++] = 0u;
    pb[n++] = pb_inc(0x07C0u, 2u); pb[n++] = 0x10u; pb[n++] = 0x2000u + 128u - 1u;
    pb[n++] = pb_imm(0x0586u, 4u);
    pb[n++] = pb_inc(0x05F2u, 7u); pb[n++] = 0x10u; pb[n++] = 0x2400u; pb[n++] = 0u; pb[n++] = 12u; pb[n++] = 1u; pb[n++] = 0u; pb[n++] = 6u;
    pb[n++] = pb_imm(0x0585u, 0u);

    pb[n++] = pb_inc(0x0700u, 4u); pb[n++] = (1u << 12) | 32u; pb[n++] = 0x10u; pb[n++] = 0x2100u; pb[n++] = 0u;
    pb[n++] = pb_inc(0x07C0u, 2u); pb[n++] = 0x10u; pb[n++] = 0x2100u + 128u - 1u;
    pb[n++] = pb_imm(0x0586u, 4u);
    pb[n++] = pb_inc(0x05F2u, 7u); pb[n++] = 0x10u; pb[n++] = 0x2420u; pb[n++] = 0u; pb[n++] = 12u; pb[n++] = 1u; pb[n++] = 0u; pb[n++] = 6u;
    pb[n++] = pb_imm(0x0585u, 0u);

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 12u; tls[4] = 0x49434653u; tls[6] = 1u;
    volatile u64 *args = (volatile u64 *)&tls[8];
    args[0] = heap + 0x4400ULL;
    args[1] = (u64)(n * 4u);
    if (svc_send_sync(nvdrv_h) != 0 || tls[4] != 0x4F434653u) return 4;
    if ((int)tls[8] != 0) return 5;

    volatile u8 *rt = (volatile u8 *)(heap + 0x10000ULL);
    u32 tl = (16u * 64u + 16u) * 4u;
    u32 tr = (16u * 64u + 48u) * 4u;
    u32 bl = (48u * 64u + 16u) * 4u;
    u32 br = (48u * 64u + 48u) * 4u;
    if (abs_diff(rt[tl + 0], 255) > 3 || abs_diff(rt[tl + 1], 0) > 3 || abs_diff(rt[tl + 2], 0) > 3) return 6;
    if (abs_diff(rt[tr + 0], 0) > 3 || abs_diff(rt[tr + 1], 255) > 3 || abs_diff(rt[tr + 2], 0) > 3) return 7;
    if (abs_diff(rt[bl + 0], 0) > 3 || abs_diff(rt[bl + 1], 0) > 3 || abs_diff(rt[bl + 2], 255) > 3) return 8;
    if (abs_diff(rt[br + 0], 128) > 4 || abs_diff(rt[br + 1], 128) > 4 || abs_diff(rt[br + 2], 128) > 4) return 9;
    return 97;
}
"""
        self.assertEqual(self._run_aarch64_nro(src), 97)

    @unittest.skipIf(sys.platform == "win32", "Linux/Steam Deck E2E only")
    def test_guest_nro_windowed_3d_gamepad_audio_e2e(self):
        src = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

static inline u64 svc_connect_port(const char *name, u32 *out_handle) {
    register u64 x0 __asm__("x0") = (u64)name;
    register u64 x1 __asm__("x1");
    __asm__ volatile("svc #0x1F" : "+r"(x0), "=r"(x1) : : "memory");
    *out_handle = (u32)x1;
    return x0;
}

static inline u64 svc_send_sync(u32 handle) {
    register u64 x0 __asm__("x0") = (u64)handle;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

static inline u32 pb_inc(u32 method, u32 count) {
    return (1u << 29) | ((count & 0x1FFFu) << 16) | (method & 0x1FFFu);
}

static inline u32 pb_imm(u32 method, u32 val) {
    return (4u << 29) | ((val & 0x1FFFu) << 16) | (method & 0x1FFFu);
}

static u32 sm_get_service(volatile u32 *tls, u32 sm_h, const char name[8]) {
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 1u;
    volatile char *dst = (volatile char *)&tls[8];
    for (int i = 0; i < 8; i++) dst[i] = name[i];
    if (svc_send_sync(sm_h) != 0 || tls[4] != 0x4F434653u) return 0;
    return tls[3];
}

static u32 float_bits(float f) {
    union { float f; u32 u; } v;
    v.f = f;
    return v.u;
}

__attribute__((section(".text.start")))
int _start(void) {
    volatile u32 *tls = (volatile u32 *)0x6FFE0000ULL;
    u64 heap = 0x1000000000ULL;

    u32 sm_h = 0;
    if (svc_connect_port("sm:", &sm_h) != 0 || sm_h == 0) return 1;

    const char s_nvdrv[8] = {'n','v','d','r','v',0,0,0};
    const char s_vi[8] = {'v','i',':','u',0,0,0,0};
    const char s_hid[8] = {'h','i','d',0,0,0,0,0};
    const char s_aud[8] = {'a','u','d','o','u','t',':','u'};

    u32 nvdrv_h = sm_get_service(tls, sm_h, s_nvdrv);
    u32 vi_h = sm_get_service(tls, sm_h, s_vi);
    u32 hid_h = sm_get_service(tls, sm_h, s_hid);
    u32 aud_h = sm_get_service(tls, sm_h, s_aud);
    if (!nvdrv_h || !vi_h || !hid_h || !aud_h) return 2;

    /* vi:u -> OpenDisplay; hid -> GetSharedMemory; audout:u -> OpenAudioOut */
    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 0u;
    if (svc_send_sync(vi_h) != 0 || tls[3] == 0) return 3;
    u32 vi_disp = tls[3];

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 0u;
    if (svc_send_sync(hid_h) != 0 || tls[3] == 0) return 4;

    for (int i = 0; i < 16; i++) tls[i] = 0;
    tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 1u;
    if (svc_send_sync(aud_h) != 0 || tls[3] == 0) return 5;
    u32 aud_dev = tls[3];

    volatile u32 *zptr = (volatile u32 *)heap;
    for (u32 i = 0; i < 0x1800u; i++) zptr[i] = 0u;

    /* VertexB SPH + pass pos from attr0 + UBO color tint */
    volatile u32 *vs_sph = (volatile u32 *)(heap + 0x0000ULL);
    vs_sph[0] = 0x461u;
    volatile u64 *vs_code = (volatile u64 *)(heap + 0x0050ULL);
    u64 ctrl = 0x001FC000FC0007E0ULL;
    u64 pred = 7ULL << 16;
    u64 regz = 255ULL;
    vs_code[0] = ctrl;
    vs_code[1] = (0xEFD8ULL << 48) | (3ULL << 47) | (regz << 39) | (0x80ULL << 20) | pred | (regz << 8) | 0ULL;
    vs_code[2] = (0xEFF0ULL << 48) | (3ULL << 47) | (regz << 39) | (0x70ULL << 20) | pred | (regz << 8) | 0ULL;
    vs_code[3] = (0xE300ULL << 48) | pred | 15ULL;

    /* Fragment SPH + LDC cbuf0 RGBA */
    volatile u32 *fs_sph = (volatile u32 *)(heap + 0x1000ULL);
    fs_sph[0] = 0x1461u;
    fs_sph[0x48 / 4] = 0xFu;
    volatile u64 *fs_code = (volatile u64 *)(heap + 0x1050ULL);
    fs_code[0] = ctrl;
    fs_code[1] = (0xEF90ULL << 48) | (3ULL << 48) | (0x0000ULL << 20) | pred | (regz << 8) | 0ULL;
    fs_code[2] = (0xE300ULL << 48) | pred | 15ULL;

    /* Triangle vertices (normalized coords) at heap + 0x2000 */
    volatile u32 *verts = (volatile u32 *)(heap + 0x2000ULL);
    verts[0] = float_bits(-0.6f); verts[1] = float_bits(-0.6f); verts[2] = 0u; verts[3] = float_bits(1.0f);
    verts[4] = float_bits(0.0f);  verts[5] = float_bits(0.7f);  verts[6] = 0u; verts[7] = float_bits(1.0f);
    verts[8] = float_bits(0.6f);  verts[9] = float_bits(-0.6f); verts[10] = 0u; verts[11] = float_bits(1.0f);

    /* Short PCM16 stereo chime (240 frames) at heap + 0x6000 */
    volatile short *pcm = (volatile short *)(heap + 0x6000ULL);
    for (u32 i = 0; i < 240u; i++) {
        short s = (short)((i & 8u) ? 400 : -400);
        pcm[i * 2u] = s;
        pcm[i * 2u + 1u] = s;
    }

    for (u32 frame = 0; frame < 12u; frame++) {
        volatile u32 *ubo = (volatile u32 *)(heap + 0x3000ULL);
        ubo[0] = float_bits(0.15f + 0.06f * (float)frame);
        ubo[1] = float_bits(0.9f - 0.05f * (float)frame);
        ubo[2] = float_bits(0.25f + 0.04f * (float)frame);
        ubo[3] = float_bits(1.0f);

        volatile u32 *pb = (volatile u32 *)(heap + 0x4400ULL);
        u32 n = 0;
        pb[n++] = pb_inc(0x0200u, 5u);
        pb[n++] = 0x10u; pb[n++] = 0x10000u; pb[n++] = 320u; pb[n++] = 200u; pb[n++] = 0xC7u;
        pb[n++] = pb_inc(0x0360u, 4u);
        pb[n++] = float_bits(0.05f); pb[n++] = float_bits(0.07f); pb[n++] = float_bits(0.12f); pb[n++] = float_bits(1.0f);
        pb[n++] = pb_imm(0x0674u, 0x3Fu);
        pb[n++] = pb_inc(0x0582u, 2u); pb[n++] = 0x10u; pb[n++] = 0u;
        pb[n++] = pb_inc(0x0810u, 2u); pb[n++] = 0x11u; pb[n++] = 0x0000u;
        pb[n++] = pb_inc(0x0850u, 2u); pb[n++] = 0x51u; pb[n++] = 0x1000u;
        pb[n++] = pb_inc(0x08E0u, 3u); pb[n++] = 256u; pb[n++] = 0x10u; pb[n++] = 0x3000u;
        pb[n++] = pb_imm(0x0924u, 1u);
        pb[n++] = pb_inc(0x0700u, 4u); pb[n++] = (1u << 12) | 16u; pb[n++] = 0x10u; pb[n++] = 0x2000u; pb[n++] = 0u;
        pb[n++] = pb_inc(0x07C0u, 2u); pb[n++] = 0x10u; pb[n++] = 0x2000u + 48u - 1u;
        pb[n++] = pb_imm(0x0586u, 4u);
        pb[n++] = pb_inc(0x035Du, 2u); pb[n++] = 0u; pb[n++] = 3u;
        pb[n++] = pb_imm(0x0585u, 0u);

        for (int i = 0; i < 16; i++) tls[i] = 0;
        tls[0] = 4u; tls[1] = 12u; tls[4] = 0x49434653u; tls[6] = 1u;
        volatile u64 *args = (volatile u64 *)&tls[8];
        args[0] = heap + 0x4400ULL;
        args[1] = (u64)(n * 4u);
        if (svc_send_sync(nvdrv_h) != 0 || (int)tls[8] != 0) return 6;

        /* Submit short chime audio + present to live windowed Vulkan swapchain */
        for (int i = 0; i < 16; i++) tls[i] = 0;
        tls[0] = 4u; tls[1] = 10u; tls[4] = 0x49434653u; tls[6] = 3u;
        args[0] = (u64)pcm;
        args[1] = 240ULL;
        if (svc_send_sync(aud_dev) != 0) return 7;

        for (int i = 0; i < 16; i++) tls[i] = 0;
        tls[0] = 4u; tls[1] = 8u; tls[4] = 0x49434653u; tls[6] = 2031u;
        if (svc_send_sync(vi_disp) != 0) return 8;

        /* Read HidSharedMemory npad[0] sampling counter (valid mapped SHMEM check) */
        volatile u64 *shmem_npad0 = (volatile u64 *)(0x50000000ULL + 0x9A00ULL + 0x28ULL + 0x10ULL);
        (void)shmem_npad0[0];
    }
    return 0;
}
"""
        self.assertEqual(self._run_aarch64_nro(src, extra_args=("--windowed",)), 0)


if __name__ == "__main__":
    unittest.main()
