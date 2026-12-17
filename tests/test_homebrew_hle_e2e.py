# SPDX-License-Identifier: MIT
import asyncio
import os
import re
import sys
import tempfile
import unittest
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
    __asm__ volatile("svc #0x15" : "+r"(x0) : "r"(x1), "r"(x2) : "memory");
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

    def _run_aarch64_nro(self, src: str) -> int:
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

    /* Verify timed condvar wait returns 0xEA01 while re-acquiring the mutex. */
    mtx_lock(&STATE->mtx, main_tid);
    u64 to_res = svc_wait_cv(&STATE->mtx, &STATE->cv, main_tid, 5000000LL);
    if (to_res != 0xEA01ULL) return 2;
    if ((__atomic_load_n((u32 *)&STATE->mtx, __ATOMIC_SEQ_CST) & ~0x40000000u) != main_tid) return 3;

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


if __name__ == "__main__":
    unittest.main()
