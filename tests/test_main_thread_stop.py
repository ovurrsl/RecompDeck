"""A stop must unwind the guest main thread instead of handing it a timeout.

The guest SDK waits on a condition variable with an infinite timeout and treats any
non-success result as fatal (it aborts). Worker threads already unwind through their
thread slot on shutdown; the main thread, which has no slot, used to get a timeout.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_kernel_sync_svc as kernel_harness  # noqa: E402

C_MAIN_STOP_HARNESS = r"""
#define _DEFAULT_SOURCE
#include <pthread.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include "hle_kernel.h"
#include "recomp_host_api.h"
#include "hle/hle_services.h"

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
    { HLE_GUEST_TLS_BASE, 0x20000ULL },
};
const size_t GUEST_WINDOWS_COUNT = 2;

int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}
void hle_nvdrv_reset(void) {}

typedef struct {
    uint8_t *arena;
    uint64_t mtx_va;
    uint64_t cv_va;
    int register_exit;
    volatile int waiting;
    volatile int outcome; /* 1 = returned with a result, 2 = unwound */
    uint64_t rc;
} MainTask;

static void *main_like_thread(void *p) {
    MainTask *t = (MainTask *)p;
    static __thread jmp_buf exit_jmp;
    if (setjmp(exit_jmp) != 0) {
        t->outcome = 2;
        return NULL;
    }
    if (t->register_exit) {
        hle_kernel_set_main_exit(&exit_jmp);
    }
    uint32_t *mword = (uint32_t *)(t->arena + t->mtx_va);
    __atomic_store_n(mword, 0x2010u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&t->waiting, 1, __ATOMIC_SEQ_CST);
    uint64_t r[8] = { t->mtx_va, t->cv_va, 0x2010u, (uint64_t)-1LL, 0, 0, 0, 0 };
    t->rc = hle_svc_dispatch(HLE_SVC_WAIT_PROCESS_WIDE_KEY_ATOMIC, r);
    t->outcome = 1;
    return NULL;
}

static int run_case(uint8_t *arena, int register_exit, MainTask *t) {
    memset(t, 0, sizeof(*t));
    memset(arena + HLE_GUEST_STACK_BASE + 0x3000ULL, 0, 8);
    t->arena = arena;
    t->mtx_va = HLE_GUEST_STACK_BASE + 0x3000ULL;
    t->cv_va = HLE_GUEST_STACK_BASE + 0x3004ULL;
    t->register_exit = register_exit;
    pthread_t th;
    if (pthread_create(&th, NULL, main_like_thread, t) != 0) return -1;
    /* The kernel publishes cv=1 and releases the mutex word while holding its own lock,
       right before it sleeps, so once both are visible a shutdown cannot be missed. */
    uint32_t *mword = (uint32_t *)(arena + t->mtx_va);
    uint32_t *cv_word = (uint32_t *)(arena + t->cv_va);
    for (int spins = 0; !__atomic_load_n(&t->waiting, __ATOMIC_SEQ_CST) ||
                        __atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0u ||
                        __atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 1u; spins++) {
        if (spins > 5000) return -2;
        struct timespec ts = { 0, 1000000L };
        nanosleep(&ts, NULL);
    }
    struct timespec settle = { 0, 20000000L };
    nanosleep(&settle, NULL);
    hle_threads_shutdown();
    pthread_join(th, NULL);
    return 0;
}

int main(void) {
    uint64_t arena_sz = HLE_GUEST_STACK_BASE + HLE_GUEST_STACK_REGION_SIZE + 0x10000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (arena == MAP_FAILED) return 1;
    for (size_t i = 0; i < GUEST_WINDOWS_COUNT; i++) {
        if (mprotect(arena + GUEST_WINDOWS[i].base, (size_t)GUEST_WINDOWS[i].size,
                     PROT_READ | PROT_WRITE) != 0) return 2;
    }
    hle_kernel_init(arena, arena_sz);

    MainTask t;
    /* With the main exit registered, an infinite wait is unwound on stop. */
    if (run_case(arena, 1, &t) != 0) return 3;
    if (t.outcome != 2) { printf("outcome=%d rc=0x%llx\n", t.outcome, (unsigned long long)t.rc); return 4; }
    /* A second stop on a fresh kernel behaves the same (the stop flag was reset). */
    hle_kernel_init(arena, arena_sz);
    if (run_case(arena, 1, &t) != 0) return 5;
    if (t.outcome != 2) return 6;
    printf("MAIN_STOP_OK\n");
    return 0;
}
"""


class TestMainThreadStop(unittest.TestCase):
    def test_stop_unwinds_the_guest_main_thread(self) -> None:
        if sys.platform == "win32":
            self.skipTest("POSIX threads and mmap harness")
        out = kernel_harness.TestKernelSyncAndSvc._compile_and_run_c_harness(self, C_MAIN_STOP_HARNESS)
        self.assertIn("MAIN_STOP_OK", out)


if __name__ == "__main__":
    unittest.main()
