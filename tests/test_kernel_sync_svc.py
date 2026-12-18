# SPDX-License-Identifier: MIT
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER_DIR = ROOT / "native_runner"

OWNED_HLE_SRCS = [
    str(RUNNER_DIR / "src" / "hle_kernel.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_mem.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_am.c"),
    str(RUNNER_DIR / "src" / "hle" / "hle_svc_sys.c"),
]

WIN_SHIM_H = r"""
#ifndef TEST_WIN_POSIX_SHIM_H
#define TEST_WIN_POSIX_SHIM_H

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

#define __attribute__(x)
#define __thread __declspec(thread)

#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif

static inline int clock_gettime(int clk_id, struct timespec *tp) {
    (void)clk_id;
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    tp->tv_sec = (time_t)(cnt.QuadPart / freq.QuadPart);
    tp->tv_nsec = (long)(((cnt.QuadPart % freq.QuadPart) * 1000000000LL) / freq.QuadPart);
    return 0;
}

static inline struct tm *gmtime_r(const time_t *timep, struct tm *result) {
    return (gmtime_s(result, timep) == 0) ? result : NULL;
}

static inline int32_t win_atom_load_i32(const volatile int32_t *p) {
    return (int32_t)_InterlockedOr((volatile long *)p, 0);
}
static inline uint32_t win_atom_load_u32(const volatile uint32_t *p) {
    return (uint32_t)_InterlockedOr((volatile long *)p, 0);
}
static inline int win_atom_load_i(const volatile int *p) {
    return (int)_InterlockedOr((volatile long *)p, 0);
}
static inline uint64_t win_atom_load_u64(const volatile uint64_t *p) {
    return (uint64_t)_InterlockedOr64((volatile __int64 *)p, 0);
}

#define __atomic_load_n(ptr, memorder) \
    ((void)(memorder), _Generic((ptr), \
        int32_t *: win_atom_load_i32, \
        volatile int32_t *: win_atom_load_i32, \
        uint32_t *: win_atom_load_u32, \
        volatile uint32_t *: win_atom_load_u32, \
        uint64_t *: win_atom_load_u64, \
        const uint64_t *: win_atom_load_u64, \
        volatile uint64_t *: win_atom_load_u64, \
        const volatile uint64_t *: win_atom_load_u64, \
        default: win_atom_load_i)((ptr)))

static inline void win_atom_store_i32(volatile int32_t *p, int32_t v) {
    (void)_InterlockedExchange((volatile long *)p, (long)v);
}
static inline void win_atom_store_u32(volatile uint32_t *p, uint32_t v) {
    (void)_InterlockedExchange((volatile long *)p, (long)v);
}
static inline void win_atom_store_u64(volatile uint64_t *p, uint64_t v) {
    (void)_InterlockedExchange64((volatile __int64 *)p, (__int64)v);
}

#define __atomic_store_n(ptr, val, memorder) \
    do { (void)(memorder); _Generic((ptr), \
        int32_t *: win_atom_store_i32, \
        volatile int32_t *: win_atom_store_i32, \
        uint32_t *: win_atom_store_u32, \
        volatile uint32_t *: win_atom_store_u32, \
        uint64_t *: win_atom_store_u64, \
        volatile uint64_t *: win_atom_store_u64)((ptr), (val)); } while (0)

static inline int win_atom_cas_i32(volatile int32_t *p, int32_t *exp, int32_t des) {
    int32_t old = *exp;
    int32_t prev = (int32_t)_InterlockedCompareExchange((volatile long *)p, (long)des, (long)old);
    if (prev == old) return 1;
    *exp = prev;
    return 0;
}
static inline int win_atom_cas_u32(volatile uint32_t *p, uint32_t *exp, uint32_t des) {
    uint32_t old = *exp;
    uint32_t prev = (uint32_t)_InterlockedCompareExchange((volatile long *)p, (long)des, (long)old);
    if (prev == old) return 1;
    *exp = prev;
    return 0;
}

#define __atomic_compare_exchange_n(ptr, exp, des, weak, sm, fm) \
    ((void)(weak), (void)(sm), (void)(fm), _Generic((ptr), \
        int32_t *: win_atom_cas_i32, \
        volatile int32_t *: win_atom_cas_i32, \
        default: win_atom_cas_u32)((ptr), (exp), (des)))

static inline uint64_t win_atom_add_u64(volatile uint64_t *p, uint64_t v) {
    return (uint64_t)_InterlockedExchangeAdd64((volatile __int64 *)p, (__int64)v) + v;
}
#define __atomic_add_fetch(ptr, val, memorder) \
    ((void)(memorder), win_atom_add_u64((volatile uint64_t *)(ptr), (uint64_t)(val)))

static inline int32_t win_atom_xchg_i32(volatile int32_t *p, int32_t v) {
    return (int32_t)_InterlockedExchange((volatile long *)p, (long)v);
}
static inline uint32_t win_atom_xchg_u32(volatile uint32_t *p, uint32_t v) {
    return (uint32_t)_InterlockedExchange((volatile long *)p, (long)v);
}
static inline uint64_t win_atom_xchg_u64(volatile uint64_t *p, uint64_t v) {
    return (uint64_t)_InterlockedExchange64((volatile __int64 *)p, (__int64)v);
}
#define __atomic_exchange_n(ptr, val, memorder) \
    ((void)(memorder), _Generic((ptr), \
        int32_t *: win_atom_xchg_i32, \
        volatile int32_t *: win_atom_xchg_i32, \
        uint32_t *: win_atom_xchg_u32, \
        volatile uint32_t *: win_atom_xchg_u32, \
        uint64_t *: win_atom_xchg_u64, \
        volatile uint64_t *: win_atom_xchg_u64)((ptr), (val)))

#define __atomic_thread_fence(memorder) do { (void)(memorder); MemoryBarrier(); } while (0)

#ifndef __ATOMIC_RELAXED
#define __ATOMIC_RELAXED 0
#define __ATOMIC_ACQUIRE 2
#define __ATOMIC_RELEASE 3
#define __ATOMIC_ACQ_REL 4
#define __ATOMIC_SEQ_CST 5
#endif

#endif
"""

WIN_PTHREAD_H = r"""
#ifndef TEST_WIN_PTHREAD_H
#define TEST_WIN_PTHREAD_H

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>

#ifndef ETIMEDOUT
#define ETIMEDOUT 138
#endif

typedef uintptr_t pthread_t;

typedef SRWLOCK pthread_mutex_t;
typedef CONDITION_VARIABLE pthread_cond_t;
typedef int pthread_condattr_t;
typedef INIT_ONCE pthread_once_t;

#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
#define PTHREAD_ONCE_INIT INIT_ONCE_STATIC_INIT

typedef struct {
    void *(*fn)(void *);
    void *arg;
} WinPthreadStart;

static DWORD WINAPI win_pthread_tramp(LPVOID lp) {
    WinPthreadStart *s = (WinPthreadStart *)lp;
    void *(*fn)(void *) = s->fn;
    void *arg = s->arg;
    free(s);
    (void)fn(arg);
    return 0;
}

static inline int pthread_create(pthread_t *t, const void *attr, void *(*fn)(void *), void *arg) {
    (void)attr;
    WinPthreadStart *s = (WinPthreadStart *)malloc(sizeof(*s));
    if (!s) return -1;
    s->fn = fn;
    s->arg = arg;
    DWORD tid = 0;
    HANDLE h = CreateThread(NULL, 0, win_pthread_tramp, s, 0, &tid);
    if (!h) { free(s); return -1; }
    *t = (pthread_t)h;
    return 0;
}

static inline int pthread_join(pthread_t t, void **ret) {
    (void)ret;
    if (t) {
        WaitForSingleObject((HANDLE)t, INFINITE);
        CloseHandle((HANDLE)t);
    }
    return 0;
}

static inline pthread_t pthread_self(void) {
    return (pthread_t)GetCurrentThread();
}

static inline int pthread_equal(pthread_t a, pthread_t b) {
    if (a == b) return 1;
    if (!a || !b) return 0;
    return GetThreadId((HANDLE)a) == GetThreadId((HANDLE)b);
}

static inline int pthread_mutex_lock(pthread_mutex_t *m) {
    AcquireSRWLockExclusive(m);
    return 0;
}

static inline int pthread_mutex_unlock(pthread_mutex_t *m) {
    ReleaseSRWLockExclusive(m);
    return 0;
}

static inline int pthread_condattr_init(pthread_condattr_t *a) { *a = 0; return 0; }
static inline int pthread_condattr_setclock(pthread_condattr_t *a, int c) { (void)a; (void)c; return 0; }
static inline int pthread_condattr_destroy(pthread_condattr_t *a) { (void)a; return 0; }
static inline int pthread_cond_init(pthread_cond_t *c, const pthread_condattr_t *a) {
    (void)a;
    InitializeConditionVariable(c);
    return 0;
}

static inline int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m) {
    return SleepConditionVariableSRW(c, m, INFINITE, 0) ? 0 : -1;
}

static inline int pthread_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m, const struct timespec *abs_ts) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    int64_t diff_ns = ((int64_t)abs_ts->tv_sec - (int64_t)now.tv_sec) * 1000000000LL +
                      ((int64_t)abs_ts->tv_nsec - (int64_t)now.tv_nsec);
    DWORD ms = 0;
    if (diff_ns > 0) {
        ms = (DWORD)((diff_ns + 999999LL) / 1000000LL);
        if (ms == 0) ms = 1;
    }
    if (!SleepConditionVariableSRW(c, m, ms, 0)) {
        if (GetLastError() == ERROR_TIMEOUT) return ETIMEDOUT;
        return -1;
    }
    return 0;
}

static inline int pthread_cond_broadcast(pthread_cond_t *c) {
    WakeAllConditionVariable(c);
    return 0;
}

static BOOL CALLBACK win_once_cb(PINIT_ONCE o, PVOID p, PVOID *ctx) {
    (void)o; (void)ctx;
    void (*fn)(void) = (void (*)(void))p;
    fn();
    return TRUE;
}

static inline int pthread_once(pthread_once_t *o, void (*fn)(void)) {
    InitOnceExecuteOnce(o, win_once_cb, (PVOID)fn, NULL);
    return 0;
}

#endif
"""

WIN_MMAN_H = r"""
#ifndef TEST_WIN_SYS_MMAN_H
#define TEST_WIN_SYS_MMAN_H

#include <stddef.h>
#include <stdint.h>

#define PROT_NONE   0
#define PROT_READ   1
#define PROT_WRITE  2
#define MAP_PRIVATE   0x02
#define MAP_ANONYMOUS 0x20
#define MAP_NORESERVE 0x4000
#define MAP_FAILED  ((void *)(-1))

static inline void *mmap(void *addr, size_t length, int prot, int flags, int fd, long offset) {
    (void)addr; (void)flags; (void)fd; (void)offset;
    DWORD alloc_type = (prot == PROT_NONE) ? MEM_RESERVE : (MEM_RESERVE | MEM_COMMIT);
    DWORD win_prot = (prot == PROT_NONE) ? PAGE_NOACCESS : PAGE_READWRITE;
    void *p = VirtualAlloc(NULL, length, alloc_type, win_prot);
    return p ? p : MAP_FAILED;
}

static inline int mprotect(void *addr, size_t len, int prot) {
    DWORD old_prot = 0;
    if (prot == PROT_NONE) {
        return VirtualProtect(addr, len, PAGE_NOACCESS, &old_prot) ? 0 : -1;
    }
    return VirtualAlloc(addr, len, MEM_COMMIT, PAGE_READWRITE) ? 0 : -1;
}

static inline int munmap(void *addr, size_t length) {
    (void)length;
    return VirtualFree(addr, 0, MEM_RELEASE) ? 0 : -1;
}

#endif
"""

WIN_UNISTD_H = r"""
#ifndef TEST_WIN_UNISTD_H
#define TEST_WIN_UNISTD_H
#include <stdlib.h>
#endif
"""

C_HARNESS = r"""
#define _DEFAULT_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"
#include "hle/hle_services.h"

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
};
const size_t GUEST_WINDOWS_COUNT = 1;

/* Stub non-owned service families so only owned files need compiling. */
int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}
void hle_nvdrv_reset(void) {}

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }

typedef struct {
    uint64_t addr_va;
    uint32_t arb_type;
    int32_t val;
    int64_t timeout;
    volatile int entering;
    uint64_t rc;
} WaitTask;

static void *wait_worker(void *p) {
    WaitTask *t = (WaitTask *)p;
    __atomic_store_n(&t->entering, 1, __ATOMIC_RELEASE);
    uint64_t r[8] = { t->addr_va, (uint64_t)t->arb_type, (uint64_t)(uint32_t)t->val, (uint64_t)t->timeout };
    t->rc = hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r);
    return NULL;
}

static void sleep_ms(uint64_t ms) {
    uint64_t r[8] = { ms * 1000000ULL };
    (void)hle_svc_dispatch(HLE_SVC_SLEEP_THREAD, r);
}

static void wait_until_entering(WaitTask *t) {
    while (!__atomic_load_n(&t->entering, __ATOMIC_ACQUIRE)) {
        sleep_ms(1);
    }
    sleep_ms(15);
}

int main(void) {
    uint64_t arena_sz = HLE_GUEST_STACK_BASE + HLE_GUEST_STACK_REGION_SIZE + 0x10000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (arena == MAP_FAILED) return 1;
    if (mprotect(arena + HLE_GUEST_STACK_BASE, (size_t)HLE_GUEST_STACK_REGION_SIZE,
                 PROT_READ | PROT_WRITE) != 0) return 2;

    hle_kernel_init(arena, arena_sz);

    uint64_t r[8];
    uint64_t arb_va = HLE_GUEST_STACK_BASE + 0x2000ULL;
    int32_t *arb_p = (int32_t *)(arena + arb_va);

    /* 1. SVC 0x34 validation & immediate checks */
    *arb_p = 10;
    memset(r, 0, sizeof(r)); r[0] = arb_va + 2ULL; r[1] = 0ULL; r[2] = 0ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xE601ULL) return 3;
    memset(r, 0, sizeof(r)); r[0] = 0x12340000ULL; r[1] = 0ULL; r[2] = 0ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xE601ULL) return 4;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 3ULL; r[2] = 0ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xE401ULL) return 5;

    /* WaitIfLessThan: 10 >= 10 -> 0xFA01; 10 < 11 -> timeout 0xEA01 */
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 0ULL; r[2] = 10ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xFA01ULL) return 6;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 0ULL; r[2] = 11ULL; r[3] = 3000000ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xEA01ULL) return 7;

    /* DecrementAndWaitIfLessThan: 10 >= 10 -> 0xFA01 without decrement; 10 < 12 -> dec to 9 & timeout */
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 1ULL; r[2] = 10ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xFA01ULL || *arb_p != 10) return 8;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 1ULL; r[2] = 12ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xEA01ULL || *arb_p != 9) return 9;

    /* WaitIfEqual: 9 != 8 -> 0xFA01; 9 == 9 -> timeout 0xEA01 */
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 2ULL; r[2] = 8ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xFA01ULL) return 10;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 2ULL; r[2] = 9ULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_FOR_ADDRESS, r) != 0xEA01ULL) return 11;

    /* 2. SVC 0x35 SignalToAddress validation + 0-waiter transitions */
    memset(r, 0, sizeof(r)); r[0] = arb_va + 1ULL; r[1] = 0ULL; r[2] = 0ULL; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_TO_ADDRESS, r) != 0xE601ULL) return 12;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 9ULL; r[2] = 0ULL; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_TO_ADDRESS, r) != 0xE401ULL) return 13;

    /* SignalAndIncrementIfEqual: mismatch -> 0xFA01; match -> value + 1 */
    *arb_p = 1;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 1ULL; r[2] = 2ULL; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_TO_ADDRESS, r) != 0xFA01ULL || *arb_p != 1) return 14;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 1ULL; r[2] = 1ULL; r[3] = (uint64_t)-1LL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_TO_ADDRESS, r) != 0ULL || *arb_p != 2) return 15;

    /* SignalAndModifyByWaitingCountIfEqual with 0 waiters: 1 -> 2 */
    *arb_p = 1;
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 2ULL; r[2] = 1ULL; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_TO_ADDRESS, r) != 0ULL || *arb_p != 2) return 16;

    /* 3. Multi-threaded WaitForAddress + SignalAndModifyByWaitingCountIfEqual (2 waiters, count=1) */
    *arb_p = 1;
    WaitTask t1 = { arb_va, 2u, 1, -1LL, 0, 999ULL };
    WaitTask t2 = { arb_va, 2u, 1, -1LL, 0, 999ULL };
    pthread_t p1, p2;
    if (pthread_create(&p1, NULL, wait_worker, &t1) != 0) return 17;
    if (pthread_create(&p2, NULL, wait_worker, &t2) != 0) return 18;
    wait_until_entering(&t1);
    wait_until_entering(&t2);

    /* Wake 1 of 2 -> *arb_p stays 1 */
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 2ULL; r[2] = 1ULL; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_TO_ADDRESS, r) != 0ULL || *arb_p != 1) return 19;
    /* Wake remaining 1 -> *arb_p becomes 0 */
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 2ULL; r[2] = 1ULL; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_TO_ADDRESS, r) != 0ULL || *arb_p != 0) return 20;
    pthread_join(p1, NULL);
    pthread_join(p2, NULL);
    if (t1.rc != 0ULL || t2.rc != 0ULL) return 21;

    /* Broadcast (count = -1) with Signal (type = 0) wakes all without touching *arb_p */
    *arb_p = 7;
    WaitTask t3 = { arb_va, 2u, 7, -1LL, 0, 999ULL };
    WaitTask t4 = { arb_va, 2u, 7, -1LL, 0, 999ULL };
    if (pthread_create(&p1, NULL, wait_worker, &t3) != 0) return 22;
    if (pthread_create(&p2, NULL, wait_worker, &t4) != 0) return 23;
    wait_until_entering(&t3);
    wait_until_entering(&t4);
    memset(r, 0, sizeof(r)); r[0] = arb_va; r[1] = 0ULL; r[2] = 0ULL; r[3] = (uint64_t)-1LL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_TO_ADDRESS, r) != 0ULL || *arb_p != 7) return 24;
    pthread_join(p1, NULL);
    pthread_join(p2, NULL);
    if (t3.rc != 0ULL || t4.rc != 0ULL) return 25;

    /* 4. SVC 0x15 / 0x51 / 0x52 TransferMemory */
    uint64_t tmem_src = HLE_GUEST_STACK_BASE + 0x10000ULL;
    uint64_t tmem_dst = 0x14000000ULL;
    uint64_t tmem_sz = 0x4000ULL;
    put_u32(arena + tmem_src, 0x11223344u);
    memset(r, 0, sizeof(r)); r[1] = tmem_src; r[2] = tmem_sz; r[3] = 3ULL;
    if (hle_svc_dispatch(HLE_SVC_CREATE_TRANSFER_MEMORY, r) != 0ULL) return 26;
    uint32_t th = (uint32_t)r[1];
    memset(r, 0, sizeof(r)); r[0] = th; r[1] = tmem_dst; r[2] = tmem_sz; r[3] = 3ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_TRANSFER_MEMORY, r) != 0ULL) return 27;
    if (get_u32(arena + tmem_dst) != 0x11223344u) return 28;
    put_u32(arena + tmem_dst + 4u, 0xAABBCCDDu);
    memset(r, 0, sizeof(r)); r[0] = th; r[1] = tmem_dst; r[2] = tmem_sz;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_TRANSFER_MEMORY, r) != 0ULL) return 29;
    if (get_u32(arena + tmem_src + 4u) != 0xAABBCCDDu) return 30;
    memset(r, 0, sizeof(r)); r[0] = th;
    (void)hle_svc_dispatch(HLE_SVC_CLOSE_HANDLE, r);

    /* 5. IAudioController cmds 1 & 2 return 1.0f */
    uint8_t tls[256];
    for (uint32_t cmd = 1u; cmd <= 2u; cmd++) {
        memset(tls, 0, sizeof(tls));
        put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
        put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, cmd);
        if (hle_ipc_handle_cmif(HLE_HANDLE_OE_AUDIO_CTRL, tls, sizeof(tls)) != 0) return 31;
        float vol = 0.0f;
        memcpy(&vol, tls + 32, 4);
        if (vol != 1.0f) return 32;
    }

    /* 6. HID SHM map self-copy fix + single Handheld npad[8] active (npad[0] disconnected) */
    uint64_t hid_va = 0x15000000ULL;
    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_HID_SHM; r[1] = hid_va; r[2] = HLE_HID_SHMEM_SIZE; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_SHARED_MEMORY, r) != 0ULL) return 33;
    if (get_u32(arena + hid_va + 0x9A00u) != 0u) return 34;
    if (get_u32(arena + hid_va + 0x9A00u + 8u * 0x5000u) != 2u) return 35;
    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_HID_SHM; r[1] = hid_va; r[2] = HLE_HID_SHMEM_SIZE;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_SHARED_MEMORY, r) != 0ULL) return 36;

    /* 7. mm:u & HLE_HANDLE_STUB_SVC */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 0x11u); put_u32(tls + 4, 2u); memcpy(tls + 8, "mm:u\0\0\0\0", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 37;
    if (get_u32(tls + 12) != HLE_HANDLE_MM) return 38;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 0x11u); put_u32(tls + 4, 2u); memcpy(tls + 8, "foo:bar\0", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 39;
    if (get_u32(tls + 12) != HLE_HANDLE_STUB_SVC) return 40;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 4u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_MM, tls, sizeof(tls)) != 0) return 41;
    if (get_u32(tls + 32) != 1u) return 42;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 7u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_MM, tls, sizeof(tls)) != 0) return 43;
    if (get_u32(tls + 32) != 0u) return 44;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 10u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 1u);
    memcpy(tls + 32, "hid\0\0\0\0\0", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_STUB_SVC, tls, sizeof(tls)) != 0) return 45;
    if (get_u32(tls + 12) != 0u || get_u64(tls + 24) != 0ULL) return 46;

    /* 8. ectx:aw -> HLE_HANDLE_ECTX -> CreateContextRegistrar -> HLE_HANDLE_ECTX_REG */
    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 0x11u); put_u32(tls + 4, 2u); memcpy(tls + 8, "ectx:aw\0", 8);
    if (hle_ipc_handle_cmif(HLE_HANDLE_SM, tls, sizeof(tls)) != 0) return 47;
    if (get_u32(tls + 12) != HLE_HANDLE_ECTX) return 48;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_ECTX, tls, sizeof(tls)) != 0) return 49;
    if (get_u32(tls + 12) != HLE_HANDLE_ECTX_REG || get_u64(tls + 24) != 0ULL) return 50;

    memset(tls, 0, sizeof(tls));
    put_u32(tls + 0, 4u); put_u32(tls + 4, 8u);
    put_u32(tls + 16, 0x49434653u); put_u32(tls + 24, 0u);
    if (hle_ipc_handle_cmif(HLE_HANDLE_ECTX_REG, tls, sizeof(tls)) != 0) return 51;
    if (get_u64(tls + 24) != 0ULL) return 52;

    munmap(arena, (size_t)arena_sz);
    printf("KERNEL_SYNC_SVC_OK\n");
    return 0;
}
"""

C_SYNC_TLS_HARNESS = r"""
#define _DEFAULT_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"
#include "recomp_host_api.h"
#include "hle/hle_services.h"

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
    { HLE_GUEST_TLS_BASE, 0x20000ULL },
};
const size_t GUEST_WINDOWS_COUNT = 2;

/* Stub non-owned service families so only owned files need compiling. */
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
    uint32_t self_tag;
    int64_t timeout;
    uint32_t ready;
    uint64_t rc;
} CvWaitTask;

static void sleep_ms(uint64_t ms) {
    uint64_t r[8] = { ms * 1000000ULL };
    (void)hle_svc_dispatch(HLE_SVC_SLEEP_THREAD, r);
}

static void *cv_wait_worker(void *p) {
    CvWaitTask *t = (CvWaitTask *)p;
    uint32_t *mword = (uint32_t *)(t->arena + t->mtx_va);
    __atomic_store_n(mword, t->self_tag, __ATOMIC_SEQ_CST);
    __atomic_store_n(&t->ready, 1u, __ATOMIC_SEQ_CST);
    uint64_t r[8] = { t->mtx_va, t->cv_va, (uint64_t)t->self_tag, (uint64_t)t->timeout };
    t->rc = hle_svc_dispatch(HLE_SVC_WAIT_PROCESS_WIDE_KEY_ATOMIC, r);
    return NULL;
}

typedef struct {
    uint64_t tls_va;
    uint64_t tpidr_el0;
    uint64_t ctx_va;
    uint32_t tid;
    uint32_t ran;
} WorkerTlsInfo;

static uint8_t *g_arena = NULL;
static WorkerTlsInfo g_worker_info[2];

static uint64_t tls_worker_entry(const void *api_ptr, uint64_t *caller_x, uint64_t sp) {
    (void)sp;
    const RecompHostAPI_v1 *api = (const RecompHostAPI_v1 *)api_ptr;
    size_t idx = (size_t)caller_x[0];
    if (idx >= 2u) return 1ULL;

    uint64_t tls_va = api->get_tpidrro_el0 ? api->get_tpidrro_el0() : 0ULL;
    uint64_t tpidr_el0 = 0ULL;
    uint64_t ctx_va = 0ULL;
    uint32_t tid = 0u;
    memcpy(&tpidr_el0, g_arena + tls_va + 0x1F0u, sizeof(tpidr_el0));
    memcpy(&ctx_va, g_arena + tls_va + 0x1F8u, sizeof(ctx_va));
    memcpy(&tid, g_arena + tls_va + 0x200u + 0x1B0u, sizeof(tid));

    uint64_t canary = 0xAA00ULL + (uint64_t)idx;
    if (tpidr_el0 != 0ULL) {
        memcpy(g_arena + tpidr_el0, &canary, sizeof(canary));
    }

    g_worker_info[idx].tls_va = tls_va;
    g_worker_info[idx].tpidr_el0 = tpidr_el0;
    g_worker_info[idx].ctx_va = ctx_va;
    g_worker_info[idx].tid = tid;
    __atomic_store_n(&g_worker_info[idx].ran, 1u, __ATOMIC_SEQ_CST);
    return 0ULL;
}

static hle_guest_fn_t tls_test_lookup(uint64_t pc) {
    return (pc == 0x7100001000ULL) ? tls_worker_entry : NULL;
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
    g_arena = arena;
    hle_kernel_init(arena, arena_sz);

    uint64_t mtx_va = HLE_GUEST_STACK_BASE + 0x3000ULL;
    uint64_t cv_va = HLE_GUEST_STACK_BASE + 0x3004ULL;
    uint32_t *mword = (uint32_t *)(arena + mtx_va);
    uint32_t *cv_word = (uint32_t *)(arena + cv_va);
    uint64_t r[8];

    /* (a1) *cv_va transitions 0 -> 1 before mutex unlock and 1 -> 0 on SignalProcessWideKey */
    __atomic_store_n(mword, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(cv_word, 0u, __ATOMIC_SEQ_CST);
    CvWaitTask t1 = { arena, mtx_va, cv_va, 0x2010u, -1LL, 0u, 999ULL };
    pthread_t p1;
    if (pthread_create(&p1, NULL, cv_wait_worker, &t1) != 0) return 3;
    while (!__atomic_load_n(&t1.ready, __ATOMIC_SEQ_CST) ||
           __atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0u) {
        sleep_ms(1);
    }
    if (__atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 1u) return 4;
    if (__atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 0u) {
        memset(r, 0, sizeof(r));
        r[0] = cv_va;
        r[1] = 1ULL;
        if (hle_svc_dispatch(HLE_SVC_SIGNAL_PROCESS_WIDE_KEY, r) != 0ULL) return 5;
    }
    if (__atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 0u) return 6;
    pthread_join(p1, NULL);
    if (t1.rc != 0ULL || __atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0x2010u) return 7;

    /* (a2) Two waiters: count=1 leaves *cv_va == 1 until second signal clears it to 0 */
    __atomic_store_n(mword, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(cv_word, 0u, __ATOMIC_SEQ_CST);
    CvWaitTask wA = { arena, mtx_va, cv_va, 0x2011u, -1LL, 0u, 999ULL };
    CvWaitTask wB = { arena, mtx_va, cv_va, 0x2012u, -1LL, 0u, 999ULL };
    pthread_t pA, pB;
    if (pthread_create(&pA, NULL, cv_wait_worker, &wA) != 0) return 8;
    while (!__atomic_load_n(&wA.ready, __ATOMIC_SEQ_CST) ||
           __atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0u) {
        sleep_ms(1);
    }
    if (pthread_create(&pB, NULL, cv_wait_worker, &wB) != 0) return 9;
    while (!__atomic_load_n(&wB.ready, __ATOMIC_SEQ_CST) ||
           __atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0u) {
        sleep_ms(1);
    }
    if (__atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 1u) return 10;

    memset(r, 0, sizeof(r)); r[0] = cv_va; r[1] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_PROCESS_WIDE_KEY, r) != 0ULL) return 11;
    if (__atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 1u) return 12;
    pthread_join(pA, NULL);
    if (wA.rc != 0ULL || __atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0x2011u) return 13;
    __atomic_store_n(mword, 0u, __ATOMIC_SEQ_CST);

    if (__atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 1u) return 14;
    memset(r, 0, sizeof(r)); r[0] = cv_va; r[1] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_PROCESS_WIDE_KEY, r) != 0ULL) return 15;
    if (__atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 0u) return 16;
    pthread_join(pB, NULL);
    if (wB.rc != 0ULL || __atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0x2012u) return 17;

    /* (b) svcWaitProcessWideKeyAtomic timeout==0 and timeout>0 return 0xEA01 with mutex left unlocked */
    __atomic_store_n(mword, 0x103Fu, __ATOMIC_SEQ_CST);
    __atomic_store_n(cv_word, 0u, __ATOMIC_SEQ_CST);
    memset(r, 0, sizeof(r));
    r[0] = mtx_va; r[1] = cv_va; r[2] = 0x103FULL; r[3] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_PROCESS_WIDE_KEY_ATOMIC, r) != 0xEA01ULL || r[0] != 0xEA01ULL) return 18;
    if (__atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0u || __atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 0u) return 19;

    __atomic_store_n(mword, 0x103Fu, __ATOMIC_SEQ_CST);
    memset(r, 0, sizeof(r));
    r[0] = mtx_va; r[1] = cv_va; r[2] = 0x103FULL; r[3] = 3000000ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_PROCESS_WIDE_KEY_ATOMIC, r) != 0xEA01ULL || r[0] != 0xEA01ULL) return 20;
    if (__atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0u || __atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 0u) return 21;

    /* Timed wait alongside another active CV waiter keeps *cv_va == 1 and leaves mutex unlocked */
    CvWaitTask wC = { arena, mtx_va, cv_va, 0x2013u, -1LL, 0u, 999ULL };
    pthread_t pC;
    if (pthread_create(&pC, NULL, cv_wait_worker, &wC) != 0) return 22;
    while (!__atomic_load_n(&wC.ready, __ATOMIC_SEQ_CST) ||
           __atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0u) {
        sleep_ms(1);
    }
    __atomic_store_n(mword, 0x103Fu, __ATOMIC_SEQ_CST);
    memset(r, 0, sizeof(r));
    r[0] = mtx_va; r[1] = cv_va; r[2] = 0x103FULL; r[3] = 2000000ULL;
    if (hle_svc_dispatch(HLE_SVC_WAIT_PROCESS_WIDE_KEY_ATOMIC, r) != 0xEA01ULL) return 23;
    if (__atomic_load_n(mword, __ATOMIC_SEQ_CST) != 0u || __atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 1u) return 24;
    memset(r, 0, sizeof(r)); r[0] = cv_va; r[1] = (uint64_t)-1LL;
    if (hle_svc_dispatch(HLE_SVC_SIGNAL_PROCESS_WIDE_KEY, r) != 0ULL) return 25;
    if (__atomic_load_n(cv_word, __ATOMIC_SEQ_CST) != 0u) return 26;
    pthread_join(pC, NULL);
    if (wC.rc != 0ULL) return 27;

    /* (c) Worker TLS +0x1F0 is non-zero (tls_va + 0x400), 0x800-strided, and disjoint from main */
    uint64_t main_tpidr = HLE_GUEST_TLS_BASE + 0x400ULL;
    uint64_t main_ctx = HLE_GUEST_TLS_BASE + 0x800ULL;
    uint32_t main_tid = 1u;
    uint64_t main_canary = 0x1122334455667788ULL;
    memcpy(arena + HLE_GUEST_TLS_BASE + 0x1F0u, &main_tpidr, sizeof(main_tpidr));
    memcpy(arena + HLE_GUEST_TLS_BASE + 0x1F8u, &main_ctx, sizeof(main_ctx));
    memcpy(arena + HLE_GUEST_TLS_BASE + 0x800u + 0x1B0u, &main_tid, sizeof(main_tid));
    memcpy(arena + main_tpidr, &main_canary, sizeof(main_canary));

    RecompHostAPI_v1 api;
    memset(&api, 0, sizeof(api));
    api.abi_version = RECOMP_HOST_ABI_VERSION_1;
    api.struct_size = sizeof(api);
    api.guest_base = arena;
    api.guest_arena_size = arena_sz;
    api.get_tpidrro_el0 = hle_get_current_tls_va;
    hle_set_thread_runtime(tls_test_lookup, &api);

    memset(g_worker_info, 0, sizeof(g_worker_info));
    uint32_t th[2] = { 0u, 0u };
    for (uint64_t i = 0; i < 2ULL; i++) {
        memset(r, 0, sizeof(r));
        r[1] = 0x7100001000ULL;
        r[2] = i;
        r[3] = HLE_GUEST_STACK_BASE + 0x40000ULL + i * 0x4000ULL;
        r[4] = 28ULL;
        if (hle_svc_dispatch(HLE_SVC_CREATE_THREAD, r) != 0ULL || r[1] == 0ULL) return 28;
        th[i] = (uint32_t)r[1];
    }
    for (size_t i = 0; i < 2u; i++) {
        memset(r, 0, sizeof(r));
        r[0] = th[i];
        if (hle_svc_dispatch(HLE_SVC_START_THREAD, r) != 0ULL) return 29;
        uint32_t wait_h[1] = { th[i] };
        memcpy(arena + HLE_GUEST_STACK_BASE + 0x1000ULL, wait_h, sizeof(wait_h));
        memset(r, 0, sizeof(r));
        r[1] = HLE_GUEST_STACK_BASE + 0x1000ULL;
        r[2] = 1ULL;
        r[3] = (uint64_t)(-1LL);
        if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, r) != 0ULL) return 30;
    }
    for (size_t i = 0; i < 2u; i++) {
        memset(r, 0, sizeof(r)); r[0] = th[i];
        (void)hle_svc_dispatch(HLE_SVC_CLOSE_HANDLE, r);
    }

    if (!__atomic_load_n(&g_worker_info[0].ran, __ATOMIC_SEQ_CST) ||
        !__atomic_load_n(&g_worker_info[1].ran, __ATOMIC_SEQ_CST)) return 31;
    if (g_worker_info[0].tls_va != HLE_GUEST_TLS_BASE + 0x1000ULL) return 32;
    if (g_worker_info[1].tls_va != HLE_GUEST_TLS_BASE + 0x1800ULL) return 33;
    for (size_t i = 0; i < 2u; i++) {
        if (g_worker_info[i].tpidr_el0 == 0ULL) return 34;
        if (g_worker_info[i].tpidr_el0 != g_worker_info[i].tls_va + 0x400ULL) return 35;
        if (g_worker_info[i].tpidr_el0 == main_tpidr) return 36;
        if (g_worker_info[i].ctx_va != g_worker_info[i].tls_va + 0x200ULL) return 37;
        if (g_worker_info[i].tid == 0u) return 38;
    }
    uint64_t got_main_tpidr = 0ULL, got_main_canary = 0ULL, got_w0_canary = 0ULL;
    memcpy(&got_main_tpidr, arena + HLE_GUEST_TLS_BASE + 0x1F0u, sizeof(got_main_tpidr));
    memcpy(&got_main_canary, arena + main_tpidr, sizeof(got_main_canary));
    memcpy(&got_w0_canary, arena + g_worker_info[0].tpidr_el0, sizeof(got_w0_canary));
    if (got_main_tpidr != main_tpidr || got_main_canary != main_canary) return 39;
    if (got_w0_canary != 0xAA00ULL) return 40;

    /* All 60 worker slots fit within [0x6FFE1000, 0x6FFFF000) < 0x70000000 */
    if ((HLE_GUEST_TLS_BASE + 0x1000ULL + 60ULL * 0x800ULL) > (HLE_GUEST_TLS_BASE + 0x20000ULL)) return 41;

    hle_threads_shutdown();
    hle_set_thread_runtime(NULL, NULL);
    munmap(arena, (size_t)arena_sz);
    printf("SYNC_TLS_OK\n");
    return 0;
}
"""

C_HID_SEQLOCK_HARNESS = r"""
#define _DEFAULT_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"
#include "hle/hle_services.h"

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
};
const size_t GUEST_WINDOWS_COUNT = 1;

/* Stub non-owned service families so only owned files need compiling. */
int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}
void hle_nvdrv_reset(void) {}

static int check_lifo_get_npad_states(
    uint8_t *lifo,
    uint64_t expected_total,
    uint64_t expected_buttons,
    int32_t expected_lx,
    int32_t expected_ly,
    int32_t expected_rx,
    int32_t expected_ry,
    int check_latest_payload
) {
    uint64_t unused = __atomic_load_n((uint64_t *)(lifo + 0x00u), __ATOMIC_ACQUIRE);
    uint64_t buf_count = __atomic_load_n((uint64_t *)(lifo + 0x08u), __ATOMIC_ACQUIRE);
    uint64_t tail = __atomic_load_n((uint64_t *)(lifo + 0x10u), __ATOMIC_ACQUIRE);
    uint64_t count = __atomic_load_n((uint64_t *)(lifo + 0x18u), __ATOMIC_ACQUIRE);

    uint64_t exp_count = (expected_total < 17ULL) ? expected_total : 17ULL;
    uint64_t exp_tail = (expected_total - 1ULL) % 17ULL;
    if (unused != 0ULL || buf_count != 17ULL) return -1;
    if (tail != exp_tail || count != exp_count) return -2;

    uint64_t newer_sampling = 0ULL;
    for (uint64_t k = 0ULL; k < count; k++) {
        uint64_t slot = (tail + 17ULL - k) % 17ULL;
        uint8_t *state = lifo + 0x20u + (size_t)slot * 0x30u;

        /* GetNpadStates AtomicStorage<HidNpadCommonState> seqlock check */
        uint64_t seq1 = __atomic_load_n((uint64_t *)(state + 0x00u), __ATOMIC_ACQUIRE);
        if ((seq1 & 1ULL) != 0ULL || seq1 < 2ULL) return -3;

        uint64_t sampling = 0ULL;
        uint64_t buttons = 0ULL;
        int32_t lx = 0, ly = 0, rx = 0, ry = 0;
        uint32_t attrs = 0u, reserved = 0u;
        memcpy(&sampling, state + 0x08u, 8);
        memcpy(&buttons, state + 0x10u, 8);
        memcpy(&lx, state + 0x18u, 4);
        memcpy(&ly, state + 0x1Cu, 4);
        memcpy(&rx, state + 0x20u, 4);
        memcpy(&ry, state + 0x24u, 4);
        memcpy(&attrs, state + 0x28u, 4);
        memcpy(&reserved, state + 0x2Cu, 4);

        uint64_t seq2 = __atomic_load_n((uint64_t *)(state + 0x00u), __ATOMIC_ACQUIRE);
        if (seq2 != seq1) return -4;

        if (seq1 != ((expected_total - k) << 1)) return -5;
        if (sampling != expected_total - k) return -6;
        if (k > 0ULL && (newer_sampling - sampling) != 1ULL) return -7;
        if (attrs != 1u || reserved != 0u) return -8;

        if (check_latest_payload && k == 0ULL) {
            if (buttons != expected_buttons ||
                lx != expected_lx || ly != expected_ly ||
                rx != expected_rx || ry != expected_ry) {
                return -9;
            }
        }
        newer_sampling = sampling;
    }
    return 0;
}

static int check_all_npad_lifos(
    uint8_t *hid_base,
    uint64_t expected_total,
    uint64_t expected_buttons,
    int32_t expected_lx,
    int32_t expected_ly,
    int32_t expected_rx,
    int32_t expected_ry,
    int check_latest_payload
) {
    uint8_t *npad0 = hid_base + 0x9A00u;
    uint8_t *npad8 = hid_base + 0x9A00u + 8u * 0x5000u;
    uint32_t style0 = 0u;
    uint32_t style8 = 0u;
    memcpy(&style0, npad0 + 0x000u, 4);
    memcpy(&style8, npad8 + 0x000u, 4);
    if (style0 != 0u || style8 != 2u) {
        return -10;
    }
    uint64_t fullkey_count = __atomic_load_n((uint64_t *)(npad0 + 0x028u + 0x18u), __ATOMIC_ACQUIRE);
    uint64_t joydual_count = __atomic_load_n((uint64_t *)(npad0 + 0x6C8u + 0x18u), __ATOMIC_ACQUIRE);
    if (fullkey_count != 0ULL || joydual_count != 0ULL) {
        return -11;
    }
    if (check_lifo_get_npad_states(npad8 + 0x378u, expected_total, expected_buttons,
                                   expected_lx, expected_ly, expected_rx, expected_ry,
                                   check_latest_payload) != 0) {
        return -12;
    }
    return 0;
}

typedef struct {
    uint64_t start_id;
    uint32_t iters;
} HidWriterArgs;

static void *hid_writer_worker(void *p) {
    const HidWriterArgs *a = (const HidWriterArgs *)p;
    for (uint32_t i = 0u; i < a->iters; i++) {
        uint64_t btn = a->start_id | (uint64_t)i;
        int32_t s = (int32_t)(i + 1u);
        hle_hid_write_buttons(btn, s, -s, s * 2, -s * 2);
    }
    return NULL;
}

int main(void) {
    uint64_t arena_sz = HLE_GUEST_STACK_BASE + HLE_GUEST_STACK_REGION_SIZE + 0x10000ULL;
    uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)arena_sz, PROT_NONE,
                                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (arena == MAP_FAILED) return 1;
    if (mprotect(arena + HLE_GUEST_STACK_BASE, (size_t)HLE_GUEST_STACK_REGION_SIZE,
                 PROT_READ | PROT_WRITE) != 0) return 2;

    hle_kernel_init(arena, arena_sz);

    /* 1. Initial 20 sequential writes on fallback/pre-map SHM (odd/even + 17-slot wraparound) */
    for (uint64_t i = 1ULL; i <= 20ULL; i++) {
        uint64_t btn = (1ULL << (i % 16ULL)) | i;
        int32_t lx = (int32_t)(i * 100ULL);
        int32_t ly = -(int32_t)(i * 50ULL);
        int32_t rx = (int32_t)(i * 25ULL);
        int32_t ry = -(int32_t)(i * 10ULL);
        hle_hid_write_buttons(btn, lx, ly, rx, ry);
        uint8_t *shm = hle_get_hid_shared_mem();
        if (check_all_npad_lifos(shm, i, btn, lx, ly, rx, ry, 1) != 0) {
            return (int)(10ULL + i);
        }
    }

    /* 2. hle_kernel_init resets s_sampling cleanly; MapSharedMemory writes even seq=2 on first sample */
    hle_kernel_init(arena, arena_sz);
    uint64_t hid_va = 0x15000000ULL;
    uint64_t r[8];
    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_HID_SHM; r[1] = hid_va; r[2] = HLE_HID_SHMEM_SIZE; r[3] = 1ULL;
    if (hle_svc_dispatch(HLE_SVC_MAP_SHARED_MEMORY, r) != 0ULL) return 40;
    if (check_all_npad_lifos(arena + hid_va, 1ULL, 0ULL, 0, 0, 0, 0, 1) != 0) return 41;

    /* 3. 20 additional writes into mapped HID SHM verifying wraparound across samples 2..21 */
    for (uint64_t i = 2ULL; i <= 21ULL; i++) {
        uint64_t btn = (0xA000ULL | i);
        int32_t lx = (int32_t)i;
        int32_t ly = -(int32_t)i;
        int32_t rx = (int32_t)(i * 3ULL);
        int32_t ry = -(int32_t)(i * 5ULL);
        hle_hid_write_buttons(btn, lx, ly, rx, ry);
        if (check_all_npad_lifos(arena + hid_va, i, btn, lx, ly, rx, ry, 1) != 0) {
            return (int)(50ULL + i);
        }
    }

    /* 4. Concurrent writers preserve monotonic +1 sampling_number and even seqlock across 17 slots */
    HidWriterArgs wa = { 0x10000ULL, 100u };
    HidWriterArgs wb = { 0x20000ULL, 100u };
    pthread_t ta, tb;
    if (pthread_create(&ta, NULL, hid_writer_worker, &wa) != 0) return 80;
    if (pthread_create(&tb, NULL, hid_writer_worker, &wb) != 0) return 81;
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    if (check_all_npad_lifos(arena + hid_va, 221ULL, 0ULL, 0, 0, 0, 0, 0) != 0) return 82;

    memset(r, 0, sizeof(r));
    r[0] = HLE_HANDLE_HID_SHM; r[1] = hid_va; r[2] = HLE_HID_SHMEM_SIZE;
    if (hle_svc_dispatch(HLE_SVC_UNMAP_SHARED_MEMORY, r) != 0ULL) return 83;

    munmap(arena, (size_t)arena_sz);
    printf("HID_SEQLOCK_OK\n");
    return 0;
}
"""

C_CORE_AFFINITY_HARNESS = r"""
#define _DEFAULT_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "hle_kernel.h"
#include "recomp_host_api.h"
#include "hle/hle_services.h"

const struct { uint64_t base, size; } GUEST_WINDOWS[] = {
    { HLE_GUEST_STACK_BASE, HLE_GUEST_STACK_REGION_SIZE },
    { HLE_GUEST_TLS_BASE, 0x20000ULL },
};
const size_t GUEST_WINDOWS_COUNT = 2;

/* Stub non-owned service families so only owned files need compiling. */
int hle_svc_fs_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_vi_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_nvdrv_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
int hle_svc_media_dispatch(HleCmifCtx *ctx) { (void)ctx; return 0; }
void hle_fs_reset_state(void) {}
void hle_vi_reset(void) {}
void hle_nvdrv_reset(void) {}

typedef struct {
    uint64_t proc_ret_1;
    uint64_t proc_x0_1;
    uint64_t ideal_1;
    uint64_t mask_1;
    uint64_t proc_ret_2;
    uint64_t proc_x0_2;
    uint64_t ideal_2;
    uint64_t mask_2;
    uint32_t phase1_done;
    uint32_t phase2_done;
    uint32_t err;
} WorkerCoreInfo;

static WorkerCoreInfo g_core_info[3];
static uint32_t g_go_phase2 = 0u;

static void core_sleep_ms(uint64_t ms) {
    uint64_t r[8] = { ms * 1000000ULL };
    (void)hle_svc_dispatch(HLE_SVC_SLEEP_THREAD, r);
}

static uint64_t core_worker_entry(const void *api_ptr, uint64_t *caller_x, uint64_t sp) {
    (void)sp;
    const RecompHostAPI_v1 *api = (const RecompHostAPI_v1 *)api_ptr;
    size_t idx = (size_t)caller_x[0];
    if (idx >= 3u || !api || !api->svc_dispatch) return 1ULL;

    uint64_t r[8];
    memset(r, 0, sizeof(r));
    r[0] = 0xBAD000ULL;
    g_core_info[idx].proc_ret_1 = api->svc_dispatch(HLE_SVC_GET_CURRENT_PROCESSOR_NUMBER, r);
    g_core_info[idx].proc_x0_1 = r[0];

    memset(r, 0, sizeof(r));
    r[2] = 0xFFFF8000ULL;
    if (api->svc_dispatch(HLE_SVC_GET_THREAD_CORE_MASK, r) != 0ULL) {
        g_core_info[idx].err = 1u;
    }
    g_core_info[idx].ideal_1 = r[1];
    g_core_info[idx].mask_1 = r[2];
    __atomic_store_n(&g_core_info[idx].phase1_done, 1u, __ATOMIC_RELEASE);

    while (!__atomic_load_n(&g_go_phase2, __ATOMIC_ACQUIRE)) {
        core_sleep_ms(1);
    }

    if (idx == 2u) {
        memset(r, 0, sizeof(r));
        r[0] = 0xFFFF8000ULL;
        r[1] = 1ULL;
        r[2] = (1ULL << 1);
        if (api->svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0ULL) {
            g_core_info[idx].err = 2u;
        }
    }

    memset(r, 0, sizeof(r));
    r[0] = 0xBAD001ULL;
    g_core_info[idx].proc_ret_2 = api->svc_dispatch(HLE_SVC_GET_CURRENT_PROCESSOR_NUMBER, r);
    g_core_info[idx].proc_x0_2 = r[0];

    memset(r, 0, sizeof(r));
    r[2] = 0xFFFF8000ULL;
    if (api->svc_dispatch(HLE_SVC_GET_THREAD_CORE_MASK, r) != 0ULL) {
        g_core_info[idx].err = 3u;
    }
    g_core_info[idx].ideal_2 = r[1];
    g_core_info[idx].mask_2 = r[2];
    __atomic_store_n(&g_core_info[idx].phase2_done, 1u, __ATOMIC_RELEASE);
    return 0ULL;
}

static hle_guest_fn_t core_test_lookup(uint64_t pc) {
    return (pc == 0x7100002000ULL) ? core_worker_entry : NULL;
}

static int check_proc_num(uint64_t expected) {
    uint64_t r[8];
    memset(r, 0, sizeof(r));
    r[0] = 0xCAFEULL;
    uint64_t ret = hle_svc_dispatch(HLE_SVC_GET_CURRENT_PROCESSOR_NUMBER, r);
    return (ret == expected && r[0] == expected) ? 0 : -1;
}

static int check_core_mask(uint32_t th, uint64_t exp_ideal, uint64_t exp_mask) {
    uint64_t r[8];
    memset(r, 0, sizeof(r));
    r[2] = (uint64_t)th;
    uint64_t ret = hle_svc_dispatch(HLE_SVC_GET_THREAD_CORE_MASK, r);
    return (ret == 0ULL && r[0] == 0ULL && r[1] == exp_ideal && r[2] == exp_mask) ? 0 : -1;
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

    /* 1. Main thread defaults */
    if (check_core_mask(HLE_HANDLE_MAIN_THREAD, 0xFFFFFFFFULL, 0x7ULL) != 0) return 3;
    if (check_core_mask(0xFFFF8000u, 0xFFFFFFFFULL, 0x7ULL) != 0) return 4;
    if (check_proc_num(0ULL) != 0) return 5;

    /* 2. SetThreadCoreMask transitions, NoUpdate (-3), DontCare (-1), ProcessDefault (-2) */
    uint64_t r[8];
    memset(r, 0, sizeof(r)); r[0] = 0xFFFF8000ULL; r[1] = 2ULL; r[2] = 0x7ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0ULL) return 6;
    if (check_core_mask(HLE_HANDLE_MAIN_THREAD, 2ULL, 0x7ULL) != 0) return 7;
    if (check_proc_num(2ULL) != 0) return 8;

    /* NoUpdate (-3) preserves ideal=2 when still in mask 0x6 */
    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_MAIN_THREAD; r[1] = (uint64_t)(uint32_t)-3; r[2] = 0x6ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0ULL) return 9;
    if (check_core_mask(0xFFFF8000u, 2ULL, 0x6ULL) != 0) return 10;
    if (check_proc_num(2ULL) != 0) return 11;

    /* NoUpdate (-3) picks lowest valid bit when old ideal=0 is excluded by mask=0x6 -> core 1 */
    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_MAIN_THREAD; r[1] = 0ULL; r[2] = 0x7ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0ULL) return 12;
    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_MAIN_THREAD; r[1] = (uint64_t)(uint32_t)-3; r[2] = 0x6ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0ULL) return 13;
    if (check_core_mask(HLE_HANDLE_MAIN_THREAD, 0ULL, 0x6ULL) != 0) return 14;
    if (check_proc_num(1ULL) != 0) return 15;

    /* DontCare (-1) with mask=0x6 -> core 1; mask=0x4 -> core 2 */
    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_MAIN_THREAD; r[1] = (uint64_t)(uint32_t)-1; r[2] = 0x6ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0ULL) return 16;
    if (check_core_mask(HLE_HANDLE_MAIN_THREAD, 0xFFFFFFFFULL, 0x6ULL) != 0) return 17;
    if (check_proc_num(1ULL) != 0) return 18;

    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_MAIN_THREAD; r[1] = (uint64_t)(uint32_t)-1; r[2] = 0x4ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0ULL) return 19;
    if (check_core_mask(HLE_HANDLE_MAIN_THREAD, 0xFFFFFFFFULL, 0x4ULL) != 0) return 20;
    if (check_proc_num(2ULL) != 0) return 21;

    /* ProcessDefault (-2) -> ideal 0, mask 0x7, core 0 */
    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_MAIN_THREAD; r[1] = (uint64_t)(uint32_t)-2; r[2] = 0ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0ULL) return 22;
    if (check_core_mask(HLE_HANDLE_MAIN_THREAD, 0ULL, 0x7ULL) != 0) return 23;
    if (check_proc_num(0ULL) != 0) return 24;

    /* 3. Invalid enum & invalid handle errors (0xE401) */
    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_MAIN_THREAD; r[1] = (uint64_t)(uint32_t)-4; r[2] = 0x7ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0xE401ULL || r[0] != 0xE401ULL) return 25;
    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_MAIN_THREAD; r[1] = 3ULL; r[2] = 0x7ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0xE401ULL || r[0] != 0xE401ULL) return 26;
    memset(r, 0, sizeof(r)); r[0] = 0xDEADULL; r[1] = 1ULL; r[2] = 0x2ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0xE401ULL || r[0] != 0xE401ULL) return 27;
    memset(r, 0, sizeof(r)); r[2] = 0xDEADULL;
    if (hle_svc_dispatch(HLE_SVC_GET_THREAD_CORE_MASK, r) != 0xE401ULL || r[0] != 0xE401ULL) return 28;
    if (check_core_mask(HLE_HANDLE_MAIN_THREAD, 0ULL, 0x7ULL) != 0) return 29;

    /* hle_kernel_init resets main-thread core state back to (-1, 0x7, 0) */
    memset(r, 0, sizeof(r)); r[0] = HLE_HANDLE_MAIN_THREAD; r[1] = 2ULL; r[2] = 0x4ULL;
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0ULL) return 30;
    hle_kernel_init(arena, arena_sz);
    if (check_core_mask(HLE_HANDLE_MAIN_THREAD, 0xFFFFFFFFULL, 0x7ULL) != 0) return 31;
    if (check_proc_num(0ULL) != 0) return 32;

    /* 4. Concurrent worker threads: core=1, core=2, and core=-2 pinned via SetThreadCoreMask(h, -1, 1<<2) */
    RecompHostAPI_v1 api;
    memset(&api, 0, sizeof(api));
    api.abi_version = RECOMP_HOST_ABI_VERSION_1;
    api.struct_size = sizeof(api);
    api.guest_base = arena;
    api.guest_arena_size = arena_sz;
    api.svc_dispatch = hle_svc_dispatch;
    api.get_tpidrro_el0 = hle_get_current_tls_va;
    hle_set_thread_runtime(core_test_lookup, &api);

    memset(g_core_info, 0, sizeof(g_core_info));
    __atomic_store_n(&g_go_phase2, 0u, __ATOMIC_RELEASE);

    uint64_t init_cores[3] = { 1ULL, 2ULL, (uint64_t)(uint32_t)-2 };
    uint32_t th[3] = { 0u, 0u, 0u };
    for (uint64_t i = 0; i < 3ULL; i++) {
        memset(r, 0, sizeof(r));
        r[1] = 0x7100002000ULL;
        r[2] = i;
        r[3] = HLE_GUEST_STACK_BASE + 0x80000ULL + i * 0x4000ULL;
        r[4] = 28ULL;
        r[5] = init_cores[i];
        if (hle_svc_dispatch(HLE_SVC_CREATE_THREAD, r) != 0ULL || r[1] == 0ULL) return 33;
        th[i] = (uint32_t)r[1];
    }
    if (check_core_mask(th[0], 1ULL, 0x2ULL) != 0) return 34;
    if (check_core_mask(th[1], 2ULL, 0x4ULL) != 0) return 35;
    if (check_core_mask(th[2], 0xFFFFFFFFULL, 0x7ULL) != 0) return 36;

    /* Pin worker 2 from default (-1, 0x7) to Core 2 via SetThreadCoreMask(h, -1, 1<<2) */
    memset(r, 0, sizeof(r)); r[0] = th[2]; r[1] = (uint64_t)(uint32_t)-1; r[2] = (1ULL << 2);
    if (hle_svc_dispatch(HLE_SVC_SET_THREAD_CORE_MASK, r) != 0ULL) return 37;
    if (check_core_mask(th[2], 0xFFFFFFFFULL, 0x4ULL) != 0) return 38;

    for (size_t i = 0; i < 3u; i++) {
        memset(r, 0, sizeof(r)); r[0] = th[i];
        if (hle_svc_dispatch(HLE_SVC_START_THREAD, r) != 0ULL) return 39;
    }
    for (size_t i = 0; i < 3u; i++) {
        while (!__atomic_load_n(&g_core_info[i].phase1_done, __ATOMIC_ACQUIRE)) {
            core_sleep_ms(1);
        }
    }
    /* Main thread remains core 0 while all three workers are simultaneously active */
    if (check_proc_num(0ULL) != 0) return 40;

    __atomic_store_n(&g_go_phase2, 1u, __ATOMIC_RELEASE);
    for (size_t i = 0; i < 3u; i++) {
        uint32_t wait_h[1] = { th[i] };
        memcpy(arena + HLE_GUEST_STACK_BASE + 0x1000ULL, wait_h, sizeof(wait_h));
        memset(r, 0, sizeof(r));
        r[1] = HLE_GUEST_STACK_BASE + 0x1000ULL;
        r[2] = 1ULL;
        r[3] = (uint64_t)(-1LL);
        if (hle_svc_dispatch(HLE_SVC_WAIT_SYNC, r) != 0ULL) return 41;
    }
    for (size_t i = 0; i < 3u; i++) {
        memset(r, 0, sizeof(r)); r[0] = th[i];
        (void)hle_svc_dispatch(HLE_SVC_CLOSE_HANDLE, r);
    }

    for (size_t i = 0; i < 3u; i++) {
        if (!g_core_info[i].phase1_done || !g_core_info[i].phase2_done || g_core_info[i].err != 0u) {
            return 42;
        }
    }
    if (g_core_info[0].proc_ret_1 != 1ULL || g_core_info[0].proc_x0_1 != 1ULL ||
        g_core_info[0].ideal_1 != 1ULL || g_core_info[0].mask_1 != 0x2ULL) return 43;
    if (g_core_info[1].proc_ret_1 != 2ULL || g_core_info[1].proc_x0_1 != 2ULL ||
        g_core_info[1].ideal_1 != 2ULL || g_core_info[1].mask_1 != 0x4ULL) return 44;
    if (g_core_info[2].proc_ret_1 != 2ULL || g_core_info[2].proc_x0_1 != 2ULL ||
        g_core_info[2].ideal_1 != 0xFFFFFFFFULL || g_core_info[2].mask_1 != 0x4ULL) return 45;

    if (g_core_info[0].proc_ret_2 != 1ULL || g_core_info[0].proc_x0_2 != 1ULL) return 46;
    if (g_core_info[1].proc_ret_2 != 2ULL || g_core_info[1].proc_x0_2 != 2ULL) return 47;
    if (g_core_info[2].proc_ret_2 != 1ULL || g_core_info[2].proc_x0_2 != 1ULL ||
        g_core_info[2].ideal_2 != 1ULL || g_core_info[2].mask_2 != 0x2ULL) return 48;

    hle_threads_shutdown();
    hle_set_thread_runtime(NULL, NULL);
    munmap(arena, (size_t)arena_sz);
    printf("CORE_AFFINITY_OK\n");
    return 0;
}
"""


def _find_msvc_vcvars():
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


class TestKernelSyncAndSvc(unittest.TestCase):
    def _compile_and_run_c_harness(self, c_src: str) -> str:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            c_file = tdp / "test_kernel_sync.c"
            c_file.write_text(c_src, encoding="utf-8")

            if sys.platform == "win32":
                vcvars = _find_msvc_vcvars()
                if not vcvars and not shutil.which("cl"):
                    self.skipTest("MSVC cl.exe not available on Windows")
                inc_dir = tdp / "win_inc"
                (inc_dir / "sys").mkdir(parents=True)
                (inc_dir / "win_posix_shim.h").write_text(WIN_SHIM_H, encoding="utf-8")
                (inc_dir / "pthread.h").write_text(WIN_PTHREAD_H, encoding="utf-8")
                (inc_dir / "sys" / "mman.h").write_text(WIN_MMAN_H, encoding="utf-8")
                (inc_dir / "unistd.h").write_text(WIN_UNISTD_H, encoding="utf-8")
                exe_file = tdp / "test_kernel_sync.exe"
                srcs = " ".join(f'"{s}"' for s in [str(c_file), *OWNED_HLE_SRCS])
                cl_cmd = (
                    f'cl /nologo /std:c11 /O2 /W3 /TC /FI"{inc_dir / "win_posix_shim.h"}" '
                    f'/I"{inc_dir}" /I"{RUNNER_DIR / "include"}" /I"{RUNNER_DIR / "deck_hw"}" '
                    f'/I"{RUNNER_DIR / "src"}" {srcs} /Fe:"{exe_file}"'
                )
                if vcvars:
                    bat_file = tdp / "build.bat"
                    bat_file.write_text(f'@echo off\r\ncd /d "{tdp}"\r\ncall "{vcvars}" >nul\r\nif errorlevel 1 exit /b 1\r\n{cl_cmd}\r\n', encoding="utf-8")
                    subprocess.check_call(["cmd", "/c", str(bat_file)])
                else:
                    subprocess.check_call(["cmd", "/c", cl_cmd], cwd=str(tdp))
                return subprocess.check_output([str(exe_file)], text=True).strip()

            cc = shutil.which("gcc") or shutil.which("cc")
            if not cc:
                self.skipTest("No C compiler available")
            bin_file = tdp / "test_kernel_sync"
            subprocess.check_call([
                cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{RUNNER_DIR / 'include'}",
                f"-I{RUNNER_DIR / 'deck_hw'}",
                f"-I{RUNNER_DIR / 'src'}",
                str(c_file),
                *OWNED_HLE_SRCS,
                "-o", str(bin_file),
            ])
            return subprocess.check_output([str(bin_file)], text=True).strip()

    def test_kernel_sync_transfer_audio_hid_mm_unit(self):
        out = self._compile_and_run_c_harness(C_HARNESS)
        self.assertIn("KERNEL_SYNC_SVC_OK", out)

    def test_process_wide_key_and_worker_tls_isolation_unit(self):
        out = self._compile_and_run_c_harness(C_SYNC_TLS_HARNESS)
        self.assertIn("SYNC_TLS_OK", out)

    def test_hid_atomic_storage_seqlock_and_wraparound_unit(self):
        out = self._compile_and_run_c_harness(C_HID_SEQLOCK_HARNESS)
        self.assertIn("HID_SEQLOCK_OK", out)

    def test_per_thread_core_affinity_and_processor_number_unit(self):
        out = self._compile_and_run_c_harness(C_CORE_AFFINITY_HARNESS)
        self.assertIn("CORE_AFFINITY_OK", out)


if __name__ == "__main__":
    unittest.main()
