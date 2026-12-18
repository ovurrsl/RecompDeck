// SPDX-License-Identifier: MIT
#ifndef RECOMPDECK_WIN32_PTHREAD_H
#define RECOMPDECK_WIN32_PTHREAD_H

#include "win32_posix_shim.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef uintptr_t pthread_t;
typedef SRWLOCK pthread_mutex_t;
#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT

typedef CONDITION_VARIABLE pthread_cond_t;
#define PTHREAD_COND_INITIALIZER CONDITION_VARIABLE_INIT

typedef struct {
    int clock_id;
} pthread_condattr_t;

typedef INIT_ONCE pthread_once_t;
#define PTHREAD_ONCE_INIT INIT_ONCE_STATIC_INIT

typedef struct {
    void *(*start_routine)(void *);
    void *arg;
} RecompWin32ThreadStart;

static inline DWORD WINAPI recomp_win32_thread_trampoline(LPVOID param) {
    RecompWin32ThreadStart *st = (RecompWin32ThreadStart *)param;
    void *(*fn)(void *) = st->start_routine;
    void *arg = st->arg;
    HeapFree(GetProcessHeap(), 0, st);
    (void)fn(arg);
    return 0;
}

static inline int pthread_create(
    pthread_t *thread,
    const void *attr,
    void *(*start_routine)(void *),
    void *arg
) {
    (void)attr;
    if (!thread || !start_routine) {
        return EINVAL;
    }
    RecompWin32ThreadStart *st = (RecompWin32ThreadStart *)HeapAlloc(
        GetProcessHeap(), 0, sizeof(RecompWin32ThreadStart)
    );
    if (!st) {
        return ENOMEM;
    }
    st->start_routine = start_routine;
    st->arg = arg;
    HANDLE h = CreateThread(
        NULL,
        16u * 1024u * 1024u,
        recomp_win32_thread_trampoline,
        st,
        STACK_SIZE_PARAM_IS_A_RESERVATION,
        NULL
    );
    if (!h) {
        HeapFree(GetProcessHeap(), 0, st);
        return EAGAIN;
    }
    *thread = (pthread_t)h;
    return 0;
}

static inline int pthread_join(pthread_t thread, void **value_ptr) {
    if (thread == 0) {
        return EINVAL;
    }
    HANDLE h = (HANDLE)thread;
    if (WaitForSingleObject(h, INFINITE) != WAIT_OBJECT_0) {
        return EINVAL;
    }
    if (value_ptr) {
        *value_ptr = NULL;
    }
    CloseHandle(h);
    return 0;
}

static inline int pthread_detach(pthread_t thread) {
    if (thread == 0) {
        return EINVAL;
    }
    return CloseHandle((HANDLE)thread) ? 0 : EINVAL;
}

static inline pthread_t pthread_self(void) {
    return (pthread_t)GetCurrentThread();
}

static inline DWORD recomp_win32_tid(pthread_t t) {
    if (t == 0) {
        return 0;
    }
    HANDLE h = (HANDLE)t;
    return (h == GetCurrentThread()) ? GetCurrentThreadId() : GetThreadId(h);
}

static inline int pthread_equal(pthread_t a, pthread_t b) {
    if (a == b) {
        return 1;
    }
    DWORD ida = recomp_win32_tid(a);
    DWORD idb = recomp_win32_tid(b);
    return (ida != 0 && ida == idb) ? 1 : 0;
}

static inline int pthread_mutex_init(pthread_mutex_t *mutex, const void *attr) {
    (void)attr;
    if (!mutex) {
        return EINVAL;
    }
    InitializeSRWLock(mutex);
    return 0;
}

static inline int pthread_mutex_destroy(pthread_mutex_t *mutex) {
    (void)mutex;
    return 0;
}

static inline int pthread_mutex_lock(pthread_mutex_t *mutex) {
    if (!mutex) {
        return EINVAL;
    }
    AcquireSRWLockExclusive(mutex);
    return 0;
}

static inline int pthread_mutex_unlock(pthread_mutex_t *mutex) {
    if (!mutex) {
        return EINVAL;
    }
    ReleaseSRWLockExclusive(mutex);
    return 0;
}

static inline int pthread_condattr_init(pthread_condattr_t *attr) {
    if (!attr) {
        return EINVAL;
    }
    attr->clock_id = CLOCK_REALTIME;
    return 0;
}

static inline int pthread_condattr_destroy(pthread_condattr_t *attr) {
    (void)attr;
    return 0;
}

static inline int pthread_condattr_setclock(pthread_condattr_t *attr, clockid_t clock_id) {
    if (!attr) {
        return EINVAL;
    }
    attr->clock_id = (int)clock_id;
    return 0;
}

static inline int pthread_cond_init(pthread_cond_t *cond, const pthread_condattr_t *attr) {
    (void)attr;
    if (!cond) {
        return EINVAL;
    }
    InitializeConditionVariable(cond);
    return 0;
}

static inline int pthread_cond_destroy(pthread_cond_t *cond) {
    (void)cond;
    return 0;
}

static inline int pthread_cond_signal(pthread_cond_t *cond) {
    if (!cond) {
        return EINVAL;
    }
    WakeConditionVariable(cond);
    return 0;
}

static inline int pthread_cond_broadcast(pthread_cond_t *cond) {
    if (!cond) {
        return EINVAL;
    }
    WakeAllConditionVariable(cond);
    return 0;
}

static inline int pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex) {
    if (!cond || !mutex) {
        return EINVAL;
    }
    return SleepConditionVariableSRW(cond, mutex, INFINITE, 0) ? 0 : EINVAL;
}

static inline int pthread_cond_timedwait(
    pthread_cond_t *cond,
    pthread_mutex_t *mutex,
    const struct timespec *abs_ts
) {
    if (!cond || !mutex || !abs_ts) {
        return EINVAL;
    }
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        return EINVAL;
    }
    int64_t diff_sec = (int64_t)abs_ts->tv_sec - (int64_t)now.tv_sec;
    int64_t diff_nsec = (int64_t)abs_ts->tv_nsec - (int64_t)now.tv_nsec;
    if (diff_nsec < 0) {
        diff_sec -= 1;
        diff_nsec += 1000000000LL;
    }
    DWORD timeout_ms = 0;
    if (diff_sec > 0 || (diff_sec == 0 && diff_nsec > 0)) {
        uint64_t ms = (uint64_t)diff_sec * 1000ULL +
                      ((uint64_t)diff_nsec + 999999ULL) / 1000000ULL;
        if (ms > 0xFFFFFFFEULL) {
            ms = 0xFFFFFFFEULL;
        }
        timeout_ms = (DWORD)ms;
    } else {
        return ETIMEDOUT;
    }
    if (!SleepConditionVariableSRW(cond, mutex, timeout_ms, 0)) {
        return (GetLastError() == ERROR_TIMEOUT) ? ETIMEDOUT : EINVAL;
    }
    return 0;
}

static inline BOOL CALLBACK recomp_win32_init_once_cb(
    PINIT_ONCE once,
    PVOID param,
    PVOID *ctx
) {
    (void)once;
    (void)ctx;
    void (*init_routine)(void) = NULL;
    memcpy(&init_routine, &param, sizeof(init_routine));
    if (init_routine) {
        init_routine();
    }
    return TRUE;
}

static inline int pthread_once(pthread_once_t *once_control, void (*init_routine)(void)) {
    if (!once_control || !init_routine) {
        return EINVAL;
    }
    void *param = NULL;
    memcpy(&param, &init_routine, sizeof(param));
    return InitOnceExecuteOnce(once_control, recomp_win32_init_once_cb, param, NULL) ? 0 : EINVAL;
}

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_WIN32_PTHREAD_H */
