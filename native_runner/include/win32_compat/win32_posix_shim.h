// SPDX-License-Identifier: MIT
#ifndef RECOMPDECK_WIN32_POSIX_SHIM_H
#define RECOMPDECK_WIN32_POSIX_SHIM_H

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#ifndef WIN_PTHREADS_TIME_H
#define WIN_PTHREADS_TIME_H
#endif

#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <direct.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0
#endif
#ifndef O_BINARY
#define O_BINARY _O_BINARY
#endif

#ifndef CLOCK_REALTIME
#define CLOCK_REALTIME 0
#endif
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif
#ifndef __clockid_t_defined
typedef int clockid_t;
#define __clockid_t_defined 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

static inline int clock_gettime(int clk_id, struct timespec *tp) {
    if (!tp) {
        errno = EINVAL;
        return -1;
    }
    if (clk_id == CLOCK_MONOTONIC) {
        LARGE_INTEGER freq, qpc;
        if (!QueryPerformanceFrequency(&freq) || freq.QuadPart <= 0 ||
            !QueryPerformanceCounter(&qpc)) {
            errno = EINVAL;
            return -1;
        }
        uint64_t f = (uint64_t)freq.QuadPart;
        uint64_t q = (uint64_t)qpc.QuadPart;
        tp->tv_sec = (time_t)(q / f);
        tp->tv_nsec = (long)(((q % f) * 1000000000ULL) / f);
        return 0;
    }

    FILETIME ft;
    ULARGE_INTEGER uli;
    const uint64_t epoch_diff_100ns = 116444736000000000ULL;
    GetSystemTimeAsFileTime(&ft);
    uli.LowPart = ft.dwLowDateTime;
    uli.HighPart = ft.dwHighDateTime;
    uint64_t t100 = (uli.QuadPart >= epoch_diff_100ns)
        ? (uli.QuadPart - epoch_diff_100ns)
        : 0ULL;
    tp->tv_sec = (time_t)(t100 / 10000000ULL);
    tp->tv_nsec = (long)((t100 % 10000000ULL) * 100ULL);
    return 0;
}

static inline int nanosleep(const struct timespec *req, struct timespec *rem) {
    if (!req || req->tv_sec < 0 || req->tv_nsec < 0 || req->tv_nsec >= 1000000000L) {
        errno = EINVAL;
        return -1;
    }
    DWORD ms = 0;
    if (req->tv_sec > 0 || req->tv_nsec > 0) {
        uint64_t total_ms = (uint64_t)req->tv_sec * 1000ULL +
                            ((uint64_t)req->tv_nsec + 999999ULL) / 1000000ULL;
        if (total_ms > 0xFFFFFFFEULL) {
            total_ms = 0xFFFFFFFEULL;
        }
        ms = (DWORD)total_ms;
    }
    Sleep(ms);
    if (rem) {
        rem->tv_sec = 0;
        rem->tv_nsec = 0;
    }
    return 0;
}

static inline int fsync(int fd) {
    return _commit(fd);
}

static inline int setenv(const char *k, const char *v, int ov) {
    if (!k || k[0] == '\0' || strchr(k, '=') != NULL || !v) {
        errno = EINVAL;
        return -1;
    }
    if (!ov && getenv(k) != NULL) {
        return 0;
    }
    errno_t err = _putenv_s(k, v);
    if (err != 0) {
        errno = (int)err;
        return -1;
    }
    return 0;
}

static inline char *recomp_win32_strtok_r(char *str, const char *delim, char **saveptr) {
    return strtok_s(str, delim, saveptr);
}
#undef strtok_r
#define strtok_r recomp_win32_strtok_r

static inline struct tm *recomp_win32_gmtime_r(const time_t *timep, struct tm *result) {
    if (!timep || !result) {
        errno = EINVAL;
        return NULL;
    }
    return (gmtime_s(result, timep) == 0) ? result : NULL;
}
#undef gmtime_r
#define gmtime_r recomp_win32_gmtime_r

#ifndef __cplusplus
static inline int recomp_win32_mkdir(const char *path, unsigned int mode) {
    (void)mode;
    return _mkdir(path);
}
#undef mkdir
#define mkdir(p, m) recomp_win32_mkdir((p), (m))
#endif

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_WIN32_POSIX_SHIM_H */
