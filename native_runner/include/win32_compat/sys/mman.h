// SPDX-License-Identifier: MIT
#ifndef RECOMPDECK_WIN32_SYS_MMAN_H
#define RECOMPDECK_WIN32_SYS_MMAN_H

#include "win32_posix_shim.h"
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PROT_NONE     0x0
#define PROT_READ     0x1
#define PROT_WRITE    0x2
#define PROT_EXEC     0x4

#define MAP_SHARED    0x01
#define MAP_PRIVATE   0x02
#define MAP_ANONYMOUS 0x20
#define MAP_ANON      MAP_ANONYMOUS
#define MAP_NORESERVE 0x4000
#define MAP_FAILED    ((void *)(intptr_t)-1)

static inline void *mmap(
    void *addr,
    size_t length,
    int prot,
    int flags,
    int fd,
    off_t offset
) {
    (void)flags;
    (void)offset;
    if (length == 0 || fd != -1) {
        errno = EINVAL;
        return MAP_FAILED;
    }

    if (prot == PROT_NONE) {
        void *p = VirtualAlloc(addr, length, MEM_RESERVE, PAGE_NOACCESS);
        if (!p) {
            errno = ENOMEM;
            return MAP_FAILED;
        }
        return p;
    }

    DWORD fl = PAGE_READONLY;
    if (prot & PROT_EXEC) {
        fl = (prot & PROT_WRITE) ? PAGE_EXECUTE_READWRITE : PAGE_EXECUTE_READ;
    } else if (prot & PROT_WRITE) {
        fl = PAGE_READWRITE;
    }

    void *p = VirtualAlloc(addr, length, MEM_RESERVE | MEM_COMMIT, fl);
    if (!p) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    return p;
}

static inline int mprotect(void *addr, size_t len, int prot) {
    if (!addr || len == 0) {
        errno = EINVAL;
        return -1;
    }
    if (prot & (PROT_READ | PROT_WRITE)) {
        void *p = VirtualAlloc(addr, len, MEM_COMMIT, PAGE_READWRITE);
        if (!p) {
            errno = ENOMEM;
            return -1;
        }
        return 0;
    }
    if (prot == PROT_NONE) {
        if (!VirtualFree(addr, len, MEM_DECOMMIT)) {
            errno = EINVAL;
            return -1;
        }
        return 0;
    }
    errno = EINVAL;
    return -1;
}

static inline int munmap(void *addr, size_t length) {
    (void)length;
    if (!addr || addr == MAP_FAILED) {
        errno = EINVAL;
        return -1;
    }
    if (!VirtualFree(addr, 0, MEM_RELEASE)) {
        errno = EINVAL;
        return -1;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_WIN32_SYS_MMAN_H */
