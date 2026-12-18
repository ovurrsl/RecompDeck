// SPDX-License-Identifier: MIT
#ifndef RECOMPDECK_WIN32_DLFCN_H
#define RECOMPDECK_WIN32_DLFCN_H

#include "win32_posix_shim.h"
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RTLD_LAZY   0x00001
#define RTLD_NOW    0x00002
#define RTLD_LOCAL  0x00000
#define RTLD_GLOBAL 0x00100
#define RTLD_NOLOAD 0x00004

static inline char *recomp_win32_dlerr_state(int **out_active) {
    static __thread char err_buf[256];
    static __thread int err_active = 0;
    if (out_active) {
        *out_active = &err_active;
    }
    return err_buf;
}

static inline void recomp_win32_set_dlerror(const char *op, DWORD code) {
    int *active = NULL;
    char *buf = recomp_win32_dlerr_state(&active);
    char msg[192];
    msg[0] = '\0';
    DWORD n = FormatMessageA(
        FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        NULL,
        code,
        0,
        msg,
        (DWORD)sizeof(msg),
        NULL
    );
    while (n > 0 && (msg[n - 1] == '\r' || msg[n - 1] == '\n' || msg[n - 1] == ' ')) {
        msg[--n] = '\0';
    }
    if (n == 0) {
        snprintf(buf, 256, "%s failed (win32 error %lu)", op ? op : "dl", (unsigned long)code);
    } else {
        snprintf(buf, 256, "%s failed (%lu): %s", op ? op : "dl", (unsigned long)code, msg);
    }
    if (active) {
        *active = 1;
    }
}

static inline void *dlopen(const char *path, int flags) {
    int *active = NULL;
    (void)recomp_win32_dlerr_state(&active);
    if (active) {
        *active = 0;
    }

    HMODULE hm = NULL;
    if (!path || (flags & RTLD_NOLOAD)) {
        /* Increment refcount so a matching dlclose() stays balanced. */
        if (!GetModuleHandleExA(0, path, &hm)) {
            recomp_win32_set_dlerror("dlopen", GetLastError());
            return NULL;
        }
        return (void *)hm;
    }

    hm = NULL;
    if (strchr(path, '/') != NULL || strchr(path, '\\') != NULL) {
        char win_path[1024];
        size_t i = 0;
        while (path[i] != '\0' && i + 1 < sizeof(win_path)) {
            win_path[i] = (path[i] == '/') ? '\\' : path[i];
            i++;
        }
        win_path[i] = '\0';
        hm = LoadLibraryExA(win_path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!hm) {
            hm = LoadLibraryA(win_path);
        }
    } else {
        hm = LoadLibraryA(path);
    }
    if (!hm) {
        recomp_win32_set_dlerror("dlopen", GetLastError());
        return NULL;
    }
    return (void *)hm;
}

static inline void *dlsym(void *handle, const char *symbol) {
    int *active = NULL;
    (void)recomp_win32_dlerr_state(&active);
    if (active) {
        *active = 0;
    }
    if (!handle || !symbol) {
        recomp_win32_set_dlerror("dlsym", ERROR_INVALID_PARAMETER);
        return NULL;
    }
    FARPROC proc = GetProcAddress((HMODULE)handle, symbol);
    if (!proc) {
        recomp_win32_set_dlerror("dlsym", GetLastError());
        return NULL;
    }
    void *res = NULL;
    memcpy(&res, &proc, sizeof(res));
    return res;
}

static inline int dlclose(void *handle) {
    int *active = NULL;
    (void)recomp_win32_dlerr_state(&active);
    if (active) {
        *active = 0;
    }
    if (!handle) {
        recomp_win32_set_dlerror("dlclose", ERROR_INVALID_HANDLE);
        return -1;
    }
    if (!FreeLibrary((HMODULE)handle)) {
        recomp_win32_set_dlerror("dlclose", GetLastError());
        return -1;
    }
    return 0;
}

static inline char *dlerror(void) {
    int *active = NULL;
    char *buf = recomp_win32_dlerr_state(&active);
    if (!active || !*active) {
        return NULL;
    }
    *active = 0;
    return buf;
}

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_WIN32_DLFCN_H */
