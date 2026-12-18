// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "dual_unwinder.h"

#ifdef _WIN32
#include <windows.h>
#endif
#include <fcntl.h>
#ifndef _WIN32
#include <signal.h>
#include <ucontext.h>
#endif
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_BINARY
#define O_BINARY 0
#endif

static RecompPcMapEntry *g_pc_table = NULL;
static size_t g_pc_count = 0;
static uintptr_t g_module_base = 0;
static uintptr_t g_guest_arena_base = 0;
static uint64_t g_guest_arena_size = 0;

static _Thread_local RecompArm64Context g_tls_arm_ctx;

uint64_t dual_unwinder_lookup_arm_pc(
    const RecompPcMapEntry *table,
    size_t count,
    uint64_t host_offset
) {
    if (!table || count == 0) return 0;
    size_t lo = 0;
    size_t hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (table[mid].host_offset <= host_offset) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (lo > 0) ? table[lo - 1].guest_arm_pc : 0;
}

int dual_unwinder_load_pc_map(const char *recomp_pcs_path, uintptr_t module_base) {
    dual_unwinder_unload_pc_map();
    g_module_base = module_base;
    if (!recomp_pcs_path) return -1;

    int fd = open(recomp_pcs_path, O_RDONLY | O_CLOEXEC | O_BINARY);
    if (fd < 0) return -1;

    uint32_t header[2] = {0, 0};
    if (read(fd, header, sizeof(header)) != (ssize_t)sizeof(header) || header[0] != RECOMP_PCS_MAGIC) {
        close(fd);
        return -1;
    }

    uint32_t count = header[1];
    if (count > 0) {
        size_t bytes = (size_t)count * sizeof(RecompPcMapEntry);
        RecompPcMapEntry *tbl = (RecompPcMapEntry *)malloc(bytes);
        if (!tbl) {
            close(fd);
            return -1;
        }
        if (read(fd, tbl, bytes) != (ssize_t)bytes) {
            free(tbl);
            close(fd);
            return -1;
        }
        g_pc_table = tbl;
        g_pc_count = count;
    }
    close(fd);
    return 0;
}

void dual_unwinder_unload_pc_map(void) {
    if (g_pc_table) {
        free(g_pc_table);
        g_pc_table = NULL;
    }
    g_pc_count = 0;
    g_module_base = 0;
}

void dual_unwinder_set_arm_context(const RecompArm64Context *ctx) {
    if (!ctx) return;
    g_tls_arm_ctx = *ctx;
}

const RecompArm64Context *dual_unwinder_get_arm_context(void) {
    return &g_tls_arm_ctx;
}

void dual_unwinder_snapshot_regs(const uint64_t *x0_x30, uint64_t sp, uint64_t pc) {
    if (!x0_x30) return;
    memcpy(g_tls_arm_ctx.x, x0_x30, sizeof(g_tls_arm_ctx.x));
    if (sp) g_tls_arm_ctx.sp = sp;
    if (pc) g_tls_arm_ctx.pc = pc;
}

void dual_unwinder_set_guest_arena(const void *guest_base, uint64_t arena_size) {
    g_guest_arena_base = (uintptr_t)guest_base;
    g_guest_arena_size = arena_size;
}

/* Async-signal-safe helpers (zero heap/printf) */
static void safe_write_str(const char *s) {
    size_t len = 0;
    while (s[len] != '\0') len++;
#ifdef _WIN32
    int w = write(STDERR_FILENO, s, (unsigned int)len);
#else
    ssize_t w = write(STDERR_FILENO, s, len);
#endif
    (void)w;
}

static void safe_write_u32_dec(uint32_t val) {
    char buf[11];
    int i = (int)sizeof(buf) - 1;
    buf[i] = '\0';
    if (val == 0) buf[--i] = '0';
    while (val > 0) {
        buf[--i] = (char)('0' + (val % 10));
        val /= 10;
    }
    safe_write_str(&buf[i]);
}

static void safe_write_hex64(uint64_t val) {
    char buf[19];
    buf[0] = '0';
    buf[1] = 'x';
    for (int i = 0; i < 16; i++) {
        uint8_t nib = (uint8_t)((val >> ((15 - i) * 4)) & 0xFu);
        buf[2 + i] = (char)(nib < 10 ? ('0' + nib) : ('A' + (nib - 10)));
    }
    buf[18] = '\0';
    safe_write_str(buf);
}

static void safe_write_arm_ctx(void) {
    safe_write_str(" | SP=");
    safe_write_hex64(g_tls_arm_ctx.sp);
    safe_write_str(" PC=");
    safe_write_hex64(g_tls_arm_ctx.pc);
    safe_write_str(" NZCV=");
    safe_write_hex64(g_tls_arm_ctx.nzcv);
    for (int i = 0; i < 31; i++) {
        safe_write_str(" X");
        safe_write_u32_dec((uint32_t)i);
        safe_write_str("=");
        safe_write_hex64(g_tls_arm_ctx.x[i]);
    }
    safe_write_str("\n");
}

#ifdef _WIN32
static void safe_write_hex32(uint32_t val) {
    char buf[11];
    buf[0] = '0';
    buf[1] = 'x';
    for (int i = 0; i < 8; i++) {
        uint8_t nib = (uint8_t)((val >> ((7 - i) * 4)) & 0xFu);
        buf[2 + i] = (char)(nib < 10 ? ('0' + nib) : ('A' + (nib - 10)));
    }
    buf[10] = '\0';
    safe_write_str(buf);
}

static LONG WINAPI recomp_win32_exception_filter(EXCEPTION_POINTERS *ep) {
    uint32_t exc_code = (ep && ep->ExceptionRecord) ? (uint32_t)ep->ExceptionRecord->ExceptionCode : 0u;
    uint64_t host_rip = (ep && ep->ContextRecord) ? (uint64_t)ep->ContextRecord->Rip : 0ULL;
    int has_fault = (ep && ep->ExceptionRecord && ep->ExceptionRecord->NumberParameters >= 2);
    uint64_t fault_addr = has_fault ? (uint64_t)ep->ExceptionRecord->ExceptionInformation[1] : 0ULL;
    uint64_t host_off = (g_module_base && host_rip >= g_module_base) ? (host_rip - g_module_base) : host_rip;
    uint64_t arm_pc = dual_unwinder_lookup_arm_pc(g_pc_table, g_pc_count, host_off);
    if (arm_pc == 0) arm_pc = g_tls_arm_ctx.pc;

    safe_write_str("[RecompDeck Crash Forensics] exc=");
    safe_write_hex32(exc_code);
    safe_write_str(" RIP=");
    safe_write_hex64(host_rip);
    if (has_fault) {
        safe_write_str(" fault=");
        safe_write_hex64(fault_addr);
        if (g_guest_arena_base != 0 &&
            fault_addr >= (uint64_t)g_guest_arena_base &&
            fault_addr - (uint64_t)g_guest_arena_base < g_guest_arena_size) {
            safe_write_str(" (guest+");
            safe_write_hex64(fault_addr - (uint64_t)g_guest_arena_base);
            safe_write_str(")");
        }
    }
    safe_write_str(" -> ARM64 ");
    safe_write_hex64(arm_pc);
    safe_write_arm_ctx();
    return EXCEPTION_CONTINUE_SEARCH;
}

void dual_unwinder_install_handlers(void) {
    SetUnhandledExceptionFilter(recomp_win32_exception_filter);
}
#else
static void crash_signal_handler(int sig, siginfo_t *info, void *ucontext_raw) {
    (void)info;
    uint64_t host_rip = 0;
#if defined(__x86_64__)
    if (ucontext_raw) {
        ucontext_t *uc = (ucontext_t *)ucontext_raw;
        host_rip = (uint64_t)uc->uc_mcontext.gregs[REG_RIP];
    }
#else
    (void)ucontext_raw;
#endif
    uint64_t host_off = (g_module_base && host_rip >= g_module_base) ? (host_rip - g_module_base) : host_rip;
    uint64_t arm_pc = dual_unwinder_lookup_arm_pc(g_pc_table, g_pc_count, host_off);
    if (arm_pc == 0) arm_pc = g_tls_arm_ctx.pc;

    safe_write_str("[RecompDeck Crash Forensics] libgame.so+");
    safe_write_hex64(host_off);
    safe_write_str(" -> ARM64 ");
    safe_write_hex64(arm_pc);
    safe_write_arm_ctx();
    _exit(128 + sig);
}

void dual_unwinder_install_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = crash_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGABRT, &sa, NULL);
}
#endif
