/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "hle_services.h"
#include <pthread.h>
#include <stdio.h>
#include <string.h>

/* FileSystem CMIF service + RomFS host bridge. */
static pthread_mutex_t g_fs_mtx = PTHREAD_MUTEX_INITIALIZER;
static char g_romfs_root[512] = {0};
static char g_fs_active_relpath[256] = {0};

void hle_fs_reset_state(void) {
    pthread_mutex_lock(&g_fs_mtx);
    g_fs_active_relpath[0] = '\0';
    pthread_mutex_unlock(&g_fs_mtx);
}

void hle_fs_set_romfs_root(const char *root_dir) {
    pthread_mutex_lock(&g_fs_mtx);
    if (!root_dir) {
        g_romfs_root[0] = '\0';
    } else {
        snprintf(g_romfs_root, sizeof(g_romfs_root), "%s", root_dir);
    }
    pthread_mutex_unlock(&g_fs_mtx);
}

static int hle_fs_build_path(const char *rel_path, char *full_path, size_t cap) {
    if (!rel_path || !full_path || cap == 0u) return -1;
    if (rel_path[0] == '/' || rel_path[0] == '\\' || strstr(rel_path, "..") != NULL) return -1;
    pthread_mutex_lock(&g_fs_mtx);
    int has_root = (g_romfs_root[0] != '\0');
    int n = has_root ? snprintf(full_path, cap, "%s/%s", g_romfs_root, rel_path) : -1;
    pthread_mutex_unlock(&g_fs_mtx);
    if (!has_root || n <= 0 || (size_t)n >= cap) return -1;
    return 0;
}

static int64_t hle_fs_file_size(const char *rel_path) {
    char full_path[1024];
    if (hle_fs_build_path(rel_path, full_path, sizeof(full_path)) != 0) return 0;
    FILE *fp = fopen(full_path, "rb");
    if (!fp) return 0;
    int64_t sz = 0;
    if (fseeko(fp, 0, SEEK_END) == 0) {
        off_t pos = ftello(fp);
        if (pos > 0) sz = (int64_t)pos;
    }
    fclose(fp);
    return sz;
}

int64_t hle_fs_read_file(const char *rel_path, void *dst, uint64_t offset, size_t size) {
    if (!dst || size == 0u) return -1;
    char full_path[1024];
    if (hle_fs_build_path(rel_path, full_path, sizeof(full_path)) != 0) return -1;
    FILE *fp = fopen(full_path, "rb");
    if (!fp) return -1;
    if (fseeko(fp, (off_t)offset, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    size_t got = fread(dst, 1, size, fp);
    fclose(fp);
    return (int64_t)got;
}

int hle_svc_fs_dispatch(HleCmifCtx *ctx) {
    uint32_t handle = ctx->handle;
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (handle == HLE_HANDLE_FSP_SRV) {
        if (cmd_id == 1u || cmd_id == 1006u) {
            *ctx->out_result = 0u;
        } else if (cmd_id == 18u || cmd_id == 51u || cmd_id == 200u || cmd_id == 202u) {
            *ctx->out_handle = HLE_HANDLE_FS_STORAGE;
        } else if (cmd_id == 1005u) {
            uint32_t mode = 0u;
            memcpy(payload, &mode, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 1011u) {
            uint32_t vals[2] = { 0u, 0u };
            memcpy(payload, vals, 8);
            *ctx->payload_sz = 8u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_FS_STORAGE) {
        uint8_t *gb = hle_internal_guest_base();
        if (cmd_id == 1u && ctx->off + 24u <= ctx->tls_len) {
            uint64_t path_va = 0;
            memcpy(&path_va, ctx->tls_buf + ctx->off + 16u, 8);
            char relpath[sizeof(g_fs_active_relpath)];
            size_t pi = 0;
            while (pi < sizeof(relpath) - 1u && hle_internal_guest_range_ok(path_va + pi, 1u)) {
                char c = (char)gb[path_va + pi];
                relpath[pi++] = c;
                if (c == '\0') break;
            }
            relpath[pi] = '\0';
            pthread_mutex_lock(&g_fs_mtx);
            memcpy(g_fs_active_relpath, relpath, sizeof(g_fs_active_relpath));
            pthread_mutex_unlock(&g_fs_mtx);
        } else if (cmd_id == 0u && ctx->nb > 0u && ctx->off + 32u <= ctx->tls_len) {
            uint64_t foff = 0, fsz = 0;
            memcpy(&foff, ctx->tls_buf + ctx->off + 16u, 8);
            memcpy(&fsz, ctx->tls_buf + ctx->off + 24u, 8);
            const HleIpcBuf *ob = &ctx->b_bufs[0];
            uint64_t max_len = (fsz < ob->size) ? fsz : ob->size;
            char relpath[sizeof(g_fs_active_relpath)];
            pthread_mutex_lock(&g_fs_mtx);
            memcpy(relpath, g_fs_active_relpath, sizeof(relpath));
            pthread_mutex_unlock(&g_fs_mtx);
            if (max_len > 0ULL && max_len < (1ULL << 26) &&
                hle_internal_guest_range_ok(ob->addr, max_len)) {
                (void)hle_fs_read_file(relpath, gb + ob->addr, foff, (size_t)max_len);
            }
            *ctx->out_result = 0u;
        } else if (cmd_id == 0u && ctx->off + 40u <= ctx->tls_len) {
            uint64_t foff = 0, fsz = 0, dst_va = 0;
            memcpy(&foff, ctx->tls_buf + ctx->off + 16u, 8);
            memcpy(&fsz, ctx->tls_buf + ctx->off + 24u, 8);
            memcpy(&dst_va, ctx->tls_buf + ctx->off + 32u, 8);
            char relpath[sizeof(g_fs_active_relpath)];
            pthread_mutex_lock(&g_fs_mtx);
            memcpy(relpath, g_fs_active_relpath, sizeof(relpath));
            pthread_mutex_unlock(&g_fs_mtx);
            uint64_t got = 0;
            if (fsz > 0 && fsz < (1ULL << 26) && hle_internal_guest_range_ok(dst_va, fsz)) {
                int64_t r = hle_fs_read_file(relpath, gb + dst_va, foff, (size_t)fsz);
                if (r > 0) got = (uint64_t)r;
            }
            memcpy(payload, &got, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 4u) {
            char relpath[sizeof(g_fs_active_relpath)];
            pthread_mutex_lock(&g_fs_mtx);
            memcpy(relpath, g_fs_active_relpath, sizeof(relpath));
            pthread_mutex_unlock(&g_fs_mtx);
            int64_t fsz = hle_fs_file_size(relpath);
            uint64_t sz_val = (fsz > 0) ? (uint64_t)fsz : 0ULL;
            memcpy(payload, &sz_val, 8);
            *ctx->payload_sz = 8u;
        }
        return 1;
    }

    return 0;
}
