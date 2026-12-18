/* SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "hle_services.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_BINARY
#define O_BINARY 0
#endif

#ifdef _WIN32
static ssize_t fs_win32_pread(int fd, void *dst, size_t len, uint64_t offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    DWORD to_read = (len > 0x10000000u) ? 0x10000000u : (DWORD)len;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(offset & 0xFFFFFFFFULL);
    ov.OffsetHigh = (DWORD)(offset >> 32);
    DWORD got = 0;
    if (!ReadFile(h, dst, to_read, &got, &ov)) {
        if (GetLastError() == ERROR_HANDLE_EOF) {
            return 0;
        }
        errno = EIO;
        return -1;
    }
    return (ssize_t)got;
}

static ssize_t fs_win32_pwrite(int fd, const void *src, size_t len, uint64_t offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    DWORD to_write = (len > 0x10000000u) ? 0x10000000u : (DWORD)len;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(offset & 0xFFFFFFFFULL);
    ov.OffsetHigh = (DWORD)(offset >> 32);
    DWORD put = 0;
    if (!WriteFile(h, src, to_write, &put, &ov)) {
        errno = EIO;
        return -1;
    }
    return (ssize_t)put;
}
#endif

/* Forward declarations for symbols introduced alongside kernel-author's integration. */
void hle_fs_set_save_root(const char *save_dir);
int hle_fs_close_handle(uint32_t handle);
int hle_fs_flush_all(void);

/* Horizon FS (module 2) Result codes. */
#define FS_RESULT_OK                    0u
#define FS_RESULT_PATH_NOT_FOUND        0x202u
#define FS_RESULT_PATH_ALREADY_EXISTS   0x402u
#define FS_RESULT_TARGET_LOCKED         0xE02u
#define FS_RESULT_DIR_NOT_EMPTY         0x1002u
#define FS_RESULT_UNSUPPORTED           0x177202u
#define FS_RESULT_INVALID_ARGUMENT      0x2EE202u
#define FS_RESULT_INVALID_OFFSET        0x2EE402u
#define FS_RESULT_INVALID_SIZE          0x2EE602u
#define FS_RESULT_OUT_OF_RANGE          0x307002u

/* Dynamic FS handle range coordinated with hle_kernel.c (0x5000..0x5FFF). */
#define FS_HANDLE_BASE                  0x5000u
#define FS_HANDLE_MAX                   0x5FFFu
#define FS_MAX_HANDLES                  256u
#define FS_MAX_PATH                     1024u
#define FSP_PATH_SIZE                   0x301u
#define FS_DIR_ENTRY_SIZE               0x310u

#define ROMFS_HEADER_SIZE               0x50ULL
#define ROMFS_DATA_OFFSET               0x200ULL
#define ROMFS_ENTRY_EMPTY               0xFFFFFFFFu
#define ROMFS_FD_CACHE_CAP              32u

static pthread_mutex_t g_fs_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_romfs_io_mtx = PTHREAD_MUTEX_INITIALIZER;

static char g_romfs_root[512] = {0};
static char g_save_root[512] = {0};
static char g_fs_active_relpath[256] = {0};

/* =========================================================================
 * Path helpers & recursive directory operations
 * ========================================================================= */

static int fs_mkdir_p(const char *dir_path) {
    if (!dir_path || dir_path[0] == '\0') return -1;
    char buf[FS_MAX_PATH];
    size_t len = strlen(dir_path);
    if (len >= sizeof(buf)) return -1;
    memcpy(buf, dir_path, len + 1u);

    for (size_t i = 1; i < len; i++) {
        if (buf[i] == '/'
#ifdef _WIN32
            || buf[i] == '\\'
#endif
        ) {
#ifdef _WIN32
            if (i == 2 && buf[1] == ':') {
                continue;
            }
#endif
            char saved = buf[i];
            buf[i] = '\0';
            if (mkdir(buf, 0755) != 0 && errno != EEXIST) {
                return -1;
            }
            buf[i] = saved;
        }
    }
    if (mkdir(buf, 0755) != 0 && errno != EEXIST) {
        return -1;
    }
    return 0;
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

static int fs_sanitize_fsp_path(const char *raw, char *out_rel, size_t cap) {
    if (!raw || !out_rel || cap == 0u) return -1;
    const char *p = raw;

    /* Strip optional Horizon mount prefix if present (e.g. "save:/foo" -> "/foo"). */
    const char *colon = strchr(p, ':');
    if (colon && colon > p && colon[1] == '/') {
        p = colon + 1;
    }

    while (*p == '/') p++;

    if (strchr(p, '\\') != NULL) return -1;
    if (strstr(p, "..") != NULL) return -1;

    size_t len = strnlen(p, cap);
    if (len >= cap) return -1;
    memcpy(out_rel, p, len);
    out_rel[len] = '\0';

    /* Strip trailing slashes except empty root. */
    while (len > 0u && out_rel[len - 1u] == '/') {
        out_rel[--len] = '\0';
    }
    return 0;
}

static int fs_join_root_path(const char *root, const char *raw_fsp, char *out_full, size_t cap, int *out_is_root) {
    if (!root || root[0] == '\0' || !out_full || cap == 0u) return -1;
    char rel[FSP_PATH_SIZE];
    if (fs_sanitize_fsp_path(raw_fsp, rel, sizeof(rel)) != 0) return -1;
    if (rel[0] == '\0') {
        if (out_is_root) *out_is_root = 1;
        int n = snprintf(out_full, cap, "%s", root);
        return (n > 0 && (size_t)n < cap) ? 0 : -1;
    }
    if (out_is_root) *out_is_root = 0;
    int n = snprintf(out_full, cap, "%s/%s", root, rel);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static uint32_t fs_errno_to_result(int err) {
    switch (err) {
        case EEXIST:    return FS_RESULT_PATH_ALREADY_EXISTS;
        case ENOTEMPTY: return FS_RESULT_DIR_NOT_EMPTY;
        case EACCES:
        case EPERM:     return FS_RESULT_TARGET_LOCKED;
        default:        return FS_RESULT_PATH_NOT_FOUND;
    }
}

#ifdef _WIN32
static int fs_remove_children_recursive(const char *dir_path) {
    DIR *d = opendir(dir_path);
    if (!d) return -1;

    int rc = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        char child[FS_MAX_PATH];
        int n = snprintf(child, sizeof(child), "%s/%s", dir_path, ent->d_name);
        if (n <= 0 || (size_t)n >= sizeof(child)) {
            rc = -1;
            continue;
        }
        struct stat st;
        if (stat(child, &st) != 0) {
            rc = -1;
            continue;
        }
        if (S_ISDIR(st.st_mode)) {
            if (fs_remove_children_recursive(child) != 0 || rmdir(child) != 0) {
                rc = -1;
            }
        } else {
            if (unlink(child) != 0) {
                rc = -1;
            }
        }
    }
    closedir(d);
    return rc;
}
#else
static int fs_remove_children_recursive_fd(int dir_fd) {
    DIR *d = fdopendir(dir_fd);
    if (!d) {
        close(dir_fd);
        return -1;
    }

    int rc = 0;
    int dfd = dirfd(d);
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        int sub_fd = openat(dfd, ent->d_name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (sub_fd >= 0) {
            if (fs_remove_children_recursive_fd(sub_fd) != 0 ||
                unlinkat(dfd, ent->d_name, AT_REMOVEDIR) != 0) {
                rc = -1;
            }
        } else if (errno == ENOTDIR || errno == ELOOP) {
            if (unlinkat(dfd, ent->d_name, 0) != 0) {
                rc = -1;
            }
        } else {
            rc = -1;
        }
    }
    closedir(d);
    return rc;
}

static int fs_remove_children_recursive(const char *dir_path) {
    int dir_fd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) return -1;
    return fs_remove_children_recursive_fd(dir_fd);
}
#endif

static void fs_resolve_save_root(char *out, size_t cap) {
    pthread_mutex_lock(&g_fs_mtx);
    if (g_save_root[0] != '\0') {
        snprintf(out, cap, "%s", g_save_root);
        pthread_mutex_unlock(&g_fs_mtx);
        return;
    }
    pthread_mutex_unlock(&g_fs_mtx);

    const char *env = getenv("RECOMPDECK_SAVE_DIR");
    if (env && env[0] != '\0') {
        snprintf(out, cap, "%s", env);
        return;
    }
#ifdef _WIN32
    const char *tmp = getenv("TEMP");
    snprintf(out, cap, "%s/recompdeck_save", (tmp && tmp[0] != '\0') ? tmp : ".");
#else
    snprintf(out, cap, "/tmp/recompdeck_save");
#endif
}

/* =========================================================================
 * Horizon RomFS Level-3 Virtual Synthesizer + Direct .bin/.romfs Backing
 * ========================================================================= */

typedef enum {
    ROMFS_BACKING_NONE = 0,
    ROMFS_BACKING_BIN,
    ROMFS_BACKING_SYNTH
} RomfsBackingMode;

typedef struct {
    uint32_t parent_idx;
    uint32_t dir_meta_off;
} RomfsDirNode;

typedef struct {
    uint64_t img_start;
    uint64_t size;
    uint32_t dir_idx;
    uint32_t file_meta_off;
} RomfsFileSpan;

typedef struct {
    int valid;
    uint32_t span_idx;
    int fd;
    uint32_t in_use;
    uint64_t tick;
} RomfsFdCacheSlot;

typedef struct {
    RomfsBackingMode mode;
    char root_path[512];

    /* ROMFS_BACKING_BIN */
    int bin_fd;
    uint64_t bin_size;

    /* ROMFS_BACKING_SYNTH */
    uint8_t hdr[ROMFS_HEADER_SIZE];
    uint64_t dir_hash_off;
    uint64_t dir_hash_sz;
    uint64_t dir_meta_off;
    uint64_t dir_meta_sz;
    uint64_t file_hash_off;
    uint64_t file_hash_sz;
    uint64_t file_meta_off;
    uint64_t file_meta_sz;
    uint64_t total_size;

    uint32_t *dir_hash;
    uint8_t *dir_meta;
    uint32_t *file_hash;
    uint8_t *file_meta;

    RomfsDirNode *dirs;
    uint32_t num_dirs;
    RomfsFileSpan *spans;
    uint32_t num_spans;

    RomfsFdCacheSlot fd_cache[ROMFS_FD_CACHE_CAP];
    uint64_t lru_tick;
} RomfsImage;

static RomfsImage g_romfs_img = { .mode = ROMFS_BACKING_NONE, .bin_fd = -1 };
static int g_romfs_dirty = 1;

static void romfs_image_unload_locked(void) {
    pthread_mutex_lock(&g_romfs_io_mtx);
    for (size_t i = 0; i < ROMFS_FD_CACHE_CAP; i++) {
        if (g_romfs_img.fd_cache[i].valid && g_romfs_img.fd_cache[i].fd >= 0) {
            close(g_romfs_img.fd_cache[i].fd);
        }
    }
    if (g_romfs_img.bin_fd >= 0) {
        close(g_romfs_img.bin_fd);
    }
    free(g_romfs_img.dir_hash);
    free(g_romfs_img.dir_meta);
    free(g_romfs_img.file_hash);
    free(g_romfs_img.file_meta);
    free(g_romfs_img.dirs);
    free(g_romfs_img.spans);
    memset(&g_romfs_img, 0, sizeof(g_romfs_img));
    g_romfs_img.mode = ROMFS_BACKING_NONE;
    g_romfs_img.bin_fd = -1;
    pthread_mutex_unlock(&g_romfs_io_mtx);
}

static uint32_t romfs_calc_hash_table_size(uint32_t num_entries) {
    uint32_t sz = num_entries;
    if (sz < 3u) return 3u;
    if (sz < 19u) return sz | 1u;
    while ((sz % 2u) == 0u || (sz % 3u) == 0u || (sz % 5u) == 0u ||
           (sz % 7u) == 0u || (sz % 11u) == 0u || (sz % 13u) == 0u || (sz % 17u) == 0u) {
        sz++;
    }
    return sz;
}

static uint32_t romfs_calc_path_hash(uint32_t parent_meta_off, const char *name, uint32_t name_len) {
    uint32_t h = parent_meta_off ^ 123456789u;
    for (uint32_t i = 0; i < name_len; i++) {
        h = (h >> 5) | (h << 27);
        h ^= (uint8_t)name[i];
    }
    return h;
}

typedef struct {
    uint32_t parent_idx;
    uint32_t first_child;
    uint32_t next_sibling;
    uint32_t first_file;
    uint32_t dir_meta_off;
    uint32_t name_off;
    uint32_t name_len;
} RomfsDirBuild;

typedef struct {
    uint32_t dir_idx;
    uint32_t next_file;
    uint32_t file_meta_off;
    uint32_t name_off;
    uint32_t name_len;
    uint64_t data_off;
    uint64_t size;
} RomfsFileBuild;

typedef struct {
    int is_dir;
    uint32_t name_off;
    uint32_t name_len;
    uint64_t size;
} RomfsScanEnt;

typedef struct {
    RomfsDirBuild *dirs;
    uint32_t num_dirs;
    uint32_t cap_dirs;

    RomfsFileBuild *files;
    uint32_t num_files;
    uint32_t cap_files;

    char *name_arena;
    size_t name_used;
    size_t name_cap;
} RomfsBuildCtx;

static const char *g_sort_name_arena = NULL;

static int romfs_cmp_scan_ent(const void *a, const void *b) {
    const RomfsScanEnt *ea = (const RomfsScanEnt *)a;
    const RomfsScanEnt *eb = (const RomfsScanEnt *)b;
    return strcmp(g_sort_name_arena + ea->name_off, g_sort_name_arena + eb->name_off);
}

static uint32_t romfs_arena_push_name(RomfsBuildCtx *bc, const char *name, uint32_t len) {
    size_t need = bc->name_used + (size_t)len + 1u;
    if (need > bc->name_cap) {
        size_t new_cap = bc->name_cap ? bc->name_cap * 2u : 65536u;
        while (new_cap < need) new_cap *= 2u;
        char *nb = (char *)realloc(bc->name_arena, new_cap);
        if (!nb) return UINT32_MAX;
        bc->name_arena = nb;
        bc->name_cap = new_cap;
    }
    uint32_t off = (uint32_t)bc->name_used;
    memcpy(bc->name_arena + off, name, len);
    bc->name_arena[off + len] = '\0';
    bc->name_used = need;
    return off;
}

static uint32_t romfs_push_dir(RomfsBuildCtx *bc, uint32_t parent_idx, uint32_t name_off, uint32_t name_len) {
    if (bc->num_dirs == bc->cap_dirs) {
        uint32_t nc = bc->cap_dirs ? bc->cap_dirs * 2u : 256u;
        RomfsDirBuild *nd = (RomfsDirBuild *)realloc(bc->dirs, (size_t)nc * sizeof(*nd));
        if (!nd) return UINT32_MAX;
        bc->dirs = nd;
        bc->cap_dirs = nc;
    }
    uint32_t idx = bc->num_dirs++;
    RomfsDirBuild *d = &bc->dirs[idx];
    d->parent_idx = parent_idx;
    d->first_child = UINT32_MAX;
    d->next_sibling = UINT32_MAX;
    d->first_file = UINT32_MAX;
    d->dir_meta_off = 0u;
    d->name_off = name_off;
    d->name_len = name_len;
    return idx;
}

static uint32_t romfs_push_file(RomfsBuildCtx *bc, uint32_t dir_idx, uint32_t name_off, uint32_t name_len, uint64_t size) {
    if (bc->num_files == bc->cap_files) {
        uint32_t nc = bc->cap_files ? bc->cap_files * 2u : 1024u;
        RomfsFileBuild *nf = (RomfsFileBuild *)realloc(bc->files, (size_t)nc * sizeof(*nf));
        if (!nf) return UINT32_MAX;
        bc->files = nf;
        bc->cap_files = nc;
    }
    uint32_t idx = bc->num_files++;
    RomfsFileBuild *f = &bc->files[idx];
    f->dir_idx = dir_idx;
    f->next_file = UINT32_MAX;
    f->file_meta_off = 0u;
    f->name_off = name_off;
    f->name_len = name_len;
    f->data_off = 0ULL;
    f->size = size;
    return idx;
}

static int romfs_build_dir_host_path(
    const char *root_path,
    const RomfsDirBuild *dirs,
    const char *name_arena,
    uint32_t dir_idx,
    char *out,
    size_t cap
) {
    uint32_t stack[64];
    size_t depth = 0u;
    uint32_t cur = dir_idx;
    while (cur != 0u && cur != UINT32_MAX) {
        if (depth >= 64u) return -1;
        stack[depth++] = cur;
        cur = dirs[cur].parent_idx;
    }

    size_t pos = 0u;
    int n = snprintf(out, cap, "%s", root_path);
    if (n <= 0 || (size_t)n >= cap) return -1;
    pos = (size_t)n;

    while (depth > 0u) {
        uint32_t di = stack[--depth];
        const char *seg = name_arena + dirs[di].name_off;
        uint32_t slen = dirs[di].name_len;
        if (pos + 1u + slen >= cap) return -1;
        out[pos++] = '/';
        memcpy(out + pos, seg, slen);
        pos += slen;
        out[pos] = '\0';
    }
    return 0;
}

static int romfs_build_from_dir(const char *root_path, RomfsImage *img) {
    RomfsBuildCtx bc;
    memset(&bc, 0, sizeof(bc));

    uint32_t root_name_off = romfs_arena_push_name(&bc, "", 0u);
    if (root_name_off == UINT32_MAX || romfs_push_dir(&bc, UINT32_MAX, root_name_off, 0u) == UINT32_MAX) {
        free(bc.name_arena);
        free(bc.dirs);
        free(bc.files);
        return -1;
    }

    uint32_t *queue = (uint32_t *)malloc(256u * sizeof(uint32_t));
    uint32_t q_cap = 256u;
    uint32_t q_head = 0u;
    uint32_t q_tail = 0u;
    if (!queue) {
        free(bc.name_arena);
        free(bc.dirs);
        free(bc.files);
        return -1;
    }
    queue[q_tail++] = 0u;

    RomfsScanEnt *ents = NULL;
    size_t ents_cap = 0u;

    while (q_head < q_tail) {
        uint32_t dir_idx = queue[q_head++];
        char dir_path[2048];
        if (romfs_build_dir_host_path(root_path, bc.dirs, bc.name_arena, dir_idx, dir_path, sizeof(dir_path)) != 0) {
            continue;
        }
        DIR *dp = opendir(dir_path);
        if (!dp) continue;
#ifndef _WIN32
        int dfd = dirfd(dp);
#endif

        size_t ents_cnt = 0u;
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
            struct stat st;
#ifdef _WIN32
            char ent_path[2304];
            int epn = snprintf(ent_path, sizeof(ent_path), "%s/%s", dir_path, de->d_name);
            if (epn <= 0 || (size_t)epn >= sizeof(ent_path) || stat(ent_path, &st) != 0) continue;
#else
            if (fstatat(dfd, de->d_name, &st, 0) != 0) continue;
#endif
            int is_dir = S_ISDIR(st.st_mode) ? 1 : 0;
            if (!is_dir && !S_ISREG(st.st_mode)) continue;

            uint32_t nlen = (uint32_t)strlen(de->d_name);
            uint32_t noff = romfs_arena_push_name(&bc, de->d_name, nlen);
            if (noff == UINT32_MAX) break;

            if (ents_cnt == ents_cap) {
                size_t ncap = ents_cap ? ents_cap * 2u : 256u;
                RomfsScanEnt *ne = (RomfsScanEnt *)realloc(ents, ncap * sizeof(*ne));
                if (!ne) break;
                ents = ne;
                ents_cap = ncap;
            }
            ents[ents_cnt].is_dir = is_dir;
            ents[ents_cnt].name_off = noff;
            ents[ents_cnt].name_len = nlen;
            ents[ents_cnt].size = is_dir ? 0ULL : (uint64_t)st.st_size;
            ents_cnt++;
        }
        closedir(dp);

        if (ents_cnt > 1u) {
            g_sort_name_arena = bc.name_arena;
            qsort(ents, ents_cnt, sizeof(*ents), romfs_cmp_scan_ent);
        }

        uint32_t prev_child = UINT32_MAX;
        uint32_t prev_file = UINT32_MAX;
        for (size_t i = 0; i < ents_cnt; i++) {
            if (ents[i].is_dir) {
                uint32_t cidx = romfs_push_dir(&bc, dir_idx, ents[i].name_off, ents[i].name_len);
                if (cidx == UINT32_MAX) continue;
                if (prev_child == UINT32_MAX) {
                    bc.dirs[dir_idx].first_child = cidx;
                } else {
                    bc.dirs[prev_child].next_sibling = cidx;
                }
                prev_child = cidx;
                if (q_tail == q_cap) {
                    uint32_t nq = q_cap * 2u;
                    uint32_t *nqp = (uint32_t *)realloc(queue, (size_t)nq * sizeof(uint32_t));
                    if (!nqp) continue;
                    queue = nqp;
                    q_cap = nq;
                }
                queue[q_tail++] = cidx;
            } else {
                uint32_t fidx = romfs_push_file(&bc, dir_idx, ents[i].name_off, ents[i].name_len, ents[i].size);
                if (fidx == UINT32_MAX) continue;
                if (prev_file == UINT32_MAX) {
                    bc.dirs[dir_idx].first_file = fidx;
                } else {
                    bc.files[prev_file].next_file = fidx;
                }
                prev_file = fidx;
            }
        }
    }
    free(ents);
    free(queue);

    /* Pass 2: assign metadata offsets & file data offsets. */
    uint32_t dir_meta_sz = 0u;
    for (uint32_t i = 0; i < bc.num_dirs; i++) {
        bc.dirs[i].dir_meta_off = dir_meta_sz;
        dir_meta_sz += 24u + ((bc.dirs[i].name_len + 3u) & ~3u);
    }

    uint32_t file_meta_sz = 0u;
    uint64_t cur_data_off = 0ULL;
    for (uint32_t i = 0; i < bc.num_files; i++) {
        bc.files[i].file_meta_off = file_meta_sz;
        file_meta_sz += 32u + ((bc.files[i].name_len + 3u) & ~3u);
        cur_data_off = (cur_data_off + 15ULL) & ~15ULL;
        bc.files[i].data_off = cur_data_off;
        cur_data_off += bc.files[i].size;
    }

    uint32_t dir_buckets = romfs_calc_hash_table_size(bc.num_dirs);
    uint32_t file_buckets = romfs_calc_hash_table_size(bc.num_files);

    uint64_t tables_base = (ROMFS_DATA_OFFSET + cur_data_off + 15ULL) & ~15ULL;
    uint64_t dir_hash_sz = (uint64_t)dir_buckets * 4ULL;
    uint64_t file_hash_sz = (uint64_t)file_buckets * 4ULL;

    img->dir_hash_off = tables_base;
    img->dir_hash_sz = dir_hash_sz;
    img->dir_meta_off = img->dir_hash_off + dir_hash_sz;
    img->dir_meta_sz = (uint64_t)dir_meta_sz;
    img->file_hash_off = img->dir_meta_off + img->dir_meta_sz;
    img->file_hash_sz = file_hash_sz;
    img->file_meta_off = img->file_hash_off + file_hash_sz;
    img->file_meta_sz = (uint64_t)file_meta_sz;
    img->total_size = img->file_meta_off + img->file_meta_sz;

    img->dir_hash = (uint32_t *)malloc((size_t)dir_hash_sz);
    img->dir_meta = (uint8_t *)calloc(1u, dir_meta_sz ? dir_meta_sz : 1u);
    img->file_hash = (uint32_t *)malloc((size_t)file_hash_sz);
    img->file_meta = (uint8_t *)calloc(1u, file_meta_sz ? file_meta_sz : 1u);
    img->dirs = (RomfsDirNode *)malloc((size_t)bc.num_dirs * sizeof(RomfsDirNode));
    img->spans = bc.num_files ? (RomfsFileSpan *)malloc((size_t)bc.num_files * sizeof(RomfsFileSpan)) : NULL;

    if (!img->dir_hash || !img->dir_meta || !img->file_hash || !img->file_meta ||
        !img->dirs || (bc.num_files && !img->spans)) {
        free(bc.name_arena);
        free(bc.dirs);
        free(bc.files);
        return -1;
    }

    for (uint32_t i = 0; i < dir_buckets; i++) img->dir_hash[i] = ROMFS_ENTRY_EMPTY;
    for (uint32_t i = 0; i < file_buckets; i++) img->file_hash[i] = ROMFS_ENTRY_EMPTY;

    for (uint32_t i = 0; i < bc.num_dirs; i++) {
        const RomfsDirBuild *d = &bc.dirs[i];
        uint32_t parent_mo = (d->parent_idx == UINT32_MAX) ? 0u : bc.dirs[d->parent_idx].dir_meta_off;
        uint32_t sib_mo = (d->next_sibling == UINT32_MAX) ? ROMFS_ENTRY_EMPTY : bc.dirs[d->next_sibling].dir_meta_off;
        uint32_t child_mo = (d->first_child == UINT32_MAX) ? ROMFS_ENTRY_EMPTY : bc.dirs[d->first_child].dir_meta_off;
        uint32_t file_mo = (d->first_file == UINT32_MAX) ? ROMFS_ENTRY_EMPTY : bc.files[d->first_file].file_meta_off;

        const char *name = bc.name_arena + d->name_off;
        uint32_t b = romfs_calc_path_hash(parent_mo, name, d->name_len) % dir_buckets;
        uint32_t hash_next = img->dir_hash[b];
        img->dir_hash[b] = d->dir_meta_off;

        uint8_t *dst = img->dir_meta + d->dir_meta_off;
        memcpy(dst + 0x00, &parent_mo, 4);
        memcpy(dst + 0x04, &sib_mo, 4);
        memcpy(dst + 0x08, &child_mo, 4);
        memcpy(dst + 0x0C, &file_mo, 4);
        memcpy(dst + 0x10, &hash_next, 4);
        memcpy(dst + 0x14, &d->name_len, 4);
        if (d->name_len > 0u) memcpy(dst + 0x18, name, d->name_len);

        img->dirs[i].parent_idx = d->parent_idx;
        img->dirs[i].dir_meta_off = d->dir_meta_off;
    }

    for (uint32_t i = 0; i < bc.num_files; i++) {
        const RomfsFileBuild *f = &bc.files[i];
        uint32_t parent_mo = bc.dirs[f->dir_idx].dir_meta_off;
        uint32_t sib_mo = (f->next_file == UINT32_MAX) ? ROMFS_ENTRY_EMPTY : bc.files[f->next_file].file_meta_off;
        const char *name = bc.name_arena + f->name_off;

        uint32_t b = romfs_calc_path_hash(parent_mo, name, f->name_len) % file_buckets;
        uint32_t hash_next = img->file_hash[b];
        img->file_hash[b] = f->file_meta_off;

        uint8_t *dst = img->file_meta + f->file_meta_off;
        memcpy(dst + 0x00, &parent_mo, 4);
        memcpy(dst + 0x04, &sib_mo, 4);
        memcpy(dst + 0x08, &f->data_off, 8);
        memcpy(dst + 0x10, &f->size, 8);
        memcpy(dst + 0x18, &hash_next, 4);
        memcpy(dst + 0x1C, &f->name_len, 4);
        if (f->name_len > 0u) memcpy(dst + 0x20, name, f->name_len);

        img->spans[i].img_start = ROMFS_DATA_OFFSET + f->data_off;
        img->spans[i].size = f->size;
        img->spans[i].dir_idx = f->dir_idx;
        img->spans[i].file_meta_off = f->file_meta_off;
    }

    img->num_dirs = bc.num_dirs;
    img->num_spans = bc.num_files;
    snprintf(img->root_path, sizeof(img->root_path), "%s", root_path);

    uint64_t hdr_vals[10] = {
        ROMFS_HEADER_SIZE,
        img->dir_hash_off,
        img->dir_hash_sz,
        img->dir_meta_off,
        img->dir_meta_sz,
        img->file_hash_off,
        img->file_hash_sz,
        img->file_meta_off,
        img->file_meta_sz,
        ROMFS_DATA_OFFSET
    };
    memcpy(img->hdr, hdr_vals, sizeof(hdr_vals));
    img->mode = ROMFS_BACKING_SYNTH;

    free(bc.name_arena);
    free(bc.dirs);
    free(bc.files);
    return 0;
}

static int romfs_ensure_loaded(void) {
    pthread_mutex_lock(&g_fs_mtx);
    if (!g_romfs_dirty && g_romfs_img.mode != ROMFS_BACKING_NONE) {
        pthread_mutex_unlock(&g_fs_mtx);
        return 0;
    }
    char root_copy[512];
    snprintf(root_copy, sizeof(root_copy), "%s", g_romfs_root);
    romfs_image_unload_locked();

    if (root_copy[0] == '\0') {
        g_romfs_dirty = 0;
        pthread_mutex_unlock(&g_fs_mtx);
        return -1;
    }

    int rc = -1;
    int fd = open(root_copy, O_RDONLY | O_CLOEXEC | O_BINARY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0) {
            if (S_ISREG(st.st_mode)) {
                g_romfs_img.mode = ROMFS_BACKING_BIN;
                g_romfs_img.bin_fd = fd;
                g_romfs_img.bin_size = (uint64_t)st.st_size;
                snprintf(g_romfs_img.root_path, sizeof(g_romfs_img.root_path), "%s", root_copy);
                rc = 0;
            } else if (S_ISDIR(st.st_mode)) {
                close(fd);
                if (romfs_build_from_dir(root_copy, &g_romfs_img) == 0) {
                    rc = 0;
                } else {
                    romfs_image_unload_locked();
                }
            } else {
                close(fd);
            }
        } else {
            close(fd);
        }
    }
#ifdef _WIN32
    else {
        struct stat st;
        if (stat(root_copy, &st) == 0 && S_ISDIR(st.st_mode)) {
            if (romfs_build_from_dir(root_copy, &g_romfs_img) == 0) {
                rc = 0;
            } else {
                romfs_image_unload_locked();
            }
        }
    }
#endif
    g_romfs_dirty = 0;
    pthread_mutex_unlock(&g_fs_mtx);
    return rc;
}

static int romfs_build_span_host_path(const RomfsImage *img, uint32_t span_idx, char *out, size_t cap) {
    const RomfsFileSpan *sp = &img->spans[span_idx];
    uint32_t stack[64];
    size_t depth = 0u;
    uint32_t cur = sp->dir_idx;
    while (cur != 0u && cur != UINT32_MAX) {
        if (depth >= 64u) return -1;
        stack[depth++] = cur;
        cur = img->dirs[cur].parent_idx;
    }

    size_t pos = 0u;
    int n = snprintf(out, cap, "%s", img->root_path);
    if (n <= 0 || (size_t)n >= cap) return -1;
    pos = (size_t)n;

    while (depth > 0u) {
        uint32_t di = stack[--depth];
        const uint8_t *dm = img->dir_meta + img->dirs[di].dir_meta_off;
        uint32_t nlen = 0u;
        memcpy(&nlen, dm + 0x14, 4);
        if (pos + 1u + nlen >= cap) return -1;
        out[pos++] = '/';
        memcpy(out + pos, dm + 0x18, nlen);
        pos += nlen;
        out[pos] = '\0';
    }

    const uint8_t *fm = img->file_meta + sp->file_meta_off;
    uint32_t flen = 0u;
    memcpy(&flen, fm + 0x1C, 4);
    if (pos + 1u + flen >= cap) return -1;
    out[pos++] = '/';
    memcpy(out + pos, fm + 0x20, flen);
    pos += flen;
    out[pos] = '\0';
    return 0;
}

static int romfs_lru_acquire_fd(RomfsImage *img, uint32_t span_idx, int *out_transient) {
    *out_transient = 0;

    pthread_mutex_lock(&g_romfs_io_mtx);
    for (size_t i = 0; i < ROMFS_FD_CACHE_CAP; i++) {
        if (img->fd_cache[i].valid && img->fd_cache[i].span_idx == span_idx) {
            img->fd_cache[i].in_use++;
            img->fd_cache[i].tick = ++img->lru_tick;
            int fd = img->fd_cache[i].fd;
            pthread_mutex_unlock(&g_romfs_io_mtx);
            return fd;
        }
    }
    pthread_mutex_unlock(&g_romfs_io_mtx);

    char path[2048];
    if (romfs_build_span_host_path(img, span_idx, path, sizeof(path)) != 0) return -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_BINARY);
    if (fd < 0) return -1;

    pthread_mutex_lock(&g_romfs_io_mtx);
    /* Re-check in case another thread raced to open the same span. */
    for (size_t i = 0; i < ROMFS_FD_CACHE_CAP; i++) {
        if (img->fd_cache[i].valid && img->fd_cache[i].span_idx == span_idx) {
            img->fd_cache[i].in_use++;
            img->fd_cache[i].tick = ++img->lru_tick;
            int cached_fd = img->fd_cache[i].fd;
            pthread_mutex_unlock(&g_romfs_io_mtx);
            close(fd);
            return cached_fd;
        }
    }

    size_t target = ROMFS_FD_CACHE_CAP;
    uint64_t oldest_tick = UINT64_MAX;
    for (size_t i = 0; i < ROMFS_FD_CACHE_CAP; i++) {
        if (!img->fd_cache[i].valid) {
            target = i;
            break;
        }
        if (img->fd_cache[i].in_use == 0u && img->fd_cache[i].tick < oldest_tick) {
            oldest_tick = img->fd_cache[i].tick;
            target = i;
        }
    }

    if (target < ROMFS_FD_CACHE_CAP) {
        if (img->fd_cache[target].valid && img->fd_cache[target].fd >= 0) {
            close(img->fd_cache[target].fd);
        }
        img->fd_cache[target].valid = 1;
        img->fd_cache[target].span_idx = span_idx;
        img->fd_cache[target].fd = fd;
        img->fd_cache[target].in_use = 1u;
        img->fd_cache[target].tick = ++img->lru_tick;
    } else {
        *out_transient = 1;
    }
    pthread_mutex_unlock(&g_romfs_io_mtx);
    return fd;
}

static void romfs_lru_release_fd(RomfsImage *img, int fd, int is_transient) {
    if (fd < 0) return;
    if (is_transient) {
        close(fd);
        return;
    }
    pthread_mutex_lock(&g_romfs_io_mtx);
    for (size_t i = 0; i < ROMFS_FD_CACHE_CAP; i++) {
        if (img->fd_cache[i].valid && img->fd_cache[i].fd == fd && img->fd_cache[i].in_use > 0u) {
            img->fd_cache[i].in_use--;
            break;
        }
    }
    pthread_mutex_unlock(&g_romfs_io_mtx);
}

static int pread_exact(int fd, uint8_t *dst, size_t len, uint64_t offset) {
    size_t done = 0u;
    while (done < len) {
#ifdef _WIN32
        ssize_t r = fs_win32_pread(fd, dst + done, len - done, offset + done);
#else
        ssize_t r = pread(fd, dst + done, len - done, (off_t)(offset + done));
#endif
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static void romfs_copy_mem_slice(
    uint8_t *dst,
    uint64_t req_off,
    uint64_t req_end,
    const void *src,
    uint64_t region_off,
    uint64_t region_sz
) {
    if (region_sz == 0ULL || req_end <= region_off || req_off >= region_off + region_sz) return;
    uint64_t ov_start = (req_off > region_off) ? req_off : region_off;
    uint64_t ov_end = (req_end < region_off + region_sz) ? req_end : (region_off + region_sz);
    if (ov_end > ov_start) {
        memcpy(dst + (ov_start - req_off), (const uint8_t *)src + (ov_start - region_off), (size_t)(ov_end - ov_start));
    }
}

static uint32_t romfs_find_first_span(const RomfsImage *img, uint64_t offset) {
    uint32_t lo = 0u;
    uint32_t hi = img->num_spans;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        const RomfsFileSpan *sp = &img->spans[mid];
        if (sp->img_start + sp->size <= offset) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static int romfs_storage_get_size(uint64_t *out_size) {
    if (romfs_ensure_loaded() != 0) return -1;
    if (g_romfs_img.mode == ROMFS_BACKING_BIN) {
        *out_size = g_romfs_img.bin_size;
        return 0;
    }
    if (g_romfs_img.mode == ROMFS_BACKING_SYNTH) {
        *out_size = g_romfs_img.total_size;
        return 0;
    }
    return -1;
}

static int romfs_storage_read(uint8_t *dst, uint64_t offset, size_t size) {
    if (romfs_ensure_loaded() != 0) return -1;
    if (size == 0u) return 0;

    if (g_romfs_img.mode == ROMFS_BACKING_BIN) {
        if (offset >= g_romfs_img.bin_size) return -1;
        uint64_t avail = g_romfs_img.bin_size - offset;
        size_t to_read = ((uint64_t)size < avail) ? size : (size_t)avail;
        if (to_read < size) memset(dst + to_read, 0, size - to_read);
        return pread_exact(g_romfs_img.bin_fd, dst, to_read, offset);
    }

    if (g_romfs_img.mode == ROMFS_BACKING_SYNTH) {
        RomfsImage *img = &g_romfs_img;
        if (offset >= img->total_size) return -1;
        uint64_t avail = img->total_size - offset;
        size_t to_read = ((uint64_t)size < avail) ? size : (size_t)avail;
        memset(dst, 0, size);

        uint64_t req_end = offset + (uint64_t)to_read;
        romfs_copy_mem_slice(dst, offset, req_end, img->hdr, 0ULL, ROMFS_HEADER_SIZE);
        romfs_copy_mem_slice(dst, offset, req_end, img->dir_hash, img->dir_hash_off, img->dir_hash_sz);
        romfs_copy_mem_slice(dst, offset, req_end, img->dir_meta, img->dir_meta_off, img->dir_meta_sz);
        romfs_copy_mem_slice(dst, offset, req_end, img->file_hash, img->file_hash_off, img->file_hash_sz);
        romfs_copy_mem_slice(dst, offset, req_end, img->file_meta, img->file_meta_off, img->file_meta_sz);

        if (req_end > ROMFS_DATA_OFFSET && offset < img->dir_hash_off && img->num_spans > 0u) {
            uint32_t idx = romfs_find_first_span(img, offset);
            while (idx < img->num_spans && img->spans[idx].img_start < req_end) {
                const RomfsFileSpan *sp = &img->spans[idx];
                if (sp->size > 0ULL) {
                    uint64_t ov_start = (offset > sp->img_start) ? offset : sp->img_start;
                    uint64_t sp_end = sp->img_start + sp->size;
                    uint64_t ov_end = (req_end < sp_end) ? req_end : sp_end;
                    if (ov_end > ov_start) {
                        int is_transient = 0;
                        int fd = romfs_lru_acquire_fd(img, idx, &is_transient);
                        if (fd < 0) return -1;
                        int prc = pread_exact(fd, dst + (ov_start - offset), (size_t)(ov_end - ov_start), ov_start - sp->img_start);
                        romfs_lru_release_fd(img, fd, is_transient);
                        if (prc != 0) return -1;
                    }
                }
                idx++;
            }
        }
        return 0;
    }

    return -1;
}

/* =========================================================================
 * Dynamic FS Handle Table (0x5000..0x5FFFu)
 * ========================================================================= */

typedef enum {
    FS_OBJ_NONE = 0,
    FS_OBJ_STORAGE_ROMFS,
    FS_OBJ_STORAGE_PATCH,
    FS_OBJ_FILESYSTEM,
    FS_OBJ_FILE,
    FS_OBJ_DIRECTORY,
    FS_OBJ_COMMIT_MGR
} FsObjKind;

typedef struct {
    char name[FSP_PATH_SIZE];
    uint8_t pad[3];
    uint8_t type; /* 0 = Directory, 1 = File */
    uint8_t pad2[3];
    int64_t file_size;
} FsDirEntryRecord;

typedef struct {
    int active;
    uint32_t handle;
    FsObjKind kind;
    char root_dir[512];
    char active_relpath[256]; /* Legacy SetPath fallback on IStorage */
    int read_only;
    int fd;
    uint32_t open_mode;
    FsDirEntryRecord *dir_entries;
    size_t dir_count;
    size_t dir_cursor;
} FsHandleSlot;

static FsHandleSlot g_fs_handles[FS_MAX_HANDLES];
static uint32_t g_next_fs_handle = FS_HANDLE_BASE;

static FsHandleSlot *fs_find_slot_locked(uint32_t handle) {
    if (handle < FS_HANDLE_BASE || handle > FS_HANDLE_MAX) return NULL;
    for (size_t i = 0; i < FS_MAX_HANDLES; i++) {
        if (g_fs_handles[i].active && g_fs_handles[i].handle == handle) {
            return &g_fs_handles[i];
        }
    }
    return NULL;
}

static FsHandleSlot *fs_alloc_slot_locked(FsObjKind kind) {
    size_t free_idx = FS_MAX_HANDLES;
    for (size_t i = 0; i < FS_MAX_HANDLES; i++) {
        if (!g_fs_handles[i].active) {
            free_idx = i;
            break;
        }
    }
    if (free_idx == FS_MAX_HANDLES) return NULL;

    uint32_t h = 0u;
    for (uint32_t attempt = 0; attempt <= (FS_HANDLE_MAX - FS_HANDLE_BASE + 1u); attempt++) {
        if (g_next_fs_handle < FS_HANDLE_BASE || g_next_fs_handle > FS_HANDLE_MAX) {
            g_next_fs_handle = FS_HANDLE_BASE;
        }
        uint32_t cand = g_next_fs_handle++;
        if (g_next_fs_handle > FS_HANDLE_MAX) g_next_fs_handle = FS_HANDLE_BASE;
        if (fs_find_slot_locked(cand) == NULL) {
            h = cand;
            break;
        }
    }
    if (h == 0u) return NULL;

    FsHandleSlot *s = &g_fs_handles[free_idx];
    memset(s, 0, sizeof(*s));
    s->active = 1;
    s->handle = h;
    s->kind = kind;
    s->fd = -1;
    return s;
}

static void fs_free_slot_locked(FsHandleSlot *s) {
    if (!s || !s->active) return;
    if (s->fd >= 0) {
        if (s->kind == FS_OBJ_FILE && (s->open_mode & 2u) != 0u) {
            (void)fsync(s->fd);
        }
        close(s->fd);
        s->fd = -1;
    }
    free(s->dir_entries);
    memset(s, 0, sizeof(*s));
    s->fd = -1;
}

/* =========================================================================
 * Public lifecycle & legacy bridge API
 * ========================================================================= */

void hle_fs_reset_state(void) {
    pthread_mutex_lock(&g_fs_mtx);
    g_fs_active_relpath[0] = '\0';
    for (size_t i = 0; i < FS_MAX_HANDLES; i++) {
        if (g_fs_handles[i].active) {
            fs_free_slot_locked(&g_fs_handles[i]);
        }
    }
    g_next_fs_handle = FS_HANDLE_BASE;
    romfs_image_unload_locked();
    g_romfs_dirty = 1;
    pthread_mutex_unlock(&g_fs_mtx);
}

void hle_fs_set_romfs_root(const char *root_dir) {
    pthread_mutex_lock(&g_fs_mtx);
    if (!root_dir) {
        g_romfs_root[0] = '\0';
    } else {
        snprintf(g_romfs_root, sizeof(g_romfs_root), "%s", root_dir);
    }
    g_romfs_dirty = 1;
    pthread_mutex_unlock(&g_fs_mtx);
}

void hle_fs_set_save_root(const char *save_dir) {
    pthread_mutex_lock(&g_fs_mtx);
    if (!save_dir) {
        g_save_root[0] = '\0';
    } else {
        snprintf(g_save_root, sizeof(g_save_root), "%s", save_dir);
    }
    pthread_mutex_unlock(&g_fs_mtx);
}

int hle_fs_flush_all(void) {
    int rc = 0;
    char save_root[512];
    pthread_mutex_lock(&g_fs_mtx);
    snprintf(save_root, sizeof(save_root), "%s", g_save_root);
    for (size_t i = 0; i < FS_MAX_HANDLES; i++) {
        FsHandleSlot *s = &g_fs_handles[i];
        if (!s->active || s->kind != FS_OBJ_FILE || s->fd < 0 || (s->open_mode & 2u) == 0u) {
            continue;
        }
        if (fsync(s->fd) != 0 && errno != EINVAL) {
            rc = -1;
        }
    }
    pthread_mutex_unlock(&g_fs_mtx);
#ifndef _WIN32
    if (save_root[0] != '\0') {
        int dfd = open(save_root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dfd >= 0) {
            if (fsync(dfd) != 0 && errno != EINVAL) {
                rc = -1;
            }
            close(dfd);
        }
    }
#endif
    return rc;
}

int hle_fs_close_handle(uint32_t handle) {
    if (handle < FS_HANDLE_BASE || handle > FS_HANDLE_MAX) return 0;
    pthread_mutex_lock(&g_fs_mtx);
    FsHandleSlot *s = fs_find_slot_locked(handle);
    if (s) {
        fs_free_slot_locked(s);
        pthread_mutex_unlock(&g_fs_mtx);
        return 1;
    }
    pthread_mutex_unlock(&g_fs_mtx);
    return 0;
}

static int64_t hle_fs_file_size(const char *rel_path) {
    char full_path[1024];
    if (hle_fs_build_path(rel_path, full_path, sizeof(full_path)) != 0) return 0;
    struct stat st;
    if (stat(full_path, &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    return (int64_t)st.st_size;
}

int64_t hle_fs_read_file(const char *rel_path, void *dst, uint64_t offset, size_t size) {
    if (!dst || size == 0u) return -1;
    char full_path[1024];
    if (hle_fs_build_path(rel_path, full_path, sizeof(full_path)) != 0) return -1;
    int fd = open(full_path, O_RDONLY | O_CLOEXEC | O_BINARY);
    if (fd < 0) return -1;
    size_t got = 0u;
    while (got < size) {
#ifdef _WIN32
        ssize_t r = fs_win32_pread(fd, (uint8_t *)dst + got, size - got, offset + got);
#else
        ssize_t r = pread(fd, (uint8_t *)dst + got, size - got, (off_t)(offset + got));
#endif
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) {
            close(fd);
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(fd);
    return (int64_t)got;
}

/* =========================================================================
 * IPC Sub-dispatchers
 * ========================================================================= */

static size_t fs_read_fsp_buf(const HleCmifCtx *ctx, uint32_t idx, char *out, size_t cap) {
    memset(out, 0, cap);
    if (idx < ctx->nx) {
        return hle_ipc_buf_read(&ctx->x_bufs[idx], out, cap - 1u);
    }
    if (idx < ctx->na) {
        return hle_ipc_buf_read(&ctx->a_bufs[idx], out, cap - 1u);
    }
    return 0u;
}

static int fs_cmp_dir_entry(const void *a, const void *b) {
    const FsDirEntryRecord *ea = (const FsDirEntryRecord *)a;
    const FsDirEntryRecord *eb = (const FsDirEntryRecord *)b;
    return strcmp(ea->name, eb->name);
}

static void fs_dispatch_storage(HleCmifCtx *ctx, FsHandleSlot *dyn_slot) {
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *gb = hle_internal_guest_base();
    uint8_t *payload = ctx->payload;

    if (cmd_id == 1u && ctx->na == 0u && ctx->nb == 0u && ctx->off + 24u <= ctx->tls_len) {
        /* Legacy synthetic SetPath(path_va) used by test_homebrew_hle_e2e.py & test_tipc_cmif_ipc.py. */
        uint64_t path_va = 0;
        memcpy(&path_va, ctx->tls_buf + ctx->off + 16u, 8);
        char relpath[256];
        size_t pi = 0;
        while (pi < sizeof(relpath) - 1u && hle_internal_guest_range_ok(path_va + pi, 1u)) {
            char c = (char)gb[path_va + pi];
            relpath[pi++] = c;
            if (c == '\0') break;
        }
        relpath[pi] = '\0';
        pthread_mutex_lock(&g_fs_mtx);
        if (dyn_slot) {
            snprintf(dyn_slot->active_relpath, sizeof(dyn_slot->active_relpath), "%s", relpath);
        } else {
            memcpy(g_fs_active_relpath, relpath, sizeof(g_fs_active_relpath));
        }
        pthread_mutex_unlock(&g_fs_mtx);
        *ctx->out_result = FS_RESULT_OK;
        return;
    }

    if (cmd_id == 1u) {
        /* Real IStorage::Write: RomFS is read-only. */
        *ctx->out_result = FS_RESULT_UNSUPPORTED;
        return;
    }

    if (cmd_id == 0u && ctx->nb > 0u && ctx->off + 32u <= ctx->tls_len) {
        uint64_t foff = 0, fsz = 0;
        memcpy(&foff, ctx->tls_buf + ctx->off + 16u, 8);
        memcpy(&fsz, ctx->tls_buf + ctx->off + 24u, 8);
        const HleIpcBuf *ob = &ctx->b_bufs[0];
        uint64_t max_len = (fsz < ob->size) ? fsz : ob->size;
        if (max_len > 0ULL && !hle_internal_guest_range_ok(ob->addr, max_len)) {
            *ctx->out_result = FS_RESULT_OUT_OF_RANGE;
            return;
        }
        if (max_len == 0ULL) {
            *ctx->out_result = FS_RESULT_OK;
            return;
        }

        char relpath[256];
        pthread_mutex_lock(&g_fs_mtx);
        snprintf(relpath, sizeof(relpath), "%s",
                 dyn_slot ? dyn_slot->active_relpath : g_fs_active_relpath);
        pthread_mutex_unlock(&g_fs_mtx);

        if (relpath[0] != '\0') {
            int64_t r = hle_fs_read_file(relpath, gb + ob->addr, foff, (size_t)max_len);
            *ctx->out_result = (r < 0) ? FS_RESULT_PATH_NOT_FOUND : FS_RESULT_OK;
        } else if (dyn_slot && dyn_slot->kind == FS_OBJ_STORAGE_PATCH && dyn_slot->fd >= 0) {
            size_t total = 0u;
            int read_err = 0;
            while (total < (size_t)max_len) {
#ifdef _WIN32
                ssize_t r = fs_win32_pread(dyn_slot->fd, gb + ob->addr + total, (size_t)max_len - total, foff + total);
#else
                ssize_t r = pread(dyn_slot->fd, gb + ob->addr + total, (size_t)max_len - total, (off_t)(foff + total));
#endif
                if (r < 0 && errno == EINTR) continue;
                if (r < 0) { read_err = 1; break; }
                if (r == 0) {
                    memset(gb + ob->addr + total, 0, (size_t)max_len - total);
                    break;
                }
                total += (size_t)r;
            }
            *ctx->out_result = read_err ? FS_RESULT_PATH_NOT_FOUND : FS_RESULT_OK;
        } else {
            int rc = romfs_storage_read(gb + ob->addr, foff, (size_t)max_len);
            *ctx->out_result = (rc != 0) ? FS_RESULT_PATH_NOT_FOUND : FS_RESULT_OK;
        }
        return;
    }

    if (cmd_id == 0u && ctx->off + 40u <= ctx->tls_len) {
        /* Legacy synthetic nb == 0 Read(foff, fsz, dst_va) in test_homebrew_hle_e2e.py. */
        uint64_t foff = 0, fsz = 0, dst_va = 0;
        memcpy(&foff, ctx->tls_buf + ctx->off + 16u, 8);
        memcpy(&fsz, ctx->tls_buf + ctx->off + 24u, 8);
        memcpy(&dst_va, ctx->tls_buf + ctx->off + 32u, 8);

        char relpath[256];
        pthread_mutex_lock(&g_fs_mtx);
        snprintf(relpath, sizeof(relpath), "%s",
                 dyn_slot ? dyn_slot->active_relpath : g_fs_active_relpath);
        pthread_mutex_unlock(&g_fs_mtx);

        uint64_t got = 0ULL;
        if (fsz > 0ULL && hle_internal_guest_range_ok(dst_va, fsz)) {
            if (relpath[0] != '\0') {
                int64_t r = hle_fs_read_file(relpath, gb + dst_va, foff, (size_t)fsz);
                if (r > 0) got = (uint64_t)r;
                else if (r < 0) *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
            } else {
                if (romfs_storage_read(gb + dst_va, foff, (size_t)fsz) == 0) {
                    got = fsz;
                } else {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                }
            }
        }
        memcpy(payload, &got, 8);
        *ctx->payload_sz = 8u;
        return;
    }

    if (cmd_id == 2u) {
        *ctx->out_result = FS_RESULT_OK; /* Flush */
        return;
    }
    if (cmd_id == 3u) {
        *ctx->out_result = FS_RESULT_UNSUPPORTED; /* SetSize */
        return;
    }
    if (cmd_id == 4u) {
        /* GetSize */
        char relpath[256];
        pthread_mutex_lock(&g_fs_mtx);
        snprintf(relpath, sizeof(relpath), "%s",
                 dyn_slot ? dyn_slot->active_relpath : g_fs_active_relpath);
        pthread_mutex_unlock(&g_fs_mtx);

        uint64_t sz_val = 0ULL;
        if (relpath[0] != '\0') {
            int64_t fsz = hle_fs_file_size(relpath);
            sz_val = (fsz > 0) ? (uint64_t)fsz : 0ULL;
        } else if (dyn_slot && dyn_slot->kind == FS_OBJ_STORAGE_PATCH && dyn_slot->fd >= 0) {
            struct stat pst;
            if (fstat(dyn_slot->fd, &pst) == 0 && pst.st_size >= 0) {
                sz_val = (uint64_t)pst.st_size;
            } else {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
            }
        } else {
            if (romfs_storage_get_size(&sz_val) != 0) {
                sz_val = 0ULL;
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
            }
        }
        memcpy(payload, &sz_val, 8);
        *ctx->payload_sz = 8u;
        return;
    }
    if (cmd_id == 5u) {
        /* OperateRange -> zero-fill 64B QueryRangeInfo */
        memset(payload, 0, 64u);
        *ctx->payload_sz = 64u;
        *ctx->out_result = FS_RESULT_OK;
        return;
    }

    *ctx->out_result = FS_RESULT_UNSUPPORTED;
}

static void fs_dispatch_filesystem(HleCmifCtx *ctx, const char *fs_root, int read_only) {
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    char raw_src[FSP_PATH_SIZE];
    char full_src[FS_MAX_PATH];
    int is_root = 0;

    switch (cmd_id) {
        case 0u: {
            /* CreateFile(u32 mode @ +16, i64 size @ +24, FspPath in x_bufs[0]) */
            if (read_only) { *ctx->out_result = FS_RESULT_TARGET_LOCKED; return; }
            if (ctx->off + 32u > ctx->tls_len) { *ctx->out_result = FS_RESULT_INVALID_ARGUMENT; return; }
            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0 || is_root) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            int64_t fsz = 0;
            memcpy(&fsz, ctx->tls_buf + ctx->off + 24u, 8);
            if (fsz < 0) { *ctx->out_result = FS_RESULT_INVALID_SIZE; return; }

            int fd = open(full_src, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_BINARY, 0644);
            if (fd < 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            if (fsz > 0 && ftruncate(fd, (off_t)fsz) != 0) {
                int saved = errno;
                close(fd);
                unlink(full_src);
                *ctx->out_result = fs_errno_to_result(saved);
                return;
            }
            close(fd);
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 1u: {
            /* DeleteFile */
            if (read_only) { *ctx->out_result = FS_RESULT_TARGET_LOCKED; return; }
            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0 || is_root) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            if (unlink(full_src) != 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 2u: {
            /* CreateDirectory */
            if (read_only) { *ctx->out_result = FS_RESULT_TARGET_LOCKED; return; }
            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            if (is_root) {
                *ctx->out_result = FS_RESULT_PATH_ALREADY_EXISTS;
                return;
            }
            if (mkdir(full_src, 0755) != 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 3u: {
            /* DeleteDirectory */
            if (read_only) { *ctx->out_result = FS_RESULT_TARGET_LOCKED; return; }
            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0 || is_root) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            if (rmdir(full_src) != 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 4u: {
            /* DeleteDirectoryRecursively */
            if (read_only) { *ctx->out_result = FS_RESULT_TARGET_LOCKED; return; }
            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0 || is_root) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
#ifdef _WIN32
            struct stat st;
            if (stat(full_src, &st) != 0 || !S_ISDIR(st.st_mode)) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
#endif
            if (fs_remove_children_recursive(full_src) != 0 || rmdir(full_src) != 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 5u:
        case 6u: {
            /* RenameFile (5) / RenameDirectory (6) */
            if (read_only) { *ctx->out_result = FS_RESULT_TARGET_LOCKED; return; }
            char raw_dst[FSP_PATH_SIZE];
            char full_dst[FS_MAX_PATH];
            int dst_is_root = 0;
            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            fs_read_fsp_buf(ctx, 1u, raw_dst, sizeof(raw_dst));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0 || is_root ||
                fs_join_root_path(fs_root, raw_dst, full_dst, sizeof(full_dst), &dst_is_root) != 0 || dst_is_root) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
#ifdef _WIN32
            struct stat st;
            if (stat(full_src, &st) != 0) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            if (stat(full_dst, &st) == 0) {
                *ctx->out_result = FS_RESULT_PATH_ALREADY_EXISTS;
                return;
            }
            if (rename(full_src, full_dst) != 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
#else
            if (renameat2(AT_FDCWD, full_src, AT_FDCWD, full_dst, RENAME_NOREPLACE) != 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
#endif
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 7u: {
            /* GetEntryType -> u32 (0=Directory, 1=File) */
            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            struct stat st;
            if (stat(full_src, &st) != 0) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            uint32_t etype = S_ISDIR(st.st_mode) ? 0u : 1u;
            memcpy(payload, &etype, 4);
            *ctx->payload_sz = 4u;
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 8u: {
            /* OpenFile(u32 mode @ +16, FspPath in x_bufs[0]) -> IFile */
            if (ctx->off + 20u > ctx->tls_len) { *ctx->out_result = FS_RESULT_INVALID_ARGUMENT; return; }
            uint32_t mode = 0u;
            memcpy(&mode, ctx->tls_buf + ctx->off + 16u, 4);
            if ((mode & 3u) == 0u) { *ctx->out_result = FS_RESULT_INVALID_ARGUMENT; return; }
            if (read_only && (mode & 2u)) { *ctx->out_result = FS_RESULT_TARGET_LOCKED; return; }

            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0 || is_root) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            int oflags = ((mode & 3u) == 3u) ? O_RDWR : ((mode & 2u) ? O_WRONLY : O_RDONLY);
            int fd = open(full_src, oflags | O_CLOEXEC | O_BINARY);
            if (fd < 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            struct stat st;
            if (fstat(fd, &st) != 0 || S_ISDIR(st.st_mode)) {
                close(fd);
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }

            pthread_mutex_lock(&g_fs_mtx);
            FsHandleSlot *s = fs_alloc_slot_locked(FS_OBJ_FILE);
            if (!s) {
                pthread_mutex_unlock(&g_fs_mtx);
                close(fd);
                *ctx->out_result = FS_RESULT_TARGET_LOCKED;
                return;
            }
            s->fd = fd;
            s->open_mode = mode;
            s->read_only = read_only;
            snprintf(s->root_dir, sizeof(s->root_dir), "%s", fs_root);
            *ctx->out_handle = s->handle;
            pthread_mutex_unlock(&g_fs_mtx);
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 9u: {
            /* OpenDirectory(u32 mode @ +16, FspPath in x_bufs[0]) -> IDirectory */
            if (ctx->off + 20u > ctx->tls_len) { *ctx->out_result = FS_RESULT_INVALID_ARGUMENT; return; }
            uint32_t mode = 0u;
            memcpy(&mode, ctx->tls_buf + ctx->off + 16u, 4);

            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            DIR *dp = opendir(full_src);
            if (!dp) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
#ifndef _WIN32
            int dfd = dirfd(dp);
#endif
            FsDirEntryRecord *recs = NULL;
            size_t cnt = 0u, cap = 0u;
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                struct stat st;
#ifdef _WIN32
                char ent_path[FS_MAX_PATH + 300];
                int epn = snprintf(ent_path, sizeof(ent_path), "%s/%s", full_src, de->d_name);
                if (epn <= 0 || (size_t)epn >= sizeof(ent_path) || stat(ent_path, &st) != 0) continue;
#else
                if (fstatat(dfd, de->d_name, &st, 0) != 0) continue;
#endif
                int is_dir = S_ISDIR(st.st_mode) ? 1 : 0;
                if (is_dir && !(mode & 1u)) continue;
                if (!is_dir && !S_ISREG(st.st_mode)) continue;
                if (!is_dir && !(mode & 2u)) continue;

                if (cnt == cap) {
                    size_t ncap = cap ? cap * 2u : 32u;
                    FsDirEntryRecord *nr = (FsDirEntryRecord *)realloc(recs, ncap * sizeof(*nr));
                    if (!nr) break;
                    recs = nr;
                    cap = ncap;
                }
                FsDirEntryRecord *r = &recs[cnt++];
                memset(r, 0, sizeof(*r));
                snprintf(r->name, sizeof(r->name), "%s", de->d_name);
                r->type = is_dir ? 0u : 1u;
                r->file_size = is_dir ? 0 : (int64_t)st.st_size;
            }
            closedir(dp);
            if (cnt > 1u) {
                qsort(recs, cnt, sizeof(*recs), fs_cmp_dir_entry);
            }

            pthread_mutex_lock(&g_fs_mtx);
            FsHandleSlot *s = fs_alloc_slot_locked(FS_OBJ_DIRECTORY);
            if (!s) {
                pthread_mutex_unlock(&g_fs_mtx);
                free(recs);
                *ctx->out_result = FS_RESULT_TARGET_LOCKED;
                return;
            }
            s->dir_entries = recs;
            s->dir_count = cnt;
            s->dir_cursor = 0u;
            *ctx->out_handle = s->handle;
            pthread_mutex_unlock(&g_fs_mtx);
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 10u: {
            /* Commit */
            if (read_only) { *ctx->out_result = FS_RESULT_TARGET_LOCKED; return; }
            (void)hle_fs_flush_all();
#ifndef _WIN32
            int dfd = open(fs_root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (dfd >= 0) {
                fsync(dfd);
                close(dfd);
            }
#endif
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 11u: {
            /* GetFreeSpaceSize -> 64 MiB */
            uint64_t sz = 64ULL * 1024ULL * 1024ULL;
            memcpy(payload, &sz, 8);
            *ctx->payload_sz = 8u;
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 12u: {
            /* GetTotalSpaceSize -> 128 MiB */
            uint64_t sz = 128ULL * 1024ULL * 1024ULL;
            memcpy(payload, &sz, 8);
            *ctx->payload_sz = 8u;
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 13u: {
            /* CleanDirectoryRecursively */
            if (read_only) { *ctx->out_result = FS_RESULT_TARGET_LOCKED; return; }
            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
#ifdef _WIN32
            struct stat st;
            if (stat(full_src, &st) != 0 || !S_ISDIR(st.st_mode)) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
#endif
            if (fs_remove_children_recursive(full_src) != 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 14u: {
            /* GetFileTimeStampRaw -> 32B */
            fs_read_fsp_buf(ctx, 0u, raw_src, sizeof(raw_src));
            if (fs_join_root_path(fs_root, raw_src, full_src, sizeof(full_src), &is_root) != 0) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            struct stat st;
            if (stat(full_src, &st) != 0) {
                *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                return;
            }
            uint64_t created = (uint64_t)st.st_ctime;
            uint64_t modified = (uint64_t)st.st_mtime;
            uint64_t accessed = (uint64_t)st.st_atime;
            uint8_t is_valid = 1u;
            memset(payload, 0, 32u);
            memcpy(payload + 0, &created, 8);
            memcpy(payload + 8, &modified, 8);
            memcpy(payload + 16, &accessed, 8);
            payload[24] = is_valid;
            *ctx->payload_sz = 32u;
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 16u: {
            /* GetFileSystemAttribute -> 192B (0xC0) */
            size_t out_sz = (HLE_IPC_MAX_PAYLOAD >= 192u) ? 192u : HLE_IPC_MAX_PAYLOAD;
            memset(payload, 0, out_sz);
            if (out_sz >= 0x2Cu) {
                uint32_t name_max = 255u;
                uint32_t path_max = 0x300u;
                payload[0] = 1u; /* dir_name_len_max_has_value */
                payload[1] = 1u; /* file_name_len_max_has_value */
                payload[2] = 1u; /* dir_path_len_max_has_value */
                payload[3] = 1u; /* file_path_len_max_has_value */
                memcpy(payload + 0x1Cu, &name_max, 4);
                memcpy(payload + 0x20u, &name_max, 4);
                memcpy(payload + 0x24u, &path_max, 4);
                memcpy(payload + 0x28u, &path_max, 4);
            }
            *ctx->payload_sz = out_sz;
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        default:
            *ctx->out_result = FS_RESULT_UNSUPPORTED;
            return;
    }
}

static void fs_dispatch_file(HleCmifCtx *ctx, int fd, uint32_t open_mode) {
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *gb = hle_internal_guest_base();
    uint8_t *payload = ctx->payload;

    if (fd < 0) {
        *ctx->out_result = FS_RESULT_TARGET_LOCKED;
        return;
    }

    switch (cmd_id) {
        case 0u: {
            /* Read(u32 opt @ +16, i64 offset @ +24, i64 size @ +32) -> b_bufs[0], out i64 bytes_read */
            if (!(open_mode & 1u)) { *ctx->out_result = FS_RESULT_INVALID_ARGUMENT; return; }
            if (ctx->nb == 0u || ctx->off + 40u > ctx->tls_len) {
                *ctx->out_result = FS_RESULT_INVALID_ARGUMENT;
                return;
            }
            int64_t offset = 0, size = 0;
            memcpy(&offset, ctx->tls_buf + ctx->off + 24u, 8);
            memcpy(&size, ctx->tls_buf + ctx->off + 32u, 8);
            if (offset < 0) { *ctx->out_result = FS_RESULT_INVALID_OFFSET; return; }
            if (size < 0) { *ctx->out_result = FS_RESULT_INVALID_SIZE; return; }

            const HleIpcBuf *ob = &ctx->b_bufs[0];
            uint64_t max_len = ((uint64_t)size < ob->size) ? (uint64_t)size : ob->size;
            if (max_len > 0ULL && !hle_internal_guest_range_ok(ob->addr, max_len)) {
                *ctx->out_result = FS_RESULT_OUT_OF_RANGE;
                return;
            }

            size_t total_read = 0u;
            while (total_read < (size_t)max_len) {
#ifdef _WIN32
                ssize_t r = fs_win32_pread(fd, gb + ob->addr + total_read, (size_t)max_len - total_read, (uint64_t)offset + total_read);
#else
                ssize_t r = pread(fd, gb + ob->addr + total_read, (size_t)max_len - total_read, (off_t)((uint64_t)offset + total_read));
#endif
                if (r < 0 && errno == EINTR) continue;
                if (r < 0) {
                    *ctx->out_result = fs_errno_to_result(errno);
                    return;
                }
                if (r == 0) break;
                total_read += (size_t)r;
            }

            int64_t out_read = (int64_t)total_read;
            memcpy(payload, &out_read, 8);
            *ctx->payload_sz = 8u;
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 1u: {
            /* Write(u32 opt @ +16, i64 offset @ +24, i64 size @ +32) <- a_bufs[0] */
            if (!(open_mode & 2u)) { *ctx->out_result = FS_RESULT_INVALID_ARGUMENT; return; }
            if (ctx->na == 0u || ctx->off + 40u > ctx->tls_len) {
                *ctx->out_result = FS_RESULT_INVALID_ARGUMENT;
                return;
            }
            int64_t offset = 0, size = 0;
            memcpy(&offset, ctx->tls_buf + ctx->off + 24u, 8);
            memcpy(&size, ctx->tls_buf + ctx->off + 32u, 8);
            if (offset < 0) { *ctx->out_result = FS_RESULT_INVALID_OFFSET; return; }
            if (size < 0) { *ctx->out_result = FS_RESULT_INVALID_SIZE; return; }

            const HleIpcBuf *ib = &ctx->a_bufs[0];
            uint64_t write_len = ((uint64_t)size < ib->size) ? (uint64_t)size : ib->size;
            if (write_len > 0ULL && !hle_internal_guest_range_ok(ib->addr, write_len)) {
                *ctx->out_result = FS_RESULT_OUT_OF_RANGE;
                return;
            }

            struct stat st;
            if (fstat(fd, &st) != 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            uint64_t end_off = (uint64_t)offset + write_len;
            if (end_off > (uint64_t)st.st_size && !(open_mode & 4u)) {
                *ctx->out_result = FS_RESULT_OUT_OF_RANGE;
                return;
            }

            size_t total_written = 0u;
            while (total_written < (size_t)write_len) {
#ifdef _WIN32
                ssize_t w = fs_win32_pwrite(fd, gb + ib->addr + total_written, (size_t)write_len - total_written, (uint64_t)offset + total_written);
#else
                ssize_t w = pwrite(fd, gb + ib->addr + total_written, (size_t)write_len - total_written, (off_t)((uint64_t)offset + total_written));
#endif
                if (w < 0 && errno == EINTR) continue;
                if (w <= 0) {
                    *ctx->out_result = fs_errno_to_result(errno);
                    return;
                }
                total_written += (size_t)w;
            }
            if (write_len == 0ULL && end_off > (uint64_t)st.st_size && (open_mode & 4u)) {
                if (ftruncate(fd, (off_t)end_off) != 0) {
                    *ctx->out_result = fs_errno_to_result(errno);
                    return;
                }
            }
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 2u: {
            /* Flush */
            if (fsync(fd) != 0 && errno != EINVAL) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 3u: {
            /* SetSize(i64 size @ +16) */
            if (!(open_mode & 2u) || ctx->off + 24u > ctx->tls_len) {
                *ctx->out_result = FS_RESULT_INVALID_ARGUMENT;
                return;
            }
            int64_t sz = 0;
            memcpy(&sz, ctx->tls_buf + ctx->off + 16u, 8);
            if (sz < 0) { *ctx->out_result = FS_RESULT_INVALID_SIZE; return; }
            if (ftruncate(fd, (off_t)sz) != 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 4u: {
            /* GetSize -> i64 */
            struct stat st;
            if (fstat(fd, &st) != 0) {
                *ctx->out_result = fs_errno_to_result(errno);
                return;
            }
            int64_t sz = (int64_t)st.st_size;
            memcpy(payload, &sz, 8);
            *ctx->payload_sz = 8u;
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        case 5u: {
            /* OperateRange -> zero-fill 64B */
            memset(payload, 0, 64u);
            *ctx->payload_sz = 64u;
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        default:
            *ctx->out_result = FS_RESULT_UNSUPPORTED;
            return;
    }
}

static void fs_dispatch_directory(HleCmifCtx *ctx, FsHandleSlot *s) {
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *gb = hle_internal_guest_base();
    uint8_t *payload = ctx->payload;

    if (cmd_id == 0u) {
        /* Read -> b_bufs[0] array of 0x310B DirectoryEntry records, out i64 count */
        if (ctx->nb == 0u) {
            int64_t zero = 0;
            memcpy(payload, &zero, 8);
            *ctx->payload_sz = 8u;
            *ctx->out_result = FS_RESULT_OK;
            return;
        }
        const HleIpcBuf *ob = &ctx->b_bufs[0];
        size_t cap = (size_t)(ob->size / FS_DIR_ENTRY_SIZE);
        size_t n = 0u;
        if (cap > 0u && s->dir_cursor < s->dir_count) {
            size_t avail = s->dir_count - s->dir_cursor;
            n = (cap < avail) ? cap : avail;
            uint64_t bytes = (uint64_t)n * (uint64_t)FS_DIR_ENTRY_SIZE;
            if (!hle_internal_guest_range_ok(ob->addr, bytes)) {
                *ctx->out_result = FS_RESULT_OUT_OF_RANGE;
                return;
            }
            for (size_t i = 0; i < n; i++) {
                const FsDirEntryRecord *rec = &s->dir_entries[s->dir_cursor + i];
                uint8_t *dst = gb + ob->addr + i * FS_DIR_ENTRY_SIZE;
                memset(dst, 0, FS_DIR_ENTRY_SIZE);
                memcpy(dst + 0x000, rec->name, FSP_PATH_SIZE);
                dst[0x304] = rec->type;
                memcpy(dst + 0x308, &rec->file_size, 8);
            }
            s->dir_cursor += n;
        }
        int64_t out_cnt = (int64_t)n;
        memcpy(payload, &out_cnt, 8);
        *ctx->payload_sz = 8u;
        *ctx->out_result = FS_RESULT_OK;
        return;
    }

    if (cmd_id == 1u) {
        /* GetEntryCount -> remaining i64 count */
        int64_t rem = (s->dir_cursor < s->dir_count) ? (int64_t)(s->dir_count - s->dir_cursor) : 0;
        memcpy(payload, &rem, 8);
        *ctx->payload_sz = 8u;
        *ctx->out_result = FS_RESULT_OK;
        return;
    }

    *ctx->out_result = FS_RESULT_UNSUPPORTED;
}

static void fs_dispatch_commit_mgr(HleCmifCtx *ctx) {
    if (ctx->cmd_id == 0u) {
        /* Add(IFileSystem) */
        *ctx->out_result = FS_RESULT_OK;
        return;
    }
    if (ctx->cmd_id == 1u) {
        /* Commit */
        (void)hle_fs_flush_all();
        *ctx->out_result = FS_RESULT_OK;
        return;
    }
    *ctx->out_result = FS_RESULT_UNSUPPORTED;
}

/* =========================================================================
 * Main FS CMIF Dispatcher
 * ========================================================================= */

int hle_svc_fs_dispatch(HleCmifCtx *ctx) {
    uint32_t handle = ctx->handle;
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (handle == HLE_HANDLE_FSP_SRV) {
        switch (cmd_id) {
            case 1u:   /* SetCurrentProcess */
            case 1006u: /* SetGlobalAccessLogMode */
                *ctx->out_result = FS_RESULT_OK;
                return 1;
            case 8u: {
                /* OpenFileSystemWithId(u64 tid, u32 fs_type, x_bufs[0] FspPath) */
                char raw_path[FSP_PATH_SIZE];
                fs_read_fsp_buf(ctx, 0u, raw_path, sizeof(raw_path));
                if (raw_path[0] != '\0') {
                    char rel[FSP_PATH_SIZE];
                    if (fs_sanitize_fsp_path(raw_path, rel, sizeof(rel)) != 0) {
                        *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                        return 1;
                    }
                }
                char rom_root[512];
                pthread_mutex_lock(&g_fs_mtx);
                snprintf(rom_root, sizeof(rom_root), "%s", g_romfs_root);
                pthread_mutex_unlock(&g_fs_mtx);
                struct stat st;
                if (rom_root[0] == '\0' || stat(rom_root, &st) != 0 || !S_ISDIR(st.st_mode)) {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                    return 1;
                }
                pthread_mutex_lock(&g_fs_mtx);
                FsHandleSlot *s = fs_alloc_slot_locked(FS_OBJ_FILESYSTEM);
                if (!s) {
                    pthread_mutex_unlock(&g_fs_mtx);
                    *ctx->out_result = FS_RESULT_TARGET_LOCKED;
                    return 1;
                }
                snprintf(s->root_dir, sizeof(s->root_dir), "%s", rom_root);
                s->read_only = 1;
                *ctx->out_handle = s->handle;
                pthread_mutex_unlock(&g_fs_mtx);
                *ctx->out_result = FS_RESULT_OK;
                return 1;
            }
            case 18u: /* OpenSdCardFileSystem */
            case 51u: /* OpenSaveDataFileSystem */
            case 52u: /* OpenSaveDataFileSystemBySystemSaveDataId */
            case 53u: { /* OpenReadOnlySaveDataFileSystem */
                char save_root[512];
                fs_resolve_save_root(save_root, sizeof(save_root));
                if (cmd_id == 18u) {
                    char sd_root[600];
                    snprintf(sd_root, sizeof(sd_root), "%s/sdcard", save_root);
                    snprintf(save_root, sizeof(save_root), "%.*s", (int)(sizeof(save_root) - 1u), sd_root);
                }
                if (fs_mkdir_p(save_root) != 0) {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                    return 1;
                }
                pthread_mutex_lock(&g_fs_mtx);
                FsHandleSlot *s = fs_alloc_slot_locked(FS_OBJ_FILESYSTEM);
                if (!s) {
                    pthread_mutex_unlock(&g_fs_mtx);
                    *ctx->out_result = FS_RESULT_TARGET_LOCKED;
                    return 1;
                }
                snprintf(s->root_dir, sizeof(s->root_dir), "%s", save_root);
                s->read_only = (cmd_id == 53u) ? 1 : 0;
                *ctx->out_handle = s->handle;
                pthread_mutex_unlock(&g_fs_mtx);
                *ctx->out_result = FS_RESULT_OK;
                return 1;
            }
            case 22u: /* CreateSaveDataFileSystem */
            case 23u: { /* CreateSaveDataFileSystemBySystemSaveDataId */
                char save_root[512];
                fs_resolve_save_root(save_root, sizeof(save_root));
                *ctx->out_result = (fs_mkdir_p(save_root) == 0) ? FS_RESULT_OK : FS_RESULT_PATH_NOT_FOUND;
                return 1;
            }
            case 200u: /* OpenDataStorageByCurrentProcess */
            case 201u: { /* OpenDataStorageByProgramId */
                if (romfs_ensure_loaded() != 0) {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                    return 1;
                }
                pthread_mutex_lock(&g_fs_mtx);
                FsHandleSlot *s = fs_alloc_slot_locked(FS_OBJ_STORAGE_ROMFS);
                if (!s) {
                    pthread_mutex_unlock(&g_fs_mtx);
                    *ctx->out_result = FS_RESULT_TARGET_LOCKED;
                    return 1;
                }
                *ctx->out_handle = s->handle;
                pthread_mutex_unlock(&g_fs_mtx);
                *ctx->out_result = FS_RESULT_OK;
                return 1;
            }
            case 202u: { /* OpenDataStorageByDataId(u32 storage_id @ +16, u64 data_id @ +24) */
                if (!ctx->tls_buf || ctx->off + 32u > ctx->tls_len) {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                    return 1;
                }
                uint64_t data_id = 0ULL;
                memcpy(&data_id, ctx->tls_buf + ctx->off + 24u, 8);

                uint64_t base_id = 0x0100000000002000ULL;
                const char *env_base = getenv("RECOMPDECK_DLC_BASE_ID");
                if (env_base && env_base[0] != '\0') {
                    errno = 0;
                    char *end = NULL;
                    unsigned long long v = strtoull(env_base, &end, 0);
                    if (errno == 0 && end != env_base && *end == '\0' && v != 0ULL) {
                        base_id = (uint64_t)v;
                    }
                } else {
                    const char *env_tid = getenv("RECOMPDECK_TITLE_ID");
                    if (env_tid && env_tid[0] != '\0') {
                        errno = 0;
                        char *end = NULL;
                        unsigned long long tid = strtoull(env_tid, &end, 16);
                        if (errno == 0 && end != env_tid && *end == '\0' && tid != 0ULL) {
                            base_id = ((uint64_t)tid & ~0xFFFULL) + 0x1000ULL;
                        }
                    }
                }
                if (data_id < base_id || (data_id - base_id) > 0xFFFFULL) {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                    return 1;
                }
                uint64_t idx = data_id - base_id;

                char dlc_dir[FS_MAX_PATH];
                const char *env_dlc = getenv("RECOMPDECK_DLC_DIR");
                if (env_dlc && env_dlc[0] != '\0') {
                    int dn = snprintf(dlc_dir, sizeof(dlc_dir), "%s", env_dlc);
                    if (dn <= 0 || (size_t)dn >= sizeof(dlc_dir)) {
                        *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                        return 1;
                    }
                } else {
                    const char *env_data = getenv("RECOMPDECK_DATA_DIR");
                    if (!env_data || env_data[0] == '\0') {
                        *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                        return 1;
                    }
                    int dn = snprintf(dlc_dir, sizeof(dlc_dir), "%s/dlc", env_data);
                    if (dn <= 0 || (size_t)dn >= sizeof(dlc_dir)) {
                        *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                        return 1;
                    }
                }

                char candidates[4][FS_MAX_PATH];
                int n_cand = 0;
                snprintf(candidates[n_cand++], FS_MAX_PATH, "%s/%llu.bin", dlc_dir, (unsigned long long)idx);
                snprintf(candidates[n_cand++], FS_MAX_PATH, "%s/%llu/romfs.bin", dlc_dir, (unsigned long long)idx);
                snprintf(candidates[n_cand++], FS_MAX_PATH, "%s/0x%llx.bin", dlc_dir, (unsigned long long)idx);
                snprintf(candidates[n_cand++], FS_MAX_PATH, "%s/0x%llx/romfs.bin", dlc_dir, (unsigned long long)idx);

                int dfd = -1;
                for (int ci = 0; ci < n_cand && dfd < 0; ci++) {
                    int tmp_fd = open(candidates[ci], O_RDONLY | O_CLOEXEC | O_BINARY);
                    if (tmp_fd >= 0) {
                        struct stat dst;
                        if (fstat(tmp_fd, &dst) == 0 && S_ISREG(dst.st_mode)) {
                            dfd = tmp_fd;
                        } else {
                            close(tmp_fd);
                        }
                    }
                }
                if (dfd < 0) {
                    const char *env_tid = getenv("RECOMPDECK_TITLE_ID");
                    if (env_tid && env_tid[0] != '\0' &&
                        strchr(env_tid, '/') == NULL && strchr(env_tid, '\\') == NULL &&
                        strstr(env_tid, "..") == NULL) {
                        char tcand[2][FS_MAX_PATH];
                        snprintf(tcand[0], FS_MAX_PATH, "%s/%s_dlc_%llu/romfs.bin",
                                 dlc_dir, env_tid, (unsigned long long)idx);
                        snprintf(tcand[1], FS_MAX_PATH, "%s/%s_dlc_%llu.bin",
                                 dlc_dir, env_tid, (unsigned long long)idx);
                        for (int ci = 0; ci < 2 && dfd < 0; ci++) {
                            int tmp_fd = open(tcand[ci], O_RDONLY | O_CLOEXEC | O_BINARY);
                            if (tmp_fd >= 0) {
                                struct stat dst;
                                if (fstat(tmp_fd, &dst) == 0 && S_ISREG(dst.st_mode)) {
                                    dfd = tmp_fd;
                                } else {
                                    close(tmp_fd);
                                }
                            }
                        }
                    }
                }
                if (dfd < 0) {
                    DIR *dd = opendir(dlc_dir);
                    if (dd) {
                        char dec_suf[32], hex_suf[32];
                        snprintf(dec_suf, sizeof(dec_suf), "_dlc_%llu", (unsigned long long)idx);
                        snprintf(hex_suf, sizeof(hex_suf), "_dlc_0x%llx", (unsigned long long)idx);
                        size_t dec_len = strlen(dec_suf), hex_len = strlen(hex_suf);
                        struct dirent *ent = NULL;
                        uint32_t scanned = 0u;
                        while ((ent = readdir(dd)) != NULL && scanned < 4096u && dfd < 0) {
                            scanned++;
                            if (ent->d_name[0] == '.' || strchr(ent->d_name, '/') != NULL ||
                                strstr(ent->d_name, "..") != NULL) {
                                continue;
                            }
                            size_t elen = strlen(ent->d_name);
                            int match = (elen > dec_len && strcmp(ent->d_name + elen - dec_len, dec_suf) == 0) ||
                                        (elen > hex_len && strcmp(ent->d_name + elen - hex_len, hex_suf) == 0);
                            if (!match) continue;
                            char pbuf[FS_MAX_PATH];
                            int pn = snprintf(pbuf, sizeof(pbuf), "%s/%s/romfs.bin", dlc_dir, ent->d_name);
                            if (pn > 0 && (size_t)pn < sizeof(pbuf)) {
                                int tmp_fd = open(pbuf, O_RDONLY | O_CLOEXEC | O_BINARY);
                                if (tmp_fd >= 0) {
                                    struct stat dst;
                                    if (fstat(tmp_fd, &dst) == 0 && S_ISREG(dst.st_mode)) {
                                        dfd = tmp_fd;
                                    } else {
                                        close(tmp_fd);
                                    }
                                }
                            }
                        }
                        closedir(dd);
                    }
                }
                if (dfd < 0) {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                    return 1;
                }
                pthread_mutex_lock(&g_fs_mtx);
                FsHandleSlot *s = fs_alloc_slot_locked(FS_OBJ_STORAGE_PATCH);
                if (!s) {
                    pthread_mutex_unlock(&g_fs_mtx);
                    close(dfd);
                    *ctx->out_result = FS_RESULT_TARGET_LOCKED;
                    return 1;
                }
                s->fd = dfd;
                s->read_only = 1;
                *ctx->out_handle = s->handle;
                pthread_mutex_unlock(&g_fs_mtx);
                *ctx->out_result = FS_RESULT_OK;
                return 1;
            }
            case 203u: { /* OpenPatchDataStorageByCurrentProcess */
                const char *patch_env = getenv("RECOMPDECK_PATCH_ROMFS_DIR");
                if (!patch_env || patch_env[0] == '\0') {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                    return 1;
                }
                char patch_path[FS_MAX_PATH];
                struct stat pst;
                if (stat(patch_env, &pst) != 0) {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                    return 1;
                }
                if (S_ISDIR(pst.st_mode)) {
                    int pn = snprintf(patch_path, sizeof(patch_path), "%s/romfs.bin", patch_env);
                    if (pn <= 0 || (size_t)pn >= sizeof(patch_path) || stat(patch_path, &pst) != 0 || !S_ISREG(pst.st_mode)) {
                        *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                        return 1;
                    }
                } else if (S_ISREG(pst.st_mode)) {
                    int pn = snprintf(patch_path, sizeof(patch_path), "%s", patch_env);
                    if (pn <= 0 || (size_t)pn >= sizeof(patch_path)) {
                        *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                        return 1;
                    }
                } else {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                    return 1;
                }
                int pfd = open(patch_path, O_RDONLY | O_CLOEXEC | O_BINARY);
                if (pfd < 0) {
                    *ctx->out_result = FS_RESULT_PATH_NOT_FOUND;
                    return 1;
                }
                pthread_mutex_lock(&g_fs_mtx);
                FsHandleSlot *s = fs_alloc_slot_locked(FS_OBJ_STORAGE_PATCH);
                if (!s) {
                    pthread_mutex_unlock(&g_fs_mtx);
                    close(pfd);
                    *ctx->out_result = FS_RESULT_TARGET_LOCKED;
                    return 1;
                }
                s->fd = pfd;
                s->read_only = 1;
                *ctx->out_handle = s->handle;
                pthread_mutex_unlock(&g_fs_mtx);
                *ctx->out_result = FS_RESULT_OK;
                return 1;
            }
            case 1005u: {
                uint32_t mode = 0u;
                memcpy(payload, &mode, 4);
                *ctx->payload_sz = 4u;
                return 1;
            }
            case 1011u: {
                uint32_t vals[2] = { 0u, 1u };
                memcpy(payload, vals, 8);
                *ctx->payload_sz = 8u;
                return 1;
            }
            case 1200u: {
                /* OpenMultiCommitManager */
                pthread_mutex_lock(&g_fs_mtx);
                FsHandleSlot *s = fs_alloc_slot_locked(FS_OBJ_COMMIT_MGR);
                if (!s) {
                    pthread_mutex_unlock(&g_fs_mtx);
                    *ctx->out_result = FS_RESULT_TARGET_LOCKED;
                    return 1;
                }
                *ctx->out_handle = s->handle;
                pthread_mutex_unlock(&g_fs_mtx);
                *ctx->out_result = FS_RESULT_OK;
                return 1;
            }
            default:
                *ctx->out_result = FS_RESULT_UNSUPPORTED;
                return 1;
        }
    }

    if (handle == HLE_HANDLE_FS_STORAGE) {
        fs_dispatch_storage(ctx, NULL);
        return 1;
    }

    if (handle >= FS_HANDLE_BASE && handle <= FS_HANDLE_MAX) {
        pthread_mutex_lock(&g_fs_mtx);
        FsHandleSlot *s = fs_find_slot_locked(handle);
        if (!s) {
            pthread_mutex_unlock(&g_fs_mtx);
            *ctx->out_result = FS_RESULT_TARGET_LOCKED;
            return 1;
        }
        FsObjKind kind = s->kind;
        char root_copy[512];
        int ro = s->read_only;
        int fd = s->fd;
        uint32_t open_mode = s->open_mode;
        snprintf(root_copy, sizeof(root_copy), "%s", s->root_dir);
        pthread_mutex_unlock(&g_fs_mtx);

        switch (kind) {
            case FS_OBJ_STORAGE_ROMFS:
            case FS_OBJ_STORAGE_PATCH:
                fs_dispatch_storage(ctx, s);
                break;
            case FS_OBJ_FILESYSTEM:
                fs_dispatch_filesystem(ctx, root_copy, ro);
                break;
            case FS_OBJ_FILE:
                fs_dispatch_file(ctx, fd, open_mode);
                break;
            case FS_OBJ_DIRECTORY:
                pthread_mutex_lock(&g_fs_mtx);
                s = fs_find_slot_locked(handle);
                if (s && s->kind == FS_OBJ_DIRECTORY) {
                    fs_dispatch_directory(ctx, s);
                } else {
                    *ctx->out_result = FS_RESULT_TARGET_LOCKED;
                }
                pthread_mutex_unlock(&g_fs_mtx);
                break;
            case FS_OBJ_COMMIT_MGR:
                fs_dispatch_commit_mgr(ctx);
                break;
            default:
                *ctx->out_result = FS_RESULT_UNSUPPORTED;
                break;
        }
        return 1;
    }

    return 0;
}
