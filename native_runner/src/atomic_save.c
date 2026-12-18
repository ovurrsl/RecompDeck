// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "atomic_save.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_BINARY
#define O_BINARY 0
#endif

static int atomic_validate_rel_path(const char *rel_path) {
    if (!rel_path || rel_path[0] == '\0') return -1;
    if (rel_path[0] == '/' || rel_path[0] == '\\') return -1;
    if (strstr(rel_path, "..") != NULL) return -1;
    if (strchr(rel_path, '\\') != NULL) return -1;
    return 0;
}

static int atomic_mkdir_p(const char *dir_path) {
    if (!dir_path || dir_path[0] == '\0') return -1;
    char buf[1024];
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

static int atomic_mkdir_parents(const char *file_path) {
    if (!file_path || file_path[0] == '\0') return -1;
    const char *slash = strrchr(file_path, '/');
#ifdef _WIN32
    const char *bslash = strrchr(file_path, '\\');
    if (bslash && (!slash || bslash > slash)) {
        slash = bslash;
    }
#endif
    if (!slash || slash == file_path) return 0;
    size_t dir_len = (size_t)(slash - file_path);
    char dir_buf[1024];
    if (dir_len >= sizeof(dir_buf)) return -1;
    memcpy(dir_buf, file_path, dir_len);
    dir_buf[dir_len] = '\0';
    return atomic_mkdir_p(dir_buf);
}

static void atomic_fsync_parent(const char *file_path) {
#ifdef _WIN32
    (void)file_path;
#else
    const char *slash = strrchr(file_path, '/');
    if (!slash || slash == file_path) return;
    size_t dir_len = (size_t)(slash - file_path);
    char dir_buf[1024];
    if (dir_len >= sizeof(dir_buf)) return;
    memcpy(dir_buf, file_path, dir_len);
    dir_buf[dir_len] = '\0';
    int fd = open(dir_buf, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) {
        fsync(fd);
        close(fd);
    }
#endif
}

int atomic_save_stage(const char *save_root, const char *rel_path, const void *data, size_t size) {
    if (!save_root || save_root[0] == '\0' || (!data && size > 0)) return -1;
    if (atomic_validate_rel_path(rel_path) != 0) return -1;

    char stage_file[1024];
    int n = snprintf(stage_file, sizeof(stage_file), "%s/save_staging/%s.tmp", save_root, rel_path);
    if (n <= 0 || (size_t)n >= sizeof(stage_file)) return -1;

    if (atomic_mkdir_parents(stage_file) != 0) return -1;

    int fd = open(stage_file, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_BINARY, 0644);
    if (fd < 0) return -1;

    const unsigned char *ptr = (const unsigned char *)data;
    size_t written = 0;
    while (written < size) {
        ssize_t w = write(fd, ptr + written, size - written);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            close(fd);
            return -1;
        }
        written += (size_t)w;
    }
    fsync(fd);
    close(fd);
    return 0;
}

int atomic_save_commit(const char *save_root, const char *rel_path) {
    if (!save_root || save_root[0] == '\0') return -1;
    if (atomic_validate_rel_path(rel_path) != 0) return -1;

    char stage_file[1024];
    char final_file[1024];
    int n1 = snprintf(stage_file, sizeof(stage_file), "%s/save_staging/%s.tmp", save_root, rel_path);
    int n2 = snprintf(final_file, sizeof(final_file), "%s/%s", save_root, rel_path);
    if (n1 <= 0 || (size_t)n1 >= sizeof(stage_file)) return -1;
    if (n2 <= 0 || (size_t)n2 >= sizeof(final_file)) return -1;

    if (atomic_mkdir_parents(final_file) != 0) return -1;

#ifdef _WIN32
    if (!MoveFileExA(stage_file, final_file, MOVEFILE_REPLACE_EXISTING)) {
        return -1;
    }
#else
    if (rename(stage_file, final_file) != 0) {
        return -1;
    }
#endif

    atomic_fsync_parent(final_file);
#ifndef _WIN32
    int dir_fd = open(save_root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd >= 0) {
        fsync(dir_fd);
        close(dir_fd);
    }
#endif
    return 0;
}

static int atomic_commit_stage_walk(const char *save_root, const char *stage_root, const char *sub_rel) {
    char cur_dir[1024];
    if (sub_rel && sub_rel[0] != '\0') {
        int n = snprintf(cur_dir, sizeof(cur_dir), "%s/%s", stage_root, sub_rel);
        if (n <= 0 || (size_t)n >= sizeof(cur_dir)) return -1;
    } else {
        int n = snprintf(cur_dir, sizeof(cur_dir), "%s", stage_root);
        if (n <= 0 || (size_t)n >= sizeof(cur_dir)) return -1;
    }

    DIR *d = opendir(cur_dir);
    if (!d) return 0;

    int rc = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        char entry_path[1024];
        int en = snprintf(entry_path, sizeof(entry_path), "%s/%s", cur_dir, ent->d_name);
        if (en <= 0 || (size_t)en >= sizeof(entry_path)) continue;

        struct stat st;
        if (stat(entry_path, &st) != 0) continue;

        char child_rel[1024];
        if (sub_rel && sub_rel[0] != '\0') {
            en = snprintf(child_rel, sizeof(child_rel), "%s/%s", sub_rel, ent->d_name);
        } else {
            en = snprintf(child_rel, sizeof(child_rel), "%s", ent->d_name);
        }
        if (en <= 0 || (size_t)en >= sizeof(child_rel)) continue;

        if (S_ISDIR(st.st_mode)) {
            if (atomic_commit_stage_walk(save_root, stage_root, child_rel) != 0) {
                rc = -1;
            }
        } else if (S_ISREG(st.st_mode)) {
            size_t rlen = strlen(child_rel);
            if (rlen > 4u && strcmp(child_rel + rlen - 4u, ".tmp") == 0) {
                child_rel[rlen - 4u] = '\0';
                if (atomic_save_commit(save_root, child_rel) != 0) {
                    rc = -1;
                }
            }
        }
    }
    closedir(d);
    return rc;
}

int atomic_save_commit_all(const char *save_root) {
    if (!save_root || save_root[0] == '\0') return -1;
    char stage_root[1024];
    int n = snprintf(stage_root, sizeof(stage_root), "%s/save_staging", save_root);
    if (n <= 0 || (size_t)n >= sizeof(stage_root)) return -1;
    return atomic_commit_stage_walk(save_root, stage_root, "");
}
