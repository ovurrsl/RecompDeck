// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "atomic_save.h"

#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

int atomic_save_stage(const char *save_root, const char *rel_path, const void *data, size_t size) {
    if (!save_root || !rel_path || (!data && size > 0)) return -1;

    char stage_dir[512];
    snprintf(stage_dir, sizeof(stage_dir), "%s/save_staging", save_root);
    mkdir(stage_dir, 0755);

    char stage_file[1024];
    snprintf(stage_file, sizeof(stage_file), "%s/%s.tmp", stage_dir, rel_path);

    int fd = open(stage_file, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return -1;

    const unsigned char *ptr = (const unsigned char *)data;
    size_t written = 0;
    while (written < size) {
        ssize_t n = write(fd, ptr + written, size - written);
        if (n <= 0) {
            close(fd);
            return -1;
        }
        written += (size_t)n;
    }
    fsync(fd);
    close(fd);
    return 0;
}

int atomic_save_commit(const char *save_root, const char *rel_path) {
    if (!save_root || !rel_path) return -1;

    char stage_file[1024];
    char final_file[1024];
    snprintf(stage_file, sizeof(stage_file), "%s/save_staging/%s.tmp", save_root, rel_path);
    snprintf(final_file, sizeof(final_file), "%s/%s", save_root, rel_path);

    if (rename(stage_file, final_file) != 0) {
        return -1;
    }

    int dir_fd = open(save_root, O_RDONLY | O_DIRECTORY);
    if (dir_fd >= 0) {
        fsync(dir_fd);
        close(dir_fd);
    }
    return 0;
}
