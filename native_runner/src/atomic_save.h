// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_ATOMIC_SAVE_H
#define RECOMPDECK_ATOMIC_SAVE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Write save payload to save_staging/<rel_path>.tmp, fsync, and atomically rename() on CommitSaveData.
   Nested relative paths (e.g. "0/game_data.sav") are supported; parent dirs are created automatically. */
int atomic_save_stage(const char *save_root, const char *rel_path, const void *data, size_t size);
int atomic_save_commit(const char *save_root, const char *rel_path);
int atomic_save_commit_all(const char *save_root);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_ATOMIC_SAVE_H */
