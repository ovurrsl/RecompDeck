// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "swkbd_osk.h"

#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#ifndef O_BINARY
#define O_BINARY 0
#endif

const char *deck_swkbd_gamescope_uri(bool multiline) {
    return multiline ? "steam://open/keyboard?mode=multiline" : "steam://open/keyboard";
}

HorizonAccountUid deck_account_uid_from_steamid64(uint64_t steam_id64) {
    HorizonAccountUid uid;
    /* Non-zero deterministic 128-bit UID isolated per SteamID64 */
    uid.lo = steam_id64 ? steam_id64 : 0x0110000100000001ULL;
    uid.hi = 0x5245434F4D50444BULL; /* 'RECOMPDK' */
    return uid;
}

int deck_virtual_amiibo_load(VirtualAmiiboState *state, const char *bin_path) {
    if (!state || !bin_path) return -1;
    memset(state, 0, sizeof(*state));

    int fd = open(bin_path, O_RDONLY | O_CLOEXEC | O_BINARY);
    if (fd < 0) return -1;

    ssize_t n = read(fd, state->raw_ntag215, NTAG215_AMIIBO_SIZE);
    close(fd);
    if (n <= 0) return -1;

    state->loaded_size = (size_t)n;
    state->mounted = true;
    return 0;
}

void deck_virtual_amiibo_eject(VirtualAmiiboState *state) {
    if (!state) return;
    memset(state, 0, sizeof(*state));
}
