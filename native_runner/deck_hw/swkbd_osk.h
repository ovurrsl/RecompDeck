// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_SWKBD_OSK_H
#define RECOMPDECK_SWKBD_OSK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NTAG215_AMIIBO_SIZE 540u

typedef struct HorizonAccountUid {
    uint64_t lo;
    uint64_t hi;
} HorizonAccountUid;

typedef struct VirtualAmiiboState {
    bool mounted;
    uint8_t raw_ntag215[NTAG215_AMIIBO_SIZE];
    size_t loaded_size;
} VirtualAmiiboState;

/* Build SteamOS Gamescope On-Screen Keyboard URI for nn::swkbd::ShowKeyboard */
const char *deck_swkbd_gamescope_uri(bool multiline);

/* Derive deterministic offline nn::account::Uid from active SteamID64 */
HorizonAccountUid deck_account_uid_from_steamid64(uint64_t steam_id64);

/* Load a virtual Amiibo dump (nfp:user, 540-byte NTAG215) */
int deck_virtual_amiibo_load(VirtualAmiiboState *state, const char *bin_path);
void deck_virtual_amiibo_eject(VirtualAmiiboState *state);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_SWKBD_OSK_H */
