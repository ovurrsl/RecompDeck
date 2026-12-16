// SPDX-License-Identifier: AGPL-3.0-or-later
#include "open_sysdata.h"

#include <stdio.h>
#include <string.h>

const char *open_sysdata_resolve_pua_glyph(uint32_t codepoint, bool swap_ab_glyphs) {
    if (codepoint < 0xE000u || codepoint > 0xE0FFu) {
        return NULL;
    }
    switch (codepoint) {
        case 0xE0A0u: return swap_ab_glyphs ? "[B]" : "[A]";
        case 0xE0A1u: return swap_ab_glyphs ? "[A]" : "[B]";
        case 0xE0A2u: return swap_ab_glyphs ? "[Y]" : "[X]";
        case 0xE0A3u: return swap_ab_glyphs ? "[X]" : "[Y]";
        case 0xE0A4u: return "[L]";
        case 0xE0A5u: return "[R]";
        case 0xE0A6u: return "[ZL]";
        case 0xE0A7u: return "[ZR]";
        case 0xE0A8u: return "[SL]";
        case 0xE0A9u: return "[SR]";
        case 0xE0AFu: return "[D-UP]";
        case 0xE0B0u: return "[D-DOWN]";
        case 0xE0B1u: return "[D-LEFT]";
        case 0xE0B2u: return "[D-RIGHT]";
        case 0xE0B3u: return "[+]";
        case 0xE0B4u: return "[-]";
        case 0xE0B5u: return "[HOME]";
        case 0xE0B6u: return "[CAPTURE]";
        case 0xE0C0u: return "[L-STICK]";
        case 0xE0C1u: return "[R-STICK]";
        default:      return "[ICON]";
    }
}

void open_sysdata_populate_default_mii(OpenMiiCharInfo *out_mii, uint32_t player_index) {
    if (!out_mii) return;
    memset(out_mii, 0, sizeof(*out_mii));

    /* Deterministic open UUID prefix 'RDECKMII' */
    const uint8_t prefix[8] = { 'R', 'D', 'E', 'C', 'K', 'M', 'I', 'I' };
    memcpy(out_mii->create_id, prefix, sizeof(prefix));
    out_mii->create_id[15] = (uint8_t)(player_index & 0xFFu);

    snprintf(out_mii->nickname, sizeof(out_mii->nickname), "DeckP%u", (player_index % 8u) + 1u);
    out_mii->font_region = 0;
    out_mii->favorite_color = (uint8_t)((player_index + 3u) % 12u);
    out_mii->gender = 0;
    out_mii->height = 64;
    out_mii->build = 64;
    out_mii->faceline_type = 0;
    out_mii->hair_type = 1;
    out_mii->eye_type = 2;
    out_mii->eyebrow_type = 0;
    out_mii->nose_type = 1;
    out_mii->mouth_type = 3;
}
