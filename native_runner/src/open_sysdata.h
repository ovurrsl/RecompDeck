// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_OPEN_SYSDATA_H
#define RECOMPDECK_OPEN_SYSDATA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OpenMiiCharInfo {
    uint8_t create_id[16];
    char nickname[22]; /* UTF-8 null-terminated fallback */
    uint8_t font_region;
    uint8_t favorite_color;
    uint8_t gender;
    uint8_t height;
    uint8_t build;
    uint8_t faceline_type;
    uint8_t hair_type;
    uint8_t eye_type;
    uint8_t eyebrow_type;
    uint8_t nose_type;
    uint8_t mouth_type;
} OpenMiiCharInfo;

/*
 * Resolve Nintendo Private Use Area codepoints (U+E000..U+E0FF) to open-source
 * human-readable glyph tokens (e.g. "[A]", "[B]", "[ZL]") so prompts never render as boxes.
 * When swap_ab_glyphs is true, swaps [A]<->[B] and [X]<->[Y] hints for Steam Deck layout.
 */
const char *open_sysdata_resolve_pua_glyph(uint32_t codepoint, bool swap_ab_glyphs);

/* Populate a clean open-source default Mii profile (zero proprietary firmware required). */
void open_sysdata_populate_default_mii(OpenMiiCharInfo *out_mii, uint32_t player_index);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_OPEN_SYSDATA_H */
