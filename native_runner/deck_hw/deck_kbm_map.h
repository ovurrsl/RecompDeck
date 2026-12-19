// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_DECK_KBM_MAP_H
#define RECOMPDECK_DECK_KBM_MAP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Guest pad state produced from keyboard and mouse input. Button bits use the
 * guest pad button numbering (bit 0 = A, 1 = B, 2 = X, 3 = Y, 6 = L, 7 = R,
 * 8 = ZL, 9 = ZR, 10 = Plus, 11 = Minus, 12..15 = DPad left/up/right/down).
 * Stick values are in the guest range -32767..32767. */
typedef struct DeckKbmPad {
    uint64_t buttons;
    int32_t lx;
    int32_t ly;
    int32_t rx;
    int32_t ry;
} DeckKbmPad;

/* SDL3 mouse button mask bits (SDL_BUTTON_LMASK / MMASK / RMASK). */
#define DECK_KBM_MOUSE_LEFT 0x1u
#define DECK_KBM_MOUSE_MIDDLE 0x2u
#define DECK_KBM_MOUSE_RIGHT 0x4u

/* Default stick deflection per pixel of relative mouse motion in one poll. */
#define DECK_KBM_DEFAULT_MOUSE_SCALE 1500.0f

/* Header-only so every translation unit and test harness can use it without
 * extra sources or include paths. */

#define DECK_KBM_STICK_MAX 32767

static inline int32_t deck_kbm_clamp_stick(int64_t v) {
    if (v > DECK_KBM_STICK_MAX) return DECK_KBM_STICK_MAX;
    if (v < -DECK_KBM_STICK_MAX) return -DECK_KBM_STICK_MAX;
    return (int32_t)v;
}

static inline bool deck_kbm_key(const bool *keys, int numkeys, int scancode) {
    return keys != NULL && scancode >= 0 && scancode < numkeys && keys[scancode];
}

/* SDL scancodes (USB HID usage ids). */
enum {
    DECK_KBM_SC_A = 4, DECK_KBM_SC_C = 6, DECK_KBM_SC_D = 7, DECK_KBM_SC_E = 8, DECK_KBM_SC_I = 12, DECK_KBM_SC_J = 13, DECK_KBM_SC_K = 14,
    DECK_KBM_SC_Q = 20, DECK_KBM_SC_S = 22, DECK_KBM_SC_U = 24, DECK_KBM_SC_V = 25, DECK_KBM_SC_W = 26, DECK_KBM_SC_X = 27, DECK_KBM_SC_Z = 29,
    DECK_KBM_SC_1 = 30, DECK_KBM_SC_3 = 32, DECK_KBM_SC_RETURN = 40, DECK_KBM_SC_ESCAPE = 41, DECK_KBM_SC_BACKSPACE = 42,
    DECK_KBM_SC_TAB = 43, DECK_KBM_SC_SPACE = 44, DECK_KBM_SC_RIGHT = 79, DECK_KBM_SC_LEFT = 80, DECK_KBM_SC_DOWN = 81, DECK_KBM_SC_UP = 82
};

/* Adds the keyboard mapping to pad. keys is indexed by SDL scancode (as
 * returned by SDL_GetKeyboardState) and holds numkeys entries; keys may be
 * NULL. Stick contributions are added to the existing values and clamped. */
static inline void deck_kbm_apply_keyboard(const bool *keys, int numkeys, DeckKbmPad *pad) {
    if (pad == NULL || keys == NULL || numkeys <= 0) return;
    static const struct { int scancode; int bit; } button_map[] = {
        {DECK_KBM_SC_UP, 13}, {DECK_KBM_SC_DOWN, 15}, {DECK_KBM_SC_LEFT, 12}, {DECK_KBM_SC_RIGHT, 14},
        {DECK_KBM_SC_RETURN, 0}, {DECK_KBM_SC_SPACE, 0}, {DECK_KBM_SC_Z, 0}, {DECK_KBM_SC_K, 0},
        {DECK_KBM_SC_ESCAPE, 1}, {DECK_KBM_SC_X, 1}, {DECK_KBM_SC_J, 1},
        {DECK_KBM_SC_C, 2}, {DECK_KBM_SC_I, 2},
        {DECK_KBM_SC_V, 3}, {DECK_KBM_SC_U, 3},
        {DECK_KBM_SC_Q, 6}, {DECK_KBM_SC_E, 7}, {DECK_KBM_SC_1, 8}, {DECK_KBM_SC_3, 9},
        {DECK_KBM_SC_TAB, 10}, {DECK_KBM_SC_BACKSPACE, 11},
    };
    for (size_t i = 0; i < sizeof(button_map) / sizeof(button_map[0]); i++) {
        if (deck_kbm_key(keys, numkeys, button_map[i].scancode)) {
            pad->buttons |= (1ULL << button_map[i].bit);
        }
    }
    int64_t lx = 0;
    int64_t ly = 0;
    if (deck_kbm_key(keys, numkeys, DECK_KBM_SC_W)) ly += DECK_KBM_STICK_MAX;
    if (deck_kbm_key(keys, numkeys, DECK_KBM_SC_S)) ly -= DECK_KBM_STICK_MAX;
    if (deck_kbm_key(keys, numkeys, DECK_KBM_SC_A)) lx -= DECK_KBM_STICK_MAX;
    if (deck_kbm_key(keys, numkeys, DECK_KBM_SC_D)) lx += DECK_KBM_STICK_MAX;
    if (lx != 0) pad->lx = deck_kbm_clamp_stick((int64_t)pad->lx + lx);
    if (ly != 0) pad->ly = deck_kbm_clamp_stick((int64_t)pad->ly + ly);
}

/* Adds the mouse mapping to pad: relative motion (pixels since the last poll)
 * drives the right stick, left button -> ZR, right button -> ZL, middle
 * button -> right stick click. scale is the stick deflection per pixel; a
 * non-positive scale uses DECK_KBM_DEFAULT_MOUSE_SCALE. */
static inline void deck_kbm_apply_mouse(float dx, float dy, uint32_t mouse_buttons, float scale, DeckKbmPad *pad) {
    if (pad == NULL) return;
    if (!(scale > 0.0f)) scale = DECK_KBM_DEFAULT_MOUSE_SCALE;
    if (mouse_buttons & DECK_KBM_MOUSE_LEFT) pad->buttons |= (1ULL << 9);   /* ZR */
    if (mouse_buttons & DECK_KBM_MOUSE_RIGHT) pad->buttons |= (1ULL << 8);  /* ZL */
    if (mouse_buttons & DECK_KBM_MOUSE_MIDDLE) pad->buttons |= (1ULL << 5); /* right stick click */
    /* Guard against NaN or huge values before converting to integers. */
    float sx = dx * scale;
    float sy = -dy * scale; /* mouse up (negative dy) pushes the stick up */
    if (!(sx == sx)) sx = 0.0f;
    if (!(sy == sy)) sy = 0.0f;
    if (sx > (float)DECK_KBM_STICK_MAX) sx = (float)DECK_KBM_STICK_MAX;
    if (sx < -(float)DECK_KBM_STICK_MAX) sx = -(float)DECK_KBM_STICK_MAX;
    if (sy > (float)DECK_KBM_STICK_MAX) sy = (float)DECK_KBM_STICK_MAX;
    if (sy < -(float)DECK_KBM_STICK_MAX) sy = -(float)DECK_KBM_STICK_MAX;
    if (sx != 0.0f) pad->rx = deck_kbm_clamp_stick((int64_t)pad->rx + (int64_t)sx);
    if (sy != 0.0f) pad->ry = deck_kbm_clamp_stick((int64_t)pad->ry + (int64_t)sy);
}

#ifdef __cplusplus
}
#endif

#endif
