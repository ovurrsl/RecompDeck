// SPDX-License-Identifier: MIT
#pragma once

#include "common/common_types.h"

namespace Settings {

struct BoolSetting {
    bool value = false;
    bool GetValue() const noexcept { return value; }
    operator bool() const noexcept { return value; }
};

struct ResolutionInfo {
    bool active = false;
    u32 up_scale = 1;
    u32 down_shift = 0;
    float up_factor = 1.0f;
    float down_factor = 1.0f;
};

struct Values {
    ResolutionInfo resolution_info{};
    BoolSetting disable_shader_loop_safety_checks{};
    BoolSetting fix_bloom_effects{};
    BoolSetting renderer_debug{};
};

inline Values values{};

} // namespace Settings
