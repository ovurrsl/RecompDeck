// SPDX-License-Identifier: MIT
#pragma once

#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <fmt/format.h>

#ifndef EDEN_FMT_ENUM_FORMATTER
#define EDEN_FMT_ENUM_FORMATTER
#if FMT_VERSION >= 80100
template <typename T>
struct fmt::formatter<T, std::enable_if_t<std::is_enum_v<T>, char>>
    : formatter<std::underlying_type_t<T>> {
    template <typename FormatContext>
    auto format(const T& value, FormatContext& ctx) const -> decltype(ctx.out()) {
        return fmt::formatter<std::underlying_type_t<T>>::format(
            static_cast<std::underlying_type_t<T>>(value), ctx);
    }
};
#endif
#endif

#define ASSERT(_a_)                                                                                \
    do {                                                                                           \
        if (!(_a_)) {                                                                              \
            std::fprintf(stderr, "[ASSERT] %s (%s:%d)\n", #_a_, __FILE__, __LINE__);               \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

#define ASSERT_MSG(_a_, ...)                                                                       \
    do {                                                                                           \
        if (!(_a_)) {                                                                              \
            std::fprintf(stderr, "[ASSERT] %s: %s (%s:%d)\n", #_a_,                                \
                         fmt::format(__VA_ARGS__).c_str(), __FILE__, __LINE__);                    \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

#define DEBUG_ASSERT(_a_) ASSERT(_a_)
#define DEBUG_ASSERT_MSG(_a_, ...) ASSERT_MSG(_a_, __VA_ARGS__)

#define UNREACHABLE()                                                                              \
    do {                                                                                           \
        std::fprintf(stderr, "[UNREACHABLE] %s:%d\n", __FILE__, __LINE__);                         \
        std::abort();                                                                              \
    } while (0)

#define UNREACHABLE_MSG(...)                                                                       \
    do {                                                                                           \
        std::fprintf(stderr, "[UNREACHABLE] %s (%s:%d)\n", fmt::format(__VA_ARGS__).c_str(),       \
                     __FILE__, __LINE__);                                                          \
        std::abort();                                                                              \
    } while (0)

#define UNIMPLEMENTED() UNREACHABLE()
#define UNIMPLEMENTED_MSG(...) UNREACHABLE_MSG(__VA_ARGS__)
