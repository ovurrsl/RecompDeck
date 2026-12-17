// SPDX-License-Identifier: MIT
#pragma once

#include <cstdio>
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

#define LOG_TRACE(log_class, ...) do { (void)sizeof(#log_class); } while (0)
#define LOG_DEBUG(log_class, ...) do { (void)sizeof(#log_class); } while (0)
#define LOG_INFO(log_class, ...) do { (void)sizeof(#log_class); } while (0)
#define LOG_WARNING(log_class, ...)                                                                \
    do {                                                                                           \
        std::fprintf(stderr, "[WARN:" #log_class "] %s\n", fmt::format(__VA_ARGS__).c_str());      \
    } while (0)
#define LOG_ERROR(log_class, ...)                                                                  \
    do {                                                                                           \
        std::fprintf(stderr, "[ERR:" #log_class "] %s\n", fmt::format(__VA_ARGS__).c_str());       \
    } while (0)
#define LOG_CRITICAL(log_class, ...)                                                               \
    do {                                                                                           \
        std::fprintf(stderr, "[CRIT:" #log_class "] %s\n", fmt::format(__VA_ARGS__).c_str());      \
    } while (0)
