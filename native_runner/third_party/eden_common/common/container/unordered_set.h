// SPDX-License-Identifier: MIT
#pragma once

#include <unordered_set>

namespace Common {

template <class K, class Hash = std::hash<K>, class KeyEqual = std::equal_to<K>,
          class Allocator = std::allocator<K>>
using unordered_set = std::unordered_set<K, Hash, KeyEqual, Allocator>;

} // namespace Common
