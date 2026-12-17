// SPDX-License-Identifier: MIT
#pragma once

#include <unordered_map>

namespace Common {

template <class K, class V, class Hash = std::hash<K>, class KeyEqual = std::equal_to<K>,
          class Allocator = std::allocator<std::pair<const K, V>>>
using unordered_map = std::unordered_map<K, V, Hash, KeyEqual, Allocator>;

} // namespace Common
