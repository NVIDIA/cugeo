// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace cugeo::geometry::cudf::detail {

template <class T>
constexpr bool checked_add(T left, T right, T& result) noexcept {
  static_assert(std::numeric_limits<T>::is_integer);
  if (right > std::numeric_limits<T>::max() - left) return false;
  result = static_cast<T>(left + right);
  return true;
}

template <class T>
constexpr bool checked_mul(T left, T right, T& result) noexcept {
  static_assert(std::numeric_limits<T>::is_integer);
  if (left != 0 && right > std::numeric_limits<T>::max() / left) return false;
  result = static_cast<T>(left * right);
  return true;
}

// Throwing forms for extents that must fit: overflow is CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
// naming `subject`.
inline std::uint64_t checked_add(std::uint64_t left, std::uint64_t right,
                                 char const* subject) {
  if (!checked_add(left, right, left)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, subject);
  }
  return left;
}

inline std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                                      char const* subject) {
  if (!checked_mul(left, right, left)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, subject);
  }
  return left;
}

// A worst-case product used only to sanity-bound actual counts. It saturates
// instead of refusing: the estimate is not work the query must do.
inline std::uint64_t saturating_multiply(std::uint64_t left,
                                         std::uint64_t right) noexcept {
  std::uint64_t result{};
  return checked_mul(left, right, result)
             ? result
             : std::numeric_limits<std::uint64_t>::max();
}

inline bool to_size(std::uint64_t value, std::size_t& result) noexcept {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) return false;
  result = static_cast<std::size_t>(value);
  return true;
}

inline bool checked_range(std::uint64_t offset, std::uint64_t count,
                          std::uint64_t limit, std::size_t& begin,
                          std::size_t& end) noexcept {
  std::uint64_t finish{};
  if (!checked_add(offset, count, finish) || finish > limit ||
      !to_size(offset, begin) || !to_size(finish, end)) {
    return false;
  }
  return true;
}

}
