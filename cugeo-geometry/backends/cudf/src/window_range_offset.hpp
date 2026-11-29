// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "cugeo/geometry/cudf/api.h"

#include <cstdint>
#include <optional>
#include <string_view>

namespace cugeo::geometry::cudf::detail {

// (-1)^negative * coefficient * 10^exponent.
struct NumericOffset final {
  bool negative{};
  __uint128_t coefficient{};
  std::int32_t exponent{};
};

// "[-]<coefficient>e<exponent>": the coefficient 1 to 38 digits without
// leading zeros (or "0"), the exponent a decimal int32.
inline std::optional<NumericOffset> numeric_offset(cugeo_geometry_cudf_bytes bytes) noexcept {
  if (bytes.data == nullptr || bytes.size == 0) return std::nullopt;
  std::string_view text(reinterpret_cast<char const*>(bytes.data), bytes.size);
  NumericOffset value;
  auto const split = text.find('e');
  if (split == std::string_view::npos) return std::nullopt;
  auto digits = text.substr(0, split);
  auto exponent = text.substr(split + 1);
  if (!digits.empty() && digits.front() == '-') {
    value.negative = true;
    digits.remove_prefix(1);
  }
  if (digits.empty() || digits.size() > 38 || (digits.size() > 1 && digits.front() == '0')) {
    return std::nullopt;
  }
  for (auto const c : digits) {
    if (c < '0' || c > '9') return std::nullopt;
    value.coefficient = value.coefficient * 10 + static_cast<unsigned>(c - '0');
  }
  bool negative_exponent = false;
  if (!exponent.empty() && exponent.front() == '-') {
    negative_exponent = true;
    exponent.remove_prefix(1);
  }
  if (exponent.empty() || exponent.size() > 10) return std::nullopt;
  std::int64_t magnitude = 0;
  for (auto const c : exponent) {
    if (c < '0' || c > '9') return std::nullopt;
    magnitude = magnitude * 10 + (c - '0');
  }
  if (negative_exponent) magnitude = -magnitude;
  if (magnitude < INT32_MIN || magnitude > INT32_MAX) return std::nullopt;
  value.exponent = static_cast<std::int32_t>(magnitude);
  return value;
}

// An INTERVAL offset's months and days (its microseconds are the argument
// word).
struct IntervalOffset final {
  std::int32_t months{};
  std::int32_t days{};
};

// "<months> <days>": two decimal int32s, each "0" or an optional '-' and
// digits without a leading zero, separated by one space.
inline std::optional<IntervalOffset> interval_offset(cugeo_geometry_cudf_bytes bytes) noexcept {
  if (bytes.data == nullptr || bytes.size == 0) return std::nullopt;
  std::string_view text(reinterpret_cast<char const*>(bytes.data), bytes.size);
  auto const split = text.find(' ');
  if (split == std::string_view::npos) return std::nullopt;
  auto const field = [](std::string_view digits) -> std::optional<std::int32_t> {
    auto const negative = !digits.empty() && digits.front() == '-';
    if (negative) digits.remove_prefix(1);
    if (digits.empty() || digits.size() > 10 || (digits.size() > 1 && digits.front() == '0') ||
        (negative && digits == "0")) {
      return std::nullopt;
    }
    std::int64_t magnitude = 0;
    for (auto const c : digits) {
      if (c < '0' || c > '9') return std::nullopt;
      magnitude = magnitude * 10 + (c - '0');
    }
    auto const value = negative ? -magnitude : magnitude;
    if (value < INT32_MIN || value > INT32_MAX) return std::nullopt;
    return static_cast<std::int32_t>(value);
  };
  auto const months = field(text.substr(0, split));
  auto const days = field(text.substr(split + 1));
  if (!months.has_value() || !days.has_value()) return std::nullopt;
  return IntervalOffset{*months, *days};
}

}
