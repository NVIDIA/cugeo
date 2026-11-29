// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The host oracle of the generic AGGREGATE's Float8 SUM and AVG (TOLERANCE
// contract): the correctly rounded exact sum of a group's values, with
// PostgreSQL's NULL, non-finite and signed-zero rules; AVG is that sum over
// the count of non-NULL values.
#include "live_exact_sum.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace exact_float8_oracle {

struct Expected final {
  std::int64_t count{};
  std::optional<double> sum;
  std::optional<double> average;
};

// COUNT(v), SUM(v) and AVG(v) of one group's values (NULL: no value).
inline Expected exact_oracle(std::vector<std::optional<double>> const& values) {
  Expected out;
  std::vector<double> finite;
  bool nan = false, positive = false, negative = false, all_negative_zero = true;
  for (auto const& v : values) {
    if (!v) continue;
    ++out.count;
    if (std::isnan(*v)) nan = true;
    else if (std::isinf(*v)) (*v > 0 ? positive : negative) = true;
    else finite.push_back(*v);
    if (!(*v == 0.0 && std::signbit(*v))) all_negative_zero = false;
  }
  if (out.count == 0) return out;
  double sum{};
  if (nan || (positive && negative)) sum = std::numeric_limits<double>::quiet_NaN();
  else if (positive) sum = std::numeric_limits<double>::infinity();
  else if (negative) sum = -std::numeric_limits<double>::infinity();
  else sum = exact_sum::fsum(finite);
  // float8_accum starts its sum at +0, so only SUM keeps an all -0 sign.
  if (sum == 0.0) sum = 0.0;
  out.sum = sum == 0.0 && all_negative_zero ? -0.0 : sum;
  out.average = sum / static_cast<double>(out.count);
  return out;
}

}
