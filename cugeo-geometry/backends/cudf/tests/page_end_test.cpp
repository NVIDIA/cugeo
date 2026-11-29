// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_page_end.hpp"

#include <cassert>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::stage::page_end;

constexpr std::int32_t kMax = std::numeric_limits<std::int32_t>::max();

// The page ends a loop `for (begin = 0; begin < total; begin = end)` visits.
std::vector<std::int32_t> ends(std::int32_t step, std::int32_t total) {
  std::vector<std::int32_t> out;
  for (std::int32_t begin = 0; begin < total; begin = out.back()) {
    out.push_back(page_end(begin, step, total));
    assert(out.back() > begin && out.back() <= total);
  }
  return out;
}

// The pages the same loop visits, in a constant expression: a signed overflow
// on the way makes it ill-formed, so a static_assert over it fails to compile.
constexpr std::int32_t pages(std::int32_t step, std::int32_t total) {
  std::int32_t count = 0;
  for (std::int32_t begin = 0, end = 0; begin < total; begin = end) {
    end = page_end(begin, step, total);
    ++count;
  }
  return count;
}

constexpr std::int32_t kBillion = 1'000'000'000;

// Totals whose last page starts within `step` of INT32_MAX, where
// `begin + step` leaves INT32, and exact and one-past fits of whole pages.
static_assert(pages(kBillion, kMax) == 3);
static_assert(pages(kMax / 2 + 1, kMax) == 2);
static_assert(pages(kMax - 1, kMax) == 2);
static_assert(pages(kMax, kMax) == 1);
static_assert(pages(kBillion, kMax - 1) == 3);
static_assert(pages(kBillion, 2 * kBillion) == 2);
static_assert(pages(kBillion, 2 * kBillion + 1) == 3);

}

int main() {
  // A full last page ends exactly at INT32_MAX; the next begin would be
  // 3 * 2^30, past INT32.
  assert((ends(std::int32_t{1} << 30, kMax) ==
          std::vector<std::int32_t>{std::int32_t{1} << 30, kMax}));
  assert((ends(kMax, kMax) == std::vector<std::int32_t>{kMax}));
  assert((ends(kMax - 1, kMax) == std::vector<std::int32_t>{kMax - 1, kMax}));
  assert((ends(kBillion, kMax) ==
          std::vector<std::int32_t>{kBillion, 2 * kBillion, kMax}));
  assert((ends(kBillion, 2 * kBillion) == std::vector<std::int32_t>{kBillion, 2 * kBillion}));
  assert(page_end(kMax - 1, kMax, kMax) == kMax);
  assert(page_end(kMax - 1, 1, kMax) == kMax);
  assert(page_end(0, 1, 1) == 1);
  assert((ends(3, 7) == std::vector<std::int32_t>{3, 6, 7}));
  assert((ends(7, 7) == std::vector<std::int32_t>{7}));
  static_assert(page_end(kMax - 2, 2, kMax) == kMax);
  static_assert(page_end(kMax - 3, 2, kMax) == kMax - 1);
  return 0;
}
