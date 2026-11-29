// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "timestamp_interval.hpp"
#include "window_range_offset.hpp"
#include "fixtures/timestamp_interval_oracle/timestamp_interval_oracle.inc"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace {

namespace ti = cugeo::geometry::cudf::detail::timestamp_interval;

int g_failures = 0;

void check(bool ok, char const* what, std::size_t cell, bool subtract) {
  if (ok) return;
  ++g_failures;
  std::fprintf(stderr, "cell %zu (%s): %s\n", cell, subtract ? "-" : "+", what);
}

void compare(std::size_t index, timestamp_interval_oracle::Cell const& cell, bool subtract) {
  auto const& want = subtract ? cell.minus : cell.plus;
  ti::Interval const span{cell.interval.months, cell.interval.days, cell.interval.micros};
  ti::Wide got = 0;
  auto const ok = ti::shift(cell.timestamp, span, subtract, &got) == ti::ShiftError::kNone;
  if (want.sqlstate != nullptr) {
    check(!ok && std::strcmp(want.sqlstate, "22008") == 0, "PostgreSQL raises 22008", index,
          subtract);
    return;
  }
  check(ok, "PostgreSQL has a value", index, subtract);
  auto const expected = static_cast<ti::Wide>(want.days) * ti::kMicrosPerDay + want.time_of_day;
  check(got == expected, "value differs from PostgreSQL", index, subtract);
}

// Hand-checked anchors that read the oracle's intent directly.
void anchors() {
  constexpr std::int64_t day = 86'400'000'000;
  // 2024-01-31 + 1 month = 2024-02-29 (leap), - 1 month = 2023-12-31.
  constexpr std::int64_t jan31 = 19'753 * day;
  ti::Wide got = 0;
  check(ti::shift(jan31, {1, 0, 0}, false, &got) == ti::ShiftError::kNone &&
            got == 19'782 * static_cast<ti::Wide>(day),
        "2024-01-31 + 1 month", 0, false);
  check(ti::shift(jan31, {1, 0, 0}, true, &got) == ti::ShiftError::kNone &&
            got == 19'722 * static_cast<ti::Wide>(day),
        "2024-01-31 - 1 month", 0, true);
  // Each field's minimum has no representable additive inverse in that field.
  check(ti::shift(jan31, {INT32_MIN, 0, 0}, true, &got) ==
            ti::ShiftError::kIntervalOutOfRange,
        "month negation cause", 0, true);
  check(ti::shift(jan31, {0, INT32_MIN, 0}, true, &got) ==
            ti::ShiftError::kIntervalOutOfRange,
        "day negation cause", 0, true);
  check(ti::shift(jan31, {0, 0, INT64_MIN}, true, &got) ==
            ti::ShiftError::kIntervalOutOfRange,
        "microsecond negation cause", 0, true);
  check(ti::shift(jan31, {71'582'789, INT32_MIN, 0}, true, &got) ==
            ti::ShiftError::kIntervalOutOfRange,
        "negation precedes timestamp arithmetic", 0, true);
  // A month or day before the inclusive lower bound, or a microsecond at
  // the exclusive upper bound, is outside PostgreSQL's timestamp range.
  constexpr ti::Wide low = -210'866'803'200'000'000;
  constexpr ti::Wide end = static_cast<ti::Wide>(9'224'318'016'000'000'000ULL);
  check(ti::shift(low, {1, 0, 0}, true, &got) == ti::ShiftError::kTimestampOutOfRange,
        "month timestamp-bound cause", 0, true);
  check(ti::shift(low, {0, 1, 0}, true, &got) == ti::ShiftError::kTimestampOutOfRange,
        "day timestamp-bound cause", 0, true);
  check(ti::shift(end - 1, {0, 0, 1}, false, &got) == ti::ShiftError::kTimestampOutOfRange,
        "microsecond timestamp-bound cause", 0, false);
}

// Canonical "<months> <days>" only: two int32s, one space, no '+', no
// leading zeros, no "-0".
void interval_texts() {
  auto const parse = [](std::string_view text) {
    cugeo_geometry_cudf_bytes const bytes{reinterpret_cast<std::uint8_t const*>(text.data()), text.size()};
    return cugeo::geometry::cudf::detail::interval_offset(bytes);
  };
  auto const is = [&](std::string_view text, std::int32_t months, std::int32_t days) {
    auto const value = parse(text);
    return value.has_value() && value->months == months && value->days == days;
  };
  check(is("0 0", 0, 0), "0 0", 0, false);
  check(is("1 -40", 1, -40), "1 -40", 0, false);
  check(is("-2147483648 2147483647", INT32_MIN, INT32_MAX), "int32 ends", 0, false);
  for (auto const bad : {"", "0", "0  0", " 0 0", "0 0 ", "+1 0", "01 0", "-0 0", "1 x",
                         "2147483648 0", "0 -2147483649", "1e0 0"}) {
    check(!parse(bad).has_value(), bad, 0, false);
  }
}

}

int main() {
  anchors();
  interval_texts();
  std::size_t index = 0;
  for (auto const& cell : timestamp_interval_oracle::kCells) {
    compare(index, cell, false);
    compare(index, cell, true);
    ++index;
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "timestamp_interval: %d failures\n", g_failures);
    return EXIT_FAILURE;
  }
  std::printf("timestamp_interval: %zu cells x 2: PASS\n", index);
  return EXIT_SUCCESS;
}
