// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "exact_aggregate_arithmetic.hpp"

#include <cassert>
#include <cfenv>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

namespace {

using cugeo::geometry::cudf::detail::ExactArithmeticError;
using cugeo::geometry::cudf::detail::WideInteger;
using cugeo::geometry::cudf::detail::finalize_interval_average;
using cugeo::geometry::cudf::detail::interval_total_microseconds;
using cugeo::geometry::cudf::detail::justify_hours_microseconds;
using cugeo::geometry::cudf::detail::kMicrosecondsPerDay;
using cugeo::geometry::cudf::detail::PostgresDayTimeInterval;
using cugeo::geometry::cudf::detail::subtract_timestamp_milliseconds;

// AVG(end - start) over timestamp differences, accumulated exactly as the
// native reducer does: the whole microsecond sum plus the justify_hours day
// field sum.
[[nodiscard]] auto interval_average(
    std::initializer_list<std::int64_t> differences) {
  WideInteger microsecond_sum{};
  WideInteger day_sum{};
  for (auto const difference : differences) {
    microsecond_sum += difference;
    day_sum += justify_hours_microseconds(difference).days;
  }
  return finalize_interval_average(
      microsecond_sum, day_sum, static_cast<std::int64_t>(differences.size()));
}

[[nodiscard]] std::int64_t total(PostgresDayTimeInterval interval) {
  auto const result = interval_total_microseconds(interval);
  assert(result.ok());
  return result.value;
}

// Test-only rendering of a month-free interval with PostgreSQL's default
// IntervalStyle=postgres (EncodeInterval/AddPostgresIntPart/AppendSeconds).
// The product surface is Duration(microsecond), not interval text; this pins
// the day/time decomposition against the literal text PostgreSQL printed.
[[nodiscard]] std::string postgres_interval_text(
    PostgresDayTimeInterval interval) {
  std::string text;
  bool is_zero = true;
  bool is_before = false;
  if (interval.days != 0) {
    if (is_before && interval.days > 0) text += '+';
    text += std::to_string(interval.days) + " day";
    if (interval.days != 1) text += 's';
    is_before = interval.days < 0;
    is_zero = false;
  }
  auto remainder = interval.microseconds;
  auto const hours = remainder / 3'600'000'000;
  remainder -= hours * 3'600'000'000;
  auto const minutes = remainder / 60'000'000;
  remainder -= minutes * 60'000'000;
  auto const seconds = remainder / 1'000'000;
  auto const fraction = remainder - seconds * 1'000'000;
  if (is_zero || interval.microseconds != 0) {
    auto const minus = hours < 0 || minutes < 0 || seconds < 0 || fraction < 0;
    if (!is_zero) text += ' ';
    text += minus ? "-" : (is_before ? "+" : "");
    auto two = [](std::int64_t value) {
      auto digits = std::to_string(std::llabs(value));
      return digits.size() < 2 ? "0" + digits : digits;
    };
    text += two(hours) + ":" + two(minutes) + ":" + two(seconds);
    if (fraction != 0) {
      auto digits = std::to_string(std::llabs(fraction));
      digits.insert(0, 6 - digits.size(), '0');
      while (digits.back() == '0') digits.pop_back();
      text += "." + digits;
    }
  }
  return text;
}

void expect_postgres_average(std::initializer_list<std::int64_t> differences,
                             std::string_view expected_text,
                             std::int64_t expected_total) {
  auto const result = interval_average(differences);
  assert(result.ok() && !result.is_null);
  assert(postgres_interval_text(result.value) == expected_text);
  assert(total(result.value) == expected_total);
}

void timestamp_subtraction_and_duration_average_are_checked() {
  auto const zero = subtract_timestamp_milliseconds(0, 0);
  auto const one_millisecond = subtract_timestamp_milliseconds(1, 0);
  auto const negative_millisecond = subtract_timestamp_milliseconds(0, 1);
  assert(zero.ok() && zero.value == 0);
  assert(one_millisecond.ok() && one_millisecond.value == 1000);
  assert(negative_millisecond.ok() && negative_millisecond.value == -1000);

  // The exact 0 ms and 1 ms durations average to 500 microseconds.
  auto const half_millisecond =
      interval_average({zero.value, one_millisecond.value});
  assert(half_millisecond.ok());
  assert(!half_millisecond.is_null);
  assert(half_millisecond.value.days == 0);
  assert(half_millisecond.value.microseconds == 500);

  auto const safe_milliseconds =
      std::numeric_limits<std::int64_t>::max() / 1000;
  auto const safe = subtract_timestamp_milliseconds(safe_milliseconds, 0);
  assert(safe.ok());
  assert(safe.value == safe_milliseconds * 1000);
  assert(subtract_timestamp_milliseconds(
             std::numeric_limits<std::int64_t>::max(), 0)
             .error == ExactArithmeticError::kOverflow);
  assert(subtract_timestamp_milliseconds(
             std::numeric_limits<std::int64_t>::min(),
             std::numeric_limits<std::int64_t>::max())
             .error == ExactArithmeticError::kOverflow);
}

void interval_average_uses_binary64_rint_ties_to_even() {
  assert(std::fegetround() == FE_TONEAREST);
  for (auto const& test : {
           std::pair<WideInteger, std::int64_t>{1, 0},
           {3, 2},
           {5, 2},
           {-1, 0},
           {-3, -2},
           {-5, -2},
       }) {
    auto const result = finalize_interval_average(test.first, 0, 2);
    assert(result.ok() && !result.is_null);
    assert(result.value.days == 0);
    assert(result.value.microseconds == test.second);
  }

  auto const empty = finalize_interval_average(
      static_cast<WideInteger>(std::numeric_limits<std::int64_t>::max()) + 1,
      0, 0);
  assert(empty.ok() && empty.is_null);
  assert(finalize_interval_average(1, 0, -1).error ==
         ExactArithmeticError::kInvalidCount);

  // interval_pl bounds: the accumulated time field must fit int64 and the
  // accumulated day field int32.
  auto const too_wide = finalize_interval_average(
      static_cast<WideInteger>(std::numeric_limits<std::int64_t>::max()) + 1,
      0, 1);
  assert(too_wide.error == ExactArithmeticError::kOverflow);
  auto const day_overflow = finalize_interval_average(
      (static_cast<WideInteger>(std::numeric_limits<std::int32_t>::max()) + 1) *
          kMicrosecondsPerDay,
      static_cast<WideInteger>(std::numeric_limits<std::int32_t>::max()) + 1,
      1);
  assert(day_overflow.error == ExactArithmeticError::kOverflow);
  // An unjustified 2^63-1 microsecond time field rounds to 2^63 in binary64,
  // exactly as interval_div's FLOAT8_FITS_IN_INT64 check rejects it.
  auto const binary64_upper_bound = finalize_interval_average(
      std::numeric_limits<std::int64_t>::max(), 0, 1);
  assert(binary64_upper_bound.error == ExactArithmeticError::kOverflow);
  // The same value as a timestamp_mi result is justified into days first, so
  // PostgreSQL divides a sub-day time field and stays exact.
  auto const justified_upper_bound =
      interval_average({std::numeric_limits<std::int64_t>::max()});
  assert(justified_upper_bound.ok() && !justified_upper_bound.is_null);
  assert(total(justified_upper_bound.value) ==
         std::numeric_limits<std::int64_t>::max());
  auto const lower_bound = interval_average(
      {std::numeric_limits<std::int64_t>::min()});
  assert(lower_bound.ok() && !lower_bound.is_null);
  assert(total(lower_bound.value) == std::numeric_limits<std::int64_t>::min());
  // A day-carrying average whose total leaves the Duration(microsecond)
  // domain is reported rather than wrapped.
  assert(interval_total_microseconds(
             {std::numeric_limits<std::int32_t>::max(),
              std::numeric_limits<std::int64_t>::max()})
             .error == ExactArithmeticError::kOverflow);
}

// Every expected text and total below was printed by PostgreSQL 17.5 for
// AVG(end - start) over timestamp columns, with
// EXTRACT(EPOCH FROM avg) * 1000000 as the total.
void interval_average_matches_postgres_for_multi_day_durations() {
  constexpr std::int64_t hour = 3'600'000'000;
  auto const day = kMicrosecondsPerDay;

  // justify_hours splits each difference into whole days and a same-signed
  // remainder.
  auto const split = justify_hours_microseconds(2 * day + 23 * hour);
  assert(split.days == 2 && split.microseconds == 23 * hour);
  auto const negative_split = justify_hours_microseconds(-(day + hour));
  assert(negative_split.days == -1 && negative_split.microseconds == -hour);

  // One trip of 24 h + 3 ms and six zero-length trips. interval_div rounds
  // the fractional day to microseconds before adding time / 7, then rounds
  // again: 03:25:42.857572. A single rint(total / 7) gives ...571.
  expect_postgres_average({day + 3'000, 0, 0, 0, 0, 0, 0},
                          "03:25:42.857572", 12'342'857'572);
  // Day fields of 47 h and 23 h sum to one day, whose half becomes 12 h of
  // time; PostgreSQL does not re-justify the average into days.
  expect_postgres_average({47 * hour, 23 * hour}, "35:00:00",
                          126'000'000'000);
  expect_postgres_average({3 * day, 3 * day}, "3 days", 3 * day);
  expect_postgres_average({day + 2 * hour}, "1 day 02:00:00", day + 2 * hour);
  expect_postgres_average({-(day + hour)}, "-1 days -01:00:00",
                          -(day + hour));
  // A binary64 total above 2^56 cannot hold this odd multiple of 8 us, but
  // PostgreSQL keeps whole days in the day field and stays exact.
  expect_postgres_average({72'057'594'037'929'000},
                          "833999 days 22:20:37.929", 72'057'594'037'929'000);
}

void interval_average_isolated_from_caller_rounding_mode() {
  for (auto const mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
    assert(std::fesetround(mode) == 0);
    auto const positive_half = finalize_interval_average(5, 0, 2);
    auto const negative_half = finalize_interval_average(-5, 0, 2);
    assert(positive_half.ok() && positive_half.value.microseconds == 2);
    assert(negative_half.ok() && negative_half.value.microseconds == -2);
    auto const multi_day = interval_average(
        {kMicrosecondsPerDay + 3'000, 0, 0, 0, 0, 0, 0});
    assert(multi_day.ok() &&
           total(multi_day.value) == 12'342'857'572);
    assert(std::fegetround() == mode);
  }
  assert(std::fesetround(FE_TONEAREST) == 0);
}

}

int main() {
  timestamp_subtraction_and_duration_average_are_checked();
  interval_average_uses_binary64_rint_ties_to_even();
  interval_average_matches_postgres_for_multi_day_durations();
  interval_average_isolated_from_caller_rounding_mode();
  return 0;
}
