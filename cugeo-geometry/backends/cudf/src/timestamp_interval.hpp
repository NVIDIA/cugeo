// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Timestamp shifts add calendar months with day clamping, then days, then
// microseconds. Interval fields use signed Int32 months/days and signed Int64
// microseconds; each step checks bounds and reports SQLSTATE 22008. Subtraction
// first negates interval fields and rejects their minimum signed values.
// Timestamps use Unix-epoch microseconds in 128 bits: the exclusive upper bound,
// 294277-01-01, exceeds INT64_MAX microseconds. See
// cugeo-geometry/backends/cudf/contracts/window.md.

#include "date_trunc_calendar.hpp"

#include <cstdint>

#if defined(__CUDACC__)
#define CUGEO_GEOMETRY_CUDF_TIMESTAMP_INTERVAL_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDF_TIMESTAMP_INTERVAL_HD
#endif

namespace cugeo::geometry::cudf::detail::timestamp_interval {

__extension__ typedef __int128 Wide;

// A PostgreSQL interval's fields.
struct Interval final {
  std::int32_t months{};
  std::int32_t days{};
  std::int64_t micros{};
};

enum class ShiftError { kNone, kIntervalOutOfRange, kTimestampOutOfRange };

inline constexpr Wide kMicrosPerDay = 86'400'000'000;
// PostgreSQL's timestamp range, 4714-11-24 BC to 294277-01-01 (exclusive),
// in Unix-epoch microseconds.
inline constexpr Wide kTimestampLow = -210'866'803'200'000'000;
inline constexpr Wide kTimestampEnd = static_cast<Wide>(9'224'318'016'000'000'000ULL);

CUGEO_GEOMETRY_CUDF_TIMESTAMP_INTERVAL_HD inline bool valid(Wide timestamp) {
  return timestamp >= kTimestampLow && timestamp < kTimestampEnd;
}

// The days of (year, month), a proleptic Gregorian month.
CUGEO_GEOMETRY_CUDF_TIMESTAMP_INTERVAL_HD inline std::int64_t days_in_month(std::int64_t year,
                                                              std::int64_t month) {
  using date_trunc_calendar::days_from_civil;
  return month == 12 ? 31 : days_from_civil(year, month + 1) - days_from_civil(year, month);
}

// `timestamp` (in range) plus `months` calendar months, or false when the
// sum leaves the timestamp range. The day floors, so the time of day of a
// pre-epoch instant is nonnegative, as PostgreSQL's timestamp2tm makes it.
CUGEO_GEOMETRY_CUDF_TIMESTAMP_INTERVAL_HD inline bool add_months(Wide timestamp, std::int64_t months,
                                                   Wide* result) {
  using namespace date_trunc_calendar;
  auto quotient = timestamp / kMicrosPerDay;
  if (timestamp % kMicrosPerDay < 0) --quotient;
  auto const day = static_cast<std::int64_t>(quotient);
  auto const time_of_day = timestamp - quotient * kMicrosPerDay;
  auto const civil = civil_from_days(day);
  auto const day_of_month = day - days_from_civil(civil.year, civil.month) + 1;
  // Bounded far below overflow: |months| < 2^32 moves under 400 million years.
  auto const month_index = civil.month - 1 + months;
  auto const year = civil.year + floor_divide(month_index, 12);
  auto const month = floor_modulo(month_index, 12) + 1;
  auto const last = days_in_month(year, month);
  auto const target = days_from_civil(year, month) + (day_of_month < last ? day_of_month : last) - 1;
  *result = static_cast<Wide>(target) * kMicrosPerDay + time_of_day;
  return valid(*result);
}

// PostgreSQL's timestamp + span (`subtract`: timestamp - span) for a
// timestamp in range. Writes `result` on success; otherwise returns the
// cause of PostgreSQL's 22008.
CUGEO_GEOMETRY_CUDF_TIMESTAMP_INTERVAL_HD inline ShiftError shift(Wide timestamp, Interval span, bool subtract,
                                                    Wide* result) {
  std::int64_t months = span.months;
  std::int64_t days = span.days;
  Wide micros = span.micros;
  if (subtract) {
    if (span.months == INT32_MIN || span.days == INT32_MIN || span.micros == INT64_MIN) {
      return ShiftError::kIntervalOutOfRange;
    }
    months = -months;
    days = -days;
    micros = -micros;
  }
  Wide sum = timestamp;
  if (months != 0 && !add_months(timestamp, months, &sum)) return ShiftError::kTimestampOutOfRange;
  if (days != 0) {
    sum += static_cast<Wide>(days) * kMicrosPerDay;
    if (!valid(sum)) return ShiftError::kTimestampOutOfRange;
  }
  sum += micros;
  if (!valid(sum)) return ShiftError::kTimestampOutOfRange;
  *result = sum;
  return ShiftError::kNone;
}

}
