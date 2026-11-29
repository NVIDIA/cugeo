// SPDX-FileCopyrightText: Portions Copyright (c) 1996-2025, PostgreSQL Global Development Group
// SPDX-FileCopyrightText: Portions Copyright (c) 1994, Regents of the University of California
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND PostgreSQL
// The decade, century and millennium year rules are adapted from PostgreSQL's
// timestamp_trunc in timestamp.c; see cugeo-geometry/NOTICE.

#pragma once

// date_trunc reads signed Unix-epoch ticks and returns signed Unix-epoch
// microseconds. Calendar arithmetic uses astronomical years (year 0 is 1 BC).
// Every step floors toward the past, including for pre-epoch instants.

#include <cstdint>

#if defined(__CUDACC__)
#define CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD
#endif

namespace cugeo::geometry::cudf::detail {

// Values are part of no ABI; they only select a code path.
enum class DateTruncUnit : std::uint8_t {
  kMicroseconds = 1,
  kMilliseconds,
  kSecond,
  kMinute,
  kHour,
  kDay,
  kWeek,
  kMonth,
  kQuarter,
  kYear,
  kDecade,
  kCentury,
  kMillennium,
};

namespace date_trunc_calendar {

inline constexpr std::int64_t kMicrosecondsPerDay = 86'400'000'000LL;
inline constexpr std::int64_t kMillisecondsPerDay = 86'400'000LL;
inline constexpr std::int64_t kInt64Max = 9'223'372'036'854'775'807LL;

CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD inline std::int64_t floor_divide(std::int64_t value,
                                                     std::int64_t divisor) {
  auto quotient = value / divisor;
  if (value % divisor < 0) --quotient;
  return quotient;
}

CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD inline std::int64_t floor_modulo(std::int64_t value,
                                                     std::int64_t divisor) {
  auto const remainder = value % divisor;
  return remainder < 0 ? remainder + divisor : remainder;
}

struct CivilMonth final {
  std::int64_t year;
  std::int64_t month;
};

// Howard Hinnant's civil-from-days, with explicit floor division so it holds
// for every int64 day this file can produce.
CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD inline CivilMonth civil_from_days(std::int64_t unix_days) {
  auto const shifted = unix_days + 719'468;
  auto const era = floor_divide(shifted, 146'097);
  auto const day_of_era = shifted - era * 146'097;
  auto const year_of_era = (day_of_era - day_of_era / 1'460 +
                            day_of_era / 36'524 - day_of_era / 146'096) /
                           365;
  auto const day_of_year =
      day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
  auto const month_prime = (5 * day_of_year + 2) / 153;
  auto const month = month_prime < 10 ? month_prime + 3 : month_prime - 9;
  return {year_of_era + era * 400 + (month <= 2 ? 1 : 0), month};
}

// Unix day of the first day of (year, month).
CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD inline std::int64_t days_from_civil(std::int64_t year,
                                                        std::int64_t month) {
  year -= month <= 2 ? 1 : 0;
  auto const era = floor_divide(year, 400);
  auto const year_of_era = year - era * 400;
  auto const month_prime = month > 2 ? month - 3 : month + 9;
  auto const day_of_year = (153 * month_prime + 2) / 5;
  auto const day_of_era =
      year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
  return era * 146'097 + day_of_era - 719'468;
}

// PostgreSQL's decade/century/millennium year rules, including C
// truncating division: they are defined on astronomical years and are not
// plain floors (the century of 2000 is 1901; the decade of year 5 is 0).
CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD inline std::int64_t decade_year(std::int64_t year) {
  return year > 0 ? (year / 10) * 10 : -((8 - (year - 1)) / 10) * 10;
}

CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD inline std::int64_t century_year(std::int64_t year) {
  return year > 0 ? ((year + 99) / 100) * 100 - 99
                  : -((99 - (year - 1)) / 100) * 100 + 1;
}

CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD inline std::int64_t millennium_year(std::int64_t year) {
  return year > 0 ? ((year + 999) / 1000) * 1000 - 999
                  : -((999 - (year - 1)) / 1000) * 1000 + 1;
}

// PostgreSQL's timestamp range as Unix days: from 4714-11-24 00:00:00 BC
// (Julian day 0) to before 294277-01-01. PostgreSQL raises "timestamp out
// of range" for any truncation result outside it.
inline constexpr std::int64_t kPostgresMinimumUnixDay = -2'440'588;
inline constexpr std::int64_t kPostgresEndUnixDay = 106'762'940;

// Why an instant has no signed 64-bit Unix-epoch microsecond value, as bits
// of a flag word that can record every row of a column.
// kOutsidePostgres: outside PostgreSQL's timestamp range, where PostgreSQL
// raises 22008. kPastMicroseconds: a PostgreSQL timestamp after
// 294247-01-10 04:00:54.775807, the last signed 64-bit microsecond count
// from 1970, where PostgreSQL answers.
enum TimestampFault : std::uint32_t {
  kTimestampFits = 0,
  kOutsidePostgres = 1,
  kPastMicroseconds = 2,
};

// day * kMicrosecondsPerDay + time_of_day, for 0 <= time_of_day < one day,
// or the fault that keeps the instant from being one.
CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD inline std::uint32_t combine(std::int64_t day,
                                                 std::int64_t time_of_day,
                                                 std::int64_t* microseconds) {
  constexpr auto maximum_day = kInt64Max / kMicrosecondsPerDay;
  if (day < kPostgresMinimumUnixDay || day >= kPostgresEndUnixDay) {
    return kOutsidePostgres;
  }
  if (day > maximum_day ||
      (day == maximum_day &&
       time_of_day > kInt64Max - maximum_day * kMicrosecondsPerDay)) {
    return kPastMicroseconds;
  }
  *microseconds = day * kMicrosecondsPerDay + time_of_day;
  return kTimestampFits;
}

// Truncates `input` (milliseconds when `milliseconds`, else microseconds) to
// `Unit` in Unix-epoch microseconds, or returns the TimestampFault of the
// truncated instant.
template <DateTruncUnit Unit>
CUGEO_GEOMETRY_CUDF_DATE_TRUNC_HD inline std::uint32_t truncate(std::int64_t input, bool milliseconds,
                                                  std::int64_t* microseconds) {
  auto day = floor_divide(
      input, milliseconds ? kMillisecondsPerDay : kMicrosecondsPerDay);
  auto time_of_day =
      milliseconds ? floor_modulo(input, kMillisecondsPerDay) * 1000
                   : floor_modulo(input, kMicrosecondsPerDay);
  if constexpr (Unit == DateTruncUnit::kMicroseconds) {
  } else if constexpr (Unit == DateTruncUnit::kMilliseconds) {
    time_of_day -= time_of_day % 1'000;
  } else if constexpr (Unit == DateTruncUnit::kSecond) {
    time_of_day -= time_of_day % 1'000'000;
  } else if constexpr (Unit == DateTruncUnit::kMinute) {
    time_of_day -= time_of_day % 60'000'000;
  } else if constexpr (Unit == DateTruncUnit::kHour) {
    time_of_day -= time_of_day % 3'600'000'000LL;
  } else if constexpr (Unit == DateTruncUnit::kDay) {
    time_of_day = 0;
  } else if constexpr (Unit == DateTruncUnit::kWeek) {
    // ISO weeks start on Monday; Unix day 0 is a Thursday.
    day -= floor_modulo(day + 3, 7);
    time_of_day = 0;
  } else {
    auto date = civil_from_days(day);
    if constexpr (Unit == DateTruncUnit::kQuarter) {
      date.month = 3 * ((date.month - 1) / 3) + 1;
    } else if constexpr (Unit != DateTruncUnit::kMonth) {
      date.month = 1;
      if constexpr (Unit == DateTruncUnit::kDecade) {
        date.year = decade_year(date.year);
      } else if constexpr (Unit == DateTruncUnit::kCentury) {
        date.year = century_year(date.year);
      } else if constexpr (Unit == DateTruncUnit::kMillennium) {
        date.year = millennium_year(date.year);
      }
    }
    day = days_from_civil(date.year, date.month);
    time_of_day = 0;
  }
  return combine(day, time_of_day, microseconds);
}

// Runtime-unit entry for host code; device code instantiates `truncate`
// per unit so the unit is a compile-time constant in each kernel.
inline std::uint32_t truncate(DateTruncUnit unit, std::int64_t input,
                              bool milliseconds, std::int64_t* microseconds) {
  switch (unit) {
    case DateTruncUnit::kMicroseconds:
      return truncate<DateTruncUnit::kMicroseconds>(input, milliseconds, microseconds);
    case DateTruncUnit::kMilliseconds:
      return truncate<DateTruncUnit::kMilliseconds>(input, milliseconds, microseconds);
    case DateTruncUnit::kSecond:
      return truncate<DateTruncUnit::kSecond>(input, milliseconds, microseconds);
    case DateTruncUnit::kMinute:
      return truncate<DateTruncUnit::kMinute>(input, milliseconds, microseconds);
    case DateTruncUnit::kHour:
      return truncate<DateTruncUnit::kHour>(input, milliseconds, microseconds);
    case DateTruncUnit::kDay:
      return truncate<DateTruncUnit::kDay>(input, milliseconds, microseconds);
    case DateTruncUnit::kWeek:
      return truncate<DateTruncUnit::kWeek>(input, milliseconds, microseconds);
    case DateTruncUnit::kMonth:
      return truncate<DateTruncUnit::kMonth>(input, milliseconds, microseconds);
    case DateTruncUnit::kQuarter:
      return truncate<DateTruncUnit::kQuarter>(input, milliseconds, microseconds);
    case DateTruncUnit::kYear:
      return truncate<DateTruncUnit::kYear>(input, milliseconds, microseconds);
    case DateTruncUnit::kDecade:
      return truncate<DateTruncUnit::kDecade>(input, milliseconds, microseconds);
    case DateTruncUnit::kCentury:
      return truncate<DateTruncUnit::kCentury>(input, milliseconds, microseconds);
    case DateTruncUnit::kMillennium:
      return truncate<DateTruncUnit::kMillennium>(input, milliseconds, microseconds);
  }
  return kOutsidePostgres;
}

}
}
