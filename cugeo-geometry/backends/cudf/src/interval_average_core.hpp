// SPDX-FileCopyrightText: Portions Copyright (c) 1996-2025, PostgreSQL Global Development Group
// SPDX-FileCopyrightText: Portions Copyright (c) 1994, Regents of the University of California
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND PostgreSQL
// interval_div is adapted from PostgreSQL's timestamp.c; see
// cugeo-geometry/NOTICE.

#pragma once

// Single arithmetic authority for PostgreSQL interval AVG finalization over
// month-free timestamp_mi intervals. It is compiled both into the host
// exact-aggregate library (g++) and into the device finalize kernel (nvcc), so
// the grouped aggregate may finalize every group on the device while the host
// reference and its unit tests exercise the identical operation sequence.
//
// Bit-for-bit host/device agreement rules:
//   * every binary64 multiply/divide/add/subtract is an explicitly rounded
//     IEEE operation. Device code uses the __d*_rn intrinsics, which nvcc never
//     contracts into FMA. The host caller (exact_aggregate_arithmetic.cpp)
//     builds with -frounding-math -fno-fast-math for the baseline x86-64
//     target, which has no FMA instruction for GCC to contract into;
//   * rint is round-half-even. The host caller must run with FE_TONEAREST
//     (finalize_interval_average establishes and restores it); the device
//     always rounds to nearest even;
//   * integer<->binary64 conversions are round-to-nearest (int64 -> double)
//     and truncation (double -> int32), identical on both sides.

#include <math.h>

#include <cstdint>

#if defined(__CUDACC__)
#define CUGEO_GEOMETRY_CUDF_EXACT_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDF_EXACT_HD
#endif

namespace cugeo::geometry::cudf::detail::exact_core {

using Wide = __int128_t;

inline constexpr std::int64_t kMicrosecondsPerDayCore = 86'400'000'000;
inline constexpr std::int32_t kInt32Min = -2'147'483'647 - 1;
inline constexpr std::int32_t kInt32Max = 2'147'483'647;
inline constexpr std::int64_t kInt64Min = -9'223'372'036'854'775'807LL - 1;
inline constexpr std::int64_t kInt64Max = 9'223'372'036'854'775'807LL;

enum class IntervalAverageStatus : std::uint8_t {
  kValue = 0,
  kNull = 1,
  kInvalidCount = 2,
  kOverflow = 3,
};

struct IntervalAverage final {
  IntervalAverageStatus status{IntervalAverageStatus::kNull};
  std::int32_t days{};
  std::int64_t microseconds{};
};

CUGEO_GEOMETRY_CUDF_EXACT_HD inline double mul_rn(double left, double right)
{
#if defined(__CUDA_ARCH__)
  return __dmul_rn(left, right);
#else
  return left * right;
#endif
}

CUGEO_GEOMETRY_CUDF_EXACT_HD inline double div_rn(double left, double right)
{
#if defined(__CUDA_ARCH__)
  return __ddiv_rn(left, right);
#else
  return left / right;
#endif
}

CUGEO_GEOMETRY_CUDF_EXACT_HD inline double add_rn(double left, double right)
{
#if defined(__CUDA_ARCH__)
  return __dadd_rn(left, right);
#else
  return left + right;
#endif
}

CUGEO_GEOMETRY_CUDF_EXACT_HD inline double sub_rn(double left, double right)
{
#if defined(__CUDA_ARCH__)
  return __dsub_rn(left, right);
#else
  return left - right;
#endif
}

// Finalize AVG from the exact microsecond sum, the exact sum of justify_hours
// day fields, and the non-NULL count. See finalize_interval_average in
// exact_aggregate_arithmetic.hpp for the PostgreSQL operation it mirrors.
CUGEO_GEOMETRY_CUDF_EXACT_HD inline IntervalAverage interval_average(
    Wide microsecond_sum, Wide whole_day_sum, std::int64_t non_null_count)
{
  IntervalAverage output{};
  if (non_null_count < 0) {
    output.status = IntervalAverageStatus::kInvalidCount;
    return output;
  }
  if (non_null_count == 0) {
    output.status = IntervalAverageStatus::kNull;
    return output;
  }
  // The accumulated interval must have a day field in int32 and a time field
  // in int64, the interval_pl representation bounds.
  if (whole_day_sum < static_cast<Wide>(kInt32Min) ||
      whole_day_sum > static_cast<Wide>(kInt32Max)) {
    output.status = IntervalAverageStatus::kOverflow;
    return output;
  }
  auto const time_sum =
      microsecond_sum -
      whole_day_sum * static_cast<Wide>(kMicrosecondsPerDayCore);
  if (time_sum < static_cast<Wide>(kInt64Min) ||
      time_sum > static_cast<Wide>(kInt64Max)) {
    output.status = IntervalAverageStatus::kOverflow;
    return output;
  }
  auto const day_field = static_cast<std::int32_t>(whole_day_sum);
  auto const time_field = static_cast<std::int64_t>(time_sum);

  // Match PostgreSQL's interval division by a count for month == 0: truncate
  // the day quotient to whole days, round the fractional day in seconds to
  // microseconds with rint, carry whole days out of that remainder, then round
  // the time quotient plus the remainder in microseconds with rint.
  constexpr double kSecondsPerDay = 86400.0;
  constexpr double kMicrosecondsPerSecond = 1000000.0;
  auto const factor = static_cast<double>(non_null_count);
  auto const day_quotient = div_rn(static_cast<double>(day_field), factor);
  // |day_field| fits int32 and factor >= 1, so the truncation is defined.
  auto result_days = static_cast<std::int64_t>(
      static_cast<std::int32_t>(day_quotient));
  auto seconds_remainder = mul_rn(
      sub_rn(day_quotient, static_cast<double>(result_days)), kSecondsPerDay);
  seconds_remainder = div_rn(
      ::rint(mul_rn(seconds_remainder, kMicrosecondsPerSecond)),
      kMicrosecondsPerSecond);
  if (::fabs(seconds_remainder) >= kSecondsPerDay) {
    auto const carried_days = static_cast<std::int32_t>(
        div_rn(seconds_remainder, kSecondsPerDay));
    result_days += carried_days;
    seconds_remainder = sub_rn(
        seconds_remainder,
        mul_rn(static_cast<double>(carried_days), kSecondsPerDay));
  }
  auto const rounded = ::rint(
      add_rn(div_rn(static_cast<double>(time_field), factor),
             mul_rn(seconds_remainder, kMicrosecondsPerSecond)));
  // [-2^63, 2^63) as exact binary64 constants.
  constexpr double kInt64Lower = -9223372036854775808.0;
  constexpr double kInt64UpperExclusive = 9223372036854775808.0;
  if (!(rounded >= kInt64Lower) || !(rounded < kInt64UpperExclusive) ||
      result_days < kInt32Min || result_days > kInt32Max) {
    output.status = IntervalAverageStatus::kOverflow;
    return output;
  }
  output.status = IntervalAverageStatus::kValue;
  output.days = static_cast<std::int32_t>(result_days);
  output.microseconds = static_cast<std::int64_t>(rounded);
  return output;
}

// days * 86400 s + time, PostgreSQL EXTRACT(EPOCH FROM interval) * 1e6.
// Returns false when the total leaves int64.
CUGEO_GEOMETRY_CUDF_EXACT_HD inline bool interval_total(std::int32_t days,
                                          std::int64_t microseconds,
                                          std::int64_t* total)
{
  auto const wide = static_cast<Wide>(days) *
                        static_cast<Wide>(kMicrosecondsPerDayCore) +
                    static_cast<Wide>(microseconds);
  if (wide < static_cast<Wide>(kInt64Min) ||
      wide > static_cast<Wide>(kInt64Max)) {
    return false;
  }
  *total = static_cast<std::int64_t>(wide);
  return true;
}

}

#undef CUGEO_GEOMETRY_CUDF_EXACT_HD
