// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "exact_aggregate_arithmetic.hpp"

#include "interval_average_core.hpp"

#include <cfenv>
#include <cmath>
#include <limits>

namespace cugeo::geometry::cudf::detail {

CheckedMicroseconds subtract_timestamp_milliseconds(
    std::int64_t end_milliseconds,
    std::int64_t start_milliseconds) noexcept {
  auto const difference = static_cast<WideInteger>(end_milliseconds) -
                          static_cast<WideInteger>(start_milliseconds);
  auto const microseconds = difference * static_cast<WideInteger>(1000);
  if (microseconds <
          static_cast<WideInteger>(std::numeric_limits<std::int64_t>::min()) ||
      microseconds >
          static_cast<WideInteger>(std::numeric_limits<std::int64_t>::max())) {
    return {ExactArithmeticError::kOverflow, 0};
  }
  return {ExactArithmeticError::kNone,
          static_cast<std::int64_t>(microseconds)};
}

PostgresDayTimeInterval justify_hours_microseconds(
    std::int64_t microseconds) noexcept {
  // TMODULO truncates toward zero, so the day and time fields already share
  // the input's sign and justify_hours' mixed-sign fixups never apply.
  auto const days = microseconds / kMicrosecondsPerDay;
  return {static_cast<std::int32_t>(days),
          microseconds - days * kMicrosecondsPerDay};
}

NullableExactArithmeticResult<PostgresDayTimeInterval>
finalize_interval_average(WideInteger microsecond_sum,
                          WideInteger whole_day_sum,
                          std::int64_t non_null_count) noexcept {
  using Result = NullableExactArithmeticResult<PostgresDayTimeInterval>;
  // Overflow parity note. PostgreSQL's interval AVG accumulates by
  // interval addition, which raises "interval out of range" as soon as a
  // running partial sum leaves the int32 day / int64 time representation, in
  // whatever order the executor feeds rows. That order is not defined for
  // hash or parallel aggregation, so no order-independent implementation can
  // reproduce every intermediate failure. This finalizer checks the exact
  // accumulated fields instead: every input whose complete sum is out of
  // range fails here as it must in PostgreSQL, while an input whose running
  // sum only transiently leaves the range (mixed-sign durations near the
  // bounds) may still produce the in-range average PostgreSQL would reject
  // under some scan orders. Real trip durations are many orders of magnitude
  // inside both bounds.
  if (non_null_count < 0) {
    return Result{ExactArithmeticError::kInvalidCount, true, {}};
  }
  if (non_null_count == 0) {
    return Result{ExactArithmeticError::kNone, true, {}};
  }

  // PostgreSQL's interval division by a count rounds through binary64 rint
  // (ties to even).
  // rint deliberately observes the thread-local floating-point environment,
  // so isolate this final function from a caller that selected FE_UPWARD,
  // FE_DOWNWARD, or FE_TOWARDZERO.  Restore the caller's mode before
  // reporting either success or failure. The arithmetic itself is the shared
  // host/device authority in interval_average_core.hpp.
  auto const caller_rounding = std::fegetround();
  if (caller_rounding == -1) {
    return Result{ExactArithmeticError::kFloatingEnvironment, true, {}};
  }
  auto const changed_rounding = caller_rounding != FE_TONEAREST;
  if (changed_rounding && std::fesetround(FE_TONEAREST) != 0) {
    return Result{ExactArithmeticError::kFloatingEnvironment, true, {}};
  }
  auto const average = exact_core::interval_average(
      microsecond_sum, whole_day_sum, non_null_count);
  if (changed_rounding && std::fesetround(caller_rounding) != 0) {
    return Result{ExactArithmeticError::kFloatingEnvironment, true, {}};
  }
  switch (average.status) {
    case exact_core::IntervalAverageStatus::kValue:
      return Result{ExactArithmeticError::kNone, false,
                    {average.days, average.microseconds}};
    case exact_core::IntervalAverageStatus::kNull:
      return Result{ExactArithmeticError::kNone, true, {}};
    case exact_core::IntervalAverageStatus::kInvalidCount:
      return Result{ExactArithmeticError::kInvalidCount, true, {}};
    case exact_core::IntervalAverageStatus::kOverflow:
      break;
  }
  return Result{ExactArithmeticError::kOverflow, true, {}};
}

CheckedMicroseconds interval_total_microseconds(
    PostgresDayTimeInterval interval) noexcept {
  std::int64_t total{};
  if (!exact_core::interval_total(interval.days, interval.microseconds,
                                  &total)) {
    return {ExactArithmeticError::kOverflow, 0};
  }
  return {ExactArithmeticError::kNone, total};
}

}
