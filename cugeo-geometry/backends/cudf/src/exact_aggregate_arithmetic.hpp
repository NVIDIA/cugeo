// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// The native grouped aggregate may widen fixed-width device reductions before
// applying PostgreSQL's final-function semantics.  Use the compiler-provided
// typedefs rather than spelling the extension type so strict ISO warning modes
// used by cugeo-geometry-cudf remain clean.
using WideInteger = __int128_t;

enum class ExactArithmeticError : std::uint8_t {
  kNone = 0,
  kInvalidCount,
  kFloatingEnvironment,
  kOverflow,
};

template <typename T>
struct ExactArithmeticResult final {
  ExactArithmeticError error{ExactArithmeticError::kNone};
  T value{};

  [[nodiscard]] bool ok() const noexcept {
    return error == ExactArithmeticError::kNone;
  }
};

template <typename T>
struct NullableExactArithmeticResult final {
  ExactArithmeticError error{ExactArithmeticError::kNone};
  bool is_null{true};
  T value{};

  [[nodiscard]] bool ok() const noexcept {
    return error == ExactArithmeticError::kNone;
  }
};

using CheckedMicroseconds = ExactArithmeticResult<std::int64_t>;

// Subtract equal-unit millisecond timestamps and scale the exact difference
// to PostgreSQL microseconds.  Overflow is reported before narrowing.
[[nodiscard]] CheckedMicroseconds subtract_timestamp_milliseconds(
    std::int64_t end_milliseconds,
    std::int64_t start_milliseconds) noexcept;

// PostgreSQL's month-free interval representation.  A timestamp difference is
// one of these with its hours justified into days, and AVG accumulates the
// day and microsecond fields independently before dividing them separately.
struct PostgresDayTimeInterval final {
  std::int32_t days{};
  std::int64_t microseconds{};
};

inline constexpr std::int64_t kMicrosecondsPerDay = 86'400'000'000;

// A microsecond timestamp difference as PostgreSQL returns it: whole days
// plus a same-signed sub-day remainder.  The day field is
// trunc(difference / 86400 s), so summing it is exactly the day accumulation
// of interval addition.
[[nodiscard]] PostgresDayTimeInterval justify_hours_microseconds(
    std::int64_t microseconds) noexcept;

// Finalize AVG over finite, month-free PostgreSQL intervals that are
// timestamp differences.  `microsecond_sum` is the sum of the whole
// differences and `whole_day_sum` the sum of their day fields, so the
// accumulated interval is (whole_day_sum days, microsecond_sum -
// whole_day_sum * 86400 s).  The division matches PostgreSQL's interval
// division by a count: the day quotient is truncated, its fractional day
// becomes a seconds remainder rounded to microseconds, and the time field is
// rint(time / n + remainder) with ties to even.  The exact accumulated day
// field must fit int32 and the time field int64, the interval
// representation's bounds.  PostgreSQL checks those bounds on every running
// partial sum in executor order; this checks the order-independent final
// fields only (see the .cpp note).  A zero
// non-NULL count returns SQL NULL; a negative count is a contract error.
[[nodiscard]] NullableExactArithmeticResult<PostgresDayTimeInterval>
finalize_interval_average(WideInteger microsecond_sum,
                          WideInteger whole_day_sum,
                          std::int64_t non_null_count) noexcept;

// Collapse a finalized interval to the product's exact Duration(microsecond)
// value, days * 86400 s + time, which equals PostgreSQL's
// EXTRACT(EPOCH FROM interval) * 1e6.  Values outside int64 overflow.
[[nodiscard]] CheckedMicroseconds interval_total_microseconds(
    PostgresDayTimeInterval interval) noexcept;

}
