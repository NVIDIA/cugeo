// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "date_trunc_calendar.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

namespace cugeo::geometry::cudf::detail {

// kOutOfRange: the truncated instant is outside PostgreSQL's timestamp range
// (PostgreSQL raises 22008). kPastMicroseconds: it is a PostgreSQL timestamp
// past signed 64-bit Unix microseconds (date_trunc_calendar::TimestampFault).
enum class DateTruncError : std::uint8_t {
  kNone = 0,
  kInvalidDescriptor,
  kOutOfRange,
  kPastMicroseconds,
};

// The canonical unit literal the frontend emits. PostgreSQL spellings
// ('MONTH', 'mons', 'qtr', ...) are resolved to these names before planning,
// so only the canonical names are admitted here.
inline constexpr std::array<std::pair<DateTruncUnit, std::string_view>, 13>
    kDateTruncUnitNames{{
        {DateTruncUnit::kMicroseconds, "microseconds"},
        {DateTruncUnit::kMilliseconds, "milliseconds"},
        {DateTruncUnit::kSecond, "second"},
        {DateTruncUnit::kMinute, "minute"},
        {DateTruncUnit::kHour, "hour"},
        {DateTruncUnit::kDay, "day"},
        {DateTruncUnit::kWeek, "week"},
        {DateTruncUnit::kMonth, "month"},
        {DateTruncUnit::kQuarter, "quarter"},
        {DateTruncUnit::kYear, "year"},
        {DateTruncUnit::kDecade, "decade"},
        {DateTruncUnit::kCentury, "century"},
        {DateTruncUnit::kMillennium, "millennium"},
    }};

[[nodiscard]] constexpr std::optional<DateTruncUnit> date_trunc_unit_from_name(
    std::string_view name) noexcept {
  for (auto const& [unit, spelling] : kDateTruncUnitNames) {
    if (spelling == name) return unit;
  }
  return std::nullopt;
}

[[nodiscard]] inline std::optional<DateTruncUnit> date_trunc_unit_from_name(
    cugeo_geometry_cudf_bytes name) noexcept {
  if (name.data == nullptr || name.size == 0) return std::nullopt;
  return date_trunc_unit_from_name(
      std::string_view{reinterpret_cast<char const*>(name.data),
                       static_cast<std::size_t>(name.size)});
}

[[nodiscard]] constexpr std::string_view date_trunc_unit_name(
    DateTruncUnit unit) noexcept {
  for (auto const& [candidate, spelling] : kDateTruncUnitNames) {
    if (candidate == unit) return spelling;
  }
  return {};
}

struct DateTruncOperation final {
  DateTruncUnit unit{};
  std::uint32_t input_time_unit{};
  std::uint32_t nullable{};

  bool operator==(DateTruncOperation const&) const = default;
};

struct DateTruncAdmission final {
  DateTruncError error{DateTruncError::kInvalidDescriptor};
  DateTruncOperation operation{};

  [[nodiscard]] bool ok() const noexcept {
    return error == DateTruncError::kNone;
  }
};

struct DateTruncValue final {
  DateTruncError error{DateTruncError::kInvalidDescriptor};
  std::int64_t microseconds{};

  [[nodiscard]] bool ok() const noexcept {
    return error == DateTruncError::kNone;
  }
};

// Admit only the canonical descriptor shape:
//   core:date_trunc/text_timestamp(Literal(<canonical unit>), Timestamp operand)
// where the operand is a Field or any typed operation (a literal, typed NULL
// included, or a call) producing a Timestamp. The ordered references must
// resolve to the supplied unit and timestamp producers. `operation_records`
// is the already-validated capability/value slice belonging to `call`; Field
// operations carry no type metadata, so the timestamp contract is read from
// its canonical value-input record, which a typed operand's own unit,
// nullability and type digest must equal. Whole-program validation has
// already proved that record equal to the Field output and its unique
// source-field declaration. Timestamp-with-time-zone
// contracts are rejected; this is PostgreSQL timestamp-without-time-zone
// truncation, which equals timestamptz truncation in a UTC session.
[[nodiscard]] DateTruncAdmission admit_date_trunc_operation(
    cugeo_geometry_cudf_program_operation const& call,
    cugeo_geometry_cudf_program_operation const& unit,
    cugeo_geometry_cudf_program_operation const& timestamp,
    std::span<cugeo_geometry_cudf_program_reference const> references,
    std::span<cugeo_geometry_cudf_semantic_record const> operation_records) noexcept;

[[nodiscard]] bool valid_date_trunc_operation(
    DateTruncOperation operation) noexcept;

// Host scalar implementation and oracle for the native kernel. Input is
// Unix-epoch milliseconds or microseconds according to `operation`; output is
// the truncated instant in signed Unix-epoch microseconds.
[[nodiscard]] DateTruncValue date_trunc_microseconds(
    DateTruncOperation operation, std::int64_t input) noexcept;

}
