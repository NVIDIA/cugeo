// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "date_trunc.hpp"
#include "fixtures/date_trunc_oracle/date_trunc_oracle.inc"

#include <cassert>
#include <array>
#include <cstdint>
#include <limits>
#include <string_view>

namespace {

using cugeo::geometry::cudf::detail::DateTruncError;
using cugeo::geometry::cudf::detail::DateTruncOperation;
using cugeo::geometry::cudf::detail::DateTruncUnit;
using cugeo::geometry::cudf::detail::admit_date_trunc_operation;
using cugeo::geometry::cudf::detail::date_trunc_microseconds;
using cugeo::geometry::cudf::detail::date_trunc_unit_from_name;
using cugeo::geometry::cudf::detail::date_trunc_unit_name;

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

struct Fixture final {
  cugeo_geometry_cudf_program_operation unit = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
  cugeo_geometry_cudf_program_operation timestamp =
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
  cugeo_geometry_cudf_program_operation call = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_operation);
  cugeo_geometry_cudf_program_reference references[2]{
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference),
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_reference)};
  cugeo_geometry_cudf_semantic_record records[4]{
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record),
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record),
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record),
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_semantic_record)};
  std::array<std::uint8_t, 64> unit_digest{};
  std::array<std::uint8_t, 64> timestamp_digest{};
  std::array<std::uint8_t, 64> output_digest{};

  void value(std::size_t index, std::uint32_t kind, std::uint64_t ordinal,
             std::uint32_t logical_type, std::uint32_t nullable,
             std::uint32_t layout, std::uint32_t time_unit,
             std::uint32_t adjusted,
             std::array<std::uint8_t, 64>& digest) {
    auto& record = records[index];
    record.kind = kind;
    record.tag = 2;
    record.arguments[0] = ordinal;
    record.arguments[1] = logical_type;
    record.arguments[2] = nullable;
    record.arguments[3] = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    record.arguments[4] = layout;
    record.arguments[7] =
        (static_cast<std::uint64_t>(adjusted) << 32u) | time_unit;
    record.text0 = {digest.data(), digest.size()};
  }

  Fixture() {
    unit_digest.fill('0');
    timestamp_digest.fill('1');
    output_digest.fill('0');
    unit.operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
    unit.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
    unit.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    unit.nullable = 0;
    unit.value_valid = 1;
    unit.semantic_name = bytes("month");

    timestamp.operation_kind = CUGEO_GEOMETRY_CUDF_OP_FIELD;
    timestamp.subject_id = 101;

    unit.subject_id = 100;
    references[0].kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
    references[0].id = unit.subject_id;
    references[1].kind = CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE;
    references[1].id = timestamp.subject_id;

    call.operation_kind = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    call.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL;
    call.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP;
    call.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
    call.timestamp_adjusted_to_utc = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
    call.nullable = 1;
    call.input0 = 2;
    call.reference_count = 2;
    call.semantic_count = 4;
    call.semantic_name = bytes("core:date_trunc");
    call.semantic_detail = bytes("text_timestamp");

    records[0].kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
    records[0].tag = CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL;
    records[0].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT;
    records[0].arguments[7] = (std::uint64_t{2} << 32u) | 1;
    value(1, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_TEXT, 0,
          CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT,
          CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
          CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE, unit_digest);
    value(2, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1, CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 1,
          CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
          CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE,
          timestamp_digest);
    value(3, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0, CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 1,
          CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
          CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE,
          output_digest);
  }

  auto admit() const {
    return admit_date_trunc_operation(call, unit, timestamp, references,
                                       records);
  }
};

void descriptor_admission_is_exact_and_pointer_free() {
  Fixture fixture;
  auto admitted = fixture.admit();
  assert(admitted.ok());
  assert(admitted.operation ==
         (DateTruncOperation{DateTruncUnit::kMonth,
                             CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 1}));

  // Canonical lowering keeps Field type metadata empty; accepting a fabricated
  // typed Field would recreate the representation bug this seam guards.
  fixture.timestamp.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP;
  assert(!fixture.admit().ok());
  fixture.timestamp.logical_type = 0;

  fixture.records[2].arguments[7] =
      (std::uint64_t{CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE} << 32u) |
      CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
  admitted = fixture.admit();
  assert(admitted.ok());
  assert(admitted.operation.input_time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND);

  fixture.call.semantic_name = bytes("query3:date_trunc");
  assert(!fixture.admit().ok());
  fixture.call.semantic_name = bytes("core:date_trunc");
  fixture.call.semantic_detail = bytes("day_timestamp");
  assert(!fixture.admit().ok());
  fixture.call.semantic_detail = bytes("text_timestamp");
  fixture.unit.semantic_name = bytes("MONTH");
  assert(!fixture.admit().ok());
  fixture.unit.semantic_name = bytes("month");
  fixture.references[0].id = fixture.timestamp.subject_id;
  assert(!fixture.admit().ok());
  fixture.references[0].id = fixture.unit.subject_id;
  fixture.records[2].arguments[7] =
      (std::uint64_t{CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE} << 32u) |
      CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
  assert(!fixture.admit().ok());
  fixture.records[2].arguments[7] =
      (std::uint64_t{CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE} << 32u) |
      CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
  fixture.call.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
  assert(!fixture.admit().ok());
  fixture.call.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
  fixture.call.nullable = 0;
  assert(!fixture.admit().ok());
  fixture.call.nullable = 1;
  fixture.records[2].arguments[7] =
      (std::uint64_t{CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE} << 32u) |
      CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE;
  assert(!fixture.admit().ok());
}

// PostgreSQL's minimum timestamp, 4714-11-24 00:00:00 BC, in Unix microseconds.
constexpr std::int64_t kPostgresMinimum = -2'440'588LL * 86'400'000'000LL;

void every_unit_matches_postgresql() {
  std::size_t compared = 0;
  std::size_t rejected = 0;
  for (auto const& row : date_trunc_oracle::kRows) {
    for (std::size_t unit = 0; unit < date_trunc_oracle::kUnits; ++unit) {
      auto const parsed =
          date_trunc_unit_from_name(date_trunc_oracle::kUnitNames[unit]);
      assert(parsed.has_value());
      DateTruncOperation const operation{
          *parsed,
          row.milliseconds ? std::uint32_t{CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND}
                           : std::uint32_t{CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND},
          1};
      auto const result = date_trunc_microseconds(operation, row.input);
      // Both PostgreSQL types agree in a UTC session; each is checked.
      for (auto const& expected :
           {row.timestamp[unit], row.timestamptz_utc[unit]}) {
        // PostgreSQL rejects a truncation before 4714-11-24 BC with
        // "timestamp out of range"; the engine must refuse it too.
        if (expected.sqlstate != nullptr) {
          assert(std::string_view{expected.sqlstate} == "22008");
          assert(result.error == DateTruncError::kOutOfRange);
          ++rejected;
          continue;
        }
        assert(result.ok());
        assert(result.microseconds == expected.microseconds);
        ++compared;
      }
    }
  }
  assert(compared > 2 * 290 * date_trunc_oracle::kUnits);
  assert(rejected >= 2 * 30);
}

void admitted_numeric_domains_fail_before_wraparound() {
  constexpr auto minimum = std::numeric_limits<std::int64_t>::min();
  constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
  auto const us = [](DateTruncUnit unit) {
    return DateTruncOperation{unit, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 0};
  };
  auto const ms = [](DateTruncUnit unit) {
    return DateTruncOperation{unit, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND, 0};
  };
  // Truncation never moves an instant forward, so a result can only leave
  // the domain below PostgreSQL's minimum, or above int64 for scaled ms input.
  for (auto const unit :
       {DateTruncUnit::kMicroseconds, DateTruncUnit::kMilliseconds,
        DateTruncUnit::kSecond, DateTruncUnit::kHour, DateTruncUnit::kWeek,
        DateTruncUnit::kMonth, DateTruncUnit::kYear,
        DateTruncUnit::kMillennium}) {
    assert(date_trunc_microseconds(us(unit), minimum).error ==
           DateTruncError::kOutOfRange);
    assert(date_trunc_microseconds(us(unit), kPostgresMinimum - 1).error ==
           DateTruncError::kOutOfRange);
    assert(date_trunc_microseconds(us(unit), maximum).ok());
    assert(date_trunc_microseconds(ms(unit), minimum).error ==
           DateTruncError::kOutOfRange);
  }
  // The minimum itself is a Monday midnight, so units up to week keep it,
  // while month and coarser fall before it.
  for (auto const unit :
       {DateTruncUnit::kMicroseconds, DateTruncUnit::kMilliseconds,
        DateTruncUnit::kSecond, DateTruncUnit::kMinute, DateTruncUnit::kHour,
        DateTruncUnit::kDay, DateTruncUnit::kWeek}) {
    assert(date_trunc_microseconds(us(unit), kPostgresMinimum).microseconds ==
           kPostgresMinimum);
    assert(date_trunc_microseconds(ms(unit), kPostgresMinimum / 1000)
               .microseconds == kPostgresMinimum);
  }
  for (auto const unit :
       {DateTruncUnit::kMonth, DateTruncUnit::kQuarter, DateTruncUnit::kYear,
        DateTruncUnit::kDecade, DateTruncUnit::kCentury,
        DateTruncUnit::kMillennium}) {
    assert(date_trunc_microseconds(us(unit), kPostgresMinimum).error ==
           DateTruncError::kOutOfRange);
  }
  assert(date_trunc_microseconds(ms(DateTruncUnit::kMicroseconds),
                                 kPostgresMinimum / 1000 - 1)
             .error == DateTruncError::kOutOfRange);
  // Millisecond input scales by 1000 and fails exactly past the boundary.
  assert(date_trunc_microseconds(ms(DateTruncUnit::kMicroseconds),
                                 maximum / 1000)
             .microseconds == maximum / 1000 * 1000);
  assert(date_trunc_microseconds(ms(DateTruncUnit::kMicroseconds),
                                 maximum / 1000 + 1)
             .error == DateTruncError::kPastMicroseconds);
  // 294250-06-01 12:00 (PostgreSQL holds it; its year start is past signed
  // 64-bit microseconds, its millennium start 294001-01-01 is not) and
  // 294300-06-01, past PostgreSQL's range.
  constexpr std::int64_t gap = 9'223'479'028'800'000;
  assert(date_trunc_microseconds(ms(DateTruncUnit::kYear), gap).error ==
         DateTruncError::kPastMicroseconds);
  assert(date_trunc_microseconds(ms(DateTruncUnit::kMillennium), gap)
             .microseconds == 106'662'133LL * 86'400'000'000LL);
  assert(date_trunc_microseconds(ms(DateTruncUnit::kYear),
                                 9'225'056'822'400'000)
             .error == DateTruncError::kOutOfRange);
  assert(date_trunc_microseconds(ms(DateTruncUnit::kDay), maximum).error ==
         DateTruncError::kOutOfRange);

  assert(date_trunc_microseconds({DateTruncUnit{}, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 0},
                                 0)
             .error == DateTruncError::kInvalidDescriptor);
  assert(date_trunc_microseconds({DateTruncUnit::kMonth, 0, 0}, 0).error ==
         DateTruncError::kInvalidDescriptor);
  assert(date_trunc_microseconds(
             {DateTruncUnit::kMonth, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 2}, 0)
             .error == DateTruncError::kInvalidDescriptor);
}

void unit_names_round_trip() {
  for (auto const unit_name : date_trunc_oracle::kUnitNames) {
    auto const unit = date_trunc_unit_from_name(std::string_view{unit_name});
    assert(unit.has_value());
    assert(date_trunc_unit_name(*unit) == unit_name);
  }
  assert(!date_trunc_unit_from_name(std::string_view{"Month"}).has_value());
  assert(date_trunc_unit_name(DateTruncUnit{}).empty());
}

}

int main() {
  descriptor_admission_is_exact_and_pointer_free();
  every_unit_matches_postgresql();
  admitted_numeric_domains_fail_before_wraparound();
  unit_names_round_trip();
  return 0;
}
