// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "date_trunc.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <array>
#include <string_view>

namespace cugeo::geometry::cudf::detail {
namespace {

bool bytes_equal(cugeo_geometry_cudf_bytes bytes, std::string_view expected) noexcept {
  return bytes.size == expected.size() &&
         (bytes.size == 0 ||
          (bytes.data != nullptr &&
           std::memcmp(bytes.data, expected.data(), expected.size()) == 0));
}

bool empty(cugeo_geometry_cudf_bytes bytes) noexcept {
  return bytes.size == 0;
}

bool compatible(cugeo_geometry_cudf_program_operation const& operation) noexcept {
  return operation.struct_size == sizeof(operation);
}

bool compatible(cugeo_geometry_cudf_program_reference const& reference) noexcept {
  return reference.struct_size == sizeof(reference);
}

bool compatible(cugeo_geometry_cudf_semantic_record const& record) noexcept {
  return record.struct_size == sizeof(record);
}

bool zero_digest(cugeo_geometry_cudf_digest256 const& digest) noexcept {
  return std::all_of(std::begin(digest.bytes), std::end(digest.bytes),
                     [](std::uint8_t byte) { return byte == 0; });
}

bool digest_matches_lower_hex(cugeo_geometry_cudf_digest256 const& digest,
                              cugeo_geometry_cudf_bytes encoded) noexcept {
  constexpr char digits[] = "0123456789abcdef";
  if (encoded.data == nullptr || encoded.size != sizeof(digest.bytes) * 2) {
    return false;
  }
  for (std::size_t index = 0; index < sizeof(digest.bytes); ++index) {
    if (encoded.data[index * 2] != digits[digest.bytes[index] >> 4u] ||
        encoded.data[index * 2 + 1] != digits[digest.bytes[index] & 0x0fu]) {
      return false;
    }
  }
  return true;
}

bool lower_hex_digest(cugeo_geometry_cudf_bytes encoded) noexcept {
  if (encoded.data == nullptr || encoded.size != 64) return false;
  return std::all_of(encoded.data, encoded.data + encoded.size,
                     [](std::uint8_t byte) {
                       return (byte >= '0' && byte <= '9') ||
                              (byte >= 'a' && byte <= 'f');
                     });
}

// A typed operation producing the Timestamp the value-input record states.
bool timestamp_operation(cugeo_geometry_cudf_program_operation const& timestamp,
                         cugeo_geometry_cudf_semantic_record const& value) noexcept {
  return compatible(timestamp) && timestamp.operation_kind != CUGEO_GEOMETRY_CUDF_OP_FIELD &&
         timestamp.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
         timestamp.decimal_precision == 0 && timestamp.decimal_scale == 0 &&
         timestamp.time_unit == static_cast<std::uint32_t>(value.arguments[7]) &&
         timestamp.timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE &&
         timestamp.nullable == static_cast<std::uint32_t>(value.arguments[2]) &&
         digest_matches_lower_hex(timestamp.type_digest, value.text0);
}

bool canonical_field(cugeo_geometry_cudf_program_operation const& timestamp) noexcept {
  return compatible(timestamp) &&
         timestamp.operation_kind == CUGEO_GEOMETRY_CUDF_OP_FIELD &&
         timestamp.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE &&
         timestamp.logical_type == 0 &&
         timestamp.decimal_precision == 0 && timestamp.decimal_scale == 0 &&
         timestamp.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE &&
         timestamp.timestamp_adjusted_to_utc ==
             CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE &&
         timestamp.nullable == 0 && timestamp.value_valid == 0 &&
         timestamp.value_bits == 0 && empty(timestamp.semantic_name) &&
         empty(timestamp.semantic_detail) && zero_digest(timestamp.type_digest);
}

bool value_record(cugeo_geometry_cudf_semantic_record const& value, std::uint32_t kind,
                  std::uint64_t ordinal, std::uint32_t logical_type,
                  std::uint32_t nullable, std::uint32_t layout,
                  std::uint32_t time_unit,
                  std::uint32_t adjusted) noexcept {
  return compatible(value) && value.kind == kind && value.tag == 2 &&
         value.arguments[0] == ordinal &&
         value.arguments[1] == logical_type &&
         value.arguments[2] == nullable &&
         value.arguments[3] == CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA &&
         value.arguments[4] == layout &&
         value.arguments[5] == 0 && value.arguments[6] == 0 &&
         value.arguments[7] ==
             (static_cast<std::uint64_t>(adjusted) << 32u | time_unit) &&
         lower_hex_digest(value.text0) && empty(value.text1);
}

}

DateTruncAdmission admit_date_trunc_operation(
    cugeo_geometry_cudf_program_operation const& call,
    cugeo_geometry_cudf_program_operation const& unit,
    cugeo_geometry_cudf_program_operation const& timestamp,
    std::span<cugeo_geometry_cudf_program_reference const> references,
    std::span<cugeo_geometry_cudf_semantic_record const> operation_records) noexcept {
  DateTruncAdmission rejected{};
  if (!compatible(call) || !compatible(unit) || references.size() != 2 ||
      !compatible(references[0]) || !compatible(references[1]) ||
      operation_records.size() != 4 || !compatible(operation_records[0]) ||
      !compatible(operation_records[2]) ||
      !(canonical_field(timestamp) ||
        timestamp_operation(timestamp, operation_records[2]))) {
    return rejected;
  }
  auto const exact_call =
      call.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL &&
      call.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL &&
      call.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
      call.decimal_precision == 0 && call.decimal_scale == 0 &&
      call.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND &&
      call.timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE &&
      call.value_valid == 0 && call.value_bits == 0 && call.input0 == 2 &&
      call.reference_count == 2 &&
      call.semantic_count == operation_records.size() &&
      bytes_equal(call.semantic_name, "core:date_trunc") &&
      bytes_equal(call.semantic_detail, "text_timestamp");
  auto const exact_unit =
      unit.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL &&
      unit.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL &&
      unit.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && unit.decimal_precision == 0 &&
      unit.decimal_scale == 0 &&
      unit.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE &&
      unit.timestamp_adjusted_to_utc ==
          CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE &&
      unit.nullable == 0 && unit.value_valid == 1 && unit.value_bits == 0 &&
      empty(unit.semantic_detail);
  auto const truncation_unit = date_trunc_unit_from_name(unit.semantic_name);
  auto const exact_lineage =
      references[0].kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE &&
      references[0].id == unit.subject_id &&
      references[1].kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE &&
      references[1].id == timestamp.subject_id;

  auto const& capability = operation_records[0];
  auto const input_count = capability.arguments[7] >> 32u;
  auto const output_count = static_cast<std::uint32_t>(capability.arguments[7]);
  auto const exact_capability =
      capability.kind == CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY &&
      capability.tag == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL && input_count == 2 &&
      output_count == 1 && capability.arguments[4] ==
                               CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT;
  auto const& unit_value = operation_records[1];
  auto const& timestamp_value = operation_records[2];
  auto const& output_value = operation_records[3];
  auto const input_nullable =
      static_cast<std::uint32_t>(timestamp_value.arguments[2]);
  auto const packed_input_time = timestamp_value.arguments[7];
  auto const input_time_unit =
      static_cast<std::uint32_t>(packed_input_time);
  auto const exact_values =
      value_record(unit_value, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 0,
                   CUGEO_GEOMETRY_CUDF_TYPE_TEXT, 0, CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT,
                   CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
                   CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE) &&
      digest_matches_lower_hex(unit.type_digest, unit_value.text0) &&
      (input_time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ||
       input_time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) &&
      input_nullable <= 1 &&
      value_record(timestamp_value, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, 1,
                   CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, input_nullable,
                   CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, input_time_unit,
                   CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE) &&
      value_record(output_value, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, 0,
                   CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, input_nullable,
                   CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
                   CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE) &&
      digest_matches_lower_hex(call.type_digest, output_value.text0) &&
      call.nullable == input_nullable;
  if (!exact_call || !exact_unit || !truncation_unit || !exact_lineage ||
      !exact_capability || !exact_values) {
    return rejected;
  }
  return {DateTruncError::kNone,
          {*truncation_unit, input_time_unit, input_nullable}};
}

bool valid_date_trunc_operation(DateTruncOperation operation) noexcept {
  return date_trunc_unit_from_name(date_trunc_unit_name(operation.unit))
             .has_value() &&
         (operation.input_time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ||
          operation.input_time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) &&
         operation.nullable <= 1;
}

DateTruncValue date_trunc_microseconds(DateTruncOperation operation,
                                       std::int64_t input) noexcept {
  if (!valid_date_trunc_operation(operation)) return {};
  std::int64_t microseconds{};
  switch (date_trunc_calendar::truncate(
      operation.unit, input,
      operation.input_time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND, &microseconds)) {
    case date_trunc_calendar::kTimestampFits:
      return {DateTruncError::kNone, microseconds};
    case date_trunc_calendar::kPastMicroseconds:
      return {DateTruncError::kPastMicroseconds, 0};
    default:
      return {DateTruncError::kOutOfRange, 0};
  }
}

}
