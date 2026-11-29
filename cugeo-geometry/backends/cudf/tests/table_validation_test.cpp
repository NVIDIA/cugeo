// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "logical_type_contract.hpp"
#include "table_validation.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory_resource>
#include <string>
#include <string_view>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::detail::TablePreflight;

cugeo_geometry_cudf_identity identity(std::uint64_t value) { return {value, value + 1}; }

cugeo_geometry_cudf_digest256 digest(std::uint8_t value) {
  cugeo_geometry_cudf_digest256 result{};
  result.bytes[0] = value;
  return result;
}

cugeo_geometry_cudf_digest256 type_digest(
    std::uint32_t logical_type, std::uint32_t nullable = 0,
    std::int32_t decimal_precision = 0, std::int32_t decimal_scale = 0,
    std::uint32_t time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
    std::uint32_t timestamp_adjusted_to_utc =
        CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE) {
  auto result = cugeo::geometry::cudf::detail::canonical_value_type_digest(
      logical_type, decimal_precision, decimal_scale, time_unit,
      timestamp_adjusted_to_utc, nullable);
  assert(result.has_value());
  return *result;
}

cugeo_geometry_cudf_bytes bytes(std::string const& value) {
  if (value.empty()) return {};
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

struct TableFixture {
  std::string input{"input"};
  std::string domain{"rows"};
  std::string field{"value"};
  cugeo_geometry_cudf_cuda_access cuda{CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access)};
  cugeo_geometry_cudf_column_desc column{CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc)};
  cugeo_geometry_cudf_table_desc table{CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc)};

  TableFixture() {
    cuda.device_ordinal = 0;
    cuda.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
    cuda.cuda_context = 0x1000;
    cuda.context_identity = identity(30);

    column.field_id = 7;
    column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32);
    column.nullable = 0;
    column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST;
    column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    column.row_count = 3;
    column.values = reinterpret_cast<void const*>(std::uintptr_t{1});
    column.values_bytes = 12;
    column.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
    column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
    column.column_version = identity(10);
    column.column_owner = identity(12);

    table.row_count = 3;
    table.column_count = 1;
    table.columns = &column;
    table.table_version = identity(1);
    table.table_owner = identity(3);
    table.row_domain_version = identity(5);
    table.row_domain_owner = identity(7);
    refresh_text();
  }

  void refresh_text() {
    table.input_id = bytes(input);
    table.row_domain_name = bytes(domain);
    column.field_name = bytes(field);
  }
};

cugeo_geometry_cudf_status table_status(TableFixture& fixture) {
  fixture.refresh_text();
  try {
    (void)cugeo::geometry::cudf::detail::validate_table_preflight(
        fixture.table, std::pmr::get_default_resource());
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  }
}

void expect_table(cugeo_geometry_cudf_status expected,
                  std::function<void(TableFixture&)> const& mutate) {
  TableFixture fixture;
  mutate(fixture);
  auto const actual = table_status(fixture);
  if (actual != expected) {
    std::fprintf(stderr, "expected status %d, got %d\n", expected, actual);
  }
  assert(actual == expected);
}

void valid_table_is_pointer_free_and_copied() {
  TableFixture fixture;
  auto result = cugeo::geometry::cudf::detail::validate_table_preflight(
      fixture.table, std::pmr::get_default_resource());
  assert(result.row_count == 3);
  assert(result.columns.size() == 1);
  assert(result.total_value_bytes == 12);
  assert(result.total_required_validity_bytes == 0);
  assert(result.columns[0].values_address == 1);
  assert(!result.columns[0].has_cuda_claim);
  assert(result.field_index.size() == 1);
  assert(!result.field_index.at(7).geometry);
  assert(result.field_index.at(7).ordinal == 0);
  assert(result.text.size() == fixture.input.size() + fixture.domain.size() +
                                   fixture.field.size());
  fixture.input[0] = 'X';
  assert(result.text[result.input_id.offset] == 'i');

  // Empty field names and duplicate names are valid schema facts.
  std::vector<cugeo_geometry_cudf_column_desc> columns(2, fixture.column);
  columns[0].field_id = 10;
  columns[1].field_id = 11;
  columns[0].field_name = {};
  columns[1].field_name = {};
  fixture.table.columns = columns.data();
  fixture.table.column_count = columns.size();
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
}

void table_status_order_and_bounds() {
  expect_table(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
               [](auto& f) { --f.table.struct_size; });
  expect_table(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
               [](auto& f) { ++f.table.struct_size; });
  expect_table(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
               [](auto& f) { f.table.reserved[2] = 1; });
  expect_table(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, [](auto& f) {
    f.table.row_count =
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + 1;
  });
  expect_table(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, [](auto& f) {
    f.table.column_count = CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS + std::uint64_t{1};
  });
  expect_table(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [](auto& f) { f.input.clear(); });
  expect_table(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, [](auto& f) {
    f.field.assign(CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES + std::size_t{1}, 'x');
  });
  expect_table(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [](auto& f) {
    f.field.assign(1, static_cast<char>(0xff));
  });
  expect_table(CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
               [](auto& f) { f.table.table_owner = {}; });
  expect_table(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, [](auto& f) {
    f.table.columns = nullptr;
  });
  expect_table(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
               [](auto& f) { --f.column.struct_size; });
  expect_table(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
               [](auto& f) { f.column.reserved[0] = 1; });
  expect_table(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
               [](auto& f) { f.column.nullable = 2; });
  expect_table(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
               [](auto& f) { f.column.row_count = 2; });
  expect_table(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
               [](auto& f) {
                 f.column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
                 f.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
               });
  expect_table(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
               [](auto& f) { f.column.values_bytes = 11; });
  expect_table(CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
               [](auto& f) { f.column.column_version = {}; });
  expect_table(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
               [](auto& f) { f.column.residency = 99; });
}

void canonical_binary_shape_is_offsets_and_bytes() {
  // Binary keeps text's offsets plus bytes under the canonical layout, and
  // its bytes need not be UTF-8.
  TableFixture fixture;
  std::array<std::int32_t, 4> offsets{0, 2, 2, 3};
  std::array<std::uint8_t, 3> bytes{0x00, 0xff, 0xc3};
  fixture.column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  fixture.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_BINARY);
  fixture.column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
  fixture.column.values = nullptr;
  fixture.column.values_bytes = 0;
  fixture.column.text_offset_width = sizeof(std::int32_t);
  fixture.column.text_offsets = offsets.data();
  fixture.column.text_offsets_bytes = sizeof(offsets);
  fixture.column.text_chars = bytes.data();
  fixture.column.text_chars_bytes = sizeof(bytes);
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto result = cugeo::geometry::cudf::detail::validate_table_preflight(
      fixture.table, std::pmr::get_default_resource());
  assert(result.total_value_bytes == sizeof(offsets) + sizeof(bytes));
  assert(result.columns[0].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL);
  for (auto const layout : {CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH}) {
    fixture.column.layout = static_cast<std::uint32_t>(layout);
    assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
  fixture.column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
  fixture.column.text_offsets_bytes -= sizeof(std::int32_t);
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
}

// api.h cugeo_geometry_cudf_column_desc.text_offset_width: Text, Numeric and Binary
// offsets are Int32 or Int64, sizing text_offsets_bytes; another width, or
// any width on a fixed-width column, is TYPE_MISMATCH. text_offsets is
// aligned to the width, else INVALID_ARGUMENT before any offset is read,
// for host and CUDA columns alike.
// Int32 offsets address at most 2^31 - 1 bytes. The Rust mirror's cases are
// in crates/execution/tests/c_abi/data_c_abi.rs.
void text_offsets_are_int32_or_int64() {
  // Eight-byte aligned so that, presented as Int64, only its extent is wrong.
  alignas(std::int64_t) std::array<std::int32_t, 3> narrow{0, 1, 3};
  std::array<std::int64_t, 3> wide{0, 1, 3};
  alignas(std::int64_t) std::array<std::uint8_t, sizeof(wide) + 8> unaligned{};
  std::array<std::uint8_t, 3> chars{'a', 'b', 'c'};
  for (auto const type : {CUGEO_GEOMETRY_CUDF_TYPE_TEXT, CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC, CUGEO_GEOMETRY_CUDF_TYPE_BINARY}) {
    TableFixture fixture;
    fixture.column.logical_type = type;
    fixture.column.type_digest = type_digest(type);
    fixture.column.layout = type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY ? CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL
                                                      : CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
    fixture.column.row_count = 2;
    fixture.table.row_count = 2;
    fixture.column.values = nullptr;
    fixture.column.values_bytes = 0;
    fixture.column.text_chars = chars.data();
    fixture.column.text_chars_bytes = sizeof(chars);
    auto const set = [&](std::uint32_t width, void const* offsets, std::uint64_t bytes) {
      fixture.column.text_offset_width = width;
      fixture.column.text_offsets = offsets;
      fixture.column.text_offsets_bytes = bytes;
    };
    set(sizeof(std::int64_t), wide.data(), sizeof(wide));
    assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    auto const result = cugeo::geometry::cudf::detail::validate_table_preflight(
        fixture.table, std::pmr::get_default_resource());
    assert(result.columns[0].text_offset_width == sizeof(std::int64_t));
    assert(result.total_value_bytes == sizeof(wide) + sizeof(chars));
    set(sizeof(std::int32_t), narrow.data(), sizeof(narrow));
    assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    for (std::uint32_t const width : {0u, 2u, 16u}) {
      set(width, wide.data(), sizeof(wide));
      assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
    }
    set(sizeof(std::int64_t), narrow.data(), sizeof(narrow));
    assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
    set(sizeof(std::int32_t), wide.data(), sizeof(wide));
    assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
    // Host and CUDA columns alike.
    for (auto const residency : {CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST, CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA}) {
      auto const cuda = residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      fixture.column.residency = residency;
      fixture.column.storage_owner =
          cuda ? reinterpret_cast<cugeo_geometry_cudf_external_owner*>(std::uintptr_t{1}) : nullptr;
      fixture.column.cuda = cuda ? &fixture.cuda : nullptr;
      for (std::size_t const shift : {1, 4}) {
        set(sizeof(std::int64_t), unaligned.data() + shift, sizeof(wide));
        assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
      }
      set(sizeof(std::int32_t), unaligned.data() + 2, sizeof(narrow));
      assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
      set(sizeof(std::int32_t), unaligned.data() + 4, sizeof(narrow));
      assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    }
    fixture.column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST;
    fixture.column.storage_owner = nullptr;
    fixture.column.cuda = nullptr;
    set(sizeof(std::int32_t), narrow.data(), sizeof(narrow));
    fixture.column.text_chars_bytes =
        std::uint64_t{std::numeric_limits<std::int32_t>::max()} + 1;
    assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
    set(sizeof(std::int64_t), wide.data(), sizeof(wide));
    assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
  expect_table(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
               [](auto& f) { f.column.text_offset_width = sizeof(std::int32_t); });
}

void canonical_text_shape_is_explicit() {
  TableFixture fixture;
  std::array<std::int32_t, 4> offsets{0, 1, 3, 3};
  std::array<std::uint8_t, 3> chars{'a', 0xc3, 0xa9};
  fixture.column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
  fixture.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
  fixture.column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
  fixture.column.values = nullptr;
  fixture.column.values_bytes = 0;
  fixture.column.text_offset_width = sizeof(std::int32_t);
  fixture.column.text_offsets = offsets.data();
  fixture.column.text_offsets_bytes = sizeof(offsets);
  fixture.column.text_chars = chars.data();
  fixture.column.text_chars_bytes = sizeof(chars);
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto result = cugeo::geometry::cudf::detail::validate_table_preflight(
      fixture.table, std::pmr::get_default_resource());
  assert(result.total_value_bytes == sizeof(offsets) + sizeof(chars));
  assert(result.columns[0].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT);
  assert(result.columns[0].text_offsets_address ==
         reinterpret_cast<std::uintptr_t>(offsets.data()));
  assert(result.columns[0].text_chars_address ==
         reinterpret_cast<std::uintptr_t>(chars.data()));

  fixture.column.nullable = 1;
  fixture.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_TEXT, 1);
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  fixture.column.nullable = 0;
  fixture.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
  fixture.column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  fixture.column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
  fixture.column.text_offsets_bytes -= sizeof(std::int32_t);
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  fixture.column.text_offsets_bytes = sizeof(offsets);
  fixture.column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
  fixture.column.storage_owner =
      reinterpret_cast<cugeo_geometry_cudf_external_owner*>(std::uintptr_t{1});
  fixture.column.cuda = &fixture.cuda;
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  fixture.column.storage_owner = nullptr;
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH);
}

void exact_logical_type_storage_is_fail_closed() {
  expect_table(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
               [](auto& f) { f.column.decimal_precision = 1; });
  expect_table(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
               [](auto& f) { f.column.type_digest = {}; });
  expect_table(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, [](auto& f) {
    f.column.decimal_precision = 1;
    f.column.type_digest = {};
  });

  TableFixture decimal;
  decimal.column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
  decimal.column.decimal_precision = 15;
  decimal.column.decimal_scale = 5;
  decimal.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 15, 5);
  decimal.column.values_bytes = 3 * sizeof(std::int64_t);
  assert(table_status(decimal) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto decimal_copy = cugeo::geometry::cudf::detail::validate_table_preflight(
      decimal.table, std::pmr::get_default_resource());
  assert(decimal_copy.columns[0].decimal_precision == 15);
  assert(decimal_copy.columns[0].decimal_scale == 5);
  assert(std::memcmp(decimal_copy.columns[0].type_digest.bytes,
                     decimal.column.type_digest.bytes, 32) == 0);
  decimal.column.decimal_scale = 2;
  assert(table_status(decimal) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  decimal.column.decimal_scale = 5;
  // Precision 19 to 38 is DECIMAL128: 16 bytes per value.
  decimal.column.decimal_precision = 19;
  decimal.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 19, 5);
  assert(table_status(decimal) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  decimal.column.values_bytes = 3 * 16;
  assert(table_status(decimal) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  decimal.column.decimal_precision = 38;
  decimal.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 38, 5);
  assert(table_status(decimal) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  decimal.column.decimal_precision = 39;
  assert(table_status(decimal) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);

  TableFixture timestamp;
  timestamp.column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP;
  timestamp.column.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
  timestamp.column.timestamp_adjusted_to_utc =
      CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
  timestamp.column.type_digest = type_digest(
      CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 0, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
      CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE);
  timestamp.column.values_bytes = 3 * sizeof(std::int64_t);
  assert(table_status(timestamp) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  timestamp.column.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
  assert(table_status(timestamp) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  timestamp.column.time_unit = 99;
  assert(table_status(timestamp) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);

  TableFixture duration;
  duration.column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
  duration.column.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
  duration.column.type_digest = type_digest(
      CUGEO_GEOMETRY_CUDF_TYPE_DURATION, 0, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND);
  duration.column.values_bytes = 3 * sizeof(std::int64_t);
  assert(table_status(duration) == CUGEO_GEOMETRY_CUDF_SUCCESS);

  std::array<std::int32_t, 4> offsets{0, 1, 3, 4};
  std::array<std::uint8_t, 4> chars{'0', '1', '.', '5'};
  TableFixture numeric;
  numeric.column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
  numeric.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC);
  numeric.column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
  numeric.column.values = nullptr;
  numeric.column.values_bytes = 0;
  numeric.column.text_offset_width = sizeof(std::int32_t);
  numeric.column.text_offsets = offsets.data();
  numeric.column.text_offsets_bytes = sizeof(offsets);
  numeric.column.text_chars = chars.data();
  numeric.column.text_chars_bytes = sizeof(chars);
  assert(table_status(numeric) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  numeric.column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
  assert(table_status(numeric) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
}

void validity_and_cuda_claim_shape() {
  expect_table(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, [](auto& f) {
    f.column.validity.reserved0 = 1;
  });
  expect_table(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH, [](auto& f) {
    f.column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW;
    f.column.validity.data = reinterpret_cast<void const*>(std::uintptr_t{2});
    f.column.validity.byte_length = 3;
  });
  expect_table(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY, [](auto& f) {
    f.column.nullable = 1;
    f.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    f.column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW;
    f.column.validity.data = reinterpret_cast<void const*>(std::uintptr_t{2});
    f.column.validity.byte_length = 3;
    f.column.validity.bit_offset = 1;
  });
  expect_table(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY, [](auto& f) {
    f.column.nullable = 1;
    f.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    f.column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
    f.column.validity.data = reinterpret_cast<void const*>(std::uintptr_t{2});
    f.column.validity.byte_length = 1;
    f.column.validity.bit_offset = 7;
  });
  expect_table(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, [](auto& f) {
    f.column.nullable = 1;
    f.column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1);
    f.column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
    f.column.validity.data = reinterpret_cast<void const*>(std::uintptr_t{2});
    f.column.validity.byte_length = std::numeric_limits<std::uint64_t>::max();
    f.column.validity.bit_offset = std::numeric_limits<std::uint64_t>::max();
  });
  expect_table(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, [](auto& f) {
    f.column.cuda = &f.cuda;
  });
  expect_table(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, [](auto& f) {
    f.column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    f.column.cuda = &f.cuda;
  });
  expect_table(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, [](auto& f) {
    f.column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    f.column.storage_owner = reinterpret_cast<cugeo_geometry_cudf_external_owner*>(std::uintptr_t{3});
    f.column.cuda = &f.cuda;
    f.cuda.cuda_context = 0;
  });
  expect_table(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, [](auto& f) {
    f.column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    f.column.storage_owner = reinterpret_cast<cugeo_geometry_cudf_external_owner*>(std::uintptr_t{3});
    f.column.cuda = &f.cuda;
    f.cuda.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM;
  });
  // api.h cugeo_geometry_cudf_cuda_access: a CUDA_STREAM producer names an explicit stream;
  // the legacy default stream, 0 or CU_STREAM_LEGACY (0x1), is a mismatch.
  for (std::uintptr_t const handle : {std::uintptr_t{0x2000}, std::uintptr_t{0},
                                      std::uintptr_t{0x1}}) {
    TableFixture stream;
    stream.column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    stream.column.storage_owner = reinterpret_cast<cugeo_geometry_cudf_external_owner*>(std::uintptr_t{3});
    stream.column.cuda = &stream.cuda;
    stream.cuda.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM;
    stream.cuda.producer_handle = handle;
    stream.cuda.producer_identity = identity(31);
    assert(table_status(stream) ==
           (handle == 0x2000 ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH));
  }

  TableFixture fixture;
  fixture.column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
  fixture.column.storage_owner =
      reinterpret_cast<cugeo_geometry_cudf_external_owner*>(std::uintptr_t{3});
  fixture.column.cuda = &fixture.cuda;
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto result = cugeo::geometry::cudf::detail::validate_table_preflight(
      fixture.table, std::pmr::get_default_resource());
  assert(result.columns[0].has_cuda_claim);
  assert(result.columns[0].cuda.cuda_context == 0x1000);
  assert(result.columns[0].storage_owner_handle == 3);
  fixture.cuda.cuda_context = 0x9999;
  fixture.column.values = reinterpret_cast<void const*>(std::uintptr_t{99});
  fixture.column.storage_owner = nullptr;
  assert(result.columns[0].cuda.cuda_context == 0x1000);
  assert(result.columns[0].values_address == 1);
  assert(result.columns[0].storage_owner_handle == 3);
}

void duplicate_ids_zero_columns_and_scale() {
  TableFixture fixture;
  std::vector<cugeo_geometry_cudf_column_desc> columns(2, fixture.column);
  columns[0].field_id = 9;
  columns[1].field_id = 9;
  fixture.table.column_count = columns.size();
  fixture.table.columns = columns.data();
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD);

  TableFixture empty;
  empty.table.column_count = 0;
  empty.table.columns = nullptr;
  assert(table_status(empty) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto zero = cugeo::geometry::cudf::detail::validate_table_preflight(
      empty.table, std::pmr::get_default_resource());
  assert(zero.row_count == 3 && zero.columns.empty());

  constexpr std::size_t count = 4096;
  TableFixture wide;
  wide.table.row_count = 0;
  std::vector<cugeo_geometry_cudf_column_desc> many(count);
  for (std::size_t i = 0; i < many.size(); ++i) {
    many[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc);
    many[i].field_id = static_cast<std::uint32_t>(i);
    many[i].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    many[i].type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
    many[i].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST;
    many[i].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    many[i].row_count = 0;
    many[i].validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
    many[i].validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
    many[i].column_version = identity(100);
    many[i].column_owner = identity(102);
  }
  wide.table.column_count = many.size();
  wide.table.columns = many.data();
  assert(table_status(wide) == CUGEO_GEOMETRY_CUDF_SUCCESS);
}

void aggregate_text_ceiling() {
  TableFixture fixture;
  fixture.table.row_count = 0;
  constexpr std::size_t count =
      CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES / CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES;
  std::vector<std::string> names(count, std::string(CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, 'n'));
  std::vector<cugeo_geometry_cudf_column_desc> columns(count);
  for (std::size_t i = 0; i < count; ++i) {
    columns[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc);
    columns[i].field_id = static_cast<std::uint32_t>(i);
    columns[i].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    columns[i].type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_INT32);
    columns[i].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST;
    columns[i].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    columns[i].field_name = bytes(names[i]);
    columns[i].validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
    columns[i].validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
    columns[i].column_version = identity(200);
    columns[i].column_owner = identity(202);
  }
  fixture.table.column_count = columns.size();
  fixture.table.columns = columns.data();
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);

  auto overhead = fixture.input.size() + fixture.domain.size();
  names.back().resize(CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES - overhead);
  columns.back().field_name = bytes(names.back());
  assert(table_status(fixture) == CUGEO_GEOMETRY_CUDF_SUCCESS);
}

void allocation_failure_is_typed_by_the_boundary() {
  TableFixture fixture;
  bool failed = false;
  try {
    (void)cugeo::geometry::cudf::detail::validate_table_preflight(
        fixture.table, std::pmr::null_memory_resource());
  } catch (std::bad_alloc const&) {
    failed = true;
  }
  assert(failed);
}

struct SpatialFixture {
  TableFixture base;
  std::string field{"geom"};
  cugeo_geometry_cudf_provider_geometry_sidecar_desc provider_sidecar{
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_geometry_sidecar_desc)};
  cugeo_geometry_cudf_provider_spatial_table_desc provider_table{
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_spatial_table_desc)};

  SpatialFixture() {
    provider_sidecar.field_id = 21;
    provider_sidecar.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    provider_sidecar.nullable = 1;
    provider_sidecar.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
    provider_sidecar.field_name = bytes(field);
    provider_sidecar.type_digest = digest(3);
    provider_sidecar.family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    provider_sidecar.axes = CUGEO_GEOMETRY_CUDF_AXES_XY;
    provider_sidecar.srid = 4326;

    provider_sidecar.row_count = base.table.row_count;
    provider_sidecar.provider_object = reinterpret_cast<void*>(std::uintptr_t{6});

    provider_sidecar.provider_object_kind = CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY;
    provider_sidecar.provider_object_version = 1;
    provider_sidecar.provider_identity = digest(4);
    provider_sidecar.qualification_identity = digest(5);
    provider_sidecar.geometry_version = identity(50);
    provider_sidecar.geometry_owner = identity(52);
    provider_sidecar.row_domain_version = base.table.row_domain_version;
    provider_sidecar.row_domain_owner = base.table.row_domain_owner;
    provider_sidecar.storage_owner =
        reinterpret_cast<cugeo_geometry_cudf_external_owner*>(std::uintptr_t{7});
    provider_sidecar.cuda = &base.cuda;
    provider_table.table = &base.table;
    provider_table.geometry_count = 1;
    provider_table.geometries = &provider_sidecar;
  }
};

template <class F>
cugeo_geometry_cudf_status spatial_status(F&& function) {
  try {
    (void)function();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  }
}

void spatial_structure_without_provider_inspection() {
  {
    SpatialFixture fixture;
    auto provider =
        cugeo::geometry::cudf::detail::validate_provider_spatial_table_preflight(
            fixture.provider_table, std::pmr::get_default_resource());
    assert(provider.geometries.size() == 1);
    assert(provider.geometries[0].nullable);
    assert(provider.geometries[0].provider_object_handle == 6);
    assert(provider.geometries[0].provider_object_version == 1);
    fixture.provider_sidecar.struct_size++;
    assert(spatial_status([&] {
             return cugeo::geometry::cudf::detail::validate_provider_spatial_table_preflight(
                 fixture.provider_table, std::pmr::get_default_resource());
           }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

    fixture.provider_sidecar.struct_size = sizeof(fixture.provider_sidecar);
    fixture.provider_sidecar.provider_object = nullptr;
    assert(spatial_status([&] {
             return cugeo::geometry::cudf::detail::validate_provider_spatial_table_preflight(
                 fixture.provider_table, std::pmr::get_default_resource());
           }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
}

// api.h cugeo_geometry_cudf_table_import_provider_spatial: a sidecar's row-domain tokens
// match the base table's exactly; a sidecar naming another row domain version
// or owner is STALE_DATA. The Rust mirror's case is in
// crates/execution/tests/c_abi/data_c_abi.rs.
void geometry_row_domain_matches_its_table() {
  using Part = std::uint64_t cugeo_geometry_cudf_identity::*;
  for (auto const field : {&cugeo_geometry_cudf_provider_geometry_sidecar_desc::row_domain_version,
                           &cugeo_geometry_cudf_provider_geometry_sidecar_desc::row_domain_owner}) {
    for (Part const part : {&cugeo_geometry_cudf_identity::hi, &cugeo_geometry_cudf_identity::lo}) {
      SpatialFixture fixture;
      auto validate = [&] {
        return cugeo::geometry::cudf::detail::validate_provider_spatial_table_preflight(
            fixture.provider_table, std::pmr::get_default_resource());
      };
      assert(spatial_status(validate) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      (fixture.provider_sidecar.*field).*part += 100;
      assert(spatial_status(validate) == CUGEO_GEOMETRY_CUDF_STALE_DATA);
    }
  }
}

// A geometry may share its field id only with the Binary column of the same
// name and nullability it was decoded from.
void geometry_beside_its_wkb_source() {
  SpatialFixture fixture;
  std::array<std::int32_t, 4> offsets{0, 2, 2, 3};
  std::array<std::uint8_t, 3> wkb{0x01, 0x01, 0x00};
  auto& column = fixture.base.column;
  fixture.base.field = fixture.field;
  column.field_id = fixture.provider_sidecar.field_id;
  column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  column.nullable = 1;
  column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_BINARY, 1);
  column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
  column.values = nullptr;
  column.values_bytes = 0;
  column.text_offset_width = sizeof(std::int32_t);
  column.text_offsets = offsets.data();
  column.text_offsets_bytes = sizeof(offsets);
  column.text_chars = wkb.data();
  column.text_chars_bytes = sizeof(wkb);
  column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
  fixture.base.refresh_text();
  auto validate = [&] {
    return cugeo::geometry::cudf::detail::validate_provider_spatial_table_preflight(
        fixture.provider_table, std::pmr::get_default_resource());
  };
  auto const both = validate();
  auto const& entry = both.field_index.at(column.field_id);
  assert(entry.geometry && entry.ordinal == 0 && entry.wkb_source == 0);
  assert(both.columns.size() == 1 && both.geometries.size() == 1);

  column.nullable = 0;
  column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_BINARY, 0);
  assert(spatial_status(validate) == CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD);
  column.nullable = 1;
  column.type_digest = type_digest(CUGEO_GEOMETRY_CUDF_TYPE_BINARY, 1);
  fixture.base.field = "other";
  fixture.base.refresh_text();
  assert(spatial_status(validate) == CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD);
  fixture.base.field = fixture.field;
  fixture.base.refresh_text();
  std::array<cugeo_geometry_cudf_provider_geometry_sidecar_desc, 2> twice{fixture.provider_sidecar,
                                                            fixture.provider_sidecar};
  fixture.provider_table.geometries = twice.data();
  fixture.provider_table.geometry_count = twice.size();
  assert(spatial_status(validate) == CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD);
}

}

int main() {
  valid_table_is_pointer_free_and_copied();
  table_status_order_and_bounds();
  canonical_text_shape_is_explicit();
  text_offsets_are_int32_or_int64();
  canonical_binary_shape_is_offsets_and_bytes();
  exact_logical_type_storage_is_fail_closed();
  validity_and_cuda_claim_shape();
  duplicate_ids_zero_columns_and_scale();
  aggregate_text_ceiling();
  allocation_failure_is_typed_by_the_boundary();
  spatial_structure_without_provider_inspection();
  geometry_row_domain_matches_its_table();
  geometry_beside_its_wkb_source();
}
