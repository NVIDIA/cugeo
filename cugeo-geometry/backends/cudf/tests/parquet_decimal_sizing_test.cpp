// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// size_declared_decimals (parquet_source_internal.hpp) over decoded decimal
// columns whose NULL rows hold bytes nothing wrote, as libcudf's decoder
// leaves them: a DECIMAL128 of declared precision 12 and a DECIMAL32 of
// precision 9 become DECIMAL64 at their scale with their values and
// validity, and a DECIMAL128 of precision 30 stays DECIMAL128. Run under
// compute-sanitizer initcheck (the _initcheck ctest), the sizing reads no
// NULL row's payload.
//
// The precision check: a present coefficient of 10^p or -10^p is
// CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, 10^p - 1 and 1 - 10^p read, and 10^p under a NULL
// row is not read, in DECIMAL32 and DECIMAL64 at precision 9, DECIMAL64 and
// DECIMAL128 at 12 and 18, and DECIMAL128 at 19 and 38; -2^127 in DECIMAL128
// at precision 38 is CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE.
//
// BYTE_ARRAY decimals (the STRING of their bytes, with INT32 or INT64
// offsets) decode from any byte length to DECIMAL64 at precision 9 and
// DECIMAL128 at 38, with NULLs and an empty value as 0: sign-extended values
// of 9 to 24 bytes read, and 10^p and -10^p, 2^64 + 150 at precision 9, and
// 2^127 and 2^128 + 5 in 17 bytes at precision 38 are
// CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE; those bytes under a NULL row are not read.
//
// The read estimate of a BYTE_ARRAY decimal chunk counts its STRING read
// (validity, offsets, unencoded bytes) beside its decoded column.
//
// fixed_row_bytes returns the decoded width of every fixed-width source type
// and zero for the variable-width and nested ones; a fixed-width chunk's
// estimate is its validity plus rows times that width, with or without chunk
// metadata.
#include "parquet_source_internal.hpp"

#include "api_boundary.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <memory_resource>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace cugeo::geometry::cudf::detail;

int failures = 0;

void expect(bool ok, char const* what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what);
  ++failures;
}

// Rows 1 and 3 are NULL; only the valid rows' values are copied, unless
// `null_payload` copies theirs too.
template <class Rep>
std::unique_ptr<::cudf::column> decoded(::cudf::type_id id, std::vector<Rep> const& values,
                                      bool null_payload = false) {
  ::cuda::stream_ref const stream = ::cudf::get_default_stream();
  auto const rows = static_cast<::cudf::size_type>(values.size());
  rmm::device_buffer data{values.size() * sizeof(Rep), stream};
  for (::cudf::size_type row = 0; row < rows; row += null_payload ? 1 : 2)
    cudaMemcpyAsync(static_cast<Rep*>(data.data()) + row, &values[row], sizeof(Rep),
                    cudaMemcpyHostToDevice, stream.get());
  rmm::device_buffer mask{::cudf::bitmask_allocation_size_bytes(rows), stream};
  ::cudf::bitmask_type const valid = 0b10101;
  cudaMemcpyAsync(mask.data(), &valid, sizeof(valid), cudaMemcpyHostToDevice, stream.get());
  stream.sync();
  return std::make_unique<::cudf::column>(::cudf::data_type{id, numeric::scale_type{-2}}, rows,
                                        std::move(data), std::move(mask), 2);
}

SourceColumnMetadata declared(char const* name, std::int32_t precision) {
  SourceColumnMetadata column;
  column.name = name;
  column.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL;
  column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
  column.decimal_precision = precision;
  column.decimal_scale = 2;
  return column;
}

void expect_int64(::cudf::column const& column, std::vector<std::int64_t> const& expected,
                  char const* what) {
  expect(column.type() == ::cudf::data_type{::cudf::type_id::DECIMAL64, numeric::scale_type{-2}} &&
             column.size() == 5 && column.null_count() == 2,
         what);
  std::vector<std::int64_t> values(5);
  ::cudf::bitmask_type mask{};
  cudaMemcpy(values.data(), column.view().head(), 5 * sizeof(std::int64_t), cudaMemcpyDeviceToHost);
  cudaMemcpy(&mask, column.view().null_mask(), sizeof(mask), cudaMemcpyDeviceToHost);
  expect((mask & 0b11111) == 0b10101, what);
  for (std::size_t row = 0; row < 5; row += 2) expect(values[row] == expected[row], what);
}

using Bytes = std::optional<std::vector<std::uint8_t>>;

// A STRING column of `values` (nullopt is NULL), as a BYTE_ARRAY decimal
// column reads; a row in `hidden` keeps its bytes under a cleared validity
// bit.
std::unique_ptr<::cudf::column> byte_array(std::vector<Bytes> const& values, bool int64_offsets,
                                         std::vector<std::size_t> const& hidden) {
  ::cuda::stream_ref const stream = ::cudf::get_default_stream();
  std::vector<std::int64_t> offsets{0};
  std::vector<std::uint8_t> chars;
  std::vector<::cudf::bitmask_type> mask(
      ::cudf::bitmask_allocation_size_bytes(static_cast<::cudf::size_type>(values.size())) /
      sizeof(::cudf::bitmask_type));
  ::cudf::size_type nulls{};
  for (std::size_t row = 0; row < values.size(); ++row) {
    if (values[row].has_value())
      chars.insert(chars.end(), values[row]->begin(), values[row]->end());
    if (values[row].has_value() && std::ranges::find(hidden, row) == hidden.end())
      mask[row / 32] |= ::cudf::bitmask_type{1} << (row % 32);
    else
      ++nulls;
    offsets.push_back(static_cast<std::int64_t>(chars.size()));
  }
  auto offset_column = ::cudf::make_numeric_column(
      ::cudf::data_type{int64_offsets ? ::cudf::type_id::INT64 : ::cudf::type_id::INT32},
      static_cast<::cudf::size_type>(offsets.size()), ::cudf::mask_state::UNALLOCATED,
      ::cudf::get_default_stream());
  std::vector<std::int32_t> const narrow(offsets.begin(), offsets.end());
  cudaMemcpy(offset_column->mutable_view().head(),
             int64_offsets ? static_cast<void const*>(offsets.data()) : narrow.data(),
             offsets.size() * (int64_offsets ? sizeof(std::int64_t) : sizeof(std::int32_t)),
             cudaMemcpyHostToDevice);
  rmm::device_buffer data{chars.data(), chars.size(), stream};
  rmm::device_buffer valid{mask.data(), mask.size() * sizeof(::cudf::bitmask_type), stream};
  stream.sync();
  return ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                   std::move(offset_column), std::move(data), nulls,
                                   std::move(valid));
}

// Big-endian two's complement of `value` in `width` bytes.
Bytes big_endian(__int128_t value, int width) {
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(width));
  for (int at = width - 1; at >= 0; --at) {
    bytes[static_cast<std::size_t>(at)] = static_cast<std::uint8_t>(value & 0xFF);
    value >>= 8;
  }
  return bytes;
}

__int128_t power_of_ten(int exponent) {
  __int128_t value = 1;
  for (int at = 0; at < exponent; ++at) value *= 10;
  return value;
}

// Sizes the one column `column` declared DECIMAL(precision, 2); returns the
// status it raised, CUGEO_GEOMETRY_CUDF_SUCCESS when none.
cugeo_geometry_cudf_status size_one(std::unique_ptr<::cudf::column>& column, std::int32_t precision) {
  auto const metadata = declared("d", precision);
  parquet_source_internal::ProjectedReadRequest request{std::pmr::get_default_resource()};
  request.projection.columns.emplace_back(metadata.name);
  request.available.emplace(metadata.name, &metadata);
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::move(column));
  try {
    parquet_source_internal::size_declared_decimals(columns, request, ::cudf::get_default_stream(),
                                                    rmm::mr::get_current_device_resource_ref());
    ::cuda::stream_ref{::cudf::get_default_stream()}.sync();
  } catch (StatusError const& error) {
    return error.status();
  }
  column = std::move(columns.front());
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

template <class Rep>
void expect_range(::cudf::type_id id, std::int32_t precision, std::string const& what) {
  auto const bound = power_of_ten(precision);
  auto const in_range = [&](__int128_t value) {
    return std::vector<Rep>{static_cast<Rep>(value), static_cast<Rep>(bound),
                            static_cast<Rep>(-value), static_cast<Rep>(bound), 0};
  };
  auto column = decoded<Rep>(id, in_range(bound - 1), true);
  expect(size_one(column, precision) == CUGEO_GEOMETRY_CUDF_SUCCESS, (what + " 10^p - 1, 10^p under NULL").c_str());
  for (auto const value : {bound, -bound}) {
    auto failing = decoded<Rep>(id, {1, 0, 2, 0, static_cast<Rep>(value)});
    expect(size_one(failing, precision) == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, (what + " +-10^p").c_str());
  }
}

void expect_bytes(std::vector<Bytes> const& values, std::int32_t precision,
                  std::vector<std::optional<__int128_t>> const& expected, char const* what,
                  bool int64_offsets = false, std::vector<std::size_t> const& hidden = {}) {
  auto column = byte_array(values, int64_offsets, hidden);
  auto const status = size_one(column, precision);
  if (expected.empty()) {
    expect(status == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, what);
    return;
  }
  auto const wide = precision > 18;
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
             column->type() == ::cudf::data_type{wide ? ::cudf::type_id::DECIMAL128
                                                    : ::cudf::type_id::DECIMAL64,
                                               numeric::scale_type{-2}} &&
             column->size() == static_cast<::cudf::size_type>(expected.size()),
         what);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) return;
  auto const rows = expected.size();
  std::vector<std::uint8_t> data(rows * (wide ? 16 : 8));
  std::vector<::cudf::bitmask_type> mask((rows + 31) / 32);
  cudaMemcpy(data.data(), column->view().head(), data.size(), cudaMemcpyDeviceToHost);
  cudaMemcpy(mask.data(), column->view().null_mask(), mask.size() * sizeof(::cudf::bitmask_type),
             cudaMemcpyDeviceToHost);
  for (std::size_t row = 0; row < rows; ++row) {
    auto const valid = ((mask[row / 32] >> (row % 32)) & 1) != 0;
    expect(valid == expected[row].has_value(), what);
    if (!valid || !expected[row].has_value()) continue;
    __int128_t value{};
    if (wide) {
      std::memcpy(&value, data.data() + row * 16, 16);
    } else {
      std::int64_t narrow{};
      std::memcpy(&narrow, data.data() + row * 8, 8);
      value = narrow;
    }
    expect(value == *expected[row], what);
  }
}

}

int main() {
  auto const nines12 = static_cast<__int128_t>(999'999'999'999);
  auto const wide = static_cast<__int128_t>(1) << 99;
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(decoded<__int128_t>(::cudf::type_id::DECIMAL128, {nines12, 0, -nines12, 0, 7}));
  columns.push_back(decoded<std::int32_t>(::cudf::type_id::DECIMAL32,
                                          {999'999'999, 0, -999'999'999, 0, -1}));
  columns.push_back(decoded<__int128_t>(::cudf::type_id::DECIMAL128, {wide, 0, -wide, 0, 1}));
  std::vector<SourceColumnMetadata> const metadata{declared("p12", 12), declared("p9", 9),
                                                   declared("p30", 30)};
  parquet_source_internal::ProjectedReadRequest request{std::pmr::get_default_resource()};
  for (auto const& column : metadata) {
    request.projection.columns.emplace_back(column.name);
    request.available.emplace(column.name, &column);
  }
  parquet_source_internal::size_declared_decimals(columns, request, ::cudf::get_default_stream(),
                                                  rmm::mr::get_current_device_resource_ref());
  ::cuda::stream_ref{::cudf::get_default_stream()}.sync();
  expect_int64(*columns[0], {999'999'999'999, 0, -999'999'999'999, 0, 7}, "DECIMAL128 p12");
  expect_int64(*columns[1], {999'999'999, 0, -999'999'999, 0, -1}, "DECIMAL32 p9");
  expect(columns[2]->type().id() == ::cudf::type_id::DECIMAL128 && columns[2]->null_count() == 2,
         "DECIMAL128 p30 kept");

  expect_range<std::int32_t>(::cudf::type_id::DECIMAL32, 9, "DECIMAL32 p9");
  expect_range<std::int64_t>(::cudf::type_id::DECIMAL64, 9, "DECIMAL64 p9");
  for (auto const precision : {12, 18}) {
    expect_range<std::int64_t>(::cudf::type_id::DECIMAL64, precision, "DECIMAL64");
    expect_range<__int128_t>(::cudf::type_id::DECIMAL128, precision, "DECIMAL128 narrowed");
  }
  for (auto const precision : {19, 38})
    expect_range<__int128_t>(::cudf::type_id::DECIMAL128, precision, "DECIMAL128");
  auto const minimum = static_cast<__int128_t>(static_cast<__uint128_t>(1) << 127);
  auto lowest = decoded<__int128_t>(::cudf::type_id::DECIMAL128, {0, 0, 0, 0, minimum});
  expect(size_one(lowest, 38) == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "DECIMAL128 -2^127");

  auto const nines9 = power_of_ten(9) - 1;
  auto const nines38 = power_of_ten(38) - 1;
  expect_bytes({big_endian(nines9, 4), std::nullopt, big_endian(-123, 17), big_endian(1, 20),
                big_endian(-nines9, 9), std::vector<std::uint8_t>{}},
               9, {nines9, std::nullopt, -123, 1, -nines9, 0}, "BYTE_ARRAY p9 lengths");
  expect_bytes({big_endian(nines38, 16), big_endian(-nines38, 24), std::nullopt}, 38,
               {nines38, -nines38, std::nullopt}, "BYTE_ARRAY p38 lengths");
  auto const two64 = static_cast<__int128_t>(1) << 64;
  expect_bytes({big_endian(1, 1), big_endian(two64 + 150, 9)}, 9, {}, "BYTE_ARRAY 2^64 + 150");
  expect_bytes({big_endian(power_of_ten(9), 4)}, 9, {}, "BYTE_ARRAY p9 10^9");
  expect_bytes({big_endian(-power_of_ten(9), 4)}, 9, {}, "BYTE_ARRAY p9 -10^9");
  expect_bytes({big_endian(power_of_ten(38), 16)}, 38, {}, "BYTE_ARRAY p38 10^38");
  auto past128 = big_endian(5, 17);
  (*past128)[0] = 1;
  expect_bytes({past128}, 38, {}, "BYTE_ARRAY p38 2^128 + 5");
  auto two127 = big_endian(0, 17);
  (*two127)[1] = 0x80;
  expect_bytes({two127}, 38, {}, "BYTE_ARRAY p38 2^127");
  auto const lengths = std::vector<Bytes>{big_endian(nines9, 4), std::nullopt,
                                          big_endian(-123, 17), big_endian(-nines9, 9)};
  expect_bytes(lengths, 9, {nines9, std::nullopt, -123, -nines9}, "BYTE_ARRAY INT64 offsets",
               true);
  expect_bytes({big_endian(1, 1), big_endian(two64 + 150, 9)}, 9, {},
               "BYTE_ARRAY INT64 offsets 2^64 + 150", true);
  expect_bytes({big_endian(1, 1), big_endian(two64 + 150, 9), big_endian(power_of_ten(9), 4)}, 9,
               {1, std::nullopt, std::nullopt}, "BYTE_ARRAY p9 out of range under NULL", false,
               {1, 2});
  expect_bytes({past128, big_endian(-1, 2)}, 38, {std::nullopt, -1},
               "BYTE_ARRAY p38 2^128 + 5 under NULL", false, {0});

  auto byte_array_decimal = declared("b", 9);
  auto fixed_decimal = declared("f", 9);
  fixed_decimal.decimal_storage_bytes = 4;
  ::cudf::io::parquet::ColumnChunkMetaData chunk{};
  chunk.total_uncompressed_size = 3000;
  chunk.size_statistics = ::cudf::io::parquet::SizeStatistics{};
  chunk.size_statistics->unencoded_byte_array_data_bytes = 4000;
  expect(parquet_source_internal::estimated_chunk_bytes(fixed_decimal, &chunk, 1000) ==
             125 + 1000 * 8,
         "INT32 decimal estimate");
  expect(parquet_source_internal::estimated_chunk_bytes(byte_array_decimal, &chunk, 1000) ==
             2 * 125 + 1000 * 8 + 1001 * 8 + 4000,
         "BYTE_ARRAY decimal estimate");
  expect(parquet_source_internal::estimated_chunk_bytes(byte_array_decimal, nullptr, 1000) ==
             2 * 125 + 1000 * 8 + 1001 * 8,
         "BYTE_ARRAY decimal estimate without its chunk");

  struct Width {
    std::uint32_t source_type;
    std::uint64_t bytes;
    char const* name;
  };
  for (auto const& [source_type, bytes, name] : {
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8, 1, "BOOL8 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_INT8, 1, "INT8 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_UINT8, 1, "UINT8 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_INT16, 2, "INT16 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_UINT16, 2, "UINT16 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_INT32, 4, "INT32 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_UINT32, 4, "UINT32 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32, 4, "FLOAT32 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_DATE32, 4, "DATE32 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_INT64, 8, "INT64 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_UINT64, 8, "UINT64 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64, 8, "FLOAT64 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP, 8, "TIMESTAMP width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_INT96, 8, "INT96 width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_TEXT, 0, "TEXT width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_BINARY, 0, "BINARY width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_LIST, 0, "LIST width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_STRUCT, 0, "STRUCT width"},
           Width{CUGEO_GEOMETRY_CUDF_SOURCE_OTHER, 0, "OTHER width"}}) {
    SourceColumnMetadata column;
    column.name = "w";
    column.source_type = source_type;
    expect(parquet_source_internal::fixed_row_bytes(column) == bytes, name);
    if (bytes == 0) continue;
    expect(parquet_source_internal::estimated_chunk_bytes(column, &chunk, 1000) ==
               125 + 1000 * bytes,
           name);
    expect(parquet_source_internal::estimated_chunk_bytes(column, nullptr, 1000) ==
               125 + 1000 * bytes,
           name);
  }
  auto decimal18 = declared("d18", 18);
  auto decimal19 = declared("d19", 19);
  decimal18.decimal_storage_bytes = 8;
  decimal19.decimal_storage_bytes = 16;
  expect(parquet_source_internal::fixed_row_bytes(decimal18) == 8, "DECIMAL64 width");
  expect(parquet_source_internal::fixed_row_bytes(decimal19) == 16, "DECIMAL128 width");
  if (failures == 0) std::puts("parquet_decimal_sizing_test: OK");
  return failures == 0 ? 0 : 1;
}
