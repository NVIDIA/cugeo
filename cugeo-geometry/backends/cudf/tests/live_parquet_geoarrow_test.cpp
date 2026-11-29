// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"
#include "support/native_test_context.hpp"
#include "support/host_io.hpp"
#include "native_table_state.hpp"
#include "table_records.hpp"
#include "context_core.hpp"
#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>

#include <cugeo/geometry/cuda/cuda_interop.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {
#include "fixtures/native_geoarrow/expected.inc"

std::string current;
void expect(bool condition, std::string const& message) {
  if (!condition) throw std::runtime_error(current + ": " + message);
}
void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diagnostic) {
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS, "status " + std::to_string(status) + ": " + diagnostic.message);
}
cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}
struct Table {
  cugeo_geometry_cudf_table* value{};
  ~Table() { if (value) cugeo_geometry_cudf_table_release(value); }
};
struct Source {
  cugeo_geometry_cudf_parquet_source* value{};
  ~Source() { if (value) cugeo_geometry_cudf_parquet_source_release(value); }
};

struct Column {
  std::vector<bool> valid;
  std::vector<std::int64_t> integers;
  std::vector<std::string> strings;
};
Column download(cugeo_geometry_cudf_table* table, std::uint64_t ordinal, std::size_t rows, bool variable) {
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diagnostic), diagnostic);
  expect(view.row_count == rows, "borrowed row count");
  auto stream = cugeo::geometry::cudf::test::producer_stream(view);
  Column out;
  out.valid.assign(rows, true);
  if (view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0) {
    auto const bytes = (view.validity.bit_offset + rows + 7) / 8;
    expect(bytes <= view.validity.byte_length, "validity allocation extent");
    auto mask = cugeo::geometry::cudf::test::download(view.validity.data, bytes, stream);
    for (std::size_t row = 0; row < rows; ++row) {
      auto const bit = view.validity.bit_offset + row;
      expect(bit / 8 < mask.size(), "validity extent");
      out.valid[row] = (mask[bit / 8] >> (bit % 8)) & 1;
    }
  } else {
    expect(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID, "validity encoding");
  }
  if (!variable) {
    out.integers = cugeo::geometry::cudf::test::download<std::int64_t>(view.values, rows, stream);
    return out;
  }
  std::vector<std::int64_t> offsets;
  if (view.offset_width == 8) {
    offsets = cugeo::geometry::cudf::test::download<std::int64_t>(view.offsets, rows + 1, stream);
  } else {
    expect(view.offset_width == 4, "offset width");
    auto narrow = cugeo::geometry::cudf::test::download<std::int32_t>(view.offsets, rows + 1, stream);
    offsets.assign(narrow.begin(), narrow.end());
  }
  auto chars = cugeo::geometry::cudf::test::download<char>(view.chars, view.chars_bytes, stream);
  for (std::size_t row = 0; row < rows; ++row) {
    expect(offsets[row] >= 0 && offsets[row] <= offsets[row + 1] &&
           static_cast<std::size_t>(offsets[row + 1]) <= chars.size(), "offset extent");
    out.strings.emplace_back(chars.begin() + offsets[row], chars.begin() + offsets[row + 1]);
  }
  return out;
}
std::string hex(std::string const& value) {
  constexpr char digits[] = "0123456789abcdef";
  std::string out;
  for (auto c : value) {
    auto const byte = static_cast<unsigned char>(c);
    out += digits[byte >> 4];
    out += digits[byte & 15];
  }
  return out;
}
// A group of EMPTY members and a group with no members have distinct WKB values.
void check_original(cugeo_geometry_cudf_table* table, NativeCase const& test,
                    std::vector<std::size_t> const& rows,
                    std::initializer_list<std::uint64_t> ordinals = {2, 3}) {
  auto* state = static_cast<cugeo::geometry::cudf::detail::NativeTableState*>(table->native_state());
  auto* native = static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(
      table->context()->native_state());
  auto const stream = reinterpret_cast<cudaStream_t>(native->execution_stream());
  for (auto ordinal : ordinals) {
    bool const secondary = state->source_metadata()->columns[ordinal].name == "other";
    auto source = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_source_geometry_info);
    auto info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    auto report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    void* public_geometry{};
    require(cugeo_geometry_cudf_table_get_source_geometry(table, ordinal, &source, &public_geometry,
                                           &info, &report, &diagnostic), diagnostic);
    expect((public_geometry != nullptr) == state->fields()[ordinal].decoded,
           "public getter exposes only decoded source columns");
    if (public_geometry) cugeo_geometry_cudf_spatial_geometry_release(public_geometry);
    if (rows.empty()) continue;
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    require(cugeo_geometry_cudf_table_get_source_column_info(table, ordinal, &column, &diagnostic), diagnostic);
    expect(column.geometry_axes == test.axes, "materialized physical native axes");
    auto const* original = state->source_geometry(ordinal);
    expect(original != nullptr, "original source geometry retention");
    expect(original->info().rows == rows.size() && original->srid() == (secondary ? 0 : 4326),
           "original geometry CRS and row domain");
    cugeo::geometry::cudf_interop::geometry_export exported;
    auto diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    auto const status = exported.run(native->spatial_context(), original->geometry(),
                                     CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB,
                                     0, rows.size(), 0, 0, {}, &diag);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "export original members: " + std::to_string(status));
    auto const& array = exported.array();
    auto offsets = cugeo::geometry::cudf::test::download<std::int64_t>(array.buffers[1], rows.size()+1, stream);
    auto chars = cugeo::geometry::cudf::test::download<char>(array.buffers[2], exported.info().payload_bytes, stream);
    std::vector<std::uint8_t> validity;
    if (array.buffers[0])
      validity = cugeo::geometry::cudf::test::download<std::uint8_t>(array.buffers[0], (rows.size()+7)/8, stream);
    for (std::size_t index = 0; index < rows.size(); ++index) {
      auto const row = secondary ? test.rows.size() - rows[index] - 1 : rows[index];
      auto const& expected = test.rows[row];
      auto const* ewkb = secondary ? expected.ewkb : expected.ewkb_srid;
      auto const valid = validity.empty() || ((validity[index/8] >> (index%8)) & 1);
      expect(valid == (ewkb != nullptr), "original geometry NULL association");
      if (ewkb) {
        expect(offsets[index] >= 0 && offsets[index] <= offsets[index+1] &&
               static_cast<std::size_t>(offsets[index+1]) <= chars.size(), "original EWKB extent");
        auto value = std::string(chars.begin()+offsets[index], chars.begin()+offsets[index+1]);
        expect(hex(value) == ewkb, "original member EWKB row " + std::to_string(row) +
               " column " + std::to_string(ordinal) + ": expected " + ewkb + ", got " + hex(value));
      }
    }
  }
}

void check_rows(cugeo_geometry_cudf_table* table, NativeCase const& test, std::vector<std::size_t> const& rows) {
  check_original(table, test, rows);
  std::uint64_t ordinals[]{0, 1, 2, 3};
  auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  range.row_count = rows.size();
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  Table selected;
  require(cugeo_geometry_cudf_table_select_source_columns(table, ordinals, 4, &range, &selected.value, &diagnostic),
          diagnostic);
  check_original(selected.value, test, rows);
  auto ids = download(selected.value, 0, rows.size(), false);
  auto labels = download(selected.value, 1, rows.size(), true);
  auto geometry = download(selected.value, 2, rows.size(), true);
  auto other = download(selected.value, 3, rows.size(), true);
  for (std::size_t index = 0; index < rows.size(); ++index) {
    auto const& expected = test.rows[rows[index]];
    auto const& secondary = test.rows[test.rows.size() - rows[index] - 1];
    expect(ids.valid[index] && ids.integers[index] == expected.id, "payload id association");
    expect(labels.valid[index] == (expected.label != nullptr), "payload label NULL");
    if (expected.label) expect(labels.strings[index] == expected.label, "payload label association");
    expect(geometry.valid[index] == (expected.iso != nullptr), "geometry NULL association");
    if (expected.iso) expect(hex(geometry.strings[index]) == expected.iso, "primary ISO WKB row " +
                              std::to_string(rows[index]) + " expected " + expected.iso +
                              " actual " + hex(geometry.strings[index]));
    expect(other.valid[index] == (secondary.iso != nullptr), "second geometry NULL association");
    if (secondary.iso) expect(hex(other.strings[index]) == secondary.iso, "second ISO WKB association");
  }
}

void run(cugeo_geometry_cudf_context* context, std::filesystem::path const& directory,
         NativeCase const& test) {
  current = test.name;
  auto const path = (directory / (current + ".parquet")).string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  descriptor.path = bytes(path);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  Source source;
  require(cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &source.value, &diagnostic), diagnostic);
  for (std::uint64_t ordinal : {2, 3}) {
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    require(cugeo_geometry_cudf_parquet_source_get_column_info(source.value, ordinal, &column, &diagnostic), diagnostic);
    expect(column.geometry_family_mask == (test.declared_axes == 0 ? 0U : test.family) &&
           column.geometry_axes == test.declared_axes,
           "source family and axes");
    expect(bool(column.nullable) == test.nullable, "declared native nullability");
    expect(column.geometry_srid == (ordinal == 2 ? 4326 : 0), "source CRS per column");
    expect(column.geometry_edges == CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR, "source planar edges");
  }
  cugeo_geometry_cudf_bytes names[]{bytes("id"), bytes("label"), bytes("geom"), bytes("other")};
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.input_id = bytes("native");
  projection.row_domain_name = bytes("source_rows");
  projection.columns = names;
  projection.column_count = 4;
  Table whole;
  require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &whole.value, &diagnostic), diagnostic);
  for (std::uint64_t ordinal : {2, 3}) {
    auto kept = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_source_geometry_info);
    auto info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    auto report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
    void* geometry{};
    require(cugeo_geometry_cudf_table_get_source_geometry(whole.value, ordinal, &kept, &geometry, &info, &report,
                                           &diagnostic), diagnostic);
    expect(geometry != nullptr, "source geometry retention");
    cugeo_geometry_cudf_spatial_geometry_release(geometry);
    expect(kept.srid == (ordinal == 2 ? 4326 : 0) &&
               info.identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM && info.rows == test.rows.size(),
           "retained geometry CRS, uniform SRID and row domain");
  }
  if (test.family >= CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT) {
    auto witness = std::find_if(test.rows.begin(), test.rows.end(), [](auto const& row) {
      return row.label && std::string_view(row.label).ends_with("-every");
    });
    expect(witness != test.rows.end(), "original all-EMPTY member witness");
    auto witness_range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
    witness_range.first_row = static_cast<std::uint64_t>(witness - test.rows.begin());
    witness_range.row_count = 1;
    auto witness_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
    Table witness_table;
    require(cugeo_geometry_cudf_parquet_source_read_rows(source.value, &projection, &witness_range,
                                          &witness_table.value, &witness_info, &diagnostic), diagnostic);
    check_rows(witness_table.value, test, {static_cast<std::size_t>(witness_range.first_row)});
    auto kept = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_source_geometry_info);
    auto info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    auto report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
    void* geometry{};
    require(cugeo_geometry_cudf_table_get_source_geometry(witness_table.value, 2, &kept, &geometry, &info, &report,
                                           &diagnostic), diagnostic);
    expect(geometry != nullptr, "retained source geometry");
    cugeo_geometry_cudf_spatial_geometry_release(geometry);
    expect(info.parts == witness->members, std::string{witness->label} +
           " original member count: expected " + std::to_string(witness->members) +
           ", retained " + std::to_string(info.parts));
  }
  std::vector<std::size_t> all(test.rows.size());
  std::iota(all.begin(), all.end(), 0);
  check_rows(whole.value, test, all);
  auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  range.first_row = 1;
  range.row_count = test.rows.size() - 2;
  auto range_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
  Table bounded;
  require(cugeo_geometry_cudf_parquet_source_read_rows(source.value, &projection, &range, &bounded.value,
                                        &range_info, &diagnostic), diagnostic);
  check_rows(bounded.value, test, {all.begin() + 1, all.end() - 1});
  range.first_row = test.rows.size();
  range.row_count = 0;
  Table empty;
  require(cugeo_geometry_cudf_parquet_source_read_rows(source.value, &projection, &range, &empty.value,
                                        &range_info, &diagnostic), diagnostic);
  check_rows(empty.value, test, {});
  cugeo_geometry_cudf_bytes reordered[]{bytes("other"), bytes("id"), bytes("geom"), bytes("label")};
  projection.columns = reordered;
  Table reordered_table;
  require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &reordered_table.value, &diagnostic),
          diagnostic);
  std::uint64_t restore[]{1, 3, 2, 0};
  auto restore_range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  restore_range.row_count = test.rows.size();
  Table restored;
  require(cugeo_geometry_cudf_table_select_source_columns(reordered_table.value, restore, 4, &restore_range,
                                            &restored.value, &diagnostic), diagnostic);
  check_rows(restored.value, test, all);
  projection.columns = names;
  auto scan = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_scan_request);
  scan.maximum_chunk_rows = 3;
  auto plan = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_scan_plan_info);
  std::vector<cugeo_geometry_cudf_parquet_row_range> ranges(test.rows.size());
  require(cugeo_geometry_cudf_parquet_source_plan_scan(source.value, &projection, &scan, ranges.data(), ranges.size(),
                                        &plan, &diagnostic), diagnostic);
  auto geometry_projection = projection;
  geometry_projection.columns = names + 2;
  geometry_projection.column_count = 1;
  auto byte_scan = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_scan_request);
  auto byte_plan = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_scan_plan_info);
  require(cugeo_geometry_cudf_parquet_source_plan_scan(source.value, &geometry_projection, &byte_scan, ranges.data(),
                                        ranges.size(), &byte_plan, &diagnostic), diagnostic);
  expect(byte_plan.estimated_bytes >= test.minimum_bytes, "native import/transport residency estimate");
  byte_scan.maximum_chunk_bytes = std::max(std::uint64_t{1}, byte_plan.estimated_bytes / 3);
  require(cugeo_geometry_cudf_parquet_source_plan_scan(source.value, &geometry_projection, &byte_scan, ranges.data(),
                                        ranges.size(), &byte_plan, &diagnostic), diagnostic);
  expect(byte_plan.maximum_chunk_estimated_bytes <= byte_scan.maximum_chunk_bytes,
         "native byte-bounded scan estimate");
  require(cugeo_geometry_cudf_parquet_source_plan_scan(source.value, &projection, &scan, ranges.data(), ranges.size(),
                                        &plan, &diagnostic), diagnostic);
  std::uint64_t covered{};
  for (std::size_t index = 0; index < plan.chunk_count; ++index) {
    expect(ranges[index].first_row == covered && ranges[index].row_count > 0 &&
           ranges[index].row_count <= 3, "bounded scan coverage");
    covered += ranges[index].row_count;
  }
  expect(covered == test.rows.size(), "complete scan coverage");
  auto filter = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_filter);
  filter.kind = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL;
  filter.column = bytes("id");
  for (std::int64_t literal : {0, 1, 2}) {
    filter.integer_literal = literal;
    auto filter_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
    Table filtered;
    require(cugeo_geometry_cudf_parquet_source_read_filtered(source.value, &projection, &filter, &filtered.value,
                                              &filter_info, &diagnostic), diagnostic);
    std::vector<std::size_t> matches;
    for (auto row : all) if (test.rows[row].id == literal) matches.push_back(row);
    check_rows(filtered.value, test, matches);
    std::vector<std::uint64_t> source_rows(matches.size());
    std::uint64_t count{};
    require(cugeo_geometry_cudf_table_copy_source_rows_host(filtered.value, source_rows.data(), source_rows.size(),
                                             &count, &diagnostic), diagnostic);
    expect(count == matches.size() && std::equal(matches.begin(), matches.end(), source_rows.begin()),
           "filtered source row identity");
  }
  std::uint64_t ordinals[]{0, 1, 2, 3};
  auto full_range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  full_range.row_count = test.rows.size();
  Table surviving;
  require(cugeo_geometry_cudf_table_select_source_columns(whole.value, ordinals, 4, &full_range, &surviving.value,
                                            &diagnostic), diagnostic);
  cugeo_geometry_cudf_table_release(whole.value);
  whole.value = nullptr;
  cugeo_geometry_cudf_parquet_source_release(source.value);
  source.value = nullptr;
  check_rows(surviving.value, test, all);
  auto middle = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  middle.first_row = 1;
  middle.row_count = test.rows.size() - 2;
  Table gathered;
  require(cugeo_geometry_cudf_table_select_source_columns(surviving.value, ordinals, 4, &middle, &gathered.value,
                                            &diagnostic), diagnostic);
  cugeo_geometry_cudf_table_release(surviving.value);
  surviving.value = nullptr;
  check_rows(gathered.value, test, {all.begin()+1, all.end()-1});
  std::cout << current << " PASS\n";
}

void check_rejected_projection(cugeo_geometry_cudf_context* context, std::filesystem::path const& directory,
             NativeRefusal const& test) {
  current = test.name;
  auto const path = (directory / (current + ".parquet")).string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  descriptor.path = bytes(path);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  Source source;
  require(cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &source.value, &diagnostic), diagnostic);
  cugeo_geometry_cudf_bytes names[]{bytes("id"), bytes("label"), bytes("geom")};
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.input_id = bytes("payload");
  projection.row_domain_name = bytes("rows");
  projection.columns = names;
  projection.column_count = 2;
  Table payload;
  require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &payload.value, &diagnostic), diagnostic);
  auto const& expected = native_cases.front();
  auto ids = download(payload.value, 0, expected.rows.size(), false);
  auto labels = download(payload.value, 1, expected.rows.size(), true);
  for (std::size_t row = 0; row < expected.rows.size(); ++row) {
    expect(ids.valid[row] && ids.integers[row] == expected.rows[row].id, "unrelated payload id");
    expect(labels.valid[row] == (expected.rows[row].label != nullptr), "unrelated payload NULL");
    if (expected.rows[row].label)
      expect(labels.strings[row] == expected.rows[row].label, "unrelated payload label");
  }
  projection.column_count = 3;
  Table rejected;
  auto const status = cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &rejected.value, &diagnostic);
  expect(status == test.status && rejected.value == nullptr, "selected geometry refusal code " +
         std::to_string(status) + ": " + diagnostic.message);
  std::cout << current << " PASS\n";
}

void capability_gap(cugeo_geometry_cudf_context* context, std::filesystem::path const& directory,
                    NativeRefusal const& test) {
  expect(test.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "capability gap classification");
  check_rejected_projection(context, directory, test);
}

void malformed_layout(cugeo_geometry_cudf_context* context, std::filesystem::path const& directory,
                      NativeRefusal const& test) {
  expect(test.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH || test.status == CUGEO_GEOMETRY_CUDF_DATA_CONTRACT,
         "invalid layout classification");
  check_rejected_projection(context, directory, test);
}

void release_columns(cugeo_geometry_cudf_context* context, std::filesystem::path const& directory,
                     NativeCase const& test) {
  current = std::string(test.name) + " mixed/native/WKB release";
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  auto path = (directory / (std::string(test.name) + ".parquet")).string();
  descriptor.path = bytes(path);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  Source source;
  require(cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &source.value, &diagnostic), diagnostic);
  auto facts = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
  require(cugeo_geometry_cudf_parquet_source_get_column_info(source.value, 4, &facts, &diagnostic), diagnostic);
  expect(facts.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY &&
         facts.geometry_family_mask == (test.declared_axes == 0 ? 0U : test.family) &&
         facts.geometry_axes == (test.declared_axes == 0 ? std::uint32_t{CUGEO_GEOMETRY_CUDF_AXES_XY} : test.axes),
         "ordinary WKB metadata behavior");
  std::vector<std::size_t> rows(test.rows.size());
  std::iota(rows.begin(), rows.end(), 0);
  for (auto mode : {0, 1, 2}) {
    cugeo_geometry_cudf_bytes mixed[]{bytes("id"), bytes("geom"), bytes("wkb")};
    cugeo_geometry_cudf_bytes wkb[]{bytes("id"), bytes("wkb")};
    auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
    projection.input_id = bytes("release");
    projection.row_domain_name = bytes("rows");
    projection.columns = mode == 1 ? wkb : mixed;
    projection.column_count = mode == 0 ? 3 : 2;
    Table table;
    require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &table.value, &diagnostic), diagnostic);
    if (mode != 1) check_original(table.value, test, rows, {1});
    auto before = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    require(cugeo_geometry_cudf_table_get_info(table.value, &before, &diagnostic), diagnostic);
    std::uint64_t released = 99;
    if (mode == 2) {
      expect(cugeo_geometry_cudf_table_release_column_storage(table.value, 1, &released, &diagnostic) ==
                 CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && released == 0, "decoded native has no raw Parquet bytes");
      continue;
    }
    auto ordinal = mode == 0 ? 2U : 1U;
    auto values = download(table.value, ordinal, rows.size(), true);
    for (auto row : rows) {
      expect(values.valid[row] == (test.rows[row].iso != nullptr), "WKB control validity");
      if (test.rows[row].iso) expect(hex(values.strings[row]) == test.rows[row].iso, "ordinary WKB bytes");
    }
    cugeo_geometry_cudf_table_retain(table.value);
    expect(cugeo_geometry_cudf_table_release_column_storage(table.value, ordinal, &released, &diagnostic) ==
               CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH && released == 0, "release rejects a retained table");
    cugeo_geometry_cudf_table_release(table.value);
    require(cugeo_geometry_cudf_table_release_column_storage(table.value, ordinal, &released, &diagnostic), diagnostic);
    auto after = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    require(cugeo_geometry_cudf_table_get_info(table.value, &after, &diagnostic), diagnostic);
    expect(released > 0 && after.owned_device_bytes + released == before.owned_device_bytes &&
           after.row_count == before.row_count && after.column_count == before.column_count &&
           std::memcmp(&after.table_version, &before.table_version, sizeof(before.table_version)) == 0 &&
           std::memcmp(&after.table_owner, &before.table_owner, sizeof(before.table_owner)) == 0,
           "released Binary bytes leave Parquet accounting");
    auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
    expect(cugeo_geometry_cudf_table_borrow_column_cuda(table.value, ordinal, &view, &diagnostic) ==
               CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "released bytes cannot be borrowed");
    auto ids = download(table.value, 0, rows.size(), false);
    for (auto row : rows) expect(ids.integers[row] == test.rows[row].id, "payload after release");
    if (mode == 0) check_original(table.value, test, rows, {1});
  }
  std::cout << current << " PASS\n";
}

void mixed_columns(cugeo_geometry_cudf_context* context, std::filesystem::path const& directory) {
  current = "mixed-columns";
  auto const find = [](char const* name) -> NativeCase const& {
    auto found = std::find_if(native_cases.begin(), native_cases.end(),
        [&](auto const& test) { return std::string_view{test.name} == name; });
    expect(found != native_cases.end(), "mixed column input model");
    return *found;
  };
  auto const& point = find("point-XY");
  auto const& xyz = find("point-XYZ");
  auto const& region = find("multipolygon-XY");
  auto const path = (directory / "mixed-columns.parquet").string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  descriptor.path = bytes(path);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  Source source;
  require(cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &source.value, &diagnostic), diagnostic);
  cugeo_geometry_cudf_bytes names[]{bytes("other"), bytes("id"), bytes("region"), bytes("label"),
                      bytes("geom"), bytes("wkb")};
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.input_id = bytes("mixed");
  projection.row_domain_name = bytes("rows");
  projection.columns = names;
  projection.column_count = std::size(names);
  Table table;
  require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &table.value, &diagnostic), diagnostic);
  cugeo_geometry_cudf_parquet_source_release(source.value);
  source.value = nullptr;
  std::vector<std::size_t> rows(point.rows.size());
  std::iota(rows.begin(), rows.end(), 0);
  std::vector<std::size_t> regions;
  for (auto row : rows) regions.push_back(region.rows.size() - 1 - row % region.rows.size());
  check_original(table.value, xyz, rows, {0});
  check_original(table.value, region, regions, {2});
  check_original(table.value, point, rows, {4});
  std::uint64_t ordinals[]{0, 1, 2, 3, 4, 5};
  auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  range.row_count = rows.size();
  Table selected;
  require(cugeo_geometry_cudf_table_select_source_columns(table.value, ordinals, std::size(ordinals), &range,
                                            &selected.value, &diagnostic), diagnostic);
  cugeo_geometry_cudf_table_release(table.value);
  table.value = nullptr;
  check_original(selected.value, xyz, rows, {0});
  check_original(selected.value, region, regions, {2});
  check_original(selected.value, point, rows, {4});
  auto other = download(selected.value, 0, rows.size(), true);
  auto ids = download(selected.value, 1, rows.size(), false);
  auto polygons = download(selected.value, 2, rows.size(), true);
  auto labels = download(selected.value, 3, rows.size(), true);
  auto geometry = download(selected.value, 4, rows.size(), true);
  auto wkb = download(selected.value, 5, rows.size(), true);
  auto const binary = [&](Column const& got, std::size_t row, char const* expected) {
    expect(got.valid[row] == (expected != nullptr), "mixed geometry NULL association");
    if (expected) expect(hex(got.strings[row]) == expected, "mixed geometry bytes");
  };
  for (auto row : rows) {
    auto const& expected = point.rows[row];
    expect(ids.valid[row] && ids.integers[row] == expected.id, "mixed payload row");
    expect(labels.valid[row] == (expected.label != nullptr), "mixed label NULL");
    if (expected.label) expect(labels.strings[row] == expected.label, "mixed label row");
    binary(other, row, xyz.rows[rows.size() - row - 1].iso);
    binary(polygons, row, region.rows[regions[row]].iso);
    binary(geometry, row, expected.iso);
    binary(wkb, row, expected.iso);
  }
  std::cout << current << " PASS\n";
}

void mutated_source(cugeo_geometry_cudf_context* context, std::filesystem::path const& directory) {
  current = "source_mutation";
  auto const path = std::filesystem::temp_directory_path() /
                    ("cugeo-native-parquet-" + std::to_string(::getpid()) + ".parquet");
  struct Remove {
    std::filesystem::path path;
    ~Remove() { std::error_code error; std::filesystem::remove(path, error); }
  } remove{path};
  std::filesystem::copy_file(directory / "point-XY.parquet", path,
                             std::filesystem::copy_options::overwrite_existing);
  auto const filename = path.string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  descriptor.path = bytes(filename);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  Source source;
  require(cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &source.value, &diagnostic), diagnostic);
  {
    std::ofstream changed{path, std::ios::binary | std::ios::app};
    changed.put('\0');
    expect(bool(changed), "mutate owned fixture copy");
  }
  cugeo_geometry_cudf_bytes name = bytes("id");
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.input_id = bytes("mutated");
  projection.row_domain_name = bytes("rows");
  projection.columns = &name;
  projection.column_count = 1;
  Table rejected;
  expect(cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &rejected.value, &diagnostic) ==
             CUGEO_GEOMETRY_CUDF_IO_ERROR && rejected.value == nullptr, "source mutation refusal");
  std::cout << current << " PASS\n";
}
void retained_crs(cugeo_geometry_cudf_context* context, std::filesystem::path const& directory,
                  NativeCase const& test) {
  current = test.name;
  auto const path = (directory / (current + ".parquet")).string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  descriptor.path = bytes(path);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  Source source;
  require(cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &source.value, &diagnostic), diagnostic);
  cugeo_geometry_cudf_bytes names[]{bytes("geom"), bytes("other")};
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.input_id = bytes("native");
  projection.row_domain_name = bytes("source_rows");
  projection.columns = names;
  projection.column_count = 2;
  Table whole;
  require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &whole.value, &diagnostic), diagnostic);
  std::uint64_t ordinals[]{0, 1};
  Table retained;
  require(cugeo_geometry_cudf_table_geometry_source(whole.value, ordinals, 2, &retained.value, &diagnostic), diagnostic);
  for (std::uint64_t index : {0, 1}) {
    auto original = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    auto selected = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    require(cugeo_geometry_cudf_table_get_source_column_info(whole.value, ordinals[index], &original, &diagnostic), diagnostic);
    require(cugeo_geometry_cudf_table_get_source_column_info(retained.value, index, &selected, &diagnostic), diagnostic);
    auto text = [](cugeo_geometry_cudf_bytes value) {
      return std::string_view{reinterpret_cast<char const*>(value.data), value.size};
    };
    expect(selected.geometry_srid == (index == 0 ? 4326 : 0) &&
               selected.geometry_crs_state == original.geometry_crs_state &&
               selected.geometry_crs_format == original.geometry_crs_format &&
               text(selected.geometry_crs) == text(original.geometry_crs),
           "native source owner preserves each full GeoParquet CRS declaration");
  }
}
}

int main(int argc, char** argv) {
  try {
    if (argc < 2) throw std::runtime_error("fixture directory required");
    bool const preserve = argc > 2 && std::string_view(argv[2]) == "preserve_members";
    {
      cugeo::geometry::cudf::test::NativeContext context;
      auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
      auto before = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
      require(cugeo_geometry_cudf_context_get_device_memory(context.value, &before, &diagnostic), diagnostic);
      for (auto const& test : native_cases) {
        if (preserve && test.family < CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT) continue;
        if (argc > 2 && std::string_view(argv[2]) == "point" && std::string_view(test.name) != "point-XY")
          continue;
        run(context.value, argv[1], test);
      }
      if (argc == 2) {
        for (auto const& test : native_capability_gaps) capability_gap(context.value, argv[1], test);
        for (auto const& test : native_invalid_layouts) malformed_layout(context.value, argv[1], test);
        for (auto const& test : native_cases)
          if (test.family == CUGEO_GEOMETRY_CUDF_FAMILY_POINT &&
              (test.declared_axes == 0 || !test.nullable || test.axes == CUGEO_GEOMETRY_CUDF_AXES_XY))
            release_columns(context.value, argv[1], test);
        mixed_columns(context.value, argv[1]);
        mutated_source(context.value, argv[1]);
      }
      auto after = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
      require(cugeo_geometry_cudf_context_get_device_memory(context.value, &after, &diagnostic), diagnostic);
      expect(after.used_bytes == before.used_bytes, "all source/selection storage released");
    }
    {
      cugeo::geometry::cudf::test::NativeContext context{{.pinned_host_bytes = std::uint64_t{1} << 20}};
      for (auto const& test : native_cases) {
        if (preserve && test.family < CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT) continue;
        if (argc > 2 && std::string_view(argv[2]) == "point" && std::string_view(test.name) != "point-XY")
          continue;
        if (test.axes == CUGEO_GEOMETRY_CUDF_AXES_XY && (test.family == CUGEO_GEOMETRY_CUDF_FAMILY_POINT ||
            test.family == CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON || test.family == CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON))
          retained_crs(context.value, argv[1], test);
      }
    }
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    std::uint64_t freed{};
    require(cugeo_geometry_cudf_io_pinned_cache_trim(0, &freed, &diagnostic), diagnostic);
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
