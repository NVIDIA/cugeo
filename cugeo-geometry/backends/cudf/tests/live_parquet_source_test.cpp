// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/native_test_context.hpp"
#include "support/cuda_column_snapshot.hpp"
#include "native_table_state.hpp"
#include "table_records.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <optional>
#include <source_location>
#include <string_view>

namespace {

constexpr std::uint64_t kMiB = 1024 * 1024;

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

std::string_view text(cugeo_geometry_cudf_bytes value) {
  return {reinterpret_cast<char const*>(value.data), value.size};
}

cugeo_geometry_cudf_diagnostic diagnostic() {
  return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
}

void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag,
             std::source_location location = std::source_location::current()) {
  std::cout << "line=" << location.line() << " native_status=" << status << std::endl;
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::cerr << diag.message << '\n';
  assert(diag.status == status);
  assert(status == CUGEO_GEOMETRY_CUDF_SUCCESS);
}

using cugeo::geometry::cudf::test::read_column;
using cugeo::geometry::cudf::test::read_columns;

bool same(cugeo_geometry_cudf_identity left, cugeo_geometry_cudf_identity right) {
  return left.hi == right.hi && left.lo == right.lo;
}

using Context = cugeo::geometry::cudf::test::NativeContext;

}

int main(int argc, char** argv) {
  assert(argc == 2 ||
         (argc == 3 && std::string_view(argv[2]) == "--require-building"));
  bool const require_building = argc == 3;
  Context context{{.input_device_bytes = 512 * kMiB}};
  auto source_descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  source_descriptor.path = bytes(argv[1]);
  cugeo_geometry_cudf_parquet_source* source{};
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_open(context.value, &source_descriptor, &source,
                                    &diag),
          diag);

  auto source_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_get_info(source, &source_info, &diag), diag);
  assert(source_info.row_count > 0);
  assert(source_info.column_count > 0);

  cugeo_geometry_cudf_parquet_column_info binary{};
  std::optional<cugeo_geometry_cudf_parquet_column_info> building_key;
  std::optional<cugeo_geometry_cudf_parquet_column_info> building_name;
  std::optional<cugeo_geometry_cudf_parquet_column_info> trip_tip;
  std::optional<cugeo_geometry_cudf_parquet_column_info> pickup_time;
  bool found_binary = false;
  for (std::uint64_t ordinal = 0; ordinal < source_info.column_count; ++ordinal) {
    auto candidate = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_get_column_info(source, ordinal, &candidate,
                                                 &diag),
            diag);
    if (candidate.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY) {
      binary = candidate;
      found_binary = true;
    }
    if (text(candidate.name) == "b_buildingkey") building_key = candidate;
    if (text(candidate.name) == "b_name") building_name = candidate;
    if (text(candidate.name) == "t_tip" || text(candidate.name) == "t_distance")
      trip_tip = candidate;
    if (text(candidate.name) == "t_pickuptime") pickup_time = candidate;
  }
  assert(found_binary);
  assert(!text(binary.name).empty());

  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = 1;
  projection.columns = &binary.name;
  projection.input_id = bytes("live-parquet");
  projection.row_domain_name = bytes("live-parquet-rows");
  cugeo_geometry_cudf_table* table{};
  diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_read(source, &projection, &table, &diag), diag);

  auto table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &table_info, &diag), diag);
  assert(table_info.row_count == source_info.row_count);
  assert(table_info.column_count == 1);
  assert(table_info.owned_device_bytes > 0);
  assert(!same(table_info.table_owner, {}));
  assert(!same(table_info.table_version, {}));
  assert(!same(table_info.row_domain_owner, {}));
  assert(!same(table_info.row_domain_version, {}));

  auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_column_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_column_info(table, 0, &column, &diag), diag);
  assert(column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY);
  assert(column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY);
  assert(text(column.name) == text(binary.name));

  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 0, &view, &diag), diag);
  assert(view.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY);
  assert(view.row_count == source_info.row_count);
  assert(view.values == nullptr && view.values_bytes == 0);
  assert(view.offsets != nullptr);
  assert(view.offsets_bytes == (view.row_count + 1) * sizeof(std::int32_t));
  assert(view.chars != nullptr && view.chars_bytes > 0);
  assert(view.cuda.cuda_context != 0 && view.cuda.producer_handle != 0);
  assert(view.cuda.producer_kind == CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM);
  auto const binary_values = read_column(view);

  if (trip_tip) {
    assert(trip_tip->source_type == CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL);
    assert(trip_tip->logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL);
    assert(trip_tip->decimal_precision == 15);
    assert(trip_tip->decimal_scale == 5);
    auto tip_projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
    tip_projection.column_count = 1;
    tip_projection.columns = &trip_tip->name;
    tip_projection.input_id = bytes("trip");
    tip_projection.row_domain_name = bytes("trip-rows");
    cugeo_geometry_cudf_table* tip_table{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_read(source, &tip_projection, &tip_table,
                                      &diag),
            diag);
    auto tip_column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_column_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_column_info(tip_table, 0, &tip_column, &diag),
            diag);
    assert(tip_column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL);
    assert(tip_column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL);
    assert(tip_column.decimal_precision == 15);
    assert(tip_column.decimal_scale == 5);
    auto tip_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_borrow_column_cuda(tip_table, 0, &tip_view, &diag),
            diag);
    assert(tip_view.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL);
    assert(tip_view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL);
    assert(tip_view.decimal_precision == 15);
    assert(tip_view.decimal_scale == 5);
    assert(tip_view.values != nullptr);
    assert(tip_view.values_bytes == tip_view.row_count * sizeof(std::int64_t));
    cugeo_geometry_cudf_table_release(tip_table);
  }

  if (pickup_time) {
    assert(pickup_time->source_type == CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP);
    assert(pickup_time->logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP);
    assert(pickup_time->time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND);
    assert(pickup_time->timestamp_adjusted_to_utc ==
           CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE);
    assert(std::any_of(std::begin(pickup_time->type_digest.bytes),
                       std::end(pickup_time->type_digest.bytes),
                       [](std::uint8_t byte) { return byte != 0; }));
  }

  bool const has_building_schema =
      building_key && building_name && text(binary.name) == "b_boundary";
  assert(!require_building || has_building_schema);
  if (has_building_schema) {
    std::array<cugeo_geometry_cudf_bytes, 3> const q8_columns{
        building_key->name, building_name->name, binary.name};
    auto q8_projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
    q8_projection.column_count = q8_columns.size();
    q8_projection.columns = q8_columns.data();
    q8_projection.input_id = bytes("building");
    q8_projection.row_domain_name = bytes("building-rows");
    cugeo_geometry_cudf_table* q8_table{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_read(source, &q8_projection, &q8_table, &diag),
            diag);
    std::array<cugeo_geometry_cudf_table_column_info, 3> q8_column_info{};
    std::array<cugeo_geometry_cudf_table_cuda_column_view, 3> q8_views{};
    for (std::uint64_t ordinal = 0; ordinal < q8_columns.size(); ++ordinal) {
      auto q8_column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_column_info);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_get_column_info(q8_table, ordinal, &q8_column, &diag),
              diag);
      assert(text(q8_column.name) == text(q8_columns[ordinal]));
      auto q8_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_borrow_column_cuda(q8_table, ordinal, &q8_view, &diag),
              diag);
      q8_column_info[ordinal] = q8_column;
      q8_views[ordinal] = q8_view;
      assert(q8_view.row_count == source_info.row_count);
      if (ordinal == 0) {
        assert(q8_view.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_INT64);
        assert(q8_view.values != nullptr && q8_view.values_bytes > 0);
      } else {
        assert(q8_view.offsets != nullptr && q8_view.offsets_bytes > 0);
        assert(q8_view.chars != nullptr && q8_view.chars_bytes > 0);
      }
    }
    auto const q8_values = read_columns(q8_views);

    // cugeo_geometry_cudf_table_create_alias_owner (api.h) authenticates already-accounted
    // source spans, so their ordinary import adds no external reservation.
    cugeo_geometry_cudf_external_owner* alias_owner{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_create_alias_owner(q8_table, &alias_owner, &diag), diag);
    assert(alias_owner != nullptr);
    std::array<cugeo_geometry_cudf_column_desc, 2> aliases{};
    for (std::size_t ordinal = 0; ordinal < aliases.size(); ++ordinal) {
      auto& descriptor = aliases[ordinal];
      auto const& info = q8_column_info[ordinal];
      auto const& borrowed = q8_views[ordinal];
      descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc);
      descriptor.field_id = info.field_id;
      descriptor.logical_type = info.logical_type;
      descriptor.decimal_precision = info.decimal_precision;
      descriptor.decimal_scale = info.decimal_scale;
      descriptor.time_unit = info.time_unit;
      descriptor.timestamp_adjusted_to_utc =
          info.timestamp_adjusted_to_utc;
      descriptor.type_digest = info.type_digest;
      descriptor.nullable = info.nullable;
      descriptor.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      descriptor.layout = ordinal == 0 ? CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH
                                       : CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
      descriptor.field_name = info.name;
      descriptor.row_count = borrowed.row_count;
      descriptor.values = borrowed.values;
      descriptor.values_bytes = borrowed.values_bytes;
      descriptor.text_offset_width = borrowed.offset_width;
      descriptor.text_offsets = borrowed.offsets;
      descriptor.text_offsets_bytes = borrowed.offsets_bytes;
      descriptor.text_chars = borrowed.chars;
      descriptor.text_chars_bytes = borrowed.chars_bytes;
      descriptor.validity = borrowed.validity;
      descriptor.column_version = {900 + ordinal, 1000 + ordinal};
      descriptor.column_owner = {1100, 1101};
      descriptor.storage_owner = alias_owner;
      descriptor.cuda = &q8_views[ordinal].cuda;
    }
    auto alias_table_desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);
    alias_table_desc.input_id = bytes("building-derived");
    alias_table_desc.row_domain_name = bytes("building-rows");
    alias_table_desc.row_count = source_info.row_count;
    alias_table_desc.column_count = aliases.size();
    alias_table_desc.columns = aliases.data();
    alias_table_desc.table_version = {1200, 1201};
    alias_table_desc.table_owner = {1202, 1203};
    alias_table_desc.row_domain_version = {1204, 1205};
    alias_table_desc.row_domain_owner = {1206, 1207};
    cugeo_geometry_cudf_table* derived{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_import(context.value, &alias_table_desc, &derived, &diag),
            diag);
    assert(derived != nullptr);
    auto* derived_state = static_cast<cugeo::geometry::cudf::detail::NativeTableState*>(
        derived->native_state());
    assert(derived_state != nullptr);
    auto const alias_evidence = derived_state->admission().evidence();
    assert(alias_evidence.external_device_bytes == 0);
    assert(alias_evidence.unique_external_allocations == 0);
    cugeo_geometry_cudf_external_owner_release(alias_owner);
    cugeo_geometry_cudf_table_release(q8_table);
    cugeo_geometry_cudf_parquet_source_release(source);
    source = nullptr;

    // cugeo_geometry_cudf_table_import retains the source through its alias owner (api.h).
    // CUDA consumes the source views after every caller/source handle retires.
    auto derived_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_info(derived, &derived_info, &diag), diag);
    assert(derived_info.row_count == source_info.row_count);
    assert(derived_info.column_count == aliases.size());
    assert(same(derived_info.table_owner, alias_table_desc.table_owner));
    assert(same(derived_info.table_version, alias_table_desc.table_version));
    assert(same(derived_info.row_domain_owner, alias_table_desc.row_domain_owner));
    assert(same(derived_info.row_domain_version, alias_table_desc.row_domain_version));
    auto derived_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
    diag = diagnostic();
    auto const ordinary_status =
        cugeo_geometry_cudf_table_borrow_column_cuda(derived, 1, &derived_view, &diag);
    std::cout << "ordinary source borrow native_status=" << ordinary_status << std::endl;
    assert(ordinary_status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && diag.status == ordinary_status);
    auto const retained_values = read_columns({q8_views.data(), aliases.size()});
    for (std::size_t at = 0; at < aliases.size(); ++at)
      assert(retained_values[at] == q8_values[at]);
    cugeo_geometry_cudf_table_release(derived);

    // A distinct read keeps source-selection retention independent of the
    // ordinary alias. Source selections retain storage and identities (api.h).
    cugeo_geometry_cudf_parquet_source* selection_source{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &source_descriptor,
                                      &selection_source, &diag), diag);
    std::array<cugeo_geometry_cudf_bytes, 3> const selection_columns{
        bytes("b_buildingkey"), bytes("b_name"), bytes("b_boundary")};
    auto selection_projection = q8_projection;
    selection_projection.columns = selection_columns.data();
    cugeo_geometry_cudf_table* parent{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_read(selection_source, &selection_projection,
                                      &parent, &diag), diag);
    auto parent_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_info(parent, &parent_info, &diag), diag);
    assert(!same(parent_info.table_owner, {}));
    assert(!same(parent_info.table_version, {}));
    assert(!same(parent_info.row_domain_owner, {}));
    assert(!same(parent_info.row_domain_version, {}));
    std::array<cugeo_geometry_cudf_table_cuda_column_view, 3> parent_views{};
    for (std::uint64_t ordinal = 0; ordinal < selection_columns.size(); ++ordinal) {
      auto& parent_view = parent_views[ordinal];
      parent_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_borrow_column_cuda(parent, ordinal, &parent_view, &diag), diag);
    }
    auto const parent_values = read_columns(parent_views);
    for (std::size_t at = 0; at < parent_values.size(); ++at)
      assert(parent_values[at].same_rows(q8_values[at]));
    std::array<std::uint64_t, 3> const ordinals{2, 0, 1};
    cugeo_geometry_cudf_table* selected{};
    diag = diagnostic();
    auto every_row = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
    every_row.row_count = source_info.row_count;
    require(cugeo_geometry_cudf_table_select_source_columns(parent, ordinals.data(),
                                              ordinals.size(), &every_row,
                                              &selected, &diag), diag);
    cugeo_geometry_cudf_table_release(parent);
    cugeo_geometry_cudf_parquet_source_release(selection_source);

    auto selected_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_info(selected, &selected_info, &diag), diag);
    assert(selected_info.row_count == source_info.row_count);
    assert(selected_info.column_count == ordinals.size());
    assert(same(selected_info.table_owner, parent_info.table_owner));
    assert(same(selected_info.table_version, parent_info.table_version));
    assert(same(selected_info.row_domain_owner, parent_info.row_domain_owner));
    assert(same(selected_info.row_domain_version, parent_info.row_domain_version));
    std::array<cugeo_geometry_cudf_table_cuda_column_view, 3> selected_views{};
    for (std::uint64_t at = 0; at < ordinals.size(); ++at) {
      auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_column_info);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_get_column_info(selected, at, &info, &diag), diag);
      auto const& expected = q8_column_info[ordinals[at]];
      assert(info.ordinal == at && info.field_id == at + 1);
      assert(text(info.name) == text(selection_columns[ordinals[at]]));
      assert(info.source_type == expected.source_type);
      assert(info.logical_type == expected.logical_type);
      assert(info.nullable == expected.nullable);
      auto& selected_view = selected_views[at];
      selected_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_borrow_column_cuda(selected, at, &selected_view, &diag), diag);
      assert(selected_view.ordinal == at && selected_view.row_count == parent_info.row_count);
    }
    auto const selected_values = read_columns(selected_views);
    for (std::size_t at = 0; at < ordinals.size(); ++at)
      assert(selected_values[at] == parent_values[ordinals[at]]);
    auto invalid_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
    diag = diagnostic();
    auto const invalid_status =
        cugeo_geometry_cudf_table_borrow_column_cuda(selected, ordinals.size(), &invalid_view, &diag);
    std::cout << "invalid ordinal native_status=" << invalid_status << std::endl;
    assert(invalid_status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && diag.status == invalid_status);
    cugeo_geometry_cudf_table_release(selected);
  }

  // The table owns the libcudf columns and its copy of source metadata.
  if (source != nullptr) cugeo_geometry_cudf_parquet_source_release(source);
  table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &table_info, &diag), diag);
  assert(table_info.row_count > 0);
  assert(read_column(view) == binary_values);
  cugeo_geometry_cudf_table_release(table);
}
