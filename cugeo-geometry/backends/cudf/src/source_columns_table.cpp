// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "source_columns_table.hpp"
#include "identity.hpp"
#include "logical_type_contract.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "parquet_column_view.hpp"
#include "table_records.hpp"

#include <rmm/error.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

namespace cugeo::geometry::cudf::detail {
TableTextIndex append_text(TablePreflight& result, std::string_view value) {
  auto const offset = result.text.size();
  result.text.insert(result.text.end(), value.begin(), value.end());
  return {offset, value.size()};
}

NativeDeviceAllocationEvidence evidence(void const* pointer,
                                        std::uint64_t bytes) noexcept {
  if (pointer == nullptr || bytes == 0) return {};
  auto const base = reinterpret_cast<std::uintptr_t>(pointer);
  return {base, bytes, base};
}
Unpublished<cugeo_geometry_cudf_table> source_columns_table(
    cugeo_geometry_cudf_context* context, NativeContextState& native, SourceTableMetadata selected,
    std::string_view input_id, std::string_view row_domain_name,
    std::vector<std::unique_ptr<::cudf::column>> columns, std::uint64_t rows,
    ::cuda::stream_ref stream) try {
  std::vector<NativeDeviceAllocationEvidence> chars_allocations(columns.size());
  for (std::size_t index = 0; index < columns.size(); ++index) {
    if (!selected.columns[index].nullable) {
      if (columns[index]->null_count() != 0)
        throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH, "nonnullable source column contains NULL");
      columns[index]->set_null_mask(rmm::device_buffer{}, 0);
    }
    auto& column = columns[index];
    if (column->type().id() == ::cudf::type_id::STRING) {
      auto const type = column->type();
      auto const size = column->size();
      auto const null_count = column->null_count();
      auto contents = column->release();
      chars_allocations[index] = evidence(contents.data->data(), contents.data->size());
      column = std::make_unique<::cudf::column>(
          type, size, std::move(*contents.data), std::move(*contents.null_mask),
          null_count, std::move(contents.children));
    }
  }
  auto table = std::make_unique<::cudf::table>(std::move(columns));
  if (rows == 0 && table->num_columns() != 0)
    table = attach_empty_text_offsets(std::move(table), stream,
                                      native.input_resource());
  selected.source_row_count = rows;
  TablePreflight preflight{std::pmr::get_default_resource()};
  preflight.row_count = rows;
  preflight.input_id = append_text(preflight, input_id);
  preflight.row_domain_name = append_text(preflight, row_domain_name);
  preflight.table_version = next_identity();
  preflight.table_owner = next_identity();
  preflight.row_domain_version = next_identity();
  preflight.row_domain_owner = next_identity();
  std::vector<NativeOrdinaryField> fields;
  for (std::size_t index = 0; index < selected.columns.size(); ++index) {
    auto const& meta = selected.columns[index];
    auto const view = table->view().column(static_cast<::cudf::size_type>(index));
    if (static_cast<std::uint64_t>(view.size()) != rows)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "source column row count");
    auto const field_id = static_cast<std::uint32_t>(index + 1);
    auto const mask_bytes =
        view.nullable() ? static_cast<std::uint64_t>(
                              ::cudf::bitmask_allocation_size_bytes(
                                  view.offset() + view.size()))
                        : 0;
    NativeOrdinaryField field{field_id, meta.logical_type, meta.nullable,
                              static_cast<std::uint64_t>(view.null_count()), view};
    auto const bytes = parquet_byte_layout(view, meta.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY);
    if (bytes.offsets != nullptr) {
      field.text_offsets_allocation = evidence(bytes.offsets, bytes.offsets_bytes);
      field.text_chars_allocation = view.type().id() == ::cudf::type_id::STRING
          ? chars_allocations[index] : evidence(bytes.chars, bytes.chars_bytes);
    } else if (::cudf::is_fixed_width(view.type())) {
      field.values_allocation = evidence(
          view.head(), static_cast<std::uint64_t>(view.size()) *
                           ::cudf::size_of(view.type()));
    }
    field.validity_allocation = evidence(view.null_mask(), mask_bytes);
    fields.push_back(field);

    ColumnPreflight record{};
    record.field_id = field_id;
    record.logical_type = meta.logical_type;
    record.decimal_precision = meta.decimal_precision;
    record.decimal_scale = meta.decimal_scale;
    record.time_unit = meta.time_unit;
    record.timestamp_adjusted_to_utc = meta.timestamp_adjusted_to_utc;
    record.type_digest = meta.type_digest;
    record.nullable = meta.nullable;
    record.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    record.layout = ordinary_layout(meta.logical_type);
    record.field_name = append_text(preflight, meta.name);
    record.row_count = rows;
    record.column_version = next_identity();
    record.column_owner = preflight.table_owner;
    preflight.field_index.emplace(field_id, TableFieldIndexEntry{false, index});
    preflight.columns.push_back(record);
  }
  auto native_table = adopt_parquet_table(native, std::move(table),
                                          std::move(selected), std::move(fields));
  return Unpublished<cugeo_geometry_cudf_table>{
      copy_native_table(context, preflight, std::move(native_table))};
}

catch (rmm::out_of_memory const&) { throw; }
catch (HostAllocationFailed const&) { throw; }
catch (std::bad_alloc const&) { throw HostAllocationFailed("source column publication host allocation failed"); }
}
