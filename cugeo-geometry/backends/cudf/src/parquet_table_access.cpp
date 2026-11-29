// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Accessors for tables produced by Parquet source reads: source-row copies, table
// and column info/metadata, CUDA column borrows and column storage release.

#include "parquet_source_internal.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "identity.hpp"
#include "logical_type_contract.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "parquet_column_view.hpp"
#include "parquet_decimal.hpp"
#include "parquet_bbox_prune.hpp"
#include "parquet_source_descriptor.hpp"
#include "process_identity.hpp"
#include "sha256.hpp"
#include "table_records.hpp"
#include "wkb_statistics.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/config_utils.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using cugeo::geometry::cudf::detail::SourceColumnMetadata;
using cugeo::geometry::cudf::detail::SourceTableMetadata;

namespace cugeo::geometry::cudf::detail {

using namespace parquet_source_internal;

cugeo_geometry_cudf_status runtime_table_copy_source_rows_host(
    cugeo_geometry_cudf_table* table, std::uint64_t* rows, std::uint64_t capacity,
    std::uint64_t* count, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!table || !count || table->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table source rows");
    auto* state = static_cast<NativeTableState*>(table->native_state());
    auto const* source = state ? state->source_metadata() : nullptr;
    if (source && source->row_range &&
        source->source_row_count == table->metadata().row_count) {
      *count = source->source_row_count;
      if (capacity < *count)
        throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "table source row capacity");
      std::iota(rows, rows + *count, source->first_source_row);
      return;
    }
    if (!source || !source->filtered ||
        source->source_rows.size() != table->metadata().row_count)
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "table has no filtered or range source row domain");
    *count = source->source_rows.size();
    if (capacity < *count)
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "table source row capacity");
    std::copy(source->source_rows.begin(), source->source_rows.end(), rows);
  });
}

cugeo_geometry_cudf_status runtime_table_get_info(
    cugeo_geometry_cudf_table* table, cugeo_geometry_cudf_table_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!table || !output || table->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table info");
    auto const& metadata = table->metadata();
    auto* state = static_cast<NativeTableState*>(table->native_state());
    output->row_count = metadata.row_count;
    output->column_count = metadata.columns.size() + metadata.geometries.size();
    output->metadata_count = state && state->source_metadata()
                               ? state->source_metadata()->key_values.size() : 0;
    output->owned_device_bytes = state ? state->evidence().owned_device_bytes : 0;
    output->table_version = metadata.table_version;
    output->table_owner = metadata.table_owner;
    output->row_domain_version = metadata.row_domain_version;
    output->row_domain_owner = metadata.row_domain_owner;
  });
}

cugeo_geometry_cudf_status runtime_table_get_column_info(
    cugeo_geometry_cudf_table* table, std::uint64_t ordinal,
    cugeo_geometry_cudf_table_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!table || !output || table->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table column info");
    auto* state = static_cast<NativeTableState*>(table->native_state());
    auto const* source = state ? state->source_metadata() : nullptr;
    if (!source || ordinal >= source->columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table source column");
    auto const& column = source->columns[ordinal];
    output->ordinal = ordinal;
    output->field_id = table->metadata().columns[ordinal].field_id;
    output->source_type = column.source_type;
    output->logical_type = column.logical_type;
    output->nullable = static_cast<std::uint32_t>(column.nullable);
    output->decimal_precision = column.decimal_precision;
    output->decimal_scale = column.decimal_scale;
    output->time_unit = column.time_unit;
    output->timestamp_adjusted_to_utc = column.timestamp_adjusted_to_utc;
    output->type_digest = column.type_digest;
    output->name = borrowed_bytes(column.name);
  });
}

cugeo_geometry_cudf_status runtime_table_get_metadata(
    cugeo_geometry_cudf_table* table, std::uint64_t ordinal,
    cugeo_geometry_cudf_table_metadata_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!table || !output || table->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table metadata");
    auto* state = static_cast<NativeTableState*>(table->native_state());
    auto const* source = state ? state->source_metadata() : nullptr;
    if (!source || ordinal >= source->key_values.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table source metadata");
    auto const& value = source->key_values[ordinal];
    output->ordinal = ordinal;
    output->source_index = value.source_index;
    output->key = borrowed_bytes(value.key);
    output->value = borrowed_bytes(value.value);
  });
}

cugeo_geometry_cudf_status runtime_table_borrow_column_cuda(
    cugeo_geometry_cudf_table* table, std::uint64_t ordinal, std::uint32_t view_flags,
    cugeo_geometry_cudf_table_cuda_column_view* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!table || !output || table->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "borrow table CUDA column");
    auto* state = static_cast<NativeTableState*>(table->native_state());
    auto const* source = state ? state->source_metadata() : nullptr;
    if (!source || ordinal >= source->columns.size() ||
        ordinal >= state->fields().size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "borrow source column");
    auto const& metadata = source->columns[ordinal];
    auto const& field = state->fields()[ordinal];
    if (field.unrepresented)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "table column has no native column representation");
    if (field.storage_released)
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "table column storage was released");
    if (field.decoded)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "a decoded GeoArrow column is read through cugeo_geometry_cudf_table_select_source_columns");
    auto const view = field.view;
    auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(
        table->context()->info().execution_stream)};
    auto const bytes = parquet_byte_span(
        view, metadata.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY, stream);
    // Int64 offsets reach only consumers that opted in, so a consumer written
    // for Int32 offsets fails closed (with nothing published) as it did before
    // the width was published.
    if (bytes.offsets != nullptr && bytes.offset_width != sizeof(std::int32_t) &&
        (view_flags & CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS) == 0)
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                        "column uses Int64 (large string/binary) offsets; "
                        "set CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS to borrow it");
    output->view_flags = view_flags;
    output->ordinal = ordinal;
    output->source_type = metadata.source_type;
    output->logical_type = metadata.logical_type;
    output->nullable = static_cast<std::uint32_t>(metadata.nullable);
    output->decimal_precision = metadata.decimal_precision;
    output->decimal_scale = metadata.decimal_scale;
    output->time_unit = metadata.time_unit;
    output->timestamp_adjusted_to_utc = metadata.timestamp_adjusted_to_utc;
    output->type_digest = metadata.type_digest;
    output->name = borrowed_bytes(metadata.name);
    output->row_count = view.size();
    if (bytes.offsets != nullptr) {
      // The ABI keeps the pointer typed int32 for layout stability; the
      // element width is explicit (8 for libcudf large string/binary).
      output->offsets = static_cast<std::int32_t const*>(bytes.offsets);
      output->offsets_bytes = bytes.offsets_bytes;
      output->offset_width = bytes.offset_width;
      output->chars = bytes.chars;
      output->chars_bytes = bytes.chars_bytes;
    } else {
      output->values = fixed_values(view);
      output->values_bytes = fixed_bytes(view);
    }
    output->validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
    output->validity.encoding = view.nullable()
                                  ? CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0
                                  : CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
    output->validity.data = view.null_mask();
    output->validity.byte_length = view.nullable()
      ? ::cudf::bitmask_allocation_size_bytes(view.offset() + view.size()) : 0;
    output->validity.bit_offset = view.nullable() ? view.offset() : 0;
    auto const& context = table->context()->info();
    output->cuda = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
    output->cuda.device_ordinal = context.device_ordinal;
    output->cuda.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM;
    output->cuda.cuda_context = context.cuda_context;
    output->cuda.producer_handle = context.execution_stream;
    output->cuda.context_identity = context.context_identity;
    output->cuda.producer_identity = context.context_identity;
  });
}

cugeo_geometry_cudf_status runtime_table_release_column_storage(
    cugeo_geometry_cudf_table* table, std::uint64_t ordinal, std::uint64_t* released_bytes,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (released_bytes) *released_bytes = 0;
    if (!table || !released_bytes || table->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "release table column storage");
    auto* state = static_cast<NativeTableState*>(table->native_state());
    if (!state || !state->source_metadata())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "only Parquet source tables release column storage");
    // The caller's handle must be the only reference: no retained handle,
    // alias owner, import or execution binding can still reach the column.
    if (!table->uniquely_referenced() || !table->retained_owners().empty())
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "table column storage is released only through the "
                        "table's only reference");
    *released_bytes = state->release_parquet_column(ordinal);
  });
}

}
