// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_arrow_export.hpp"

#include "api_boundary.hpp"
#include "arrow_schema_metadata.hpp"
#include "context_core.hpp"
#include "cuda_status.hpp"
#include "logical_type_contract.hpp"
#include "native_context_state.hpp"
#include "native_result_state.hpp"
#include "pinned_staging_router.hpp"
#include "process_identity.hpp"
#include "result_export_kernels.hpp"
#include "result_handle.hpp"
#include "zeroing_device_resource.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <new>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#ifndef CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED
#define CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED 0
#endif

namespace cugeo::geometry::cudf::detail {
namespace {

std::uint64_t const kArrowExportOriginPid = current_process_id();

bool zero_reserved(std::uint64_t const (&values)[4]) noexcept
{
  return std::all_of(std::begin(values), std::end(values),
                     [](auto value) { return value == 0; });
}

bool zero_reserved(std::int64_t const (&values)[3]) noexcept
{
  return std::all_of(std::begin(values), std::end(values),
                     [](auto value) { return value == 0; });
}

bool identity_equal(cugeo_geometry_cudf_identity left, cugeo_geometry_cudf_identity right) noexcept
{
  return left.hi == right.hi && left.lo == right.lo;
}

// The libcudf type the export view gives a result field, from which
// to_arrow_schema derives its Arrow type: Date as date32, Timestamp and
// Duration in their unit, Decimal as decimal64 or decimal128 at the
// width the export publishes (arrow_decimal_bytes), the offsets types as
// large strings and a GEOMETRY_GEOARROW Geometry as a childless struct
// placeholder whose Arrow child the export replaces with the column's
// GeoArrow array. This is the one place that chooses the Arrow type of each
// result type; with CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION it is the type of the
// column's storage, which every view but a widened Decimal aliases.
::cudf::data_type arrow_view_type(ArrowFieldMetadataSpec const& field)
{
  auto const unit = [&](::cudf::type_id milli, ::cudf::type_id micro) {
    if (field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) return milli;
    if (field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) return micro;
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow result time unit");
  };
  switch (field.logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return ::cudf::data_type{::cudf::type_id::BOOL8};
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32: return ::cudf::data_type{::cudf::type_id::INT32};
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64: return ::cudf::data_type{::cudf::type_id::INT64};
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return ::cudf::data_type{::cudf::type_id::FLOAT64};
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE: return ::cudf::data_type{::cudf::type_id::TIMESTAMP_DAYS};
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      return ::cudf::data_type{unit(::cudf::type_id::TIMESTAMP_MILLISECONDS,
                                  ::cudf::type_id::TIMESTAMP_MICROSECONDS)};
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      return ::cudf::data_type{unit(::cudf::type_id::DURATION_MILLISECONDS,
                                  ::cudf::type_id::DURATION_MICROSECONDS)};
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      return ::cudf::data_type{arrow_decimal_bytes(field) == 16 ? ::cudf::type_id::DECIMAL128
                                                              : ::cudf::type_id::DECIMAL64,
                             -field.decimal_scale};
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC:
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY: return ::cudf::data_type{::cudf::type_id::STRING};
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY:
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY:
      return ::cudf::data_type{field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW
                               ? ::cudf::type_id::STRUCT
                               : ::cudf::type_id::STRING};
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                        "Arrow result logical type");
  }
}

bool geoarrow_column(ResultColumnRecord const& record) noexcept
{
  return record.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW;
}

// The GeoArrow buffers of column `index`: present exactly for a
// GEOMETRY_GEOARROW column, of its type, rows and validity.
GeoArrowBuffers const* geoarrow_buffers(NativeArrowExportSource const& source,
                                        std::size_t index)
{
  auto const& record = source.columns[index];
  if (!geoarrow_column(record)) {
    if (!source.geoarrow.empty() && source.geoarrow[index].geometry_type != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow selected GeoArrow buffers");
    }
    return nullptr;
  }
  if (source.geoarrow.size() != source.columns.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow selected GeoArrow buffers");
  }
  auto const& buffers = source.geoarrow[index];
  if (buffers.geometry_type != record.geometry_type || buffers.rows != source.row_count ||
      reinterpret_cast<std::uintptr_t>(buffers.validity) != record.validity ||
      buffers.null_count > source.row_count ||
      (buffers.null_count != 0) != (buffers.validity != nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow selected GeoArrow column");
  }
  return &buffers;
}

// The view type of `field`'s storage: arrow_view_type with the Decimal at
// its stored width.
::cudf::data_type stored_view_type(ArrowFieldMetadataSpec field)
{
  field.decimal_width = CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION;
  return arrow_view_type(field);
}

// Whether a result column stored as `actual` holds the values of `field`:
// its storage view type, or the exact integer counts the result ABI stores
// Date (Int32 days), Timestamp and Duration (Int64 ticks) as.
bool stored_type_matches(ArrowFieldMetadataSpec const& field, ::cudf::data_type actual)
{
  if (actual == stored_view_type(field)) return true;
  switch (field.logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE: return actual.id() == ::cudf::type_id::INT32;
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION: return actual.id() == ::cudf::type_id::INT64;
    default: return false;
  }
}

std::uint64_t value_width(ResultColumnRecord const& record)
{
  auto const width = fixed_value_bytes(record.logical_type, record.decimal_precision);
  if (width == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, "Arrow result logical type");
  }
  return width;
}

// Whether the export publishes Decimal `field` wider than its storage.
bool widened_decimal(ArrowFieldMetadataSpec const& field)
{
  return field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
         arrow_decimal_bytes(field) != decimal_value_bytes(field.decimal_precision);
}

// The export's column types as a zero-row table, all that to_arrow_schema
// reads; a result's offsets columns carry Int64 offsets (authenticate).
::cudf::table_view arrow_type_view(NativeArrowExportSource const& source,
                                 std::vector<::cudf::column_view>& columns)
{
  columns.clear();
  columns.reserve(source.fields.size());
  for (auto const& field : source.fields) {
    auto const type = arrow_view_type(field);
    if (type.id() == ::cudf::type_id::STRING) {
      columns.emplace_back(
        type, 0, nullptr, nullptr, 0, 0,
        std::vector<::cudf::column_view>{
          ::cudf::column_view{::cudf::data_type{::cudf::type_id::INT64}, 0, nullptr, nullptr, 0}});
    } else {
      columns.emplace_back(type, 0, nullptr, nullptr, 0);
    }
  }
  return ::cudf::table_view{columns, 0};
}

// Views of the selected columns typed as the export publishes them
// (arrow_view_type): zero-copy, but for a nonempty widened Decimal, whose
// values are `widened[index]` under the column's validity.
::cudf::table_view arrow_view(NativeArrowExportSource const& source,
                            std::span<void const* const> widened,
                            std::vector<::cudf::column_view>& columns)
{
  columns.clear();
  columns.reserve(source.columns.size());
  for (std::size_t index = 0; index < source.columns.size(); ++index) {
    auto const column = source.selected->column(static_cast<::cudf::size_type>(index));
    auto const& field = source.fields[index];
    auto const type = arrow_view_type(field);
    auto const* values = column.head<void>();
    if (widened_decimal(field)) {
      if ((source.row_count != 0) != (widened[index] != nullptr)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow widened Decimal values");
      }
      values = widened[index];
    } else if (widened[index] != nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow widened Decimal values");
    }
    if (column.type() == type) {
      columns.push_back(column);
    } else {
      columns.emplace_back(type, column.size(), values, column.null_mask(),
                           column.null_count());
    }
  }
  return ::cudf::table_view{columns, source.selected->num_rows()};
}

bool output_ranges_overlap(ArrowSchema const* schema,
                           ArrowDeviceArray const* array) noexcept
{
  auto const schema_begin = reinterpret_cast<std::uintptr_t>(schema);
  auto const array_begin = reinterpret_cast<std::uintptr_t>(array);
  if (schema_begin > std::numeric_limits<std::uintptr_t>::max() -
                       sizeof(ArrowSchema) ||
      array_begin > std::numeric_limits<std::uintptr_t>::max() -
                      sizeof(ArrowDeviceArray)) {
    return true;
  }
  auto const schema_end = schema_begin + sizeof(ArrowSchema);
  auto const array_end = array_begin + sizeof(ArrowDeviceArray);
  return schema_begin < array_end && array_begin < schema_end;
}

void authenticate(NativeArrowExportSource const& source)
{
  if (source.selected == nullptr || source.common.view == nullptr ||
      source.columns.size() != source.fields.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow export source");
  }
  auto const& selected = *source.selected;
  if (selected.num_rows() < 0 || selected.num_columns() < 0 ||
      static_cast<std::uint64_t>(selected.num_rows()) != source.row_count ||
      static_cast<std::size_t>(selected.num_columns()) != source.columns.size() ||
      source.common.view->row_count != source.row_count ||
      source.common.view->column_count != source.columns.size() ||
      source.common.view->struct_size != sizeof(cugeo_geometry_cudf_table_view) ||
      source.common.view->shape != CUGEO_GEOMETRY_CUDF_SHAPE_RELATION ||
      source.common.view->reserved0 != 0 ||
      !zero_reserved(source.common.view->reserved) ||
      (source.columns.empty() ? source.common.view->columns != nullptr
                              : source.common.view->columns == nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow selected table extent");
  }
  for (std::size_t index = 0; index < source.columns.size(); ++index) {
    auto const column = selected.column(static_cast<::cudf::size_type>(index));
    auto const& record = source.columns[index];
    auto const& field = source.fields[index];
    auto const& public_column = source.common.view->columns[index];
    if (!result_layout_admitted(record.logical_type, record.layout) ||
        public_column.layout != record.layout ||
        public_column.geometry_type != record.geometry_type) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow selected column layout");
    }
    auto const* geoarrow = geoarrow_buffers(source, index);
    if (geoarrow != nullptr) {
      // The libcudf placeholder: a childless struct of the rows, no buffer.
      if (column.type().id() != ::cudf::type_id::STRUCT || column.num_children() != 0 ||
          column.head<void>() != nullptr || column.null_mask() != nullptr ||
          column.null_count() != 0 || column.offset() != 0 || column.size() < 0 ||
          static_cast<std::uint64_t>(column.size()) != source.row_count ||
          record.text_offsets != 0 || record.text_offsets_bytes != 0 ||
          record.text_chars != 0 || record.text_chars_bytes != 0 ||
          public_column.values != nullptr || public_column.values_bytes != 0 ||
          public_column.text_offsets != nullptr || public_column.text_offsets_bytes != 0 ||
          public_column.text_chars != nullptr || public_column.text_chars_bytes != 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow selected GeoArrow placeholder");
      }
    } else if (result_offsets_type(record.logical_type, record.layout)) {
      if (source.row_count >=
          std::numeric_limits<std::uint64_t>::max() / sizeof(std::int64_t)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow offsets extent");
      }
      auto const offsets_bytes = (source.row_count + 1) * sizeof(std::int64_t);
      if (column.type().id() != ::cudf::type_id::STRING || column.num_children() != 1 ||
          column.child(0).type().id() != ::cudf::type_id::INT64 ||
          column.child(0).offset() != 0 ||
          static_cast<std::uint64_t>(column.child(0).size()) != source.row_count + 1 ||
          reinterpret_cast<std::uintptr_t>(column.child(0).head<void>()) !=
            record.text_offsets ||
          reinterpret_cast<std::uintptr_t>(column.head<void>()) != record.text_chars ||
          record.text_offsets_bytes != offsets_bytes ||
          ((record.text_chars_bytes == 0) != (record.text_chars == 0)) ||
          record.values != 0 || record.values_bytes != 0 ||
          public_column.values != nullptr || public_column.values_bytes != 0 ||
          public_column.text_offsets !=
            reinterpret_cast<std::int64_t const*>(record.text_offsets) ||
          public_column.text_offsets_bytes != record.text_offsets_bytes ||
          public_column.text_chars !=
            reinterpret_cast<std::uint8_t const*>(record.text_chars) ||
          public_column.text_chars_bytes != record.text_chars_bytes) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow selected offsets column");
      }
    } else {
      auto const width = value_width(record);
      if (source.row_count > std::numeric_limits<std::uint64_t>::max() / width) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow values extent");
      }
      auto const values_bytes = source.row_count * width;
      if (column.num_children() != 0 || !stored_type_matches(field, column.type()) ||
          reinterpret_cast<std::uintptr_t>(column.head<void>()) != record.values ||
          record.values_bytes != values_bytes ||
          ((values_bytes == 0) != (record.values == 0)) ||
          record.text_offsets != 0 || record.text_offsets_bytes != 0 ||
          record.text_chars != 0 || record.text_chars_bytes != 0 ||
          public_column.values != reinterpret_cast<void const*>(record.values) ||
          public_column.values_bytes != record.values_bytes ||
          public_column.text_offsets != nullptr || public_column.text_offsets_bytes != 0 ||
          public_column.text_chars != nullptr || public_column.text_chars_bytes != 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow selected fixed-width column");
      }
    }
    auto const validity_bytes = source.row_count / 8u +
      (source.row_count % 8u == 0 ? 0u : 1u);
    auto const has_validity = record.validity != 0;
    // A GeoArrow column's validity is its buffers' (checked above), not the
    // placeholder's.
    auto const mask = geoarrow != nullptr ? geoarrow->validity
                                          : static_cast<void const*>(column.null_mask());
    auto const nulls = geoarrow != nullptr ? static_cast<std::int64_t>(geoarrow->null_count)
                                           : static_cast<std::int64_t>(column.null_count());
    if (column.offset() != 0 || column.size() < 0 ||
        static_cast<std::uint64_t>(column.size()) != record.row_count ||
        record.row_count != source.row_count ||
        reinterpret_cast<std::uintptr_t>(mask) != record.validity ||
        nulls < -1 ||
        (nulls == -1 && !has_validity) ||
        (nulls >= 0 &&
         static_cast<std::uint64_t>(nulls) > source.row_count) ||
        (has_validity ?
           (record.nullable != 1 ||
            record.validity_encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0 ||
            record.validity_bytes != validity_bytes) :
           (record.validity_encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID ||
            record.validity_bytes != 0 || nulls != 0)) ||
        public_column.field_id != record.field_id ||
        public_column.struct_size != sizeof(cugeo_geometry_cudf_column_view) ||
        public_column.logical_type != record.logical_type ||
        public_column.nullable != record.nullable ||
        !zero_reserved(public_column.reserved) ||
        public_column.field_name.size != field.name.size() ||
        (field.name.size() != 0 &&
         (public_column.field_name.data == nullptr ||
          !std::equal(field.name.begin(), field.name.end(),
                      public_column.field_name.data))) ||
        public_column.row_count != record.row_count ||
        public_column.validity.struct_size != sizeof(cugeo_geometry_cudf_validity_desc) ||
        public_column.validity.encoding != record.validity_encoding ||
        public_column.validity.reserved0 != 0 ||
        public_column.validity.data != reinterpret_cast<void const*>(record.validity) ||
        public_column.validity.byte_length != record.validity_bytes ||
        public_column.validity.bit_offset != 0 ||
        !zero_reserved(public_column.validity.reserved) ||
        !identity_equal(public_column.column_owner, record.column_owner) ||
        !identity_equal(public_column.column_version, record.column_version) ||
        field.field_id != record.field_id ||
        field.logical_type != record.logical_type ||
        field.nullable != record.nullable || field.layout != record.layout ||
        field.decimal_precision != record.decimal_precision ||
        field.decimal_scale != record.decimal_scale ||
        field.time_unit != record.time_unit ||
        field.timestamp_adjusted_to_utc != record.timestamp_adjusted_to_utc ||
        field.geometry_type != record.geometry_type || field.srid != record.srid ||
        !identity_equal(field.column_owner, record.column_owner) ||
        !identity_equal(field.column_version, record.column_version)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "Arrow selected column authentication");
    }
  }
}

// `widened` holds each widened Decimal's values (arrow_view), the buffer
// its child aliases in place of the result's.
void validate_device_root(NativeArrowExportSource const& source,
                          std::span<void const* const> widened,
                          ArrowDeviceArray const& device)
{
  auto const& root = device.array;
  if (root.release == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root release");
  }
  if (device.device_type != ARROW_DEVICE_CUDA) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root type");
  }
  if (device.device_id != source.common.device_ordinal) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root ordinal");
  }
  if (device.sync_event == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root synchronization");
  }
  if (!zero_reserved(device.reserved)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root reserved");
  }
  if (root.length < 0 ||
      static_cast<std::uint64_t>(root.length) != source.row_count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root length");
  }
  if (root.null_count != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root null count");
  }
  if (root.offset != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root offset");
  }
  if (root.n_buffers != 1 || root.buffers == nullptr ||
      root.buffers[0] != nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root buffers");
  }
  if (root.n_children < 0 ||
      static_cast<std::size_t>(root.n_children) != source.columns.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root children count");
  }
  if (root.dictionary != nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root dictionary");
  }
  if (source.columns.empty() ? root.children != nullptr : root.children == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device root children pointer");
  }
  for (std::size_t index = 0; index < source.columns.size(); ++index) {
    auto const* child = root.children[index];
    auto const& record = source.columns[index];
    auto const selected = source.selected->column(
      static_cast<::cudf::size_type>(index));
    if (geoarrow_column(record)) {
      if (child == nullptr || child->length < 0 ||
          static_cast<std::uint64_t>(child->length) != source.row_count ||
          child->null_count != 0 || child->offset != 0 || child->n_buffers != 1 ||
          child->buffers == nullptr || child->buffers[0] != nullptr ||
          child->n_children != 0 || child->dictionary != nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device GeoArrow placeholder");
      }
      continue;
    }
    auto const offsets = result_offsets_type(record.logical_type, record.layout);
    if (child == nullptr || child->length < 0 ||
        static_cast<std::uint64_t>(child->length) != source.row_count ||
        child->null_count != selected.null_count() || child->offset != 0 ||
        child->n_buffers != (offsets ? 3 : 2) || child->buffers == nullptr ||
        child->buffers[0] != reinterpret_cast<void const*>(record.validity) ||
        child->n_children != 0 || child->children != nullptr ||
        child->dictionary != nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow device child shape");
    }
    if (offsets) {
      // libcudf gives a zero-row strings column an owned one-element offsets
      // buffer and no chars buffer; otherwise both buffers alias the result.
      if (source.row_count == 0
            ? child->buffers[1] == nullptr || child->buffers[2] != nullptr
            : child->buffers[1] != reinterpret_cast<void const*>(record.text_offsets) ||
                child->buffers[2] != reinterpret_cast<void const*>(record.text_chars)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow offsets alias");
      }
    } else if (record.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) {
      if ((source.row_count == 0) != (child->buffers[1] == nullptr)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow BOOL values buffer");
      }
    } else if (child->buffers[1] != (widened[index] != nullptr
                                       ? widened[index]
                                       : reinterpret_cast<void const*>(record.values))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow values alias");
    }
  }
}

CUresult enter(CUcontext value) noexcept { return cuCtxPushCurrent(value); }
CUresult leave(CUcontext* value) noexcept { return cuCtxPopCurrent(value); }
CUresult stream_context(CUstream stream, CUcontext* value) noexcept
{
  return cuStreamGetCtx(stream, value);
}
CUresult wait_event(CUstream stream, CUevent event) noexcept
{
  return cuStreamWaitEvent(stream, event, 0);
}
CUresult create_event(CUevent* value) noexcept
{
  return cuEventCreate(value, CU_EVENT_DISABLE_TIMING);
}
CUresult record_event(CUevent event, CUstream stream) noexcept
{
  return cuEventRecord(event, stream);
}
CUresult sync_stream(CUstream stream) noexcept { return cuStreamSynchronize(stream); }
CUresult sync_event(CUevent event) noexcept { return cuEventSynchronize(event); }
CUresult exchange_capture_mode(CUstreamCaptureMode* mode) noexcept
{
  return cuThreadExchangeStreamCaptureMode(mode);
}
CUresult stream_capturing(CUstream stream, CUstreamCaptureStatus* status) noexcept
{
  return cuStreamIsCapturing(stream, status);
}
CUresult destroy_event(CUevent event) noexcept { return cuEventDestroy(event); }

bool quarantined(void* value) noexcept
{
  return value == nullptr ||
    static_cast<NativeContextState*>(value)->pending_work_quarantined();
}
void quarantine(void* value) noexcept
{
  if (value != nullptr) {
    static_cast<NativeContextState*>(value)->quarantine_pending_work();
  }
}

// The export's admitted device memory, the host allocator of the result's
// context (null: none), whose pinned staging the conversion uses, and the
// widened Decimal values the export owns, freed before the admission.
struct RealReservation final {
  RealReservation(std::unique_ptr<export_reservation> selected, HostAllocator* host_allocator)
      : value(std::move(selected)), zeroing(value->resource()), host(host_allocator) {}

  std::unique_ptr<export_reservation> value;
  ZeroingDeviceResource zeroing;
  HostAllocator* host;
  std::vector<rmm::device_buffer> widened;
};

cugeo_geometry_cudf_status admit(void* value, std::uint64_t bytes, void** output) noexcept
{
  if (value == nullptr || output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  *output = nullptr;
  try {
    auto& state = *static_cast<NativeResultState*>(value);
    auto admitted = state.admit_export(bytes);
    auto const* context = static_cast<NativeContextState const*>(state.native_context());
    auto reservation = std::make_unique<RealReservation>(
      std::move(admitted), context != nullptr ? context->host_memory() : nullptr);
    *output = reservation.release();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
}

cugeo_geometry_cudf_status to_device(void* value, ::cudf::table_view const& table,
                       ::cuda::stream_ref stream,
                       NativeArrowDeviceRoot* output) noexcept
{
  if (value == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  try {
    auto& reservation = *static_cast<RealReservation*>(value);
    HostStagingBinding const staging{reservation.host};
    return real_native_arrow_interop_ops().to_device(
      table, stream, rmm::device_async_resource_ref{reservation.zeroing}, output);
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
}

cugeo_geometry_cudf_status widen_decimal(void* value, ::cudf::column_view const& column,
                           ::cuda::stream_ref stream, void const** output) noexcept
{
  if (value == nullptr || output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  *output = nullptr;
  try {
    auto& reservation = *static_cast<RealReservation*>(value);
    if (column.type().id() != ::cudf::type_id::DECIMAL64 || column.offset() != 0 ||
        column.size() <= 0) {
      return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
    }
    auto const rows = static_cast<std::uint64_t>(column.size());
    reservation.widened.reserve(reservation.widened.size() + 1);
    rmm::device_buffer buffer{rows * 16u, stream,
                              rmm::device_async_resource_ref{reservation.zeroing}};
    auto const status = launch_decimal128_widen(
      rows, reinterpret_cast<CUdeviceptr>(column.head<void>()),
      reinterpret_cast<CUdeviceptr>(column.null_mask()),
      reinterpret_cast<CUdeviceptr>(buffer.data()),
      reinterpret_cast<CUstream>(stream.get()));
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
    *output = buffer.data();
    reservation.widened.push_back(std::move(buffer));
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
}

cugeo_geometry_cudf_status release_reservation(void* value) noexcept
{
  if (value == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  auto owner = std::unique_ptr<RealReservation>(
    static_cast<RealReservation*>(value));
  try {
    owner->widened.clear();
    owner->value->release();
    owner->value.reset();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (...) {
    (void)owner.release();
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
}

// Stock libcudf already places other temporaries on the RMM current device
// resource, so BOOL export's valid-count scalar is admitted there too.
constexpr NativeArrowExportOps kRealOps{
  CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED != 0 ||
    CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING == 0,
  quarantined, stream_context, wait_event, enter, leave, create_event,
  record_event, sync_stream, destroy_event, admit, to_device,
  release_reservation, {}, quarantine, sync_event, exchange_capture_mode,
  stream_capturing, widen_decimal};

struct ArrowClosure;

// One child of the published array. The published child carries
// child_release and this hold; the producer's child is kept here and
// released with the export's device storage, so a child the consumer moves
// out of the root keeps that storage until it is released itself.
// A GeoArrow column's published child is its own GeoArrow array (`geoarrow`,
// whose nodes alias the result's buffers) in place of libcudf's placeholder,
// which `inner` keeps.
struct ArrowChildHold final {
  ArrowClosure* closure{};
  ArrowArray* slot{};
  ArrowArray inner{};
  ArrowArray geoarrow{};
  std::atomic<bool> claimed{false};
};

// One export's shared state, freed by the last of its parties: the schema
// root and, in a device export, the device side (the array root and every
// child moved out of it). The holder of `result_owner` is the device side of
// a device export, which releases it with the export's device storage, so
// the schema root of a device export owns only its host type metadata; in a
// schema-only export it is the schema root.
struct ArrowClosure final {
  ArrowClosure(std::pmr::memory_resource* selected_resource,
               std::span<ArrowFieldMetadataSpec const> fields,
               bool device_export = true)
      : resource(selected_resource), parties(device_export ? 2 : 1),
        device_export(device_export), metadata(selected_resource, fields),
        children(device_export ? fields.size() : 0, selected_resource) {}

  std::pmr::memory_resource* resource{};
  std::atomic<std::uint32_t> parties{2};
  bool device_export{};
  // A failed schema release left the schema's host storage, which the
  // closure holds, in an unknown state: the closure is never freed.
  bool schema_leaked{};
  // The array root and every published child not yet released.
  std::atomic<std::uint32_t> device_parties{1};
  std::atomic<bool> quarantined{false};
  std::uint64_t creator_pid{};
  NativeArrowExportOps ops{};
  void* native_context{};
  CUcontext context{};
  CUstream execution_stream{};
  CUstream consumer_stream{};
  CUevent consumer_retirement{};
  CUevent allocation_retirement{};
  void* reservation{};
  void* result_owner{};
  void (*release_owner)(void*) noexcept{};
  NativeArrowSchemaRoot schema_root{};
  NativeArrowDeviceRoot device_root{};
  ArrowSchemaMetadataPatch metadata;
  std::atomic<bool> schema_claimed{false};
  std::atomic<bool> device_claimed{false};
  std::pmr::vector<ArrowChildHold> children;
};

// Holds the calling thread in relaxed stream-capture mode. An export and
// its releases synchronize streams and events no capture includes; in the
// default global mode that fails and invalidates any global-mode capture in
// the process, in relaxed mode it neither fails nor touches the capture. The
// exchange function is copied because a release may free the closure.
class RelaxedCapture final {
 public:
  explicit RelaxedCapture(CUresult (*exchange)(CUstreamCaptureMode*) noexcept) noexcept
      : exchange_(exchange),
        exchanged_(exchange_ != nullptr && exchange_(&mode_) == CUDA_SUCCESS) {}
  RelaxedCapture(RelaxedCapture const&) = delete;
  RelaxedCapture& operator=(RelaxedCapture const&) = delete;
  ~RelaxedCapture()
  {
    if (exchanged_) (void)exchange_(&mode_);
  }

 private:
  CUresult (*exchange_)(CUstreamCaptureMode*) noexcept;
  CUstreamCaptureMode mode_{CU_STREAM_CAPTURE_MODE_RELAXED};
  bool exchanged_;
};

void abandon(ArrowClosure* closure) noexcept
{
  closure->quarantined.store(true, std::memory_order_release);
  if (closure->ops.quarantine != nullptr) {
    closure->ops.quarantine(closure->native_context);
  }
}

void destroy_clean(ArrowClosure* closure) noexcept
{
  auto* resource = closure->resource;
  auto* owner = closure->result_owner;
  auto release = closure->release_owner;
  std::pmr::polymorphic_allocator<ArrowClosure> allocator{resource};
  allocator.delete_object(closure);
  if (owner != nullptr) release(owner);
}

void drop_party(ArrowClosure* closure) noexcept
{
  if (closure->parties.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
  if (closure->quarantined.load(std::memory_order_acquire) || closure->schema_leaked) return;
  destroy_clean(closure);
}

// Pops the closure's context: CUGEO_GEOMETRY_CUDF_SUCCESS when it was current, the class of
// a failed pop, or CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE when another context was current.
cugeo_geometry_cudf_status exact_pop(ArrowClosure* closure) noexcept
{
  CUcontext popped{};
  if (auto const left = closure->ops.leave_context(&popped); left != CUDA_SUCCESS) {
    return cuda_status_class(left);
  }
  return popped == closure->context ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}

bool release_schema_root(ArrowClosure* closure) noexcept
{
  try {
    closure->metadata.restore();
    if (closure->schema_root.value == nullptr) return true;
    return closure->ops.interop.release_schema != nullptr &&
           closure->ops.interop.release_schema(&closure->schema_root) ==
             CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (...) {
    return false;
  }
}

std::pmr::vector<NativeArrowColumnSchema> schema_columns(
    std::span<ArrowFieldMetadataSpec const> fields,
    std::pmr::memory_resource* resource)
{
  std::pmr::vector<NativeArrowColumnSchema> columns(resource);
  columns.reserve(fields.size());
  for (auto const& field : fields) {
    columns.push_back(
      {std::string_view{reinterpret_cast<char const*>(field.name.data()), field.name.size()},
       field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL ? field.decimal_precision : 0,
       field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP &&
         field.timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE});
  }
  return columns;
}

cugeo_geometry_cudf_status build_schema(ArrowClosure* closure, ::cudf::table_view const& view,
                          std::span<NativeArrowColumnSchema const> columns)
{
  auto const status = closure->ops.interop.to_schema(view, columns,
                                                    &closure->schema_root);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
  if (closure->schema_root.value == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow schema conversion root");
  }
  closure->metadata.validate_and_capture(*closure->schema_root.value);
  if (!closure->metadata.commit()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow schema metadata commit");
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

NativeArrowExportSource result_source(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_arrow_decimal_width decimal_width,
    std::pmr::vector<ArrowFieldMetadataSpec>& fields)
{
  auto const& state = result->state();
  auto const& records = state.records();
  auto const& info = result->context()->info();
  fields.reserve(records.columns().size());
  for (auto const& column : records.columns()) {
    fields.push_back({column.field_id, column.logical_type, column.nullable,
                      records.text(column.name), column.column_owner,
                      column.column_version, column.layout, column.decimal_precision,
                      column.decimal_scale, column.time_unit,
                      column.timestamp_adjusted_to_utc, column.geometry_type,
                      column.srid, decimal_width, column.geometry_crs_state});
  }
  return {{
    result->creator_pid(), info.device_ordinal, info.cuda_context,
    info.context_identity,
    reinterpret_cast<CUstream>(state.execution_stream().get()),
    state.completion_event(), &state.public_view(), result,
    [](void* value) noexcept { static_cast<cugeo_geometry_cudf_result*>(value)->retain(); },
    [](void* value) noexcept { static_cast<cugeo_geometry_cudf_result*>(value)->release(); },
    const_cast<NativeResultState*>(&state), state.native_context(),
    result->resource_for_destroy()}, &state.selected_table_view(),
    records.info().row_count, records.columns(), fields, state.geoarrow_buffers()};
}

void schema_release(ArrowSchema* output) noexcept
{
  if (output == nullptr || output->private_data == nullptr) return;
  auto* closure = static_cast<ArrowClosure*>(output->private_data);
  output->release = nullptr;
  output->private_data = nullptr;
  if (closure->creator_pid != current_process_id()) return;
  if (closure->schema_claimed.exchange(true, std::memory_order_acq_rel)) return;
  RelaxedCapture const relaxed{closure->ops.exchange_capture_mode};
  if (closure->quarantined.load(std::memory_order_acquire)) {
    drop_party(closure);
    return;
  }
  if (!release_schema_root(closure)) {
    // A device export's schema root holds neither the result nor its
    // context, which the device side may already have released.
    if (closure->device_export) {
      closure->schema_leaked = true;
    } else {
      abandon(closure);
    }
  }
  drop_party(closure);
}

// Waits for the reads a bound consumer enqueued on its stream. Runs once,
// at the array root's release, while the consumer must keep that stream live.
bool retire_consumer(ArrowClosure* closure) noexcept
{
  if (closure->consumer_retirement == nullptr) return true;
  if (closure->ops.event_record(closure->consumer_retirement,
                                closure->consumer_stream) != CUDA_SUCCESS ||
      closure->ops.stream_synchronize(closure->consumer_stream) != CUDA_SUCCESS ||
      closure->ops.event_destroy(closure->consumer_retirement) != CUDA_SUCCESS) {
    return false;
  }
  closure->consumer_retirement = nullptr;
  return true;
}

// A bound root released before a moved child retires the consumer stream at
// the root's release, so the child's release, which may come after the
// consumer destroyed that stream, never names it.
void retire_consumer_early(ArrowClosure* closure) noexcept
{
  RelaxedCapture const relaxed{closure->ops.exchange_capture_mode};
  if (closure->quarantined.load(std::memory_order_acquire)) return;
  if (closure->ops.enter_context(closure->context) != CUDA_SUCCESS) {
    abandon(closure);
    return;
  }
  if (!retire_consumer(closure)) {
    (void)exact_pop(closure);
    abandon(closure);
    return;
  }
  if (exact_pop(closure) != CUGEO_GEOMETRY_CUDF_SUCCESS) abandon(closure);
}

// Frees the export's device storage, then releases the result its buffers
// view, once the root and every child the consumer moved out of it are
// released.
void retire_device(ArrowClosure* closure) noexcept
{
  RelaxedCapture const relaxed{closure->ops.exchange_capture_mode};
  if (closure->quarantined.load(std::memory_order_acquire)) {
    drop_party(closure);
    return;
  }

  bool entered = false;
  bool leave_attempted = false;
  auto fail = [&]() noexcept {
    if (entered && !leave_attempted) {
      leave_attempted = true;
      (void)exact_pop(closure);
    }
    abandon(closure);
  };
  try {
    if (closure->ops.enter_context(closure->context) != CUDA_SUCCESS) {
      fail();
      drop_party(closure);
      return;
    }
    entered = true;
    if (closure->consumer_stream == nullptr) {
      // Unbound: the consumer's reads completed before it released the
      // array; the conversion that wrote the buffers ends at sync_event.
      auto const converted =
        *static_cast<CUevent const*>(closure->device_root.value->sync_event);
      if (closure->ops.event_synchronize(converted) != CUDA_SUCCESS) {
        fail(); drop_party(closure); return;
      }
    } else if (!retire_consumer(closure)) {
      fail(); drop_party(closure); return;
    }
    for (auto& hold : closure->children) {
      if (hold.geoarrow.release != nullptr) hold.geoarrow.release(&hold.geoarrow);
      if (hold.inner.release != nullptr) hold.inner.release(&hold.inner);
    }
    if (closure->ops.interop.release_device == nullptr ||
        closure->ops.interop.release_device(&closure->device_root) !=
          CUGEO_GEOMETRY_CUDF_SUCCESS) {
      fail(); drop_party(closure); return;
    }
    if (closure->ops.event_record(closure->allocation_retirement,
                                  closure->execution_stream) != CUDA_SUCCESS) {
      fail(); drop_party(closure); return;
    }
    if (closure->ops.stream_synchronize(closure->execution_stream) != CUDA_SUCCESS) {
      fail(); drop_party(closure); return;
    }
    if (closure->ops.event_destroy(closure->allocation_retirement) != CUDA_SUCCESS) {
      fail(); drop_party(closure); return;
    }
    closure->allocation_retirement = nullptr;
    if (closure->ops.release_reservation(closure->reservation) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      fail(); drop_party(closure); return;
    }
    closure->reservation = nullptr;
    leave_attempted = true;
    if (exact_pop(closure) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      abandon(closure); drop_party(closure); return;
    }
    entered = false;
    closure->release_owner(std::exchange(closure->result_owner, nullptr));
  } catch (...) {
    fail();
  }
  drop_party(closure);
}

void drop_device_party(ArrowClosure* closure) noexcept
{
  if (closure->device_parties.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    retire_device(closure);
  }
}

void child_release(ArrowArray* output) noexcept
{
  if (output == nullptr || output->private_data == nullptr) return;
  auto* hold = static_cast<ArrowChildHold*>(output->private_data);
  output->release = nullptr;
  output->private_data = nullptr;
  if (hold->closure->creator_pid != current_process_id()) return;
  if (hold->claimed.exchange(true, std::memory_order_acq_rel)) return;
  drop_device_party(hold->closure);
}

void device_release(ArrowArray* output) noexcept
{
  if (output == nullptr || output->private_data == nullptr) return;
  auto* closure = static_cast<ArrowClosure*>(output->private_data);
  output->release = nullptr;
  output->private_data = nullptr;
  if (closure->creator_pid != current_process_id()) return;
  if (closure->device_claimed.exchange(true, std::memory_order_acq_rel)) return;
  // A child still in the root is released with it through its own callback,
  // which a consumer may have wrapped; the consumer marked a moved-out
  // child's slot released, and that child holds its own party.
  for (auto& hold : closure->children) {
    if (hold.slot->release != nullptr) hold.slot->release(hold.slot);
  }
  // Parties only decrease: more than the root's own means a moved child is
  // live, and its release must not need the consumer stream.
  if (closure->consumer_stream != nullptr &&
      closure->device_parties.load(std::memory_order_acquire) > 1) {
    retire_consumer_early(closure);
  }
  drop_device_party(closure);
}

// Gives each published child its own release and a party in the export,
// keeping the producer's child to release with the device storage.
void publish_children(ArrowClosure* closure) noexcept
{
  auto& root = closure->device_root.value->array;
  for (std::size_t index = 0; index < closure->children.size(); ++index) {
    auto& hold = closure->children[index];
    auto* slot = root.children[index];
    hold.closure = closure;
    hold.slot = slot;
    hold.inner = *slot;
    if (hold.geoarrow.release != nullptr) *slot = hold.geoarrow;
    slot->release = child_release;
    slot->private_data = &hold;
  }
  closure->device_parties.store(
    static_cast<std::uint32_t>(closure->children.size()) + 1,
    std::memory_order_relaxed);
}

bool cleanup_before_device(ArrowClosure* closure, bool entered) noexcept
{
  auto uncertain = [&]() noexcept {
    if (entered) (void)exact_pop(closure);
    abandon(closure);
    return false;
  };
  if (closure->consumer_retirement != nullptr) {
    if (closure->ops.event_destroy(closure->consumer_retirement) == CUDA_SUCCESS) {
      closure->consumer_retirement = nullptr;
    } else {
      return uncertain();
    }
  }
  if (closure->allocation_retirement != nullptr) {
    if (closure->ops.event_destroy(closure->allocation_retirement) == CUDA_SUCCESS) {
      closure->allocation_retirement = nullptr;
    } else {
      return uncertain();
    }
  }
  if (closure->reservation != nullptr) {
    if (closure->ops.release_reservation(closure->reservation) == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      closure->reservation = nullptr;
    } else {
      return uncertain();
    }
  }
  if (entered && exact_pop(closure) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    abandon(closure);
    return false;
  }
  if (!release_schema_root(closure)) {
    abandon(closure);
    return false;
  }
  destroy_clean(closure);
  return true;
}

bool cleanup_after_device(ArrowClosure* closure) noexcept
{
  for (auto& hold : closure->children) {
    if (hold.geoarrow.release != nullptr) hold.geoarrow.release(&hold.geoarrow);
  }
  bool clean = true;
  bool pop_attempted = false;
  if (closure->device_root.value == nullptr ||
      closure->ops.interop.release_device == nullptr ||
      closure->ops.interop.release_device(&closure->device_root) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    clean = false;
  }
  if (clean && closure->ops.event_record(closure->allocation_retirement,
                                         closure->execution_stream) != CUDA_SUCCESS) {
    clean = false;
  }
  if (clean && closure->ops.stream_synchronize(closure->execution_stream) !=
                 CUDA_SUCCESS) {
    clean = false;
  }
  if (clean && closure->ops.event_destroy(closure->allocation_retirement) ==
                 CUDA_SUCCESS) {
    closure->allocation_retirement = nullptr;
  } else if (clean) {
    clean = false;
  }
  if (clean && closure->consumer_retirement != nullptr) {
    if (closure->ops.event_destroy(closure->consumer_retirement) == CUDA_SUCCESS) {
      closure->consumer_retirement = nullptr;
    } else {
      clean = false;
    }
  }
  if (clean && closure->ops.release_reservation(closure->reservation) ==
                 CUGEO_GEOMETRY_CUDF_SUCCESS) {
    closure->reservation = nullptr;
  } else if (clean) {
    clean = false;
  }
  if (clean) {
    pop_attempted = true;
  }
  if (clean && exact_pop(closure) == CUGEO_GEOMETRY_CUDF_SUCCESS) {
    if (!release_schema_root(closure)) clean = false;
  } else if (clean) {
    clean = false;
  }
  if (!clean) {
    if (!pop_attempted) (void)exact_pop(closure);
    abandon(closure);
    return false;
  }
  destroy_clean(closure);
  return true;
}

}

NativeArrowExportOps const& real_native_arrow_export_ops() noexcept
{
  static NativeArrowExportOps ops = [] {
    auto value = kRealOps;
    value.interop = real_native_arrow_interop_ops();
    return value;
  }();
  return ops;
}

cugeo_geometry_cudf_status export_result_arrow_schema(
  cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_arrow_decimal_width decimal_width, ArrowSchema* schema,
  NativeArrowExportOps const& ops, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept
{
  if (schema != nullptr) schema->release = nullptr;
  return boundary(diagnostic, [&] {
    if (result == nullptr || schema == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow schema argument");
    }
    if (current_process_id() != kArrowExportOriginPid ||
        result->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow result process");
    }
    std::pmr::vector<ArrowFieldMetadataSpec> fields(result->resource_for_destroy());
    auto const source = result_source(result, decimal_width, fields);
    auto const status = export_result_arrow_schema_source(source, schema, ops, diagnostic);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      throw StatusError(status, diagnostic == nullptr ? "Arrow schema export" : diagnostic->message);
    }
  });
}

cugeo_geometry_cudf_status export_result_arrow_schema_source(
  NativeArrowExportSource const& source, ArrowSchema* schema,
  NativeArrowExportOps const& ops, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept
{
  if (schema != nullptr) schema->release = nullptr;
  return boundary(diagnostic, [&] {
    if (schema == nullptr || source.common.owner == nullptr ||
        source.common.retain_owner == nullptr || source.common.release_owner == nullptr ||
        source.common.object_resource == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow schema source argument");
    }
    if (source.common.creator_pid != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow result process");
    }
    if (ops.interop.to_schema == nullptr || ops.interop.release_schema == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow schema operations");
    }
    authenticate(source);
    auto const columns = schema_columns(source.fields, source.common.object_resource);
    std::vector<::cudf::column_view> type_columns;
    auto const types = arrow_type_view(source, type_columns);
    std::pmr::polymorphic_allocator<ArrowClosure> allocator{
      source.common.object_resource};
    auto* closure = allocator.new_object<ArrowClosure>(
      source.common.object_resource, source.fields, false);
    closure->creator_pid = source.common.creator_pid;
    closure->ops = ops;
    closure->native_context = source.common.native_context;
    closure->result_owner = source.common.owner;
    closure->release_owner = source.common.release_owner;
    source.common.retain_owner(source.common.owner);
    try {
      auto const status = build_schema(closure, types, columns);
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        throw StatusError(status, "Arrow schema conversion");
      }
      if (ops.is_quarantined != nullptr &&
          ops.is_quarantined(source.common.native_context)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow export quarantined context");
      }
    } catch (...) {
      if (!release_schema_root(closure)) abandon(closure);
      else destroy_clean(closure);
      throw;
    }
    *schema = *closure->schema_root.value;
    schema->private_data = closure;
    schema->release = schema_release;
  });
}

cugeo_geometry_cudf_status export_result_arrow_device(
  cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_cuda_consumer const* consumer,
  cugeo_geometry_cudf_arrow_decimal_width decimal_width, ArrowSchema* schema, ArrowDeviceArray* array,
  NativeArrowExportOps const& ops, char const** detail) noexcept
{
  if (detail != nullptr) *detail = "export Arrow Device result";
  auto fail = [detail](cugeo_geometry_cudf_status status, char const* message) noexcept {
    if (detail != nullptr) *detail = message;
    return status;
  };
  if (schema != nullptr) schema->release = nullptr;
  if (array != nullptr) array->array.release = nullptr;
  if (result == nullptr || schema == nullptr || array == nullptr) {
    return fail(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow export argument");
  }
  if (current_process_id() != kArrowExportOriginPid) {
    return fail(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow export process");
  }
  if (output_ranges_overlap(schema, array)) {
    return fail(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "overlapping Arrow outputs");
  }
  if (consumer != nullptr && (consumer->struct_size != sizeof(*consumer))) {
    return fail(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow consumer ABI");
  }
  if (consumer != nullptr &&
      (consumer->reserved0 != 0 || !zero_reserved(consumer->reserved))) {
    return fail(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Arrow consumer reserved");
  }
  try {
    std::pmr::vector<ArrowFieldMetadataSpec> fields(
      result->resource_for_destroy());
    auto const source = result_source(result, decimal_width, fields);
    return export_result_arrow_device_source(source, consumer, schema, array,
                                             ops, detail);
  } catch (std::bad_alloc const& error) {
    return fail(allocation_failure_status(error),
                allocation_failure_message(error, "Arrow export construction allocation"));
  } catch (...) {
    return fail(unexpected_exception_status(), "Arrow export construction");
  }
}

cugeo_geometry_cudf_status export_result_arrow_device_source(
  NativeArrowExportSource const& source,
  cugeo_geometry_cudf_cuda_consumer const* consumer, ArrowSchema* schema,
  ArrowDeviceArray* array, NativeArrowExportOps const& ops,
  char const** detail) noexcept
{
  if (detail != nullptr) *detail = "export Arrow Device result";
  auto fail = [detail](cugeo_geometry_cudf_status status, char const* message) noexcept {
    if (detail != nullptr) *detail = message;
    return status;
  };
  if (schema != nullptr) schema->release = nullptr;
  if (array != nullptr) array->array.release = nullptr;
  if (schema == nullptr || array == nullptr ||
      source.common.owner == nullptr || source.common.retain_owner == nullptr ||
      source.common.release_owner == nullptr ||
      source.common.object_resource == nullptr) {
    return fail(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow export source argument");
  }
  try {
    if (source.common.creator_pid != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow result process");
    }
    if (output_ranges_overlap(schema, array)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "overlapping Arrow outputs");
    }
    CUstream consumer_stream{};
    if (consumer != nullptr) {
      if (consumer->struct_size != sizeof(*consumer)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow consumer ABI");
      }
      if (consumer->reserved0 != 0 || !zero_reserved(consumer->reserved)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Arrow consumer reserved");
      }
      if (consumer->device_ordinal != source.common.device_ordinal) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, "Arrow consumer device");
      }
      if (!identity_equal(consumer->context_identity,
                          source.common.context_identity) ||
          consumer->cuda_context != source.common.cuda_context ||
          consumer->cuda_context == 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow consumer context");
      }
      consumer_stream = reinterpret_cast<CUstream>(consumer->consumer_stream);
      if (consumer_stream == nullptr || consumer_stream == CU_STREAM_PER_THREAD) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow consumer stream");
      }
    }
    if (ops.event_synchronize == nullptr || ops.exchange_capture_mode == nullptr ||
        ops.stream_is_capturing == nullptr || ops.is_quarantined == nullptr || ops.stream_get_context == nullptr ||
        ops.stream_wait_event == nullptr || ops.enter_context == nullptr ||
        ops.leave_context == nullptr || ops.event_create == nullptr ||
        ops.event_record == nullptr || ops.stream_synchronize == nullptr ||
        ops.event_destroy == nullptr || ops.admit == nullptr ||
        ops.to_device == nullptr || ops.release_reservation == nullptr ||
        ops.interop.to_schema == nullptr || ops.interop.release_schema == nullptr ||
        ops.interop.release_device == nullptr || ops.quarantine == nullptr ||
        ops.widen_decimal == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow export operations");
    }
    RelaxedCapture const relaxed{ops.exchange_capture_mode};
    authenticate(source);

    auto const schemas = schema_columns(source.fields, source.common.object_resource);
    bool has_nonempty_bool = false;
    for (auto const& field : source.fields) {
      has_nonempty_bool = has_nonempty_bool ||
        (field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN && source.row_count != 0);
    }
    auto const bytes = arrow_device_export_bytes(source.row_count, source.fields);
    if (has_nonempty_bool && !ops.bool_export_admitted) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,
                        "Arrow BOOL resource patch is not trusted");
    }
    std::vector<::cudf::column_view> type_columns;
    auto const types = arrow_type_view(source, type_columns);
    std::vector<void const*> widened(source.columns.size());
    std::vector<::cudf::column_view> view_columns;
    std::pmr::polymorphic_allocator<ArrowClosure> allocator{
      source.common.object_resource};
    auto* closure = allocator.new_object<ArrowClosure>(
      source.common.object_resource, source.fields);
    closure->creator_pid = source.common.creator_pid;
    closure->ops = ops;
    closure->native_context = source.common.native_context;
    closure->context = reinterpret_cast<CUcontext>(source.common.cuda_context);
    closure->execution_stream = source.common.execution_stream;
    closure->consumer_stream = consumer_stream;
    closure->result_owner = source.common.owner;
    closure->release_owner = source.common.release_owner;
    source.common.retain_owner(source.common.owner);

    cugeo_geometry_cudf_status status{};
    char const* schema_failure = "Arrow schema conversion";
    try {
      status = build_schema(closure, types, schemas);
    } catch (StatusError const& error) {
      if (!release_schema_root(closure)) abandon(closure);
      else destroy_clean(closure);
      return fail(error.status(), error.what());
    } catch (std::bad_alloc const& error) {
      status = allocation_failure_status(error);
      schema_failure = allocation_failure_message(error, "Arrow schema allocation");
    } catch (...) {
      status = unexpected_exception_status();
      schema_failure = "Arrow schema conversion internal exception";
    }
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      if (!release_schema_root(closure)) abandon(closure);
      else destroy_clean(closure);
      return fail(status, schema_failure);
    }

    if (ops.is_quarantined(source.common.native_context)) {
      if (!release_schema_root(closure)) abandon(closure);
      else destroy_clean(closure);
      return fail(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow export quarantined context");
    }
    if (consumer_stream != nullptr) {
      // With the result's context current, CU_STREAM_LEGACY names that
      // context's legacy default stream whatever the calling thread had current.
      if (auto const entered = ops.enter_context(closure->context); entered != CUDA_SUCCESS) {
        if (!release_schema_root(closure)) abandon(closure);
        else destroy_clean(closure);
        return fail(cuda_status_class(entered, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH),
                    "Arrow export context entry");
      }
      CUcontext stream_owner{};
      status = cuda_status_class(ops.stream_get_context(consumer_stream, &stream_owner),
                                 CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
      if (status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
          reinterpret_cast<std::uintptr_t>(stream_owner) != source.common.cuda_context) {
        status = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
      }
      char const* refusal = "Arrow consumer stream context";
      // Waiting on the export's event from a capturing stream fails and
      // invalidates that capture, and the release could not synchronize it.
      CUstreamCaptureStatus capture{CU_STREAM_CAPTURE_STATUS_NONE};
      if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        refusal = "Arrow consumer stream is capturing";
        status = cuda_status_class(ops.stream_is_capturing(consumer_stream, &capture),
                                   CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
        if (status == CUGEO_GEOMETRY_CUDF_SUCCESS && capture != CU_STREAM_CAPTURE_STATUS_NONE) {
          status = CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
        }
      }
      if (auto const popped = exact_pop(closure); popped != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        abandon(closure);
        return fail(popped, "Arrow export context restoration");
      }
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        if (!release_schema_root(closure)) abandon(closure);
        else destroy_clean(closure);
        return fail(status, refusal);
      }
    }

    status = ops.admit(source.common.admission_state, bytes,
                       &closure->reservation);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      if (closure->reservation != nullptr || !release_schema_root(closure)) {
        abandon(closure);
      } else {
        destroy_clean(closure);
      }
      return fail(status, "Arrow export memory admission");
    }
    if (auto const entered = ops.enter_context(closure->context); entered != CUDA_SUCCESS) {
      (void)cleanup_before_device(closure, false);
      return fail(cuda_status_class(entered, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH),
                  "Arrow export context entry");
    }
    bool entered = true;
    if (consumer_stream != nullptr) {
      if (auto const created = ops.event_create(&closure->consumer_retirement);
          created != CUDA_SUCCESS) {
        (void)cleanup_before_device(closure, entered);
        return fail(cuda_status_class(created), "Arrow consumer retirement event");
      }
    }
    if (auto const created = ops.event_create(&closure->allocation_retirement);
        created != CUDA_SUCCESS) {
      (void)cleanup_before_device(closure, entered);
      return fail(cuda_status_class(created), "Arrow allocation retirement event");
    }

    auto const stream =
      ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(closure->execution_stream)};
    char const* stage = "Arrow Decimal widening";
    for (std::size_t index = 0; index < source.columns.size() && status == CUGEO_GEOMETRY_CUDF_SUCCESS;
         ++index) {
      if (source.row_count == 0 || !widened_decimal(source.fields[index])) continue;
      status = ops.widen_decimal(closure->reservation,
                                 source.selected->column(static_cast<::cudf::size_type>(index)),
                                 stream, &widened[index]);
    }
    ::cudf::table_view view;
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      try {
        view = arrow_view(source, widened, view_columns);
      } catch (StatusError const& error) {
        status = error.status();
      } catch (std::bad_alloc const& error) {
        status = allocation_failure_status(error);
      } catch (...) {
        status = unexpected_exception_status();
      }
    }
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      stage = "libcudf Arrow Device conversion";
      status = ops.to_device(closure->reservation, view, stream, &closure->device_root);
    }
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      if (closure->device_root.value == nullptr) {
        if (ops.event_record(closure->allocation_retirement,
                             closure->execution_stream) != CUDA_SUCCESS ||
            ops.stream_synchronize(closure->execution_stream) != CUDA_SUCCESS) {
          (void)exact_pop(closure);
          abandon(closure);
        } else {
          (void)cleanup_before_device(closure, entered);
        }
      } else {
        (void)cleanup_after_device(closure);
      }
      return fail(status, stage);
    }
    try {
      validate_device_root(source, widened, *closure->device_root.value);
      for (std::size_t index = 0; index < source.columns.size(); ++index) {
        if (auto const* buffers = geoarrow_buffers(source, index)) {
          closure->children[index].geoarrow =
            make_geoarrow_array(*buffers, source.common.owner, source.common.retain_owner,
                                source.common.release_owner);
        }
      }
    } catch (StatusError const& error) {
      (void)cleanup_after_device(closure);
      return fail(error.status(), error.what());
    } catch (std::bad_alloc const& error) {
      (void)cleanup_after_device(closure);
      return fail(allocation_failure_status(error),
                  allocation_failure_message(error, "Arrow GeoArrow array allocation"));
    } catch (...) {
      (void)cleanup_after_device(closure);
      return fail(unexpected_exception_status(), "Arrow GeoArrow array internal exception");
    }

    auto const stable_event =
      *static_cast<CUevent const*>(closure->device_root.value->sync_event);
    if (stable_event == nullptr) {
      (void)cleanup_after_device(closure);
      return fail(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow Device synchronization event");
    }
    if (consumer_stream != nullptr) {
      if (auto const waited = ops.stream_wait_event(consumer_stream, stable_event);
          waited != CUDA_SUCCESS) {
        (void)exact_pop(closure);
        abandon(closure);
        return fail(cuda_status_class(waited), "Arrow consumer event wait");
      }
    }
    if (auto const popped = exact_pop(closure); popped != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      abandon(closure);
      return fail(popped, "Arrow export context restoration");
    }
    entered = false;
    (void)entered;

    *schema = *closure->schema_root.value;
    schema->private_data = closure;
    schema->release = schema_release;
    publish_children(closure);
    *array = *closure->device_root.value;
    array->array.private_data = closure;
    array->array.release = device_release;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return fail(error.status(), error.what());
  } catch (std::bad_alloc const& error) {
    return fail(allocation_failure_status(error),
                allocation_failure_message(error, "Arrow export allocation"));
  } catch (...) {
    return fail(unexpected_exception_status(), "Arrow export internal exception");
  }
}

}
