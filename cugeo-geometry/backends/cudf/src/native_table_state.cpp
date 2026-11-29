// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_table_state.hpp"
#include "arrow_table_import.hpp"
#include "logical_type_contract.hpp"
#include "provider_lifecycle.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "cuda_failure.hpp"
#include "table_records.hpp"

#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cudf/column/column.hpp>
#include <cudf/types.hpp>
#include <rmm/device_uvector.hpp>
#include <cugeo/geometry/cuda/api.hpp>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

std::atomic<std::uint64_t> quarantined_states{};
std::atomic<std::uint64_t> stream_retirement_errors{};
std::atomic<std::uint64_t> primary_context_errors{};

void increment(std::atomic<std::uint64_t>& value) noexcept {
  auto current = value.load(std::memory_order_relaxed);
  while (current != std::numeric_limits<std::uint64_t>::max() &&
         !value.compare_exchange_weak(current, current + 1,
                                      std::memory_order_relaxed)) {
  }
}

struct ColumnPlan final {
  ColumnPreflight const* source{};
  std::vector<std::uint8_t>* host_mask{};
  std::uint64_t mask_bytes{};
  std::uint64_t null_count{};
  DeviceValidationStatus* device_status{};
  std::size_t value_buffer{std::numeric_limits<std::size_t>::max()};
  std::size_t text_offsets_buffer{std::numeric_limits<std::size_t>::max()};
  std::size_t text_chars_buffer{std::numeric_limits<std::size_t>::max()};
  std::size_t mask_buffer{std::numeric_limits<std::size_t>::max()};
};

void require_success(cugeo_geometry_cudf_status status, char const* message) {
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, message);
}

std::uint64_t padded_mask_bytes(std::uint64_t rows) {
  auto bytes = checked_add(rows, 7, "validity mask extent") / 8;
  // A supplied mask is always represented by an owned, 64-byte-aligned block,
  // including a supplied validity descriptor for an empty column.
  auto const nonzero = std::max<std::uint64_t>(bytes, 1);
  auto const rounded = checked_add(nonzero, 63, "validity mask padding") / 64;
  return rounded * 64;
}

std::size_t type_alignment(ColumnPreflight const& column) {
  switch (column.logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return alignof(std::uint8_t);
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE: return alignof(std::int32_t);
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL: return decimal_value_bytes(column.decimal_precision);
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP: return alignof(std::int64_t);
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return alignof(double);
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC:
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY: return alignof(std::int32_t);
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "materialized column type");
  }
}

::cudf::data_type cudf_type(ColumnPreflight const& column) {
  switch (column.logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return ::cudf::data_type{::cudf::type_id::BOOL8};
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32: return ::cudf::data_type{::cudf::type_id::INT32};
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64: return ::cudf::data_type{::cudf::type_id::INT64};
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return ::cudf::data_type{::cudf::type_id::FLOAT64};
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE: return ::cudf::data_type{::cudf::type_id::TIMESTAMP_DAYS};
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      return ::cudf::data_type{decimal_type_id(column.decimal_precision),
                             -column.decimal_scale};
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      return ::cudf::data_type{
          column.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
              ? ::cudf::type_id::TIMESTAMP_MILLISECONDS
              : ::cudf::type_id::TIMESTAMP_MICROSECONDS};
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      return ::cudf::data_type{
          column.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
              ? ::cudf::type_id::DURATION_MILLISECONDS
              : ::cudf::type_id::DURATION_MICROSECONDS};
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC:
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY: return ::cudf::data_type{::cudf::type_id::STRING};
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "materialized column type");
  }
}

bool host_valid(ColumnPreflight const& column, std::uint64_t row) noexcept {
  if (column.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID) return true;
  auto const* input =
      reinterpret_cast<std::uint8_t const*>(column.validity.data_address);
  if (column.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW) {
    return input[row] != 0;
  }
  auto const bit = column.validity.bit_offset + row;
  return (input[bit / 8] & (std::uint8_t{1} << (bit % 8))) != 0;
}

bool valid_utf8(std::uint8_t const* data, std::size_t size) noexcept {
  std::size_t index{};
  while (index < size) {
    auto const first = data[index++];
    if (first <= 0x7f) continue;
    std::uint32_t codepoint{};
    std::size_t continuation{};
    std::uint32_t minimum{};
    if (first >= 0xc2 && first <= 0xdf) {
      codepoint = first & 0x1f; continuation = 1; minimum = 0x80;
    } else if (first >= 0xe0 && first <= 0xef) {
      codepoint = first & 0x0f; continuation = 2; minimum = 0x800;
    } else if (first >= 0xf0 && first <= 0xf4) {
      codepoint = first & 0x07; continuation = 3; minimum = 0x10000;
    } else {
      return false;
    }
    if (continuation > size - index) return false;
    for (std::size_t count = 0; count < continuation; ++count) {
      auto const byte = data[index++];
      if ((byte & 0xc0) != 0x80) return false;
      codepoint = (codepoint << 6) | (byte & 0x3f);
    }
    if (codepoint < minimum || codepoint > 0x10ffff ||
        (codepoint >= 0xd800 && codepoint <= 0xdfff)) return false;
  }
  return true;
}

template <typename Offset>
void validate_host_text(ColumnPreflight const& column, bool utf8) {
  if (column.text_offsets_address % alignof(Offset) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "unaligned text offsets");
  }
  auto const* offsets = reinterpret_cast<Offset const*>(
      column.text_offsets_address);
  auto const* chars = reinterpret_cast<std::uint8_t const*>(
      column.text_chars_address);
  if (offsets[0] < 0 ||
      static_cast<std::uint64_t>(offsets[0]) > column.text_chars_bytes) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "text initial offset");
  }
  Offset previous = offsets[0];
  for (std::uint64_t row = 0; row < column.row_count; ++row) {
    auto const next = offsets[row + 1];
    if (next < previous ||
        static_cast<std::uint64_t>(next) > column.text_chars_bytes) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "text offset bounds");
    }
    auto const length = static_cast<std::size_t>(next - previous);
    if (!host_valid(column, row)) {
      if (length != 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
                          "NULL text row must have an empty range");
      }
    } else if (utf8 && length != 0 && !valid_utf8(chars + previous, length)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "invalid UTF-8 text");
    }
    previous = next;
  }
}

std::uint32_t prepare_host_column(ColumnPlan& plan) {
  auto const& column = *plan.source;
  if (column.validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID) {
    plan.mask_bytes = padded_mask_bytes(column.row_count);
  }

  std::uint32_t error = kDeviceContentValid;
  for (std::uint64_t row = 0; row < column.row_count; ++row) {
    if (column.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW) {
      auto const byte = reinterpret_cast<std::uint8_t const*>(
          column.validity.data_address)[row];
      if (byte > 1) error = kDeviceContentInvalidValidity;
    }
    auto const valid = host_valid(column, row);
    if (!valid) {
      ++plan.null_count;
    }
  }

  if (column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) {
    auto const* values = reinterpret_cast<std::uint8_t const*>(
        column.values_address);
    for (std::uint64_t row = 0; row < column.row_count; ++row) {
      if (host_valid(column, row) && values[row] > 1) {
        error = std::max(error,
                         static_cast<std::uint32_t>(
                             kDeviceContentInvalidBoolean));
      }
    }
  }
  if (offsets_layout_type(column.logical_type)) {
    auto const utf8 = column.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
    if (column.text_offset_width == sizeof(std::int64_t)) {
      validate_host_text<std::int64_t>(column, utf8);
    } else {
      validate_host_text<std::int32_t>(column, utf8);
    }
  }
  return error;
}

void pack_host_mask(ColumnPlan& plan, NativeTableState& state) {
  if (plan.mask_bytes == 0) return;
  plan.host_mask = &state.stage_host_bytes(
      static_cast<std::size_t>(plan.mask_bytes));
  for (std::uint64_t row = 0; row < plan.source->row_count; ++row) {
    if (host_valid(*plan.source, row)) {
      (*plan.host_mask)[row / 8] |= std::uint8_t{1} << (row % 8);
    }
  }
}

std::uint32_t validate_device_column(ColumnPlan& plan,
                                     NativeTableState& state,
                                     NativeValidationStatusLease const& lease,
                                     ::cuda::stream_ref stream,
                                     TableMaterializationOps const& ops) {
  auto const& column = *plan.source;
  require_success(ops.clear_validation_status(lease.address(), lease.size_bytes(),
                                               stream),
                  "clear device validation status");
  DeviceContentRequest request{column.logical_type,
                               column.validity.encoding,
                               column.row_count,
                               column.validity.bit_offset,
                               column.values_address,
                               column.validity.data_address,
                               column.text_offsets_address,
                               column.text_chars_address,
                               column.text_chars_bytes,
                               column.text_offset_width};
  require_success(ops.launch_content_validation(request, lease.address(), stream),
                  "launch device content validation");
  plan.device_status = &state.stage_validation_status();
  require_success(ops.read_validation_status(lease.address(),
                                             plan.device_status, stream),
                  "read device validation status");
  require_success(ops.synchronize(stream), "synchronize content validation");
  auto const& status = *plan.device_status;
  if (status.reserved != 0 || status.null_count > column.row_count ||
      status.content_error > kDeviceContentInvalidUtf8) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "malformed device validation result");
  }
  plan.null_count = status.null_count;
  if (column.validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID) {
    plan.mask_bytes = padded_mask_bytes(column.row_count);
  }
  return status.content_error;
}

[[noreturn]] void throw_content_error(std::uint32_t error) {
  if (error == kDeviceContentInvalidValidity) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY, "invalid validity byte");
  }
  if (error == kDeviceContentInvalidTextOffsets) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "invalid device text offsets");
  }
  if (error == kDeviceContentInvalidTextNullRange) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
                      "NULL device text row has a nonempty range");
  }
  if (error == kDeviceContentInvalidUtf8) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "invalid device UTF-8 text");
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "invalid Boolean value");
}

}

NativeTableState::~NativeTableState() noexcept {
  table_view_.reset();
  fields_.clear();
  geometry_rejections_.clear();
  if (requires_stream_retirement_ || !buffers_.empty() || owned_table_ ||
      !owned_storage_.columns.empty() || !owned_storage_.buffers.empty() ||
      !owned_storage_.geometries.empty()) {
    try {
      auto scope = context_->primary_scope();
      if (ops_->synchronize(stream_) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        increment(stream_retirement_errors);
        quarantine_pending_work();
        return;
      }
      auto const had_buffers = !buffers_.empty();
      buffers_.clear();
      owned_table_.reset();
      owned_storage_.columns.clear();
      owned_storage_.buffers.clear();
      owned_storage_.geometries.clear();
      owned_input_reservation_.reset();
      if (had_buffers && ops_->synchronize(stream_) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        increment(stream_retirement_errors);
        quarantine_pending_work();
        return;
      }
      scope.finish();
    } catch (...) {
      // Calling a device deallocator without the retained primary context is
      // unsafe. Preserve the admission with the abandoned allocations so its
      // accounting, external owners, and provider geometry remain alive while
      // unretired stream work may still refer to them.
      quarantine_pending_work();
      increment(primary_context_errors);
    }
  }
}

namespace {

std::vector<std::uint64_t> read_geometry_facts(NativeContextState& native,
    std::span<SourceGeometry> geometries, bool count_nulls) {
  auto const missing = [](SourceGeometry const& geometry) {
    return geometry.needs_multipolygon_fact() && !geometry.nonempty_multipolygon().has_value();
  };
  auto const needed = [&](SourceGeometry const& geometry) {
    return geometry.info().rows != 0 && (count_nulls || missing(geometry));
  };
  auto const count = static_cast<std::size_t>(std::count_if(geometries.begin(), geometries.end(), needed));
  std::vector<std::uint64_t> nulls(count_nulls ? geometries.size() : 0);
  if (count != 0) {
    std::vector<std::int64_t> counts(count);
    auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
    auto const resource = native.input_resource();
    cugeo::geometry::cudf_interop::wait_on_unwind const drain{stream};
    rmm::device_uvector<std::int64_t> block(count, stream, resource);
    std::vector<ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease>> leases;
    leases.reserve(count);
    std::size_t word{};
    for (auto const& geometry : geometries) {
      auto const rows = static_cast<::cudf::size_type>(geometry.info().rows);
      if (!needed(geometry)) continue;
      auto* output = block.data() + word++;
      auto& lease = leases.emplace_back(sdk_device_lease(RetainedLeases{native.retained_leases().quarantine()}));
      if (missing(geometry)) {
        auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        view.geometry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
        lease.acquire([&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
          return cugeo_geometry_cuda_geometry_borrow_storage_device(geometry.geometry(), native.execution_stream(),
                                                       &view, out, diagnostic);
        }, "borrow mixed geometry storage");
        auto const& storage = view.geometry;
        if (storage.rows != geometry.info().rows || storage.states == nullptr || storage.families == nullptr)
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "mixed geometry row facts are missing");
        arrow_import::mixed_geometry_facts(storage.states, storage.families, rows, output, stream, resource);
      } else {
        auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
        lease.acquire([&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
          return cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry.geometry(), native.execution_stream(),
                                                         &view, out, diagnostic);
        }, "borrow source row states");
        if (view.length != geometry.info().rows)
          throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "source geometry row states");
        arrow_import::count_equal_bytes(view.states, rows, CUGEO_GEOMETRY_CUDA_NULL, output, stream, resource);
      }
    }
    require_cuda(cudaMemcpyAsync(counts.data(), block.data(), counts.size() * sizeof(std::int64_t),
                                 cudaMemcpyDeviceToHost, stream.get()), "read source geometry facts");
    require_cuda(cudaStreamSynchronize(stream.get()), "read source geometry facts");
    // Lease release waits on the borrowing stream, so all reads precede every release.
    for (auto& lease : leases) lease.release("release source geometry facts");
    word = 0;
    for (std::size_t i = 0; i < geometries.size(); ++i) {
      if (!needed(geometries[i])) continue;
      auto const value = counts[word++];
      if (missing(geometries[i])) geometries[i].seal_nonempty_multipolygon((value >> 32) != 0);
      if (count_nulls) nulls[i] = static_cast<std::uint32_t>(value);
    }
  }
  return nulls;
}

}  // namespace

void seal_source_geometry_facts(NativeContextState& native, std::span<SourceGeometry> geometries) {
  (void)read_geometry_facts(native, geometries, false);
}

std::vector<std::uint64_t> geometry_null_counts(NativeContextState& native,
                                               std::span<SourceGeometry> geometries,
                                               ::cudf::size_type rows) {
  for (auto const& geometry : geometries)
    if (geometry.info().rows != static_cast<std::uint64_t>(rows))
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "source geometry row states");
  return read_geometry_facts(native, geometries, true);
}

std::unique_ptr<NativeTableState> adopt_parquet_table(
    NativeContextState& context, std::unique_ptr<::cudf::table> table,
    SourceTableMetadata metadata, std::vector<NativeOrdinaryField> fields,
    std::vector<SourceGeometry> geometries) {
  if (table == nullptr || table->num_columns() < 0 || table->num_rows() < 0 ||
      static_cast<std::size_t>(table->num_columns()) != fields.size() ||
      fields.size() != metadata.columns.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet table adoption");
  }
  seal_source_geometry_facts(context, geometries);
  auto const bytes = static_cast<std::uint64_t>(table->alloc_size());
  std::optional<persistent_input_reservation> reservation;
  try {
    reservation.emplace(context.admit_input({bytes, {}}));
  } catch (memory_error const& error) {
    auto const status =
        error.code() == memory_error_code::resource_initialization_failed
          ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED : CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    throw StatusError(status, "Parquet input memory envelope");
  }
  auto const stream = ::cuda::stream_ref{
      reinterpret_cast<cudaStream_t>(context.execution_stream())};
  auto result = std::unique_ptr<NativeTableState>{
      new NativeTableState{context, stream}};
  result->owned_input_reservation_ =
      std::make_unique<persistent_input_reservation>(std::move(*reservation));
  result->owned_table_ = std::move(table);
  result->owned_storage_.geometries = std::move(geometries);
  result->fields_ = std::move(fields);
  result->source_metadata_.emplace(std::move(metadata));
  result->table_view_.emplace(result->owned_table_->view());
  result->evidence_ = {bytes, bytes, bytes, 0, result->fields_.size()};
  result->requires_stream_retirement_ = true;
  return result;
}

persistent_input_reservation admit_owned_input(NativeContextState& context, std::uint64_t bytes,
                                               char const* subject) {
  try {
    return context.admit_input({bytes, {}});
  } catch (memory_error const& error) {
    auto const status = error.code() == memory_error_code::resource_initialization_failed
                            ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
                            : CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    throw StatusError(status, std::string{subject} + " memory envelope");
  }
}

std::unique_ptr<NativeTableState> adopt_source_table(
    NativeContextState& context, ::cudf::size_type rows, SourceTableMetadata metadata,
    std::vector<NativeOrdinaryField> fields, SourceTableStorage storage) {
  if (rows < 0 || fields.size() != metadata.columns.size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "source table adoption");
  seal_source_geometry_facts(context, storage.geometries);
  std::optional<persistent_input_reservation> reservation;
  if (storage.owned_bytes != 0)
    reservation.emplace(admit_owned_input(context, storage.owned_bytes, "registered source"));
  auto const stream = ::cuda::stream_ref{
      reinterpret_cast<cudaStream_t>(context.execution_stream())};
  auto result = std::unique_ptr<NativeTableState>{
      new NativeTableState{context, stream}};
  if (reservation.has_value())
    result->owned_input_reservation_ =
        std::make_unique<persistent_input_reservation>(std::move(*reservation));
  auto const bytes = storage.owned_bytes;
  result->owned_storage_ = std::move(storage);
  result->fields_ = std::move(fields);
  result->source_metadata_.emplace(std::move(metadata));
  std::vector<::cudf::column_view> views;
  views.reserve(result->fields_.size());
  for (auto const& field : result->fields_) views.push_back(field.view);
  result->table_view_.emplace(views, rows);
  result->evidence_ = {bytes, bytes, bytes, 0, result->fields_.size()};
  result->requires_stream_retirement_ = bytes != 0;
  return result;
}

SourceGeometry const* NativeTableState::source_geometry(std::size_t ordinal) const noexcept {
  for (auto const& geometry : owned_storage_.geometries)
    if (geometry.ordinal() == ordinal) return &geometry;
  return nullptr;
}

std::uint64_t NativeTableState::release_parquet_column(std::size_t ordinal) {
  if (!owned_table_ || !source_metadata_ || !owned_input_reservation_ ||
      !table_view_ || ordinal >= fields_.size() ||
      ordinal >= source_metadata_->columns.size() ||
      ordinal >= static_cast<std::size_t>(table_view_->num_columns()) ||
      ordinal >= static_cast<std::size_t>(owned_table_->num_columns()))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "release Parquet table column");
  if (source_metadata_->columns[ordinal].source_type != CUGEO_GEOMETRY_CUDF_SOURCE_BINARY)
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                      "only Binary Parquet columns release their storage");
  auto& field = fields_[ordinal];
  if (field.decoded)
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "decoded geometry has no Parquet byte storage");
  if (field.storage_released)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "Parquet table column storage is already released");
  auto& column = owned_table_->get_column(static_cast<::cudf::size_type>(ordinal));
  auto const freed = static_cast<std::uint64_t>(column.alloc_size());
  if (freed > evidence_.owned_device_bytes ||
      freed > evidence_.charged_device_bytes ||
      freed > evidence_.owned_value_bytes ||
      freed > owned_input_reservation_->telemetry().owned_device_bytes)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet column byte evidence");

  // Everything that can fail happens first. The released column is replaced
  // in every view by an all-null EMPTY column of the same length, so no view
  // keeps a pointer into freed storage and the table stays rectangular.
  auto const rows = table_view_->num_rows();
  ::cudf::column_view const placeholder{::cudf::data_type{::cudf::type_id::EMPTY},
                                      rows, nullptr, nullptr, rows};
  std::vector<::cudf::column_view> columns(table_view_->begin(),
                                         table_view_->end());
  columns[ordinal] = placeholder;
  ::cudf::table_view rebuilt{columns};

  // Like destruction, free under the retained primary context once the
  // table's stream has retired every read of the column. The reservation
  // shrinks before the storage is freed: it is the last fallible step, so a
  // failure leaves the column and every record untouched. column::release()
  // leaves an empty shell in owned_table_, which is only destroyed from here
  // on.
  auto scope = context_->primary_scope();
  if (ops_->synchronize(stream_) != CUGEO_GEOMETRY_CUDF_SUCCESS)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "retire Parquet column reads before release");
  owned_input_reservation_->release_owned_bytes(freed);
  { auto const storage = column.release(); }
  table_view_.emplace(rebuilt);
  field.view = placeholder;
  field.values_allocation = {};
  field.validity_allocation = {};
  field.text_offsets_allocation = {};
  field.text_chars_allocation = {};
  field.storage_released = true;
  evidence_.owned_device_bytes -= freed;
  evidence_.charged_device_bytes -= freed;
  evidence_.owned_value_bytes -= freed;
  scope.finish();
  return freed;
}

void NativeTableState::quarantine_pending_work() noexcept {
  for (auto& buffer : buffers_) buffer.abandon();
  buffers_.clear();
  for (auto& staging : host_staging_) (void)staging.release();
  host_staging_.clear();
  for (auto& staging : validation_staging_) (void)staging.release();
  validation_staging_.clear();
  (void)owned_table_.release();
  for (auto& column : owned_storage_.columns) (void)column.release();
  owned_storage_.columns.clear();
  // A device_buffer frees on destruction; moving it into leaked storage
  // keeps in-flight work's memory allocated.
  if (!owned_storage_.buffers.empty())
    (void)new std::vector<rmm::device_buffer>(std::move(owned_storage_.buffers));
  owned_storage_.buffers.clear();
  for (auto& geometry : owned_storage_.geometries) geometry.abandon();
  owned_storage_.geometries.clear();
  (void)owned_input_reservation_.release();
  (void)admission_.release();
  context_->quarantine_pending_work();
  increment(quarantined_states);
  requires_stream_retirement_ = false;
}

std::vector<std::uint8_t>& NativeTableState::stage_host_bytes(
    std::size_t size) {
  auto staging = std::make_unique<std::vector<std::uint8_t>>(size, 0);
  auto& result = *staging;
  host_staging_.push_back(std::move(staging));
  return result;
}

DeviceValidationStatus& NativeTableState::stage_validation_status() {
  auto staging = std::make_unique<DeviceValidationStatus>();
  auto& result = *staging;
  validation_staging_.push_back(std::move(staging));
  return result;
}

NativeMaterializationRetirementTelemetry
native_materialization_retirement_telemetry() noexcept {
  return {quarantined_states.load(std::memory_order_relaxed),
          stream_retirement_errors.load(std::memory_order_relaxed),
          primary_context_errors.load(std::memory_order_relaxed)};
}

void reset_native_materialization_retirement_telemetry() noexcept {
  quarantined_states.store(0, std::memory_order_relaxed);
  stream_retirement_errors.store(0, std::memory_order_relaxed);
  primary_context_errors.store(0, std::memory_order_relaxed);
}

std::unique_ptr<NativeTableState> materialize_native_table(
    std::unique_ptr<NativeTableAdmission> prepared_admission,
    TableMaterializationOps const& ops) {
  if (!prepared_admission) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "prepared table admission");
  }
  auto& context = prepared_admission->context();
  auto const& preflight = prepared_admission->snapshot();
  auto const stream = ::cuda::stream_ref{
      reinterpret_cast<cudaStream_t>(context.execution_stream())};
  // This scope precedes every device-status, allocation, copy, kernel, view,
  // and rollback action. Because it is declared before result, exception
  // unwinding destroys materialized buffers while the context is still current.
  auto scope = context.primary_scope();
  auto result = std::unique_ptr<NativeTableState>(new NativeTableState{
      context, std::move(prepared_admission), ops, stream});
  std::vector<ColumnPlan> plans;
  plans.reserve(preflight.columns.size());
  for (auto const& column : preflight.columns) {
    // Numeric UTF8 is an exact result representation in ABI v3. Imported
    // Numeric remains closed until this boundary can validate the canonical
    // arbitrary-precision decimal grammar on both host and device storage.
    if (column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                        "imported Numeric canonical text is unsupported");
    }
    (void)cudf_type(column);
    ColumnPlan plan{};
    plan.source = &column;
    plans.push_back(std::move(plan));
  }
  // Declared after plans so it synchronizes before internal host-mask staging
  // is destroyed during exception unwinding.
  struct DirtyWorkGuard final {
    TableMaterializationOps const& ops;
    ::cuda::stream_ref stream;
    NativeTableState* state;
    bool active{};
    ~DirtyWorkGuard() noexcept {
      if (active && ops.synchronize(stream) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        increment(stream_retirement_errors);
        state->quarantine_pending_work();
      }
    }
  } dirty_work{ops, stream, result.get()};

  std::uint32_t content_error = kDeviceContentValid;
  for (auto& plan : plans) {
    if (plan.source->residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST) {
      content_error = std::max(content_error, prepare_host_column(plan));
    } else if (plan.source->validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID) {
      plan.mask_bytes = padded_mask_bytes(plan.source->row_count);
    }
  }
  if (std::any_of(plans.begin(), plans.end(), [](ColumnPlan const& plan) {
        return plan.source->residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA &&
               (offsets_layout_type(plan.source->logical_type) ||
                (plan.source->row_count != 0 &&
                 (plan.source->logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ||
                  plan.source->validity.encoding !=
                      CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID)));
      })) {
    auto validation = context.acquire_validation_status();
    DirtyWorkGuard validation_work{ops, stream, result.get()};
    for (auto& plan : plans) {
      if (plan.source->residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA &&
          (offsets_layout_type(plan.source->logical_type) ||
           (plan.source->row_count != 0 &&
            (plan.source->logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ||
             plan.source->validity.encoding !=
                 CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID)))) {
        validation_work.active = true;
        content_error = std::max(
            content_error,
            validate_device_column(plan, *result, validation, stream, ops));
        // validate_device_column performs the blocking D2H status read.
        validation_work.active = false;
      }
    }
    result->validation_staging_.clear();
  }
  if (content_error != kDeviceContentValid) throw_content_error(content_error);

  std::uint64_t owned_value_bytes{};
  std::uint64_t owned_validity_bytes{};
  for (auto const& plan : plans) {
    if (plan.source->residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST) {
      owned_value_bytes = checked_add(owned_value_bytes,
          checked_add(plan.source->values_bytes,
              checked_add(plan.source->text_offsets_bytes,
                          plan.source->text_chars_bytes,
                          "owned text total"),
              "owned column total"),
          "owned values total");
    }
    owned_validity_bytes = checked_add(owned_validity_bytes, plan.mask_bytes,
                                       "owned validity total");
  }
  for (auto const& geometry : preflight.geometries) {
    owned_validity_bytes = checked_add(owned_validity_bytes, geometry.rejected_bytes,
                                       "owned validity total");
  }
  auto const owned_bytes = checked_add(owned_value_bytes, owned_validity_bytes,
                                       "owned input total");
  result->admission_->finalize_input(owned_bytes);
  for (auto& plan : plans) {
    if (plan.source->residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST) {
      pack_host_mask(plan, *result);
    }
  }

  result->buffers_.reserve(plans.size() * 4);
  auto allocate = [&](std::uint64_t bytes, std::size_t alignment) {
    dirty_work.active = true;
    MaterializedBuffer buffer{};
    require_success(ops.allocate(bytes, alignment, stream,
                                 context.input_resource(), &buffer),
                    "allocate materialized input");
    // Pinned RMM's initial device_buffer constructor has capacity()==size().
    // Enforcing that invariant keeps the single pre-allocation reservation
    // equal to the actual RMM charge; any forward-port divergence fails before
    // a view can be published.
    if (buffer.owner == nullptr || buffer.size_bytes != bytes ||
        buffer.capacity_bytes < buffer.size_bytes ||
        buffer.capacity_bytes != bytes ||
        (bytes != 0 && buffer.data == nullptr)) {
      if (buffer.owner != nullptr) ops.destroy(&buffer, stream);
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "materialized allocation evidence");
    }
    result->buffers_.emplace_back(buffer, ops, stream);
    return result->buffers_.size() - 1;
  };

  for (auto& plan : plans) {
    auto const& column = *plan.source;
    if (column.residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST && column.values_bytes != 0) {
      plan.value_buffer = allocate(column.values_bytes,
                                   type_alignment(column));
      require_success(ops.copy_host_to_device(
                          result->buffers_[plan.value_buffer].value.data,
                          reinterpret_cast<void const*>(column.values_address),
                          column.values_bytes, stream),
                      "copy host column values");
    }
    if (column.residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST &&
        column.text_offsets_bytes != 0) {
      plan.text_offsets_buffer = allocate(column.text_offsets_bytes,
                                          column.text_offset_width);
      require_success(ops.copy_host_to_device(
                          result->buffers_[plan.text_offsets_buffer].value.data,
                          reinterpret_cast<void const*>(
                              column.text_offsets_address),
                          column.text_offsets_bytes, stream),
                      "copy host text offsets");
    }
    if (column.residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST &&
        column.text_chars_bytes != 0) {
      plan.text_chars_buffer = allocate(column.text_chars_bytes,
                                        alignof(std::uint8_t));
      require_success(ops.copy_host_to_device(
                          result->buffers_[plan.text_chars_buffer].value.data,
                          reinterpret_cast<void const*>(column.text_chars_address),
                          column.text_chars_bytes, stream),
                      "copy host text chars");
    }
    if (plan.mask_bytes != 0) {
      plan.mask_buffer = allocate(plan.mask_bytes, 64);
      auto* output = result->buffers_[plan.mask_buffer].value.data;
      if (column.residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST) {
        require_success(ops.copy_host_to_device(output, plan.host_mask->data(),
                                                plan.mask_bytes, stream),
                        "copy host validity mask");
      } else {
        require_success(ops.memset_device(output, 0, plan.mask_bytes, stream),
                        "initialize device validity mask");
        DeviceMaskPackRequest request{column.validity.encoding,
                                      0,
                                      column.row_count,
                                      column.validity.bit_offset,
                                      column.validity.data_address,
                                      reinterpret_cast<std::uintptr_t>(output)};
        require_success(ops.launch_mask_pack(request, stream),
                        "pack device validity mask");
      }
    }
  }
  // Each rejection mask is copied; every byte value is a mark
  // (cugeo_geometry_cudf_provider_geometry_sidecar_desc::rejected).
  std::vector<std::size_t> rejection_buffers(preflight.geometries.size(),
                                             std::numeric_limits<std::size_t>::max());
  for (std::size_t ordinal = 0; ordinal < preflight.geometries.size(); ++ordinal) {
    auto const& geometry = preflight.geometries[ordinal];
    if (geometry.rejected_bytes == 0) continue;
    rejection_buffers[ordinal] = allocate(geometry.rejected_bytes, alignof(std::uint8_t));
    require_success(ops.copy_device_to_device(
                        result->buffers_[rejection_buffers[ordinal]].value.data,
                        reinterpret_cast<void const*>(geometry.rejected_address),
                        geometry.rejected_bytes, stream),
                    "copy geometry rejection mask");
  }
  if (dirty_work.active) {
    // Publication is the point at which callers may reuse host source bytes;
    // it also makes owned mask contents immutable before views escape.
    require_success(ops.synchronize(stream), "synchronize input materialization");
    dirty_work.active = false;
  }
  result->host_staging_.clear();

  result->fields_.reserve(plans.size());
  std::vector<::cudf::column_view> views;
  views.reserve(plans.size());
  for (auto const& plan : plans) {
    auto const& column = *plan.source;
    void const* values = reinterpret_cast<void const*>(column.values_address);
    if (plan.value_buffer != std::numeric_limits<std::size_t>::max()) {
      values = result->buffers_[plan.value_buffer].value.data;
    }
    ::cudf::bitmask_type const* mask{};
    if (plan.mask_buffer != std::numeric_limits<std::size_t>::max()) {
      mask = static_cast<::cudf::bitmask_type const*>(
          result->buffers_[plan.mask_buffer].value.data);
    }
    auto const rows = static_cast<::cudf::size_type>(column.row_count);
    auto const nulls = static_cast<::cudf::size_type>(plan.null_count);
    ::cudf::column_view view;
    if (offsets_layout_type(column.logical_type)) {
      auto const* offsets = reinterpret_cast<void const*>(
          column.text_offsets_address);
      if (plan.text_offsets_buffer != std::numeric_limits<std::size_t>::max()) {
        offsets = result->buffers_[plan.text_offsets_buffer].value.data;
      }
      void const* chars = reinterpret_cast<void const*>(
          column.text_chars_address);
      if (plan.text_chars_buffer != std::numeric_limits<std::size_t>::max()) {
        chars = result->buffers_[plan.text_chars_buffer].value.data;
      }
      std::vector<::cudf::column_view> children;
      children.emplace_back(::cudf::data_type{column.text_offset_width == sizeof(std::int64_t)
                                                ? ::cudf::type_id::INT64
                                                : ::cudf::type_id::INT32},
                            static_cast<::cudf::size_type>(column.row_count + 1),
                            offsets, nullptr, 0);
      view = ::cudf::column_view{::cudf::data_type{::cudf::type_id::STRING}, rows,
                               chars, mask, nulls, 0, children};
    } else {
      view = ::cudf::column_view{cudf_type(column), rows, values,
                               mask, nulls, 0};
    }
    auto buffer_evidence = [&](std::size_t index) {
      NativeDeviceAllocationEvidence evidence{};
      if (index == std::numeric_limits<std::size_t>::max()) return evidence;
      auto const& buffer = result->buffers_[index].value;
      return NativeDeviceAllocationEvidence{
          reinterpret_cast<std::uintptr_t>(buffer.data), buffer.capacity_bytes,
          reinterpret_cast<std::uintptr_t>(buffer.owner)};
    };
    auto external_evidence = [&](std::uintptr_t pointer, std::uint64_t bytes) {
      NativeDeviceAllocationEvidence evidence{};
      if (bytes == 0) return evidence;
      for (auto const& allocation : result->admission_->external_allocations()) {
        if (pointer < allocation.allocation_base) continue;
        auto const offset = pointer - allocation.allocation_base;
        if (offset <= allocation.allocation_bytes &&
            bytes <= allocation.allocation_bytes - offset) {
          if (evidence.allocation_base != 0) {
            throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                              "ambiguous native allocation evidence");
          }
          evidence = {allocation.allocation_base, allocation.allocation_bytes,
                      allocation.owner_key};
        }
      }
      if (evidence.allocation_base == 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "missing native allocation evidence");
      }
      return evidence;
    };
    auto const values_allocation =
        plan.value_buffer != std::numeric_limits<std::size_t>::max()
            ? buffer_evidence(plan.value_buffer)
            : external_evidence(column.values_address, column.values_bytes);
    auto const offsets_allocation =
        plan.text_offsets_buffer != std::numeric_limits<std::size_t>::max()
            ? buffer_evidence(plan.text_offsets_buffer)
            : external_evidence(column.text_offsets_address,
                                column.text_offsets_bytes);
    auto const chars_allocation =
        plan.text_chars_buffer != std::numeric_limits<std::size_t>::max()
            ? buffer_evidence(plan.text_chars_buffer)
            : external_evidence(column.text_chars_address,
                                column.text_chars_bytes);
    auto const validity_allocation = buffer_evidence(plan.mask_buffer);
    views.push_back(view);
    result->fields_.push_back({column.field_id, column.logical_type,
                               column.nullable, plan.null_count, view,
                               values_allocation, validity_allocation,
                               offsets_allocation, chars_allocation});
  }
  result->table_view_.emplace(views, static_cast<::cudf::size_type>(preflight.row_count));
  result->geometry_rejections_.resize(preflight.geometries.size());
  for (std::size_t ordinal = 0; ordinal < preflight.geometries.size(); ++ordinal) {
    if (rejection_buffers[ordinal] == std::numeric_limits<std::size_t>::max()) continue;
    auto const& geometry = preflight.geometries[ordinal];
    auto const* text = reinterpret_cast<char const*>(preflight.text.data());
    result->geometry_rejections_[ordinal] = {
        ::cudf::column_view{::cudf::data_type{::cudf::type_id::UINT8},
                          static_cast<::cudf::size_type>(geometry.rejected_bytes),
                          result->buffers_[rejection_buffers[ordinal]].value.data, nullptr, 0},
        geometry.rejection_status,
        geometry.rejection_encoding,
        std::string(text + geometry.rejection_message.offset, geometry.rejection_message.size)};
  }
  std::uint64_t charged_bytes{};
  for (auto const& buffer : result->buffers_) {
    charged_bytes = checked_add(charged_bytes, buffer.value.capacity_bytes,
                                "charged input total");
  }
  if (charged_bytes != owned_bytes) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "reserved/charged input mismatch");
  }
  result->evidence_ = {owned_bytes, charged_bytes, owned_value_bytes,
                       owned_validity_bytes, plans.size()};
  // Future internal work may consume ordinary columns or geometry sidecars on
  // this stream. Every successfully admitted table therefore establishes a
  // conservative release-time stream retirement boundary.
  result->requires_stream_retirement_ = true;
  scope.finish();
  return result;
}

namespace {

void destroy_native_table_state(void* opaque) noexcept {
  delete static_cast<NativeTableState*>(opaque);
}

}

cugeo_geometry_cudf_table* copy_native_table(cugeo_geometry_cudf_context* context, TablePreflight const& preflight,
                               std::unique_ptr<NativeTableState> state) {
  return copy_table(context, preflight, context->memory_resource(), state.release(),
                    destroy_native_table_state);
}

}
