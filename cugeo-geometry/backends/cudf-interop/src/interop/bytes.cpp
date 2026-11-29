// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: byte spans of STRING and binary LIST columns, validity bitmap
// extents and the zero offsets of zero-row text columns.
// Does not own: the meaning of the bytes, device resources or SDK calls.
#include <cugeo/geometry/cudf_interop/interop/bytes.hpp>
#include <cudf/column/column.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <rmm/device_buffer.hpp>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf_interop {
namespace {
bool offset_width(::cudf::column_view offsets, uint32_t* width) {
  switch (offsets.type().id()) {
    case ::cudf::type_id::INT32: *width = sizeof(int32_t); return true;
    case ::cudf::type_id::INT64: *width = sizeof(int64_t); return true;
    default: return false;
  }
}
const void* offsets_at(::cudf::column_view offsets, ::cudf::size_type row, uint32_t width) {
  return static_cast<const uint8_t*>(offsets_origin(offsets)) + uint64_t(row) * width;
}
cugeo_geometry_cuda_status device_error(cudaError_t error, cugeo_geometry_cuda_diagnostic* diagnostic) {
  diagnostic->status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  std::snprintf(diagnostic->message, sizeof(diagnostic->message), "%s", cudaGetErrorString(error));
  return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
}
} // namespace

const void* offsets_origin(::cudf::column_view offsets) noexcept {
  const uint64_t width = offsets.type().id() == ::cudf::type_id::INT64 ? sizeof(int64_t) : sizeof(int32_t);
  return static_cast<const uint8_t*>(offsets.head()) + uint64_t(offsets.offset()) * width;
}

byte_span_fault view_layout(::cudf::column_view column, bool binary, byte_span* span) {
  *span = {};
  const uint64_t rows_plus_one = uint64_t(column.size()) + 1;
  uint32_t width = 0;
  if (column.type().id() == ::cudf::type_id::STRING) {
    const ::cudf::strings_column_view strings{column};
    const auto offsets = strings.offsets();
    if (!offset_width(offsets, &width)) return byte_span_fault::offsets_type;
    *span = {offsets_at(offsets, column.offset(), width), rows_plus_one * width, width,
             reinterpret_cast<const uint8_t*>(column.head()), 0};
    return byte_span_fault::none;
  }
  if (binary && column.type().id() == ::cudf::type_id::LIST) {
    const auto offsets = column.child(0);
    if (!offset_width(offsets, &width)) return byte_span_fault::offsets_type;
    const auto child = column.child(1);
    if ((child.type().id() != ::cudf::type_id::UINT8 && child.type().id() != ::cudf::type_id::INT8) || child.nullable()) {
      return byte_span_fault::list_bytes;
    }
    *span = {offsets_at(offsets, column.offset(), width), rows_plus_one * width, width,
             reinterpret_cast<const uint8_t*>(child.head()), uint64_t(child.offset()) + uint64_t(child.size())};
    return byte_span_fault::none;
  }
  return binary ? byte_span_fault::no_layout : byte_span_fault::none;
}

byte_span_fault view_bytes(::cudf::column_view column, bool binary, ::cuda::stream_ref stream, byte_span* span) {
  const auto fault = view_layout(column, binary, span);
  if (fault == byte_span_fault::none && column.type().id() == ::cudf::type_id::STRING) {
    span->chars_bytes = uint64_t(::cudf::strings_column_view{column}.chars_size(stream));
  }
  return fault;
}

validity_bitmap column_validity(::cudf::column_view column) noexcept {
  if (!column.nullable()) return {};
  return {reinterpret_cast<const uint8_t*>(column.null_mask()),
          (uint64_t(column.offset()) + uint64_t(column.size()) + 7) / 8, uint64_t(column.offset())};
}

cugeo_geometry_cuda_status zero_offsets(::cuda::stream_ref stream, rmm::device_async_resource_ref mr,
    std::unique_ptr<::cudf::column>* output, cugeo_geometry_cuda_diagnostic* diagnostic) {
  output->reset();
  rmm::device_buffer zero{sizeof(int32_t), stream, mr};
  if (const auto error = cudaMemsetAsync(zero.data(), 0, sizeof(int32_t), stream.get()); error != cudaSuccess) {
    return device_error(error, diagnostic);
  }
  *output = std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::INT32}, 1, std::move(zero),
      rmm::device_buffer{0, stream, mr}, 0);
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status attach_empty_text_offsets(std::unique_ptr<::cudf::table>* table, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr, cugeo_geometry_cuda_diagnostic* diagnostic) {
  if (*table == nullptr || (*table)->num_rows() != 0) return CUGEO_GEOMETRY_CUDA_SUCCESS;
  const auto needs_offsets = [](const ::cudf::column& column) {
    return column.type().id() == ::cudf::type_id::STRING && column.size() == 0 && column.num_children() == 0;
  };
  const auto count = size_t((*table)->num_columns());
  std::vector<std::unique_ptr<::cudf::column>> offsets(count);
  for (size_t index = 0; index < count; ++index) {
    if (!needs_offsets((*table)->get_column(::cudf::size_type(index)))) continue;
    if (const auto status = zero_offsets(stream, mr, &offsets[index], diagnostic); status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      return status;
    }
  }
  if (std::none_of(offsets.begin(), offsets.end(), [](const auto& child) { return child != nullptr; })) {
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
  }
  // Nothing below allocates device memory: each rebuilt column keeps the
  // original's empty data and null-mask buffers.
  auto columns = (*table)->release();
  for (size_t index = 0; index < count; ++index) {
    if (offsets[index] == nullptr) continue;
    auto contents = columns[index]->release();
    std::vector<std::unique_ptr<::cudf::column>> children;
    children.push_back(std::move(offsets[index]));
    columns[index] = std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::STRING}, 0,
        std::move(*contents.data), std::move(*contents.null_mask), 0, std::move(children));
  }
  *table = std::make_unique<::cudf::table>(std::move(columns));
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
} // namespace cugeo::geometry::cudf_interop
