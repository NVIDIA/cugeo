// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/cudf_interop/interop/construct.hpp>
#include <cugeo/geometry/cudf_interop/interop/bytes.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <stdexcept>

namespace cugeo::geometry::cudf_interop {
cugeo_geometry_cuda_status construct_geometry(cugeo_geometry_cuda_context* context, CUcontext cuda, int32_t device,
    cugeo_geometry_cuda_geometry_constructor operation, uint64_t rows,
    std::span<const ::cudf::column_view> ordinates, cugeo_geometry_cuda_geometry_identity identity,
    ::cuda::stream_ref producer, cugeo_geometry_cuda_geometry** output, cugeo_geometry_cuda_diagnostic* diagnostic) {
  if (output == nullptr) throw std::invalid_argument("missing constructor output");
  *output = nullptr;
  auto const arity = operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT ? 2u : 4u;
  if (ordinates.size() != arity) throw std::invalid_argument("constructor ordinate count");
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_construct_desc>();
  request.operation = operation;
  request.rows = rows;
  request.identity = identity;
  request.cuda_context = cuda;
  request.device_ordinal = device;
  request.producer_stream = reinterpret_cast<CUstream>(producer.get());
  for (size_t i = 0; i < ordinates.size(); ++i) {
    auto const column = ordinates[i];
    if (column.type().id() != ::cudf::type_id::FLOAT64)
      throw std::invalid_argument("constructor ordinate must be Float64");
    auto& target = request.ordinates[i];
    target = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_float64_column_desc>();
    target.length = static_cast<uint64_t>(column.size());
    target.values_bytes = target.length * sizeof(double);
    target.values = target.length == 0 ? nullptr : column.data<double>();
    if (target.length != 0 && column.nullable()) {
      auto const validity = column_validity(column);
      target.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
      target.validity = validity.bits;
      target.validity_bytes = validity.bytes;
      target.validity_bit_offset = validity.bit_offset;
    }
  }
  return cugeo_geometry_cuda_geometry_construct_device(context, &request, output, nullptr, diagnostic);
}
} // namespace cugeo::geometry::cudf_interop
