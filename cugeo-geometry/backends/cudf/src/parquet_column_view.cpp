// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "parquet_column_view.hpp"

#include "api_boundary.hpp"

#include <cugeo/geometry/cuda/api.hpp>

namespace cugeo::geometry::cudf::detail {

namespace {

cugeo::geometry::cudf_interop::byte_span checked(cugeo::geometry::cudf_interop::byte_span_fault fault,
                                       cugeo::geometry::cudf_interop::byte_span span) {
  switch (fault) {
    case cugeo::geometry::cudf_interop::byte_span_fault::none: return span;
    case cugeo::geometry::cudf_interop::byte_span_fault::offsets_type:
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                        "Parquet variable-width column offsets are not "
                        "INT32 or INT64");
    case cugeo::geometry::cudf_interop::byte_span_fault::list_bytes:
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                        "Parquet binary LIST must contain non-null bytes");
    case cugeo::geometry::cudf_interop::byte_span_fault::no_layout:
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                        "Parquet binary column has no byte-span layout");
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet byte span fault");
}

}

cugeo::geometry::cudf_interop::byte_span parquet_byte_span(::cudf::column_view view, bool binary,
                                                 ::cuda::stream_ref stream) {
  cugeo::geometry::cudf_interop::byte_span span;
  auto const fault = cugeo::geometry::cudf_interop::view_bytes(view, binary, stream, &span);
  return checked(fault, span);
}

cugeo::geometry::cudf_interop::byte_span parquet_byte_layout(::cudf::column_view view, bool binary) {
  cugeo::geometry::cudf_interop::byte_span span;
  auto const fault = cugeo::geometry::cudf_interop::view_layout(view, binary, &span);
  return checked(fault, span);
}

std::unique_ptr<::cudf::table> attach_empty_text_offsets(
    std::unique_ptr<::cudf::table> table, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource) {
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  if (cugeo::geometry::cudf_interop::attach_empty_text_offsets(&table, stream, resource,
                                                     &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "empty text offsets");
  return table;
}

}
