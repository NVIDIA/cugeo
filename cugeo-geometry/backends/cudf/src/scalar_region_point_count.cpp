// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "scalar_region_point_count.hpp"

#include "api_boundary.hpp"
#include "spatial_status.hpp"

#include <cudf/types.hpp>

#include <limits>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr auto kMaximumSizeTypeRows =
    static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max());

}

ScalarRegionPointCountResult execute_scalar_region_point_count(
    ScalarRegionPointCountRequest const& request)
{
  if (request.spatial_context == nullptr || request.points == nullptr ||
      request.regions == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "scalar-region point count input");
  }
  if ((request.operation < CUGEO_GEOMETRY_CUDA_INTERSECTS ||
       request.operation > CUGEO_GEOMETRY_CUDA_COVERED_BY) &&
      request.operation != CUGEO_GEOMETRY_CUDA_TOUCHES) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                      "scalar-region point count operation");
  }
  if (request.operand_order != CUGEO_GEOMETRY_CUDA_POINT_REGION &&
      request.operand_order != CUGEO_GEOMETRY_CUDA_REGION_POINT) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "scalar-region point count operand order");
  }
  if (request.point_rows > kMaximumSizeTypeRows ||
      request.region_rows > kMaximumSizeTypeRows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "scalar-region point count libcudf row limit");
  }
  if (request.region_row.has_value() &&
      *request.region_row >= request.region_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                      "scalar-region point count selected region row");
  }

  ScalarRegionPointCountResult output;
  output.stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  if (request.region_row.has_value() && request.point_rows != 0) {
    auto spatial_request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
    spatial_request.operation = request.operation;
    spatial_request.operand_order = request.operand_order;
    spatial_request.region_row = *request.region_row;
    spatial_request.first_point = 0;
    spatial_request.point_count = request.point_rows;
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    std::uint64_t count{};
    require_spatial_status(
        cugeo_geometry_cuda_count_scalar_region_points(request.spatial_context,
                                         request.points, request.regions,
                                         &spatial_request, &count,
                                         &output.stats, &diagnostic),
        "evaluate scalar-region point count");
    if (count > request.point_rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "scalar-region point count exceeds point rows");
    }
    output.count = count;
    output.evaluated = true;
    if (output.stats.retained_bytes >
        std::numeric_limits<std::uint64_t>::max() - output.stats.scratch_bytes) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                        "scalar-region point count attributed memory");
    }
    output.spatial_peak_bytes =
        output.stats.retained_bytes + output.stats.scratch_bytes;
  }
  return output;
}

}
