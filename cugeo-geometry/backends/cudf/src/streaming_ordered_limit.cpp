// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "streaming_ordered_limit.hpp"

#include "api_boundary.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>

#include <algorithm>
#include <limits>

namespace cugeo::geometry::cudf::detail {

std::unique_ptr<::cudf::column> select_ordered_limit(
    ::cudf::table_view const& values, std::span<OrderedLimitKey const> keys,
    std::uint64_t limit, BoundaryOrderedLimitScratch& scratch,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
    BoundaryOrderedLimitTelemetry& telemetry)
{
  if (limit == 0 || limit >= static_cast<std::uint64_t>(values.num_rows())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "ordered limit selection limit");
  }
  if (boundary_ordered_limit_supports(values, keys)) {
    return scratch.select(values, keys, static_cast<::cudf::size_type>(limit),
                          stream, resource, telemetry);
  }
  return ordered_limit_rows({&values, keys, limit, keys.size() >= 2}, stream,
                            resource);
}

std::unique_ptr<::cudf::column> order_ordered_limit(
    ::cudf::table_view const& values, std::span<OrderedLimitKey const> keys,
    std::uint64_t limit, BoundaryOrderedLimitScratch& scratch,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
    BoundaryOrderedLimitTelemetry& telemetry)
{
  if (boundary_ordered_limit_supports(values, keys)) {
    auto const rows = std::min<std::uint64_t>(
        limit, static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()));
    return scratch.order(values, keys, static_cast<::cudf::size_type>(rows), stream,
                         resource, telemetry);
  }
  return ordered_limit_rows({&values, keys, limit, keys.size() >= 2}, stream,
                            resource);
}

}
