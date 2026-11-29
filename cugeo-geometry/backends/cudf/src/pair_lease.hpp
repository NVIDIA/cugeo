// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "api_boundary.hpp"
#include "provider_lifecycle.hpp"

#include <cugeo/geometry/cudf_interop/interop/pairs.hpp>

#include <cuda/stream_ref>

namespace cugeo::geometry::cudf::detail {

// cugeo::geometry::cudf_interop::borrow_pairs of page on stream under lease. An SDK
// failure is raised as the lease owner raises it; a view that fails
// check_pair_view is CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE with the message `malformed`. The
// lease stays held on every path and retires by lease.release or the owner's
// destructor.
[[nodiscard]] inline cugeo_geometry_cuda_cuda_row_result_view borrow_pair_rows(
    ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease>& lease, cugeo_geometry_cuda_result* page,
    ::cuda::stream_ref stream, cugeo::geometry::cudf_interop::pair_view_expectation const& expected,
    char const* subject, char const* malformed)
{
  cugeo_geometry_cuda_cuda_row_result_view rows{};
  if (cugeo::geometry::cudf_interop::borrow_pairs(lease, page, stream, &rows, expected, subject) !=
      cugeo::geometry::cudf_interop::pair_view_fault::none) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, malformed);
  }
  return rows;
}

}
