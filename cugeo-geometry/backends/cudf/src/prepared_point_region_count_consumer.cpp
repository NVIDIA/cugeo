// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "prepared_point_region_count_consumer.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include "provider_lifecycle.hpp"

#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

namespace cugeo::geometry::cudf::detail {
namespace {

cugeo_geometry_cuda_status real_geometry_info(void*, cugeo_geometry_cuda_context* context,
                                cugeo_geometry_cuda_geometry* geometry,
                                cugeo_geometry_cuda_geometry_info* output,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_geometry_get_info(context, geometry, output, diagnostic);
}

cugeo_geometry_cuda_status real_reduce(
    void*, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    cugeo_geometry_cuda_cuda_point_region_reduction_desc const* request,
    cugeo_geometry_cuda_result** output, cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_reduce_prepared_point_regions_device(
      context, points, index, request, output, telemetry, stats, diagnostic);
}

void real_result_release(void*, cugeo_geometry_cuda_result* result) noexcept
{
  cugeo_geometry_cuda_result_release(result);
}

cugeo_geometry_cuda_status real_result_info(void*, cugeo_geometry_cuda_result* result,
                              cugeo_geometry_cuda_result_info* output,
                              cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_result_get_info(result, output, diagnostic);
}

cugeo_geometry_cuda_status real_borrow(
    void*, cugeo_geometry_cuda_result* result, CUstream stream,
    cugeo_geometry_cuda_cuda_point_region_reduction_result_view* output,
    cugeo_geometry_cuda_device_lease** lease, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_result_borrow_point_region_reductions_device(
      result, stream, output, lease, diagnostic);
}

cugeo_geometry_cuda_status real_lease_release(void*, cugeo_geometry_cuda_device_lease* lease,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_device_lease_release(lease, diagnostic);
}

PreparedPointRegionCountSpatialOps const kRealOps{
    real_geometry_info, real_reduce, real_result_release, real_result_info,
    real_borrow, real_lease_release, nullptr};

}

ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> sdk_device_lease(RetainedLeases retained)
{
  return cugeo::geometry::cudf_interop::make_device_lease_owner<ProviderFailure>(retained.quarantine);
}

PreparedPointRegionCountSpatialOps const&
real_prepared_point_region_count_spatial_ops() noexcept
{
  return kRealOps;
}

}
