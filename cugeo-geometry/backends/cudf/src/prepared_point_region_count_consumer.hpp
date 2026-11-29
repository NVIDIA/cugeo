// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>

#include "provider_lifecycle.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cstdint>

struct cugeo_geometry_cuda_context;
struct cugeo_geometry_cuda_device_lease;
struct cugeo_geometry_cuda_geometry;
struct cugeo_geometry_cuda_index;
struct cugeo_geometry_cuda_result;

namespace cugeo::geometry::cudf::detail {

// Private injectable boundary around the stable cugeo-geometry-cuda dense reduction
// ABI. It exists for lifecycle and malformed-provider tests, not query dispatch.
struct PreparedPointRegionCountSpatialOps final {
  cugeo_geometry_cuda_status (*geometry_info)(void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*,
                                cugeo_geometry_cuda_geometry_info*,
                                cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*reduce)(
      void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_index*,
      cugeo_geometry_cuda_cuda_point_region_reduction_desc const*, cugeo_geometry_cuda_result**,
      cugeo_geometry_cuda_point_region_reduction_telemetry*, cugeo_geometry_cuda_stats*,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  void (*result_release)(void*, cugeo_geometry_cuda_result*) noexcept{};
  cugeo_geometry_cuda_status (*result_info)(void*, cugeo_geometry_cuda_result*, cugeo_geometry_cuda_result_info*,
                              cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*borrow)(
      void*, cugeo_geometry_cuda_result*, CUstream,
      cugeo_geometry_cuda_cuda_point_region_reduction_result_view*, cugeo_geometry_cuda_device_lease**,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*lease_release)(void*, cugeo_geometry_cuda_device_lease*,
                                cugeo_geometry_cuda_diagnostic*) noexcept{};
  void* state{};
};

struct PreparedPointRegionCountLeaseQuarantine final {
  void (*take)(void*, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease>) noexcept{};
  void* state{};
};

[[nodiscard]] PreparedPointRegionCountSpatialOps const&
real_prepared_point_region_count_spatial_ops() noexcept;

}
