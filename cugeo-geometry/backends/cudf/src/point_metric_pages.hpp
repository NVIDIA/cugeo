// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>

#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Private operation table used by the native executor and focused fault tests.
// Every successful borrow transfers one live lease to the caller. A failed
// lease release leaves that token live and retryable.
struct PointMetricSpatialOps final {
  cugeo_geometry_cuda_status (*context_memory)(void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_memory_info*,
                                 cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_create)(
      void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_geometry*,
      cugeo_geometry_cuda_point_metric_filter_request const*, cugeo_geometry_cuda_point_metric_cursor**,
      cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*) noexcept{};
  void (*cursor_release)(void*, cugeo_geometry_cuda_point_metric_cursor*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_next)(void*, cugeo_geometry_cuda_point_metric_cursor*, std::uint64_t,
                              cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*,
                              cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_cancel)(void*, cugeo_geometry_cuda_point_metric_cursor*,
                                cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_info)(void*, cugeo_geometry_cuda_point_metric_cursor*,
                              cugeo_geometry_cuda_point_metric_cursor_info*,
                              cugeo_geometry_cuda_diagnostic*) noexcept{};
  void (*result_release)(void*, cugeo_geometry_cuda_result*) noexcept{};
  cugeo_geometry_cuda_status (*result_info)(void*, cugeo_geometry_cuda_result*, cugeo_geometry_cuda_result_info*,
                              cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*borrow_metrics)(
      void*, cugeo_geometry_cuda_result*, CUstream, cugeo_geometry_cuda_cuda_point_metric_result_view*,
      cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*lease_release)(void*, cugeo_geometry_cuda_device_lease*,
                                cugeo_geometry_cuda_diagnostic*) noexcept{};
  void* state{};
};

// Takes the prepared record of a live provider lease whose blocking release
// failed. The stage runtime passes the executing context's account of
// cudf-interop's lease retainer (NativeContextState::retained_leases()),
// which that context's next execution retries and its retirement ends;
// focused tests may retain it and prove a later retry.
struct PointMetricLeaseQuarantine final {
  void (*take)(void*, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease>) noexcept{};
  void* state{};
};

[[nodiscard]] PointMetricSpatialOps const&
real_point_metric_spatial_ops() noexcept;

// CUGEO_GEOMETRY_CUDA_POINT_METRIC_UNBOUNDED requires radius +0 and emits only non-NULL
// ST_Distance rows. The sink defines ordering.
struct PointMetricPageScanRequest final {
  cugeo_geometry_cuda_context* spatial_context{};
  cugeo_geometry_cuda_geometry* points{};
  cugeo_geometry_cuda_geometry* literal{};
  std::uint64_t literal_row{};
  std::uint64_t point_rows{};
  std::uint64_t page_capacity{};
  std::uint64_t radius_bits{};
  bool unbounded{};
  CUcontext cuda_context{};
  std::int32_t device_ordinal{};
};

// One emitted page. The device pointers are valid only during the sink call.
struct PointMetricPage final {
  // Point geometry rows of the page. Their order within a page (and across
  // pages) is the provider's and unspecified: the sink must not rely on it.
  std::uint64_t const* source_rows{};
  double const* distances{};
  std::uint64_t length{};
};

struct PointMetricPageScanTelemetry final {
  std::uint64_t pages{};
  std::uint64_t capacity_retries{};
  std::uint64_t emitted_rows{};
  std::uint64_t scanned_rows{};
};

// Called before cursor creation or advancement; throwing injects a failure.
using PointMetricBeforeCall = void (*)(void*, char const*);

PointMetricPageScanTelemetry scan_point_metric_pages(
    PointMetricPageScanRequest const&, ::cuda::stream_ref,
    PointMetricLeaseQuarantine const&,
    void (*sink)(void*, PointMetricPage const&), void* sink_state,
    PointMetricBeforeCall before_call = nullptr, void* before_state = nullptr,
    PointMetricSpatialOps const& = real_point_metric_spatial_ops());

}
