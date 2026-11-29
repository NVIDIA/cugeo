// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>

// Owns the SDK point-pair metric driver: the cursor, its pages and leases,
// and the metric column the evaluator reads. Does not own the calls' SQL
// semantics (stage_plan/stage_point_pair_metric.cpp) or any ordering.

#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <string_view>

namespace cudf {
class column;
class table;
}

namespace cugeo::geometry::cudf::detail {

// Private operation table used by the native executor and focused fault tests.
// A successful borrow transfers one live provider lease to the caller. Failed
// blocking release leaves that opaque token live and retryable.
struct PointPairMetricSpatialOps final {
  cugeo_geometry_cuda_status (*context_memory)(void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_memory_info*,
                                 cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_create)(
      void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_geometry*,
      cugeo_geometry_cuda_point_pair_metric_request const*,
      cugeo_geometry_cuda_point_pair_metric_cursor**, cugeo_geometry_cuda_stats*,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  void (*cursor_release)(void*, cugeo_geometry_cuda_point_pair_metric_cursor*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_next)(void*, cugeo_geometry_cuda_point_pair_metric_cursor*,
                              std::uint64_t, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*,
                              cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_cancel)(void*, cugeo_geometry_cuda_point_pair_metric_cursor*,
                                cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_info)(void*, cugeo_geometry_cuda_point_pair_metric_cursor*,
                              cugeo_geometry_cuda_point_pair_metric_cursor_info*,
                              cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_telemetry)(
      void*, cugeo_geometry_cuda_point_pair_metric_cursor*,
      cugeo_geometry_cuda_point_pair_metric_cursor_telemetry*,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  void (*result_release)(void*, cugeo_geometry_cuda_result*) noexcept{};
  cugeo_geometry_cuda_status (*result_info)(void*, cugeo_geometry_cuda_result*, cugeo_geometry_cuda_result_info*,
                              cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*borrow_metrics)(
      void*, cugeo_geometry_cuda_result*, CUstream,
      cugeo_geometry_cuda_cuda_point_pair_metric_result_view*, cugeo_geometry_cuda_device_lease**,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*lease_release)(void*, cugeo_geometry_cuda_device_lease*,
                                cugeo_geometry_cuda_diagnostic*) noexcept{};
  void* state{};
};

// Takes the prepared record of a lease whose blocking release failed. The
// stage runtime passes the executing context's account of cudf-interop's lease retainer
// (NativeContextState::retained_leases()), which that context's next
// execution retries and its retirement ends; tests may retain the token and
// prove a later retry. Ownership always transfers to this callback exactly
// once.
struct PointPairMetricLeaseQuarantine final {
  void (*take)(void*, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease>) noexcept{};
  void* state{};
};

// The SDK driver: one row-aligned point-pair metric cursor over rows
// [first_row, first_row + rows) of two equally long Point geometries. It owns the cursor, sizes
// pages from page_capacity (halving on retryable CUGEO_GEOMETRY_CUDA_CAPACITY), borrows each
// page on the execution stream, checks its row identity and retires the
// borrow through the lease quarantine. It knows no query shape.
struct PointPairMetricPagesRequest final {
  cugeo_geometry_cuda_context* spatial_context{};
  cugeo_geometry_cuda_geometry* left_points{};
  cugeo_geometry_cuda_geometry* right_points{};
  std::uint64_t rows{};
  std::uint64_t page_capacity{};
  CUcontext cuda_context{};
  std::int32_t device_ordinal{};
  std::uint32_t provider{};
  // Context-owned physical bytes immediately before the driver starts.
  std::uint64_t spatial_baseline_owned_bytes{};
  // Host-wall call-site intervals are collected only for explicit profiles.
  bool collect_timing{};
  // Geometry row of the first metric row (a dense sub-range of both inputs).
  std::uint64_t first_row{};
  // The cursor's metric flags (cugeo_geometry_cuda_point_pair_metric_flags): ST_Distance's
  // Point/Point accumulator (CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE), the
  // unit-sphere central angle (CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE), or with
  // neither the length of the segment between the Points.
  std::uint32_t flags{};
};

// One borrowed provider page. The views stay valid until release_page(), the
// next next(), or the driver's destruction.
struct PointPairMetricPage final {
  // Source row of the page's first row; rows are contiguous and ascending.
  std::uint64_t first_row{};
  ::cudf::size_type rows{};
  // UINT64 source rows, already checked equal to first_row + i.
  ::cudf::column_view source_rows;
  // FLOAT64 metric values, without a mask; a row is meaningful only where
  // validity is nonzero.
  ::cudf::column_view distances;
  // BOOL8; zero where either input geometry is NULL.
  ::cudf::column_view validity;
};

struct PointPairMetricPagesTelemetry final {
  std::uint64_t pages{};
  std::uint64_t capacity_retries{};
  std::uint64_t maximum_page_rows{};
  std::uint64_t emitted_rows{};
  std::uint64_t identity_fences{};
  std::uint64_t row_identity_checks{};
  std::uint64_t lease_retirements{};
  std::uint64_t effective_page_capacity{};
  double provider_advance_host_ms{};
  double identity_host_ms{};
  double lease_retire_host_ms{};
  std::uint64_t logical_pin_upper_bytes{};
  std::uint64_t physical_union_peak_bytes{};
  std::uint64_t spatial_owned_before{};
  std::uint64_t spatial_owned_after{};
  std::uint64_t spatial_host_before{};
  std::uint64_t spatial_host_after{};
  // The control-mirror bytes the context kept, which spatial_host_* count.
  std::uint64_t spatial_host_kept_before{};
  std::uint64_t spatial_host_kept_after{};
  bool spatial_memory_reconciled{};
  cugeo_geometry_cuda_point_pair_metric_cursor_telemetry provider{};
};

// Thrown by PointPairMetricPages for a cursor create that returned
// CUGEO_GEOMETRY_CUDA_UNSUPPORTED under CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY: the geography
// cast refuses a demanded row's SRID, or an operand is not Point. The caller
// reports the refusal; what() is the SDK's message.
class PointPairGeographyRefusal final : public std::exception {
 public:
  explicit PointPairGeographyRefusal(std::string_view message) noexcept {
    auto const count = std::min(message.size(), message_.size() - 1);
    if (count != 0) std::memcpy(message_.data(), message.data(), count);
  }
  char const* what() const noexcept override { return message_.data(); }

 private:
  std::array<char, CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES> message_{};
};

class PointPairMetricPages final {
 public:
  // Creates the cursor. Throws on an invalid request or operation table, and
  // PointPairGeographyRefusal.
  PointPairMetricPages(PointPairMetricPagesRequest const&, ::cuda::stream_ref,
                       rmm::device_async_resource_ref,
                       PointPairMetricLeaseQuarantine const&,
                       PointPairMetricSpatialOps const&);
  PointPairMetricPages(PointPairMetricPages const&) = delete;
  PointPairMetricPages& operator=(PointPairMetricPages const&) = delete;
  // Retires any borrowed page and cancels an unfinished cursor.
  ~PointPairMetricPages();

  // Borrows the next nonempty page, first releasing a page still held.
  // Returns false once the cursor is complete.
  [[nodiscard]] bool next(PointPairMetricPage& page);
  // Releases the borrowed page. Work that read it must already be enqueued
  // on the execution stream: the blocking release is the lifetime fence.
  void release_page();
  // After next() returned false: validates provider telemetry, retires the
  // cursor and reconciles the context's memory with its starting state.
  [[nodiscard]] PointPairMetricPagesTelemetry finish();

 private:
  struct State;
  std::unique_ptr<State> state_;
};

// The metric of rows [first_row, first_row + rows) as one FLOAT64 column of
// `rows` rows, NULL where either input
// geometry is NULL (always carrying a mask), with the driver's telemetry.
struct PointPairMetricColumn final {
  std::unique_ptr<::cudf::column> metric;
  PointPairMetricPagesTelemetry telemetry{};
};

[[nodiscard]] PointPairMetricSpatialOps const&
real_point_pair_metric_spatial_ops() noexcept;

[[nodiscard]] std::uint64_t point_pair_metric_logical_pin_upper_bytes(
    cugeo_geometry_cuda_stats const&);

[[nodiscard]] std::uint64_t point_pair_metric_physical_union_peak_bytes(
    std::uint64_t spatial_baseline_owned_bytes,
    std::uint64_t call_start_owned_bytes, cugeo_geometry_cuda_stats const&);

[[nodiscard]] PointPairMetricColumn point_pair_metric_column(
    PointPairMetricPagesRequest const&, ::cuda::stream_ref,
    rmm::device_async_resource_ref, PointPairMetricLeaseQuarantine const&,
    PointPairMetricSpatialOps const& = real_point_pair_metric_spatial_ops());

}
