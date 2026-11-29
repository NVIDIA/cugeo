// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"
#include "current_resource_denial.hpp"
#include "point_region_knn_average_top_k.hpp"
#include "point_region_knn_average_top_k_kernels.hpp"
#include "support/expect_status.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <string>
#include <vector>

namespace knn_average_top_k_test {

using namespace cugeo::geometry::cudf::detail;
using cugeo::geometry::cudf::test::expect_status;

inline void driver(CUresult status) { assert(status == CUDA_SUCCESS); }
inline void runtime(cudaError_t status) { assert(status == cudaSuccess); }

class PrimaryContext final {
 public:
  PrimaryContext()
  {
    driver(cuInit(0));
    driver(cuDeviceGet(&device_, 0));
    driver(cuDevicePrimaryCtxRetain(&context_, device_));
    driver(cuCtxPushCurrent(context_));
  }
  PrimaryContext(PrimaryContext const&) = delete;
  PrimaryContext& operator=(PrimaryContext const&) = delete;
  ~PrimaryContext()
  {
    CUcontext popped{};
    driver(cuCtxPopCurrent(&popped));
    assert(popped == context_);
    driver(cuDevicePrimaryCtxRelease(device_));
  }
  [[nodiscard]] CUcontext get() const noexcept { return context_; }

 private:
  CUdevice device_{};
  CUcontext context_{};
};

struct LifetimeState final {
  CUcontext context{};
  std::uint32_t context_references{};
  std::uint32_t resource_references{};
  std::uint32_t context_depth{};
  CheckedGatherQuarantine* quarantined{};
};

CheckedGatherLifetimeOps lifetime_ops(LifetimeState& state);
void expect_lifetime_retired(LifetimeState const& state);

struct Page final {
  std::uint64_t offset{};
  std::uint64_t length{};
  std::uint64_t completed_query_rows{};
  bool done{};
};

struct SelectedRun final {
  std::vector<std::uint64_t> rows;
  std::vector<Page> pages;
};

struct FakeSpatial final {
  CUcontext context{};
  ::cuda::stream_ref stream;
  rmm::device_async_resource_ref resource;
  std::uint64_t query_rows{};
  std::uint64_t target_rows{};
  std::uint64_t k{};
  std::uint32_t provider{CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP};
  std::uint32_t distance_mode{CUGEO_GEOMETRY_CUDA_KNN_PLANAR};
  cugeo_geometry_cudf_identity target_domain{};
  std::vector<Page> pages;
  std::vector<SelectedRun> selected_runs;
  rmm::device_buffer query_ids;
  rmm::device_buffer target_ids;
  rmm::device_buffer distances;
  std::uint32_t upper_aggregate{CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG};
  std::vector<Page> upper_pages;
  rmm::device_buffer upper_query_ids;
  rmm::device_buffer upper_bounds;
  std::size_t upper_next_page{};
  std::size_t upper_current_page{};
  std::uint64_t upper_batches{};
  std::uint64_t upper_completed{};
  std::uint64_t upper_requested_capacity{};
  std::uint64_t upper_effective_capacity{};
  std::uint64_t upper_maximum_page{};
  std::uint64_t upper_finite_count{};
  std::uint64_t upper_initial_submissions{};
  std::uint64_t upper_capacity_gate{std::numeric_limits<std::uint64_t>::max()};
  bool upper_capacity_rejected{};
  bool upper_reject_initial_capacity{};
  bool upper_mutate_capacity_progress{};
  bool active_result_upper{};
  cugeo_geometry_cuda_status upper_create_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  cugeo_geometry_cuda_status upper_next_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  cugeo_geometry_cuda_status upper_borrow_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  std::size_t next_page{};
  std::size_t current_page{};
  std::size_t next_selected_run{};
  std::size_t active_selected_run{};
  std::uint64_t active_first_query{};
  std::uint64_t active_query_rows{};
  bool selected_cursor{};
  std::uint64_t batches{};
  std::uint64_t emitted{};
  std::uint64_t initial_submissions{};
  std::uint64_t submissions{};
  std::uint64_t requested_capacity{};
  std::uint64_t effective_capacity{};
  std::uint64_t maximum_page{};
  std::uint64_t capacity_gate{4};
  bool reject_initial_capacity{true};
  bool capacity_rejected{};
  bool advance_submissions{true};
  bool initially_done{};
  bool report_extra_cursor_batch{};
  bool report_refinement_above_bbox{};
  bool cancelled{};
  bool cursor_released{};
  std::uint64_t cursor_creations{};
  std::uint64_t selected_cursor_creations{};
  std::uint64_t cursor_releases{};
  std::uint64_t cursor_cancellations{};
  std::uint64_t upper_cursor_creations{};
  std::uint64_t upper_cursor_releases{};
  std::uint64_t upper_cursor_cancellations{};
  std::uint64_t index_reuses{};
  std::array<std::uint64_t, 4> reported_index_reuses{};
  std::array<std::uint64_t, 4> reported_maximum_pages{};
  std::size_t telemetry_reports{};
  std::uint64_t results_released{};
  std::uint64_t leases_released{};
  std::uint64_t quarantined_leases{};
  std::uint64_t geometry_info_calls{};
  bool fail_lease_release_once{};
  std::uint64_t fail_lease_release_call{};
  cugeo_geometry_cuda_device_lease* quarantined_lease{};
  cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease> retained_lease;

  FakeSpatial(CUcontext context_value, ::cuda::stream_ref stream_value,
              rmm::device_async_resource_ref resource_value,
              std::uint64_t query_count, std::uint64_t target_count,
              std::uint64_t neighbors, std::vector<std::uint64_t> const& queries,
              std::vector<std::uint64_t> const& targets,
              std::vector<double> const& values, std::vector<Page> page_values)
      : context(context_value),
        stream(stream_value),
        resource(resource_value),
        query_rows(query_count),
        target_rows(target_count),
        k(neighbors),
        target_domain{0x7000 + query_count, 0x8000 + target_count},
        pages(std::move(page_values)),
        query_ids(queries.size() * sizeof(std::uint64_t), stream, resource),
        target_ids(targets.size() * sizeof(std::uint64_t), stream, resource),
        distances(values.size() * sizeof(double), stream, resource),
        upper_query_ids(0, stream, resource),
        upper_bounds(0, stream, resource)
  {
    assert(queries.size() == targets.size() && queries.size() == values.size());
    if (!queries.empty()) {
      runtime(cudaMemcpyAsync(query_ids.data(), queries.data(),
                              query_ids.size(), cudaMemcpyHostToDevice,
                              stream.get()));
      runtime(cudaMemcpyAsync(target_ids.data(), targets.data(),
                              target_ids.size(), cudaMemcpyHostToDevice,
                              stream.get()));
      runtime(cudaMemcpyAsync(distances.data(), values.data(),
                              distances.size(), cudaMemcpyHostToDevice,
                              stream.get()));
    }
    runtime(cudaStreamSynchronize(stream.get()));
  }

  void enable_upper(std::vector<double> const& values,
                    std::vector<Page> page_values)
  {
    assert(values.size() == query_rows);
    std::vector<std::uint64_t> rows(values.size());
    for (std::size_t row = 0; row < rows.size(); ++row) rows[row] = row;
    upper_query_ids = rmm::device_buffer(
        rows.size() * sizeof(std::uint64_t), stream, resource);
    upper_bounds = rmm::device_buffer(
        values.size() * sizeof(double), stream, resource);
    if (!rows.empty()) {
      runtime(cudaMemcpyAsync(upper_query_ids.data(), rows.data(),
                              upper_query_ids.size(), cudaMemcpyHostToDevice,
                              stream.get()));
      runtime(cudaMemcpyAsync(upper_bounds.data(), values.data(),
                              upper_bounds.size(), cudaMemcpyHostToDevice,
                              stream.get()));
    }
    upper_pages = std::move(page_values);
    upper_finite_count = static_cast<std::uint64_t>(std::count_if(
        values.begin(), values.end(), [](double value) {
          return std::isfinite(value);
        }));
    runtime(cudaStreamSynchronize(stream.get()));
  }

  [[nodiscard]] std::uint64_t completed() const noexcept
  {
    auto const& active_pages = current_pages();
    return next_page == 0
               ? 0
               : active_pages[next_page - 1].completed_query_rows;
  }

  [[nodiscard]] std::vector<Page> const& current_pages() const noexcept
  {
    return selected_cursor ? selected_runs[active_selected_run].pages : pages;
  }
};

cugeo_geometry_cuda_geometry_identity point_identity();
cugeo_geometry_cuda_geometry_identity region_identity();
cugeo_geometry_cuda_status fake_lease_release(void* opaque, cugeo_geometry_cuda_device_lease*,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept;
PointRegionKnnSpatialOps fake_ops(FakeSpatial& state);
// The target index request_for borrows; the fake answers for no other.
inline cugeo_geometry_cuda_index* fake_index(FakeSpatial& state) noexcept
{
  return reinterpret_cast<cugeo_geometry_cuda_index*>(&state);
}
void lease_quarantine(void* opaque, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept;
std::unique_ptr<::cudf::column> nullable_int64(
    std::vector<std::int64_t> const& values,
    std::vector<std::size_t> const& null_rows, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
std::unique_ptr<::cudf::column> float64_column(
    std::vector<double> const& values, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
std::unique_ptr<::cudf::column> strings_column(
    std::vector<std::string> const& values, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);

class DeviceSelection final {
 public:
  DeviceSelection(std::vector<std::uint64_t> const& rows, CUcontext context,
                  ::cuda::stream_ref stream,
                  rmm::device_async_resource_ref resource)
      : rows_(rows.size() * sizeof(std::uint64_t), stream, resource)
  {
    if (!rows.empty()) {
      runtime(cudaMemcpyAsync(rows_.data(), rows.data(), rows_.size(),
                              cudaMemcpyHostToDevice, stream.get()));
    }
    descriptor_.struct_size = sizeof(descriptor_);
    descriptor_.count = rows.size();
    descriptor_.rows = rows.empty()
                           ? nullptr
                           : static_cast<std::uint64_t const*>(rows_.data());
    descriptor_.rows_bytes = rows_.size();
    descriptor_.cuda_context = context;
    descriptor_.producer_stream =
        reinterpret_cast<CUstream>(stream.get());
    descriptor_.device_ordinal = 0;
  }

  DeviceSelection(DeviceSelection const&) = delete;
  DeviceSelection& operator=(DeviceSelection const&) = delete;

  [[nodiscard]] cugeo_geometry_cuda_cuda_row_selection_desc const* get() const noexcept
  {
    return &descriptor_;
  }

 private:
  rmm::device_buffer rows_;
  cugeo_geometry_cuda_cuda_row_selection_desc descriptor_{};
};

PointRegionKnnCursorDrainPlan single_drain_plan(
    cugeo_geometry_cuda_cuda_row_selection_desc const* selection);
PointRegionKnnCursorDrainPlan two_drain_plan(
    cugeo_geometry_cuda_cuda_row_selection_desc const* first,
    cugeo_geometry_cuda_cuda_row_selection_desc const* second);

std::vector<std::int64_t> copy_int64(::cudf::column_view const& column,
                                     ::cuda::stream_ref stream);
std::vector<double> copy_double(::cudf::column_view const& column,
                                ::cuda::stream_ref stream);
std::vector<::cudf::bitmask_type> copy_mask(::cudf::column_view const& column,
                                         ::cuda::stream_ref stream);
bool valid(std::vector<::cudf::bitmask_type> const& mask, std::size_t row);

// The AVG rounding every request_for request asks for: the suite runs once
// ORDERED and once TOLERANCE (--tolerance).
extern bool g_ordered_average;

PointRegionKnnAverageTopKRequest request_for(
    FakeSpatial& state, ::cudf::table_view const& keys, std::uint64_t limit);

// Test entry points, one translation unit per theme.
void seed_candidates_match_input_order_statistics(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);
void seed_sizing_cuda_failures(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
    int caller, cudaError_t code);
void canonical_hostile_and_second_caller(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void selected_domain_shares_the_exact_cursor_drain(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void two_selected_drains_share_state_and_telemetry(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void seed_threshold_follows_permuted_group_labels(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);
void group_mean_scores_bound_the_exact_mean(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);
void extrema_fold_refuses_signed_zero(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);
void automatic_branch_bound_composition(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void injective_keys_decide_branch_bound(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void group_branch_bound_evaluates_whole_groups(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void wide_groups_prune_on_mean_certificates(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void maximum_prunes_on_maximum_certificates(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void automatic_branch_capacity_reset_and_failures(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void initial_done_and_telemetry_mutations_fail_closed(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void failed_lease_release_is_quarantined_and_retryable(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void stable_cccl_average_compaction(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);
void exact_postgresql_float8_semantics(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void real_provider_matches_oracle_for_every_k(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void real_index_over_another_geometry_is_refused(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);

}
