// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_point_join.hpp"

#include "api_boundary.hpp"
#include "pair_lease.hpp"
#include "prepared_point_region_count_consumer.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_device_columns.hpp"

#include <cudf/column/column_factories.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <chrono>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ResultOwner = cugeo::geometry::cuda::result;

// SDK row ids (UINT64) minus `offset`, as INT32 positions (one fused pass,
// no scalar operand).
std::unique_ptr<::cudf::column> positions(Env& env, ::cudf::column_view ids, std::uint64_t offset) {
  return offset_ids(ids, offset, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
}

cugeo_geometry_cuda_geometry_identity identity_of(Env& env, cugeo_geometry_cuda_geometry* geometry, char const* subject) {
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call(subject);
  auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, geometry, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, subject);
  return info.identity;
}

class GridSource final : public PairSource {
 public:
  GridSource(Env& env, cugeo_geometry_cuda_point_grid* grid, std::uint64_t grid_offset,
             PointDomain const& probe, bool grid_first)
      : probe_(probe), grid_offset_(grid_offset), grid_first_(grid_first),
        reusable_lease_(sdk_device_lease(env.retained_leases)) {
    ++env.spatial_join.cursor_runs;
    ++env.spatial_join.grid_runs;
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_dwithin_join_request>();
    request.grid_side = grid_first ? CUGEO_GEOMETRY_CUDA_POINT_GRID_LEFT : CUGEO_GEOMETRY_CUDA_POINT_GRID_RIGHT;
    request.first_row = probe.offset;
    request.row_count = probe.rows;
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("create Point DWithin join cursor");
    auto const status = cugeo_geometry_cuda_point_dwithin_join_cursor_create(env.spatial, grid, probe.geometry,
                                                               &request, &cursor_, &stats,
                                                               &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || cursor_ == nullptr) {
      throw_spatial_failure(status, diagnostic, "create Point DWithin join cursor");
    }
  }

  ~GridSource() override {
    if (cursor_ == nullptr) return;
    if (!done_) {
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      (void)cugeo_geometry_cuda_point_dwithin_join_cursor_cancel(cursor_, &diagnostic);
    }
    cugeo_geometry_cuda_point_dwithin_join_cursor_release(cursor_);
  }

  std::optional<RowPairs> next(Env& env, std::uint64_t& capacity) override {
    if (done_) return std::nullopt;
    cugeo_geometry_cuda_result* raw{};
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_status status{};
    // A pre-work CAPACITY is retryable at the same continuation: halve.
    for (;;) {
      env.spatial_call("advance Point DWithin join cursor");
      auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      status = Env::inject_pair_capacity(&env)
                   ? CUGEO_GEOMETRY_CUDA_CAPACITY
                   : cugeo_geometry_cuda_point_dwithin_join_cursor_next(cursor_, capacity, &raw, &stats,
                                                          &diagnostic);
      if (status != CUGEO_GEOMETRY_CUDA_CAPACITY || raw != nullptr || capacity <= 1) break;
      if (cursor_info(env).state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) break;
      capacity = std::max<std::uint64_t>(1, capacity / 2);
      ++env.spatial_join.capacity_retries;
    }
    ResultOwner batch{raw};
    if (status == CUGEO_GEOMETRY_CUDA_CAPACITY && !batch) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Point DWithin join page capacity");
    }
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "advance Point DWithin join cursor");
    }
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    status = cugeo_geometry_cuda_result_get_info(batch.get(), &info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || info.kind != CUGEO_GEOMETRY_CUDA_RESULT_PAIRS || info.length > capacity) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed Point DWithin join pair batch");
    }
    RowPairs pairs{::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32}),
                   ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32}), std::nullopt};
    if (info.length != 0) {
      auto lease = std::move(reusable_lease_);
      env.spatial_call("borrow Point DWithin join pairs");
      auto const rows = borrow_pair_rows(
          lease, batch.get(), env.stream,
          {info.length, env.cuda_context, env.device_ordinal}, "borrow Point DWithin join pairs",
          "malformed Point DWithin join pair lease");
      auto const length = static_cast<::cudf::size_type>(rows.length);
      ::cudf::column_view const grid_ids{::cudf::data_type{::cudf::type_id::UINT64}, length,
                                       grid_first_ ? rows.left_rows : rows.right_rows, nullptr,
                                       0};
      ::cudf::column_view const probe_ids{::cudf::data_type{::cudf::type_id::UINT64}, length,
                                        grid_first_ ? rows.right_rows : rows.left_rows, nullptr,
                                        0};
      pairs.points = positions(env, probe_ids, probe_.offset);
      pairs.regions = positions(env, grid_ids, grid_offset_);
      lease.release("release Point DWithin join pairs");
      reusable_lease_ = std::move(lease);
    }
    auto const now = cursor_info(env);
    if (now.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
      env.spatial_join.add_pairs(now.candidate_pairs, now.candidate_pairs, now.emitted_rows);
      done_ = true;
    } else if (now.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "terminal Point DWithin join cursor state");
    }
    return pairs;
  }

 private:
  cugeo_geometry_cuda_point_dwithin_join_cursor_info cursor_info(Env& env) {
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_dwithin_join_cursor_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("inspect Point DWithin join cursor");
    auto const status = cugeo_geometry_cuda_point_dwithin_join_cursor_get_info(cursor_, &info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "inspect Point DWithin join cursor");
    }
    return info;
  }

  PointDomain const& probe_;
  std::uint64_t grid_offset_{};
  bool grid_first_{};
  ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> reusable_lease_;
  cugeo_geometry_cuda_point_dwithin_join_cursor* cursor_{};
  bool done_{};
};

}

PointGridIndex::~PointGridIndex() { reset(); }

void PointGridIndex::reset() noexcept {
  if (grid_ != nullptr) cugeo_geometry_cuda_point_grid_release(grid_);
  grid_ = nullptr;
  frame_ = nullptr;
  offset_ = 0;
}

void PointGridIndex::prepare(Env& env, Frame const& frame, GeometryColumn const& points,
                             double radius) {
  reset();
  auto const identity = identity_of(env, points.handle, "inspect Point DWithin join grid");
  // Frame order: grid domain row offset + k is frame position k. A compacted
  // geometry is released after preparation (the grid keeps its own copy).
  auto const domain = point_domain(env, frame, points, identity, DomainShape::kFrameOrder);
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_grid_request>();
  request.first_row = domain.offset;
  request.row_count = domain.rows;
  request.radius = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_radius_desc>();
  request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
  request.radius.scalar_validity = 1;
  request.radius.scalar_value = radius;
  request.radius.count = 1;
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("prepare Point DWithin join grid");
  cugeo_geometry_cuda_point_grid* grid{};
  auto const status =
      cugeo_geometry_cuda_point_grid_prepare(env.spatial, domain.geometry, &request, &grid, &stats, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || grid == nullptr) {
    throw_spatial_failure(status, diagnostic, "prepare Point DWithin join grid");
  }
  grid_ = grid;
  frame_ = &frame;
  offset_ = domain.offset;
  ++env.spatial_join.index_preparations;
}

std::unique_ptr<PairSource> PointGridIndex::source(Env& env, PointDomain const& probe,
                                                   bool grid_first) const {
  if (grid_ == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Point DWithin join grid not prepared");
  }
  return std::make_unique<GridSource>(env, grid_, offset_, probe, grid_first);
}

}
