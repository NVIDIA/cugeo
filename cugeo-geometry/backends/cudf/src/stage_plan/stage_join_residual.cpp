// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns / does not own: see stage_join_residual.hpp.

#include "stage_plan/stage_join_residual.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_join_rows.hpp"
#include "stage_plan/stage_join_source.hpp"
#include "stage_plan/stage_region_shape.hpp"
#include "stage_plan/stage_row_errors.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cugeo/geometry/cuda/api.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// The input an expression reads: 1 = left, 2 = right, 0 = none or both.
int reads(StagePlan const& plan, std::size_t expression, std::size_t left_fields) {
  bool left = false;
  bool right = false;
  for (auto const ordinal : field_leaves(plan, expression)) {
    (ordinal < left_fields ? left : right) = true;
  }
  return left == right ? 0 : (left ? 1 : 2);
}

// The same per-row geometry, aligned the same way (the join's prepared
// region operand).
bool same_rows(GeometryColumn const& a, GeometryColumn const& b) noexcept {
  return !a.constant && !b.constant && !a.null_constant && !b.null_constant &&
         !a.unavailable && !b.unavailable && a.carried == b.carried &&
         a.handle == b.handle && a.base_first_row == b.base_first_row && a.rows == b.rows &&
         a.lineage == b.lineage;
}

}

IndexedResiduals::IndexedResiduals(StagePlan const& plan,
                                   std::vector<std::size_t> const& residuals,
                                   bool point_reads_left, std::size_t left_fields)
    : plan_(plan),
      point_reads_left_(point_reads_left),
      left_fields_(left_fields) {
  auto const point_side = point_reads_left ? 1 : 2;
  for (auto const residual : residuals) {
    auto const& value = plan.expressions()[residual];
    if (value.kind != ExprKind::kCall || !is_spatial_predicate(value.call)) continue;
    auto const operands = plan.call_arguments(value);
    auto const& first = plan.expressions()[operands[0]];
    auto const& second = plan.expressions()[operands[1]];
    if (first.constant || second.constant) continue;
    auto const first_reads = reads(plan, operands[0], left_fields);
    auto const second_reads = reads(plan, operands[1], left_fields);
    if (first_reads == 0 || second_reads == 0 || first_reads == second_reads) continue;
    Candidate candidate;
    candidate.residual = residual;
    candidate.call = value.call;
    candidate.point_first = first_reads == point_side;
    candidate.point_operand = candidate.point_first ? operands[0] : operands[1];
    candidate.region_operand = candidate.point_first ? operands[1] : operands[0];
    if (value.call == Call::kDWithin) {
      auto const& distance = plan.expressions()[operands[2]];
      if (distance.kind != ExprKind::kLiteral) continue;
      auto const& op = plan.operation(distance.op_index);
      auto const radius = std::bit_cast<double>(op.value_bits);
      // A NULL, negative or non-finite radius keeps the per-pair evaluation
      // (its NULL result or its error).
      if (op.value_valid == 0 || !std::isfinite(radius) || radius < 0) continue;
      candidate.radius = radius;
    }
    candidates_.push_back(candidate);
  }
}

std::optional<IndexedResiduals::Served> IndexedResiduals::serve(
    Env& env, Candidate const& candidate, Frame const& point_input, Frame const& region_input,
    GeometryColumn const& region_geometry) const {
  auto const region_frame = operand_frame(region_input, !point_reads_left_, left_fields_);
  auto const point_frame = operand_frame(point_input, point_reads_left_, left_fields_);
  if (reads_rejected_rows(env.plan, candidate.region_operand, region_frame) ||
      reads_rejected_rows(env.plan, candidate.point_operand, point_frame)) {
    return std::nullopt;
  }
  auto const region_value = evaluate(env, candidate.region_operand, region_frame);
  if (region_value.kind != Column::Kind::kGeometry ||
      !same_rows(region_value.geometry, region_geometry)) {
    return std::nullopt;
  }
  auto point_value = evaluate(env, candidate.point_operand, point_frame);
  if (point_value.kind != Column::Kind::kGeometry) return std::nullopt;
  if (point_value.geometry.constant || point_value.geometry.unavailable) return std::nullopt;
  Served served;
  // No non-NULL, non-EMPTY Point: the predicate is never TRUE.
  if (point_value.geometry.null_constant || point_value.geometry.family_mask == 0) return served;
  auto operand = point_operand_or_decline(env, point_value.geometry, point_input);
  if (!operand.has_value()) return std::nullopt;
  point_value.geometry = std::move(*operand);
  auto const& points = point_value.geometry;
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("inspect spatial join residual Points");
  auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, points.handle, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "inspect spatial join residual Points");
  }
  // A CRS mismatch is raised by the per-pair evaluation, in SQL order.
  if (info.identity.srid != regions_->info().region_identity.srid) return std::nullopt;
  served.points = point_value;
  served.identity = info.identity;
  served.point_rows = geometry_rows(env, point_input, points);
  return served;
}

std::vector<std::size_t> const& IndexedResiduals::prepare_run(
    Env& env, std::span<std::size_t const> residuals, Frame const& point_input,
    Frame const& region_input,
    GeometryColumn const& region_geometry, RegionIndex const& regions,
    std::uint64_t pair_bound) {
  served_.clear();
  evaluated_.clear();
  regions_ = &regions;
  pair_bound_ = pair_bound;
  std::vector<bool> indexed(residuals.size(), false);
  for (std::size_t c = 0; c < candidates_.size(); ++c) {
    auto const& candidate = candidates_[c];
    auto served = serve(env, candidate, point_input, region_input, region_geometry);
    if (!served.has_value()) continue;
    served->candidate = c;
    for (std::size_t k = 0; k < residuals.size(); ++k) {
      if (residuals[k] == candidate.residual) indexed[k] = true;
    }
    served_.push_back(std::move(*served));
  }
  for (std::size_t k = 0; k < residuals.size(); ++k) {
    if (!indexed[k]) evaluated_.push_back(residuals[k]);
  }
  return evaluated_;
}

std::unique_ptr<::cudf::column> IndexedResiduals::holds(Env& env, Served const& served,
                                                      ::cudf::column_view points,
                                                      ::cudf::column_view regions) const {
  auto const& candidate = candidates_[served.candidate];
  // Each pair's (second Point row, region row) key, and the batch's distinct
  // keys and second Points.
  auto const rows = served.point_rows->view();
  auto const probe = pair_keys(points, regions, &rows, 0, env.stream, env.mr);
  auto const set = key_set(probe->view(), env.stream, env.mr);
  auto flags = constant_column(::cudf::data_type{::cudf::type_id::BOOL8}, 0, set.keys->size(),
                               env.stream, env.mr);
  // Only the batch's second Points are classified, each once.
  auto const domain = rows_domain(env, served.points.geometry, served.identity, set.points->view());
  auto const& index = *regions_;
  auto const operation = spatial_operation(candidate.call);
  auto const source =
      candidate.radius.has_value()
          ? cursor_source(env, domain, index.index(), index.info(),
                          PairRequest{operation, std::uint32_t{CUGEO_GEOMETRY_CUDA_POINT_REGION},
                                      candidate.radius},
                          0)
          : classified_source(env.retained_leases, domain, index.index(), index.info(),
                              candidate.point_first ? operation
                                                    : point_first_operation(operation),
                              pair_bound_);
  // A slice holds at most the pairs its Points and regions can form, the
  // page bound, and an INT32 column: the pair cursor reserves its whole
  // capacity up front, so an unbounded request is admitted only after
  // halvings.
  constexpr auto kMaximum = static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max());
  auto const region_rows = std::max<std::uint64_t>(1, index.info().rows);
  auto const formable =
      domain.rows > kMaximum / region_rows ? kMaximum : domain.rows * region_rows;
  auto capacity = std::clamp<std::uint64_t>(std::min(pair_bound_, formable), 1, kMaximum);
  auto const distinct = set.points->view();
  auto& telemetry = env.spatial_join;
  ++telemetry.indexed_residual_batches;
  telemetry.indexed_residual_points += domain.rows;
  for (;;) {
    auto batch = source->next(env, capacity);
    if (!batch.has_value()) break;
    auto const produced = static_cast<std::uint64_t>(batch->points->size());
    if (produced == 0) continue;
    telemetry.indexed_residual_pairs += produced;
    telemetry.indexed_residual_max_pairs =
        std::max(telemetry.indexed_residual_max_pairs, produced);
    mark_keys(batch->points->view(), batch->regions->view(), distinct, set.keys->view(),
              flags->mutable_view(), env.stream);
  }
  return flagged_keys(set.keys->view(), flags->view(), probe->view(), env.stream, env.mr);
}

void IndexedResiduals::filter(Env& env, std::unique_ptr<::cudf::column>& points,
                              std::unique_ptr<::cudf::column>& regions) const {
  for (auto const& served : served_) {
    auto const before = static_cast<std::uint64_t>(points->size());
    if (before == 0) return;
    if (served.point_rows == nullptr) {
      points = ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32});
      regions = ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32});
    } else {
      auto const mask = holds(env, served, points->view(), regions->view());
      auto kept = cudf_compat::apply_retention_mask(
          ::cudf::table_view{{points->view(), regions->view()}}, mask->view(), env.stream, env.mr);
      auto columns = kept->release();
      points = std::move(columns[0]);
      regions = std::move(columns[1]);
    }
    env.spatial_join.indexed_residual_rejects +=
        before - static_cast<std::uint64_t>(points->size());
  }
}

}
