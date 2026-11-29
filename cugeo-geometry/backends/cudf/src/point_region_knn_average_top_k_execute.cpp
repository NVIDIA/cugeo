// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_failure.hpp"
#include "point_region_knn_average_top_k.hpp"
#include "point_region_knn_average_top_k_internal.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "cudf_compat.hpp"
#include "ordered_limit.hpp"
#include "point_region_knn_average_top_k_kernels.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {

using namespace point_region_knn_average;

namespace {

bool geometry_identity_nonzero(cugeo_geometry_cuda_geometry_identity const& value) noexcept
{
  return value.hi != 0 || value.lo != 0;
}

void require_ops(PointRegionKnnSpatialOps const& ops,
                 PointRegionKnnLeaseQuarantine const& quarantine,
                 bool selected)
{
  if (ops.geometry_info == nullptr || ops.index_info == nullptr ||
      ops.cursor_create == nullptr ||
      (selected && ops.cursor_create_selected_device == nullptr) ||
      ops.cursor_release == nullptr ||
      ops.cursor_next == nullptr || ops.cursor_cancel == nullptr ||
      ops.cursor_info == nullptr || ops.cursor_telemetry == nullptr ||
      ops.result_release == nullptr || ops.result_info == nullptr ||
      ops.borrow_pairs == nullptr || ops.lease_release == nullptr ||
      quarantine.take == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "point-region KNN operation table");
  }
}

bool has_upper_certificate_ops(PointRegionKnnSpatialOps const& ops) noexcept
{
  return ops.upper_cursor_create != nullptr &&
         ops.upper_cursor_release != nullptr &&
         ops.upper_cursor_next != nullptr &&
         ops.upper_cursor_cancel != nullptr &&
         ops.upper_cursor_info != nullptr &&
         ops.upper_cursor_telemetry != nullptr &&
         ops.borrow_upper != nullptr;
}

std::unique_ptr<::cudf::table> empty_result(
    PointRegionKnnAverageTopKRequest const& request,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  std::vector<::cudf::column_view> maskless_columns;
  maskless_columns.reserve(request.group_key_arity);
  for (auto const& column : *request.query_group_keys) {
    std::vector<::cudf::column_view> children{column.child_begin(),
                                            column.child_end()};
    maskless_columns.emplace_back(column.type(), column.size(), column.head(),
                                  nullptr, 0, column.offset(), children);
  }
  auto empty_keys_view = ::cudf::slice(
      ::cudf::table_view{maskless_columns}, {0, 0}, stream).front();
  auto keys = std::make_unique<::cudf::table>(empty_keys_view, stream, resource);
  auto columns = keys->release();
  columns.push_back(::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::FLOAT64}, 0,
      ::cudf::mask_state::UNALLOCATED, stream, resource));
  return std::make_unique<::cudf::table>(std::move(columns));
}

void reset_exact_telemetry_for_fallback(
    PointRegionKnnAverageTopKTelemetry& telemetry)
{
  telemetry.discarded_exact_query_rows = checked_add(
      telemetry.discarded_exact_query_rows, telemetry.exact_query_rows,
      "discarded KNN AVG exact query rows");
}

}

PointRegionKnnAverageTopKResult execute_point_region_knn_average_top_k(
    PointRegionKnnAverageTopKRequest const& request,
    ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource,
    CheckedGatherLifetimeOps const& gather_lifetime,
    PointRegionKnnLeaseQuarantine const& lease_quarantine,
    PointRegionKnnSpatialOps const& spatial_ops,
    NativeRelationalOps const& relational_ops)
{
  auto const checked = preflight_point_region_knn_average_top_k(request);
  // Every per-row temporary of a call (key sort, group state, retained
  // certificates, selections, libcudf scratch) comes from a pool over the
  // query resource, so a chunk pays a few large upstream allocations instead
  // of one synchronous allocate/free pair per buffer. Only the result and
  // the quarantinable checked-gather storage use the query resource
  // directly, since they may outlive this call.
  std::optional<rmm::mr::pool_memory_resource> call_pool;
  if (request.scratch_resource == nullptr) call_pool.emplace(query_resource, 0);
  rmm::device_async_resource_ref const scratch =
      request.scratch_resource != nullptr
          ? *request.scratch_resource
          : rmm::device_async_resource_ref{*call_pool};
  require_ops(spatial_ops, lease_quarantine,
              request.cursor_drain_plan != nullptr);
  PointRegionKnnAverageTopKResult output;
  // Profile laps: each closes the interval since the previous one on retired
  // device work, so consecutive sub-stages cover the whole call.
  auto lap_started = std::chrono::steady_clock::now();
  auto lap = [&](double& field) {
    if (!request.collect_timing) return;
    require_cuda(cudaStreamSynchronize(execution_stream.get()),
                 "retire profiled point-region KNN stage");
    auto const now = std::chrono::steady_clock::now();
    field += std::chrono::duration<double, std::milli>(now - lap_started)
                 .count();
    lap_started = now;
  };

  auto query_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(spatial_ops.geometry_info(
                      spatial_ops.state, request.spatial_context,
                      request.query_points, &query_info, &diagnostic),
                  diagnostic, "inspect point-region KNN query geometry");
  if (query_info.provider != request.provider ||
      query_info.kind != CUGEO_GEOMETRY_CUDA_POINT ||
      query_info.rows != request.query_rows ||
      !geometry_identity_nonzero(query_info.identity)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                      "point-region KNN query geometry identity");
  }

  auto target_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(spatial_ops.geometry_info(
                      spatial_ops.state, request.spatial_context,
                      request.target_regions, &target_info, &diagnostic),
                  diagnostic, "inspect point-region KNN target geometry");
  auto* const target_index = request.target_index;
  auto index_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(spatial_ops.index_info(spatial_ops.state, target_index,
                                         &index_info, &diagnostic),
                  diagnostic, "inspect point-region KNN target index");
  if (index_info.provider != request.provider ||
      index_info.rows != request.target_rows ||
      !geometry_identity_nonzero(index_info.region_identity) ||
      index_info.key_version_hi != target_info.identity.hi ||
      index_info.key_version_lo != target_info.identity.lo) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                      "point-region KNN target index identity");
  }
  // Every cursor of this call reuses the index once more; the provider
  // counts the earlier calls' cursors too.
  auto const reused = [base = index_info.reuse_count](std::uint64_t count) {
    return checked_add(base, count, "point-region KNN target index reuse");
  };
  auto const automatic_branch_candidate =
      request.cursor_drain_plan == nullptr &&
      request.distance_mode == CUGEO_GEOMETRY_CUDA_KNN_PLANAR && request.k >= 1 &&
      request.limit > 0 &&
      request.query_rows >= request.limit &&
      // The v1 capability table predates the private certificate result kind.
      // CUDA-CPP is the only provider whose exact fixed-k and conservative
      // upper-certificate implementations are shipped as one authority.
      request.provider == CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP &&
      spatial_ops.cursor_create_selected_device != nullptr &&
      has_upper_certificate_ops(spatial_ops);
  auto const composed_selected = request.cursor_drain_plan != nullptr &&
                                 request.cursor_drain_plan->domain_count == 2;
  auto group_state = build_group_state(
      request, automatic_branch_candidate || composed_selected,
      execution_stream, scratch);
  lap(output.telemetry_.group_state_ms);
  if (composed_selected && request.query_rows != 0 &&
      (group_state == nullptr ||
       static_cast<std::uint64_t>(group_state->keys->num_rows()) !=
           request.query_rows)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "point-region KNN selected domains require injective "
                      "group keys");
  }
  auto capacity = request.page_capacity;
  std::uint64_t evaluated_query_rows{};
  std::uint64_t expected_final_index_reuse{};
  std::uint64_t expected_nearest_index_reuse{};
  auto run_exhaustive = request.cursor_drain_plan == nullptr;

  auto const groups =
      group_state == nullptr
          ? std::uint64_t{0}
          : static_cast<std::uint64_t>(group_state->keys->num_rows());
  auto const injective_groups =
      request.query_rows != 0 && groups == request.query_rows;
  if (automatic_branch_candidate && groups >= request.limit) {
    output.telemetry_.branch_bound_admitted = 1;
    // A certificate pass retains every row's ranking score (8 bytes a row,
    // row = position), negated for ASC so larger scores rank first. DESC
    // seeds and prunes on one UPPER pass; only a refinement re-certifies the
    // survivors. ASC seeds on a cheap UPPER pass, then prunes on a LOWER pass
    // whose walk stops at a range the seeds' threshold implies.
    rmm::device_buffer retained_bounds{
        checked_multiply(request.query_rows, sizeof(double),
                         "KNN AVG retained certificate bytes"),
        execution_stream, scratch};
    auto* scores = static_cast<double*>(retained_bounds.data());
    // Groups of several rows rank, seed and prune as units through their
    // first rows; each exact pass evaluates all rows of its groups.
    std::optional<GroupRanking> ranking;
    if (!injective_groups) {
      ranking.emplace(request, *group_state, execution_stream, scratch);
    }
    auto const certify = [&](std::uint32_t direction, double lower_range,
                             std::uint64_t index_reuse) {
      PointRegionKnnCursorDomain const certificate_domain{
          0, request.query_rows, nullptr};
      auto const certificates = drain_point_region_knn_upper_cursor(
          request, certificate_domain, direction, 0, lower_range, query_info,
          index_info, target_index, reused(index_reuse), execution_stream,
          lease_quarantine, spatial_ops,
          [&](cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view const& view,
              std::uint64_t first_query) {
            retain_certificate_page(
                request, view, direction, first_query, nullptr,
                request.query_rows,
                ranking.has_value()
                    ? static_cast<double*>(ranking->row_scores.data())
                    : scores,
                *group_state, execution_stream);
          },
          output.telemetry_);
      output.telemetry_.certificate_provider = certificates.provider;
      ++output.telemetry_.certificate_passes;
      output.telemetry_.certificate_rows += request.query_rows;
      output.telemetry_.certificate_pages += certificates.pages;
      if (ranking.has_value()) {
        rank_knn_groups(request, *group_state, scores, *ranking,
                        execution_stream);
      }
    };
    certify(CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER, 0.0, 1);
    auto const evaluate = [&](std::uint64_t const* rows, std::uint64_t count,
                              std::uint64_t index_reuse,
                              std::uint32_t domain_ordinal) {
      std::optional<KnnSurvivors> members;
      if (ranking.has_value()) {
        members = expand_knn_groups(*group_state, *ranking, rows, count, true,
                                    execution_stream, scratch);
        rows = static_cast<std::uint64_t const*>(members->rows.data());
        count = members->count;
      }
      if (count == 0) return count;
      auto const selection =
          knn_row_selection(request, rows, count, execution_stream);
      PointRegionKnnCursorDomain const domain{0, count, &selection};
      drain_point_region_knn_cursor(
          request, checked, domain, query_info, index_info, target_index,
          group_state.get(), capacity, execution_stream, query_resource,
          scratch, gather_lifetime, lease_quarantine, spatial_ops,
          relational_ops, reused(index_reuse), domain_ordinal,
          output.telemetry_);
      return count;
    };
    auto const seed_count =
        point_region_knn_seed_rows(groups, request.limit);
    auto sorted_seeds = select_knn_upper_seeds(
        scores, request.query_rows, seed_count, execution_stream,
        scratch);
    lap(output.telemetry_.certificate_ms);
    auto const seed_rows_view = sorted_seeds->view().column(0);
    auto const* const seed_rows = seed_rows_view.data<std::uint64_t>();
    auto const seed_members = evaluate(seed_rows, seed_count, 2, 1);
    evaluated_query_rows = seed_members;
    output.telemetry_.exact_query_rows = seed_members;
    output.telemetry_.seed_rows = seed_members;
    output.telemetry_.index_reuse_count = 2;

    auto threshold = derive_seed_threshold(
        *group_state, seed_rows, seed_count,
        request.limit, request.average_descending, execution_stream,
        scratch);
    // A finite earlier-chunk winner tightens the threshold: a floor for DESC
    // (max), a ceiling for ASC (min). A non-finite one never prunes.
    auto const with_floor = [&](double value) {
      if (!std::isfinite(request.pruning_floor)) return value;
      return request.average_descending
                 ? std::max(value, request.pruning_floor)
                 : std::min(value, request.pruning_floor);
    };
    if (threshold.has_value()) threshold = with_floor(*threshold);
    lap(output.telemetry_.exact_ms);
    if (!threshold.has_value()) {
      reset_group_state(*group_state, execution_stream);
      // The exhaustive drain below folds every row again.
      if (auto* const kept = request.exact_pairs; kept != nullptr) {
        kept->count = 0;
        kept->overflowed = false;
        kept->query_rows.clear();
        kept->target_rows.clear();
        kept->distances.clear();
      }
      reset_exact_telemetry_for_fallback(output.telemetry_);
      expected_final_index_reuse = 3;
    } else {
      auto const oriented = [&](double value) {
        return request.average_descending ? value : -value;
      };
      std::uint64_t index_reuse = 2;
      // The seeds' exact pass is the last nearest cursor until a later
      // exact pass; certificate passes reuse the index too.
      std::uint64_t nearest_index_reuse = index_reuse;
      if (!request.average_descending) {
        certify(CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER,
                point_region_knn_lower_range(request, *threshold),
                ++index_reuse);
      }
      auto survivors = select_knn_survivors(
          scores, request.query_rows, seed_rows, seed_count,
          seed_count, oriented(*threshold), execution_stream, scratch);
      std::uint32_t domain_ordinal = 1;
      // Refined seeds: rows exactly evaluated, and groups (their first rows).
      std::uint64_t refined_seed_count{};
      std::uint64_t refined_seed_groups{};
      // Every exactly evaluated seed (group first) row, for the threshold;
      // the last round is excluded from the survivors, and every evaluated
      // row is demoted before the next round.
      rmm::device_buffer evaluated{
          checked_multiply(seed_count, sizeof(std::uint64_t),
                           "KNN AVG evaluated seed bytes"),
          execution_stream, scratch};
      require_cuda(cudaMemcpyAsync(evaluated.data(), seed_rows, evaluated.size(),
                                   cudaMemcpyDeviceToDevice, execution_stream.get()),
                   "retain KNN AVG evaluated seed rows");
      auto const* round_rows = seed_rows;
      auto round_count = seed_count;
      std::unique_ptr<::cudf::table> round_seeds;
      // More survivors than seeds means the threshold is loose for these
      // certificates: tighter UPPER certificates for the survivors (every
      // row of their groups) choose one more round of seeds, whose exact
      // AVGs tighten it. LOWER certificates have no tighter form, but ASC
      // seeded on UPPER: one round of seeds ranked by LOWER tightens it.
      for (std::uint32_t const flags :
           {std::uint32_t{CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT},
            std::uint32_t{CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT | CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES}}) {
        if (survivors.count <= seed_count ||
            (!request.average_descending && refined_seed_groups != 0)) {
          break;
        }
        lap(output.telemetry_.certificate_ms);
        auto const* const evaluated_rows =
            static_cast<std::uint64_t const*>(evaluated.data());
        auto const evaluated_groups = evaluated.size() / sizeof(std::uint64_t);
        if (request.average_descending) {
          refine_knn_survivor_scores(
              request, survivors, flags, evaluated_rows, evaluated_groups,
              query_info, index_info, target_index, reused(++index_reuse),
              execution_stream, lease_quarantine, spatial_ops, scores,
              *group_state, ranking.has_value() ? &*ranking : nullptr,
              scratch, output.telemetry_);
        } else {
          demote_knn_rows(request, evaluated_rows, evaluated_groups, scores,
                          *group_state, execution_stream);
        }
        round_count = std::min(seed_count, survivors.count);
        round_seeds = select_knn_upper_seeds(
            scores, request.query_rows, round_count, execution_stream,
            scratch);
        lap(output.telemetry_.certificate_ms);
        round_rows = round_seeds->view().column(0).data<std::uint64_t>();
        auto const round_members =
            evaluate(round_rows, round_count, ++index_reuse, ++domain_ordinal);
        nearest_index_reuse = index_reuse;
        evaluated_query_rows = checked_add(evaluated_query_rows, round_members,
                                           "KNN AVG refined seed rows");
        refined_seed_count = checked_add(refined_seed_count, round_members,
                                         "KNN AVG refined seed rows");
        refined_seed_groups += round_count;
        auto const evaluated_count = seed_count + refined_seed_groups;
        rmm::device_buffer all{
            checked_multiply(evaluated_count, sizeof(std::uint64_t),
                             "KNN AVG evaluated seed bytes"),
            execution_stream, scratch};
        auto* all_rows = static_cast<std::uint64_t*>(all.data());
        require_cuda(cudaMemcpyAsync(all_rows, evaluated.data(), evaluated.size(),
                                     cudaMemcpyDeviceToDevice, execution_stream.get()),
                     "retain KNN AVG evaluated seed rows");
        require_cuda(cudaMemcpyAsync(all_rows + evaluated.size() / sizeof(std::uint64_t),
                                     round_rows, round_count * sizeof(std::uint64_t),
                                     cudaMemcpyDeviceToDevice, execution_stream.get()),
                     "retain KNN AVG evaluated seed rows");
        evaluated = std::move(all);
        // Every round is exact, so the limit-th best AVG among all of them
        // is a threshold too, never worse than an earlier one.
        if (auto const refined = derive_seed_threshold(
                *group_state, all_rows, evaluated_count, request.limit,
                request.average_descending, execution_stream, scratch);
            refined.has_value()) {
          threshold = request.average_descending
                          ? std::max(*threshold, with_floor(*refined))
                          : std::min(*threshold, with_floor(*refined));
        }
        lap(output.telemetry_.exact_ms);
        survivors = select_knn_survivors(
            scores, request.query_rows, round_rows, round_count,
            evaluated_count, oriented(*threshold), execution_stream, scratch);
      }
      output.telemetry_.refined_seed_rows = refined_seed_count;
      output.telemetry_.pruning_threshold = *threshold;
      output.telemetry_.threshold_equal_rows = survivors.threshold_equal;
      lap(output.telemetry_.certificate_ms);
      std::uint64_t survivor_count{};
      if (survivors.count != 0) {
        survivor_count = evaluate(
            static_cast<std::uint64_t const*>(survivors.rows.data()),
            survivors.count, index_reuse + 1, domain_ordinal + 1);
        if (survivor_count != 0) nearest_index_reuse = ++index_reuse;
        evaluated_query_rows = checked_add(
            evaluated_query_rows, survivor_count,
            "KNN AVG exact branch rows");
      }
      output.telemetry_.survivor_rows = survivor_count;
      output.telemetry_.pruned_rows = request.query_rows - evaluated_query_rows;
      output.telemetry_.groups = groups;
      output.telemetry_.pruned_groups =
          groups - seed_count - refined_seed_groups - survivors.count;
      expected_final_index_reuse = index_reuse;
      expected_nearest_index_reuse = nearest_index_reuse;
      output.telemetry_.exact_query_rows = evaluated_query_rows;
      output.telemetry_.index_reuse_count = expected_final_index_reuse;
      output.telemetry_.branch_bound_used = 1;
      run_exhaustive = false;
    }
  }

  if (request.cursor_drain_plan != nullptr) {
    run_exhaustive = false;
    auto const* domains = request.cursor_drain_plan->domains.data();
    auto const domain_count = request.cursor_drain_plan->domain_count;
    for (std::uint32_t run = 0; run < domain_count; ++run) {
      auto const expected_index_reuse = static_cast<std::uint64_t>(run) + 1;
      drain_point_region_knn_cursor(
          request, checked, domains[run], query_info, index_info, target_index,
          group_state.get(), capacity, execution_stream, query_resource, scratch,
          gather_lifetime, lease_quarantine, spatial_ops, relational_ops,
          reused(expected_index_reuse), composed_selected ? run + 1 : 0,
          output.telemetry_);
      evaluated_query_rows = checked_add(
          evaluated_query_rows, domains[run].query_count,
          "point-region KNN evaluated query rows");
    }
    expected_final_index_reuse = domain_count;
    expected_nearest_index_reuse = domain_count;
    output.telemetry_.exact_query_rows = evaluated_query_rows;
    output.telemetry_.index_reuse_count = expected_final_index_reuse;
  } else if (run_exhaustive) {
    if (group_state == nullptr && request.query_rows != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "missing exhaustive KNN AVG state");
    }
    PointRegionKnnCursorDomain const exhaustive_domain{0, request.query_rows,
                                                       nullptr};
    auto const expected_index_reuse = expected_final_index_reuse == 0
                                          ? std::uint64_t{1}
                                          : expected_final_index_reuse;
    drain_point_region_knn_cursor(
        request, checked, exhaustive_domain, query_info, index_info,
        target_index, group_state.get(), capacity, execution_stream,
        query_resource, scratch, gather_lifetime, lease_quarantine, spatial_ops,
        relational_ops, reused(expected_index_reuse), 0, output.telemetry_);
    evaluated_query_rows = checked_add(
        evaluated_query_rows, request.query_rows,
        "point-region KNN physical exact query rows");
    expected_final_index_reuse = expected_index_reuse;
    expected_nearest_index_reuse = expected_index_reuse;
    output.telemetry_.exact_query_rows = evaluated_query_rows;
    output.telemetry_.index_reuse_count = expected_index_reuse;
  }
  lap(output.telemetry_.exact_ms);
  output.telemetry_.final_page_capacity = capacity;
  auto const classified_empty_pages = checked_add(
      output.telemetry_.empty_active_pages,
      output.telemetry_.empty_terminal_pages,
      "point-region KNN classified empty page count");
  auto const classified_pages = checked_add(
      classified_empty_pages, output.telemetry_.nonempty_pages,
      "point-region KNN classified page count");
  auto const& provider = output.telemetry_.provider;
  if (output.telemetry_.pages != classified_pages ||
      output.telemetry_.checked_gather_calls !=
          output.telemetry_.nonempty_pages ||
      output.telemetry_.checked_gather_rows !=
          output.telemetry_.emitted_rows ||
      output.telemetry_.emitted_rows !=
          output.telemetry_.neighbor_occurrences ||
      provider.first_query != 0 ||
      provider.query_count != evaluated_query_rows ||
      provider.completed_query_rows != evaluated_query_rows ||
      provider.index_reuse_count != reused(expected_nearest_index_reuse) ||
      provider.emitted_pairs != output.telemetry_.neighbor_occurrences ||
      provider.maximum_emitted_page_rows !=
          output.telemetry_.maximum_page_rows ||
      provider.provider != request.provider ||
      provider.distance_mode != request.distance_mode ||
      provider.k != request.k || provider.index_preparation_count != 1) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN provider telemetry mismatch");
  }

  if (output.telemetry_.neighbor_occurrences == 0) {
    output.table_ = empty_result(request, execution_stream, query_resource);
    lap(output.telemetry_.finalize_ms);
    return output;
  }
  if (group_state == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "missing point-region KNN AVG state");
  }
  auto const transition_status = read_device_u32(
      group_state->status.data(), execution_stream,
      "read ordered PostgreSQL Float64 AVG status");
  require_average_transitions(transition_status,
                              "point-region KNN PostgreSQL Float64 AVG state");

  auto const grouped_rows = group_state->keys->num_rows();
  auto selected_groups = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::INT32}, grouped_rows,
      ::cudf::mask_state::UNALLOCATED, execution_stream, scratch);
  auto selected_averages = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::FLOAT64}, grouped_rows,
      ::cudf::mask_state::UNALLOCATED, execution_stream, scratch);
  rmm::device_buffer selected_count{sizeof(std::uint64_t), execution_stream,
                                    scratch};
  std::uint64_t selection_scratch_bytes{};
  auto launch = cugeo_geometry_cudf_query_select_postgresql_float8_average_scratch(
      static_cast<std::uint64_t>(grouped_rows), &selection_scratch_bytes,
      reinterpret_cast<void*>(execution_stream.get()));
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      selection_scratch_bytes > std::numeric_limits<std::size_t>::max()) {
    throw StatusError(
        launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : launch,
        "query point-region KNN AVG selection scratch");
  }
  rmm::device_buffer selection_scratch{
      static_cast<std::size_t>(selection_scratch_bytes), execution_stream,
      scratch};
  launch = cugeo_geometry_cudf_launch_select_postgresql_float8_average_groups(
      static_cast<double const*>(group_state->counts.data()),
      static_cast<std::uint64_t>(grouped_rows),
      selected_groups->mutable_view().data<std::int32_t>(),
      static_cast<std::uint64_t*>(selected_count.data()),
      selection_scratch.data(), selection_scratch_bytes,
      reinterpret_cast<void*>(execution_stream.get()));
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(launch,
                      "launch point-region KNN AVG selection");
  }
  auto const selected_rows = read_device_u64(
      selected_count.data(), execution_stream,
      "read point-region KNN selected count");
  if (selected_rows == 0 ||
      selected_rows > static_cast<std::uint64_t>(grouped_rows)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN AVG selection state");
  }
  finalize_selected_averages(
      *group_state, selected_groups->view().data<std::int32_t>(),
      selected_rows, selected_averages->mutable_view().data<double>(),
      execution_stream, scratch);
  auto const finalization_status = read_device_u32(
      group_state->status.data(), execution_stream,
      "read point-region KNN finalization status");
  if (finalization_status != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN AVG finalization state");
  }
  output.telemetry_.grouped_rows = selected_rows;

  auto selected_group_view = ::cudf::slice(
      selected_groups->view(),
      {0, static_cast<::cudf::size_type>(selected_rows)}, execution_stream);
  auto selected_key_table = cudf_compat::gather(
      group_state->keys->view(), selected_group_view.front(),
      ::cudf::out_of_bounds_policy::DONT_CHECK,
      ::cudf::negative_index_policy::NOT_ALLOWED, execution_stream,
      scratch, scratch);
  auto selected_average_view = ::cudf::slice(
      selected_averages->view(),
      {0, static_cast<::cudf::size_type>(selected_rows)}, execution_stream);
  if (selected_key_table == nullptr || selected_group_view.size() != 1 ||
      selected_average_view.size() != 1 ||
      selected_key_table->num_rows() !=
          static_cast<::cudf::size_type>(selected_rows)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN selected group shape");
  }
  auto averages = std::make_unique<::cudf::column>(
      selected_average_view.front(), execution_stream, scratch);
  auto columns = selected_key_table->release();
  columns.push_back(std::move(averages));
  auto unordered = std::make_unique<::cudf::table>(std::move(columns));
  auto const unordered_rows =
      static_cast<::cudf::size_type>(selected_rows);
  std::vector<::cudf::size_type> order_columns;
  std::vector<::cudf::order> directions;
  std::vector<::cudf::null_order> null_precedence;
  order_columns.reserve(request.group_key_arity + 1);
  directions.reserve(request.group_key_arity + 1);
  null_precedence.reserve(request.group_key_arity + 1);
  order_columns.push_back(static_cast<::cudf::size_type>(
      request.group_key_arity));
  // The AVG is never NULL, so its null placement is immaterial.
  directions.push_back(request.average_descending ? ::cudf::order::DESCENDING
                                                  : ::cudf::order::ASCENDING);
  null_precedence.push_back(::cudf::null_order::BEFORE);
  for (std::uint32_t key = 0; key < request.group_key_arity; ++key) {
    auto const key_order = request.key_orders.empty()
                               ? PointRegionKnnKeyOrder{}
                               : request.key_orders[key];
    order_columns.push_back(static_cast<::cudf::size_type>(key));
    directions.push_back(key_order.descending ? ::cudf::order::DESCENDING
                                              : ::cudf::order::ASCENDING);
    // libcudf null_order is relative to the sort direction: BEFORE places
    // NULLs first for ASC and last for DESC.
    null_precedence.push_back(
        key_order.nulls_first != key_order.descending
            ? ::cudf::null_order::BEFORE
            : ::cudf::null_order::AFTER);
  }
  auto order = cudf_compat::sorted_order(
      unordered->view().select(order_columns), directions, null_precedence,
      execution_stream, scratch, scratch);
  if (order == nullptr || order->nullable() ||
      order->size() != unordered_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN terminal order");
  }
  auto const final_rows = static_cast<::cudf::size_type>(
      std::min<std::uint64_t>(request.limit,
                              static_cast<std::uint64_t>(unordered_rows)));
  auto selected =
      ::cudf::slice(order->view(), {0, final_rows}, execution_stream);
  if (selected.size() != 1 || selected.front().size() != final_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN terminal slice");
  }
  output.table_ = cudf_compat::gather(
      unordered->view(), selected.front(),
      ::cudf::out_of_bounds_policy::DONT_CHECK,
      ::cudf::negative_index_policy::NOT_ALLOWED, execution_stream,
      query_resource, scratch);
  if (output.table_ == nullptr ||
      output.table_->num_columns() !=
          static_cast<::cudf::size_type>(request.group_key_arity + 1) ||
      output.table_->num_rows() != final_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN terminal result");
  }
  output.telemetry_.final_rows = static_cast<std::uint64_t>(final_rows);
  lap(output.telemetry_.finalize_ms);
  return output;
}

}
