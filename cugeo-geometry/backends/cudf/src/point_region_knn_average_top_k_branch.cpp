// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_failure.hpp"
#include "point_region_knn_average_top_k.hpp"
#include "point_region_knn_average_top_k_internal.hpp"

#include "checked.hpp"
#include "ordered_limit.hpp"
#include "point_region_knn_average_top_k_kernels.hpp"
#include "spatial_status.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

namespace cugeo::geometry::cudf::detail::point_region_knn_average {

void retain_certificate_page(
    PointRegionKnnAverageTopKRequest const& request,
    cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view const& view,
    std::uint32_t direction, std::uint64_t first_position,
    std::uint64_t const* selected, std::uint64_t domain_rows, double* scores,
    GroupState& state, ::cuda::stream_ref stream)
{
  require_cuda(cudaMemsetAsync(state.row_validation_status.data(), 0,
                               state.row_validation_status.size(), stream.get()),
               "initialize KNN AVG certificate row validation");
  auto const launch = cugeo_geometry_cudf_launch_retain_knn_bound_page(
      view.query_rows, view.bounds, view.length, first_position, selected,
      domain_rows, request.query_rows, direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER,
      !request.average_descending, scores,
      static_cast<std::uint32_t*>(state.row_validation_status.data()),
      reinterpret_cast<void*>(stream.get()));
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      read_device_u32(state.row_validation_status.data(), stream,
                      "read KNN AVG bound row validation") != 0) {
    throw StatusError(
        launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH : launch,
        "KNN AVG bound row identity");
  }
}

cugeo_geometry_cuda_cuda_row_selection_desc knn_row_selection(
    PointRegionKnnAverageTopKRequest const& request,
    std::uint64_t const* rows, std::uint64_t count, ::cuda::stream_ref stream)
{
  cugeo_geometry_cuda_cuda_row_selection_desc selection{};
  selection.struct_size = sizeof(selection);
  selection.count = count;
  selection.rows = rows;
  selection.rows_bytes = checked_multiply(count, sizeof(std::uint64_t),
                                          "KNN AVG row selection bytes");
  selection.cuda_context = request.cuda_context;
  selection.producer_stream = reinterpret_cast<CUstream>(stream.get());
  selection.device_ordinal = request.device_ordinal;
  return selection;
}

// The limit-th best exact AVG among the seeds (largest for DESC, smallest
// for ASC): never better than the final limit-th AVG, so no row certified
// strictly worse can reach the result. A seed without neighbours has no AVG
// and ranks last; fewer than `limit` AVGs leave no threshold.
std::optional<double> derive_seed_threshold(
    GroupState& state, std::uint64_t const* seed_rows,
    std::uint64_t seed_count, std::uint64_t limit, bool descending,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  auto const transition_status = read_device_u32(
      state.status.data(), stream,
      "read seed PostgreSQL Float64 AVG status");
  require_average_transitions(transition_status, "seed PostgreSQL Float64 AVG state");
  auto const groups = static_cast<std::uint64_t>(state.keys->num_rows());
  auto selected_groups = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::INT32},
      static_cast<::cudf::size_type>(seed_count), ::cudf::mask_state::UNALLOCATED,
      stream, resource);
  auto const worst = descending ? -std::numeric_limits<double>::infinity()
                                : std::numeric_limits<double>::infinity();
  ::cudf::numeric_scalar<double> const missing{worst, true, stream, resource};
  auto averages = ::cudf::make_column_from_scalar(
      missing, static_cast<::cudf::size_type>(seed_count), stream, resource);
  auto launch = cugeo_geometry_cudf_launch_gather_knn_seed_groups(
      seed_rows, seed_count,
      static_cast<std::int32_t const*>(state.labels.data()),
      static_cast<std::uint64_t>(state.labels.size() / sizeof(std::int32_t)),
      groups,
      selected_groups->mutable_view().data<std::int32_t>(),
      static_cast<std::uint32_t*>(state.status.data()),
      reinterpret_cast<void*>(stream.get()));
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      read_device_u32(state.status.data(), stream,
                      "read seed group gather status") != 0) {
    throw StatusError(launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE : launch,
                      "gather seed AVG groups");
  }
  finalize_selected_averages(state,
                             selected_groups->view().data<std::int32_t>(),
                             seed_count, averages->mutable_view().data<double>(),
                             stream, resource);
  auto const finalization_status = read_device_u32(
      state.status.data(), stream, "read seed AVG finalization status");
  if (finalization_status != 0 &&
      finalization_status != kPostgreSqlFloat8MissingValue) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "finalize seed PostgreSQL Float64 AVG");
  }
  // Seeds without an AVG kept the worst infinity. The finalization status only
  // reports them; the aggregate itself stays clean.
  require_cuda(cudaMemsetAsync(state.status.data(), 0, state.status.size(), stream.get()),
               "reset seed AVG status");
  std::array<OrderedLimitKey, 1> const order{{
      {0, 0, descending ? ::cudf::order::DESCENDING : ::cudf::order::ASCENDING,
       ::cudf::null_order::AFTER}}};
  ::cudf::table_view values{{averages->view()}};
  auto best = execute_ordered_limit({&values, order, limit, false}, stream,
                                    resource);
  if (best == nullptr || best->num_rows() !=
                             static_cast<::cudf::size_type>(limit)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "seed AVG threshold rows");
  }
  auto scalar = ::cudf::get_element(best->view().column(0),
                                  static_cast<::cudf::size_type>(limit - 1),
                                  stream, resource);
  if (scalar == nullptr || scalar->type().id() != ::cudf::type_id::FLOAT64 ||
      !scalar->is_valid(stream)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "seed AVG threshold scalar");
  }
  auto const threshold =
      static_cast<::cudf::numeric_scalar<double> const&>(*scalar).value(stream);
  if (!std::isfinite(threshold)) return std::nullopt;
  return threshold;
}

// The `seeds` rows ordered first by (ranking score DESC, row ASC), returned
// as (row, score) in ascending row order. Scores are UPPER certificates or
// negated LOWER ones, so the seeds are the rows with the largest UPPER or the
// smallest LOWER bounds. DeviceTopK finds the seeds-th largest score; only
// rows at or above it (the winners plus any ties) are ordered exactly, so no
// full-domain sort is needed.
std::unique_ptr<::cudf::table> select_knn_upper_seeds(
    double const* upper_bounds, std::uint64_t rows, std::uint64_t seeds,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  auto* const cuda_stream = reinterpret_cast<void*>(stream.get());
  std::uint64_t scratch_bytes{};
  auto launch = cugeo_geometry_cudf_query_knn_upper_seed_scratch(rows, seeds,
                                                   &scratch_bytes, cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      scratch_bytes > std::numeric_limits<std::size_t>::max()) {
    throw StatusError(launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : launch,
                      "query KNN AVG seed selection scratch");
  }
  rmm::device_buffer scratch{static_cast<std::size_t>(scratch_bytes), stream,
                             resource};
  rmm::device_buffer count{sizeof(std::uint64_t), stream, resource};
  auto* device_count = static_cast<std::uint64_t*>(count.data());
  launch = cugeo_geometry_cudf_launch_count_knn_upper_seed_candidates(
      upper_bounds, rows, seeds, device_count, scratch.data(), scratch_bytes,
      cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(launch, "count KNN AVG seed candidates");
  }
  auto const candidates = read_device_u64(
      device_count, stream, "read KNN AVG seed candidate count");
  if (candidates < seeds || candidates > rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN AVG seed candidate count");
  }
  auto candidate_rows = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::UINT64},
      static_cast<::cudf::size_type>(candidates), ::cudf::mask_state::UNALLOCATED,
      stream, resource);
  auto candidate_bounds = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::FLOAT64},
      static_cast<::cudf::size_type>(candidates), ::cudf::mask_state::UNALLOCATED,
      stream, resource);
  launch = cugeo_geometry_cudf_launch_select_knn_upper_seed_candidates(
      upper_bounds, rows, seeds, candidates,
      candidate_rows->mutable_view().data<std::uint64_t>(),
      candidate_bounds->mutable_view().data<double>(), device_count,
      scratch.data(), scratch_bytes, cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      read_device_u64(device_count, stream,
                      "read KNN AVG selected seed candidates") != candidates) {
    throw StatusError(launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE : launch,
                      "select KNN AVG seed candidates");
  }
  std::array<OrderedLimitKey, 2> const upper_order{{
      {1, 1, ::cudf::order::DESCENDING, ::cudf::null_order::BEFORE},
      {0, 0, ::cudf::order::ASCENDING, ::cudf::null_order::AFTER}}};
  ::cudf::table_view const candidate_view{
      {candidate_rows->view(), candidate_bounds->view()}};
  auto winners = execute_ordered_limit(
      {&candidate_view, upper_order, seeds, true}, stream, resource);
  if (winners == nullptr || winners->num_columns() != 2 ||
      winners->num_rows() != static_cast<::cudf::size_type>(seeds)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "KNN AVG upper seed cardinality");
  }
  std::array<OrderedLimitKey, 2> const row_order{{
      {0, 0, ::cudf::order::ASCENDING, ::cudf::null_order::AFTER},
      {1, 1, ::cudf::order::DESCENDING, ::cudf::null_order::BEFORE}}};
  auto const winner_view = winners->view();
  return execute_ordered_limit({&winner_view, row_order, seeds, true}, stream,
                               resource);
}

KnnSurvivors select_knn_survivors(double const* scores, std::uint64_t rows,
                                  std::uint64_t const* sorted_seed_rows,
                                  std::uint64_t seed_count,
                                  std::uint64_t excluded_rows,
                                  double oriented_threshold,
                                  ::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref resource)
{
  auto* const cuda_stream = reinterpret_cast<void*>(stream.get());
  std::uint64_t scratch_bytes{};
  auto launch = cugeo_geometry_cudf_query_select_knn_upper_survivors_scratch(
      rows, &scratch_bytes, cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      scratch_bytes > std::numeric_limits<std::size_t>::max()) {
    throw StatusError(launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : launch,
                      "query KNN AVG survivor selection scratch");
  }
  rmm::device_buffer selection_scratch{static_cast<std::size_t>(scratch_bytes),
                                       stream, resource};
  rmm::device_buffer flags{rows, stream, resource};
  rmm::device_buffer counts{2 * sizeof(std::uint64_t), stream, resource};
  auto* device_counts = static_cast<std::uint64_t*>(counts.data());
  launch = cugeo_geometry_cudf_launch_classify_knn_upper_survivors(
      scores, rows, sorted_seed_rows, seed_count, oriented_threshold,
      static_cast<std::uint8_t*>(flags.data()), device_counts,
      device_counts + 1, selection_scratch.data(), scratch_bytes, cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(launch, "classify KNN AVG survivors");
  }
  KnnSurvivors output{
      rmm::device_buffer{0, stream, resource},
      read_device_u64(device_counts, stream, "read KNN AVG survivor count"),
      read_device_u64(device_counts + 1, stream,
                      "read KNN AVG threshold equality count")};
  if (output.count > rows - excluded_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN AVG survivor count");
  }
  output.rows = rmm::device_buffer{
      checked_multiply(output.count, sizeof(std::uint64_t),
                       "KNN AVG survivor selection bytes"),
      stream, resource};
  if (output.count != 0) {
    launch = cugeo_geometry_cudf_launch_select_knn_upper_survivors(
        static_cast<std::uint8_t const*>(flags.data()), rows,
        static_cast<std::uint64_t*>(output.rows.data()), device_counts,
        selection_scratch.data(), scratch_bytes, cuda_stream);
    if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
        read_device_u64(device_counts, stream,
                        "read KNN AVG selected survivor count") !=
            output.count) {
      throw StatusError(
          launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE : launch,
          "select KNN AVG survivors");
    }
  }
  return output;
}

GroupRanking::GroupRanking(PointRegionKnnAverageTopKRequest const& request,
                           GroupState const& state, ::cuda::stream_ref stream,
                           rmm::device_async_resource_ref resource)
    : keys(checked_multiply(static_cast<std::uint64_t>(state.keys->num_rows()),
                            sizeof(std::uint64_t),
                            "KNN group certificate bytes"),
           stream, resource),
      first_rows(keys.size(), stream, resource),
      group_rows(checked_multiply(
                     static_cast<std::uint64_t>(state.keys->num_rows()),
                     sizeof(std::uint32_t), "KNN group row-count bytes"),
                 stream, resource),
      group_flags(group_rows.size(), stream, resource),
      row_flags(request.query_rows, stream, resource),
      flagged(sizeof(std::uint64_t), stream, resource),
      row_scores(checked_multiply(request.query_rows, sizeof(double),
                                  "KNN group row certificate bytes"),
                 stream, resource)
{
  require_cuda(cudaMemsetAsync(group_flags.data(), 0, group_flags.size(), stream.get()),
               "initialize KNN group flags");
  if (request.aggregate != PointRegionKnnAggregate::average) return;
  auto const groups = static_cast<std::uint64_t>(state.keys->num_rows());
  auto* const cuda_stream = reinterpret_cast<void*>(stream.get());
  group_sums = rmm::device_buffer{keys.size(), stream, resource};
  // Only multi-row groups have a mean below their largest score, so only
  // their rows are listed (group_rows counts rows here; ranking resets it).
  std::uint64_t select_bytes{};
  auto launch = cugeo_geometry_cudf_query_knn_wide_group_rows_scratch(
      request.query_rows, &select_bytes, cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(launch, "query KNN wide group scratch");
  }
  rmm::device_buffer wide_rows{
      checked_multiply(request.query_rows, sizeof(std::int32_t),
                       "KNN wide group row bytes"),
      stream, resource};
  {
    rmm::device_buffer select_scratch{select_bytes, stream, resource};
    launch = cugeo_geometry_cudf_launch_knn_wide_group_rows(
        static_cast<std::int32_t const*>(state.labels.data()),
        request.query_rows, groups,
        static_cast<std::uint32_t*>(group_rows.data()),
        static_cast<std::int32_t*>(wide_rows.data()),
        static_cast<std::uint64_t*>(flagged.data()), select_scratch.data(),
        select_scratch.size(), cuda_stream);
    if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      throw StatusError(launch, "select KNN wide group rows");
    }
    members = read_device_u64(flagged.data(), stream,
                              "read KNN wide group row count");
  }
  std::uint64_t scratch_bytes{};
  launch = cugeo_geometry_cudf_query_knn_group_members_scratch(members, groups,
                                                 &scratch_bytes, cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(launch, "query KNN group member scratch");
  }
  if (members == 0) return;
  auto const member_bytes = checked_multiply(members, sizeof(std::int32_t),
                                             "KNN group member bytes");
  member_labels = rmm::device_buffer{member_bytes, stream, resource};
  member_rows = rmm::device_buffer{member_bytes, stream, resource};
  member_sums = rmm::device_buffer{members * sizeof(double), stream, resource};
  member_scratch = rmm::device_buffer{scratch_bytes, stream, resource};
  rmm::device_buffer wide_labels{member_bytes, stream, resource};
  launch = cugeo_geometry_cudf_launch_knn_group_members(
      static_cast<std::int32_t const*>(state.labels.data()), members, groups,
      static_cast<std::int32_t const*>(wide_rows.data()),
      static_cast<std::int32_t*>(wide_labels.data()),
      static_cast<std::int32_t*>(member_labels.data()),
      static_cast<std::int32_t*>(member_rows.data()), member_scratch.data(),
      member_scratch.size(), cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(launch, "list KNN group members");
  }
}

void rank_knn_groups(PointRegionKnnAverageTopKRequest const& request,
                     GroupState const& state, double* scores,
                     GroupRanking& ranking, ::cuda::stream_ref stream)
{
  // A group's bound in ranking scores (UPPER, or negated LOWER): an AVG
  // lies between its rows' AVGs, so its UPPER is their largest and its
  // LOWER their smallest (the largest score either way), and with k pairs
  // a row it is their mean, bounded by their directed-up mean score; a MAX
  // is at least and at most its rows' largest MAX, a MIN at least and at
  // most their smallest MIN.
  auto const average = request.aggregate == PointRegionKnnAggregate::average;
  auto const maximum =
      average || (request.aggregate == PointRegionKnnAggregate::maximum) ==
                     request.average_descending;
  auto const launch = cugeo_geometry_cudf_launch_group_knn_scores(
      static_cast<std::int32_t const*>(state.labels.data()),
      request.query_rows, static_cast<std::uint64_t>(state.keys->num_rows()),
      maximum, average ? request.k : 0,
      static_cast<double const*>(ranking.row_scores.data()), scores,
      static_cast<std::uint64_t*>(ranking.keys.data()),
      static_cast<std::uint64_t*>(ranking.first_rows.data()),
      static_cast<std::uint32_t*>(ranking.group_rows.data()), ranking.members,
      static_cast<std::int32_t const*>(ranking.member_labels.data()),
      static_cast<std::int32_t const*>(ranking.member_rows.data()),
      static_cast<double*>(ranking.member_sums.data()),
      average ? static_cast<double*>(ranking.group_sums.data()) : nullptr,
      ranking.member_scratch.data(), ranking.member_scratch.size(),
      reinterpret_cast<void*>(stream.get()));
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(launch, "rank KNN group certificates");
  }
}

double point_region_knn_lower_range(
    PointRegionKnnAverageTopKRequest const& request, double threshold)
{
  if (!std::isfinite(threshold) || threshold < 0.0) return 0.0;
  // An AVG folds a capped rank as range / k, a MAX or MIN as the range; the
  // relative slack covers the LOWER fold's downward rounding, and the
  // smallest normal keeps a zero threshold's range positive.
  auto const per_rank =
      request.aggregate == PointRegionKnnAggregate::average
          ? threshold * static_cast<double>(request.k)
          : threshold;
  return per_rank * (1.0 + 0x1p-20) + std::numeric_limits<double>::min();
}

KnnSurvivors expand_knn_groups(GroupState& state, GroupRanking& ranking,
                               std::uint64_t const* selected,
                               std::uint64_t count, bool retire,
                               ::cuda::stream_ref stream,
                               rmm::device_async_resource_ref resource)
{
  auto* const cuda_stream = reinterpret_cast<void*>(stream.get());
  auto const rows = static_cast<std::uint64_t>(ranking.row_flags.size());
  auto* const status =
      static_cast<std::uint32_t*>(state.row_validation_status.data());
  auto* const flagged = static_cast<std::uint64_t*>(ranking.flagged.data());
  require_cuda(cudaMemsetAsync(status, 0, sizeof(std::uint32_t), stream.get()),
               "initialize KNN group rows");
  auto launch = cugeo_geometry_cudf_launch_flag_knn_group_rows(
      selected, count, static_cast<std::int32_t const*>(state.labels.data()),
      rows, static_cast<std::uint64_t>(state.keys->num_rows()), retire,
      static_cast<std::uint32_t*>(ranking.group_flags.data()),
      static_cast<std::uint8_t*>(ranking.row_flags.data()), flagged, status,
      cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      read_device_u32(status, stream, "read KNN group row flags") != 0) {
    throw StatusError(launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE : launch,
                      "flag KNN group rows");
  }
  KnnSurvivors output{rmm::device_buffer{0, stream, resource},
                      read_device_u64(flagged, stream, "read KNN group rows"),
                      0};
  if (output.count > rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group row count");
  }
  if (output.count == 0) return output;
  std::uint64_t scratch_bytes{};
  launch = cugeo_geometry_cudf_query_select_knn_upper_survivors_scratch(rows, &scratch_bytes,
                                                          cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      scratch_bytes > std::numeric_limits<std::size_t>::max()) {
    throw StatusError(launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : launch,
                      "query KNN group row selection scratch");
  }
  rmm::device_buffer scratch{static_cast<std::size_t>(scratch_bytes), stream,
                             resource};
  output.rows = rmm::device_buffer{
      checked_multiply(output.count, sizeof(std::uint64_t),
                       "KNN group row selection bytes"),
      stream, resource};
  launch = cugeo_geometry_cudf_launch_select_knn_upper_survivors(
      static_cast<std::uint8_t const*>(ranking.row_flags.data()), rows,
      static_cast<std::uint64_t*>(output.rows.data()), flagged, scratch.data(),
      scratch_bytes, cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      read_device_u64(flagged, stream, "read KNN selected group rows") !=
          output.count) {
    throw StatusError(launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE : launch,
                      "select KNN group rows");
  }
  return output;
}

void demote_knn_rows(PointRegionKnnAverageTopKRequest const& request,
                     std::uint64_t const* evaluated_rows,
                     std::uint64_t evaluated_count, double* scores,
                     GroupState& state, ::cuda::stream_ref stream)
{
  require_cuda(cudaMemsetAsync(state.row_validation_status.data(), 0,
                               state.row_validation_status.size(), stream.get()),
               "initialize KNN AVG demoted row validation");
  auto const launch = cugeo_geometry_cudf_launch_demote_knn_rows(
      evaluated_rows, evaluated_count, request.query_rows, scores,
      static_cast<std::uint32_t*>(state.row_validation_status.data()),
      reinterpret_cast<void*>(stream.get()));
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      read_device_u32(state.row_validation_status.data(), stream,
                      "read KNN AVG demoted row validation") != 0) {
    throw StatusError(launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE : launch,
                      "demote evaluated KNN AVG rows");
  }
}

void refine_knn_survivor_scores(
    PointRegionKnnAverageTopKRequest const& request,
    KnnSurvivors const& survivors, std::uint32_t flags,
    std::uint64_t const* evaluated_rows,
    std::uint64_t evaluated_count, cugeo_geometry_cuda_geometry_info const& query_info,
    cugeo_geometry_cuda_index_info const& index_info, cugeo_geometry_cuda_index* index,
    std::uint64_t expected_index_reuse, ::cuda::stream_ref stream,
    PointRegionKnnLeaseQuarantine const& lease_quarantine,
    PointRegionKnnSpatialOps const& spatial_ops, double* scores,
    GroupState& state, GroupRanking* ranking,
    rmm::device_async_resource_ref resource,
    PointRegionKnnAverageTopKTelemetry& telemetry)
{
  std::optional<KnnSurvivors> members;
  if (ranking != nullptr) {
    members = expand_knn_groups(state, *ranking,
                                static_cast<std::uint64_t const*>(
                                    survivors.rows.data()),
                                survivors.count, false, stream, resource);
  }
  auto const& refined = members.has_value() ? *members : survivors;
  auto const* rows = static_cast<std::uint64_t const*>(refined.rows.data());
  auto* const row_scores =
      ranking != nullptr ? static_cast<double*>(ranking->row_scores.data())
                         : scores;
  auto const selection =
      knn_row_selection(request, rows, refined.count, stream);
  PointRegionKnnCursorDomain const domain{0, refined.count, &selection};
  auto const pass = drain_point_region_knn_upper_cursor(
      request, domain, CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER, flags, 0.0, query_info,
      index_info, index,
      expected_index_reuse, stream, lease_quarantine, spatial_ops,
      [&](cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view const& view,
          std::uint64_t first_position) {
        retain_certificate_page(request, view, CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER,
                                first_position, rows,
                                refined.count, row_scores, state, stream);
      },
      telemetry);
  if (pass.provider.completed_query_rows != refined.count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN AVG refinement rows");
  }
  if (ranking != nullptr) rank_knn_groups(request, state, scores, *ranking, stream);
  demote_knn_rows(request, evaluated_rows, evaluated_count, scores, state,
                  stream);
  telemetry.refinement_passes = checked_add(
      telemetry.refinement_passes, 1, "KNN AVG refinement passes");
  telemetry.refined_rows = checked_add(telemetry.refined_rows, refined.count,
                                       "KNN AVG refined rows");
}

}
