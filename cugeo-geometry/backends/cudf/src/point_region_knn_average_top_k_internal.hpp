// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "point_region_knn_average_top_k.hpp"
#include "point_region_knn_exact_average.hpp"
#include "provider_lifecycle.hpp"

#include <cudf/table/table.hpp>

#include <rmm/device_buffer.hpp>

#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>

namespace cugeo::geometry::cudf::detail::point_region_knn_average {

inline constexpr std::uint32_t kPostgreSqlFloat8FiniteOverflow = 2;
inline constexpr std::uint32_t kPostgreSqlFloat8InvalidState = 3;
inline constexpr std::uint32_t kPostgreSqlFloat8MissingValue = 4;

// The ordered Float64 AVG state's transition status after its last page:
// finite-input overflow is PostgreSQL's 22003 (CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
// "value out of range: overflow"); any other nonzero status means the state
// broke (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE naming `state`).
inline void require_average_transitions(std::uint32_t status, char const* state)
{
  if (status == kPostgreSqlFloat8FiniteOverflow) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow");
  }
  if (status != 0) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, state);
}

void require_spatial(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic,
                     char const* subject);

void observe_stats(PointRegionKnnAverageTopKTelemetry& telemetry,
                   cugeo_geometry_cuda_stats const& stats);

using CursorOwner = ProviderCursorOwner<cugeo_geometry_cuda_point_region_nearest_cursor>;
using UpperCursorOwner =
    ProviderCursorOwner<cugeo_geometry_cuda_point_region_knn_bound_cursor>;
using ResultOwner = ProviderHandleOwner<cugeo_geometry_cuda_result>;
using LeaseOwner = ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease>;

inline cugeo::geometry::cudf_interop::cursor_ops<cugeo_geometry_cuda_point_region_nearest_cursor> cursor_owner_ops(
    PointRegionKnnSpatialOps const& ops) noexcept
{
  return {ops.state, ops.cursor_cancel, ops.cursor_release};
}

inline cugeo::geometry::cudf_interop::cursor_ops<cugeo_geometry_cuda_point_region_knn_bound_cursor>
upper_cursor_owner_ops(PointRegionKnnSpatialOps const& ops) noexcept
{
  return {ops.state, ops.upper_cursor_cancel, ops.upper_cursor_release};
}

inline cugeo::geometry::cudf_interop::handle_ops<cugeo_geometry_cuda_result> result_owner_ops(
    PointRegionKnnSpatialOps const& ops) noexcept
{
  return {ops.state, ops.result_release};
}

inline cugeo::geometry::cudf_interop::lease_ops<cugeo_geometry_cuda_device_lease> lease_owner_ops(
    PointRegionKnnSpatialOps const& ops) noexcept
{
  return {ops.state, ops.lease_release};
}

inline cugeo::geometry::cudf_interop::lease_quarantine<cugeo_geometry_cuda_device_lease> lease_owner_quarantine(
    PointRegionKnnLeaseQuarantine const& quarantine) noexcept
{
  return {quarantine.state, quarantine.take};
}

// How a group folds its neighbour distances.
enum class GroupFold : std::uint8_t {
  exact,    // TOLERANCE AVG: the exact digit runs
  ordered,  // ORDERED AVG: PostgreSQL's float8_accum {N, Sx, Sxx}
  maximum,  // MAX: the largest distance's bits
  minimum,  // MIN: the smallest distance's bits
};

[[nodiscard]] constexpr GroupFold group_fold(
    PointRegionKnnAverageTopKRequest const& request) noexcept
{
  switch (request.aggregate) {
    case PointRegionKnnAggregate::maximum: return GroupFold::maximum;
    case PointRegionKnnAggregate::minimum: return GroupFold::minimum;
    default:
      return request.ordered_average ? GroupFold::ordered : GroupFold::exact;
  }
}

// The certificate kind bounding the request's aggregate.
[[nodiscard]] constexpr std::uint32_t certificate_aggregate(
    PointRegionKnnAverageTopKRequest const& request) noexcept
{
  switch (request.aggregate) {
    case PointRegionKnnAggregate::maximum: return CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX;
    case PointRegionKnnAggregate::minimum: return CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN;
    default: return CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG;
  }
}

// Every fold keeps N in `counts`; `exact`, Sx/Sxx or `extrema` per fold.
struct GroupState final {
  GroupState(std::unique_ptr<::cudf::table> distinct_keys,
             std::uint64_t query_rows, bool track_selected_domains,
             GroupFold group_fold, ::cuda::stream_ref stream,
             rmm::device_async_resource_ref resource)
      : fold(group_fold),
        keys(std::move(distinct_keys)),
        labels(query_rows * sizeof(std::int32_t), stream, resource),
        counts(group_bytes(), stream, resource),
        sums(fold == GroupFold::ordered ? group_bytes() : 0, stream,
             resource),
        sum_squares(fold == GroupFold::ordered ? group_bytes() : 0, stream,
                    resource),
        extrema(fold == GroupFold::maximum || fold == GroupFold::minimum
                    ? group_bytes()
                    : 0,
                stream, resource),
        status(sizeof(std::uint32_t), stream, resource),
        row_validation_status(sizeof(std::uint32_t), stream, resource),
        selected_domain_owners(
            track_selected_domains
                ? query_rows * sizeof(std::uint32_t)
                : 0,
            stream, resource)
  {
    if (fold == GroupFold::exact) {
      exact.emplace(static_cast<std::size_t>(keys->num_rows()), stream,
                    resource);
    }
  }

  // One 8-byte value per group.
  [[nodiscard]] std::size_t group_bytes() const
  {
    return static_cast<std::size_t>(keys->num_rows()) * 8;
  }

  GroupFold fold;
  std::unique_ptr<::cudf::table> keys;
  rmm::device_buffer labels;
  rmm::device_buffer counts;
  rmm::device_buffer sums;
  rmm::device_buffer sum_squares;
  rmm::device_buffer extrema;
  rmm::device_buffer status;
  rmm::device_buffer row_validation_status;
  rmm::device_buffer selected_domain_owners;
  std::optional<ExactAverageRuns> exact;
};

std::uint32_t read_device_u32(void const* device, ::cuda::stream_ref stream,
                              char const* subject);

std::uint64_t read_device_u64(void const* device, ::cuda::stream_ref stream,
                              char const* subject);

void reset_group_state(GroupState& state, ::cuda::stream_ref stream);

// The AVG of each selected group (selected[i] < groups, i < count) into
// averages[i]: the exact TOLERANCE AVG or PostgreSQL's float8_avg over the
// ordered state. A selected group without values sets state.status to
// kPostgreSqlFloat8MissingValue and leaves its output unchanged. Throws
// CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE ("value out of range: overflow") when an exact
// sum rounds past DBL_MAX.
void finalize_selected_averages(GroupState& state,
                                std::int32_t const* selected,
                                std::uint64_t count, double* averages,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref scratch);

std::unique_ptr<GroupState> build_group_state(
    PointRegionKnnAverageTopKRequest const& request,
    bool track_selected_domains, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);

// Non-owning reference to the certificate page consumer; the referenced
// callable must outlive the drain call.
class UpperPageConsumer final {
 public:
  template <typename Consumer>
    requires(!std::same_as<std::remove_cvref_t<Consumer>, UpperPageConsumer>)
  UpperPageConsumer(Consumer&& consumer) noexcept  // NOLINT: implicit by design
      : state_{const_cast<void*>(
            static_cast<void const*>(std::addressof(consumer)))},
        call_{[](void* state,
                 cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view const& view,
                 std::uint64_t first_query) {
          (*static_cast<std::remove_reference_t<Consumer>*>(state))(
              view, first_query);
        }}
  {
  }

  void operator()(cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view const& view,
                  std::uint64_t first_query) const
  {
    call_(state_, view, first_query);
  }

 private:
  void* state_;
  void (*call_)(void*,
                cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view const&,
                std::uint64_t);
};

void drain_point_region_knn_cursor(
    PointRegionKnnAverageTopKRequest const& request,
    PointRegionKnnAverageTopKPreflight const& checked,
    PointRegionKnnCursorDomain const& domain,
    cugeo_geometry_cuda_geometry_info const& query_info, cugeo_geometry_cuda_index_info const& index_info,
    cugeo_geometry_cuda_index* index, GroupState* group_state, std::uint64_t& capacity,
    ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource,
    rmm::device_async_resource_ref scratch_resource,
    CheckedGatherLifetimeOps const& gather_lifetime,
    PointRegionKnnLeaseQuarantine const& lease_quarantine,
    PointRegionKnnSpatialOps const& spatial_ops,
    NativeRelationalOps const& relational_ops,
    std::uint64_t expected_index_reuse, std::uint32_t domain_ordinal,
    PointRegionKnnAverageTopKTelemetry& telemetry);

struct UpperCursorDrain final {
  cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry provider{};
  std::uint64_t pages{};
};

// Certifies `domain` (contiguous from zero, or selected) in `direction`
// (CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER or _LOWER) with request `flags` (0 or
// CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT) and, for LOWER, `lower_range` (0 ranks every
// target); the caller records the pass.
auto drain_point_region_knn_upper_cursor(
    PointRegionKnnAverageTopKRequest const& request,
    PointRegionKnnCursorDomain const& domain, std::uint32_t direction,
    std::uint32_t flags, double lower_range,
    cugeo_geometry_cuda_geometry_info const& query_info, cugeo_geometry_cuda_index_info const& index_info,
    cugeo_geometry_cuda_index* index, std::uint64_t expected_index_reuse,
    ::cuda::stream_ref execution_stream,
    PointRegionKnnLeaseQuarantine const& lease_quarantine,
    PointRegionKnnSpatialOps const& spatial_ops,
    UpperPageConsumer consume_page,
    PointRegionKnnAverageTopKTelemetry& telemetry) -> UpperCursorDrain;

// Branch-and-bound selections (point_region_knn_average_top_k_branch.cpp).
// Scores are retained per query row: the certificate for DESC, its negation
// for ASC, so larger scores rank first in both directions. DESC certifies
// with UPPER; ASC seeds on UPPER and prunes on LOWER.

// Validates one certificate page of `domain_rows` positions, contiguous from
// row zero (selected null) or selected, in `direction`, and retains its
// scores; a selected refinement keeps each row's smaller score.
void retain_certificate_page(
    PointRegionKnnAverageTopKRequest const& request,
    cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view const& view,
    std::uint32_t direction, std::uint64_t first_position,
    std::uint64_t const* selected, std::uint64_t domain_rows, double* scores,
    GroupState& state, ::cuda::stream_ref stream);

cugeo_geometry_cuda_cuda_row_selection_desc knn_row_selection(
    PointRegionKnnAverageTopKRequest const& request,
    std::uint64_t const* rows, std::uint64_t count, ::cuda::stream_ref stream);

// The `seeds` rows with the best scores, as (row, score) in ascending row
// order.
std::unique_ptr<::cudf::table> select_knn_upper_seeds(
    double const* upper_bounds, std::uint64_t rows, std::uint64_t seeds,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);

// The limit-th best exact AVG among the evaluated seed rows, if finite.
std::optional<double> derive_seed_threshold(
    GroupState& state, std::uint64_t const* seed_rows,
    std::uint64_t seed_count, std::uint64_t limit, bool descending,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);

struct KnnSurvivors final {
  rmm::device_buffer rows;
  std::uint64_t count{};
  std::uint64_t threshold_equal{};
};

// Nonseed rows whose score is not finite or reaches the oriented threshold,
// ascending. At most rows - excluded_rows may survive.
KnnSurvivors select_knn_survivors(double const* scores, std::uint64_t rows,
                                  std::uint64_t const* sorted_seed_rows,
                                  std::uint64_t seed_count,
                                  std::uint64_t excluded_rows,
                                  double oriented_threshold,
                                  ::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref resource);

// Branch-and-bound over SQL groups of several query rows: each group is
// certified, seeded, thresholded and pruned as one unit through its first
// row, and every exact evaluation covers all rows of the groups it selects,
// so no group's aggregate is ever partial.
// The rows' own certificates live in row_scores; ranking writes the group
// scores into the retained scores. An AVG ranking also lists each group's
// rows, for its mean bound.
struct GroupRanking final {
  GroupRanking(PointRegionKnnAverageTopKRequest const& request,
               GroupState const& state, ::cuda::stream_ref stream,
               rmm::device_async_resource_ref resource);
  rmm::device_buffer keys;
  rmm::device_buffer first_rows;
  rmm::device_buffer group_rows;
  rmm::device_buffer group_flags;
  rmm::device_buffer row_flags;
  rmm::device_buffer flagged;
  rmm::device_buffer row_scores;
  // AVG: the rows of the multi-row groups by label, and the mean's state.
  std::uint64_t members{};
  rmm::device_buffer member_labels;
  rmm::device_buffer member_rows;
  rmm::device_buffer member_sums;
  rmm::device_buffer group_sums;
  rmm::device_buffer member_scratch;
};

// Writes the group scores of ranking.row_scores into scores, on each group's
// first row (cugeo_geometry_cudf_launch_group_knn_scores).
void rank_knn_groups(PointRegionKnnAverageTopKRequest const& request,
                     GroupState const& state, double* scores,
                     GroupRanking& ranking, ::cuda::stream_ref stream);

// The LOWER range of an ASC pass pruning at `threshold`: beyond it one rank
// alone certifies the row above the threshold, so the capped pass prunes
// what an uncapped one would. 0 (every target) for a threshold that is not
// finite.
[[nodiscard]] double point_region_knn_lower_range(
    PointRegionKnnAverageTopKRequest const& request, double threshold);

// Every row, ascending, of the groups of `selected` rows that no earlier
// retiring call returned; `retire` excludes these groups from later calls.
KnnSurvivors expand_knn_groups(GroupState& state, GroupRanking& ranking,
                               std::uint64_t const* selected,
                               std::uint64_t count, bool retire,
                               ::cuda::stream_ref stream,
                               rmm::device_async_resource_ref resource);

// Ranks the evaluated rows below every certificate, so the next seeds are
// new rows; their exact values fix the threshold instead.
void demote_knn_rows(PointRegionKnnAverageTopKRequest const& request,
                     std::uint64_t const* evaluated_rows,
                     std::uint64_t evaluated_count, double* scores,
                     GroupState& state, ::cuda::stream_ref stream);

// Re-certifies the survivors with certificate `flags`, keeps each row's
// smaller score, and ranks the evaluated rows last. With a group ranking the
// survivors are group first rows: every row of their groups is re-certified
// and the groups ranked again.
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
    PointRegionKnnAverageTopKTelemetry& telemetry);

}
