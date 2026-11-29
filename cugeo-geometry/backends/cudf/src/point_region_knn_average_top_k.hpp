// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>

#include "checked_gather.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <span>
#include <vector>

namespace cudf {
class column;
class table;
class table_view;
}

namespace cugeo::geometry::cudf::detail {

// Private operation table for the fixed-k provider cursor. Production uses the
// stable cugeo-geometry-cuda C ABI. Focused tests can inject bounded pages and failure
// points without teaching the public runtime about an unfinished query shape.
struct PointRegionKnnSpatialOps final {
  cugeo_geometry_cuda_status (*geometry_info)(void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*,
                                cugeo_geometry_cuda_geometry_info*,
                                cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*index_info)(void*, cugeo_geometry_cuda_index*, cugeo_geometry_cuda_index_info*,
                             cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_create)(
      void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_index*,
      cugeo_geometry_cuda_point_region_nearest_request const*,
      cugeo_geometry_cuda_point_region_nearest_cursor**, cugeo_geometry_cuda_stats*,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_create_selected_device)(
      void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_index*,
      cugeo_geometry_cuda_point_region_nearest_request const*,
      cugeo_geometry_cuda_cuda_row_selection_desc const*,
      cugeo_geometry_cuda_point_region_nearest_cursor**, cugeo_geometry_cuda_stats*,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  void (*cursor_release)(void*,
                         cugeo_geometry_cuda_point_region_nearest_cursor*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_next)(void*, cugeo_geometry_cuda_point_region_nearest_cursor*,
                              std::uint64_t, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*,
                              cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_cancel)(void*, cugeo_geometry_cuda_point_region_nearest_cursor*,
                                cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_info)(void*, cugeo_geometry_cuda_point_region_nearest_cursor*,
                              cugeo_geometry_cuda_point_region_nearest_cursor_info*,
                              cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*cursor_telemetry)(
      void*, cugeo_geometry_cuda_point_region_nearest_cursor*,
      cugeo_geometry_cuda_point_region_nearest_cursor_telemetry*,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  // A null selection certifies the request's contiguous domain.
  cugeo_geometry_cuda_status (*upper_cursor_create)(
      void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_index*,
      cugeo_geometry_cuda_point_region_knn_bound_request const*,
      cugeo_geometry_cuda_cuda_row_selection_desc const*,
      cugeo_geometry_cuda_point_region_knn_bound_cursor**, cugeo_geometry_cuda_stats*,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  void (*upper_cursor_release)(
      void*, cugeo_geometry_cuda_point_region_knn_bound_cursor*) noexcept{};
  cugeo_geometry_cuda_status (*upper_cursor_next)(
      void*, cugeo_geometry_cuda_point_region_knn_bound_cursor*, std::uint64_t,
      cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*upper_cursor_cancel)(
      void*, cugeo_geometry_cuda_point_region_knn_bound_cursor*,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*upper_cursor_info)(
      void*, cugeo_geometry_cuda_point_region_knn_bound_cursor*,
      cugeo_geometry_cuda_point_region_knn_bound_cursor_info*,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*upper_cursor_telemetry)(
      void*, cugeo_geometry_cuda_point_region_knn_bound_cursor*,
      cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry*,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  void (*result_release)(void*, cugeo_geometry_cuda_result*) noexcept{};
  cugeo_geometry_cuda_status (*result_info)(void*, cugeo_geometry_cuda_result*, cugeo_geometry_cuda_result_info*,
                              cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*borrow_pairs)(
      void*, cugeo_geometry_cuda_result*, CUstream,
      cugeo_geometry_cuda_cuda_point_region_nearest_result_view*, cugeo_geometry_cuda_device_lease**,
      cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*borrow_upper)(
      void*, cugeo_geometry_cuda_result*, CUstream,
      cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view*,
      cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*) noexcept{};
  cugeo_geometry_cuda_status (*lease_release)(void*, cugeo_geometry_cuda_device_lease*,
                                cugeo_geometry_cuda_diagnostic*) noexcept{};
  void* state{};
};

// A failed blocking lease release leaves an opaque retry token live. The
// stage runtime retains it in the executing context's account of
// cudf-interop's lease retainer (NativeContextState::retained_leases()),
// which that context's next execution retries and its retirement ends;
// focused tests retain and retry it.
struct PointRegionKnnLeaseQuarantine final {
  void (*take)(void*, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease>) noexcept{};
  void* state{};
};

// One exact query domain consumed by the private fixed-k cursor drain. A null
// selection denotes the contiguous [first_query, first_query + query_count)
// domain used by the exhaustive path. A selected domain requires first_query
// zero and query_count equal to selection->count. CugeoGeometryCuda authenticates
// and copies the device span, then validates every selected row as strictly
// increasing, duplicate-free, and in bounds before it reads geometry.
struct PointRegionKnnCursorDomain final {
  std::uint64_t first_query{};
  std::uint64_t query_count{};
  cugeo_geometry_cuda_cuda_row_selection_desc const* selection{};
};

enum class PointRegionKnnCursorDrainAssurance : std::uint32_t {
  none = 0,
  selected_domains_disjoint = 1,
};

// Bounded private composition seam for one or two provider-selected domains.
// Two domains require an upstream disjointness proof; execution independently
// verifies that SQL groups are injective and rejects any emitted source row
// observed in both domains before the second occurrence mutates AVG state.
struct PointRegionKnnCursorDrainPlan final {
  std::array<PointRegionKnnCursorDomain, 2> domains{};
  std::uint32_t domain_count{};
  PointRegionKnnCursorDrainAssurance assurance{};
};

// Query-independent fixed-k Point-to-Region aggregate TopK stage. The
// group-key table is aligned with the original query Point domain. The
// distinct SQL key groups (including NULL equality) are established first,
// then every emitted neighbor occurrence gathers its query-row group label.
// The aggregate state (see aggregate and ordered_average) therefore
// preserves duplicate targets and repeated keys as SQL bag occurrences. The
// result columns are group keys followed by one nonnullable Float64 value
// (the AVG, MAX or MIN of the group's distances), ordered by that value in
// the requested direction and then by every key in its requested order,
// capped by `limit`. The defaults (AVG DESC, every key ASC NULLS LAST) are
// the historical order. "AVG" below names the aggregate value whatever its
// kind.

// Order of one group-key column after the AVG. nulls_first places NULL keys
// before every non-NULL key regardless of direction.
struct PointRegionKnnKeyOrder final {
  bool descending{};
  bool nulls_first{};
};

// The aggregate over each group's neighbour distances.
enum class PointRegionKnnAggregate : std::uint8_t {
  average,
  maximum,
  minimum,
};

// The pairs the call folds into the group aggregates it returns (the exact
// nearest search's, each query row's pairs once: a pass whose folds the call
// discards discards its pairs too), copied out of each provider page before its
// lease ends: INT32 query and target rows (the request's geometry rows) and
// FLOAT64 distances, one entry per page, in the provider's order (query
// row, distance, target row). Past `capacity` pairs the call keeps none and
// sets `overflowed`.
struct PointRegionKnnPairs final {
  std::uint64_t capacity{};
  std::uint64_t count{};
  bool overflowed{};
  std::pmr::vector<std::unique_ptr<::cudf::column>> query_rows;
  std::pmr::vector<std::unique_ptr<::cudf::column>> target_rows;
  std::pmr::vector<std::unique_ptr<::cudf::column>> distances;
};

struct PointRegionKnnAverageTopKRequest final {
  cugeo_geometry_cuda_context* spatial_context{};
  cugeo_geometry_cuda_geometry* query_points{};
  cugeo_geometry_cuda_geometry* target_regions{};
  ::cudf::table_view const* query_group_keys{};
  std::uint32_t group_key_arity{};
  std::uint64_t query_rows{};
  std::uint64_t target_rows{};
  std::uint32_t distance_mode{};
  std::uint64_t k{};
  std::uint64_t page_capacity{};
  std::uint64_t limit{};
  cugeo_geometry_cudf_identity query_domain{};
  cugeo_geometry_cudf_identity target_domain{};
  CUcontext cuda_context{};
  std::int32_t device_ordinal{};
  std::uint32_t provider{};
  // The caller's index over target_regions with row-ordinal group keys
  // (cugeo_geometry_cuda_index_prepare), so its key version is target_regions' identity;
  // an index over any other geometry is CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH. Borrowed
  // for the call, which only adds cursors to it: a caller may hold it across
  // calls over the same target. The provider's reuse count of the index at
  // entry is this call's base; the call's cursors must advance it in
  // sequence, so no other consumer may create cursors on it during the call.
  cugeo_geometry_cuda_index* target_index{};
  // Null selects the existing exhaustive contiguous domain. A nonnull plan
  // selects one or two provider-authenticated device domains through the
  // bounded composition contract above.
  PointRegionKnnCursorDrainPlan const* cursor_drain_plan{};
  // Exact AVG already held by the limit-th winner of earlier streamed input
  // chunks. For AVG DESC it is a floor: branch-and-bound prunes a query row
  // only when its certified upper bound is below max(seed threshold,
  // pruning_floor). For AVG ASC it is a ceiling: a row is pruned only when
  // its certified lower bound is above min(seed threshold, pruning_floor).
  // Either way a pruned row's AVG is strictly worse than a winner that the
  // final TopK can only improve on, so equal-AVG rows (which may win on key
  // order) always survive. A non-finite value (the default) never prunes
  // beyond the chunk's own seed threshold, in either direction.
  double pruning_floor{-std::numeric_limits<double>::infinity()};
  PointRegionKnnAggregate aggregate{PointRegionKnnAggregate::average};
  // AVG rounding (MAX and MIN are exact). false (TOLERANCE): each group's exact sum rounded once,
  // then divided by its count, the generic AGGREGATE's TOLERANCE AVG bit for
  // bit (point_region_knn_exact_average.hpp). true (ORDERED): PostgreSQL's
  // float8_accum over each page's pairs in (group, page order).
  bool ordered_average{};
  // Result order: AVG DESC (true) or ASC (false). DESC seeds and prunes on
  // UPPER certificates; ASC seeds on UPPER ones and prunes on LOWER ones.
  bool average_descending{true};
  // Per-key order after the AVG, one entry per group-key column. Empty selects
  // every key ASC NULLS LAST. The span must outlive the call.
  std::span<PointRegionKnnKeyOrder const> key_orders{};
  // Optional device resource for the call's per-row temporaries. A streamed
  // caller passes one pool that outlives its chunks, so later chunks reuse
  // the first chunk's allocations. Null uses a pool scoped to this call. The
  // result and quarantinable storage always use the query resource.
  rmm::device_async_resource_ref const* scratch_resource{};
  // Profile only: retire device work at each sub-stage boundary and record
  // the *_ms telemetry intervals.
  bool collect_timing{};
  // Optional: receives the folded pairs (allocated from the query resource).
  PointRegionKnnPairs* exact_pairs{};
};

struct PointRegionKnnAverageTopKPreflight final {
  std::int32_t query_rows{};
  std::int32_t target_rows{};
  std::int32_t page_capacity{};
  std::uint64_t maximum_pairs{};
};

struct PointRegionKnnAverageTopKTelemetry final {
  // cursor_next_calls includes capacity-rejected attempts. Every successful
  // page is classified exactly once as nonempty, empty ACTIVE, or empty DONE.
  std::uint64_t cursor_next_calls{};
  std::uint64_t pages{};
  std::uint64_t capacity_retries{};
  std::uint64_t empty_active_pages{};
  std::uint64_t empty_terminal_pages{};
  std::uint64_t nonempty_pages{};
  std::uint64_t maximum_page_rows{};
  std::uint64_t checked_gather_calls{};
  std::uint64_t checked_gather_rows{};
  std::uint64_t emitted_rows{};
  std::uint64_t neighbor_occurrences{};
  std::uint64_t grouped_rows{};
  std::uint64_t final_rows{};
  std::uint64_t final_page_capacity{};
  std::uint64_t cursor_submissions{};
  std::uint64_t spatial_logical_peak_bytes{};
  std::uint64_t spatial_physical_peak_bytes{};
  // Exact branch-and-bound admission is structural and fail-closed. A used
  // path runs one retained certificate pass and always reconciles seed +
  // refined seed + survivor + pruned to query_rows, however many rows
  // survive. Only seeds without a finite exact AVG reset the aggregate state
  // for the exhaustive cursor; provider failures are never classified as
  // fallback.
  std::uint64_t branch_bound_admitted{};
  std::uint64_t branch_bound_used{};
  std::uint64_t certificate_passes{};
  std::uint64_t certificate_rows{};
  std::uint64_t certificate_pages{};
  std::uint64_t seed_rows{};
  std::uint64_t survivor_rows{};
  std::uint64_t pruned_rows{};
  // SQL groups of the branch-and-bound, and those it pruned whole.
  std::uint64_t groups{};
  std::uint64_t pruned_groups{};
  std::uint64_t threshold_equal_rows{};
  std::uint64_t exact_query_rows{};
  std::uint64_t discarded_exact_query_rows{};
  // Cursors this call created on the target index.
  std::uint64_t index_reuse_count{};
  double pruning_threshold{};
  // While more rows survive the threshold than it has seeds, a refinement
  // pass re-certifies them with tighter certificates (TIGHT, then VERTICES)
  // and evaluates more seeds, whose exact AVGs raise the threshold;
  // refined_rows and refined_seed_rows sum over the passes.
  std::uint64_t refinement_passes{};
  std::uint64_t refined_rows{};
  std::uint64_t refined_seed_rows{};
  // Consecutive sub-stage intervals, collected only when requested: source
  // and target index identity with distinct-key groups; the upper-bound
  // certificate pass with seed and survivor selection; exact KNN (seeds,
  // survivors or exhaustive) with the seed threshold; ordered AVG
  // finalization.
  double group_state_ms{};
  double certificate_ms{};
  double exact_ms{};
  double finalize_ms{};
  cugeo_geometry_cuda_point_region_nearest_cursor_telemetry provider{};
  cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry certificate_provider{};
};

// Groups the branch-and-bound evaluates exactly before it prunes: the SQL
// groups with the best certificates (highest UPPER for DESC, lowest UPPER for
// ASC; a group of several query rows is certified by folding its rows'
// certificates), four per result row (at most every group). The pruning
// threshold is the limit-th best exact value among them, so a few loose
// certificates among the best cannot pull it far from the final limit-th
// value, and the extra groups share the same exact cursor.
[[nodiscard]] constexpr std::uint64_t point_region_knn_seed_rows(
    std::uint64_t groups, std::uint64_t limit) noexcept
{
  return groups < 4 * limit ? groups : 4 * limit;
}

[[nodiscard]] PointRegionKnnAverageTopKPreflight
preflight_point_region_knn_average_top_k(
    PointRegionKnnAverageTopKRequest const& request);

class PointRegionKnnAverageTopKResult final {
 public:
  PointRegionKnnAverageTopKResult() = default;
  PointRegionKnnAverageTopKResult(
      PointRegionKnnAverageTopKResult const&) = delete;
  PointRegionKnnAverageTopKResult& operator=(
      PointRegionKnnAverageTopKResult const&) = delete;
  PointRegionKnnAverageTopKResult(
      PointRegionKnnAverageTopKResult&&) noexcept = default;
  PointRegionKnnAverageTopKResult& operator=(
      PointRegionKnnAverageTopKResult&&) noexcept = default;

  [[nodiscard]] ::cudf::table_view view() const;
  [[nodiscard]] std::unique_ptr<::cudf::table> release_table() noexcept;
  [[nodiscard]] PointRegionKnnAverageTopKTelemetry const& telemetry() const
      noexcept {
    return telemetry_;
  }

 private:
  friend PointRegionKnnAverageTopKResult
  execute_point_region_knn_average_top_k(
      PointRegionKnnAverageTopKRequest const&, ::cuda::stream_ref,
      rmm::device_async_resource_ref, CheckedGatherLifetimeOps const&,
      PointRegionKnnLeaseQuarantine const&, PointRegionKnnSpatialOps const&,
      NativeRelationalOps const&);

  std::unique_ptr<::cudf::table> table_;
  PointRegionKnnAverageTopKTelemetry telemetry_{};
};

[[nodiscard]] PointRegionKnnSpatialOps const&
real_point_region_knn_spatial_ops() noexcept;

[[nodiscard]] PointRegionKnnAverageTopKResult
execute_point_region_knn_average_top_k(
    PointRegionKnnAverageTopKRequest const& request,
    ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource,
    CheckedGatherLifetimeOps const& gather_lifetime,
    PointRegionKnnLeaseQuarantine const& lease_quarantine,
    PointRegionKnnSpatialOps const& spatial_ops =
        real_point_region_knn_spatial_ops(),
    NativeRelationalOps const& relational_ops = real_native_relational_ops());

}
