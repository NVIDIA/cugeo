// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "prepared_point_region_count_consumer.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>

struct cugeo_geometry_cuda_context;
struct cugeo_geometry_cuda_geometry;
struct cugeo_geometry_cuda_index;
struct cugeo_geometry_cuda_result;

namespace cudf {
class column;
class column_view;
class table;
class table_view;
}

namespace cugeo::geometry::cudf::detail {

// These are semantic aggregate roles, not query identities. The physical
// argument column is resolved by the caller before the request is built.
enum class GroupedSpatialAggregateKind : std::uint8_t {
  kCountValid = 1,
  kAverageDecimal = 2,
  kAverageDurationMicroseconds = 3,
  // COUNT(*) contributes one for every TRUE spatial pair and has no
  // point-argument dependency.
  kCountRows = 4,
};

struct GroupedSpatialAggregate final {
  GroupedSpatialAggregateKind kind{};
  // Ignored by kCountRows; the column of point_argument_table otherwise.
  std::uint32_t argument_column{};
  // Required only by kAverageDecimal. The admitted physical input is
  // DECIMAL64 while accumulation widens its coefficient to DECIMAL128.
  std::uint16_t decimal_precision{};
  std::uint16_t decimal_scale{};
};

// One Point chunk against the resident region side. It intentionally has no
// query, relation, field-name, SQL-text, or fixture identifier. Only regions
// a TRUE pair reached contribute partial state (inner semantics).
struct GroupedSpatialAggregateRequest final {
  cugeo_geometry_cuda_context* spatial_context{};
  cugeo_geometry_cuda_geometry* points{};
  cugeo_geometry_cuda_geometry* regions{};
  // Row-aligned with the Point chunk; may be null when every aggregate is
  // kCountRows.
  ::cudf::table_view const* point_argument_table{};
  std::span<GroupedSpatialAggregate const> aggregates{};
  std::uint64_t point_rows{};
  std::uint64_t region_rows{};
  cugeo_geometry_cudf_identity point_domain{};
  cugeo_geometry_cudf_identity region_domain{};
  // CugeoGeometryCuda stable ABI operation: Point-first Intersects, Within,
  // CoveredBy or scalar DWithin; topology carries no radius.
  std::uint32_t operation{};
  std::uint32_t radius_valid{};
  std::uint64_t radius_bits{};
  // Optional all-valid Boolean result covering the complete original region
  // domain. When present, one compact prepared index is built and reused;
  // emitted region rows remain in the original region row domain.
  cugeo_geometry_cuda_result* region_selection{};
  // Optional index over the whole region geometry, one key per row (a
  // prepared geometry object's retained index), borrowed: the caller keeps
  // it alive while the stream lives, and none is prepared. Requires no
  // region_selection.
  cugeo_geometry_cuda_index* region_index{};
};

// Host-clock attribution for CUGEO_GEOMETRY_CUDF_QUERY_PROFILE. Each span ends at a call
// that already synchronizes; no fences are added for profiling.
struct GroupedSpatialAggregateTelemetry final {
  double index_prepare_ms{};
  double reduction_ms{};
  std::uint64_t matched_pairs{};
  // A decline is cugeo-geometry-cuda's conservative signed-overflow admission, an
  // unsupported input or a capacity failure; the caller then falls back.
  std::uint64_t prepared_reduction_uses{};
  std::uint64_t prepared_reduction_declines{};
  // cugeo-geometry-cuda's Point ordering of the reductions: row pages it was built
  // in (one per whole-domain ordering) and reductions that ran unordered
  // because not even a paged ordering fit.
  std::uint64_t point_order_pages{};
  std::uint64_t point_order_declines{};
};

// Per-region-row partial state of one Point chunk
// (GroupedSpatialAggregateStream::try_reduce_region_partials).
struct GroupedSpatialAggregatePartials final {
  // UINT64 original region rows (the region geometry's row domain) that at
  // least one TRUE pair reached, each once, in no specified order.
  std::unique_ptr<::cudf::column> region_rows;
  // Per aggregate, in request order, its accumulator state for those rows:
  // COUNT rows / COUNT valid [INT64 count]; AVG decimal [DECIMAL128(-s) sum,
  // INT64 count]; AVG duration [DECIMAL128(0) microsecond sum, INT64 count,
  // DECIMAL128(0) whole-day sum].
  std::pmr::vector<std::unique_ptr<::cudf::column>> states;
};

// In-process decline injection for tests of a caller's fallback: when set
// and returning true, the region index preparation behaves as if
// cugeo-geometry-cuda reported CUGEO_GEOMETRY_CUDA_CAPACITY.
struct GroupedSpatialAggregateInjection final {
  bool (*index_capacity)(void* state) noexcept {};
  void* state{};
};

// Region-side prepared Point-to-Region reducer for a caller that merges
// per-region-row partial state by its own keys (SPATIAL_JOIN's region
// reduction, stage_region_reduction.hpp). try_create_region_partials() admits the region
// side, resolves the CUDA identity and prepares the region index once (or
// borrows the request's region_index);
// try_reduce_region_partials() then reduces one Point chunk. Region-side
// fields, the aggregate span and the region selection must be identical in
// every chunk (they are the caller's resident state); point geometry, rows,
// domain and argument table are the chunk's own.
class GroupedSpatialAggregateStream final {
 public:
  GroupedSpatialAggregateStream(GroupedSpatialAggregateStream const&) = delete;
  GroupedSpatialAggregateStream& operator=(
      GroupedSpatialAggregateStream const&) = delete;
  ~GroupedSpatialAggregateStream();

  // Returns null, having kept nothing, when cugeo-geometry-cuda declines to prepare
  // the region index (capacity / unsupported); never with a borrowed
  // region_index.
  [[nodiscard]] static std::unique_ptr<GroupedSpatialAggregateStream>
  try_create_region_partials(
      GroupedSpatialAggregateRequest const& request,
      ::cuda::stream_ref execution_stream,
      rmm::device_async_resource_ref query_resource,
      PreparedPointRegionCountLeaseQuarantine const& reduction_quarantine,
      PreparedPointRegionCountSpatialOps const& reduction_ops =
          real_prepared_point_region_count_spatial_ops(),
      GroupedSpatialAggregateInjection const& injection = {});
  // The prepared reduction of one Point chunk, as per-region-row partial
  // state (not merged into any running state). nullopt, having reduced
  // nothing, when the chunk is outside the reduction (a non-finite radius,
  // more accumulators than cugeo-geometry-cuda reduces) or
  // cugeo-geometry-cuda declines it (a signed overflow admission, an unsupported
  // input, capacity). Any other failure throws.
  [[nodiscard]] std::optional<GroupedSpatialAggregatePartials>
  try_reduce_region_partials(GroupedSpatialAggregateRequest const& chunk);
  // The telemetry accumulated so far (index preparation, reductions).
  [[nodiscard]] GroupedSpatialAggregateTelemetry const& telemetry() const noexcept;

 private:
  struct Impl;
  GroupedSpatialAggregateStream() = default;
  // Admits the region side and prepares the region index. With `decline`,
  // a declined preparation returns false instead of throwing.
  bool prepare_region_side(GroupedSpatialAggregateRequest const& request,
                           GroupedSpatialAggregateInjection const* decline);
  std::unique_ptr<Impl> impl_;
};

}
