// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// SPATIAL_JOIN's region reduction (docs/implementation/consumer-demand-adr.md,
// "Strategies"; admitted by stage_region_reduction_rule.hpp). Under its
// AGGREGATE's REDUCE demand, a Point x region join reduces each run's Point
// frame against its region frame without forming pairs, and delivers the
// run's partial groups to that AGGREGATE:
//
// - Source step: cugeo-geometry-cuda's prepared point-region reduction
//   (grouped_spatial_aggregate.hpp), one partial state per region row a
//   TRUE pair reached. The region index is prepared once per region frame;
//   over a frame dense over a prepared geometry object's geometry it is the
//   object's retained index (RegionIndex leases it, or prepares and retains
//   it), as DEFAULT's.
// - Terminal step: the region rows map to the region frame's rows, evaluate
//   their SQL keys (over those rows only, with a null-extended Point side, so
//   a key raises only on a row a pair reached) and merge into the
//   AGGREGATE's state by SQL key (AggregateState::merge_partials): NULL keys
//   form one group, and NULL arguments are skipped by the reduction as
//   AGGREGATE skips them.
// - A run the strategy declines runs DEFAULT (the join's pairs), which the
//   AGGREGATE folds into the same state. It declines before any observable
//   effect: an input frame with deferred row errors; a region operand that
//   is not a region geometry over the frame's own distinct rows; a Point
//   operand of another family, a constant, carried or over another frame's
//   lineage; an argument that is not a value column; a NULL, negative or
//   infinite DWithin radius; cugeo-geometry-cuda declining the index (every later
//   run over that region frame declines too) or one reduction.
// - LEFT (the region side preserved): a reduced run marks its matched region
//   rows in the join's match state (SpatialJoinState::mark_matched), so the
//   join's finish emits as null-extended pairs only the rows no run matched.
// - A partitioned region side is one frame per partition: release_region()
//   drops what was decided over it.

#include "grouped_spatial_aggregate.hpp"
#include "stage_plan/stage_region_reduction_rule.hpp"
#include "stage_plan/stage_values.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

class AggregateState;
class SpatialJoinState;

class RegionReduction final {
 public:
  RegionReduction(StagePlan const& plan, std::size_t stage, RegionReductionFacts facts);
  RegionReduction(RegionReduction const&) = delete;
  RegionReduction& operator=(RegionReduction const&) = delete;
  ~RegionReduction();

  // The AGGREGATE stage the partial groups go to.
  [[nodiscard]] std::size_t aggregate_stage() const noexcept { return facts_.aggregate_stage; }

  // One run of the join over its input frames `left` and `right` (as
  // SpatialJoinState::run takes them): true when the run's partial groups
  // are in `aggregate` and, for a LEFT join, its matches in `join`; false,
  // with nothing observable done, when the run is DEFAULT's.
  [[nodiscard]] bool run(Env& env, Frame const& left, Frame const& right, SpatialJoinState& join,
                         AggregateState& aggregate);

  // The region frame moves to another frame (a partition of a partitioned
  // region input).
  void release_region() noexcept;

  // CUGEO_GEOMETRY_CUDF_QUERY_PROFILE: the stage's "region_reduction" record (runs, those
  // the strategy ran and those DEFAULT ran, and the reduction's telemetry).
  void profile() noexcept;

 private:
  struct Regions;
  [[nodiscard]] bool reduce(Env& env, Frame const& points, Frame const& regions,
                            SpatialJoinState& join, AggregateState& aggregate);
  [[nodiscard]] std::unique_ptr<Regions> decide_regions(Env& env, Frame const& regions) const;
  void retire_reducer() noexcept;

  StagePlan const& plan_;
  std::size_t stage_;
  RegionReductionFacts facts_;
  std::size_t left_fields_{};
  std::vector<GroupedSpatialAggregate> kinds_;
  std::unique_ptr<Regions> regions_;
  Frame const* decided_{};
  std::unique_ptr<GroupedSpatialAggregateStream> reducer_;
  // The region frame's index was declined: every run over it is DEFAULT's.
  bool index_declined_{};
  GroupedSpatialAggregateTelemetry retired_{};
  std::uint64_t runs_{};
  std::uint64_t reduced_runs_{};
  double reduced_ms_{};
};

}
