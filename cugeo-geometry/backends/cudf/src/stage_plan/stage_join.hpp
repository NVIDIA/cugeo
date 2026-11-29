// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// SPATIAL_JOIN (INNER, S3 L3a; LEFT, S3 L3b): the pairs of a Point side and a
// Polygon/MultiPolygon side that satisfy one spatial predicate, or of two
// Point sides within an ST_DWithin radius, emitted page by page as PAIRS
// frames (stage_values.hpp: lineage ids and lazily gathered value columns).
//
// - Point x Point DWithin grids the resident Point side once per execution
//   (stage_point_join.hpp) and probes it with each run's Point side; the
//   remaining bullets describe the point x region index.
//
// - The region side is resident. Its index is prepared ONCE per execution
//   (cugeo_geometry_cuda_index_prepare when the region frame is dense over its geometry,
//   else a selection mask and cugeo_geometry_cuda_index_prepare_selected) and shared by
//   every run (every chunk of a stream-driven join, every page of the join a
//   chained Point side descends from). A dense frame also takes the index
//   another join of the execution prepared over every row of the same
//   geometry version (RegionIndex, IndexSharing::kShare); a selected frame
//   prepares its own. A region frame whose rows repeat a geometry row (a
//   breaker over PAIRS) indexes each geometry row once and expands every
//   emitted pair to each frame row of its region.
// - The Point side of each run (a chunk, the resident frame, or an upstream
//   join's page) is a contiguous row range of its geometry, or its DISTINCT
//   geometry rows gathered into a fresh geometry (gather_geometry_rows) when the
//   frame selects a sparse, reordered or repeated subset; each distinct Point
//   is evaluated once and its pairs fan out to every frame row reading it
//   (stage_join_source.hpp).
// - Residual-free SEMI/ANTI topology joins over direct XY operands with equal
//   SRIDs, outside a LIMIT row-error scope, mark preserved frame rows from
//   the SDK's EXISTS selection. Capability and temporary-capacity refusals
//   leave the pair route in place.
// - Residual-free region x region SEMI/ANTI joins over ST_Intersects under the
//   same conditions take one pair per preserved geometry row from a
//   first-match region-pair cursor over the preserved side's index.
// - Topology predicates classify each Point with cugeo-geometry-cuda's per-Point
//   classification; DWithin, and any classification cugeo-geometry-cuda declines,
//   runs the SDK pair cursor.
// - Pages are bounded by the page capacity (Env::spatial_join_page_capacity,
//   else Env::page_bytes when the run opens: the query's relational budget
//   and the device memory the execution may still allocate, so a join
//   chained into an upstream join's page sizes its pages from what that page
//   and the chain's indexes leave); a capacity failure halves the page, and
//   exhaustion at one pair is a resource error. With repeated region rows
//   the cursor asks for capacity / multiplicity pairs, and an expansion
//   still above the capacity (a region repeated more often than a page
//   holds) is split, so every emitted page (before residuals) holds at most
//   the capacity.
// - Every SDK call goes through Env::spatial_call (fault injection); the
//   cursor, index, selection mask, compacted geometry and row leases are
//   owned and retired on every exit path.
// - Predicate and residual row errors remain on possible pairs through
//   demand_pairs. MatchState retains unresolved left-row membership until
//   a known match or result demand settles it (contracts/limit.md).

#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_values.hpp"

#include <functional>
#include <memory>
#include <string>

namespace cugeo::geometry::cudf::detail::stage {

class RowErrorScope;
class MatchState;

// Applies a pair condition, retaining unresolved output rows and recording
// known versus unresolved matches. Left-input existence does not affect
// whether a right-side match settles SEMI / ANTI membership.
[[nodiscard]] Frame demand_pairs(Env& env, Frame frame, Column condition,
                                  Frame const& left, Frame const& right,
                                  std::shared_ptr<::cudf::column> left_positions,
                                  std::shared_ptr<::cudf::column> right_positions,
                                  MatchState* matches);

// The join relation's rows (left ++ right fields, ids and lineage) for
// `positions` (INT32 rows) of one input, the other input's fields all SQL
// NULL and its ids UINT64_MAX: `positions` index `left` when `keep_left`
// (a LEFT join's unmatched rows), else `right`. The other frame is read for
// its column kinds, types and lineage count only. L4 builds the key frame
// of region rows with it (AggregateState::key_values) and folds a LEFT
// join's unmatched region rows through AggregateState::accumulate.
// A frame with `frame`'s columns as NULL constants (no rows of its own): the
// NULL side of a null-extended row.
[[nodiscard]] Frame null_columns(Env& env, Frame const& frame);
[[nodiscard]] Frame null_extended_rows(Env& env, Frame const& left, Frame const& right,
                                       ::cudf::column_view positions, bool keep_left);

// The frame of the join relation (left ++ right fields, ids and lineage) at
// join-input positions `left_map` / `right_map` (INT32): value columns are
// lazy gathers, geometry columns aligned through the gathered ids. A null
// map marks a null-extended side: its columns are SQL NULL and its ids the
// sentinel UINT64_MAX.
[[nodiscard]] Frame pair_frame(Env& env, Frame const& left, Frame const& right,
                               std::shared_ptr<::cudf::column> left_map,
                               std::shared_ptr<::cudf::column> right_map);

// The frame of the join relation pairing position i of `left` with position
// i of `right`, for i in [begin, end): pair_frame over equal identity maps,
// with each side's rows sliced in place instead of gathered.
[[nodiscard]] Frame positional_pair_frame(Env& env, Frame const& left, Frame const& right,
                                          ::cudf::size_type begin, ::cudf::size_type end);

// Wraps the frame of one join input so that an operand expression (whose
// FIELD ordinals index the join's field list, left ++ right) evaluates over
// it: the right input's columns sit after `left_fields` placeholders the
// operand never reads (StagePlan proved it reads only its own input).
[[nodiscard]] Frame operand_frame(Frame const& input, bool left, std::size_t left_fields);

// The rows of `left` at `positions` (INT32, ascending), as frames of the
// left input's fields of at most `page` rows each, handed to `sink`; one
// empty frame when there is no row. False when the sink stopped. The output
// of a SEMI / ANTI pair join.
bool emit_left_rows(Env& env, Frame const& left, ::cudf::column_view positions,
                    std::uint64_t page, std::function<bool(Frame const&)> const& sink);

// A join whose output is PAIRS, run page by page by the stage runtime
// (SPATIAL_JOIN here, EQUI_JOIN in stage_equi_join.hpp, KNN_JOIN in
// stage_knn_join.hpp).
class PairJoinState {
 public:
  PairJoinState() = default;
  PairJoinState(PairJoinState const&) = delete;
  PairJoinState& operator=(PairJoinState const&) = delete;
  virtual ~PairJoinState() = default;
  // Fresh pass progress sharing this join's resident preparation. Current
  // partition preparations stay with their visit and are never shared.
  [[nodiscard]] virtual std::unique_ptr<PairJoinState> new_pass() const = 0;

  // Which join input (if any) is not resident in this run: the streamed
  // chunk, or the page of an upstream join (a chained join).
  enum class Streamed : std::uint8_t { kNone, kLeft, kRight };
  // Consumes one page; false stops the run early (every consumer is
  // satisfied, e.g. a full LIMIT): any cursor is cancelled.
  using PageSink = std::function<bool(Frame const&)>;

  // Emits the pairs of `left` x `right` (the frames of the join's inputs for
  // this run) to `sink`, one page at a time, and at least one (possibly
  // empty) page unless the sink stopped the run. The resident side's frame
  // must be the same on every run of one execution.
  virtual void run(Env& env, Frame const& left, Frame const& right, Streamed streamed,
                   PageSink const& sink) = 0;
  // Rows a LEFT join must still emit once the runs of a pass are over
  // (see SpatialJoinState::finish); INNER joins never have any.
  [[nodiscard]] virtual bool unmatched_pending() const noexcept { return false; }
  virtual bool finish(Env& /*env*/, Frame const& /*left*/, PageSink const& /*sink*/) {
    return true;
  }
};

class SpatialJoinState final : public PairJoinState {
 public:
  SpatialJoinState(StagePlan const& plan, std::size_t stage);
  ~SpatialJoinState() override;
  [[nodiscard]] std::unique_ptr<PairJoinState> new_pass() const override;

  // The moving input (PairJoinState::Streamed) must be the Point side; a
  // sink that stops the run cancels the cursor.

  // Emits every pair of `left` x `right` (the frames of the join's left and
  // right inputs for this run) that satisfies the whole ON condition (the
  // driving spatial predicate, then every residual conjunct) to `sink`, one
  // page at a time, and at least one (possibly empty) page unless the sink
  // stopped the run. The region side's frame must be the same resident frame
  // on every run of one execution.
  //
  // A LEFT join (contract §10) also emits every left (preserved) row no pair
  // matched, once, null-extended (right fields NULL, right ids UINT64_MAX):
  // at the end of the run when the left input moves (Streamed::kLeft: a
  // streamed chunk or an upstream page), else at finish().
  void run(Env& env, Frame const& left, Frame const& right, Streamed streamed,
           PageSink const& sink) override;

  // A LEFT join over a resident left input ran since the last finish().
  [[nodiscard]] bool unmatched_pending() const noexcept override;
  // Emits the resident left rows no pair of the runs since the last
  // finish() matched (`left` is the same frame those runs saw) and resets
  // the match state for the next pass. Call after the join's last run of a
  // pass (after the stream, or at the end of the root's pass) and before
  // any breaker it drives finalizes. False when the sink stopped.
  bool finish(Env& env, Frame const& left, PageSink const& sink) override;

  // A LEFT join over a resident left input whose pairs the region reduction
  // (stage_region_reduction.hpp) reduced without run(): marks the left rows
  // at `positions` (INT32 positions of `left`, the frame run() and finish()
  // see) matched, so finish() emits only rows neither path matched. `right`
  // is a frame of the right input, read for its column kinds and types only.
  void mark_matched(Env& env, Frame const& left, Frame const& right,
                    ::cudf::column_view positions);
  // finish() for a caller that folds the unmatched rows itself: their
  // positions (INT32, ascending) in `left`, or null when no run or mark
  // happened since the last finish; the state is reset as by finish().
  [[nodiscard]] std::unique_ptr<::cudf::column> take_unmatched(Env& env, Frame const& left);
  // The region side moves to another frame of the same rows (a partitioned
  // region input uploaded again): the prepared index and resident operands
  // are dropped and prepared over the next run's frame; decisions and LEFT
  // match state stay.
  void release_region() noexcept;
  // A LEFT join's match state, between the runs of one pass, moves to host
  // memory (returning the device bytes released) and back before the next
  // run, mark_matched() or finish(). No state: nothing moves.
  std::uint64_t spill_matches(Env& env);
  void restore_matches(Env& env);
  [[nodiscard]] bool matches_on_device() const noexcept;

  // A run against one row-range partition of the join's partitioned side
  // (stage_partitioned_region.cpp): every pair of `left` x `right` as run()
  // emits it, where `probe` names the other (unpartitioned) side, streamed,
  // resident or an upstream join's page, and the partitioned side is the grid
  // of a Point x Point DWithin join or the region side of a Point x region
  // join (any other observed pair is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE). Call
  // release_region() before the next partition. A LEFT join (the probe is
  // its left input) holds the probe frame's match state over its
  // partitions, from the run with `first` set; finish() emits its unmatched
  // rows once the frame met every partition.
  void run_partition(Env& env, Frame const& left, Frame const& right, Streamed probe,
                     PageSink const& sink, bool first);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
