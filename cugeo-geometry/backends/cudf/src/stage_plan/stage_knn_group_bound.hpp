// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// KNN_JOIN's group bound (docs/implementation/consumer-demand-adr.md,
// "Strategies"; admitted by stage_knn_group_bound_rule.hpp). Under the
// REDUCE and BOUND terms of the AGGREGATE and TOP_K above it, a fixed-k
// Point x region KNN join delivers to the AGGREGATE the pairs of every group
// the TOP_K can keep, each group whole; any other group it delivers is
// whole too (frames delivered whole, and the replay's repeated-key groups
// past the kept bound). Every delivered pair is DEFAULT's, searched once:
//
// - Per query frame, the branch-and-bound (knn_group_bound_fast) returns the
//   frame's TopK groups with their aggregate, pruning the query rows whose
//   certified bound cannot beat the running limit-th aggregate, and the
//   exact search's pairs (DEFAULT's pairs, in DEFAULT's order). A frame
//   whose groups cannot outnumber the room left in the running TopK (its
//   rows, or its key ids' span, bound them), and a frame the
//   branch-and-bound declines, is delivered whole instead: DEFAULT's pairs
//   of its rows go to the page sink at once, a slice of rows at a time.
// - The running TopK of the selected groups and, per frame, the AGGREGATE's
//   input rows of its groups built from those pairs (a spillable piece;
//   past the pair budget, the query rows instead) are held until the input
//   ends; finish() folds the pieces' rows of the running TopK's groups into
//   the AGGREGATE and pages held query rows through DEFAULT. DEFAULT's pairs
//   make every delivered aggregate, so the TOP_K above keeps exactly
//   DEFAULT's rows.
// - A group is pruned only once no unread frame can add to it. A complete
//   query input is one frame. Over a streamed input, the chunks' keys must
//   be disjoint (StreamedKeyDisjointness, over the chunks read so far); on a
//   key repeated across chunks the rest of the pass only records keys and
//   asks for a replay pass (wants_replay), which runs every chunk again
//   except those the first pass delivered whole (the rewound stream repeats
//   its chunks), with the repeated keys' rows (D) kept whole for one frame
//   at finish(), or, once they outgrow the largest chunk or once a
//   first-pass chunk was delivered whole, delivered as DEFAULT's pairs with
//   every later D row.
// - A stream it cannot rewind and a partitioned target are not its: the
//   runtime runs DEFAULT for every frame (StageRuntime::bound_run).

#include "stage_plan/stage_knn_group_bound_rule.hpp"
#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_reclaimable.hpp"
#include "stage_plan/stage_values.hpp"

#include <memory>
#include <optional>

namespace cugeo::geometry::cudf::detail {
struct PointRegionKnnPairs;
}

namespace cugeo::geometry::cudf::detail::stage {

class AggregateState;
class KnnJoinState;
class RegionIndex;

class KnnGroupBound final : public ReclaimableState {
 public:
  KnnGroupBound(StagePlan const& plan, std::size_t stage, KnnGroupBoundFacts facts);
  KnnGroupBound(KnnGroupBound const&) = delete;
  KnnGroupBound& operator=(KnnGroupBound const&) = delete;
  ~KnnGroupBound() override;

  // The AGGREGATE stage the pairs go to.
  [[nodiscard]] std::size_t aggregate_stage() const noexcept;

  // One run of the join over query frame `query` and its resident target
  // frame `target`, through `join` (the stage's DEFAULT state). `chunk`: a
  // chunk of a rewindable stream, whose selected groups are held for
  // finish() (a frame delivered whole, and D rows past the kept bound, go to
  // `sink` now); otherwise the complete query input, whose groups' pairs go
  // to `sink` before it returns.
  // `aggregate`: the AGGREGATE's state, into which held groups' rows fold.
  void run(Env& env, Frame const& query, Frame const& target, bool chunk, KnnJoinState& join,
           PairJoinState::PageSink const& sink, AggregateState& aggregate);
  // A chunk ran since the last finish().
  [[nodiscard]] bool pending() const noexcept;
  // After the last chunk of a pass: whether the stream must be read again
  // (a key repeated across chunks). At most once.
  [[nodiscard]] bool wants_replay() const noexcept;
  // The executor rewound the stream: the next run() is chunk 0 of the
  // replay pass.
  void begin_replay();
  // After the last chunk of the last pass: the held groups' pairs to `sink`,
  // and one empty page when the pass delivered none, through `join` over
  // the branch-and-bound's target index (share_group_bound_targets), which
  // it then releases.
  void finish(Env& env, Frame const& target, KnnJoinState& join,
              PairJoinState::PageSink const& sink, AggregateState& aggregate);

  // Releases the key certificate's spare words
  // (StreamedKeyDisjointness::release_spare), then, while short of `bytes`,
  // spills held pieces to the host (a piece that is not plain values, or
  // that finds no device memory to pack, stays), then releases the
  // branch-and-bound's target index (the next frame prepares it again;
  // counted as the bytes the SDK reports it retained, none while DEFAULT's
  // join shares it). The running TopK, the query rows held past the pair
  // budget and the replay's kept rows are not spillable. Returns the bytes
  // freed.
  std::uint64_t spill_at_least(Env& env, std::uint64_t bytes) override;

 protected:
  // The held pieces only (the running frame may hold the index, the
  // certificate and the TopK).
  std::uint64_t spill_while_borrowed(Env& env, std::uint64_t bytes) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The branch-and-bound over one query frame (stage_knn_group_bound_fast.cpp):
// the frame's TopK in the TOP_K input's layout, or nullopt when the frame is
// outside the kernel's preconditions or the kernel declined it (nothing
// observable done). `targets`: the strategy's target index, which the call
// reuses when it holds one over `target`'s regions for the same target frame
// and geometry identity, and otherwise prepares, replacing any other; when
// it is released and how its device bytes count: contracts/knn-join.md,
// "Group bound". `pruning_floor`: see PointRegionKnnAverageTopKRequest
// (non-finite never prunes). `pairs`, if set, receives the exact search's
// pairs (PointRegionKnnPairs; query rows are `query`'s, target rows
// `target`'s), complete only when the call returns a TopK.
[[nodiscard]] std::optional<Frame> knn_group_bound_fast(Env& env, KnnGroupBoundFacts const& facts,
                                                        Frame const& query, Frame const& target,
                                                        RegionIndex& targets,
                                                        double pruning_floor,
                                                        PointRegionKnnPairs* pairs);

// After the last knn_group_bound_fast call over `target`: registers
// `targets` (RegionIndex::share) under `target`'s region operand, so
// DEFAULT's join over the same frame reuses it rather than preparing its
// own. Not before: the kernel counts the index's reuse from its own cursors.
void share_group_bound_targets(Env& env, KnnGroupBoundFacts const& facts, Frame const& target,
                               RegionIndex& targets);

}
