// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "stage_plan/stage_runtime.hpp"

#include "stage_plan/stage_aggregate.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_knn_group_bound.hpp"
#include "stage_plan/stage_reclaimable.hpp"
#include "stage_plan/stage_region_point_count.hpp"
#include "stage_plan/stage_region_reduction.hpp"
#include "stage_plan/stage_segment_run.hpp"

#include <cudf/column/column.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// TOP_K's bounded exact merge, for the TOP_K breaker over its stream's
// chunks and for a resident TOP_K over its input's finish parts: the winners
// of the frames added so far. A frame of at most `limit` rows is held as it
// is, a larger one by its candidates (top_rows), and one of no row only
// while no other is held; the held frames merge (ordered_top_rows) once
// they hold `limit` rows and at finish, so they hold fewer than 2 * limit
// rows in at most limit + 1 frames, and an add costs its own frame plus any
// merge it completes. The winners of the union of every frame's candidates
// are the winners of the frames' concatenation when each frame's row ids
// continue the frames before it: the selection breaks key ties by
// ascending row id. Selections run in the caller's `scratch`.
class TopKWinners final {
 public:
  // Adds `rows` (rows of `relation`'s input, the TOP_K relation's keys and
  // limit applying), owned as `kept_relation`'s rows (own_relation). On
  // failure the winners are as they were, so a caller can run it again.
  void add(Env& env, Relation const& relation, std::size_t kept_relation, Frame const& rows,
           BoundaryOrderedLimitScratch& scratch);
  // The winners in the relation's order, at most `limit` rows; nullopt when
  // nothing was added. Leaves nothing held.
  [[nodiscard]] std::optional<Frame> finish(Env& env, Relation const& relation,
                                            std::size_t kept_relation,
                                            BoundaryOrderedLimitScratch& scratch);

 private:
  std::vector<Frame> parts_;
  std::uint64_t rows_{};
  // `parts_` is one frame, in the relation's order.
  bool ordered_{};
};

struct StageRuntime::Breaker final {
  std::unique_ptr<AggregateState> aggregate;
  // The fused chain into this stage, when its frames can run its segments
  // (StageRuntime::segment_run).
  std::unique_ptr<SegmentRun> segments;
  // Owned rows kept so far, in stream order: LIMIT at most `limit` rows,
  // SORT and RESULT every chunk (concatenated once, at finalize, so merging
  // stays linear).
  std::vector<Frame> kept;
  std::uint64_t kept_rows{};
  // TOP_K's running winners, and the selection workspace each chunk's
  // selection and each merge borrow (reclaimed whenever none does).
  TopKWinners top_k;
  std::unique_ptr<ReclaimableSelectionScratch> top_k_scratch;

  // The state StageRuntime::spill_at_least reclaims device memory from, or
  // nullptr (kept rows do not spill).
  [[nodiscard]] ReclaimableState* reclaimable() const noexcept {
    if (aggregate != nullptr) return aggregate.get();
    return top_k_scratch.get();
  }
};


namespace runtime_internal {

using ColumnPtr = std::shared_ptr<::cudf::column>;

using Role = StageRole;

Frame prefix(Env& env, Frame const& input, ::cudf::size_type rows);

}

}
