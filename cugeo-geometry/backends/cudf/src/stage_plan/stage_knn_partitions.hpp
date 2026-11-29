// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// See every target partition before emitting results. Source row ids can supply
// global geometry/frame identities only for contiguous source-order partitions.

#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_knn_candidates.hpp"

#include <cstddef>
#include <optional>

namespace cugeo::geometry::cudf::detail::stage {

class KnnTargetPartitions final {
 public:
  // `scope`: the row-error scope of the LIMIT above a KNN_JOIN, or nullptr.
  KnnTargetPartitions(StagePlan const& plan, std::size_t stage, RowErrorScope* scope);

  // Searches query frame `left` against target partition `right` (a frame
  // of the join's target input) and folds its pairs into the selection.
  // Under the scope, a partition whose search records the SRID error names
  // the query rows that raised it (KnnJoinState::errored_queries).
  void add(Env& env, Frame const& left, Frame const& right);

  // The selected pairs of `left` (the frame every add() read) as PAIRS
  // pages of at most KnnJoinState::page_capacity pairs, or one empty page
  // when there is none; a query row that raised the SRID error in any
  // partition has none, though a partition without a present target paired
  // it. False when the sink stopped. Leaves the selection empty.
  bool emit(Env& env, Frame const& left, PairJoinState::PageSink const& sink);

 private:
  StagePlan const& plan_;
  std::size_t stage_;
  KnnJoinRegion const& region_;
  std::size_t target_relation_;
  RowErrorScope* scope_;
  KnnCandidates candidates_;
  // The target row of each retained candidate, in the candidates' order.
  std::optional<Frame> targets_;
  // Per row of the query frame: whether it raised the SRID error in a
  // partition's search (BOOL8), or null.
  std::shared_ptr<::cudf::column> errored_;
};

}
