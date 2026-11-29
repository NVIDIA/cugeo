// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Eligibility, multiplicity, ties and NULL-distance fill follow
// cugeo-geometry/backends/cudf/contracts/knn-join.md.

#include "stage_plan/stage_join.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include <functional>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

class KnnJoinState final : public PairJoinState {
 public:
  // `scope`: the row-error scope of the LIMIT above the join
  // (StageRuntime::row_error_scope), or nullptr.
  KnnJoinState(StagePlan const& plan, std::size_t stage, RowErrorScope* scope);
  ~KnnJoinState() override;
  [[nodiscard]] std::unique_ptr<PairJoinState> new_pass() const override;

  // `left` is the query input's frame, `right` the target input's (the same
  // resident frame on every run); the moving input, if any, is the query.
  void run(Env& env, Frame const& left, Frame const& right, Streamed streamed,
           PageSink const& sink) override;

  // One run's pairs as frame positions instead of PAIRS pages: `queries`
  // (INT32 rows of `left`), `targets` (INT32 rows of `right`) and
  // `distances` (FLOAT64, NULL for a NULL-distance pair), each call one page
  // of run()'s, in run()'s order; false stops the run. A run here counts in
  // none of the join's run, page or pair telemetry (Env::KnnJoins).
  using PositionSink = std::function<bool(::cudf::column_view queries, ::cudf::column_view targets,
                                          ::cudf::column_view distances)>;
  void run_positions(Env& env, Frame const& left, Frame const& right,
                     PositionSink const& sink);

  // After a run that recorded its SRID error with the scope: per row of its
  // `left`, whether that query row raised it (BOOL8, no nulls); else null.
  [[nodiscard]] std::shared_ptr<::cudf::column> errored_queries() const;

  // Per row of `right`, a frame of the target input: whether its target
  // operand is NULL or EMPTY (BOOL8, no nulls).
  [[nodiscard]] std::unique_ptr<::cudf::column> absent_targets(Env& env, Frame const& right);

  // The pairs a page holds: Env::knn_join_page_capacity, else
  // Env::page_bytes over the bytes of a pair of `left` and `right`, clamped
  // to [1, 2^31 - 1].
  [[nodiscard]] static std::uint64_t page_capacity(Env& env, Frame const& left,
                                                   Frame const& right);

  // Hands `sink` the PAIRS page of KNN_JOIN `join` over `left` and `right`
  // with pair rows `queries` and `targets` (INT32) and `distances` (FLOAT64)
  // and counts it in the page and pair telemetry (Env::KnnJoins); returns
  // the sink's answer.
  static bool emit_page(Env& env, std::size_t join, Frame const& left, Frame const& right,
                        std::shared_ptr<::cudf::column> queries,
                        std::shared_ptr<::cudf::column> targets,
                        std::shared_ptr<::cudf::column> distances, PageSink const& sink);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
