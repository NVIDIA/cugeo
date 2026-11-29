// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Runs a fused chain (stage_segments.hpp) over each frame of its READ (each
// chunk of a streamed READ, or a resident READ's one frame) with late
// materialization. Each FILTER's condition is evaluated by the evaluator over
// the selected rows (guarded AND / OR / CASE, conjunct absorption and
// deferred row errors as for DEFAULT), and its TRUE rows become the next
// selection (cub::DeviceSelect::Flagged, one host read of its count): value
// columns are gathered lazily through the selection, never compacted, each
// distinct map composed once. A FILTER and the FILTERs after it whose
// conditions cannot raise select once: each condition is evaluated over the
// same rows and the results are ANDed on the device. A condition that can
// raise starts a selection, so it sees only the rows earlier selections
// kept, as the stacked FILTERs do. A FILTER whose ST_DWithin conjunct
// publishes its distance (filter_condition, POINT_METRIC_SCAN) passes it to
// the selected rows, where a bound ST_Distance reads it. Each PROJECT
// evaluates its demanded items over the selected rows only. The consumer
// takes the result: a keyless AGGREGATE folds it; a TOP_K selects its
// candidates from its keys and evaluates the last PROJECT's other items over
// the candidates' rows alone, so an item no key reads raises its row errors
// only with its candidate (contracts/limit.md). Those items are evaluated
// over the last PROJECT's input at the candidates when they read only what
// that input holds (FusedChain::last_input_holds_items); otherwise the
// chain's PROJECTs are evaluated again over the candidates' frame rows, the
// last PROJECT's items the chain evaluated without row errors gathered
// instead.
//
// A frame with deferred row errors of its own, a column kind other than a
// value, scalar or row-aligned geometry, or a FILTER condition that carries
// row errors runs the chain's stages DEFAULT instead, before any consumer
// state changes.

#include "stage_plan/stage_segments.hpp"
#include "stage_plan/stage_values.hpp"

#include <cstddef>
#include <memory>
#include <optional>

namespace cugeo::geometry::cudf::detail::stage {

class SegmentRun final {
 public:
  SegmentRun(StagePlan const& plan, FusedChain const& chain);

  // The chain's output over a producer frame: rows of the consumer's input
  // relation, and their positions in the frame (INT32; null: every row).
  // `last_input` is the last PROJECT's input over the same rows, kept when
  // FusedChain::last_input_holds_items.
  struct Rows final {
    Frame frame;
    std::shared_ptr<::cudf::column> positions;
    std::optional<Frame> last_input;
  };

  // Why `frame` (a producer frame) runs DEFAULT, or nullptr when the chain
  // takes it.
  [[nodiscard]] char const* declines(Env& env, Frame const& frame) const;

  // The chain's output over `frame`, or nullopt when a FILTER's condition
  // carries row errors or a column cannot follow the selection (DEFAULT runs
  // the frame).
  [[nodiscard]] std::optional<Rows> run(Env& env, Frame const& frame) const;

  // kTopK: the TOP_K's candidates among `rows` (at most its limit), as rows
  // of its input relation with every PROJECT item over them, selected in
  // `scratch` (top_positions).
  [[nodiscard]] Frame top_k(Env& env, Frame const& frame, Rows const& rows,
                            BoundaryOrderedLimitScratch& scratch) const;

  [[nodiscard]] FusedChain const& chain() const noexcept { return chain_; }

 private:
  StagePlan const& plan_;
  FusedChain const& chain_;
};

}
