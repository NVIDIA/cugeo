// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_join.hpp"

#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

class EquiJoinState final : public PairJoinState {
 public:
  // Pending pair and left-row membership errors follow demand_pairs and
  // MatchState, as for SpatialJoinState (contracts/limit.md).
  EquiJoinState(StagePlan const& plan, std::size_t stage);
  // A join inside another implementation's region (`region` must outlive
  // the state).
  EquiJoinState(StagePlan const& plan, std::size_t stage, EquiJoinRegion const& region);
  EquiJoinState(EquiJoinState const&) = delete;
  EquiJoinState& operator=(EquiJoinState const&) = delete;
  ~EquiJoinState() override;
  [[nodiscard]] std::unique_ptr<PairJoinState> new_pass() const override;

  // `streamed` names the probe input (kNone: both resident, the one with
  // fewer rows builds). The build input's frame must be the same resident
  // frame on every run of one execution.
  void run(Env& env, Frame const& left, Frame const& right, Streamed streamed,
           PageSink const& sink) override;
  // A LEFT join over a resident left input ran since the last finish().
  [[nodiscard]] bool unmatched_pending() const noexcept override;
  // Emits the resident left rows no pair of the runs since the last finish()
  // matched (`left` is the frame those runs saw) and resets the state.
  bool finish(Env& env, Frame const& left, PageSink const& sink) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
