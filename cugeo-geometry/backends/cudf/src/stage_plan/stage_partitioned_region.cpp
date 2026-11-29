// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Partitioned region inputs in the stage runtime (stage_partitioned_region.hpp).

#include "stage_plan/stage_partitioned_region.hpp"

#include "api_boundary.hpp"
#include "partitioned_input.hpp"
#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_knn_partitions.hpp"
#include "stage_plan/stage_region_reduction.hpp"
#include "stage_plan/stage_runtime_internal.hpp"

#include <algorithm>

namespace cugeo::geometry::cudf::detail::stage {

using runtime_internal::Role;

std::vector<std::size_t> region_partition_inputs(
    std::vector<StageRole> const& roles, std::vector<std::size_t> const& slots,
    std::vector<std::size_t> const& partitioned_slots, std::vector<std::size_t> const& owners) {
  std::vector<std::size_t> inputs(roles.size(), kNone);
  for (std::size_t s = 0; s < roles.size(); ++s) {
    if (roles[s] == StageRole::kPartitioned || slots[s] == kNone) continue;
    auto const found = std::find(partitioned_slots.begin(), partitioned_slots.end(), slots[s]);
    if (found == partitioned_slots.end()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned stage of no partitioned input");
    }
    inputs[s] = owners[static_cast<std::size_t>(found - partitioned_slots.begin())];
  }
  return inputs;
}

PartitionedInput* StageRuntime::region_partitions(std::size_t stage) const {
  auto const index = region_inputs_[stage];
  return index == kNone ? nullptr : partitioned_[index];
}

void StageRuntime::plan_partition_scans() {
  // A SPATIAL_JOIN or KNN_JOIN scans its partitioned side once per run: per
  // streamed frame, or per pass of its resident-driven root.
  std::vector<bool> rescanned(partitioned_.size(), false);
  for (std::size_t s = 0; s < region_inputs_.size(); ++s) {
    auto const index = region_inputs_[s];
    if (index == kNone) continue;
    rescanned[index] = rescanned[index] || stream_driven_[s] || last_pass_[roots_[s]] > 0;
  }
  for (std::size_t index = 0; index < partitioned_.size(); ++index) {
    partitioned_[index]->expect_rescans(rescanned[index]);
  }
}

namespace {

void reset_frames(std::vector<std::shared_ptr<Frame>>& frames) {
  for (auto& frame : frames) frame.reset();
}

// The runtime binds one partition at a time (one set of partitioned frames
// and one active input): a scan begun while another is bound would rebind
// that scan's input and drop its frames. Admission keeps a SPATIAL_JOIN's
// partitioned side to that one join (stage_roles.cpp); this is the run-time
// guard.
void expect_unbound(PartitionedInput const* active) {
  if (active != nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partition scan begun inside another partition");
  }
}

// Runs `body` once per partition of `input`, with the partition bound for
// the partitioned stages; `current` is the binding the other inputs read.
template <typename Body>
void scan(Env& env, PartitionedInput& input, ProgramTableBinding const* const& current,
          std::vector<std::shared_ptr<Frame>>& frames, PartitionedInput*& active, Body&& body) {
  struct Leave final {
    std::vector<std::shared_ptr<Frame>>& frames;
    PartitionedInput*& active;
    ~Leave() {
      reset_frames(frames);
      active = nullptr;
    }
  };
  expect_unbound(active);
  input.begin_scan(env.stream);
  while (input.next(env.stream, *current)) {
    Leave leave{frames, active};
    reset_frames(frames);
    active = &input;
    body(input.index());
  }
}

}

void StageRuntime::search_knn_partitions(std::size_t stage, Frame const& left,
                                         KnnTargetPartitions& selected, bool first) {
  auto& input = *region_partitions(stage);
  auto const right_stage = stage_of(plan_, plan_.relations()[plan_.knn_join(stage).join].right);
  ++env_.knn_join.runs;
  if (visit_->binding == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned KNN binding");
  expect_unbound(visit_->partition_input);
  // Each partition's search reads every pair: a consumer's LIMIT applies to
  // the selected pairs only.
  env_.join_stop_rows = 0;
  // A query frame with no row has no pair. The first run searches every
  // partition whatever its rows, so the target side is evaluated and its
  // index decided at least once, as over a resident target; a later run
  // with no query row reads no partition.
  if (left.rows == 0 && !first) {
    ++env_.knn_join.empty_query_runs;
    return;
  }
  auto const search = [&](bool empty) {
    struct Leave final {
      std::vector<std::shared_ptr<Frame>>& frames;
      PartitionedInput*& active;
      bool& empty;
      ~Leave() {
        reset_frames(frames);
        active = nullptr;
        empty = false;
      }
    } leave{visit_->partition, visit_->partition_input, visit_->partition_empty};
    reset_frames(visit_->partition);
    visit_->partition_input = &input;
    visit_->partition_empty = empty;
    selected.add(env_, left, output(right_stage));
  };
  input.begin_scan(env_.stream);
  auto scanned = false;
  while (input.next(env_.stream, *visit_->binding)) {
    scanned = true;
    search(false);
  }
  // No partition (an empty input): the descriptor table, which binds like
  // the whole input (no rows), so the run pairs as over an empty target.
  if (!scanned) search(true);
}

void StageRuntime::run_partitioned_knn_join(std::size_t join) {
  auto const& relation = plan_.relations()[plan_.stages()[join].first_relation];
  ++evaluations_[join];
  if (bounds_[join] != nullptr) {
    env_.knn_top_k.generic_reason = "the target side is partitioned";
    ++env_.knn_top_k.full_state_frames;
  }
  // The query frame is evaluated once, before any partition is bound.
  auto const& left = output(stage_of(plan_, relation.input));
  KnnTargetPartitions selected{plan_, join, row_error_scope(join)};
  search_knn_partitions(join, left, selected, evaluations_[join] == 1);
  page_loop(join, [&](PairJoinState::PageSink const& sink) {
    (void)selected.emit(env_, left, sink);
  });
}

void StageRuntime::run_partitioned_join(std::size_t join) {
  if (plan_.stages()[join].implementation == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN) {
    run_partitioned_knn_join(join);
    return;
  }
  auto& input = *region_partitions(join);
  auto const& relation = plan_.relations()[plan_.stages()[join].first_relation];
  auto const left_stage = stage_of(plan_, relation.input);
  auto const right_stage = stage_of(plan_, relation.right);
  // The partitioned side is the grid or the region side; the other one
  // probes it: streamed, resident, or an INNER join's upstream page
  // (stage_roles.cpp).
  auto const partitioned_left = roles_[left_stage] == Role::kPartitioned;
  auto const probe =
      partitioned_left ? PairJoinState::Streamed::kRight : PairJoinState::Streamed::kLeft;
  auto& state = visit_->joins[join];
  if (state == nullptr) {
    state = std::make_unique<SpatialJoinState>(plan_, join);
  }
  // A LEFT join preserving its partitioned (region) side keeps one match
  // state per partition: each partition is that join's resident left frame
  // for one run, and its unmatched rows wait for every run
  // (finish_partitioned_unmatched). Between its runs a partition's match
  // state is in host memory, so the device holds one partition's at a time.
  auto const preserved = partitioned_left && relation.left_join;
  auto const partition_state = [&](std::size_t partition) -> SpatialJoinState& {
    auto& states = visit_->partition_joins[join];
    if (states.size() <= partition) states.resize(partition + 1);
    if (states[partition] == nullptr) states[partition] = std::make_unique<SpatialJoinState>(plan_, join);
    states[partition]->restore_matches(env_);
    return *states[partition];
  };
  auto const moving = roles_[right_stage] == Role::kStreamed || roles_[right_stage] == Role::kPaged;
  ++evaluations_[join];
  // The probe frame is evaluated once, before any partition is bound.
  (void)output(partitioned_left ? right_stage : left_stage);
  if (visit_->binding == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned join binding");
  expect_unbound(visit_->partition_input);
  struct Leave final {
    std::vector<std::shared_ptr<Frame>>& frames;
    PartitionedInput*& active;
    bool& empty;
    ~Leave() {
      reset_frames(frames);
      active = nullptr;
      empty = false;
    }
  };
  auto first = true;
  // One run against the bound partition (or the empty descriptor table);
  // true when every consumer is a full LIMIT: the other partitions are not
  // read.
  auto const run = [&](bool empty) {
    Leave leave{visit_->partition, visit_->partition_input, visit_->partition_empty};
    reset_frames(visit_->partition);
    visit_->partition_input = &input;
    visit_->partition_empty = empty;
    auto const& left = output(left_stage);
    auto const& right = output(right_stage);
    auto& spatial = preserved && !empty ? partition_state(input.index())
                                        : static_cast<SpatialJoinState&>(*state);
    page_loop(join, [&](PairJoinState::PageSink const& sink) {
      if (reduce_run(join, left, right, spatial)) return;
      if (preserved && !empty) {
        spatial.run(env_, left, right,
                    moving ? PairJoinState::Streamed::kRight : PairJoinState::Streamed::kNone,
                    sink);
      } else {
        spatial.run_partition(env_, left, right, probe, sink, first);
      }
    });
    first = false;
    spatial.release_region();
    if (reductions_[join] != nullptr) reductions_[join]->release_region();
    if (preserved && !empty) spill_partition_matches(join, spatial);
    return satisfied(join);
  };
  input.begin_scan(env_.stream);
  auto stopped = false;
  while (input.next(env_.stream, *visit_->binding)) {
    if (run(false)) {
      stopped = true;
      break;
    }
  }
  if (stopped) input.release(env_.stream);
  // No partition (an empty input): the run meets the input's descriptor
  // table, which binds like the whole input (no rows), so the join's
  // consumers see its (empty) pages and a LEFT join's preserved rows are
  // null-extended, as with the input supplied whole.
  if (first) stopped = run(true);
  // A LEFT join's preserved probe frame that moves (a streamed chunk) has
  // met every partition: its unmatched rows now. A resident one's follow at
  // the end of its root's pass (finish_unmatched), as do a preserved
  // partitioned side's.
  auto& spatial = static_cast<SpatialJoinState&>(*state);
  if (roles_[left_stage] == Role::kStreamed && spatial.unmatched_pending() && !stopped) {
    auto const& left = output(left_stage);
    page_loop(join, [&](PairJoinState::PageSink const& sink) {
      (void)spatial.finish(env_, left, sink);
    });
  }
}

void StageRuntime::note_partition_matches(std::size_t join) {
  auto* hooks = stage_runtime_test_hooks();
  if (hooks == nullptr) return;
  auto const& states = visit_->partition_joins[join];
  auto const on_device = static_cast<std::uint64_t>(
      std::count_if(states.begin(), states.end(), [](auto const& state) {
        return state != nullptr && state->matches_on_device();
      }));
  hooks->partition_matches_peak = std::max(hooks->partition_matches_peak, on_device);
}

void StageRuntime::spill_partition_matches(std::size_t join, SpatialJoinState& state) {
  note_partition_matches(join);
  if (state.spill_matches(env_) == 0) return;
  if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) ++hooks->partition_match_spills;
}

bool StageRuntime::finish_partitioned_unmatched(std::size_t join) {
  auto& states = visit_->partition_joins[join];
  auto const pending = std::any_of(states.begin(), states.end(), [](auto const& state) {
    return state != nullptr && state->unmatched_pending();
  });
  if (!pending) return true;
  auto& input = *region_partitions(join);
  auto const left_stage = stage_of(plan_, plan_.relations()[plan_.stages()[join].first_relation].input);
  if (visit_->binding == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned join binding");
  auto stopped = false;
  scan(env_, input, visit_->binding, visit_->partition, visit_->partition_input,
       [&](std::size_t partition) {
         if (stopped || partition >= states.size() || states[partition] == nullptr ||
             !states[partition]->unmatched_pending()) {
           return;
         }
         auto const& left = output(left_stage);
         states[partition]->restore_matches(env_);
         note_partition_matches(join);
         page_loop(join, [&](PairJoinState::PageSink const& sink) {
           stopped = !states[partition]->finish(env_, left, sink);
         });
         states[partition].reset();
         stopped = stopped || satisfied(join);
       });
  return !stopped;
}

}
