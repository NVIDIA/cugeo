// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_runtime_internal.hpp"

#include "api_boundary.hpp"
#include "stage_plan/stage_equi_join.hpp"
#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_knn_group_bound.hpp"
#include "stage_plan/stage_knn_join.hpp"
#include "stage_plan/stage_region_reduction.hpp"

#include <algorithm>
#include <functional>

namespace cugeo::geometry::cudf::detail::stage {

using namespace runtime_internal;

void StageRuntime::run_join(std::size_t join) {
  (void)qualify(join);
  if (rejected(join)) {
    page_loop(join, [&](PairJoinState::PageSink const& sink) {
      (void)sink(empty_relation(env_, plan_.stages()[join].output()));
    });
    return;
  }
  if (auto const guarded = guarded_input(plan_, join);
      guarded && output(guarded->first).rows == 0) {
    auto const preserved = output(guarded->first);
    page_loop(join, [&](PairJoinState::PageSink const& sink) {
      (void)sink(preserved);
    });
    return;
  }
  if (region_partitions(join) != nullptr) {
    run_partitioned_join(join);
    return;
  }
  auto const& relation = plan_.relations()[plan_.stages()[join].first_relation];
  auto const left_stage = stage_of(plan_, relation.input);
  auto const right_stage = stage_of(plan_, relation.right);
  auto const& left = output(left_stage);
  auto const& right = output(right_stage);
  // The non-resident side: the streamed chunk, or an upstream join's page.
  auto const moving = [&](std::size_t stage) {
    return roles_[stage] == Role::kStreamed || roles_[stage] == Role::kPaged;
  };
  auto const streamed = moving(left_stage)    ? PairJoinState::Streamed::kLeft
                        : moving(right_stage) ? PairJoinState::Streamed::kRight
                                              : PairJoinState::Streamed::kNone;
  auto& state = visit_->joins[join];
  if (state == nullptr) {
    auto& preparation = join_preparations_[join];
    if (preparation == nullptr) {
      auto* const scope = row_error_scope(join);
      switch (plan_.stages()[join].implementation) {
        case CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN:
          preparation = std::make_unique<EquiJoinState>(plan_, join);
          break;
        case CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN:
          preparation = std::make_unique<KnnJoinState>(plan_, join, scope);
          break;
        default: preparation = std::make_unique<SpatialJoinState>(plan_, join); break;
      }
    }
    state = preparation->new_pass();
  }
  ++evaluations_[join];
  page_loop(join, [&](PairJoinState::PageSink const& sink) {
    if (reduce_run(join, left, right, *state)) return;
    if (bound_run(join, left, right, streamed, *state, sink)) return;
    state->run(env_, left, right, streamed, sink);
  });
}

bool StageRuntime::bound_run(std::size_t join, Frame const& left, Frame const& right,
                             PairJoinState::Streamed streamed, PairJoinState& state,
                             PairJoinState::PageSink const& sink) {
  auto* const bound = bounds_[join].get();
  if (bound == nullptr) return false;
  auto const aggregate = bound->aggregate_stage();
  auto* const knn = dynamic_cast<KnnJoinState*>(&state);
  auto const* hooks = stage_runtime_test_hooks();
  // Over a stream, the groups of every chunk of a pass are held for the
  // pass's end: the bound takes every chunk of a pass over a rewindable
  // stream, or none.
  auto const chunk = streamed == PairJoinState::Streamed::kLeft;
  char const* unpruned = nullptr;
  if (chunk && !rewindable_) unpruned = "the query input cannot be rewound";
  if (hooks != nullptr && hooks->knn_top_k_full_state) unpruned = "the test hook runs DEFAULT";
  (void)qualify(aggregate);
  if (streamed == PairJoinState::Streamed::kRight || knn == nullptr ||
      !folds_page(aggregate, join) || collected_[aggregate] || rejected(aggregate)) {
    unpruned = "the AGGREGATE does not fold the join's pages";
  }
  if (unpruned != nullptr) {
    if (bound->pending()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group bound run left a pass");
    }
    env_.knn_top_k.generic_reason = unpruned;
    ++env_.knn_top_k.full_state_frames;
    return false;
  }
  auto& groups = aggregate_state(aggregate);
  ReclaimableState::Borrow borrow{*bound};
  bound->run(env_, left, right, chunk, *knn, sink, groups);
  return true;
}

AggregateState& StageRuntime::aggregate_state(std::size_t stage) {
  auto& breaker = breakers_[stage];
  if (breaker == nullptr) breaker = std::make_unique<Breaker>();
  if (breaker->aggregate == nullptr) {
    auto const aggregate = plan_.stages()[stage].first_relation;
    breaker->aggregate =
        std::make_unique<AggregateState>(plan_, aggregate, build_keys(aggregate));
  }
  return *breaker->aggregate;
}

void StageRuntime::finish_bounds(std::vector<std::size_t>& replays) {
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    auto* const bound = bounds_[s].get();
    if (bound == nullptr || !bound->pending()) continue;
    if (!visit_->active_joins[s] || parents_[s] != kNone) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group bound pass without its join");
    }
    if (bound->wants_replay()) {
      replays.push_back(bound->aggregate_stage());
      continue;
    }
    auto& state = visit_->joins[s];
    auto* const knn = dynamic_cast<KnnJoinState*>(state.get());
    if (knn == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN group bound state");
    auto const& relation = plan_.relations()[plan_.stages()[s].first_relation];
    auto const& target = output(stage_of(plan_, relation.right));
    auto& groups = aggregate_state(bound->aggregate_stage());
    ReclaimableState::Borrow borrow{*bound};
    page_loop(s, [&](PairJoinState::PageSink const& sink) {
      bound->finish(env_, target, *knn, sink, groups);
    });
  }
}

bool StageRuntime::reduce_run(std::size_t join, Frame const& left, Frame const& right,
                              PairJoinState& state) {
  auto* const reduction = reductions_[join].get();
  if (reduction == nullptr) return false;
  auto const aggregate = reduction->aggregate_stage();
  if (!folds_page(aggregate, join) || collected_[aggregate]) return false;
  (void)qualify(aggregate);
  if (rejected(aggregate)) return false;
  auto* const spatial = dynamic_cast<SpatialJoinState*>(&state);
  if (spatial == nullptr) return false;
  auto& breaker = breakers_[aggregate];
  if (breaker == nullptr) breaker = std::make_unique<Breaker>();
  if (breaker->aggregate == nullptr) {
    breaker->aggregate =
        std::make_unique<AggregateState>(plan_, plan_.stages()[aggregate].first_relation);
  }
  ReclaimableState::Borrow borrow{*breaker->aggregate};
  return reduction->run(env_, left, right, *spatial, *breaker->aggregate);
}

bool StageRuntime::reads_page(std::size_t stage, std::size_t join) const {
  auto const pass = pass_of(join);
  if (!runnable(stage) || completed_[stage] || passes_[stage] > pass) return false;
  return !(visit_->streaming && stream_driven_[join] &&
           consumer_progress_[stage].prefix > visit_->chunk_ordinal);
}

bool StageRuntime::folds_page(std::size_t stage, std::size_t join) const {
  return reads_page(stage, join) && roles_[stage] == Role::kBreaker && drivers_[stage] == join &&
         (stream_driven_[join] ? visit_->active[stage] : passes_[stage] == pass_of(join)) &&
         !resident_[stage].has_value();
}

void StageRuntime::page_loop(
    std::size_t join, std::function<void(PairJoinState::PageSink const&)> const& emit) {
  auto const probing = visit_->probing_guard != kNone &&
                       roots_[drivers_[visit_->probing_guard]] == roots_[join];
  // Every page is folded by each breaker the join drives (in the current
  // pass) and runs every join chained below it, before the cursor advances;
  // the page caches of its paged stages are then dropped.
  auto clear_pages = [&]() noexcept {
    for (std::size_t s = 0; s < roles_.size(); ++s) {
      if (drivers_[s] == join) visit_->page[s].reset();
    }
  };
  struct Paging final {
    std::vector<bool>& flags;
    std::size_t join;
    std::function<void()> clear;
    ~Paging() {
      flags[join] = false;
      clear();
    }
  } paging{visit_->paging, join, clear_pages};
  visit_->paging[join] = true;
  env_.join_stop_rows = rows_to_satisfy(join);
  emit([&](Frame const& page) {
    if (probing && visit_->probe_nonempty) return false;
    clear_pages();
    visit_->page[join] = page;
    for (std::size_t s = 0; s < roles_.size(); ++s) {
      // Re-read per stage: a breaker or chained join below may finish
      // another root nested here, which never moves this root's pass.
      if (!reads_page(s, join)) continue;
      if (folds_page(s, join)) accumulate(s);
      if (is_join_driver(s) && parents_[s] == join &&
          (!stream_driven_[join] || visit_->active_joins[s]) &&
          !satisfied(s)) {
        run_join(s);
      }
    }
    for (auto const guard : visit_->observing) {
      if (!visit_->seen_guards[guard] && drivers_[guard] == join && output(guard).rows != 0) visit_->seen_guards[guard] = true;
    }
    if (probing && drivers_[visit_->probing_guard] == join &&
        passes_[visit_->probing_guard] == pass_of(join)) {
      visit_->probe_nonempty = output(visit_->probing_guard).rows != 0;
    }
    clear_pages();
    return !satisfied(join) && !(probing && visit_->probe_nonempty);
  });
}

void StageRuntime::finish_unmatched(std::size_t root) {
  // In stage order, so a chained join's unmatched page (which runs the joins
  // chained below it) precedes their own unmatched rows.
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    if (!is_join_driver(s) || roots_[s] != root ||
        (stream_driven_[s] && !visit_->active_joins[s])) {
      continue;
    }
    if (!visit_->partition_joins[s].empty()) {
      if (!satisfied(s)) (void)finish_partitioned_unmatched(s);
      continue;
    }
    if (visit_->joins[s] == nullptr || !visit_->joins[s]->unmatched_pending()) continue;
    if (satisfied(s)) continue;  // every consumer is a full LIMIT
    auto const& relation = plan_.relations()[plan_.stages()[s].first_relation];
    auto const& left = output(stage_of(plan_, relation.input));
    page_loop(s, [&](PairJoinState::PageSink const& sink) {
      (void)visit_->joins[s]->finish(env_, left, sink);
    });
  }
}

bool StageRuntime::under(std::size_t stage, std::size_t join) const {
  for (auto j = drivers_[stage]; j != kNone; j = parents_[j]) {
    if (j == join) return true;
  }
  return false;
}

bool StageRuntime::satisfied(std::size_t join) const {
  bool any = false;
  auto const pass = pass_of(join);
  for (auto const guard : visit_->observing) {
    if (!under(guard, join)) continue;
    if (!visit_->seen_guards[guard]) return false;
    any = true;
  }
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    if (roles_[s] != Role::kBreaker || !runnable(s) ||
        (stream_driven_[join] ? !visit_->active[s] || passes_[s] > pass : passes_[s] != pass) ||
        !under(s, join)) {
      continue;
    }
    if (never_pulls(plan_, s)) continue;
    if (plan_.stages()[s].implementation != CUGEO_GEOMETRY_CUDF_IMPL_LIMIT) return false;
    auto const& breaker = breakers_[s];
    if (breaker == nullptr || breaker->kept.empty() ||
        breaker->kept_rows < stage_relation(plan_, s).limit) {
      return false;
    }
    any = true;
  }
  return any;
}

std::uint64_t StageRuntime::rows_to_satisfy(std::size_t join) const {
  std::uint64_t rows = 0;
  auto const pass = pass_of(join);
  for (auto const guard : visit_->observing) {
    if (under(guard, join) && !visit_->seen_guards[guard]) return 0;
  }
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    if (roles_[s] != Role::kBreaker || !runnable(s) ||
        (stream_driven_[join] ? !visit_->active[s] || passes_[s] > pass : passes_[s] != pass) ||
        !under(s, join)) {
      continue;
    }
    if (never_pulls(plan_, s)) continue;
    if (plan_.stages()[s].implementation != CUGEO_GEOMETRY_CUDF_IMPL_LIMIT) return 0;
    auto const limit = stage_relation(plan_, s).limit;
    auto const& breaker = breakers_[s];
    auto const kept = breaker == nullptr ? std::uint64_t{0} : breaker->kept_rows;
    rows = std::max<std::uint64_t>(rows, limit > kept ? limit - kept : 1);
  }
  return rows;
}

void StageRuntime::finish_resident_join(std::size_t join) {
  if (visit_->joined[join]) return;
  visit_->joined[join] = true;
  // Only this root's pass moves; a root finished nested inside another
  // root's page (lazily, through a breaker it drives) leaves the outer
  // root's pass and page state untouched. Restored on every exit.
  struct PassGuard final {
    std::uint32_t& pass;
    std::uint32_t saved;
    std::vector<bool>& active;
    std::size_t root;
    ~PassGuard() { pass = saved; active[root] = false; }
  } guard{visit_->root_pass[join], visit_->root_pass[join], visit_->joined, join};
  auto const last = visit_->probing_guard != kNone && roots_[drivers_[visit_->probing_guard]] == join
                        ? passes_[visit_->probing_guard] : last_pass_[join];
  for (std::uint32_t pass = 0; pass <= last; ++pass) {
    visit_->root_pass[join] = pass;
    bool needed = visit_->probing_guard != kNone &&
                  roots_[drivers_[visit_->probing_guard]] == join &&
                  passes_[visit_->probing_guard] == pass;
    for (std::size_t s = 0; s < roles_.size(); ++s) {
      needed = needed || (runnable(s) && !completed_[s] && roles_[s] == Role::kBreaker &&
                          passes_[s] == pass && under(s, join));
    }
    if (!needed) continue;
    if (runnable(join)) run_join(join);
    finish_unmatched(join);  // LEFT: before the pass's breakers finalize
    for (std::size_t s = 0; s < roles_.size(); ++s) {
      if (roles_[s] == Role::kBreaker && runnable(s) && !resident_[s].has_value() &&
          passes_[s] == pass &&
          drivers_[s] != kNone && roots_[drivers_[s]] == join) {
        completed_[s] = true;
        resident_[s] = finalize(s);
      }
    }
  }
}

}
