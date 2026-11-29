// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_runtime_internal.hpp"

#include "api_boundary.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_hull_span.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_window.hpp"

#include <rmm/error.hpp>

#include <algorithm>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {

using namespace runtime_internal;

namespace {

// The test hooks' injected failures in the fold of a part into its
// consuming AGGREGATE, before the fold reaches that AGGREGATE's state.
void injected_fold_failure() {
  auto* hooks = stage_runtime_test_hooks();
  if (hooks == nullptr) return;
  hooks->aggregate_fail_steps += std::exchange(hooks->fold_step_failures, 0);
  if (hooks->fold_failures != 0) {
    --hooks->fold_failures;
    throw rmm::out_of_memory{"injected part fold failure"};
  }
}

void observe_top_k(std::uint64_t candidates, std::uint64_t kept) {
  auto* hooks = stage_runtime_test_hooks();
  if (hooks == nullptr) return;
  hooks->top_k_frame_candidates = std::max(hooks->top_k_frame_candidates, candidates);
  hooks->top_k_kept_rows = std::max(hooks->top_k_kept_rows, kept);
}

}

std::uint64_t StageRuntime::spill_at_least(std::uint64_t bytes) {
  std::uint64_t freed = 0;
  for (auto& breaker : breakers_) {
    if (breaker == nullptr || freed >= bytes) continue;
    if (auto* state = breaker->reclaimable(); state != nullptr) {
      freed += state->external_spill(env_, bytes - freed);
    }
  }
  for (auto& bound : bounds_) {
    if (bound != nullptr && freed < bytes) freed += bound->external_spill(env_, bytes - freed);
  }
  return freed;
}

std::vector<bool> StageRuntime::build_keys(std::size_t aggregate) const {
  auto const& relations = plan_.relations();
  auto const& relation = relations[aggregate];
  std::vector<bool> labelled(relation.item_count, false);
  if (relation.input == kNone) return labelled;
  auto const& stage = plan_.stages()[stage_of(plan_, relation.input)];
  if (stage.implementation != CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN || stage.output() != relation.input) {
    return labelled;
  }
  auto const& join = relations[stage.first_relation];
  if (join.kind != RelKind::kJoin || join.semi_join || join.anti_join) return labelled;
  auto const moving = [&](std::size_t input) {
    auto const role = roles_[stage_of(plan_, input)];
    return role == Role::kStreamed || role == Role::kPaged;
  };
  auto const left_moves = moving(join.input);
  auto const right_moves = moving(join.right);
  if (left_moves == right_moves) return labelled;
  auto const left_fields = relations[join.input].field_count;
  // The join field a field of the Aggregate's input is, through a Project
  // of the join's output in its stage.
  auto const join_field = [&](std::size_t field) -> std::size_t {
    if (relation.input == stage.first_relation) return field;
    auto const& project = relations[relation.input];
    if (project.kind != RelKind::kProject || project.input != stage.first_relation ||
        field >= project.item_count) {
      return kNone;
    }
    auto const& item = plan_.expressions()[plan_.items()[project.first_item + field]];
    return item.kind == ExprKind::kField ? item.field_ordinal : kNone;
  };
  for (std::size_t k = 0; k < relation.item_count; ++k) {
    auto const& key = plan_.expressions()[plan_.items()[relation.first_item + k]];
    if (key.kind != ExprKind::kField) continue;
    auto const field = join_field(key.field_ordinal);
    if (field == kNone) continue;
    labelled[k] = (field < left_fields) == right_moves;
  }
  return labelled;
}

void StageRuntime::accumulate(std::size_t stage) {
  if (!never_pulls(plan_, stage)) (void)qualify(stage);
  if (rejected(stage)) {
    if (!resident_[stage]) resident_[stage] = compute(stage);
    return;
  }
  auto const implementation = plan_.stages()[stage].implementation;
  auto& breaker = breakers_[stage];
  if (breaker == nullptr) breaker = std::make_unique<Breaker>();
  if (collected_[stage]) {
    // A materialized stage keeps every row it would have moved: a pair
    // join's current page (its page loop set it), or this stage over its
    // input's page or chunk. Owned like RESULT's chunks.
    auto rows = is_join_driver(stage) ? *visit_->page[stage] : compute(stage);
    breaker->kept_rows += static_cast<std::uint64_t>(rows.rows);
    breaker->kept.push_back(own_relation(env_, rows, plan_.stages()[stage].output()));
    return;
  }
  auto const& relation = stage_relation(plan_, stage);
  if (never_pulls(plan_, stage)) return;  // finalize: zero rows
  // A LIMIT holding its count pulls no further row, as PostgreSQL's Limit,
  // so its input is not evaluated and a row there raises nothing.
  if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_LIMIT && breaker->kept_rows >= relation.limit) return;
  if (auto const* run = segment_run(stage);
      run != nullptr &&
      run_segments(*run, [&](Frame const& frame, SegmentRun::Rows const& rows) {
        fold_segment_frame(stage, *run, frame, rows);
      })) {
    return;
  }
  if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE) {
    if (breaker->aggregate == nullptr) {
      auto const aggregate = plan_.stages()[stage].first_relation;
      breaker->aggregate =
          std::make_unique<AggregateState>(plan_, aggregate, build_keys(aggregate));
    }
    ReclaimableState::Borrow borrow{*breaker->aggregate};
    HullSpan const span{env_, &Env::Hulls::fold_ns};
    fold_input(stage, *breaker->aggregate);
    return;
  }
  auto const& chunk = output(stage_of(plan_, relation.input));
  // A breaker owns what it keeps: its rows' live streamed Point geometry is
  // carried past the chunk (contract §6), bounded by the rows it keeps
  // (TOP_K, LIMIT) or, for SORT, by the rows it sorts.
  auto const kept_relation = plan_.stages()[stage].first_relation;
  auto keep = [&](Frame rows) {
    breaker->kept_rows += static_cast<std::uint64_t>(rows.rows);
    breaker->kept.push_back(own_relation(env_, rows, kept_relation));
  };
  switch (implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_TOP_K: {
      if (breaker->top_k_scratch == nullptr) {
        breaker->top_k_scratch = std::make_unique<ReclaimableSelectionScratch>();
      }
      ReclaimableState::Borrow borrow{*breaker->top_k_scratch};
      breaker->top_k.add(env_, relation, kept_relation, chunk, breaker->top_k_scratch->scratch());
      break;
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_RESULT:
      if (result_sink_ != nullptr) {
        auto concrete = chunk;
        resolve_fields(env_, concrete);
        breaker->kept_rows += static_cast<std::uint64_t>(chunk.rows);
        result_sink_->publish(env_, concrete);
        break;
      }
      keep(chunk);
      break;
    case CUGEO_GEOMETRY_CUDF_IMPL_SORT:
    case CUGEO_GEOMETRY_CUDF_IMPL_WINDOW:
      keep(chunk);
      break;
    case CUGEO_GEOMETRY_CUDF_IMPL_LIMIT:
      keep(prefix(env_, chunk,
                  static_cast<::cudf::size_type>(std::min<std::uint64_t>(
                      relation.limit - breaker->kept_rows,
                      static_cast<std::uint64_t>(chunk.rows)))));
      break;
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage breaker implementation");
  }
}

void StageRuntime::fold_input(std::size_t aggregate, AggregateState& state) {
  auto const input = stage_of(plan_, stage_relation(plan_, aggregate).input);
  if (auto* count = point_counts_[input].get(); count != nullptr) {
    // The FILTER's input frame stands for the FILTER's rows, except where
    // the FILTER is rejected (it has no rows) or folds its input's finish
    // parts (holding that input whole would defeat the parts).
    if (!never_pulls(plan_, input)) (void)qualify(input);
    auto const source = stage_of(plan_, stage_relation(plan_, input).input);
    if (!rejected(input) && part_consumer_[source] != input &&
        count->run(env_, output(source), state)) {
      ++evaluations_[input];
      return;
    }
  }
  state.accumulate(env_, output(input));
}

void TopKWinners::add(Env& env, Relation const& relation, std::size_t kept_relation,
                      Frame const& rows, BoundaryOrderedLimitScratch& scratch) {
  // A part with no row changes no winner; one is held only while nothing
  // else is, so finish() has a frame of the relation's shape.
  if (rows.rows == 0 && !parts_.empty()) return;
  auto part = own_relation(env, top_rows(env, relation, rows, relation.limit, scratch),
                           kept_relation);
  if (auto* hooks = stage_runtime_test_hooks();
      hooks != nullptr && hooks->top_k_fold_failures != 0) {
    --hooks->top_k_fold_failures;
    throw rmm::out_of_memory{"injected TopK part failure"};
  }
  auto const held = rows_ + static_cast<std::uint64_t>(part.rows);
  observe_top_k(static_cast<std::uint64_t>(part.rows), held);
  auto const frames = parts_.size();
  parts_.push_back(std::move(part));
  env.hull.top_k_held_parts =
      std::max(env.hull.top_k_held_parts, static_cast<std::uint64_t>(parts_.size()));
  if (held < relation.limit || parts_.size() == 1) {
    rows_ = held;
    ordered_ = false;
    return;
  }
  try {
    // The merged carried geometry shrinks back to the winners' rows.
    auto winners = carry_geometry(
        env,
        ordered_top_rows(env, relation, concatenate(env, parts_, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED),
                         relation.limit, scratch),
        kept_relation);
    if (auto* hooks = stage_runtime_test_hooks();
        hooks != nullptr && hooks->top_k_merge_failures != 0) {
      --hooks->top_k_merge_failures;
      throw rmm::out_of_memory{"injected TopK merge failure"};
    }
    parts_.clear();
    parts_.push_back(std::move(winners));  // within the capacity: cannot throw
  } catch (...) {
    parts_.pop_back();
    if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) {
      hooks->top_k_merge_rollbacks.emplace_back(frames, parts_.size());
    }
    throw;
  }
  rows_ = static_cast<std::uint64_t>(parts_.front().rows);
  ordered_ = true;
}

std::optional<Frame> TopKWinners::finish(Env& env, Relation const& relation,
                                         std::size_t kept_relation,
                                         BoundaryOrderedLimitScratch& scratch) {
  if (parts_.empty()) return std::nullopt;
  auto winners =
      ordered_ ? std::move(parts_.front())
               : carry_geometry(env,
                                ordered_top_rows(
                                    env, relation,
                                    concatenate(env, parts_, CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED),
                                    relation.limit, scratch),
                                kept_relation);
  parts_.clear();
  rows_ = 0;
  ordered_ = false;
  return winners;
}

SegmentRun const* StageRuntime::segment_run(std::size_t stage) {
  auto const* chain = plan_.chain_into(stage);
  if (chain == nullptr || drivers_[stage] != kNone || collected_[stage] ||
      collected_[chain->producer]) {
    return nullptr;
  }
  // The whole chain streams into a breaker, or the whole chain is resident
  // (one frame) under a resident consumer.
  auto const streamed =
      roles_[stage] == Role::kBreaker && roles_[chain->producer] == Role::kStreamed;
  auto const resident =
      roles_[stage] == Role::kResident && roles_[chain->producer] == Role::kResident;
  if (!streamed && !resident) return nullptr;
  for (auto const s : chain->stages) {
    if (roles_[s] != (streamed ? Role::kStreamed : Role::kResident)) return nullptr;
  }
  auto const* hooks = stage_runtime_test_hooks();
  if (hooks != nullptr && hooks->default_segments) return nullptr;
  auto& breaker = breakers_[stage];
  if (breaker == nullptr) breaker = std::make_unique<Breaker>();
  if (breaker->segments == nullptr) breaker->segments = std::make_unique<SegmentRun>(plan_, *chain);
  return breaker->segments.get();
}

bool StageRuntime::run_segments(
    SegmentRun const& run,
    std::function<void(Frame const&, SegmentRun::Rows const&)> const& fold) {
  auto const& frame = output(run.chain().producer);
  auto const rows = run.declines(env_, frame) == nullptr ? run.run(env_, frame) : std::nullopt;
  if (!rows.has_value()) {
    ++env_.segment_declined_frames;
    return false;
  }
  fold(frame, *rows);
  ++env_.segment_frames;
  return true;
}

void StageRuntime::fold_segment_frame(std::size_t stage, SegmentRun const& run,
                                      Frame const& frame, SegmentRun::Rows const& rows) {
  auto& breaker = *breakers_[stage];
  switch (plan_.stages()[stage].implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE: {
      if (breaker.aggregate == nullptr) {
        breaker.aggregate =
            std::make_unique<AggregateState>(plan_, plan_.stages()[stage].first_relation);
      }
      ReclaimableState::Borrow borrow{*breaker.aggregate};
      breaker.aggregate->accumulate(env_, rows.frame);
      break;
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_TOP_K: {
      // As DEFAULT adds a chunk (accumulate): the frame's candidates join
      // the winners.
      if (breaker.top_k_scratch == nullptr) {
        breaker.top_k_scratch = std::make_unique<ReclaimableSelectionScratch>();
      }
      ReclaimableState::Borrow borrow{*breaker.top_k_scratch};
      auto& scratch = breaker.top_k_scratch->scratch();
      breaker.top_k.add(env_, stage_relation(plan_, stage), plan_.stages()[stage].first_relation,
                        run.top_k(env_, frame, rows, scratch), scratch);
      break;
    }
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "segment terminal implementation");
  }
}

Frame StageRuntime::finalize(std::size_t stage) {
  ++evaluations_[stage];
  auto const implementation = plan_.stages()[stage].implementation;
  auto& breaker = breakers_[stage];
  std::optional<ReclaimableState::Borrow> borrow;
  if (breaker != nullptr && breaker->reclaimable() != nullptr) {
    borrow.emplace(*breaker->reclaimable());
  }
  if (collected_[stage]) {
    // Every collected page or chunk in order; none (a join that emitted no
    // page): zero rows of the stage's shape.
    if (breaker == nullptr || breaker->kept.empty()) {
      return empty_relation(env_, plan_.stages()[stage].output());
    }
    auto rows = concatenate(env_, breaker->kept, CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED);
    breaker->kept.clear();
    breaker->kept_rows = 0;
    return rows;
  }
  if (breaker == nullptr && never_pulls(plan_, stage)) {
    // LIMIT 0 over a join nothing else pulls: the join never ran.
    return empty_relation(env_, plan_.stages()[stage].first_relation);
  }
  if (breaker == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "breaker without a chunk");
  }
  auto const& relation = stage_relation(plan_, stage);
  if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE) return breaker->aggregate->finish(env_);
  if (never_pulls(plan_, stage) ||
      (implementation == CUGEO_GEOMETRY_CUDF_IMPL_RESULT && result_sink_ != nullptr)) {
    // A streamed RESULT published its rows as it folded them.
    return empty_relation(env_, plan_.stages()[stage].first_relation);
  }
  if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_TOP_K) {
    if (breaker->top_k_scratch == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "breaker without a chunk");
    }
    // Borrowed since entry (Breaker::reclaimable); released once the winners
    // are ordered.
    auto winners = breaker->top_k.finish(env_, relation, plan_.stages()[stage].first_relation,
                                         breaker->top_k_scratch->scratch());
    (void)breaker->top_k_scratch->scratch().release();
    if (!winners.has_value()) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "breaker rows");
    return keep_winners(env_, std::move(*winners), relation.row_error_decider != kNone);
  }
  if (breaker->kept.empty()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "breaker rows");
  }
  auto rows = concatenate(env_, breaker->kept, CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED);
  breaker->kept.clear();
  if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_LIMIT) decide_row_errors(stage);
  if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_SORT) {
    if (plan_.strategy(stage).strategy == Strategy::kPresorted) {
      (void)keep_winners(env_, rows, false);
      return rows;
    }
    return ordered(env_, relation, rows, static_cast<std::uint64_t>(rows.rows));
  }
  if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_WINDOW) return apply_window(env_, relation, rows);
  if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_LIMIT) {
    return keep_winners(env_, std::move(rows), relation.row_error_decider != kNone);
  }
  return rows;
}

Frame StageRuntime::finish_through(std::size_t aggregate, std::size_t stage) {
  switch (plan_.stages()[stage].implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_FILTER:
    case CUGEO_GEOMETRY_CUDF_IMPL_PROJECT:
      ++evaluations_[aggregate];
      return finish_parts(aggregate,
                          [&](Frame const& part) { return filter_or_project(stage, part); });
    default:
      return finish_parts(stage, {});
  }
}

Frame StageRuntime::finish_chain(std::size_t aggregate) {
  ++evaluations_[aggregate];
  return finish_parts(aggregate, [&](Frame const& part) {
    auto frame = part;
    for (auto const stage : part_chain_[aggregate]) frame = filter_or_project(stage, frame);
    return frame;
  });
}

Frame StageRuntime::finish_parts(std::size_t aggregate,
                                 std::function<Frame(Frame const&)> const& each) {
  Frame result;
  with_finishing_state(aggregate,
                       [&](AggregateState& state) { result = state.finish(env_, each); });
  return result;
}

Frame StageRuntime::top_k_of_parts(std::size_t stage) {
  auto const& relation = stage_relation(plan_, stage);
  auto const kept_relation = plan_.stages()[stage].first_relation;
  auto const source = top_k_source_[stage];
  auto const& chain = part_chain_[source];
  TopKWinners winners;
  BoundaryOrderedLimitScratch scratch;
  ++evaluations_[source];
  for (auto const s : chain) ++evaluations_[s];
  fold_parts(source, [&](Frame const& part) {
    auto rows = part;
    for (auto const s : chain) rows = filter_or_project(s, rows);
    winners.add(env_, relation, kept_relation, rows, scratch);
    ++env_.hull.folded_parts;
  });
  auto result = winners.finish(env_, relation, kept_relation, scratch);
  if (!result.has_value()) return empty_relation(env_, kept_relation);
  return keep_winners(env_, std::move(*result), relation.row_error_decider != kNone);
}

void StageRuntime::fold_parts(std::size_t aggregate,
                              std::function<void(Frame const&)> const& fold) {
  with_finishing_state(aggregate, [&](AggregateState& state) { state.finish_into(env_, fold); });
}

void StageRuntime::with_finishing_state(std::size_t aggregate,
                                        std::function<void(AggregateState&)> const& use) {
  if (roles_[aggregate] == Role::kBreaker) {
    auto const& breaker = breakers_[aggregate];
    if (breaker == nullptr || breaker->aggregate == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "breaker without a chunk");
    }
    ReclaimableState::Borrow borrow{*breaker->aggregate};
    use(*breaker->aggregate);
    return;
  }
  AggregateState state{plan_, plan_.stages()[aggregate].first_relation};
  auto const input = stage_of(plan_, stage_relation(plan_, aggregate).input);
  if (part_consumer_[input] == aggregate) {
    // Each part is folded as it is finalized and none is kept: the parts are
    // the rows, with the row ids, that the concatenated finish would hand it.
    // The finish runs this step again on the same part when it fails for
    // want of memory, so accumulate is its last fallible step: it leaves the
    // state as it was or reports a partial fold as CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED.
    ++evaluations_[input];
    fold_parts(input, [&](Frame const& part) {
      injected_fold_failure();
      state.accumulate(env_, part);
      ++env_.hull.folded_parts;
    });
  } else if (auto const* run = segment_run(aggregate);
             run == nullptr ||
             !run_segments(*run, [&](Frame const&, SegmentRun::Rows const& rows) {
               state.accumulate(env_, rows.frame);
             })) {
    fold_input(aggregate, state);
  }
  use(state);
}

}
