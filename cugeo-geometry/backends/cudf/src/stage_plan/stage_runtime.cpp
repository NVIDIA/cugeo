// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_runtime.hpp"

#include "prepared_geometry.hpp"
#include "native_context_state.hpp"
#include "arrow_table_import.hpp"
#include "cugeo/geometry/cudf/arrow_c_abi.h"
#include "streamed_input.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_values_internal.hpp"
#include "stage_plan/stage_runtime_internal.hpp"

#include "stage_plan/stage_knn_group_bound.hpp"

#include "api_boundary.hpp"
#include "native_bound_field_resolver.hpp"
#include "native_table_state.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_aggregate.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_geometry_output.hpp"
#include "stage_plan/stage_partitioned_region.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_window.hpp"
#include "stage_plan/stage_guarded_eval.hpp"
#include "partitioned_input.hpp"
#include "text_offsets.hpp"
#include "cugeo/geometry/cudf/memory_coordinator.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/table/table_view.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

using namespace runtime_internal;

namespace {

StageRuntimeTestHooks* g_test_hooks{};

// A zero-row strings column as libcudf makes it has no offsets child; the
// result publication contract (like every nonempty strings column) needs the
// one-entry INT32 offsets child [0].
std::unique_ptr<::cudf::column> with_offsets(Env& env, std::unique_ptr<::cudf::column> column) {
  if (column->type().id() != ::cudf::type_id::STRING || column->size() != 0 ||
      column->num_children() != 0) {
    return column;
  }
  return ::cudf::make_strings_column(0, row_positions(env, 1),
                                   rmm::device_buffer{0, env.stream, env.mr}, 0,
                                   rmm::device_buffer{0, env.stream, env.mr});
}

// `column` as a result publishes it: a STRING column always has an Int64
// offsets child, whatever width libcudf chose upstream.
std::unique_ptr<::cudf::column> result_offsets(Env& env, std::unique_ptr<::cudf::column> column) {
  return with_text_offsets_width(with_offsets(env, std::move(column)), ::cudf::type_id::INT64,
                                 env.stream, env.mr);
}

// The geometry row aligned with the first row of `frame`.
std::uint64_t first_geometry_row(Env& env, Frame const& frame,
                                 GeometryColumn const& geometry) {
  auto const rows = geometry_rows(env, frame, geometry);
  auto const element = ::cudf::get_element(rows->view(), 0, env.stream, env.mr);
  return static_cast<std::uint64_t>(
      static_cast<::cudf::numeric_scalar<std::int32_t> const&>(*element).value(env.stream));
}

// Consumers bypassing per-row geom_from_wkb must raise Read rejections eagerly.
bool bypassing_consumer(StagePlan const& plan, std::size_t stage) {
  std::vector<std::size_t> pending{stage};
  std::vector<bool> seen(plan.stages().size(), false);
  while (!pending.empty()) {
    auto const input = pending.back();
    pending.pop_back();
    for (auto const& consumer : plan.stages()) {
      if (seen[consumer.index] ||
          std::find(consumer.inputs.begin(), consumer.inputs.end(), input) ==
              consumer.inputs.end()) {
        continue;
      }
      seen[consumer.index] = true;
      switch (consumer.implementation) {
        case CUGEO_GEOMETRY_CUDF_IMPL_READ:
        case CUGEO_GEOMETRY_CUDF_IMPL_FILTER:
        case CUGEO_GEOMETRY_CUDF_IMPL_PROJECT:
        case CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN:
        case CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE:
        case CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE:
        case CUGEO_GEOMETRY_CUDF_IMPL_SORT:
        case CUGEO_GEOMETRY_CUDF_IMPL_TOP_K:
        case CUGEO_GEOMETRY_CUDF_IMPL_LIMIT:
        case CUGEO_GEOMETRY_CUDF_IMPL_RESULT:
        case CUGEO_GEOMETRY_CUDF_IMPL_WINDOW:
        case CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN:
        case CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN:
          pending.push_back(consumer.index);
          break;
        default:
          return true;
      }
    }
  }
  return false;
}

}

void set_stage_runtime_test_hooks(StageRuntimeTestHooks* hooks) noexcept {
  g_test_hooks = hooks;
}

StageRuntimeTestHooks* stage_runtime_test_hooks() noexcept { return g_test_hooks; }

void inject_post_retirement_failure(std::uint32_t step) {
  if (g_test_hooks == nullptr || g_test_hooks->fail_after_retirement_step != step) return;
  throw memory_error{memory_error_code::relational_envelope_exceeded,
                     execution_stage::result, memory_category::query_relational, 1, 0};
}

StageRuntime::StageRuntime(Env& env, StageBinder const& binder,
                           std::span<std::size_t const> streamed_slots, bool rewindable,
                           std::span<PartitionedInput* const> partitioned)
    : env_(env),
      binder_(binder),
      plan_(env.plan),
      streamed_(!streamed_slots.empty()),
      rewindable_(rewindable),
      partitioned_(partitioned.begin(), partitioned.end()) {
  if (!streamed_slots.empty()) streamed_slot_ = streamed_slots.front();
  std::vector<std::size_t> partitioned_slots;
  std::vector<std::size_t> owners;
  for (std::size_t index = 0; index < partitioned_.size(); ++index) {
    for (auto const slot : partitioned_[index]->slots()) {
      partitioned_slots.push_back(slot);
      owners.push_back(index);
    }
  }
  auto classification =
      classify_stages(plan_, binder_.schema(), streamed_slots, rewindable_, partitioned_slots, owners);
  region_inputs_ =
      region_partition_inputs(classification.roles, classification.partition_slots,
                              partitioned_slots, owners);
  roles_ = std::move(classification.roles);
  collected_ = std::move(classification.collected);
  after_stream_ = std::move(classification.after_stream);
  drivers_ = std::move(classification.drivers);
  stream_driven_ = std::move(classification.stream_driven);
  parents_ = std::move(classification.parents);
  roots_ = std::move(classification.roots);
  passes_ = std::move(classification.passes);
  last_pass_ = std::move(classification.last_pass);
  initialize_visit(base_visit_);
  pulled_stages(plan_, pulled_);
  completed_.assign(roles_.size(), false);
  consumer_progress_.resize(roles_.size());
  activated_providers_.assign(roles_.size(), false);
  resolving_providers_.assign(roles_.size(), false);
  provider_values_.resize(roles_.size());
  provider_row_errors_.resize(roles_.size());
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    has_guards_ = has_guards_ || guarded_input(plan_, s).has_value() ||
                  plan_.stages()[s].implementation == CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE;
    if (plan_.conditional_scalar(s)) {
      std::vector<bool> inputs;
      pulled_stages(plan_, inputs, {}, s);
      for (std::size_t input = 0; input < inputs.size(); ++input) {
        own_current_inputs_ = own_current_inputs_ ||
            (inputs[input] && (roles_[input] == Role::kStreamed ||
                              roles_[input] == Role::kPartitioned));
      }
    }
  }
  resident_.resize(roles_.size());
  empty_guards_.resize(roles_.size());
  breakers_.resize(roles_.size());
  join_preparations_.resize(roles_.size());
  reductions_.resize(roles_.size());
  point_counts_.resize(roles_.size());
  bounds_.resize(roles_.size());
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    switch (plan_.strategy(s).strategy) {
      case Strategy::kRegionReduction:
        reductions_[s] = std::make_unique<RegionReduction>(
            plan_, s, std::get<RegionReductionFacts>(region_reduction_facts(plan_, s)));
        break;
      case Strategy::kRegionPointCount:
        point_counts_[s] = std::make_unique<RegionPointCount>(
            s, std::get<RegionPointCountFacts>(region_point_count_facts(plan_, s)));
        break;
      case Strategy::kKnnGroupBound:
        bounds_[s] = std::make_unique<KnnGroupBound>(
            plan_, s, std::get<KnnGroupBoundFacts>(knn_group_bound_facts(plan_, s)));
        break;
      default:
        break;
    }
  }
  evaluations_.assign(roles_.size(), 0);
  row_error_scopes_.resize(roles_.size());
  for (auto const& relation : plan_.relations()) {
    if (relation.row_error_limit == kNone) continue;
    auto& scope = row_error_scopes_[plan_.relations()[relation.row_error_limit].stage];
    if (scope == nullptr) scope = std::make_unique<RowErrorScope>();
  }
  plan_partition_scans();
  auto const stages = plan_.stages();
  part_consumer_.assign(roles_.size(), kNone);
  std::vector<std::size_t> readers(roles_.size(), 0);
  for (auto const& stage : stages) {
    for (auto const input : stage.inputs) ++readers[input];
  }
  for (std::size_t s = 0; s < stages.size(); ++s) {
    auto const implementation = stages[s].implementation;
    if ((implementation != CUGEO_GEOMETRY_CUDF_IMPL_FILTER && implementation != CUGEO_GEOMETRY_CUDF_IMPL_PROJECT &&
         implementation != CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE) ||
        roles_[s] != Role::kResident || stages[s].inputs.size() != 1) {
      continue;
    }
    auto const input = stages[s].inputs.front();
    if (stages[input].implementation == CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE && readers[input] == 1 &&
        (roles_[input] == Role::kResident ||
         (roles_[input] == Role::kBreaker &&
          (drivers_[input] == kNone || stream_driven_[drivers_[input]])))) {
      part_consumer_[input] = s;
    }
  }
  // Row-local stages a part chain runs on every finish part.
  auto const row_stage = [&](std::size_t s) {
    auto const implementation = stages[s].implementation;
    return (implementation == CUGEO_GEOMETRY_CUDF_IMPL_FILTER || implementation == CUGEO_GEOMETRY_CUDF_IMPL_PROJECT) &&
           roles_[s] == Role::kResident && stages[s].inputs.size() == 1;
  };
  top_k_source_.assign(roles_.size(), kNone);
  auto const* hooks = stage_runtime_test_hooks();
  auto const whole_inputs = hooks != nullptr && hooks->top_k_whole_input;
  for (std::size_t s = 0; s < stages.size(); ++s) {
    if (whole_inputs || stages[s].implementation != CUGEO_GEOMETRY_CUDF_IMPL_TOP_K ||
        roles_[s] != Role::kResident ||
        stages[s].inputs.size() != 1) {
      continue;
    }
    // Down through the row-local stages only the next one reads.
    auto source = stages[s].inputs.front();
    auto below = s;
    while (row_stage(source) && readers[source] == 1) {
      below = source;
      source = stages[source].inputs.front();
    }
    auto const producer = stages[source].implementation;
    if (producer != CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE || readers[source] != 1 ||
        !(roles_[source] == Role::kResident ||
          (roles_[source] == Role::kBreaker &&
           (drivers_[source] == kNone || stream_driven_[drivers_[source]])))) {
      continue;
    }
    if (part_consumer_[source] != kNone && part_consumer_[source] != below) continue;
    top_k_source_[s] = source;
    part_consumer_[source] = below;
  }
  std::vector<std::size_t> sole_reader(roles_.size(), kNone);
  for (std::size_t s = 0; s < stages.size(); ++s) {
    for (auto const input : stages[s].inputs) {
      if (readers[input] == 1) sole_reader[input] = s;
    }
  }
  part_chain_.assign(roles_.size(), {});
  chain_tail_of_.assign(roles_.size(), kNone);
  for (std::size_t a = 0; a < stages.size(); ++a) {
    if (part_consumer_[a] == kNone || !row_stage(part_consumer_[a])) continue;
    auto& chain = part_chain_[a];
    chain.push_back(part_consumer_[a]);
    while (sole_reader[chain.back()] != kNone && row_stage(sole_reader[chain.back()])) {
      chain.push_back(sole_reader[chain.back()]);
    }
    if (chain.size() > 1) chain_tail_of_[chain.back()] = a;
  }
  qualifications_.resize(plan_.relations().size());
  qualification_attempted_.resize(plan_.relations().size());
  for (auto const& relation : plan_.relations()) {
    has_guards_ = has_guards_ || !relation.parameter_quals.empty();
  }
  previous_qualifications_ = env_.qualifications;
  env_.qualifications = qualifications_;
  previous_runtime_ = env_.runtime;
  env_.runtime = this;
}

StageRuntime::~StageRuntime() {
  env_.qualifications = previous_qualifications_;
  env_.runtime = previous_runtime_;
}

void StageRuntime::initialize_visit(Visit& visit) {
  auto const count = roles_.size();
  visit.eligible.assign(count, true);
  visit.root_pass.assign(count, 0);
  visit.ready.assign(count, false);
  visit.active.assign(count, false);
  visit.active_joins.assign(count, false);
  visit.waiting_guards.assign(count, false);
  visit.seen_guards.assign(count, false);
  visit.chunk.resize(count);
  visit.partition.resize(count);
  visit.page.resize(count);
  visit.paging.assign(count, false);
  visit.joined.assign(count, false);
  visit.joins.resize(count);
  visit.partition_joins.resize(count);
}

void StageRuntime::drive_input(StreamedInputFeed& feed, NativeContextState const& native,
                               std::uint64_t& chunks, std::uint64_t& replay_chunks,
                               std::uint64_t& replay_passes) {
  feed_ = &feed;
  native_ = &native;
  input_chunks_ = &chunks;
  replay_chunks_ = &replay_chunks;
  replay_passes_ = &replay_passes;
  drive_pass(false);
  drive_replays();
}

void StageRuntime::drive_pass(bool replay) {
  for (;;) {
    if (streamed_slot_) feed_->select_streamed_input(*streamed_slot_);
    ++(replay ? *replay_chunks_ : *input_chunks_);
    if (feed_->streamed()) {
      auto const* hooks = stage_runtime_test_hooks();
      auto const read = hooks != nullptr && hooks->input_read_bytes != 0
                            ? hooks->input_read_bytes
                            : std::max(feed_->largest_chunk_bytes(), native_->last_input_read_bytes());
      env_.input_read_bytes = std::max(env_.input_read_bytes, read);
    }
    consume_chunk(feed_->binding(), feed_->first_source_row());
    for (auto* input : partitioned_) input->detach(env_.stream);
    if (!feed_->advance(env_.stream)) break;
  }
}

void StageRuntime::drive_replays() {
  for (auto replay = replay_requests(feed_->binding()); !replay.empty();
       replay = replay_requests(feed_->binding())) {
    for (auto* input : partitioned_) input->detach(env_.stream);
    feed_->rewind(env_.stream);
    begin_replay(std::move(replay));
    ++*replay_passes_;
    drive_pass(true);
  }
}

Column StageRuntime::provider_value(std::size_t stage, std::size_t ordinal) {
  if (stage >= roles_.size() || plan_.stages()[stage].implementation != CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "scalar provider stage");
  }
  if (provider_row_errors_[stage].has_value()) throw *provider_row_errors_[stage];
  if (!provider_values_[stage].empty()) return provider_values_[stage].at(ordinal);
  if (resolving_providers_[stage]) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "scalar provider dependency order");
  }
  RowErrorPause const pause{env_};
  resolving_providers_[stage] = true;
  activated_providers_[stage] = true;
  ++guard_revision_;
  try {
    Visit child;
    initialize_visit(child);
    child.goal = stage;
    child.binding = visit_->binding;
    child.first_source_row = visit_->first_source_row;
    child.partition = visit_->partition;
    auto const feed_bookmark = feed_ == nullptr ? StreamedInputFeed::Bookmark{} : feed_->bookmark();
    auto const feed_rewinds = feed_ == nullptr ? 0 : feed_->rewinds();
    std::vector<PartitionedInput::Bookmark> partitions;
    for (auto* input : partitioned_) partitions.push_back(input->bookmark());
    struct Scope final {
      StageRuntime& runtime;
      Visit* parent;
      std::uint64_t stop_rows;
      ~Scope() {
        runtime.visit_ = parent;
        runtime.env_.join_stop_rows = stop_rows;
      }
    } scope{*this, visit_, env_.join_stop_rows};
    visit_ = &child;
    refresh_pulls();
    std::vector<Column> values;
    try {
      if (streamed_ && !visit_->ready[stage]) {
        if (feed_ == nullptr || !rewindable_) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "scalar provider input history");
        }
        for (auto* input : partitioned_) input->detach(env_.stream);
        feed_->rewind(env_.stream);
        ++*replay_passes_;
        drive_pass(true);
        drive_replays();
      }
      auto actual = output(stage);
      resolve_fields(env_, actual);
      for (std::size_t field = 0; field < actual.columns.size(); ++field) {
        auto value = defer_column_errors(env_, actual, [field](Env& env, Frame const& rows) {
          return consume_rejected_rows(env, rows,
              consume_column_errors(env, resolved(env, rows.columns[field])));
        });
        if (value.wkb_lineage.has_value()) {
          GeometryColumn alignment;
          alignment.lineage = *value.wkb_lineage;
          auto const& ids = geometry_ids(actual, alignment);
          if (ids == nullptr || ids->size() != 1)
            throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "scalar WKB source row");
          value.wkb_source_row = ::cudf::get_element(ids->view(), 0, env_.stream, env_.mr);
          value.wkb_lineage.reset();
        }
        switch (value.kind) {
          case Column::Kind::kValue:
            if (auto* test = stage_runtime_test_hooks();
                test != nullptr && test->before_scalar_materialization) {
              test->before_scalar_materialization();
            }
            value.scalar = ::cudf::get_element(value.view, 0, env_.stream, env_.mr);
            value.kind = Column::Kind::kScalar;
            value.owned.reset();
            value.lazy.reset();
            value.view = {};
            break;
          case Column::Kind::kScalar:
            break;
          case Column::Kind::kGeometry:
            if (!value.geometry.constant && !value.geometry.unavailable) {
              value.geometry.constant_row = first_geometry_row(env_, actual, value.geometry);
              value.geometry.constant = true;
              value.geometry.lineage = 0;
              value.geometry.null_constant = geometry_row_null(
                  env_, value.geometry, value.geometry.constant_row);
            }
            break;
          case Column::Kind::kDeferred:
            throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "scalar provider returned deferred value");
        }
        values.push_back(std::move(value));
      }
    } catch (StatusError const& error) {
      if (!is_row_error(error)) throw;
      provider_row_errors_[stage] = error;
      values.clear();
    }
    auto const moved_feed = feed_ != nullptr && feed_->rewinds() != feed_rewinds;
    if (moved_feed) for (auto* input : partitioned_) input->detach(env_.stream);
    if (feed_ != nullptr) {
      auto const restored = moved_feed ? feed_->restore(env_.stream, feed_bookmark) : 0;
      if (restored != 0) {
        *replay_chunks_ += restored;
        ++*replay_passes_;
      }
      scope.parent->binding = &feed_->binding();
    }
    for (std::size_t input = 0; input < partitioned_.size(); ++input) {
      if (moved_feed || partitioned_[input]->bookmark().revision != partitions[input].revision) {
        partitioned_[input]->restore(env_.stream, *scope.parent->binding, partitions[input]);
      }
    }
    visit_ = scope.parent;
    env_.join_stop_rows = scope.stop_rows;
    provider_values_[stage] = std::move(values);
    resolving_providers_[stage] = false;
    if (provider_row_errors_[stage].has_value()) {
      activated_providers_[stage] = false;
      ++guard_revision_;
      throw *provider_row_errors_[stage];
    }
    return provider_values_[stage].at(ordinal);
  } catch (StatusError const& error) {
    if (is_row_error(error)) throw;
    throw values_internal::DemandFailure{std::current_exception()};
  } catch (values_internal::DemandFailure const&) {
    throw;
  } catch (...) {
    throw values_internal::DemandFailure{std::current_exception()};
  }
}

bool StageRuntime::rejected(std::size_t stage) const {
  auto const& value = plan_.stages()[stage];
  for (auto r = value.first_relation; r <= value.output(); ++r) {
    if (qualifications_[r] == false) return true;
  }
  return false;
}

bool StageRuntime::qualify(std::size_t stage) {
  auto const& value = plan_.stages()[stage];
  for (auto end = value.output() + 1; end > value.first_relation;) {
    auto const r = --end;
    auto const& relation = plan_.relations()[r];
    if (relation.parameter_quals.empty()) continue;
    if (!qualification_attempted_[r]) {
      Frame extent;
      extent.rows = 1;
      extent.row_ids = dense_row_ids(env_, 0, 1);
      extent.dense_first = 0;
      RowErrorPause const pause{env_};
      try {
        auto const value = qual_mask(env_, relation.parameter_quals, extent);
        ColumnPtr hold;
        auto const scalar = ::cudf::get_element(as_column(env_, value, 1, hold), 0,
                                              env_.stream, env_.mr);
        auto const& boolean = static_cast<::cudf::numeric_scalar<bool> const&>(*scalar);
        qualifications_[r] = boolean.is_valid(env_.stream) && boolean.value(env_.stream);
        ++guard_revision_;
      } catch (StatusError const& error) {
        if (!is_row_error(error)) throw;
        // A parameter fault cannot decide whether any actual row is demanded.
      }
      qualification_attempted_[r] = true;
    }
    if (qualifications_[r] == false) return false;
  }
  return true;
}

bool StageRuntime::chain_qualifies(std::size_t aggregate) {
  auto const& chain = part_chain_[aggregate];
  for (auto s = chain.rbegin(); s != chain.rend(); ++s) {
    if (!qualify(*s)) return false;
  }
  return true;
}

void StageRuntime::update_ready() {
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    auto const moving = roles_[s] == Role::kStreamed || roles_[s] == Role::kPartitioned ||
                        (roles_[s] == Role::kPaged && stream_driven_[drivers_[s]]);
    visit_->ready[s] = completed_[s] || never_pulls(plan_, s) || rejected(s);
    if (visit_->ready[s] || moving || (roles_[s] == Role::kBreaker &&
        (drivers_[s] == kNone || stream_driven_[drivers_[s]]))) continue;
    visit_->ready[s] = true;
    auto const guarded = guarded_input(plan_, s);
    for (auto const input : plan_.stages()[s].inputs) {
      if (auto const scalar = scalar_attachment(plan_, s);
          scalar && input == scalar->second && plan_.conditional_scalar(input) &&
          !activated_providers_[input]) continue;
      if (guarded && input == guarded->second && empty_guards_[guarded->first].value_or(false)) continue;
      if (!visit_->ready[input] && !(roles_[input] == Role::kPartitioned && region_inputs_[s] != kNone)) visit_->ready[s] = false;
    }
  }
}

bool StageRuntime::blocked_body(std::size_t attachment) {
  if (auto const scalar = scalar_attachment(plan_, attachment);
      scalar && plan_.conditional_scalar(scalar->second) &&
      !activated_providers_[scalar->second]) return true;
  auto const guarded = guarded_input(plan_, attachment);
  if (!guarded) return false;
  auto const [guard, body] = *guarded;
  if (empty_guard(guard)) return true;
  auto const waiting = rewindable_ && after_stream_[body] && !visit_->ready[body] &&
                       !visit_->ready[guard] && !empty_guards_[guard].has_value();
  if (waiting) visit_->waiting_guards[guard] = true;
  return waiting;
}

void StageRuntime::refresh_pulls() {
  std::size_t previous;
  do {
    previous = guard_revision_;
    update_ready();
    std::fill(visit_->waiting_guards.begin(), visit_->waiting_guards.end(), false);
    std::vector<bool> next;
    auto const add = [&](std::size_t root) {
      pulled_stages(plan_, next, [this](std::size_t s) { return blocked_body(s); }, root,
                    [this](std::size_t s) { return qualify(s); });
      for (std::size_t s = 0; s < next.size(); ++s) pulled_[s] = pulled_[s] || next[s];
    };
    if (visit_->goal == kNone) {
      std::fill(pulled_.begin(), pulled_.end(), false);
      add(kNone);
      for (std::size_t s = 0; s < roles_.size(); ++s) if (activated_providers_[s]) add(s);
    } else {
      add(visit_->goal);
      visit_->eligible = std::move(next);
    }
  } while (previous != guard_revision_);
}

bool StageRuntime::foldable(std::size_t stage, bool folding) const {
  if (visit_->ready[stage] || never_pulls(plan_, stage) || rejected(stage)) return true;
  if (roles_[stage] == Role::kResident || (roles_[stage] == Role::kBreaker && !folding)) return false;
  if (drivers_[stage] != kNone && passes_[stage] > pass_of(drivers_[stage])) return false;
  auto const guarded = guarded_input(plan_, stage);
  for (auto const input : plan_.stages()[stage].inputs) {
    if (auto const scalar = scalar_attachment(plan_, stage);
        scalar && input == scalar->second && plan_.conditional_scalar(input) &&
          !activated_providers_[input]) continue;
    if (guarded && input == guarded->second && empty_guards_[guarded->first].value_or(false)) continue;
    if (!foldable(input, false)) return false;
  }
  return true;
}

void StageRuntime::select_pass(std::span<std::size_t const> continuations) {
  std::fill(visit_->active.begin(), visit_->active.end(), false);
  std::fill(visit_->active_joins.begin(), visit_->active_joins.end(), false);
  visit_->observing.clear();
  auto const drive = [&](std::size_t s) {
    for (auto join = drivers_[s]; join != kNone; join = parents_[join]) visit_->active_joins[join] = true;
  };
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    if (runnable(s) && roles_[s] == Role::kBreaker && !completed_[s] &&
        (drivers_[s] == kNone || stream_driven_[drivers_[s]]) && foldable(s, true)) {
      visit_->active[s] = true;
      drive(s);
    }
    if (runnable(s) && visit_->waiting_guards[s] && foldable(s, false) &&
        (roles_[s] == Role::kStreamed ||
         (roles_[s] == Role::kPaged && stream_driven_[drivers_[s]]))) {
      visit_->observing.push_back(s);
      visit_->seen_guards[s] = false;
      drive(s);
    }
  }
  for (auto const s : continuations) {
    visit_->active[s] = true;
    drive(s);
  }
}

bool StageRuntime::empty_guard(std::size_t stage) {
  if (rejected(stage)) return output(stage).rows == 0;
  if (empty_guards_[stage].has_value()) return *empty_guards_[stage];
  if (!visit_->ready[stage] || roles_[stage] == Role::kStreamed ||
      roles_[stage] == Role::kPartitioned ||
      (roles_[stage] == Role::kPaged && stream_driven_[drivers_[stage]])) return false;
  struct Restore final {
    StageRuntime& runtime;
    std::vector<bool> pulls;
    std::size_t probing;
    bool nonempty;
    ~Restore() {
      runtime.pulled_ = std::move(pulls);
      runtime.visit_->probing_guard = probing;
      runtime.visit_->probe_nonempty = nonempty;
    }
  } restore{*this, std::move(pulled_), visit_->probing_guard, visit_->probe_nonempty};
  pulled_stages(plan_, pulled_, [this](std::size_t s) { return blocked_body(s); }, stage,
                [this](std::size_t s) { return qualify(s); });
  if (roles_[stage] == Role::kPaged) {
    visit_->probing_guard = stage;
    visit_->probe_nonempty = false;
    finish_resident_join(roots_[drivers_[stage]]);
    empty_guards_[stage] = !visit_->probe_nonempty;
  } else {
    empty_guards_[stage] = output(stage).rows == 0;
  }
  ++guard_revision_;
  return *empty_guards_[stage];
}

Frame const& StageRuntime::output(std::size_t stage) {
  if (!never_pulls(plan_, stage)) (void)qualify(stage);
  if (rejected(stage)) {
    if (!resident_[stage]) resident_[stage] = compute(stage);
    return *resident_[stage];
  }
  auto const driver = drivers_[stage];
  if (driver != kNone && !runnable(driver)) {
    if (!resident_[stage]) resident_[stage] = compute(stage);
    return *resident_[stage];
  }
  switch (roles_[stage]) {
    case Role::kStreamed:
      if (!visit_->streaming) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "streamed stage outside its chunk");
      }
      if (!visit_->chunk[stage].has_value()) visit_->chunk[stage] = compute(stage);
      return *visit_->chunk[stage];
    case Role::kBreaker:
      if (!resident_[stage].has_value() && drivers_[stage] != kNone &&
          !stream_driven_[drivers_[stage]]) {
        finish_resident_join(roots_[drivers_[stage]]);
      }
      if (!resident_[stage].has_value() && (completed_[stage] || never_pulls(plan_, stage))) {
        resident_[stage] = finalize(stage);
      }
      if (!resident_[stage].has_value()) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "breaker output before the stream end");
      }
      return *resident_[stage];
    case Role::kPaged:
      if (!visit_->paging[drivers_[stage]]) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "paged stage outside its join's page");
      }
      if (!visit_->page[stage].has_value()) visit_->page[stage] = compute(stage);
      return *visit_->page[stage];
    case Role::kPartitioned:
      if (visit_->partition[stage] == nullptr) {
        if (visit_->partition_input == nullptr) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned stage outside its partition");
        }
        visit_->partition[stage] = std::make_shared<Frame>(compute(stage));
      }
      return *visit_->partition[stage];
    case Role::kResident:
      break;
  }
  if (!resident_[stage].has_value()) resident_[stage] = compute(stage);
  return *resident_[stage];
}

Frame StageRuntime::read(std::size_t stage, bool streamed) {
  auto const& relation = stage_relation(plan_, stage);
  auto const read_index = relation.read_index;
  auto const fields = plan_.fields_of(plan_.stages()[stage].first_relation);
  // A partitioned Read reads the current partition, at its dataset rows.
  auto const partitioned = roles_[stage] == Role::kPartitioned;
  // An empty input's scan has no partition: its descriptor table binds.
  auto const* binding =
      partitioned && !visit_->partition_empty ? &visit_->partition_input->binding() : visit_->binding;
  if (binding == nullptr || read_index >= binding->reads().size() ||
      binding->fields_for_read(read_index).size() != fields.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage Read binding");
  }
  auto const& bound = binding->reads()[read_index];
  if (partitioned && !visit_->partition_input->fills(bound.input_index)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned Read of another input");
  }
  auto const rows = binding->inputs()[bound.input_index].rows;
  if (rows > static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "stage Read rows");
  }
  auto const first = visit_->partition_empty ? std::uint64_t{0}
                     : partitioned    ? visit_->partition_input->first_source_row()
                     : streamed  ? visit_->first_source_row
                                 : std::uint64_t{0};
  // A partition's rows move like a chunk's: a breaker keeping them owns or
  // carries them before the partition is released.
  streamed = streamed || partitioned;
  Frame frame;
  frame.rows = static_cast<::cudf::size_type>(rows);
  frame.row_ids = dense_row_ids(env_, first, frame.rows);
  frame.dense_first = first;
  frame.streamed = streamed;
  auto* const scope = row_error_scope(stage);
  std::vector<RejectionField> rejection_fields;
  std::vector<std::size_t> rejection_ordinals(fields.size(), kNone);
  for (std::size_t i = 0; i < fields.size(); ++i) {
    if (binding->fields_for_read(read_index)[i].fulfillment == BoundFieldFulfillment::unread) continue;
    auto const resolved = resolve_native_bound_field(*binding, read_index, i);
    if (resolved.kind == BoundFieldKind::ordinary || resolved.rejections == nullptr) continue;
    auto const& rejections = *resolved.rejections;
    if (rejections.rows.size() != frame.rows)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage Read geometry rejections");
    if (rejections.encoding == CUGEO_GEOMETRY_CUDF_REJECTION_UNIFORM) continue;
    rejection_ordinals[i] = rejection_fields.size();
    rejection_fields.push_back({rejections.rows, rejections.encoding});
  }
  auto const marks = rejection_marks(env_, rejection_fields);
  for (std::size_t i = 0; i < fields.size(); ++i) {
    Column column;
    if (binding->fields_for_read(read_index)[i].fulfillment ==
        BoundFieldFulfillment::unread) {
      column.kind = Column::Kind::kGeometry;
      column.geometry.unavailable = true;
      frame.columns.push_back(std::move(column));
      continue;
    }
    auto const resolved = resolve_native_bound_field(*binding, read_index, i);
    if (resolved.kind == BoundFieldKind::ordinary) {
      if (resolved.ordinary == nullptr ||
          resolved.ordinary->size() != frame.rows) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage Read ordinary field");
      }
      column.kind = Column::Kind::kValue;
      column.view = *resolved.ordinary;
      column.wkb_declared_family_mask = binding->fields_for_read(read_index)[i].wkb_declared_family_mask;
      if (column.wkb_declared_family_mask != 0 ||
          plan_.read_field_program_decoded(plan_.stages()[stage].first_relation, i))
        column.wkb_lineage = 0;
      if (g_test_hooks != nullptr && g_test_hooks->read_int64_text_offsets &&
          column.view.type().id() == ::cudf::type_id::STRING) {
        std::shared_ptr<::cudf::column> wide = with_text_offsets_width(
            std::make_unique<::cudf::column>(column.view, env_.stream, env_.mr),
            ::cudf::type_id::INT64, env_.stream, env_.mr);
        column.view = wide->view();
        column.owned = std::move(wide);
      }
    } else {
      if (resolved.geometry == nullptr || resolved.borrowed_provider_token == 0 ||
          resolved.geometry->rows != (binding->inputs()[bound.input_index].geometry_occurrences ?
              binding->inputs()[bound.input_index].table->metadata().row_count : rows)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage Read geometry field");
      }
      auto* handle = reinterpret_cast<cugeo_geometry_cuda_geometry*>(resolved.borrowed_provider_token);
      cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
      cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
      env_.spatial_call("inspect bound geometry");
      auto const status = cugeo_geometry_cuda_geometry_get_info(env_.spatial, handle, &info, &diagnostic);
      if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
        throw_spatial_failure(status, diagnostic, "inspect bound geometry");
      }
      if (auto const* rejections = resolved.rejections; rejections != nullptr) {
        if (rejections->rows.size() != frame.rows) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage Read geometry rejections");
        }
        StatusError error(rejections->status, rejections->message.c_str(),
                          CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED);
        // The rows stay, NULL, and raise where an expression reads them
        // (stage_row_errors.hpp), as PostgreSQL decodes only the rows it
        // evaluates; under a LIMIT, or for the deferred items of a PROJECT
        // below a TOP_K or SORT (Relation::row_error_winners), that LIMIT,
        // TOP_K or SORT decides them.
        auto rejected =
            rejected_rows(env_, frame.row_ids->view(), rejections->rows, std::move(error),
                          rejections->encoding,
                          fields[i].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BINARY,
                          rejection_ordinals[i] == kNone ? 0 : marks[rejection_ordinals[i]]);
        if (!rejected->entries.empty()) {
          if (scope == nullptr && relation.row_error_winners == kNone &&
              bypassing_consumer(plan_, stage)) {
            throw rejected->entries.front().error;
          }
          column.geometry.rejected = std::move(rejected);
        }
      }
      column.kind = Column::Kind::kGeometry;
      if (auto const& selected = binding->inputs()[bound.input_index].geometry_occurrences) {
        if (streamed || partitioned)
          throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "streamed geometry occurrences");
        auto expected = cugeo_geometry_cudf_table_info{};
        expected.struct_size = sizeof(expected);
        expected.row_count = selected->source_row_count;
        expected.column_count = selected->source->metadata().columns.size();
        expected.table_version = selected->source_version;
        expected.table_owner = selected->source_owner;
        expected.row_domain_version = selected->source_row_domain_version;
        expected.row_domain_owner = selected->source_row_domain_owner;
        auto checked = validate_geometry_occurrence_map(selected->source, &expected,
            selected->schema, selected->array, selected->source_ordinal);
        if (checked.source->columns[selected->source_ordinal].name != fields[i].name)
          throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "geometry occurrences source field");
        auto const* original = checked.state->source_geometry(selected->source_ordinal);
        if ((original && original->geometry() != handle &&
             (original->info().rows != 0 || info.rows != 0 ||
              original->info().identity.srid != info.identity.srid)) ||
            checked.device->array.length != static_cast<std::int64_t>(selected->row_count))
          throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "geometry occurrences bound source");
        if (original) {
          handle = original->geometry();
          info = original->info();
        }
        if (checked.device->sync_event) {
          auto const status = cuStreamWaitEvent(reinterpret_cast<CUstream>(env_.stream.get()),
              *static_cast<CUevent const*>(checked.device->sync_event), 0);
          if (status != CUDA_SUCCESS)
            throw StatusError(cuda_status_class(status, CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH),
                              "geometry occurrences readiness");
        }
        auto const* data = geometry_occurrence_storage(*checked.native,
            selected->source->context()->info(), checked.device->array.buffers[1],
            static_cast<std::uint64_t>(checked.device->array.offset), selected->row_count);
        column.geometry.occurrences = std::make_shared<::cudf::column_view const>(
            ::cudf::data_type{::cudf::type_id::UINT64}, frame.rows, data, nullptr, 0);
      }
      column.geometry.handle = handle;
      column.geometry.base_first_row = first;
      column.geometry.rows = info.rows;
      column.geometry.kind = info.kind;
      column.geometry.family_mask = info.family_mask;
      column.geometry.streamed = streamed;
      auto const* source = binder_.schema().source_field_for_read(read_index, i);
      column.geometry.unconstrained_labels = source != nullptr &&
                                             source->logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
                                             (source->geometry_flags & 2) != 0;
      if (streamed && !partitioned && !column.geometry.unconstrained_labels &&
          info.identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) {
        (void)chunk_srids_[{read_index, i}].fold(
            info.identity.srid, [&] { return has_geometry_row(env_, column.geometry); },
            "streamed chunks of a geometry column carry different SRIDs");
      }
      if (!streamed) column.geometry.borrowed = std::make_shared<char const>();
      if (env_.prepared_geometries != nullptr) {
        column.geometry.prepared = env_.prepared_geometries->find(
            handle, resolved.geometry->geometry_version, resolved.geometry->geometry_owner,
            info.rows);
        if (column.geometry.prepared != nullptr) column.geometry.prepared->check_source();
      }
    }
    frame.columns.push_back(std::move(column));
  }
  return streamed && own_current_inputs_
             ? own_relation(env_, frame, plan_.stages()[stage].output()) : frame;
}

Frame StageRuntime::compute(std::size_t stage) {
  ++evaluations_[stage];
  auto const implementation = plan_.stages()[stage].implementation;
  if (rejected(stage)) return empty_relation(env_, plan_.stages()[stage].output());

  auto const& relation = stage_relation(plan_, stage);
  if (never_pulls(plan_, stage)) {
    return empty_relation(env_, plan_.stages()[stage].first_relation);
  }
  if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_TOP_K && top_k_source_[stage] != kNone &&
      chain_qualifies(top_k_source_[stage])) {
    return top_k_of_parts(stage);
  }
  if (chain_tail_of_[stage] != kNone && chain_qualifies(chain_tail_of_[stage])) {
    return finish_chain(chain_tail_of_[stage]);
  }
  if ((implementation == CUGEO_GEOMETRY_CUDF_IMPL_FILTER || implementation == CUGEO_GEOMETRY_CUDF_IMPL_PROJECT ||
       implementation == CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE) &&
      part_consumer_[stage_of(plan_, relation.input)] == stage) {
    return finish_through(stage_of(plan_, relation.input), stage);
  }
  auto input = [&]() -> Frame const& { return output(stage_of(plan_, relation.input)); };
  switch (implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_UNIT: {
      Frame result;
      result.rows = 1;
      result.row_ids = dense_row_ids(env_, 0, 1);
      result.dense_first = 0;
      return result;
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_READ:
      // A collected READ is the streamed one, read chunk by chunk.
      return read(stage, roles_[stage] == Role::kStreamed || collected_[stage]);
    case CUGEO_GEOMETRY_CUDF_IMPL_FILTER:
    case CUGEO_GEOMETRY_CUDF_IMPL_PROJECT:
      return filter_or_project(stage, input());
    case CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN: {
      auto const [row_stage, constant_stage] = join_sides(plan_, relation);
      auto const& rows = output(row_stage);
      if (scalar_attachment(plan_, stage)) {
        Frame result = rows;
        std::vector<Column> values;
        auto const fields = plan_.fields_of(plan_.stages()[constant_stage].output());
        for (std::size_t ordinal = 0; ordinal < fields.size(); ++ordinal) {
          Column value;
          value.kind = Column::Kind::kDeferred;
          value.deferred = {constant_stage, ordinal, fields[ordinal].type,
                            fields[ordinal].layout, geometry_valued(plan_, fields[ordinal]),
                            true, {}};
          values.push_back(std::move(value));
        }
        result.columns.clear();
        auto const& left = relation.right_constant ? rows.columns : values;
        auto const& right = relation.right_constant ? values : rows.columns;
        result.columns.insert(result.columns.end(), left.begin(), left.end());
        result.columns.insert(result.columns.end(), right.begin(), right.end());
        return result;
      }
      std::optional<Frame> unused_constant;
      if (rows.rows == 0 && guarded_input(plan_, stage) &&
          !resident_[constant_stage].has_value()) {
        unused_constant = empty_relation(env_, plan_.stages()[constant_stage].output());
      }
      auto const& constant = unused_constant ? *unused_constant : output(constant_stage);
      if (constant.rows > 1) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "constant join side has several rows");
      }
      auto const empty = constant.rows == 0;
      auto row_side = empty ? prefix(env_, rows, 0) : rows;
      std::vector<Column> broadcast;
      if (!empty) {
        std::map<std::uint32_t, std::uint32_t> wkb_lineages;
        for (auto const& source : constant.columns) {
          auto const column = resolved(env_, source);
          Column value = column;
          switch (column.kind) {
            case Column::Kind::kDeferred:
              throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "unresolved constant join value");
            case Column::Kind::kValue:
              value.kind = Column::Kind::kScalar;
              value.scalar = std::shared_ptr<::cudf::scalar>(
                  ::cudf::get_element(column.view, 0, env_.stream, env_.mr).release());
              value.owned.reset();
              value.view = {};
              break;
            case Column::Kind::kScalar:
              break;
            case Column::Kind::kGeometry:
              if (column.geometry.rejected != nullptr) {
                value.geometry.rejected =
                    constant_rejections(env_, constant, column.geometry, row_side);
                value.geometry.lineage = 0;
              }
              if (!column.geometry.constant && !column.geometry.unavailable) {
                auto const row = first_geometry_row(env_, constant, column.geometry);
                value.geometry.constant = true;
                value.geometry.lineage = 0;
                value.geometry.constant_row = row;
                // A NULL geometry value makes every spatial call over it NULL
                // (strict), whichever kernel its family selects.
                value.geometry.null_constant =
                    geometry_row_null(env_, value.geometry, value.geometry.constant_row);
              }
              break;
          }
          if (value.errors != nullptr) {
            auto const positions = constant_column(::cudf::data_type{::cudf::type_id::INT32},
                                                    0, row_side.rows, env_.stream, env_.mr);
            gather_column_errors(env_, value, positions->view());
          }
          if (column.wkb_lineage.has_value()) {
            auto [entry, inserted] = wkb_lineages.try_emplace(*column.wkb_lineage);
            if (inserted) {
              GeometryColumn alignment;
              alignment.lineage = *column.wkb_lineage;
              auto const& ids = geometry_ids(constant, alignment);
              if (ids == nullptr || ids->size() != 1)
                throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "constant WKB source row");
              auto id = ::cudf::get_element(ids->view(), 0, env_.stream, env_.mr);
              row_side.lineage.emplace_back(::cudf::make_column_from_scalar(
                  *id, row_side.rows, env_.stream, env_.mr).release());
              entry->second = static_cast<std::uint32_t>(row_side.lineage.size());
            }
            value.wkb_lineage = entry->second;
          }
          broadcast.push_back(std::move(value));
        }
      } else {
        // No constant row: the join has no rows, and a geometry of the empty
        // side has no value to broadcast. It becomes a NULL constant so that
        // every spatial call over it (predicates, Distance, X/Y) takes the
        // constant path and yields its zero-row result, instead of
        // meeting a per-row geometry where a constant is required.
        broadcast = constant.columns;
        for (auto& column : broadcast) {
          if (column.kind != Column::Kind::kGeometry || column.geometry.constant ||
              column.geometry.unavailable) {
            continue;
          }
          GeometryColumn empty;
          empty.constant = true;
          empty.null_constant = true;
          column.geometry = empty;
        }
      }
      Frame result;
      result.rows = row_side.rows;
      result.row_ids = row_side.row_ids;
      result.lineage = row_side.lineage;
      result.dense_first = row_side.dense_first;
      result.streamed = row_side.streamed;
      result.row_errors = row_side.row_errors;
      result.row_error_list = row_side.row_error_list;
      if (row_side.rows != 0) (void)keep_winners(env_, constant, false);
      auto const& left = relation.right_constant ? row_side.columns : broadcast;
      auto const& right = relation.right_constant ? broadcast : row_side.columns;
      result.columns.insert(result.columns.end(), left.begin(), left.end());
      result.columns.insert(result.columns.end(), right.begin(), right.end());
      return result;
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE: {
      auto const& source = input();
      (void)keep_winners(env_, source, false);
      if (source.rows > 1) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION,
                          "more than one row returned by a subquery used as an "
                          "expression");
      }
      if (source.rows == 1) return source;
      // No row: the scalar is SQL NULL.
      auto const& field = plan_.fields_of(plan_.stages()[stage].first_relation).front();
      Frame result;
      result.rows = 1;
      result.row_ids = dense_row_ids(env_, 0, 1);
      result.dense_first = 0;
      Column value;
      if (geometry_valued(plan_, field)) {
        value.kind = Column::Kind::kGeometry;
        value.geometry.constant = true;
        value.geometry.null_constant = true;
      } else {
        value.kind = Column::Kind::kScalar;
        value.scalar = env_.null_scalar(physical_type(field.type));
      }
      result.columns.push_back(std::move(value));
      return result;
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE: {
      AggregateState state{plan_, plan_.stages()[stage].first_relation};
      auto const* run = segment_run(stage);
      if (run == nullptr ||
          !run_segments(*run, [&](Frame const&, SegmentRun::Rows const& rows) {
            state.accumulate(env_, rows.frame);
          })) {
        fold_input(stage, state);
      }
      return state.finish(env_);
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_SORT: {
      auto const& source = input();
      if (plan_.strategy(stage).strategy == Strategy::kPresorted) {
        (void)keep_winners(env_, source, false);
        return source;
      }
      return ordered(env_, relation, source, static_cast<std::uint64_t>(source.rows));
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_WINDOW:
      return apply_window(env_, relation, input());
    case CUGEO_GEOMETRY_CUDF_IMPL_TOP_K: {
      std::optional<Frame> candidates;
      if (auto const* run = segment_run(stage); run != nullptr) {
        BoundaryOrderedLimitScratch scratch;
        (void)run_segments(*run, [&](Frame const& frame, SegmentRun::Rows const& rows) {
          candidates = run->top_k(env_, frame, rows, scratch);
        });
      }
      return keep_winners(env_,
                          ordered(env_, relation, candidates ? *candidates : input(),
                                  relation.limit),
                          relation.row_error_decider != kNone);
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_LIMIT: {
      auto const& source = input();
      auto rows = prefix(env_, source,
                         static_cast<::cudf::size_type>(std::min<std::uint64_t>(
                             relation.limit, static_cast<std::uint64_t>(source.rows))));
      decide_row_errors(stage);
      return keep_winners(env_, std::move(rows), relation.row_error_decider != kNone);
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_RESULT:
      return input();
    default:
      // SPATIAL_JOIN pages are set by run_join(), never computed here.
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "unvalidated stage implementation");
  }
}

RowErrorScope* StageRuntime::row_error_scope(std::size_t stage) const {
  auto const limit = stage_relation(plan_, stage).row_error_limit;
  return limit == kNone ? nullptr
                        : row_error_scopes_[plan_.relations()[limit].stage].get();
}

void StageRuntime::decide_row_errors(std::size_t stage) {
  if (auto* scope = row_error_scopes_[stage].get(); scope != nullptr) {
    scope->decide(row_error_scope(stage));
  }
}

Frame StageRuntime::filter_or_project(std::size_t stage, Frame const& input) {
  auto const& relation = stage_relation(plan_, stage);
  auto const filter = plan_.stages()[stage].implementation == CUGEO_GEOMETRY_CUDF_IMPL_FILTER;
  return filter ? apply_filter(env_, relation, input) : apply_project(env_, relation, input);
}

void StageRuntime::consume_chunk(ProgramTableBinding const& binding,
                                 std::uint64_t first_source_row) {
  visit_->binding = &binding;
  visit_->first_source_row = first_source_row;
  visit_->chunk_ordinal = feed_ == nullptr ? 0 : feed_->chunk();
  if (!streamed_) return;  // complete: everything is resident
  visit_->streaming = true;
  if (!visit_->begun) {
    visit_->begun = true;
    if (has_guards_) refresh_pulls();
    else update_ready();
    select_pass({});
  }
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    // Only this pass's unfinished consumers fold. Join-driven consumers
    // fold inside their bounded page loop.
    if (visit_->active[s] && !completed_[s] && roles_[s] == Role::kBreaker &&
        drivers_[s] == kNone && consumer_progress_[s].prefix <= visit_->chunk_ordinal) {
      accumulate(s);
      consumer_progress_[s].prefix = visit_->chunk_ordinal + 1;
    }
    if (visit_->active_joins[s] && is_join_driver(s) && stream_driven_[s] &&
        parents_[s] == kNone && !satisfied(s)) {
      run_join(s);
    }
  }
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    if (visit_->active[s] && !completed_[s] && drivers_[s] != kNone &&
        stream_driven_[drivers_[s]]) {
      consumer_progress_[s].prefix = visit_->chunk_ordinal + 1;
    }
  }
  for (auto const guard : visit_->observing) {
    if (!visit_->seen_guards[guard] && roles_[guard] == Role::kStreamed && output(guard).rows != 0) visit_->seen_guards[guard] = true;
  }
  // The chunk's views die with its binding (the feed advances next).
  for (auto& value : visit_->chunk) value.reset();
  visit_->streaming = false;
}

std::vector<std::size_t> StageRuntime::replay_requests(ProgramTableBinding const& binding) {
  std::vector<std::size_t> stages;
  if (!streamed_) return stages;
  visit_->binding = &binding;
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    if (visit_->active_joins[s] && parents_[s] == kNone) finish_unmatched(s);
  }
  finish_bounds(stages);
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    if (visit_->active[s] && std::find(stages.begin(), stages.end(), s) == stages.end()) completed_[s] = true;
    if (visit_->active_joins[s] && parents_[s] == kNone && visit_->root_pass[s] < last_pass_[s]) ++visit_->root_pass[s];
  }
  for (auto const guard : visit_->observing) {
    empty_guards_[guard] = !visit_->seen_guards[guard];
    ++guard_revision_;
  }
  if (has_guards_) refresh_pulls();
  else update_ready();
  select_pass(stages);
  stages.clear();
  for (std::size_t s = 0; s < roles_.size(); ++s) if (visit_->active[s]) stages.push_back(s);
  stages.insert(stages.end(), visit_->observing.begin(), visit_->observing.end());
  std::sort(stages.begin(), stages.end());
  return stages;
}

void StageRuntime::begin_replay(std::vector<std::size_t> stages) {
  if (!streamed_ || !rewindable_ || stages.empty()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage replay without a rewindable stream");
  }
  for (auto const& bound : bounds_) {
    if (bound == nullptr || !bound->wants_replay()) continue;
    auto const aggregate = bound->aggregate_stage();
    if (std::find(stages.begin(), stages.end(), aggregate) == stages.end()) continue;
    bound->begin_replay();
    consumer_progress_[aggregate].prefix = 0;
    ++consumer_progress_[aggregate].phase;
  }
}

std::unique_ptr<ResultColumns> StageRuntime::finish(ProgramTableBinding const& binding,
                                                  rmm::device_async_resource_ref result) {
  visit_->binding = &binding;
  if (!streamed_) {
    update_ready();
    if (has_guards_) refresh_pulls();
  }
  for (std::size_t s = 0; s < roles_.size(); ++s) {
    if (roles_[s] != Role::kBreaker || !runnable(s) || !visit_->ready[s] ||
        resident_[s].has_value() || part_consumer_[s] != kNone) continue;
    (void)output(s);
  }
  auto const result_stage = roles_.size() - 1;
  auto frame = output(result_stage);
  for (auto& reduction : reductions_) {
    if (reduction != nullptr) reduction->profile();
  }
  for (auto const& count : point_counts_) {
    if (count != nullptr) count->profile();
  }
  resolve_fields(env_, frame);
  if (result_sink_ != nullptr) {
    // A RESULT breaker published every page as it folded it; a resident
    // RESULT reads its whole input frame here.
    if (roles_[result_stage] != Role::kBreaker) result_sink_->publish(env_, frame);
    result_sink_->finish(env_, empty_result_input());
    return nullptr;
  }
  return result_columns(env_, frame, result, MixedGeometryEncoding::kRowsDecide);
}

void StageRuntime::open_result_sink(ResultSink* sink) {
  result_sink_ = sink;
  if (sink != nullptr) sink->begin(env_, empty_result_input());
}

Frame StageRuntime::empty_result_input() {
  auto const result_stage = plan_.stages().size() - 1;
  return empty_relation(env_,
                        plan_.relations()[plan_.stages()[result_stage].first_relation].input);
}

std::unique_ptr<ResultColumns> result_columns(Env& env, Frame const& frame,
                                              rmm::device_async_resource_ref result,
                                              MixedGeometryEncoding mixed) {
  (void)keep_winners(env, frame, false);
  auto const& plan = env.plan;
  if (std::any_of(frame.columns.begin(), frame.columns.end(), [](Column const& column) {
        return column.kind == Column::Kind::kDeferred;
      })) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "deferred field at result publication");
  }
  auto const result_stage = plan.stages().size() - 1;
  auto const result_relation = plan.stages()[result_stage].first_relation;
  auto const fields = plan.fields_of(result_relation);
  if (frame.columns.size() != fields.size() ||
      env.schema.result_fields().size() != fields.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage result arity");
  }
  auto columns = std::make_unique<ResultColumns>();
  columns->rows = frame.rows;
  columns->columns.reserve(fields.size());
  // The result outlives the execution's scratch resource: its columns come
  // from `result`.
  struct ResultResource final {
    Env& env;
    rmm::device_async_resource_ref saved;
    ~ResultResource() { env.mr = saved; }
  } restore{env, env.mr};
  env.mr = result;
  for (std::size_t i = 0; i < fields.size(); ++i) {
    auto const column = consume_column_errors(env, frame.columns[i]);
    if (column.kind == Column::Kind::kGeometry) {
      // Allocated from `result`; its temporaries from the scratch.
      env.mr = restore.saved;
      auto const& published = env.schema.result_fields()[i];
      auto const srid =
          mixed == MixedGeometryEncoding::kRowsDecide && result_srid_from_rows(published)
              ? published_row_srid(env, frame, column.geometry, published.srid_source,
                                   "row-derived geometry CRS metadata requires one uniform SRID")
              : 0;
      auto const as_wkb = mixed == MixedGeometryEncoding::kWkb &&
                          fields[i].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB;
      auto rows = geometry_result_rows(
          env, frame, column.geometry,
          as_wkb ? cugeo_geometry_cudf_layout{CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB} : fields[i].layout,
          as_wkb ? cugeo_geometry_cudf_geometry_type{0} : fields[i].geometry_type, result);
      if (srid != 0) rows.srid = srid;
      env.mr = result;
      if (rows.owned != nullptr) rows.owned = result_offsets(env, std::move(rows.owned));
      columns->columns.push_back(std::move(rows));
      continue;
    }
    ColumnPtr hold;
    auto const view = as_column(env, column, frame.rows, hold);
    // A fresh owned copy: zero offset, allocated from `result`.
    auto owned = copy_column(view, env.stream, env.mr);
    columns->columns.push_back({result_offsets(env, std::move(owned)), nullptr, nullptr});
  }
  return columns;
}

}
