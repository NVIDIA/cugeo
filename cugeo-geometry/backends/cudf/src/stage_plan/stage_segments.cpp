// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns segment formation (stage_segments.hpp).

#include "stage_plan/stage_segments.hpp"

#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_strategy.hpp"

#include <set>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

Relation const* only_relation(StagePlan const& plan, std::size_t stage) {
  auto const& value = plan.stages()[stage];
  return value.relation_count == 1 ? &plan.relations()[value.first_relation] : nullptr;
}

bool generic(StagePlan const& plan, std::size_t stage, std::uint64_t implementation) {
  return plan.stages()[stage].implementation == implementation;
}

// The field ordinals of `relation` that `expression` reads.
void fields_read(StagePlan const& plan, std::size_t expression, std::size_t relation,
                 std::set<std::size_t>& out) {
  std::vector<std::size_t> pending{expression};
  while (!pending.empty()) {
    auto const& value = plan.expressions()[pending.back()];
    pending.pop_back();
    if (value.kind == ExprKind::kField && value.relation == relation) {
      out.insert(value.field_ordinal);
    }
    for (auto const argument : plan.call_arguments(value)) pending.push_back(argument);
  }
}

std::optional<FusedChain> chain_into(StagePlan const& plan, std::size_t consumer,
                                     std::vector<std::size_t> const& readers) {
  auto const& stages = plan.stages();
  auto const* terminal = only_relation(plan, consumer);
  if (terminal == nullptr || stages[consumer].inputs.size() != 1) return std::nullopt;
  FusedChain chain;
  chain.consumer = consumer;
  std::set<std::size_t> needed;
  if (generic(plan, consumer, CUGEO_GEOMETRY_CUDF_IMPL_TOP_K) && terminal->limit != 0) {
    chain.end = SegmentEnd::kTopK;
    for (std::size_t k = 0; k < terminal->item_count; ++k) {
      fields_read(plan, plan.sort_keys()[terminal->first_item + k].expression, terminal->input,
                  needed);
    }
  } else if (generic(plan, consumer, CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE) &&
             terminal->kind == RelKind::kAggregate && terminal->item_count == 0) {
    chain.end = SegmentEnd::kReduce;
    for (std::size_t i = 0; i < terminal->aggregate_count; ++i) {
      auto const expression = plan.aggregates()[terminal->first_aggregate + i].expression;
      if (expression != kNone) fields_read(plan, expression, terminal->input, needed);
    }
  } else {
    return std::nullopt;
  }
  auto const edge = [&](std::size_t stage) {
    return readers[stage] == 1 && !stages[stage].materialized;
  };
  auto at = stages[consumer].inputs.front();
  while ((generic(plan, at, CUGEO_GEOMETRY_CUDF_IMPL_FILTER) ||
          generic(plan, at, CUGEO_GEOMETRY_CUDF_IMPL_PROJECT)) &&
         !delivers_partial_groups(plan.strategy(at).strategy) && edge(at) &&
         stages[at].inputs.size() == 1 && only_relation(plan, at) != nullptr &&
         only_relation(plan, at)->parameter_quals.empty()) {
    chain.stages.insert(chain.stages.begin(), at);
    at = stages[at].inputs.front();
  }
  if (chain.stages.empty() || !generic(plan, at, CUGEO_GEOMETRY_CUDF_IMPL_READ) || !edge(at)) {
    return std::nullopt;
  }
  chain.producer = at;
  // What each stage's output must hold, from the consumer back.
  chain.demanded.resize(chain.stages.size());
  for (auto position = chain.stages.size(); position-- > 0;) {
    auto const& relation = *only_relation(plan, chain.stages[position]);
    std::set<std::size_t> input;
    if (relation.kind == RelKind::kFilter) {
      input = needed;
      fields_read(plan, relation.condition, relation.input, input);
    } else {
      auto& demanded = chain.demanded[position];
      demanded.assign(relation.item_count, false);
      for (auto const ordinal : needed) {
        if (ordinal >= relation.item_count) continue;
        demanded[ordinal] = true;
        fields_read(plan, plan.items()[relation.first_item + ordinal], relation.input, input);
      }
    }
    needed = std::move(input);
  }
  std::optional<std::size_t> last;
  std::optional<std::size_t> before;
  for (std::size_t position = 0; position < chain.stages.size(); ++position) {
    if (only_relation(plan, chain.stages[position])->kind != RelKind::kProject) continue;
    before = last;
    last = position;
  }
  chain.last_input_holds_items = true;
  if (last.has_value() && before.has_value()) {
    auto const& relation = *only_relation(plan, chain.stages[*last]);
    std::set<std::size_t> read;
    for (std::size_t i = 0; i < relation.item_count; ++i) {
      if (!chain.demanded[*last][i]) {
        fields_read(plan, plan.items()[relation.first_item + i], relation.input, read);
      }
    }
    auto const& held = chain.demanded[*before];
    for (auto const ordinal : read) {
      if (ordinal >= held.size() || !held[ordinal]) chain.last_input_holds_items = false;
    }
  }
  return chain;
}

}

std::vector<FusedChain> form_chains(StagePlan const& plan) {
  std::vector<std::size_t> readers(plan.stages().size(), 0);
  for (auto const& stage : plan.stages()) {
    for (auto const input : stage.inputs) ++readers[input];
  }
  std::vector<FusedChain> chains;
  for (auto const& stage : plan.stages()) {
    if (auto chain = chain_into(plan, stage.index, readers)) chains.push_back(std::move(*chain));
  }
  return chains;
}

std::string segment_label(FusedChain const& chain) {
  auto label = std::to_string(chain.stages.front());
  if (chain.stages.size() > 1) label += '-' + std::to_string(chain.stages.back());
  return label + (chain.end == SegmentEnd::kReduce ? ":reduce" : ":topk");
}

}
