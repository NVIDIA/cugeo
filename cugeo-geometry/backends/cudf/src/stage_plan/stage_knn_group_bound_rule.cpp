// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the group bound's admitting facts (stage_knn_group_bound_rule.hpp).

#include "stage_plan/stage_knn_group_bound_rule.hpp"

#include "stage_plan/stage_region_shape.hpp"

#include <algorithm>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// Group-key types whose kernel grouping and order equal the generic
// AGGREGATE's and TOP_K's (bitwise equality groups, no NaN or signed zero).
bool kernel_key_type(ValueType const& type) noexcept {
  switch (type.logical) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      return true;
    default:
      return false;
  }
}

// The relation whose operation is `op`, or kNone.
std::size_t relation_of(StagePlan const& plan, std::uint64_t op) {
  auto const relations = plan.relations();
  for (std::size_t r = 0; r < relations.size(); ++r) {
    if (relations[r].op_index == op) return r;
  }
  return kNone;
}

// The PROJECT relations from `from`'s input down to `base` (exclusive), in
// data order; false when another relation lies between.
bool projects_between(StagePlan const& plan, std::size_t from, std::size_t base,
                      std::vector<std::size_t>& projects) {
  for (auto r = plan.relations()[from].input; r != base; r = plan.relations()[r].input) {
    if (r == kNone || plan.relations()[r].kind != RelKind::kProject) return false;
    projects.push_back(r);
  }
  std::reverse(projects.begin(), projects.end());
  return true;
}

// The expression `expression` reads through PROJECT items: a FIELD of
// relation `base`, or the first item that is not a FIELD; kNone when it
// reads another relation.
std::size_t through(StagePlan const& plan, std::size_t expression, std::size_t base) {
  for (;;) {
    auto const& value = plan.expressions()[expression];
    if (value.kind != ExprKind::kField || value.relation == base) return expression;
    if (value.relation == kNone) return kNone;
    auto const& relation = plan.relations()[value.relation];
    if (relation.kind != RelKind::kProject || value.field_ordinal >= relation.item_count) {
      return kNone;
    }
    expression = plan.items()[relation.first_item + value.field_ordinal];
  }
}

// The field ordinal of `base` that `expression` reads through PROJECT items.
std::optional<std::size_t> base_field(StagePlan const& plan, std::size_t expression,
                                      std::size_t base) {
  auto const read = through(plan, expression, base);
  if (read == kNone) return std::nullopt;
  auto const& value = plan.expressions()[read];
  if (value.kind != ExprKind::kField || value.relation != base) return std::nullopt;
  return value.field_ordinal;
}

}

std::variant<KnnGroupBoundFacts, char const*> knn_group_bound_facts(StagePlan const& plan,
                                                                    std::size_t stage) {
  KnnGroupBoundFacts facts;
  for (auto const& term : plan.demands(stage)) {
    if (term.kind == CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE) facts.aggregate = relation_of(plan, term.consumer);
    if (term.kind == CUGEO_GEOMETRY_CUDF_DEMAND_BOUND) facts.top_k = relation_of(plan, term.consumer);
  }
  if (facts.aggregate == kNone) return "no REDUCE term";
  if (facts.top_k == kNone) return "no BOUND term";
  facts.knn = plan.knn_join(stage);
  auto const& knn = facts.knn;
  if (knn.all_minimum) return "an all-minimum selection";
  // The kernel skips NULL and EMPTY operands.
  if (knn.rank_absent_last) return "the KNN join ranks NULL and EMPTY operands last";
  auto const relations = plan.relations();
  auto const& join = relations[knn.join];
  if (over_pairs(plan, join.input) || over_pairs(plan, join.right)) {
    return "a KNN join input is another join's PAIRS";
  }
  auto const& aggregate = relations[facts.aggregate];
  facts.aggregate_stage = aggregate.stage;
  if (aggregate.kind != RelKind::kAggregate ||
      plan.stages()[aggregate.stage].implementation != CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE ||
      plan.stages()[aggregate.stage].first_relation != facts.aggregate) {
    return "the REDUCE consumer is not an AGGREGATE stage's first relation";
  }
  auto const& top_k = relations[facts.top_k];
  if (top_k.kind != RelKind::kTopK) return "the BOUND consumer is not a TOP_K";
  if (!projects_between(plan, facts.aggregate, knn.join, facts.pre_projects) ||
      !projects_between(plan, facts.top_k, facts.aggregate, facts.post_projects)) {
    return "a relation other than PROJECT between the join, its AGGREGATE and its TOP_K";
  }
  facts.limit = top_k.limit;

  if (aggregate.aggregate_count != 1) return "not exactly one aggregate";
  auto const& spec = plan.aggregates()[aggregate.first_aggregate];
  if ((spec.kind != AggregateKind::kAverage && spec.kind != AggregateKind::kMax &&
       spec.kind != AggregateKind::kMin) ||
      spec.argument.logical != CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
    return "the aggregate is not AVG, MAX or MIN of a Float64";
  }
  facts.aggregate_kind = spec.kind;
  facts.ordered_average = spec.ordered;
  // A VALUE term binds the PROJECT's ST_Distance to the join's distance
  // (Expr::knn_join; StagePlanBuilder::bind_knn_distances).
  if (auto const argument = through(plan, spec.expression, knn.join);
      argument == kNone || plan.expressions()[argument].kind != ExprKind::kCall ||
      plan.expressions()[argument].call != Call::kDistance ||
      plan.expressions()[argument].knn_join != knn.join) {
    return "the aggregate argument is not the join's VALUE-bound distance";
  }

  auto const keys = aggregate.item_count;
  if (keys == 0) return "the AGGREGATE has no group key";
  std::vector<std::size_t> query_fields;
  for (std::size_t k = 0; k < keys; ++k) {
    auto const key = plan.items()[aggregate.first_item + k];
    auto const ordinal = base_field(plan, key, knn.join);
    if (!ordinal.has_value() || *ordinal >= knn.left_fields) {
      return "a group key is not a field of the query input";
    }
    if (!kernel_key_type(plan.expressions()[key].type)) {
      return "a group key type the kernel does not group and order";
    }
    query_fields.push_back(*ordinal);
  }
  auto const sort_keys = plan.sort_keys().subspan(top_k.first_item, top_k.item_count);
  if (sort_keys.size() != keys + 1 ||
      base_field(plan, sort_keys[0].expression, facts.aggregate) != std::optional{keys}) {
    return "the TopK keys are not the aggregate and every group key";
  }
  facts.average_descending = sort_keys[0].descending;
  std::vector<bool> seen(keys, false);
  for (std::size_t t = 1; t < sort_keys.size(); ++t) {
    auto const ordinal = base_field(plan, sort_keys[t].expression, facts.aggregate);
    if (!ordinal.has_value() || *ordinal >= keys || seen[*ordinal]) {
      return "the TopK keys are not the aggregate and every group key";
    }
    seen[*ordinal] = true;
    facts.tie_group_keys.push_back(*ordinal);
    facts.tie_query_fields.push_back(query_fields[*ordinal]);
    facts.tie_orders.push_back(sort_keys[t]);
  }
  // The kernel's result holds the keys and the aggregate only.
  auto const& top_input = relations[top_k.input];
  for (std::size_t i = 0; i < top_input.field_count; ++i) {
    std::optional<std::size_t> ordinal = i;
    if (top_k.input != facts.aggregate) {
      auto const& last = relations[top_k.input];
      ordinal = i < last.item_count
                    ? base_field(plan, plan.items()[last.first_item + i], facts.aggregate)
                    : std::nullopt;
    }
    if (!ordinal.has_value()) return "a TOP_K input field is not the aggregate or a group key";
    if (*ordinal == keys) {
      facts.output_columns.push_back(keys);
      continue;
    }
    auto const position =
        std::find(facts.tie_group_keys.begin(), facts.tie_group_keys.end(), *ordinal);
    facts.output_columns.push_back(
        static_cast<std::size_t>(position - facts.tie_group_keys.begin()));
  }

  auto const query_families = declared_families(plan, knn.query);
  if (query_families != 0 && (query_families & CUGEO_GEOMETRY_CUDF_FAMILY_POINT) == 0) {
    return "the query operand is declared without Points";
  }
  constexpr auto kRegions = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
  auto const target_families = declared_families(plan, knn.target);
  if (target_families != 0 && (target_families & kRegions) == 0) {
    return "the target operand is declared without Polygons or MultiPolygons";
  }
  return facts;
}

}
