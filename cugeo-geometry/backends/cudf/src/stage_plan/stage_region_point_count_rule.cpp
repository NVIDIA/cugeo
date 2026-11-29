// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the region point count's admitting facts (stage_region_point_count_rule.hpp).

#include "stage_plan/stage_region_point_count_rule.hpp"

#include "stage_plan/stage_region_shape.hpp"

namespace cugeo::geometry::cudf::detail::stage {

std::variant<RegionPointCountFacts, char const*> region_point_count_facts(StagePlan const& plan,
                                                                          std::size_t stage) {
  auto const filter_relation = plan.stages()[stage].output();
  auto const& filter = plan.relations()[filter_relation];
  auto const& condition = plan.expressions()[filter.condition];
  if (condition.kind != ExprKind::kCall || !is_topology_predicate(condition.call)) {
    return "the condition is not one topology predicate";
  }
  RegionPointCountFacts facts;
  facts.predicate = condition.call;
  auto const operands = plan.call_arguments(condition);
  facts.constant_left = plan.expressions()[operands[0]].constant;
  if (facts.constant_left == plan.expressions()[operands[1]].constant) {
    return "the predicate is not between a per-row and a constant operand";
  }
  facts.points = operands[facts.constant_left ? 1 : 0];
  facts.constant = operands[facts.constant_left ? 0 : 1];
  auto const point_families = declared_families(plan, facts.points);
  if (point_families != 0 && (point_families & CUGEO_GEOMETRY_CUDF_FAMILY_POINT) == 0) {
    return "the per-row operand is declared without Points";
  }
  if (declared_families(plan, facts.constant) == CUGEO_GEOMETRY_CUDF_FAMILY_POINT) {
    return "the constant operand is declared Point";
  }

  auto reduce = kNone;
  for (auto const& term : plan.demands(stage)) {
    if (term.kind == CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE) reduce = static_cast<std::size_t>(term.consumer);
  }
  if (reduce == kNone) return "no REDUCE term";
  auto const relations = plan.relations();
  for (std::size_t r = 0; r < relations.size(); ++r) {
    if (relations[r].op_index == reduce) facts.aggregate = r;
  }
  if (facts.aggregate == kNone) return "the REDUCE term names no relation";
  auto const& aggregate = relations[facts.aggregate];
  facts.aggregate_stage = aggregate.stage;
  if (aggregate.input != filter_relation) return "a PROJECT between the FILTER and its AGGREGATE";
  if (plan.stages()[aggregate.stage].implementation != CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE ||
      plan.stages()[aggregate.stage].first_relation != facts.aggregate) {
    return "the REDUCE consumer is not an AGGREGATE stage's first relation";
  }
  if (aggregate.item_count != 0) return "group keys";
  if (aggregate.aggregate_count == 0) return "no aggregate";
  // COUNT(x) counts every kept row only where x holds no NULL: a FIELD
  // declared NOT NULL by both the aggregate's argument record and the
  // field it reads (table import requires all-valid validity for a NOT NULL
  // column, and validation requires a nullable result of any call that can
  // yield NULL).
  auto const fields = plan.fields_of(filter_relation);
  auto const counts_rows = [&](AggregateSpec const& spec) {
    if (spec.kind == AggregateKind::kCountRows) return true;
    if (spec.kind != AggregateKind::kCountValid || spec.argument.nullable ||
        spec.expression >= plan.expressions().size()) {
      return false;
    }
    auto const& argument = plan.expressions()[spec.expression];
    return argument.kind == ExprKind::kField && argument.field_ordinal < fields.size() &&
           !fields[argument.field_ordinal].type.nullable;
  };
  for (std::size_t i = 0; i < aggregate.aggregate_count; ++i) {
    if (!counts_rows(plan.aggregates()[aggregate.first_aggregate + i])) {
      return "an aggregate other than COUNT(*) and COUNT of a NOT NULL field";
    }
  }
  return facts;
}

}
