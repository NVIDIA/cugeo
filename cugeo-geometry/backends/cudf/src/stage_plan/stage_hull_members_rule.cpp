// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the admitting facts of AGGREGATE's hull-members strategy
// (stage_hull_members_rule.hpp). Pure CPU.

#include "stage_plan/stage_hull_members_rule.hpp"

#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_region_shape.hpp"

#include <algorithm>

namespace cugeo::geometry::cudf::detail::stage {

HullMemberCollects hull_member_collects(StagePlan const& plan, std::size_t stage) {
  HullMemberCollects result;
  auto const& aggregate = plan.relations()[plan.stages()[stage].output()];
  result.reduced.assign(aggregate.aggregate_count, false);
  std::vector<std::uint64_t> consumers;
  for (auto const& term : plan.demands(stage)) {
    if (term.kind == CUGEO_GEOMETRY_CUDF_DEMAND_VALUE && term.producer == aggregate.op_index) {
      consumers.push_back(term.consumer);
    }
  }
  result.declined = "no CollectGeometry aggregate";
  for (std::size_t i = 0; i < aggregate.aggregate_count; ++i) {
    auto const& spec = plan.aggregates()[aggregate.first_aggregate + i];
    if (spec.kind != AggregateKind::kCollect) continue;
    auto const families = declared_families(plan, spec.expression);
    if (!spec.collect_hull || spec.hull_reads.empty()) {
      result.declined = "a read of the collection is not an ST_ConvexHull of it";
    } else if (!std::all_of(spec.hull_reads.begin(), spec.hull_reads.end(), [&](auto read) {
                 return std::find(consumers.begin(), consumers.end(), read) != consumers.end();
               })) {
      result.declined = "an ST_ConvexHull of the collection is not a VALUE consumer";
    } else if (families != 0 && (families & CUGEO_GEOMETRY_CUDF_FAMILY_POINT) == 0) {
      result.declined = "the members are declared without Point";
    } else {
      result.reduced[i] = true;
    }
  }
  if (std::find(result.reduced.begin(), result.reduced.end(), true) != result.reduced.end()) {
    result.declined = nullptr;
  }
  return result;
}

}
