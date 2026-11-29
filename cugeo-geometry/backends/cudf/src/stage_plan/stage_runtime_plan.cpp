// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_roles.hpp"

#include "api_boundary.hpp"

#include <vector>

namespace cugeo::geometry::cudf::detail::stage::runtime_internal {

// The single relational op of a generic stage.
Relation const& stage_relation(StagePlan const& plan, std::size_t stage) {
  auto const& value = plan.stages()[stage];
  if (value.relation_count != 1) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "generic stage region");
  }
  return plan.relations()[value.first_relation];
}

// LIMIT 0 (a TOP_K or LIMIT keeping no row) never pulls
// its input, like PostgreSQL's Limit: nothing below it is evaluated, so an
// expression that would raise on some input row does not raise (stage oracle
// metric_raise_limit0). The stage yields a zero-row relation of its shape.
bool never_pulls(StagePlan const& plan, std::size_t stage) {
  auto const& value = plan.stages()[stage];
  switch (value.implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_TOP_K:
    case CUGEO_GEOMETRY_CUDF_IMPL_LIMIT:
      return plan.relations()[value.first_relation].limit == 0;
    default:
      return false;
  }
}

// Union of consumer demand from root (RESULT when kNone). LIMIT 0 pulls no
// inputs; blocked identifies attachments whose bodies are unpulled.
// Unpulled resident stages are not computed, and unpulled streamed breakers
// neither accumulate nor finalize their pipelined inputs.
void pulled_stages(StagePlan const& plan, std::vector<bool>& pulled,
                   std::function<bool(std::size_t)> const& blocked, std::size_t root,
                   std::function<bool(std::size_t)> const& qualified) {
  auto const stages = plan.stages();
  pulled.assign(stages.size(), false);
  if (stages.empty()) return;
  pulled[root == kNone ? stages.size() - 1 : root] = true;
  for (std::size_t s = stages.size(); s-- > 0;) {
    if (!pulled[s] || never_pulls(plan, s)) continue;
    if (qualified && !qualified(s)) continue;
    auto guarded = scalar_attachment(plan, s);
    if (!guarded) guarded = guarded_input(plan, s);
    auto const skip = blocked && guarded && blocked(s);
    for (auto const input : stages[s].inputs) {
      if (!skip || input != guarded->second) pulled[input] = true;
    }
  }
}

}
