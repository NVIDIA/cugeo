// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// AGGREGATE's hull-members strategy: its admitting facts
// (docs/implementation/consumer-demand-adr.md, "Placement"). Pure CPU.

#include <cstddef>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

class StagePlan;

struct HullMemberCollects final {
  // Per aggregate of the stage's Aggregate relation: a CollectGeometry whose
  // members the strategy reduces to its group's hull candidates. Every read
  // of its output is an ST_ConvexHull of it that is the consumer of a VALUE
  // term of the stage naming the Aggregate, and its members are not
  // declared without Point; an undeclared member family is checked per
  // member batch at run time.
  std::vector<bool> reduced;
  // nullptr when `reduced` names an aggregate; why not otherwise.
  char const* declined{};
};

// The CollectGeometry aggregates of CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE stage `stage` that
// the strategy reduces.
[[nodiscard]] HullMemberCollects hull_member_collects(StagePlan const& plan, std::size_t stage);

}
