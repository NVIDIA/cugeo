// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The admitting facts of FILTER's region point count (stage_strategy.hpp;
// docs/implementation/consumer-demand-adr.md, "Placement"): read from the
// FILTER's condition, its REDUCE term and the AGGREGATE that term names.
// Pure CPU, before any device work.

#include "stage_plan/stage_plan.hpp"

#include <cstddef>
#include <variant>

namespace cugeo::geometry::cudf::detail::stage {

struct RegionPointCountFacts final {
  // The AGGREGATE relation the REDUCE term names (the first relation of its
  // stage, reading the FILTER directly) and that stage.
  std::size_t aggregate{kNone};
  std::size_t aggregate_stage{kNone};
  // The condition's topology predicate and its per-row and constant
  // operands (expressions over the FILTER's input relation).
  Call predicate{};
  std::size_t points{kNone};
  std::size_t constant{kNone};
  // SQL orientation: the constant is the first operand.
  bool constant_left{};
};

// The facts of FILTER stage `stage`, or the reason the region point count
// declines it: a condition other than one topology predicate between a
// per-row and a constant operand (residual conjuncts included), a per-row
// operand declared without Points, a constant declared Point, no REDUCE
// term, a consumer other than an AGGREGATE stage reading the FILTER
// directly, group keys, or an aggregate other than COUNT(*) and COUNT of a
// field the FILTER's input declares NOT NULL.
[[nodiscard]] std::variant<RegionPointCountFacts, char const*> region_point_count_facts(
    StagePlan const& plan, std::size_t stage);

}
