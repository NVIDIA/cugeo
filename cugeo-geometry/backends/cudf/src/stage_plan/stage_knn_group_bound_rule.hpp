// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The admitting facts of KNN_JOIN's group bound (stage_strategy.hpp;
// docs/implementation/consumer-demand-adr.md, "Placement"): read from the
// join's records, its REDUCE, BOUND and VALUE terms and the AGGREGATE and
// TOP_K those terms name. Pure CPU, before any device work.

#include "stage_plan/stage_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

struct KnnGroupBoundFacts final {
  KnnJoinRegion knn;
  // The AGGREGATE relation the REDUCE term names (its stage's first
  // relation) and that stage.
  std::size_t aggregate{kNone};
  std::size_t aggregate_stage{kNone};
  // The PROJECT relations between the join and the AGGREGATE, and between
  // the AGGREGATE and the TOP_K, in data order.
  std::vector<std::size_t> pre_projects;
  std::vector<std::size_t> post_projects;
  // The TOP_K relation the BOUND term names, and its limit.
  std::size_t top_k{kNone};
  std::uint64_t limit{};
  // The one aggregate: kAverage, kMax or kMin of the join's distance; for
  // kAverage its rounding contract, which the kernel follows as the generic
  // AggregateState does, so the kernel's and DEFAULT's values agree bitwise.
  AggregateKind aggregate_kind{AggregateKind::kAverage};
  bool ordered_average{};
  // The aggregate's TopK direction; per TopK tie key (in TopK order), its
  // group key index, its query (left) input field ordinal, and its order.
  bool average_descending{};
  std::vector<std::size_t> tie_group_keys;
  std::vector<std::size_t> tie_query_fields;
  std::vector<SortKey> tie_orders;
  // Per field of the TOP_K's input, the kernel result column it takes
  // (0..keys-1 the tie keys in TopK order, keys the aggregate).
  std::vector<std::size_t> output_columns;
};

// The facts of KNN_JOIN stage `stage`, or the reason the group bound
// declines it: a missing REDUCE or BOUND term, an all-minimum selection,
// NULL and EMPTY operands ranked last, an input over another join's PAIRS,
// a relation other than PROJECT between the join, the AGGREGATE and the
// TOP_K, an aggregate list other than one AVG, MAX or MIN of a Float64 that
// is the join's VALUE-bound distance, a group key that is no query input
// field of a type the kernel groups and orders as AGGREGATE and TOP_K do,
// TopK keys other than the aggregate then every group key once, a TOP_K
// input field other than the aggregate or a group key, a query operand
// declared without Points, or a target operand declared without Polygons
// or MultiPolygons. Families an operand may hold beyond those are decided
// per frame (knn_group_bound_fast).
[[nodiscard]] std::variant<KnnGroupBoundFacts, char const*> knn_group_bound_facts(
    StagePlan const& plan, std::size_t stage);

}
