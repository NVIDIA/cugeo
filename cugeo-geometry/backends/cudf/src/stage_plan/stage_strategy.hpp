// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The stage strategy rule table: native admission's one choice of how each
// stage runs, from its demand terms, CPU-available data facts and device
// properties (docs/implementation/consumer-demand-adr.md, "Strategies").
// A strategy returns exactly what the stage's DEFAULT returns to its
// consumer; it never refuses. Pure CPU, before any device work.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

class StagePlan;

enum class Strategy : std::uint8_t {
  // The operator's generic implementation: the last row of every list.
  kDefault,
  // SPATIAL_JOIN: one key-grouped region index emits each pair once, in key
  // order (SpatialJoinRegion::keyed), both operands planned as region-layout
  // decodes. A frame whose operands are not both region rows, or whose
  // inputs are not resident, runs DEFAULT.
  kKeyedSelfPairs,
  // SPATIAL_JOIN: equal Point coordinates paired by sorted equal ranges
  // (SpatialJoinRegion::point_equality), both operands planned as Point
  // decodes or Point-only expressions. A frame whose operands are not both
  // Point rows runs DEFAULT.
  kPointEquality,
  // AGGREGATE under VALUE: each group keeps only the Point members its
  // collection's ST_ConvexHull depends on (stage_hull_members_rule.hpp).
  kHullMembers,
  // WINDOW of ROW_NUMBER functions without PARTITION BY: each rank is 1 +
  // the row's position in the output order, which is the input's when the
  // input is in row-identity order and has no ORDER BY, and the sorted order
  // otherwise. No ranking pass; a rank column is written only when an
  // evaluated expression reads it (StagePlan::field_live).
  kOrdinalRanks,
  // INNER EQUI_JOIN whose one key pair, without residuals, is two
  // kOrdinalRanks ranks reached through forwarding PROJECT items: pairs
  // position i of each input with position i, min(left rows, right rows)
  // pairs in rank order, without evaluating its condition or building a
  // hash table.
  kPositionalRankJoin,
  // SORT whose first key is an ascending kOrdinalRanks rank its input is in
  // order of: through forwarding PROJECT items, FILTERs and
  // kPositionalRankJoin joins. Ranks are unique, so the input is the sorted
  // output; no key is evaluated.
  kPresorted,
  // FILTER: its top-level ST_DWithin conjunct's point metric scan publishes
  // each kept row's distance (Frame::distance) to the later ST_Distance of
  // the same operands a VALUE term binds (Relation::distance_conjunct). A
  // frame whose scan does not run publishes none, and the ST_Distance
  // evaluates.
  kPointMetricScan,
  // SPATIAL_JOIN under REDUCE: the point-region reduction delivering partial
  // groups to the AGGREGATE (stage_region_reduction.hpp).
  kRegionReduction,
  // FILTER under REDUCE: the count of the rows a constant region's topology
  // predicate keeps, delivered to the keyless AGGREGATE as one partial
  // COUNT group (stage_region_point_count.hpp).
  kRegionPointCount,
  // KNN_JOIN under REDUCE and BOUND: the branch-and-bound over the groups
  // of a fixed-k nearest search, delivering the pairs of the groups the
  // TOP_K can keep (stage_knn_group_bound.hpp).
  kKnnGroupBound,
};

// The strategy's name in diagnostics, the CPU bridge and the query profile.
[[nodiscard]] char const* strategy_name(Strategy strategy) noexcept;
// Whether the strategy reads demand terms: the forced-generic route, which
// plans none, never runs it, and the forced-generic differential grades it
// against DEFAULT.
[[nodiscard]] bool reads_demand(Strategy strategy) noexcept;
// Whether the strategy delivers partial groups to its consumer AGGREGATE in
// place of the stage's rows (an owner call, which ends a fused chain).
[[nodiscard]] bool delivers_partial_groups(Strategy strategy) noexcept;

// A row that declined a stage, and why.
struct DeclinedRow final {
  Strategy strategy{};
  char const* reason{};
};

struct StageStrategy final {
  Strategy strategy{Strategy::kDefault};
  // Every row before the chosen one, in table order.
  std::vector<DeclinedRow> declined;
};

// How strategies are chosen: by the rule table, or DEFAULT for every stage,
// so the forced-generic differential grades each strategy against DEFAULT on
// the same program (the runtime takes kDefault from CUGEO_GEOMETRY_CUDF_STRATEGIES=default).
enum class StrategyChoice : std::uint8_t { kRuleTable, kDefault };

// The first row of `stage`'s operator whose admitting facts hold, or under
// kDefault the last row, every earlier row declining. Reads the stage's
// records, its demand terms and the records they name, and the strategies of
// earlier stages its inputs reach.
[[nodiscard]] StageStrategy choose_strategy(StagePlan const& plan, std::size_t stage,
                                           StrategyChoice choice);

}
