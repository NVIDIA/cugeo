// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the stage strategy rule table (stage_strategy.hpp).

#include "stage_plan/stage_strategy.hpp"

#include "stage_plan/stage_hull_members_rule.hpp"
#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_region_point_count_rule.hpp"
#include "stage_plan/stage_knn_group_bound_rule.hpp"
#include "stage_plan/stage_region_reduction_rule.hpp"

#include <algorithm>
#include <span>
#include <variant>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// A row: a strategy and its admitting facts, which return nullptr when they
// hold for the stage and the reason otherwise. DEFAULT admits every stage.
struct Row final {
  Strategy strategy;
  char const* (*declines)(StagePlan const& plan, std::size_t stage);
};

char const* region_reduction_declines(StagePlan const& plan, std::size_t stage) {
  auto const facts = region_reduction_facts(plan, stage);
  auto const* reason = std::get_if<char const*>(&facts);
  return reason == nullptr ? nullptr : *reason;
}

char const* region_point_count_declines(StagePlan const& plan, std::size_t stage) {
  auto const facts = region_point_count_facts(plan, stage);
  auto const* reason = std::get_if<char const*>(&facts);
  return reason == nullptr ? nullptr : *reason;
}

char const* knn_group_bound_declines(StagePlan const& plan, std::size_t stage) {
  auto const facts = knn_group_bound_facts(plan, stage);
  auto const* reason = std::get_if<char const*>(&facts);
  return reason == nullptr ? nullptr : *reason;
}

std::size_t consumers(StagePlan const& plan, std::size_t relation) {
  return static_cast<std::size_t>(
      std::count_if(plan.relations().begin(), plan.relations().end(), [&](Relation const& r) {
        return r.input == relation || r.right == relation;
      }));
}

// The kOrdinalRanks WINDOW relation whose rank field `ordinal` of `relation`
// carries, through PROJECT items that forward a field and, when `ordered`,
// FILTERs and kPositionalRankJoin joins (which keep the rank order but not
// the positions); each relation passed has one consumer and a stage that is
// not materialized. kNone otherwise.
std::size_t ordinal_rank(StagePlan const& plan, std::size_t relation, std::size_t ordinal,
                         bool ordered) {
  while (true) {
    auto const& r = plan.relations()[relation];
    if (consumers(plan, relation) != 1 || plan.stages()[r.stage].materialized) return kNone;
    switch (r.kind) {
      case RelKind::kProject: {
        auto const& item = plan.expressions()[plan.items()[r.first_item + ordinal]];
        if (item.kind != ExprKind::kField || item.relation != r.input) return kNone;
        relation = item.relation;
        ordinal = item.field_ordinal;
        break;
      }
      case RelKind::kFilter:
        if (!ordered) return kNone;
        relation = r.input;
        break;
      case RelKind::kJoin: {
        if (!ordered || plan.strategy(r.stage).strategy != Strategy::kPositionalRankJoin) {
          return kNone;
        }
        auto const left_fields = plan.relations()[r.input].field_count;
        relation = ordinal < left_fields ? r.input : r.right;
        if (ordinal >= left_fields) ordinal -= left_fields;
        break;
      }
      case RelKind::kWindow:
        return ordinal >= plan.relations()[r.input].field_count &&
                       plan.strategy(r.stage).strategy == Strategy::kOrdinalRanks
                   ? relation
                   : kNone;
      default:
        return kNone;
    }
  }
}

char const* ordinal_ranks(StagePlan const& plan, std::size_t stage) {
  auto const& window = plan.relations()[plan.stages()[stage].output()];
  if (window.item_count != 0) return "PARTITION BY";
  auto const functions = plan.windows().subspan(window.first_window, window.window_count);
  if (std::any_of(functions.begin(), functions.end(),
                  [](WindowSpec const& f) { return f.kind != WindowKind::kRowNumber; })) {
    return "a function other than ROW_NUMBER";
  }
  return nullptr;
}

char const* positional_rank_join(StagePlan const& plan, std::size_t stage) {
  auto const& region = plan.equi_join(stage);
  auto const& join = plan.relations()[region.join];
  if (region.preserves_left() || join.right_constant) return "not an INNER join";
  if (region.left_keys.size() != 1 || !region.residuals.empty()) {
    return "not exactly one key pair";
  }
  // Each key is a field of the join relation: left fields, then right.
  auto const side_rank = [&](std::size_t expression, bool left) {
    auto const& key = plan.expressions()[expression];
    if (key.kind != ExprKind::kField || key.relation != region.join ||
        (key.field_ordinal < region.left_fields) != left) {
      return kNone;
    }
    return left ? ordinal_rank(plan, join.input, key.field_ordinal, false)
                : ordinal_rank(plan, join.right, key.field_ordinal - region.left_fields, false);
  };
  if (side_rank(region.left_keys[0], true) == kNone) return "the left key is not an ordinal rank";
  if (side_rank(region.right_keys[0], false) == kNone) {
    return "the right key is not an ordinal rank";
  }
  return nullptr;
}

char const* presorted(StagePlan const& plan, std::size_t stage) {
  auto const& sort = plan.relations()[plan.stages()[stage].output()];
  auto const& key = plan.sort_keys()[sort.first_item];
  if (key.descending) return "the first key is descending";
  auto const& value = plan.expressions()[key.expression];
  if (value.kind != ExprKind::kField || value.relation != sort.input ||
      ordinal_rank(plan, sort.input, value.field_ordinal, true) == kNone) {
    return "the first key is not an ordinal rank its input is in order of";
  }
  return nullptr;
}

char const* hull_members_declines(StagePlan const& plan, std::size_t stage) {
  return hull_member_collects(plan, stage).declined;
}

constexpr Row kDefaultOnly[] = {{Strategy::kDefault, nullptr}};
constexpr Row kAggregate[] = {{Strategy::kHullMembers, hull_members_declines},
                              {Strategy::kDefault, nullptr}};
constexpr Row kKnnJoin[] = {{Strategy::kKnnGroupBound, knn_group_bound_declines},
                            {Strategy::kDefault, nullptr}};
constexpr Row kWindow[] = {{Strategy::kOrdinalRanks, ordinal_ranks},
                           {Strategy::kDefault, nullptr}};
constexpr Row kEquiJoin[] = {{Strategy::kPositionalRankJoin, positional_rank_join},
                             {Strategy::kDefault, nullptr}};
constexpr Row kSort[] = {{Strategy::kPresorted, presorted}, {Strategy::kDefault, nullptr}};

bool region_decode(StagePlan const& plan, std::size_t operand) {
  return plan.decode_family(operand) == CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION;
}

bool point_decode(StagePlan const& plan, std::size_t operand) {
  return plan.decode_family(operand) == CUGEO_GEOMETRY_CUDF_FAMILY_POINT || plan.points_only(operand);
}

char const* keyed_self_pairs(StagePlan const& plan, std::size_t stage) {
  auto const& join = plan.spatial_join(stage);
  if (!join.keyed.has_value()) return join.keyed_decline.c_str();
  if (!region_decode(plan, join.operands[0]) || !region_decode(plan, join.operands[1])) {
    return "an operand is not planned as a region-layout decode";
  }
  return nullptr;
}

char const* point_equality(StagePlan const& plan, std::size_t stage) {
  auto const& join = plan.spatial_join(stage);
  if (!join.point_equality) {
    return "not an INNER join over Intersects, Contains, Within, Covers or CoveredBy";
  }
  if (!point_decode(plan, join.operands[0]) || !point_decode(plan, join.operands[1])) {
    return "an operand is not planned as a Point decode or a Point-only expression";
  }
  return nullptr;
}

constexpr Row kSpatialJoin[] = {{Strategy::kKeyedSelfPairs, keyed_self_pairs},
                                {Strategy::kPointEquality, point_equality},
                                {Strategy::kRegionReduction, region_reduction_declines},
                                {Strategy::kDefault, nullptr}};

char const* point_metric_scan_declines(StagePlan const& plan, std::size_t stage) {
  auto const& value = plan.stages()[stage];
  auto const relations = plan.relations().subspan(value.first_relation, value.relation_count);
  return std::any_of(relations.begin(), relations.end(),
                     [](Relation const& relation) { return relation.distance_conjunct != kNone; })
             ? nullptr
             : "no VALUE term binds a later ST_Distance to a top-level ST_DWithin conjunct";
}

constexpr Row kFilter[] = {{Strategy::kPointMetricScan, point_metric_scan_declines},
                           {Strategy::kRegionPointCount, region_point_count_declines},
                           {Strategy::kDefault, nullptr}};

// Each operator's rows, in order, by stage implementation.
std::span<Row const> rows(std::uint64_t implementation) noexcept {
  switch (implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN: return kSpatialJoin;
    case CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE: return kAggregate;
    case CUGEO_GEOMETRY_CUDF_IMPL_FILTER: return kFilter;
    case CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN: return kKnnJoin;
    case CUGEO_GEOMETRY_CUDF_IMPL_WINDOW: return kWindow;
    case CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN: return kEquiJoin;
    case CUGEO_GEOMETRY_CUDF_IMPL_SORT: return kSort;
    default: return kDefaultOnly;
  }
}

}

char const* strategy_name(Strategy strategy) noexcept {
  switch (strategy) {
    case Strategy::kDefault: return "DEFAULT";
    case Strategy::kKeyedSelfPairs: return "KEYED_SELF_PAIRS";
    case Strategy::kPointEquality: return "POINT_EQUALITY";
    case Strategy::kHullMembers: return "HULL_MEMBERS";
    case Strategy::kRegionReduction: return "REGION_REDUCTION";
    case Strategy::kRegionPointCount: return "REGION_POINT_COUNT";
    case Strategy::kKnnGroupBound: return "KNN_GROUP_BOUND";
    case Strategy::kOrdinalRanks: return "ORDINAL_RANKS";
    case Strategy::kPositionalRankJoin: return "POSITIONAL_RANK_JOIN";
    case Strategy::kPresorted: return "PRESORTED";
    case Strategy::kPointMetricScan: return "POINT_METRIC_SCAN";
  }
  return "unknown";
}

bool delivers_partial_groups(Strategy strategy) noexcept {
  return strategy == Strategy::kRegionReduction || strategy == Strategy::kRegionPointCount;
}

bool reads_demand(Strategy strategy) noexcept {
  return strategy == Strategy::kRegionReduction || strategy == Strategy::kHullMembers ||
         strategy == Strategy::kKnnGroupBound || strategy == Strategy::kPointMetricScan ||
         strategy == Strategy::kRegionPointCount;
}

StageStrategy choose_strategy(StagePlan const& plan, std::size_t stage, StrategyChoice choice) {
  StageStrategy chosen;
  for (auto const& row : rows(plan.stages()[stage].implementation)) {
    auto const* const reason = row.declines == nullptr               ? nullptr
                               : choice == StrategyChoice::kDefault ? "DEFAULT is forced"
                                                                    : row.declines(plan, stage);
    if (reason == nullptr) {
      chosen.strategy = row.strategy;
      return chosen;
    }
    chosen.declined.push_back({row.strategy, reason});
  }
  return chosen;
}

}
