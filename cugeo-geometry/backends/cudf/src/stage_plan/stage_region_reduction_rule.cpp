// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the region reduction's admitting facts (stage_region_reduction_rule.hpp).

#include "stage_plan/stage_region_reduction_rule.hpp"

#include "stage_plan/stage_region_shape.hpp"

#include <optional>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// The predicate with the Point as its first operand, or none: a Point never
// contains or covers a region, so Contains and Covers reduce only with the
// region first.
std::optional<Call> point_first(Call call, bool point_first_operand) noexcept {
  switch (call) {
    case Call::kIntersects:
    case Call::kTouches:
    case Call::kDWithin:
      return call;
    case Call::kWithin:
      return point_first_operand ? std::optional<Call>{Call::kWithin} : std::nullopt;
    case Call::kContains:
      return point_first_operand ? std::nullopt : std::optional<Call>{Call::kWithin};
    case Call::kCoveredBy:
      return point_first_operand ? std::optional<Call>{Call::kCoveredBy} : std::nullopt;
    case Call::kCovers:
      return point_first_operand ? std::nullopt : std::optional<Call>{Call::kCoveredBy};
    default:
      return std::nullopt;
  }
}

// The reduction's form of SQL aggregate `spec`, or none.
std::optional<ReducedAggregate> reduced(AggregateSpec const& spec) {
  using Kind = ReducedAggregate::Kind;
  using Argument = ReducedAggregate::Argument;
  switch (spec.kind) {
    case AggregateKind::kCountRows:
      return ReducedAggregate{Kind::kCountRows, Argument::kNone, kNone};
    case AggregateKind::kCountValid:
      return ReducedAggregate{Kind::kCountValid, Argument::kAsIs, spec.expression};
    case AggregateKind::kSum:
    case AggregateKind::kAverage:
      break;
    default:
      return std::nullopt;
  }
  auto const exact = [&](Argument argument, std::int32_t precision, std::int32_t scale) {
    return ReducedAggregate{Kind::kExact, argument, spec.expression,
                            static_cast<std::uint16_t>(precision),
                            static_cast<std::uint16_t>(scale)};
  };
  auto const& type = spec.argument;
  switch (type.logical) {
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32: return exact(Argument::kInt32, 18, 0);
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64: return exact(Argument::kInt64Bits, 18, 0);
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      if (type.precision < 1 || type.precision > 18 || type.scale < 0 ||
          type.scale > type.precision) {
        return std::nullopt;
      }
      return exact(Argument::kAsIs, type.precision, type.scale);
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      if (spec.kind == AggregateKind::kSum) return exact(Argument::kInt64Bits, 18, 0);
      // The reduction's whole-day sum is in microseconds.
      if (type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) return std::nullopt;
      return ReducedAggregate{Kind::kAverageMicroseconds, Argument::kAsIs, spec.expression};
    default:
      // Float64 and NUMERIC sums are not the reduction's integer sums.
      return std::nullopt;
  }
}

}

std::variant<RegionReductionFacts, char const*> region_reduction_facts(StagePlan const& plan,
                                                                       std::size_t stage) {
  auto const& shape = plan.spatial_join(stage);
  if (shape.semi_join || shape.anti_join) return "a SEMI or ANTI join emits rows, not pairs";
  if (!shape.residuals.empty()) return "a residual conjunct in the ON condition";
  auto reduce = kNone;
  for (auto const& term : plan.demands(stage)) {
    if (term.kind == CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE) reduce = static_cast<std::size_t>(term.consumer);
  }
  if (reduce == kNone) return "no REDUCE term";
  RegionReductionFacts facts;
  auto const relations = plan.relations();
  for (std::size_t r = 0; r < relations.size(); ++r) {
    if (relations[r].op_index == reduce) facts.aggregate = r;
  }
  if (facts.aggregate == kNone) return "the REDUCE term names no relation";
  auto const& aggregate = relations[facts.aggregate];
  facts.aggregate_stage = aggregate.stage;
  if (aggregate.input != shape.join) return "a PROJECT between the join and its AGGREGATE";
  if (plan.stages()[aggregate.stage].implementation != CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE ||
      plan.stages()[aggregate.stage].first_relation != facts.aggregate) {
    return "the REDUCE consumer is not an AGGREGATE stage's first relation";
  }

  // The join input an expression's fields read: 1 = left, 2 = right, 3 =
  // both, 0 = none.
  auto const sides = [&](std::size_t expression) {
    int read = 0;
    for (auto const ordinal : field_leaves(plan, expression)) {
      read |= ordinal < shape.left_fields ? 1 : 2;
    }
    return read;
  };
  int key_sides = 0;
  for (std::size_t i = 0; i < aggregate.item_count; ++i) {
    key_sides |= sides(plan.items()[aggregate.first_item + i]);
  }
  int argument_sides = 0;
  for (std::size_t i = 0; i < aggregate.aggregate_count; ++i) {
    auto const& spec = plan.aggregates()[aggregate.first_aggregate + i];
    if (spec.expression != kNone) argument_sides |= sides(spec.expression);
  }
  // The region input is the one the keys read; else the other side of the
  // one the arguments read; else a LEFT join's preserved input; else the
  // input whose operand is declared region-family while the other is
  // declared Point-only. Each run still checks the families it observes (a
  // run whose families do not match is DEFAULT's).
  int region_side = 0;
  if (key_sides == 3) return "the group keys read the Point input";
  if (key_sides != 0) {
    region_side = key_sides;
  } else if (argument_sides == 1 || argument_sides == 2) {
    region_side = 3 - argument_sides;
  } else if (argument_sides == 0 && shape.left_join) {
    region_side = 1;
  } else if (argument_sides == 0) {
    auto const operand_side = [&](int i) { return shape.operand_reads_left[i] ? 1 : 2; };
    std::uint32_t const families[2]{declared_families(plan, shape.operands[0]),
                                    declared_families(plan, shape.operands[1])};
    for (int point = 0; point < 2; ++point) {
      auto const other = families[1 - point];
      if (families[point] == CUGEO_GEOMETRY_CUDF_FAMILY_POINT && other != 0 &&
          (other & CUGEO_GEOMETRY_CUDF_FAMILY_POINT) == 0 && operand_side(0) != operand_side(1)) {
        region_side = operand_side(1 - point);
      }
    }
  }
  if (region_side == 0) return "no key, argument or declared family decides the region input";
  if ((argument_sides & region_side) != 0) return "an aggregate argument reads the region input";
  facts.point_left = region_side == 2;
  if (shape.left_join && facts.point_left) return "a LEFT join preserving the Point input";
  auto const point_index = shape.operand_reads_left[0] == facts.point_left ? 0 : 1;
  auto const operation = point_first(shape.predicate, point_index == 0);
  if (!operation.has_value()) return "the predicate has no Point-first reduction";
  facts.point_operand = shape.operands[point_index];
  facts.region_operand = shape.operands[1 - point_index];
  auto const point_families = declared_families(plan, facts.point_operand);
  auto const region_families = declared_families(plan, facts.region_operand);
  if ((point_families & CUGEO_GEOMETRY_CUDF_FAMILY_POINT) == 0 && point_families != 0) {
    return "the Point operand is declared without Points";
  }
  if (region_families == CUGEO_GEOMETRY_CUDF_FAMILY_POINT) return "the region operand is declared Point";
  facts.operation = spatial_operation(*operation);
  facts.radius = shape.radius;
  auto const& join = relations[shape.join];
  if (over_pairs(plan, facts.point_left ? join.input : join.right)) {
    return "the Point input is another join's PAIRS";
  }

  if (aggregate.aggregate_count == 0) {
    facts.aggregates.push_back({ReducedAggregate::Kind::kCountRows});
    facts.dropped_count = true;
  }
  for (std::size_t i = 0; i < aggregate.aggregate_count; ++i) {
    auto const form = reduced(plan.aggregates()[aggregate.first_aggregate + i]);
    if (!form.has_value()) {
      return "an aggregate outside COUNT(*), COUNT(x), and SUM and AVG of exact values";
    }
    facts.aggregates.push_back(*form);
  }
  // One accumulator per aggregate, two for an AVG(Duration), and a COUNT(*)
  // that marks the matched region rows unless the aggregates hold one.
  std::size_t accumulators = 1;
  auto counts_rows = false;
  for (auto const& form : facts.aggregates) {
    accumulators += form.kind == ReducedAggregate::Kind::kAverageMicroseconds ? 2 : 1;
    counts_rows = counts_rows || form.kind == ReducedAggregate::Kind::kCountRows;
  }
  if (counts_rows) --accumulators;
  if (accumulators > kRegionReductionAccumulators) {
    return "more accumulators than the reduction holds";
  }
  return facts;
}

}
