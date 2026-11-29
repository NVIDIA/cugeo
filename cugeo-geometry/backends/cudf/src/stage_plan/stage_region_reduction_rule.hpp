// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The admitting facts of SPATIAL_JOIN's region reduction (stage_strategy.hpp;
// docs/implementation/consumer-demand-adr.md, "Placement"): read from the
// join's records, its REDUCE term and the AGGREGATE that term names. Pure
// CPU, before any device work.

#include "stage_plan/stage_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// The accumulators cugeo-geometry-cuda's point-region reduction holds
// (CUGEO_GEOMETRY_CUDA_POINT_REGION_MAX_ACCUMULATORS; stage_region_reduction.cpp checks
// the two agree).
inline constexpr std::size_t kRegionReductionAccumulators = 8;

// How the reduction takes one SQL aggregate of the AGGREGATE.
struct ReducedAggregate final {
  enum class Kind : std::uint8_t {
    kCountRows,
    kCountValid,
    // SUM or AVG of an exact value: Int32, Int64, Duration (SUM), Decimal of
    // precision at most 18, as a Decimal64 sum at `scale`.
    kExact,
    // AVG of a microsecond Duration: its microsecond and whole-day sums.
    kAverageMicroseconds,
  };
  // How the argument column becomes the reduction's argument.
  enum class Argument : std::uint8_t {
    kNone,       // COUNT(*)
    kAsIs,       // COUNT(x) (validity only), AVG(Duration us), Decimal64
    kInt32,      // widened to Int64, then Decimal64 scale 0
    kInt64Bits,  // Int64 / Duration bits as Decimal64 scale 0
  };
  Kind kind{};
  Argument argument{};
  // The argument over the join relation (kNone for COUNT(*)).
  std::size_t expression{kNone};
  std::uint16_t precision{};
  std::uint16_t scale{};
};

struct RegionReductionFacts final {
  // The AGGREGATE relation the REDUCE term names (the first relation of its
  // stage) and that stage.
  std::size_t aggregate{kNone};
  std::size_t aggregate_stage{kNone};
  // The Point side is the join's left input (Relation::input).
  bool point_left{};
  // The predicate's Point and region operands (expressions over the join
  // relation).
  std::size_t point_operand{kNone};
  std::size_t region_operand{kNone};
  // cugeo-geometry-cuda's operation with the Point first (spatial_operation():
  // Intersects, Touches, DWithin, Within or CoveredBy).
  std::uint32_t operation{};
  std::size_t radius{kNone};  // DWithin: the FLOAT64 literal
  // One per SQL aggregate, in order. An AGGREGATE of keys only reduces one
  // COUNT(*) whose state it drops (`dropped_count`).
  std::vector<ReducedAggregate> aggregates;
  bool dropped_count{};
};

// The facts of SPATIAL_JOIN stage `stage`, or the reason the region
// reduction declines it: SEMI and ANTI joins, a residual conjunct, a LEFT
// join preserving the Point side, a predicate with no Point-first reduction,
// a Point input over another join's PAIRS, no REDUCE term, a PROJECT between
// the join and the AGGREGATE, keys reading the Point side, arguments
// reading the region side, an aggregate outside COUNT(*), COUNT(x), and SUM
// and AVG of exact values, or more accumulators than the reduction holds.
[[nodiscard]] std::variant<RegionReductionFacts, char const*> region_reduction_facts(
    StagePlan const& plan, std::size_t stage);

}
