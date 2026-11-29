// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// FILTER's region point count (docs/implementation/consumer-demand-adr.md,
// "Strategies"; admitted by stage_region_point_count_rule.hpp). Under its
// keyless AGGREGATE's REDUCE demand, a FILTER by one topology predicate
// between a per-row Point operand and a constant region counts the rows the
// predicate keeps without writing them, and delivers the count to that
// AGGREGATE:
//
// - Source and terminal step: cugeo-geometry-cuda's scalar-region count
//   (scalar_region_point_count.hpp), which evaluates the exact predicate for
//   every Point row against the one region row and reduces the TRUE results
//   on the device. A frame without rows, or a NULL constant, keeps no row:
//   the count is 0 and nothing is submitted.
// - Delivery: the frame's count, added to the AGGREGATE's host count total
//   (AggregateState::add_count), which enters its state as one partial
//   COUNT group at its finish: no frame adds a state row or device work.
// - A frame the strategy declines runs DEFAULT (the FILTER's rows), which the
//   AGGREGATE folds into the same state. It declines before any observable
//   effect: an input frame with deferred row errors; a per-row operand that
//   is not Point geometry (point_operand_or_decline); a constant that is not
//   a region geometry. A frame whose Points do not cover the operand's
//   geometry rows (a filtered, reordered or paged frame) counts a positional
//   gather of its Points.

#include "stage_plan/stage_region_point_count_rule.hpp"
#include "stage_plan/stage_values.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace cugeo::geometry::cudf::detail::stage {

class AggregateState;

class RegionPointCount final {
 public:
  RegionPointCount(std::size_t stage, RegionPointCountFacts facts);

  // One frame of the FILTER's input relation: true when its count is in
  // `aggregate`; false, with nothing observable done, when the frame is
  // DEFAULT's.
  [[nodiscard]] bool run(Env& env, Frame const& input, AggregateState& aggregate);

  // CUGEO_GEOMETRY_CUDF_QUERY_PROFILE: the stage's "region_point_count" record (frames,
  // those the strategy ran and those DEFAULT ran, and the rows counted).
  void profile() const noexcept;

 private:
  // The frame's count, or nullopt when the frame is DEFAULT's.
  [[nodiscard]] std::optional<std::uint64_t> count(Env& env, Frame const& input);

  std::size_t stage_;
  RegionPointCountFacts facts_;
  std::uint64_t frames_{};
  std::uint64_t counted_frames_{};
  std::uint64_t counted_rows_{};
  std::uint64_t kept_rows_{};
  double counted_ms_{};
};

}
