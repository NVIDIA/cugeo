// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns FILTER's region point count (stage_region_point_count.hpp).

#include "stage_plan/stage_region_point_count.hpp"

#include "scalar_region_point_count.hpp"
#include "stage_plan/stage_aggregate.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

bool profile_enabled() noexcept {
  auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// Test injection: frames [first, first + count) (1-based) are DEFAULT's.
bool injected_decline() noexcept {
  auto* hooks = stage_runtime_test_hooks();
  if (hooks == nullptr || hooks->region_point_count_decline_count == 0) return false;
  auto const attempt = ++hooks->region_point_count_attempts;
  return attempt >= hooks->region_point_count_decline_first &&
         attempt < hooks->region_point_count_decline_first + hooks->region_point_count_decline_count;
}

}

RegionPointCount::RegionPointCount(std::size_t stage, RegionPointCountFacts facts)
    : stage_(stage), facts_(facts) {}

std::optional<std::uint64_t> RegionPointCount::count(Env& env, Frame const& input) {
  if (has_deferred_errors(input) || injected_decline()) return std::nullopt;
  auto const points = evaluate(env, facts_.points, input);
  auto const constant = evaluate(env, facts_.constant, input);
  if (points.kind != Column::Kind::kGeometry || constant.kind != Column::Kind::kGeometry ||
      points.geometry.constant || points.geometry.unavailable || !constant.geometry.constant ||
      constant.geometry.unavailable) {
    return std::nullopt;
  }
  // No row, or a NULL constant: no row is kept and nothing is submitted.
  if (input.rows == 0 || constant.geometry.null_constant) {
    return 0;
  }
  if (points.geometry.handle == nullptr || constant.geometry.handle == nullptr ||
      !region_family(constant.geometry)) {
    return std::nullopt;
  }
  auto operand = point_operand_or_decline(env, points.geometry, input);
  if (!operand.has_value()) return std::nullopt;
  auto const& geometry = *operand;

  // The Point domain: the operand's geometry when frame row i is its row i,
  // else the frame's Points gathered by position (rows copied exactly,
  // repeats kept).
  cugeo_geometry_cuda_geometry* point_handle = geometry.handle;
  auto point_rows = geometry.rows;
  std::optional<PositionalGeometry> compacted;
  if (!geometry.positional && !covers_geometry(input, geometry)) {
    compacted = gather_positional(env, input, geometry);
    point_handle = compacted->geometry.get();
    point_rows = static_cast<std::uint64_t>(input.rows);
  }
  ScalarRegionPointCountRequest request;
  request.spatial_context = env.spatial;
  request.points = point_handle;
  request.regions = constant.geometry.handle;
  request.point_rows = point_rows;
  request.region_rows = constant.geometry.rows;
  request.region_row = constant.geometry.constant_row;
  request.operation = spatial_operation(facts_.predicate);
  request.operand_order =
      facts_.constant_left ? CUGEO_GEOMETRY_CUDA_REGION_POINT : CUGEO_GEOMETRY_CUDA_POINT_REGION;
  env.spatial_call("count region points");
  auto const result = execute_scalar_region_point_count(request);
  counted_rows_ += point_rows;
  kept_rows_ += result.count;
  return result.count;
}

bool RegionPointCount::run(Env& env, Frame const& input, AggregateState& aggregate) {
  ++frames_;
  auto const started = std::chrono::steady_clock::now();
  auto* hooks = stage_runtime_test_hooks();
  auto const counted = count(env, input);
  if (!counted.has_value()) {
    if (hooks != nullptr) ++hooks->region_point_count_declines;
    return false;
  }
  aggregate.add_count(*counted);
  if (hooks != nullptr) ++hooks->region_point_count_frames;
  ++counted_frames_;
  counted_ms_ +=
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  return true;
}

void RegionPointCount::profile() const noexcept {
  if (!profile_enabled()) return;
  std::fprintf(stderr,
               "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"region_point_count\","
               "\"filter_stage\":%zu,\"aggregate_stage\":%zu,\"frames\":%llu,"
               "\"strategy_frames\":%llu,\"default_frames\":%llu,\"strategy_ms\":%.3f,"
               "\"counted_rows\":%llu,\"kept_rows\":%llu}\n",
               stage_, facts_.aggregate_stage, static_cast<unsigned long long>(frames_),
               static_cast<unsigned long long>(counted_frames_),
               static_cast<unsigned long long>(frames_ - counted_frames_), counted_ms_,
               static_cast<unsigned long long>(counted_rows_),
               static_cast<unsigned long long>(kept_rows_));
  std::fflush(stderr);
}

}
