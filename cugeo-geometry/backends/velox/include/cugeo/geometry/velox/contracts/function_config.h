// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: compiled scalar authority, copied declarations and bounded observations.
// Does not own: canonical decisions, table values or runtime resources.
#pragma once
#include <cugeo/geometry/function.h>
#include <atomic>
#include <memory>
#include <vector>
namespace cugeo::geometry::velox {
// Every limit is nonzero. pointTile (Point rows per dense-reduction tile) and
// workPerLaunch (work items per kernel launch) size the SDK's device work.
struct FunctionLimits {
  uint64_t spatialDeviceBytes = 128ull << 20, hostBytes = 16ull << 20;
  uint64_t batchRows = 1ull << 20;
  uint64_t pointTile = 128, workPerLaunch = 4096;
};
// The trailing radius argument: state is a CUGEO_GEOMETRY_RADIUS_* value; value is
// read only for CUGEO_GEOMETRY_RADIUS_VALUE.
struct FunctionRadius {
  uint32_t state = CUGEO_GEOMETRY_RADIUS_ABSENT;
  double value = 0.;
};
struct FunctionObservations {
  std::atomic<uint64_t> batches{0}, rows{0}, demandedRows{0}, decodedRows{0}, exports{0};
};
struct FunctionConfig {
  std::shared_ptr<CuGeoGeometryCompiledFunction> authority;
  CuGeoGeometryFunctionRecipe recipe{};
  std::vector<CuGeoGeometryFragmentField> fields;
  FunctionLimits limits;
  std::shared_ptr<FunctionObservations> observations;
  // The CUGEO_GEOMETRY_PROFILE_* value the embedding registered the function under.
  CuGeoGeometryProfile profile() const { return recipe.profile; }
  // The CUGEO_GEOMETRY_FIELD_* kind the node publishes: the canonical result
  // kind, except that Presto's ST_NumPoints returns bigint where the canonical
  // NPoints result is Int32.
  uint32_t publishedKind() const {
    return recipe.operation==CUGEO_GEOMETRY_FUNCTION_NPOINTS && recipe.profile==CUGEO_GEOMETRY_PROFILE_PRESTO ?
        uint32_t(CUGEO_GEOMETRY_FIELD_INT64) : recipe.result_kind;
  }
};
} // namespace cugeo::geometry::velox
