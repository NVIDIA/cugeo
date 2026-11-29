// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: immutable admitted join bindings, explicit limits and event counters.
// Does not own: engine vectors, spatial computation, scheduling or resources.
#pragma once
#include <cugeo/geometry/fragment.h>
#include <cugeo/geometry/cudf_interop/contracts/columns.hpp>
#include <array>
#include <atomic>
#include <memory>
#include <vector>

namespace cugeo::geometry::velox {
// Every limit is nonzero. pageRows is the largest pair page; a page the
// SDK refuses for capacity is retried at half the rows, down to one, and the
// halved size holds for the rest of that probe batch.
// pointTile (Point rows per dense-reduction tile) and workPerLaunch (work
// items per kernel launch) size the SDK's device work.
struct JoinLimits {
  uint64_t spatialDeviceBytes = 128ull << 20;
  uint64_t hostBytes = 16ull << 20;
  uint64_t buildRows = 1ull << 20;
  uint64_t buildBytes = 128ull << 20;
  uint64_t pageRows = 4096;
  uint64_t pointTile = 128;
  uint64_t workPerLaunch = 4096;
};
// pageCapacity is the row capacity of the last page a probe advanced, below
// JoinLimits::pageRows once a capacity refusal halved it; capacityRefusals
// counts the page attempts refused for capacity and retried at half the rows.
struct JoinObservations {
  std::atomic<uint64_t> preparations{0}, probeBatches{0}, pages{0}, pairs{0}, buildInputRows{0};
  std::atomic<uint64_t> pageCapacity{0}, capacityRefusals{0};
};
struct JoinConfig {
  std::shared_ptr<CuGeoGeometryCompiledFragment> authority;
  CuGeoGeometryFragmentRecipe recipe{};
  std::vector<cudf_interop::pair_projection> projections;
  std::array<std::vector<CuGeoGeometryFragmentField>, 2> fields;
  JoinLimits limits;
  std::shared_ptr<JoinObservations> observations;
  // The CUGEO_GEOMETRY_PROFILE_* value the embedding registered the join under.
  CuGeoGeometryProfile profile() const { return recipe.profile; }
};
} // namespace cugeo::geometry::velox
