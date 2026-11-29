// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/geometry/cuda/api.h>

#include <cstdint>
#include <optional>

namespace cugeo::geometry::cudf::detail {

// Reusable "scalar region, point predicate, global count" operator.
//
// The caller has already resolved an optional scalar region to one original
// region row (Scalarize over at most one row) and authenticated both provider
// geometries. `region_row == nullopt` is the SQL NULL scalar produced by zero
// selected rows: every predicate is NULL, the count is zero and no spatial
// work is submitted. Otherwise CugeoGeometryCuda evaluates the exact point/region
// topology predicate for every point row against that single region row and
// reduces TRUE results on the device; no prepared index is built.
struct ScalarRegionPointCountRequest final {
  cugeo_geometry_cuda_context* spatial_context{};
  cugeo_geometry_cuda_geometry* points{};
  cugeo_geometry_cuda_geometry* regions{};
  std::uint64_t point_rows{};
  std::uint64_t region_rows{};
  std::optional<std::uint64_t> region_row{};
  // CugeoGeometryCuda stable ABI values; topology operations only.
  std::uint32_t operation{CUGEO_GEOMETRY_CUDA_INTERSECTS};
  std::uint32_t operand_order{CUGEO_GEOMETRY_CUDA_POINT_REGION};
};

struct ScalarRegionPointCountResult final {
  std::uint64_t count{};
  // False when the scalar was NULL or there was no point row, and nothing
  // was submitted.
  bool evaluated{};
  cugeo_geometry_cuda_stats stats{};
  std::uint64_t spatial_peak_bytes{};
};

// The count, on the host; nothing on the device holds it.
[[nodiscard]] ScalarRegionPointCountResult execute_scalar_region_point_count(
    ScalarRegionPointCountRequest const& request);

}
