// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_join_source.hpp"
#include "stage_plan/stage_values.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

// Every exact pair of `probe` rows x `resident` rows with `probe operation
// resident` (a cugeo-geometry-cuda topology operation: Intersects, Contains,
// Within, Covers, CoveredBy or Touches), or ST_DWithin within `radius`
// (non-NULL), measured as ST_DWithin(resident, probe) when `resident_first`.
// kAllOrDecline (Intersects only) is kAll until a page holds a pair outside
// the exact numeric envelope: the source then ends (next() returns nullopt)
// and declined() is true, where kAll raises the refusal.
// kFirstMatch (Intersects only) gives one pair of each probe row that has
// any (CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH), and after each batch the probe rows
// it refused with their refused pairs (PairSource::refused), which the
// cursor writes to arrays of `refused_capacity` entries (at most the probe
// rows) this source owns and each advance starts over. The arrays halve,
// each halving one env.spatial_join.capacity_retries, while they or the
// cursor do not fit; at one entry the failure raises.
// Batches hold probe geometry rows in `points` and resident geometry rows in
// `regions` (INT32 source rows of each side's geometry). Completed SDK pair
// work contributes to the join profile only when `join_owned`.
// `keyed` (kAll only, `probe` and `resident` one index prepared with group
// keys) pairs only rows whose keys ascend strictly from the probe row to
// the resident row (CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING): each unordered
// pair of distinct, non-NULL keys at most once.
enum class RegionPairs : std::uint8_t { kAll, kAllOrDecline, kFirstMatch };
[[nodiscard]] std::unique_ptr<PairSource> region_pair_source(
    Env& env, cugeo_geometry_cuda_index* probe, cugeo_geometry_cuda_index_info const& probe_info, cugeo_geometry_cuda_index* resident,
    cugeo_geometry_cuda_index_info const& resident_info, std::uint32_t operation, bool join_owned,
    double radius = 0.0, bool resident_first = false, RegionPairs pairs = RegionPairs::kAll,
    std::uint64_t refused_capacity = 0, bool keyed = false);

// Counts one region-pair cursor in env.region_pair_cursors with the
// candidate strategy and decline its telemetry reports. A value this build
// does not know is CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE.
void count_region_pair_cursor(Env& env, cugeo_geometry_cuda_region_pair_cursor_telemetry const& telemetry);

}
