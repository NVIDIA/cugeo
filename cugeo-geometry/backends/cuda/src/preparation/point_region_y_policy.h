// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

namespace cugeo_geometry_cuda::preparation::point_region_y {

#ifdef __CUDACC__
#define CUGEO_GEOMETRY_CUDA_POINT_REGION_Y_POLICY_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDA_POINT_REGION_Y_POLICY_HD
#endif

// Per-part admission. Each part receives a Y-bin count proportional to its
// own directed-edge count, so one dense part is indexed even when the average
// part is small, and small parts keep the fixed 32-edge ranges. Tiers go from
// finest (most slots and multi-bin memberships) to coarsest. Preparation
// publishes the finest tier whose exact build peak and retained bytes fit the
// session memory budget; no device name, capacity class or query identity is
// consulted.
constexpr std::array<uint32_t,5> edges_per_bin_tiers{32,64,128,256,512};
// Below eight bins a part's fixed 32-edge ranges cost at most a few more
// block tests than one bin segment, so such a part stays on that path.
constexpr uint32_t minimum_part_bins=8;
constexpr uint64_t minimum_indexed_part_edges=1000000;
constexpr uint32_t maximum_part_bins=UINT32_C(1)<<20;
// The retained directory may use at most this fraction of the room left
// after the ordinary prepared index, leaving the rest to query execution.
constexpr uint64_t retained_budget_divisor=2;

CUGEO_GEOMETRY_CUDA_POINT_REGION_Y_POLICY_HD constexpr uint64_t minimum_part_edges(
    uint32_t edges_per_bin) noexcept {
    return uint64_t(minimum_part_bins)*edges_per_bin;
}

// Zero means "no directory for this part": exact fixed-range traversal.
CUGEO_GEOMETRY_CUDA_POINT_REGION_Y_POLICY_HD constexpr uint32_t part_bins(
    uint64_t edges,uint32_t edges_per_bin,
    uint64_t minimum_edges=minimum_indexed_part_edges) noexcept {
    if (!edges_per_bin || edges<minimum_edges) return 0;
    const auto bins=edges/edges_per_bin;
    if (bins<minimum_part_bins) return 0;
    return bins>maximum_part_bins ? maximum_part_bins : static_cast<uint32_t>(bins);
}

// Host upper bound on a tier's total slot count: every part owns fewer
// directed edges than vertices, so sum(edges_p/e) <= vertices/e.
constexpr uint64_t maximum_slots(uint64_t vertices,uint32_t edges_per_bin) noexcept {
    return edges_per_bin ? vertices/edges_per_bin : 0;
}

#undef CUGEO_GEOMETRY_CUDA_POINT_REGION_Y_POLICY_HD

}
