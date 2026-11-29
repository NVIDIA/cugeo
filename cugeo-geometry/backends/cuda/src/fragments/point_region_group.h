// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Host-visible layout of the warp-cooperative Point-group continuation
// (fragments/point_region_group.cuh).
#ifdef __CUDACC__
#define CUGEO_GEOMETRY_CUDA_POINT_REGION_GROUP_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDA_POINT_REGION_GROUP_HD
#endif

namespace cugeo_geometry_cuda::fragments {

struct PointRegionGroupState {
    uint64_t group;     // UINT64_MAX: no group held (claim the next one)
    uint64_t node;      // BVH node; 0: the group has no further candidates
    uint64_t zone;      // candidate region while `admitted` is nonzero
    uint64_t part;      // current (or next candidate) part of `zone`
    uint64_t ring;      // current ring; UINT64_MAX: selecting the next part
    uint64_t edge;      // next directed edge (vertex index) of `ring`
    uint32_t active;    // lanes holding a nonempty Point not yet retired
    uint32_t admitted;  // lanes coarse-admitted to `zone`; 0: BVH walk
    uint32_t live;      // admitted lanes whose location is still open
    uint32_t in_part;   // live lanes still walking the current part
    uint32_t interior;  // admitted lanes terminal Interior
    uint32_t boundary;  // admitted lanes terminal Boundary
    uint32_t descend;   // BVH walk: 1 test `node`'s children, 0 advance
    uint32_t exact;     // 1: the block at `edge` holds edges the filter did not decide
    uint64_t ahead;     // next group claimed during the walk; UINT64_MAX: none
};

static_assert(sizeof(PointRegionGroupState) == 88,
              "point-region group state layout changed");

constexpr uint32_t kPointRegionGroupSize = 32;

// Group layout over a Point domain. With `starts` null a group is 32
// consecutive entries of the whole domain (the last one partial); otherwise
// group g is positions [starts[g], starts[g + 1]) of `order`, and
// starts[*count] is the number of entries the layout holds, which may be a
// subset of the domain (one row page). Entries are relative to the domain;
// with `order` null they are the identity. With `present` non-null, positions
// below *present hold the NONEMPTY Points and the others NULL or EMPTY ones;
// with it null each Point's state says which.
struct PointRegionGroups {
    const uint32_t* order;
    const uint32_t* starts;
    const uint64_t* count;
    const uint64_t* present;
};

// Continuation storage for `lanes` lanes (rounded up to whole warps): one
// warp state per warp, then one winding word per lane.
struct PointRegionGroupStorage {
    PointRegionGroupState* states;
    int64_t* windings;
    uint64_t warps;
};
CUGEO_GEOMETRY_CUDA_POINT_REGION_GROUP_HD constexpr uint64_t point_region_group_warps(
    uint64_t lanes) {
    return lanes / kPointRegionGroupSize + (lanes % kPointRegionGroupSize != 0);
}
CUGEO_GEOMETRY_CUDA_POINT_REGION_GROUP_HD constexpr uint64_t point_region_group_winding_offset(
    uint64_t lanes) {
    const auto bytes =
        point_region_group_warps(lanes) * sizeof(PointRegionGroupState);
    return (bytes + 255) / 256 * 256;
}
// Bytes per lane in bulk (a warp state amortized over 32 lanes plus one
// winding), for lane-count admission against a byte budget.
constexpr uint64_t kPointRegionGroupLaneBytes =
    sizeof(PointRegionGroupState) / kPointRegionGroupSize + 1 +
    sizeof(int64_t);
CUGEO_GEOMETRY_CUDA_POINT_REGION_GROUP_HD constexpr uint64_t point_region_group_storage_bytes(
    uint64_t lanes) {
    return point_region_group_winding_offset(lanes) +
           point_region_group_warps(lanes) * kPointRegionGroupSize *
               sizeof(int64_t);
}
inline PointRegionGroupStorage point_region_group_storage(void* base,
                                                          uint64_t lanes) {
    auto* bytes = static_cast<uint8_t*>(base);
    return {reinterpret_cast<PointRegionGroupState*>(bytes),
            reinterpret_cast<int64_t*>(
                bytes + point_region_group_winding_offset(lanes)),
            point_region_group_warps(lanes)};
}

}  // namespace cugeo_geometry_cuda::fragments

#undef CUGEO_GEOMETRY_CUDA_POINT_REGION_GROUP_HD
