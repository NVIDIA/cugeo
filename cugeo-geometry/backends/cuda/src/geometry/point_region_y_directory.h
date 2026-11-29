// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace cugeo_geometry_cuda::geometry {

// Immutable, provider-private refinement metadata owned by the prepared region
// session. It is not a second spatial index or predicate implementation.
// Part p with part_bins[p]!=0 owns slots [part_slots[p], part_slots[p]+bins)
// over its exact Y range; each slot lists the original global edge starts
// whose outward fp32 Y interval reaches that bin, in ascending edge order.
struct PointRegionYDirectory {
    uint32_t edges_per_bin=0;
    uint32_t bins=0; // largest per-part bin count
    uint32_t decline_reason=0;
    uint32_t reserved=0;
    uint64_t indexed_parts=0;
    uint64_t slots=0;
    uint64_t memberships=0;
    uint64_t persistent_bytes=0;
    uint64_t build_peak_bytes=0;
    const double* part_ymin=nullptr;
    const double* part_ymax=nullptr;
    const uint32_t* part_bins=nullptr; // zero keeps fixed 32-edge ranges
    const uint64_t* part_slots=nullptr;
    const uint64_t* offsets=nullptr; // slots+1
    const uint64_t* entries=nullptr;
};

enum PointRegionYDirectoryDecline : uint32_t {
    PointRegionYDirectoryAvailable=0,
    PointRegionYDirectoryEmpty=1,
    PointRegionYDirectoryCapacity=2,
    PointRegionYDirectoryShape=3,
    PointRegionYDirectoryAllocation=4
};

}
