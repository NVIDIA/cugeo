// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the device passes of cugeo_geometry_cuda_measure_region_pair_areas_device besides
// the overlap: validation of every selected pair (row extents, SRID), each
// distinct selected source row's ST_Area measured once
// (geometry/region_row_measure.cuh), and every published column but the
// overlap areas.
// Does not own: span, owner and stream validation, allocation or
// publication (providers/region_pair_area.cpp), or the overlap areas (the
// overlay operation's intersection_areas, which the provider composes).

#include "../geometry/geometry_column.h"

#include <cuda_runtime.h>
#include <stdint.h>

namespace cugeo_geometry_cuda::pair_area {

using geometry::GeometryColumn;

// Why a pair cannot be measured. The lowest fault key, position << 2 |
// kind, is the fault a serial scan in position order meets first.
enum FaultKind : uint32_t {
    kInvalidLeft = 0,   // the left row id is outside the left geometry
    kInvalidRight = 1,  // the right row id is outside the right geometry
    kCrsMismatch = 2,   // both rows present (non-NULL) in geometries of different SRID
};
constexpr uint64_t kNoFault = UINT64_MAX;
constexpr uint64_t kPositionLimit = UINT64_MAX >> 2;
inline uint64_t fault_position(uint64_t key) { return key >> 2; }
inline uint32_t fault_kind(uint64_t key) { return uint32_t(key & 3u); }

struct Pairs {
    GeometryColumn left, right;
    const uint64_t* left_rows;
    const uint64_t* right_rows;
    uint64_t count;
    bool self;        // left and right are one geometry (its rows measured once)
    int32_t left_srid, right_srid;
};

// The published columns (device), count entries each.
struct Columns {
    uint64_t* left_rows;
    uint64_t* right_rows;
    double* area1;
    double* area2;
    double* overlap;
    uint8_t* area1_validity;
    uint8_t* area2_validity;
    uint8_t* overlap_validity;
};

// Scratch bytes scan() needs: one area per distinct selected source row,
// found through the selection's keys sorted with CUB or, when that is no
// smaller, a slot per geometry row; its cost follows the smaller of the
// selection and the geometry. Returns 0, kCacheOverflow when a count or byte
// total exceeds the layout's range, or a cudaError_t.
inline constexpr int kCacheOverflow = -1;
int cache_bytes(const Pairs& pairs, uint64_t* bytes);

// Validates every pair (the lowest fault key into *fault, which the caller
// sets to kNoFault), measures each distinct selected source row once, and
// writes every column for every pair: the row ids, each side's ST_Area
// (+0 for an EMPTY row; NULL, validity 0, for a NULL row), the overlap's
// validity (both sides present, and not areas_only) and an overlap of +0,
// which the overlap pass overwrites unless areas_only. Pairs with a fault
// get unspecified values. Returns a cudaError_t.
int scan(const Pairs& pairs, void* cache, uint64_t cache_bytes, const Columns& out,
         uint64_t* fault, bool areas_only, cudaStream_t stream, uint64_t* launches);

// Whether the passes' kernels load on the current device (a cudaError_t).
int ready();

}  // namespace cugeo_geometry_cuda::pair_area
