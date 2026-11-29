// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: what a region-layout row yields from its rings alone: its ST_Area and
// its axis-aligned XY box.
//
// Box. It is the box the reference reports. Every vertex counts, except in a
// Polygon or MultiPolygon row, where only the vertices of each part's first
// ring do: the reference looks no further than that ring, so in invalid input
// a hole that leaves its shell does not move the box. Each side is an exact
// fmin or fmax over those vertices, begun at +Infinity for a minimum and at
// -Infinity for a maximum; the order of the reduction cannot change its bits.
// A row without vertices comes out inverted, min > max. An axis on which every
// ordinate is the same infinity has both sides at that infinity.
//
// Area. Part by part, the opening ring is the shell, whichever way it turns,
// and the rings after it are holes; RowAreaFold of ring_area.cuh combines
// them, a part with no ring adds 0, and families other than Polygon and
// MultiPolygon give +0. A warp measures each ring; one thread folds the row.
//
// Readers: the SDK's per-row geometry measures, its region-pair areas, and
// the box tests region-region predicates run before their exact ones.
// Does not own: choosing rows (callers pass only NONEMPTY ones), storing what
// is measured, or the measure of a single ring (ring_area.cuh).

#include "region_view.cuh"
#include "ring_area.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace cugeo_geometry_cuda::geometry {

struct RowBounds {
    double min_x, min_y, max_x, max_y;
};

// The identity of the bounds reductions: the bounds of no vertex.
constexpr RowBounds empty_bounds{INFINITY, INFINITY, -INFINITY, -INFINITY};

#ifdef __CUDACC__
__device__ __forceinline__ bool areal_family(uint8_t family) { return family == 3 || family == 6; }

// The end of the rings of `part` that bound it: its shell when `areal`,
// every ring otherwise.
__device__ __forceinline__ uint64_t bounded_ring_end(const RegionView& regions, uint64_t part,
                                                     bool areal) {
    const auto first = regions.part_rings[part], end = regions.part_rings[part + 1];
    return areal && first < end ? first + 1 : end;
}

// Whether every part of the row has one ring at most, so its bounds are
// the bounds of all its vertices. O(parts of the row).
__device__ __forceinline__ bool unholed(const RegionView& regions, uint64_t row) {
    for (uint64_t part = regions.row_parts[regions.operand_rows.offset(row, false)]; part < regions.row_parts[regions.operand_rows.offset(row, true)]; ++part)
        if (regions.part_rings[part + 1] - regions.part_rings[part] > 1) return false;
    return true;
}

// The row's bounds, read by one thread.
__device__ inline RowBounds thread_row_bounds(const RegionView& regions, uint64_t row) {
    RowBounds result = empty_bounds;
    const bool areal = areal_family(regions.families[regions.operand_rows.slot(row)]);
    for (uint64_t part = regions.row_parts[regions.operand_rows.offset(row, false)]; part < regions.row_parts[regions.operand_rows.offset(row, true)]; ++part) {
        const auto first = regions.part_rings[part];
        const auto last = bounded_ring_end(regions, part, areal);
        if (first == last) continue;
        for (uint64_t v = regions.ring_coordinates[first]; v < regions.ring_coordinates[last];
             ++v) {
            result.min_x = fmin(result.min_x, xy(regions, v, 0));
            result.min_y = fmin(result.min_y, xy(regions, v, 1));
            result.max_x = fmax(result.max_x, xy(regions, v, 0));
            result.max_y = fmax(result.max_y, xy(regions, v, 1));
        }
    }
    return result;
}

// The warp's merged bounds, on every lane; all 32 lanes of a converged warp
// call this. A butterfly of __shfl_xor_sync rather than cub::WarpReduce:
// CUB's shuffles are volatile asm, so a caller that reads only the area
// (region-pair areas) keeps the bounds reduction and the per-vertex min/max
// that feed it, which these shuffles let the compiler drop, and CUB's result
// on lane 0 alone needs a broadcast. fmin/fmax order -0 below +0 and skip
// NaN, so the reduction order does not change the bits; with PropagateNan an
// axis holding a NaN ordinate gives the canonical quiet NaN for both its
// bounds instead, whatever the NaN payloads it read.
template <bool PropagateNan = false>
__device__ __forceinline__ double bound_min(double a, double b) {
    if (PropagateNan && (isnan(a) || isnan(b))) return __longlong_as_double(0x7ff8000000000000LL);
    return fmin(a, b);
}
template <bool PropagateNan = false>
__device__ __forceinline__ double bound_max(double a, double b) {
    if (PropagateNan && (isnan(a) || isnan(b))) return __longlong_as_double(0x7ff8000000000000LL);
    return fmax(a, b);
}

template <bool PropagateNan = false>
__device__ __forceinline__ RowBounds warp_merge_bounds(RowBounds bounds) {
    constexpr unsigned full = 0xffffffffu;
    for (unsigned offset = 16; offset; offset >>= 1) {
        bounds.min_x =
            bound_min<PropagateNan>(bounds.min_x, __shfl_xor_sync(full, bounds.min_x, offset));
        bounds.min_y =
            bound_min<PropagateNan>(bounds.min_y, __shfl_xor_sync(full, bounds.min_y, offset));
        bounds.max_x =
            bound_max<PropagateNan>(bounds.max_x, __shfl_xor_sync(full, bounds.max_x, offset));
        bounds.max_y =
            bound_max<PropagateNan>(bounds.max_y, __shfl_xor_sync(full, bounds.max_y, offset));
    }
    return bounds;
}

// The row's bounds, read by the warp. Every lane of the warp calls this for
// the same row; all lanes return the same bounds.
template <bool PropagateNan = false>
__device__ inline RowBounds warp_row_bounds(const RegionView& regions, uint64_t row,
                                            unsigned lane) {
    RowBounds result = empty_bounds;
    const bool areal = areal_family(regions.families[regions.operand_rows.slot(row)]);
    for (uint64_t part = regions.row_parts[regions.operand_rows.offset(row, false)]; part < regions.row_parts[regions.operand_rows.offset(row, true)]; ++part) {
        const auto first = regions.part_rings[part];
        const auto last = bounded_ring_end(regions, part, areal);
        if (first == last) continue;
        for (uint64_t v = regions.ring_coordinates[first] + lane;
             v < regions.ring_coordinates[last]; v += 32) {
            result.min_x = bound_min<PropagateNan>(result.min_x, xy(regions, v, 0));
            result.min_y = bound_min<PropagateNan>(result.min_y, xy(regions, v, 1));
            result.max_x = bound_max<PropagateNan>(result.max_x, xy(regions, v, 0));
            result.max_y = bound_max<PropagateNan>(result.max_y, xy(regions, v, 1));
        }
    }
    return warp_merge_bounds<PropagateNan>(result);
}

// The rings [begin, end) of the row's parts, which are contiguous; none for
// a row of another family than Polygon or MultiPolygon.
struct RingRange {
    uint64_t begin, end;
};
__device__ inline RingRange area_rings(const RegionView& regions, uint64_t row) {
    if (!areal_family(regions.families[regions.operand_rows.slot(row)])) return {0, 0};
    return {regions.part_rings[regions.row_parts[regions.operand_rows.offset(row, false)]],
            regions.part_rings[regions.row_parts[regions.operand_rows.offset(row, true)]]};
}

// The area of `ring`, read by the warp: all 32 lanes call this and return it.
__device__ inline RingArea warp_region_ring_area(const RegionView& regions, uint64_t ring,
                                                 unsigned lane) {
    const uint64_t begin = regions.ring_coordinates[ring];
    return warp_ring_area(
        [&](uint64_t i) { return RingPoint{xy(regions, begin + i, 0), xy(regions, begin + i, 1)}; },
        regions.ring_coordinates[ring + 1] - begin, lane);
}

// The row's area, folded by one thread in ring order from ring_area[k], the
// area of ring area_rings(regions, row).begin + k.
__device__ inline double row_area(const RegionView& regions, uint64_t row,
                                  const RingArea* ring_area) {
    if (!areal_family(regions.families[regions.operand_rows.slot(row)])) return 0.0;
    const uint64_t parts = regions.row_parts[regions.operand_rows.offset(row, true)];
    uint64_t part = regions.row_parts[regions.operand_rows.offset(row, false)];
    const uint64_t base = regions.part_rings[part];
    RowAreaFold fold;
    for (; part < parts; ++part) {
        const auto first = regions.part_rings[part];
        for (uint64_t ring = first; ring < regions.part_rings[part + 1]; ++ring) {
            if (ring == first)
                fold.shell(ring_area[ring - base]);
            else
                fold.hole(ring_area[ring - base]);
        }
    }
    return fold.area();
}
#endif

}  // namespace cugeo_geometry_cuda::geometry
