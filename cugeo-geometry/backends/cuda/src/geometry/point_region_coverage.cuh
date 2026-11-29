// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "point_region_coverage.h"
#include "profile_bounds.cuh"
#include <cuda_runtime.h>
#include <cstdint>

// Device lookup of the prepared coverage grids (point_region_coverage.h).
namespace cugeo_geometry_cuda::geometry {
// Rounded t coordinate of `value` on one grid axis. Build and lookup share
// this exact expression.
__device__ __forceinline__ double coverage_axis(double value, float origin,
                                                float scale) {
    return __dmul_rn(__dsub_rn(value, double(origin)), double(scale));
}

// Linear cell of (px, py) in `grid`, or UINT64_MAX outside the grid.
__device__ __forceinline__ uint64_t coverage_cell(const CoverageGrid& grid,
                                                  const Box& envelope,
                                                  double px, double py) {
    const double tx = coverage_axis(px, envelope.xmin, grid.sx);
    const double ty = coverage_axis(py, envelope.ymin, grid.sy);
    if (!(tx >= 0. && tx < double(grid.gx) && ty >= 0. &&
          ty < double(grid.gy)))
        return UINT64_MAX;
    return uint64_t(uint32_t(ty)) * grid.gx + uint32_t(tx);
}

__device__ __forceinline__ uint32_t coverage_code(const uint32_t* cells,
                                                  const CoverageGrid& grid,
                                                  uint64_t cell) {
    return (cells[uint64_t(grid.word) + cell / kCoverageCellsPerWord] >>
            (2 * (cell % kCoverageCellsPerWord))) &
           3u;
}

// Certified location of (px, py) in `zone` (Outside or Interior), or -1 when
// the exact edge walk must decide.
__device__ __forceinline__ int coverage_location(
    const PointRegionCoverage& coverage, uint64_t zone, const Box& envelope,
    double px, double py) {
    if (!coverage.grids) return -1;
    const auto grid = coverage.grids[zone];
    if (!grid.gx) return -1;
    const auto cell = coverage_cell(grid, envelope, px, py);
    if (cell == UINT64_MAX) return -1;
    const auto code = coverage_code(coverage.cells, grid, cell);
    return code == kCoverageOutside    ? 0
           : code == kCoverageInterior ? 2
                                       : -1;
}

// Whether no edge of `zone` has a point q with |q - (px, py)|_inf <= distance
// (distance >= 0): true only when every grid cell that such a q inside the
// row's envelope can map to is certified (Outside or Interior), at most
// `maximum_cells` of them. Premise (contracts/point-region-semantics.md,
// "Marking"): a certified cell is unmarked, so no edge of the row reaches
// its closed cell in exact t = (q - envelope.min) * scale; edges lie inside
// the envelope, which holds every vertex. The square's clipped extent maps
// to t with outward directed rounding, so every such q lands in one of the
// examined closed cells. False means unknown, never "near".
__device__ __forceinline__ bool coverage_clear(
    const PointRegionCoverage& coverage, uint64_t zone, const Box& envelope,
    double px, double py, double distance, uint64_t maximum_cells) {
    if (!coverage.grids || !(distance >= 0.)) return false;
    const auto grid = coverage.grids[zone];
    if (!grid.gx) return false;
    const double xl = fmax(__dsub_rd(px, distance), double(envelope.xmin));
    const double xh = fmin(__dadd_ru(px, distance), double(envelope.xmax));
    const double yl = fmax(__dsub_rd(py, distance), double(envelope.ymin));
    const double yh = fmin(__dadd_ru(py, distance), double(envelope.ymax));
    // The square misses the envelope, and with it every edge.
    if (xl > xh || yl > yh) return true;
    if (!(xl <= xh) || !(yl <= yh)) return false;
    const double txl =
        __dmul_rd(__dsub_rd(xl, double(envelope.xmin)), double(grid.sx));
    const double txh =
        __dmul_ru(__dsub_ru(xh, double(envelope.xmin)), double(grid.sx));
    const double tyl =
        __dmul_rd(__dsub_rd(yl, double(envelope.ymin)), double(grid.sy));
    const double tyh =
        __dmul_ru(__dsub_ru(yh, double(envelope.ymin)), double(grid.sy));
    if (!(txl >= 0.) || !(tyl >= 0.) || !(txh < double(grid.gx)) ||
        !(tyh < double(grid.gy)))
        return false;
    const auto i0 = uint64_t(txl), i1 = uint64_t(txh);
    const auto j0 = uint64_t(tyl), j1 = uint64_t(tyh);
    if ((i1 - i0 + 1) * (j1 - j0 + 1) > maximum_cells) return false;
    for (auto j = j0; j <= j1; ++j) {
        for (auto i = i0; i <= i1; ++i) {
            const auto code = coverage_code(coverage.cells, grid, j * grid.gx + i);
            if (code != kCoverageOutside && code != kCoverageInterior)
                return false;
        }
    }
    return true;
}

}  // namespace cugeo_geometry_cuda::geometry
