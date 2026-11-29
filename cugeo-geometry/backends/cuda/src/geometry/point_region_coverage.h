// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

// Prepared interior/exterior coverage of one region row.
//
// Each eligible polygonal row owns a uniform gx x gy grid over its outward
// fp32 envelope. Cell (i, j) holds a 2-bit code:
//
//   Outside / Interior: every Point whose lookup lands in the cell has that
//     exact row location under the sole evaluator (geometry::step with
//     edge_step_xy), so the edge walk can be skipped for it;
//   anything else: unknown, the exact edge walk decides.
//
// Why a certified cell is exact (preparation/point_region_coverage.cuh builds
// it; contracts/point-region-semantics.md states the full argument):
//
//   * Lookup maps a Point to t = (p - envelope.min) * scale with two
//     separately rounded binary64 operations; for an accepted t in [0, g)
//     the rounding error is below 2^-35 cells.
//   * Preparation marks every cell that any edge of the row passes within
//     kCoverageMargin cells of, in the same rounded t space. An unmarked cell
//     is therefore at least ~kCoverageMargin/2 cells from every edge for
//     every Point that looks it up.
//   * edge_step_xy decides with the exact orientation sign, so no edge is
//     Boundary for such a Point and every ring's winding is its true winding
//     number, which is constant on the (edge-free) cell: one sample decides
//     the whole cell.
namespace cugeo_geometry_cuda::geometry {

struct CoverageGrid {
    float sx, sy;      // cells per coordinate unit
    uint32_t word;     // first 32-bit word of this row's cells
    uint16_t gx, gy;   // 0: no coverage for this row
};
static_assert(sizeof(CoverageGrid) == 16, "coverage grid layout changed");

// Cell codes. Unknown and Pending (build-time "not yet classified") both
// take the exact edge walk.
constexpr uint32_t kCoverageUnknown = 0;
constexpr uint32_t kCoverageOutside = 1;
constexpr uint32_t kCoverageInterior = 2;
constexpr uint32_t kCoveragePending = 3;
constexpr uint32_t kCoverageCellsPerWord = 16;
// Marking margin in cells, far above the lookup rounding (below 2^-35
// cells); mark_edge widens each interval by its own error bounds besides.
constexpr double kCoverageMargin = 1.0 / 64.0;
constexpr uint32_t kCoverageMaximumSide = 65535;
// Cell words are addressed with 32 bits (16 GiB of cells).
constexpr uint64_t kCoverageMaximumWords = uint64_t(1) << 32;

struct PointRegionCoverage {
    const CoverageGrid* grids;  // one per region row; null: no coverage
    const uint32_t* cells;
};

}  // namespace cugeo_geometry_cuda::geometry
