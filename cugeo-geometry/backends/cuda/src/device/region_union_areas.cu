// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: two area computations of the union engine. When a sink's
// OutputSink::row_areas returns memory, write_areas fills it in place of the
// column: for every row, the value CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA gives the row
// write_polygons would have produced, and +0 for EMPTY, NULL and failed rows.
// For floating attempts, operand_areas measures operands a and b of every
// row, and check_operand_areas fails a row whose result area disagrees with
// them (contracts/region-union.md, "Failures").
// Method: one warp per ring, then one thread per row folding its rings in
// output order, both from geometry/ring_area.cuh. The SDK measure takes the
// same two steps, so the two agree to the bit, and rows with many rings keep
// many warps busy.
// Does not own: the ring order of the output (region_union_polygons.cu) or
// the acceptance ratios of the paired check (contracts/region-union.md).

#include "region_union_internal.cuh"

#include "../geometry/ring_area.cuh"
#include "cugeo/geometry/cuda/api.h"

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

using geometry::RingArea;
using geometry::RowAreaFold;
using geometry::RingPoint;
using geometry::warp_ring_area;

// Output position i holds a shell. Shells are keyed 4 r in ring order and
// shells[] lists them by ring index, so the p-th shell in output order is
// part p's.
struct ShellAt {
    const Ring* rings;
    const uint64_t* order;
    __device__ bool operator()(uint64_t i) const { return !rings[order[i]].hole; }
};

// The output rows fold_rows_kernel reads: each part's shell (part_start),
// each row's parts (row_shells), and which rows it measures.
struct FoldedRows {
    const uint64_t* part_start;
    uint64_t shell_count;
    const uint64_t* row_shells;
    uint64_t rows;
    const uint8_t* states;
    const uint32_t* row_status;

    __device__ bool measured(uint64_t row) const {
        return !(states && states[row] == CUGEO_GEOMETRY_CUDA_NULL) && row_status[row] == kRowOk;
    }
    // The first output ring of part p, ring_count past the last part.
    __device__ uint64_t part_begin(uint64_t p, uint64_t ring_count) const {
        return p < shell_count ? part_start[p] : ring_count;
    }
    // Whether fold_rows_kernel reads output ring i: a ring of a part of a
    // measured row. Rings of other rows may hold unwritten points.
    __device__ bool folds(uint64_t i) const {
        if (!shell_count || i < part_start[0]) return false;
        const uint64_t p = segments::last_at_most(part_start, shell_count, i);
        if (p < row_shells[0] || p >= row_shells[rows]) return false;
        return measured(segments::last_at_most(row_shells, rows, p));
    }
};

// ring_areas[i] = warp_ring_area of output ring i (ring rings[order[i]], its
// stored points, closure included), one warp per ring, for each ring of a
// part of a measured row (FoldedRows::folds); other entries are not written.
__global__ void __launch_bounds__(segments::kThreads, 6) folded_ring_areas_kernel(const Ring* rings, const Point* points, const uint64_t* order,
                                  uint64_t ring_count, FoldedRows folded, RingArea* ring_areas) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = segments::thread_count() >> 5;
    for (uint64_t i = segments::thread_index() >> 5; i < ring_count; i += warps) {
        if (!folded.folds(i)) continue;
        const Ring ring = rings[order[i]];
        const RingArea a = warp_ring_area(
            [&](uint64_t k) {
                const Point q = points[ring.begin + k];
                return RingPoint{q.x, q.y};
            },
            ring.count, lane);
        if (lane == 0) ring_areas[i] = a;
    }
}

// areas[row] for every row: +0 unless measured, else its rings in output
// order, a part's shell opening it and the rings up to the next shell its
// holes.
__global__ void fold_rows_kernel(const RingArea* ring_areas, uint64_t ring_count, FoldedRows folded,
                                 double* areas) {
    for (uint64_t row = segments::thread_index(); row < folded.rows;
         row += segments::thread_count()) {
        if (!folded.measured(row)) {
            areas[row] = 0.0;
            continue;
        }
        const uint64_t last = folded.row_shells[row + 1];
        uint64_t part = folded.row_shells[row];
        const uint64_t end = folded.part_begin(last, ring_count);
        RowAreaFold fold;
        for (uint64_t i = folded.part_begin(part, ring_count); i < end; ++i) {
            if (part < last && i == folded.part_start[part]) {
                fold.shell(ring_areas[i]);
                ++part;
            } else {
                fold.hole(ring_areas[i]);
            }
        }
        areas[row] = fold.area();
    }
}

// curve_areas[c] = warp_ring_area of curve c, one warp per curve, when its
// row is not NULL; other entries are not written (the curves of a NULL row
// may hold unwritten points).
__global__ void __launch_bounds__(segments::kThreads, 6) curve_areas_kernel(Curves curves, RingArea* curve_areas) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = segments::thread_count() >> 5;
    for (uint64_t c = segments::thread_index() >> 5; c < curves.curves; c += warps) {
        if (c < curves.row_curves[0] || c >= curves.row_curves[curves.rows]) continue;
        const uint64_t row = segments::last_at_most(curves.row_curves, curves.rows, c);
        if (curves.states && curves.states[row] == CUGEO_GEOMETRY_CUDA_NULL) continue;
        const uint64_t first = curves.curve_points[c];
        const RingArea a = warp_ring_area(
            [&](uint64_t k) {
                return RingPoint{curves.xy[2 * (first + k)], curves.xy[2 * (first + k) + 1]};
            },
            curves.curve_points[c + 1] - first, lane);
        if (lane == 0) curve_areas[c] = a;
    }
}

// The area of curves [begin, end) as polygons, each a shell curve then its
// holes (OperandLayout::role).
__device__ double side_area(const RingArea* curve_areas, const RingRole* role, uint64_t begin,
                            uint64_t end) {
    RowAreaFold fold;
    for (uint64_t c = begin; c < end; ++c) {
        if (role[c] == RingRole::kShell)
            fold.shell(curve_areas[c]);
        else
            fold.hole(curve_areas[c]);
    }
    return fold.area();
}

__global__ void operand_areas_kernel(Curves curves, OperandLayout operands,
                                     const RingArea* curve_areas, double* areas) {
    for (uint64_t row = segments::thread_index(); row < curves.rows;
         row += segments::thread_count()) {
        double a = 0.0, b = 0.0;
        if (!(curves.states && curves.states[row] == CUGEO_GEOMETRY_CUDA_NULL)) {
            const uint64_t middle = operands.middle[row];
            a = side_area(curve_areas, operands.role, curves.row_curves[row], middle);
            b = side_area(curve_areas, operands.role, middle, curves.row_curves[row + 1]);
        }
        areas[2 * row] = a;
        areas[2 * row + 1] = b;
    }
}

__global__ void check_operand_areas_kernel(uint64_t rows, const uint8_t* states,
                                           const uint32_t* status, const double* operands,
                                           double* areas, Failures failure) {
    for (uint64_t row = segments::thread_index(); row < rows; row += segments::thread_count()) {
        if ((states && states[row] == CUGEO_GEOMETRY_CUDA_NULL) || status[row] != kRowOk) continue;
        const double a = operands[2 * row], b = operands[2 * row + 1], result = areas[row];
        if (!(a <= __dmul_rn(result, 1.1) && b <= __dmul_rn(result, 1.1) &&
              result >= __dmul_rn(__dsub_rn(a, b), 0.9))) {
            fail(failure, row, kAreaMismatch);
            areas[row] = 0;
        }
    }
}

}  // namespace

int write_areas(const Ring* rings, const Point* points, const uint64_t* order,
                uint64_t ring_count, const uint64_t* shells, uint64_t shell_count,
                const uint64_t* row_shells, uint64_t rows, const uint8_t* states,
                const uint32_t* row_status, double* areas, Workspace& ws) {
    (void)shells;
    if (!rows) return 0;
    auto* part_start = static_cast<uint64_t*>(ws.allocate((shell_count + 1) * sizeof(uint64_t)));
    int status = shell_count ? segments::select_indices(ring_count, ShellAt{rings, order},
                                                        part_start, part_start + shell_count, ws)
                             : 0;
    auto* ring_areas =
        static_cast<RingArea*>(ws.allocate((ring_count ? ring_count : 1) * sizeof(RingArea)));
    const FoldedRows folded{part_start, shell_count, row_shells, rows, states, row_status};
    if (status == 0 && ring_count) {
        folded_ring_areas_kernel<<<grid(32 * ring_count), kThreads, 0, ws.stream>>>(
            rings, points, order, ring_count, folded, ring_areas);
        ++ws.launches;
        status = int(cudaGetLastError());
    }
    if (status == 0) {
        fold_rows_kernel<<<grid(rows), kThreads, 0, ws.stream>>>(ring_areas, ring_count, folded,
                                                                 areas);
        ++ws.launches;
        status = int(cudaGetLastError());
    }
    ws.release(ring_areas);
    ws.release(part_start);
    return status;
}

int operand_areas(const Curves& curves, const OperandLayout& operands, double* areas,
                  Workspace& ws) {
    if (!curves.rows) return 0;
    auto* curve_areas = static_cast<RingArea*>(
        ws.allocate((curves.curves ? curves.curves : 1) * sizeof(RingArea)));
    int status = 0;
    if (curves.curves) {
        curve_areas_kernel<<<grid(32 * curves.curves), kThreads, 0, ws.stream>>>(curves,
                                                                                 curve_areas);
        ++ws.launches;
        status = int(cudaGetLastError());
    }
    if (status == 0) {
        operand_areas_kernel<<<grid(curves.rows), kThreads, 0, ws.stream>>>(curves, operands,
                                                                             curve_areas, areas);
        ++ws.launches;
        status = int(cudaGetLastError());
    }
    ws.release(curve_areas);
    return status;
}

int check_operand_areas(uint64_t rows, const uint8_t* states, const uint32_t* row_status,
                         const double* operands, double* areas, Failures failure, Workspace& ws) {
    if (!rows) return 0;
    check_operand_areas_kernel<<<grid(rows), kThreads, 0, ws.stream>>>(
        rows, states, row_status, operands, areas, failure);
    ++ws.launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::region_union::detail
