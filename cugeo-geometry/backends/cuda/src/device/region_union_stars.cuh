// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Node-star views and angular sorting shared by weighted depths and operand
// labels. The sort groups every node's edge ends; its hash order has no
// geometric meaning. Rows and runs fit the segment index's integer widths.
#include "region_union_internal.cuh"
#include "../geometry/region_region.cuh"

namespace cugeo_geometry_cuda::region_union::detail {
namespace rr = cugeo_geometry_cuda::geometry::region_region;

// An end of an edge at a node: OUT at the edge's first point (towards its
// second), IN at its last point (towards the one before). Rows and runs fit
// 32 bits where depths propagate (sector_depths).
struct Star {
    double x, y, next_x, next_y;
    uint32_t row, run_in;  // run << 1 | in
    __device__ inline uint32_t run() const { return run_in >> 1; }
    __device__ inline uint32_t in() const { return run_in & 1u; }
};

__device__ inline int quadrant(double dx, double dy) {
    if (dx >= 0.0) return dy >= 0.0 ? 0 : 3;
    return dy >= 0.0 ? 1 : 2;
}

// Counterclockwise angular order from +x: -1, 0 (same direction) or 1.
template <Composition mode>
__device__ inline int compare_direction(const Star& a, const Star& b) {
    const int qa = quadrant(a.next_x - a.x, a.next_y - a.y);
    const int qb = quadrant(b.next_x - b.x, b.next_y - b.y);
    if (qa != qb) return qa < qb ? -1 : 1;
    if constexpr (mode == Composition::kOperandSides)
        return geometry::planar::orientation_index(b.x, b.y, b.next_x, b.next_y,
                                                 a.next_x, a.next_y);
    return rr::orient(b.x, b.y, b.next_x, b.next_y, a.next_x, a.next_y).sign;
}

__device__ inline bool same_node(const Star& a, const Star& b) {
    return a.row == b.row && a.x == b.x && a.y == b.y;
}

template <Composition mode>
struct StarLess {
    __device__ inline bool operator()(const Star& a, const Star& b) const {
        if (a.row != b.row) return a.row < b.row;
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        const int turn = compare_direction<mode>(a, b);
        if (turn != 0) return turn < 0;
        if (a.in() != b.in()) return a.in() < b.in();
        return a.run() < b.run();
    }
};

// End e of the listed runs: the OUT end of run list[e / 2] when e is even,
// else its IN end.
__device__ inline Star star_of(const Lines& runs, const uint64_t* list, uint64_t e) {
    const uint64_t k = list[e >> 1];
    const uint32_t row = uint32_t(runs.row_of(k));
    if ((e & 1) == 0) {
        const uint64_t begin = runs.line_points[k];
        const Point a = runs.xy[begin], b = runs.xy[begin + 1];
        return {a.x, a.y, b.x, b.y, row, uint32_t(k) << 1};
    }
    const uint64_t end = runs.line_points[k + 1];
    const Point y = runs.xy[end - 1], z = runs.xy[end - 2];
    return {y.x, y.y, z.x, z.y, row, (uint32_t(k) << 1) | 1u};
}

int sort_stars(const Lines& runs, const uint64_t* list, uint64_t count, Composition mode, Scope& keep,
               Workspace& ws, Star*& sorted);

// First listed position after the row containing list[position - 1], or
// count. position is in (0, count); list is in run order. word is one
// borrowed device word, read synchronously through the Workspace.
int star_chunk_end(const Lines& runs, const uint64_t* list, uint64_t count, uint64_t position,
                     uint64_t* word, Workspace& ws, uint64_t& end);

}  // namespace cugeo_geometry_cuda::region_union::detail
