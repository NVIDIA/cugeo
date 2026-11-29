// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A one-thread-per-row-or-curve model of the overlay's curve passes but
// the clip (row boxes, each operand ring's disposition against a given
// clip box, whole rings without consecutive repeats, weights), that
// overlay_curves_differential.cu compares the segment-parallel passes
// with. It takes the clip boxes as given; their properties, and the
// clipped rings, are checked on the host.

#include "src/device/region_overlay.h"
#include "src/device/segments/primitives.cuh"
#include "src/geometry/planar_numerics.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cstdint>

namespace overlay_reference {

using cugeo_geometry_cuda::geometry::GeometryColumn;
using cugeo_geometry_cuda::overlay::Operands;
using cugeo_geometry_cuda::overlay::kIntersection;
using cugeo_geometry_cuda::overlay::kLeftWeight;
using cugeo_geometry_cuda::overlay::kRightWeight;
using cugeo_geometry_cuda::segments::grid;
using cugeo_geometry_cuda::segments::kThreads;
using cugeo_geometry_cuda::segments::last_at_most;
using cugeo_geometry_cuda::segments::thread_count;
using cugeo_geometry_cuda::segments::thread_index;

namespace planar = cugeo_geometry_cuda::geometry::planar;
using planar::Point;

struct Box {
    double min_x, min_y, max_x, max_y;
};

__device__ uint64_t rings_of(const GeometryColumn& z, uint64_t row) {
    return z.part_rings[z.row_parts[row + 1]] - z.part_rings[z.row_parts[row]];
}

// One engine curve: an operand ring of an output row.
struct CurveRing {
    const GeometryColumn* zones;
    uint64_t row, ring, begin, points;
    bool left, shell;
};

struct RingPoints {
    const double* coordinates;
    uint64_t begin;
    __device__ Point operator[](uint64_t i) const {
        return {coordinates[4 * (begin + i)], coordinates[4 * (begin + i) + 1]};
    }
};

__device__ CurveRing curve_ring(const Operands& op, const uint64_t* row_curves, uint64_t rows,
                                uint64_t curve) {
    const uint64_t row = last_at_most(row_curves, rows + 1, curve);
    const uint64_t local = curve - row_curves[row];
    const uint64_t a = op.left_rows ? op.left_rows[row] : row;
    const uint64_t b = op.right_rows ? op.right_rows[row] : row;
    const uint64_t left_rings = rings_of(op.left, a);
    const bool left = local < left_rings;
    const GeometryColumn& z = left ? op.left : op.right;
    const uint64_t source_row = left ? a : b;
    const uint64_t first_part = z.row_parts[source_row];
    const uint64_t ring = z.part_rings[first_part] + (left ? local : local - left_rings);
    const uint64_t part = first_part + last_at_most(z.part_rings + first_part,
                                                    z.row_parts[source_row + 1] - first_part + 1,
                                                    ring);
    const uint64_t begin = z.ring_coordinates[ring];
    return {&z, row, ring, begin, z.ring_coordinates[ring + 1] - begin, left,
            z.part_rings[part] == ring};
}

// The ring's depth change across its edges, from the unclipped ring: +1
// for a clockwise shell or a counterclockwise hole (interior on the
// right).
__device__ int8_t weight_of(const CurveRing& r) {
    const bool ccw = r.points >= 4 &&
                     planar::counterclockwise(RingPoints{r.zones->coordinates, r.begin}, r.points);
    const bool oriented = r.shell ? !ccw : ccw;
    const int8_t weight = r.left ? kLeftWeight : kRightWeight;
    return int8_t(oriented ? weight : -weight);
}


// A ring's disposition against a row's clip box (contracts/geometry-overlay.md,
// "Clip box"): not a curve (no stored points, or its box, NaN ignored,
// empty or sharing no point with the clip box, or the clip box empty), a
// whole curve (no clip box, or its box in the clip box), or clipped.
enum Kind : uint8_t { kNoCurve = 0, kWhole = 1, kClipped = 2 };

__device__ Kind kind_of(const CurveRing& r, const double* clips) {
    if (r.points == 0) return kNoCurve;
    if (clips == nullptr) return kWhole;
    Box b{INFINITY, INFINITY, -INFINITY, -INFINITY};
    const RingPoints ring{r.zones->coordinates, r.begin};
    for (uint64_t i = 0; i < r.points; ++i) {
        const Point p = ring[i];
        b = {fmin(b.min_x, p.x), fmin(b.min_y, p.y), fmax(b.max_x, p.x), fmax(b.max_y, p.y)};
    }
    const double* c = clips + 4 * r.row;
    const bool empty_ring = !(b.min_x <= b.max_x && b.min_y <= b.max_y);
    const bool empty_clip = !(c[0] <= c[2] && c[1] <= c[3]);
    if (empty_ring || empty_clip || b.min_x > c[2] || b.max_x < c[0] || b.min_y > c[3] ||
        b.max_y < c[1])
        return kNoCurve;
    return b.min_x >= c[0] && b.max_x <= c[2] && b.min_y >= c[1] && b.max_y <= c[3] ? kWhole
                                                                                      : kClipped;
}

// A whole ring's points without consecutive repeats (none when fewer than
// two), put to put(Point) when it is not null.
template <class Put>
__device__ uint64_t whole_points(const CurveRing& r, Put* put) {
    const RingPoints ring{r.zones->coordinates, r.begin};
    uint64_t kept = 0;
    Point last{};
    for (uint64_t i = 0; i < r.points; ++i) {
        const Point p = ring[i];
        if (kept && planar::same(p, last)) continue;
        last = p;
        ++kept;
    }
    if (kept < 2) return 0;
    if (put) {
        bool any = false;
        for (uint64_t i = 0; i < r.points; ++i) {
            const Point p = ring[i];
            if (any && planar::same(p, last)) continue;
            (*put)(p);
            last = p;
            any = true;
        }
    }
    return kept;
}

struct Write {
    double* xy;
    uint64_t at;
    __device__ void operator()(Point p) {
        xy[2 * at] = p.x;
        xy[2 * at + 1] = p.y;
        ++at;
    }
};

// Per ring curve (every ring of every row with rings): its kind, a whole
// curve's points (0 otherwise) and the weight of a whole curve with points
// or of a clipped one.
__global__ void curves_kernel(Operands op, const double* clips, const uint64_t* row_curves,
                              uint64_t curves, uint8_t* kind, uint64_t* points, int8_t* weights) {
    for (uint64_t c = thread_index(); c < curves; c += thread_count()) {
        if (c == 0) points[curves] = 0;
        const CurveRing r = curve_ring(op, row_curves, op.rows, c);
        const Kind k = kind_of(r, clips);
        const uint64_t n = k == kWhole ? whole_points<Write>(r, nullptr) : 0;
        kind[c] = k;
        points[c] = n;
        weights[c] = n || k == kClipped ? weight_of(r) : int8_t(0);
    }
}

__global__ void write_whole_kernel(Operands op, const uint64_t* row_curves, uint64_t curves,
                                   const uint64_t* points, double* xy) {
    for (uint64_t c = thread_index(); c < curves; c += thread_count()) {
        if (points[c + 1] == points[c]) continue;
        const CurveRing r = curve_ring(op, row_curves, op.rows, c);
        Write write{xy, points[c]};
        whole_points(r, &write);
    }
}

constexpr int kWarps = kThreads / 32;

__device__ void expand(Box& box, Point p) {
    box = {fmin(box.min_x, p.x), fmin(box.min_y, p.y), fmax(box.max_x, p.x),
           fmax(box.max_y, p.y)};
}

__device__ double warp_min(double v) {
    for (int o = 16; o; o >>= 1) v = fmin(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ double warp_max(double v) {
    for (int o = 16; o; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// The XY box of every row (+-inf when not NONEMPTY). A warp per row, its
// lanes striding over the row's points.
__global__ void boxes_kernel(GeometryColumn zones, double* boxes) {
    const int lane = int(threadIdx.x % 32);
    const uint64_t warps = uint64_t(gridDim.x) * kWarps;
    for (uint64_t row = thread_index() / 32; row < zones.rows; row += warps) {
        Box box{INFINITY, INFINITY, -INFINITY, -INFINITY};
        if (zones.states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            const uint64_t begin = zones.ring_coordinates[zones.part_rings[zones.row_parts[row]]];
            const uint64_t end = zones.ring_coordinates[zones.part_rings[zones.row_parts[row + 1]]];
            for (uint64_t v = begin + lane; v < end; v += 32) {
                expand(box, {zones.coordinates[4 * v], zones.coordinates[4 * v + 1]});
            }
        }
        box = {warp_min(box.min_x), warp_min(box.min_y), warp_max(box.max_x),
               warp_max(box.max_y)};
        if (lane == 0) {
            boxes[4 * row] = box.min_x;
            boxes[4 * row + 1] = box.min_y;
            boxes[4 * row + 2] = box.max_x;
            boxes[4 * row + 3] = box.max_y;
        }
    }
}



// Launchers.
inline void row_boxes(const GeometryColumn& zones, double* boxes, cudaStream_t stream) {
    if (!zones.rows) return;
    boxes_kernel<<<grid(zones.rows, kWarps), kThreads, 0, stream>>>(zones, boxes);
}
inline void curves(const Operands& operands, const double* clips, const uint64_t* row_curves,
                   uint64_t curves, uint8_t* kind, uint64_t* points, int8_t* weights,
                   cudaStream_t stream) {
    if (!curves) {
        cudaMemsetAsync(points, 0, sizeof(uint64_t), stream);
        return;
    }
    curves_kernel<<<grid(curves), kThreads, 0, stream>>>(operands, clips, row_curves, curves, kind,
                                                         points, weights);
}
inline void write_whole(const Operands& operands, const uint64_t* row_curves, uint64_t curves,
                        const uint64_t* points, double* xy, cudaStream_t stream) {
    if (!curves) return;
    write_whole_kernel<<<grid(curves), kThreads, 0, stream>>>(operands, row_curves, curves, points,
                                                              xy);
}

}  // namespace overlay_reference
