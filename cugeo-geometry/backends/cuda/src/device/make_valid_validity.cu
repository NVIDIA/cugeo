// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A polygon's interior is one face: its right-interior edges lie on one
// clockwise minimal ring. Self-touching rings are invalid; containment tests
// use exact orientation and need no snapping. A ring's containment candidates
// come from a box tree over the rings of its subject, built only for subjects
// with two or more rings.
#include "make_valid_internal.cuh"

namespace cugeo_geometry_cuda::make_valid::detail {

using region_union::detail::Box;
using region_union::detail::SegmentIndex;

namespace {

namespace rud = cugeo_geometry_cuda::region_union::detail;
namespace planar = cugeo_geometry_cuda::geometry::planar;
using segments::thread_count;
using segments::thread_index;

__device__ bool same_node(const End& a, const End& b) {
    return a.row == b.row && a.x == b.x && a.y == b.y;
}

struct RingOf {
    const uint64_t* edge_curve;
    const uint64_t* curve_ring;
    __device__ uint64_t operator()(uint64_t directed) const {
        return curve_ring[edge_curve[directed >> 1]];
    }
};

// The node group holding star entry i: [first, last).
__device__ void group_of(const End* star, uint64_t count, uint64_t i, uint64_t& first,
                         uint64_t& last) {
    first = i;
    while (first > 0 && same_node(star[first - 1], star[i])) --first;
    last = i + 1;
    while (last < count && same_node(star[last], star[i])) ++last;
}

// partner[i] = the other entry of entry i's ring at its node (kNone64 when
// the ring has no other); a ring with more than 2 entries passes the node
// twice.
__global__ void partners_kernel(const End* star, uint64_t count, RingOf ring_of,
                                uint32_t* invalid, uint64_t* partner) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        uint64_t first = 0, last = 0;
        group_of(star, count, i, first, last);
        const uint64_t mine = ring_of(star[i].edge);
        uint64_t other = kNone64, same = 0;
        for (uint64_t m = first; m < last; ++m) {
            if (m == i || ring_of(star[m].edge) != mine) continue;
            ++same;
            other = m;
        }
        partner[i] = other;
        if (same > 1) atomicOr(invalid + star[i].row, uint32_t(kSelfTouch));
    }
}

// Two rings cross at a node when one of them has exactly one entry between
// the two of the other.
__global__ void crossings_kernel(const End* star, uint64_t count, const uint64_t* partner,
                                 uint32_t* invalid) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        const uint64_t j = partner[i];
        if (j == kNone64 || j < i) continue;
        for (uint64_t m = i + 1; m < j; ++m) {
            const uint64_t q = partner[m];
            if (q != kNone64 && (q < i || q > j)) {
                atomicOr(invalid + star[i].row, uint32_t(kRingsCross));
                break;
            }
        }
    }
}

__global__ void proper_kernel(Lines curves, const uint8_t* proper, uint32_t* invalid) {
    for (uint64_t c = thread_index(); c < curves.lines; c += thread_count())
        if (proper[c]) atomicOr(invalid + curves.row_of(c), uint32_t(kCrossing));
}

// The edges of every polygon with its interior on their right: the
// clockwise minimal rings they lie on, least and greatest.
__global__ void faces_kernel(Arrangement a, RingOf ring_of, SubjectRings rings,
                             const uint32_t* invalid, uint64_t* low, uint64_t* high) {
    for (uint64_t d = thread_index(); d < a.directed; d += thread_count()) {
        const uint64_t g = ring_of(d);
        if (invalid[rings.subject[g]]) continue;
        const bool forward = (d & 1) == 0, ccw = rings.ccw[g] != 0;
        const bool interior_right = rings.shell[g] ? forward != ccw : forward == ccw;
        if (!interior_right) continue;
        const uint64_t r = a.ring_of_label[a.min_label[d]];
        if (a.rings[r].hole) continue;
        const uint64_t p = rings.polygon[g];
        atomicMin(reinterpret_cast<unsigned long long*>(low + p),
                  static_cast<unsigned long long>(r));
        atomicMax(reinterpret_cast<unsigned long long*>(high + p),
                  static_cast<unsigned long long>(r));
    }
}

__global__ void interior_kernel(SubjectRings rings, const uint64_t* low, const uint64_t* high,
                                uint32_t* invalid) {
    for (uint64_t g = thread_index(); g < rings.count; g += thread_count()) {
        if (!rings.shell[g] || rings.curve_of[g] == kNone64) continue;
        const uint64_t p = rings.polygon[g];
        if (low[p] == kNone64 || low[p] != high[p])
            atomicOr(invalid + rings.subject[g], uint32_t(kInterior));
    }
}

__global__ void first_edges_kernel(const uint64_t* edge_curve, uint64_t edges,
                                   uint64_t* curve_edge) {
    for (uint64_t e = thread_index(); e < edges; e += thread_count())
        atomicMin(reinterpret_cast<unsigned long long*>(curve_edge + edge_curve[e]),
                  static_cast<unsigned long long>(e));
}

// Curve c as the segment (2c, 2c + 1), the diagonal of its box, so the
// segment index over these lines is a box tree of each subject's curves.
__global__ void diagonals_kernel(Lines curves, Point* xy, uint64_t* line_points,
                                 uint64_t* line_of) {
    for (uint64_t c = thread_index(); c <= curves.lines; c += thread_count()) {
        line_points[c] = 2 * c;
        if (c == curves.lines) continue;
        Point lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
        for (uint64_t v = curves.line_points[c]; v < curves.line_points[c + 1]; ++v) {
            const Point p = curves.xy[v];
            lo = {fmin(lo.x, p.x), fmin(lo.y, p.y)};
            hi = {fmax(hi.x, p.x), fmax(hi.y, p.y)};
        }
        xy[2 * c] = lo;
        xy[2 * c + 1] = hi;
        line_of[2 * c] = line_of[2 * c + 1] = c;
    }
}

// The diagonal of every curve whose subject has another curve to search.
struct SharedDiagonal {
    Lines curves;
    __device__ bool operator()(uint64_t v) const {
        if (v & 1) return false;
        const uint64_t row = curves.row_of(v / 2);
        return curves.row_lines[row + 1] - curves.row_lines[row] > 1;
    }
};

enum Location : int { kExterior = 0, kInterior = 1, kBoundary = 2 };

// Where p lies against curve x's ring: the crossing-number fold of its
// segments (planar::RayCrossings), by one thread; the first segment p lies
// on ends the scan.
__device__ Location locate(const Lines& curves, uint64_t x, Point p) {
    planar::RayCrossings ray;
    for (uint64_t v = curves.line_points[x]; v + 1 < curves.line_points[x + 1]; ++v) {
        ray.add(curves.xy[v], curves.xy[v + 1], p);
        if (ray.on) return kBoundary;
    }
    return (ray.crossings & 1u) ? kInterior : kExterior;
}

// Whether ring g's first direction at its first point (star entry `at`)
// enters ring x (input ring gx) there: x's two entries at the node bound
// its interior counterclockwise from its next point to its previous one
// when x is counterclockwise, else from its previous one to its next.
__device__ bool enters(const End* star, uint64_t count, uint64_t at, uint64_t gx, bool x_ccw,
                       RingOf ring_of, bool& found) {
    uint64_t first = 0, last = 0;
    group_of(star, count, at, first, last);
    uint64_t next = kNone64, previous = kNone64;
    for (uint64_t m = first; m < last; ++m) {
        if (ring_of(star[m].edge) != gx) continue;
        if (star[m].edge & 1) previous = m;
        else next = m;
    }
    found = next != kNone64 && previous != kNone64;
    if (!found) return false;
    const uint64_t k = last - first;
    auto cyclic = [&](uint64_t from, uint64_t to) { return (to + k - from) % k; };
    return x_ccw ? cyclic(next, at) < cyclic(next, previous)
                 : cyclic(previous, at) < cyclic(previous, next);
}

// The curves of p's subject whose boxes hold p are those the index visits
// (relative_box is outward, so it drops none) that the binary64 box test
// keeps; the sums and the failure flag do not depend on their order. A
// curve of a subject with no other curve is in no tree and visits none.
__global__ void nesting_kernel(Lines curves, const uint64_t* curve_ring, SubjectRings rings,
                               const Point* box, SegmentIndex index, const uint64_t* curve_edge,
                               Arrangement a, RingOf ring_of, uint32_t* invalid) {
    for (uint64_t c = thread_index(); c < curves.lines; c += thread_count()) {
        const uint64_t g = curve_ring[c];
        const uint64_t j = rings.subject[g];
        if (invalid[j] || curve_edge[c] == kNone64) continue;
        const Point p = curves.xy[curves.line_points[c]];
        const uint64_t at = a.star_at[2 * curve_edge[c]];
        long long own = 0, other = 0;
        bool failed = false;
        if (index.row_root) {
            const Box query = rud::relative_box(index.row_origin[j], p.x, p.y, p.x, p.y);
            rud::for_each_segment(
                index, j, [&](const Box& node) { return rud::box_meets(node, query); },
                [&](uint32_t, uint32_t vertex) {
                    const uint64_t x = vertex / 2;
                    const Point lo = box[2 * x], hi = box[2 * x + 1];
                    if (x == c || p.x < lo.x || p.x > hi.x || p.y < lo.y || p.y > hi.y) return;
                    const uint64_t gx = curve_ring[x];
                    const Location where = locate(curves, x, p);
                    bool inside = where == kInterior;
                    if (where == kBoundary) {
                        bool found = false;
                        inside = enters(a.star, a.directed, at, gx, rings.ccw[gx] != 0, ring_of,
                                        found);
                        failed |= !found;
                    }
                    if (!inside) return;
                    const long long w = rings.shell[gx] ? 1 : -1;
                    if (rings.polygon[gx] == rings.polygon[g]) own += w;
                    else other += w;
                });
        }
        if (failed || own != (rings.shell[g] ? 0 : 1) || other != 0)
            atomicOr(invalid + j, uint32_t(kNesting));
    }
}

}  // namespace

int mark_crossings(const Lines& curves, const uint8_t* proper, uint32_t* invalid,
                   cudaStream_t stream, uint64_t* launches) {
    if (!curves.lines) return 0;
    proper_kernel<<<grid(curves.lines), kThreads, 0, stream>>>(curves, proper, invalid);
    ++*launches;
    return int(cudaGetLastError());
}

int check_validity(const Request& request, const SubjectRings& rings, const Lines& curves,
                   const uint64_t* curve_ring, const Edges& edges, const Arrangement& arrangement,
                   const Subjects& subjects, Workspace& ws) {
    (void)request;
    if (!arrangement.directed) return 0;
    const auto stream = ws.stream;
    Scope scope(ws);
    const RingOf ring_of{edges.edge_curve, curve_ring};
    const uint64_t count = arrangement.directed;
    auto* partner = scope.get<uint64_t>(count);
    partners_kernel<<<grid(count), kThreads, 0, stream>>>(arrangement.star, count, ring_of,
                                                          subjects.invalid, partner);
    crossings_kernel<<<grid(count), kThreads, 0, stream>>>(arrangement.star, count, partner,
                                                           subjects.invalid);
    ws.launches += 2;
    const uint64_t polygons = subjects.polygons;
    auto* low = scope.get<uint64_t>(polygons);
    auto* high = scope.get<uint64_t>(polygons);
    if (cudaMemsetAsync(low, 0xff, polygons * sizeof(uint64_t), stream) != cudaSuccess ||
        cudaMemsetAsync(high, 0, polygons * sizeof(uint64_t), stream) != cudaSuccess)
        return int(cudaGetLastError());
    faces_kernel<<<grid(count), kThreads, 0, stream>>>(arrangement, ring_of, rings,
                                                       subjects.invalid, low, high);
    interior_kernel<<<grid(rings.count), kThreads, 0, stream>>>(rings, low, high,
                                                                subjects.invalid);
    ws.launches += 2;
    auto* curve_edge = scope.get<uint64_t>(curves.lines);
    if (cudaMemsetAsync(curve_edge, 0xff, curves.lines * sizeof(uint64_t), stream) != cudaSuccess)
        return int(cudaGetLastError());
    first_edges_kernel<<<grid(edges.count), kThreads, 0, stream>>>(edges.edge_curve, edges.count,
                                                                   curve_edge);
    ++ws.launches;
    // 2 curves.lines < 2^31: every curve has 2 or more of the curves' points
    // (at most 2^31 - 1), so the index is usable. A subject of one curve has
    // none to search, so its curve joins no tree.
    auto* starts = scope.get<uint32_t>(curves.lines);
    uint64_t shared = 0;
    {
        Scope selection(ws);
        auto* selected = selection.get<uint64_t>(1);
        if (int s = segments::select_indices(2 * curves.lines, SharedDiagonal{curves}, starts,
                                             selected, ws, shared))
            return s;
    }
    Point* box = nullptr;
    SegmentIndex index;
    if (shared) {
        box = scope.get<Point>(2 * curves.lines);
        auto* line_points = scope.get<uint64_t>(curves.lines + 1);
        auto* line_of = scope.get<uint64_t>(2 * curves.lines);
        diagonals_kernel<<<grid(curves.lines + 1), kThreads, 0, stream>>>(curves, box, line_points,
                                                                          line_of);
        ++ws.launches;
        const Lines diagonals{box,         line_points,  curves.row_lines, line_of,
                              curves.rows, curves.lines, 2 * curves.lines};
        if (int s = rud::build_segment_index(diagonals, starts, uint32_t(shared), scope, index))
            return s;
        if (!index.usable) return int(cudaErrorInvalidValue);
    }
    nesting_kernel<<<grid(curves.lines), kThreads, 0, stream>>>(
        curves, curve_ring, rings, box, index, curve_edge, arrangement, ring_of, subjects.invalid);
    ++ws.launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::make_valid::detail
