// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the location, against one row, of a probe leaving a point x of that
// row's boundary (region_relate.cuh's symbolic probe: x moved toward t, then
// turned to one side), read from the row's segments through x alone. Each
// such segment sends one or two rays out of x; the probe lies just clockwise
// of the first ray met turning counterclockwise from it, so it is on that
// ray's right side. One warp gathers the rays with a point query over the
// block topology of region_region_warp.cuh.
// Does not own: which probes to ask or the verdict they feed
// (region_relate_warp.cuh), ring orientation (derived per index by the
// cursor), or locating points off the boundary (crossing number,
// region_relate_warp.cuh).
//
// For a valid polygon (OGC) every segment separates the interior from the
// exterior next to it, so the open sector between two angularly adjacent
// rays has one location: the side of either bounding ray. That answer is
// what the crossing number of the probe gives, without walking the row: a
// point query visits only the blocks whose box holds x. A LineString holds
// the probe exactly when one of its rays at x heads the probe's way, for any
// LineString, self-crossing ones included. Every sign is exact
// (region_region::orient and region_relate::sum_of_products on input
// coordinates). For an invalid polygon the answer follows the first ray
// (ties: the lowest segment), except at a kUncheckedHole ray when the
// caller checks holes.

#include "region_relate.cuh"
#include "region_region_warp.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::region_relate_rays {

using region_region::OrientationSupport;
using region_region_warp::kFullMask;
namespace rw = region_region_warp;

// Ring orientation bytes, derived per index. The low two bits: the
// polygon's interior lies to the left of the ring's directed edges (a
// counterclockwise shell or a clockwise hole), to the right, or the
// orientation was out of envelope. kUncheckedHole marks a hole of a row not
// declared VALID: beside a nested or overlapping hole the side of its edges
// that orientation names interior can lie outside the polygon, so a probe
// whose nearest ray is such a hole's is located by crossing number.
enum RingSide : uint8_t { kInteriorRight = 0, kInteriorLeft = 1, kRingSideUnknown = 2 };
constexpr uint8_t kUncheckedHole = 4;

__device__ __forceinline__ RingSide side_of(uint8_t ring_side) {
    return RingSide(ring_side & 3u);
}

enum class Loc : uint8_t { exterior, boundary, interior, refused };

// The last index i in [low, high) with offsets[i] <= value (offsets
// ascending, offsets[low] <= value).
__device__ __forceinline__ uint64_t owner(const uint64_t* offsets, uint64_t low, uint64_t high,
                                          uint64_t value) {
    while (high - low > 1) {
        const auto middle = low + (high - low) / 2;
        if (offsets[middle] <= value) low = middle;
        else high = middle;
    }
    return low;
}

// The ring of row `row` holding vertex `vertex`.
__device__ inline uint64_t ring_of(const RegionView& regions, uint64_t row, uint64_t vertex) {
    return owner(regions.ring_coordinates, regions.part_rings[regions.row_parts[regions.operand_rows.offset(row, false)]],
                 regions.part_rings[regions.row_parts[regions.operand_rows.offset(row, true)]], vertex);
}

// A probe leaving (x, y) toward (tx, ty), turned left (+1), right (-1) or
// not at all (0). (tx, ty) differs from (x, y).
struct Probe {
    double x, y, tx, ty;
    int side;
};

// A ray out of the query point toward (tx, ty), the far end of segment
// (end - 1, end) or its near end.
struct Ray {
    double tx, ty;
    uint64_t end;
    bool interior_left;
    bool unchecked = false;  // a ray of a kUncheckedHole ring
};

// Counterclockwise order from the probe: 0 rays it has just turned past
// (side -1, same heading), 1 rays to its left, 2 the opposite heading, 3
// rays to its right, 4 rays it has turned away from (side +1, same
// heading). A heading-on ray of an unturned probe takes 0: the probe lies
// on it.
__device__ __forceinline__ int quadrant(const Probe& p, double rx, double ry,
                                        OrientationSupport& support) {
    if (rx == p.tx && ry == p.ty) return p.side > 0 ? 4 : 0;
    const auto turn = region_region::orient(p.x, p.y, p.tx, p.ty, rx, ry);
    if (turn.support != OrientationSupport::supported) support = turn.support;
    if (turn.sign > 0) return 1;
    if (turn.sign < 0) return 3;
    const auto heading = region_relate::sum_of_products(p.tx, p.x, rx, p.x, p.ty, p.y, ry, p.y);
    if (heading.support != OrientationSupport::supported) support = heading.support;
    if (heading.sign < 0) return 2;
    return p.side > 0 ? 4 : 0;
}

// The first ray met turning counterclockwise from a probe so far.
struct Nearest {
    int quadrant = 5;  // none yet
    Ray ray{};
};

__device__ __forceinline__ void consider(const Probe& p, const Ray& r, Nearest& nearest,
                                         OrientationSupport& support) {
    const int q = quadrant(p, r.tx, r.ty, support);
    bool before = q < nearest.quadrant;
    if (q == nearest.quadrant) {
        int order = 0;
        if (q == 1 || q == 3) {
            const auto turn = region_region::orient(p.x, p.y, nearest.ray.tx, nearest.ray.ty,
                                                    r.tx, r.ty);
            if (turn.support != OrientationSupport::supported) support = turn.support;
            order = turn.sign;  // < 0: r is clockwise of the nearest so far, so met first
        }
        before = order < 0 || (order == 0 && r.end < nearest.ray.end);
    }
    if (before) nearest = {q, r};
}

constexpr int kMaxProbes = 2;

// Locations of `count` probes leaving (x, y) against row `row` of `side`:
// areal with its ring orientations `ring_sides`, or linear (null). `found`
// reports whether any segment of the row passes through (x, y) with a
// length; when none does the locations are not set. With `check_holes`,
// bit i of `undecided` is set when probe i's nearest ray is a
// kUncheckedHole ring's and the probe is off the boundary; its location is
// then not set. Warp-uniform.
__device__ inline bool locate_near(const rw::Side& side, uint64_t row, const uint8_t* ring_sides,
                                   double x, double y, const Probe* probes, int count,
                                   bool check_holes, Loc* located, unsigned& undecided,
                                   unsigned lane) {
    undecided = 0;
    const auto& regions = side.regions;
    const auto span = rw::row_span(regions, row);
    Nearest nearest[kMaxProbes];
    bool found = false;
    bool refused = false;
    auto support = OrientationSupport::supported;
    if (span.end - span.begin >= 2) {
        const Box point = point_box(x, y);
        rw::each_block(
            side.topology, span.begin / rw::kBlock, (span.end - 2) / rw::kBlock, lane,
            [&](Box box) { return overlaps(box, point); },
            [&](uint64_t block, Box) {
                const uint64_t v = block * rw::kBlock + 1 + lane;
                Ray rays[2] = {};
                int n = 0;
                bool unknown = false;
                if (rw::segment_in(side.topology, span, v)) {
                    const double px = xy(regions, v - 1, 0), py = xy(regions, v - 1, 1);
                    const double qx = xy(regions, v, 0), qy = xy(regions, v, 1);
                    auto on_support = OrientationSupport::supported;
                    const bool degenerate = px == qx && py == qy;
                    if (!degenerate && overlaps(merge(point_box(px, py), point_box(qx, qy)), point) &&
                        region_region::point_on_segment(x, y, px, py, qx, qy, on_support)) {
                        bool left = false, unchecked = false;
                        if (ring_sides) {
                            const auto ring_side = ring_sides[ring_of(regions, row, v)];
                            unknown = side_of(ring_side) == kRingSideUnknown;
                            left = side_of(ring_side) == kInteriorLeft;
                            unchecked = (ring_side & kUncheckedHole) != 0;
                        }
                        if (qx != x || qy != y) rays[n++] = {qx, qy, v, left, unchecked};
                        if (px != x || py != y) rays[n++] = {px, py, v, !left, unchecked};
                    }
                    if (on_support != OrientationSupport::supported) unknown = true;
                }
                refused = rw::any(unknown);
                if (refused) return true;
                auto holders = __ballot_sync(kFullMask, n > 0);
                found |= holders != 0;
                while (holders) {
                    const unsigned owner = __ffs(holders) - 1;
                    holders &= holders - 1;
                    const int rays_here = __shfl_sync(kFullMask, n, owner);
                    for (int k = 0; k < rays_here; ++k) {
                        const Ray r{__shfl_sync(kFullMask, rays[k].tx, owner),
                                    __shfl_sync(kFullMask, rays[k].ty, owner),
                                    __shfl_sync(kFullMask, rays[k].end, owner),
                                    __shfl_sync(kFullMask, rays[k].interior_left, owner) != 0,
                                    __shfl_sync(kFullMask, rays[k].unchecked, owner) != 0};
                        for (int i = 0; i < count; ++i) consider(probes[i], r, nearest[i], support);
                    }
                }
                return false;
            });
    }
    if (refused || support != OrientationSupport::supported) {
        for (int i = 0; i < count; ++i) located[i] = Loc::refused;
        return true;
    }
    if (!found) return false;
    for (int i = 0; i < count; ++i) {
        const auto& n = nearest[i];
        if (n.quadrant == 0 && probes[i].side == 0) located[i] = Loc::boundary;
        else if (!ring_sides) located[i] = Loc::exterior;
        else if (check_holes && n.ray.unchecked) undecided |= 1u << i;
        else located[i] = n.ray.interior_left ? Loc::exterior : Loc::interior;
    }
    return true;
}

}  // namespace cugeo_geometry_cuda::geometry::region_relate_rays
