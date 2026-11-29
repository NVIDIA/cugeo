// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#include "spherical_arc.cuh"

namespace cugeo_geometry_cuda::geometry::spherical_ring {

enum class Location { outside, inside, boundary, unresolved, antipodal, collapsed, invalid };

namespace detail {

using spherical_arc::LonLat;
using spherical_arc::State;
using spherical_arc::detail::Bound;
using spherical_arc::detail::Position;
using spherical_arc::detail::Vec;
using V = Vec<Bound>;

struct PackedVertices {
    const double* coordinates;
    uint64_t size;
    __device__ LonLat operator()(uint64_t row) const {
        return {coordinates[4*row], coordinates[4*row+1]};
    }
};

__device__ inline int sign(Bound x) {
    return x.lo > 0 ? 1 : x.hi < 0 ? -1 : 0;
}

__device__ inline V pivot(V a, V b, Bound weight) {
    return {a.x + weight*b.x, a.y + weight*b.y, a.z + weight*b.z};
}

__device__ inline Bound divide(Bound x, Bound positive) {
    const double lower = x.lo < 0 ? positive.lo : positive.hi;
    const double upper = x.hi > 0 ? positive.lo : positive.hi;
    return {__ddiv_rd(x.lo, lower), __ddiv_ru(x.hi, upper)};
}

// atan(t) = pi/4 + atan((t-1)/(t+1)) for 1/2 < t <= 1.
// The alternating series then uses |t| <= 1/2; its first omitted
// term is at most (1/2)^59/59 < 2^-64.
__device__ inline Bound atan_small(Bound t) {
    Bound term = t;
    Bound result = term;
    const Bound minus_square = -(t*t);
    for (int degree = 3; degree <= 57; degree += 2) {
        term = term * minus_square;
        result = result + divide(term, Bound(degree));
    }
    return result + Bound(-0x1p-64, 0x1p-64);
}

__device__ inline Bound angle_corner(double y, double x) {
    const Bound pi(0x1.921fb54442d18p+1, 0x1.921fb54442d19p+1);
    const double ax = fabs(x);
    const double ay = fabs(y);
    const Bound ratio = divide(Bound(fmin(ax, ay)), Bound(fmax(ax, ay)));
    const Bound quarter = pi*Bound(0.25);
    const Bound base = ratio.hi <= 0.5
        ? atan_small(ratio)
        : quarter + atan_small(divide(ratio - Bound(1), ratio + Bound(1)));
    const Bound first = ay > ax ? pi*Bound(0.5) - base : base;
    const Bound unsigned_angle = x < 0 ? pi - first : first;
    return y < 0 ? -unsigned_angle : unsigned_angle;
}

static __device__ __noinline__ Bound turn(V vertex, V previous, V next) {
    using namespace spherical_arc::detail;
    const Bound x = dot(previous,next);
    const Bound y = dot(vertex,cross(previous,next));
    if (x.lo <= 0 && sign(y) == 0) {
        // The box may meet the origin or the negative real axis, where atan2
        // has a jump. Treat the turning direction as unproved.
        return {-INFINITY, INFINITY};
    }
    const Bound corners[] = {angle_corner(y.lo, x.lo), angle_corner(y.lo, x.hi),
                             angle_corner(y.hi, x.lo), angle_corner(y.hi, x.hi)};
    Bound angle = corners[0];
    for (int i = 1; i < 4; ++i) {
        angle.lo = fmin(angle.lo, corners[i].lo);
        angle.hi = fmax(angle.hi, corners[i].hi);
    }
    return angle;
}

// Only strict membership proves a transverse crossing. A ray through a
// vertex is retried from a different interior point of the pivot edge.
__device__ inline int strict_membership(V q, V a, V b, V normal) {
    using namespace spherical_arc::detail;
    const Bound first = dot(cross(a,q),normal);
    const Bound second = dot(cross(q,b),normal);
    if (first.hi < 0 || second.hi < 0) return -1;
    return first.lo > 0 && second.lo > 0 ? 1 : 0;
}

__device__ inline int crossings(V start, V end, V ray, V a, V b) {
    using namespace spherical_arc::detail;
    const int side_a = sign(dot(ray,a));
    const int side_b = sign(dot(ray,b));
    if (side_a != 0 && side_a == side_b) return 0;
    const V edge = cross(a,b);
    const V hit = cross(ray,edge);
    if (!nonzero(hit)) return -1;
    int count = 0;
    const V intersections[] = {hit, neg(hit)};
    for (V q : intersections) {
        const int along_ray = strict_membership(q,start,end,ray);
        const int along_edge = strict_membership(q,a,b,edge);
        if (along_ray < 0 || along_edge < 0) continue;
        if (along_ray == 0 || along_edge == 0) return -1;
        ++count;
    }
    return count;
}

template<class Vertices>
__device__ Location trace(Vertices vertices, Position query, V start, uint64_t skip, bool inside) {
    using namespace spherical_arc::detail;
    const V ray = cross(start, query.box);
    Position prior = position(vertices(0));
    for (uint64_t i = 1; i < vertices.size; ++i) {
        const Position current = position(vertices(i));
        if (same(prior.ll, current.ll)) continue;
        if (i != skip) {
            const int hits = crossings(start, query.box, ray, prior.box, current.box);
            if (hits < 0) return Location::unresolved;
            inside ^= (hits & 1) != 0;
        }
        prior = current;
    }
    return inside ? Location::inside : Location::outside;
}

template<class Vertices>
__device__ Location locate_in_hemisphere(Vertices vertices, Position query, bool north) {
    if (north ? query.ll.lat <= 0. : query.ll.lat >= 0.) return Location::outside;
    // The opposite hemisphere is outside the smaller side. Start away
    // from the equator so a crossing stays separated from both endpoints.
    // Each vertex can exclude at most two points of this latitude circle.
    for (uint64_t i = 0; i < vertices.size; ++i) {
        for (double offset : {0., 0.5}) {
            const double longitude = remainder(query.ll.lon - 45. + 90. * (i + offset) / vertices.size, 360.);
            const auto start = spherical_arc::detail::position({longitude, north ? -45. : 45.}).box;
            const auto location = trace(vertices, query, start, 0, false);
            if (location != Location::unresolved) return location;
        }
    }
    return Location::unresolved;
}

} // namespace detail

/// Locate a normalized Point in the smaller side of a simple closed ring of
/// minor great-circle arcs. The vertex accessor returns only X and Y in
/// degrees and includes the closing vertex. Empty/NULL rings and intersections
/// between polygon rings are handled by the caller. Antipodal edges and
/// inconclusive membership have distinct states. Performs no
/// allocation or synchronization. Work is O(N) for a transverse ray and
/// O(N^2) when retrying possible vertex hits, with O(1) local storage.
template<class Vertices>
static __device__ __noinline__ Location locate(spherical_arc::LonLat query, Vertices positions) {
    const uint64_t size = positions.size;
    using namespace detail;
    using namespace spherical_arc::detail;
    if (size < 4 || !valid(query)) return Location::invalid;
    bool north = true, south = true;
    for (uint64_t i = 0; i < size; ++i) {
        const auto vertex = positions(i);
        if (!valid(vertex)) return Location::invalid;
        north &= vertex.lat > 0.;
        south &= vertex.lat < 0.;
    }
    Position begin = position(positions(0));
    Position prior = begin;
    const Position p = position(query);
    V first_normal{}, previous_normal{}, anchor_a{}, anchor_b{};
    Bound rotation(0);
    uint64_t anchor_index = 0;
    int anchor_side = 0;
    uint64_t edge_count = 0;
    bool boundary = same(p.ll,begin.ll);
    bool boundary_uncertain = false;
    for (uint64_t i = 1; i < size; ++i) {
        const Position current = position(positions(i));
        if (same(prior.ll,current.ll)) continue;
        const Arc edge = arc(prior,current);
        if (edge.state == State::antipodal) return Location::antipodal;
        if (edge.state == State::unresolved) return Location::unresolved;
        const int location = point_topology(p,edge);
        boundary |= location > 0;
        boundary_uncertain |= location == 0;
        if (edge_count == 0) first_normal = edge.bn;
        else rotation = rotation + turn(prior.box,previous_normal,edge.bn);
        if (anchor_index == 0) {
            anchor_side = sign(dot(p.box,edge.bn));
            if (anchor_side != 0) {
                anchor_a = prior.box;
                anchor_b = current.box;
                anchor_index = i;
            }
        }
        ++edge_count;
        previous_normal = edge.bn;
        prior = current;
    }
    if (!same(begin.ll,prior.ll)) return Location::invalid;
    if (boundary) return Location::boundary;
    if (edge_count < 3) return boundary_uncertain ? Location::unresolved : Location::collapsed;
    // Gauss–Bonnet gives rotation = 2*pi - area of the left side.
    const int orientation = sign(rotation + turn(begin.box,previous_normal,first_normal));
    if (orientation == 0) {
        if ((north || south) && !boundary_uncertain) return locate_in_hemisphere(positions, p, north);
        return Location::unresolved;
    }
    if (anchor_index == 0) return Location::unresolved;
    const bool start_inside = orientation == anchor_side;
    // A nonparallel ray from this edge can hit a given vertex at most once
    // as the pivot varies. Try distinct points strictly inside the edge.
    for (uint64_t attempt = 0; attempt < size; ++attempt) {
        const double weight = static_cast<double>(attempt) + 1.0;
        const V start = pivot(anchor_a,anchor_b,Bound(weight));
        const auto location = trace(positions, p, start, anchor_index, start_inside);
        if (location != Location::unresolved) return location;
    }
    return Location::unresolved;
}

/// Locate a normalized Point against the closed shell and holes of a
/// nonempty polygon. Each ring accessor supplies its size and X/Y vertices
/// and is read once, in shell then hole order. The boundaries remain in
/// the polygon. A collapsed shell has only boundary geometry. A collapsed
/// hole excludes no interior.
template<class NextRing>
__device__ inline Location locate_polygon(spherical_arc::LonLat query, uint64_t rings, NextRing next) {
    if (rings == 0) return Location::invalid;
    for (uint64_t ring = 0; ring < rings; ++ring) {
        const auto location = locate(query, next(ring));
        if (ring == 0) {
            if (location != Location::inside) return location;
        } else if (location != Location::outside && location != Location::collapsed) {
            return location == Location::inside ? Location::outside : location;
        }
    }
    return Location::inside;
}

/// GeometryColumn stores X,Y,Z,M slots and a trailing ring coordinate offset.
__device__ inline Location locate_polygon(spherical_arc::LonLat query, const double* coordinates,
                                           const uint64_t* ring_offsets, uint64_t rings) {
    return locate_polygon(query, rings, [&](uint64_t ring) {
        const uint64_t start = ring_offsets[ring], end = ring_offsets[ring+1];
        return detail::PackedVertices{coordinates + 4*start, end-start};
    });
}

} // namespace cugeo_geometry_cuda::geometry::spherical_ring
