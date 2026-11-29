// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../io/wkb_vertex.cuh"
#include "../geometry/distance.cuh"
#include "../geometry/point_geography.cuh"
#include "../geometry/spherical_arc_threshold.cuh"
#include "../geometry/spheroid_arc.cuh"
#include "../geometry/spheroid_axis_threshold.cuh"
#include "../geometry/spherical_ring.cuh"

namespace cugeo_geometry_cuda::geometry::geographic_rows {

using spherical_arc::LonLat;
using spherical_ring::Location;

struct Vertices {
    const double* packed = nullptr;
    wkb::VertexSpan encoded{};
    uint64_t size = 0;
    uint64_t stride = 4;

    __device__ LonLat operator()(uint64_t i) const {
        if (packed) return {packed[stride * i], packed[stride * i + 1]};
        LonLat point{};
        return encoded.xy(i, point.lon, point.lat) ? point : LonLat{NAN, NAN};
    }

    __device__ uint64_t edges() const { return size > 1 ? size - 1 : size; }
    __device__ LonLat end(uint64_t edge) const { return (*this)(size > 1 ? edge + 1 : edge); }
};

// A single nonempty Point, LineString or Polygon. Each polygon sequence holds
// one whole ring, including its closing coordinate. Row owners retain storage.
struct Part {
    const double* coordinates = nullptr;
    const uint64_t* rings = nullptr;
    uint64_t stride = 4;
    wkb::SequenceCursor encoded{};
    uint64_t sequences = 0;
    distance::PartKind kind = distance::kPoint;

    __device__ Vertices next(uint64_t i) {
        if (coordinates) {
            const uint64_t first = rings ? rings[i] : 0;
            const uint64_t size = rings ? rings[i + 1] - first : 1;
            return {coordinates + stride * first, {}, size, stride};
        }
        wkb::VertexSpan span{};
        if (encoded.next(span) != wkb::SequenceStep::Sequence) return {};
        return {nullptr, span, span.count};
    }
};

// The provider has validated the row index and established NONEMPTY state.
// The owner orders the source before the kernel and retains it through use.
struct Row {
    const distance::Side* storage;
    const cugeo_geometry_cuda_cpp_wkb_view* encoded;
    uint64_t index;

    template<class Visit>
    __device__ bool parts(Visit visit) const {
        if (!encoded) {
            const auto& packed = *storage;
            if (!packed.region) {
                const uint64_t slot = packed.points.operand_rows.slot(index);
                visit(Part{packed.points.coordinates + 4 * slot, nullptr, 4, {}, 1, distance::kPoint});
                return true;
            }
            const auto& region = packed.regions;
            for (auto i = distance::part_begin(packed, index), end = distance::part_end(packed, index); i < end; ++i) {
                const auto meta = distance::part_of(packed, index, i);
                if (meta.ring == meta.ring_end) continue;
                visit(Part{region.coordinates, region.ring_coordinates + meta.ring, region.coordinate_stride, {},
                           meta.ring_end - meta.ring, meta.kind});
            }
            return true;
        }
        wkb::LeafCursor leaves;
        leaves.begin(*encoded, index);
        wkb::Leaf leaf;
        auto step = leaves.next(leaf);
        for (; step == wkb::LeafStep::Leaf; step = leaves.next(leaf)) {
            if (!leaf.occupied) continue;
            Part part{};
            part.kind = static_cast<distance::PartKind>(leaf.family - 1);
            part.encoded.begin(*encoded, leaf);
            part.sequences = part.encoded.remaining();
            if (part.encoded.status() || !part.sequences) return false;
            visit(part);
        }
        return step == wkb::LeafStep::End;
    }
};

__device__ inline Location locate(Part polygon, LonLat point) {
    return spherical_ring::locate_polygon(point, polygon.sequences, [&](uint64_t ring) {
        return polygon.next(ring);
    });
}

// The warp visits the product of closed edge sets. A Point or single-vertex
// line supplies one collapsed edge. Edges never join two separate sequences.
template<class Visit>
__device__ void edge_pairs(Part left, Part right, unsigned lane, Visit visit) {
    const Part original = right;
    for (uint64_t l = 0; l < left.sequences; ++l) {
        const auto a = left.next(l);
        right = original;
        for (uint64_t r = 0; r < right.sequences; ++r) {
            const auto b = right.next(r);
            const bool swap = a.edges() > b.edges();
            const auto& short_sequence = swap ? b : a;
            const auto& long_sequence = swap ? a : b;
            for (uint64_t i = 0; i < short_sequence.edges(); ++i) {
                const auto start = short_sequence(i), end = short_sequence.end(i);
                for (uint64_t j = lane; j < long_sequence.edges(); j += 32) {
                    visit(start, end, long_sequence(j), long_sequence.end(j));
                }
            }
        }
    }
}

// Once boundary comparisons rule out a crossing, a representative per
// connected ring or line decides whether its component lies inside.
template<class Visit>
__device__ void representatives(Part part, unsigned lane, Visit visit) {
    for (uint64_t i = 0; i < part.sequences; ++i) {
        const auto vertices = part.next(i);
        if ((i & 31) == lane && vertices.size) visit(vertices(0));
    }
}

struct Measure {
    double lower = INFINITY, upper = INFINITY;
    bool inside_radius = false, unresolved = false, invalid = false, antipodal = false;
    bool topology_unresolved = false;

    __device__ static Measure unproved_topology() {
        Measure result;
        result.lower = 0.;
        result.unresolved = true;
        result.topology_unresolved = true;
        return result;
    }

    __device__ void include(const Measure& candidate) {
        lower = fmin(lower, candidate.lower);
        upper = fmin(upper, candidate.upper);
        inside_radius |= candidate.inside_radius;
        unresolved |= candidate.unresolved;
        invalid |= candidate.invalid;
        antipodal |= candidate.antipodal;
        topology_unresolved |= candidate.topology_unresolved;
    }
};

__device__ inline Measure containment(Part polygon, LonLat query) {
    Measure result;
    const auto location = locate(polygon, query);
    if (location == Location::inside || location == Location::boundary)
        return {0., 0., true};
    if (location == Location::unresolved) return Measure::unproved_topology();
    result.invalid = location == Location::invalid;
    result.antipodal = location == Location::antipodal;
    return result;
}

// The row represents the union of its atomic parts, and a filled polygon
// meets another part either at the boundary or by containing a component.
// The metric callback assesses one closed edge pair and sets inside_radius
// only when it has certified the inclusive comparison. All warp lanes run
// the traversal; each worker visits its share of edge pairs.
template<class EdgeMetric>
__device__ Measure reduce(Row left, Row right, unsigned lane, EdgeMetric metric) {
    Measure result;
    const bool left_valid = left.parts([&](Part a) {
        const bool right_valid = right.parts([&](Part b) {
            edge_pairs(a, b, lane, [&](LonLat p, LonLat q, LonLat r, LonLat s) {
                result.include(metric(p, q, r, s));
            });
            if (a.kind == distance::kPolygon) {
                representatives(b, lane, [&](LonLat point) { result.include(containment(a, point)); });
            }
            if (b.kind == distance::kPolygon) {
                representatives(a, lane, [&](LonLat point) { result.include(containment(b, point)); });
            }
        });
        result.invalid |= !right_valid;
    });
    result.invalid |= !left_valid;
    result.lower = distance::warp_min(result.lower);
    result.upper = distance::warp_min(result.upper);
    result.inside_radius = __any_sync(distance::kFullMask, result.inside_radius);
    result.unresolved = __any_sync(distance::kFullMask, result.unresolved);
    result.invalid = __any_sync(distance::kFullMask, result.invalid);
    result.antipodal = __any_sync(distance::kFullMask, result.antipodal);
    result.topology_unresolved = __any_sync(distance::kFullMask, result.topology_unresolved);
    return result;
}

// True when the nested-meridian certificate settles the edge pair: its
// Distance bounds, or the inclusive comparison with a finite radius >= 0.
__device__ __noinline__ inline bool measure_meridian_gap(LonLat a, LonLat b, LonLat c, LonLat d,
                                                         bool sphere, bool compare, double radius,
                                                         Measure& result) {
    ellipsoid_axis::MeridianGap gap;
    if (!ellipsoid_axis::meridian_gap({a.lon,a.lat}, {b.lon,b.lat}, {c.lon,c.lat}, {d.lon,d.lat},
                                     sphere, gap))
        return false;
    if (compare) {
        const auto decision = gap.within(radius);
        if (decision == geography::PointWithin::refine) return false;
        result.inside_radius = decision == geography::PointWithin::within;
    } else {
        const auto bounds = gap.distance();
        result.lower = bounds.lower;
        result.upper = bounds.upper;
    }
    return true;
}

__device__ inline Measure spherical_distance(LonLat a, LonLat b, LonLat c, LonLat d) {
    const auto result = spherical_arc::arc_arc(a, b, c, d);
    geography::Point nearest;
    Measure meridian;
    if (result.state == spherical_arc::State::disjoint || result.state == spherical_arc::State::unresolved) {
        if (measure_meridian_gap(a, b, c, d, true, false, 0., meridian)) return meridian;
        if (ellipsoid_axis::equator_witness({a.lon,a.lat}, {b.lon,b.lat}, {c.lon,c.lat}, {d.lon,d.lat}, nearest)) {
            const auto bounds = ellipsoid_axis::equator_distance(nearest, true);
            return {bounds.lower, bounds.upper};
        }
    }
    switch (result.state) {
    case spherical_arc::State::intersects: return {0., 0., true};
    case spherical_arc::State::disjoint: {
        const double meters = result.angle * geography::mean_radius;
        return {meters, meters};
    }
    case spherical_arc::State::unresolved:
        if (spherical_arc_threshold::compare_arcs(a, b, c, d, 0.) == geography::PointWithin::within)
            return {0., 0., true};
        return {0., INFINITY, false, true};
    case spherical_arc::State::invalid: return {INFINITY, INFINITY, false, false, true};
    case spherical_arc::State::antipodal: return {INFINITY, INFINITY, false, false, false, true};
    }
    return {0., INFINITY, false, true};
}

struct SphericalMetric {
    bool compare;
    double radius;

    __device__ __noinline__ Measure operator()(LonLat a, LonLat b, LonLat c, LonLat d) const {
        if (!compare) return spherical_distance(a, b, c, d);
        if (isfinite(radius) && radius >= 0.) {
            if (spherical_arc::detail::valid(a) && spherical_arc::detail::valid(b) &&
                spherical_arc::detail::valid(c) && spherical_arc::detail::valid(d)) {
                Measure meridian;
                if (measure_meridian_gap(a, b, c, d, true, true, radius, meridian))
                    return meridian;
                geography::Point nearest;
                if (ellipsoid_axis::equator_witness({a.lon,a.lat}, {b.lon,b.lat}, {c.lon,c.lat}, {d.lon,d.lat}, nearest)) {
                    const auto answer = geography::point_within(nearest, {nearest.longitude,0.}, radius, true);
                    if (answer != geography::PointWithin::refine)
                        return {INFINITY, INFINITY, answer == geography::PointWithin::within};
                }
            }
            const auto answer = spherical_arc_threshold::compare_arcs(a, b, c, d, radius);
            if (answer != geography::PointWithin::refine)
                return {INFINITY, INFINITY, answer == geography::PointWithin::within};
        }
        const auto state = spherical_arc::arc_arc(a, b, c, d).state;
        if (state == spherical_arc::State::invalid) return {INFINITY, INFINITY, false, false, true};
        if (state == spherical_arc::State::antipodal) return {INFINITY, INFINITY, false, false, false, true};
        if (!(radius >= 0.)) return {};
        return {INFINITY, INFINITY, isinf(radius), !isinf(radius)};
    }
};

__device__ inline double endpoint_path_upper(LonLat a, LonLat b) {
    using spherical_arc::detail::Bound;
    const Bound longitude = Bound(a.lon) - Bound(b.lon);
    const Bound latitude = Bound(a.lat) - Bound(b.lat);
    const double lon_hi = fmax(fabs(longitude.lo), fabs(longitude.hi));
    const double lon_lo = fmax(0., fmax(longitude.lo, -longitude.hi));
    const double minor_lon = fmin(lon_hi, __dsub_ru(360., lon_lo));
    const double degrees = __dadd_ru(fmax(fabs(latitude.lo), fabs(latitude.hi)), minor_lon);
    return __dmul_ru(6400000., __dmul_ru(degrees, __ddiv_ru(spheroid_arc::detail::pi().hi, 180.)));
}

struct EllipsoidalSeed {
    __device__ Measure operator()(LonLat a, LonLat b, LonLat c, LonLat d) const {
        auto result = SphericalMetric{true, 0.}(a, b, c, d);
        result.upper = fmin(fmin(endpoint_path_upper(a, c), endpoint_path_upper(a, d)),
                            fmin(endpoint_path_upper(b, c), endpoint_path_upper(b, d)));
        return result;
    }
};

struct EllipsoidalMetric {
    bool compare;
    double radius;
    double row_upper = INFINITY;

    __device__ __noinline__ Measure operator()(LonLat a, LonLat b, LonLat c, LonLat d) const {
        using spherical_arc::State;
        using geography::PointWithin;
        auto topology = spherical_arc::arc_arc(a, b, c, d);
        if (topology.state == State::invalid) return {INFINITY, INFINITY, false, false, true};
        if (topology.state == State::antipodal) return {INFINITY, INFINITY, false, false, false, true};
        if (compare && !isfinite(radius)) return {INFINITY, INFINITY, radius > 0.};
        if (compare && radius < 0.) return {};
        Measure meridian;
        if (measure_meridian_gap(a, b, c, d, false, compare, radius, meridian))
            return meridian;
        if (topology.state == State::unresolved) {
            const auto zero = spherical_arc_threshold::compare_arcs(a, b, c, d, 0.);
            if (zero != PointWithin::refine)
                topology.state = zero == PointWithin::within ? State::intersects : State::disjoint;
            geography::Point nearest;
            if (topology.state == State::unresolved &&
                ellipsoid_axis::equator_witness({a.lon,a.lat}, {b.lon,b.lat}, {c.lon,c.lat}, {d.lon,d.lat}, nearest))
                topology.state = State::disjoint;
        }
        if (topology.state == State::intersects) return {0., 0., true};
        if (compare) {
            const auto exact = ellipsoid_axis::arc_arc({a.lon, a.lat}, {b.lon, b.lat},
                                                       {c.lon, c.lat}, {d.lon, d.lat}, radius);
            if (exact != PointWithin::refine) return {INFINITY, INFINITY, exact == PointWithin::within};
            if (radius == 0. && topology.state == State::disjoint) return {};
            if (topology.state == State::unresolved) return Measure::unproved_topology();
            const auto checked = spheroid_arc::within(a, b, c, d, topology, radius);
            return {checked.bounds.lower, checked.bounds.upper, checked.decision == spheroid_arc::Within::within,
                    checked.decision == spheroid_arc::Within::refine};
        }
        if (topology.state == State::unresolved) return Measure::unproved_topology();
        if (isfinite(row_upper)) {
            const double sphere_radius = spheroid_arc::detail::model(spheroid_arc::Mode::sphere).radius.hi;
            const double cutoff = __ddiv_ru(__dmul_ru(row_upper, sphere_radius), 6335000.);
            if (spherical_arc_threshold::compare_arcs(a, b, c, d, cutoff) == PointWithin::outside)
                return {row_upper, INFINITY};
        }
        const auto enclosed = spheroid_arc::minimum(a, b, c, d, topology);
        return {enclosed.lower, enclosed.upper, false, enclosed.numerical != spheroid_arc::Numerical::complete};
    }
};

struct Metric {
    bool sphere, compare;
    double radius;

    __device__ __forceinline__ Measure operator()(LonLat a, LonLat b, LonLat c, LonLat d) const {
        return sphere ? SphericalMetric{compare, radius}(a, b, c, d)
                      : EllipsoidalMetric{compare, radius}(a, b, c, d);
    }
};

__device__ __noinline__ inline Measure measure(Row left, Row right, unsigned lane, Metric metric) {
    if (!metric.sphere && (!metric.compare || metric.radius >= 0.)) {
        auto topology = metric.compare ? reduce(left, right, lane, SphericalMetric{true, 0.})
                                       : reduce(left, right, lane, EllipsoidalSeed{});
        // A zero witness meets the global lower bound. The traversal also checks
        // every demanded edge for invalid or nonunique geography.
        if (topology.inside_radius) {
            topology.lower = topology.upper = 0.;
            return topology;
        }
        if (topology.invalid || topology.antipodal) return topology;
        if (!metric.compare) return reduce(left, right, lane, EllipsoidalMetric{false, 0., topology.upper});
    }
    return reduce(left, right, lane, metric);
}

}  // namespace cugeo_geometry_cuda::geometry::geographic_rows
