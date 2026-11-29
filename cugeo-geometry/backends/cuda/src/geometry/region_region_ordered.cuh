// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: one-warp evaluation of region_region::intersects for a row pair with
// pruning off, as that classifier runs it for a row carrying an out-of-band
// coordinate: the same answer, and the same unsupported_numeric refusal,
// because the warp takes the classifier's first event in its own order.
// Does not own: the pruned warp predicate of in-band rows
// (region_region_warp.cuh), the predicates and their arithmetic
// (region_region.cuh), or the prepared topology it reads.
//
// An event is a contact or a point not Outside (a hit), or an orientation
// `orient` cannot decide (a refusal); the classifier returns at its first.
// Every loop below walks the classifier's items in its order, 32 at a time,
// lane i holding the i-th item of the chunk. A chunk runs only when no
// earlier chunk had an event, and each lane holds at most one item of it, so
// the lowest lane whose item has an event holds the first event in that
// order: no two lanes share a position, and a lane with no item, or with an
// item that has no event, sets no bit of the ballot. Loop bounds are
// warp-uniform, and every ballot and reduction runs on the full warp.

#include "region_region.cuh"
#include "region_region_warp.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::region_region_ordered {

using region_region::OrientationSupport;
using region_region_warp::kFullMask;
using region_region_warp::Side;
using region_region_warp::Span;

enum class Event : uint8_t { none, hit, refused };

// The first event among one chunk's items, lane order being the
// classifier's order; none when no lane has one.
__device__ __forceinline__ Event first_event(Event mine) {
    const unsigned events = __ballot_sync(kFullMask, mine != Event::none);
    if (!events) return Event::none;
    const unsigned refused = __ballot_sync(kFullMask, mine == Event::refused);
    return (refused >> (__ffs(events) - 1)) & 1u ? Event::refused : Event::hit;
}

// Vertex v of a row ends a segment, from vertex start(v): (v - 1, v) unless
// v opens a ring, and (v, v) for a Point or singleton linear sequence
// (region_region::segment_start).
__device__ __forceinline__ bool ends_segment(const region_region_warp::Topology& topology,
                                             Span span, uint64_t v, bool point) {
    return !region_region_warp::opens_ring(topology, v) ||
           (point && (v + 1 == span.end || region_region_warp::opens_ring(topology, v + 1)));
}
__device__ __forceinline__ uint64_t start(const region_region_warp::Topology& topology,
                                          uint64_t v) {
    return region_region_warp::opens_ring(topology, v) ? v : v - 1;
}

// The segment pairs of the two rows in the classifier's order, left segment
// outer: item (i, j) is left vertex i against right vertex j of the rows'
// vertex spans, lexicographically; a pair either of whose vertices ends no
// segment has no event.
__device__ inline Event segment_pairs(const Side& l, uint64_t left, const Side& r,
                                      uint64_t right, unsigned lane) {
    const auto& lv = l.regions;
    const auto& rv = r.regions;
    const Span ls = region_region_warp::row_span(lv, left);
    const Span rs = region_region_warp::row_span(rv, right);
    if (ls.begin >= ls.end || rs.begin >= rs.end) return Event::none;
    const bool left_point = region_region::point_sequence(lv.families[lv.operand_rows.slot(left)], 1);
    const bool right_point = region_region::point_sequence(rv.families[rv.operand_rows.slot(right)], 1);
    const uint64_t width = rs.end - rs.begin;
    for (uint64_t i = ls.begin, j = 0; i < ls.end;) {
        uint64_t a = i, b = j + lane;
        if (b >= width) a += b / width, b %= width;
        b += rs.begin;
        auto event = Event::none;
        if (a < ls.end && ends_segment(l.topology, ls, a, left_point) &&
            ends_segment(r.topology, rs, b, right_point)) {
            const uint64_t c = start(l.topology, a), d = start(r.topology, b);
            auto support = OrientationSupport::supported;
            if (region_region::segments_intersect_or_touch(
                    xy(lv, c, 0), xy(lv, c, 1), xy(lv, a, 0), xy(lv, a, 1), xy(rv, d, 0),
                    xy(rv, d, 1), xy(rv, b, 0), xy(rv, b, 1), support))
                event = Event::hit;
            else if (support != OrientationSupport::supported)
                event = Event::refused;
        }
        const auto first = first_event(event);
        if (first != Event::none) return first;
        j += 32;
        if (j >= width) i += j / width, j %= width;
    }
    return Event::none;
}

enum class Location : uint8_t { outside, interior, boundary, refused };

// region_region::classify_ring<Winding> of (px, py), its edges in that
// order: edge k ends at vertex begin + k, edge 0 being the closing edge
// (end - 1, begin). A ring's winding number is the sum of the lanes'.
template <bool Winding>
__device__ inline Location ring_location(const RegionView& regions, uint64_t ring, double px,
                                         double py, unsigned lane) {
    const auto begin = regions.ring_coordinates[ring];
    const auto end = regions.ring_coordinates[ring + 1];
    int winding = 0;
    for (uint64_t base = begin; base < end; base += 32) {
        const uint64_t b = base + lane;
        const uint64_t a = b == begin ? end - 1 : b - 1;
        const auto e = b < end ? region_region_warp::edge(regions, a, b, px, py)
                               : region_region_warp::Edge::none;
        const auto first = first_event(e == region_region_warp::Edge::refused    ? Event::refused
                                       : e == region_region_warp::Edge::boundary ? Event::hit
                                                                                 : Event::none);
        if (first == Event::refused) return Location::refused;
        if (first == Event::hit) return Location::boundary;
        if (e == region_region_warp::Edge::toggle)
            winding += xy(regions, b, 1) > xy(regions, a, 1) ? 1 : -1;
    }
    winding = __reduce_add_sync(kFullMask, winding);
    return (Winding ? winding != 0 : (winding & 1) != 0) ? Location::interior
                                                         : Location::outside;
}

// region_region::classify_row (Winding false) or locate_point (Winding
// true) of (px, py) against row `row`, its rings in that order: a hit when
// the point is not Outside.
template <bool Winding>
__device__ inline Event row_location(const RegionView& regions, uint64_t row, double px,
                                     double py, unsigned lane) {
    for (uint64_t part = regions.row_parts[regions.operand_rows.offset(row, false)]; part < regions.row_parts[regions.operand_rows.offset(row, true)]; ++part) {
        const auto shell = regions.part_rings[part];
        const auto last = regions.part_rings[part + 1];
        bool inside = false, skipped = shell == last;
        for (uint64_t ring = shell; ring < last && !(Winding && skipped); ++ring) {
            const auto location = ring_location<Winding>(regions, ring, px, py, lane);
            if (location == Location::refused) return Event::refused;
            if (location == Location::boundary) return Event::hit;
            if (Winding) skipped = (location == Location::interior) != (ring == shell);
            else if (location == Location::interior) inside = ring == shell;
        }
        if (Winding ? !skipped : inside) return Event::hit;
    }
    return Event::none;
}

// The vertices of row `from` the classifier locates in areal row `into` of
// `to`, in its order: every vertex but each ring's last, or the only
// vertex of a singleton linear sequence. `from` is not a
// Point row, which intersects locates by point_meets. A row of 32 vertices
// or more gives each lane its own probe, located by
// region_region::classify_row; a smaller one splits each location over the
// lanes.
__device__ inline Event probes(const Side& from_side, uint64_t from, const RegionView& to,
                               uint64_t into, unsigned lane) {
    const auto& fv = from_side.regions;
    const Span span = region_region_warp::row_span(fv, from);
    const bool point = region_region::point_sequence(fv.families[fv.operand_rows.slot(from)], 1);
    const auto probed = [&](uint64_t v) {
        return v < span.end &&
               ((v + 1 < span.end && !region_region_warp::opens_ring(from_side.topology, v + 1)) ||
                (point && region_region_warp::opens_ring(from_side.topology, v)));
    };
    if (span.end - span.begin >= 32) {
        for (uint64_t base = span.begin; base < span.end; base += 32) {
            const uint64_t v = base + lane;
            auto event = Event::none;
            if (probed(v)) {
                auto support = OrientationSupport::supported;
                if (region_region::classify_row(to, into, xy(fv, v, 0), xy(fv, v, 1), support) !=
                    region_region::PointLocation::outside)
                    event = Event::hit;
                else if (support != OrientationSupport::supported)
                    event = Event::refused;
            }
            const auto first = first_event(event);
            if (first != Event::none) return first;
        }
        return Event::none;
    }
    for (uint64_t v = span.begin; v < span.end; ++v) {
        if (!probed(v)) continue;
        const auto event = row_location<false>(to, into, xy(fv, v, 0), xy(fv, v, 1), lane);
        if (event != Event::none) return event;
    }
    return Event::none;
}

// region_region::point_meets: the Points of row `point_row` of `point`
// against areal row `areal_row` of `areal`, by the point/region rule, in
// sequence order.
__device__ inline Event point_meets(const RegionView& point, uint64_t point_row,
                                    const RegionView& areal, uint64_t areal_row,
                                    unsigned lane) {
    const auto last = point.part_rings[point.row_parts[point.operand_rows.offset(point_row, true)]];
    for (uint64_t ring = point.part_rings[point.row_parts[point.operand_rows.offset(point_row, false)]];
         ring < last; ++ring) {
        const auto begin = point.ring_coordinates[ring];
        if (begin == point.ring_coordinates[ring + 1]) continue;
        const auto event = row_location<true>(areal, areal_row, xy(point, begin, 0),
                                              xy(point, begin, 1), lane);
        if (event != Event::none) return event;
    }
    return Event::none;
}

// region_region::intersects of row `left` of `l` and row `right` of `r`
// with pruning off: its answer, and through `support` its
// unsupported_numeric refusal (the answer is then false). Every lane
// returns the same.
__device__ inline bool intersects(const Side& l, uint64_t left, const Side& r, uint64_t right,
                                  unsigned lane, OrientationSupport& support) {
    const auto& lv = l.regions;
    const auto& rv = r.regions;
    const auto left_slot = lv.operand_rows.slot(left), right_slot = rv.operand_rows.slot(right);
    const bool left_areal = region_region::is_areal(lv.families[left_slot]);
    const bool right_areal = region_region::is_areal(rv.families[right_slot]);
    auto event = Event::none;
    if (lv.points(left_slot) && right_areal && !rv.imaged(right_slot)) {
        event = point_meets(lv, left, rv, right, lane);
    } else if (rv.points(right_slot) && left_areal && !lv.imaged(left_slot)) {
        event = point_meets(rv, right, lv, left, lane);
    } else {
        event = segment_pairs(l, left, r, right, lane);
        if (event == Event::none && right_areal) event = probes(l, left, rv, right, lane);
        if (event == Event::none && left_areal) event = probes(r, right, lv, left, lane);
    }
    support = event == Event::refused ? OrientationSupport::unsupported_numeric
                                      : OrientationSupport::supported;
    return event == Event::hit;
}

}  // namespace cugeo_geometry_cuda::geometry::region_region_ordered
