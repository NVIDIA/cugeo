// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: warp evaluation of exact Region/Region Intersects for a row pair
// whose coordinates all lie inside the band where `orient` never declines
// (region_region::prunable_coordinate). It answers exactly what
// region_region::intersects answers for such a pair, with sub-quadratic work
// on large rows, on one warp or split into slices over several.
// Does not own: rows with out-of-band coordinates (the caller runs
// region_region_ordered::intersects for those, so numeric refusals survive),
// the candidate traversal, or the prepared topology it reads.
//
// The answer is the disjunction region_region::intersects evaluates:
//   (a) some segment of one row touches some segment of the other, or
//   (b) a vertex of one row is not Outside the other (areal) row,
// and for a Point row of a mixed column against an areal row, the
// point/region rule (region_region::locate_point).
// When (a) is false no ring or line part crosses the other row's boundary,
// so every point of that connected part shares one location; testing the
// first vertex of each part instead of all of them is then exact. The pruning
// below only discards work that cannot produce a contact: blocks of 32
// consecutive vertices carry outward-rounded fp32 boxes, and every
// comparison against them is non-strict. Band coordinates reach 2^400, far
// past FLT_MAX, where those boxes saturate, so points and segments are
// rounded the same way (point_box) and compared as fp32 boxes, never as
// doubles against a saturated bound.

#include "edge_block_size.h"
#include "profile_bounds.cuh"
#include "region_region.cuh"


#include <cstdint>

namespace cugeo_geometry_cuda::geometry::region_region_warp {

using region_region::OrientationSupport;

constexpr unsigned kFullMask = 0xffffffffu;
constexpr uint64_t kBlock = edge_block_size;
static_assert(kBlock == 32, "a vertex block is one warp of segments");

// Block k covers vertices [32k, min(32k + 32, vertices - 1)], so it holds
// both endpoints of every segment ending at a vertex in (32k, 32k + 32].
// Superblock k is the union of blocks [32k, 32k + 32), hyperblock k the
// union of superblocks [32k, 32k + 32).
struct Topology {
    const Box* blocks;
    const Box* superblocks;
    const Box* hyperblocks;
    const uint32_t* ring_starts;  // bit v: vertex v opens a ring
    const Box* part_bounds;       // optional outward box of each part
    const Box* part_superblocks;  // optional union of 32 consecutive part boxes
    // Optional: bit v - 1 is set when segment (v - 1, v) is lone
    // (region_relate_lone.cuh).
    const uint32_t* lone = nullptr;
};

// One input of a row pair: its rows, their topology and prepared outward row
// boxes. A self-join passes the same side twice.
struct Side {
    const RegionView& regions;
    const Topology& topology;
    const Box* bounds;
};

struct Span {
    uint64_t begin, end;  // vertex range of one row
};

// Slice `index` of the `count` slices one pair's work is split into.
// `flag`, when not null, is the pair's flag, which is zero until some slice
// finds the pair intersecting and sets it; a slice that sees it set stops,
// since the pair's answer is then true whatever the slice would find.
struct Slice {
    uint64_t index = 0, count = 1;
    uint8_t* flag = nullptr;
};

// Relaxed device-scope load and store of one flag byte in global memory, one
// byte wide. cuda::atomic_ref<uint8_t> loads a 16-bit and stores through a
// 32-bit compare-and-swap, so it reads the bytes beside the flag, which may
// lie past the flags a launch initialized.
__device__ __forceinline__ uint8_t load_flag(const uint8_t* flag) {
    unsigned short value;
    asm volatile("ld.relaxed.gpu.global.u8 %0, [%1];"
                 : "=h"(value)
                 : "l"(__cvta_generic_to_global(flag))
                 : "memory");
    return static_cast<uint8_t>(value);
}

__device__ __forceinline__ void set_flag(uint8_t* flag) {
    asm volatile("st.relaxed.gpu.global.u8 [%0], %1;"
                 :
                 : "l"(__cvta_generic_to_global(flag)), "h"(static_cast<unsigned short>(1))
                 : "memory");
}

// Whether some slice has found the pair of `slice` intersecting.
// Warp-uniform.
__device__ inline bool decided(const Slice& slice, unsigned lane) {
    if (!slice.flag) return false;
    unsigned set = 0;
    if (lane == 0) set = load_flag(slice.flag);
    return __shfl_sync(kFullMask, set, 0) != 0;
}

__device__ __forceinline__ Span row_span(const RegionView& regions, uint64_t row) {
    return {regions.ring_coordinates[regions.part_rings[regions.row_parts[regions.operand_rows.offset(row, false)]]],
            regions.ring_coordinates[regions.part_rings[regions.row_parts[regions.operand_rows.offset(row, true)]]]};
}

__device__ __forceinline__ bool opens_ring(const Topology& topology, uint64_t vertex) {
    return (topology.ring_starts[vertex >> 5] >> (vertex & 31)) & 1u;
}

// Segment (v - 1, v) exists when v is inside the row and does not open a ring.
__device__ __forceinline__ bool segment_in(const Topology& topology, Span span, uint64_t v) {
    return v > span.begin && v < span.end && !opens_ring(topology, v);
}

// The longer side of `box`. Block boxes are clamped to +-FLT_MAX
// (point_box), so it is finite or infinite, never NaN.
__device__ __forceinline__ float extent(Box box) {
    return fmaxf(box.xmax - box.xmin, box.ymax - box.ymin);
}

__device__ __forceinline__ Box intersection(Box a, Box b) {
    return {fmaxf(a.xmin, b.xmin), fmaxf(a.ymin, b.ymin), fminf(a.xmax, b.xmax),
            fminf(a.ymax, b.ymax)};
}

__device__ __forceinline__ bool outside(Box box, double x, double y) {
    return !overlaps(box, point_box(x, y));
}

__device__ __forceinline__ bool any(bool value) { return __any_sync(kFullMask, value); }

// Blocks [first, last] of superblocks [from, to] (each_block's lower levels).
template <class Keep, class Visit>
__device__ __forceinline__ bool each_block_of(const Topology& topology, uint64_t first,
                                              uint64_t last, uint64_t from, uint64_t to,
                                              unsigned lane, Keep& keep, Visit& visit) {
    for (uint64_t group = from; group <= to; group += 32) {
        const uint64_t candidate = group + lane;
        auto supers = __ballot_sync(
            kFullMask, candidate <= to && keep(topology.superblocks[candidate]));
        while (supers) {
            const uint64_t super = group + __ffs(supers) - 1;
            supers &= supers - 1;
            const uint64_t mine = super * 32 + lane;
            const bool in = mine >= first && mine <= last;
            const Box box = in ? topology.blocks[mine] : empty_box();
            auto mask = __ballot_sync(kFullMask, in && keep(box));
            while (mask) {
                const unsigned owner = __ffs(mask) - 1;
                mask &= mask - 1;
                const Box chosen{__shfl_sync(kFullMask, box.xmin, owner),
                                 __shfl_sync(kFullMask, box.ymin, owner),
                                 __shfl_sync(kFullMask, box.xmax, owner),
                                 __shfl_sync(kFullMask, box.ymax, owner)};
                if (visit(super * 32 + owner, chosen)) return true;
            }
        }
    }
    return false;
}

// Calls visit(block, box) in order for each block in [first, last] whose box
// satisfies `keep`, until a visit returns true. `keep` must hold for a box
// whenever it holds for any box inside it, so a hyperblock or superblock
// that fails it skips its blocks; a span of fewer than 32 superblocks starts
// at the superblocks. Warp-uniform: every lane makes the same calls.
template <class Keep, class Visit>
__device__ __forceinline__ bool each_block(const Topology& topology, uint64_t first,
                                           uint64_t last, unsigned lane, Keep&& keep,
                                           Visit&& visit) {
    const uint64_t first_super = first / 32, last_super = last / 32;
    if (last_super - first_super < 32)
        return each_block_of(topology, first, last, first_super, last_super, lane, keep, visit);
    const uint64_t last_hyper = last_super / 32;
    for (uint64_t group = first_super / 32; group <= last_hyper; group += 32) {
        const uint64_t candidate = group + lane;
        auto hypers = __ballot_sync(
            kFullMask, candidate <= last_hyper && keep(topology.hyperblocks[candidate]));
        while (hypers) {
            const uint64_t hyper = group + __ffs(hypers) - 1;
            hypers &= hypers - 1;
            if (each_block_of(topology, first, last, max(hyper * 32, first_super),
                              min(hyper * 32 + 31, last_super), lane, keep, visit))
                return true;
        }
    }
    return false;
}

// A point probe of a part walk, tested against part boxes as `outside` does.
struct At {
    double x, y;
};

__device__ __forceinline__ bool may_meet(Box box, Box near) { return overlaps(box, near); }
__device__ __forceinline__ bool may_meet(Box box, At at) { return !outside(box, at.x, at.y); }

// Whether part `part` may meet `near`, a box or a point (At): its box meets
// `near`, or the topology has no part boxes. The one test of which parts a
// probe can meet.
template <class Near>
__device__ __forceinline__ bool part_may_meet(const Topology& topology, uint64_t part, Near near) {
    return !topology.part_bounds || may_meet(topology.part_bounds[part], near);
}

// Bit i: part base + i lies in [first, end) and part_may_meet admits it.
// Warp-uniform: `near` is the same on every lane.
template <class Near>
__device__ __forceinline__ unsigned parts_meeting(const Topology& topology, uint64_t base,
                                                  uint64_t first, uint64_t end, Near near,
                                                  unsigned lane) {
    const uint64_t mine = base + lane;
    return __ballot_sync(kFullMask,
                         mine >= first && mine < end && part_may_meet(topology, mine, near));
}

// Calls visit(part) in order for each part in [first, end) that
// parts_meeting admits, until a visit returns true. With part superblocks,
// 32 parts are skipped per superblock box that misses `near`. Warp-uniform:
// `near` is the same on every lane.
template <class Near, class Visit>
__device__ inline bool each_part(const Topology& topology, uint64_t first, uint64_t end,
                                 Near near, unsigned lane, Visit&& visit) {
    if (first >= end) return false;
    auto parts_of = [&](uint64_t base) {
        auto maybe = parts_meeting(topology, base, first, end, near, lane);
        while (maybe) {
            const uint64_t part = base + __ffs(maybe) - 1;
            maybe &= maybe - 1;
            if (visit(part)) return true;
        }
        return false;
    };
    if (!topology.part_bounds || !topology.part_superblocks) {
        for (uint64_t base = first; base < end; base += 32)
            if (parts_of(base)) return true;
        return false;
    }
    const uint64_t last_super = (end - 1) / 32;
    for (uint64_t group = first / 32; group <= last_super; group += 32) {
        const uint64_t candidate = group + lane;
        auto supers = __ballot_sync(
            kFullMask,
            candidate <= last_super && may_meet(topology.part_superblocks[candidate], near));
        while (supers) {
            const uint64_t super = group + __ffs(supers) - 1;
            supers &= supers - 1;
            if (parts_of(super * 32)) return true;
        }
    }
    return false;
}

enum class Edge : uint8_t { none, toggle, boundary, refused };

// classify_ring's arithmetic for the directed segment (a, b).
template <bool Winding = false>
__device__ __forceinline__ Edge edge(const RegionView& regions, uint64_t a, uint64_t b,
                                     double px, double py) {
    const double ax = xy(regions, a, 0), ay = xy(regions, a, 1);
    const double bx = xy(regions, b, 0), by = xy(regions, b, 1);
    if constexpr (Winding) {
        if (ax == bx && ay == by && isfinite(ax) && isfinite(ay)) return Edge::none;
    }
    const bool crosses_ray = (ay > py) != (by > py);
    const bool boundary_box = py >= fmin(ay, by) && py <= fmax(ay, by) &&
                              px >= fmin(ax, bx) && px <= fmax(ax, bx);
    if (!crosses_ray && !boundary_box) return Edge::none;
    if (crosses_ray && px < fmin(ax, bx)) return Edge::toggle;
    if (crosses_ray && px > fmax(ax, bx)) return Edge::none;
    const auto side = region_region::orient(ax, ay, bx, by, px, py);
    if (side.support != OrientationSupport::supported) return Edge::refused;
    if (boundary_box && side.sign == 0) return Edge::boundary;
    return crosses_ray && ((side.sign > 0) == (by > ay)) ? Edge::toggle : Edge::none;
}

enum class Reduced : uint8_t { open, boundary, refused };

__device__ __forceinline__ Reduced reduce(Edge mine, unsigned& parity) {
    if (any(mine == Edge::refused)) return Reduced::refused;
    if (any(mine == Edge::boundary)) return Reduced::boundary;
    parity ^= __popc(__ballot_sync(kFullMask, mine == Edge::toggle)) & 1u;
    return Reduced::open;
}

enum class Located : uint8_t { outside, inside, refused };

// Location of a point against one part (shell and holes) by classify_row's
// ring rule. Edge arithmetic is classify_ring's; only the traversal order
// within a ring differs, which is sound because a ring's parity is an XOR
// and Boundary wins wherever it is found. A skipped block lies wholly above,
// below or west of the point, so its segments neither cross the eastward ray
// nor carry the point.
__device__ inline Located locate_in_part(const RegionView& regions, const Topology& topology,
                                         uint64_t part, double px, double py, unsigned lane) {
    bool inside = false;
    const Box point = point_box(px, py);
    const auto shell = regions.part_rings[part];
    for (uint64_t ring = shell; ring < regions.part_rings[part + 1]; ++ring) {
        unsigned parity = 0;
        const auto begin = regions.ring_coordinates[ring];
        const auto end = regions.ring_coordinates[ring + 1];
        if (begin >= end) continue;
        // Lane 0 owns the closing segment (end - 1, begin).
        auto state =
            reduce(lane == 0 ? edge(regions, end - 1, begin, px, py) : Edge::none, parity);
        if (state == Reduced::open && end - begin >= 2)
            each_block(
                topology, begin / kBlock, (end - 2) / kBlock, lane,
                [&](Box box) {
                    return !(point.ymax < box.ymin || point.ymin > box.ymax ||
                             point.xmin > box.xmax);
                },
                [&](uint64_t block, Box) {
                    const uint64_t b = block * kBlock + 1 + lane;
                    state = reduce(
                        b > begin && b < end ? edge(regions, b - 1, b, px, py) : Edge::none,
                        parity);
                    return state != Reduced::open;
                });
        if (state == Reduced::boundary) return Located::inside;
        if (state == Reduced::refused) return Located::refused;
        if (parity) inside = ring == shell;
    }
    return inside ? Located::inside : Located::outside;
}

// region_region::locate_point over one part, split over the warp: each
// lane's crossing signed by its edge's direction, the warp's sum the ring's
// winding number.
__device__ inline region_region::PointLocation point_in_part(const RegionView& regions,
                                                             const Topology& topology,
                                                             uint64_t part, double px, double py,
                                                             unsigned lane,
                                                             OrientationSupport& support) {
    using region_region::PointLocation;
    const Box point = point_box(px, py);
    const auto shell = regions.part_rings[part];
    const auto last = regions.part_rings[part + 1];
    if (shell == last) return PointLocation::outside;
    for (uint64_t ring = shell; ring < last; ++ring) {
        const auto begin = regions.ring_coordinates[ring];
        const auto end = regions.ring_coordinates[ring + 1];
        int winding = 0;
        auto state = Reduced::open;
        const auto step = [&](uint64_t a, uint64_t b, bool mine) {
            const Edge e = mine ? edge<true>(regions, a, b, px, py) : Edge::none;
            if (any(e == Edge::refused)) return Reduced::refused;
            if (any(e == Edge::boundary)) return Reduced::boundary;
            winding += __reduce_add_sync(
                kFullMask, e == Edge::toggle ? (xy(regions, b, 1) > xy(regions, a, 1) ? 1 : -1)
                                             : 0);
            return Reduced::open;
        };
        if (begin < end) {
            state = step(end - 1, begin, lane == 0);
            if (state == Reduced::open && end - begin >= 2)
                each_block(
                    topology, begin / kBlock, (end - 2) / kBlock, lane,
                    [&](Box box) {
                        return !(point.ymax < box.ymin || point.ymin > box.ymax ||
                                 point.xmin > box.xmax);
                    },
                    [&](uint64_t block, Box) {
                        const uint64_t b = block * kBlock + 1 + lane;
                        state = step(b - 1, b, b > begin && b < end);
                        return state != Reduced::open;
                    });
        }
        if (state == Reduced::boundary) return PointLocation::boundary;
        if (state == Reduced::refused) {
            support = OrientationSupport::unsupported_numeric;
            return PointLocation::outside;
        }
        if ((winding != 0) != (ring == shell)) return PointLocation::outside;
    }
    return PointLocation::interior;
}

// Point winding location in areal row `row`, split over the warp. Part
// boxes only prune disjoint parts. Warp-uniform.
__device__ inline region_region::PointLocation locate_point(const RegionView& regions,
                                                            const Topology& topology,
                                                            uint64_t row, double px, double py,
                                                            unsigned lane,
                                                            OrientationSupport& support) {
    auto located = region_region::PointLocation::outside;
    each_part(topology, regions.row_parts[regions.operand_rows.offset(row, false)], regions.row_parts[regions.operand_rows.offset(row, true)], At{px, py}, lane,
              [&](uint64_t part) {
                  located = point_in_part(regions, topology, part, px, py, lane, support);
                  return located != region_region::PointLocation::outside ||
                         support != OrientationSupport::supported;
              });
    return located;
}

// region_region::point_meets split over the warp: whether a Point of row
// `point_row` of `point` is not Outside areal row `areal_row` of side
// `areal`. An EMPTY row meets nothing. Warp-uniform.
__device__ inline bool point_meets(const RegionView& point, uint64_t point_row, const Side& areal,
                                   uint64_t areal_row, unsigned lane,
                                   OrientationSupport& support) {
    const auto last = point.part_rings[point.row_parts[point.operand_rows.offset(point_row, true)]];
    for (uint64_t ring = point.part_rings[point.row_parts[point.operand_rows.offset(point_row, false)]];
         ring < last; ++ring) {
        const auto begin = point.ring_coordinates[ring];
        if (begin == point.ring_coordinates[ring + 1]) continue;
        if (locate_point(areal.regions, areal.topology, areal_row, xy(point, begin, 0),
                         xy(point, begin, 1), lane,
                         support) != region_region::PointLocation::outside)
            return true;
        if (support != OrientationSupport::supported) return false;
    }
    return false;
}

// Whether the first vertex of ring `ring` of `from` is not Outside row
// `into` of side `to` (interior or boundary), probed alone: lanes discard,
// 32 at a time, the parts whose box excludes the vertex, then locate it in
// each remaining part. A ring of fewer than two coordinates, or whose first
// vertex lies outside `into_box`, is not probed. Warp-uniform.
__device__ inline bool probe_ring(const RegionView& from, uint64_t ring, const Side& to,
                                  uint64_t into, Box into_box, unsigned lane,
                                  OrientationSupport& support) {
    const auto begin = from.ring_coordinates[ring];
    if (from.ring_coordinates[ring + 1] - begin < 2) return false;
    const double px = xy(from, begin, 0), py = xy(from, begin, 1);
    if (outside(into_box, px, py)) return false;
    const auto& topology = to.topology;
    const auto first = to.regions.row_parts[to.regions.operand_rows.offset(into, false)], end = to.regions.row_parts[to.regions.operand_rows.offset(into, true)];
    // A loop, not each_part: each_part's visitor grows refine's stack and spills.
    for (uint64_t base = first; base < end; base += 32) {
        auto maybe = parts_meeting(topology, base, first, end, At{px, py}, lane);
        while (maybe) {
            const uint64_t part = base + __ffs(maybe) - 1;
            maybe &= maybe - 1;
            const auto located = locate_in_part(to.regions, topology, part, px, py, lane);
            if (located == Located::inside) return true;
            if (located == Located::refused) {
                support = OrientationSupport::unsupported_numeric;
                return false;
            }
        }
    }
    return false;
}

// The union of every lane's `box`, on every lane: each_part needs a
// warp-uniform `near`, and cub::WarpReduce defines its result only in lane 0,
// so an xor butterfly gives every lane the union without a broadcast.
__device__ __forceinline__ Box warp_merge(Box box) {
    for (unsigned offset = 16; offset; offset >>= 1)
        box = merge(box, {__shfl_xor_sync(kFullMask, box.xmin, offset),
                          __shfl_xor_sync(kFullMask, box.ymin, offset),
                          __shfl_xor_sync(kFullMask, box.xmax, offset),
                          __shfl_xor_sync(kFullMask, box.ymax, offset)});
    return box;
}

// Whether the first vertex of some ring in [first, last) of `from` is not
// Outside row `into` of side `to` (interior or boundary). A ring of fewer
// than two coordinates, or whose first vertex lies outside `into_box`, is
// not probed. Lanes take 32 rings at a time; the batch visits each part of
// `into` whose box meets the box of its probes once, and locates there only
// the probes the part's box holds. So the walk of `into`'s parts is shared
// by 32 probes, and the exact locations made are the (probe, part) pairs a
// walk per probe would make. Only the batches `slice.index`,
// `slice.index + slice.count`, ... run, until the pair is decided.
// Warp-uniform.
__device__ inline bool probe_rings(const RegionView& from, uint64_t first, uint64_t last,
                                   const Side& to, uint64_t into, Box into_box, unsigned lane,
                                   OrientationSupport& support, const Slice& slice = {}) {
    const auto& regions = to.regions;
    const auto& topology = to.topology;
    for (uint64_t base = first + 32 * slice.index; base < last; base += 32 * slice.count) {
        if (decided(slice, lane)) return false;
        const uint64_t ring = base + lane;
        double px = 0.0, py = 0.0;
        Box probe = empty_box();
        if (ring < last) {
            const auto begin = from.ring_coordinates[ring];
            if (from.ring_coordinates[ring + 1] - begin >= 2) {
                px = xy(from, begin, 0);
                py = xy(from, begin, 1);
                probe = point_box(px, py);
                if (!overlaps(into_box, probe)) probe = empty_box();
            }
        }
        if (!any(present(probe))) continue;
        bool hit = false;
        each_part(
            topology, regions.row_parts[regions.operand_rows.offset(into, false)], regions.row_parts[regions.operand_rows.offset(into, true)], warp_merge(probe),
            lane, [&](uint64_t part) {
                auto held = __ballot_sync(kFullMask,
                                          present(probe) && part_may_meet(topology, part, probe));
                while (held) {
                    const unsigned owner = __ffs(held) - 1;
                    held &= held - 1;
                    const auto located = locate_in_part(
                        regions, topology, part, __shfl_sync(kFullMask, px, owner),
                        __shfl_sync(kFullMask, py, owner), lane);
                    if (located == Located::refused) {
                        support = OrientationSupport::unsupported_numeric;
                        return true;
                    }
                    if (located == Located::inside) {
                        hit = true;
                        return true;
                    }
                }
                return false;
            });
        if (hit || support != OrientationSupport::supported) return hit;
    }
    return false;
}

struct Segment {
    double ax, ay, bx, by;
};

__device__ __forceinline__ bool meets(const Segment& segment, Box box) {
    return overlaps(box, merge(point_box(segment.ax, segment.ay),
                               point_box(segment.bx, segment.by)));
}

// The outward fp32 box of segment (a, b) with finite ends: each bound
// rounded away from the segment, so segments whose boxes are disjoint do
// not meet. It contains merge(point_box(a), point_box(b)), at a third of
// the conversion cost.
__device__ __forceinline__ Box segment_box(double ax, double ay, double bx, double by) {
    return {__double2float_rd(fmin(ax, bx)), __double2float_rd(fmin(ay, by)),
            __double2float_ru(fmax(ax, bx)), __double2float_ru(fmax(ay, by))};
}

// The segment ending at vertex block * 32 + 1 + lane, when it exists in the
// span and meets `box`.
__device__ __forceinline__ bool load_segment(const RegionView& regions, const Topology& topology,
                                             Span span, uint64_t block, unsigned lane, Box box,
                                             Segment& segment) {
    const uint64_t v = block * kBlock + 1 + lane;
    if (!segment_in(topology, span, v)) return false;
    segment = {xy(regions, v - 1, 0), xy(regions, v - 1, 1), xy(regions, v, 0),
               xy(regions, v, 1)};
    return meets(segment, box);
}

enum class Contact : uint8_t { none, touch, refused };

// Exact contact between the segments of one left and one right block.
// Only segments meeting `focus` (both block boxes and the window) can touch.
__device__ inline Contact blocks_touch(const Side& left_side, const Side& right_side,
                                       Span left, Span right, uint64_t left_block,
                                       uint64_t right_block, Box focus, unsigned lane) {
    Segment mine{}, theirs{};
    const bool useful = load_segment(left_side.regions, left_side.topology, left, left_block,
                                     lane, focus, mine);
    if (!any(useful)) return Contact::none;
    auto others = __ballot_sync(kFullMask, load_segment(right_side.regions, right_side.topology,
                                                        right, right_block, lane, focus, theirs));
    bool hit = false, refused = false;
    while (others) {
        const unsigned source = __ffs(others) - 1;
        others &= others - 1;
        const double cx = __shfl_sync(kFullMask, theirs.ax, source);
        const double cy = __shfl_sync(kFullMask, theirs.ay, source);
        const double dx = __shfl_sync(kFullMask, theirs.bx, source);
        const double dy = __shfl_sync(kFullMask, theirs.by, source);
        if (!useful || hit || refused) continue;
        auto status = OrientationSupport::supported;
        hit = region_region::segments_intersect_or_touch(mine.ax, mine.ay, mine.bx, mine.by, cx,
                                                         cy, dx, dy, status);
        refused = status != OrientationSupport::supported;
    }
    if (any(refused)) return Contact::refused;
    return any(hit) ? Contact::touch : Contact::none;
}

// Lanes test 32 consecutive blocks of superblock `super` (clipped to
// [first, last]) against `box`; returns the ballot and the lane's own box.
__device__ __forceinline__ unsigned blocks_meeting(const Topology& topology, uint64_t super,
                                                   uint64_t first, uint64_t last, Box box,
                                                   unsigned lane, Box& mine) {
    const uint64_t block = super * 32 + lane;
    const bool in = block >= first && block <= last;
    mine = in ? topology.blocks[block] : empty_box();
    return __ballot_sync(kFullMask, in && overlaps(mine, box));
}

__device__ __forceinline__ Box lane_box(Box box, unsigned source) {
    return {__shfl_sync(kFullMask, box.xmin, source), __shfl_sync(kFullMask, box.ymin, source),
            __shfl_sync(kFullMask, box.xmax, source), __shfl_sync(kFullMask, box.ymax, source)};
}

// Any touching segment pair between rows `left` and `right` inside `window`,
// with a left segment in left superblock `slice.index`,
// `slice.index + slice.count`, ... of the row, until the pair is decided.
// Superblock pairs are joined first, then block pairs inside overlapping
// superblock pairs, then segments inside overlapping block pairs; every
// level discards only pairs whose outward boxes are disjoint.
__device__ inline bool segments_touch(const Side& left_side, const Side& right_side,
                                      Span left, Span right, Box window, unsigned lane,
                                      OrientationSupport& support, const Slice& slice = {}) {
    if (left.end - left.begin < 2 || right.end - right.begin < 2) return false;
    const uint64_t left_first = left.begin / kBlock, left_last = (left.end - 2) / kBlock;
    const uint64_t right_first = right.begin / kBlock, right_last = (right.end - 2) / kBlock;
    for (uint64_t left_super = left_first / 32 + slice.index; left_super <= left_last / 32;
         left_super += slice.count) {
        if (decided(slice, lane)) return false;
        const Box left_focus =
            intersection(left_side.topology.superblocks[left_super], window);
        if (!present(left_focus)) continue;
        for (uint64_t right_super = right_first / 32; right_super <= right_last / 32;
             ++right_super) {
            const Box pair_focus =
                intersection(right_side.topology.superblocks[right_super], left_focus);
            if (!present(pair_focus)) continue;
            Box left_box;
            auto left_mask = blocks_meeting(left_side.topology, left_super, left_first,
                                            left_last, pair_focus, lane, left_box);
            while (left_mask) {
                const unsigned owner = __ffs(left_mask) - 1;
                left_mask &= left_mask - 1;
                const Box block_focus = intersection(lane_box(left_box, owner), pair_focus);
                Box right_box;
                auto right_mask = blocks_meeting(right_side.topology, right_super, right_first,
                                                 right_last, block_focus, lane, right_box);
                while (right_mask) {
                    const unsigned source = __ffs(right_mask) - 1;
                    right_mask &= right_mask - 1;
                    const auto contact = blocks_touch(
                        left_side, right_side, left, right, left_super * 32 + owner,
                        right_super * 32 + source,
                        intersection(lane_box(right_box, source), block_focus), lane);
                    if (contact == Contact::touch) return true;
                    if (contact == Contact::refused) {
                        support = OrientationSupport::unsupported_numeric;
                        return false;
                    }
                }
            }
        }
    }
    return false;
}

// The stages of Intersects of an in-band pair: the pair intersects when head
// or rest returns true. `head` probes the first ring of each row against the
// other, which settles nested rows, and decides a pair with a Point row
// whole; `rest` joins the segments and probes the other rings; `whole` runs
// head, then rest unless head decided.
enum class Stage : uint8_t { head, rest, whole };

// Stage `stage` of exact Intersects of in-band row `left` of side `l` and row
// `right` of side `r`. Rest runs one `slice` of its work: the left
// superblocks of the segment join and the 32-ring probe batches are dealt to
// the slices in turn, and the stage is true when some slice returns true.
// Every lane returns the same answer.
__device__ inline bool intersects(const Side& l, uint64_t left, const Side& r, uint64_t right,
                                  unsigned lane, OrientationSupport& support, Stage stage,
                                  const Slice& slice = {}) {
    support = OrientationSupport::supported;
    const Box left_box = l.bounds[left], right_box = r.bounds[right];
    const Box window = intersection(left_box, right_box);
    if (!present(window)) return false;
    const auto& lv = l.regions;
    const auto& rv = r.regions;
    const auto left_slot = lv.operand_rows.slot(left), right_slot = rv.operand_rows.slot(right);
    const bool left_areal = region_region::is_areal(lv.families[left_slot]);
    const bool right_areal = region_region::is_areal(rv.families[right_slot]);
    // Points (warp-uniform) against an areal row that is not imaged are
    // located in it by the point/region rule. A Point or singleton linear row against any other
    // row has no blocks worth a warp, and every lane takes the sequential
    // predicate.
    const bool left_located = lv.points(left_slot) && right_areal && !rv.imaged(right_slot);
    const bool right_located = rv.points(right_slot) && left_areal && !lv.imaged(left_slot);
    if (left_located || right_located) {
        if (stage == Stage::rest) return false;
        return left_located ? point_meets(lv, left, r, right, lane, support)
                            : point_meets(rv, right, l, left, lane, support);
    }
    const auto left_span = row_span(lv, left), right_span = row_span(rv, right);
    if (region_region::point_sequence(lv.families[left_slot], left_span.end - left_span.begin) ||
        region_region::point_sequence(rv.families[right_slot], right_span.end - right_span.begin)) {
        if (stage == Stage::rest) return false;
        return region_region::intersects(lv, left, rv, right, support);
    }
    const auto left_first = lv.part_rings[lv.row_parts[lv.operand_rows.offset(left, false)]];
    const auto left_last = lv.part_rings[lv.row_parts[lv.operand_rows.offset(left, true)]];
    const auto right_first = rv.part_rings[rv.row_parts[rv.operand_rows.offset(right, false)]];
    const auto right_last = rv.part_rings[rv.row_parts[rv.operand_rows.offset(right, true)]];
    const auto left_head = left_first < left_last ? left_first + 1 : left_first;
    const auto right_head = right_first < right_last ? right_first + 1 : right_first;
    // Nested rows are the common case and one probe each way settles them.
    if (stage != Stage::rest) {
        if (right_areal && left_first < left_last &&
            probe_ring(lv, left_first, r, right, right_box, lane, support))
            return true;
        if (support != OrientationSupport::supported) return false;
        if (left_areal && right_first < right_last &&
            probe_ring(rv, right_first, l, left, left_box, lane, support))
            return true;
        if (support != OrientationSupport::supported || stage == Stage::head) return false;
    }
    if (segments_touch(l, r, row_span(lv, left), row_span(rv, right), window, lane, support,
                       slice))
        return true;
    if (support != OrientationSupport::supported) return false;
    if (right_areal && probe_rings(lv, left_head, left_last, r, right, right_box, lane, support,
                                   slice))
        return true;
    if (support != OrientationSupport::supported) return false;
    return left_areal && probe_rings(rv, right_head, right_last, l, left, left_box, lane,
                                     support, slice);
}

}  // namespace cugeo_geometry_cuda::geometry::region_region_warp
