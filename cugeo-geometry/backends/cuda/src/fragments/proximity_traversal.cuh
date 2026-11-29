// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "count_increment.cuh"
#include "prepared_view.h"
#include "query.h"
#include "../geometry/point_region.cuh"
#include "../geometry/point_region_coverage.cuh"
#include "../geometry/proximity.cuh"
#include "../geometry/proximity_index.cuh"
#include "../geometry/proximity_morton.cuh"
#include "../geometry/tree_bounds.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cuda/std/algorithm>
#include <cuda/std/limits>

namespace cugeo_geometry_cuda::fragments {

// Morton enumeration reuses node and the inactive region fields for its
// cursor/cache, preserving the 80-byte lane layout.
struct ProximityTraversalState {
    proximity::RegionState region;
    uint64_t point;
    uint64_t node;
    int active;
    int done;
};

static_assert(sizeof(ProximityTraversalState) == 80,
              "proximity workspace compatibility requires 80-byte lanes");

enum class ProximityTraversalMode : int {
    linear = 0,
    bvh = 1,
    morton = 2,
};

enum class ProximityTraversalEvent : uint32_t {
    progress = 0,
    match = 1,
    done = 2,
};

// Prepared accelerators for one exact DWithin refinement
// (proximity::pruned_step). The unpruned step walks every edge of a shell
// for membership and, when the Point is outside, every edge again for the
// metric, one edge per step; a Point inside a large polygon paid the whole
// ring. Each skip below removes only work whose outcome is fixed:
//
//  * membership: geometry::EdgeRangeSkip's outward saturated Y test, the one
//    the topology traversal uses, rejects only edges the step's own exact
//    fmin/fmax y test discards before any arithmetic;
//  * a whole part, or a run of metric edges: proximity_index::rejects, the
//    general finite-bounds policy of contracts/proximity-index-proof.md. For
//    a part the rectangle is its outward box; for an edge block (superblock)
//    it is the part's xmin with the block's ymin, ymax and xmax, which holds
//    both endpoints of every edge of this part starting in the block. The
//    proof bounds every membership sign (case 5: no crossing, no boundary)
//    and every first-vertex, endpoint and perpendicular candidate (cases
//    1-4: above the radius) for edges inside such a rectangle, so a skipped
//    part never publishes the inside zero and a skipped edge never lowers
//    the running minimum to the radius. DWithin only compares that minimum
//    with the radius, so the result is the unpruned step's.
//
// The rejection premise is the row's finite-bounds policy (every vertex
// finite and within the binary32 range, so the outward boxes hold them
// exactly): every row of a valid Morton overlay has it, a BVH leaf carries
// it in its flag, and the linear scan has none, so it only skips membership
// edges. A part is never skipped past a malformed ring extent, which the
// unpruned traversal reports.
//
// Two further skips are specific to this lane traversal:
//
//  * a run of parts: a 32-part superblock box is the exact union of its
//    parts' outward boxes, and proximity_index::rejects is monotone under
//    box containment (every directed operation is monotone, the gap only
//    grows and the guard only shrinks for a contained box), so a rejected
//    superblock rejects every part of this row inside it. Unlike skip_part
//    this does not re-check each skipped part's ring extents; it runs only
//    for Polygon and MultiPolygon rows, whose rings preparation has
//    validated (at least four coordinates, monotone in-range offsets), so
//    none of them is malformed;
//  * a shell's membership walk: when the row's prepared coverage cell
//    certifies the Point Outside and the part has no holes, or when
//    proximity_index::rejects proves the Point outside the part's outward
//    box at radius zero (proof case 5: every crossing sign is exact, so the
//    winding is zero), the shell's distance-membership winding is zero, so
//    the part goes straight to its metric exactly as
//    finish_membership(s, z, false) sends it, and an outside shell never
//    visits its holes (contracts/proximity-index-proof.md, "Coverage
//    certificates" and "Outside the part box").
struct ProximityPruning {
    const geometry::EdgeBounds* blocks;
    const geometry::EdgeBounds* superblocks;
    const geometry::Box* parts;
    const geometry::Box* part_superblocks;
    const geometry::Box* bounds;
    geometry::PointRegionCoverage coverage;
    geometry::Box point;
    double px, py, radius;
    uint8_t policies;  // finite_bounds when the row's vertices have it

    // `filter`, when given, is proximity_index::filter(radius).
    template <class Regions>
    __device__ __forceinline__ bool skip_part(
        const Regions& z, uint64_t part,
        const proximity_index::Filter* filter = nullptr) const {
        if (!policies || !parts) return false;
        for (auto ring = z.part_rings[part]; ring < z.part_rings[part + 1];
             ++ring) {
            const auto begin = z.ring_coordinates[ring];
            const auto end = z.ring_coordinates[ring + 1];
            if (end < begin || end > z.vertices || end - begin < 4)
                return false;
        }
        return filter ? proximity_index::rejects(parts[part], policies,
                                                 *filter, point, px, py,
                                                 radius)
                      : proximity_index::rejects(parts[part], policies, px,
                                                 py, radius);
    }
    template <class Regions>
    __device__ __forceinline__ uint64_t skip_parts(const Regions& z,
                                                   uint64_t zone,
                                                   uint64_t part) const {
        if (!policies || !parts) return 0;
        constexpr uint64_t group = 32;  // parts per superblock
        const auto family = z.families[z.operand_rows.slot(zone)];
        if (part_superblocks && (family == 3 || family == 6) &&
            (part == z.row_parts[z.operand_rows.offset(zone, false)] || part % group == 0) &&
            proximity_index::rejects(part_superblocks[part / group], policies,
                                     px, py, radius))
            return cuda::std::min(z.row_parts[z.operand_rows.offset(zone, true)],
                                  (part / group + 1) * group) -
                   part;
        return skip_part(z, part) ? 1 : 0;
    }
    template <class Regions>
    __device__ __forceinline__ bool shell_outside(const Regions& z,
                                                  uint64_t zone,
                                                  uint64_t part) const {
        // A Point proved outside the part's outward box at radius zero is
        // outside its shell whatever the holes (proof case 5).
        if (policies && parts &&
            proximity_index::rejects(parts[part], policies, px, py, 0.0))
            return true;
        return coverage.grids && bounds &&
               z.part_rings[part + 1] - z.part_rings[part] == 1 &&
               geometry::coverage_location(coverage, zone, bounds[zone], px,
                                           py) == geometry::Outside;
    }
    // Prepared coordinates and Points are validated finite, which this
    // skip relies on: its outward Y test and the step's own fmin/fmax y
    // test agree only for a finite y (a NaN y fails every comparison, so
    // the step would evaluate the edge while the block test skips it).
    __device__ __forceinline__ uint64_t membership(uint64_t edge,
                                                   uint64_t ring_edge,
                                                   uint64_t remaining) const {
        return geometry::EdgeRangeSkip{blocks, point, superblocks}(
            edge, ring_edge, remaining);
    }
    __device__ __forceinline__ uint64_t metric(uint64_t part, uint64_t edge,
                                               uint64_t ring_edge,
                                               uint64_t remaining) const {
        if (!policies || !parts || !blocks) return 0;
        const auto box = parts[part];
        const auto far = [&](const geometry::EdgeBounds& b) {
            return proximity_index::rejects({box.xmin, b.ymin, b.xmax, b.ymax},
                                            policies, px, py, radius);
        };
        constexpr auto super = geometry::edge_superblock_size;
        constexpr auto block = geometry::edge_block_size;
        if (superblocks && (!ring_edge || edge % super == 0) &&
            far(superblocks[edge / super]))
            return cuda::std::min(remaining, super - edge % super);
        if ((!ring_edge || edge % block == 0) && far(blocks[edge / block]))
            return cuda::std::min(remaining, block - edge % block);
        return 0;
    }
};

// The pruning of one Point's refinement of a row whose vertices carry
// `row_policies` (finite_bounds or none).
__device__ __forceinline__ ProximityPruning proximity_pruning(
    const cugeo_geometry_cuda_prepared_view& view, double px, double py, double radius,
    uint8_t row_policies) {
    return {static_cast<const geometry::EdgeBounds*>(view.edges),
            static_cast<const geometry::EdgeBounds*>(view.edge_superblocks),
            static_cast<const geometry::Box*>(view.part_bounds),
            static_cast<const geometry::Box*>(view.part_superblocks),
            static_cast<const geometry::Box*>(view.bounds),
            view.coverage,
            geometry::point_box(px, py),
            px,
            py,
            radius,
            row_policies};
}

enum class ProximityCoverageDecision : int { walk = 0, match = 1, no_match = 2 };

// Cells examined by one far-Outside certificate; beyond it the edge walk
// decides (a work bound, never a result).
constexpr uint64_t kProximityClearCells = 64;

// The refinement of `zone` for the Point as decided by the row's prepared
// coverage grid, or walk. Interior: the distance-membership walk reaches
// zero, a match for every radius >= 0. Outside with every certified cell
// around the Point clear of edges out to radius + guard (the general
// finite-bounds guard of proximity_index::rejects): no evaluated metric
// candidate is at or below the radius and no ring publishes zero, so no
// match. The radius guards are those of proximity_index::rejects.
__device__ __forceinline__ ProximityCoverageDecision
proximity_coverage_decision(const cugeo_geometry_cuda_prepared_view& view, uint64_t zone,
                            double px, double py, double radius) {
    if (!view.coverage.grids || !view.bounds || !(radius >= 0.))
        return ProximityCoverageDecision::walk;
    const auto envelope = static_cast<const geometry::Box*>(view.bounds)[zone];
    const auto location =
        geometry::coverage_location(view.coverage, zone, envelope, px, py);
    if (location == geometry::Interior) return ProximityCoverageDecision::match;
    if (location != geometry::Outside ||
        !(radius < proximity::initial_distance) ||
        !(proximity_index::point_policies(px, py) &
          proximity_index::finite_bounds))
        return ProximityCoverageDecision::walk;
    const double magnitude = fmax(
        1., fmax(fmax(fabs(px), fabs(py)),
                 fmax(fmax(fabs(double(envelope.xmin)),
                           fabs(double(envelope.xmax))),
                      fmax(fabs(double(envelope.ymin)),
                           fabs(double(envelope.ymax))))));
    const double guard = proximity::gap_guard(magnitude);
    return geometry::coverage_clear(view.coverage, zone, envelope, px, py,
                                    __dadd_ru(radius, guard),
                                    kProximityClearCells)
               ? ProximityCoverageDecision::no_match
               : ProximityCoverageDecision::walk;
}

__device__ __forceinline__ bool proximity_uses_index(
    const cugeo_geometry_cuda_rt_points& points, const uint8_t* flags, double radius,
    const ProximityTraversalState& state) {
    const auto px = points.coordinates[4 * points.operand_rows.slot(state.point)];
    const auto py = points.coordinates[4 * points.operand_rows.slot(state.point) + 1];
    return flags && proximity_index::point_policies(px, py) && radius >= 0 &&
           radius < proximity::initial_distance;
}

constexpr uint64_t kMortonCursor = uint64_t(1) << 63;
constexpr int64_t kMortonRangeCached = INT64_MIN;

// A class's sorted positions [begin, end) and the keys of its window's
// lower-left and upper-right corners (every key in the range lies between
// them, though not every such key lies in the window).
struct ProximityMortonRange {
    uint64_t begin;
    uint64_t end;
    uint64_t low;
    uint64_t high;
};

// Sorted positions of size class `size_class` whose centers can lie within
// the radius of the Point's bounds: its window is widened by the radius and
// by the class's largest half-extents. The caller guarantees a valid header,
// a finite radius below the sentinel and finite-bounds Point coordinates.
__device__ __forceinline__ ProximityMortonRange proximity_morton_class_range(
    double px, double py, double radius, const proximity_morton::View& morton,
    uint32_t size_class) {
    const auto& header = *morton.header;
    const auto first = header.begin[size_class];
    const auto last = header.begin[size_class + 1];
    if (first >= last) return {last, last};
    const auto extent = header.extent;
    const auto& limits = header.classes[size_class];
    const double negative = -cuda::std::numeric_limits<double>::infinity();
    const double positive = cuda::std::numeric_limits<double>::infinity();
    // A possible bbox hit implies its center lies in this directed, outward
    // expansion. The asymmetric terms are intentional.
    const auto xmin = nextafter(
        __dsub_rd(__dsub_rd(px, radius), limits.right), negative);
    const auto xmax =
        nextafter(__dadd_ru(__dadd_ru(px, radius), limits.left), positive);
    const auto ymin = nextafter(
        __dsub_rd(__dsub_rd(py, radius), limits.upper), negative);
    const auto ymax =
        nextafter(__dadd_ru(__dadd_ru(py, radius), limits.lower), positive);
    if (xmax < double(extent.xmin) || xmin > double(extent.xmax) ||
        ymax < double(extent.ymin) || ymin > double(extent.ymax))
        return {last, last};
    const auto* scale = header.window_scale;
    const auto low = proximity_morton::class_key(
        size_class,
        proximity_morton::quantize_window_down(xmin, double(extent.xmin),
                                               double(extent.xmax), scale[0]),
        proximity_morton::quantize_window_down(ymin, double(extent.ymin),
                                               double(extent.ymax), scale[1]));
    const auto high = proximity_morton::class_key(
        size_class,
        proximity_morton::quantize_window_up(xmax, double(extent.xmin),
                                             double(extent.xmax), scale[2]),
        proximity_morton::quantize_window_up(ymax, double(extent.ymin),
                                             double(extent.ymax), scale[3]));
    const auto* keys = morton.keys;
    const auto begin = cuda::std::lower_bound(keys + first, keys + last, low);
    const auto end = cuda::std::upper_bound(begin, keys + last, high);
    return {uint64_t(begin - keys), uint64_t(end - keys), low, high};
}

// First position in [first, last) whose key is not below `value`: an
// exponential probe from `first`, then a binary search, so a near target
// costs a few loads and a far one about twice a plain binary search.
__device__ __forceinline__ uint64_t proximity_morton_seek(const uint64_t* keys,
                                                          uint64_t first,
                                                          uint64_t last,
                                                          uint64_t value) {
    uint64_t step = 1, stop = last;
    while (first < last) {
        const auto probe = first + step - 1;
        if (probe >= last) break;
        if (keys[probe] >= value) {
            stop = probe + 1;
            break;
        }
        first = probe + 1;
        step *= 2;
    }
    return uint64_t(cuda::std::lower_bound(keys + first, keys + stop, value) -
                    keys);
}

// Next position to examine after `position`, whose key lies in the class
// range but outside the class window: the first key at or after the
// window's BIGMIN, or `end`. Every skipped key is outside the window, so
// (contracts/proximity-morton-range.md) its row's center is too and the row
// is no candidate; the plain range scan would only have rejected it later.
__device__ __forceinline__ uint64_t proximity_morton_skip(
    const uint64_t* keys, uint64_t position, uint64_t end, uint64_t low,
    uint64_t high) {
    using namespace proximity_morton;
    const auto key = keys[position];
    const auto next = bigmin(key & code_mask, low & code_mask,
                             high & code_mask);
    if (next == UINT64_MAX) return end;
    return proximity_morton_seek(keys, position + 1, end,
                                 (key & ~code_mask) | next);
}

// Whether the overlay applies to this Point and radius at all.
__device__ __forceinline__ bool proximity_morton_applies(
    double px, double py, double radius,
    const proximity_morton::View& morton) {
    return morton.header && morton.keys && morton.rows && morton.count &&
           morton.header->valid && radius >= 0. &&
           radius < proximity::initial_distance &&
           (proximity_index::point_policies(px, py) &
            proximity_index::finite_bounds);
}

// The first nonempty class range at or after `size_class`; `found` false
// when none is left.
__device__ __forceinline__ bool proximity_morton_next_range(
    double px, double py, double radius, const proximity_morton::View& morton,
    uint32_t& size_class, ProximityMortonRange& range) {
    for (; size_class < proximity_morton::size_classes; ++size_class) {
        range = proximity_morton_class_range(px, py, radius, morton,
                                             size_class);
        if (range.begin < range.end) return true;
    }
    return false;
}

// The enumeration a lane fixed at its start: Morton lanes carry
// kMortonCursor; the others use the BVH when its policy flags apply.
__device__ __forceinline__ ProximityTraversalMode proximity_mode(
    const cugeo_geometry_cuda_rt_points& points, const uint8_t* flags, double radius,
    const ProximityTraversalState& state) {
    if (state.node & kMortonCursor) return ProximityTraversalMode::morton;
    return proximity_uses_index(points, flags, radius, state)
               ? ProximityTraversalMode::bvh
               : ProximityTraversalMode::linear;
}

__device__ __forceinline__ void start_proximity_traversal(
    const cugeo_geometry_cuda_rt_points& points, const cugeo_geometry_cuda_query_domain& domain, uint64_t point,
    double radius, const uint8_t* flags,
    const proximity_morton::View& morton,
    ProximityTraversalState& state) {
    state = {};
    state.point = point;
    state.region.zone = domain.region_begin;
    state.node = 1;
    state.done = points.states[points.operand_rows.slot(point)] != CUGEO_GEOMETRY_CUDA_NONEMPTY || !domain.region_count;
    if (state.done) return;
    const auto px = points.coordinates[4 * points.operand_rows.slot(point)];
    const auto py = points.coordinates[4 * points.operand_rows.slot(point) + 1];
    if (!proximity_morton_applies(px, py, radius, morton)) return;
    // A Point takes the overlay when its class ranges together are
    // substantially narrower than the relation (admit_span); otherwise the
    // canonical BVH, exactly as before the size classes.
    uint64_t span = 0;
    uint32_t first_class = proximity_morton::size_classes;
    ProximityMortonRange first{};
    for (uint32_t size_class = 0; size_class < proximity_morton::size_classes;
         ++size_class) {
        const auto range = proximity_morton_class_range(px, py, radius, morton,
                                                        size_class);
        if (range.begin >= range.end) continue;
        if (first_class == proximity_morton::size_classes) {
            first_class = size_class;
            first = range;
        }
        span += range.end - range.begin;
    }
    if (!proximity_morton::admit_span(span, morton.count)) return;
    if (!span) {
        state.done = 1;
        return;
    }
    state.node = kMortonCursor | first.begin;
    state.region.part = first_class;
    state.region.ring = first.end;
    state.region.zone = first.low;
    state.region.edge = first.high;
    state.region.winding = kMortonRangeCached;
}

__device__ __forceinline__ void advance_after_proximity_candidate(
    ProximityTraversalState& state, ProximityTraversalMode mode) {
    state.active = 0;
    if (mode == ProximityTraversalMode::bvh) {
        state.node = geometry::next_node(state.node);
    } else if (mode == ProximityTraversalMode::morton) {
        ++state.node;
        // The refinement overwrote the cached class range.
        state.region = {};
    } else {
        ++state.region.zone;
    }
}

__device__ __forceinline__ void advance_after_proximity_match(
    ProximityTraversalState& state) {
    advance_after_proximity_candidate(
        state, static_cast<ProximityTraversalMode>(state.active - 4));
}

// Advances one BVH/range, coarse rejection, exact membership, or exact
// distance transition. Pair publication and reduction remain outside this
// core, so every DWithin consumer shares one index and arithmetic path.
__device__ __forceinline__ ProximityTraversalEvent proximity_traversal_step(
    const cugeo_geometry_cuda_rt_points& points, const cugeo_geometry_cuda_prepared_view& view,
    const cugeo_geometry_cuda_query_domain& domain, double radius, const uint8_t* flags,
    const proximity_morton::View& morton,
    ProximityTraversalState& state, cugeo_geometry_cuda_query_control* control) {
    if (state.done) return ProximityTraversalEvent::done;
    if (state.active >= 4) return ProximityTraversalEvent::match;

    const auto px = points.coordinates[4 * points.operand_rows.slot(state.point)];
    const auto py = points.coordinates[4 * points.operand_rows.slot(state.point) + 1];
    const auto mode = state.active
                          ? static_cast<ProximityTraversalMode>(state.active - 1)
                          : proximity_mode(points, flags, radius, state);
    const auto regions = view.regions;

    if (!state.active) {
        if (mode == ProximityTraversalMode::morton) {
            auto position = state.node & ~kMortonCursor;
            uint32_t size_class = 0;
            ProximityMortonRange range{};
            if (state.region.winding == kMortonRangeCached) {
                size_class = static_cast<uint32_t>(state.region.part);
                range = {position, state.region.ring, state.region.zone,
                         state.region.edge};
            } else {
                // Resuming after a refinement of position - 1, which lies
                // in the range of its own class.
                size_class = static_cast<uint32_t>(
                    morton.keys[position - 1] >> proximity_morton::class_shift);
                range = proximity_morton_class_range(px, py, radius, morton,
                                                     size_class);
            }
            if (position >= range.end) {
                ++size_class;
                if (!proximity_morton_next_range(px, py, radius, morton,
                                                 size_class, range)) {
                    state.done = 1;
                    return ProximityTraversalEvent::done;
                }
                position = range.begin;
            }
            state.region.part = size_class;
            state.region.ring = range.end;
            state.region.zone = range.low;
            state.region.edge = range.high;
            state.region.winding = kMortonRangeCached;
            if (!proximity_morton::code_in_box(
                    morton.keys[position] & proximity_morton::code_mask,
                    range.low & proximity_morton::code_mask,
                    range.high & proximity_morton::code_mask)) {
                state.node = kMortonCursor |
                             proximity_morton_skip(morton.keys, position,
                                                   range.end, range.low,
                                                   range.high);
                return ProximityTraversalEvent::progress;
            }
            state.node = kMortonCursor | position;
            const auto zone = morton.rows[position];
            const auto* bounds = static_cast<const geometry::Box*>(view.bounds);
            if (zone == UINT64_MAX || zone < domain.region_begin ||
                zone - domain.region_begin >= domain.region_count ||
                regions.states[regions.operand_rows.slot(zone)] != CUGEO_GEOMETRY_CUDA_NONEMPTY ||
                proximity_index::rejects(
                    bounds[zone], proximity_index::finite_bounds, px, py,
                    radius)) {
                ++state.node;
                return ProximityTraversalEvent::progress;
            }
            state.region.zone = zone;
        } else if (mode == ProximityTraversalMode::bvh) {
            if (!state.node) {
                state.done = 1;
                return ProximityTraversalEvent::done;
            }
            const auto* tree = static_cast<const geometry::Box*>(view.tree);
            const auto* bounds = static_cast<const geometry::Box*>(view.bounds);
            // A padding node's empty box proves nothing to `rejects`, but it
            // holds no row: every NONEMPTY row has a present outward box and
            // an internal box is the union of its children.
            const auto box = geometry::tree_box(tree, bounds, view.order,
                                                view.tree_leaves, state.node);
            if (!geometry::present(box) ||
                proximity_index::rejects(box, flags[state.node], px, py,
                                         radius)) {
                state.node = geometry::next_node(state.node);
                return ProximityTraversalEvent::progress;
            }
            if (state.node < view.tree_leaves) {
                state.node *= 2;
                return ProximityTraversalEvent::progress;
            }
            state.region.zone = view.order[state.node - view.tree_leaves];
            if (state.region.zone == UINT64_MAX ||
                state.region.zone < domain.region_begin ||
                state.region.zone - domain.region_begin >= domain.region_count ||
                regions.states[regions.operand_rows.slot(state.region.zone)] != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                state.node = geometry::next_node(state.node);
                return ProximityTraversalEvent::progress;
            }
        } else {
            if (state.region.zone - domain.region_begin == domain.region_count) {
                state.done = 1;
                return ProximityTraversalEvent::done;
            }
            if (regions.states[regions.operand_rows.slot(state.region.zone)] != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                ++state.region.zone;
                return ProximityTraversalEvent::progress;
            }
        }

        const auto zone = state.region.zone;
        state.region = {};
        state.region.zone = zone;
        state.region.part = regions.row_parts[regions.operand_rows.offset(zone, false)];
        // Exact candidate continuation retains its enumeration mode without
        // another Morton binary search on every geometry edge transition.
        state.active = 1 + static_cast<int>(mode);
        metric_increment(
            reinterpret_cast<unsigned long long*>(&control->candidates),
            &control->error, domain.bounded_metrics);
        metric_increment(
            reinterpret_cast<unsigned long long*>(&control->refinements),
            &control->error, domain.bounded_metrics);
        // A prepared coverage certificate can decide the refinement
        // (contracts/proximity-index-proof.md, "Coverage certificates").
        switch (proximity_coverage_decision(view, zone, px, py, radius)) {
            case ProximityCoverageDecision::match:
                metric_increment(
                    reinterpret_cast<unsigned long long*>(&control->matches),
                    &control->error, domain.bounded_metrics);
                state.active = 4 + static_cast<int>(mode);
                return ProximityTraversalEvent::match;
            case ProximityCoverageDecision::no_match:
                advance_after_proximity_candidate(state, mode);
                return ProximityTraversalEvent::progress;
            case ProximityCoverageDecision::walk:
                break;
        }
        return ProximityTraversalEvent::progress;
    }

    uint8_t row_policies = 0;
    if (mode == ProximityTraversalMode::morton)
        row_policies = proximity_index::finite_bounds;
    else if (mode == ProximityTraversalMode::bvh && flags)
        row_policies = flags[state.node] & proximity_index::finite_bounds;
    const auto pruning =
        proximity_pruning(view, px, py, radius, row_policies);
    const int value =
        proximity::pruned_step(state.region, regions, px, py, radius, pruning);
    if (value == -2) {
        atomicExch(&control->error, 3);
        state.done = 1;
        return ProximityTraversalEvent::done;
    }
    if (value < 0) return ProximityTraversalEvent::progress;
    if (!value) {
        advance_after_proximity_candidate(state, mode);
        return ProximityTraversalEvent::progress;
    }
    metric_increment(reinterpret_cast<unsigned long long*>(&control->matches),
                     &control->error, domain.bounded_metrics);
    state.active = 4 + static_cast<int>(mode);
    return ProximityTraversalEvent::match;
}

// Shared bounded continuation scheduler for every prepared DWithin consumer.
// MatchSink owns publication/reduction only. Returning false leaves the exact
// current match pending for a later launch. `consumed`, when non-null, receives
// the work units actually debited.
template <class MatchSink>
__device__ __forceinline__ bool advance_proximity_traversal(
    const cugeo_geometry_cuda_rt_points& points, const cugeo_geometry_cuda_prepared_view& view,
    const cugeo_geometry_cuda_query_domain& domain, double radius, const uint8_t* flags,
    const proximity_morton::View& morton, uint64_t work,
    ProximityTraversalState& state, cugeo_geometry_cuda_query_control* control,
    MatchSink& sink, uint64_t* consumed = nullptr) {
    if (consumed) *consumed = 0;
    if (state.done) return false;
    uint64_t step = 0;
    for (; step < work && !state.done; ++step) {
        if (state.active >= 4) {
            if (!sink.resume(state)) break;
            continue;
        }
        const auto event = proximity_traversal_step(
            points, view, domain, radius, flags, morton, state, control);
        if (event == ProximityTraversalEvent::match && !sink.match(state))
            break;
    }
    if (consumed) *consumed = step;
    return !state.done;
}

}  // namespace cugeo_geometry_cuda::fragments
