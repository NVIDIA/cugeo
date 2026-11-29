// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "persistent_lanes.cuh"
#include "point_region_group.h"
#include "prepared_view.h"
#include "query.h"
#include "../geometry/edge_block_size.h"
#include "../geometry/point_region_coverage.cuh"
#include "../geometry/predicate.cuh"
#include "../geometry/tree_bounds.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <cstdint>

namespace cugeo_geometry_cuda::fragments {

// Warp-cooperative Point-group traversal for whole-domain Point-to-Region
// consumers (the dense reducer, classification and the prepared
// CountRows/Exists/NotExists consumers).
//
// A warp owns a group of at most 32 entries of a Point order (normally a
// point-quadtree leaf of device/point_region_order.h, so a group is a small
// spatial cell) and walks the prepared BVH, each candidate region's parts
// and each ring's edges once for the whole group. Every lane still evaluates
// its own Point with the sole evaluator geometry::edge_step_xy and the exact
// ring/part state machine of geometry::step:
//
//   * edges go through the evaluator's orientation filter first; a block of
//     edges it leaves undecided for some lane is taken again in the next
//     step, where those edges get the exact sign;
//   * a ring's result is Boundary if any evaluated edge is Boundary,
//     otherwise nonzero winding. Edge order inside a ring is irrelevant, so
//     rings are still walked one at a time in original order;
//   * a shell Outside leaves the part, a hole Interior leaves the part, a
//     completed shell with all holes Outside is Interior, and the first
//     terminal Boundary/Interior in original part order wins.
//
// The group only changes which edges and parts reach the evaluator, and only
// by rejecting ones that are provably no-ops for each lane still walking:
//
//   * Y: an edge whose outward fp32 Y interval misses a Point's outward fp32
//     envelope returns before any arithmetic in edge_step (the existing
//     fixed-range contract);
//   * west: an edge wholly west of the Point (max(ax,bx) < px) neither winds
//     nor is Boundary; edge_step_xy returns before its orientation;
//   * coverage: an admitted lane whose Point looks up a certified cell of
//     the region's prepared coverage grid takes that cell's location
//     (Interior or Outside), which preparation proved equal to this state
//     machine's result for every Point of the cell; it walks no part;
//   * edge blocks, 32-block superblocks, parts and 32-part superblocks are
//     rejected when their outward fp32 box satisfies Y or west for each
//     walking lane; a skipped part's shell is therefore Outside, exactly as
//     geometry::step would find it. Each ballot tests 32 of them, first
//     against the union of the walking lanes' envelopes and then against
//     each walking lane's own envelope.
//
// Lanes of one warp run the same control flow; every collective below is at
// a warp-uniform point with all 32 lanes participating.

// Parks every warp on "no group held" so the first launch claims groups.
template <class Storage>
__global__ void park_point_region_groups(Storage storage) {
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < storage.warps * kPointRegionGroupSize; i += stride) {
        if (i < storage.warps) {
            PointRegionGroupState idle{};
            idle.group = UINT64_MAX;
            idle.ring = UINT64_MAX;
            idle.ahead = UINT64_MAX;
            storage.states[i] = idle;
        }
        storage.windings[i] = 0;
    }
}

// Per-lane telemetry. Pair totals (candidates, refinements, matches) are
// exact per (Point, Region) as in the single-Point traversal; edge visits
// count exact evaluations and edge skips count edges of walked rings (plus
// skipped shells) that never reached the evaluator for that lane.
struct PointRegionGroupTotals {
    uint64_t candidates = 0, refinements = 0, matches = 0;
    uint64_t edge_visits = 0, edge_skips = 0, completed = 0;
    uint64_t covered = 0;  // admitted pairs decided by a coverage cell
};

struct PointRegionGroupLane {
    uint64_t entry;  // Point entry relative to the domain; UINT64_MAX: none
    uint64_t point;  // absolute Point row
    double px, py;
    geometry::Box box;
};

// Union of the envelopes of the lanes in `mask` (empty box when none).
__device__ __forceinline__ geometry::Box group_envelope(
    const LaneWarp& warp, const geometry::Box& box, uint32_t mask) {
    const bool mine = (mask >> warp.thread_rank()) & 1u;
    const auto empty = geometry::empty_box();
    return {cooperative_groups::reduce(warp, mine ? box.xmin : empty.xmin,
                                       cooperative_groups::less<float>()),
            cooperative_groups::reduce(warp, mine ? box.ymin : empty.ymin,
                                       cooperative_groups::less<float>()),
            cooperative_groups::reduce(warp, mine ? box.xmax : empty.xmax,
                                       cooperative_groups::greater<float>()),
            cooperative_groups::reduce(warp, mine ? box.ymax : empty.ymax,
                                       cooperative_groups::greater<float>())};
}

__device__ __forceinline__ bool y_reaches(float ymin, float ymax,
                                          const geometry::Box& envelope) {
    return !(envelope.ymin > ymax || envelope.ymax < ymin);
}

// Whether this lane's candidate bounds reach the envelope of any lane in
// `mask`: Y overlap and not wholly west (xmax >= Point xmin).
// A sparse group's union envelope can be far wider than its Points' own
// bands, so the union test is only the cheap first filter. The loop over
// `mask` is warp-uniform and every lane joins each broadcast.
__device__ __forceinline__ bool lanes_reach(const LaneWarp& warp,
                                            uint32_t mask,
                                            const geometry::Box& box,
                                            bool candidate, float ymin,
                                            float ymax, float xmax) {
    bool reach = false;
    for (auto rest = mask; rest; rest &= rest - 1) {
        const auto source = __ffs(rest) - 1;
        const auto low = warp.shfl(box.ymin, source);
        const auto high = warp.shfl(box.ymax, source);
        const auto west = warp.shfl(box.xmin, source);
        reach |= candidate && !(low > ymax || high < ymin) && xmax >= west;
    }
    return reach;
}

// 32-wide walk of the implicit BVH heap (node 1 is the root, leaves are
// [leaves, 2 * leaves)). Levels sit at binary depths 0, 5, 10, ... and the
// leaf depth, so a node's children at the next level form one contiguous run
// of at most 32 heap slots that one ballot tests. The walk is stackless:
// after finishing a subtree it re-tests the later siblings of its root, so a
// Point group still meets its candidate leaves in the binary DFS order.
__device__ __forceinline__ uint32_t bvh_depth(uint64_t node) {
    return 63u - uint32_t(__clzll(static_cast<long long>(node)));
}
// log2 of the number of heap slots from `node` to its next-level children.
__device__ __forceinline__ uint32_t bvh_child_shift(uint64_t node,
                                                    uint64_t leaves) {
    const auto depth = bvh_depth(node), last = bvh_depth(leaves);
    return last - depth < 5 ? last - depth : 5;
}
// log2 of the number of siblings in `node`'s level run (node != 1).
__device__ __forceinline__ uint32_t bvh_level_shift(uint64_t node) {
    const auto depth = bvh_depth(node);
    return depth - (depth - 1) / 5 * 5;
}

// Positions [first, end) of group `group` in the ordered domain.
struct PointRegionGroupSpan {
    uint64_t first, end;
};
__device__ __forceinline__ PointRegionGroupSpan group_span(
    const PointRegionGroups& groups, const cugeo_geometry_cuda_query_domain& domain,
    uint64_t group) {
    if (groups.starts) return {groups.starts[group], groups.starts[group + 1]};
    const auto first = group * kPointRegionGroupSize;
    const auto rest = domain.point_count - first;
    return {first,
            first + (rest < kPointRegionGroupSize ? rest
                                                  : kPointRegionGroupSize)};
}

__device__ __forceinline__ uint64_t group_count(
    const PointRegionGroups& groups, const cugeo_geometry_cuda_query_domain& domain) {
    return groups.starts ? *groups.count
                         : point_region_group_warps(domain.point_count);
}

// The lanes of group `group`; a NONEMPTY lane's box is point_box(px, py),
// or point_region_box(px, py) when `topology` (point/region predicates, which
// admit no non-finite Point; DWithin evaluates one numerically).
__device__ __forceinline__ PointRegionGroupLane load_group_lane(
    const LaneWarp& warp, const cugeo_geometry_cuda_rt_points& points,
    const cugeo_geometry_cuda_query_domain& domain, const PointRegionGroups& groups,
    uint64_t group, bool topology) {
    PointRegionGroupLane lane{UINT64_MAX, 0, 0., 0., geometry::empty_box()};
    const auto span = group_span(groups, domain, group);
    const auto position = span.first + warp.thread_rank();
    if (position < span.end) {
        lane.entry = groups.order ? groups.order[position] : position;
        lane.point = domain.point_begin + lane.entry;
        const auto slot = points.operand_rows.slot(lane.point);
        const bool present =
            groups.present ? position < *groups.present
                           : points.states[slot] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        if (present) {
            lane.px = points.coordinates[4 * slot];
            lane.py = points.coordinates[4 * slot + 1];
            lane.box = topology ? geometry::point_region_box(lane.px, lane.py)
                                : geometry::point_box(lane.px, lane.py);
        }
    }
    return lane;
}

struct PointRegionGroupStep {
    bool exhausted;  // the warp observed the end of the group domain
    bool holding;    // the warp still holds an unfinished or claimed group
};

// Runs one warp for at most `work` units (one BVH, part or block ballot
// round or ring transition each; edge evaluation debits one more per edge
// broadcast or per Point evaluated edge-parallel)
// and reports whether it observed the end of the group domain. The
// warp state and each lane's winding persist in `state`/`winding` across
// launches. `sink.match(warp, zone, hit, lane)` is called at a warp-uniform
// point once per coarse-admitted (group, region) with each lane's exact
// predicate result; it must not defer. It returns the lanes whose Points
// need no further region (an existence hit): they leave `active`, the BVH
// walk continues within the remaining lanes' envelope, and the group
// completes when no lane remains.
//
// With ClaimAhead, a warp walking a group claims the next one while at least
// `claimants` groups (the warps claiming from `next`) remain unclaimed, so a
// warp holds two groups only while every warp can still claim one. Each
// later traversal step issues one of that group's dependent loads: its span,
// its order entries, then its Points' coordinates (after their states when
// `groups.present` is null), so the walk covers their latency; when the
// current group completes the warp switches
// to the loaded lanes, finishing any load still due. The claimed group is
// parked in `ahead` and its loads are issued again on resume; a warp holding
// it holds a group. Every group is walked exactly once, by the warp
// that claimed it. `claimed_ahead`, when non-null, counts those claims.
template <bool ClaimAhead, class Sink>
__device__ __forceinline__ PointRegionGroupStep run_point_region_group(
    const LaneWarp& warp, const cugeo_geometry_cuda_rt_points& points,
    const cugeo_geometry_cuda_prepared_view& view, const cugeo_geometry_cuda_query_domain& domain,
    uint32_t operation, const PointRegionGroups& groups, uint64_t* next,
    uint64_t claimants, uint64_t* claimed_ahead, uint64_t work,
    PointRegionGroupState* state_slot,
    int64_t* winding_slot, PointRegionGroupTotals& totals, Sink& sink) {
    const auto* tree = static_cast<const geometry::Box*>(view.tree);
    const auto* bounds = static_cast<const geometry::Box*>(view.bounds);
    const auto* part_bounds =
        static_cast<const geometry::Box*>(view.part_bounds);
    const auto* part_superblocks =
        static_cast<const geometry::Box*>(view.part_superblocks);
    const auto* blocks = static_cast<const geometry::EdgeBounds*>(view.edges);
    const auto* superblocks =
        static_cast<const geometry::EdgeBounds*>(view.edge_superblocks);
    const auto& regions = view.regions;
    const auto rank = warp.thread_rank();
    const uint32_t bit = 1u << rank;

    auto s = *state_slot;
    int64_t winding = *winding_slot;
    PointRegionGroupLane lane{UINT64_MAX, 0, 0., 0., geometry::empty_box()};
    geometry::Box group_box = geometry::empty_box();
    if (s.group != UINT64_MAX) {
        lane = load_group_lane(warp, points, domain, groups, s.group, true);
        group_box = group_envelope(warp, lane.box, s.active);
    }
    // Envelope of the lanes walking the current part, cached per mask.
    uint64_t envelope_mask = UINT64_MAX;
    geometry::Box envelope = geometry::empty_box();
    const auto walking_envelope = [&](uint32_t mask) {
        if (envelope_mask != mask) {
            envelope = group_envelope(warp, lane.box, mask);
            envelope_mask = mask;
        }
        return envelope;
    };

    const auto limit = group_count(groups, domain);
    bool exhausted = false;
    uint64_t budget = work;

    // The next group's loads: claim, span, entry, coordinates, then ready;
    // declined (fewer unclaimed groups than claimants) and none (the domain
    // is exhausted) end them for this call.
    enum : uint32_t { kClaim, kSpan, kEntry, kPoint, kReady, kDeclined, kNone };
    constexpr uint64_t declined = UINT64_MAX - 1;
    uint32_t stage = s.ahead != UINT64_MAX ? kSpan : kClaim;
    uint64_t ahead_position = 0, ahead_entry = UINT64_MAX;
    bool ahead_present = false;
    double ahead_x = 0., ahead_y = 0.;
    const auto advance = [&] {
        if (stage == kClaim) {
            uint64_t claimed = declined;
            if (!rank) {
                auto counter = cugeo_geometry_cuda::cccl::atomic_ref(next);
                const auto taken =
                    counter.load(cuda::std::memory_order_relaxed);
                if (taken < limit && limit - taken >= claimants) {
                    claimed = counter.fetch_add(
                        1, cuda::std::memory_order_relaxed);
                    if (claimed >= limit)
                        claimed = UINT64_MAX;
                    else if (claimed_ahead)
                        cugeo_geometry_cuda::cccl::atomic_ref(claimed_ahead)
                            .fetch_add(1, cuda::std::memory_order_relaxed);
                }
            }
            claimed = warp.shfl(claimed, 0);
            if (claimed == declined) {
                stage = kDeclined;
            } else if (claimed == UINT64_MAX) {
                stage = kNone;
            } else {
                s.ahead = claimed;
                stage = kSpan;
            }
        } else if (stage == kSpan) {
            const auto span = group_span(groups, domain, s.ahead);
            ahead_position =
                span.first + rank < span.end ? span.first + rank : UINT64_MAX;
            stage = kEntry;
        } else if (stage == kEntry) {
            const auto position = ahead_position;
            ahead_entry = UINT64_MAX;
            ahead_present = false;
            if (position != UINT64_MAX) {
                ahead_entry = groups.order ? groups.order[position] : position;
                if (groups.present) ahead_present = position < *groups.present;
            }
            stage = kPoint;
        } else if (stage == kPoint) {
            if (ahead_entry != UINT64_MAX) {
                const auto slot = points.operand_rows.slot(domain.point_begin + ahead_entry);
                if (!groups.present)
                    ahead_present = points.states[slot] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
                if (ahead_present) {
                    ahead_x = points.coordinates[4 * slot];
                    ahead_y = points.coordinates[4 * slot + 1];
                }
            }
            stage = kReady;
        }
    };

    while (budget) {
        if constexpr (ClaimAhead) {
            if (s.group != UINT64_MAX && stage < kReady) advance();
        }
        if (s.group == UINT64_MAX) {
            uint64_t claimed = 0;
            bool loaded = false;
            if constexpr (ClaimAhead) {
                if (s.ahead != UINT64_MAX) {
                    while (stage < kReady) advance();
                    claimed = s.ahead;
                    loaded = true;
                } else if (stage == kNone) {
                    exhausted = true;
                    break;
                }
            }
            if (!loaded) {
                if (!rank) claimed = reserve_below(next, limit);
                claimed = warp.shfl(claimed, 0);
                if (claimed == UINT64_MAX) {
                    exhausted = true;
                    break;
                }
            }
            --budget;
            s = {};
            s.group = claimed;
            s.ring = UINT64_MAX;
            s.ahead = UINT64_MAX;
            if (loaded) {
                lane = {ahead_entry,
                        ahead_entry != UINT64_MAX
                            ? domain.point_begin + ahead_entry
                            : 0,
                        0., 0., geometry::empty_box()};
                if (ahead_present) {
                    lane.px = ahead_x;
                    lane.py = ahead_y;
                    lane.box = geometry::point_region_box(lane.px, lane.py);
                }
            } else {
                lane = load_group_lane(warp, points, domain, groups, claimed, true);
            }
            if (stage != kDeclined) stage = kClaim;
            s.active = warp.ballot(geometry::present(lane.box));
            s.node = s.active ? 1 : 0;
            s.descend = 1;
            group_box = group_envelope(warp, lane.box, s.active);
            envelope_mask = UINT64_MAX;
            winding = 0;
            continue;
        }
        if (!s.node) {
            if (!rank) {
                const auto span = group_span(groups, domain, s.group);
                totals.completed += span.end - span.first;
            }
            s.group = UINT64_MAX;
            continue;
        }
        if (!s.admitted) {
            // One 32-wide BVH step: descend into the current node's
            // children, or advance to its next overlapping sibling (see
            // bvh_level_shift). Leaves open a candidate region.
            --budget;
            const auto leaves = view.tree_leaves;
            const auto node = s.node;
            uint64_t first = 0, begin = 0, end = 0;
            if (node >= leaves) {
                // A single-leaf tree: the root is the only candidate.
                if (s.descend) begin = end = node, first = node;
            } else if (s.descend) {
                const auto shift = bvh_child_shift(node, leaves);
                first = node << shift;
                begin = first;
                end = first + (uint64_t(1) << shift);
            }
            if (!s.descend && node != 1) {
                const auto shift = bvh_level_shift(node);
                first = (node >> shift) << shift;
                begin = node + 1;
                end = first + (uint64_t(1) << shift);
            }
            bool reaches = false;
            if (node >= leaves && s.descend) {
                reaches = !rank && geometry::overlaps(
                                       group_box,
                                       geometry::tree_box(tree, bounds,
                                                          view.order, leaves,
                                                          node));
            } else if (begin + rank < end) {
                reaches = geometry::overlaps(
                    group_box, geometry::tree_box(tree, bounds, view.order,
                                                  leaves, begin + rank));
            }
            const auto mask = warp.ballot(reaches);
            if (!mask) {
                if (s.descend && node < leaves) {
                    s.descend = 0;  // no child overlaps: advance past node
                } else if (node == 1 || node >= leaves && s.descend) {
                    s.node = 0;  // traversal complete
                } else {
                    s.node = node >> bvh_level_shift(node);
                    s.descend = 0;
                }
                continue;
            }
            const auto next = begin + uint64_t(__ffs(mask) - 1);
            s.node = next;
            s.descend = next < leaves;
            if (next < leaves) continue;
            // A leaf: after its region the walk advances past it.
            const auto zone = view.order[next - leaves];
            if (zone == UINT64_MAX || zone < domain.region_begin ||
                zone - domain.region_begin >= domain.region_count) {
                if (leaves == 1) s.node = 0;
                continue;
            }
            const auto zone_box = bounds[zone];
            const bool candidate =
                (s.active & bit) && geometry::overlaps(lane.box, zone_box);
            const bool admitted =
                candidate &&
                geometry::coarse_admits(operation, lane.box, zone_box);
            totals.candidates += candidate;
            totals.refinements += admitted;
            const auto admitted_mask = warp.ballot(admitted);
            if (!admitted_mask) {
                if (leaves == 1) s.node = 0;
                continue;
            }
            uint32_t covered = 0, inside = 0;
            if (view.coverage.grids) {
                const auto location =
                    admitted ? geometry::coverage_location(
                                   view.coverage, zone, zone_box, lane.px,
                                   lane.py)
                             : -1;
                covered = warp.ballot(location >= 0);
                inside = warp.ballot(location == geometry::Interior);
                if (location >= 0) {
                    // None of the zone's directed edges reach the evaluator.
                    const auto first = regions.part_rings[regions.row_parts[regions.operand_rows.offset(zone, false)]];
                    const auto last =
                        regions.part_rings[regions.row_parts[regions.operand_rows.offset(zone, true)]];
                    totals.edge_skips += regions.ring_coordinates[last] -
                                         regions.ring_coordinates[first] -
                                         (last - first);
                    ++totals.covered;
                }
            }
            // One zone per warp makes this branch uniform for the ballot.
            if (regions.families[regions.operand_rows.slot(zone)] == 1) {
                const auto vertex = regions.ring_coordinates
                    [regions.part_rings[regions.row_parts[regions.operand_rows.offset(zone, false)]]];
                covered = admitted_mask;
                inside = warp.ballot(
                    admitted && geometry::point_vertex_location(
                                    regions, vertex, lane.px, lane.py) ==
                                    geometry::Interior);
            }
            uint32_t boundary = 0;
            if (geometry::reads_images(regions.source_families, operation) &&
                regions.imaged(regions.operand_rows.slot(zone))) {
                // An imaged row (warp-uniform: one zone, never covered):
                // every admitted lane takes the region rule here, as
                // geometry::step's Images variant does, and walks nothing.
                const int location =
                    admitted ? geometry::imaged_location(regions, zone,
                                                         lane.px, lane.py)
                             : geometry::Outside;
                covered = admitted_mask;
                inside = warp.ballot(location == geometry::Interior);
                boundary = warp.ballot(location == geometry::Boundary);
            }
            s.zone = zone;
            s.admitted = admitted_mask;
            s.live = admitted_mask & ~covered;
            s.interior = inside;
            s.in_part = 0;
            s.boundary = boundary;
            s.part = regions.row_parts[regions.operand_rows.offset(zone, false)];
            s.ring = UINT64_MAX;
            continue;
        }
        if (s.ring == UINT64_MAX) {
            --budget;
            const auto part_end = regions.row_parts[regions.operand_rows.offset(s.zone, true)];
            if (!s.live || s.part >= part_end) {
                int location = geometry::Outside;
                if (s.boundary & bit)
                    location = geometry::Boundary;
                else if (s.interior & bit)
                    location = geometry::Interior;
                const bool hit =
                    (s.admitted & bit) &&
                    geometry::predicate(location, operation,
                                        CUGEO_GEOMETRY_CUDA_POINT_REGION,
                                        regions.families[regions.operand_rows.slot(s.zone)]);
                totals.matches += hit;
                const auto retired = sink.match(warp, s.zone, hit, lane);
                s.admitted = s.live = s.in_part = 0;
                s.interior = s.boundary = 0;
                if (retired) {
                    s.active &= ~retired;
                    group_box = group_envelope(warp, lane.box, s.active);
                    if (!s.active) s.node = 0;
                }
                if (view.tree_leaves == 1) s.node = 0;
                continue;
            }
            const auto near = walking_envelope(s.live);
            // Parts skipped whole: every edge of them is a no-op here.
            const auto skip_parts = [&](uint64_t target) {
                if (target > part_end) target = part_end;
                if (s.live & bit) {
                    const auto from = regions.part_rings[s.part];
                    const auto to = regions.part_rings[target];
                    totals.edge_skips += regions.ring_coordinates[to] -
                                         regions.ring_coordinates[from] -
                                         (to - from);
                }
                s.part = target;
            };
            const auto reaches_box = [&](geometry::Box box, bool candidate) {
                bool reach = candidate && geometry::present(box) &&
                             y_reaches(box.ymin, box.ymax, near) &&
                             box.xmax >= near.xmin;
                if (warp.any(reach))
                    reach = lanes_reach(warp, s.live, lane.box, reach,
                                        box.ymin, box.ymax, box.xmax);
                return reach;
            };
            // Test 32 part superblocks (1,024 parts), then 32 parts, at once
            // against the live lanes.
            auto group_end = part_end;
            if (part_superblocks) {
                const auto first_superblock = s.part / kPointRegionGroupSize;
                const auto superblock = first_superblock + rank;
                const bool inside =
                    superblock * kPointRegionGroupSize < part_end;
                const auto mask = warp.ballot(reaches_box(
                    inside ? part_superblocks[superblock]
                           : geometry::empty_box(),
                    inside));
                if (!mask) {
                    skip_parts((first_superblock + kPointRegionGroupSize) *
                               kPointRegionGroupSize);
                    continue;
                }
                const auto offset = uint64_t(__ffs(mask) - 1);
                if (offset)
                    skip_parts((first_superblock + offset) *
                               kPointRegionGroupSize);
                const auto superblock_end =
                    (s.part / kPointRegionGroupSize + 1) *
                    kPointRegionGroupSize;
                if (superblock_end < group_end) group_end = superblock_end;
            }
            const auto candidate = s.part + rank;
            bool present = false;
            geometry::Box box = geometry::empty_box();
            if (candidate < group_end &&
                regions.part_rings[candidate] !=
                    regions.part_rings[candidate + 1]) {
                present = true;
                box = part_bounds ? part_bounds[candidate]
                                  : geometry::Box{-INFINITY, -INFINITY,
                                                  INFINITY, INFINITY};
            }
            const auto mask = warp.ballot(reaches_box(box, present));
            if (!mask) {
                skip_parts(s.part + kPointRegionGroupSize < group_end
                               ? s.part + kPointRegionGroupSize
                               : group_end);
                continue;
            }
            skip_parts(s.part + uint64_t(__ffs(mask) - 1));
            s.ring = regions.part_rings[s.part];
            s.edge = regions.ring_coordinates[s.ring];
            s.in_part = s.live;
            winding = 0;
            continue;
        }
        const auto first = regions.part_rings[s.part];
        const auto last = regions.part_rings[s.part + 1];
        const auto stop = regions.ring_coordinates[s.ring + 1] - 1;
        if (s.exact) {
            // The edges of the block at `edge` that the filter left
            // undecided (below) for a walking lane, with the exact sign. The
            // filter's decisions already counted; it decides the same way
            // again. Here, between rounds, few values are live, so that the
            // integer tail adds nothing to the registers of the round.
            --budget;
            auto end = (s.edge / geometry::edge_block_size + 1) *
                       geometry::edge_block_size;
            if (end > stop) end = stop;
            const bool walking = s.in_part & bit;
            bool boundary = false;
            #pragma unroll 1
            for (auto a = s.edge; a < end; ++a) {
                int64_t decided = 0;
                if (walking && !boundary &&
                    geometry::edge_step<false>(decided, regions, a, lane.px, lane.py) ==
                        geometry::Undecided)
                    boundary = geometry::edge_step(winding, regions, a, lane.px, lane.py) ==
                               geometry::Boundary;
            }
            const auto hits = warp.ballot(boundary);
            s.boundary |= hits;
            s.live &= ~hits;
            s.in_part &= ~hits;
            s.edge = end;
            s.exact = 0;
            continue;
        }
        if (!s.in_part) {
            --budget;
            ++s.part;
            s.ring = UINT64_MAX;
            continue;
        }
        if (s.edge >= stop) {
            --budget;
            const bool mine = s.in_part & bit;
            const bool inside = winding != 0;
            const auto leave =
                warp.ballot(mine && (s.ring == first ? !inside : inside));
            s.in_part &= ~leave;
            winding = 0;
            ++s.ring;
            if (s.ring == last) {
                s.interior |= s.in_part;
                s.live &= ~s.in_part;
                s.in_part = 0;
            }
            if (!s.in_part) {
                ++s.part;
                s.ring = UINT64_MAX;
            } else {
                s.edge = regions.ring_coordinates[s.ring];
            }
            continue;
        }
        // One scan round: skip 32 superblocks or 32 blocks per ballot, or
        // evaluate one block of at most 32 edges for every walking lane.
        --budget;
        const auto near = walking_envelope(s.in_part);
        const bool walking = s.in_part & bit;
        auto position = s.edge;
        const auto skip_to = [&](uint64_t target) {
            if (target > stop) target = stop;
            if (walking) totals.edge_skips += target - position;
            position = target;
        };
        if (superblocks) {
            const auto first_superblock = position / geometry::edge_superblock_size;
            const auto superblock = first_superblock + rank;
            geometry::EdgeBounds range{INFINITY, -INFINITY, -INFINITY};
            if (superblock * geometry::edge_superblock_size < stop)
                range = superblocks[superblock];
            bool reaches = y_reaches(range.ymin, range.ymax, near) &&
                           range.xmax >= near.xmin;
            if (warp.any(reaches))
                reaches = lanes_reach(warp, s.in_part, lane.box, reaches,
                                      range.ymin, range.ymax, range.xmax);
            const auto mask = warp.ballot(reaches);
            if (!mask) {
                skip_to((first_superblock + kPointRegionGroupSize) *
                        geometry::edge_superblock_size);
                s.edge = position;
                continue;
            }
            const auto offset = uint64_t(__ffs(mask) - 1);
            if (offset)
                skip_to((first_superblock + offset) *
                        geometry::edge_superblock_size);
        }
        geometry::EdgeBounds block_range{-INFINITY, INFINITY, INFINITY};
        if (blocks) {
            const auto superblock_end =
                (position / geometry::edge_superblock_size + 1) *
                geometry::edge_superblock_size;
            const auto first_block = position / geometry::edge_block_size;
            const auto block = first_block + rank;
            geometry::EdgeBounds range{INFINITY, -INFINITY, -INFINITY};
            if (block * geometry::edge_block_size < stop &&
                block * geometry::edge_block_size < superblock_end)
                range = blocks[block];
            bool reaches = y_reaches(range.ymin, range.ymax, near) &&
                           range.xmax >= near.xmin;
            if (warp.any(reaches))
                reaches = lanes_reach(warp, s.in_part, lane.box, reaches,
                                      range.ymin, range.ymax, range.xmax);
            const auto mask = warp.ballot(reaches);
            if (!mask) {
                skip_to(superblock_end);
                s.edge = position;
                continue;
            }
            const auto offset = uint64_t(__ffs(mask) - 1);
            if (offset)
                skip_to((first_block + offset) * geometry::edge_block_size);
            block_range = {warp.shfl(range.ymin, int(offset)),
                           warp.shfl(range.ymax, int(offset)),
                           warp.shfl(range.xmax, int(offset))};
        }
        auto end = (position / geometry::edge_block_size + 1) *
                   geometry::edge_block_size;
        if (end > stop) end = stop;
        const auto count = end - position;
        // Lane k loads directed edge position+k with coalesced reads. With
        // more edges than walking lanes each walking Point evaluates the
        // whole block at once (lane = edge, warp sum of winding, any
        // Boundary); otherwise each edge is broadcast to every walking lane.
        double ax = 0., ay = 0., bx = 0., by = 0.;
        if (rank < count) {
            ax = geometry::xy(regions, position + rank, 0);
            ay = geometry::xy(regions, position + rank, 1);
            bx = geometry::xy(regions, position + rank + 1, 0);
            by = geometry::xy(regions, position + rank + 1, 1);
        }
        bool boundary = false, undecided = false;
        uint64_t evaluated = 0;
        // Only walking Points whose own band reaches this block can meet
        // one of its edges; for the others every edge is a no-op.
        const bool visiting =
            walking &&
            y_reaches(block_range.ymin, block_range.ymax, lane.box) &&
            block_range.xmax >= lane.box.xmin;
        const auto visitors = warp.ballot(visiting);
        const auto walkers = uint32_t(__popc(visitors));
        if (walking && !visiting) totals.edge_skips += count;
        if (walkers < count) {
            for (auto rest = visitors; rest; rest &= rest - 1) {
                const auto source = __ffs(rest) - 1;
                const auto qx = warp.shfl(lane.px, source);
                const auto qy = warp.shfl(lane.py, source);
                int64_t turn = 0;
                const int step =
                    rank < count
                        ? geometry::edge_step_xy<false>(turn, ax, ay, bx, by, qx, qy)
                        : -1;
                const bool on_edge = step == geometry::Boundary;
                undecided |= step == geometry::Undecided;
                const auto sum = cooperative_groups::reduce(
                    warp, int(turn), cooperative_groups::plus<int>());
                const bool hit = warp.any(on_edge);
                if (int(rank) == source) {
                    evaluated = count;
                    boundary = hit;
                    if (!hit) winding += sum;
                }
            }
            budget -= budget < walkers ? budget : walkers;
        } else {
            #pragma unroll 4
            for (uint32_t k = 0; k < count; ++k) {
                const auto x0 = warp.shfl(ax, k), y0 = warp.shfl(ay, k);
                const auto x1 = warp.shfl(bx, k), y1 = warp.shfl(by, k);
                if (visiting && !boundary) {
                    ++evaluated;
                    const int step = geometry::edge_step_xy<false>(
                        winding, x0, y0, x1, y1, lane.px, lane.py);
                    boundary = step == geometry::Boundary;
                    undecided |= step == geometry::Undecided;
                }
            }
            budget -= budget < count ? budget : count;
        }
        totals.edge_visits += evaluated;
        const auto hits = warp.ballot(boundary);
        s.boundary |= hits;
        s.live &= ~hits;
        s.in_part &= ~hits;
        // An edge the filter left undecided for some lane: the next step
        // takes this block again for its undecided edges.
        if (warp.any(undecided)) {
            s.edge = position;
            s.exact = 1;
        } else {
            s.edge = end;
        }
    }
    if constexpr (!ClaimAhead) s.ahead = UINT64_MAX;
    if (!rank) *state_slot = s;
    *winding_slot = winding;
    return {exhausted, s.group != UINT64_MAX || s.ahead != UINT64_MAX};
}

}  // namespace cugeo_geometry_cuda::fragments
