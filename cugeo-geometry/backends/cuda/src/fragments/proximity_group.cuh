// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "point_region_group.cuh"
#include "proximity_traversal.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/std/limits>

#include <cfloat>
#include <cstdint>

namespace cugeo_geometry_cuda::fragments {

// Warp-cooperative Point-group DWithin traversal for the dense reducer and
// the prepared DWithin pair cursor.
//
// A warp owns a group of at most 32 entries of a Point order (a point-quadtree
// leaf of device/point_region_order.h) and walks the prepared BVH once for the
// group, testing a node's 32-slot child or sibling run with one ballot. Each
// candidate region row is then decided for every lane at once, with the
// single-Point traversal's own tests and evaluator:
//
//   * a lane's candidate test is proximity_index::rejects on the row's box
//     with the leaf's policy flags, the BVH-mode leaf test of
//     proximity_traversal_step;
//   * proximity_coverage_decision decides a candidate from the row's prepared
//     coverage grid, or sends it to the walk;
//   * the walking lanes refine the row together (refine_proximity_row): the
//     exact refinement of proximity_traversal_step, proximity::pruned_step
//     with proximity_pruning, with each ring's edges split across the warp.
//
// The group only changes which nodes, parts and edge blocks reach those
// tests. A node is skipped for the whole group only when its flag carries the
// finite-bounds policy and its box misses each active lane's own reach
// (proximity_group_reach of the lane's Point box); the general finite-bounds
// proof of contracts/proximity-index-proof.md then excludes every row under
// it for every lane, as it would have excluded it for each lane alone. The
// group reach, of the union of those boxes, contains every lane's reach and
// is tested first: a sparse group's union covers far more of the tree than
// its Points' own reaches. Parts and edge blocks are skipped as
// refine_proximity_row states.
//
// Lanes of one warp run the same control flow; every collective is at a
// warp-uniform point with all 32 lanes participating.

// Continuation storage for `lanes` lanes (rounded up to whole warps): one
// warp state per warp, then one region refinement state per lane.
struct ProximityGroupStorage {
    PointRegionGroupState* states;
    proximity::RegionState* regions;
    uint64_t warps;
};
__host__ __device__ constexpr uint64_t proximity_group_regions_offset(
    uint64_t lanes) {
    const auto bytes =
        point_region_group_warps(lanes) * sizeof(PointRegionGroupState);
    return (bytes + 255) / 256 * 256;
}
__host__ __device__ constexpr uint64_t proximity_group_storage_bytes(
    uint64_t lanes) {
    return proximity_group_regions_offset(lanes) +
           point_region_group_warps(lanes) * kPointRegionGroupSize *
               sizeof(proximity::RegionState);
}
inline ProximityGroupStorage proximity_group_storage(void* base,
                                                     uint64_t lanes) {
    auto* bytes = static_cast<uint8_t*>(base);
    return {reinterpret_cast<PointRegionGroupState*>(bytes),
            reinterpret_cast<proximity::RegionState*>(
                bytes + proximity_group_regions_offset(lanes)),
            point_region_group_warps(lanes)};
}

// Parks every warp on "no group held" so the first launch claims groups.
template <class Storage>
__global__ void park_proximity_groups(Storage storage) {
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < storage.warps; i += stride) {
        PointRegionGroupState idle{};
        idle.group = UINT64_MAX;
        idle.ahead = UINT64_MAX;
        storage.states[i] = idle;
    }
}

__device__ __forceinline__ float box_magnitude(const geometry::Box& b) {
    return fmaxf(fmaxf(fabsf(b.xmin), fabsf(b.xmax)),
                 fmaxf(fabsf(b.ymin), fabsf(b.ymax)));
}

// The fp32 box a node must overlap to stay a candidate for the group: the
// union `envelope` of the lanes' outward Point boxes widened by
// R = nextup(radius) + guard, rounded up, where guard is the general
// finite-bounds guard of proximity_index::rejects at the largest magnitude of
// `envelope` and the prepared root box `root`. For a node box inside `root`
// that misses it, every lane's Point p lies in `envelope`, so one axis gap
// from p to the box exceeds R exactly and its directed-down difference is at
// least R; p's own guard is at most `guard`, hence
// rd(gap - guard_p) >= rd(R - guard) >= nextup(radius) > radius, the general
// policy's rejection. Every box overlaps the result (no node is skipped) when
// a lane's Point is outside the finite-bounds range, whose outward box would
// not contain it, or the radius is outside the policy's range.
__device__ __forceinline__ geometry::Box proximity_group_reach(
    const geometry::Box& envelope, const geometry::Box& root, bool bounded,
    double radius) {
    constexpr double infinity = cuda::std::numeric_limits<double>::infinity();
    const geometry::Box everything{-INFINITY, -INFINITY, INFINITY, INFINITY};
    if (!bounded || !(radius >= 0.) ||
        !(radius < proximity::initial_distance) || !geometry::present(root))
        return everything;
    const double magnitude =
        fmax(1., double(fmaxf(box_magnitude(envelope), box_magnitude(root))));
    const double guard = proximity::gap_guard(magnitude);
    const double reach = __dadd_ru(nextafter(radius, infinity), guard);
    return {__double2float_rd(__dsub_rd(double(envelope.xmin), reach)),
            __double2float_rd(__dsub_rd(double(envelope.ymin), reach)),
            __double2float_ru(__dadd_ru(double(envelope.xmax), reach)),
            __double2float_ru(__dadd_ru(double(envelope.ymax), reach))};
}

// Whether proximity_index::rejects(box, finite_bounds, p, radius) holds for
// every Point p of finite bounds whose outward box lies in `envelope`, where
// `above` = proximity_index::radius_above(radius). Each axis gap from
// `envelope` to `box`, rounded down in binary32, is at most p's binary64
// directed-down gap (a binary32 value is a binary64 value), so the Chebyshev
// gap below is at most p's Euclidean gap; the guard, the binary32 form of
// proximity::gap_guard (exact), is taken at the largest magnitude of either
// box, at least p's own guard. Hence radius < above <= rd(gap - guard) implies rejects.
__device__ __forceinline__ bool proximity_envelope_rejects(
    const geometry::Box& box, const geometry::Box& envelope, float above) {
    if (!geometry::present(box) || !geometry::present(envelope)) return false;
    const float gx = fmaxf(__fsub_rd(box.xmin, envelope.xmax),
                           __fsub_rd(envelope.xmin, box.xmax));
    const float gy = fmaxf(__fsub_rd(box.ymin, envelope.ymax),
                           __fsub_rd(envelope.ymin, box.ymax));
    const float magnitude =
        fmaxf(1.f, fmaxf(box_magnitude(box), box_magnitude(envelope)));
    return above <= __fsub_rd(fmaxf(gx, gy), proximity::gap_guard(magnitude));
}

// One round of the open row's exact refinement, split across the warp. Each
// walking lane keeps its own proximity::RegionState and takes the sequential
// step's transitions at the step's own points (proximity::detail::
// traversal_step with ProximityPruning). The warp holds one part, ring and
// pass for every lane on them: on a ring, the Membership lanes walk it
// first, then the lanes its membership or shell test selected for the
// metric. A round tests 32 parts at once, or tests 32 edge superblocks,
// then 32 edge blocks, and evaluates the first block of at most 32 edges
// that some lane needs (lane = edge with a warp reduction when fewer lanes
// visit than edges remain, else each edge broadcast to them); it ends early
// when every candidate of a test is skipped.
//
// A candidate is skipped only when every lane of the pass skips it: first
// for the union envelope of their Points (proximity_envelope_rejects, or the
// Y band for membership), then candidate by candidate with each lane's own
// test (ProximityPruning::skip_part, the outward Y test of
// geometry::EdgeRangeSkip, or rejects on the part's xmin with the block's
// bounds as ProximityPruning::metric), each rejects test decided by
// proximity_index::decide where binary32 can tell. A part superblock
// skip_parts would take is taken part by part: rejects is monotone under box
// containment and Polygon and MultiPolygon rows have valid ring extents. A
// metric edge is evaluated for a lane unless decide rejects the edge's own
// outward box for its Point, which leaves its metric above the radius.
// Within one ring the step's result does not depend on edge order: winding
// is a sum, a Boundary edge makes the ring a member, and the running minimum
// of the evaluated candidates (each a strict-less update or zero) is their
// minimum in any order, which the step compares with the radius after an
// evaluated segment and at Finished; an unevaluated edge above the radius
// changes no such comparison. Each lane therefore
// reaches the rings its sequential step reaches, malformed extents included,
// and publishes the same verdict.
__device__ __forceinline__ void refine_proximity_row(
    const LaneWarp& warp, const cugeo_geometry_cuda_prepared_view& view,
    const PointRegionGroupLane& lane, double radius, uint8_t policies,
    PointRegionGroupState& s, proximity::RegionState& region,
    uint64_t& budget, PointRegionGroupTotals& totals,
    cugeo_geometry_cuda_query_control* control) {
    const auto& regions = view.regions;
    const auto* blocks = static_cast<const geometry::EdgeBounds*>(view.edges);
    const auto* superblocks =
        static_cast<const geometry::EdgeBounds*>(view.edge_superblocks);
    const auto* parts = static_cast<const geometry::Box*>(view.part_bounds);
    const auto rank = warp.thread_rank();
    const bool walking = (s.live >> rank) & 1u;
    const auto zone = s.zone;
    const auto pruning =
        proximity_pruning(view, lane.px, lane.py, radius, policies);
    const auto filter = proximity_index::filter(radius);
    // The envelope proof needs every lane of `mask` within finite bounds.
    const auto envelope_of = [&](uint32_t mask) {
        const bool bounded =
            !((mask >> rank) & 1u) ||
            (proximity_index::point_policies(lane.px, lane.py) &
             proximity_index::finite_bounds);
        const auto envelope = group_envelope(warp, lane.box, mask);
        return warp.all(bounded) && policies ? envelope
                                             : geometry::empty_box();
    };
    // The first lane whose candidate passes `far` for none and `need` for
    // some lane, or -1; the loop is warp-uniform.
    const auto first_needed = [&](bool candidate, bool far, auto need) {
        for (auto rest = warp.ballot(candidate && !far); rest;
             rest &= rest - 1) {
            const auto source = int(__ffs(rest) - 1);
            if (warp.any(need(source))) return source;
        }
        return -1;
    };
    bool failed = false;
    --budget;
    [&] {
        if (s.ring == UINT64_MAX) {
            const auto part_end = regions.row_parts[regions.operand_rows.offset(zone, true)];
            if (s.part == part_end) {
                if (walking) region.phase = proximity::Finished;
                return;
            }
            // A part every walking lane skips: empty, or rejected for the
            // envelope with the ring extents skip_part requires.
            const auto envelope = envelope_of(s.live);
            const auto own = s.part + rank;
            bool far = own >= part_end ||
                       regions.part_rings[own] == regions.part_rings[own + 1];
            if (!far && parts &&
                proximity_envelope_rejects(parts[own], envelope, filter.above)) {
                far = true;
                for (auto r = regions.part_rings[own];
                     r < regions.part_rings[own + 1]; ++r) {
                    const auto first = regions.ring_coordinates[r];
                    const auto last = regions.ring_coordinates[r + 1];
                    far &= first <= last && last <= regions.vertices &&
                           last - first >= 4;
                }
            }
            const auto found =
                first_needed(own < part_end, far, [&](int source) {
                    const auto part = s.part + uint64_t(source);
                    return walking &&
                           regions.part_rings[part] !=
                               regions.part_rings[part + 1] &&
                           !pruning.skip_part(regions, part, &filter);
                });
            if (found < 0) {
                const auto next = s.part + kPointRegionGroupSize;
                s.part = next < part_end ? next : part_end;
                region.part = s.part;
                return;
            }
            s.part += uint64_t(found);
            s.ring = regions.part_rings[s.part];
            s.edge = regions.ring_coordinates[s.ring];
            region.part = s.part + 1;
            if (walking && s.ring != regions.part_rings[s.part + 1] &&
                !pruning.skip_part(regions, s.part, &filter)) {
                region.part = s.part;
                region.ring = s.ring;
                region.winding = 0;
                region.phase = pruning.shell_outside(regions, zone, s.part)
                                   ? proximity::FirstVertex
                                   : proximity::Membership;
            }
            return;
        }
        const auto ring = s.ring;
        const auto begin = regions.ring_coordinates[ring];
        const auto end = regions.ring_coordinates[ring + 1];
        const bool on_ring = walking && region.part == s.part &&
                             region.ring == ring &&
                             region.phase != proximity::Component &&
                             region.phase != proximity::Finished;
        const bool point_row = end - begin == 1 && regions.families[regions.operand_rows.slot(zone)] == 1;
        if (end < begin || end > regions.vertices ||
            (end - begin < 4 && !point_row)) {
            failed = on_ring;
            if (failed) atomicExch(&control->error, 3);
            if (!warp.any(on_ring)) {
                s.ring = UINT64_MAX;
                ++s.part;
            }
            return;
        }
        const auto members =
            warp.ballot(on_ring && region.phase == proximity::Membership);
        // The metric pass starts once no lane walks the ring's membership,
        // which a Boundary edge can end before the ring's last edge.
        const bool starting =
            !members && on_ring && region.phase == proximity::FirstVertex;
        if (starting) {
            proximity::point_metric(region.best, lane.px, lane.py,
                                    geometry::xy(regions, begin, 0),
                                    geometry::xy(regions, begin, 1));
            region.phase = proximity::Segments;
        }
        if (warp.any(starting)) s.edge = begin;
        const bool metric = !members;
        const auto pass =
            members ? members
                    : warp.ballot(on_ring &&
                                  region.phase == proximity::Segments);
        if (!pass) {
            const auto next = warp.ballot(
                walking && region.part == s.part &&
                region.phase == proximity::Membership &&
                region.ring == ring + 1);
            if (next) {
                s.ring = ring + 1;
                s.edge = end;
            } else {
                s.ring = UINT64_MAX;
                ++s.part;
            }
            return;
        }
        const bool mine = (pass >> rank) & 1u;
        const auto stop = end - 1;
        if (s.edge >= stop) {
            if (mine && metric) {
                ++region.part;
                region.phase = proximity::Component;
            } else if (mine) {
                proximity::finish_membership(region, regions,
                                             region.winding != 0);
            }
            return;
        }
        const bool prune = !metric || (policies && parts && blocks);
        const float part_xmin = metric && parts ? parts[s.part].xmin : 0.f;
        const auto envelope = metric ? envelope_of(pass)
                                     : group_envelope(warp, lane.box, pass);
        const auto bounds_box = [&](const geometry::EdgeBounds& b) {
            return geometry::Box{part_xmin, b.ymin, b.xmax, b.ymax};
        };
        const auto far = [&](const geometry::EdgeBounds& b) {
            if (metric)
                return proximity_envelope_rejects(bounds_box(b), envelope,
                                                  filter.above);
            return envelope.ymin > b.ymax || envelope.ymax < b.ymin;
        };
        const auto needs = [&](const geometry::EdgeBounds& b) {
            if (metric)
                return !proximity_index::rejects(bounds_box(b), policies,
                                                 filter, lane.box, lane.px,
                                                 lane.py, radius);
            return !(lane.box.ymin > b.ymax || lane.box.ymax < b.ymin);
        };
        const auto first_bounds = [&](bool valid,
                                      const geometry::EdgeBounds& b) {
            return first_needed(valid, !valid || far(b), [&](int source) {
                const geometry::EdgeBounds candidate{
                    warp.shfl(b.ymin, source), warp.shfl(b.ymax, source),
                    warp.shfl(b.xmax, source)};
                return mine && needs(candidate);
            });
        };
        constexpr auto super = geometry::edge_superblock_size;
        constexpr auto block = geometry::edge_block_size;
        auto position = s.edge;
        if (prune && superblocks) {
            const auto first = position / super;
            const bool valid = (first + rank) * super < stop;
            const auto found = first_bounds(
                valid, valid ? superblocks[first + rank]
                             : geometry::EdgeBounds{});
            if (found < 0) {
                const auto target = (first + kPointRegionGroupSize) * super;
                s.edge = target < stop ? target : stop;
                return;
            }
            if (found) position = (first + uint64_t(found)) * super;
        }
        geometry::EdgeBounds bounds{};
        const bool tested = prune && blocks;
        if (tested) {
            const auto superblock_end = (position / super + 1) * super;
            const auto first = position / block;
            const auto start = (first + rank) * block;
            const bool valid = start < stop && start < superblock_end;
            const auto own = valid ? blocks[first + rank]
                                   : geometry::EdgeBounds{};
            const auto found = first_bounds(valid, own);
            if (found < 0) {
                s.edge = superblock_end < stop ? superblock_end : stop;
                return;
            }
            if (found) position = (first + uint64_t(found)) * block;
            bounds = {warp.shfl(own.ymin, found), warp.shfl(own.ymax, found),
                      warp.shfl(own.xmax, found)};
        }
        auto last = (position / block + 1) * block;
        if (last > stop) last = stop;
        const auto count = last - position;
        double ax = 0., ay = 0., bx = 0., by = 0.;
        if (rank < count) {
            ax = geometry::xy(regions, position + rank, 0);
            ay = geometry::xy(regions, position + rank, 1);
            bx = geometry::xy(regions, position + rank + 1, 0);
            by = geometry::xy(regions, position + rank + 1, 1);
        }
        // A metric edge whose outward box proximity_index::decide rejects
        // for a Point is not evaluated: the box holds both endpoints, which
        // the row's finite-bounds policy keeps in binary32 range (so the
        // directed conversions need no clamp), and by "What the guard covers"
        // in contracts/proximity-index-proof.md its candidate exceeds the
        // radius and cannot change how the running minimum compares with it.
        const auto edge_box = [&](double x0, double y0, double x1,
                                  double y1) {
            if (!metric || !policies) return geometry::empty_box();
            return geometry::Box{
                fminf(__double2float_rd(x0), __double2float_rd(x1)),
                fminf(__double2float_rd(y0), __double2float_rd(y1)),
                fmaxf(__double2float_ru(x0), __double2float_ru(x1)),
                fmaxf(__double2float_ru(y0), __double2float_ru(y1))};
        };
        const bool visiting = mine && (!tested || needs(bounds));
        const auto visitors = warp.ballot(visiting);
        const auto walkers = uint64_t(__popc(visitors));
        bool boundary = false;
        int64_t winding = 0;
        if (walkers < count) {
            const auto own = rank < count ? edge_box(ax, ay, bx, by)
                                          : geometry::empty_box();
            for (auto rest = visitors; rest; rest &= rest - 1) {
                const auto source = int(__ffs(rest) - 1);
                const double qx = warp.shfl(lane.px, source);
                const double qy = warp.shfl(lane.py, source);
                if (metric) {
                    const geometry::Box point{warp.shfl(lane.box.xmin, source),
                                              warp.shfl(lane.box.ymin, source),
                                              warp.shfl(lane.box.xmax, source),
                                              warp.shfl(lane.box.ymax, source)};
                    double best = proximity::initial_distance;
                    if (rank < count &&
                        proximity_index::decide(filter, point, own) >= 0)
                        proximity::segment_metric(best, qx, qy, ax, ay, bx,
                                                  by);
                    best = cooperative_groups::reduce(
                        warp, best, cooperative_groups::less<double>());
                    if (int(rank) == source && best < region.best)
                        region.best = best;
                } else {
                    auto edge = proximity::MembershipEdge{0, false};
                    if (rank < count)
                        edge = proximity::membership_edge(qx, qy, ax, ay, bx, by);
                    const auto sum = cooperative_groups::reduce(
                        warp, edge.crossing, cooperative_groups::plus<int>());
                    const bool on = warp.any(edge.boundary);
                    if (int(rank) == source) {
                        boundary = on;
                        winding = sum;
                    }
                }
            }
            budget -= budget < walkers ? budget : walkers;
        } else {
            for (uint32_t k = 0; k < count; ++k) {
                const auto x0 = warp.shfl(ax, k), y0 = warp.shfl(ay, k);
                const auto x1 = warp.shfl(bx, k), y1 = warp.shfl(by, k);
                if (!visiting) continue;
                if (metric) {
                    if (proximity_index::decide(filter, lane.box,
                                                edge_box(x0, y0, x1, y1)) >= 0)
                        proximity::segment_metric(region.best, lane.px,
                                                  lane.py, x0, y0, x1, y1);
                } else if (!boundary) {
                    const auto edge = proximity::membership_edge(
                        lane.px, lane.py, x0, y0, x1, y1);
                    boundary = edge.boundary;
                    winding += edge.crossing;
                }
            }
            budget -= budget < count ? budget : count;
        }
        if (visiting && metric && region.best <= radius)
            region.phase = proximity::Finished;
        if (visiting && !metric) {
            if (boundary)
                proximity::finish_membership(region, regions, true);
            else
                region.winding += winding;
        }
        s.edge = last;
    }();
    const bool done =
        walking && (failed || region.phase == proximity::Finished);
    const bool hit = done && !failed && radius >= region.best;
    s.live &= ~warp.ballot(done);
    s.interior |= warp.ballot(hit);
    totals.matches += hit;
}

// Runs one warp for at most `work` units (a claim, a BVH ballot round, or a
// round of refine_proximity_row, whose edge evaluation debits one more per
// edge broadcast or per Point evaluated edge-parallel) and reports whether it
// observed the end of the group domain. The warp state and each lane's
// refinement state persist in `state_slot`/`region_slot` across launches.
// `sink.match(warp, zone, hit, lane)` is called at a warp-uniform point once
// every candidate lane of a region row is decided, with each lane's exact
// DWithin result, and returns the warp-uniform mask of hit lanes it did not
// publish. A nonzero mask keeps the row open with only those lanes hit and
// ends the step; the next step calls `sink.match` again for exactly them
// before the walk continues, so every pair is published once.
// `totals.matches` counts each pair when its lane is decided, whatever the
// sink defers.
template <class Sink>
__device__ __forceinline__ PointRegionGroupStep run_proximity_group(
    const LaneWarp& warp, const cugeo_geometry_cuda_rt_points& points,
    const cugeo_geometry_cuda_prepared_view& view, const cugeo_geometry_cuda_query_domain& domain,
    double radius, const uint8_t* flags, const PointRegionGroups& groups,
    uint64_t* next, uint64_t work, PointRegionGroupState* state_slot,
    proximity::RegionState* region_slot, PointRegionGroupTotals& totals,
    cugeo_geometry_cuda_query_control* control, Sink& sink) {
    const auto* tree = static_cast<const geometry::Box*>(view.tree);
    const auto* bounds = static_cast<const geometry::Box*>(view.bounds);
    const auto& regions = view.regions;
    const auto leaves = view.tree_leaves;
    const auto rank = warp.thread_rank();
    const uint32_t bit = 1u << rank;

    auto s = *state_slot;
    PointRegionGroupLane lane{UINT64_MAX, 0, 0., 0., geometry::empty_box()};
    geometry::Box reach = geometry::empty_box(), own = geometry::empty_box();
    // The lanes' Points of the held group, the group's node reach and this
    // lane's own.
    const auto load_group = [&] {
        lane = load_group_lane(warp, points, domain, groups, s.group, false);
    };
    const auto widen = [&] {
        const bool bounded =
            !((s.active >> rank) & 1u) ||
            (proximity_index::point_policies(lane.px, lane.py) &
             proximity_index::finite_bounds);
        const auto root =
            geometry::tree_box(tree, bounds, view.order, leaves, 1);
        reach = proximity_group_reach(group_envelope(warp, lane.box, s.active),
                                      root, warp.all(bounded), radius);
        own = proximity_group_reach(lane.box, root, bounded, radius);
    };
    if (s.group != UINT64_MAX) {
        load_group();
        widen();
    }
    proximity::RegionState region{};
    if (s.admitted & s.live & bit) region = *region_slot;

    const auto limit = group_count(groups, domain);
    bool exhausted = false;
    uint64_t budget = work;
    while (budget) {
        if (s.group == UINT64_MAX) {
            uint64_t claimed = 0;
            if (!rank) claimed = reserve_below(next, limit);
            claimed = warp.shfl(claimed, 0);
            if (claimed == UINT64_MAX) {
                exhausted = true;
                break;
            }
            --budget;
            s = {};
            s.group = claimed;
            load_group();
            s.active = warp.ballot(geometry::present(lane.box));
            s.node = s.active ? 1 : 0;
            s.descend = 1;
            widen();
            continue;
        }
        if (s.admitted) {
            if (s.live) {
                refine_proximity_row(warp, view, lane, radius,
                                     flags[s.node] &
                                         proximity_index::finite_bounds,
                                     s, region, budget, totals, control);
                continue;
            }
            const uint32_t deferred = sink.match(
                warp, s.zone, (s.interior & bit) != 0, lane);
            if (deferred) {
                s.interior = deferred;
                break;
            }
            s.admitted = s.interior = 0;
            if (leaves == 1) s.node = 0;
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
        // One 32-wide BVH step of fragments/point_region_group.cuh: descend
        // into the current node's children, or advance to its next reached
        // sibling. Leaves open a candidate region row.
        --budget;
        const auto node = s.node;
        uint64_t begin = 0, end = 0;
        if (node >= leaves) {
            if (s.descend) begin = node, end = node + 1;
        } else if (s.descend) {
            const auto shift = bvh_child_shift(node, leaves);
            begin = node << shift;
            end = begin + (uint64_t(1) << shift);
        }
        if (!s.descend && node != 1) {
            const auto shift = bvh_level_shift(node);
            begin = node + 1;
            end = ((node >> shift) << shift) + (uint64_t(1) << shift);
        }
        bool reaches = false, near = false;
        geometry::Box box = geometry::empty_box();
        if (begin + rank < end) {
            const auto candidate = begin + rank;
            box = geometry::tree_box(tree, bounds, view.order, leaves,
                                     candidate);
            const bool bounded =
                flags[candidate] & proximity_index::finite_bounds;
            reaches = geometry::present(box) && !bounded;
            near = geometry::present(box) && bounded &&
                   geometry::overlaps(box, reach);
        }
        // The step takes only the first reached child; the walk tests the
        // later siblings again when it advances past that child. So the
        // near children are tested against the lanes' own reaches in order,
        // up to the first that some lane reaches.
        auto mask = warp.ballot(reaches);
        for (auto rest = warp.ballot(near); rest; rest &= rest - 1) {
            const auto source = int(__ffs(rest) - 1);
            if (mask && int(__ffs(mask) - 1) < source) break;
            const geometry::Box child{warp.shfl(box.xmin, source),
                                      warp.shfl(box.ymin, source),
                                      warp.shfl(box.xmax, source),
                                      warp.shfl(box.ymax, source)};
            if (warp.any((s.active & bit) &&
                         geometry::overlaps(child, own))) {
                mask |= 1u << source;
                break;
            }
        }
        if (!mask) {
            if (s.descend && node < leaves) {
                s.descend = 0;
            } else if (node == 1 || (node >= leaves && s.descend)) {
                s.node = 0;
            } else {
                s.node = node >> bvh_level_shift(node);
                s.descend = 0;
            }
            continue;
        }
        const auto found = begin + uint64_t(__ffs(mask) - 1);
        s.node = found;
        s.descend = found < leaves;
        if (found < leaves) continue;
        const auto zone = view.order[found - leaves];
        if (zone == UINT64_MAX || zone < domain.region_begin ||
            zone - domain.region_begin >= domain.region_count ||
            regions.states[regions.operand_rows.slot(zone)] != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            if (leaves == 1) s.node = 0;
            continue;
        }
        const bool candidate =
            (s.active & bit) &&
            !proximity_index::rejects(
                bounds[zone], flags[found],
                proximity_index::filter(radius),
                lane.box, lane.px, lane.py, radius);
        const auto decision =
            candidate
                ? proximity_coverage_decision(view, zone, lane.px, lane.py,
                                              radius)
                : ProximityCoverageDecision::no_match;
        const bool walking =
            candidate && decision == ProximityCoverageDecision::walk;
        if (walking) {
            region = {};
            region.zone = zone;
            region.part = regions.row_parts[regions.operand_rows.offset(zone, false)];
        }
        totals.candidates += candidate;
        totals.refinements += candidate;
        totals.matches +=
            candidate && decision == ProximityCoverageDecision::match;
        s.zone = zone;
        s.part = regions.row_parts[regions.operand_rows.offset(zone, false)];
        s.ring = UINT64_MAX;
        s.admitted = warp.ballot(candidate);
        s.live = warp.ballot(walking);
        s.interior = warp.ballot(
            candidate && decision == ProximityCoverageDecision::match);
        if (!s.admitted && leaves == 1) s.node = 0;
    }
    // The proximity walk never claims a next group.
    s.ahead = UINT64_MAX;
    if (!rank) *state_slot = s;
    if (s.admitted & s.live & bit) *region_slot = region;
    return {exhausted, s.group != UINT64_MAX};
}

}  // namespace cugeo_geometry_cuda::fragments
