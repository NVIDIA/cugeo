// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "prepared_view.h"
#include "query.h"
#include "consumers.cuh"
#include "../geometry/predicate.cuh"
#include "../geometry/tree_bounds.cuh"

namespace cugeo_geometry_cuda::fragments {

// Shared continuation for every prepared Point-to-Region topology consumer.
// The physical traversal may be fixed-block or part/Y-directory based, but the
// exact directed-edge authority remains geometry::point_region_step.
struct PointRegionTraversalState : geometry::State {
    uint64_t node;
    uint64_t point;
    int active;
    int pending_hit;
};

static_assert(sizeof(PointRegionTraversalState) == 88,
              "point-region continuation state layout changed");

enum class PointRegionTraversalEvent : uint32_t { progress = 0, match = 1 };
struct PointRegionTraversalStepResult {
    PointRegionTraversalEvent event;
    uint64_t consumed_work;
};

template <bool UseDirectory>
__device__ __forceinline__ auto point_region_traversal_result(
    PointRegionTraversalEvent event, uint64_t consumed_work) {
    if constexpr (UseDirectory)
        return PointRegionTraversalStepResult{event, consumed_work};
    else
        return event;
}

struct NeverSkipRegion {
    __device__ bool operator()(uint64_t) const { return false; }
};

__device__ __forceinline__ void finish_region_candidate(
    PointRegionTraversalState& state) {
    state.pending_hit = 0;
    state.active = 0;
    state.node = geometry::next_node(state.node);
}

// Advances exactly one BVH/coarse/topology transition or one budget-debited
// bounded run of Y-directory edges. Consumer-specific publication is
// deliberately outside this core: callers may accept a match immediately or
// leave it pending for bounded output admission. skip_region is a
// semantics-preserving completed-region shortcut. Images is geometry::step's.
template <bool UseDirectory, bool Images, class SkipRegion>
__device__ __forceinline__ auto point_region_traversal_step(
    const cugeo_geometry_cuda_rt_points& points, const cugeo_geometry_cuda_prepared_view& view,
    const cugeo_geometry_cuda_query_domain& domain, uint32_t operation,
    uint32_t operand_order, uint64_t work_remaining,
    PointRegionTraversalState& state, cugeo_geometry_cuda_query_control* control,
    SkipRegion skip_region, uint64_t* edge_visits = nullptr,
    uint64_t* edge_skips = nullptr) {
    const auto* tree = static_cast<const geometry::Box*>(view.tree);
    const auto* bounds = static_cast<const geometry::Box*>(view.bounds);
    const auto regions = view.regions;
    const double px = points.coordinates[4 * points.operand_rows.slot(state.point)];
    const double py = points.coordinates[4 * points.operand_rows.slot(state.point) + 1];
    const auto point = geometry::point_region_box(px, py);

    if (!state.active) {
        if (!geometry::overlaps(
                point, geometry::tree_box(tree, bounds, view.order,
                                          view.tree_leaves, state.node))) {
            state.node = geometry::next_node(state.node);
            return point_region_traversal_result<UseDirectory>(
                PointRegionTraversalEvent::progress, 1);
        }
        if (state.node < view.tree_leaves) {
            state.node *= 2;
            return point_region_traversal_result<UseDirectory>(
                PointRegionTraversalEvent::progress, 1);
        }
        state.zone = view.order[state.node - view.tree_leaves];
        if (state.zone == UINT64_MAX || state.zone < domain.region_begin ||
            state.zone - domain.region_begin >= domain.region_count) {
            state.node = geometry::next_node(state.node);
            return point_region_traversal_result<UseDirectory>(
                PointRegionTraversalEvent::progress, 1);
        }
        metric_increment(
            reinterpret_cast<unsigned long long*>(&control->candidates),
            &control->error, domain.bounded_metrics);
        if (!geometry::coarse_admits(operation, point, bounds[state.zone]) ||
            skip_region(state.zone)) {
            state.node = geometry::next_node(state.node);
            return point_region_traversal_result<UseDirectory>(
                PointRegionTraversalEvent::progress, 1);
        }
        geometry::begin_part<UseDirectory>(state,
                                           regions.row_parts[regions.operand_rows.offset(state.zone, false)]);
        state.active = 1;
        metric_increment(
            reinterpret_cast<unsigned long long*>(&control->refinements),
            &control->error, domain.bounded_metrics);
        return point_region_traversal_result<UseDirectory>(
            PointRegionTraversalEvent::progress, 1);
    }

    const auto fallback = geometry::EdgeRangeSkip{
        static_cast<const geometry::EdgeBounds*>(view.edges), point,
        static_cast<const geometry::EdgeBounds*>(view.edge_superblocks)};
    int location = -1;
    uint64_t consumed_work = 1;
    if constexpr (UseDirectory) {
        const auto exact = geometry::point_region_step<true, Images>(
            state, regions, px, py, &view.point_region_y, fallback,
            work_remaining, nullptr, edge_visits, edge_skips);
        location = exact.location;
        consumed_work = exact.consumed_work;
    } else {
        location = geometry::step<false, Images>(state, regions, px, py, fallback,
                                         nullptr, edge_visits, edge_skips);
    }
    if (location < 0)
        return point_region_traversal_result<UseDirectory>(
            PointRegionTraversalEvent::progress, consumed_work);
    const bool hit = geometry::predicate(location, operation, operand_order,
                                         regions.families[regions.operand_rows.slot(state.zone)]);
    if (!hit) {
        finish_region_candidate(state);
        return point_region_traversal_result<UseDirectory>(
            PointRegionTraversalEvent::progress, consumed_work);
    }
    metric_increment(reinterpret_cast<unsigned long long*>(&control->matches),
                     &control->error, domain.bounded_metrics);
    return point_region_traversal_result<UseDirectory>(
        PointRegionTraversalEvent::match, consumed_work);
}

// A false sink result retains the match for a later resume; consumed counts
// only debited work, so a persistent caller can spend the remaining budget.
template <bool UseDirectory, bool Images, class SkipRegion, class MatchSink>
__device__ __forceinline__ bool advance_point_region_traversal(
    const cugeo_geometry_cuda_rt_points& points, const cugeo_geometry_cuda_prepared_view& view,
    const cugeo_geometry_cuda_query_domain& domain, uint32_t operation,
    uint32_t operand_order, uint64_t work,
    PointRegionTraversalState& state, cugeo_geometry_cuda_query_control* control,
    SkipRegion skip_region, MatchSink& sink, uint64_t* edge_visits = nullptr,
    uint64_t* edge_skips = nullptr, uint64_t* consumed = nullptr) {
    if (consumed) *consumed = 0;
    if (state.done) return false;
    if constexpr (!UseDirectory) {
        // Preserve the original one-transition scheduler and its register
        // footprint for fixed-block traversal. Its exact step always consumes
        // one unit, so directory accounting must not enlarge this hot path.
        uint64_t step = 0;
        for (; step < work && state.node; ++step) {
            if (state.pending_hit) {
                if (!sink.resume(state)) break;
                continue;
            }
            const auto result = point_region_traversal_step<false, Images>(
                points, view, domain, operation, operand_order, 1, state,
                control, skip_region, edge_visits, edge_skips);
            if (result == PointRegionTraversalEvent::match &&
                !sink.match(state)) break;
        }
        if (consumed) *consumed = step;
    } else {
        uint64_t consumed_work = 0;
        while (consumed_work < work && state.node) {
            if (state.pending_hit) {
                if (!sink.resume(state)) break;
                ++consumed_work;
                continue;
            }
            const auto result = point_region_traversal_step<true, Images>(
                points, view, domain, operation, operand_order,
                work - consumed_work, state, control, skip_region, edge_visits,
                edge_skips);
            consumed_work += result.consumed_work;
            if (result.event == PointRegionTraversalEvent::match &&
                !sink.match(state)) break;
        }
        if (consumed) *consumed = consumed_work;
    }
    state.done = state.node == 0;
    return !state.done;
}

}  // namespace cugeo_geometry_cuda::fragments
