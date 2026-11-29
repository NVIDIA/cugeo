// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_nearest.h"

#include "../fragments/persistent_lanes.cuh"
#include "../fragments/proximity_traversal.cuh"
#include "../geometry/proximity.cuh"
#include "../geometry/proximity_index.cuh"
#include "../geometry/tree_bounds.cuh"
#include "warp_aggregate.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>

#include <cub/device/device_scan.cuh>
#include <cuda/iterator>

#include <algorithm>
#include <cfloat>

namespace {

namespace warp = cugeo_geometry_cuda::warp;

using cugeo_geometry_cuda::geometry::Box;

struct State {
    cugeo_geometry_cuda::proximity::RegionState region;
    uint64_t query;
    uint64_t node;
    uint64_t target;
    uint64_t top_count;
    double radius;
    double previous_radius;
    int32_t refining;
    int32_t has_previous_radius;
    int32_t done;
    // Bit d records whether the node at depth d on the current path was
    // entered through its right child first (geometry::next_ordered).
    uint64_t first_right;
    // Exclusive output offset of this lane's retained pairs, produced by
    // `assemble_offsets` and consumed by `assemble_scatter`. It is written only
    // after every lane of the tile is done, so it never overlaps traversal use,
    // and `start` zeroes the whole state for the next query tile.
    uint64_t output_offset;
};

// Per-thread traversal telemetry. The advance loop bumps registers and pays a
// single warp-reduced atomic per counter per launch, rather than one
// same-address atomic per traversal step.
struct Tally {
    uint64_t tree_node_visits;
    uint64_t bbox_candidates;
    uint64_t refinements;
    uint64_t finite_distances;
    uint64_t radius_rounds;
    uint64_t exhaustive_rounds;
    uint64_t completed_queries;
    uint64_t steps;
};

// A relaxed read of the terminal error flag. `atomicAdd(&error, 0)` published
// nothing; it only cost a serialized same-address read-modify-write on every
// traversal step.
__device__ __forceinline__ uint32_t observed_error(
    const cugeo_geometry_cuda_point_region_nearest_control* control) {
    return *static_cast<const volatile uint32_t*>(&control->error);
}

__device__ __forceinline__ uint64_t source_row(
    const cugeo_geometry_cuda_prepared_view& view, uint64_t target) {
    return view.source_rows ? view.source_rows[target] : target;
}

__device__ __forceinline__ bool before(double left_distance,
                                       uint64_t left_target,
                                       double right_distance,
                                       uint64_t right_target) {
    return left_distance < right_distance ||
           (left_distance == right_distance && left_target < right_target);
}

// Prepared accelerators for one exact refinement of `leaf`'s target
// (fragments/proximity_traversal.cuh). Every part or edge run they skip has
// all candidates strictly above `radius` (contracts/proximity-index-proof.md,
// "What the guard covers"), and membership edges they skip are discarded by the step
// itself. `radius` is the smaller of the target's running minimum and the
// retained k-th distance. A skip above the running minimum cannot lower the
// minimum. A skip above the k-th distance can leave the published value
// above the true one only when both lie strictly above the k-th distance,
// which never decreases afterwards, so `retain_exact` drops the target
// either way and equal distances still reach the target tie-break. The
// round radius must not be used: a leaf refined in this round is never
// refined again, so its value has to be exact even above that radius.
__device__ __forceinline__ cugeo_geometry_cuda::fragments::ProximityPruning
refinement_pruning(const cugeo_geometry_cuda_prepared_view& view, const uint8_t* index_flags,
                   uint64_t leaf, double px, double py, double radius) {
    return {static_cast<const cugeo_geometry_cuda::geometry::EdgeBounds*>(view.edges),
            static_cast<const cugeo_geometry_cuda::geometry::EdgeBounds*>(
                view.edge_superblocks),
            static_cast<const Box*>(view.part_bounds),
            static_cast<const Box*>(view.part_superblocks),
            static_cast<const Box*>(view.bounds),
            view.coverage,
            cugeo_geometry_cuda::geometry::point_box(px, py),
            px,
            py,
            radius,
            uint8_t(index_flags ? index_flags[leaf] &
                                      cugeo_geometry_cuda::proximity_index::finite_bounds
                                : 0)};
}

__device__ double initial_radius(const cugeo_geometry_cuda_rt_points& points,
                                 const cugeo_geometry_cuda_prepared_view& view,
                                 uint64_t query, uint64_t k,
                                 uint64_t active_targets,
                                 const uint8_t* index_flags) {
    const auto px = points.coordinates[4 * points.operand_rows.slot(query)];
    const auto py = points.coordinates[4 * points.operand_rows.slot(query) + 1];
    // A query that must retain every eligible target gains nothing from a
    // radius schedule. The cursor clamps k to the eligible targets, so
    // equality covers every requested k at or above them.
    if (!index_flags || !active_targets || k >= active_targets ||
        !(index_flags[1] & cugeo_geometry_cuda::proximity_index::point_policies(px, py)))
        return double(FLT_MAX);

    const auto* tree = static_cast<const Box*>(view.tree);
    const auto* bounds = static_cast<const Box*>(view.bounds);
    const auto root = cugeo_geometry_cuda::geometry::tree_box(
        tree, bounds, view.order, view.tree_leaves, 1);
    if (!cugeo_geometry_cuda::geometry::present(root)) return double(FLT_MAX);

    const auto width = fmax(__dsub_ru(double(root.xmax), double(root.xmin)),
                            0.0);
    const auto height = fmax(__dsub_ru(double(root.ymax), double(root.ymin)),
                             0.0);
    const auto diagonal = hypot(width, height);
    const auto ratio = __ddiv_ru(double(k), double(active_targets));
    const auto area = __dmul_ru(width, height);
    const auto magnitude = fmax(
        1.0, fmax(fmax(fabs(double(root.xmin)), fabs(double(root.xmax))),
                  fmax(fabs(double(root.ymin)), fabs(double(root.ymax)))));
    const auto extent_guard =
        __dmul_ru(8.0 * double(FLT_EPSILON), magnitude);
    auto radius = width > extent_guard && height > extent_guard
                      ? sqrt(__ddiv_ru(__dmul_ru(ratio, area),
                                       3.14159265358979323846264338327950288))
                      : __dmul_ru(diagonal, sqrt(ratio));
    const auto floor = fmax(1.0, __dmul_ru(diagonal, 1.0e-9));
    radius = fmax(radius, floor);
    return isfinite(radius) && radius < double(FLT_MAX)
               ? radius
               : double(FLT_MAX);
}

__device__ void retain_exact(State& state, const cugeo_geometry_cuda_prepared_view& view,
                             uint64_t lane, uint64_t k, uint64_t* targets,
                             double* distances, Tally& tally) {
    // ST_Distance is NULL from the binary32 maximum up (the evaluator's
    // sentinel), so such a pair is ineligible, as in the general search.
    const auto distance = state.region.best;
    if (!(distance < double(FLT_MAX))) return;
    ++tally.finite_distances;
    const auto target = source_row(view, state.target);
    const auto base = lane * k;
    auto count = state.top_count;
    uint64_t position = count;
    if (count == k) {
        if (!before(distance, target, distances[base + k - 1],
                    targets[base + k - 1]))
            return;
        position = k - 1;
    } else {
        ++state.top_count;
    }
    while (position &&
           before(distance, target, distances[base + position - 1],
                  targets[base + position - 1])) {
        if (position < k) {
            distances[base + position] = distances[base + position - 1];
            targets[base + position] = targets[base + position - 1];
        }
        --position;
    }
    distances[base + position] = distance;
    targets[base + position] = target;
}

__device__ bool finish_round(State& state, uint64_t lane, uint64_t k,
                             const double* distances, Tally& tally) {
    ++tally.radius_rounds;
    const bool exhaustive = state.radius >= double(FLT_MAX);
    if (exhaustive) ++tally.exhaustive_rounds;
    const auto kth = lane * k + k - 1;
    if (exhaustive ||
        (state.top_count == k && distances[kth] <= state.radius)) {
        state.done = 1;
        ++tally.completed_queries;
        return true;
    }
    state.previous_radius = state.radius;
    state.has_previous_radius = 1;
    // Once k candidates are retained, the exact k-th distance is the smallest
    // radius that can satisfy the terminating test above, so every doubling
    // step strictly below it is guaranteed to fail that same test again. Jump
    // straight to it. The shell rule needs only a strictly increasing radius,
    // so the refined set still telescopes to exactly the leaves admitted at
    // the final radius: skipping intermediate radii removes rounds, not
    // leaves. With no k-th candidate yet there is nothing to jump to and the
    // original doubling schedule (and its round bound) is unchanged.
    const auto reachable = state.top_count == k ? distances[kth] : 0.0;
    state.radius = reachable > state.radius && reachable < double(FLT_MAX)
                       ? reachable
                       : (state.radius == 0.0
                              ? 1.0
                              : (state.radius >= double(FLT_MAX) * 0.5
                                     ? double(FLT_MAX)
                                     : state.radius * 2.0));
    state.node = 1;
    return false;
}

__global__ void validate_selection(const uint64_t* query_rows,
                                   uint64_t query_count,
                                   uint64_t point_rows,
                                   cugeo_geometry_cuda_point_region_nearest_control* control) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < query_count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = query_rows[i];
        if (row >= point_rows) {
            if (atomicCAS(&control->error,
                          CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK,
                          CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_QUERY_ROW) ==
                CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK) {
                control->error_query = row;
                control->error_target = i;
            }
            continue;
        }
        if (i && query_rows[i - 1] >= row &&
            atomicCAS(&control->error,
                      CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK,
                      CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_QUERY_ORDER) ==
                CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK) {
            control->error_query = row;
            control->error_target = i;
        }
    }
}

__global__ void preflight(cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view,
                          const uint64_t* query_rows, uint64_t first_query,
                          uint64_t query_count, int scan_targets,
                          cugeo_geometry_cuda_point_region_nearest_control* control) {
    // Register counts, published once per warp after the loops; every
    // thread of the 128-thread block reaches that point (warp_aggregate.cuh).
    uint64_t active = 0, null_queries = 0, empty = 0, targets = 0,
             inactive = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < query_count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = query_rows ? query_rows[i] : first_query + i;
        const auto state = points.states[points.operand_rows.slot(row)];
        if (state == CUGEO_GEOMETRY_CUDA_NONEMPTY)
            ++active;
        else if (state == CUGEO_GEOMETRY_CUDA_NULL)
            ++null_queries;
        else
            ++empty;
    }
    if (scan_targets) {
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i < view.regions.rows;
             i += uint64_t(gridDim.x) * blockDim.x) {
            if (view.regions.states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY)
                ++targets;
            else
                ++inactive;
        }
    }
    const auto tile = warp::full_warp();
    warp::add(tile, &control->active_queries, active);
    warp::add(tile, &control->null_queries, null_queries);
    warp::add(tile, &control->empty_queries, empty);
    warp::add(tile, &control->active_targets, targets);
    warp::add(tile, &control->inactive_targets, inactive);
}

__global__ void start(cugeo_geometry_cuda_rt_points points, const uint64_t* query_rows,
                      uint64_t first_query, cugeo_geometry_cuda_prepared_view view,
                      uint64_t query_count, uint64_t k,
                      uint64_t active_targets, const uint8_t* index_flags,
                      State* states,
                      cugeo_geometry_cuda_point_region_nearest_control* control) {
    // One thread, one increment: no warp collective is needed here.
    if (blockIdx.x == 0 && threadIdx.x == 0)
        atomicAdd(reinterpret_cast<unsigned long long*>(&control->query_tiles),
                  1ull);
    uint64_t completed = 0;
    for (uint64_t lane = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         lane < query_count;
         lane += uint64_t(gridDim.x) * blockDim.x) {
        auto& state = states[lane];
        state = {};
        state.query = query_rows ? query_rows[lane] : first_query + lane;
        if (state.query >= points.rows) {
            if (atomicCAS(&control->error,
                          CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK,
                          CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_QUERY_ROW) ==
                CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK)
                control->error_query = state.query;
            state.done = 1;
            continue;
        }
        state.node = 1;
        if (points.states[points.operand_rows.slot(state.query)] != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            state.done = 1;
            ++completed;
        } else {
            state.radius = initial_radius(points, view, state.query, k,
                                          active_targets, index_flags);
        }
    }
    warp::add(warp::full_warp(), &control->completed_queries, completed);
}


// `states`, `top_targets`, `top_distances` and `control` are disjoint,
// 256-byte-aligned slots of one cursor workspace allocation (see
// `providers/point_region_nearest_cursor.cpp::workspace`), and the geometry and
// index spans reached through `points`/`view`/`index_flags` are separate
// read-only allocations. `__restrict__` is therefore a true promise here, and
// it is what lets the per-lane `State` live in registers across the step loop.
__global__ void advance(cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view,
                        uint64_t query_count, uint64_t k,
                        const uint8_t* __restrict__ index_flags, uint64_t work,
                        State* __restrict__ states,
                        uint64_t* __restrict__ top_targets,
                        double* __restrict__ top_distances,
                        cugeo_geometry_cuda_point_region_nearest_control* __restrict__
                            control) {
    const auto* tree = static_cast<const Box*>(view.tree);
    const auto* bounds = static_cast<const Box*>(view.bounds);
    const auto regions = view.regions;
    Tally tally{};
    int unfinished = 0;
    for (uint64_t lane = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         lane < query_count;
         lane += uint64_t(gridDim.x) * blockDim.x) {
        // One thread owns lane `lane` for the whole launch, so a private copy
        // of the state is equivalent to operating on the global slot and keeps
        // every field access in registers.
        State state = states[lane];
        if (state.done) continue;
        const auto px = points.coordinates[4 * points.operand_rows.slot(state.query)];
        const auto py = points.coordinates[4 * points.operand_rows.slot(state.query) + 1];
        const bool indexed = index_flags &&
            cugeo_geometry_cuda::proximity_index::point_policies(px, py) &&
            state.radius >= 0.0 && state.radius < double(FLT_MAX);
        // Branch-and-bound radius. The round radius bounds the shell, but once
        // k candidates are retained the exact k-th distance is a strictly
        // tighter admissible bound: `rejects` is a proved lower bound on the
        // subtree distance and is strict, so a subtree it rejects at the k-th
        // distance holds only targets strictly farther than the current k-th
        // and can never displace it. The k-th distance never increases, so a
        // subtree dropped here stays non-viable in every later round even
        // though the shell rule will not revisit it. Derived from the retained
        // top-k, which is itself persistent, so nothing extra has to be
        // serialised for a suspended lane.
        const auto base = lane * k;
        double bound = state.top_count == k
                           ? fmin(state.radius, top_distances[base + k - 1])
                           : state.radius;
        for (uint64_t step = 0; step < work && !state.done; ++step) {
            ++tally.steps;
            if (observed_error(control) != CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK) {
                state.done = 1;
                break;
            }
            if (state.refining) {
                const auto kth = state.top_count == k
                                     ? top_distances[base + k - 1]
                                     : __longlong_as_double(
                                           0x7ff0000000000000ULL);
                const auto status = cugeo_geometry_cuda::proximity::detail::traversal_step(
                    state.region, regions, px, py,
                    cugeo_geometry_cuda::proximity::detail::ExactDistanceTraversal{},
                    refinement_pruning(view, index_flags, state.node, px, py,
                                       fmin(kth, state.region.best)));
                if (status == -2) {
                    if (atomicCAS(&control->error,
                                  CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK,
                                  CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_INVALID_TOPOLOGY) ==
                        CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK) {
                        control->error_query = state.query;
                        control->error_target = source_row(view, state.target);
                    }
                    state.done = 1;
                    break;
                }
                if (status < 0) continue;
                retain_exact(state, view, lane, k, top_targets,
                             top_distances, tally);
                if (state.top_count == k)
                    bound = fmin(bound, top_distances[base + k - 1]);
                state.refining = 0;
                state.node = cugeo_geometry_cuda::geometry::next_ordered(state.node,
                                                           state.first_right);
                continue;
            }
            if (!state.node) {
                finish_round(state, lane, k, top_distances, tally);
                bound = state.top_count == k
                            ? fmin(state.radius, top_distances[base + k - 1])
                            : state.radius;
                continue;
            }
            ++tally.tree_node_visits;
            const auto box = cugeo_geometry_cuda::geometry::tree_box(
                tree, bounds, view.order, view.tree_leaves, state.node);
            const auto policies = index_flags ? index_flags[state.node] : 0;
            // Padding leaves and every internal node covering only padding
            // carry the empty box, and `rejects` proves nothing about a box
            // that is not present, so without this test a query inside the
            // mixed right-spine boxes walks the whole padding forest. Every
            // NONEMPTY row has finite validated XY and therefore a present
            // outward box, and an internal box is the union of its children,
            // so a non-present node holds no eligible target.
            if (!cugeo_geometry_cuda::geometry::present(box)) {
                state.node = cugeo_geometry_cuda::geometry::next_ordered(state.node,
                                                           state.first_right);
                continue;
            }
            if (indexed && cugeo_geometry_cuda::proximity_index::rejects(
                               box, policies, px, py, bound)) {
                state.node = cugeo_geometry_cuda::geometry::next_ordered(state.node,
                                                           state.first_right);
                continue;
            }
            if (state.node < view.tree_leaves) {
                // Nearer child first, so the k-th distance, and with it the
                // bound, tightens sooner. The order changes only which
                // prunes fire; ties still break on the target row.
                state.node = cugeo_geometry_cuda::geometry::nearer_child(
                    tree, bounds, view.order, view.tree_leaves, state.node,
                    float(px), float(py), state.first_right);
                continue;
            }
            state.target = view.order[state.node - view.tree_leaves];
            if (state.target == UINT64_MAX ||
                regions.states[regions.operand_rows.slot(state.target)] != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                state.node = cugeo_geometry_cuda::geometry::next_ordered(state.node,
                                                           state.first_right);
                continue;
            }
            if (state.has_previous_radius &&
                !cugeo_geometry_cuda::proximity_index::rejects(
                    box, policies, px, py, state.previous_radius)) {
                state.node = cugeo_geometry_cuda::geometry::next_ordered(state.node,
                                                           state.first_right);
                continue;
            }
            ++tally.bbox_candidates;
            ++tally.refinements;
            state.region = {};
            state.region.zone = state.target;
            state.region.part = regions.row_parts[regions.operand_rows.offset(state.target, false)];
            state.region.best = __longlong_as_double(0x7ff0000000000000ULL);
            state.refining = 1;
            // A coverage cell that certifies the Point Interior proves the
            // distance-membership walk ends at exact zero
            // (contracts/proximity-index-proof.md, "Coverage certificates").
            if (view.coverage.grids && bounds &&
                cugeo_geometry_cuda::geometry::coverage_location(
                    view.coverage, state.target, bounds[state.target], px,
                    py) == cugeo_geometry_cuda::geometry::Interior) {
                state.region.best = 0.0;
                state.region.phase = cugeo_geometry_cuda::proximity::Finished;
            }
        }
        if (!state.done) unfinished = 1;
        states[lane] = state;
    }
    // One `pending` atomic per block instead of one per unfinished lane. Every
    // thread leaves the grid-stride loop, so the barrier is uniform.
    if (__syncthreads_or(unfinished) && !threadIdx.x)
        atomicExch(&control->pending, 1);
    const auto tile = warp::full_warp();
    warp::add(tile, &control->tree_node_visits, tally.tree_node_visits);
    warp::add(tile, &control->bbox_candidates, tally.bbox_candidates);
    warp::add(tile, &control->refinements, tally.refinements);
    warp::add(tile, &control->finite_distances, tally.finite_distances);
    warp::add(tile, &control->radius_rounds, tally.radius_rounds);
    warp::add(tile, &control->exhaustive_rounds, tally.exhaustive_rounds);
    warp::add(tile, &control->completed_queries, tally.completed_queries);
    warp::add(tile, &control->steps, tally.steps);
}

// Lane i's retained-pair count, and 0 at i == query_count, so the exclusive
// sum's last output is the tile's total.
struct RetainedCount {
    const State* states;
    uint64_t query_count;
    __device__ uint64_t operator()(uint64_t i) const {
        return i < query_count ? states[i].top_count : 0;
    }
};

// Offsets reuse state that is dead between assemble and the next start.
struct OutputOffset {
    State* states;
    uint64_t query_count;
    uint64_t* total;
    __device__ void operator()(uint64_t i, uint64_t offset) const {
        if (i < query_count)
            states[i].output_offset = offset;
        else
            *total = offset;
    }
};

cudaError_t assemble_offsets(void* scratch, size_t& bytes, uint64_t query_count,
                             State* states, uint64_t* total,
                             cudaStream_t stream) {
    return cub::DeviceScan::ExclusiveSum(
        scratch, bytes,
        cuda::transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                 RetainedCount{states, query_count}),
        cuda::tabulate_output_iterator(OutputOffset{states, query_count, total}),
        int64_t(query_count + 1), stream);
}

// Parallel scatter. Lane offsets are the prefix sum in lane order and ranks are
// written in rank order, so the packed bag is byte-identical to the previous
// single-thread pack.
__global__ void assemble_scatter(uint64_t query_count, uint64_t k,
                                 const State* __restrict__ states,
                                 const uint64_t* __restrict__ top_targets,
                                 const double* __restrict__ top_distances,
                                 uint64_t* __restrict__ packed_queries,
                                 uint64_t* __restrict__ packed_targets,
                                 double* __restrict__ packed_distances) {
    for (uint64_t lane = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         lane < query_count;
         lane += uint64_t(gridDim.x) * blockDim.x) {
        const auto count = states[lane].top_count;
        if (!count) continue;
        const auto query = states[lane].query;
        const auto source = lane * k;
        const auto output = states[lane].output_offset;
        for (uint64_t rank = 0; rank < count; ++rank) {
            packed_queries[output + rank] = query;
            packed_targets[output + rank] = top_targets[source + rank];
            packed_distances[output + rank] = top_distances[source + rank];
        }
    }
}

__global__ void emit(const uint64_t* packed_queries,
                     const uint64_t* packed_targets,
                     const double* packed_distances, uint64_t first,
                     uint64_t count, uint64_t* query_rows,
                     uint64_t* target_rows, double* distances) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * blockDim.x) {
        query_rows[i] = packed_queries[first + i];
        target_rows[i] = packed_targets[first + i];
        distances[i] = packed_distances[first + i];
    }
}

// Every kernel here is a plain grid-stride loop with no per-block workspace and
// no bounded-grid assumption, so the grid only has to be large enough to fill
// the device. The old 256-block cap left a >100-SM part at roughly two blocks
// per SM. 65535 matches the other device kernels.
unsigned blocks(uint64_t rows) {
    return static_cast<unsigned>(
        std::max<uint64_t>(1, std::min<uint64_t>(65535, (rows + 127) / 128)));
}

}  // namespace

extern "C" uint64_t cugeo_geometry_cuda_cpp_point_region_nearest_state_bytes() {
    return sizeof(State);
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_ready() {
    for (const void* kernel : {
             reinterpret_cast<const void*>(validate_selection),
             reinterpret_cast<const void*>(preflight),
             reinterpret_cast<const void*>(start),
             reinterpret_cast<const void*>(advance),
             reinterpret_cast<const void*>(assemble_scatter),
             reinterpret_cast<const void*>(emit)}) {
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess || attributes.localSizeBytes)
            return status == cudaSuccess ? int(cudaErrorInvalidConfiguration)
                                         : int(status);
    }
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_reset(
    cugeo_geometry_cuda_point_region_nearest_control* control, void* stream) {
    if (!control) return int(cudaErrorInvalidValue);
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(control, 0, sizeof(*control), cuda_stream);
    if (status != cudaSuccess) return int(status);
    status = cudaMemsetAsync(&control->error_query, 0xff,
                             2 * sizeof(uint64_t), cuda_stream);
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_preflight(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    const uint64_t* query_rows, uint64_t first_query, uint64_t query_count,
    int scan_targets,
    cugeo_geometry_cuda_point_region_nearest_control* control, void* stream) {
    if (!points || !view || !control ||
        (!query_rows &&
         (first_query > points->rows ||
          query_count > points->rows - first_query)))
        return int(cudaErrorInvalidValue);
    if (!query_count && (!scan_targets || !view->regions.rows)) return 0;
    const auto rows = std::max(
        query_count, scan_targets ? view->regions.rows : uint64_t{0});
    preflight<<<blocks(rows), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        *points, *view, query_rows, first_query, query_count, scan_targets,
        control);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_validate_selection(
    const uint64_t* query_rows, uint64_t query_count, uint64_t point_rows,
    cugeo_geometry_cuda_point_region_nearest_control* control, void* stream) {
    if (!control || (query_count && !query_rows))
        return int(cudaErrorInvalidValue);
    if (!query_count) return 0;
    validate_selection<<<blocks(query_count), 128, 0,
                         static_cast<cudaStream_t>(stream)>>>(
        query_rows, query_count, point_rows, control);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_start(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    const uint64_t* query_rows, uint64_t first_query, uint64_t query_count,
    uint64_t k, uint64_t active_targets,
    const uint8_t* index_flags, void* states, uint64_t* top_targets,
    double* top_distances, cugeo_geometry_cuda_point_region_nearest_control* control,
    void* stream) {
    if (!points || !view || !control || !k ||
        (!query_rows &&
         (first_query > points->rows ||
          query_count > points->rows - first_query)) ||
        (query_count && (!states || !top_targets || !top_distances)))
        return int(cudaErrorInvalidValue);
    if (!query_count) return 0;
    start<<<blocks(query_count), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        *points, query_rows, first_query, *view, query_count, k,
        active_targets, index_flags,
        static_cast<State*>(states), control);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_step(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    uint64_t query_count, uint64_t k, const uint8_t* index_flags,
    uint64_t work, void* states, uint64_t* top_targets,
    double* top_distances, cugeo_geometry_cuda_point_region_nearest_control* control,
    void* stream) {
    if (!points || !view || !control || !k || !work ||
        (query_count && (!states || !top_targets || !top_distances)))
        return int(cudaErrorInvalidValue);
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(&control->pending, 0,
                                  sizeof(control->pending), cuda_stream);
    if (status != cudaSuccess || !query_count) return int(status);
    advance<<<blocks(query_count), 128, 0, cuda_stream>>>(
        *points, *view, query_count, k, index_flags, work,
        static_cast<State*>(states), top_targets, top_distances, control);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_resident_lanes(
    uint64_t* lanes) {
    return cugeo_geometry_cuda::fragments::fold_resident_lanes(advance, 128, lanes);
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_assemble_scratch(
    uint64_t query_count, uint64_t* bytes) {
    size_t size = 0;
    const auto status =
        assemble_offsets(nullptr, size, query_count, nullptr, nullptr, nullptr);
    *bytes = size;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_assemble(
    uint64_t query_count, uint64_t k, void* states,
    const uint64_t* top_targets, const double* top_distances,
    uint64_t* packed_queries, uint64_t* packed_targets,
    double* packed_distances, void* scratch, uint64_t scratch_bytes,
    cugeo_geometry_cuda_point_region_nearest_control* control, void* stream) {
    if (!control || !k ||
        (query_count && (!states || !top_targets || !top_distances ||
                         !packed_queries || !packed_targets ||
                         !packed_distances || !scratch)))
        return int(cudaErrorInvalidValue);
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    if (!query_count)
        return int(cudaMemsetAsync(&control->tile_output_count, 0,
                                   sizeof(control->tile_output_count),
                                   cuda_stream));
    auto* lanes = static_cast<State*>(states);
    size_t size = scratch_bytes;
    const auto status =
        assemble_offsets(scratch, size, query_count, lanes,
                         &control->tile_output_count, cuda_stream);
    if (status != cudaSuccess) return int(status);
    assemble_scatter<<<blocks(query_count), 128, 0, cuda_stream>>>(
        query_count, k, lanes, top_targets, top_distances, packed_queries,
        packed_targets, packed_distances);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_nearest_emit(
    const uint64_t* packed_queries, const uint64_t* packed_targets,
    const double* packed_distances, uint64_t first, uint64_t count,
    uint64_t* query_rows, uint64_t* target_rows, double* distances,
    void* stream) {
    if ((count && (!packed_queries || !packed_targets || !packed_distances ||
                   !query_rows || !target_rows || !distances)) ||
        first > UINT64_MAX - count)
        return int(cudaErrorInvalidValue);
    if (!count) return 0;
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    emit<<<blocks(count), 128, 0, cuda_stream>>>(
        packed_queries, packed_targets, packed_distances, first, count,
        query_rows, target_rows, distances);
    return int(cudaGetLastError());
}
