// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "nearest_search.h"

#include "../fragments/persistent_lanes.cuh"
#include "../geometry/box_gap.cuh"
#include "../geometry/distance.cuh"
#include "../geometry/tree_bounds.cuh"
#include "../geometry/zones_view.h"
#include "cugeo/geometry/cuda/api.h"
#include "warp_aggregate.cuh"
#include "segments/primitives.cuh"

#include <cub/device/device_scan.cuh>
#include <cuda/iterator>
#include <cuda/std/bit>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>

namespace {

namespace distance = cugeo_geometry_cuda::distance;
namespace warp = cugeo_geometry_cuda::warp;
using cugeo_geometry_cuda::geometry::Box;

constexpr unsigned kThreads = 128;
constexpr uint64_t kMaximumGridBlocks = 65535;
constexpr unsigned kFullMask = 0xffffffffu;

using Lane = cugeo_geometry_cuda_cpp_nearest_lane;

struct MinimumLane {
    uint64_t query, count, offset;
    uint64_t node, emitted;
    double minimum;
};

unsigned blocks(uint64_t threads) {
    return unsigned(std::max<uint64_t>(1, std::min(kMaximumGridBlocks, (threads + kThreads - 1) / kThreads)));
}

distance::Side side_of(const cugeo_geometry_cuda_cpp_nearest_query& query) {
    distance::Side side;
    side.points = query.points;
    side.regions = cugeo_geometry_cuda::geometry::region_view(query.zones);
    side.region = query.region != 0;
    return side;
}

__device__ bool minimum_profile(const distance::Side& side, uint64_t row) {
    const auto slot = side.region ? side.regions.operand_rows.slot(row)
                                  : side.points.operand_rows.slot(row);
    const auto* dimensions = side.region ? side.regions.dimensions : side.points.dimensions;
    if (dimensions && dimensions[slot] != CUGEO_GEOMETRY_CUDA_XY) return false;
    if (!side.region) return true;
    const auto family = side.regions.families[slot];
    return family == 1 || family == 3 || family == 6;
}

__device__ __forceinline__ uint64_t source_row(const cugeo_geometry_cuda_prepared_view& view, uint64_t target) {
    return view.source_rows ? view.source_rows[target] : target;
}

__device__ __forceinline__ bool before(double left_distance, uint64_t left_target,
                                       double right_distance, uint64_t right_target) {
    return left_distance < right_distance ||
           (left_distance == right_distance && left_target < right_target);
}

// The exact bounds of query row `row` (warp-collective); any non-finite
// vertex gives the unbounded box, which proves nothing.
__device__ distance::Bounds query_bounds(const distance::Side& query, uint64_t row,
                                         unsigned lane) {
    constexpr distance::Bounds unbounded{-INFINITY, -INFINITY, INFINITY, INFINITY};
    if (!query.region) {
        const auto x = query.points.coordinates[4 * query.points.operand_rows.slot(row)];
        const auto y = query.points.coordinates[4 * query.points.operand_rows.slot(row) + 1];
        if (!isfinite(x) || !isfinite(y)) return unbounded;
        return {x, y, x, y};
    }
    const auto& regions = query.regions;
    const auto first_ring = regions.part_rings[regions.row_parts[regions.operand_rows.offset(row, false)]];
    const auto last_ring = regions.part_rings[regions.row_parts[regions.operand_rows.offset(row, true)]];
    const auto begin = regions.ring_coordinates[first_ring];
    const auto end = regions.ring_coordinates[last_ring];
    distance::Bounds box{INFINITY, INFINITY, -INFINITY, -INFINITY};
    bool finite = true;
    for (auto v = begin + lane; v < end; v += 32) {
        const auto x = distance::vx(query, v), y = distance::vy(query, v);
        finite = finite && isfinite(x) && isfinite(y);
        box = {fmin(box.xmin, x), fmin(box.ymin, y), fmax(box.xmax, x), fmax(box.ymax, y)};
    }
    if (!__all_sync(kFullMask, finite)) return unbounded;
    return distance::warp_bounds(box);
}

// The query box as an outward fp32 box, for ranking children only.
__device__ __forceinline__ Box ranking_box(distance::Bounds b) {
    return {cugeo_geometry_cuda::geometry::profile_down(b.xmin), cugeo_geometry_cuda::geometry::profile_down(b.ymin),
            cugeo_geometry_cuda::geometry::profile_up(b.xmax), cugeo_geometry_cuda::geometry::profile_up(b.ymax)};
}

// Inserts (distance, target) into the sorted retained run [0, count) of
// capacity k (warp-collective; the caller proved it belongs there). Entries
// from its position shift up one slot, 32 at a time from the tail, every lane
// reading before any lane writes.
__device__ void insert(double* distances, uint64_t* targets, uint64_t& count, uint64_t k,
                       double value, uint64_t target, unsigned lane) {
    unsigned below = 0;
    for (uint64_t i = lane; i < count; i += 32)
        below += before(distances[i], targets[i], value, target);
    for (unsigned offset = 16; offset; offset >>= 1)
        below += __shfl_xor_sync(kFullMask, below, offset);
    const uint64_t position = below;
    const uint64_t last = count < k ? count : k - 1;
    for (uint64_t end = last; end > position; end = end > position + 32 ? end - 32 : position) {
        const bool mine = end >= uint64_t(lane) + 1 && end - 1 - lane >= position;
        const uint64_t from = mine ? end - 1 - lane : 0;
        double moved_distance = 0;
        uint64_t moved_target = 0;
        if (mine) {
            moved_distance = distances[from];
            moved_target = targets[from];
        }
        __syncwarp();
        if (mine) {
            distances[from + 1] = moved_distance;
            targets[from + 1] = moved_target;
        }
        __syncwarp();
    }
    if (lane == 0) {
        distances[position] = value;
        targets[position] = target;
    }
    __syncwarp();
    if (count < k) ++count;
}

__global__ void __launch_bounds__(kThreads)
    preflight(cugeo_geometry_cuda_cpp_nearest_query query, cugeo_geometry_cuda_prepared_view view, const uint64_t* query_rows,
              uint64_t first_query, uint64_t query_count,
              cugeo_geometry_cuda_point_region_nearest_control* control) {
    const uint8_t* states = query.region ? query.zones.states : query.points.states;
    uint64_t active = 0, null_queries = 0, empty = 0, targets = 0, inactive = 0;
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < query_count;
         i += stride) {
        const auto state = states[query_rows ? query_rows[i] : first_query + i];
        if (state == CUGEO_GEOMETRY_CUDA_NONEMPTY)
            ++active;
        else if (state == CUGEO_GEOMETRY_CUDA_NULL)
            ++null_queries;
        else
            ++empty;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < view.regions.rows;
         i += stride) {
        if (view.regions.states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY)
            ++targets;
        else
            ++inactive;
    }
    const auto tile = warp::full_warp();
    warp::add(tile, &control->active_queries, active);
    warp::add(tile, &control->null_queries, null_queries);
    warp::add(tile, &control->empty_queries, empty);
    warp::add(tile, &control->active_targets, targets);
    warp::add(tile, &control->inactive_targets, inactive);
}

struct Tally {
    uint64_t visits, candidates, refinements, finite, completed;
};

// Strict-greater pruning preserves every value at or below the retained
// distance/cutoff, including exact all-minimum ties. Fixed-k equal-bound
// leaves can displace the retained boundary only with a smaller source row.
template <class Record, bool Minimum = false>
__global__ void __launch_bounds__(kThreads)
    solve(distance::Side query, uint64_t query_extent, cugeo_geometry_cuda_prepared_view view,
          const uint64_t* query_rows, uint64_t first_query, uint64_t lane_first,
          uint64_t lane_count, uint64_t k, Record* lanes, uint64_t* top_targets,
          double* top_distances, cugeo_geometry_cuda_point_region_nearest_control* control, double cutoff = INFINITY) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const auto* tree = static_cast<const Box*>(view.tree);
    const auto* bounds = static_cast<const Box*>(view.bounds);
    const distance::Side targets{{}, view.regions, true};
    Tally tally{};
    for (uint64_t w = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; w < lane_count;
         w += warps) {
        const auto slot = lane_first + w;
        const auto row = query_rows ? query_rows[slot] : first_query + slot;
        uint64_t count = 0;
        double minimum = double(FLT_MAX);
        double unsupported_lower = INFINITY;
        bool admitted = true;
        if constexpr (Minimum) {
            if (row < query_extent && distance::state(query, row) == CUGEO_GEOMETRY_CUDA_NONEMPTY)
                admitted = minimum_profile(query, row);
            if (!admitted && lane == 0)
                atomicCAS(&control->error, uint32_t(CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK),
                          uint32_t(CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_UNSUPPORTED_PROFILE));
        }
        if (admitted && row < query_extent && distance::state(query, row) == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            auto* distances = Minimum ? nullptr : top_distances + slot * k;
            auto* rows = Minimum ? nullptr : top_targets + slot * k;
            const auto box = query_bounds(query, row, lane);
            const auto ranking = ranking_box(box);
            double kth = INFINITY;
            if constexpr (Minimum) kth = cutoff;
            uint64_t kth_row = UINT64_MAX;
            uint64_t first_right = 0;
            uint64_t node = view.tree_leaves ? 1 : 0;
            while (node) {
                ++tally.visits;
                const auto node_box =
                    cugeo_geometry_cuda::geometry::tree_box(tree, bounds, view.order, view.tree_leaves, node);
                // Padding and padding-only subtrees carry the empty box; every
                // eligible target has a present one.
                if (!cugeo_geometry_cuda::geometry::present(node_box)) {
                    node = cugeo_geometry_cuda::geometry::next_ordered(node, first_right);
                    continue;
                }
                const double lower = distance::gap_lower_bound(box, node_box);
                if (lower > kth) {
                    node = cugeo_geometry_cuda::geometry::next_ordered(node, first_right);
                    continue;
                }
                if (node < view.tree_leaves) {
                    node = cugeo_geometry_cuda::geometry::nearer_child(tree, bounds, view.order,
                                                         view.tree_leaves, node, ranking,
                                                         first_right);
                    continue;
                }
                const auto target = view.order[node - view.tree_leaves];
                node = cugeo_geometry_cuda::geometry::next_ordered(node, first_right);
                if (target == UINT64_MAX || view.regions.states[target] != CUGEO_GEOMETRY_CUDA_NONEMPTY)
                    continue;
                if constexpr (Minimum) {
                    if (!minimum_profile(targets, target)) {
                        unsupported_lower = fmin(unsupported_lower, lower);
                        continue;
                    }
                }
                const auto source = source_row(view, target);
                if constexpr (!Minimum)
                    if (lower == kth && source > kth_row) continue;
                ++tally.candidates;
                ++tally.refinements;
                const double value =
                    distance::rows(query, row, targets, target, {0., kth}, lane);
                if (!(value < double(FLT_MAX))) continue;
                ++tally.finite;
                if constexpr (Minimum) {
                    if (value < minimum) {
                        minimum = value;
                        count = 1;
                    } else if (value == minimum) {
                        ++count;
                    }
                    kth = fmin(minimum, cutoff);
                } else {
                    if (count == k && !before(value, source, kth, kth_row)) continue;
                    insert(distances, rows, count, k, value, source, lane);
                    if (count == k) {
                        kth = distances[k - 1];
                        kth_row = rows[k - 1];
                    }
                }
            }
        }
        if (lane == 0) {
            if constexpr (Minimum) {
                if (unsupported_lower <= fmin(minimum, cutoff))
                    atomicCAS(&control->error, uint32_t(CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK),
                              uint32_t(CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_UNSUPPORTED_PROFILE));
                if (!count && distance::state(query, row) == CUGEO_GEOMETRY_CUDA_NONEMPTY &&
                    cutoff >= double(FLT_MAX))
                    atomicCAS(&control->error, uint32_t(CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_OK),
                              uint32_t(CUGEO_GEOMETRY_CUDA_POINT_REGION_NEAREST_UNRESOLVED));
                if (minimum > cutoff) count = 0;
                lanes[slot] = {row, count, 0, count ? 1u : 0u, 0, minimum};
            } else {
                lanes[slot] = {row, count, 0};
            }
            ++tally.completed;
        }
        __syncwarp();
    }
    const auto tile = warp::full_warp();
    warp::add(tile, &control->tree_node_visits, lane == 0 ? tally.visits : 0);
    warp::add(tile, &control->bbox_candidates, lane == 0 ? tally.candidates : 0);
    warp::add(tile, &control->refinements, lane == 0 ? tally.refinements : 0);
    warp::add(tile, &control->finite_distances, lane == 0 ? tally.finite : 0);
    warp::add(tile, &control->completed_queries, tally.completed);
}

// Lane i's retained-pair count, and 0 at i == query_count, so the exclusive
// sum's last output is the tile's total.
template <class Record>
struct RetainedCount {
    const Record* lanes;
    uint64_t query_count;
    __device__ uint64_t operator()(uint64_t i) const {
        return i < query_count ? lanes[i].count : 0;
    }
};

// Writes lane i's output offset, or the total at i == query_count. All-minimum
// lanes also clear `uniform`, which holds lane 0's count, at any other count.
template <class Record, bool Minimum>
struct OutputOffset {
    Record* lanes;
    uint64_t query_count;
    uint64_t* total;
    uint64_t* uniform;
    __device__ void operator()(uint64_t i, uint64_t offset) const {
        if (i == query_count) {
            *total = offset;
            return;
        }
        lanes[i].offset = offset;
        if constexpr (Minimum)
            if (lanes[i].count != lanes[0].count)
                cugeo_geometry_cuda::cccl::atomic_ref(uniform).store(
                    0, cuda::std::memory_order_relaxed);
    }
};

template <class Record, bool Minimum = false>
cudaError_t assemble_offsets(void* scratch, size_t& bytes, uint64_t query_count, Record* lanes,
                             uint64_t* total, uint64_t* uniform, cudaStream_t stream) {
    return cub::DeviceScan::ExclusiveSum(
        scratch, bytes,
        cuda::transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                 RetainedCount<Record>{lanes, query_count}),
        cuda::tabulate_output_iterator(
            OutputOffset<Record, Minimum>{lanes, query_count, total, uniform}),
        int64_t(query_count + 1), stream);
}

__global__ void assemble_scatter(uint64_t query_count, uint64_t k, const Lane* __restrict__ lanes,
                                 const uint64_t* __restrict__ top_targets,
                                 const double* __restrict__ top_distances,
                                 uint64_t* __restrict__ packed_queries,
                                 uint64_t* __restrict__ packed_targets,
                                 double* __restrict__ packed_distances) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < query_count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto record = lanes[i];
        for (uint64_t rank = 0; rank < record.count; ++rank) {
            packed_queries[record.offset + rank] = record.query;
            packed_targets[record.offset + rank] = top_targets[i * k + rank];
            packed_distances[record.offset + rank] = top_distances[i * k + rank];
        }
    }
}

__device__ __forceinline__ void minimum_emit_query(
    const distance::Side& query, const cugeo_geometry_cuda_prepared_view& view, uint64_t slot,
    MinimumLane* lanes, uint64_t first, uint64_t count,
    uint64_t* queries, uint64_t* targets, double* distances,
    Tally& tally, unsigned lane) {
    auto record = lanes[slot];
    const auto end = min(first + count, record.offset + record.count);
    if (record.offset + record.emitted >= end || record.offset + record.count <= first)
        return;
    const auto* tree = static_cast<const Box*>(view.tree);
    const auto* bounds = static_cast<const Box*>(view.bounds);
    const distance::Side target_side{{}, view.regions, true};
    const auto box = query_bounds(query, record.query, lane);
    while (record.node && record.offset + record.emitted < end) {
        const auto node = record.node;
        ++tally.visits;
        const auto node_box = cugeo_geometry_cuda::geometry::tree_box(
            tree, bounds, view.order, view.tree_leaves, node);
        if (!cugeo_geometry_cuda::geometry::present(node_box) ||
            distance::gap_lower_bound(box, node_box) > record.minimum) {
            record.node = cugeo_geometry_cuda::geometry::next_node(node);
            continue;
        }
        if (node < view.tree_leaves) {
            record.node = node * 2;
            continue;
        }
        record.node = cugeo_geometry_cuda::geometry::next_node(node);
        const auto target = view.order[node - view.tree_leaves];
        if (target == UINT64_MAX || view.regions.states[target] != CUGEO_GEOMETRY_CUDA_NONEMPTY)
            continue;
        ++tally.candidates;
        ++tally.refinements;
        const auto value = distance::rows(query, record.query, target_side, target,
                                           {0., record.minimum}, lane);
        if (value < double(FLT_MAX)) ++tally.finite;
        if (value != record.minimum) continue;
        if (lane == 0) {
            const auto output = record.offset + record.emitted - first;
            queries[output] = record.query;
            targets[output] = source_row(view, target);
            distances[output] = value;
        }
        ++record.emitted;
    }
    if (lane == 0) {
        lanes[slot].node = record.node;
        lanes[slot].emitted = record.emitted;
    }
    __syncwarp();
}

template <bool Search>
__global__ void __launch_bounds__(kThreads) minimum_emit(
    distance::Side query, cugeo_geometry_cuda_prepared_view view, uint64_t query_count,
    MinimumLane* lanes, uint64_t first, uint64_t count,
    uint64_t* queries, uint64_t* targets, double* distances,
    cugeo_geometry_cuda_point_region_nearest_control* control) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t first_warp = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t stride = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    Tally tally{};
    if constexpr (Search) {
        for (uint64_t rank = first_warp; rank < count; rank += stride) {
            const auto position = first + rank;
            const auto slot = cugeo_geometry_cuda::segments::first_at_least(0, query_count, position + 1,
                [&](uint64_t i) { return lanes[i].offset + lanes[i].count; });
            // Only a query's first required output position owns traversal.
            // Other warps read only immutable offsets/counts.
            if (position == max(first, lanes[slot].offset))
                minimum_emit_query(query, view, slot, lanes, first, count,
                                   queries, targets, distances, tally, lane);
        }
    } else {
        for (uint64_t slot = first_warp; slot < query_count; slot += stride)
            minimum_emit_query(query, view, slot, lanes, first, count,
                               queries, targets, distances, tally, lane);
    }
    const auto warp_tile = warp::full_warp();
    warp::add(warp_tile, &control->tree_node_visits, lane == 0 ? tally.visits : 0);
    warp::add(warp_tile, &control->bbox_candidates, lane == 0 ? tally.candidates : 0);
    warp::add(warp_tile, &control->refinements, lane == 0 ? tally.refinements : 0);
    warp::add(warp_tile, &control->finite_distances, lane == 0 ? tally.finite : 0);
}

int minimum_grid(uint64_t queries, unsigned& grid) {
    int device = 0, limit = 0;
    if (const auto status = cudaGetDevice(&device)) return int(status);
    if (const auto status = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxGridDimX, device))
        return int(status);
    if (limit <= 0) return int(cudaErrorInvalidConfiguration);
    constexpr unsigned queries_per_block = kThreads / 32;
    const auto needed = queries / queries_per_block + (queries % queries_per_block != 0);
    grid = static_cast<unsigned>(std::min<uint64_t>(std::max<uint64_t>(1, needed), limit));
    return 0;
}

}  // namespace

extern "C" uint64_t cugeo_geometry_cuda_cpp_nearest_search_lane_bytes() { return sizeof(Lane); }

extern "C" int cugeo_geometry_cuda_cpp_nearest_search_ready() {
    for (const void* kernel :
         {reinterpret_cast<const void*>(preflight), reinterpret_cast<const void*>(solve<Lane>),
          reinterpret_cast<const void*>(assemble_scatter)}) {
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess) return int(status);
    }
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_search_preflight(const cugeo_geometry_cuda_cpp_nearest_query* query,
                                                  const cugeo_geometry_cuda_prepared_view* view,
                                                  const uint64_t* query_rows,
                                                  uint64_t first_query, uint64_t query_count,
                                                  cugeo_geometry_cuda_point_region_nearest_control* control,
                                                  void* stream) {
    if (!query || !view || !control ||
        (!query_rows && (first_query > query->rows || query_count > query->rows - first_query)))
        return int(cudaErrorInvalidValue);
    const auto rows = std::max(query_count, view->regions.rows);
    if (!rows) return 0;
    preflight<<<blocks(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        *query, *view, query_rows, first_query, query_count, control);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_search_solve(const cugeo_geometry_cuda_cpp_nearest_query* query,
                                              const cugeo_geometry_cuda_prepared_view* view,
                                              const uint64_t* query_rows, uint64_t first_query,
                                              uint64_t lane_first, uint64_t lane_count,
                                              uint64_t k, void* lanes, uint64_t* top_targets,
                                              double* top_distances,
                                              cugeo_geometry_cuda_point_region_nearest_control* control,
                                              void* stream) {
    if (!query || !view || !control || !k ||
        (lane_count && (!lanes || !top_targets || !top_distances)))
        return int(cudaErrorInvalidValue);
    if (!lane_count) return 0;
    if (lane_count > UINT64_MAX / 32) return int(cudaErrorInvalidValue);
    solve<<<blocks(lane_count * 32), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        side_of(*query), query->rows, *view, query_rows, first_query, lane_first, lane_count, k,
        static_cast<Lane*>(lanes), top_targets, top_distances, control);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_search_resident_lanes(int minimum, uint64_t* lanes) {
    uint64_t threads = UINT64_MAX;
    const auto status =
        minimum ? cugeo_geometry_cuda::fragments::fold_resident_lanes(solve<MinimumLane, true>, kThreads, &threads)
                : cugeo_geometry_cuda::fragments::fold_resident_lanes(solve<Lane>, kThreads, &threads);
    if (status) return status;
    *lanes = std::min(*lanes, threads / 32);
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_search_assemble_scratch(uint64_t query_count, int minimum,
                                                                       uint64_t* bytes) {
    size_t size = 0;
    const auto status =
        minimum ? assemble_offsets<MinimumLane, true>(nullptr, size, query_count, nullptr, nullptr,
                                                      nullptr, nullptr)
                : assemble_offsets<Lane>(nullptr, size, query_count, nullptr, nullptr, nullptr, nullptr);
    *bytes = size;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_search_assemble(
    uint64_t query_count, uint64_t k, void* lanes, const uint64_t* top_targets,
    const double* top_distances, uint64_t* packed_queries, uint64_t* packed_targets,
    double* packed_distances, void* scratch, uint64_t scratch_bytes,
    cugeo_geometry_cuda_point_region_nearest_control* control, void* stream) {
    if (!control || !k ||
        (query_count && (!lanes || !top_targets || !top_distances || !packed_queries ||
                         !packed_targets || !packed_distances || !scratch)))
        return int(cudaErrorInvalidValue);
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    if (!query_count)
        return int(cudaMemsetAsync(&control->tile_output_count, 0,
                                   sizeof(control->tile_output_count), cuda_stream));
    auto* records = static_cast<Lane*>(lanes);
    size_t size = scratch_bytes;
    const auto status = assemble_offsets(scratch, size, query_count, records,
                                         &control->tile_output_count, nullptr, cuda_stream);
    if (status != cudaSuccess) return int(status);
    assemble_scatter<<<blocks(query_count), kThreads, 0, cuda_stream>>>(
        query_count, k, records, top_targets, top_distances, packed_queries, packed_targets,
        packed_distances);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_minimum_ready() {
    for (const void* kernel : {reinterpret_cast<const void*>(solve<MinimumLane, true>),
                              reinterpret_cast<const void*>(minimum_emit<false>),
                              reinterpret_cast<const void*>(minimum_emit<true>)}) {
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess) return int(status);
    }
    return 0;
}

extern "C" uint64_t cugeo_geometry_cuda_cpp_nearest_minimum_lane_bytes() { return sizeof(MinimumLane); }

extern "C" int cugeo_geometry_cuda_cpp_nearest_minimum_solve(
    const cugeo_geometry_cuda_cpp_nearest_query* query, const cugeo_geometry_cuda_prepared_view* view,
    const uint64_t* query_rows, uint64_t first_query, uint64_t lane_first,
    uint64_t lane_count, double cutoff, void* lanes,
    cugeo_geometry_cuda_point_region_nearest_control* control, void* stream) {
    unsigned grid = 0;
    if (const auto status = minimum_grid(lane_count, grid)) return status;
    solve<MinimumLane, true><<<grid, kThreads, 0,
                              static_cast<cudaStream_t>(stream)>>>(
        side_of(*query), query->rows, *view, query_rows, first_query, lane_first,
        lane_count, 1, static_cast<MinimumLane*>(lanes), nullptr, nullptr, control, cutoff);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_minimum_assemble(
    uint64_t query_count, void* lanes, void* scratch, uint64_t scratch_bytes,
    cugeo_geometry_cuda_point_region_nearest_control* control, void* stream) {
    if (!control || !query_count || !lanes || !scratch) return int(cudaErrorInvalidValue);
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto* records = static_cast<MinimumLane*>(lanes);
    auto* uniform =
        &reinterpret_cast<cugeo_geometry_cuda_cpp_nearest_minimum_control*>(control)->uniform_count;
    if (const auto status = cudaMemcpyAsync(uniform, &records[0].count, sizeof(*uniform),
                                            cudaMemcpyDeviceToDevice, cuda_stream))
        return int(status);
    size_t size = scratch_bytes;
    return int(assemble_offsets<MinimumLane, true>(scratch, size, query_count, records,
                                                   &control->tile_output_count, uniform,
                                                   cuda_stream));
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_minimum_emit(
    const cugeo_geometry_cuda_cpp_nearest_query* query, const cugeo_geometry_cuda_prepared_view* view,
    uint64_t query_count, void* lanes, uint64_t first, uint64_t count, uint64_t uniform_count,
    uint64_t* query_rows, uint64_t* target_rows, double* distances,
    cugeo_geometry_cuda_point_region_nearest_control* control, void* stream) {
    if (!count) return 0;
    if (!query_count) return int(cudaErrorInvalidValue);
    if (uniform_count > 1) {
        const auto begin = first / uniform_count;
        const auto end = (first + count - 1) / uniform_count + 1;
        if (end <= query_count && end - begin < query_count) {
            unsigned grid = 0;
            if (const auto status = minimum_grid(end - begin, grid)) return status;
            minimum_emit<false><<<grid, kThreads, 0,
                                  static_cast<cudaStream_t>(stream)>>>(
                side_of(*query), *view, end - begin,
                static_cast<MinimumLane*>(lanes) + begin, first, count,
                query_rows, target_rows, distances, control);
            return int(cudaGetLastError());
        }
    }
    // Each lookup checks at most bit_width(query_count) offsets. Division
    // keeps aggregate dispatch work below a direct scan without overflow.
    const bool search = count <= (query_count - 1) / cuda::std::bit_width(query_count);
    const auto work = search ? std::min(query_count, count) : query_count;
    unsigned grid = 0;
    if (const auto status = minimum_grid(work, grid)) return status;
    if (search)
        minimum_emit<true><<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            side_of(*query), *view, query_count, static_cast<MinimumLane*>(lanes), first, count,
            query_rows, target_rows, distances, control);
    else
        minimum_emit<false><<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            side_of(*query), *view, query_count, static_cast<MinimumLane*>(lanes), first, count,
            query_rows, target_rows, distances, control);
    return int(cudaGetLastError());
}
