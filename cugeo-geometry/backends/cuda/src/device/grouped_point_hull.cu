// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "grouped_point_hull.h"

#include "../geometry/monotone_hull.cuh"
#include "../geometry/ring_area.cuh"
#include "segments/convex_hulls.h"
#include "segments/primitives.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>

#include <cub/device/device_segmented_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>
#include <cub/util_type.cuh>
#include <cub/version.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

// The primitive bridge (src/primitives/bridge.cu) exposes only whole-domain
// CUB radix sort, scan, select and reduce behind its own C ABI.  Segmented
// sort is not in that surface and the bridge is owned elsewhere, so this
// translation unit calls cub::DeviceSegmentedSort directly and mirrors
// the bridge's CCCL version policy and scratch-accounting convention.
static_assert(CUB_VERSION >= 300300 && CUB_VERSION < 400000,
              "grouped Point hull requires CCCL >=3.3,<4");
#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "The grouped Point hull sort forbids CUB debug synchronization"
#endif

namespace {

constexpr uint64_t alignment = 256;
constexpr unsigned block_threads = 128;
constexpr unsigned grid_cap = 65535;

__device__ __forceinline__ double point_x(const cugeo_geometry_cuda_rt_points& points,
                                           uint64_t row) {
    return points.coordinates[4 * points.operand_rows.slot(row)];
}

__device__ __forceinline__ double point_y(const cugeo_geometry_cuda_rt_points& points,
                                           uint64_t row) {
    return points.coordinates[4 * points.operand_rows.slot(row) + 1];
}

// Sort key of the hull order: exact binary64 X, then exact binary64 Y, then
// row ID.  Three stable segmented sorts, least-significant key first, over
// monotone_hull::order_key(X), order_key(Y) and the row ID itself produce
// that total order.  Nonempty Point ordinates are finite (geometry upload
// and device fill both validate it).
namespace monotone_hull = cugeo_geometry_cuda::geometry::monotone_hull;

// The points of sorted member positions (monotone_hull's accessor).
struct SortedPositions {
    const cugeo_geometry_cuda_rt_points& points;
    const uint64_t* rows;
    __device__ double x(uint64_t position) const { return point_x(points, rows[position]); }
    __device__ double y(uint64_t position) const { return point_y(points, rows[position]); }
};

__device__ __forceinline__ uint8_t member_state(const cugeo_geometry_cuda_rt_points& points, uint64_t row) {
    return points.states[points.operand_rows.slot(row)];
}

__device__ __forceinline__ void report_first(uint64_t* slot,
                                              uint64_t position) {
    atomicMin(reinterpret_cast<unsigned long long*>(slot),
              static_cast<unsigned long long>(position));
}

__global__ void preflight_initialize(
    cugeo_geometry_cuda_grouped_point_hull_control* control) {
    *control = {};
    control->invalid_offset_position=control->invalid_row_position=control->nonfinite_position=UINT64_MAX;
}

// Reports the smallest invalid offset position, as an ordered scan would:
// atomicMin makes the value independent of which thread arrives first.
__global__ void preflight_offsets(const uint64_t* group_offsets,
                                  uint64_t member_count, uint64_t group_count,
                                  cugeo_geometry_cuda_grouped_point_hull_control* control) {
    for (auto position = cugeo_geometry_cuda::segments::thread_index(); position <= group_count;
         position += cugeo_geometry_cuda::segments::thread_count()) {
        if (cugeo_geometry_cuda::segments::BadGroupOffset{group_offsets, group_count, member_count}(position) != UINT64_MAX)
            report_first(&control->invalid_offset_position, position);
        else if (position != 0)
            atomicMax(reinterpret_cast<unsigned long long*>(&control->longest_group),
                      static_cast<unsigned long long>(group_offsets[position] - group_offsets[position - 1]));
    }
}

// An invalid offset suppresses the row and non-finite reports, leaving them
// UINT64_MAX.  The offset kernel has completed in stream order before this
// one starts.
__global__ void preflight_rows(const cugeo_geometry_cuda_rt_points points,
                               const uint64_t* point_rows,
                               uint64_t member_count,
                               cugeo_geometry_cuda_grouped_point_hull_control* control) {
    if (control->invalid_offset_position != UINT64_MAX) return;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t position = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         position < member_count; position += stride) {
        const uint64_t row = point_rows[position];
        if (row >= points.rows)
            report_first(&control->invalid_row_position, position);
        else if (points.states[points.operand_rows.slot(row)] == CUGEO_GEOMETRY_CUDA_NONEMPTY &&
                 (!isfinite(point_x(points, row)) || !isfinite(point_y(points, row))))
            report_first(&control->nonfinite_position, position);
    }
}

// One block per group, as a segmented reduction runs. It reads nothing when
// an offset or row is invalid: the earlier preflight kernels have completed
// in stream order and every read below depends on both being valid. NULL
// members carry no label; EMPTY members carry theirs.
__global__ void preflight_labels(const cugeo_geometry_cuda_rt_points points,
                                 const uint64_t* point_rows,
                                 const uint64_t* group_offsets,
                                 uint64_t group_count,
                                 cugeo_geometry_cuda_grouped_point_hull_control* control) {
    if (control->invalid_offset_position != UINT64_MAX ||
        control->invalid_row_position != UINT64_MAX)
        return;
    __shared__ int32_t low, high;
    for (uint64_t group = blockIdx.x; group < group_count; group += gridDim.x) {
        if (threadIdx.x == 0) {
            low = INT32_MAX;
            high = INT32_MIN;
        }
        __syncthreads();
        int32_t lo = INT32_MAX, hi = INT32_MIN;
        for (uint64_t position = group_offsets[group] + threadIdx.x;
             position < group_offsets[group + 1]; position += blockDim.x) {
            const auto slot = points.operand_rows.slot(point_rows[position]);
            if (points.states[slot] == CUGEO_GEOMETRY_CUDA_NULL) continue;
            lo = min(lo, points.row_srid[slot]);
            hi = max(hi, points.row_srid[slot]);
        }
        if (lo <= hi) {
            atomicMin(&low, lo);
            atomicMax(&high, hi);
        }
        __syncthreads();
        if (threadIdx.x == 0 && low < high &&
            atomicCAS(&control->mixed_srid, 0u, 1u) == 0) {
            control->left_srid = low;
            control->right_srid = high;
        }
        __syncthreads();
    }
}

__global__ void seed_row_order(const uint64_t* point_rows,
                               uint64_t member_count, uint64_t* keys,
                               uint64_t* rows) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t position = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         position < member_count; position += stride) {
        const uint64_t row = point_rows[position];
        keys[position] = row;
        rows[position] = row;
    }
}

template <int component>
__global__ void build_ordinate_keys(const cugeo_geometry_cuda_rt_points points,
                                    const uint64_t* rows,
                                    uint64_t member_count, uint64_t* keys) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t position = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         position < member_count; position += stride) {
        const uint64_t row = rows[position];
        keys[position] = monotone_hull::order_key(component == 0 ? point_x(points, row)
                                                                 : point_y(points, row));
    }
}

// Final single-bit stable pass.  Members that are not CUGEO_GEOMETRY_CUDA_NONEMPTY are not
// hull candidates; moving them behind every candidate leaves the first
// candidate_count entries of each segment holding exactly the candidates, in
// the comparator's order, without a separate compaction pass.
__global__ void build_candidate_keys(const cugeo_geometry_cuda_rt_points points,
                                     const uint64_t* rows,
                                     uint64_t member_count, uint64_t* keys) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t position = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         position < member_count; position += stride)
        keys[position] =
            points.states[points.operand_rows.slot(rows[position])] == CUGEO_GEOMETRY_CUDA_NONEMPTY ? 0 : 1;
}

// Marks `row` selected, counting it once however many groups select it.
__device__ __forceinline__ void select_row(uint32_t* selected, uint64_t row,
                                           cugeo_geometry_cuda_grouped_point_hull_control* control) {
    if (atomicExch(selected + row, 1u) == 0u)
        atomicAdd(reinterpret_cast<unsigned long long*>(&control->selected_count),
                  1ull);
}

// The area (ring_area.cuh) of the closed ring of `vertices` >= 3 points
// at(0 .. vertices - 1), counterclockwise from the hull's first vertex in the
// sort order, measured by the whole warp; both paths measure every hull so.
template <class At>
__device__ double warp_hull_area(const At& at, uint64_t vertices, unsigned lane) {
    const auto ring = cugeo_geometry_cuda::geometry::warp_ring_area(
        [&](uint64_t k) { return at(k == vertices ? 0 : k); }, vertices + 1, lane);
    cugeo_geometry_cuda::geometry::RowAreaFold fold;
    fold.shell(ring);
    return fold.area();
}

// The generic path: one lane per group builds its chains.  kSelect == false
// writes validity and, the warp measuring each of its lanes' hulls in turn,
// the area of the group's exact hull.  kSelect == true instead marks the
// member rows the area depends on (CUGEO_GEOMETRY_CUDA grouped hull vertex selection,
// cuda_interop.h): every hull vertex once, the one or two distinct
// candidates of a group with fewer than three, the two extremes of a
// collinear group, and the first EMPTY member of a present group without a
// candidate.  The area of any union of selections equals the area of the
// union of their groups' members, bit for bit: the chains keep only strict
// extreme points, which are extreme in every superset they belong to, and the
// area depends only on the vertex set: the hull starts at its least vertex in
// the sort order and runs counterclockwise (RingOrder::from_first).
template <bool kSelect>
__global__ void execute(const cugeo_geometry_cuda_rt_points points, const uint64_t* point_rows,
                        const uint64_t* group_offsets, uint64_t group_count,
                        double* areas, uint8_t* validity, uint32_t* selected,
                        uint64_t* sorted_rows, uint64_t* hull_rows,
                        cugeo_geometry_cuda_grouped_point_hull_control* control) {
    constexpr unsigned full = 0xffffffffu;
    const unsigned lane = threadIdx.x & 31;
    const SortedPositions sorted{points, sorted_rows};
    for (uint64_t first = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x - lane;
         first < group_count; first += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t group = first + lane;
        uint64_t begin = 0, candidate_count = 0, m = 0, r = 0;
        do {
            if (group >= group_count) break;
            begin = group_offsets[group];
            const uint64_t end = group_offsets[group + 1];
            bool present = false;
            uint64_t first_present = UINT64_MAX;
            for (uint64_t position = begin; position < end; ++position) {
                const uint64_t row = point_rows[position];
                const uint8_t state = member_state(points, row);
                if (state != CUGEO_GEOMETRY_CUDA_NULL && !present) first_present = row;
                present |= state != CUGEO_GEOMETRY_CUDA_NULL;
                candidate_count += state == CUGEO_GEOMETRY_CUDA_NONEMPTY ? 1 : 0;
            }

            if constexpr (kSelect) {
                if (candidate_count == 0) {
                    if (present)
                        select_row(selected, points.operand_rows.slot(first_present), control);
                    break;
                }
            } else {
                areas[group] = 0.0;
                validity[group] = present ? 1 : 0;
                if (candidate_count < 3) break;
            }

            // sorted_rows already holds this group's members in the
            // comparator's total order with the non-candidates pushed past
            // candidate_count; the chains hold positions of it, one per
            // distinct point.
            auto* lower = hull_rows + 2 * begin;
            auto* upper = lower + candidate_count;
            uint64_t distinct = 0;
            m = monotone_hull::half_chain<1>(sorted, begin, begin, begin + candidate_count, lower,
                                             &distinct);
            r = monotone_hull::half_chain<-1>(sorted, begin, begin, begin + candidate_count, upper,
                                              &distinct);
            if constexpr (kSelect) {
                for (uint64_t i = 0; i < m; ++i)
                    select_row(selected, points.operand_rows.slot(sorted_rows[lower[i]]), control);
                for (uint64_t i = 1; i + 1 < r; ++i)
                    select_row(selected, points.operand_rows.slot(sorted_rows[upper[i]]), control);
            }
        } while (false);
        if constexpr (!kSelect) {
            // Each lane reads the chains the others wrote to hull_rows: the
            // barrier orders those global writes before the reads, which
            // __shfl_sync, exchanging registers only, does not.
            __syncwarp(full);
            for (unsigned l = 0; l < 32; ++l) {
                // from_first and vertices read only the chain lengths.
                const monotone_hull::RingOrder order{0, __shfl_sync(full, m, l),
                                                    __shfl_sync(full, r, l)};
                const uint64_t chains = __shfl_sync(full, begin, l);
                const uint64_t count = __shfl_sync(full, candidate_count, l);
                if (order.lower < 2 || order.vertices() < 3) continue;
                const auto* lower = hull_rows + 2 * chains;
                const auto* upper = lower + count;
                const double area = warp_hull_area(
                    [&](uint64_t k) {
                        bool on_lower = false;
                        const uint64_t i = order.from_first(k, &on_lower);
                        const uint64_t position = on_lower ? lower[i] : upper[i];
                        return cugeo_geometry_cuda::geometry::RingPoint{sorted.x(position), sorted.y(position)};
                    },
                    order.vertices(), lane);
                if (lane == l) areas[group] = area;
            }
        }
    }
}

// The parallel path, for a membership with a group of more than one chunk
// (segments/convex_hulls.h).

// One thread per group: the end of its candidates, which lead its sorted
// members, and no present member yet.
__global__ void group_candidates(const cugeo_geometry_cuda_rt_points points, const uint64_t* offsets,
                                 uint64_t groups, const uint64_t* sorted, uint64_t* ends,
                                 uint64_t* first_present) {
    for (uint64_t group = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; group < groups;
         group += uint64_t(gridDim.x) * blockDim.x) {
        ends[group] = cugeo_geometry_cuda::segments::first_at_least(
            offsets[group], offsets[group + 1], 1, [&](uint64_t position) -> uint64_t {
                return member_state(points, sorted[position]) == CUGEO_GEOMETRY_CUDA_NONEMPTY ? 0 : 1;
            });
        first_present[group] = UINT64_MAX;
    }
}

// One thread per member: a candidate's point in sorted order, and the first
// membership position of each group's present members.
__global__ void member_facts(const cugeo_geometry_cuda_rt_points points, const uint64_t* point_rows,
                             const uint64_t* offsets, uint64_t groups, const uint64_t* sorted,
                             uint64_t members, double* x, double* y, uint64_t* first_present) {
    for (uint64_t position = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         position < members; position += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t row = sorted[position];
        if (member_state(points, row) == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            x[position] = point_x(points, row);
            y[position] = point_y(points, row);
        }
        if (member_state(points, point_rows[position]) != CUGEO_GEOMETRY_CUDA_NULL)
            report_first(first_present + cugeo_geometry_cuda::segments::last_at_most(offsets, groups, position),
                         position);
    }
}

// The group of ring slot `slot`: ring slots of group g start at
// offsets[g] + g.
__device__ uint64_t ring_group(const uint64_t* offsets, uint64_t groups, uint64_t slot) {
    return cugeo_geometry_cuda::segments::first_at_least(0, groups, slot + 1,
                                           [&](uint64_t g) { return offsets[g] + g; }) -
           1;
}

// One thread per ring slot: its group's hull point at its counterclockwise
// position from the group's first vertex in the sort order, at
// points[offsets[group] + group + position], the order the generic path's
// area reads.
__global__ void ring_points(const double* x, const double* y, const uint64_t* offsets,
                            uint64_t groups, uint64_t members, const uint64_t* ring,
                            const cugeo_geometry_cuda::segments::HullCounts* hulls,
                            cugeo_geometry_cuda::geometry::RingPoint* points) {
    for (uint64_t slot = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; slot < members + groups;
         slot += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t group = ring_group(offsets, groups, slot);
        const uint64_t base = offsets[group] + group, j = slot - base;
        const auto hull = hulls[group];
        if (hull.vertices < 3 || j >= hull.vertices) continue;
        const uint64_t position = (hull.first + hull.vertices - j) % hull.vertices;
        points[base + position] = {x[ring[slot]], y[ring[slot]]};
    }
}

// One warp per group: validity and the area of its hull.
__global__ void hull_areas(const uint64_t* offsets, uint64_t groups,
                           const cugeo_geometry_cuda::geometry::RingPoint* points,
                           const cugeo_geometry_cuda::segments::HullCounts* hulls,
                           const uint64_t* first_present, double* areas, uint8_t* validity) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t group = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; group < groups;
         group += warps) {
        const auto* hull = points + offsets[group] + group;
        const uint64_t vertices = hulls[group].vertices;
        const double area =
            vertices >= 3
                ? warp_hull_area([&](uint64_t k) { return hull[k]; }, vertices, lane)
                : 0.0;
        if (lane != 0) continue;
        validity[group] = first_present[group] != UINT64_MAX ? 1 : 0;
        areas[group] = area;
    }
}

// One thread per group without a candidate: its first present member.
__global__ void select_presence(const cugeo_geometry_cuda_rt_points points, const uint64_t* point_rows,
                                uint64_t groups, const cugeo_geometry_cuda::segments::HullCounts* hulls,
                                const uint64_t* first_present, uint32_t* selected,
                                cugeo_geometry_cuda_grouped_point_hull_control* control) {
    for (uint64_t group = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; group < groups;
         group += uint64_t(gridDim.x) * blockDim.x)
        if (hulls[group].vertices == 0 && first_present[group] != UINT64_MAX)
            select_row(selected, points.operand_rows.slot(point_rows[first_present[group]]),
                       control);
}

// One thread per ring slot: each hull vertex's row.
__global__ void select_rings(const cugeo_geometry_cuda_rt_points points, const uint64_t* offsets,
                             uint64_t groups, const uint64_t* sorted, uint64_t members,
                             const uint64_t* ring, const cugeo_geometry_cuda::segments::HullCounts* hulls,
                             uint32_t* selected, cugeo_geometry_cuda_grouped_point_hull_control* control) {
    for (uint64_t slot = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; slot < members + groups;
         slot += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t group = ring_group(offsets, groups, slot);
        if (slot - (offsets[group] + group) < hulls[group].vertices)
            select_row(selected, points.operand_rows.slot(sorted[ring[slot]]), control);
    }
}

unsigned blocks(uint64_t groups) {
    return static_cast<unsigned>(std::max<uint64_t>(
        1, std::min<uint64_t>(grid_cap, (groups + 127) / 128)));
}

unsigned span_blocks(uint64_t count) {
    return static_cast<unsigned>(std::max<uint64_t>(
        1, std::min<uint64_t>(grid_cap,
                              (count + block_threads - 1) / block_threads)));
}

bool points_present(const cugeo_geometry_cuda_rt_points& points) {
    return !points.rows ||
           (points.coordinates && points.states && points.dimensions);
}

bool add_aligned(uint64_t& bytes, uint64_t extent, uint64_t* offset) {
    if (bytes > UINT64_MAX - (alignment - 1)) return false;
    const uint64_t aligned = (bytes + alignment - 1) / alignment * alignment;
    if (aligned > UINT64_MAX - extent) return false;
    *offset = aligned;
    bytes = aligned + extent;
    return true;
}

// The segment offsets are handed to CUB as uint64_t, for which
// DeviceSegmentedSort's offset type is int64_t: each segment's begin offset
// and its size, the difference of its two offsets, are 64-bit (see the
// workspace layout), so the offsets must not be narrowed here.
cudaError_t segmented_sort_scratch(uint64_t member_count,
                                   uint64_t group_count,
                                   const uint64_t* group_offsets,
                                   size_t* bytes) {
    cub::DoubleBuffer<uint64_t> keys(nullptr, nullptr);
    cub::DoubleBuffer<uint64_t> rows(nullptr, nullptr);
    const auto items = static_cast<int64_t>(member_count);
    const auto segments = static_cast<int64_t>(group_count);
    return cub::DeviceSegmentedSort::StableSortPairs(
        nullptr, *bytes, keys, rows, items, segments, group_offsets,
        group_offsets + 1, nullptr);
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_ready() {
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, preflight_initialize);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, preflight_offsets);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, preflight_rows);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, seed_row_order);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, build_ordinate_keys<0>);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, build_ordinate_keys<1>);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, build_candidate_keys);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, group_candidates);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, member_facts);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, ring_points);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, hull_areas);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, select_presence);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, select_rings);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, execute<false>);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, execute<true>);
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_preflight(
    const cugeo_geometry_cuda_rt_points* points, const uint64_t* point_rows,
    uint64_t member_count, const uint64_t* group_offsets,
    uint64_t group_count, cugeo_geometry_cuda_grouped_point_hull_control* control,
    cugeo_geometry_cuda_grouped_point_hull_telemetry* telemetry, void* stream) {
    if (!points || !control || !group_offsets || !telemetry ||
        !points_present(*points) || (member_count && !point_rows))
        return cudaErrorInvalidValue;
    *telemetry = {};
    auto* native = static_cast<cudaStream_t>(stream);
    preflight_initialize<<<1, 1, 0, native>>>(control);
    if (auto status = cudaGetLastError()) return status;
    preflight_offsets<<<span_blocks(group_count), block_threads, 0, native>>>(
        group_offsets, member_count, group_count, control);
    if (auto status = cudaGetLastError()) return status;
    preflight_rows<<<span_blocks(member_count), block_threads, 0, native>>>(
        *points, point_rows, member_count, control);
    if (auto status = cudaGetLastError()) return status;
    telemetry->kernel_launches = 3;
    if (points->identity.srid_mode != CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE || !group_count)
        return cudaSuccess;
    const auto blocks = static_cast<unsigned>(std::min<uint64_t>(grid_cap, group_count));
    preflight_labels<<<blocks, block_threads, 0, native>>>(
        *points, point_rows, group_offsets, group_count, control);
    if (auto status = cudaGetLastError()) return status;
    telemetry->kernel_launches = 4;
    return cudaSuccess;
}

extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_workspace_layout(
    uint64_t member_count, uint64_t group_count,
    const uint64_t* group_offsets, uint64_t longest, uint64_t chunk,
    cugeo_geometry_cuda_grouped_point_hull_workspace_layout* layout) {
    if (!layout) return cudaErrorInvalidValue;
    cugeo_geometry_cuda_grouped_point_hull_workspace_layout result{};
    if (!member_count || !group_count) {
        *layout = result;
        return 0;
    }
    if (!group_offsets) return cudaErrorInvalidValue;
    // cub::DeviceSegmentedSort takes int64_t item and segment counts and
    // sizes each segment as an int64_t; only its sub-warp path, which takes
    // segments of at most one small tile, uses a 32-bit size.  These two
    // bounds are the signed range of those parameters.
    if (member_count > static_cast<uint64_t>(INT64_MAX) ||
        group_count > static_cast<uint64_t>(INT64_MAX))
        return CUGEO_GEOMETRY_CUDA_CPP_HULL_LAYOUT_OVERFLOW;
    if (member_count > UINT64_MAX / (4 * sizeof(uint64_t)))
        return CUGEO_GEOMETRY_CUDA_CPP_HULL_LAYOUT_OVERFLOW;
    size_t scratch = 0;
    if (const auto status = segmented_sort_scratch(member_count, group_count,
                                                   group_offsets, &scratch))
        return status;
    const size_t generic_scratch = scratch;
    uint64_t bytes = 0;
    if (!add_aligned(bytes, member_count * sizeof(uint64_t),
                     &result.sorted_rows_offset) ||
        !add_aligned(bytes, member_count * sizeof(uint64_t),
                     &result.alternate_rows_offset) ||
        !add_aligned(bytes, member_count * 2 * sizeof(uint64_t),
                     &result.keys_offset) ||
        !add_aligned(bytes, generic_scratch, &result.sort_scratch_offset))
        return CUGEO_GEOMETRY_CUDA_CPP_HULL_LAYOUT_OVERFLOW;
    result.generic_bytes = bytes;
    result.generic_scratch_bytes = generic_scratch;
    result.longest = longest;
    uint64_t hull_scratch = 0;
    const int sized =
        chunk && longest > chunk
            ? cugeo_geometry_cuda::segments::convex_hulls_scratch(member_count, group_count, chunk, &hull_scratch)
            : -1;
    if (sized > 0) return sized;
    if (sized == 0) {
        scratch = std::max<uint64_t>(scratch, hull_scratch);
        const bool scratch_fits = scratch <= UINT64_MAX - result.sort_scratch_offset;
        if (scratch_fits) bytes = result.sort_scratch_offset + scratch;
        if (scratch_fits && group_count <= UINT64_MAX / sizeof(uint64_t) - member_count &&
            add_aligned(bytes, (member_count + group_count) * sizeof(uint64_t),
                        &result.ring_offset) &&
            add_aligned(bytes, group_count * sizeof(cugeo_geometry_cuda::segments::HullCounts),
                        &result.hulls_offset) &&
            add_aligned(bytes, group_count * sizeof(uint64_t), &result.candidate_ends_offset) &&
            add_aligned(bytes, group_count * sizeof(uint64_t), &result.first_present_offset)) {
            result.chunk = chunk;
            result.hull_scratch_bytes = hull_scratch;
        } else {
            bytes = result.generic_bytes;
            scratch = generic_scratch;
        }
    }
    result.hull_rows_offset = result.keys_offset;
    result.sort_scratch_bytes = scratch;
    result.bytes = bytes;
    *layout = result;
    return 0;
}

namespace {

// Sorts each group's members into the comparator's total order (see
// order_key) with the non-candidates trailing, and returns the sorted row
// span (nullptr without members).
cudaError_t sort_members(const cugeo_geometry_cuda_rt_points& points, const uint64_t* point_rows,
                         uint64_t member_count, const uint64_t* group_offsets,
                         uint64_t group_count, uint8_t* base,
                         const cugeo_geometry_cuda_grouped_point_hull_workspace_layout& layout,
                         cugeo_geometry_cuda_grouped_point_hull_telemetry* telemetry,
                         cudaStream_t native, uint64_t** sorted_rows) {
    *sorted_rows = nullptr;
    if (!member_count) return cudaSuccess;
    auto* keys_lower = reinterpret_cast<uint64_t*>(base + layout.keys_offset);
    cub::DoubleBuffer<uint64_t> keys(keys_lower, keys_lower + member_count);
    cub::DoubleBuffer<uint64_t> rows(
        reinterpret_cast<uint64_t*>(base + layout.sorted_rows_offset),
        reinterpret_cast<uint64_t*>(base + layout.alternate_rows_offset));
    void* scratch = base + layout.sort_scratch_offset;
    const auto items = static_cast<int64_t>(member_count);
    const auto segments = static_cast<int64_t>(group_count);
    const auto pass = [&] {
        size_t bytes = layout.sort_scratch_bytes;
        const auto status = cub::DeviceSegmentedSort::StableSortPairs(
            scratch, bytes, keys, rows, items, segments, group_offsets,
            group_offsets + 1, native);
        if (status != cudaSuccess) return status;
        // The chained passes require keys and values to stay paired.
        return keys.selector == rows.selector ? cudaSuccess
                                              : cudaErrorInvalidValue;
    };
    // Least-significant key first: row ID, then Y, then X, then a single
    // candidate bit.  Each sort is stable, so the result is the hull order
    // with non-candidates trailing each segment.
    seed_row_order<<<span_blocks(member_count), block_threads, 0, native>>>(
        point_rows, member_count, keys.Current(), rows.Current());
    if (auto status = cudaGetLastError()) return status;
    if (auto status = pass()) return status;
    build_ordinate_keys<1>
        <<<span_blocks(member_count), block_threads, 0, native>>>(
            points, rows.Current(), member_count, keys.Current());
    if (auto status = cudaGetLastError()) return status;
    if (auto status = pass()) return status;
    build_ordinate_keys<0>
        <<<span_blocks(member_count), block_threads, 0, native>>>(
            points, rows.Current(), member_count, keys.Current());
    if (auto status = cudaGetLastError()) return status;
    if (auto status = pass()) return status;
    build_candidate_keys
        <<<span_blocks(member_count), block_threads, 0, native>>>(
            points, rows.Current(), member_count, keys.Current());
    if (auto status = cudaGetLastError()) return status;
    if (auto status = pass()) return status;
    *sorted_rows = rows.Current();
    telemetry->kernel_launches = 4;
    telemetry->primitive_calls = 4;
    telemetry->primitive_scratch_bytes = layout.sort_scratch_bytes;
    return cudaSuccess;
}

bool execute_arguments_valid(const cugeo_geometry_cuda_rt_points* points, const uint64_t* point_rows,
                             uint64_t member_count, const uint64_t* group_offsets,
                             void* workspace, uint64_t workspace_bytes,
                             const cugeo_geometry_cuda_grouped_point_hull_workspace_layout* layout,
                             cugeo_geometry_cuda_grouped_point_hull_control* control,
                             cugeo_geometry_cuda_grouped_point_hull_telemetry* telemetry) {
    return points && group_offsets && layout && control && telemetry &&
           points_present(*points) && (!member_count || point_rows) &&
           layout->bytes == workspace_bytes && (!layout->bytes || workspace);
}

// The parallel path's hulls: each group's candidate end and first present
// member, the candidates' points over the dead key ping-pong, then
// segments::convex_hulls into the ring.
cudaError_t parallel_hulls(const cugeo_geometry_cuda_rt_points& points, const uint64_t* point_rows,
                           uint64_t members, const uint64_t* offsets, uint64_t groups,
                           const uint64_t* sorted, uint8_t* base,
                           const cugeo_geometry_cuda_grouped_point_hull_workspace_layout& layout,
                           cugeo_geometry_cuda_grouped_point_hull_telemetry* telemetry, cudaStream_t stream) {
    auto* ends = reinterpret_cast<uint64_t*>(base + layout.candidate_ends_offset);
    auto* first_present = reinterpret_cast<uint64_t*>(base + layout.first_present_offset);
    auto* x = reinterpret_cast<double*>(base + layout.keys_offset);
    auto* y = x + members;
    group_candidates<<<blocks(groups), block_threads, 0, stream>>>(points, offsets, groups,
                                                                    sorted, ends, first_present);
    if (auto status = cudaGetLastError()) return status;
    member_facts<<<span_blocks(members), block_threads, 0, stream>>>(
        points, point_rows, offsets, groups, sorted, members, x, y, first_present);
    if (auto status = cudaGetLastError()) return status;
    telemetry->kernel_launches += 2;
    return cudaError_t(cugeo_geometry_cuda::segments::convex_hulls(
        x, y, offsets, ends, groups, members, layout.longest, layout.chunk,
        reinterpret_cast<uint64_t*>(base + layout.ring_offset),
        reinterpret_cast<cugeo_geometry_cuda::segments::HullCounts*>(base + layout.hulls_offset),
        base + layout.sort_scratch_offset, layout.hull_scratch_bytes, stream,
        &telemetry->kernel_launches, &telemetry->primitive_calls));
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_execute(
    const cugeo_geometry_cuda_rt_points* points, const uint64_t* point_rows,
    uint64_t member_count, const uint64_t* group_offsets,
    uint64_t group_count, double* areas, uint8_t* validity,
    void* workspace, uint64_t workspace_bytes,
    const cugeo_geometry_cuda_grouped_point_hull_workspace_layout* layout,
    cugeo_geometry_cuda_grouped_point_hull_control* control,
    cugeo_geometry_cuda_grouped_point_hull_telemetry* telemetry, void* stream) {
    if (!execute_arguments_valid(points, point_rows, member_count, group_offsets,
                                 workspace, workspace_bytes, layout, control,
                                 telemetry) ||
        (group_count && (!areas || !validity)))
        return cudaErrorInvalidValue;
    *telemetry = {};
    if (!group_count) return 0;
    auto* native = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(workspace);
    uint64_t* sorted_rows = nullptr;
    if (auto status = sort_members(*points, point_rows, member_count,
                                   group_offsets, group_count, base, *layout,
                                   telemetry, native, &sorted_rows))
        return status;
    if (layout->chunk) {
        if (auto status = parallel_hulls(*points, point_rows, member_count, group_offsets,
                                         group_count, sorted_rows, base, *layout, telemetry,
                                         native))
            return status;
        // The hull pass's scratch is dead; the hull points reuse it.
        const auto* x = reinterpret_cast<const double*>(base + layout->keys_offset);
        const auto* ring = reinterpret_cast<const uint64_t*>(base + layout->ring_offset);
        const auto* hulls =
            reinterpret_cast<const cugeo_geometry_cuda::segments::HullCounts*>(base + layout->hulls_offset);
        auto* hull_points =
            reinterpret_cast<cugeo_geometry_cuda::geometry::RingPoint*>(base + layout->sort_scratch_offset);
        ring_points<<<span_blocks(member_count + group_count), block_threads, 0, native>>>(
            x, x + member_count, group_offsets, group_count, member_count, ring, hulls,
            hull_points);
        if (auto status = cudaGetLastError()) return status;
        hull_areas<<<blocks(group_count * 32), block_threads, 0, native>>>(
            group_offsets, group_count, hull_points, hulls,
            reinterpret_cast<const uint64_t*>(base + layout->first_present_offset), areas,
            validity);
        telemetry->kernel_launches += 2;
        return cudaGetLastError();
    }
    // The key ping-pong is dead here; the chains reuse it.
    auto* hull_rows = member_count ? reinterpret_cast<uint64_t*>(
                                         base + layout->hull_rows_offset)
                                   : nullptr;
    execute<false><<<blocks(group_count), 128, 0, native>>>(
        *points, point_rows, group_offsets, group_count, areas, validity,
        nullptr, sorted_rows, hull_rows, control);
    telemetry->kernel_launches += 1;
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_select_execute(
    const cugeo_geometry_cuda_rt_points* points, const uint64_t* point_rows,
    uint64_t member_count, const uint64_t* group_offsets,
    uint64_t group_count, uint32_t* selected, void* workspace,
    uint64_t workspace_bytes,
    const cugeo_geometry_cuda_grouped_point_hull_workspace_layout* layout,
    cugeo_geometry_cuda_grouped_point_hull_control* control,
    cugeo_geometry_cuda_grouped_point_hull_telemetry* telemetry, void* stream) {
    if (!execute_arguments_valid(points, point_rows, member_count, group_offsets,
                                 workspace, workspace_bytes, layout, control,
                                 telemetry) ||
        (points->rows && !selected))
        return cudaErrorInvalidValue;
    *telemetry = {};
    auto* native = static_cast<cudaStream_t>(stream);
    if (points->rows) {
        if (auto status = cudaMemsetAsync(selected, 0,
                                          (points->operand_rows.keys ? points->operand_rows.count : points->rows) * sizeof(uint32_t), native))
            return status;
    }
    if (!group_count || !member_count) return 0;
    auto* base = static_cast<uint8_t*>(workspace);
    uint64_t* sorted_rows = nullptr;
    if (auto status = sort_members(*points, point_rows, member_count,
                                   group_offsets, group_count, base, *layout,
                                   telemetry, native, &sorted_rows))
        return status;
    if (layout->chunk) {
        if (auto status = parallel_hulls(*points, point_rows, member_count, group_offsets,
                                         group_count, sorted_rows, base, *layout, telemetry,
                                         native))
            return status;
        const auto* hulls =
            reinterpret_cast<const cugeo_geometry_cuda::segments::HullCounts*>(base + layout->hulls_offset);
        select_presence<<<blocks(group_count), block_threads, 0, native>>>(
            *points, point_rows, group_count, hulls,
            reinterpret_cast<const uint64_t*>(base + layout->first_present_offset), selected,
            control);
        select_rings<<<span_blocks(member_count + group_count), block_threads, 0, native>>>(
            *points, group_offsets, group_count, sorted_rows, member_count,
            reinterpret_cast<const uint64_t*>(base + layout->ring_offset), hulls, selected,
            control);
        telemetry->kernel_launches += 2;
        return cudaGetLastError();
    }
    auto* hull_rows =
        reinterpret_cast<uint64_t*>(base + layout->hull_rows_offset);
    execute<true><<<blocks(group_count), 128, 0, native>>>(
        *points, point_rows, group_offsets, group_count, nullptr, nullptr,
        selected, sorted_rows, hull_rows, control);
    telemetry->kernel_launches += 1;
    return cudaGetLastError();
}

namespace {
struct SourceRow {
    const uint64_t* keys;
    __host__ __device__ uint64_t operator()(uint64_t row) const { return keys ? keys[row]>>1 : row; }
};
}
extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_select_compact(
    const uint32_t* selected, uint64_t rows, const uint64_t* keys, uint64_t* output,
    uint64_t* output_count, void* scratch, size_t* scratch_bytes,
    void* stream) {
    if (!scratch_bytes ||
        (scratch && ((rows && !selected) || !output || !output_count)))
        return cudaErrorInvalidValue;
    if (rows > static_cast<uint64_t>(INT64_MAX)) return cudaErrorInvalidValue;
    return cub::DeviceSelect::Flagged(
        scratch, *scratch_bytes, cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},SourceRow{keys}), selected,
        output, output_count, static_cast<int64_t>(rows),
        static_cast<cudaStream_t>(stream));
}
