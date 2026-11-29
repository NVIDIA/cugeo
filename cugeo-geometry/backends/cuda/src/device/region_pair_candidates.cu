// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the packed-STR and quadtree candidate passes of the prepared Region
// pair cursor: the right index's rows as build boxes, one query box per left
// row, and the screen and compaction of each candidate page by the candidate
// test the BVH traversal applies (region_pair_reach.cuh).
// Does not own: the candidate indexes or their traversal (index/), cursor
// paging and memory (providers/region_pair_cursor.cpp), or refinement
// (region_pair_cursor.cu).
#include "region_pair_candidates.h"
#include "region_pair_device.cuh"
#include "region_pair_reach.cuh"

#include <cub/device/device_select.cuh>
#include <cuda/iterator>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>

namespace {

using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::index::CandidateBox;
using namespace cugeo_geometry_cuda::region_pair;

constexpr unsigned kThreads = 256;
// Beyond every binary32 box, so a query box here meets no right row.
constexpr double kFar = 1e300;

__device__ __forceinline__ void add(uint64_t* target, uint64_t value) {
    if (value) atomicAdd(reinterpret_cast<unsigned long long*>(target), value);
}

// Orders doubles as unsigned integers: negative values below positive ones.
__device__ __forceinline__ unsigned long long order_key(double v) {
    const auto bits = static_cast<unsigned long long>(__double_as_longlong(v));
    return bits >> 63 ? ~bits : bits | (1ull << 63);
}

__device__ __forceinline__ void raise_key(void* target, unsigned long long key) {
    atomicMax(static_cast<unsigned long long*>(target), key);
}

__global__ void build_boxes(const Box* bounds, uint64_t rows, CandidateBox* boxes,
                            uint8_t* states, cugeo_geometry_cuda_region_pair_candidate_extent* extent) {
    uint64_t at_clamp = 0;
    double magnitude = 0., side = 0.;
    unsigned long long corners[4] = {};
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto b = bounds[i];
        const bool present = cugeo_geometry_cuda::geometry::present(b);
        boxes[i] = present ? CandidateBox{b.xmin, b.ymin, b.xmax, b.ymax}
                           : CandidateBox{INFINITY, INFINITY, -INFINITY, -INFINITY};
        if (states) states[i] = present ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
        if (!present) continue;
        at_clamp += cugeo_geometry_cuda::distance::clamped(b);
        magnitude = fmax(magnitude,
                         cugeo_geometry_cuda::distance::box_magnitude(cugeo_geometry_cuda::distance::bounds_of(b)));
        side = fmax(side, fmax(__dsub_ru(b.xmax, b.xmin), __dsub_ru(b.ymax, b.ymin)));
        corners[0] = max(corners[0], ~order_key(b.xmin));
        corners[1] = max(corners[1], ~order_key(b.ymin));
        corners[2] = max(corners[2], order_key(b.xmin));
        corners[3] = max(corners[3], order_key(b.ymin));
    }
    add(&extent->clamped, at_clamp);
    // Non-negative doubles order as their bit patterns.
    raise_key(&extent->magnitude, __double_as_longlong(magnitude));
    raise_key(&extent->side, __double_as_longlong(side));
    for (int i = 0; i < 4; ++i) raise_key(extent->corners + i, corners[i]);
}

__global__ void query_boxes(cugeo_geometry_cuda_prepared_view left, bool keyed, Reach reach,
                            double right_magnitude, double widen, uint64_t first, uint64_t count,
                            CandidateBox* boxes, uint64_t* offsets) {
    const auto* bounds = static_cast<const Box*>(left.bounds);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto b = bounds[first + i];
        auto box = CandidateBox{kFar, kFar, kFar, kFar};
        if (active_left(left, first + i, keyed) && cugeo_geometry_cuda::geometry::present(b)) {
            box = {b.xmin, b.ymin, b.xmax, b.ymax};
            // A NaN or negative radius reaches no row; a clamped left box or
            // an unbounded radius every row (within_reach).
            if (reach.dwithin && !(reach.radius >= 0.))
                box = {kFar, kFar, kFar, kFar};
            else if (reach.dwithin &&
                     (cugeo_geometry_cuda::distance::clamped(b) || reaches_every_row(reach.radius)))
                box = {-DBL_MAX, -DBL_MAX, DBL_MAX, DBL_MAX};
            else if (reach.dwithin) {
                const double margin = reach_margin(b, reach.radius, right_magnitude);
                box = {fmax(__dsub_rd(box.xmin, margin), -DBL_MAX),
                       fmax(__dsub_rd(box.ymin, margin), -DBL_MAX),
                       fmin(__dadd_ru(box.xmax, margin), DBL_MAX),
                       fmin(__dadd_ru(box.ymax, margin), DBL_MAX)};
            }
        }
        box.xmin = fmax(__dsub_rd(box.xmin, widen), -DBL_MAX);
        box.ymin = fmax(__dsub_rd(box.ymin, widen), -DBL_MAX);
        boxes[i] = box;
        offsets[i + 1] = 0;
        if (i == 0) offsets[0] = 0;
    }
}

__global__ void screen(cugeo_geometry_cuda_prepared_view left, const Box* left_shells, cugeo_geometry_cuda_prepared_view right,
                       const Box* right_shells, bool keyed, Reach reach, uint64_t first,
                       const uint64_t* queries, const uint64_t* rows, uint64_t count,
                       uint64_t skip_begin, uint64_t skips, uint64_t* counts, uint8_t* flags,
                       cugeo_geometry_cuda_region_pair_control* control) {
    const auto* left_bounds = static_cast<const Box*>(left.bounds);
    const auto* right_bounds = static_cast<const Box*>(right.bounds);
    Telemetry telemetry;
    uint64_t skipped = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < max(count, skips);
         i += uint64_t(gridDim.x) * blockDim.x) {
        if (i < skips) skipped += !active_left(left, first + skip_begin + i, keyed);
        if (i >= count) continue;
        const auto row = first + queries[i];
        const auto box = left_bounds[row];
        const bool pass =
            active_left(left, row, keyed) && reaches(box, right_bounds[rows[i]], reach) &&
            admits(right, right_shells, box, left_shells ? left_shells[row] : box, keyed,
                   left_key(left, row, keyed), reach, rows[i], telemetry);
        if (counts && pass) add(counts + queries[i], 1);
        if (flags) flags[i] = pass;
    }
    if (!control) return;
    add(&control->bbox_candidates, telemetry.candidates);
    add(&control->null_key_rejections, telemetry.null_keys);
    add(&control->key_order_rejections, telemetry.key_order);
    add(&control->skipped_left_rows, skipped);
}

struct PagePair {
    const uint64_t* queries;
    const uint64_t* rows;
    uint64_t left_base;
    __host__ __device__ cugeo_geometry_cuda_region_pair_candidate operator()(uint64_t i) const {
        return {left_base + queries[i], rows[i]};
    }
};

// Pairs of one page land at the batch offset in control->batch_written[from];
// the page's selected count writes the next offset into the other slot, which
// no thread of the same selection reads.
struct Place {
    cugeo_geometry_cuda_region_pair_candidate* candidates;
    uint64_t planned;
    cugeo_geometry_cuda_region_pair_control* control;
    unsigned from;
    __device__ void operator()(int64_t i, cugeo_geometry_cuda_region_pair_candidate pair) const {
        const auto at = control->batch_written[from] + uint64_t(i);
        if (at < planned)
            candidates[at] = pair;
        else
            control->error = CUGEO_GEOMETRY_CUDA_REGION_PAIR_CANDIDATE_MISMATCH;
    }
};

struct Advance {
    cugeo_geometry_cuda_region_pair_control* control;
    uint64_t planned;
    unsigned from;
    __device__ void operator()(int64_t, int64_t selected) const {
        const auto written = control->batch_written[from] + uint64_t(selected);
        control->batch_written[from ^ 1u] = written;
        if (written > planned) control->error = CUGEO_GEOMETRY_CUDA_REGION_PAIR_CANDIDATE_MISMATCH;
    }
};

__global__ void filled(cugeo_geometry_cuda_region_pair_control* control, uint64_t planned, unsigned last) {
    if (control->batch_written[last] != planned)
        control->error = CUGEO_GEOMETRY_CUDA_REGION_PAIR_CANDIDATE_MISMATCH;
    control->batch_written[0] = 0;
}

const Box* shells_of(const cugeo_geometry_cuda_region_pair_topology* topology) {
    return topology ? static_cast<const Box*>(topology->shells) : nullptr;
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_region_pair_candidate_bounds(const cugeo_geometry_cuda_prepared_view* right,
                                                      CandidateBox* boxes, uint8_t* states,
                                                      cugeo_geometry_cuda_region_pair_candidate_extent* extent,
                                                      void* stream) {
    if (!right || !boxes || !extent) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto rows = right->regions.rows;
    auto status = cudaMemsetAsync(extent, 0, sizeof(*extent), cuda_stream);
    if (status != cudaSuccess || !rows) return int(status);
    build_boxes<<<grid_blocks(rows, kThreads), kThreads, 0, cuda_stream>>>(
        static_cast<const Box*>(right->bounds), rows, boxes, states, extent);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_candidate_queries(
    const cugeo_geometry_cuda_prepared_view* left, uint64_t first, uint64_t count, uint32_t key_relation,
    cugeo_geometry_cuda_region_pair_predicate predicate, double right_magnitude, double widen,
    CandidateBox* boxes, uint64_t* offsets, void* stream) {
    if (!left || !boxes || !offsets || first > left->regions.rows || count > left->regions.rows - first)
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    if (!count) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    query_boxes<<<grid_blocks(count, kThreads), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        *left, key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING, reach_of(predicate),
        right_magnitude, widen, first, count, boxes, offsets);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_candidate_screen(
    const cugeo_geometry_cuda_prepared_view* left, const cugeo_geometry_cuda_region_pair_topology* left_topology,
    const cugeo_geometry_cuda_prepared_view* right, const cugeo_geometry_cuda_region_pair_topology* right_topology,
    uint64_t first, uint64_t base, uint32_t key_relation, cugeo_geometry_cuda_region_pair_predicate predicate,
    const uint64_t* queries, const uint64_t* rows, uint64_t count, uint64_t skip_begin,
    uint64_t skip_end, uint64_t* counts, uint8_t* flags, cugeo_geometry_cuda_region_pair_control* control,
    void* stream) {
    if (!left || !right || skip_end < skip_begin || (count && (!queries || !rows)) ||
        (containment(predicate.operation) != kAnyOverlap &&
         !(shells_of(left_topology) && shells_of(right_topology))))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto items = std::max(count, skip_end - skip_begin);
    if (!items) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    screen<<<grid_blocks(items, kThreads), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        *left, shells_of(left_topology), *right, shells_of(right_topology),
        key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING, reach_of(predicate), first + base,
        queries, rows, count, skip_begin - base, skip_end - skip_begin, counts, flags, control);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_candidate_select(const uint64_t* queries, const uint64_t* rows,
                                                      const uint8_t* flags, uint64_t count,
                                                      uint64_t left_base,
                                                      cugeo_geometry_cuda_region_pair_candidate* candidates,
                                                      uint64_t planned, unsigned from,
                                                      cugeo_geometry_cuda_region_pair_control* control,
                                                      void* scratch, size_t* scratch_bytes,
                                                      void* stream) {
    if (!scratch_bytes || count > static_cast<uint64_t>(INT64_MAX) || from > 1 ||
        (scratch && !control))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto pairs = cuda::transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                PagePair{queries, rows, left_base});
    const auto out = cuda::tabulate_output_iterator(Place{candidates, planned, control, from});
    const auto selected = cuda::tabulate_output_iterator(Advance{control, planned, from});
    return int(cub::DeviceSelect::Flagged(scratch, *scratch_bytes, pairs, flags, out, selected,
                                          static_cast<int64_t>(count),
                                          static_cast<cudaStream_t>(stream)));
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_candidate_filled(cugeo_geometry_cuda_region_pair_control* control,
                                                      uint64_t planned, unsigned last,
                                                      void* stream) {
    if (!control || last > 1) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    filled<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(control, planned, last);
    return int(cudaGetLastError());
}
