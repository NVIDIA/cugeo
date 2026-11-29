// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "selected_region_pairs.h"
#include "region_pair_device.cuh"
#include "../preparation/region_bounds.cuh"
#include <cub/device/device_for.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace {
__device__ bool executable(uint8_t family) {
    return family == 1 || family == 2 || family == 3 || family == 6;
}
// Fuse demand-sensitive row guards with active flags and initialized outputs;
// a generic validity transform cannot read the other operand before NULL wins.
__global__ void preflight(cugeo_geometry_cuda_prepared_view left, cugeo_geometry_cuda_prepared_view right,
    const uint64_t* lrows, const uint64_t* rrows, uint64_t base, uint64_t count,
    uint8_t* active, uint8_t* values, uint8_t* validity, cugeo_geometry_cuda_region_pair_control* control) {
    if (!blockIdx.x && !threadIdx.x) control->total_candidates += control->matches;
    for (uint64_t i = uint64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < count;
         i += uint64_t(gridDim.x)*blockDim.x) {
        const auto at = base+i, l = lrows[at], r = rrows[at];
        active[i] = 0; values[at] = 0; validity[at] = 0;
        if (l == UINT64_MAX || r == UINT64_MAX) continue;
        const auto ls = left.regions.operand_rows.slot(l);
        const auto rs = right.regions.operand_rows.slot(r);
        if (left.regions.states[ls] == CUGEO_GEOMETRY_CUDA_NULL || right.regions.states[rs] == CUGEO_GEOMETRY_CUDA_NULL) continue;
        uint32_t error = 0;
        if (!executable(left.regions.families ? left.regions.families[ls] : 1) ||
            !executable(right.regions.families ? right.regions.families[rs] : 1))
            error = CUGEO_GEOMETRY_CUDA_REGION_PAIR_UNSUPPORTED_FAMILY;
        else if (left.regions.identity.srid != right.regions.identity.srid)
            error = CUGEO_GEOMETRY_CUDA_REGION_PAIR_CRS_MISMATCH;
        if (error) { atomicCAS(&control->error, 0u, error); continue; }
        validity[at] = 1;
        active[i] = left.regions.states[ls] == CUGEO_GEOMETRY_CUDA_NONEMPTY &&
                    right.regions.states[rs] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
    }
}

}

extern "C" int cugeo_geometry_cuda_cpp_selected_region_bounds(
    const cugeo_geometry_cuda_prepared_view* view, void* bounds, void* scratch, size_t* bytes,
    cugeo_geometry_cuda_region_pair_work* work, void* stream) {
    const auto needed = cugeo_geometry_cuda::preparation::region_bounds_scratch_bytes(view->regions, false);
    if (!scratch) { *bytes = needed; return 0; }
    if (*bytes < needed) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    cudaError_t launch_status = cudaSuccess;
    const auto status = cugeo_geometry_cuda::preparation::region_bounds(scratch, view->regions,
        static_cast<cugeo_geometry_cuda::geometry::Box*>(bounds), nullptr,
        static_cast<cudaStream_t>(stream), [&] {
            ++work->launches;
            const auto error = cudaGetLastError();
            if (launch_status == cudaSuccess) launch_status = error;
        });
    return int(status == cudaSuccess ? launch_status : status);
}
extern "C" int cugeo_geometry_cuda_cpp_selected_region_select(
    const cugeo_geometry_cuda_prepared_view* left, const cugeo_geometry_cuda_prepared_view* right,
    const uint64_t* lrows, const uint64_t* rrows, uint64_t base, uint64_t count,
    uint8_t* active, uint64_t* indices, cugeo_geometry_cuda_region_pair_control* control,
    void* scratch, size_t* bytes, uint8_t* values, uint8_t* validity, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (scratch) {
        preflight<<<cugeo_geometry_cuda::region_pair::grid_blocks(count, 128), 128, 0, s>>>(
            *left, *right, lrows, rrows, base, count, active, values, validity, control);
        const auto status = cudaGetLastError(); if (status) return int(status);
    }
    return int(cub::DeviceSelect::Flagged(scratch, *bytes,
        thrust::counting_iterator<uint64_t>(base), active, indices,
        &control->matches, int64_t(count), s));
}
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/transform_iterator.h>
#include <cuda/std/algorithm>

namespace {
struct RowKey {
    const uint64_t *left, *right, *indices;
    const cugeo_geometry_cuda_selected_region_plan* plan;
    uint64_t capacity;
    bool self, right_side;
    uint64_t* output;
    __device__ void operator()(uint64_t i) const {
        const auto n = plan->control.matches, j = i % capacity;
        output[i] = j < n ? ((right_side || (self && i >= capacity)) ? right : left)[indices[j]]
                         : UINT64_MAX;
    }
};
struct MaximumInput {
    const cugeo_geometry_cuda_cpp_gather_counts *previous, *current;
    __host__ __device__ cugeo_geometry_cuda_cpp_gather_counts operator()(uint64_t i) const {
        return i ? *current : previous ? *previous : cugeo_geometry_cuda_cpp_gather_counts{};
    }
};
struct MaximumCounts {
    __host__ __device__ cugeo_geometry_cuda_cpp_gather_counts operator()(
        cugeo_geometry_cuda_cpp_gather_counts a, cugeo_geometry_cuda_cpp_gather_counts b) const {
        return {a.parts > b.parts ? a.parts : b.parts,
                a.rings > b.rings ? a.rings : b.rings,
                a.vertices > b.vertices ? a.vertices : b.vertices};
    }
};
struct LocalCandidate {
    const uint64_t *left, *right, *indices, *lmap, *rmap;
    const cugeo_geometry_cuda_selected_region_plan* plan;
    const uint64_t* active; uint64_t count;
    cugeo_geometry_cuda_region_pair_candidate* out;
    __device__ void operator()(uint64_t i) const {
        if (i >= (active ? *active : count) || plan->control.error) return;
        const auto l = left[indices[i]], r = right[indices[i]];
        out[i] = {lmap ? uint64_t(cuda::std::lower_bound(lmap, lmap+plan->unique[0], l)-lmap) : l,
                  rmap ? uint64_t(cuda::std::lower_bound(rmap, rmap+plan->unique[1], r)-rmap) : r};
    }
};
struct WriteActive {
    const uint64_t* indices; const uint8_t* flags;
    uint8_t* output; const cugeo_geometry_cuda_region_pair_control* control;
    const uint64_t* active; uint64_t count;
    __device__ void operator()(uint64_t i) const {
        if (i < (active ? *active : count) && !control->error) output[indices[i]] = flags[i];
    }
};
__global__ void add_gathered(const cugeo_geometry_cuda_cpp_gather_counts* window, uint64_t* gathered) {
    *gathered += window->vertices;
}
__global__ void store_sources(cugeo_geometry_cuda_cpp_gather_source left, cugeo_geometry_cuda_cpp_gather_source right,
    cugeo_geometry_cuda_cpp_gather_source* out) {
    out[0] = left; out[1] = right;
}
}
extern "C" int cugeo_geometry_cuda_cpp_selected_region_sources(
    cugeo_geometry_cuda_cpp_gather_source left, cugeo_geometry_cuda_cpp_gather_source right,
    cugeo_geometry_cuda_cpp_gather_source* out, void* stream) {
    store_sources<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(left, right, out);
    return int(cudaGetLastError());
}
extern "C" int cugeo_geometry_cuda_cpp_selected_region_plan(
    const uint64_t* left, const uint64_t* right, const uint64_t* indices,
    uint64_t capacity, bool self, unsigned round, const cugeo_geometry_cuda_cpp_gather_source* sources,
    uint64_t* keys[2], uint64_t* sorted[2], cugeo_geometry_cuda_cpp_gather_counts* bases[2],
    cugeo_geometry_cuda_cpp_gather_control* guards, cugeo_geometry_cuda_selected_region_plan* plan,
    void* scratch, size_t* bytes, void* stream, uint64_t* launches, uint64_t* primitives) {
    const auto s = static_cast<cudaStream_t>(stream);
    const uint64_t count = capacity * (self ? 2 : 1);
    size_t sort_bytes = 0, unique_bytes = 0, reduce_bytes = 0;
    auto status = cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, keys[0], sorted[0],
        int64_t(count), 0, 64, s);
    if (status != cudaSuccess) return int(status);
    status = cub::DeviceSelect::Unique(nullptr, unique_bytes, sorted[0], keys[0],
        &plan->unique[0], int64_t(count), s);
    if (status != cudaSuccess) return int(status);
    uint64_t gather_bytes = 0;
    status = cudaError_t(cugeo_geometry_cuda_cpp_gather_region_scratch(
        {sources, 1, keys[0], nullptr, count}, &gather_bytes, stream));
    if (status != cudaSuccess) return int(status);
    const auto input = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0),
        MaximumInput{round == UINT32_MAX ? nullptr : &plan->maxima[(round+1)%2][0], bases[0]+count});
    status = cub::DeviceReduce::Reduce(nullptr, reduce_bytes, input,
        &plan->maxima[round%2][0], int64_t(2), MaximumCounts{}, cugeo_geometry_cuda_cpp_gather_counts{}, s);
    if (status != cudaSuccess) return int(status);
    const size_t needed = std::max<size_t>({sort_bytes, unique_bytes, reduce_bytes, size_t(gather_bytes), 1});
    if (!scratch) { *bytes = needed; return 0; }
    if (*bytes < needed) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    for (unsigned side = 0; side < (self ? 1u : 2u); ++side) {
        status = cub::DeviceFor::ForEachN(thrust::counting_iterator<uint64_t>(0), int64_t(count),
            RowKey{left, right, indices, plan, capacity, self, side != 0, keys[side]}, s);
        ++*primitives; if (status != cudaSuccess) return int(status);
        auto available = sort_bytes;
        status = cub::DeviceRadixSort::SortKeys(scratch, available, keys[side], sorted[side],
            int64_t(count), 0, 64, s);
        ++*primitives; if (status != cudaSuccess) return int(status);
        status = cudaMemsetAsync(keys[side], 0xff, count * 8, s);
        if (status != cudaSuccess) return int(status);
        available = unique_bytes;
        status = cub::DeviceSelect::Unique(scratch, available, sorted[side], keys[side],
            &plan->unique[side], int64_t(count), s);
        ++*primitives; if (status != cudaSuccess) return int(status);
        const cugeo_geometry_cuda_cpp_gather_selection selection{sources+side, 1, keys[side], nullptr, count};
        status = cudaError_t(cugeo_geometry_cuda_cpp_gather_region_counts(selection, bases[side], guards+side,
            stream, launches, &plan->unique[side]));
        if (status != cudaSuccess) return int(status);
        status = cudaError_t(cugeo_geometry_cuda_cpp_gather_region_scan(bases[side], count, scratch, needed,
            stream, primitives));
        if (status != cudaSuccess) return int(status);
        const auto values = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0),
            MaximumInput{round == UINT32_MAX ? nullptr : &plan->maxima[(round+1)%2][side], bases[side]+count});
        available = reduce_bytes;
        status = cub::DeviceReduce::Reduce(scratch, available, values,
            &plan->maxima[round%2][side], int64_t(2), MaximumCounts{}, cugeo_geometry_cuda_cpp_gather_counts{}, s);
        ++*primitives; if (status != cudaSuccess) return int(status);
        if (round != UINT32_MAX) {
            add_gathered<<<1, 1, 0, s>>>(bases[side]+count, &plan->gathered[side]);
            ++*launches; status = cudaGetLastError();
            if (status != cudaSuccess) return int(status);
        }
    }
    if (self) return int(cudaMemcpyAsync(&plan->unique[1], &plan->unique[0], 8,
                                        cudaMemcpyDeviceToDevice, s));
    return 0;
}
extern "C" int cugeo_geometry_cuda_cpp_selected_region_candidates(
    const uint64_t* l, const uint64_t* r, const uint64_t* indices, uint64_t capacity,
    const uint64_t* lm, const uint64_t* rm, const cugeo_geometry_cuda_selected_region_plan* plan,
    const uint64_t* active, cugeo_geometry_cuda_region_pair_candidate* output, void* stream) {
    return int(cub::DeviceFor::ForEachN(thrust::counting_iterator<uint64_t>(0), int64_t(capacity),
        LocalCandidate{l, r, indices, lm, rm, plan, active, capacity, output},
        static_cast<cudaStream_t>(stream)));
}
extern "C" int cugeo_geometry_cuda_cpp_selected_region_scatter(
    const uint64_t* indices, const uint8_t* flags, uint64_t capacity,
    const cugeo_geometry_cuda_region_pair_control* control, const uint64_t* active, uint8_t* output,
    void* stream) {
    return int(cub::DeviceFor::ForEachN(thrust::counting_iterator<uint64_t>(0), int64_t(capacity),
        WriteActive{indices, flags, output, control, active, capacity},
        static_cast<cudaStream_t>(stream)));
}
