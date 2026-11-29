// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_reduction.h"

#include "../fragments/persistent_lanes.cuh"
#include "../fragments/point_region_group.cuh"
#include "../fragments/point_region_traversal.cuh"
#include "../fragments/proximity_group.cuh"
#include "../fragments/proximity_query.h"
#include "../fragments/proximity_traversal.cuh"
#include "../primitives/cccl_policy.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/device/device_reduce.cuh>
#include <cuda/std/limits>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace {

namespace cg = cooperative_groups;
constexpr uint64_t positive_limit =
    static_cast<uint64_t>(cuda::std::numeric_limits<int64_t>::max());
constexpr uint64_t negative_limit = uint64_t{1} << 63;

constexpr unsigned kThreads = 128;

unsigned blocks(uint64_t count) {
    const auto value = count / kThreads + (count % kThreads != 0);
    return static_cast<unsigned>(value > 65535 ? 65535 : value);
}

using ProximityState = cugeo_geometry_cuda::fragments::ProximityTraversalState;
using Control = cugeo_geometry_cuda_point_region_reduction_control;

__device__ void raise_fault(Control* control) {
    cugeo_geometry_cuda::cccl::atomic_ref(&control->fault)
        .store(1, cuda::std::memory_order_relaxed);
}

__host__ __device__ bool valid_at(const uint8_t* validity, uint32_t encoding,
                                  uint64_t bit_offset, uint64_t row) {
    if (encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID) return true;
    if (encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8) return validity[row] != 0;
    const auto bit = bit_offset + row;
    return (validity[bit / 8] >> (bit % 8)) & 1u;
}

__device__ __forceinline__ uint64_t apply_accumulators(
    uint64_t point, uint64_t region, const cugeo_geometry_cuda_query_domain& domain,
    const cugeo_geometry_cuda_point_region_accumulator_device* accumulators,
    uint64_t accumulator_count, int64_t* values, uint64_t* valid_counts) {
    uint64_t updates = 0;
    for (uint64_t accumulator = 0; accumulator < accumulator_count;
         ++accumulator) {
        const auto spec = accumulators[accumulator];
        if (!valid_at(spec.validity, spec.validity_encoding,
                      spec.validity_bit_offset, point))
            continue;
        const auto cell = accumulator * domain.region_count + region -
            domain.region_begin;
        cugeo_geometry_cuda::cccl::atomic_ref(valid_counts + cell).fetch_add(
            1, cuda::std::memory_order_relaxed);
        if (spec.kind == CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64)
            cugeo_geometry_cuda::cccl::atomic_ref(values + cell).fetch_add(
                spec.values[point], cuda::std::memory_order_relaxed);
        ++updates;
    }
    return updates;
}

struct BoundInput {
    const int64_t* values;
    const uint8_t* validity;
    uint32_t validity_encoding;
    uint64_t validity_bit_offset;

    __host__ __device__ cugeo_geometry_cuda_point_region_sum_bound operator()(
        uint64_t row) const {
        if (!valid_at(validity, validity_encoding, validity_bit_offset, row))
            return {};
        const auto value = values[row];
        if (value >= 0)
            return {static_cast<uint64_t>(value), 0, 0};
        const auto magnitude = static_cast<uint64_t>(-(value + 1)) + 1;
        return {0, magnitude, 0};
    }
};

struct BoundAdd {
    __host__ __device__ cugeo_geometry_cuda_point_region_sum_bound operator()(
        cugeo_geometry_cuda_point_region_sum_bound left,
        cugeo_geometry_cuda_point_region_sum_bound right) const {
        const bool positive_overflow =
            left.positive > positive_limit || right.positive > positive_limit ||
            right.positive > positive_limit - left.positive;
        const bool negative_overflow =
            left.negative_magnitude > negative_limit ||
            right.negative_magnitude > negative_limit ||
            right.negative_magnitude >
                negative_limit - left.negative_magnitude;
        return {positive_overflow ? positive_limit
                                  : left.positive + right.positive,
                negative_overflow ? negative_limit
                                  : left.negative_magnitude +
                                        right.negative_magnitude,
                left.overflow | right.overflow | positive_overflow |
                    negative_overflow};
    }
};

cudaError_t reduce_bound(const int64_t* values, const uint8_t* validity,
                         uint32_t validity_encoding,
                         uint64_t validity_bit_offset, uint64_t first,
                         uint64_t count,
                         cugeo_geometry_cuda_point_region_sum_bound* output, void* scratch,
                         size_t& scratch_bytes, cudaStream_t stream) {
    const auto input = thrust::make_transform_iterator(
        thrust::make_counting_iterator(first),
        BoundInput{values, validity, validity_encoding, validity_bit_offset});
    return cub::DeviceReduce::Reduce(
        scratch, scratch_bytes, input, output, static_cast<int64_t>(count),
        BoundAdd{}, cugeo_geometry_cuda_point_region_sum_bound{}, stream);
}

__global__ void initialize(
    cugeo_geometry_cuda_prepared_view view,
    const cugeo_geometry_cuda_point_region_accumulator_device* accumulators,
    uint64_t accumulator_count, uint64_t region_count, uint64_t* region_rows,
    int64_t* values, uint64_t* valid_counts, uint8_t* validity,
    cugeo_geometry_cuda_point_region_reduction_control* control) {
    const auto lane = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t region = lane; region < region_count; region += stride)
        region_rows[region] = view.source_rows ? view.source_rows[region] : region;
    const auto cells = accumulator_count * region_count;
    for (uint64_t cell = lane; cell < cells; cell += stride) {
        values[cell] = 0;
        valid_counts[cell] = 0;
        const auto accumulator = cell / region_count;
        validity[cell] = accumulators[accumulator].kind ==
                                 CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID
                             ? 1
                             : 0;
    }
    if (lane == 0) *control = {};
}

// Warp-uniform publication of one (group, region) evaluation. Each valid
// match adds one to its accumulator cell and, for SUM, its value; the warp
// folds its lanes first so a cell takes one atomic per group instead of one
// per Point. Unsigned folding wraps exactly like the per-lane int64 atomics
// it replaces; the conservative sum bound proved no final cell overflows.
struct GroupReductionSink {
    const cugeo_geometry_cuda_query_domain& domain;
    const cugeo_geometry_cuda_point_region_accumulator_device* accumulators;
    uint64_t accumulator_count;
    int64_t* values;
    uint64_t* valid_counts;
    uint64_t updates = 0;

    __device__ uint32_t match(const cugeo_geometry_cuda::fragments::LaneWarp& warp,
                              uint64_t region, bool hit,
                              const cugeo_geometry_cuda::fragments::PointRegionGroupLane& lane) {
        if (!warp.any(hit)) return 0;
        for (uint64_t accumulator = 0; accumulator < accumulator_count;
             ++accumulator) {
            const auto spec = accumulators[accumulator];
            const bool valid =
                hit && valid_at(spec.validity, spec.validity_encoding,
                                spec.validity_bit_offset, lane.point);
            const auto count = __popc(warp.ballot(valid));
            if (!count) continue;
            updates += valid;
            const auto cell = accumulator * domain.region_count + region -
                              domain.region_begin;
            uint64_t sum = 0;
            if (spec.kind == CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64)
                sum = cg::reduce(
                    warp,
                    valid ? static_cast<uint64_t>(spec.values[lane.point])
                          : uint64_t{0},
                    cg::plus<uint64_t>());
            if (!warp.thread_rank()) {
                cugeo_geometry_cuda::cccl::atomic_ref(valid_counts + cell)
                    .fetch_add(count, cuda::std::memory_order_relaxed);
                if (spec.kind == CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64)
                    cugeo_geometry_cuda::cccl::atomic_ref(
                        reinterpret_cast<unsigned long long*>(values + cell))
                        .fetch_add(sum, cuda::std::memory_order_relaxed);
            }
        }
        return 0;
    }
};

// Warp-cooperative reduction (fragments/point_region_group.cuh). Each
// persistent warp owns one group of 32 ordered Points from claim to
// completion and publishes every match of the group into the per-region
// accumulator cells, so exact COUNT_VALID / SUM_VALID_I64 semantics do not
// depend on which warp or launch evaluated a Point.
__global__ void reduce_groups(
    cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view, cugeo_geometry_cuda_query_domain domain,
    uint32_t operation, cugeo_geometry_cuda::fragments::PointRegionGroupStorage storage,
    cugeo_geometry_cuda::fragments::PointRegionGroups groups, uint64_t work,
    const cugeo_geometry_cuda_point_region_accumulator_device* accumulators,
    uint64_t accumulator_count, int64_t* values, uint64_t* valid_counts,
    Control* control) {
    const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const auto warp_stride = uint64_t(gridDim.x) * blockDim.x / warp.size();
    for (uint64_t index =
             (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / warp.size();
         index < storage.warps; index += warp_stride) {
        cugeo_geometry_cuda::fragments::PointRegionGroupTotals totals;
        GroupReductionSink sink{domain, accumulators, accumulator_count,
                                values, valid_counts};
        const auto step = cugeo_geometry_cuda::fragments::run_point_region_group<false>(
            warp, points, view, domain, operation, groups, &control->next,
            storage.warps, nullptr, work, storage.states + index,
            storage.windings + index * warp.size() + warp.thread_rank(),
            totals, sink);
        auto& traversal = control->traversal;
        auto* error = &traversal.error;
        using cugeo_geometry_cuda::fragments::publish_lane_total;
        publish_lane_total(warp, &traversal.candidates, totals.candidates,
                           error);
        publish_lane_total(warp, &traversal.refinements, totals.refinements,
                           error);
        publish_lane_total(warp, &traversal.matches, totals.matches, error);
        publish_lane_total(warp, &traversal.edge_visits, totals.edge_visits,
                           error);
        publish_lane_total(warp, &traversal.edge_skips, totals.edge_skips,
                           error);
        publish_lane_total(warp, &control->aggregate_updates, sink.updates,
                           error);
        publish_lane_total(warp, &traversal.output_count, totals.completed,
                           error);
        // Work remains while the warp holds a group or has not yet observed
        // the end of the domain (conservative: one extra launch).
        cugeo_geometry_cuda::fragments::publish_lane_pending(
            warp, &traversal.pending, step.holding || !step.exhausted);
    }
}

// The topology groups' sink as a proximity group sink: an accumulator update
// always lands, so no lane is ever deferred.
struct ProximityGroupReductionSink {
    GroupReductionSink sink;
    __device__ uint32_t match(const cugeo_geometry_cuda::fragments::LaneWarp& warp,
                              uint64_t region, bool hit,
                              const cugeo_geometry_cuda::fragments::PointRegionGroupLane& lane) {
        sink.match(warp, region, hit, lane);
        return 0;
    }
};

// Held to four resident blocks per SM, ptxas may spill this kernel where
// three blocks give it room; it compiles at both, and each device launches
// the variant fragments/kernel_residency.cuh picks. No warp waits on another,
// so lanes beyond one wave are correct. The provider widens the persistent
// lanes past its Point tile to at most one wave of the least-occupant DWithin
// kernel, this launched variant or reduce_proximity_lanes
// (cugeo_geometry_cuda_cpp_point_region_reduction_resident_lanes), within the domain and
// memory, and rounds a larger tile down to whole waves of the kernel it
// launches (providers/point_region_continuation.hpp).
//
// Warp-cooperative DWithin reduction (fragments/proximity_group.cuh) over an
// index with proximity flags, publishing through the topology groups' sink.
template <int BlocksPerSm>
__global__ void __launch_bounds__(kThreads, BlocksPerSm) reduce_proximity_groups(
    cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view, cugeo_geometry_cuda_query_domain domain,
    double radius, const uint8_t* flags,
    cugeo_geometry_cuda::fragments::ProximityGroupStorage storage,
    cugeo_geometry_cuda::fragments::PointRegionGroups groups, uint64_t work,
    const cugeo_geometry_cuda_point_region_accumulator_device* accumulators,
    uint64_t accumulator_count, int64_t* values, uint64_t* valid_counts,
    Control* control) {
    const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const auto warp_stride = uint64_t(gridDim.x) * blockDim.x / warp.size();
    for (uint64_t index =
             (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / warp.size();
         index < storage.warps; index += warp_stride) {
        cugeo_geometry_cuda::fragments::PointRegionGroupTotals totals;
        ProximityGroupReductionSink sink{{domain, accumulators,
                                          accumulator_count, values,
                                          valid_counts}};
        const auto step = cugeo_geometry_cuda::fragments::run_proximity_group(
            warp, points, view, domain, radius, flags, groups, &control->next,
            work, storage.states + index,
            storage.regions + index * warp.size() + warp.thread_rank(),
            totals, &control->traversal, sink);
        auto& traversal = control->traversal;
        auto* error = &traversal.error;
        using cugeo_geometry_cuda::fragments::publish_lane_total;
        publish_lane_total(warp, &traversal.candidates, totals.candidates,
                           error);
        publish_lane_total(warp, &traversal.refinements, totals.refinements,
                           error);
        publish_lane_total(warp, &traversal.matches, totals.matches, error);
        publish_lane_total(warp, &control->aggregate_updates,
                           sink.sink.updates, error);
        publish_lane_total(warp, &traversal.output_count, totals.completed,
                           error);
        cugeo_geometry_cuda::fragments::publish_lane_pending(
            warp, &traversal.pending, step.holding || !step.exhausted);
    }
}

using ProximityGroupKernel = void (*)(
    cugeo_geometry_cuda_rt_points, cugeo_geometry_cuda_prepared_view, cugeo_geometry_cuda_query_domain, double, const uint8_t*,
    cugeo_geometry_cuda::fragments::ProximityGroupStorage, cugeo_geometry_cuda::fragments::PointRegionGroups,
    uint64_t, const cugeo_geometry_cuda_point_region_accumulator_device*, uint64_t, int64_t*,
    uint64_t*, Control*);
constexpr ProximityGroupKernel kProximityGroupKernels[] = {
    reduce_proximity_groups<3>, reduce_proximity_groups<4>};
cugeo_geometry_cuda::fragments::KernelResidency<ProximityGroupKernel, 2>
    proximity_group_residency(kProximityGroupKernels, kThreads);

struct ProximityReductionMatchSink {
    const cugeo_geometry_cuda_query_domain& domain;
    const cugeo_geometry_cuda_point_region_accumulator_device* accumulators;
    uint64_t accumulator_count;
    int64_t* values;
    uint64_t* valid_counts;
    uint64_t* updates;

    __device__ bool consume(
        cugeo_geometry_cuda::fragments::ProximityTraversalState& state) {
        *updates += apply_accumulators(
            state.point, state.region.zone, domain, accumulators,
            accumulator_count, values, valid_counts);
        cugeo_geometry_cuda::fragments::advance_after_proximity_match(state);
        return true;
    }
    __device__ bool resume(
        cugeo_geometry_cuda::fragments::ProximityTraversalState& state) {
        return consume(state);
    }
    __device__ bool match(
        cugeo_geometry_cuda::fragments::ProximityTraversalState& state) {
        return consume(state);
    }
};

__global__ void reduce_proximity_lanes(
    cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view, cugeo_geometry_cuda_query_domain domain,
    uint64_t lanes, double radius, const uint8_t* flags,
    const uint32_t* entries,
    uint64_t work, const cugeo_geometry_cuda_point_region_accumulator_device* accumulators,
    uint64_t accumulator_count, ProximityState* states, int64_t* values,
    uint64_t* valid_counts, Control* control) {
    const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    const cugeo_geometry_cuda::proximity_morton::View morton{};
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x -
                         warp.thread_rank();
         base < lanes; base += stride) {
        const auto lane = base + warp.thread_rank();
        uint64_t updates = 0, completed = 0;
        bool pending = false;
        if (lane < lanes) {
            ProximityState state = states[lane];
            ProximityReductionMatchSink sink{domain, accumulators,
                                             accumulator_count, values,
                                             valid_counts, &updates};
            const auto step = cugeo_geometry_cuda::fragments::run_persistent_lane(
                state, &control->next, domain.point_count, work,
                [&](uint64_t claimed, ProximityState& s) {
                    const uint64_t entry = entries ? entries[claimed] : claimed;
                    cugeo_geometry_cuda::fragments::start_proximity_traversal(
                        points, domain, domain.point_begin + entry, radius,
                        flags, morton, s);
                },
                [&](uint64_t budget, ProximityState& s) {
                    uint64_t used = 0;
                    cugeo_geometry_cuda::fragments::advance_proximity_traversal(
                        points, view, domain, radius, flags, morton, budget, s,
                        &control->traversal, sink, &used);
                    return used;
                },
                completed);
            if (step.stalled) raise_fault(control);
            states[lane] = state;
            pending = !step.stalled && (!state.done || !step.exhausted);
        }
        auto* error = &control->traversal.error;
        cugeo_geometry_cuda::fragments::publish_lane_total(warp, &control->aggregate_updates,
                                             updates, error);
        cugeo_geometry_cuda::fragments::publish_lane_total(
            warp, &control->traversal.output_count, completed, error);
        cugeo_geometry_cuda::fragments::publish_lane_pending(
            warp, &control->traversal.pending, pending);
    }
}

__global__ void finalize(
    const cugeo_geometry_cuda_point_region_accumulator_device* accumulators,
    uint64_t accumulator_count, uint64_t region_count, int64_t* values,
    const uint64_t* valid_counts, uint8_t* validity) {
    const auto lane = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    const auto cells = accumulator_count * region_count;
    for (uint64_t cell = lane; cell < cells; cell += stride) {
        const auto accumulator = cell / region_count;
        if (accumulators[accumulator].kind ==
            CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID) {
            values[cell] = static_cast<int64_t>(valid_counts[cell]);
            validity[cell] = 1;
        } else {
            validity[cell] = valid_counts[cell] != 0;
        }
    }
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_ready() {
    cudaFuncAttributes attributes{};
#define CHECK(function)                                                        \
    do {                                                                       \
        const auto status = cudaFuncGetAttributes(&attributes, function);      \
        if (status || attributes.localSizeBytes)                               \
            return status ? int(status) : int(cudaErrorInvalidConfiguration);  \
    } while (0)
    CHECK(initialize);
    CHECK(cugeo_geometry_cuda::fragments::park_persistent_lanes<ProximityState>);
    CHECK(reduce_groups);
    CHECK(cugeo_geometry_cuda::fragments::park_point_region_groups<
          cugeo_geometry_cuda::fragments::PointRegionGroupStorage>);
    CHECK(reduce_proximity_lanes);
    CHECK(cugeo_geometry_cuda::fragments::park_proximity_groups<
          cugeo_geometry_cuda::fragments::ProximityGroupStorage>);
    CHECK(finalize);
    decltype(proximity_group_residency)::Launch launch{};
    if (const auto status = proximity_group_residency.launch(launch))
        return status;
    CHECK(launch.kernel);
#undef CHECK
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_sum_bound_scratch(
    uint64_t count, void* stream, uint64_t* scratch_bytes) {
    if (!scratch_bytes || count > uint64_t(INT64_MAX)) return cudaErrorInvalidValue;
    size_t bytes = 0;
    cugeo_geometry_cuda_point_region_sum_bound* output = nullptr;
    const auto status = reduce_bound(nullptr, nullptr,
                                     CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID, 0, 0,
                                     count, output, nullptr, bytes,
                                     static_cast<cudaStream_t>(stream));
    *scratch_bytes = bytes;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_sum_bound_reduce(
    const int64_t* values, const uint8_t* validity,
    uint32_t validity_encoding, uint64_t validity_bit_offset, uint64_t first,
    uint64_t count, cugeo_geometry_cuda_point_region_sum_bound* output, void* scratch,
    uint64_t scratch_bytes, void* stream) {
    size_t bytes = scratch_bytes;
    return reduce_bound(values, validity, validity_encoding,
                        validity_bit_offset, first, count, output, scratch,
                        bytes, static_cast<cudaStream_t>(stream));
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_initialize(
    const cugeo_geometry_cuda_prepared_view* view,
    const cugeo_geometry_cuda_point_region_accumulator_device* accumulators,
    uint64_t accumulator_count, uint64_t region_count, uint64_t* region_rows,
    int64_t* values, uint64_t* valid_counts, uint8_t* validity,
    cugeo_geometry_cuda_point_region_reduction_control* control, void* stream) {
    const auto work = region_count > accumulator_count * region_count
                          ? region_count
                          : accumulator_count * region_count;
    if (!work) {
        return cudaMemsetAsync(control, 0, sizeof(*control),
                               static_cast<cudaStream_t>(stream));
    }
    initialize<<<blocks(work), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        *view, accumulators, accumulator_count, region_count, region_rows,
        values, valid_counts, validity, control);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_resident_lanes(
    uint32_t operation, uint64_t* out) {
    if (!out) return cudaErrorInvalidValue;
    uint64_t lanes = 0;
    if (const auto status =
            cugeo_geometry_cuda_cpp_point_region_reduction_wave(operation, false, &lanes))
        return status;
    if (operation == CUGEO_GEOMETRY_CUDA_DWITHIN) {
        uint64_t groups = 0;
        if (const auto status =
                cugeo_geometry_cuda_cpp_point_region_reduction_wave(operation, true, &groups))
            return status;
        lanes = groups < lanes ? groups : lanes;
    }
    *out = lanes;
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_wave(uint32_t operation,
                                                     bool proximity_groups,
                                                     uint64_t* out) {
    if (!out) return cudaErrorInvalidValue;
    uint64_t lanes = UINT64_MAX;
    const auto status =
        operation == CUGEO_GEOMETRY_CUDA_DWITHIN && proximity_groups
            ? cugeo_geometry_cuda::fragments::fold_resident_lanes(proximity_group_residency,
                                                    &lanes)
        : operation == CUGEO_GEOMETRY_CUDA_DWITHIN
            ? cugeo_geometry_cuda::fragments::fold_resident_lanes(reduce_proximity_lanes,
                                                    kThreads, &lanes)
            : cugeo_geometry_cuda::fragments::fold_resident_lanes(reduce_groups, kThreads,
                                                    &lanes);
    if (status) return status;
    *out = lanes;
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_step_kernels(
    cugeo_geometry_cuda_point_region_reduction_step_kernels* out) {
    if (!out) return cudaErrorInvalidValue;
    decltype(proximity_group_residency)::Launch launch{};
    if (const auto status = proximity_group_residency.launch(launch))
        return status;
    *out = {reinterpret_cast<const void*>(launch.kernel),
            reinterpret_cast<const void*>(reduce_proximity_lanes),
            reinterpret_cast<const void*>(reduce_groups), kThreads};
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_park(uint32_t operation,
                                                     bool proximity_groups,
                                                     void* states,
                                                     uint64_t lanes,
                                                     void* stream) {
    if (!lanes) return 0;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (operation == CUGEO_GEOMETRY_CUDA_DWITHIN && proximity_groups)
        cugeo_geometry_cuda::fragments::park_proximity_groups<<<blocks(lanes), kThreads, 0,
                                                  cuda_stream>>>(
            cugeo_geometry_cuda::fragments::proximity_group_storage(states, lanes));
    else if (operation == CUGEO_GEOMETRY_CUDA_DWITHIN)
        cugeo_geometry_cuda::fragments::park_persistent_lanes<<<blocks(lanes), kThreads, 0,
                                                  cuda_stream>>>(
            static_cast<ProximityState*>(states), lanes);
    else
        cugeo_geometry_cuda::fragments::park_point_region_groups<<<blocks(lanes), kThreads,
                                                     0, cuda_stream>>>(
            cugeo_geometry_cuda::fragments::point_region_group_storage(states, lanes));
    return cudaGetLastError();
}

extern "C" uint64_t cugeo_geometry_cuda_cpp_point_region_reduction_state_bytes(
    uint32_t operation, uint64_t lanes) {
    if (operation != CUGEO_GEOMETRY_CUDA_DWITHIN)
        return cugeo_geometry_cuda::fragments::point_region_group_storage_bytes(lanes);
    const auto single = lanes * cugeo_geometry_cuda_cpp_proximity_query_state_bytes();
    const auto grouped = cugeo_geometry_cuda::fragments::proximity_group_storage_bytes(lanes);
    return single > grouped ? single : grouped;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_step(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    const cugeo_geometry_cuda_query_domain* domain, uint32_t operation,
    bool proximity_groups, double radius, const uint8_t* proximity_flags,
    const cugeo_geometry_cuda_point_region_accumulator_device* accumulators,
    uint64_t accumulator_count, uint64_t lanes, uint64_t work, void* states,
    const cugeo_geometry_cuda::fragments::PointRegionGroups* groups, int64_t* values,
    uint64_t* valid_counts, Control* control, void* stream) {
    if (!lanes) return 0;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (const auto status = cudaMemsetAsync(&control->traversal.pending, 0,
                                            sizeof(control->traversal.pending),
                                            cuda_stream))
        return status;
    const auto layout = groups ? *groups : cugeo_geometry_cuda::fragments::PointRegionGroups{};
    if (operation == CUGEO_GEOMETRY_CUDA_DWITHIN && proximity_groups) {
        if (!proximity_flags) return cudaErrorInvalidValue;
        decltype(proximity_group_residency)::Launch launch{};
        if (const auto status = proximity_group_residency.launch(launch))
            return status;
        const auto storage =
            cugeo_geometry_cuda::fragments::proximity_group_storage(states, lanes);
        launch.kernel<<<blocks(storage.warps * 32), kThreads, 0, cuda_stream>>>(
            *points, *view, *domain, radius, proximity_flags, storage, layout,
            work, accumulators, accumulator_count, values, valid_counts,
            control);
        return cudaGetLastError();
    }
    if (operation == CUGEO_GEOMETRY_CUDA_DWITHIN) {
        reduce_proximity_lanes<<<blocks(lanes), kThreads, 0, cuda_stream>>>(
            *points, *view, *domain, lanes, radius, proximity_flags,
            layout.order, work, accumulators, accumulator_count,
            static_cast<ProximityState*>(states), values, valid_counts,
            control);
        return cudaGetLastError();
    }
    const auto storage =
        cugeo_geometry_cuda::fragments::point_region_group_storage(states, lanes);
    reduce_groups<<<blocks(storage.warps * 32), kThreads, 0, cuda_stream>>>(
        *points, *view, *domain, operation, storage, layout, work,
        accumulators, accumulator_count, values, valid_counts, control);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_finalize(
    const cugeo_geometry_cuda_point_region_accumulator_device* accumulators,
    uint64_t accumulator_count, uint64_t region_count, int64_t* values,
    const uint64_t* valid_counts, uint8_t* validity, void* stream) {
    const auto cells = accumulator_count * region_count;
    if (!cells) return 0;
    finalize<<<blocks(cells), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        accumulators, accumulator_count, region_count, values, valid_counts,
        validity);
    return cudaGetLastError();
}
