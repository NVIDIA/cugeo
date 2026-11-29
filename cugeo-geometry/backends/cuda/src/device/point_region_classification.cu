// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_classification.h"

#include "../fragments/persistent_lanes.cuh"
#include "../fragments/point_region_group.cuh"
#include "../primitives/cccl_policy.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/std/limits>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace {

namespace cg = cooperative_groups;
using Control = cugeo_geometry_cuda_point_region_classification_control;
using Summary = cugeo_geometry_cuda_point_region_classification_summary;

constexpr unsigned kThreads = 128;

unsigned blocks(uint64_t count) {
    const auto value = count / kThreads + (count % kThreads != 0);
    return static_cast<unsigned>(value > 65535 ? 65535 : value);
}

using cugeo_geometry_cuda::fragments::publish_lane_total;

__device__ void raise_fault(Control* control) {
    cugeo_geometry_cuda::cccl::atomic_ref(&control->fault)
        .store(1, cuda::std::memory_order_relaxed);
}

__device__ __forceinline__ uint64_t source_row(const cugeo_geometry_cuda_prepared_view& view,
                                               uint64_t zone) {
    return view.source_rows ? view.source_rows[zone] : zone;
}

// A Point is owned by exactly one warp lane from claim to completion, and a
// group's continuation across launches is ordered by the kernel boundary, so
// its per-Point words are plain read-modify-write. The first TRUE region of
// a Point is written in place; every further one is appended to the extras
// (Point entry, local region) with one warp-aggregated reservation, and the
// multi-region lists are assembled from them after the pass. `extra_count`
// counts every append, including those beyond `capacity`, which are dropped
// and make the host rerun the pass with the exact capacity.
struct ClassifyGroupSink {
    const cugeo_geometry_cuda_prepared_view& view;
    uint32_t* counts;
    uint64_t* first_regions;
    uint64_t* extra_entries;
    uint32_t* extra_regions;
    uint64_t capacity;
    uint64_t extra_entry_base;
    uint64_t* extra_count;
    Control* control;
    uint64_t updates = 0;

    __device__ uint32_t match(const cugeo_geometry_cuda::fragments::LaneWarp& warp,
                              uint64_t region, bool hit,
                              const cugeo_geometry_cuda::fragments::PointRegionGroupLane& lane) {
        if (!warp.any(hit)) return 0;
        bool extra = false;
        if (hit) {
            const auto count = counts[lane.entry];
            if (count == UINT32_MAX) {
                raise_fault(control);
            } else {
                counts[lane.entry] = count + 1;
                if (!count)
                    first_regions[lane.entry] = source_row(view, region);
                extra = count != 0;
            }
            ++updates;
        }
        const auto mask = warp.ballot(extra);
        if (!mask) return 0;
        uint64_t base = 0;
        if (!warp.thread_rank())
            base = cugeo_geometry_cuda::cccl::atomic_ref(extra_count)
                       .fetch_add(__popc(mask),
                                  cuda::std::memory_order_relaxed);
        base = warp.shfl(base, 0);
        if (!extra) return 0;
        const auto slot =
            base + __popc(mask & ((1u << warp.thread_rank()) - 1u));
        if (slot < capacity) {
            extra_entries[slot] = lane.entry + extra_entry_base;
            extra_regions[slot] = static_cast<uint32_t>(region);
        }
        return 0;
    }
};

__global__ void initialize(uint32_t* counts, uint64_t* first_regions,
                           uint64_t points) {
    const auto lane = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = lane; i < points; i += stride) {
        counts[i] = 0;
        first_regions[i] = UINT64_MAX;
    }
}

// Warp-cooperative classification (fragments/point_region_group.cuh). Bag
// semantics come from the traversal: every physical prepared region row
// whose exact predicate is TRUE is one match, whether or not its geometry or
// key duplicates another row's. Compiled at three and four resident blocks
// per SM; each device launches the variant fragments/kernel_residency.cuh
// picks, and the persistent lanes and the grid follow that variant.
template <int BlocksPerSm>
__global__ void __launch_bounds__(kThreads, BlocksPerSm) classify_groups(
    cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view, cugeo_geometry_cuda_query_domain domain,
    uint32_t operation, cugeo_geometry_cuda::fragments::PointRegionGroupStorage storage,
    cugeo_geometry_cuda::fragments::PointRegionGroups groups, uint64_t work,
    uint32_t* counts, uint64_t* first_regions, uint64_t* extra_entries,
    uint32_t* extra_regions, uint64_t capacity, uint64_t* extra_count,
    Control* control, uint64_t extra_entry_base) {
    const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const auto warp_stride = uint64_t(gridDim.x) * blockDim.x / warp.size();
    for (uint64_t index =
             (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / warp.size();
         index < storage.warps; index += warp_stride) {
        cugeo_geometry_cuda::fragments::PointRegionGroupTotals totals;
        ClassifyGroupSink sink{view,          counts,        first_regions,
                               extra_entries, extra_regions, capacity, extra_entry_base,
                               extra_count,   control};
        const auto step = cugeo_geometry_cuda::fragments::run_point_region_group<true>(
            warp, points, view, domain, operation, groups, &control->next,
            storage.warps, nullptr, work, storage.states + index,
            storage.windings + index * warp.size() + warp.thread_rank(),
            totals, sink);
        auto& traversal = control->traversal;
        auto* error = &traversal.error;
        publish_lane_total(warp, &traversal.candidates, totals.candidates,
                           error);
        publish_lane_total(warp, &traversal.refinements, totals.refinements,
                           error);
        publish_lane_total(warp, &traversal.matches, totals.matches, error);
        publish_lane_total(warp, &traversal.edge_visits, totals.edge_visits,
                           error);
        publish_lane_total(warp, &traversal.edge_skips, totals.edge_skips,
                           error);
        publish_lane_total(warp, &control->updates, sink.updates, error);
        publish_lane_total(warp, &control->completed, totals.completed,
                           error);
        cugeo_geometry_cuda::fragments::publish_lane_pending(
            warp, &traversal.pending, step.holding || !step.exhausted);
    }
}

using ClassifyGroupsKernel = void (*)(
    cugeo_geometry_cuda_rt_points, cugeo_geometry_cuda_prepared_view, cugeo_geometry_cuda_query_domain, uint32_t,
    cugeo_geometry_cuda::fragments::PointRegionGroupStorage,
    cugeo_geometry_cuda::fragments::PointRegionGroups, uint64_t, uint32_t*, uint64_t*,
    uint64_t*, uint32_t*, uint64_t, uint64_t*, Control*, uint64_t);
constexpr ClassifyGroupsKernel kClassifyGroupsKernels[] = {classify_groups<3>,
                                                           classify_groups<4>};
cugeo_geometry_cuda::fragments::KernelResidency<ClassifyGroupsKernel, 2>
    classify_groups_residency(kClassifyGroupsKernels, kThreads);

// Multi-region lists: slot offsets[j] takes the Point's first region and
// the following count - 1 slots its appended regions, which the entry sort
// placed contiguously from offsets[j] - offsets[0] - j (offsets[0] is zero
// for the whole domain and the page's first slot for a page).
__global__ void assemble(cugeo_geometry_cuda_prepared_view view,
                         const uint64_t* multi_points,
                         const uint64_t* offsets, uint64_t multi,
                         const uint64_t* first_regions,
                         const uint64_t* sorted_entries,
                         const uint32_t* sorted_regions, uint64_t entry_base,
                         uint64_t* regions, Control* control) {
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    const auto origin = offsets[0];
    for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         j < multi; j += stride) {
        const auto entry = multi_points[j];
        const auto begin = offsets[j], end = offsets[j + 1];
        regions[begin] = first_regions[entry];
        for (auto slot = begin + 1; slot < end; ++slot) {
            const auto extra = slot - 1 - j - origin;
            if (sorted_entries[extra] + entry_base != entry)
                raise_fault(control);
            regions[slot] = source_row(view, sorted_regions[extra]);
        }
    }
}

// Extras of multi Points [first, k): offsets[k] - k - (offsets[first] -
// first), nondecreasing in k, so the page end is a binary search.
__global__ void find_page(const uint64_t* multi_points, const uint64_t* offsets,
                          uint64_t multi, uint64_t first, uint64_t capacity,
                          uint64_t* page) {
    const auto base = offsets[first] - first;
    const auto entry = multi_points[first];
    const auto fits = [&](uint64_t end) {
        return offsets[end] - end - base <= capacity &&
               multi_points[end - 1] - entry < UINT32_MAX;
    };
    uint64_t low = first, high = multi;
    while (low < high) {
        const auto middle = low + (high - low + 1) / 2;
        if (fits(middle))
            low = middle;
        else
            high = middle - 1;
    }
    page[0] = low;
    page[1] = entry;
    page[2] = offsets[first + 1] - offsets[first] - 1;
    page[3] = low > first ? multi_points[low - 1] : entry;
}

__global__ void page_layout(const uint64_t* multi_points, uint64_t count,
                            uint64_t base, uint32_t capacity, uint32_t* counts,
                            uint64_t* first_regions, uint32_t* order,
                            uint32_t* starts, uint64_t* groups) {
    const auto group_count = count / capacity + (count % capacity != 0);
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += stride) {
        const auto entry = multi_points[k];
        order[k] = static_cast<uint32_t>(entry - base);
        counts[entry] = 0;
        first_regions[entry] = UINT64_MAX;
        if (k % capacity == 0) starts[k / capacity] = static_cast<uint32_t>(k);
        if (k == 0) {
            starts[group_count] = static_cast<uint32_t>(count);
            *groups = group_count;
        }
    }
}

cudaError_t sort_extras(void* scratch, size_t& bytes, uint64_t* entries,
                        uint32_t* regions, uint64_t count, uint64_t capacity,
                        uint32_t end_bit, bool* flipped, cudaStream_t stream) {
    cub::DoubleBuffer<uint64_t> entry_buffer(entries, entries + capacity);
    cub::DoubleBuffer<uint32_t> region_buffer(regions, regions + capacity);
    const auto status = cub::DeviceRadixSort::SortPairs(
        scratch, bytes, entry_buffer, region_buffer,
        static_cast<int64_t>(count), 0, static_cast<int>(end_bit), stream);
    if (flipped) *flipped = entry_buffer.selector != 0;
    return status;
}

struct SummaryInput {
    const uint32_t* counts;
    __host__ __device__ Summary operator()(uint64_t row) const {
        const uint64_t count = counts[row];
        return {count > 1 ? 1u : 0u, count > 1 ? count : 0, count, 0};
    }
};

struct SummaryAdd {
    __host__ __device__ static uint64_t add(uint64_t left, uint64_t right,
                                            uint64_t& overflow) {
        if (right > UINT64_MAX - left) {
            overflow = 1;
            return UINT64_MAX;
        }
        return left + right;
    }
    __host__ __device__ Summary operator()(Summary left, Summary right) const {
        uint64_t overflow = left.overflow | right.overflow;
        Summary out{};
        out.multi_points = add(left.multi_points, right.multi_points, overflow);
        out.multi_matches =
            add(left.multi_matches, right.multi_matches, overflow);
        out.matches = add(left.matches, right.matches, overflow);
        out.overflow = overflow;
        return out;
    }
};

struct IsMulti {
    const uint32_t* counts;
    __host__ __device__ bool operator()(uint64_t row) const {
        return counts[row] > 1;
    }
};

struct MultiCount {
    const uint32_t* counts;
    const uint64_t* multi_points;
    __host__ __device__ uint64_t operator()(uint64_t entry) const {
        return counts[multi_points[entry]];
    }
};

cudaError_t summarize(const uint32_t* counts, uint64_t points,
                      Summary* output, void* scratch, size_t& bytes,
                      cudaStream_t stream) {
    const auto input = thrust::make_transform_iterator(
        thrust::make_counting_iterator<uint64_t>(0), SummaryInput{counts});
    return cub::DeviceReduce::Reduce(scratch, bytes, input, output,
                                     static_cast<int64_t>(points),
                                     SummaryAdd{}, Summary{}, stream);
}

cudaError_t select_multi(const uint32_t* counts, uint64_t points,
                         uint64_t* multi_points, uint64_t* selected,
                         void* scratch, size_t& bytes, cudaStream_t stream) {
    return cub::DeviceSelect::If(
        scratch, bytes, thrust::make_counting_iterator<uint64_t>(0),
        multi_points, selected, static_cast<int64_t>(points),
        IsMulti{counts}, stream);
}

cudaError_t scan_multi(const uint32_t* counts, const uint64_t* multi_points,
                       uint64_t multi, uint64_t* offsets, void* scratch,
                       size_t& bytes, cudaStream_t stream) {
    const auto input = thrust::make_transform_iterator(
        thrust::make_counting_iterator<uint64_t>(0),
        MultiCount{counts, multi_points});
    return cub::DeviceScan::InclusiveSum(scratch, bytes, input, offsets + 1,
                                         static_cast<int64_t>(multi), stream);
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_ready() {
    cudaFuncAttributes attributes{};
#define CHECK(function)                                                        \
    do {                                                                       \
        const auto status = cudaFuncGetAttributes(&attributes, function);      \
        if (status || attributes.localSizeBytes)                               \
            return status ? int(status) : int(cudaErrorInvalidConfiguration);  \
    } while (0)
    CHECK(initialize);
    CHECK(cugeo_geometry_cuda::fragments::park_point_region_groups<
          cugeo_geometry_cuda::fragments::PointRegionGroupStorage>);
    CHECK(assemble);
    CHECK(find_page);
    CHECK(page_layout);
    decltype(classify_groups_residency)::Launch launch{};
    if (const auto status = classify_groups_residency.launch(launch))
        return status;
    CHECK(launch.kernel);
#undef CHECK
    return 0;
}

extern "C" uint64_t cugeo_geometry_cuda_cpp_point_region_classification_state_bytes(
    uint64_t lanes) {
    return cugeo_geometry_cuda::fragments::point_region_group_storage_bytes(lanes);
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_resident_lanes(
    uint64_t* out) {
    if (!out) return cudaErrorInvalidValue;
    uint64_t lanes = UINT64_MAX;
    if (const auto status = cugeo_geometry_cuda::fragments::fold_resident_lanes(
            classify_groups_residency, &lanes))
        return status;
    *out = lanes;
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_initialize(
    uint32_t* counts, uint64_t* first_regions, uint64_t points, void* states,
    uint64_t lanes, Control* control, void* stream) {
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (const auto status =
            cudaMemsetAsync(control, 0, sizeof(*control), cuda_stream))
        return status;
    if (points) {
        initialize<<<blocks(points), kThreads, 0, cuda_stream>>>(
            counts, first_regions, points);
        if (const auto status = cudaGetLastError()) return status;
    }
    if (!lanes) return 0;
    cugeo_geometry_cuda::fragments::park_point_region_groups<<<blocks(lanes), kThreads, 0,
                                                 cuda_stream>>>(
        cugeo_geometry_cuda::fragments::point_region_group_storage(states, lanes));
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_step(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    const cugeo_geometry_cuda_query_domain* domain, uint32_t operation, uint64_t lanes,
    uint64_t work, void* states,
    const cugeo_geometry_cuda::fragments::PointRegionGroups* groups, uint32_t* counts,
    uint64_t* first_regions, uint64_t* extra_entries,
    uint32_t* extra_regions, uint64_t capacity, Control* control,
    void* stream, uint64_t extra_entry_base) {
    if (!lanes) return 0;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (const auto status = cudaMemsetAsync(&control->traversal.pending, 0,
                                            sizeof(control->traversal.pending),
                                            cuda_stream))
        return status;
    decltype(classify_groups_residency)::Launch launch{};
    if (const auto status = classify_groups_residency.launch(launch))
        return status;
    const auto storage =
        cugeo_geometry_cuda::fragments::point_region_group_storage(states, lanes);
    launch.kernel<<<blocks(storage.warps * 32), kThreads, 0, cuda_stream>>>(
        *points, *view, *domain, operation, storage,
        groups ? *groups : cugeo_geometry_cuda::fragments::PointRegionGroups{}, work,
        counts, first_regions, extra_entries, extra_regions, capacity,
        &control->extras, control, extra_entry_base);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_summary_scratch(
    uint64_t points, uint64_t* bytes) {
    if (!bytes || points > uint64_t(INT64_MAX)) return cudaErrorInvalidValue;
    size_t required = 0;
    const auto status =
        summarize(nullptr, points, nullptr, nullptr, required, nullptr);
    *bytes = required;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_summarize(
    const uint32_t* counts, uint64_t points, Summary* output, void* scratch,
    uint64_t scratch_bytes, void* stream) {
    size_t bytes = scratch_bytes;
    return summarize(counts, points, output, scratch, bytes,
                     static_cast<cudaStream_t>(stream));
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_compact_scratch(
    uint64_t points, uint64_t multi, uint64_t* bytes) {
    if (!bytes || points > uint64_t(INT64_MAX) || multi > points)
        return cudaErrorInvalidValue;
    size_t select_bytes = 0, scan_bytes = 0;
    if (const auto status = select_multi(nullptr, points, nullptr, nullptr,
                                         nullptr, select_bytes, nullptr))
        return status;
    if (const auto status = scan_multi(nullptr, nullptr, multi, nullptr,
                                       nullptr, scan_bytes, nullptr))
        return status;
    *bytes = select_bytes > scan_bytes ? select_bytes : scan_bytes;
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_compact(
    const uint32_t* counts, uint64_t points, uint64_t* multi_points,
    uint64_t multi, uint64_t* selected, uint64_t* multi_offsets,
    void* scratch, uint64_t scratch_bytes, void* stream) {
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    size_t bytes = scratch_bytes;
    if (const auto status = select_multi(counts, points, multi_points,
                                         selected, scratch, bytes, cuda_stream))
        return status;
    if (const auto status = cudaMemsetAsync(multi_offsets, 0,
                                            sizeof(uint64_t), cuda_stream))
        return status;
    if (!multi) return 0;
    bytes = scratch_bytes;
    return scan_multi(counts, multi_points, multi, multi_offsets, scratch,
                      bytes, cuda_stream);
}


extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_assemble_scratch(
    uint64_t capacity, uint64_t* bytes) {
    if (!bytes || capacity > uint64_t(INT64_MAX)) return cudaErrorInvalidValue;
    size_t required = 0;
    const auto status = sort_extras(nullptr, required, nullptr, nullptr,
                                    capacity, capacity, 64, nullptr, nullptr);
    *bytes = required;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_assemble(
    const cugeo_geometry_cuda_prepared_view* view, const uint64_t* multi_points,
    const uint64_t* multi_offsets, uint64_t multi,
    const uint64_t* first_regions, uint64_t* extra_entries,
    uint32_t* extra_regions, uint64_t extras, uint64_t capacity,
    uint32_t entry_bits, uint64_t entry_base, void* scratch,
    uint64_t scratch_bytes, uint64_t* multi_regions, Control* control,
    void* stream) {
    if (!multi) return 0;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    bool flipped = false;
    size_t bytes = scratch_bytes;
    if (extras) {
        if (const auto status = sort_extras(
                scratch, bytes, extra_entries, extra_regions, extras,
                capacity, entry_bits, &flipped, cuda_stream))
            return status;
    }
    assemble<<<blocks(multi), kThreads, 0, cuda_stream>>>(
        *view, multi_points, multi_offsets, multi, first_regions,
        flipped ? extra_entries + capacity : extra_entries,
        flipped ? extra_regions + capacity : extra_regions, entry_base,
        multi_regions, control);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_page(
    const uint64_t* multi_points, const uint64_t* multi_offsets,
    uint64_t multi, uint64_t first, uint64_t capacity, uint64_t* page,
    void* stream) {
    if (first >= multi) return cudaErrorInvalidValue;
    find_page<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        multi_points, multi_offsets, multi, first, capacity, page);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_classification_page_layout(
    const uint64_t* multi_points, uint64_t count, uint64_t base,
    uint32_t capacity, uint32_t* counts, uint64_t* first_regions,
    uint32_t* order, uint32_t* starts, uint64_t* groups, void* stream) {
    if (!count || !capacity) return cudaErrorInvalidValue;
    page_layout<<<blocks(count), kThreads, 0,
                  static_cast<cudaStream_t>(stream)>>>(
        multi_points, count, base, capacity, counts, first_regions, order,
        starts, groups);
    return cudaGetLastError();
}
