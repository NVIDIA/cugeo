// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_pair_cursor.h"
#include "region_pair_device.cuh"

#include "../fragments/kernel_residency.cuh"
#include "../geometry/region_relate_warp.cuh"
#include "../geometry/region_touches_warp.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_scan.cuh>
#include <cuda/atomic>
#include <cuda/iterator>
#include <cuda_runtime.h>

#include <algorithm>

namespace {

using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::geometry::region_region::OrientationSupport;
namespace warp = cugeo_geometry_cuda::geometry::region_region_warp;
namespace relate = cugeo_geometry_cuda::geometry::region_relate_warp;
namespace touches = cugeo_geometry_cuda::geometry::region_touches_warp;
namespace plans = cugeo_geometry_cuda::geometry::region_relate_plan;

constexpr unsigned kThreads = 128;
constexpr unsigned kItemThreads = 256;

using DeviceU32 = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
using DeviceU64 = cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>;

using Mode = plans::Mode;

// Both sides of a batch: under containment the holder is the left row when
// `left_holds`; under Touches it is the row of the higher dimension (the
// left one on a tie).
struct Sides {
    cugeo_geometry_cuda_prepared_view left_view;
    warp::Topology left_topology;
    const uint8_t* left_in_band;
    const uint8_t* left_sides;
    const Box* left_shells;
    cugeo_geometry_cuda_prepared_view right_view;
    warp::Topology right_topology;
    const uint8_t* right_in_band;
    const uint8_t* right_sides;
    const Box* right_shells;
    uint32_t operation;
    bool left_holds;
    Mode mode;
    uint64_t limit;  // searched items per row of a pair (region_relate_plan.cuh)
    const uint64_t* active;
    const cugeo_geometry_cuda_cpp_gather_counts *left_extents, *right_extents;
    const uint32_t* fault;
};

// Calls body(pair, in_band) with the candidate's holder and held rows.
template <class Body>
__device__ __forceinline__ auto with_pair(const Sides& s, const cugeo_geometry_cuda_region_pair_candidate& c,
                                          Body&& body) {
    const warp::Side left{s.left_view.regions, s.left_topology,
                          static_cast<const Box*>(s.left_view.bounds)};
    const warp::Side right{s.right_view.regions, s.right_topology,
                           static_cast<const Box*>(s.right_view.bounds)};
    const bool in_band = s.left_in_band[c.left] && s.right_in_band[c.right];
    const bool left_holds =
        s.mode == Mode::touches
            ? plans::dimension(s.left_view.regions.families[c.left]) >=
                  plans::dimension(s.right_view.regions.families[c.right])
            : s.left_holds;
    const relate::Pair pair = left_holds
                                  ? relate::Pair{left, c.left, s.left_sides, right, c.right,
                                                 s.right_sides}
                                  : relate::Pair{right, c.right, s.right_sides, left, c.left,
                                                 s.left_sides};
    return body(pair, in_band);
}

// One warp per candidate: its item count (items[count] = 0 closes the
// scan), its holder items (`holder_items`; UINT64_MAX: one whole item) and
// its initial verdict bits. A pair its shell boxes reject is
// settled false with no item, and so is an in-band containment pair that
// relate::rectangle_rule decides, true or false.
__global__ void count_items(Sides sides, const cugeo_geometry_cuda_region_pair_candidate* candidates,
                            uint64_t count, uint64_t* items, uint64_t* holder_items,
                            uint32_t* state, unsigned long long* next) {
    sides.left_view.regions = cugeo_geometry_cuda::region_pair::live_regions(sides.left_view.regions, sides.left_extents);
    sides.right_view.regions = cugeo_geometry_cuda::region_pair::live_regions(sides.right_view.regions, sides.right_extents);
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const uint64_t first = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (first == 0 && lane == 0) {
        items[count] = 0;
        *next = 0;
    }
    for (uint64_t i = first; i < count; i += warps) {
        if (*sides.fault || i >= cugeo_geometry_cuda::region_pair::live_count(count, sides.active)) {
            if (lane == 0) { items[i] = 0; holder_items[i] = UINT64_MAX; state[i] = relate::kSettledFalse; }
            continue;
        }
        const auto candidate = candidates[i];
        if (!cugeo_geometry_cuda::region_pair::shells_admit(sides.operation, sides.left_shells[candidate.left],
                                              sides.right_shells[candidate.right])) {
            if (lane == 0) {
                items[i] = 0;
                holder_items[i] = UINT64_MAX;
                state[i] = relate::kSettledFalse;
            }
            continue;
        }
        with_pair(sides, candidate, [&](const relate::Pair& pair, bool in_band) {
            const auto rectangle = in_band && sides.mode != Mode::touches
                                       ? relate::rectangle_rule(pair, sides.mode == Mode::contains,
                                                                lane)
                                       : relate::Rectangle::other;
            if (rectangle != relate::Rectangle::other) {
                if (lane == 0) {
                    items[i] = 0;
                    holder_items[i] = UINT64_MAX;
                    state[i] = rectangle == relate::Rectangle::holds ? 0u : relate::kSettledFalse;
                }
                return 0;
            }
            const auto plan = plans::plan(pair, in_band, sides.mode, sides.limit, lane);
            if (lane == 0) {
                items[i] = plan.items();
                holder_items[i] = plan.whole ? UINT64_MAX : plan.holder_items;
                state[i] = plans::needs_witness(pair, plan, sides.mode)
                               ? relate::kNeedsWitness
                               : 0u;
            }
            return 0;
        });
    }
}

// The items of a candidate after its first one (`items` counts them all).
struct Rest {
    __host__ __device__ uint64_t operator()(uint64_t items) const { return items ? items - 1 : 0; }
};

// No warp waits on another block. One/two-block residency variants trade
// registers against occupancy to limit spilling of call-heavy state.
template <int BlocksPerSm>
__global__ void __launch_bounds__(kItemThreads, BlocksPerSm)
    run_items(Sides sides, const cugeo_geometry_cuda_region_pair_candidate* candidates, uint64_t count,
              const uint64_t* items, const uint64_t* offsets, const uint64_t* holder_items,
              uint32_t* state, unsigned long long* next) {
    sides.left_view.regions = cugeo_geometry_cuda::region_pair::live_regions(sides.left_view.regions, sides.left_extents);
    sides.right_view.regions = cugeo_geometry_cuda::region_pair::live_regions(sides.right_view.regions, sides.right_extents);
    const unsigned lane = threadIdx.x & 31;
    const uint64_t total = count + offsets[count];
    for (;;) {
        unsigned long long claimed = 0;
        if (lane == 0) claimed = DeviceU64(*next).fetch_add(1, cuda::memory_order_relaxed);
        const uint64_t claim = __shfl_sync(warp::kFullMask, claimed, 0);
        if (claim >= total) return;
        uint64_t c = claim, k = 0;
        if (claim < count) {
            if (!items[c]) continue;
        } else {
            const uint64_t rest = claim - count;
            uint64_t low = 0, high = count;  // offsets[low] <= rest < offsets[high]
            while (high - low > 1) {
                const auto middle = low + (high - low) / 2;
                if (offsets[middle] <= rest) low = middle;
                else high = middle;
            }
            c = low;
            k = 1 + rest - offsets[c];
        }
        auto settled = [&] {
            uint32_t bits = 0;
            if (lane == 0) bits = DeviceU32(state[c]).load(cuda::memory_order_relaxed);
            return (__shfl_sync(warp::kFullMask, bits, 0) & relate::kSettledFalse) != 0;
        };
        if (settled()) continue;
        const auto bits =
            with_pair(sides, candidates[c], [&](const relate::Pair& pair, bool in_band) {
                auto plan = plans::plan_shape(pair, in_band, sides.mode, sides.limit);
                if (holder_items[c] == UINT64_MAX) plan.whole = true;
                else plan.holder_items = holder_items[c];
                if (sides.mode == Mode::touches) return touches::item(pair, plan, k, lane, settled);
                return relate::item(pair, plan, k, sides.mode == Mode::contains, lane, settled);
            });
        if (lane == 0 && bits) DeviceU32(state[c]).fetch_or(bits, cuda::memory_order_relaxed);
    }
}

// A pair settled false by any item is false; otherwise a refusal fails the
// batch, naming the pair.
__global__ void verdicts(Sides sides, const cugeo_geometry_cuda_region_pair_candidate* candidates,
                         uint64_t count, const uint32_t* state, uint8_t* flags,
                         cugeo_geometry_cuda_region_pair_control* control) {
    sides.left_view.regions = cugeo_geometry_cuda::region_pair::live_regions(sides.left_view.regions, sides.left_extents);
    sides.right_view.regions = cugeo_geometry_cuda::region_pair::live_regions(sides.right_view.regions, sides.right_extents);
    count = cugeo_geometry_cuda::region_pair::live_count(count, sides.active);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto bits = state[i];
        const bool settled = bits & relate::kSettledFalse;
        const bool refused = !settled && (bits & relate::kRefused);
        if (refused)
            cugeo_geometry_cuda::region_pair::publish_error(control, sides.left_view, sides.right_view,
                                              candidates[i].left, candidates[i].right);
        flags[i] = !settled && !refused &&
                   (!(bits & relate::kNeedsWitness) || (bits & relate::kWitness));
    }
}

unsigned blocks(uint64_t items, unsigned threads) {
    return cugeo_geometry_cuda::region_pair::grid_blocks(items, threads);
}

constexpr size_t kAlign = 256;
size_t aligned(size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

struct Layout {
    size_t items, offsets, holder_items, state, next, scan, scan_bytes, total;
};

using RestItems = cuda::transform_iterator<Rest, const uint64_t*>;

int layout(uint64_t count, Layout& out) {
    size_t scan_bytes = 0;
    const auto status = cub::DeviceScan::ExclusiveSum(
        nullptr, scan_bytes, RestItems(static_cast<const uint64_t*>(nullptr), Rest{}),
        static_cast<uint64_t*>(nullptr), static_cast<int64_t>(count + 1));
    if (status != cudaSuccess) return int(status);
    out.items = 0;
    out.offsets = out.items + aligned((count + 1) * sizeof(uint64_t));
    out.holder_items = out.offsets + aligned((count + 1) * sizeof(uint64_t));
    out.state = out.holder_items + aligned(std::max<uint64_t>(count, 1) * sizeof(uint64_t));
    out.next = out.state + aligned(std::max<uint64_t>(count, 1) * sizeof(uint32_t));
    out.scan = out.next + aligned(sizeof(unsigned long long));
    out.scan_bytes = std::max<size_t>(scan_bytes, 1);
    out.total = out.scan + aligned(out.scan_bytes);
    return cudaSuccess;
}

using RunItems = void (*)(Sides, const cugeo_geometry_cuda_region_pair_candidate*, uint64_t, const uint64_t*,
                         const uint64_t*, const uint64_t*, uint32_t*, unsigned long long*);
constexpr RunItems kRunItems[] = {run_items<1>, run_items<2>};
cugeo_geometry_cuda::fragments::KernelResidency<RunItems, 2> run_items_residency(kRunItems, kItemThreads);

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_region_pair_relate_ready() {
    cudaFuncAttributes attributes{};
    for (const void* kernel : {reinterpret_cast<const void*>(count_items),
                               reinterpret_cast<const void*>(verdicts)}) {
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess) return int(status);
    }
    decltype(run_items_residency)::Launch launch{};
    return run_items_residency.launch(launch);
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_relate_bytes(uint64_t count, size_t* bytes) {
    if (!bytes || count >= static_cast<uint64_t>(INT64_MAX)) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    Layout plan{};
    const auto status = layout(count, plan);
    *bytes = plan.total;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_relate(
    const cugeo_geometry_cuda_prepared_view* left, const cugeo_geometry_cuda_region_pair_topology* left_topology,
    const cugeo_geometry_cuda_prepared_view* right, const cugeo_geometry_cuda_region_pair_topology* right_topology,
    uint32_t operation, const cugeo_geometry_cuda_region_pair_candidate* candidates, uint64_t count,
    uint8_t* flags, void* scratch, size_t scratch_bytes, cugeo_geometry_cuda_region_pair_control* control,
    cugeo_geometry_cuda_region_pair_work* work, void* stream, const uint64_t* active,
    const cugeo_geometry_cuda_cpp_gather_counts* left_extents, const cugeo_geometry_cuda_cpp_gather_counts* right_extents) {
    if (!left || !left_topology || !right || !right_topology || !scratch || !control || !work ||
        !left_topology->ring_sides || !right_topology->ring_sides ||
        !left_topology->shells || !right_topology->shells ||
        count >= static_cast<uint64_t>(INT64_MAX))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    if (!count) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    Layout plan{};
    auto status = layout(count, plan);
    if (status != cudaSuccess) return int(status);
    if (scratch_bytes < plan.total) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    auto* base = static_cast<uint8_t*>(scratch);
    auto* items = reinterpret_cast<uint64_t*>(base + plan.items);
    auto* offsets = reinterpret_cast<uint64_t*>(base + plan.offsets);
    auto* holder_items = reinterpret_cast<uint64_t*>(base + plan.holder_items);
    auto* state = reinterpret_cast<uint32_t*>(base + plan.state);
    auto* next = reinterpret_cast<unsigned long long*>(base + plan.next);
    decltype(run_items_residency)::Launch run{};
    if (const auto failed = run_items_residency.launch(run)) return failed;
    const auto grid = static_cast<unsigned>(run.resident_blocks);
    // Searched items of a pair fill the resident warps a few times over, so
    // that one large pair spreads over the device while its searches stay
    // few. The grid cap of tests (grid_blocks) lowers it, so that their
    // items run several blocks.
    const uint64_t limit =
        uint64_t{4} * (kItemThreads / 32) * blocks(uint64_t{grid} * kItemThreads, kItemThreads);
    const Sides sides{*left,
                      cugeo_geometry_cuda::region_pair::device_topology(*left, *left_topology),
                      left_topology->in_band,
                      left_topology->ring_sides,
                      static_cast<const Box*>(left_topology->shells),
                      *right,
                      cugeo_geometry_cuda::region_pair::device_topology(*right, *right_topology),
                      right_topology->in_band,
                      right_topology->ring_sides,
                      static_cast<const Box*>(right_topology->shells),
                      operation,
                      operation == CUGEO_GEOMETRY_CUDA_CONTAINS || operation == CUGEO_GEOMETRY_CUDA_COVERS,
                      operation == CUGEO_GEOMETRY_CUDA_TOUCHES ? Mode::touches
                      : operation == CUGEO_GEOMETRY_CUDA_CONTAINS || operation == CUGEO_GEOMETRY_CUDA_WITHIN
                          ? Mode::contains
                          : Mode::covers,
                      limit, active, left_extents, right_extents, &control->error};
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    count_items<<<blocks(count * 32, kThreads), kThreads, 0, cuda_stream>>>(
        sides, candidates, count, items, holder_items, state, next);
    status = cugeo_geometry_cuda::region_pair::launched(work);
    if (status != cudaSuccess) return int(status);
    auto scan_bytes = plan.scan_bytes;
    status = cugeo_geometry_cuda::region_pair::primitive(
        work, cub::DeviceScan::ExclusiveSum(base + plan.scan, scan_bytes,
                                            RestItems(items, Rest{}), offsets,
                                            static_cast<int64_t>(count + 1), cuda_stream));
    if (status != cudaSuccess) return int(status);
    run.kernel<<<grid, kItemThreads, 0, cuda_stream>>>(sides, candidates, count, items, offsets,
                                                       holder_items, state, next);
    status = cugeo_geometry_cuda::region_pair::launched(work);
    if (status != cudaSuccess) return int(status);
    verdicts<<<blocks(count, kThreads), kThreads, 0, cuda_stream>>>(sides, candidates, count,
                                                                    state, flags, control);
    return int(cugeo_geometry_cuda::region_pair::launched(work));
}
