// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Allocation failure of the optional proximity flags (build_proximity_flags)
// inside a public DWithin reduction, driven through the public
// cugeo_geometry_cuda_device_allocator: the allocator refuses exactly the flags request.
// A CUGEO_GEOMETRY_CUDA_CAPACITY refusal declines the accelerator and the call answers
// exactly without it; any other refusal fails the call with
// CUGEO_GEOMETRY_CUDA_DEVICE_ERROR. Counts come from a host distance model.
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "../sdk/row_ordinal_index.hpp"

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <iterator>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cugeo::geometry::cuda;

#define EXPECT(value)                                                         \
    do {                                                                      \
        if (!(value))                                                         \
            throw std::runtime_error("line " + std::to_string(__LINE__) +    \
                                     ": " #value);                           \
    } while (0)
#define CUDA(value) EXPECT((value) == cudaSuccess)

namespace {

constexpr uint64_t region_count = 4097;
// Prepared trees pad their leaves to a power of two; the flags hold two
// bytes per leaf. No other request of the reduction has this size, which the
// unfaulted call checks.
constexpr uint64_t tree_leaves = 8192;
constexpr uint64_t flags_bytes = 2 * tree_leaves;
constexpr double radius = 0.5;

// Stream-ordered device memory that refuses the first request of exactly
// `target` bytes with `refusal` while `target` is nonzero.
struct TargetedAllocator {
    std::atomic<uint64_t> target{0}, matched{0}, refused{0}, live{0};
    std::atomic<cugeo_geometry_cuda_status> refusal{CUGEO_GEOMETRY_CUDA_SUCCESS};
    std::atomic<int> releases{0};

    cugeo_geometry_cuda_device_allocator callbacks() {
        auto value = descriptor<cugeo_geometry_cuda_device_allocator>();
        value.user_data = this;
        value.allocate = allocate;
        value.deallocate = deallocate;
        value.release = release;
        return value;
    }
    void arm(cugeo_geometry_cuda_status status) {
        matched = 0;
        refused = 0;
        refusal = status;
        target = flags_bytes;
    }
    void disarm() { target = 0; }

    static cugeo_geometry_cuda_status allocate(void* state, uint64_t bytes, uint64_t,
                                 CUstream_st* stream, void** out) {
        auto& self = *static_cast<TargetedAllocator*>(state);
        if (bytes == self.target.load()) {
            const bool first = self.matched.fetch_add(1) == 0;
            if (first && self.refusal.load() != CUGEO_GEOMETRY_CUDA_SUCCESS) {
                ++self.refused;
                return self.refusal.load();
            }
        }
        if (cudaMallocAsync(out, bytes, reinterpret_cast<cudaStream_t>(stream)) !=
            cudaSuccess)
            return CUGEO_GEOMETRY_CUDA_CAPACITY;
        self.live += bytes;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    static void deallocate(void* state, void* pointer, uint64_t bytes,
                           uint64_t, CUstream_st* stream) {
        cudaFreeAsync(pointer, reinterpret_cast<cudaStream_t>(stream));
        static_cast<TargetedAllocator*>(state)->live -= bytes;
    }
    static void release(void* state) {
        ++static_cast<TargetedAllocator*>(state)->releases;
    }
};

// Unit-lattice squares [10r, 10r+2] x [0, 2]; row 1 repeats row 0's square.
// Points: inside square 0, on the 0.5 boundary of square 0, 1.0 from square
// 7, 0.25 from the last square, far from every square, NULL and EMPTY.
struct Inputs {
    std::vector<double> point_xy, region_xy;
    std::vector<uint8_t> point_states, point_dimensions, region_states,
        region_dimensions, region_families;
    std::vector<uint64_t> row_parts, part_rings, ring_coordinates;
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();

    static double low(uint64_t row) { return 10. * double(row == 1 ? 0 : row); }

    Inputs() {
        const double coordinates[][2] = {
            {1., 1.}, {2.5, 1.}, {73., 1.}, {40961., 2.25}, {5., 50.},
            {0., 0.}, {0., 0.}};
        const uint64_t point_count = std::size(coordinates);
        point_xy.assign(point_count * 4, 0.);
        point_states.assign(point_count, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        point_dimensions.assign(point_count, CUGEO_GEOMETRY_CUDA_XY);
        for (uint64_t row = 0; row < point_count; ++row) {
            point_xy[4 * row] = coordinates[row][0];
            point_xy[4 * row + 1] = coordinates[row][1];
        }
        point_states[point_count - 2] = CUGEO_GEOMETRY_CUDA_NULL;
        point_states[point_count - 1] = CUGEO_GEOMETRY_CUDA_EMPTY;

        region_xy.assign(region_count * 5 * 4, 0.);
        region_states.assign(region_count, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        region_dimensions.assign(region_count, CUGEO_GEOMETRY_CUDA_XY);
        region_families.assign(region_count, 3);
        row_parts.resize(region_count + 1);
        part_rings.resize(region_count + 1);
        ring_coordinates.resize(region_count + 1);
        for (uint64_t row = 0; row < region_count; ++row) {
            const double x0 = low(row), x1 = x0 + 2.;
            const double ring[5][2] = {{x0, 0.}, {x1, 0.}, {x1, 2.}, {x0, 2.},
                                       {x0, 0.}};
            for (uint64_t vertex = 0; vertex < 5; ++vertex) {
                region_xy[4 * (5 * row + vertex)] = ring[vertex][0];
                region_xy[4 * (5 * row + vertex) + 1] = ring[vertex][1];
            }
            row_parts[row] = part_rings[row] = row;
            ring_coordinates[row] = 5 * row;
        }
        row_parts[region_count] = part_rings[region_count] = region_count;
        ring_coordinates[region_count] = 5 * region_count;

        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = point_count;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {3101, 3102, 3101, 3102, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};

        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = region_count;
        regions.parts = regions.rings = region_count;
        regions.vertices = 5 * region_count;
        regions.coordinates = region_xy.data();
        regions.coordinates_bytes = region_xy.size() * sizeof(double);
        regions.coordinate_stride_bytes = 4 * sizeof(double);
        regions.states = region_states.data();
        regions.states_bytes = region_states.size();
        regions.dimensions = region_dimensions.data();
        regions.dimensions_bytes = region_dimensions.size();
        regions.families = region_families.data();
        regions.families_bytes = region_families.size();
        regions.row_parts = row_parts.data();
        regions.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
        regions.part_rings = part_rings.data();
        regions.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
        regions.ring_coordinates = ring_coordinates.data();
        regions.ring_coordinates_bytes =
            ring_coordinates.size() * sizeof(uint64_t);
        regions.identity = {3201, 3202, 3201, 3202, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }

    // ST_DWithin of each non-empty Point and each square, by squared
    // distance to the box; every coordinate and the radius are dyadic, so
    // the comparison is exact.
    std::vector<int64_t> expected_counts() const {
        std::vector<int64_t> counts(region_count, 0);
        for (uint64_t point = 0; point < point_states.size(); ++point) {
            if (point_states[point] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            const double x = point_xy[4 * point], y = point_xy[4 * point + 1];
            for (uint64_t row = 0; row < region_count; ++row) {
                const double x0 = low(row), x1 = x0 + 2.;
                const double dx = x < x0 ? x0 - x : x > x1 ? x - x1 : 0.;
                const double dy = y < 0. ? -y : y > 2. ? y - 2. : 0.;
                counts[row] += dx * dx + dy * dy <= radius * radius;
            }
        }
        return counts;
    }
};

struct Run {
    cugeo_geometry_cuda_status status;
    std::vector<int64_t> counts;
    uint64_t retained_before, retained_after;
};

Run reduce(const context& owner, const geometry& points, uint64_t point_count,
           const cugeo::geometry::cuda::index& prepared, cudaStream_t producer) {
    auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    const auto metadata = info(prepared);
    auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    request.spatial = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    request.spatial.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.spatial.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    request.spatial.left_count = point_count;
    request.spatial.expected_region_identity = metadata.region_identity;
    request.spatial.expected_key_version_hi = metadata.key_version_hi;
    request.spatial.expected_key_version_lo = metadata.key_version_lo;
    request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    request.spatial.radius.scalar_validity = 1;
    request.spatial.radius.scalar_value = radius;
    request.spatial.radius.count = 1;
    request.expected_point_identity = info(owner, points).identity;
    request.accumulators = &count;
    request.accumulator_count = 1;
    request.accumulators_bytes = sizeof(count);
    request.producer_stream = reinterpret_cast<CUstream>(producer);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_context_cuda_identity(owner.get(), &request.cuda_context,
                                      &request.device_ordinal, &diagnostic),
          diagnostic);

    Run run{CUGEO_GEOMETRY_CUDA_SUCCESS, {}, metadata.retained_device_bytes, 0};
    cugeo_geometry_cuda_result* raw = nullptr;
    run.status = cugeo_geometry_cuda_reduce_prepared_point_regions_device(
        owner.get(), points.get(), prepared.get(), &request, &raw, nullptr,
        nullptr, &diagnostic);
    result output(raw);
    run.retained_after = info(prepared).retained_device_bytes;
    if (run.status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
        EXPECT(!raw);
        return run;
    }
    std::vector<uint64_t> rows(region_count), valid_counts(region_count);
    std::vector<int64_t> values(region_count);
    std::vector<uint8_t> validity(region_count);
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              output.get(), rows.data(), values.data(), valid_counts.data(),
              validity.data(), 1, region_count, &diagnostic),
          diagnostic);
    run.counts.assign(region_count, -1);
    for (uint64_t i = 0; i < region_count; ++i) {
        EXPECT(rows[i] < region_count && run.counts[rows[i]] == -1);
        EXPECT(valid_counts[i] == uint64_t(values[i]) && validity[i] == 1);
        run.counts[rows[i]] = values[i];
    }
    return run;
}

cugeo_geometry_cuda_context_options options(const cugeo_geometry_cuda_device_allocator* allocator) {
    auto value = descriptor<cugeo_geometry_cuda_context_options>();
    value.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    value.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    value.owned_device_bytes = 512ull << 20;

    value.host_output_bytes = 4ull << 20;
    value.output_rows = region_count;
    value.point_tile = 3;
    value.work_per_launch = 7;
    value.device_allocator = allocator;
    return value;
}

// One context per case so each reduction is the index's first and builds the
// flags. `refusal` CUGEO_GEOMETRY_CUDA_SUCCESS leaves the flags request alone.
void flags_request(cugeo_geometry_cuda_status refusal) {
    Inputs inputs;
    const auto expected = inputs.expected_counts();
    EXPECT(expected[0] == 2 && expected[1] == 2 && expected[7] == 0 &&
           expected[region_count - 1] == 1);
    cudaStream_t producer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    TargetedAllocator allocator;
    const auto callbacks = allocator.callbacks();
    {
        auto owner = create_context(options(&callbacks));
        auto points = upload(owner, inputs.points);
        auto regions = upload(owner, inputs.regions);
        EXPECT(info(owner, regions).allocation_evidence ==
               CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        CUDA(cudaDeviceSynchronize());
        const uint64_t live_before = allocator.live;

        allocator.arm(refusal);
        const auto faulted = reduce(owner, points, inputs.points.rows, prepared, producer);
        allocator.disarm();
        CUDA(cudaDeviceSynchronize());
        EXPECT(allocator.matched == 1);
        if (refusal == CUGEO_GEOMETRY_CUDA_SUCCESS) {
            EXPECT(faulted.status == CUGEO_GEOMETRY_CUDA_SUCCESS);
            EXPECT(faulted.counts == expected);
            EXPECT(faulted.retained_after >= faulted.retained_before + flags_bytes);
            EXPECT(allocator.live == live_before + faulted.retained_after -
                                         faulted.retained_before);
        } else {
            EXPECT(allocator.refused == 1);
            EXPECT(faulted.status == (refusal == CUGEO_GEOMETRY_CUDA_CAPACITY
                                          ? CUGEO_GEOMETRY_CUDA_SUCCESS
                                          : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR));
            if (refusal == CUGEO_GEOMETRY_CUDA_CAPACITY) EXPECT(faulted.counts == expected);
            EXPECT(faulted.retained_after == faulted.retained_before);
            EXPECT(allocator.live == live_before);

            // A refusal leaves the index unscanned: the next call builds
            // and retains the flags.
            allocator.arm(CUGEO_GEOMETRY_CUDA_SUCCESS);
            const auto retry = reduce(owner, points, inputs.points.rows, prepared, producer);
            allocator.disarm();
            EXPECT(allocator.matched == 1);
            EXPECT(retry.status == CUGEO_GEOMETRY_CUDA_SUCCESS && retry.counts == expected);
            EXPECT(retry.retained_after >= retry.retained_before + flags_bytes);
        }
    }
    CUDA(cudaStreamDestroy(producer));
    CUDA(cudaDeviceSynchronize());
    EXPECT(allocator.releases == 1 && allocator.live == 0);
}

}  // namespace

int main() {
    try {
        CUDA(cudaSetDevice(0));
        flags_request(CUGEO_GEOMETRY_CUDA_SUCCESS);
        flags_request(CUGEO_GEOMETRY_CUDA_CAPACITY);
        flags_request(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        std::cout << "proximity flags allocation: capacity declines exactly, "
                     "other refusals fail with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
