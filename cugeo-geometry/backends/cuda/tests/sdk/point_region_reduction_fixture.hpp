// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The fixtures, pair-bag oracle and request builders the point_region_reduction
// cases share. Each case is defined in one point_region_reduction*.cpp source of
// the same executable and named in the case table of point_region_reduction.cpp.

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include "host_allocator.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cuda;
using cugeo::geometry::cuda::test_support::StreamGate;

#define EXPECT(value)                                                         \
    do {                                                                      \
        if (!(value))                                                         \
            throw std::runtime_error("line " + std::to_string(__LINE__) +    \
                                     ": " #value);                           \
    } while (0)
#define CUDA(value) EXPECT((value) == cudaSuccess)

namespace point_region_reduction_fixture {

// <strings.h>, which host_allocator.hpp reaches through <cuda/memory_pool>
// and <cstring>, declares ::index; the using-directive above would make it
// ambiguous with cugeo::geometry::cuda::index.
using index = cugeo::geometry::cuda::index;
using cugeo::geometry::cuda::test_support::Device;
using cugeo::geometry::cuda::test_support::memory;
using cugeo::geometry::cuda::test_support::options;

// The device's resident-thread capacity: an upper bound of any kernel's
// resident lanes, so of the persistent lanes the reducer admits.
inline uint64_t resident_thread_capacity() {
    int device = 0, multiprocessors = 0, threads = 0;
    CUDA(cudaGetDevice(&device));
    CUDA(cudaDeviceGetAttribute(&multiprocessors,
                                cudaDevAttrMultiProcessorCount, device));
    CUDA(cudaDeviceGetAttribute(&threads,
                                cudaDevAttrMaxThreadsPerMultiProcessor,
                                device));
    return uint64_t(multiprocessors) * uint64_t(threads);
}

struct Fixture {
    static constexpr uint64_t point_count = 9;
    static constexpr uint64_t region_count = 5;
    static constexpr uint64_t part_count = 4;
    static constexpr uint64_t vertex_count = 20;

    std::array<double, point_count * 4> point_xy{};
    std::array<double, vertex_count * 4> region_xy{};
    std::array<uint8_t, point_count> point_states{};
    std::array<uint8_t, point_count> point_dimensions{};
    std::array<uint8_t, region_count> region_states{};
    std::array<uint8_t, region_count> region_dimensions{};
    std::array<uint8_t, region_count> region_families{};
    std::array<uint64_t, region_count + 1> row_parts{};
    std::array<uint64_t, part_count + 1> part_rings{};
    std::array<uint64_t, part_count + 1> ring_coordinates{};
    std::array<int64_t, region_count> keys{};
    std::array<uint8_t, region_count> key_validity{};
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();

    Fixture() {
        point_xy.fill(std::numeric_limits<double>::quiet_NaN());
        region_xy.fill(std::numeric_limits<double>::quiet_NaN());
        const double coordinates[point_count][2] = {
            {.5, .5}, {0, 0}, {1.5, 1.5}, {2.5, 2.5}, {4.5, 4.5},
            {9, 9},   {0, 0}, {0, 0},       {1, 1}};
        for (uint64_t row = 0; row < point_count; ++row) {
            point_xy[4 * row] = coordinates[row][0];
            point_xy[4 * row + 1] = coordinates[row][1];
            point_states[row] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
        }
        point_states[6] = CUGEO_GEOMETRY_CUDA_NULL;
        point_states[7] = CUGEO_GEOMETRY_CUDA_EMPTY;
        point_xy[24] = point_xy[25] = point_xy[28] = point_xy[29] =
            std::numeric_limits<double>::quiet_NaN();

        for (uint64_t row = 0; row < region_count; ++row) {
            region_states[row] = row == 4 ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_NONEMPTY;
            region_families[row] = 3;
            row_parts[row] = std::min(row, part_count);
        }
        row_parts[region_count] = part_count;
        for (uint64_t part = 0; part <= part_count; ++part) {
            part_rings[part] = part;
            ring_coordinates[part] = part * 5;
        }
        const double lows[part_count] = {0, 1, 4, 0};
        for (uint64_t part = 0; part < part_count; ++part) {
            const auto low = lows[part];
            const auto high = low + 2;
            const double ring[10] = {low,  low,  high, low,  high,
                                     high, low,  high, low,  low};
            for (uint64_t vertex = 0; vertex < 5; ++vertex) {
                region_xy[20 * part + 4 * vertex] = ring[2 * vertex];
                region_xy[20 * part + 4 * vertex + 1] = ring[2 * vertex + 1];
            }
        }
        keys = {INT64_MIN, INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN};
        key_validity = {1, 1, 0, 1, 0};

        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = point_count;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {101, 202, 101, 202, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};

        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = region_count;
        regions.parts = regions.rings = part_count;
        regions.vertices = vertex_count;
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
        regions.identity = {501, 602, 501, 602, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }

    cugeo_geometry_cuda_group_keys grouping(uint64_t version, bool renamed) {
        if (renamed) {
            keys = {17, 17, -8, 99, 17};
            key_validity = {0, 1, 1, 0, 1};
        }
        auto out = descriptor<cugeo_geometry_cuda_group_keys>();
        out.rows = region_count;
        out.values = keys.data();
        out.validity = key_validity.data();
        out.version_hi = version;
        out.version_lo = version + 1;
        return out;
    }
};


inline cugeo_geometry_cuda_geometry_desc one_region(Fixture& fixture, double low, double high,
                               uint64_t identity) {
    fixture.region_xy.fill(std::numeric_limits<double>::quiet_NaN());
    const double ring[10] = {low, low, high, low, high,
                             high, low, high, low,  low};
    for (uint64_t vertex = 0; vertex < 5; ++vertex) {
        fixture.region_xy[4 * vertex] = ring[2 * vertex];
        fixture.region_xy[4 * vertex + 1] = ring[2 * vertex + 1];
    }
    fixture.region_states[0] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    fixture.region_families[0] = 3;
    fixture.row_parts[0] = 0;
    fixture.row_parts[1] = 1;
    fixture.part_rings[0] = 0;
    fixture.part_rings[1] = 1;
    fixture.ring_coordinates[0] = 0;
    fixture.ring_coordinates[1] = 5;
    auto result = fixture.regions;
    result.rows = result.parts = result.rings = 1;
    result.vertices = 5;
    result.coordinates_bytes = 5 * 4 * sizeof(double);
    result.states_bytes = result.dimensions_bytes = result.families_bytes = 1;
    result.row_parts_bytes = result.part_rings_bytes =
        result.ring_coordinates_bytes = 2 * sizeof(uint64_t);
    result.identity = {identity, identity + 1, identity, identity + 1,
                       CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    return result;
}

struct Inputs {
    std::array<int64_t, Fixture::point_count> first_values =
        {10, -2, 4, 8, INT64_MIN, 16, 32, 64, 1};
    std::array<int64_t, Fixture::point_count> second_values =
        {3, 5, -7, 11, 13, 17, 19, 23, 29};
    std::array<uint8_t, Fixture::point_count> count_valid =
        {1, 0, 1, 1, 1, 1, 0, 1, 1};
    std::array<uint8_t, Fixture::point_count> second_valid =
        {1, 1, 1, 0, 1, 1, 1, 0, 1};
    // first_valid has bit offset three and deliberately excludes the INT64_MIN
    // row in the ordinary differential. A separate admission test includes it.
    std::array<uint8_t, 2> first_valid_bitmap{};

    Inputs() {
        const uint8_t valid[Fixture::point_count] = {1, 1, 0, 1, 0,
                                                     1, 1, 1, 1};
        for (uint64_t row = 0; row < Fixture::point_count; ++row)
            first_valid_bitmap[(row + 3) / 8] |= valid[row] << ((row + 3) % 8);
    }

    bool valid(uint64_t accumulator, uint64_t row) const {
        if (accumulator == 0) return count_valid[row] != 0;
        if (accumulator == 1)
            return (first_valid_bitmap[(row + 3) / 8] >> ((row + 3) % 8)) & 1;
        return second_valid[row] != 0;
    }
    int64_t value(uint64_t accumulator, uint64_t row) const {
        return accumulator == 1 ? first_values[row] : second_values[row];
    }
};

inline cugeo_geometry_cuda_prepared_request spatial_request(const geometry& points,
                                       const index& prepared,
                                       uint32_t consumer,
                                       uint64_t first = 0,
                                       uint64_t count = Fixture::point_count) {
    const auto index_metadata = info(prepared);
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = consumer;
    request.left_offset = first;
    request.left_count = count;
    request.expected_region_identity = index_metadata.region_identity;
    request.expected_key_version_hi = index_metadata.key_version_hi;
    request.expected_key_version_lo = index_metadata.key_version_lo;
    (void)points;
    return request;
}

using Pair = std::pair<uint64_t, uint64_t>;

inline std::vector<Pair> drain_pairs(const pair_cursor& cursor,
                              uint64_t page_capacity) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::vector<Pair> pairs;
    do {
        auto batch = next(cursor, page_capacity);
        const auto length = info(batch).length;
        std::vector<uint64_t> left(length), right(length);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(), left.data(),
                                           right.data(), length, &diagnostic),
              diagnostic);
        for (uint64_t row = 0; row < length; ++row)
            pairs.emplace_back(left[row], right[row]);
    } while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
    EXPECT(info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE);
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

inline std::vector<Pair> pair_bag(const context& owner, const geometry& points,
                           const index& prepared,
                           const cugeo_geometry_cuda_prepared_request& reduction_spatial,
                           uint64_t page_capacity = 3) {
    auto request = reduction_spatial;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    return drain_pairs(create_cursor(owner, points, prepared, request),
                       page_capacity);
}

struct Expected {
    std::vector<int64_t> values;
    std::vector<uint64_t> counts;
    std::vector<uint8_t> validity;
};

inline Expected aggregate(const std::vector<Pair>& pairs, const Inputs& inputs,
                   const std::array<uint64_t, 3>& order) {
    Expected out;
    out.values.assign(3 * Fixture::region_count, 0);
    out.counts.assign(3 * Fixture::region_count, 0);
    out.validity.assign(3 * Fixture::region_count, 0);
    for (const auto& [point, region] : pairs) {
        for (uint64_t slot = 0; slot < order.size(); ++slot) {
            const auto logical = order[slot];
            if (!inputs.valid(logical, point)) continue;
            const auto cell = slot * Fixture::region_count + region;
            ++out.counts[cell];
            if (logical) out.values[cell] += inputs.value(logical, point);
        }
    }
    for (uint64_t slot = 0; slot < order.size(); ++slot) {
        for (uint64_t region = 0; region < Fixture::region_count; ++region) {
            const auto cell = slot * Fixture::region_count + region;
            if (order[slot] == 0) {
                out.values[cell] = static_cast<int64_t>(out.counts[cell]);
                out.validity[cell] = 1;
            } else {
                out.validity[cell] = out.counts[cell] != 0;
            }
        }
    }
    return out;
}

inline std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3> accumulators(
    const std::array<uint64_t, 3>& order, const Device& first_values,
    const Device& second_values, const Device& count_valid,
    const Device& first_valid, const Device& second_valid) {
    std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3> logical;
    for (auto& item : logical)
        item = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    logical[0].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    logical[0].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;
    logical[0].validity = static_cast<const uint8_t*>(count_valid.pointer);
    logical[0].validity_bytes = Fixture::point_count;
    logical[1].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64;
    logical[1].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
    logical[1].values = static_cast<const int64_t*>(first_values.pointer);
    logical[1].values_bytes = Fixture::point_count * sizeof(int64_t);
    logical[1].validity = static_cast<const uint8_t*>(first_valid.pointer);
    logical[1].validity_bytes = 2;
    logical[1].validity_bit_offset = 3;
    logical[2].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64;
    logical[2].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;
    logical[2].values = static_cast<const int64_t*>(second_values.pointer);
    logical[2].values_bytes = Fixture::point_count * sizeof(int64_t);
    logical[2].validity = static_cast<const uint8_t*>(second_valid.pointer);
    logical[2].validity_bytes = Fixture::point_count;
    return {logical[order[0]], logical[order[1]], logical[order[2]]};
}

inline cugeo_geometry_cuda_cuda_point_region_reduction_desc reduction_request(
    const context& owner, const geometry& points, const index& prepared,
    const std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3>& specs,
    cudaStream_t producer, uint64_t first = 0,
    uint64_t count = Fixture::point_count) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    request.spatial = spatial_request(points, prepared, CUGEO_GEOMETRY_CUDA_COUNT_ROWS, first,
                                      count);
    request.expected_point_identity = info(owner, points).identity;
    request.accumulators = specs.data();
    request.accumulator_count = specs.size();
    request.accumulators_bytes = sizeof(specs);
    request.producer_stream = reinterpret_cast<CUstream>(producer);
    check(cugeo_geometry_cuda_context_cuda_identity(owner.get(), &request.cuda_context,
                                      &request.device_ordinal, &diagnostic),
          diagnostic);
    return request;
}

inline void verify(cugeo_geometry_cuda_result* raw, const Expected& expected,
            const cugeo_geometry_cuda_point_region_reduction_telemetry& telemetry,
            cudaStream_t consumer,
            uint32_t expected_branch =
                CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_EDGE_RANGES) {
    result output(raw);
    EXPECT(info(output).kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS);
    EXPECT(info(output).length == Fixture::region_count);
    EXPECT(telemetry.region_count == Fixture::region_count);
    EXPECT(telemetry.accumulator_count == 3);
    EXPECT(telemetry.branch == expected_branch);
    EXPECT(telemetry.fallback_reason == CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE);
    EXPECT(telemetry.exact_match_pairs > 0);
    EXPECT(telemetry.aggregate_updates > 0);
    EXPECT(telemetry.admitted_point_tile_rows > 0 &&
           telemetry.admitted_point_tile_rows <= telemetry.point_count);
    // One persistent-lane pass covers the whole Point domain.
    const uint64_t point_tiles = 1;
    EXPECT(telemetry.point_tiles == point_tiles);
    EXPECT(telemetry.completed_point_rows == telemetry.point_count);
    // Initialize/finalize are one kernel each, the pass parks its lanes once,
    // and it has at least one bounded continuation launch.
    EXPECT(telemetry.kernel_launches >= 2 + point_tiles * 2);
    EXPECT(telemetry.scalar_reads >=
           telemetry.overflow_reduction_passes + point_tiles + 1);
    EXPECT(telemetry.continuation_launches >= point_tiles &&
           telemetry.progress_scalar_reads >= point_tiles &&
           telemetry.maximum_continuation_rounds > 0);

    std::vector<uint64_t> rows(Fixture::region_count, UINT64_MAX);
    std::vector<int64_t> values(expected.values.size(), INT64_MIN);
    std::vector<uint64_t> counts(expected.counts.size(), UINT64_MAX);
    std::vector<uint8_t> validity(expected.validity.size(), 0xff);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::vector<uint64_t> short_rows(Fixture::region_count, UINT64_MAX);
    EXPECT(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
               output.get(), short_rows.data(), values.data(), counts.data(),
               validity.data(), 3, Fixture::region_count - 1, &diagnostic) ==
           CUGEO_GEOMETRY_CUDA_CAPACITY);
    EXPECT(std::all_of(short_rows.begin(), short_rows.end(),
                       [](uint64_t row) { return row == UINT64_MAX; }));
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              output.get(), rows.data(), values.data(), counts.data(),
              validity.data(), 3, Fixture::region_count, &diagnostic),
          diagnostic);
    for (uint64_t region = 0; region < Fixture::region_count; ++region)
        EXPECT(rows[region] == region);
    EXPECT(values == expected.values);
    EXPECT(counts == expected.counts);
    EXPECT(validity == expected.validity);

    auto view = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_result_view>();
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    check(cugeo_geometry_cuda_result_borrow_point_region_reductions_device(
              output.get(), reinterpret_cast<CUstream>(consumer), &view,
              &lease, &diagnostic),
          diagnostic);
    EXPECT(lease && view.length == Fixture::region_count &&
           view.accumulator_count == 3 && view.region_rows && view.values &&
           view.valid_counts && view.validity);
    std::vector<int64_t> device_values(expected.values.size());
    CUDA(cudaMemcpyAsync(device_values.data(), view.values,
                         device_values.size() * sizeof(int64_t),
                         cudaMemcpyDeviceToHost, consumer));
    CUDA(cudaStreamSynchronize(consumer));
    EXPECT(device_values == expected.values);
    check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic);
}

void differential_and_overflow();
void multi_bundle_and_progress_cancellation();
void adaptive_proximity_tile_capacity_admission();
void cancellation();
void group_reducer_and_pair_cursor_differential();
void morton_cursor_strategy_snapshot();
void morton_capacity_decline_retries();
void optional_proximity_decline_after_sum_admission();
void topology_boundary_holes_multipart();
void group_mid_ring_continuation();
void persistent_lanes_below_points_oracle();
void wide_lane_state_capacity_fallback();
void order_decline_dwithin_oracle();

}  // namespace point_region_reduction_fixture
