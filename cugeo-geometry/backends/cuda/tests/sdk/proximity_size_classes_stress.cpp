// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "row_ordinal_index.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "case_selection.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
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

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
using Pairs = std::vector<std::pair<uint64_t, uint64_t>>;

cugeo_geometry_cuda_context_options options(uint64_t work) {
    auto value = descriptor<cugeo_geometry_cuda_context_options>();
    value.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    value.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    value.owned_device_bytes = 2ull << 30;

    value.host_output_bytes = 256ull << 20;
    value.output_rows = 1ull << 24;
    value.point_tile = 4096;
    value.work_per_launch = work;
    return value;
}

// With g_stress_translate the whole scene moves by (2^20, -2^19).
bool g_stress_translate = false;
struct Scene {
    std::vector<double> point_xy, region_xy;
    std::vector<uint8_t> point_states, point_dimensions;
    std::vector<uint8_t> region_states, region_dimensions, region_families;
    std::vector<uint64_t> row_parts{}, part_rings{0}, ring_coordinates{0};
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    uint64_t rows = 0;
    double ox = 0, oy = 0;
    void vertex(double x, double y) {
        region_xy.insert(region_xy.end(), {ox + x, oy + y, kNaN, kNaN});
    }
    void rect(double x0, double y0, double x1, double y1) {
        region_states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
        region_families.push_back(3);
        row_parts.push_back(part_rings.size() - 1);
        ++rows;
        vertex(x0, y0); vertex(x1, y0); vertex(x1, y1); vertex(x0, y1); vertex(x0, y0);
        ring_coordinates.push_back(region_xy.size() / 4);
        part_rings.push_back(ring_coordinates.size() - 1);
    }
    void point(double x, double y) {
        point_xy.insert(point_xy.end(), {ox + x, oy + y, kNaN, kNaN});
        point_states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
        point_dimensions.push_back(0);
    }
    // Dyadic placement makes radius equality exact across widely separated size classes.
    Scene(uint64_t, uint64_t seed) {
        std::mt19937_64 random(seed);
        if (g_stress_translate) { ox = 1048576.0; oy = -524288.0; }
        const double r = 1.0 / 1024;
        rect(0, 0, 128, 128);                       // class 0, whole domain
        rect(0, 0, 1.0 / 64, 1.0 / 64);             // lower-left corner
        rect(128 - 1.0 / 64, 128 - 1.0 / 64, 128, 128);  // upper-right corner
        rect(128 - 1.0 / 4096, 0, 128, 1.0 / 4096); // lower-right corner
        for (int k = -6; k <= 60; ++k) {
            const double h = std::ldexp(1.0, -k);
            for (int j = 0; j < 4; ++j) {
                double cx = double(8 + random() % 112) + double(random() % 256) / 256;
                double cy = double(8 + random() % 112) + double(random() % 256) / 256;
                if (h > 4) { cx = 64; cy = 64; }
                rect(cx - h, cy - h, cx + h, cy + h);
                // exact distances r from the four sides and the corner
                point(cx + h + r, cy);
                point(cx - h - r, cy);
                point(cx, cy + h + r);
                point(cx, cy - h - r);
                point(cx + h + r * 0.6, cy + h + r * 0.8);  // corner at r (3-4-5, dyadic?)
                point(cx + h, cy + h);                     // on corner
                point(cx + h + r + std::ldexp(1.0, -40), cy);  // just beyond
                point(cx + h + 2 * r, cy - h - 2 * r);
            }
        }
        // Points at the domain corners and on the extent boundary.
        point(0, 0); point(128, 128); point(128, 0); point(0, 128);
        point(-r, 0); point(128 + r, 128); point(128 + r, -r);
        point(64, -r); point(-r, 64);
        region_dimensions.assign(rows, 0);
        row_parts.push_back(part_rings.size() - 1);
        const auto vertices = region_xy.size() / 4;
        const auto point_count = point_states.size();
        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = point_count;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {seed + 51, 902, seed + 51, 902,
                           CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = rows;
        regions.parts = part_rings.size() - 1;
        regions.rings = ring_coordinates.size() - 1;
        regions.vertices = vertices;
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
        regions.identity = {seed + 57, 912, seed + 57, 912,
                            CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }

};

cugeo_geometry_cuda_radius_desc scalar_radius(double value) {
    auto radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    radius.scalar_validity = 1;
    radius.scalar_value = value;
    radius.count = 1;
    return radius;
}

// Independent oracle: the unindexed pairs evaluator over every (Point of
// [first, first + count), region row) pair.
Pairs oracle_pairs(const context& owner, const geometry& points,
                   const geometry& regions, uint64_t region_rows,
                   uint64_t first, uint64_t count, double radius) {
    // Whole region rows per call, up to about 4M pairs: the evaluator is
    // unchanged, only the number of host round trips drops.
    const uint64_t rows_per_call =
        std::max<uint64_t>(1, (uint64_t(1) << 22) / std::max<uint64_t>(count, 1));
    Pairs out;
    std::vector<uint64_t> left, right;
    std::vector<uint8_t> values, validity;
    for (uint64_t begin = 0; begin < region_rows; begin += rows_per_call) {
        const uint64_t end = std::min(region_rows, begin + rows_per_call);
        const uint64_t pairs = (end - begin) * count;
        left.resize(pairs);
        right.resize(pairs);
        values.resize(pairs);
        validity.resize(pairs);
        for (uint64_t row = begin; row < end; ++row)
            for (uint64_t i = 0; i < count; ++i) {
                left[(row - begin) * count + i] = first + i;
                right[(row - begin) * count + i] = row;
            }
        auto request = descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();
        request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
        request.pair_count = pairs;
        request.left_indices = left.data();
        request.right_indices = right.data();
        request.left_indices_bytes = request.right_indices_bytes = pairs * 8;
        request.radius = scalar_radius(radius);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_evaluate_dwithin_pairs(owner.get(), points.get(),
                                           regions.get(), &request, &raw,
                                           nullptr, &d),
              d);
        result owned(raw);
        check(cugeo_geometry_cuda_result_copy_booleans_host(owned.get(), values.data(),
                                              validity.data(), pairs, &d),
              d);
        for (uint64_t k = 0; k < pairs; ++k)
            if (validity[k] && values[k]) out.emplace_back(left[k], right[k]);
    }
    std::sort(out.begin(), out.end());
    return out;
}

cugeo_geometry_cuda_prepared_request prepared_request(const index& prepared, uint64_t first,
                                        uint64_t count, double radius) {
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto metadata = descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(prepared.get(), &metadata, &d), d);
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    request.left_offset = first;
    request.left_count = count;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
    request.radius = scalar_radius(radius);
    return request;
}

Pairs cursor_pairs(const context& owner, const geometry& points,
                   const index& prepared, cugeo_geometry_cuda_prepared_request request) {
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    auto cursor = create_cursor(owner, points, prepared, request);
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    Pairs pairs;
    do {
        auto batch = next(cursor, 1 << 16);
        const auto length = info(batch).length;
        std::vector<uint64_t> left(length), right(length);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(), left.data(),
                                           right.data(), length, &d),
              d);
        for (uint64_t row = 0; row < length; ++row)
            pairs.emplace_back(left[row], right[row]);
    } while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

std::vector<uint64_t> reduced_counts(
    const context& owner, const geometry& points, const index& prepared,
    const cugeo_geometry_cuda_prepared_request& spatial,
    const cugeo_geometry_cuda_geometry_identity& identity, uint64_t region_rows,
    cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry) {
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    request.spatial = spatial;
    request.expected_point_identity = identity;
    request.accumulators = &count;
    request.accumulator_count = 1;
    request.accumulators_bytes = sizeof(count);
    cudaStream_t producer{};
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    request.producer_stream = reinterpret_cast<CUstream>(producer);
    check(cugeo_geometry_cuda_context_cuda_identity(owner.get(), &request.cuda_context,
                                      &request.device_ordinal, &d),
          d);
    *telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    cugeo_geometry_cuda_result* raw = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &request, &raw,
              telemetry, nullptr, &d),
          d);
    result output(raw);
    std::vector<uint64_t> rows(region_rows), valid(region_rows);
    std::vector<int64_t> values(region_rows);
    std::vector<uint8_t> validity(region_rows);
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              output.get(), rows.data(), values.data(), valid.data(),
              validity.data(), 1, region_rows, &d),
          d);
    CUDA(cudaStreamDestroy(producer));
    return valid;
}

// Radii: zero (inside or on the boundary only), a fraction of the grid, a
// quarter unit (exact vertex distances on the grids exist), one unit, and a
// radius covering the domain (the Morton span exceeds admission: BVH).
void differential(uint64_t point_count, uint64_t seed,
                  std::initializer_list<uint64_t> works,
                  std::initializer_list<double> radii, bool subranges) {
    Scene scene(point_count, seed);
    point_count = scene.point_states.size();
    // The oracle runs in its own wide-quantum context, one per radius and
    // range: its launches do not depend on the cursor options under test.
    std::map<std::pair<double, uint64_t>, Pairs> oracle;
    auto oracle_owner = create_context(options(8192));
    auto oracle_points = upload(oracle_owner, scene.points);
    auto oracle_regions = upload(oracle_owner, scene.regions);
    for (const auto work : works) {
        auto owner = create_context(options(work));
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto identity = info(owner, points).identity;
        for (const double radius : radii) {
            std::vector<std::array<uint64_t, 2>> ranges = {{0, point_count}};
            if (subranges)
                ranges.push_back({point_count / 3, point_count / 2});
            for (const auto& range : ranges) {
                const std::pair<double, uint64_t> key{radius, range[0]};
                if (!oracle.count(key))
                    oracle[key] = oracle_pairs(oracle_owner, oracle_points,
                                               oracle_regions, scene.rows,
                                               range[0], range[1], radius);
                const auto& expected = oracle[key];
                const auto spatial =
                    prepared_request(prepared, range[0], range[1], radius);
                std::vector<uint64_t> per_region(scene.rows);
                for (const auto& pair : expected) ++per_region[pair.second];
                cugeo_geometry_cuda_point_region_reduction_telemetry telemetry{};
                EXPECT(reduced_counts(owner, points, prepared, spatial,
                                      identity, scene.rows,
                                      &telemetry) == per_region);
                std::cout << "branch " << int(telemetry.branch) << " ";
                EXPECT(cursor_pairs(owner, points, prepared, spatial) ==
                       expected);
                std::cout << "size classes: points " << range[1]
                          << " work " << work << " radius " << radius
                          << ": " << expected.size() << " pairs\n";
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const cugeo::geometry::cuda::test::Case cases[] = {
            {"stress", [] { for (uint64_t s : {1, 2, 3}) differential(0, 80 + s, {1, 8192}, {0.0, 1.0 / 1024, 1.0 / 16, 3.0, 1e300}, true); }},
            {"stress_translated", [] { g_stress_translate = true; for (uint64_t s : {1, 2}) differential(0, 90 + s, {8192}, {0.0, 1.0 / 1024, 1.0 / 16}, true); }},
        };
        cugeo::geometry::cuda::test::run_selected_cases(argc, argv, cases);
        std::cout << "proximity size classes stress: ok\n";
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "proximity size classes stress: " << failure.what()
                  << '\n';
        return 1;
    }
}
