// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Offset multipart rows straddle 32-part superblocks; extreme affine maps
// stress the coverage grid's numerical conservatism.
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
#include <iterator>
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
constexpr double kPi = 3.14159265358979323846;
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


// Rows 0-6 are described in the file comment. Points are random in each
// row's expanded envelope, a 1/8 lattice over it, and every third region
// vertex with the midpoint of its next edge.
struct Scene {
    std::vector<double> point_xy, region_xy;
    std::vector<uint8_t> point_states, point_dimensions;
    std::vector<uint8_t> region_states, region_dimensions, region_families;
    std::vector<uint64_t> row_parts{}, part_rings{0}, ring_coordinates{0};
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    uint64_t rows = 0;
    double ox = 0, oy = 0, s = 1;
    std::vector<std::array<double,4>> envelopes;  // unscaled
    void vertex(double x, double y) { region_xy.insert(region_xy.end(), {ox + s * x, oy + s * y, kNaN, kNaN}); }
    void begin_row(uint8_t family) { region_states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY); region_families.push_back(family); row_parts.push_back(part_rings.size() - 1); ++rows; }
    void ring(const std::vector<std::pair<double,double>>& v) {  // closes it
        for (auto& p : v) vertex(p.first, p.second);
        vertex(v[0].first, v[0].second);
        ring_coordinates.push_back(region_xy.size() / 4);
    }
    void end_part() { part_rings.push_back(ring_coordinates.size() - 1); }
    static std::vector<std::pair<double,double>> star(double cx, double cy, double r0, double r1, int spikes, bool ccw) {
        std::vector<std::pair<double,double>> v;
        for (int i = 0; i < 2 * spikes; ++i) {
            const double a = (ccw ? 1 : -1) * kPi * i / spikes;
            const double r = (i & 1) ? r0 : r1;
            v.push_back({cx + r * std::cos(a), cy + r * std::sin(a)});
        }
        return v;
    }
    static std::vector<std::pair<double,double>> square(double x0, double y0, double x1, double y1, int per_side, bool ccw) {
        std::vector<std::pair<double,double>> v;
        for (int i = 0; i < per_side; ++i) v.push_back({x0 + (x1 - x0) * i / per_side, y0});
        for (int i = 0; i < per_side; ++i) v.push_back({x1, y0 + (y1 - y0) * i / per_side});
        for (int i = 0; i < per_side; ++i) v.push_back({x1 - (x1 - x0) * i / per_side, y1});
        for (int i = 0; i < per_side; ++i) v.push_back({x0, y1 - (y1 - y0) * i / per_side});
        if (!ccw) std::reverse(v.begin(), v.end());
        return v;
    }
    void point(double x, double y) { point_xy.insert(point_xy.end(), {ox + s * x, oy + s * y, kNaN, kNaN}); point_states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY); point_dimensions.push_back(0); }
    Scene(uint64_t seed, double tx, double ty, double scale) : ox(tx), oy(ty), s(scale) {
        std::mt19937_64 random(seed);
        std::uniform_real_distribution<double> u(0, 1);
        // 0: star shell with square hole (CCW shell, CW hole)
        begin_row(3); ring(star(8, 8, 4, 7, 48, true)); ring(square(6, 6, 10, 10, 16, false)); end_part(); envelopes.push_back({1,1,15,15});
        // 1: same, reversed orientations, shifted so rows overlap
        begin_row(3); ring(star(13, 9, 3, 6, 40, false)); ring(square(12, 8, 14, 10, 12, true)); end_part(); envelopes.push_back({7,3,19,15});
        // 2: MultiPolygon: A square with hole, B island in the hole, C overlapping A, D duplicate of C, E far part
        begin_row(6);
        ring(square(20, 0, 30, 10, 20, true)); ring(square(23, 3, 27, 7, 12, false)); end_part();
        ring(square(24, 4, 26, 6, 8, true)); end_part();
        ring(square(28, 8, 33, 13, 10, true)); end_part();
        ring(square(28, 8, 33, 13, 10, true)); end_part();
        ring(star(40, 5, 1, 2, 16, true)); end_part();
        envelopes.push_back({20,0,42,13});
        // 3: self-intersecting pentagram-like ring (center wound twice), many vertices per edge
        {
            std::vector<std::pair<double,double>> v;
            for (int k = 0; k < 5; ++k) {
                const double a0 = kPi / 2 + 4 * kPi * k / 5, a1 = kPi / 2 + 4 * kPi * (k + 1) / 5;
                for (int t = 0; t < 12; ++t) {
                    const double f = t / 12.0;
                    v.push_back({8 + 6 * ((1 - f) * std::cos(a0) + f * std::cos(a1)), 28 + 6 * ((1 - f) * std::sin(a0) + f * std::sin(a1))});
                }
            }
            begin_row(3); ring(v); end_part(); envelopes.push_back({2,22,14,34});
        }
        // 4: 3-part row (odd part count shifts superblock alignment)
        begin_row(6);
        for (int k = 0; k < 3; ++k) { ring(square(20 + 3 * k, 20, 22 + 3 * k, 22, 6, true)); end_part(); }
        envelopes.push_back({20,20,28,22});
        // 5,6: 40-part MultiPolygons: grids of small squares, some with holes
        for (int r = 0; r < 2; ++r) {
            begin_row(6);
            for (int k = 0; k < 40; ++k) {
                const double x = 20 + (k % 8) * 2.5, y = 25 + r * 12 + (k / 8) * 2.2;
                ring(square(x, y, x + 2, y + 1.8, 6, true));
                if (k % 3 == 0) ring(square(x + 0.5, y + 0.5, x + 1.5, y + 1.3, 4, false));
                end_part();
            }
            envelopes.push_back({20, 25.0 + r * 12, 40, 36.0 + r * 12});
        }
        // Points: random in expanded envelopes, a dyadic lattice, vertices and edge midpoints.
        for (auto& e : envelopes) {
            const double w = e[2] - e[0], h = e[3] - e[1];
            for (int i = 0; i < 1500; ++i) point(e[0] - 0.1 * w + 1.2 * w * u(random), e[1] - 0.1 * h + 1.2 * h * u(random));
            for (double y = e[1] - 0.5; y <= e[3] + 0.5; y += 0.125)
                for (double x = e[0] - 0.5; x <= e[2] + 0.5; x += 0.125) point(x, y);
        }
        const auto region_vertices = region_xy.size() / 4;
        for (uint64_t k = 0; k + 1 < region_vertices; k += 3) {
            const double x = (region_xy[4 * k] - ox) / s, y = (region_xy[4 * k + 1] - oy) / s;
            const double x1 = (region_xy[4 * k + 4] - ox) / s, y1 = (region_xy[4 * k + 5] - oy) / s;
            point(x, y); point((x + x1) / 2, (y + y1) / 2);
        }
        region_dimensions.assign(rows, 0);
        row_parts.push_back(part_rings.size() - 1);
        const auto vertices = region_xy.size() / 4;
        const auto point_count = point_states.size();
        points.kind = CUGEO_GEOMETRY_CUDA_POINT; points.rows = points.vertices = point_count;
        points.coordinates = point_xy.data(); points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data(); points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data(); points.dimensions_bytes = point_dimensions.size();
        points.identity = {seed + 51, 902, seed + 51, 902, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
        regions.kind = CUGEO_GEOMETRY_CUDA_REGION; regions.rows = rows; regions.parts = part_rings.size() - 1;
        regions.rings = ring_coordinates.size() - 1; regions.vertices = vertices;
        regions.coordinates = region_xy.data(); regions.coordinates_bytes = region_xy.size() * sizeof(double);
        regions.coordinate_stride_bytes = 4 * sizeof(double);
        regions.states = region_states.data(); regions.states_bytes = region_states.size();
        regions.dimensions = region_dimensions.data(); regions.dimensions_bytes = region_dimensions.size();
        regions.families = region_families.data(); regions.families_bytes = region_families.size();
        regions.row_parts = row_parts.data(); regions.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
        regions.part_rings = part_rings.data(); regions.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
        regions.ring_coordinates = ring_coordinates.data(); regions.ring_coordinates_bytes = ring_coordinates.size() * sizeof(uint64_t);
        regions.identity = {seed + 57, 912, seed + 57, 912, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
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


void differential(uint64_t seed, double tx, double ty, double scale, std::initializer_list<uint64_t> works, std::initializer_list<double> radii) {
    Scene scene(seed, tx, ty, scale);
    const uint64_t point_count = scene.point_states.size();
    // The oracle runs in its own wide-quantum context, one per radius: its
    // launches do not depend on the cursor options under test.
    std::map<double, Pairs> oracle;
    auto oracle_owner = create_context(options(8192));
    auto oracle_points = upload(oracle_owner, scene.points);
    auto oracle_regions = upload(oracle_owner, scene.regions);
    for (const auto work : works) {
        auto owner = create_context(options(work));
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto identity = info(owner, points).identity;
        for (const double unscaled : radii) {
            const double radius = unscaled * scale;
            if (!oracle.count(radius))
                oracle[radius] = oracle_pairs(oracle_owner, oracle_points, oracle_regions, scene.rows, 0, point_count, radius);
            const auto& expected = oracle[radius];
            const auto spatial = prepared_request(prepared, 0, point_count, radius);
            std::vector<uint64_t> per_region(scene.rows);
            for (const auto& pair : expected) ++per_region[pair.second];
            cugeo_geometry_cuda_point_region_reduction_telemetry telemetry{};
            const auto got = reduced_counts(owner, points, prepared, spatial, identity, scene.rows, &telemetry);
            if (got != per_region) {
                for (uint64_t r = 0; r < scene.rows; ++r) std::cerr << "row " << r << " oracle " << per_region[r] << " got " << got[r] << "\n";
            }
            EXPECT(got == per_region);
            const auto cursor = cursor_pairs(owner, points, prepared, spatial);
            if (cursor != expected) {
                std::vector<std::pair<uint64_t,uint64_t>> a, b;
                std::set_difference(expected.begin(), expected.end(), cursor.begin(), cursor.end(), std::back_inserter(a));
                std::set_difference(cursor.begin(), cursor.end(), expected.begin(), expected.end(), std::back_inserter(b));
                for (size_t i = 0; i < a.size() && i < 10; ++i) std::cerr << "missing " << a[i].first << "," << a[i].second << " xy " << scene.point_xy[4*a[i].first] << " " << scene.point_xy[4*a[i].first+1] << "\n";
                for (size_t i = 0; i < b.size() && i < 10; ++i) std::cerr << "extra " << b[i].first << "," << b[i].second << "\n";
            }
            EXPECT(cursor == expected);
            std::cout << "coverage certificates: seed " << seed << " t " << tx << "," << ty << " s " << scale << " work " << work << " radius " << radius
                      << " branch " << int(telemetry.branch) << ": " << expected.size() << " pairs of " << point_count << " points\n";
        }
    }
}
}  // namespace

// Radii (unscaled): zero (inside or on the boundary only), 1e-12 and 1e-9
// (just past the boundary), fractions of a coverage cell, and radii that
// reach neighbouring rows or cover every row (1.5).
int main(int argc, char** argv) {
    try {
        const cugeo::geometry::cuda::test::Case cases[] = {
            // The smallest quantum (configured work 1, 64 units per launch)
            // and 8,192 units; every radius. The smallest-quantum radii split
            // in two cases, run side by side.
            {"identity_one_step_near", [] { differential(1, 0, 0, 1, {1}, {0.0, 1e-12, 1.0 / 1024, 1.0 / 64}); }},
            {"identity_one_step_far", [] { differential(1, 0, 0, 1, {1}, {0.1, 0.37, 1.5}); }},
            {"identity_wide", [] { differential(1, 0, 0, 1, {8192}, {0.0, 1e-12, 1.0 / 1024, 1.0 / 64, 0.1, 0.37, 1.5}); }},
            // Large translation relative to the extent.
            {"translated", [] { differential(2, 1073741824.0, -536870912.0, 1, {8192}, {0.0, 1.0 / 1024, 0.1, 0.37}); }},
            // Tiny dyadic scale (coordinates near 2^-195).
            {"tiny", [] { differential(3, 0, 0, std::ldexp(1.0, -200), {8192}, {0.0, 1.0 / 1024, 0.1, 0.37}); }},
            // Huge translation and scale.
            {"huge", [] { differential(4, std::ldexp(1.0, 60), std::ldexp(1.0, 60), std::ldexp(1.0, 40), {8192}, {0.0, 1.0 / 1024, 0.1, 0.37}); }},
            // Non-dyadic scale: rounded vertices.
            {"inexact", [] { differential(5, -3.0, 7.0, 0.3, {8192}, {0.0, 1e-9, 1.0 / 64, 0.2}); }},
        };
        cugeo::geometry::cuda::test::run_selected_cases(argc, argv, cases);
        std::cout << "proximity coverage certificates: ok\n";
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "proximity coverage certificates: " << failure.what()
                  << '\n';
        return 1;
    }
}
