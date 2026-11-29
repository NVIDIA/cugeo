// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Public-SDK integration coverage for the capacity-admitted per-part Y-bin
// directory.  This deliberately crosses the builder's million-vertex gate;
// all topology results are obtained through the public prepared cursor.
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "../../examples/sample_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using cugeo::geometry::cuda::context;
using cugeo::geometry::cuda::geometry;
using cugeo::geometry::cuda::index;
using cugeo::geometry::cuda::pair_cursor;
using cugeo::geometry::cuda::result;
using Pair = std::pair<uint64_t, uint64_t>;

constexpr uint64_t subdivisions = 500000;
constexpr uint64_t dense_shell_vertices = 2 * subdivisions + 3;
constexpr uint64_t point_count = 9;

void expect(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

struct Fixture {
    std::vector<double> region_coordinates;
    std::vector<double> point_coordinates;
    std::vector<uint8_t> region_states, region_dimensions, region_families;
    std::vector<uint8_t> point_states, point_dimensions;
    std::vector<uint64_t> row_parts{0, 2}, part_rings{0, 2, 3},
        ring_coordinates{0};
    std::vector<int64_t> keys;
    std::vector<uint8_t> key_validity;

    Fixture()
        : point_coordinates(point_count * 4),
          region_states(1, 2), region_dimensions(1),
          region_families(1, 6), point_states(point_count, 2),
          point_dimensions(point_count), keys(1, 7), key_validity(1, 1) {
        region_coordinates.reserve((dense_shell_vertices + 10) * 4);
        const auto point = [&](double x, double y) {
            region_coordinates.insert(region_coordinates.end(), {x, y, 0, 0});
        };
        point(0, 0);
        for (uint64_t i = 1; i <= subdivisions; ++i)
            point(100.0 * double(i) / double(subdivisions), 0);
        point(100, 100);
        for (uint64_t i = 1; i <= subdivisions; ++i)
            point(100.0 - 100.0 * double(i) / double(subdivisions), 100);
        point(0, 0);
        expect(region_coordinates.size() / 4 == dense_shell_vertices,
               "long polygon vertex construction drifted");
        ring_coordinates.push_back(region_coordinates.size() / 4);
        for (const auto& value :
             std::vector<std::pair<double, double>>{{40, 40}, {60, 40},
                                                     {60, 60}, {40, 60},
                                                     {40, 40}})
            point(value.first, value.second);
        ring_coordinates.push_back(region_coordinates.size() / 4);
        for (const auto& value :
             std::vector<std::pair<double, double>>{{200, 0}, {220, 0},
                                                     {220, 20}, {200, 20},
                                                     {200, 0}})
            point(value.first, value.second);
        ring_coordinates.push_back(region_coordinates.size() / 4);

        const double points[][2] = {
            {20, 50}, {150, 50}, {0, 50}, {0, 0}, {50, 50},
            {40, 50}, {210, 10}, {220, 10},
            {20, std::nextafter(50.0,
                                std::numeric_limits<double>::infinity())}};
        for (uint64_t i = 0; i < point_count; ++i) {
            point_coordinates[4 * i] = points[i][0];
            point_coordinates[4 * i + 1] = points[i][1];
        }
    }

    cugeo_geometry_cuda_geometry_desc regions() const {
        auto out = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
        out.kind = CUGEO_GEOMETRY_CUDA_REGION;
        out.rows = 1;
        out.parts = 2;
        out.rings = 3;
        out.vertices = region_coordinates.size() / 4;
        out.coordinate_stride_bytes = 4 * sizeof(double);
        out.coordinates = region_coordinates.data();
        out.coordinates_bytes = region_coordinates.size() * sizeof(double);
        out.states = region_states.data();
        out.states_bytes = region_states.size();
        out.dimensions = region_dimensions.data();
        out.dimensions_bytes = region_dimensions.size();
        out.families = region_families.data();
        out.families_bytes = region_families.size();
        out.row_parts = row_parts.data();
        out.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
        out.part_rings = part_rings.data();
        out.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
        out.ring_coordinates = ring_coordinates.data();
        out.ring_coordinates_bytes = ring_coordinates.size() * sizeof(uint64_t);
        out.identity.hi = out.identity.assurance_hi = 71;
        out.identity.assurance = 1;
        out.identity.srid = 4326;
        return out;
    }

    cugeo_geometry_cuda_geometry_desc points() const {
        auto out = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
        out.kind = CUGEO_GEOMETRY_CUDA_POINT;
        out.rows = out.vertices = point_count;
        out.coordinate_stride_bytes = 4 * sizeof(double);
        out.coordinates = point_coordinates.data();
        out.coordinates_bytes = point_coordinates.size() * sizeof(double);
        out.states = point_states.data();
        out.states_bytes = point_states.size();
        out.dimensions = point_dimensions.data();
        out.dimensions_bytes = point_dimensions.size();
        out.identity.hi = out.identity.assurance_hi = 72;
        out.identity.assurance = 1;
        out.identity.srid = 4326;
        return out;
    }

    cugeo_geometry_cuda_group_keys grouping() const {
        auto out = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
        out.rows = 1;
        out.values = keys.data();
        out.validity = key_validity.data();
        out.version_hi = 5;
        out.version_lo = 9;
        return out;
    }
};

cugeo_geometry_cuda_prepared_request request_for(const index& prepared, uint32_t operation,
                                   uint32_t order = CUGEO_GEOMETRY_CUDA_POINT_REGION) {
    const auto metadata = cugeo::geometry::cuda::info(prepared);
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = operation;
    request.operand_order = order;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    request.left_count = order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? point_count : 1;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
    return request;
}

std::vector<Pair> expected_pairs(uint32_t operation, uint32_t order) {
    if (operation == CUGEO_GEOMETRY_CUDA_TOUCHES) {
        std::vector<Pair> result;
        for (const auto point : {uint64_t(2), uint64_t(3), uint64_t(5), uint64_t(7)})
            result.emplace_back(order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? point : 0,
                                order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? 0 : point);
        return result;
    }
    const std::vector<uint64_t> covered{0, 2, 3, 5, 6, 7, 8};
    const std::vector<uint64_t> inside{0, 6, 8};
    const bool region_left = order == CUGEO_GEOMETRY_CUDA_REGION_POINT;
    const bool admits_covered = operation == CUGEO_GEOMETRY_CUDA_INTERSECTS ||
        (operation == CUGEO_GEOMETRY_CUDA_COVERS && region_left) ||
        (operation == CUGEO_GEOMETRY_CUDA_COVERED_BY && !region_left);
    const bool admits_inside =
        (operation == CUGEO_GEOMETRY_CUDA_CONTAINS && region_left) ||
        (operation == CUGEO_GEOMETRY_CUDA_WITHIN && !region_left);
    const auto& rows = admits_covered ? covered : inside;
    if (!admits_covered && !admits_inside) return {};
    std::vector<Pair> result;
    for (const auto point : rows)
        result.emplace_back(region_left ? 0 : point, region_left ? point : 0);
    return result;
}

std::vector<Pair> drain(pair_cursor& cursor, cugeo_geometry_cuda_stats* totals) {
    std::vector<Pair> pairs;
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    while (cugeo::geometry::cuda::info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
        cugeo_geometry_cuda_result* raw = nullptr;
        auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_pair_cursor_next(cursor.get(), 8, &raw, &stats,
                                                    &diagnostic),
                            diagnostic);
        result batch(raw);
        const auto count = cugeo::geometry::cuda::info(batch).length;
        std::vector<uint64_t> left(count), right(count);
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_pairs_host(
                                batch.get(), left.data(), right.data(), count,
                                &diagnostic),
                            diagnostic);
        for (uint64_t i = 0; i < count; ++i) pairs.emplace_back(left[i], right[i]);
        totals->edge_visits += stats.edge_visits;
        totals->edge_skips += stats.edge_skips;
        totals->candidate_pairs += stats.candidate_pairs;
        totals->refinement_pairs += stats.refinement_pairs;
        totals->point_region_path = stats.point_region_path;
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

void expect_directory_path(const index& prepared, const cugeo_geometry_cuda_stats& prepare,
                           const cugeo_geometry_cuda_stats& execution) {
    const auto metadata = cugeo::geometry::cuda::info(prepared);
    expect(metadata.point_region_path.branch ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_PART_Y_DIRECTORY,
           "million-vertex preparation did not publish a part Y-bin directory");
    expect(metadata.point_region_path.fallback_reason ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE,
           "published part Y-bin directory reported a fallback");
    expect(prepare.point_region_path.branch == metadata.point_region_path.branch,
           "preparation path receipt disagrees with index metadata");
    expect(execution.point_region_path.branch == metadata.point_region_path.branch,
           "cursor path receipt disagrees with index metadata");
    expect(execution.edge_visits > 0 && execution.edge_skips > 0,
           "directory cursor did not publish edge visit/skip telemetry");
}

void exercise_directory_reduction(const context& c, const geometry& points,
                                  const index& prepared) {
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    CUcontext native = nullptr;
    int32_t device = -1;
    cugeo::geometry::cuda::check(
        cugeo_geometry_cuda_context_cuda_identity(c.get(), &native, &device, &diagnostic),
        diagnostic);
    expect(cuCtxSetCurrent(native) == CUDA_SUCCESS,
           "could not select reducer CUDA context");
    CUstream producer = nullptr;
    expect(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
           "could not create reducer producer stream");

    auto accumulator =
        cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    accumulator.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    accumulator.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    auto request =
        cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    request.spatial = request_for(prepared, CUGEO_GEOMETRY_CUDA_INTERSECTS);
    request.spatial.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    request.expected_point_identity = cugeo::geometry::cuda::info(c, points).identity;
    request.accumulators = &accumulator;
    request.accumulator_count = 1;
    request.accumulators_bytes = sizeof(accumulator);
    request.cuda_context = native;
    request.producer_stream = producer;
    request.device_ordinal = device;
    auto telemetry =
        cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    cugeo_geometry_cuda_result* raw = nullptr;
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                            c.get(), points.get(), prepared.get(), &request,
                            &raw, &telemetry, &stats, &diagnostic),
                        diagnostic);
    result reduced(raw);
    uint64_t region_row = UINT64_MAX, valid_count = UINT64_MAX;
    int64_t value = -1;
    uint8_t validity = 0;
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
                            reduced.get(), &region_row, &value, &valid_count,
                            &validity, 1, 1, &diagnostic),
                        diagnostic);
    expect(region_row == 0 && value == 7 && valid_count == 7 && validity == 1,
           "directory reduction differs from exact pair bag");
    expect(telemetry.branch ==
                   CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_PART_Y_DIRECTORY &&
               telemetry.fallback_reason ==
                   CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE &&
               telemetry.edge_visits > 0 && telemetry.edge_skips > 0 &&
               telemetry.exact_match_pairs == 7 &&
               telemetry.aggregate_updates == 7,
           "directory reduction telemetry did not prove specialized traversal");
    // Dense topology reduction admits the adaptive tile: the configured
    // four-row tile widens to the complete nine-row Point domain, and the
    // warp-uniform directory kernel must still run it to completion.
    const auto point_tiles = uint64_t{1};
    expect(telemetry.admitted_point_tile_rows == point_count &&
               telemetry.adaptive_state_logical_bytes != 0 &&
               telemetry.point_tiles == point_tiles &&
               telemetry.completed_point_rows == point_count &&
               telemetry.kernel_launches >= 2 + point_tiles * 2 &&
               telemetry.scalar_reads >= point_tiles + 1,
           "directory reduction did not prove bounded continuation scheduling");
    expect(stats.point_region_path.branch == telemetry.branch,
           "directory reduction stats disagree with telemetry");
    expect(cuStreamDestroy(producer) == CUDA_SUCCESS,
           "could not destroy reducer producer stream");
}

void exercise_directory(const context& c, const geometry& points,
                        const geometry& regions, const Fixture& fixture) {
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_index* raw = nullptr;
    auto prepare_stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto keys = fixture.grouping();
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_index_prepare(c.get(), regions.get(),
                                            &keys, &raw,
                                            &prepare_stats, &diagnostic),
                        diagnostic);
    index prepared(raw);

    for (const uint32_t operation : {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN,
                                     CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES})
        for (const uint32_t order : {CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_REGION_POINT}) {
            auto cursor = cugeo::geometry::cuda::create_cursor(
                c, points, prepared, request_for(prepared, operation, order));
            auto execution = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
            expect(drain(cursor, &execution) == expected_pairs(operation, order),
                   "public directory predicate/orientation result differs");
            expect_directory_path(prepared, prepare_stats, execution);
        }
    exercise_directory_reduction(c, points, prepared);
    const auto metadata = cugeo::geometry::cuda::info(prepared);
    expect(metadata.preparation_count == 1 && metadata.reuse_count >= 10,
           "directory index did not record public cursor reuse");
    prepared.reset();
}

void constrained_fallback(const Fixture& fixture) {
    auto options = sample_options();
    // The 32-MiB public XY/Z/M upload plus the ordinary prepared index fit, but
    // no directory build peak is admitted. Exact fixed edge ranges remain the
    // declared fallback instead of rejecting preparation.
    options.owned_device_bytes = UINT64_C(56) << 20;
    options.host_output_bytes = UINT64_C(16) << 20;
    options.point_tile = 4;
    auto c = cugeo::geometry::cuda::create_context(options);
    auto regions = cugeo::geometry::cuda::upload(c, fixture.regions());
    auto points = cugeo::geometry::cuda::upload(c, fixture.points());
    auto prepared = cugeo::geometry::cuda::prepare(c, regions, fixture.grouping());
    const auto metadata = cugeo::geometry::cuda::info(prepared);
    expect(metadata.point_region_path.branch ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_EDGE_RANGES,
           "constrained directory build did not retain fixed 32-edge fallback");
    expect(metadata.point_region_path.fallback_reason ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_PART_Y_DIRECTORY_DECLINED,
           "constrained directory build did not report directory decline");
    for (const uint32_t operation : {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN,
                                     CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES})
        for (const uint32_t order : {CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_REGION_POINT}) {
            auto cursor = cugeo::geometry::cuda::create_cursor(
                c, points, prepared, request_for(prepared, operation, order));
            auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
            expect(drain(cursor, &stats) == expected_pairs(operation, order),
                   "fixed fallback changed public topology results");
            expect(stats.point_region_path.branch ==
                       metadata.point_region_path.branch &&
                       stats.point_region_path.fallback_reason ==
                           metadata.point_region_path.fallback_reason,
                   "fixed fallback cursor receipt differs from prepared metadata");
            expect(stats.edge_visits > 0 && stats.edge_skips > 0,
                   "declined directory did not execute fixed edge-range traversal");
        }
}
}  // namespace

int main() {
    try {
        Fixture fixture;
        {
            auto options = sample_options();
            options.owned_device_bytes = UINT64_C(2) << 30;
            options.host_output_bytes = UINT64_C(16) << 20;
            options.point_tile = 4;
            auto c = cugeo::geometry::cuda::create_context(options);
            auto regions = cugeo::geometry::cuda::upload(c, fixture.regions());
            auto points = cugeo::geometry::cuda::upload(c, fixture.points());
            exercise_directory(c, points, regions, fixture);
            // Immediate re-preparation after index release covers retention
            // drain/retry through the same public context and source geometry.
            exercise_directory(c, points, regions, fixture);
        }
        constrained_fallback(fixture);
        std::cout << "public million-vertex part-Y directory, exact predicates, "
                     "reuse/retirement, and constrained fixed-range fallback pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
