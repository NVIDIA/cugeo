// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_reduction_fixture.hpp"

namespace point_region_reduction_fixture {

// Topology fixture with a holed polygon, a two-part MultiPolygon, an exact
// duplicate physical region, NULL/EMPTY regions, and points placed on outer
// boundaries, hole boundaries, shared vertices, and inside the hole. Every
// coordinate is a small integer so boundary classification is exact.
struct TopologyFixture {
    static constexpr uint64_t point_count = 13;
    static constexpr uint64_t region_count = 6;
    static constexpr uint64_t ring_count = 7;
    static constexpr uint64_t part_count = 5;
    static constexpr uint64_t vertex_count = ring_count * 5;

    std::array<double, point_count * 4> point_xy{};
    std::array<double, vertex_count * 4> region_xy{};
    std::array<uint8_t, point_count> point_states{};
    std::array<uint8_t, point_count> point_dimensions{};
    std::array<uint8_t, region_count> region_states{};
    std::array<uint8_t, region_count> region_dimensions{};
    std::array<uint8_t, region_count> region_families{};
    // r0 holed square, r1 two-part MultiPolygon, r2 duplicate of r0,
    // r3 NULL, r4 EMPTY, r5 square sharing r0's (4,4) corner.
    std::array<uint64_t, region_count + 1> row_parts{0, 1, 3, 4, 4, 4, 5};
    std::array<uint64_t, part_count + 1> part_rings{0, 2, 3, 4, 6, 7};
    std::array<uint64_t, ring_count + 1> ring_coordinates{};
    std::array<int64_t, region_count> keys{7, 8, 7, 9, 10, 11};
    std::array<uint8_t, region_count> key_validity{1, 1, 1, 1, 1, 1};
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();

    TopologyFixture() {
        point_xy.fill(std::numeric_limits<double>::quiet_NaN());
        region_xy.fill(std::numeric_limits<double>::quiet_NaN());
        const double coordinates[point_count][2] = {
            {.5, .5},  // 0 interior r0/r2
            {2, 2},    // 1 inside the hole
            {1, 2},    // 2 on the hole boundary
            {0, 2},    // 3 on the outer boundary
            {4, 4},    // 4 shared vertex of r0/r2/r5
            {11, 11},  // 5 interior of r1 first part
            {21, 21},  // 6 interior of r1 second part
            {12, 11},  // 7 on r1 first-part boundary
            {15, 15},  // 8 between r1 parts
            {0, 0},    // 9 NULL
            {0, 0},    // 10 EMPTY
            {5, 5},    // 11 interior r5
            {1, 1}};   // 12 hole vertex
        for (uint64_t row = 0; row < point_count; ++row) {
            point_xy[4 * row] = coordinates[row][0];
            point_xy[4 * row + 1] = coordinates[row][1];
            point_states[row] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
        }
        point_states[9] = CUGEO_GEOMETRY_CUDA_NULL;
        point_states[10] = CUGEO_GEOMETRY_CUDA_EMPTY;
        point_xy[36] = point_xy[37] = point_xy[40] = point_xy[41] =
            std::numeric_limits<double>::quiet_NaN();

        const double squares[ring_count][2] = {
            {0, 4}, {1, 3}, {10, 12}, {20, 22}, {0, 4}, {1, 3}, {4, 6}};
        for (uint64_t ring = 0; ring < ring_count; ++ring) {
            const auto low = squares[ring][0];
            const auto high = squares[ring][1];
            const double vertices[10] = {low,  low,  high, low,  high,
                                         high, low,  high, low,  low};
            for (uint64_t vertex = 0; vertex < 5; ++vertex) {
                region_xy[20 * ring + 4 * vertex] = vertices[2 * vertex];
                region_xy[20 * ring + 4 * vertex + 1] = vertices[2 * vertex + 1];
            }
            ring_coordinates[ring + 1] = (ring + 1) * 5;
        }
        region_states = {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                         CUGEO_GEOMETRY_CUDA_NULL,     CUGEO_GEOMETRY_CUDA_EMPTY,    CUGEO_GEOMETRY_CUDA_NONEMPTY};
        region_families = {3, 6, 3, 3, 3, 3};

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
        regions.parts = part_count;
        regions.rings = ring_count;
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
        regions.identity = {3201, 3202, 3201, 3202, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }

    cugeo_geometry_cuda_group_keys grouping() {
        auto out = descriptor<cugeo_geometry_cuda_group_keys>();
        out.rows = region_count;
        out.values = keys.data();
        out.validity = key_validity.data();
        out.version_hi = 3301;
        out.version_lo = 3302;
        return out;
    }

    // Hand oracle: Within excludes both outer and hole boundaries; Intersects
    // includes them. Region rows are physical, so the duplicate r2 repeats r0.
    static std::vector<Pair> expected(uint32_t operation) {
        const std::vector<Pair> within = {
            {0, 0}, {0, 2}, {5, 1}, {6, 1}, {11, 5}};
        const std::vector<Pair> intersects = {
            {0, 0}, {0, 2}, {2, 0}, {2, 2}, {3, 0}, {3, 2},
            {4, 0}, {4, 2}, {4, 5}, {5, 1}, {6, 1}, {7, 1},
            {11, 5}, {12, 0}, {12, 2}};
        return operation == CUGEO_GEOMETRY_CUDA_WITHIN ? within : intersects;
    }
};

// Within/Intersects dense reduction versus the independent pair cursor and a
// hand oracle over holes, multipart, boundaries, duplicate/NULL/EMPTY regions,
// NULL/EMPTY points, and per-accumulator NULL arguments. The adaptive tile is
// active (configured tile three, widened to the complete Point domain).
void topology_boundary_holes_multipart() {
    TopologyFixture fixture;
    CUDA(cudaSetDevice(0));
    cudaStream_t producer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    auto owner = create_context(options());
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);
    auto prepared = prepare(owner, regions, fixture.grouping());
    const auto index_metadata = info(prepared);

    constexpr uint64_t points_n = TopologyFixture::point_count;
    constexpr uint64_t regions_n = TopologyFixture::region_count;
    std::array<int64_t, points_n> values{};
    std::array<uint8_t, points_n> value_valid{};
    for (uint64_t row = 0; row < points_n; ++row) {
        values[row] = int64_t(row + 1) * (row % 2 ? -1000 : 1000);
        value_valid[row] = row != 4 && row != 5;
    }
    // Arrow bitmap at bit offset five: every row valid except point 7.
    std::array<uint8_t, 3> count_bitmap{};
    for (uint64_t row = 0; row < points_n; ++row)
        if (row != 7)
            count_bitmap[(row + 5) / 8] |= uint8_t(1u << ((row + 5) % 8));
    Device device_values(sizeof(values));
    Device device_value_valid(sizeof(value_valid));
    Device device_bitmap(sizeof(count_bitmap));
    CUDA(cudaMemcpyAsync(device_values.pointer, values.data(), sizeof(values),
                         cudaMemcpyHostToDevice, producer));
    CUDA(cudaMemcpyAsync(device_value_valid.pointer, value_valid.data(),
                         sizeof(value_valid), cudaMemcpyHostToDevice,
                         producer));
    CUDA(cudaMemcpyAsync(device_bitmap.pointer, count_bitmap.data(),
                         sizeof(count_bitmap), cudaMemcpyHostToDevice,
                         producer));

    std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3> specs;
    for (auto& spec : specs)
        spec = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    specs[0].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    specs[0].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    specs[1].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64;
    specs[1].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;
    specs[1].values = static_cast<const int64_t*>(device_values.pointer);
    specs[1].values_bytes = sizeof(values);
    specs[1].validity = static_cast<const uint8_t*>(device_value_valid.pointer);
    specs[1].validity_bytes = sizeof(value_valid);
    specs[2].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    specs[2].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
    specs[2].validity = static_cast<const uint8_t*>(device_bitmap.pointer);
    specs[2].validity_bytes = sizeof(count_bitmap);
    specs[2].validity_bit_offset = 5;

    for (const auto operation : {CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_INTERSECTS}) {
        auto spatial = descriptor<cugeo_geometry_cuda_prepared_request>();
        spatial.operation = operation;
        spatial.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
        spatial.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
        spatial.left_count = points_n;
        spatial.expected_region_identity = index_metadata.region_identity;
        spatial.expected_key_version_hi = index_metadata.key_version_hi;
        spatial.expected_key_version_lo = index_metadata.key_version_lo;

        auto oracle = TopologyFixture::expected(operation);
        std::sort(oracle.begin(), oracle.end());
        auto cursor_spatial = spatial;
        cursor_spatial.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
        const auto pairs = pair_bag(owner, points, prepared, cursor_spatial);
        EXPECT(pairs == oracle);

        auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
        request.spatial = spatial;
        request.expected_point_identity = info(owner, points).identity;
        request.accumulators = specs.data();
        request.accumulator_count = specs.size();
        request.accumulators_bytes = sizeof(specs);
        request.producer_stream = reinterpret_cast<CUstream>(producer);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_context_cuda_identity(owner.get(), &request.cuda_context,
                                          &request.device_ordinal,
                                          &diagnostic),
              diagnostic);
        auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                  owner.get(), points.get(), prepared.get(), &request, &raw,
                  &telemetry, nullptr, &diagnostic),
              diagnostic);
        result output(raw);
        EXPECT(telemetry.exact_match_pairs == oracle.size());
        EXPECT(telemetry.completed_point_rows == points_n);
        // Topology admits the dense adaptive tile: the configured
        // three-row tile widens to the complete thirteen-row Point domain.
        EXPECT(telemetry.admitted_point_tile_rows == points_n &&
               telemetry.point_tiles == 1 &&
               telemetry.adaptive_state_logical_bytes != 0);
        EXPECT(telemetry.continuation_launches >=
               telemetry.progress_scalar_reads);

        std::vector<uint64_t> rows(regions_n);
        std::vector<int64_t> out_values(3 * regions_n);
        std::vector<uint64_t> out_counts(3 * regions_n);
        std::vector<uint8_t> out_validity(3 * regions_n);
        check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
                  output.get(), rows.data(), out_values.data(),
                  out_counts.data(), out_validity.data(), 3, regions_n,
                  &diagnostic),
              diagnostic);
        std::vector<int64_t> want_values(3 * regions_n, 0);
        std::vector<uint64_t> want_counts(3 * regions_n, 0);
        for (const auto& [point, region] : oracle) {
            ++want_counts[region];
            if (value_valid[point]) {
                ++want_counts[regions_n + region];
                want_values[regions_n + region] += values[point];
            }
            if (point != 7) ++want_counts[2 * regions_n + region];
        }
        for (uint64_t region = 0; region < regions_n; ++region) {
            EXPECT(rows[region] == region);
            for (const uint64_t slot : {uint64_t{0}, uint64_t{2}}) {
                const auto cell = slot * regions_n + region;
                EXPECT(out_values[cell] == int64_t(want_counts[cell]) &&
                       out_counts[cell] == want_counts[cell] &&
                       out_validity[cell] == 1);
            }
            const auto cell = regions_n + region;
            EXPECT(out_values[cell] == want_values[cell] &&
                   out_counts[cell] == want_counts[cell] &&
                   out_validity[cell] == (want_counts[cell] != 0));
        }
        // Duplicate physical regions are reduced independently (bag
        // multiplicity), and NULL/EMPTY regions stay present with zero state.
        EXPECT(out_counts[0] == out_counts[2] && out_counts[0] != 0 &&
               out_counts[3] == 0 && out_counts[4] == 0);
    }
    CUDA(cudaStreamDestroy(producer));
}

// One comb Polygon: a zigzag floor through y = -1 and y = 1 at every
// integer x in [0, 2 * teeth], closed through (2 * teeth, 10) and (0, 10).
// Points sit at the middle of teeth, a quarter above (inside) or below
// (outside) the floor, so every Point's Y band crosses every tooth block and
// its group must scan the whole floor. All coordinates are small binary
// fractions, so the rounded evaluator is exact and the answer is analytic.
struct CombFixture {
    uint64_t teeth, point_count;
    std::vector<double> point_xy, region_xy;
    std::vector<uint8_t> point_states, point_dimensions;
    std::array<uint8_t, 1> region_states{CUGEO_GEOMETRY_CUDA_NONEMPTY};
    std::array<uint8_t, 1> region_dimensions{};
    std::array<uint8_t, 1> region_families{3};
    std::array<uint64_t, 2> row_parts{0, 1};
    std::array<uint64_t, 2> part_rings{0, 1};
    std::array<uint64_t, 2> ring_coordinates{};
    std::array<int64_t, 1> keys{9};
    std::array<uint8_t, 1> key_validity{1};
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    uint64_t inside = 0;

    CombFixture(uint64_t tooth_count, uint64_t points_count)
        : teeth(tooth_count),
          point_count(points_count),
          point_xy(points_count * 4, 0.),
          point_states(points_count, CUGEO_GEOMETRY_CUDA_NONEMPTY),
          point_dimensions(points_count) {
        const auto width = 2 * teeth;
        const auto add = [&](double x, double y) {
            region_xy.insert(region_xy.end(), {x, y, 0., 0.});
        };
        for (uint64_t x = 0; x <= width; ++x) add(double(x), x % 2 ? 1. : -1.);
        add(double(width), 10.);
        add(0., 10.);
        add(0., -1.);
        ring_coordinates[1] = region_xy.size() / 4;
        for (uint64_t point = 0; point < point_count; ++point) {
            const auto tooth = point * (width - 1) / point_count;
            const bool above = point % 3 != 0;
            point_xy[4 * point] = double(tooth) + 0.5;
            point_xy[4 * point + 1] = above ? 0.25 : -0.25;
            inside += above;
        }

        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = point_count;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {1401, 1402, 1401, 1402, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                           4326};

        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = regions.parts = regions.rings = 1;
        regions.vertices = region_xy.size() / 4;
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
        regions.row_parts_bytes = sizeof(row_parts);
        regions.part_rings = part_rings.data();
        regions.part_rings_bytes = sizeof(part_rings);
        regions.ring_coordinates = ring_coordinates.data();
        regions.ring_coordinates_bytes = sizeof(ring_coordinates);
        regions.identity = {1501, 1502, 1501, 1502, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                            4326};
    }

    cugeo_geometry_cuda_group_keys grouping() {
        auto out = descriptor<cugeo_geometry_cuda_group_keys>();
        out.rows = 1;
        out.values = keys.data();
        out.validity = key_validity.data();
        out.version_hi = 1601;
        out.version_lo = 1602;
        return out;
    }
};

// Warp groups resume mid-ring: with a 64-unit quantum every group needs
// dozens of launches over the comb floor, and the result must still equal
// the analytic answer and the per-Point pair cursor's bag.
void group_mid_ring_continuation() {
    CombFixture fixture(16384, 4096);
    CUDA(cudaSetDevice(0));
    cudaStream_t producer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    auto local_options = options();
    local_options.work_per_launch = 1;
    auto owner = create_context(local_options);
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);
    auto prepared = prepare(owner, regions, fixture.grouping());
    auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3> specs =
        {count, count, count};
    for (const auto operation : {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_WITHIN}) {
        auto request = reduction_request(owner, points, prepared, specs,
                                         producer, 0, fixture.point_count);
        request.accumulator_count = 1;
        request.accumulators_bytes = sizeof(count);
        request.spatial.operation = operation;
        const auto pairs = pair_bag(owner, points, prepared, request.spatial,
                                    1024);
        EXPECT(pairs.size() == fixture.inside);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                  owner.get(), points.get(), prepared.get(), &request, &raw,
                  &telemetry, nullptr, &diagnostic),
              diagnostic);
        result output(raw);
        uint64_t row = UINT64_MAX, valid_count = UINT64_MAX;
        int64_t value = -1;
        uint8_t validity = 0;
        check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
                  output.get(), &row, &value, &valid_count, &validity, 1, 1,
                  &diagnostic),
              diagnostic);
        EXPECT(row == 0 && value == int64_t(fixture.inside) &&
               valid_count == fixture.inside && validity == 1);
        EXPECT(telemetry.candidate_pairs == fixture.point_count &&
               telemetry.refinement_pairs == fixture.point_count &&
               telemetry.exact_match_pairs == fixture.inside &&
               telemetry.completed_point_rows == fixture.point_count &&
               telemetry.continuation_launches > 16 &&
               telemetry.progress_scalar_reads > 2);
    }
    CUDA(cudaStreamDestroy(producer));
}

}  // namespace point_region_reduction_fixture
