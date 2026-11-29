// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_reduction_fixture.hpp"
#include "row_ordinal_index.hpp"

namespace point_region_reduction_fixture {

struct MortonFixture {
    static constexpr uint64_t point_count = 7;
    // The retained four-array Morton overlay is deliberately larger than one
    // current 2 MiB VMM page. This keeps rounded overlay admission distinct
    // from the two-page optional proximity-flags admission in capacity tests.
    static constexpr uint64_t region_count = 65536;
    static constexpr uint64_t vertices_per_region = 5;

    std::vector<double> point_xy;
    std::vector<double> region_xy;
    std::vector<uint8_t> point_states;
    std::vector<uint8_t> point_dimensions;
    std::vector<uint8_t> region_states;
    std::vector<uint8_t> region_dimensions;
    std::vector<uint8_t> region_families;
    std::vector<uint64_t> row_parts;
    std::vector<uint64_t> part_rings;
    std::vector<uint64_t> ring_coordinates;
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();

    MortonFixture()
        : point_xy(point_count * 4,
                   std::numeric_limits<double>::quiet_NaN()),
          region_xy(region_count * vertices_per_region * 4,
                    std::numeric_limits<double>::quiet_NaN()),
          point_states(point_count, CUGEO_GEOMETRY_CUDA_NONEMPTY),
          point_dimensions(point_count),
          region_states(region_count, CUGEO_GEOMETRY_CUDA_NONEMPTY),
          region_dimensions(region_count),
          region_families(region_count, 3),
          row_parts(region_count + 1),
          part_rings(region_count + 1),
          ring_coordinates(region_count + 1) {
        const double point_coordinates[5][2] = {
            {0.5, 0.5}, {0., 0.}, {20., 20.}, {500.9, 500.9},
            {40951., 40951.}};
        for (uint64_t row = 0; row < 5; ++row) {
            point_xy[4 * row] = point_coordinates[row][0];
            point_xy[4 * row + 1] = point_coordinates[row][1];
        }
        point_states[5] = CUGEO_GEOMETRY_CUDA_NULL;
        point_states[6] = CUGEO_GEOMETRY_CUDA_EMPTY;

        for (uint64_t row = 0; row < region_count; ++row) {
            const auto source = row == 1 ? uint64_t{0} : row;
            const double low = 10. * double(source);
            const double high = low + 2.;
            const double ring[10] = {low, low, high, low, high,
                                     high, low, high, low, low};
            for (uint64_t vertex = 0; vertex < vertices_per_region; ++vertex) {
                const auto output = row * vertices_per_region + vertex;
                region_xy[4 * output] = ring[2 * vertex];
                region_xy[4 * output + 1] = ring[2 * vertex + 1];
            }
            row_parts[row] = row;
            part_rings[row] = row;
            ring_coordinates[row] = row * vertices_per_region;
        }
        row_parts[region_count] = region_count;
        part_rings[region_count] = region_count;
        ring_coordinates[region_count] =
            region_count * vertices_per_region;

        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = point_count;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {2101, 2102, 2101, 2102, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                           4326};

        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = regions.parts = regions.rings = region_count;
        regions.vertices = region_count * vertices_per_region;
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
        regions.identity = {2201, 2202, 2201, 2202,
                            CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }

};

void group_reducer_and_pair_cursor_differential() {
    MortonFixture fixture;
    CUDA(cudaSetDevice(0));
    cudaStream_t producer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    auto morton_options = options();
    morton_options.output_rows = MortonFixture::region_count;
    morton_options.host_output_bytes = 4ull << 20;
    auto owner = create_context(morton_options);
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto index_metadata = info(prepared);

    auto spatial = descriptor<cugeo_geometry_cuda_prepared_request>();
    spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    spatial.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    spatial.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    spatial.left_count = MortonFixture::point_count;
    spatial.expected_region_identity = index_metadata.region_identity;
    spatial.expected_key_version_hi = index_metadata.key_version_hi;
    spatial.expected_key_version_lo = index_metadata.key_version_lo;
    spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    spatial.radius.scalar_validity = 1;
    spatial.radius.scalar_value = 0.0;
    spatial.radius.count = 1;

    auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    request.spatial = spatial;
    request.expected_point_identity = info(owner, points).identity;
    request.accumulators = &count;
    request.accumulator_count = 1;
    request.accumulators_bytes = sizeof(count);
    request.producer_stream = reinterpret_cast<CUstream>(producer);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_context_cuda_identity(owner.get(), &request.cuda_context,
                                      &request.device_ordinal, &diagnostic),
          diagnostic);

    auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    cugeo_geometry_cuda_result* raw = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &request, &raw,
              &telemetry, &stats, &diagnostic),
          diagnostic);
    result output(raw);

    std::vector<uint64_t> rows(MortonFixture::region_count);
    std::vector<int64_t> values(MortonFixture::region_count);
    std::vector<uint64_t> valid_counts(MortonFixture::region_count);
    std::vector<uint8_t> validity(MortonFixture::region_count);
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              output.get(), rows.data(), values.data(), valid_counts.data(),
              validity.data(), 1, rows.size(), &diagnostic),
          diagnostic);

    // Dense reduction and the pair cursor both walk Point groups over the
    // retained proximity flags. Both feed the same exact evaluator and
    // neither publishes an internal candidate relation.
    spatial.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    const auto pairs = pair_bag(owner, points, prepared, spatial);
    std::vector<int64_t> expected(MortonFixture::region_count);
    for (const auto& [point, region] : pairs) {
        (void)point;
        ++expected[region];
    }
    for (uint64_t region = 0; region < MortonFixture::region_count; ++region) {
        EXPECT(rows[region] == region);
        EXPECT(values[region] == expected[region]);
        EXPECT(valid_counts[region] == uint64_t(expected[region]));
        EXPECT(validity[region] == 1);
    }
    EXPECT(expected[0] == 2 && expected[1] == 2 && expected[2] == 1 &&
           expected[50] == 1 && expected[4095] == 1);
    EXPECT(telemetry.branch ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS &&
           telemetry.fallback_reason == CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE &&
           stats.point_region_path.branch == telemetry.branch &&
           telemetry.edge_visits == 0 && telemetry.edge_skips == 0 &&
           telemetry.candidate_pairs < 20 &&
           telemetry.exact_match_pairs == pairs.size());

    // A broad range: every leaf is a candidate of every group, with
    // identical reducer/cursor bag semantics.
    request.spatial.radius.scalar_value = 100000.;
    telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    stats = descriptor<cugeo_geometry_cuda_stats>();
    raw = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &request, &raw,
              &telemetry, &stats, &diagnostic),
          diagnostic);
    result broad_output(raw);
    std::fill(values.begin(), values.end(), -1);
    std::fill(valid_counts.begin(), valid_counts.end(), UINT64_MAX);
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              broad_output.get(), rows.data(), values.data(),
              valid_counts.data(), validity.data(), 1, rows.size(),
              &diagnostic),
          diagnostic);
    spatial.radius.scalar_value = 100000.;
    const auto broad_pairs =
        pair_bag(owner, points, prepared, spatial, 8192);
    std::fill(expected.begin(), expected.end(), 0);
    for (const auto& [point, region] : broad_pairs) {
        (void)point;
        ++expected[region];
    }
    EXPECT(values == expected && telemetry.edge_visits == 0 &&
           telemetry.edge_skips == 0 &&
           telemetry.exact_match_pairs == broad_pairs.size() &&
           telemetry.branch ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
    CUDA(cudaStreamDestroy(producer));
}

void morton_cursor_strategy_snapshot() {
    MortonFixture fixture;
    CUDA(cudaSetDevice(0));
    auto local_options = options();
    local_options.output_rows = MortonFixture::region_count;
    local_options.host_output_bytes = 4ull << 20;
    auto owner = create_context(local_options);
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto metadata = info(prepared);

    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    request.left_count = 1;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
    request.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    request.radius.scalar_validity = 1;
    request.radius.scalar_value = double(FLT_MAX);
    request.radius.count = 1;

    // This cursor deliberately starts without optional metadata.  Capacity
    // one leaves its exact match pending because the next match cannot claim
    // an output slot.
    auto old_cursor = create_cursor(owner, points, prepared, request);
    EXPECT(telemetry(old_cursor).branch ==
           CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC);
    std::vector<Pair> pairs;
    auto first = next(old_cursor, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::array<uint64_t, 1> left{}, right{};
    EXPECT(info(first).length == 1 &&
           info(old_cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
    check(cugeo_geometry_cuda_result_copy_pairs_host(first.get(), left.data(), right.data(),
                                       1, &diagnostic),
          diagnostic);
    pairs.emplace_back(left[0], right[0]);

    // A later serialized cursor publishes the optional proximity flags and
    // Morton overlay, and walks its lone Point as a Point group (api.h,
    // cugeo_geometry_cuda_point_region_branch). The old cursor must retain its original
    // BVH view and branch while resuming the pending match; it must not
    // reinterpret state.node as a sorted slot.
    auto indexed_request = request;
    indexed_request.radius.scalar_value = 0.;
    auto indexed_cursor =
        create_cursor(owner, points, prepared, indexed_request);
    EXPECT(telemetry(indexed_cursor).branch ==
           CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);

    while (info(old_cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
        auto page = next(old_cursor, 8192);
        const auto length = info(page).length;
        std::vector<uint64_t> page_left(length), page_right(length);
        check(cugeo_geometry_cuda_result_copy_pairs_host(page.get(), page_left.data(),
                                           page_right.data(), length,
                                           &diagnostic),
              diagnostic);
        for (uint64_t row = 0; row < length; ++row)
            pairs.emplace_back(page_left[row], page_right[row]);
        EXPECT(telemetry(old_cursor).branch ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC);
    }
    std::sort(pairs.begin(), pairs.end());
    EXPECT(pairs.size() == MortonFixture::region_count);
    for (uint64_t region = 0; region < MortonFixture::region_count; ++region)
        EXPECT(pairs[region] == Pair(0, region));
}

void morton_capacity_decline_retries() {
    MortonFixture fixture;
    CUDA(cudaSetDevice(0));
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    properties.location.id = 0;
    size_t granularity = 0;
    EXPECT(cuMemGetAllocationGranularity(&granularity, &properties,
                                       CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS &&
           granularity != 0);

    const auto make_request = [](const index& prepared, double radius) {
        auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
        request.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
        request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
        request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
        request.left_count = MortonFixture::point_count;
        const auto index_metadata = info(prepared);
        request.expected_region_identity = index_metadata.region_identity;
        request.expected_key_version_hi = index_metadata.key_version_hi;
        request.expected_key_version_lo = index_metadata.key_version_lo;
        request.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
        request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
        request.radius.scalar_validity = 1;
        request.radius.scalar_value = radius;
        request.radius.count = 1;
        return request;
    };
    const auto open = [](const context& owner, const geometry& points,
                         const index& prepared,
                         const cugeo_geometry_cuda_prepared_request& request,
                         cugeo_geometry_cuda_stats* stats) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_pair_cursor* out = nullptr;
        check(cugeo_geometry_cuda_pair_cursor_create(owner.get(), points.get(),
                                       prepared.get(), &request, &out, stats,
                                       &diagnostic),
              diagnostic);
        return pair_cursor(out);
    };

    uint64_t base_owned = 0, baseline_live_owned = 0, preparation_peak = 0;
    uint64_t optional_retained = 0;
    std::vector<Pair> expected;
    {
        auto probe_options = options();
        probe_options.output_rows = MortonFixture::region_count;
        probe_options.host_output_bytes = 4ull << 20;
        auto owner = create_context(probe_options);
        auto points = upload(owner, fixture.points);
        auto regions = upload(owner, fixture.regions);
        // These declines are VMM page arithmetic; a host allocator has no
        // pages (see cugeo_geometry_cuda_device_allocator).
        if (info(owner, regions).allocation_evidence ==
            CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR)
            return;
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto before_memory = memory(owner);
        const auto before_index = info(prepared);
        base_owned = before_memory.owned_device_bytes;
        preparation_peak = before_memory.owned_device_peak_bytes;

        // The FLT_MAX spelling intentionally suppresses both optional
        // proximity indexes while retaining the identical cursor
        // allocations. It measures mandatory workspace only.
        {
            auto stats = descriptor<cugeo_geometry_cuda_stats>();
            auto baseline = open(owner, points, prepared,
                                 make_request(prepared, double(FLT_MAX)),
                                 &stats);
            baseline_live_owned = memory(owner).owned_device_bytes;
        }

        auto indexed_stats = descriptor<cugeo_geometry_cuda_stats>();
        auto indexed = open(owner, points, prepared,
                            make_request(prepared, 0.), &indexed_stats);
        optional_retained = info(prepared).retained_device_bytes -
                            before_index.retained_device_bytes;
        EXPECT(telemetry(indexed).branch ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
        // The group cursor retains proximity flags only: the Morton overlay
        // is built for per-Point lanes alone.
        EXPECT(optional_retained >= granularity);
        EXPECT(indexed_stats.primitive_scratch_bytes == 0);
        expected = drain_pairs(indexed, 8192);
    }

    // A >one-page provider-owned Point blocker makes exactly the existing
    // two-page proximity-flags admission available on the first cursor. The
    // >one-page Morton overlay plus rounded CCCL scratch then declines, and
    // the Point order finds no page either, so that cursor walks per-Point
    // lanes. Any larger preparation high-water mark is consumed by enlarging
    // the blocker, keeping first-call headroom deterministic.
    const auto flags_admission = 2 * granularity;
    const auto base_blocker = 2 * granularity;
    const auto natural_limit =
        baseline_live_owned + base_blocker + flags_admission;
    const auto tight_limit = std::max(preparation_peak, natural_limit);
    const auto blocker_bytes =
        base_blocker + (tight_limit - natural_limit);
    EXPECT(blocker_bytes >= 2 * granularity &&
           blocker_bytes % granularity == 0);

    auto tight_options = options();
    tight_options.output_rows = MortonFixture::region_count;
    tight_options.host_output_bytes = 4ull << 20;
    tight_options.owned_device_bytes = tight_limit;
    auto owner = create_context(tight_options);
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    EXPECT(memory(owner).owned_device_bytes == base_owned);
    const auto index_before = info(prepared);

    // A provider-owned Point geometry of `bytes` (whole pages).
    const auto filler = [&](uint64_t bytes) {
        const auto filler_rows = (bytes - 512) / 34;
        EXPECT(filler_rows != 0);
        std::vector<double> filler_coordinates(
            filler_rows * 4, std::numeric_limits<double>::quiet_NaN());
        std::vector<uint8_t> filler_states(filler_rows, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        std::vector<uint8_t> filler_dimensions(filler_rows);
        for (uint64_t row = 0; row < filler_rows; ++row) {
            filler_coordinates[4 * row] = double(row);
            filler_coordinates[4 * row + 1] = double(row);
        }
        auto filler_desc = descriptor<cugeo_geometry_cuda_geometry_desc>();
        filler_desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
        filler_desc.rows = filler_desc.vertices = filler_rows;
        filler_desc.coordinates = filler_coordinates.data();
        filler_desc.coordinates_bytes =
            filler_coordinates.size() * sizeof(double);
        filler_desc.coordinate_stride_bytes = 4 * sizeof(double);
        filler_desc.states = filler_states.data();
        filler_desc.states_bytes = filler_states.size();
        filler_desc.dimensions = filler_dimensions.data();
        filler_desc.dimensions_bytes = filler_dimensions.size();
        filler_desc.identity = {2401, 2402, 2401, 2402,
                                CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
        auto filled = upload(owner, filler_desc);
        EXPECT(info(owner, filled).owned_device_bytes == bytes);
        return filled;
    };
    auto blocker = filler(blocker_bytes);

    const auto request = make_request(prepared, 0.);
    {
        auto declined_stats = descriptor<cugeo_geometry_cuda_stats>();
        auto declined =
            open(owner, points, prepared, request, &declined_stats);
        const auto declined_telemetry = telemetry(declined);
        EXPECT(declined_telemetry.branch ==
                   CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC &&
               declined_telemetry.fallback_reason ==
                   CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_DWITHIN_MORTON_RANGE_DECLINED &&
               declined_stats.primitive_calls == 0 &&
               declined_stats.primitive_scratch_bytes == 0 &&
               info(prepared).retained_device_bytes ==
                   index_before.retained_device_bytes + granularity &&
               memory(owner).owned_device_bytes <= tight_limit);
        EXPECT(drain_pairs(declined, 8192) == expected);
    }
    blocker.reset();

    // Capacity did not latch the decline. With three pages of room, the
    // rounded overlay and its scratch fit, while a quarter of the room is
    // below one page and admits no wide lane state: one group lane per
    // Point fills no warp, so the cursor omits the Point order and walks
    // per-Point lanes again. The same immutable index retries construction
    // and publishes exactly.
    const auto overlay_room = 3 * granularity;
    const auto room = tight_limit - memory(owner).owned_device_bytes;
    EXPECT(room >= overlay_room + granularity);
    const auto narrower = filler(room - overlay_room);
    {
        auto retried_stats = descriptor<cugeo_geometry_cuda_stats>();
        auto retried = open(owner, points, prepared, request, &retried_stats);
        const auto retried_telemetry = telemetry(retried);
        EXPECT(retried_telemetry.branch ==
                   CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_MORTON_RANGE &&
               retried_telemetry.fallback_reason ==
                   CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE &&
               retried_stats.primitive_scratch_bytes != 0 &&
               info(prepared).retained_device_bytes >=
                   index_before.retained_device_bytes + optional_retained +
                       2 * granularity &&
               memory(owner).owned_device_bytes <= tight_limit);
        EXPECT(drain_pairs(retried, 8192) == expected);
    }
}

void optional_proximity_decline_after_sum_admission() {
    Fixture fixture;
    Inputs inputs;
    CUDA(cudaSetDevice(0));
    cudaStream_t producer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));

    Device values(sizeof(inputs.first_values));
    CUDA(cudaMemcpyAsync(values.pointer, inputs.second_values.data(),
                         sizeof(inputs.second_values), cudaMemcpyHostToDevice,
                         producer));
    auto sum = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    sum.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64;
    sum.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    sum.values = static_cast<const int64_t*>(values.pointer);
    sum.values_bytes = sizeof(inputs.first_values);
    std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3> specs =
        {sum, sum, sum};

    std::vector<Pair> expected_pairs;
    uint64_t retained_without_optional_flags = 0;
    uint64_t capacity_without_optional_flags = 0;
    {
        auto probe = create_context(options());
        auto points = upload(probe, fixture.points);
        auto regions = upload(probe, fixture.regions);
        auto prepared = prepare(probe, regions, fixture.grouping(1101, false));
        const auto prepared_memory = memory(probe);
        retained_without_optional_flags = prepared_memory.owned_device_bytes;
        // A fresh context must also admit the transient scratch needed to
        // reproduce the same immutable prepared index.  Its historical peak
        // is the tight deterministic cap; using only final residency makes
        // index construction allocator-order dependent.
        capacity_without_optional_flags =
            prepared_memory.owned_device_peak_bytes;
        auto request = reduction_request(probe, points, prepared, specs,
                                         producer);
        request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
        request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
        request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
        request.spatial.radius.scalar_validity = 1;
        request.spatial.radius.scalar_value = 0.5;
        request.spatial.radius.count = 1;
        request.accumulator_count = 1;
        request.accumulators_bytes = sizeof(sum);
        expected_pairs = pair_bag(probe, points, prepared, request.spatial);
    }

    std::array<int64_t, Fixture::region_count> expected_values{};
    std::array<uint64_t, Fixture::region_count> expected_counts{};
    for (const auto& [point, region] : expected_pairs) {
        expected_values[region] += inputs.second_values[point];
        ++expected_counts[region];
    }

    auto tight_options = options();
    tight_options.owned_device_bytes = capacity_without_optional_flags;
    auto owner = create_context(tight_options);
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);
    // Page sharing and two-page admission are VMM page arithmetic; a host
    // allocator has no pages (see cugeo_geometry_cuda_device_allocator).
    if (info(owner, regions).allocation_evidence ==
        CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR) {
        CUDA(cudaStreamDestroy(producer));
        return;
    }
    auto prepared = prepare(owner, regions, fixture.grouping(1101, false));
    const auto before_memory = memory(owner);
    const auto before_index = info(prepared);
    EXPECT(before_memory.owned_device_bytes == retained_without_optional_flags);

    auto request = reduction_request(owner, points, prepared, specs, producer);
    request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    request.spatial.radius.scalar_validity = 1;
    request.spatial.radius.scalar_value = 0.5;
    request.spatial.radius.count = 1;
    request.accumulator_count = 1;
    request.accumulators_bytes = sizeof(sum);
    auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* raw = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &request, &raw,
              &telemetry, &stats, &diagnostic),
          diagnostic);
    result output(raw);

    std::array<uint64_t, Fixture::region_count> rows{};
    std::array<int64_t, Fixture::region_count> actual_values{};
    std::array<uint64_t, Fixture::region_count> actual_counts{};
    std::array<uint8_t, Fixture::region_count> validity{};
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              output.get(), rows.data(), actual_values.data(),
              actual_counts.data(), validity.data(), 1, rows.size(),
              &diagnostic),
          diagnostic);
    EXPECT(actual_values == expected_values);
    EXPECT(actual_counts == expected_counts);
    for (uint64_t region = 0; region < Fixture::region_count; ++region)
        EXPECT(validity[region] == (expected_counts[region] != 0));
    EXPECT(telemetry.overflow_reduction_passes == 1 &&
           telemetry.exact_match_pairs == expected_pairs.size() &&
           telemetry.scalar_reads == stats.scalar_reads &&
           telemetry.physical_workspace_peak_bytes == stats.scratch_bytes &&
           telemetry.logical_workspace_peak_bytes <=
               telemetry.physical_workspace_peak_bytes);

    // No capacity remains after the immutable inputs/index. Mandatory small
    // reduction state reuses their live allocation page, while the optional
    // proximity index's conservative two-mapping admission declines. The
    // exact unindexed evaluator still succeeds and the index is not mutated.
    const auto after_index = info(prepared);
    const auto after_memory = memory(owner);
    EXPECT(after_index.retained_device_bytes ==
           before_index.retained_device_bytes);
    EXPECT(after_memory.owned_device_bytes == before_memory.owned_device_bytes);
    EXPECT(after_memory.owned_device_peak_bytes <=
           tight_options.owned_device_bytes);
    CUDA(cudaStreamDestroy(producer));
}

}  // namespace point_region_reduction_fixture
