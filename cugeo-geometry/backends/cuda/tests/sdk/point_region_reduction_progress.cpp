// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_reduction_fixture.hpp"
#include "../../src/fragments/point_region_group.h"

namespace point_region_reduction_fixture {

struct LongTraversalFixture {
    uint64_t point_count;
    uint64_t edges;
    std::vector<double> point_xy;
    std::vector<double> region_xy;
    std::vector<uint8_t> point_states;
    std::vector<uint8_t> point_dimensions;
    std::array<uint8_t, 1> region_states{CUGEO_GEOMETRY_CUDA_NONEMPTY};
    std::array<uint8_t, 1> region_dimensions{};
    std::array<uint8_t, 1> region_families{3};
    std::array<uint64_t, 2> row_parts{0, 1};
    std::array<uint64_t, 2> part_rings{0, 1};
    std::array<uint64_t, 2> ring_coordinates{};
    std::array<int64_t, 1> keys{7};
    std::array<uint8_t, 1> key_validity{1};
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();

    LongTraversalFixture(uint64_t points_count, uint64_t edge_count)
        : point_count(points_count),
          edges(edge_count),
          point_xy(point_count * 4,
                   std::numeric_limits<double>::quiet_NaN()),
          region_xy((edges + 1) * 4,
                    std::numeric_limits<double>::quiet_NaN()),
          point_states(point_count, CUGEO_GEOMETRY_CUDA_NONEMPTY),
          point_dimensions(point_count) {
        for (uint64_t point = 0; point < point_count; ++point) {
            point_xy[4 * point] = 0;
            point_xy[4 * point + 1] = 0;
        }
        const auto tau = 2 * std::acos(-1.0);
        for (uint64_t vertex = 0; vertex <= edges; ++vertex) {
            const auto angle = tau * double(vertex % edges) / double(edges);
            region_xy[4 * vertex] = 10 * std::cos(angle);
            region_xy[4 * vertex + 1] = 10 * std::sin(angle);
        }
        ring_coordinates[1] = edges + 1;

        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = point_count;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {1101, 1102, 1101, 1102, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                           4326};

        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = regions.parts = regions.rings = 1;
        regions.vertices = edges + 1;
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
        regions.identity = {1201, 1202, 1201, 1202,
                            CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }

    cugeo_geometry_cuda_group_keys grouping() {
        auto out = descriptor<cugeo_geometry_cuda_group_keys>();
        out.rows = 1;
        out.values = keys.data();
        out.validity = key_validity.data();
        out.version_hi = 1301;
        out.version_lo = 1302;
        return out;
    }
};

// A StreamGate on the producer stream: the reduction job records its
// producer-ready event on that stream and makes its private stream wait on it
// before any device work, so the job cannot complete until the gate opens.
// Each gate is declared after the job ordered behind it: releasing a job joins
// its worker, which cannot finish while the gate holds, and an unwinding test
// destroys (opens) the gate first. The limit only bounds a hang.
constexpr auto kProducerHoldLimit = std::chrono::minutes(5);

void multi_bundle_and_progress_cancellation() {
    // Even if every fixed EdgeRangeSkip rejects a complete 1,024-edge
    // superblock, the DWithin traversal requires multiple 7-transition
    // continuation launches. The topology Point's warp group rejects 32
    // superblocks per round and finishes inside one launch; mid-ring group
    // resumption is group_mid_ring_continuation.
    constexpr uint64_t long_edges = 524288;
    // Keep enough rows beyond this fixture's configured three-row tile to
    // prove adaptive admission. Every row retains the long traversal, so the
    // worker cannot retire the whole job before the host observes a
    // post-launch checkpoint.
    constexpr uint64_t many_points = 4096;
    LongTraversalFixture fixture(many_points, long_edges);
    CUDA(cudaSetDevice(0));
    cudaStream_t producer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    auto owner = create_context(options());
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);
    auto prepared = prepare(owner, regions, fixture.grouping());
    auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3> specs =
        {count, count, count};

    const auto make_request = [&](uint64_t point_count) {
        auto request = reduction_request(owner, points, prepared, specs,
                                         producer, 0, point_count);
        request.accumulator_count = 1;
        request.accumulators_bytes = sizeof(count);
        return request;
    };
    auto one_request = make_request(1);
    const auto expected_pairs =
        pair_bag(owner, points, prepared, one_request.spatial);
    EXPECT((expected_pairs == std::vector<Pair>{{0, 0}}));

    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    cugeo_geometry_cuda_result* raw = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &one_request, &raw,
              &telemetry, nullptr, &diagnostic),
          diagnostic);
    result reduced(raw);
    uint64_t region_row = UINT64_MAX, valid_count = UINT64_MAX;
    int64_t value = -1;
    uint8_t validity = 0;
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              reduced.get(), &region_row, &value, &valid_count, &validity, 1,
              1, &diagnostic),
          diagnostic);
    EXPECT(region_row == 0 && value == 1 && valid_count == 1 && validity == 1);
    EXPECT(telemetry.branch ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_EDGE_RANGES &&
           telemetry.point_tiles == 1 && telemetry.completed_point_rows == 1 &&
           telemetry.candidate_pairs == 1 &&
           telemetry.refinement_pairs == 1 &&
           telemetry.exact_match_pairs == 1 &&
           telemetry.aggregate_updates == 1 &&
           telemetry.edge_visits + telemetry.edge_skips == long_edges &&
           telemetry.scalar_reads >= 2);
    // A continuation launch precedes the final control read; no pair page
    // exists in the reduction result.
    EXPECT(telemetry.kernel_launches >= 2 + 1 + 1);
    reduced.reset();

    auto many_request = make_request(many_points);
    many_request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    many_request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    many_request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    many_request.spatial.radius.scalar_validity = 1;
    many_request.spatial.radius.scalar_value = 0.;
    many_request.spatial.radius.count = 1;
    // Cancellation before work starts is also valid.  It publishes no result
    // and deliberately makes no assertion about work-start telemetry because
    // the worker may still be queued or may have reached any checkpoint.  The
    // producer gate keeps the job from completing before the cancel arrives,
    // so CANCELLED is deterministic rather than a race against completion.
    job pending;
    StreamGate early_hold(producer, kProducerHoldLimit);
    cugeo_geometry_cuda_job* raw_job = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device_submit(
              owner.get(), points.get(), prepared.get(), &many_request,
              &raw_job, &diagnostic),
          diagnostic);
    pending = job(raw_job);
    EXPECT(cugeo_geometry_cuda_job_wait(pending.get(), 0, &diagnostic) == CUGEO_GEOMETRY_CUDA_NOT_READY);
    EXPECT(early_hold.wait_entered() && early_hold.held());
    check(cugeo_geometry_cuda_job_cancel(pending.get(), &diagnostic), diagnostic);
    early_hold.open();
    CUDA(cudaStreamSynchronize(producer));
    EXPECT(!early_hold.expired());
    EXPECT(cugeo_geometry_cuda_job_wait(pending.get(), UINT64_MAX, &diagnostic) ==
           CUGEO_GEOMETRY_CUDA_CANCELLED);
    auto cancelled_telemetry =
        descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    check(cugeo_geometry_cuda_job_get_point_region_reduction_telemetry(
              pending.get(), &cancelled_telemetry, &diagnostic),
          diagnostic);
    raw = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    EXPECT(cugeo_geometry_cuda_job_get_result(pending.get(), &raw, &diagnostic) ==
               CUGEO_GEOMETRY_CUDA_CANCELLED &&
           !raw);
    pending.reset();

    // A second job reaches the first completed continuation launch before
    // cancellation.  For this fixed fixture the checkpoints are: DWithin
    // guard, semantic preflight, optional-index boundary, pre-tile, and the
    // first continuation progress read.
    raw_job = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device_submit(
              owner.get(), points.get(), prepared.get(), &many_request,
              &raw_job, &diagnostic),
          diagnostic);
    pending = job(raw_job);
    auto state = descriptor<cugeo_geometry_cuda_job_info>();
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do {
        check(cugeo_geometry_cuda_job_query(pending.get(), &state, &diagnostic), diagnostic);
        if (state.submission_progress >= 5 ||
            (state.state != CUGEO_GEOMETRY_CUDA_JOB_QUEUED &&
             state.state != CUGEO_GEOMETRY_CUDA_JOB_RUNNING))
            break;
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT(state.submission_progress >= 5);
    // The continuation checkpoint cannot be gated (the producer event precedes
    // all device work), so this cancel races the rest of the job: a cancel
    // that reaches a terminal job is a successful no-op (api.h).  An accepted
    // cancel publishes nothing; a late one publishes the complete reduction
    // (every origin Point lies inside the single radius-10 Region).  The
    // deterministic mid-flight cancel is cancellation() below.
    check(cugeo_geometry_cuda_job_cancel(pending.get(), &diagnostic), diagnostic);
    const auto progressed_status =
        cugeo_geometry_cuda_job_wait(pending.get(), UINT64_MAX, &diagnostic);
    EXPECT(progressed_status == CUGEO_GEOMETRY_CUDA_CANCELLED ||
           progressed_status == CUGEO_GEOMETRY_CUDA_SUCCESS);
    cancelled_telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    check(cugeo_geometry_cuda_job_get_point_region_reduction_telemetry(
              pending.get(), &cancelled_telemetry, &diagnostic),
          diagnostic);
    EXPECT(cancelled_telemetry.admitted_point_tile_rows >
               options().point_tile &&
           cancelled_telemetry.adaptive_state_logical_bytes != 0 &&
           cancelled_telemetry.continuation_launches != 0 &&
           cancelled_telemetry.progress_scalar_reads != 0);
    raw = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    EXPECT(cugeo_geometry_cuda_job_get_result(pending.get(), &raw, &diagnostic) ==
           progressed_status);
    {
        result late(raw);
        if (progressed_status == CUGEO_GEOMETRY_CUDA_CANCELLED) {
            EXPECT(!late);
        } else {
            region_row = valid_count = UINT64_MAX;
            value = -1;
            validity = 0;
            check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
                      late.get(), &region_row, &value, &valid_count,
                      &validity, 1, 1, &diagnostic),
                  diagnostic);
            EXPECT(region_row == 0 && value == int64_t(many_points) &&
                   valid_count == many_points && validity == 1 &&
                   cancelled_telemetry.completed_point_rows == many_points);
        }
    }
    pending.reset();

    // The partial dense state was never published. The same context, Point
    // resource, and prepared index remain reusable and deterministic.
    telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    raw = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &one_request, &raw,
              &telemetry, nullptr, &diagnostic),
          diagnostic);
    result retry(raw);
    region_row = valid_count = UINT64_MAX;
    value = -1;
    validity = 0;
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              retry.get(), &region_row, &value, &valid_count, &validity, 1, 1,
              &diagnostic),
          diagnostic);
    EXPECT(region_row == 0 && value == 1 && valid_count == 1 && validity == 1 &&
           telemetry.completed_point_rows == 1 && telemetry.scalar_reads >= 2);
    CUDA(cudaStreamDestroy(producer));
}

void adaptive_proximity_tile_capacity_admission() {
    constexpr uint64_t point_count = 32768;
    LongTraversalFixture fixture(point_count, 4);
    CUDA(cudaSetDevice(0));
    cudaStream_t producer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));

    auto local_options = options();
    local_options.work_per_launch = 128;

    auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3> specs =
        {count, count, count};
    const auto make_request = [&](const context& owner,
                                  const geometry& points,
                                  const index& prepared,
                                  uint32_t operation) {
        auto request = reduction_request(owner, points, prepared, specs,
                                         producer, 0, point_count);
        request.accumulator_count = 1;
        request.accumulators_bytes = sizeof(count);
        request.spatial.operation = operation;
        if (operation == CUGEO_GEOMETRY_CUDA_DWITHIN) {
            request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
            request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
            request.spatial.radius.scalar_validity = 1;
            request.spatial.radius.scalar_value = 0.;
            request.spatial.radius.count = 1;
        }
        return request;
    };
    const auto expect_count = [](const result& output, uint64_t expected) {
        uint64_t row = UINT64_MAX, valid_count = UINT64_MAX;
        int64_t value = -1;
        uint8_t validity = 0;
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
                  output.get(), &row, &value, &valid_count, &validity, 1, 1,
                  &diagnostic),
              diagnostic);
        EXPECT(row == 0 && value == int64_t(expected) &&
               valid_count == expected && validity == 1);
    };

    const auto resident_threads = resident_thread_capacity();
    // The reducer's lanes vary with the device and the build
    // (contracts/prepared-point-region-reduction.md), so the configured tile
    // is one row below the fewest lanes either operation admits over a
    // one-row tile: both operations then widen it, and its mandatory state is
    // as large as that allows.
    uint64_t lanes = point_count;
    {
        auto probe_options = local_options;
        probe_options.point_tile = 1;
        auto owner = create_context(probe_options);
        auto points = upload(owner, fixture.points);
        auto regions = upload(owner, fixture.regions);
        auto prepared = prepare(owner, regions, fixture.grouping());
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        for (const uint32_t operation : {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_DWITHIN}) {
            auto request = make_request(owner, points, prepared, operation);
            auto telemetry =
                descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
            cugeo_geometry_cuda_result* raw = nullptr;
            check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                      owner.get(), points.get(), prepared.get(), &request,
                      &raw, &telemetry, nullptr, &diagnostic),
                  diagnostic);
            result probe(raw);
            expect_count(probe, point_count);
            EXPECT(telemetry.admitted_point_tile_rows > 1 &&
                   telemetry.admitted_point_tile_rows <=
                       std::min(point_count, resident_threads) &&
                   telemetry.adaptive_state_logical_bytes != 0);
            lanes = std::min(lanes, telemetry.admitted_point_tile_rows);
        }
    }
    local_options.point_tile = lanes - 1;
    // The cases below allocate through a host allocator, which charges each
    // buffer on its own (cugeo_geometry_cuda_device_allocator), so the full-width state
    // always adds owned bytes to the mandatory peak; provider pages can hold
    // both where the device has few lanes.
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    local_options.device_allocator = &callbacks;
    uint64_t adaptive_owned_before = 0;
    uint64_t adaptive_added_peak = 0;
    uint64_t adaptive_admitted = 0;
    {
        auto owner = create_context(local_options);
        auto points = upload(owner, fixture.points);
        auto regions = upload(owner, fixture.regions);
        auto prepared = prepare(owner, regions, fixture.grouping());
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();

        auto topology_request =
            make_request(owner, points, prepared, CUGEO_GEOMETRY_CUDA_INTERSECTS);
        auto topology_telemetry =
            descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                  owner.get(), points.get(), prepared.get(),
                  &topology_request, &raw, &topology_telemetry, nullptr,
                  &diagnostic),
              diagnostic);
        result topology(raw);
        expect_count(topology, point_count);
        // Topology widens the configured tile to the device's resident
        // lanes for the step kernel, one warp per possible group (32 per
        // Point), bounded by the Point domain
        // (contracts/prepared-point-region-reduction.md): the admitted rows
        // are the lane count, or the domain when the lanes exceed it. Its
        // warp-group state is one PointRegionGroupState per 32 lanes
        // (256-byte aligned) followed by one int64_t winding per lane, so it holds
        // whole warps, at least one lane per admitted Point and at most one
        // warp per Point.
        const auto lane_bound = std::min(point_count, resident_threads);
        EXPECT(topology_telemetry.admitted_point_tile_rows >
                   local_options.point_tile &&
               topology_telemetry.admitted_point_tile_rows <= lane_bound &&
               topology_telemetry.point_tiles == 1);
        const auto group_bytes = [](uint64_t warps) {
            const auto states = warps * sizeof(cugeo_geometry_cuda::fragments::PointRegionGroupState);
            return (states + 255) / 256 * 256 + warps * 32 * sizeof(int64_t);
        };
        bool whole_warps = false;
        for (uint64_t warps =
                 (topology_telemetry.admitted_point_tile_rows + 31) / 32;
             warps <= point_count && !whole_warps; ++warps)
            whole_warps = topology_telemetry.adaptive_state_logical_bytes ==
                          group_bytes(warps);
        EXPECT(whole_warps);
        topology.reset();

        auto proximity_request =
            make_request(owner, points, prepared, CUGEO_GEOMETRY_CUDA_DWITHIN);
        auto proximity_telemetry =
            descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        auto proximity_stats = descriptor<cugeo_geometry_cuda_stats>();
        adaptive_owned_before = memory(owner).owned_device_bytes;
        raw = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                  owner.get(), points.get(), prepared.get(),
                  &proximity_request, &raw, &proximity_telemetry,
                  &proximity_stats,
                  &diagnostic),
              diagnostic);
        result proximity(raw);
        expect_count(proximity, point_count);
        // DWithin runs one lane per Point, up to the resident lanes.
        EXPECT(proximity_telemetry.admitted_point_tile_rows >
                   local_options.point_tile &&
               proximity_telemetry.admitted_point_tile_rows <= lane_bound &&
               proximity_telemetry.point_tiles == 1 &&
               proximity_telemetry.adaptive_state_logical_bytes != 0);
        adaptive_admitted = proximity_telemetry.admitted_point_tile_rows;
        EXPECT(proximity_stats.planned_peak >=
               proximity_stats.runtime_baseline);
        adaptive_added_peak =
            proximity_stats.planned_peak - proximity_stats.runtime_baseline;
    }

    // Measure an isomorphic DWithin call whose point domain is exactly the
    // configured tile. It owns the same geometry/index/result and mandatory
    // tile continuation state as the full-domain call, but T <= point_count
    // makes an adaptive allocation impossible. The rounded high-water mark is
    // therefore a deterministic cap that admits every mandatory allocation
    // while leaving strictly less than one additional adaptive allocation.
    uint64_t baseline_owned_before = 0;
    uint64_t baseline_added_peak = 0;
    {
        auto owner = create_context(local_options);
        auto points = upload(owner, fixture.points);
        auto regions = upload(owner, fixture.regions);
        auto prepared = prepare(owner, regions, fixture.grouping());
        const auto before = memory(owner);
        baseline_owned_before = before.owned_device_bytes;
        EXPECT(baseline_owned_before == adaptive_owned_before);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto baseline_request =
            make_request(owner, points, prepared, CUGEO_GEOMETRY_CUDA_DWITHIN);
        baseline_request.spatial.left_count = local_options.point_tile;
        auto baseline_telemetry =
            descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        auto baseline_stats = descriptor<cugeo_geometry_cuda_stats>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                  owner.get(), points.get(), prepared.get(), &baseline_request,
                  &raw, &baseline_telemetry, &baseline_stats, &diagnostic),
              diagnostic);
        result baseline(raw);
        expect_count(baseline, local_options.point_tile);
        EXPECT(baseline_telemetry.admitted_point_tile_rows ==
                   local_options.point_tile);
        EXPECT(baseline_telemetry.point_tiles == 1);
        EXPECT(baseline_telemetry.adaptive_state_logical_bytes == 0);
        EXPECT(baseline_stats.planned_peak >= baseline_stats.runtime_baseline);
        baseline_added_peak =
            baseline_stats.planned_peak - baseline_stats.runtime_baseline;
        EXPECT(baseline_owned_before != 0);
    }

    // Reproduce mandatory execution under a cap strictly below the measured
    // full-width adaptive peak. The scheduler may select a smaller
    // capacity-limited tile or the baseline tile; it may not admit the
    // measured full-width state. Both paths retain exact output. The cap is
    // a shared limit (owned_device_limit) armed after preparation, so it
    // binds the reduction alone: preparation's own peak can exceed the
    // adaptive peak.
    EXPECT(baseline_owned_before <=
           UINT64_MAX - baseline_added_peak);
    const auto mandatory_cap = baseline_owned_before + baseline_added_peak;
    EXPECT(baseline_owned_before <=
           UINT64_MAX - adaptive_added_peak);
    const auto adaptive_cap = baseline_owned_before + adaptive_added_peak;
    EXPECT(mandatory_cap < adaptive_cap);
    struct SharedLimit {
        uint64_t bytes = UINT64_MAX;
        uint64_t armed_peak = 0;
    } limit;
    auto tight_options = local_options;
    tight_options.owned_device_limit_state = &limit;
    tight_options.owned_device_limit = [](void* state,
                                          uint64_t owned) -> uint64_t {
        auto& shared = *static_cast<SharedLimit*>(state);
        if (shared.bytes != UINT64_MAX)
            shared.armed_peak = std::max(shared.armed_peak, owned);
        return shared.bytes;
    };
    auto owner = create_context(tight_options);
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);
    auto prepared = prepare(owner, regions, fixture.grouping());
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto tight_before = memory(owner);
    EXPECT(tight_before.owned_device_bytes == baseline_owned_before);
    limit.bytes = mandatory_cap;

    auto proximity_request =
        make_request(owner, points, prepared, CUGEO_GEOMETRY_CUDA_DWITHIN);
    auto proximity_telemetry =
        descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    auto proximity_stats = descriptor<cugeo_geometry_cuda_stats>();
    cugeo_geometry_cuda_result* raw = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &proximity_request,
              &raw, &proximity_telemetry, &proximity_stats, &diagnostic),
          diagnostic);
    result proximity(raw);
    expect_count(proximity, point_count);
    EXPECT(proximity_telemetry.admitted_point_tile_rows >=
           local_options.point_tile);
    EXPECT(proximity_telemetry.admitted_point_tile_rows < adaptive_admitted);
    // Fewer lanes than Points: one persistent pass still covers the domain.
    EXPECT(proximity_telemetry.point_tiles == 1);
    // Wide lane state is nonzero exactly when more lanes than the configured
    // tile were admitted (contracts/prepared-point-region-reduction.md,
    // "Telemetry and checks"); its size per lane is a diagnostic.
    EXPECT((proximity_telemetry.adaptive_state_logical_bytes != 0) ==
           (proximity_telemetry.admitted_point_tile_rows >
            local_options.point_tile));
    EXPECT(proximity_stats.planned_peak >= proximity_stats.runtime_baseline);
    EXPECT(proximity_stats.planned_peak - proximity_stats.runtime_baseline <=
           adaptive_added_peak);
    // The provider reports its owned bytes to the limit after every change.
    EXPECT(limit.armed_peak != 0 && limit.armed_peak <= mandatory_cap);
    limit.bytes = UINT64_MAX;
    CUDA(cudaStreamDestroy(producer));
}

void cancellation() {
    Fixture fixture;
    cudaStream_t producer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    auto owner = create_context(options());
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);
    auto prepared = prepare(owner, regions, fixture.grouping(301, false));
    auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3> specs =
        {count, count, count};
    auto request = reduction_request(owner, points, prepared, specs, producer);
    request.accumulator_count = 1;
    request.accumulators_bytes = sizeof(count);
    job pending;
    StreamGate hold(producer, kProducerHoldLimit);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_job* raw = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device_submit(
              owner.get(), points.get(), prepared.get(), &request, &raw,
              &diagnostic),
          diagnostic);
    pending = job(raw);
    EXPECT(hold.wait_entered() && hold.held());
    check(cugeo_geometry_cuda_job_cancel(pending.get(), &diagnostic), diagnostic);
    hold.open();
    CUDA(cudaStreamSynchronize(producer));
    EXPECT(!hold.expired());
    EXPECT(cugeo_geometry_cuda_job_wait(pending.get(), UINT64_MAX, &diagnostic) ==
           CUGEO_GEOMETRY_CUDA_CANCELLED);
    auto job_info = descriptor<cugeo_geometry_cuda_job_info>();
    check(cugeo_geometry_cuda_job_query(pending.get(), &job_info, &diagnostic), diagnostic);
    EXPECT(job_info.state == CUGEO_GEOMETRY_CUDA_JOB_CANCELLED);
    cugeo_geometry_cuda_result* output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    EXPECT(cugeo_geometry_cuda_job_get_result(pending.get(), &output, &diagnostic) ==
               CUGEO_GEOMETRY_CUDA_CANCELLED &&
           !output);
    CUDA(cudaStreamDestroy(producer));
}

}  // namespace point_region_reduction_fixture
