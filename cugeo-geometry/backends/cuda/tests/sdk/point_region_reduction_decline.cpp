// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_reduction_fixture.hpp"
#include "../../src/fragments/point_region_group.h"
#include "row_ordinal_index.hpp"
#include "../../src/device/point_region_reduction.h"

namespace point_region_reduction_fixture {

// Persistent reducer lanes must cover a Point domain much larger than the
// admitted lane count with exact accumulator semantics. Every lane claims many
// Points, so a lost, duplicated or skipped claim, or a divergent-warp
// publication fault, changes some cell of the CPU oracle.
struct GridFixture {
    static constexpr uint64_t grid = 8;
    // grid x grid unit cells, one cell duplicated (bag multiplicity) and one
    // large region overlapping sixteen cells (Points match twice).
    static constexpr uint64_t region_count = grid * grid + 2;
    uint64_t point_count;
    std::vector<double> point_xy;
    std::vector<uint8_t> point_states;
    std::vector<uint8_t> point_dimensions;
    std::vector<double> region_xy;
    std::vector<uint8_t> region_states;
    std::vector<uint8_t> region_dimensions;
    std::vector<uint8_t> region_families;
    std::vector<uint64_t> row_parts;
    std::vector<uint64_t> part_rings;
    std::vector<uint64_t> ring_coordinates;
    std::vector<double> lows_x, lows_y, highs;
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();

    explicit GridFixture(uint64_t count)
        : point_count(count),
          point_xy(count * 4, std::numeric_limits<double>::quiet_NaN()),
          point_states(count, CUGEO_GEOMETRY_CUDA_NONEMPTY),
          point_dimensions(count),
          region_xy(region_count * 5 * 4,
                    std::numeric_limits<double>::quiet_NaN()),
          region_states(region_count, CUGEO_GEOMETRY_CUDA_NONEMPTY),
          region_dimensions(region_count),
          region_families(region_count, 3),
          row_parts(region_count + 1),
          part_rings(region_count + 1),
          ring_coordinates(region_count + 1) {
        uint64_t hash = 0x9e3779b97f4a7c15ull;
        for (uint64_t row = 0; row < count; ++row) {
            hash ^= hash << 13;
            hash ^= hash >> 7;
            hash ^= hash << 17;
            // Coordinates k/1024 + 1/2048 in [-0.5, grid + 0.5) never lie on
            // an integer cell boundary, so Within == Intersects == DWithin 0.
            const auto units = (grid + 1) * 1024;
            point_xy[4 * row] =
                double(hash % units) / 1024. - 0.5 + 1. / 2048.;
            point_xy[4 * row + 1] =
                double((hash >> 32) % units) / 1024. - 0.5 + 1. / 2048.;
            if (row % 97 == 5) point_states[row] = CUGEO_GEOMETRY_CUDA_NULL;
            if (row % 101 == 7) point_states[row] = CUGEO_GEOMETRY_CUDA_EMPTY;
            if (point_states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY)
                point_xy[4 * row] = point_xy[4 * row + 1] =
                    std::numeric_limits<double>::quiet_NaN();
        }
        for (uint64_t region = 0; region < region_count; ++region) {
            double lx = 0, ly = 0, size = 4;
            if (region < grid * grid) {
                lx = double(region % grid);
                ly = double(region / grid);
                size = 1;
            } else if (region == grid * grid) {
                size = 1;  // duplicate of cell 0
            }
            lows_x.push_back(lx);
            lows_y.push_back(ly);
            highs.push_back(size);
            const double ring[10] = {lx,        ly,        lx + size,
                                     ly,        lx + size, ly + size,
                                     lx,        ly + size, lx,
                                     ly};
            for (uint64_t vertex = 0; vertex < 5; ++vertex) {
                region_xy[4 * (5 * region + vertex)] = ring[2 * vertex];
                region_xy[4 * (5 * region + vertex) + 1] = ring[2 * vertex + 1];
            }
            row_parts[region] = part_rings[region] = region;
            ring_coordinates[region] = 5 * region;
        }
        row_parts[region_count] = part_rings[region_count] = region_count;
        ring_coordinates[region_count] = 5 * region_count;

        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = count;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {3101, 3102, 3101, 3102, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                           4326};

        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = regions.parts = regions.rings = region_count;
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
        regions.identity = {3201, 3202, 3201, 3202, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                            4326};
    }

    bool contains(uint64_t region, uint64_t row) const {
        if (point_states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY) return false;
        const auto x = point_xy[4 * row], y = point_xy[4 * row + 1];
        return x > lows_x[region] && x < lows_x[region] + highs[region] &&
               y > lows_y[region] && y < lows_y[region] + highs[region];
    }

};

// Resolved from the allocation fault tracer when it is LD_PRELOADed
// (tests/allocation/faults.cpp); absent in ordinary runs.
using ArmFault = void (*)(int api, int result, uint64_t bytes);
using InjectedFaults = unsigned (*)();

// With force_wide_failure, every driver allocation in a call that spans at
// least `threshold` bytes fails with CUDA_ERROR_OUT_OF_MEMORY, as under real
// exhaustion, so the provider's one fresh-sample retry cannot absorb it. The
// threshold is one page above the topology wide lane state, which is
// therefore admitted, and at most the optional Point order (whole and paged),
// which is refused. Topology then runs its warp groups in identity order;
// DWithin runs one lane per Point over the retained proximity flags. For
// DWithin it also refuses the optional wide lane state when that state needs
// pages of at least the threshold, so the reducer falls back to the
// configured tile's lanes, still fewer than the Points. All stay exact.
// Resident lanes, and so the wide states, depend on the device: an unforced
// pass over the same inputs measures them first. A DWithin wide state below
// the threshold (few SMs: it fits pages the context already holds) is not
// refused by the driver; a caller's device allocator then refuses it on
// every device.
void grid_oracle(bool force_wide_failure) {
    CUDA(cudaSetDevice(0));
    ArmFault arm = nullptr;
    InjectedFaults injected = nullptr;
    if (force_wide_failure) {
        constexpr const char* hint = "LD_PRELOAD libcugeo_geometry_cuda_allocation_faults";
        arm = cugeo::geometry::cuda::test_support::seam_symbol<ArmFault>("live_page_fault_min_bytes", hint);
        injected = cugeo::geometry::cuda::test_support::seam_symbol<InjectedFaults>("live_page_injected", hint);
    }
    CUdevice device{};
    EXPECT(cuDeviceGet(&device, 0) == CUDA_SUCCESS);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    size_t granularity = 0;
    EXPECT(cuMemGetAllocationGranularity(
               &granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) ==
           CUDA_SUCCESS);
    const uint64_t page = granularity;
    // Driver allocations span whole pages.
    const auto pages = [&](uint64_t bytes) { return (bytes + page - 1) / page; };
    auto local_options = options();
    if (force_wide_failure) local_options.point_tile = 1000;
    // Upper bound of any kernel's resident lanes on this device; the domain
    // is larger, so every admitted lane claims several Points.
    const auto resident = resident_thread_capacity();
    uint64_t points_n = resident * 3 / 2 + 4099;
    if (force_wide_failure) {
        // The topology wide state is one PointRegionGroupState per 32 lanes
        // (256-byte aligned) and an int64_t winding per lane, for at most `resident`
        // lanes. The Point order keeps at least 8 bytes per Point in its
        // whole and its paged form, so this many Points make both reach any
        // threshold that state can set.
        const auto warps = resident / 32 + 1;
        const auto states = warps * sizeof(cugeo_geometry_cuda::fragments::PointRegionGroupState);
        const auto topology_bound =
            (states + 255) / 256 * 256 + warps * 32 * sizeof(int64_t);
        points_n = std::max(points_n,
                            (pages(topology_bound) + 1) * page / 8 + 4099);
    }
    constexpr uint64_t regions_n = GridFixture::region_count;
    GridFixture fixture(points_n);
    cudaStream_t producer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    auto owner = create_context(local_options);
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);

    std::vector<int64_t> values(points_n);
    std::vector<uint8_t> value_valid(points_n);
    std::vector<uint8_t> count_bitmap((points_n + 3 + 7) / 8);
    for (uint64_t row = 0; row < points_n; ++row) {
        values[row] = int64_t((row * 7919) % 2001) - 1000;
        value_valid[row] = row % 5 != 0;
        if (row % 3 != 0)
            count_bitmap[(row + 3) / 8] |= uint8_t(1u << ((row + 3) % 8));
    }
    Device device_values(values.size() * sizeof(int64_t));
    Device device_value_valid(value_valid.size());
    Device device_bitmap(count_bitmap.size());
    CUDA(cudaMemcpyAsync(device_values.pointer, values.data(),
                         values.size() * sizeof(int64_t),
                         cudaMemcpyHostToDevice, producer));
    CUDA(cudaMemcpyAsync(device_value_valid.pointer, value_valid.data(),
                         value_valid.size(), cudaMemcpyHostToDevice,
                         producer));
    CUDA(cudaMemcpyAsync(device_bitmap.pointer, count_bitmap.data(),
                         count_bitmap.size(), cudaMemcpyHostToDevice,
                         producer));

    std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3> specs;
    for (auto& spec : specs)
        spec = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    specs[0].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    specs[0].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    specs[1].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64;
    specs[1].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;
    specs[1].values = static_cast<const int64_t*>(device_values.pointer);
    specs[1].values_bytes = values.size() * sizeof(int64_t);
    specs[1].validity = static_cast<const uint8_t*>(device_value_valid.pointer);
    specs[1].validity_bytes = value_valid.size();
    specs[2].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    specs[2].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
    specs[2].validity = static_cast<const uint8_t*>(device_bitmap.pointer);
    specs[2].validity_bytes = count_bitmap.size();
    specs[2].validity_bit_offset = 3;

    std::vector<int64_t> want_values(3 * regions_n, 0);
    std::vector<uint64_t> want_counts(3 * regions_n, 0);
    uint64_t want_matches = 0;
    for (uint64_t row = 0; row < points_n; ++row) {
        for (uint64_t region = 0; region < regions_n; ++region) {
            if (!fixture.contains(region, row)) continue;
            ++want_matches;
            ++want_counts[region];
            if (value_valid[row]) {
                ++want_counts[regions_n + region];
                want_values[regions_n + region] += values[row];
            }
            if (row % 3 != 0) ++want_counts[2 * regions_n + region];
        }
    }
    // Duplicate and overlapping regions really do multiply matches.
    EXPECT(want_counts[0] == want_counts[GridFixture::grid *
                                         GridFixture::grid] &&
           want_counts[0] != 0 && want_counts[regions_n - 1] != 0);

    const auto reduce = [&](const context& on, const geometry& on_points,
                            const index& on_prepared, uint32_t operation,
                            uint64_t threshold,
                            cugeo_geometry_cuda_status* capacity = nullptr) {
        const auto on_index = info(on_prepared);
        auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
        request.spatial = descriptor<cugeo_geometry_cuda_prepared_request>();
        request.spatial.operation = operation;
        request.spatial.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
        request.spatial.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
        request.spatial.left_count = points_n;
        request.spatial.expected_region_identity = on_index.region_identity;
        request.spatial.expected_key_version_hi = on_index.key_version_hi;
        request.spatial.expected_key_version_lo = on_index.key_version_lo;
        if (operation == CUGEO_GEOMETRY_CUDA_DWITHIN) {
            request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
            request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
            request.spatial.radius.scalar_validity = 1;
            request.spatial.radius.scalar_value = 0.;
            request.spatial.radius.count = 1;
        }
        request.expected_point_identity = info(on, on_points).identity;
        request.accumulators = specs.data();
        request.accumulator_count = specs.size();
        request.accumulators_bytes = sizeof(specs);
        request.producer_stream = reinterpret_cast<CUstream>(producer);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_context_cuda_identity(on.get(), &request.cuda_context,
                                          &request.device_ordinal,
                                          &diagnostic),
              diagnostic);
        auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        cugeo_geometry_cuda_result* raw = nullptr;
        if (threshold) arm(1 /* cuMemCreate */, CUDA_ERROR_OUT_OF_MEMORY,
                           threshold);
        const auto status = cugeo_geometry_cuda_reduce_prepared_point_regions_device(
            on.get(), on_points.get(), on_prepared.get(), &request, &raw,
            &telemetry, nullptr, &diagnostic);
        if (threshold) arm(-1, CUDA_SUCCESS, 0);
        if (capacity && (*capacity = status) == CUGEO_GEOMETRY_CUDA_CAPACITY) return telemetry;
        check(status, diagnostic);
        result output(raw);
        EXPECT(telemetry.point_tiles == 1 &&
               telemetry.completed_point_rows == points_n);
        EXPECT(telemetry.exact_match_pairs == want_matches);
        std::vector<uint64_t> rows(regions_n);
        std::vector<int64_t> out_values(3 * regions_n);
        std::vector<uint64_t> out_counts(3 * regions_n);
        std::vector<uint8_t> out_validity(3 * regions_n);
        check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
                  output.get(), rows.data(), out_values.data(),
                  out_counts.data(), out_validity.data(), 3, regions_n,
                  &diagnostic),
              diagnostic);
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
        return telemetry;
    };

    const std::array<uint32_t, 3> operations = {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_WITHIN,
                                                CUGEO_GEOMETRY_CUDA_DWITHIN};
    std::array<cugeo_geometry_cuda_point_region_reduction_telemetry, 3> unforced;
    for (size_t i = 0; i < operations.size(); ++i) {
        unforced[i] = reduce(owner, points, prepared, operations[i], 0);
        EXPECT(unforced[i].admitted_point_tile_rows >
                   local_options.point_tile &&
               unforced[i].admitted_point_tile_rows < points_n &&
               unforced[i].adaptive_state_logical_bytes != 0);
    }
    EXPECT(unforced[2].point_order_pages == 1 &&
           unforced[2].branch ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
    if (!force_wide_failure) {
        // A tile above one wave of the launched step kernel runs the whole
        // waves it holds in the configured tile's state
        // (contracts/prepared-point-region-reduction.md). The small-tile
        // passes above widened to one wave of the least-occupant kernel:
        // for topology that is the launched kernel; DWithin's launched group
        // variant holds at least as many lanes. Any wave is at most the
        // device's resident threads. The tile is not a whole number of
        // blocks, so it is never admitted whole.
        auto whole_options = local_options;
        whole_options.point_tile = points_n;
        auto whole = create_context(whole_options);
        auto whole_points = upload(whole, fixture.points);
        auto whole_regions = upload(whole, fixture.regions);
        auto whole_prepared = row_ordinal_index::prepare(whole, whole_regions);
        for (size_t i = 0; i < operations.size(); ++i) {
            const auto wave = unforced[i].admitted_point_tile_rows;
            const auto telemetry =
                reduce(whole, whole_points, whole_prepared, operations[i], 0);
            const auto admitted = telemetry.admitted_point_tile_rows;
            EXPECT(telemetry.adaptive_state_logical_bytes == 0 &&
                   admitted >= wave && admitted < points_n &&
                   points_n - admitted < resident);
            if (operations[i] == CUGEO_GEOMETRY_CUDA_DWITHIN)
                EXPECT(telemetry.branch ==
                       CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
            else
                EXPECT(admitted == points_n / wave * wave);
        }
        // With the Point order declined under the tightest budget that
        // succeeds and the proximity flags retained, DWithin runs one lane
        // per Point: whole waves of that kernel, not of the group kernel.
        // A tile of 1.5 of its waves is admitted as one wave.
        uint64_t per_point = 0;
        CUDA(cudaError_t(cugeo_geometry_cuda_cpp_point_region_reduction_wave(
            CUGEO_GEOMETRY_CUDA_DWITHIN, false, &per_point)));
        EXPECT(per_point * 3 / 2 <= points_n);
        cugeo::geometry::cuda::test::HostAllocator allocator;
        const auto callbacks = allocator.callbacks();
        auto declined_options = local_options;
        declined_options.point_tile = per_point * 3 / 2;
        declined_options.device_allocator = &callbacks;
        auto declined = create_context(declined_options);
        auto declined_points = upload(declined, fixture.points);
        auto declined_regions = upload(declined, fixture.regions);
        auto declined_prepared =
            row_ordinal_index::prepare(declined, declined_regions);
        EXPECT(reduce(declined, declined_points, declined_prepared,
                      CUGEO_GEOMETRY_CUDA_DWITHIN, 0)
                   .branch == CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
        uint64_t refused = allocator.live, admitted = allocator.peak;
        while (admitted - refused > 256) {
            allocator.budget = refused + (admitted - refused) / 512 * 256;
            cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
            reduce(declined, declined_points, declined_prepared, CUGEO_GEOMETRY_CUDA_DWITHIN,
                   0, &status);
            (status == CUGEO_GEOMETRY_CUDA_SUCCESS ? admitted : refused) =
                allocator.budget.load();
        }
        allocator.budget = admitted;
        const auto telemetry = reduce(declined, declined_points,
                                      declined_prepared, CUGEO_GEOMETRY_CUDA_DWITHIN, 0);
        allocator.budget = UINT64_MAX;
        EXPECT(telemetry.point_order_pages == 0 &&
               telemetry.point_order_declines == 1 &&
               telemetry.branch == CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC &&
               telemetry.admitted_point_tile_rows == per_point);
        CUDA(cudaStreamDestroy(producer));
        return;
    }

    const auto topology_pages =
        std::max(pages(unforced[0].adaptive_state_logical_bytes),
                 pages(unforced[1].adaptive_state_logical_bytes));
    const auto threshold = (topology_pages + 1) * page;
    EXPECT(points_n * 8 >= threshold);
    const auto proximity_bytes = unforced[2].adaptive_state_logical_bytes;
    const bool refuse_wide = pages(proximity_bytes) * page >= threshold;
    for (size_t i = 0; i < operations.size(); ++i) {
        const auto injected_before = injected();
        const auto telemetry =
            reduce(owner, points, prepared, operations[i], threshold);
        // The Point order's whole and paged storage were refused with
        // CAPACITY and the identity order ran the same exact single pass.
        EXPECT(injected() > injected_before);
        EXPECT(telemetry.point_order_pages == 0 &&
               telemetry.point_order_declines == 1);
        // Unordered groups of input rows span the domain, so DWithin keeps
        // one selective lane per Point.
        if (operations[i] == CUGEO_GEOMETRY_CUDA_DWITHIN)
            EXPECT(telemetry.branch ==
                   CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC);
        if (operations[i] == CUGEO_GEOMETRY_CUDA_DWITHIN && refuse_wide) {
            // The wide state was attempted and refused with CAPACITY even
            // after the provider's fresh-sample retry; the configured tile's
            // lanes ran the pass.
            EXPECT(telemetry.admitted_point_tile_rows ==
                       local_options.point_tile &&
                   telemetry.adaptive_state_logical_bytes == 0);
        } else {
            EXPECT(telemetry.admitted_point_tile_rows >
                       local_options.point_tile &&
                   telemetry.adaptive_state_logical_bytes != 0);
        }
    }
    // A caller's device allocator receives each buffer as its own request,
    // so refusing every request of at least the unforced DWithin wide state's
    // bytes refuses that state on any device, also where the provider's own
    // pages already hold it. The configured tile's lane state is smaller
    // (point_tile lanes, fewer than the admitted ones) and is admitted.
    {
        cugeo::geometry::cuda::test::HostAllocator allocator;
        const auto callbacks = allocator.callbacks();
        auto allocator_options = local_options;
        allocator_options.device_allocator = &callbacks;
        auto refused = create_context(allocator_options);
        auto refused_points = upload(refused, fixture.points);
        auto refused_regions = upload(refused, fixture.regions);
        auto refused_prepared =
            row_ordinal_index::prepare(refused, refused_regions);
        allocator.refuse_from = proximity_bytes;
        const auto telemetry = reduce(refused, refused_points,
                                      refused_prepared, CUGEO_GEOMETRY_CUDA_DWITHIN, 0);
        allocator.refuse_from = UINT64_MAX;
        EXPECT(allocator.refusals.load() != 0);
        // The wide state was refused with CAPACITY; the configured tile's
        // lanes ran the same exact pass.
        EXPECT(telemetry.admitted_point_tile_rows ==
                   local_options.point_tile &&
               telemetry.adaptive_state_logical_bytes == 0);
        // The Point order is refused too when it is at least as large; a
        // declined order runs one selective lane per Point.
        EXPECT(telemetry.point_order_pages == 0
                   ? telemetry.point_order_declines == 1 &&
                         telemetry.branch ==
                             CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC
                   : telemetry.branch ==
                         CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
    }
    CUDA(cudaStreamDestroy(producer));
}

void persistent_lanes_below_points_oracle() { grid_oracle(false); }

// Run under LD_PRELOAD=libcugeo_geometry_cuda_allocation_faults.so (ctest
// sdk_point_region_reduction_lane_fallback); not part of the default set.
void wide_lane_state_capacity_fallback() { grid_oracle(true); }

// Axis-aligned rectangles: r0 and r4 Polygons, r1 a two-part MultiPolygon,
// r2 NULL, r3 EMPTY. Every Point within reach of a tested radius lies
// straight across an edge, so its distance is an exact coordinate difference
// and the oracle decides the radius ties exactly.
struct DeclineFixture {
    static constexpr uint64_t base_points = 20;
    // Two copies of the base Points (duplicates), more than one group.
    static constexpr uint64_t point_count = 2 * base_points;
    static constexpr uint64_t region_count = 5;
    static constexpr uint64_t part_count = 4;
    static constexpr uint64_t vertex_count = part_count * 5;
    // Per part: x low, x high, y low, y high.
    static constexpr double boxes[part_count][4] = {
        {0, 10, 0, 10}, {20, 30, 0, 10}, {40, 50, 0, 10}, {0, 10, 20, 30}};

    std::array<double, point_count * 4> point_xy{};
    std::array<double, vertex_count * 4> region_xy{};
    std::array<uint8_t, point_count> point_states{};
    std::array<uint8_t, point_count> point_dimensions{};
    std::array<uint8_t, region_count> region_states{
        CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY,
        CUGEO_GEOMETRY_CUDA_NONEMPTY};
    std::array<uint8_t, region_count> region_dimensions{};
    std::array<uint8_t, region_count> region_families{3, 6, 3, 3, 3};
    std::array<uint64_t, region_count + 1> row_parts{0, 1, 3, 3, 3, 4};
    std::array<uint64_t, part_count + 1> part_rings{0, 1, 2, 3, 4};
    std::array<uint64_t, part_count + 1> ring_coordinates{0, 5, 10, 15, 20};
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();

    DeclineFixture() {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        point_xy.fill(nan);
        region_xy.fill(nan);
        // Distances to the nearest part, by row: 0 inside or on an edge,
        // 0.75 and 5 exactly, 9.25 or more otherwise.
        const double coordinates[base_points - 2][2] = {
            {5, 5},       {10, 5},    {10.75, 5}, {19.25, 5}, {30.75, 5},
            {35, 5},      {39.25, 5}, {50.75, 5}, {5, 10.75}, {5, 19.25},
            {5, 15},      {5, 25},    {25, 15},   {10.75, 10.75},
            {-0.75, 5},   {5, -5},    {60, 5},    {55, 5}};
        for (uint64_t row = 0; row < point_count; ++row) {
            const auto base = row % base_points;
            point_states[row] = base == base_points - 2 ? CUGEO_GEOMETRY_CUDA_NULL
                                : base == base_points - 1 ? CUGEO_GEOMETRY_CUDA_EMPTY
                                                          : CUGEO_GEOMETRY_CUDA_NONEMPTY;
            if (point_states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            point_xy[4 * row] = coordinates[base][0];
            point_xy[4 * row + 1] = coordinates[base][1];
        }
        for (uint64_t part = 0; part < part_count; ++part) {
            const auto* box = boxes[part];
            const double ring[10] = {box[0], box[2], box[1], box[2], box[1],
                                     box[3], box[0], box[3], box[0], box[2]};
            for (uint64_t vertex = 0; vertex < 5; ++vertex) {
                region_xy[20 * part + 4 * vertex] = ring[2 * vertex];
                region_xy[20 * part + 4 * vertex + 1] = ring[2 * vertex + 1];
            }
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
        points.identity = {4101, 4102, 4101, 4102, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};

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
        regions.identity = {4201, 4202, 4201, 4202, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }

    // Distance from the inputs: rectangle gaps, exact when one is zero.
    bool within(uint64_t point, uint64_t region, double radius) const {
        if (point_states[point] != CUGEO_GEOMETRY_CUDA_NONEMPTY ||
            region_states[region] != CUGEO_GEOMETRY_CUDA_NONEMPTY)
            return false;
        const double x = point_xy[4 * point], y = point_xy[4 * point + 1];
        double nearest = std::numeric_limits<double>::infinity();
        for (auto part = row_parts[region]; part < row_parts[region + 1];
             ++part) {
            const auto* box = boxes[part];
            const double dx = std::max({box[0] - x, 0., x - box[1]});
            const double dy = std::max({box[2] - y, 0., y - box[3]});
            nearest = std::min(nearest, dx == 0 || dy == 0 ? dx + dy
                                                           : std::hypot(dx, dy));
        }
        return nearest <= radius;
    }
};

// DWithin over retained proximity flags with the Point order declined: the
// reducer runs one lane per Point over the flags
// (contracts/prepared-point-region-reduction.md). A host device allocator
// (cugeo_geometry_cuda_context_options.device_allocator) refuses every request past its
// budget with CUGEO_GEOMETRY_CUDA_CAPACITY; at the smallest budget under which the
// reduction succeeds, the optional Point order does not fit. COUNT and SUM
// are compared with the analytic oracle at radii 0, 0.75 and 5 and their
// representable neighbours, declined and unconstrained.
void order_decline_dwithin_oracle() {
    DeclineFixture fixture;
    CUDA(cudaSetDevice(0));
    cudaStream_t producer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    auto local_options = options();
    local_options.device_allocator = &callbacks;
    {
        auto owner = create_context(local_options);
        auto points = upload(owner, fixture.points);
        auto regions = upload(owner, fixture.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto index_metadata = info(prepared);
        constexpr uint64_t points_n = DeclineFixture::point_count;
        constexpr uint64_t regions_n = DeclineFixture::region_count;

        std::vector<int64_t> values(points_n);
        std::vector<uint8_t> value_valid(points_n);
        for (uint64_t row = 0; row < points_n; ++row) {
            values[row] = int64_t(row * 7) - 50;
            value_valid[row] = row % 4 != 1;
        }
        Device device_values(values.size() * sizeof(int64_t));
        Device device_value_valid(value_valid.size());
        CUDA(cudaMemcpyAsync(device_values.pointer, values.data(),
                             values.size() * sizeof(int64_t),
                             cudaMemcpyHostToDevice, producer));
        CUDA(cudaMemcpyAsync(device_value_valid.pointer, value_valid.data(),
                             value_valid.size(), cudaMemcpyHostToDevice,
                             producer));
        std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 2> specs;
        for (auto& spec : specs)
            spec = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
        specs[0].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
        specs[0].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
        specs[1].kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64;
        specs[1].validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;
        specs[1].values = static_cast<const int64_t*>(device_values.pointer);
        specs[1].values_bytes = values.size() * sizeof(int64_t);
        specs[1].validity =
            static_cast<const uint8_t*>(device_value_valid.pointer);
        specs[1].validity_bytes = value_valid.size();

        struct Outcome {
            cugeo_geometry_cuda_status status;
            cugeo_geometry_cuda_point_region_reduction_telemetry telemetry;
        };
        // One reduction at `radius`, compared with the oracle when it succeeds.
        const auto reduce = [&](double radius) {
            auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
            request.spatial = descriptor<cugeo_geometry_cuda_prepared_request>();
            request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
            request.spatial.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
            request.spatial.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
            request.spatial.left_count = points_n;
            request.spatial.expected_region_identity =
                index_metadata.region_identity;
            request.spatial.expected_key_version_hi =
                index_metadata.key_version_hi;
            request.spatial.expected_key_version_lo =
                index_metadata.key_version_lo;
            request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
            request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
            request.spatial.radius.scalar_validity = 1;
            request.spatial.radius.scalar_value = radius;
            request.spatial.radius.count = 1;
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
            Outcome outcome{
                CUGEO_GEOMETRY_CUDA_SUCCESS,
                descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>()};
            cugeo_geometry_cuda_result* raw = nullptr;
            outcome.status = cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                owner.get(), points.get(), prepared.get(), &request, &raw,
                &outcome.telemetry, nullptr, &diagnostic);
            // A refused mandatory allocation fails the call with CAPACITY.
            EXPECT(outcome.status == CUGEO_GEOMETRY_CUDA_SUCCESS ||
                   (outcome.status == CUGEO_GEOMETRY_CUDA_CAPACITY && !raw));
            if (outcome.status != CUGEO_GEOMETRY_CUDA_SUCCESS) return outcome;
            result output(raw);
            std::vector<uint64_t> rows(regions_n);
            std::vector<int64_t> got_values(2 * regions_n);
            std::vector<uint64_t> got_counts(2 * regions_n);
            std::vector<uint8_t> got_validity(2 * regions_n);
            check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
                      output.get(), rows.data(), got_values.data(),
                      got_counts.data(), got_validity.data(), 2, regions_n,
                      &diagnostic),
                  diagnostic);
            for (uint64_t region = 0; region < regions_n; ++region) {
                EXPECT(rows[region] == region);
                uint64_t count = 0, valid = 0;
                int64_t sum = 0;
                for (uint64_t row = 0; row < points_n; ++row) {
                    if (!fixture.within(row, region, radius)) continue;
                    ++count;
                    if (value_valid[row]) {
                        ++valid;
                        sum += values[row];
                    }
                }
                EXPECT(got_values[region] == int64_t(count) &&
                       got_counts[region] == count &&
                       got_validity[region] == 1);
                EXPECT(got_values[regions_n + region] == sum &&
                       got_counts[regions_n + region] == valid &&
                       got_validity[regions_n + region] == (valid != 0));
            }
            return outcome;
        };

        const std::array<double, 6> radii = {
            0.,   std::nextafter(.75, 0.), .75,
            std::nextafter(.75, 1.),       std::nextafter(5., 0.), 5.};
        for (const auto radius : radii) {
            // Unconstrained: the retained flags (built by the first call)
            // and the Point order give Point groups.
            allocator.budget = UINT64_MAX;
            const auto open = reduce(radius);
            EXPECT(open.status == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                   open.telemetry.point_order_pages == 1 &&
                   open.telemetry.branch ==
                       CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);

            // The smallest budget, in 256-byte allocator granules, under
            // which the reduction succeeds.
            uint64_t refused = allocator.live, admitted = allocator.peak;
            EXPECT(refused < admitted);
            allocator.budget = refused;
            EXPECT(reduce(radius).status == CUGEO_GEOMETRY_CUDA_CAPACITY);
            while (admitted - refused > 256) {
                const auto budget = refused + (admitted - refused) / 512 * 256;
                allocator.budget = budget;
                (reduce(radius).status == CUGEO_GEOMETRY_CUDA_SUCCESS ? admitted : refused) =
                    budget;
            }
            allocator.budget = admitted;
            const auto tight = reduce(radius);
            // The order was dropped (api.h, point_order_declines) and DWithin
            // ran one lane per Point (contracts/prepared-point-region-reduction.md).
            EXPECT(tight.status == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                   tight.telemetry.point_order_pages == 0 &&
                   tight.telemetry.point_order_declines == 1 &&
                   tight.telemetry.branch ==
                       CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC);
        }
        allocator.budget = UINT64_MAX;
    }
    CUDA(cudaStreamDestroy(producer));
}

}  // namespace point_region_reduction_fixture
