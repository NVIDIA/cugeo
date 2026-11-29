// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_region_selection_create_device: device row IDs -> the full-extent
// all-valid Boolean mask cugeo_geometry_cuda_index_prepare_selected consumes, and the pair
// cursor over the selected index in both SQL operand orders.
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "row_ordinal_index.hpp"

#include <array>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);

    return value;
}

void check(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
}

void driver(CUresult status, const char* what) {
    if (status != CUDA_SUCCESS) throw std::runtime_error(std::string("CUDA driver: ") + what);
}

struct GeometryOwner {
    cugeo_geometry_cuda_geometry* value{};
    ~GeometryOwner() { cugeo_geometry_cuda_geometry_release(value); }
};
struct ResultOwner {
    cugeo_geometry_cuda_result* value{};
    ~ResultOwner() { cugeo_geometry_cuda_result_release(value); }
};
struct ContextOwner {
    cugeo_geometry_cuda_context* value{};
    ~ContextOwner() { cugeo_geometry_cuda_context_release(value); }
};
struct IndexOwner {
    cugeo_geometry_cuda_index* value{};
    ~IndexOwner() { cugeo_geometry_cuda_index_release(value); }
};
struct CursorOwner {
    cugeo_geometry_cuda_pair_cursor* value{};
    ~CursorOwner() { cugeo_geometry_cuda_pair_cursor_release(value); }
};
struct JobOwner {
    cugeo_geometry_cuda_job* value{};
    ~JobOwner() { cugeo_geometry_cuda_job_release(value); }
};

using Pairs = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

cugeo_geometry_cuda_context_options context_options() {
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = UINT64_C(256) * 1024 * 1024;

    options.host_output_bytes = 1024 * 1024;
    options.output_rows = 1024;
    options.point_tile = 128;
    options.work_per_launch = 128;
    return options;
}

// Five unit-free squares: region r covers [10r, 10r+2]^2.
constexpr std::uint64_t kRegions = 5;
struct RegionStorage {
    std::array<double, 4 * 5 * kRegions> coordinates{};
    std::array<std::uint8_t, kRegions> states{}, families{}, dimensions{};
    std::array<std::uint64_t, kRegions + 1> row_parts{}, part_rings{}, ring_coordinates{};
    RegionStorage() {
        for (std::uint64_t r = 0; r < kRegions; ++r) {
            const double lo = 10.0 * r, hi = lo + 2.0;
            const double ring[5][2] = {{lo, lo}, {hi, lo}, {hi, hi}, {lo, hi}, {lo, lo}};
            for (int v = 0; v < 5; ++v) {
                coordinates[4 * (5 * r + v)] = ring[v][0];
                coordinates[4 * (5 * r + v) + 1] = ring[v][1];
            }
            states[r] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
            families[r] = 3;
            dimensions[r] = CUGEO_GEOMETRY_CUDA_XY;
        }
        for (std::uint64_t r = 0; r <= kRegions; ++r) {
            row_parts[r] = part_rings[r] = r;
            ring_coordinates[r] = 5 * r;
        }
    }
    cugeo_geometry_cuda_geometry_desc desc(std::uint64_t identity) const {
        auto result = descriptor<cugeo_geometry_cuda_geometry_desc>();
        result.kind = CUGEO_GEOMETRY_CUDA_REGION;
        result.rows = result.parts = result.rings = kRegions;
        result.vertices = 5 * kRegions;
        result.coordinate_stride_bytes = 4 * sizeof(double);
        result.coordinates_bytes = sizeof(coordinates);
        result.states_bytes = result.dimensions_bytes = result.families_bytes = kRegions;
        result.row_parts_bytes = result.part_rings_bytes = result.ring_coordinates_bytes =
            (kRegions + 1) * sizeof(std::uint64_t);
        result.coordinates = coordinates.data();
        result.states = states.data();
        result.families = families.data();
        result.dimensions = dimensions.data();
        result.row_parts = row_parts.data();
        result.part_rings = part_rings.data();
        result.ring_coordinates = ring_coordinates.data();
        result.identity.hi = result.identity.assurance_hi = identity;
        result.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        result.identity.srid = 3857;
        return result;
    }
};

// Point p lies inside region kPointRegion[p] (UINT64_MAX: in none).
constexpr std::uint64_t kNone = UINT64_MAX;
constexpr std::array<std::uint64_t, 9> kPointRegion{0, 1, 2, 3, 4, 0, kNone, 2, 3};
struct PointStorage {
    std::array<double, 4 * kPointRegion.size()> coordinates{};
    std::array<std::uint8_t, kPointRegion.size()> states{}, dimensions{};
    PointStorage() {
        for (std::size_t p = 0; p < kPointRegion.size(); ++p) {
            const double base = kPointRegion[p] == kNone ? 100.0 : 10.0 * kPointRegion[p];
            coordinates[4 * p] = base + 0.5 + 0.1 * (p % 3);
            coordinates[4 * p + 1] = base + 1.0;
            states[p] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
            dimensions[p] = CUGEO_GEOMETRY_CUDA_XY;
        }
    }
    cugeo_geometry_cuda_geometry_desc desc(std::uint64_t identity) const {
        auto result = descriptor<cugeo_geometry_cuda_geometry_desc>();
        result.kind = CUGEO_GEOMETRY_CUDA_POINT;
        result.rows = result.vertices = kPointRegion.size();
        result.coordinate_stride_bytes = 4 * sizeof(double);
        result.coordinates_bytes = sizeof(coordinates);
        result.states_bytes = result.dimensions_bytes = kPointRegion.size();
        result.coordinates = coordinates.data();
        result.states = states.data();
        result.dimensions = dimensions.data();
        result.identity.hi = result.identity.assurance_hi = identity;
        result.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        result.identity.srid = 3857;
        return result;
    }
};

struct Fixture {
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    ContextOwner context;
    RegionStorage region_storage;
    PointStorage point_storage;
    GeometryOwner regions, points;
    CUcontext native{}, previous{};
    int32_t ordinal = -1;
    CUstream producer{};
    CUdeviceptr device_rows{};
    static constexpr std::size_t kRowCapacity = 16;

    Fixture() {
        auto options = context_options();
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context.value, &diagnostic), diagnostic);
        auto region_desc = region_storage.desc(501);
        check(cugeo_geometry_cuda_geometry_upload(context.value, &region_desc, &regions.value, &diagnostic),
              diagnostic);
        auto point_desc = point_storage.desc(502);
        check(cugeo_geometry_cuda_geometry_upload(context.value, &point_desc, &points.value, &diagnostic),
              diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(context.value, &native, &ordinal, &diagnostic),
              diagnostic);
        driver(cuCtxGetCurrent(&previous), "current context");
        driver(cuCtxSetCurrent(native), "bind context");
        driver(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING), "producer stream");
        driver(cuMemAlloc(&device_rows, kRowCapacity * sizeof(std::uint64_t)), "row alloc");
    }
    ~Fixture() {
        cuCtxSetCurrent(native);
        if (device_rows) cuMemFree(device_rows);
        if (producer) cuStreamDestroy(producer);
        cuCtxSetCurrent(previous);
    }

    // Uploads on the producer stream without synchronizing: the SDK call must
    // order itself after producer_stream.
    cugeo_geometry_cuda_cuda_row_selection_desc selection(const std::vector<std::uint64_t>& rows) {
        expect(rows.size() <= kRowCapacity, "test row capacity");
        if (!rows.empty())
            driver(cuMemcpyHtoDAsync(device_rows, rows.data(), rows.size() * sizeof(rows[0]),
                                     producer),
                   "row upload");
        auto result = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
        result.count = rows.size();
        result.rows = rows.empty() ? nullptr : reinterpret_cast<const std::uint64_t*>(device_rows);
        result.rows_bytes = rows.size() * sizeof(std::uint64_t);
        result.cuda_context = native;
        result.producer_stream = producer;
        result.device_ordinal = ordinal;
        return result;
    }

    std::vector<std::uint8_t> mask_values(cugeo_geometry_cuda_result* mask) {
        auto info = descriptor<cugeo_geometry_cuda_result_info>();
        check(cugeo_geometry_cuda_result_get_info(mask, &info, &diagnostic), diagnostic);
        expect(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS && info.length == kRegions &&
                   info.capacity == kRegions,
               "mask metadata: BOOLEANS, length == capacity == region rows");
        std::vector<std::uint8_t> values(kRegions), validity(kRegions);
        check(cugeo_geometry_cuda_result_copy_booleans_host(mask, values.data(), validity.data(), kRegions,
                                              &diagnostic),
              diagnostic);
        expect(std::all_of(validity.begin(), validity.end(), [](auto v) { return v == 1; }),
               "mask validity must be all 1");
        return values;
    }
};

Pairs drain(Fixture& f, cugeo_geometry_cuda_index* index, std::uint32_t operation, std::uint32_t order,
            std::uint64_t left_offset, std::uint64_t left_count) {
    auto index_info = descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(index, &index_info, &f.diagnostic), f.diagnostic);
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = operation;
    request.operand_order = order;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    request.left_offset = left_offset;
    request.left_count = left_count;
    request.expected_region_identity = index_info.region_identity;
    request.expected_key_version_hi = index_info.key_version_hi;
    request.expected_key_version_lo = index_info.key_version_lo;
    CursorOwner cursor;
    check(cugeo_geometry_cuda_pair_cursor_create(f.context.value, f.points.value, index, &request,
                                   &cursor.value, nullptr, &f.diagnostic),
          f.diagnostic);
    Pairs pairs;
    for (unsigned step = 0;; ++step) {
        expect(step < 64, "pair cursor did not terminate");
        ResultOwner batch;
        check(cugeo_geometry_cuda_pair_cursor_next(cursor.value, 2, &batch.value, nullptr, &f.diagnostic),
              f.diagnostic);
        auto info = descriptor<cugeo_geometry_cuda_result_info>();
        check(cugeo_geometry_cuda_result_get_info(batch.value, &info, &f.diagnostic), f.diagnostic);
        std::vector<std::uint64_t> left(info.length), right(info.length);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.value, left.data(), right.data(), info.length,
                                           &f.diagnostic),
              f.diagnostic);
        for (std::size_t i = 0; i < left.size(); ++i) pairs.emplace_back(left[i], right[i]);
        auto cursor_info = descriptor<cugeo_geometry_cuda_pair_cursor_info>();
        check(cugeo_geometry_cuda_pair_cursor_get_info(cursor.value, &cursor_info, &f.diagnostic),
              f.diagnostic);
        if (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

void mask_contract() {
    Fixture f;
    // Unordered selection with duplicates.
    {
        auto rows = f.selection({3, 1, 3, 1, 3});
        ResultOwner mask;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &rows,
                                                   &mask.value, &stats, &f.diagnostic),
              f.diagnostic);
        expect(f.mask_values(mask.value) == std::vector<std::uint8_t>{0, 1, 0, 1, 0},
               "duplicates/unordered selection mask");
        expect(stats.output_count == kRegions && stats.primitive_calls == 1 &&
                   stats.kernel_launches == 0,
               "selection stats");
    }
    // Every row selected.
    {
        auto rows = f.selection({4, 3, 2, 1, 0});
        ResultOwner mask;
        check(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &rows,
                                                   &mask.value, nullptr, &f.diagnostic),
              f.diagnostic);
        expect(f.mask_values(mask.value) == std::vector<std::uint8_t>(kRegions, 1),
               "full selection mask");
    }
    // Empty selection: no row span, all-zero mask.
    {
        auto rows = f.selection({});
        ResultOwner mask;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &rows,
                                                   &mask.value, &stats, &f.diagnostic),
              f.diagnostic);
        expect(f.mask_values(mask.value) == std::vector<std::uint8_t>(kRegions, 0),
               "empty selection mask");
        expect(stats.primitive_calls == 0 && stats.output_count == kRegions,
               "empty selection stats");
    }
    // Out of range: the earliest offending position is named; nothing published.
    {
        auto rows = f.selection({1, 2, 9, 5, 0});
        cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        expect(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &rows,
                                                    &rejected, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   rejected == nullptr,
               "out-of-range row must be BAD_DESCRIPTOR with no result");
        const std::string message = f.diagnostic.message;
        expect(message.find("row 9") != std::string::npos &&
                   message.find("position 2") != std::string::npos,
               "out-of-range diagnostic must name row and position: " + message);
    }
    // Row == extent is out of range (exclusive bound).
    {
        auto rows = f.selection({kRegions});
        cugeo_geometry_cuda_result* rejected = nullptr;
        expect(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &rows,
                                                    &rejected, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   !rejected &&
                   std::string(f.diagnostic.message).find("position 0") != std::string::npos,
               "row == extent must be rejected");
    }
    // Descriptor shape.
    {
        auto rows = f.selection({1, 2});
        cugeo_geometry_cuda_result* rejected = nullptr;
        auto bad = rows;
        bad.rows_bytes = 8;
        expect(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &bad,
                                                    &rejected, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
               "row span extent mismatch");
        bad = rows;
        bad.rows = nullptr;
        expect(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &bad,
                                                    &rejected, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
               "missing row span");
        bad = rows;
        bad.flags = 1;
        expect(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &bad,
                                                    &rejected, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
               "unknown flags");
        bad = rows;
        bad.reserved[2] = 1;
        expect(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &bad,
                                                    &rejected, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
               "nonzero reserved");
        expect(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &rows,
                                                    nullptr, nullptr, &f.diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
               "missing output");
        // Point geometry selects over its own rows (the extent is its row count).
        {
            constexpr std::uint64_t points = kPointRegion.size();
            auto point_rows = f.selection({points - 1, 2});
            ResultOwner mask;
            check(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.points.value,
                                                       &point_rows, &mask.value, nullptr,
                                                       &f.diagnostic),
                  f.diagnostic);
            auto info = descriptor<cugeo_geometry_cuda_result_info>();
            check(cugeo_geometry_cuda_result_get_info(mask.value, &info, &f.diagnostic), f.diagnostic);
            std::vector<std::uint8_t> values(points), validity(points);
            expect(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS && info.length == points,
                   "Point selection mask spans the point rows");
            check(cugeo_geometry_cuda_result_copy_booleans_host(mask.value, values.data(), validity.data(),
                                                  points, &f.diagnostic),
                  f.diagnostic);
            std::vector<std::uint8_t> expected(points, 0);
            expected[2] = expected[points - 1] = 1;
            expect(values == expected, "Point selection mask");
            auto beyond = f.selection({points});
            expect(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.points.value,
                                                        &beyond, &rejected, nullptr,
                                                        &f.diagnostic) ==
                           CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
                   "Point row == extent must be rejected");
        }
        // Owner checks: device ordinal, CUDA context, legacy stream.
        bad = rows;
        ++bad.device_ordinal;
        expect(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &bad,
                                                    &rejected, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !rejected,
               "device ordinal mismatch");
        bad = rows;
        bad.producer_stream = CU_STREAM_LEGACY;
        expect(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &bad,
                                                    &rejected, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
               "legacy default stream");
        // A stream and context from a foreign (non-primary) CUDA context.
        CUdevice device{};
        driver(cuDeviceGet(&device, f.ordinal), "device");
        CUcontext foreign{};
        driver(cuCtxCreate(&foreign, nullptr, 0, device), "foreign context");
        CUstream foreign_stream{};
        driver(cuStreamCreate(&foreign_stream, CU_STREAM_NON_BLOCKING), "foreign stream");
        driver(cuCtxSetCurrent(f.native), "rebind");
        bad = rows;
        bad.producer_stream = foreign_stream;
        const auto stream_status = cugeo_geometry_cuda_region_selection_create_device(
            f.context.value, f.regions.value, &bad, &rejected, nullptr, &f.diagnostic);
        bad = rows;
        bad.cuda_context = foreign;
        const auto context_status = cugeo_geometry_cuda_region_selection_create_device(
            f.context.value, f.regions.value, &bad, &rejected, nullptr, &f.diagnostic);
        driver(cuCtxSetCurrent(foreign), "foreign bind");
        cuStreamDestroy(foreign_stream);
        driver(cuCtxDestroy(foreign), "foreign destroy");
        driver(cuCtxSetCurrent(f.native), "rebind");
        expect(stream_status == CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !rejected, "foreign producer stream");
        expect(context_status == CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !rejected, "foreign CUDA context");
        // Geometry owned by another SDK context.
        auto options = context_options();
        ContextOwner other;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &other.value, &f.diagnostic), f.diagnostic);
        expect(cugeo_geometry_cuda_region_selection_create_device(other.value, f.regions.value, &rows,
                                                    &rejected, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !rejected,
               "geometry of another context");
    }
}

void selected_pairs() {
    Fixture f;
    const auto keys = row_ordinal_index::keys(kRegions);

    // Selected original region rows {1, 3}, given unordered with a duplicate.
    auto rows = f.selection({3, 1, 3});
    ResultOwner mask;
    check(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &rows,
                                               &mask.value, nullptr, &f.diagnostic),
          f.diagnostic);
    IndexOwner index;
    auto telemetry = descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
    check(cugeo_geometry_cuda_index_prepare_selected(f.context.value, f.regions.value, mask.value, &keys,
                                       &index.value, &telemetry, nullptr, &f.diagnostic),
          f.diagnostic);
    auto index_info = descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(index.value, &index_info, &f.diagnostic), f.diagnostic);
    expect(index_info.rows == 2 && telemetry.input_rows == kRegions &&
               telemetry.selected_rows == 2,
           "selected index covers the two selected regions");

    constexpr std::uint64_t points = kPointRegion.size();
    // Every (point, region) pair with the point inside a selected region.
    Pairs point_region;
    for (std::uint64_t p = 0; p < points; ++p)
        if (kPointRegion[p] == 1 || kPointRegion[p] == 3) point_region.emplace_back(p, kPointRegion[p]);
    std::sort(point_region.begin(), point_region.end());
    Pairs region_point;
    for (auto [p, r] : point_region) region_point.emplace_back(r, p);
    std::sort(region_point.begin(), region_point.end());
    expect(point_region == Pairs{{1, 1}, {3, 3}, {8, 3}}, "oracle sanity");

    // SQL ST_Within(point, region): left = Points, ids (point row, ORIGINAL region row).
    expect(drain(f, index.value, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_POINT_REGION, 0, points) == point_region,
           "POINT_REGION Within emits (point, original region) for selected regions only");
    // POINT_REGION: left_offset/left_count window the Point rows; ids stay original.
    expect(drain(f, index.value, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_POINT_REGION, 2, 2) == Pairs{{3, 3}},
           "POINT_REGION left window is a Point row range");

    // SQL ST_Contains(region, point): left = Regions, ids (ORIGINAL region row, point row).
    expect(drain(f, index.value, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_REGION_POINT, 0, index_info.rows) ==
               region_point,
           "REGION_POINT Contains emits (original region, point) for selected regions only");
    // REGION_POINT: the left window indexes the PREPARED (compacted) region
    // positions [0, index rows), not original region rows; the Point side is
    // always the complete Point geometry.
    expect(drain(f, index.value, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_REGION_POINT, 1, 1) ==
               Pairs{{3, 3}, {3, 8}},
           "REGION_POINT left window is a compacted selected-region range (position 1 = row 3)");
    expect(drain(f, index.value, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_REGION_POINT, 0, 1) == Pairs{{1, 1}},
           "REGION_POINT left window position 0 = original row 1");
    {
        auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
        request.operation = CUGEO_GEOMETRY_CUDA_CONTAINS;
        request.operand_order = CUGEO_GEOMETRY_CUDA_REGION_POINT;
        request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
        request.left_count = index_info.rows + 1;  // within the 5 original rows
        request.expected_region_identity = index_info.region_identity;
        request.expected_key_version_hi = index_info.key_version_hi;
        request.expected_key_version_lo = index_info.key_version_lo;
        cugeo_geometry_cuda_pair_cursor* rejected = nullptr;
        expect(cugeo_geometry_cuda_pair_cursor_create(f.context.value, f.points.value, index.value, &request,
                                        &rejected, nullptr, &f.diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
               "REGION_POINT left domain is bounded by the prepared (selected) region count");
    }
    // Operation duality: Within/POINT_REGION and Contains/REGION_POINT agree.
    Pairs swapped;
    for (auto [r, p] : drain(f, index.value, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_REGION_POINT, 0,
                             index_info.rows))
        swapped.emplace_back(p, r);
    std::sort(swapped.begin(), swapped.end());
    expect(swapped == point_region, "operand orders agree after swapping ids");

    // An empty selection prepares an empty index; the cursor emits nothing.
    auto none = f.selection({});
    ResultOwner empty_mask;
    check(cugeo_geometry_cuda_region_selection_create_device(f.context.value, f.regions.value, &none,
                                               &empty_mask.value, nullptr, &f.diagnostic),
          f.diagnostic);
    IndexOwner empty_index;
    check(cugeo_geometry_cuda_index_prepare_selected(f.context.value, f.regions.value, empty_mask.value, &keys,
                                       &empty_index.value, nullptr, nullptr, &f.diagnostic),
          f.diagnostic);
    expect(drain(f, empty_index.value, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_POINT_REGION, 0, points).empty() &&
               drain(f, empty_index.value, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_REGION_POINT, 0, 0).empty(),
           "empty selection emits no pairs");
}

void selected_existence() {
    Fixture f;
    const std::array<std::uint8_t,5> states{CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_EMPTY,CUGEO_GEOMETRY_CUDA_NULL,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY};
    const std::array<std::uint8_t,5> dimensions{},families{3,3,3,3,3},key_valid{1,1,0,1,1};
    const std::array<std::uint64_t,6> rows{0,1,1,1,2,3};
    const std::array<std::uint64_t,4> parts{0,1,2,3},rings{0,5,10,15};
    const std::array<std::int64_t,5> key_values{10,11,12,7,7};
    std::array<double,60> coordinates{};
    for(unsigned box=0;box<3;++box) {
        const double lo=box==0 ? 100.:0.,hi=lo+2.;
        const double corners[5][2]={{lo,lo},{hi,lo},{hi,hi},{lo,hi},{lo,lo}};
        for(unsigned vertex=0;vertex<5;++vertex) {
            coordinates[4*(5*box+vertex)]=corners[vertex][0];
            coordinates[4*(5*box+vertex)+1]=corners[vertex][1];
        }
    }
    auto region_desc=descriptor<cugeo_geometry_cuda_geometry_desc>();region_desc.kind=CUGEO_GEOMETRY_CUDA_REGION;
    region_desc.rows=5;region_desc.parts=region_desc.rings=3;region_desc.vertices=15;region_desc.coordinate_stride_bytes=32;
    region_desc.coordinates=coordinates.data();region_desc.coordinates_bytes=sizeof(coordinates);
    region_desc.states=states.data();region_desc.dimensions=dimensions.data();region_desc.families=families.data();
    region_desc.states_bytes=region_desc.dimensions_bytes=region_desc.families_bytes=states.size();
    region_desc.row_parts=rows.data();region_desc.part_rings=parts.data();region_desc.ring_coordinates=rings.data();
    region_desc.row_parts_bytes=sizeof(rows);region_desc.part_rings_bytes=sizeof(parts);region_desc.ring_coordinates_bytes=sizeof(rings);
    region_desc.identity.hi=region_desc.identity.assurance_hi=601;region_desc.identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;region_desc.identity.srid=3857;
    GeometryOwner regions,points,empty_points;
    check(cugeo_geometry_cuda_geometry_upload(f.context.value,&region_desc,&regions.value,&f.diagnostic),f.diagnostic);
    const std::array<double,12> point_xy{0,0,0,0,0,0,0,0,1,1,0,0};
    const std::array<std::uint8_t,3> point_states{CUGEO_GEOMETRY_CUDA_NULL,CUGEO_GEOMETRY_CUDA_EMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY},point_dimensions{};
    auto point_desc=descriptor<cugeo_geometry_cuda_geometry_desc>();point_desc.kind=CUGEO_GEOMETRY_CUDA_POINT;point_desc.rows=point_desc.vertices=3;
    point_desc.coordinate_stride_bytes=32;point_desc.coordinates=point_xy.data();point_desc.coordinates_bytes=sizeof(point_xy);
    point_desc.states=point_states.data();point_desc.dimensions=point_dimensions.data();point_desc.states_bytes=point_desc.dimensions_bytes=3;
    point_desc.identity.hi=point_desc.identity.assurance_hi=602;point_desc.identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;point_desc.identity.srid=3857;
    check(cugeo_geometry_cuda_geometry_upload(f.context.value,&point_desc,&points.value,&f.diagnostic),f.diagnostic);
    const auto nonempty_point_desc = point_desc;
    point_desc.rows=point_desc.vertices=point_desc.coordinates_bytes=point_desc.states_bytes=point_desc.dimensions_bytes=0;
    point_desc.coordinates=nullptr;point_desc.states=point_desc.dimensions=nullptr;
    point_desc.identity.hi=point_desc.identity.assurance_hi=603;
    check(cugeo_geometry_cuda_geometry_upload(f.context.value,&point_desc,&empty_points.value,&f.diagnostic),f.diagnostic);
    auto keys=descriptor<cugeo_geometry_cuda_group_keys>();keys.rows=5;keys.values=key_values.data();keys.validity=key_valid.data();keys.version_hi=604;
    const auto saved_points=f.points.value;f.points.value=points.value;
    struct Restore {GeometryOwner& target;cugeo_geometry_cuda_geometry* saved;~Restore(){target.value=saved;}} restore{f.points,saved_points};
    auto request_for=[&](cugeo_geometry_cuda_index* index,std::uint32_t order,std::uint64_t first,std::uint64_t count,std::uint32_t consumer) {
        auto info=descriptor<cugeo_geometry_cuda_index_info>();check(cugeo_geometry_cuda_index_get_info(index,&info,&f.diagnostic),f.diagnostic);
        auto request=descriptor<cugeo_geometry_cuda_prepared_request>();request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;request.operand_order=order;
        request.left_offset=first;request.left_count=count;request.consumer=consumer;request.expected_region_identity=info.region_identity;
        request.expected_key_version_hi=info.key_version_hi;request.expected_key_version_lo=info.key_version_lo;return request;
    };
    auto evaluate=[&](cugeo_geometry_cuda_index* index,cugeo_geometry_cuda_geometry* source,cugeo_geometry_cuda_prepared_request request,bool submitted,ResultOwner& out) {
        if(submitted) {
            JobOwner job;check(cugeo_geometry_cuda_execute_prepared_submit(f.context.value,source,index,&request,&job.value,&f.diagnostic),f.diagnostic);
            check(cugeo_geometry_cuda_job_wait(job.value,UINT64_MAX,&f.diagnostic),f.diagnostic);
            check(cugeo_geometry_cuda_job_get_result(job.value,&out.value,&f.diagnostic),f.diagnostic);
        } else check(cugeo_geometry_cuda_execute_prepared(f.context.value,source,index,&request,&out.value,nullptr,&f.diagnostic),f.diagnostic);
    };
    auto copy=[&](ResultOwner const& out) {
        auto info=descriptor<cugeo_geometry_cuda_result_info>();check(cugeo_geometry_cuda_result_get_info(out.value,&info,&f.diagnostic),f.diagnostic);
        expect(info.kind==CUGEO_GEOMETRY_CUDA_RESULT_SELECTION,"selected existence publishes typed row IDs");
        std::vector<std::uint64_t> ids(info.length);
        if(info.length)expect(cugeo_geometry_cuda_result_copy_selection_host(out.value,ids.data(),info.length-1,&f.diagnostic)==CUGEO_GEOMETRY_CUDA_CAPACITY,
                              "short row-copy capacity is a resource refusal");
        check(cugeo_geometry_cuda_result_copy_selection_host(out.value,ids.data(),ids.size(),&f.diagnostic),f.diagnostic);return ids;
    };
    struct Case {std::uint64_t first,count;std::vector<std::uint64_t> exists,absent;Pairs pairs;};
    // EMPTY1, NULL2 and square3 are selected; only Point2=(1,1) is inside square3.
    const std::vector<Case> cases{{0,3,{3},{1,2},{{3,2}}},{1,2,{3},{2},{{3,2}}},
                                 {0,1,{},{1},{}},{1,1,{},{2},{}},{2,1,{3},{},{{3,2}}},{3,0,{},{},{}}};
    for(auto const& selected:std::vector<std::vector<std::uint64_t>>{{3,1,2,1},{1,3},{4,2,3,1,4},{0,1,2,3,4},{}}) {
        auto selection=f.selection(selected);ResultOwner mask;IndexOwner index;
        check(cugeo_geometry_cuda_region_selection_create_device(f.context.value,regions.value,&selection,&mask.value,nullptr,&f.diagnostic),f.diagnostic);
        check(cugeo_geometry_cuda_index_prepare_selected(f.context.value,regions.value,mask.value,&keys,&index.value,nullptr,nullptr,&f.diagnostic),f.diagnostic);
        auto info=descriptor<cugeo_geometry_cuda_index_info>();check(cugeo_geometry_cuda_index_get_info(index.value,&info,&f.diagnostic),f.diagnostic);
        if(selected.size()==4) {
            for(auto const& item:cases) {
                expect(drain(f,index.value,CUGEO_GEOMETRY_CUDA_INTERSECTS,CUGEO_GEOMETRY_CUDA_REGION_POINT,item.first,item.count)==item.pairs,
                       "selected compact-window pair bag uses original rows before selections");
                for(bool submitted:{false,true})for(std::uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
                    ResultOwner out;evaluate(index.value,points.value,request_for(index.value,CUGEO_GEOMETRY_CUDA_REGION_POINT,item.first,item.count,consumer),submitted,out);
                    expect(copy(out)==(consumer==CUGEO_GEOMETRY_CUDA_EXISTS ? item.exists:item.absent),"selected compact-window existence returns original IDs");
                }
            }
        }
        if(selected.size()==2) {
            const std::vector<Case> sparse_cases{{0,2,{3},{1},{{3,2}}},{1,1,{3},{},{{3,2}}},{0,1,{},{1},{}}};
            for(auto const& item:sparse_cases) {
                expect(drain(f,index.value,CUGEO_GEOMETRY_CUDA_INTERSECTS,CUGEO_GEOMETRY_CUDA_REGION_POINT,item.first,item.count)==item.pairs,
                       "sparse selected compact-window pair bag preserves original rows before selections");
                for(bool submitted:{false,true})for(std::uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
                    ResultOwner out;evaluate(index.value,points.value,request_for(index.value,CUGEO_GEOMETRY_CUDA_REGION_POINT,item.first,item.count,consumer),submitted,out);
                    expect(copy(out)==(consumer==CUGEO_GEOMETRY_CUDA_EXISTS ? item.exists:item.absent),"sparse selected existence maps the complete compact position");
                }
            }
        }
        const bool full=selected.size()==5 && selected.front()==0;
        const bool duplicate=selected.size()==5 && !full;
        const std::vector<std::uint64_t> found=selected.empty() ? std::vector<std::uint64_t>{}:duplicate || full ? std::vector<std::uint64_t>{3,4}:std::vector<std::uint64_t>{3};
        const std::vector<std::uint64_t> absent=selected.empty() ? std::vector<std::uint64_t>{}:full ? std::vector<std::uint64_t>{0,1,2}:selected.size()==2 ? std::vector<std::uint64_t>{1}:std::vector<std::uint64_t>{1,2};
        Pairs expected_pairs;for(auto row:found)expected_pairs.emplace_back(row,2);
        expect(drain(f,index.value,CUGEO_GEOMETRY_CUDA_INTERSECTS,CUGEO_GEOMETRY_CUDA_REGION_POINT,0,info.rows)==expected_pairs,"selected full original pair bag with duplicate geometry");
        for(bool submitted:{false,true})for(std::uint32_t order:{CUGEO_GEOMETRY_CUDA_POINT_REGION,CUGEO_GEOMETRY_CUDA_REGION_POINT})for(std::uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
            auto request=request_for(index.value,order,0,order==CUGEO_GEOMETRY_CUDA_POINT_REGION ? 3:info.rows,consumer);
            ResultOwner out;evaluate(index.value,points.value,request,submitted,out);
            const auto expected=order==CUGEO_GEOMETRY_CUDA_REGION_POINT ? (consumer==CUGEO_GEOMETRY_CUDA_EXISTS ? found:absent):
                consumer==CUGEO_GEOMETRY_CUDA_EXISTS ? (found.empty() ? std::vector<std::uint64_t>{}:std::vector<std::uint64_t>{2}):
                found.empty() ? std::vector<std::uint64_t>{0,1,2}:std::vector<std::uint64_t>{0,1};
            expect(copy(out)==expected,"selected existence respects SQL operand identity and declared domain");
            if(order==CUGEO_GEOMETRY_CUDA_REGION_POINT && duplicate && !submitted) {
                auto view=descriptor<cugeo_geometry_cuda_cuda_row_result_view>();cugeo_geometry_cuda_device_lease* lease=nullptr;
                check(cugeo_geometry_cuda_result_borrow_rows_device(out.value,f.producer,&view,&lease,&f.diagnostic),f.diagnostic);
                cugeo_geometry_cuda_result_release(out.value);out.value=nullptr;
                auto rows=descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();rows.count=view.length;rows.rows=view.left_rows;rows.rows_bytes=view.length*8;
                rows.cuda_context=f.native;rows.device_ordinal=f.ordinal;rows.producer_stream=f.producer;
                ResultOwner composed;check(cugeo_geometry_cuda_region_selection_create_device(f.context.value,regions.value,&rows,&composed.value,nullptr,&f.diagnostic),f.diagnostic);
                check(cugeo_geometry_cuda_device_lease_release(lease,&f.diagnostic),f.diagnostic);
                std::vector<std::uint8_t> expected_mask(5,0);for(auto row:expected)expected_mask[row]=1;
                expect(f.mask_values(composed.value)==expected_mask,"typed selection lease composes over original full extent");
                IndexOwner again;check(cugeo_geometry_cuda_index_prepare_selected(f.context.value,regions.value,composed.value,&keys,&again.value,nullptr,nullptr,&f.diagnostic),f.diagnostic);
                ResultOwner repeated;auto next=request_for(again.value,CUGEO_GEOMETRY_CUDA_REGION_POINT,0,expected.size(),consumer);
                evaluate(again.value,points.value,next,false,repeated);expect(copy(repeated)==expected,"composed selection preserves original IDs");
            }
        }
        auto no_points=request_for(index.value,CUGEO_GEOMETRY_CUDA_REGION_POINT,0,info.rows,CUGEO_GEOMETRY_CUDA_NOT_EXISTS);
        ResultOwner complement;evaluate(index.value,empty_points.value,no_points,false,complement);
        std::vector<std::uint64_t> all=found;all.insert(all.end(),absent.begin(),absent.end());std::sort(all.begin(),all.end());
        expect(copy(complement)==all,"empty Point domain complements only the declared selected regions");
        if(duplicate) {
            ResultOwner counts;evaluate(index.value,points.value,request_for(index.value,CUGEO_GEOMETRY_CUDA_REGION_POINT,0,info.rows,CUGEO_GEOMETRY_CUDA_COUNT_ROWS),false,counts);
            auto info=descriptor<cugeo_geometry_cuda_result_info>();check(cugeo_geometry_cuda_result_get_info(counts.value,&info,&f.diagnostic),f.diagnostic);
            expect(info.length==1,"equal keys aggregate both original geometry occurrences");
            std::int64_t key=0,count=0;std::uint8_t valid=0;
            check(cugeo_geometry_cuda_result_copy_counts_host(counts.value,&key,&valid,&count,1,&f.diagnostic),f.diagnostic);
            expect(valid==1 && key==7 && count==2,"duplicate geometry pair bag aggregates without losing row multiplicity");
        }
    }
    for (bool submitted : {false, true}) {
        ResultOwner retained;
        {
            Fixture owner;
            GeometryOwner source_regions, source_points;
            check(cugeo_geometry_cuda_geometry_upload(owner.context.value, &region_desc,
                                         &source_regions.value, &owner.diagnostic), owner.diagnostic);
            check(cugeo_geometry_cuda_geometry_upload(owner.context.value, &nonempty_point_desc,
                                         &source_points.value, &owner.diagnostic), owner.diagnostic);
            const std::vector<std::uint64_t> selected{1, 3};
            auto selection = owner.selection(selected);
            ResultOwner mask;
            IndexOwner index;
            check(cugeo_geometry_cuda_region_selection_create_device(owner.context.value, source_regions.value,
                                                        &selection, &mask.value, nullptr,
                                                        &owner.diagnostic), owner.diagnostic);
            check(cugeo_geometry_cuda_index_prepare_selected(owner.context.value, source_regions.value, mask.value,
                                               &keys, &index.value, nullptr, nullptr,
                                               &owner.diagnostic), owner.diagnostic);
            const auto request = request_for(index.value, CUGEO_GEOMETRY_CUDA_REGION_POINT, 1, 1, CUGEO_GEOMETRY_CUDA_EXISTS);
            if (submitted) {
                JobOwner job;
                check(cugeo_geometry_cuda_execute_prepared_submit(owner.context.value, source_points.value,
                                                     index.value, &request, &job.value,
                                                     &owner.diagnostic), owner.diagnostic);
                check(cugeo_geometry_cuda_job_wait(job.value, UINT64_MAX, &owner.diagnostic), owner.diagnostic);
                check(cugeo_geometry_cuda_job_get_result(job.value, &retained.value, &owner.diagnostic), owner.diagnostic);
            } else {
                check(cugeo_geometry_cuda_execute_prepared(owner.context.value, source_points.value, index.value,
                                            &request, &retained.value, nullptr,
                                            &owner.diagnostic), owner.diagnostic);
            }
        }
        expect(copy(retained) == std::vector<std::uint64_t>{3},
               "selected sparse-slice result survives input, index, job and context handle release");
    }
}

}  // namespace

int main() try {
    mask_contract();
    selected_pairs();
    selected_existence();
    std::cout << "region selection contracts passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "region selection contracts failed: " << error.what() << "\n";
    return 1;
}
