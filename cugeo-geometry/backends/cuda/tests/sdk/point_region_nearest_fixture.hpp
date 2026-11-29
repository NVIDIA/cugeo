// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared host fixtures for the SDK nearest-cursor tests and the KNN bound
// oracle: descriptors, status checks, row builders, prepared handles, the
// fixed-k nearest request, a cursor drain and the SDK's pair distances.
// Owns no test cases.

#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "row_ordinal_index.hpp"

#include <cuda.h>

#include <cfloat>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <iterator>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace {

using Point = std::pair<double, double>;
using Ring = std::vector<Point>;
using Part = std::vector<Ring>;

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(T);

    return value;
}

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}
void expect(bool condition, const std::string& message) {
    if (!condition) fail(message);
}
void call(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic,
          const char* operation) {
    if (status)
        fail(std::string(operation) + ": " + diagnostic.message +
             " (status " + std::to_string(status) + ")");
}
uint64_t bits(double value) {
    uint64_t output = 0;
    std::memcpy(&output, &value, sizeof(output));
    return output;
}

struct PointRow {
    double x = 0;
    double y = 0;
    uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
};

struct HostPoints {
    std::vector<double> coordinates;
    std::vector<uint8_t> states;
    std::vector<uint8_t> dimensions;

    explicit HostPoints(const std::vector<PointRow>& rows) {
        for (const auto& row : rows) {
            coordinates.insert(coordinates.end(), {row.x, row.y, 0, 0});
            states.push_back(row.state);
            dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
        }
    }

    cugeo_geometry_cuda_geometry_desc geometry(uint64_t identity = 501,
                                 int32_t srid = 4326) const {
        auto out = descriptor<cugeo_geometry_cuda_geometry_desc>();
        out.kind = CUGEO_GEOMETRY_CUDA_POINT;
        out.rows = out.vertices = states.size();
        out.coordinate_stride_bytes = 32;
        out.coordinates = coordinates.empty() ? nullptr : coordinates.data();
        out.coordinates_bytes = coordinates.size() * sizeof(double);
        out.states = states.empty() ? nullptr : states.data();
        out.states_bytes = states.size();
        out.dimensions = dimensions.empty() ? nullptr : dimensions.data();
        out.dimensions_bytes = dimensions.size();
        out.identity = {identity, identity + 1, identity, identity + 1,
                        CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, srid};
        return out;
    }
};

struct RegionRow {
    uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    uint8_t family = 3;
    std::vector<Part> parts;
};

Ring rectangle(double xmin, double ymin, double xmax, double ymax) {
    return {{xmin, ymin}, {xmax, ymin}, {xmax, ymax},
            {xmin, ymax}, {xmin, ymin}};
}
RegionRow polygon(Ring shell, std::vector<Ring> holes = {}) {
    Part part;
    part.push_back(std::move(shell));
    for (auto& hole : holes) part.push_back(std::move(hole));
    return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, {std::move(part)}};
}
RegionRow multipolygon(std::vector<Ring> shells) {
    RegionRow row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, {}};
    for (auto& shell : shells) row.parts.push_back(Part{std::move(shell)});
    return row;
}
RegionRow null_polygon() { return {CUGEO_GEOMETRY_CUDA_NULL, 3, {}}; }
RegionRow empty_polygon() { return {CUGEO_GEOMETRY_CUDA_EMPTY, 3, {}}; }

struct HostRegions {
    uint32_t assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0};
    std::vector<uint64_t> part_rings{0};
    std::vector<uint64_t> ring_coordinates{0};
    std::vector<uint8_t> states;
    std::vector<uint8_t> families;
    std::vector<uint8_t> dimensions;

    explicit HostRegions(const std::vector<RegionRow>& rows) {
        for (const auto& row : rows) {
            states.push_back(row.state);
            families.push_back(row.family);
            dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            for (const auto& part : row.parts) {
                for (const auto& ring : part) {
                    for (const auto& [x, y] : ring)
                        coordinates.insert(coordinates.end(), {x, y, 0, 0});
                    ring_coordinates.push_back(coordinates.size() / 4);
                }
                part_rings.push_back(ring_coordinates.size() - 1);
            }
            row_parts.push_back(part_rings.size() - 1);
        }
    }

    cugeo_geometry_cuda_geometry_desc geometry(uint64_t identity = 701,
                                 int32_t srid = 4326) const {
        auto out = descriptor<cugeo_geometry_cuda_geometry_desc>();
        out.kind = CUGEO_GEOMETRY_CUDA_REGION;
        out.rows = states.size();
        out.parts = part_rings.size() - 1;
        out.rings = ring_coordinates.size() - 1;
        out.vertices = coordinates.size() / 4;
        out.coordinate_stride_bytes = 32;
        out.coordinates = coordinates.empty() ? nullptr : coordinates.data();
        out.coordinates_bytes = coordinates.size() * sizeof(double);
        out.states = states.empty() ? nullptr : states.data();
        out.states_bytes = states.size();
        out.dimensions = dimensions.empty() ? nullptr : dimensions.data();
        out.dimensions_bytes = dimensions.size();
        out.families = families.empty() ? nullptr : families.data();
        out.families_bytes = families.size();
        out.row_parts = row_parts.data();
        out.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
        out.part_rings = part_rings.data();
        out.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
        out.ring_coordinates = ring_coordinates.data();
        out.ring_coordinates_bytes =
            ring_coordinates.size() * sizeof(uint64_t);
        out.identity = {identity, identity + 1, identity, identity + 1,
                        assurance, srid};
        return out;
    }
};

struct Handles {
    cugeo_geometry_cuda_context* context = nullptr;
    cugeo_geometry_cuda_geometry* queries = nullptr;
    cugeo_geometry_cuda_geometry* regions = nullptr;
    cugeo_geometry_cuda_index* index = nullptr;
    Handles() = default;
    Handles(const Handles&) = delete;
    Handles& operator=(const Handles&) = delete;
    Handles(Handles&& other) noexcept
        : context(other.context),
          queries(other.queries),
          regions(other.regions),
          index(other.index) {
        other.context = nullptr;
        other.queries = nullptr;
        other.regions = nullptr;
        other.index = nullptr;
    }
    ~Handles() {
        cugeo_geometry_cuda_index_release(index);
        cugeo_geometry_cuda_geometry_release(regions);
        cugeo_geometry_cuda_geometry_release(queries);
        cugeo_geometry_cuda_context_release(context);
    }
};

Handles prepare(const HostPoints& points, const HostRegions& regions,
                uint64_t owned_bytes = 1ull << 29,
                int32_t point_srid = 4326, int32_t region_srid = 4326,
                uint64_t work_per_launch = 1024,
                uint64_t point_tile = 2,
                uint64_t host_output_bytes = 1ull << 24,
                uint64_t output_rows = 64) {
    Handles handles;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.device_ordinal = 0;
    options.owned_device_bytes = owned_bytes;

    options.host_output_bytes = host_output_bytes;
    options.output_rows = output_rows;
    options.point_tile = point_tile;
    options.work_per_launch = work_per_launch;
    call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &handles.context, &diagnostic),
         diagnostic, "context create");
    auto point_geometry = points.geometry(501, point_srid);
    call(cugeo_geometry_cuda_geometry_upload(handles.context, &point_geometry,
                               &handles.queries, &diagnostic),
         diagnostic, "query upload");
    auto region_geometry = regions.geometry(701, region_srid);
    call(cugeo_geometry_cuda_geometry_upload(handles.context, &region_geometry,
                               &handles.regions, &diagnostic),
         diagnostic, "region upload");
    call(row_ordinal_index::prepare(handles.context, handles.regions, &handles.index, nullptr,
                                    &diagnostic),
         diagnostic, "index prepare");
    return handles;
}

cugeo_geometry_cuda_point_region_nearest_request request(const Handles& handles,
                                           uint64_t first, uint64_t count,
                                           uint64_t k) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto point_info = descriptor<cugeo_geometry_cuda_geometry_info>();
    call(cugeo_geometry_cuda_geometry_get_info(handles.context, handles.queries,
                                 &point_info, &diagnostic),
         diagnostic, "query info");
    auto index_info = descriptor<cugeo_geometry_cuda_index_info>();
    call(cugeo_geometry_cuda_index_get_info(handles.index, &index_info, &diagnostic),
         diagnostic, "index info");
    auto out = descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
    out.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
    out.first_query = first;
    out.query_count = count;
    out.k = k;
    out.expected_query_identity = point_info.identity;
    out.expected_region_identity = index_info.region_identity;
    return out;
}

// The SDK's ST_Distance of every Point of `points` against every row of
// `rows` (cugeo_geometry_cuda_measure_distance_pairs_device, contracts/distance-pairs.md),
// at [query * rows.size() + target], NaN where it is NULL. Every nearest path
// publishes this value bit for bit; the call shares no index, bound or pruning
// code with the nearest cursor. The rows are measured with MISSING assurance.
std::vector<double> measured(const HostPoints& points, const std::vector<RegionRow>& rows) {
    const uint64_t targets = rows.size(), count = points.states.size() * targets;
    std::vector<double> values(count, std::nan(""));
    if (!count) return values;
    HostRegions regions(rows);
    regions.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = 1ull << 29;
    options.host_output_bytes = 1ull << 24;
    options.output_rows = 64;
    options.point_tile = 128;
    options.work_per_launch = 1024;
    struct Owned {
        cugeo_geometry_cuda_context* context = nullptr;
        cugeo_geometry_cuda_geometry* left = nullptr;
        cugeo_geometry_cuda_geometry* right = nullptr;
        std::vector<CUdeviceptr> device;
        CUstream stream = nullptr;
        bool pushed = false;
        ~Owned() {
            for (const auto pointer : device) cuMemFree(pointer);
            if (stream) cuStreamDestroy(stream);
            if (pushed) cuCtxPopCurrent(nullptr);
            cugeo_geometry_cuda_geometry_release(right);
            cugeo_geometry_cuda_geometry_release(left);
            cugeo_geometry_cuda_context_release(context);
        }
    } owned;
    call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &owned.context, &diagnostic),
         diagnostic, "measuring context create");
    const auto left = points.geometry();
    call(cugeo_geometry_cuda_geometry_upload(owned.context, &left, &owned.left, &diagnostic), diagnostic,
         "measured Point upload");
    const auto right = regions.geometry();
    call(cugeo_geometry_cuda_geometry_upload(owned.context, &right, &owned.right, &diagnostic), diagnostic,
         "measured row upload");
    CUcontext native = nullptr;
    int32_t ordinal = 0;
    call(cugeo_geometry_cuda_context_cuda_identity(owned.context, &native, &ordinal, &diagnostic), diagnostic,
         "measuring context identity");
    const auto driver = [](CUresult result, const char* what) {
        expect(result == CUDA_SUCCESS, std::string(what) + " failed");
    };
    driver(cuCtxPushCurrent(native), "measuring context push");
    owned.pushed = true;
    driver(cuStreamCreate(&owned.stream, CU_STREAM_NON_BLOCKING), "measuring stream create");
    std::vector<uint64_t> left_rows(count), right_rows(count);
    for (uint64_t pair = 0; pair < count; ++pair) {
        left_rows[pair] = pair / targets;
        right_rows[pair] = pair % targets;
    }
    const auto allocate = [&](uint64_t bytes) {
        CUdeviceptr pointer = 0;
        driver(cuMemAlloc(&pointer, bytes), "measuring allocation");
        owned.device.push_back(pointer);
        return pointer;
    };
    const auto d_left = allocate(count * 8), d_right = allocate(count * 8),
               d_values = allocate(count * 8), d_valid = allocate(count);
    // On the producer stream, which the call waits for: a synchronous upload
    // from pageable memory can return before its DMA lands, and the legacy
    // stream does not order the non-blocking stream.
    driver(cuMemcpyHtoDAsync(d_left, left_rows.data(), count * 8, owned.stream),
           "measured map upload");
    driver(cuMemcpyHtoDAsync(d_right, right_rows.data(), count * 8, owned.stream),
           "measured map upload");
    auto request = descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
    request.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
    request.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
    request.count = count;
    request.left_rows = reinterpret_cast<const uint64_t*>(d_left);
    request.left_rows_bytes = count * 8;
    request.right_rows = reinterpret_cast<const uint64_t*>(d_right);
    request.right_rows_bytes = count * 8;
    request.values = reinterpret_cast<void*>(d_values);
    request.values_bytes = count * 8;
    request.valid = reinterpret_cast<uint8_t*>(d_valid);
    request.valid_bytes = count;
    request.cuda_context = native;
    request.producer_stream = owned.stream;
    request.device_ordinal = ordinal;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    call(cugeo_geometry_cuda_measure_distance_pairs_device(owned.context, owned.left, owned.right, &request,
                                             &stats, &diagnostic),
         diagnostic, "measured distances");
    std::vector<uint8_t> valid(count);
    driver(cuMemcpyDtoH(values.data(), d_values, count * 8), "measured value download");
    driver(cuMemcpyDtoH(valid.data(), d_valid, count), "measured validity download");
    for (uint64_t pair = 0; pair < count; ++pair)
        if (!valid[pair]) values[pair] = std::nan("");
    return values;
}
std::vector<double> measured(const std::vector<PointRow>& points,
                             const std::vector<RegionRow>& rows) {
    return measured(HostPoints(points), rows);
}

struct Row {
    uint64_t query;
    uint64_t target;
    double distance;
};

std::vector<Row> drain(cugeo_geometry_cuda_point_region_nearest_cursor* cursor,
                       uint64_t capacity, uint64_t owned_limit,
                       uint64_t rejected_capacity = 0) {
    std::vector<Row> output;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    // `rejected_capacity` must exceed the context's output rows and be no
    // more than the pairs the domain can still emit (pages shrink to that).
    if (rejected_capacity) {
        auto before = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
        call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(
                 cursor, &before, &diagnostic),
             diagnostic, "info before capacity retry");
        cugeo_geometry_cuda_result* rejected =
            reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t{1});
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        const auto status = cugeo_geometry_cuda_point_region_nearest_cursor_next(
            cursor, rejected_capacity, &rejected, &stats, &diagnostic);
        expect(status == CUGEO_GEOMETRY_CUDA_CAPACITY && rejected == nullptr,
               "oversized nearest page was not retryable");
        auto after = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(
                 cursor, &after, &diagnostic),
             diagnostic, "info after capacity retry");
        expect(before.state == after.state &&
                   before.batches == after.batches &&
                   before.completed_query_rows ==
                       after.completed_query_rows &&
                   before.emitted_rows == after.emitted_rows &&
                   before.submitted_launches == after.submitted_launches,
               "capacity rejection advanced nearest continuation");
    }
    for (uint64_t calls = 0;; ++calls) {
        expect(calls < 10000, "nearest cursor made no bounded progress");
        auto cursor_info = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
        call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(
                 cursor, &cursor_info, &diagnostic),
             diagnostic, "cursor info");
        if (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        expect(cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE,
               "nearest cursor entered unexpected state");
        cugeo_geometry_cuda_result* page = nullptr;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_point_region_nearest_cursor_next(
                 cursor, capacity, &page, &stats, &diagnostic),
             diagnostic, "cursor next");
        auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
        call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic,
             "page info");
        expect(page_info.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS &&
                   page_info.length <= capacity &&
                   stats.output_count == page_info.length &&
                   stats.context_owned_device_bytes <= owned_limit,
               "nearest page shape or owned-memory bound mismatch");
        const auto begin = output.size();
        output.resize(begin + page_info.length);
        std::vector<uint64_t> queries(page_info.length),
            targets(page_info.length);
        std::vector<double> distances(page_info.length);
        call(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
                 page, queries.data(), targets.data(), distances.data(),
                 page_info.length, &diagnostic),
             diagnostic, "copy nearest pairs");
        for (uint64_t row = 0; row < page_info.length; ++row)
            output[begin + row] =
                {queries[row], targets[row], distances[row]};
        cugeo_geometry_cuda_result_release(page);
    }

    cugeo_geometry_cuda_result* terminal = nullptr;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_next(
             cursor, capacity, &terminal, nullptr, &diagnostic),
         diagnostic, "terminal next");
    auto terminal_info = descriptor<cugeo_geometry_cuda_result_info>();
    call(cugeo_geometry_cuda_result_get_info(terminal, &terminal_info, &diagnostic),
         diagnostic, "terminal page info");
    expect(terminal_info.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS &&
               !terminal_info.capacity && !terminal_info.length,
           "DONE next did not return an empty immutable nearest page");
    cugeo_geometry_cuda_result_release(terminal);
    return output;
}

}  // namespace
