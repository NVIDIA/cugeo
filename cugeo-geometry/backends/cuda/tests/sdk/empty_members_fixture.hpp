// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Retained EMPTY-member EWKB/GeoJSON answers come from
// tools/geometry_empty_members_oracle.py.

#include "geometry_spans.hpp"
#include "region_members_fixture.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace empty_members_fixture {

inline void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);

    return value;
}

inline void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
}

inline void driver(CUresult status, const char* what) {
    if (status != CUDA_SUCCESS) throw std::runtime_error(std::string("CUDA driver: ") + what);
}

using region_members::Layout;
using region_members::Member;
using region_members::Sequence;

// A row of a case (its WKT, EWKB hex and GeoJSON as the reference wrote
// them; empty for a row a test builds), or a NULL row.
struct Row : region_members::Row {
    std::string wkt, ewkb, geojson;
};

// The fixture's cases by name: the member lists of region_members::read and
// the WKT, EWKB and GeoJSON fields after each case's name.
inline std::map<std::string, Row> read_cases(const std::string& path) {
    const auto members = region_members::read(path, 1);
    std::ifstream file(path);
    expect(bool(file), "cannot read " + path);
    std::map<std::string, Row> cases;
    std::string line;
    std::getline(file, line);
    while (std::getline(file, line)) {
        const auto field = region_members::split(line, '\t');
        expect(field.size() == 8, "fixture line: " + line);
        Row row{members.at(field[0])};
        row.wkt = field[1];
        row.ewkb = field[2];
        row.geojson = field[3];
        cases[field[0]] = row;
    }
    expect(cases.size() == members.size(), path + ": cases and member lists differ");
    return cases;
}

// The identity of every geometry the tests build.
inline cugeo_geometry_cuda_geometry_identity version(std::uint64_t hi) {
    cugeo_geometry_cuda_geometry_identity identity{};
    identity.hi = hi;
    identity.lo = 849;
    identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    return identity;
}

inline std::uint32_t family_mask(const std::vector<Row>& rows) {
    std::uint32_t mask = 0;
    for (const auto& row : rows) mask |= 1u << (row.family - 1);
    return mask;
}

inline std::uint64_t empty_members(const Row& row) {
    std::uint64_t count = 0;
    for (const auto& member : row.members) count += member.empty();
    return count;
}

using cugeo::geometry::cuda::sdk_test::each_span;

using Spans = std::vector<std::vector<std::uint8_t>>;

inline Spans host_spans(cugeo_geometry_cuda_geometry_desc d) {
    Spans out;
    each_span(d, [&](const void *&pointer, std::uint64_t bytes, const char *) {
        const auto* begin = static_cast<const std::uint8_t*>(pointer);
        out.emplace_back(begin, begin + bytes);
    });
    return out;
}

struct Geometry {
    cugeo_geometry_cuda_geometry* value{};
    Geometry() = default;
    Geometry(Geometry&& other) noexcept : value(other.value) { other.value = nullptr; }
    Geometry(const Geometry&) = delete;
    ~Geometry() { cugeo_geometry_cuda_geometry_release(value); }
};

struct Fixture {
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_context* context{};
    CUcontext native{}, previous{};
    std::int32_t ordinal = -1;
    CUstream stream{};

    Fixture() {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = UINT64_C(256) * 1024 * 1024;

        options.host_output_bytes = UINT64_C(64) * 1024 * 1024;
        options.output_rows = UINT64_C(1) << 20;
        options.point_tile = 128;
        options.work_per_launch = 128;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic), diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &diagnostic), diagnostic);
        driver(cuCtxGetCurrent(&previous), "current context");
        driver(cuCtxSetCurrent(native), "bind context");
        driver(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "stream");
    }
    ~Fixture() {
        cuStreamSynchronize(stream);
        cuStreamDestroy(stream);
        cugeo_geometry_cuda_context_release(context);
        cuCtxSetCurrent(previous);
    }

    cugeo_geometry_cuda_geometry_info info(cugeo_geometry_cuda_geometry* geometry) {
        auto result = descriptor<cugeo_geometry_cuda_geometry_info>();
        check(cugeo_geometry_cuda_geometry_get_info(context, geometry, &result, &diagnostic), diagnostic);
        return result;
    }

    std::pair<cugeo_geometry_cuda_status, Geometry> upload(const cugeo_geometry_cuda_geometry_desc& d) {
        Geometry out;
        auto local = descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto status = cugeo_geometry_cuda_geometry_upload(context, &d, &out.value, &local);
        expect((status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out.value != nullptr), "upload publication");
        return {status, std::move(out)};
    }

    // Fills a geometry of `source`'s shape from its spans, host or device.
    std::pair<cugeo_geometry_cuda_status, Geometry> fill(const cugeo_geometry_cuda_geometry_desc& source) {
        Geometry out;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        auto local = descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto status = region_members::fill(context, native, ordinal, stream, source,
                                                 &out.value, &stats, &local);
        expect((status == CUGEO_GEOMETRY_CUDA_SUCCESS) == (out.value != nullptr), "fill publication");
        expect(status != CUGEO_GEOMETRY_CUDA_SUCCESS || (stats.d2h_bytes == 24 && stats.scalar_reads == 2),
               "fill validation readback");
        return {status, std::move(out)};
    }

    // The storage view of `geometry` and a host copy of its spans.
    cugeo_geometry_cuda_geometry_desc storage(cugeo_geometry_cuda_geometry* geometry, Spans* spans) {
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        cugeo_geometry_cuda_device_lease* lease{};
        check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, stream, &view, &lease, &diagnostic),
              diagnostic);
        each_span(view.geometry, [&](const void *&pointer, std::uint64_t bytes, const char *) {
            spans->emplace_back(bytes);
            if (bytes)
                driver(cuMemcpyDtoHAsync(spans->back().data(), reinterpret_cast<CUdeviceptr>(pointer),
                                         bytes, stream),
                       "download span");
        });
        driver(cuStreamSynchronize(stream), "download spans");
        check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic);
        return view.geometry;
    }
};

}  // namespace empty_members_fixture
