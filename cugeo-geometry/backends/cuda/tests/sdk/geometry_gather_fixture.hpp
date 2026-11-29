// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Input rows and public SDK setup for gather correctness and timing. Expected
// region storage is assembled from these logical inputs, without reading an SDK
// source handle. Coordinates under NULL/EMPTY Points are deliberately ignored.
#include "tests/sdk/overlay_fixture.hpp"

#include <array>
#include <cstring>

namespace gather_fixture {
using overlay_fixture::Fixture;
using overlay_fixture::Handle;
using overlay_fixture::descriptor;
using overlay_fixture::check;
using overlay_fixture::identity;
using buffer_fixture::checked;
using buffer_fixture::DeviceArray;
using Vertex = std::array<double, 4>;
using Sequence = std::vector<Vertex>;
using Member = std::vector<Sequence>;
struct LogicalRow {
    uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY, family = 1, dimension = CUGEO_GEOMETRY_CUDA_XY;
    std::vector<Member> parts;
};

inline void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct Column {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, families, dimensions;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    Column(const std::vector<LogicalRow>& rows, bool point) {
        for (const auto& row : rows) {
            states.push_back(row.state);
            families.push_back(row.family);
            dimensions.push_back(row.dimension);
            if (point) {
                const Vertex ignored{17, 19, 23, 29};
                const auto& v = row.state == CUGEO_GEOMETRY_CUDA_NONEMPTY ? row.parts.at(0).at(0).at(0) : ignored;
                coordinates.insert(coordinates.end(), v.begin(), v.end());
                continue;
            }
            for (const auto& part : row.parts) {
                for (const auto& ring : part) {
                    for (const auto& v : ring)
                        coordinates.insert(coordinates.end(), v.begin(), v.end());
                    ring_coordinates.push_back(coordinates.size() / 4);
                }
                part_rings.push_back(ring_coordinates.size() - 1);
            }
            row_parts.push_back(part_rings.size() - 1);
        }
    }
    cugeo_geometry_cuda_geometry_desc desc(bool point, cugeo_geometry_cuda_geometry_identity id) const {
        auto d = descriptor<cugeo_geometry_cuda_geometry_desc>();
        d.kind = point ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
        d.rows = states.size();
        d.vertices = coordinates.size() / 4;
        d.coordinate_stride_bytes = 32;
        d.coordinates = coordinates.data(); d.coordinates_bytes = coordinates.size() * 8;
        d.states = states.data(); d.states_bytes = states.size();
        d.dimensions = dimensions.data(); d.dimensions_bytes = dimensions.size();
        if (!point) {
            d.parts = part_rings.size() - 1; d.rings = ring_coordinates.size() - 1;
            d.families = families.data(); d.families_bytes = families.size();
            d.row_parts = row_parts.data(); d.row_parts_bytes = row_parts.size() * 8;
            d.part_rings = part_rings.data(); d.part_rings_bytes = part_rings.size() * 8;
            d.ring_coordinates = ring_coordinates.data();
            d.ring_coordinates_bytes = ring_coordinates.size() * 8;
        }
        d.identity = id;
        return d;
    }
};

inline Handle upload(Fixture& f, const std::vector<LogicalRow>& rows, bool point,
                     cugeo_geometry_cuda_geometry_identity id = identity(100)) {
    Column column(rows, point);
    const auto d = column.desc(point, id);
    Handle out;
    check(cugeo_geometry_cuda_geometry_upload(f.context, &d, &out.value, &f.diagnostic), f.diagnostic);
    return out;
}

inline cugeo_geometry_cuda_geometry_info info(Fixture& f, cugeo_geometry_cuda_geometry* g) {
    auto out = descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(f.context, g, &out, &f.diagnostic), f.diagnostic);
    return out;
}

struct Selection {
    DeviceArray<uint64_t> rows;
    DeviceArray<uint32_t> sources;
    cugeo_geometry_cuda_cuda_geometry_gather_desc desc = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    Selection(Fixture& f, const std::vector<uint64_t>& r, const std::vector<uint32_t>& s,
              cugeo_geometry_cuda_geometry_identity id = identity(900)) : rows(r, f.stream), sources(s, f.stream) {
        desc.count = r.size(); desc.rows = rows.data; desc.rows_bytes = r.size() * 8;
        desc.source_of = s.empty() ? nullptr : sources.data; desc.source_of_bytes = s.size() * 4;
        desc.identity = id; desc.cuda_context = f.native; desc.device_ordinal = f.ordinal;
        desc.producer_stream = reinterpret_cast<CUstream>(f.stream);
    }
};

inline void compare(Fixture& f, cugeo_geometry_cuda_geometry* g, const std::vector<LogicalRow>& expected,
                    cugeo_geometry_cuda_geometry_identity id = identity(900)) {
    const Column model(expected, false);
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease{};
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(g, reinterpret_cast<CUstream>(f.stream),
                                               &view, &lease, &f.diagnostic), f.diagnostic);
    checked(cudaStreamSynchronize(f.stream), "gather view ready");
    const auto compare_span = [&](const auto* p, const auto& values, const char* label) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        std::vector<T> actual(values.size());
        if (!actual.empty()) checked(cudaMemcpy(actual.data(), p, actual.size() * sizeof(T),
                                                cudaMemcpyDeviceToHost), "gather readback");
        expect(actual.empty() || std::memcmp(actual.data(), values.data(), actual.size() * sizeof(T)) == 0,
               std::string("gather input model: ") + label);
    };
    const auto& d = view.geometry;
    const auto metadata = info(f, g);
    expect(d.kind == CUGEO_GEOMETRY_CUDA_REGION && d.rows == expected.size() &&
           d.parts == model.part_rings.size() - 1 && d.rings == model.ring_coordinates.size() - 1 &&
           d.vertices == model.coordinates.size() / 4, "gather input model: extents");
    expect(std::memcmp(&d.identity, &id, sizeof(id)) == 0, "gather identity");
    uint32_t families = 0, axes = 0;
    uint64_t ringless = 0;
    for (const auto& row : expected) {
        families |= 1u << (row.family - 1); axes |= 1u << row.dimension;
        for (const auto& part : row.parts) ringless += part.empty();
    }
    expect(metadata.family_mask == families && metadata.axes_mask == axes &&
           metadata.empty_parts == ringless, "gather input model: masks/empty parts");
    compare_span(d.coordinates, model.coordinates, "coordinate bits");
    compare_span(d.states, model.states, "states");
    compare_span(d.families, model.families, "families");
    compare_span(d.dimensions, model.dimensions, "dimensions");
    compare_span(d.row_parts, model.row_parts, "row parts");
    compare_span(d.part_rings, model.part_rings, "part sequences");
    compare_span(d.ring_coordinates, model.ring_coordinates, "sequence vertices");
    check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
}

inline LogicalRow null_row() { return {CUGEO_GEOMETRY_CUDA_NULL, 3, CUGEO_GEOMETRY_CUDA_XY, {}}; }
inline LogicalRow polygon() {
    return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY,
            {{{{0,0,0,0}, {3,0,0,0}, {3,2,0,0}, {0,0,0,0}}}}};
}
}  // namespace gather_fixture
