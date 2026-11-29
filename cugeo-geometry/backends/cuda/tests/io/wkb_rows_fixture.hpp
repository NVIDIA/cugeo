// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// SDK geometry from rows of ISO little-endian WKB (hex, empty for NULL)
// under one SRID: decoded by cugeo_geometry_cuda_geometry_decode_wkb_host, or laid out on
// the host and filled by cugeo_geometry_cuda_geometry_fill_device, an EMPTY Multi member
// as a ringless part; and device readback. Oracle tests use both paths so a
// result holds for every producer of the normalized layout.
#include "geoarrow_fixture.hpp"

#include <cuda.h>

#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace wkb_rows {
using namespace geoarrow_fixture;
using Bytes = std::vector<uint8_t>;

// One set of rows: wkb[i] is row i's hex ISO WKB, "" for NULL.
struct Rows {
    const char* name;
    int32_t srid;
    std::size_t rows;
    const char* const* wkb;
};

inline void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& d) {
    if (status) throw std::runtime_error(std::string("status ") + std::to_string(status) + ": " + d.message);
}

inline Bytes unhex(const char* text) {
    Bytes out;
    for (const char* p = text; p[0] && p[1]; p += 2) out.push_back(uint8_t(std::stoi(std::string(p, 2), nullptr, 16)));
    return out;
}

// The rows decoded from their WKB under their SRID (cugeo_geometry_cuda_geometry_decode_wkb_host,
// CUGEO_GEOMETRY_CUDA_ANY: a Point layout when every row is a Point).
inline cugeo_geometry_cuda_geometry* decode(cugeo_geometry_cuda_context* context, const Rows& set, uint64_t version) {
    Bytes payload, validity((set.rows + 7) / 8, 0);
    std::vector<int32_t> offsets{0};
    for (std::size_t i = 0; i < set.rows; ++i) {
        const auto row = unhex(set.wkb[i]);
        payload.insert(payload.end(), row.begin(), row.end());
        offsets.push_back(int32_t(payload.size()));
        if (*set.wkb[i]) validity[i / 8] |= uint8_t(1u << (i % 8));
    }
    cugeo_geometry_cuda_wkb_host_column_desc in = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_wkb_host_column_desc);
    in.kind = CUGEO_GEOMETRY_CUDA_ANY; in.rows = set.rows;
    in.payload = payload.data(); in.payload_bytes = payload.size();
    in.offsets = offsets.data(); in.offsets_bytes = offsets.size() * 4;
    in.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    in.validity = validity.data(); in.validity_bytes = validity.size();
    in.identity.hi = in.identity.assurance_hi = version; in.identity.lo = in.identity.assurance_lo = version + 7;
    in.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID; in.identity.srid = set.srid;
    cugeo_geometry_cuda_geometry* out = nullptr;
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(context, &in, &out, &stats, &d), d);
    return out;
}

inline void driver(CUresult status, const char* what) {
    if (status != CUDA_SUCCESS) throw std::runtime_error(std::string("CUDA driver: ") + what);
}

// The region layout of cugeo_geometry_cuda_geometry_desc, read from ISO little-endian WKB:
// a part per Point, LineString or Polygon row with a vertex and per Multi
// member, a sequence per Point, LineString or ring, no sequence for an EMPTY
// member, and a row NONEMPTY exactly when it holds a vertex.
struct Layout {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, dimensions, families;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    uint64_t ringless = 0;

    struct Reader {
        const Bytes& wkb;
        std::size_t at = 0;
        uint32_t u32() {
            expect(at + 4 <= wkb.size(), "WKB truncated");
            uint32_t v; std::memcpy(&v, wkb.data() + at, 4); at += 4; return v;
        }
        double f64() {
            expect(at + 8 <= wkb.size(), "WKB truncated");
            double v; std::memcpy(&v, wkb.data() + at, 8); at += 8; return v;
        }
        // The header of a (sub-)geometry: its family and WKB dimension.
        std::pair<uint32_t, uint32_t> header() {
            expect(at < wkb.size() && wkb[at] == 1, "WKB is not little-endian");
            ++at;
            const uint32_t type = u32();
            expect(type % 1000 >= 1 && type % 1000 <= 6 && type / 1000 <= 3, "WKB type");
            return {type % 1000, type / 1000};
        }
    };

    void vertex(Reader& in, uint32_t dimension) {
        double c[4]{};
        for (unsigned k = 0; k < ordinates_of(dimension); ++k) c[slot_of(dimension, k)] = in.f64();
        coordinates.insert(coordinates.end(), c, c + 4);
    }
    void sequence(Reader& in, uint32_t dimension, uint32_t vertices) {
        for (uint32_t v = 0; v < vertices; ++v) vertex(in, dimension);
        ring_coordinates.push_back(coordinates.size() / 4);
    }
    // One part of the given family, or none for an EMPTY one when `keep` is
    // false; a member is always kept, ringless when EMPTY.
    void part(Reader& in, uint32_t family, uint32_t dimension, bool keep) {
        if (family == 1) {
            const std::size_t at = in.at;
            bool empty = true;
            for (unsigned k = 0; k < ordinates_of(dimension); ++k) empty = empty && std::isnan(in.f64());
            in.at = at;
            if (empty) in.at += 8 * ordinates_of(dimension);
            else sequence(in, dimension, 1);
            if (!empty || keep) part_rings.push_back(ring_coordinates.size() - 1);
            ringless += empty && keep;
            return;
        }
        const uint32_t count = in.u32();
        if (family == 2 && count) sequence(in, dimension, count);
        if (family == 3)
            for (uint32_t r = 0; r < count; ++r) sequence(in, dimension, in.u32());
        if (count || keep) part_rings.push_back(ring_coordinates.size() - 1);
        ringless += !count && keep;
    }
    void row(const char* hex) {
        if (!*hex) {
            states.push_back(CUGEO_GEOMETRY_CUDA_NULL); dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY); families.push_back(3);
            row_parts.push_back(part_rings.size() - 1);
            return;
        }
        const auto wkb = unhex(hex);
        Reader in{wkb};
        const auto [family, dimension] = in.header();
        const uint64_t first_ring = ring_coordinates.size();
        if (family <= 3) {
            part(in, family, dimension, false);
        } else {
            const uint32_t members = in.u32();
            for (uint32_t i = 0; i < members; ++i) {
                const auto [member, member_dimension] = in.header();
                expect(member == family - 3 && member_dimension == dimension, "WKB member type");
                part(in, member, dimension, true);
            }
        }
        expect(in.at == wkb.size(), "WKB has trailing bytes");
        states.push_back(ring_coordinates.size() > first_ring ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY);
        dimensions.push_back(uint8_t(dimension)); families.push_back(uint8_t(family));
        row_parts.push_back(part_rings.size() - 1);
    }
    explicit Layout(const Rows& set) {
        for (std::size_t i = 0; i < set.rows; ++i) row(set.wkb[i]);
    }
};

// Every span of a descriptor, in descriptor order.
template <class Visit> void each_span(cugeo_geometry_cuda_geometry_desc& g, Visit&& visit) {
    visit(reinterpret_cast<const void*&>(g.coordinates), g.coordinates_bytes);
    visit(reinterpret_cast<const void*&>(g.states), g.states_bytes);
    visit(reinterpret_cast<const void*&>(g.dimensions), g.dimensions_bytes);
    visit(reinterpret_cast<const void*&>(g.families), g.families_bytes);
    visit(reinterpret_cast<const void*&>(g.row_parts), g.row_parts_bytes);
    visit(reinterpret_cast<const void*&>(g.part_rings), g.part_rings_bytes);
    visit(reinterpret_cast<const void*&>(g.ring_coordinates), g.ring_coordinates_bytes);
}

// The rows laid out on the host (Layout, CUGEO_GEOMETRY_CUDA_REGION) and filled under their SRID; *ringless
// receives its EMPTY members, which the geometry's empty_parts must equal.
inline cugeo_geometry_cuda_geometry* fill(cugeo_geometry_cuda_context* context, const Rows& set, uint64_t version,
                     uint64_t* ringless) {
    const Layout layout(set);
    *ringless = layout.ringless;
    cugeo_geometry_cuda_cuda_geometry_desc shape = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);
    auto& d = shape.geometry;
    d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
    d.kind = CUGEO_GEOMETRY_CUDA_REGION; d.rows = set.rows;
    d.parts = layout.part_rings.size() - 1; d.rings = layout.ring_coordinates.size() - 1;
    d.vertices = layout.coordinates.size() / 4; d.coordinate_stride_bytes = 32;
    d.coordinates_bytes = layout.coordinates.size() * 8;
    d.states_bytes = d.dimensions_bytes = d.families_bytes = set.rows;
    d.row_parts_bytes = layout.row_parts.size() * 8; d.part_rings_bytes = layout.part_rings.size() * 8;
    d.ring_coordinates_bytes = layout.ring_coordinates.size() * 8;
    d.identity.hi = version; d.identity.lo = version + 7; d.identity.srid = set.srid;
    d.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    for (auto family : layout.families) shape.family_mask |= 1u << (family - 1);
    for (auto dimension : layout.dimensions) shape.axes_mask |= 1u << dimension;
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    CUcontext native{}, previous{};
    int32_t ordinal = -1;
    check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &diagnostic), diagnostic);
    driver(cuCtxGetCurrent(&previous), "current context");
    driver(cuCtxSetCurrent(native), "bind context");
    CUstream stream{};
    driver(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "stream");
    shape.cuda_context = native; shape.producer_stream = stream; shape.device_ordinal = ordinal;
    std::vector<std::pair<const void*, uint64_t>> sources{
        {layout.coordinates.data(), d.coordinates_bytes}, {layout.states.data(), d.states_bytes},
        {layout.dimensions.data(), d.dimensions_bytes}, {layout.families.data(), d.families_bytes},
        {layout.row_parts.data(), d.row_parts_bytes}, {layout.part_rings.data(), d.part_rings_bytes},
        {layout.ring_coordinates.data(), d.ring_coordinates_bytes}};
    auto copy = [](void* state, const cugeo_geometry_cuda_cuda_geometry_desc* storage) {
        const auto& from = *static_cast<const std::vector<std::pair<const void*, uint64_t>>*>(state);
        auto target = storage->geometry;
        std::size_t span = 0;
        bool ok = true;
        each_span(target, [&](const void*& pointer, uint64_t bytes) {
            const auto& [data, size] = from[span++];
            ok = ok && size == bytes;
            if (ok && bytes)
                ok = cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(pointer), data, bytes,
                                       storage->producer_stream) == CUDA_SUCCESS;
        });
        return ok ? 0 : 99;
    };
    cugeo_geometry_cuda_geometry* out = nullptr;
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    const auto status = cugeo_geometry_cuda_geometry_fill_device(context, &shape, copy, &sources, &out, &stats, &diagnostic);
    driver(cuStreamSynchronize(stream), "fill stream");
    driver(cuStreamDestroy(stream), "stream destroy");
    driver(cuCtxSetCurrent(previous), "restore context");
    check(status, diagnostic);
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    check(cugeo_geometry_cuda_geometry_get_info(context, out, &info, &diagnostic), diagnostic);
    expect(info.empty_parts == layout.ringless, std::string(set.name) + ": filled empty_parts");
    return out;
}

template <class T> std::vector<T> download(const void* device, uint64_t count) {
    std::vector<T> out(count);
    if (count) cuda(cudaMemcpy(out.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}
}  // namespace wkb_rows
