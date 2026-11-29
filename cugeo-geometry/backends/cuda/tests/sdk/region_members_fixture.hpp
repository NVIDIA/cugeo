// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Captured member lists come from tools/geometry_empty_members_oracle.py.
// EMPTY Multi members are ringless parts, one sequence per other member ring.

#include "geometry_spans.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace region_members {

// A vertex's ordinates; an ordinate outside the row's dimension is 0.
struct Vertex {
    double x = 0, y = 0, z = 0, m = 0;
};
using Sequence = std::vector<Vertex>;
using Member = std::vector<Sequence>;  // no sequence: an EMPTY member

// A NULL row by default.
struct Row {
    std::uint8_t family = 3, state = CUGEO_GEOMETRY_CUDA_NULL, dimension = CUGEO_GEOMETRY_CUDA_XY;
    std::vector<Member> members;
};

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

inline std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> out;
    std::stringstream stream(text);
    for (std::string field; std::getline(stream, field, separator);) out.push_back(field);
    return out;
}

inline double number(const std::string& text) {
    std::size_t used = 0;
    const double value = std::stod(text, &used);
    require(used == text.size(), "fixture number " + text);
    return value;
}

// The row of one member list: `type` an ST_GeometryType, `empty` t or f,
// `count` the member count and `members` the `|`-separated members, each
// point's ordinates those of `dimension` (X Y, then Z and M where present).
inline Row row(const std::string& type, const std::string& empty, const std::string& count,
               const std::string& members, std::uint8_t dimension = CUGEO_GEOMETRY_CUDA_XY) {
    static const std::map<std::string, std::uint8_t> families{
        {"ST_Point", 1},      {"ST_LineString", 2},      {"ST_Polygon", 3},
        {"ST_MultiPoint", 4}, {"ST_MultiLineString", 5}, {"ST_MultiPolygon", 6}};
    require(families.count(type) && (empty == "t" || empty == "f"),
            "fixture member list: " + type + " " + empty);
    const bool z = dimension == CUGEO_GEOMETRY_CUDA_XYZ || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
    const bool m = dimension == CUGEO_GEOMETRY_CUDA_XYM || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
    Row out;
    out.family = families.at(type);
    out.state = empty == "t" ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;
    out.dimension = dimension;
    if (members != "-")
        for (const auto& member : split(members, '|')) {
            out.members.emplace_back();
            if (member == "EMPTY") continue;
            for (const auto& sequence : split(member, ';')) {
                out.members.back().emplace_back();
                for (const auto& point : split(sequence, ',')) {
                    const auto o = split(point, ' ');
                    require(o.size() == 2u + z + m, "fixture point " + point);
                    Vertex v{number(o[0]), number(o[1])};
                    if (z) v.z = number(o[2]);
                    if (m) v.m = number(o[2u + z]);
                    out.members.back().back().push_back(v);
                }
            }
        }
    require(std::to_string(out.members.size()) == count, "fixture member count of " + members);
    return out;
}

// The rows of a member-list fixture by the first field of each line, after
// `header_lines` lines.
inline std::map<std::string, Row> read(const std::string& path, int header_lines) {
    std::ifstream file(path);
    require(bool(file), "cannot read " + path);
    std::map<std::string, Row> rows;
    std::string line;
    for (int skipped = 0; skipped < header_lines; ++skipped) std::getline(file, line);
    while (std::getline(file, line)) {
        const auto field = split(line, '\t');
        const auto n = field.size();
        require(n >= 5, "fixture line: " + line);
        rows[field[0]] = row(field[n - 4], field[n - 3], field[n - 2], field[n - 1]);
    }
    require(!rows.empty(), path + " lists no row");
    return rows;
}

// A reader input of empty-members-text.tsv: its text and the reference's
// reading of it, `row` when `message` is empty, else the reference's error
// message (and `row` NULL).
struct TextCase {
    std::string text, message;
    Row row;
};

// The cases of `format` ("wkt" or "geojson") in the fixture at `path`.
inline std::vector<TextCase> read_text_cases(const std::string& path, const std::string& format) {
    static const std::map<std::string, std::uint8_t> dimensions{
        {"XY", CUGEO_GEOMETRY_CUDA_XY}, {"XYZ", CUGEO_GEOMETRY_CUDA_XYZ}, {"XYM", CUGEO_GEOMETRY_CUDA_XYM}, {"XYZM", CUGEO_GEOMETRY_CUDA_XYZM}};
    std::ifstream file(path);
    require(bool(file), "cannot read " + path);
    std::vector<TextCase> out;
    std::string line;
    std::getline(file, line);
    while (std::getline(file, line)) {
        const auto f = split(line, '\t');
        require(f.size() == 8 && (f[0] == "wkt" || f[0] == "geojson"), "fixture line: " + line);
        if (f[0] != format) continue;
        TextCase c;
        c.text = f[2];
        if (f[3] == "ok") {
            require(dimensions.count(f[1]) != 0, "fixture dimension: " + line);
            c.row = row(f[4], f[5], f[6], f[7], dimensions.at(f[1]));
        } else {
            require(!f[3].empty() && f[1] == "-" && f[7] == "-", "fixture rejection: " + line);
            c.message = f[3];
        }
        out.push_back(std::move(c));
    }
    require(!out.empty(), path + " lists no " + format + " case");
    return out;
}

// The row status the text readers give a text the reference rejects with
// `message` (the numbering CUGEO_GEOMETRY_CUDA_WKT_ROW_* and CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_* share).
inline std::uint8_t rejection_status(const std::string& message) {
    static const std::map<std::string, std::uint8_t> statuses{
        {"parse error - invalid geometry", CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED},
        {"Dimensions mismatch in lwcollection", CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION},
        {"can not mix dimensionality in a geometry", CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION},
        {"Too few ordinates in GeoJSON", CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION},
        {"geometry requires more points", CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY},
        {"geometry contains non-closed rings", CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING}};
    require(statuses.count(message) != 0, "no reader status for the reference's \"" + message + "\"");
    return statuses.at(message);
}

// `rows` as a region decoder lays them out: a NULL row holds the lowest
// family of the present rows, or Polygon when none is present (the
// decoder's published family_mask).
template <class R>
std::vector<R> decoded_rows(std::vector<R> rows) {
    std::uint8_t lowest = 0;
    for (const auto& row : rows)
        if (row.state != CUGEO_GEOMETRY_CUDA_NULL && (!lowest || row.family < lowest)) lowest = row.family;
    for (auto& row : rows)
        if (row.state == CUGEO_GEOMETRY_CUDA_NULL) row.family = lowest ? lowest : 3;
    return rows;
}

struct Layout {
    std::vector<double> coordinates;
    std::vector<std::uint8_t> states, dimensions, families;
    std::vector<std::uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};

    // `rows` of Row or of a type derived from it.
    template <class R>
    explicit Layout(const std::vector<R>& rows) {
        for (const auto& row : rows) {
            states.push_back(row.state);
            dimensions.push_back(row.dimension);
            families.push_back(row.family);
            for (const auto& member : row.members) {
                for (const auto& sequence : member) {
                    for (const auto& v : sequence) coordinates.insert(coordinates.end(), {v.x, v.y, v.z, v.m});
                    ring_coordinates.push_back(coordinates.size() / 4);
                }
                part_rings.push_back(ring_coordinates.size() - 1);
            }
            row_parts.push_back(part_rings.size() - 1);
        }
    }
    // A region descriptor of the host spans, valid while the layout lives.
    cugeo_geometry_cuda_geometry_desc desc(const cugeo_geometry_cuda_geometry_identity& identity) const {
        cugeo_geometry_cuda_geometry_desc d{};
        d.struct_size = sizeof(d);

        d.kind = CUGEO_GEOMETRY_CUDA_REGION;
        d.rows = states.size();
        d.parts = part_rings.size() - 1;
        d.rings = ring_coordinates.size() - 1;
        d.vertices = coordinates.size() / 4;
        d.coordinate_stride_bytes = 32;
        d.coordinates = coordinates.empty() ? nullptr : coordinates.data();
        d.coordinates_bytes = coordinates.size() * sizeof(double);
        d.states = states.data();
        d.dimensions = dimensions.data();
        d.families = families.data();
        d.states_bytes = d.dimensions_bytes = d.families_bytes = d.rows;
        d.row_parts = row_parts.data();
        d.part_rings = part_rings.data();
        d.ring_coordinates = ring_coordinates.data();
        d.row_parts_bytes = row_parts.size() * 8;
        d.part_rings_bytes = part_rings.size() * 8;
        d.ring_coordinates_bytes = ring_coordinates.size() * 8;
        d.identity = identity;
        return d;
    }
};

// The name of the first span of `got` whose bytes differ from those of
// `want` (coordinates bit for bit), or empty when none does; the spans of
// both descriptors are host memory.
inline std::string span_difference(cugeo_geometry_cuda_geometry_desc want, cugeo_geometry_cuda_geometry_desc got) {
    std::vector<std::pair<const void*, std::uint64_t>> spans;
    cugeo::geometry::cuda::sdk_test::each_span(want, [&](const void *&pointer, std::uint64_t bytes, const char *) {
        spans.emplace_back(pointer, bytes);
    });
    std::size_t span = 0;
    std::string out;
    cugeo::geometry::cuda::sdk_test::each_span(got, [&](const void *&pointer, std::uint64_t bytes, const char *name) {
        const auto& [data, size] = spans[span];
        if (out.empty() && (size != bytes || (size && std::memcmp(data, pointer, size) != 0)))
            out = name;
        ++span;
    });
    return out;
}

// A host copy of the spans of a geometry's storage view and the descriptor
// of that copy, valid while the copy lives.
struct HostStorage {
    std::vector<std::vector<std::uint8_t>> spans;
    cugeo_geometry_cuda_geometry_desc desc{};
};

// The storage of `geometry`, copied to the host on `stream`; a failed borrow,
// copy or release throws with the SDK's message.
inline HostStorage host_storage(cugeo_geometry_cuda_geometry* geometry, CUstream stream) {
    cugeo_geometry_cuda_cuda_geometry_desc view{};
    view.struct_size = sizeof(view);

    cugeo_geometry_cuda_device_lease* lease = nullptr;
    cugeo_geometry_cuda_diagnostic diagnostic{};
    diagnostic.struct_size = sizeof(diagnostic);

    require(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, stream, &view, &lease, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
            std::string("borrow storage: ") + diagnostic.message);
    HostStorage out;
    out.desc = view.geometry;
    bool copied = true;
    cugeo::geometry::cuda::sdk_test::each_span(out.desc, [&](const void *&pointer, std::uint64_t bytes, const char *) {
        out.spans.emplace_back(bytes);
        if (bytes)
            copied = copied && cuMemcpyDtoHAsync(out.spans.back().data(), reinterpret_cast<CUdeviceptr>(pointer),
                                                 bytes, stream) == CUDA_SUCCESS;
    });
    copied = copied && cuStreamSynchronize(stream) == CUDA_SUCCESS;
    require(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
            std::string("release lease: ") + diagnostic.message);
    require(copied, "copy of the storage spans failed");
    std::size_t span = 0;
    cugeo::geometry::cuda::sdk_test::each_span(out.desc, [&](const void *&pointer, std::uint64_t, const char *) {
        pointer = out.spans[span++].data();
    });
    return out;
}

// cugeo_geometry_cuda_geometry_fill_device of a geometry of `source`'s shape and row
// evidence, copying each of its spans, host or device, on `stream`.
inline cugeo_geometry_cuda_status fill(cugeo_geometry_cuda_context* context, CUcontext native, std::int32_t ordinal,
                         CUstream stream, const cugeo_geometry_cuda_geometry_desc& source,
                         cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_stats* stats,
                         cugeo_geometry_cuda_diagnostic* diagnostic) {
    const auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(
        source, cugeo::geometry::cuda::sdk_test::row_evidence(source, stream), native, stream, ordinal);
    auto state = source;
    return cugeo_geometry_cuda_geometry_fill_device(context, &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans,
                                      &state, out, stats, diagnostic);
}

}  // namespace region_members
