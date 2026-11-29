// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Text reader differential: the same geometries rendered as WKT/EWKT text,
// encoded as WKB/EWKB (ISO and EWKB type words, mixed byte orders) and, when
// GeoJSON can express them (XY/XYZ), rendered as RFC 7946 GeoJSON Geometry
// objects (random whitespace, member order, escaped keys, bbox and foreign
// members; the EWKT SRID as a legacy crs member) must give identical
// normalized layouts from the private decoder bridges:
// coordinates bit for bit (Z/M retained), states, dimensions, families,
// row_parts/part_rings/ring_coordinates, totals, family and axes masks, and
// corresponding per-row statuses. Covers all six families (MultiPoint in both
// wrapped and bare WKT forms), EMPTY rows, NULL rows, EWKT/EWKB SRIDs equal to
// and differing from the column SRID, GeometryCollection rejections (the WKB
// decode admits them under CUGEO_GEOMETRY_CUDA_ANY, where only the scans are compared), and
// the CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION and CUGEO_GEOMETRY_CUDA_ANY kinds (CUGEO_GEOMETRY_CUDA_ANY over a
// Point+region mix is the region layout) with both offset widths (and,
// for GeoJSON, {begin, end} row spans in shuffled order).
#include "../../src/geometry/region_layout.h"
#include "../../src/io/geojson_read.h"
#include "../../src/io/wkb_decode.h"
#include "../../src/io/wkt_read.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void cuda_check(int status, int line) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(cudaGetErrorString(cudaError_t(status))) + " at line " + std::to_string(line));
}
#define cuda_ok(status) cuda_check((status), __LINE__)
void expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
template <class T>
struct Device {
    T* data = nullptr;
    uint64_t count = 0;
    explicit Device(uint64_t n) : count(n) {
        if (n) cuda_ok(cudaMalloc(&data, n * sizeof(T)));
    }
    explicit Device(const std::vector<T>& host) : Device(host.size()) {
        if (count) cuda_ok(cudaMemcpy(data, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Device() {
        if (data) cudaFree(data);
    }
    std::vector<T> get() const {
        std::vector<T> out(count);
        if (count) cuda_ok(cudaMemcpy(out.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

// ---- Geometry model -------------------------------------------------------
using V = std::array<double, 4>;
using Sequence = std::vector<V>;
using Member = std::vector<Sequence>;  // Point/LineString: one sequence; Polygon: rings
enum : uint8_t { POINT = 1, LINESTRING, POLYGON, MULTIPOINT, MULTILINESTRING, MULTIPOLYGON, COLLECTION };
struct Geometry {
    uint8_t family = POINT;
    int dims = CUGEO_GEOMETRY_CUDA_XY;
    bool empty = false;
    std::vector<Member> members;  // single-geometry families hold exactly one member
    int64_t srid = -1;            // explicit EWKT/EWKB SRID, or none
    // WKT spelling choices.
    bool implicit_dims = false, attached_dims = false, bare_multipoint = false, lower_case = false;
    // WKB encoding choices.
    bool little = true, ewkb = false;
    uint32_t member_seed = 0;
};

// ---- WKT rendering ----------------------------------------------------------
void coordinate(std::string& out, const V& v, int dims) {
    char buffer[128];
    std::snprintf(buffer, sizeof buffer, "%.17g %.17g", v[0], v[1]);
    out += buffer;
    auto more = [&](double value) {
        std::snprintf(buffer, sizeof buffer, " %.17g", value);
        out += buffer;
    };
    if (dims == CUGEO_GEOMETRY_CUDA_XYZ || dims == CUGEO_GEOMETRY_CUDA_XYZM) more(v[2]);
    if (dims == CUGEO_GEOMETRY_CUDA_XYM || dims == CUGEO_GEOMETRY_CUDA_XYZM) more(v[3]);
}
void sequence(std::string& out, const Sequence& s, int dims) {
    out += '(';
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) out += ", ";
        coordinate(out, s[i], dims);
    }
    out += ')';
}
void rings(std::string& out, const Member& m, int dims) {
    out += '(';
    for (size_t i = 0; i < m.size(); ++i) {
        if (i) out += ", ";
        sequence(out, m[i], dims);
    }
    out += ')';
}
std::string wkt(const Geometry& g) {
    static const char* names[] = {"", "POINT", "LINESTRING", "POLYGON", "MULTIPOINT", "MULTILINESTRING", "MULTIPOLYGON",
                                  "GEOMETRYCOLLECTION"};
    std::string out;
    if (g.srid >= 0) out += "SRID=" + std::to_string(g.srid) + ";";
    std::string keyword = names[g.family];
    if (g.lower_case)
        for (auto& c : keyword) c = char(c - 'A' + 'a');
    out += keyword;
    if (!g.implicit_dims && g.dims != CUGEO_GEOMETRY_CUDA_XY) {
        if (!g.attached_dims) out += ' ';
        out += g.dims == CUGEO_GEOMETRY_CUDA_XYZ ? "Z" : g.dims == CUGEO_GEOMETRY_CUDA_XYM ? "M" : "ZM";
    }
    if (g.empty) return out + " EMPTY";
    out += ' ';
    switch (g.family) {
    case POINT:
    case LINESTRING: sequence(out, g.members[0][0], g.dims); break;
    case POLYGON: rings(out, g.members[0], g.dims); break;
    case MULTIPOINT:
        out += '(';
        for (size_t i = 0; i < g.members.size(); ++i) {
            if (i) out += ", ";
            if (g.bare_multipoint) coordinate(out, g.members[i][0][0], g.dims);
            else sequence(out, g.members[i][0], g.dims);
        }
        out += ')';
        break;
    case MULTILINESTRING:
        out += '(';
        for (size_t i = 0; i < g.members.size(); ++i) {
            if (i) out += ", ";
            sequence(out, g.members[i][0], g.dims);
        }
        out += ')';
        break;
    case MULTIPOLYGON:
        out += '(';
        for (size_t i = 0; i < g.members.size(); ++i) {
            if (i) out += ", ";
            rings(out, g.members[i], g.dims);
        }
        out += ')';
        break;
    default: out += "(POINT (1 2))"; break;  // GeometryCollection: a typed rejection
    }
    return out;
}

// ---- GeoJSON rendering ------------------------------------------------------
// XY or XYZ only (the generator's no_m columns). The EWKT SRID becomes a legacy
// crs member: 4326 the named OGC CRS84 (accepted under SRID 4326), anything
// else an EPSG name (the CRS rejection, GeoJSON's SRID mismatch).
void gj_position(std::string& out, const V& v, int dims) {
    char buffer[160];
    if (dims == CUGEO_GEOMETRY_CUDA_XYZ) std::snprintf(buffer, sizeof buffer, "[%.17g, %.17g, %.17g]", v[0], v[1], v[2]);
    else std::snprintf(buffer, sizeof buffer, "[%.17g,%.17g]", v[0], v[1]);
    out += buffer;
}
template <class Item>
void gj_array(std::string& out, size_t n, Item item) {
    out += '[';
    for (size_t i = 0; i < n; ++i) {
        if (i) out += ", ";
        item(i);
    }
    out += ']';
}
std::string geojson_text(const Geometry& g) {
    static const char* names[] = {"", "Point", "LineString", "Polygon", "MultiPoint", "MultiLineString",
                                  "MultiPolygon", "GeometryCollection"};
    std::mt19937 choice(g.member_seed ^ 0x9e3779b9u);
    auto ws = [&]() -> std::string {
        static const char* spaces[] = {"", " ", "\n  ", "\t", "\r\n"};
        return spaces[choice() % 5];
    };
    std::string coordinates;
    auto sequence = [&](const Sequence& q) {
        gj_array(coordinates, q.size(), [&](size_t i) { gj_position(coordinates, q[i], g.dims); });
    };
    auto rings = [&](const Member& m) { gj_array(coordinates, m.size(), [&](size_t i) { sequence(m[i]); }); };
    if (g.empty) {
        coordinates = "[" + ws() + "]";
    } else {
        switch (g.family) {
        case POINT: gj_position(coordinates, g.members[0][0][0], g.dims); break;
        case LINESTRING: sequence(g.members[0][0]); break;
        case POLYGON: rings(g.members[0]); break;
        case MULTIPOINT:
            gj_array(coordinates, g.members.size(), [&](size_t i) { gj_position(coordinates, g.members[i][0][0], g.dims); });
            break;
        case MULTILINESTRING:
            gj_array(coordinates, g.members.size(), [&](size_t i) { sequence(g.members[i][0]); });
            break;
        case MULTIPOLYGON: gj_array(coordinates, g.members.size(), [&](size_t i) { rings(g.members[i]); }); break;
        default: break;
        }
    }
    std::vector<std::string> members;
    members.push_back(std::string(choice() % 4 ? "\"type\"" : "\"typ\\u0065\"") + ws() + ":" + ws() + "\"" +
                      names[g.family] + "\"");
    if (g.family == COLLECTION)
        members.push_back("\"geometries\":[{\"type\":\"Point\",\"coordinates\":[1,2]}]");
    else
        members.push_back("\"coordinates\":" + ws() + coordinates);
    if (g.srid == 4326)
        members.push_back("\"crs\":{\"type\":\"name\",\"properties\":{\"name\":\"urn:ogc:def:crs:OGC:1.3:CRS84\"}}");
    else if (g.srid >= 0)
        members.push_back("\"crs\":{\"type\":\"name\",\"properties\":{\"name\":\"EPSG:" + std::to_string(g.srid) +
                          "\"}}");
    if (choice() % 3 == 0) members.push_back("\"bbox\": [-180, -90, 180, 90]");
    if (choice() % 3 == 0)
        members.push_back("\"foreign\":{\"coordinates\":[[\"x\"]],\"type\":\"Poly\\\"gon\",\"n\":[1e5,-0,true,null,{}]}");
    std::shuffle(members.begin(), members.end(), choice);
    std::string out = ws() + "{" + ws();
    for (size_t i = 0; i < members.size(); ++i) {
        if (i) out += "," + ws();
        out += members[i];
    }
    return out + ws() + "}" + ws();
}

// ---- WKB encoding -------------------------------------------------------------
using Record = std::vector<uint8_t>;
void u32(Record& out, uint32_t value, bool little) {
    for (unsigned i = 0; i < 4; ++i) out.push_back(uint8_t(value >> (8 * (little ? i : 3 - i))));
}
void f64(Record& out, double value, bool little) {
    uint64_t bits;
    std::memcpy(&bits, &value, 8);
    for (unsigned i = 0; i < 8; ++i) out.push_back(uint8_t(bits >> (8 * (little ? i : 7 - i))));
}
void header(Record& out, uint8_t family, int dims, bool little, bool ewkb, int64_t srid) {
    out.push_back(uint8_t(little));
    uint32_t type;
    if (ewkb || srid >= 0)
        type = family | ((dims == CUGEO_GEOMETRY_CUDA_XYZ || dims == CUGEO_GEOMETRY_CUDA_XYZM) ? 0x80000000u : 0u) |
               ((dims == CUGEO_GEOMETRY_CUDA_XYM || dims == CUGEO_GEOMETRY_CUDA_XYZM) ? 0x40000000u : 0u) | (srid >= 0 ? 0x20000000u : 0u);
    else
        type = family + 1000u * uint32_t(dims);
    u32(out, type, little);
    if (srid >= 0) u32(out, uint32_t(srid), little);
}
void vertex(Record& out, const V& v, int dims, bool little) {
    f64(out, v[0], little);
    f64(out, v[1], little);
    if (dims == CUGEO_GEOMETRY_CUDA_XYZ || dims == CUGEO_GEOMETRY_CUDA_XYZM) f64(out, v[2], little);
    if (dims == CUGEO_GEOMETRY_CUDA_XYM || dims == CUGEO_GEOMETRY_CUDA_XYZM) f64(out, v[3], little);
}
void body(Record& out, uint8_t family, const Member& m, int dims, bool little) {
    if (family == POINT) {
        vertex(out, m[0][0], dims, little);
    } else if (family == LINESTRING) {
        u32(out, uint32_t(m[0].size()), little);
        for (const auto& v : m[0]) vertex(out, v, dims, little);
    } else {
        u32(out, uint32_t(m.size()), little);
        for (const auto& ring : m) {
            u32(out, uint32_t(ring.size()), little);
            for (const auto& v : ring) vertex(out, v, dims, little);
        }
    }
}
Record wkb(const Geometry& g) {
    Record out;
    header(out, g.family, g.dims, g.little, g.ewkb, g.srid);
    const double nan = std::nan("");
    if (g.family == COLLECTION) {
        u32(out, 0, g.little);
        return out;
    }
    if (g.family == POINT) {
        if (g.empty) vertex(out, {nan, nan, nan, nan}, g.dims, g.little);
        else vertex(out, g.members[0][0][0], g.dims, g.little);
        return out;
    }
    if (g.empty) {
        u32(out, 0, g.little);
        return out;
    }
    if (g.family <= POLYGON) {
        body(out, g.family, g.members[0], g.dims, g.little);
        return out;
    }
    // Members repeat a header of the member family, same dimension, no SRID,
    // with their own byte order and type-word form.
    u32(out, uint32_t(g.members.size()), g.little);
    std::mt19937 choice(g.member_seed);
    for (const auto& m : g.members) {
        const bool little = choice() & 1, ewkb = choice() & 1;
        header(out, uint8_t(g.family - 3), g.dims, little, ewkb, -1);
        body(out, uint8_t(g.family - 3), m, g.dims, little);
    }
    return out;
}

// ---- Random geometry ----------------------------------------------------------
struct Random {
    std::mt19937_64 rng;
    bool no_m = false;  // XY/XYZ only, XY when EMPTY: every row GeoJSON can express
    explicit Random(uint64_t seed) : rng(seed) {}
    uint64_t below(uint64_t n) { return rng() % n; }
    bool coin() { return rng() & 1; }
    double value() {
        switch (below(6)) {
        case 0: return double(int64_t(below(3600001)) - 1800000) / 10000.0;  // geographic, few digits
        case 1: return double(int64_t(below(2001)) - 1000);                     // integers
        case 2: return coin() ? -0.0 : 0.0;
        case 3: {  // any finite binary64, including subnormals
            uint64_t bits = rng() & 0x7fefffffffffffffull;
            if (coin()) bits |= 1ull << 63;
            double out;
            std::memcpy(&out, &bits, 8);
            return out;
        }
        case 4: return std::ldexp(double(rng() >> 11), -int(below(80)));  // 17-digit fractions
        default: return (double(rng() >> 11) / 9007199254740992.0 - 0.5) * 360.0;
        }
    }
    V vertex(int dims) {
        V v{value(), value(), 0.0, 0.0};
        if (dims == CUGEO_GEOMETRY_CUDA_XYZ || dims == CUGEO_GEOMETRY_CUDA_XYZM) v[2] = value();
        if (dims == CUGEO_GEOMETRY_CUDA_XYM || dims == CUGEO_GEOMETRY_CUDA_XYZM) v[3] = value();
        return v;
    }
    Sequence line(int dims) {
        Sequence s(2 + below(5));
        for (auto& v : s) v = vertex(dims);
        return s;
    }
    Sequence ring(int dims) {
        Sequence s(3 + below(5));
        for (auto& v : s) v = vertex(dims);
        V last = s[0];  // XY closure bitwise; Z and M may differ (the SQL oracle)
        if (dims != CUGEO_GEOMETRY_CUDA_XY && coin()) {
            last[2] = dims == CUGEO_GEOMETRY_CUDA_XYZ || dims == CUGEO_GEOMETRY_CUDA_XYZM ? value() : 0.0;
            last[3] = dims == CUGEO_GEOMETRY_CUDA_XYM || dims == CUGEO_GEOMETRY_CUDA_XYZM ? value() : 0.0;
        }
        s.push_back(last);
        return s;
    }
    Member polygon(int dims) {
        Member m(1 + below(3));
        for (auto& r : m) r = ring(dims);
        return m;
    }
    Geometry geometry(uint8_t family) {
        Geometry g;
        g.family = family;
        g.dims = no_m ? (coin() ? CUGEO_GEOMETRY_CUDA_XYZ : CUGEO_GEOMETRY_CUDA_XY) : int(below(4));
        g.empty = below(8) == 0;
        if (no_m && g.empty) g.dims = CUGEO_GEOMETRY_CUDA_XY;
        switch (family) {
        case POINT: g.members = {{{vertex(g.dims)}}}; break;
        case LINESTRING: g.members = {{line(g.dims)}}; break;
        case POLYGON: g.members = {polygon(g.dims)}; break;
        case MULTIPOINT:
            g.members.resize(1 + below(5));
            for (auto& m : g.members) m = {{vertex(g.dims)}};
            g.bare_multipoint = coin();
            break;
        case MULTILINESTRING:
            g.members.resize(1 + below(4));
            for (auto& m : g.members) m = {line(g.dims)};
            break;
        case MULTIPOLYGON:
            g.members.resize(1 + below(3));
            for (auto& m : g.members) m = polygon(g.dims);
            break;
        default: break;
        }
        // Implicit dimensions exist only for nonempty XYZ/XYZM text.
        g.implicit_dims = !g.empty && (g.dims == CUGEO_GEOMETRY_CUDA_XYZ || g.dims == CUGEO_GEOMETRY_CUDA_XYZM) && coin();
        g.attached_dims = coin();
        g.lower_case = below(4) == 0;
        g.little = coin();
        g.ewkb = coin();
        g.member_seed = uint32_t(rng());
        if (below(4) == 0) g.srid = 4326;  // equal to the column SRID
        return g;
    }
};

// ---- Bridge decodes -------------------------------------------------------------
struct Layout {
    uint32_t kind = 0, family_mask = 0, axes_mask = 0;
    uint64_t parts = 0, rings = 0, vertices = 0, rejected = 0;
    std::vector<uint8_t> row_status, states, dimensions, families;
    std::vector<uint64_t> row_parts, part_rings, ring_coordinates;
    std::vector<double> coordinates;
};
struct Column {
    std::vector<Geometry> rows;
    std::vector<bool> valid;
    int32_t srid = 4326;
    bool geojson = false;  // every row expressible as GeoJSON (Random::no_m)
};
std::vector<uint8_t> offsets_bytes(const std::vector<int64_t>& offsets, bool wide) {
    std::vector<uint8_t> out;
    for (int64_t v : offsets) {
        if (wide) {
            out.insert(out.end(), reinterpret_cast<const uint8_t*>(&v), reinterpret_cast<const uint8_t*>(&v) + 8);
        } else {
            const int32_t narrow = int32_t(v);
            out.insert(out.end(), reinterpret_cast<const uint8_t*>(&narrow), reinterpret_cast<const uint8_t*>(&narrow) + 4);
        }
    }
    return out;
}
std::vector<uint8_t> bitmap(const std::vector<bool>& valid) {
    std::vector<uint8_t> out((valid.size() + 7) / 8 + 1, 0);
    for (size_t i = 0; i < valid.size(); ++i)
        if (valid[i]) out[i / 8] |= uint8_t(1u << (i % 8));
    return out;
}
// CUGEO_GEOMETRY_CUDA_ANY: any present non-Point family selects the region layout, Point
// rows included (one part of one single-vertex sequence), as the providers do.
uint32_t choose(uint32_t kind, uint32_t family_mask) {
    if (kind != CUGEO_GEOMETRY_CUDA_ANY) return kind;
    return family_mask & ~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT) ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
}

// The two text grammars share one bridge signature.
struct TextFormat {
    const char* name;
    decltype(&cugeo_geometry_cuda_cpp_wkt_plan_rows) plan;
    decltype(&cugeo_geometry_cuda_cpp_wkt_emit) emit;
};
const TextFormat WKT{"WKT", cugeo_geometry_cuda_cpp_wkt_plan_rows, cugeo_geometry_cuda_cpp_wkt_emit};
const TextFormat GEOJSON{"GeoJSON", cugeo_geometry_cuda_cpp_geojson_plan_rows, cugeo_geometry_cuda_cpp_geojson_emit};
enum Addressing { OFFSETS32, OFFSETS64, SPANS };

// Mirrors providers/text_decode.cpp (rejected rows emitted as NULL). SPANS
// (GeoJSON only) places the rows in shuffled order inside one buffer, with
// JSON between them, and addresses them by {begin, end}; a NULL row is then
// the literal null rather than a validity bit.
Layout decode_text(const TextFormat& format, const Column& column, uint32_t kind, Addressing addressing) {
    const uint64_t n = column.rows.size();
    const bool geojson = &format == &GEOJSON;
    auto render = [&](uint64_t i) { return geojson ? geojson_text(column.rows[i]) : wkt(column.rows[i]); };
    std::string chars;
    std::vector<uint8_t> rows_bytes;
    if (addressing == SPANS) {
        std::vector<uint64_t> order(n), spans(2 * n);
        std::iota(order.begin(), order.end(), uint64_t(0));
        std::shuffle(order.begin(), order.end(), std::mt19937(uint32_t(n)));
        chars = "[";
        for (uint64_t i : order) {
            spans[2 * i] = chars.size();
            chars += column.valid[i] ? render(i) : std::string(" null ");
            spans[2 * i + 1] = chars.size();
            chars += ",{\"x\":[1,2]},";
        }
        chars += "0]";
        rows_bytes.assign(reinterpret_cast<const uint8_t*>(spans.data()),
                          reinterpret_cast<const uint8_t*>(spans.data()) + spans.size() * 8);
    } else {
        std::vector<int64_t> offsets(n + 1);
        for (uint64_t i = 0; i < n; ++i) {
            offsets[i] = int64_t(chars.size());
            if (column.valid[i]) chars += render(i);
        }
        offsets[n] = int64_t(chars.size());
        rows_bytes = offsets_bytes(offsets, addressing == OFFSETS64);
    }
    const uint32_t width = addressing == SPANS ? 16 : addressing == OFFSETS64 ? 8 : 4;
    Device<uint8_t> d_chars(std::vector<uint8_t>(chars.begin(), chars.end())), d_offsets(rows_bytes),
        d_bitmap(bitmap(column.valid));
    Device<uint8_t> row_status(n);
    Device<uint32_t> row_info(n);
    Device<uint8_t> packet((n + 1) * sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status));
    auto* counts = reinterpret_cast<cugeo_geometry_cuda_cpp_text_counts*>(packet.data);
    auto* status = reinterpret_cast<cugeo_geometry_cuda_cpp_text_status*>(counts + n + 1);
    cuda_ok(cudaMemset(status, 0, sizeof(cugeo_geometry_cuda_cpp_text_status)));
    uint64_t plan_bytes = 0, scan_bytes = 0;
    cuda_ok(cugeo_geometry_cuda_cpp_text_plan_scratch(n, &plan_bytes, nullptr));
    Device<uint8_t> plan_scratch(plan_bytes);
    cuda_ok(format.plan(d_chars.data, chars.size(), d_offsets.data, width, addressing == SPANS ? nullptr : d_bitmap.data, 0, n,
                                    column.srid, kind, row_status.data, row_info.data, counts, status,
                                    plan_scratch.data, plan_bytes, nullptr, nullptr, 0));
    cuda_ok(cugeo_geometry_cuda_cpp_text_scan_scratch(n + 1, &scan_bytes, nullptr));
    Device<uint8_t> scan(scan_bytes ? scan_bytes : 1);
    cuda_ok(cugeo_geometry_cuda_cpp_text_exclusive_scan(counts, n + 1, scan.data, scan_bytes, nullptr, nullptr));
    struct {
        cugeo_geometry_cuda_cpp_text_counts totals;
        cugeo_geometry_cuda_cpp_text_status status;
    } tail{};
    cuda_ok(cudaMemcpy(&tail, counts + n, sizeof tail, cudaMemcpyDeviceToHost));
    expect(!tail.status.offset_error, std::string(format.name) + " offsets");
    Layout out;
    out.row_status = row_status.get();
    out.family_mask = tail.status.family_mask;
    out.axes_mask = tail.status.axes_mask;
    out.rejected = tail.status.rejected_rows;
    out.kind = choose(kind, out.family_mask);
    const bool region = out.kind == CUGEO_GEOMETRY_CUDA_REGION;
    out.parts = region ? tail.totals.parts : 0;
    out.rings = region ? tail.totals.rings : 0;
    out.vertices = region ? tail.totals.vertices : n;
    Device<double> coordinates(out.vertices * 4);
    Device<uint8_t> states(n), dimensions(n), families(region ? n : 0);
    Device<uint64_t> row_parts(region ? n + 1 : 0), part_rings(region ? out.parts + 1 : 0),
        ring_coordinates(region ? out.rings + 1 : 0);
    uint64_t emit_bytes = 0;
    cuda_ok(cugeo_geometry_cuda_cpp_text_emit_scratch(out.vertices, tail.status.exact_slots, &emit_bytes, nullptr));
    Device<uint8_t> emit_scratch(emit_bytes);
    cuda_ok(format.emit(d_chars.data, chars.size(), d_offsets.data, width, n, row_info.data, counts,
                               out.kind, coordinates.data, out.vertices, states.data, dimensions.data, families.data,
                               cugeo_geometry_cuda::geometry::null_family(out.family_mask, 3), row_parts.data, part_rings.data,
                               out.parts, ring_coordinates.data, out.rings,
                               tail.status.exact_slots, emit_scratch.data, emit_bytes, nullptr, nullptr));
    cuda_ok(cudaDeviceSynchronize());
    out.coordinates = coordinates.get();
    out.states = states.get();
    out.dimensions = dimensions.get();
    out.families = families.get();
    out.row_parts = row_parts.get();
    out.part_rings = part_rings.get();
    out.ring_coordinates = ring_coordinates.get();
    return out;
}

// Mirrors providers/cuda_cpp.cpp geometry_decode_wkb without PROJECT_XY.
// With scan_only, only the structural scan's row statuses and masks.
Layout decode_wkb(const Column& column, uint32_t kind, bool wide, bool scan_only = false) {
    const uint64_t n = column.rows.size();
    Record payload;
    std::vector<int64_t> offsets(n + 1);
    for (uint64_t i = 0; i < n; ++i) {
        offsets[i] = int64_t(payload.size());
        if (column.valid[i]) {
            const Record r = wkb(column.rows[i]);
            payload.insert(payload.end(), r.begin(), r.end());
        }
    }
    offsets[n] = int64_t(payload.size());
    Device<uint8_t> d_payload(payload), d_offsets(offsets_bytes(offsets, wide)), d_bitmap(bitmap(column.valid));
    const bool counted = kind != CUGEO_GEOMETRY_CUDA_POINT;
    const uint64_t counts_bytes = counted ? (n + 1) * sizeof(cugeo_geometry_cuda_cpp_wkb_counts) : 0;
    Device<uint8_t> scratch(counts_bytes + sizeof(cugeo_geometry_cuda_cpp_wkb_status));
    Device<uint8_t> row_status(n);
    auto* counts = counted ? reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_counts*>(scratch.data) : nullptr;
    auto* status = reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_status*>(scratch.data + counts_bytes);
    cuda_ok(cugeo_geometry_cuda_cpp_wkb_status_init(status, nullptr, nullptr));
    cuda_ok(cugeo_geometry_cuda_cpp_wkb_scan_rows(d_payload.data, payload.size(), d_offsets.data, wide ? 8 : 4, d_bitmap.data, 0, n,
                                    kind, column.srid, 0, counts, status, row_status.data, nullptr, nullptr, nullptr));
    struct {
        cugeo_geometry_cuda_cpp_wkb_counts totals;
        cugeo_geometry_cuda_cpp_wkb_status status;
    } evidence{};
    if (counted) {
        uint64_t bytes = 0;
        cuda_ok(cugeo_geometry_cuda_cpp_wkb_scan_scratch(n + 1, &bytes, nullptr));
        Device<uint8_t> temp(bytes ? bytes : 1);
        cuda_ok(cugeo_geometry_cuda_cpp_wkb_exclusive_scan(counts, n + 1, temp.data, bytes, nullptr, nullptr));
        cuda_ok(cudaMemcpy(&evidence, counts + n, sizeof evidence, cudaMemcpyDeviceToHost));
    } else {
        cuda_ok(cudaMemcpy(&evidence.status, status, sizeof evidence.status, cudaMemcpyDeviceToHost));
    }
    Layout out;
    out.family_mask = evidence.status.family_mask;
    out.axes_mask = evidence.status.axes_mask();
    if (scan_only) {
        out.row_status = row_status.get();
        for (auto s : out.row_status) out.rejected += s >= CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE;
        return out;
    }
    out.kind = choose(kind, out.family_mask);
    const bool region = out.kind == CUGEO_GEOMETRY_CUDA_REGION;
    out.parts = region ? evidence.totals.parts : 0;
    out.rings = region ? evidence.totals.rings : 0;
    out.vertices = region ? evidence.totals.vertices : n;
    Device<double> coordinates(out.vertices * 4);
    Device<uint8_t> states(n), dimensions(n), families(region ? n : 0);
    Device<uint64_t> row_parts(region ? n + 1 : 0), part_rings(region ? out.parts + 1 : 0),
        ring_coordinates(region ? out.rings + 1 : 0), ring_sources(region ? out.rings : 0);
    if (!region)
        cuda_ok(cugeo_geometry_cuda_cpp_wkb_decode_points(d_payload.data, payload.size(), d_offsets.data, wide ? 8 : 4, n,
                                            coordinates.data, states.data, dimensions.data, row_status.data, 0, nullptr,
                                            nullptr));
    else
        cuda_ok(cugeo_geometry_cuda_cpp_wkb_decode_regions(d_payload.data, payload.size(), d_offsets.data, wide ? 8 : 4, n, counts,
                                             coordinates.data, states.data, dimensions.data, families.data,
                                             row_parts.data, part_rings.data, out.parts, ring_coordinates.data,
                                             out.rings, out.vertices, ring_sources.data, row_status.data, 0,
                                             cugeo_geometry_cuda::geometry::null_family(out.family_mask, 3), nullptr, nullptr));
    cuda_ok(cudaDeviceSynchronize());
    out.row_status = row_status.get();
    for (auto s : out.row_status) out.rejected += s >= CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE;
    out.coordinates = coordinates.get();
    out.states = states.get();
    out.dimensions = dimensions.get();
    out.families = families.get();
    out.row_parts = row_parts.get();
    out.part_rings = part_rings.get();
    out.ring_coordinates = ring_coordinates.get();
    return out;
}

// Corresponding per-row outcomes of the two status vocabularies.
enum Outcome { NULL_ROW, ADMITTED, SRID_MISMATCH, COLLECTION_ROW, NOT_REQUESTED, OTHER };
Outcome wkt_outcome(uint8_t s) {
    switch (s) {
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_NULL: return NULL_ROW;
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID:
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY: return ADMITTED;
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH: return SRID_MISMATCH;
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_GEOMETRY_COLLECTION: return COLLECTION_ROW;
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY: return NOT_REQUESTED;
    default: return OTHER;
    }
}
Outcome wkb_outcome(uint8_t s) {
    if (s == CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL) return NULL_ROW;
    if (s < CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE) return ADMITTED;
    switch (s) {
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH: return SRID_MISMATCH;
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION: return COLLECTION_ROW;
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED: return NOT_REQUESTED;
    default: return OTHER;
    }
}
uint64_t bits(double value) {
    uint64_t out;
    std::memcpy(&out, &value, 8);
    return out;
}
template <class T>
void same(const std::vector<T>& a, const std::vector<T>& b, const std::string& what) {
    if (a.size() != b.size())
        throw std::runtime_error(what + ": sizes " + std::to_string(a.size()) + " vs " + std::to_string(b.size()));
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) throw std::runtime_error(what + ": first difference at " + std::to_string(i));
}

// CUGEO_GEOMETRY_CUDA_ANY over a column holding a GeometryCollection row: the WKT reader
// rejects each such row, while the WKB decode admits it and publishes the
// column as WKB storage (cugeo/geometry/cuda/cuda_interop/wkb.h), so only the scans
// correspond: each other row's outcome, the WKT family mask with the
// collection family added, and the axes.
void compare_collections(const std::string& what, const Layout& t, const Column& column, bool wide) {
    const Layout b = decode_wkb(column, CUGEO_GEOMETRY_CUDA_ANY, wide, true);
    expect(b.family_mask == (t.family_mask | CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION),
           what + ": family mask " + std::to_string(t.family_mask) + " vs " + std::to_string(b.family_mask));
    uint64_t collections = 0;
    for (size_t i = 0; i < column.rows.size(); ++i) {
        const Outcome text = wkt_outcome(t.row_status[i]), binary = wkb_outcome(b.row_status[i]);
        collections += text == COLLECTION_ROW;
        if (text == OTHER || binary != (text == COLLECTION_ROW ? ADMITTED : text))
            throw std::runtime_error(what + ": row " + std::to_string(i) + " status " +
                                     std::to_string(t.row_status[i]) + " vs " + std::to_string(b.row_status[i]) +
                                     " for " + wkt(column.rows[i]).substr(0, 160));
    }
    expect(collections != 0 && b.rejected == t.rejected - collections, what + ": rejected rows");
    expect(t.axes_mask == (b.axes_mask | (t.rejected ? uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) : 0u)), what + ": axes mask");
}

void compare(const std::string& name, const Column& column, uint32_t kind, bool wide) {
    const std::string what = name + " kind " + std::to_string(kind) + (wide ? " int64" : " int32");
    const Layout t = decode_text(WKT, column, kind, wide ? OFFSETS64 : OFFSETS32);
    bool collections = false;
    for (size_t i = 0; i < column.rows.size(); ++i) collections |= column.valid[i] && column.rows[i].family == COLLECTION;
    if (kind == CUGEO_GEOMETRY_CUDA_ANY && collections) return compare_collections(what, t, column, wide);
    const Layout b = decode_wkb(column, kind, wide);
    expect(t.family_mask == b.family_mask, what + ": family mask " + std::to_string(t.family_mask) + " vs " +
                                               std::to_string(b.family_mask));
    for (size_t i = 0; i < column.rows.size(); ++i)
        if (wkt_outcome(t.row_status[i]) != wkb_outcome(b.row_status[i]) || wkt_outcome(t.row_status[i]) == OTHER)
            throw std::runtime_error(what + ": row " + std::to_string(i) + " status " +
                                     std::to_string(t.row_status[i]) + " vs " + std::to_string(b.row_status[i]) +
                                     " for " + wkt(column.rows[i]).substr(0, 160));
    expect(t.rejected == b.rejected, what + ": rejected rows");
    // A rejected WKT row is emitted as an XY NULL row (INVALID_AS_NULL); WKB
    // never emits a column with rejected rows, so its mask omits that XY.
    expect(t.axes_mask == (b.axes_mask | (t.rejected ? uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) : 0u)), what + ": axes mask");
    expect(t.kind == b.kind && t.parts == b.parts && t.rings == b.rings && t.vertices == b.vertices,
           what + ": kind and totals");
    same(t.states, b.states, what + ": states");
    same(t.dimensions, b.dimensions, what + ": dimensions");
    same(t.families, b.families, what + ": families");
    same(t.row_parts, b.row_parts, what + ": row_parts");
    same(t.part_rings, b.part_rings, what + ": part_rings");
    same(t.ring_coordinates, b.ring_coordinates, what + ": ring_coordinates");
    std::vector<uint64_t> tb(t.coordinates.size()), bb(b.coordinates.size());
    for (size_t i = 0; i < tb.size(); ++i) tb[i] = bits(t.coordinates[i]);
    for (size_t i = 0; i < bb.size(); ++i) bb[i] = bits(b.coordinates[i]);
    same(tb, bb, what + ": coordinate bits");
}
// GeoJSON against WKT: the same text-reader layout, bit for bit, under every
// addressing (GeoJSON's CRS status is WKT's SRID_MISMATCH slot).
void compare_geojson(const std::string& name, const Column& column, uint32_t kind) {
    const Layout t = decode_text(WKT, column, kind, OFFSETS64);
    for (Addressing addressing : {OFFSETS32, OFFSETS64, SPANS}) {
        const std::string what = name + " GeoJSON kind " + std::to_string(kind) + " addressing " +
                                 std::to_string(int(addressing));
        const Layout g = decode_text(GEOJSON, column, kind, addressing);
        expect(t.family_mask == g.family_mask, what + ": column");
        for (size_t i = 0; i < column.rows.size(); ++i)
            if (t.row_status[i] != g.row_status[i])
                throw std::runtime_error(what + ": row " + std::to_string(i) + " status " +
                                         std::to_string(t.row_status[i]) + " vs " + std::to_string(g.row_status[i]) +
                                         " for " + geojson_text(column.rows[i]).substr(0, 200));
        expect(t.rejected == g.rejected, what + ": rejected rows");
        expect(t.axes_mask == g.axes_mask && t.kind == g.kind && t.parts == g.parts && t.rings == g.rings &&
                   t.vertices == g.vertices,
               what + ": masks and totals");
        same(t.states, g.states, what + ": states");
        same(t.dimensions, g.dimensions, what + ": dimensions");
        same(t.families, g.families, what + ": families");
        same(t.row_parts, g.row_parts, what + ": row_parts");
        same(t.part_rings, g.part_rings, what + ": part_rings");
        same(t.ring_coordinates, g.ring_coordinates, what + ": ring_coordinates");
        std::vector<uint64_t> tb(t.coordinates.size()), gb(g.coordinates.size());
        for (size_t i = 0; i < tb.size(); ++i) tb[i] = bits(t.coordinates[i]);
        for (size_t i = 0; i < gb.size(); ++i) gb[i] = bits(g.coordinates[i]);
        same(tb, gb, what + ": coordinate bits");
    }
}
void compare_all(const std::string& name, const Column& column, std::initializer_list<uint32_t> kinds) {
    for (uint32_t kind : kinds) {
        for (bool wide : {false, true}) compare(name, column, kind, wide);
        if (column.geojson) compare_geojson(name, column, kind);
    }
}

Column random_column(Random& random, std::initializer_list<uint8_t> families, size_t rows) {
    const std::vector<uint8_t> pool(families);
    Column column;
    for (size_t i = 0; i < rows; ++i) {
        column.rows.push_back(random.geometry(pool[random.below(pool.size())]));
        column.valid.push_back(random.below(10) != 0);
    }
    column.geojson = random.no_m;
    return column;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        cuda_ok(cudaSetDevice(0));
        cuda_ok(cugeo_geometry_cuda_cpp_wkt_ready());
        const size_t rows = argc > 1 ? size_t(std::strtoull(argv[1], nullptr, 10)) : 4000;
        Random random(20260930);

        // Every region family, including MultiPoint/MultiLineString (the
        // layout this merge reconciles), under the kinds that admit them.
        const Column regions =
            random_column(random, {LINESTRING, POLYGON, MULTIPOINT, MULTILINESTRING, MULTIPOLYGON}, rows);
        compare_all("regions", regions, {CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_ANY});
        for (uint8_t family : {MULTIPOINT, MULTILINESTRING}) {
            const Column one = random_column(random, {family}, rows / 4);
            compare_all("family " + std::to_string(family), one, {CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_ANY});
        }
        const Column points = random_column(random, {POINT}, rows);
        compare_all("points", points, {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_ANY});

        // A mixed column with typed rejections: SRIDs that differ from the
        // column's, GeometryCollection, and each side of an explicit kind.
        Column mixed = random_column(random, {POINT, LINESTRING, POLYGON, MULTIPOINT, MULTILINESTRING, MULTIPOLYGON},
                                     rows / 2);
        for (size_t i = 0; i < mixed.rows.size(); i += 7) mixed.rows[i].srid = 3857;
        for (size_t i = 3; i < mixed.rows.size(); i += 11) mixed.rows[i] = Geometry{COLLECTION};
        compare_all("mixed", mixed, {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_ANY});

        // The same three columns restricted to XY/XYZ, also rendered as GeoJSON.
        random.no_m = true;
        const Column gj_regions =
            random_column(random, {LINESTRING, POLYGON, MULTIPOINT, MULTILINESTRING, MULTIPOLYGON}, rows / 2);
        compare_all("geojson regions", gj_regions, {CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_ANY});
        const Column gj_points = random_column(random, {POINT}, rows / 2);
        compare_all("geojson points", gj_points, {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_ANY});
        Column gj_mixed = random_column(
            random, {POINT, LINESTRING, POLYGON, MULTIPOINT, MULTILINESTRING, MULTIPOLYGON}, rows / 2);
        for (size_t i = 0; i < gj_mixed.rows.size(); i += 7) gj_mixed.rows[i].srid = 3857;
        for (size_t i = 3; i < gj_mixed.rows.size(); i += 11) gj_mixed.rows[i] = Geometry{COLLECTION};
        compare_all("geojson mixed", gj_mixed, {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_ANY});
        random.no_m = false;

        // An all-NULL column under each kind: neither decoder reports a
        // family (NULL rows are XY and familyless), and neither does GeoJSON,
        // whose SPANS addressing spells each row as the literal null.
        Column nulls = random_column(random, {POLYGON}, 9);
        nulls.valid.assign(nulls.rows.size(), false);
        nulls.geojson = true;
        compare_all("nulls", nulls, {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_ANY});
        for (uint32_t kind : {CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_ANY}) {
            const std::string what = "nulls kind " + std::to_string(kind);
            for (bool wide : {false, true}) {
                const Layout t = decode_text(WKT, nulls, kind, wide ? OFFSETS64 : OFFSETS32);
                const Layout b = decode_wkb(nulls, kind, wide);
                expect(t.family_mask == 0 && b.family_mask == 0, what + ": WKT/WKB NULL rows report a family");
                expect(t.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY && b.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
                       what + ": WKT/WKB NULL axes");
            }
            for (Addressing addressing : {OFFSETS32, OFFSETS64, SPANS}) {
                const Layout g = decode_text(GEOJSON, nulls, kind, addressing);
                expect(g.family_mask == 0 && g.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
                       what + ": GeoJSON null geometry reports a family");
            }
        }

        // Hand-written spellings, for a readable first failure.
        Column fixed;
        auto add = [&](Geometry g) {
            fixed.rows.push_back(g);
            fixed.valid.push_back(true);
        };
        Geometry g;
        g.family = MULTIPOINT;
        g.members = {{{{1, 2, 0, 0}}}, {{{3, 4, 0, 0}}}};
        add(g);
        g.bare_multipoint = true;
        add(g);
        g.dims = CUGEO_GEOMETRY_CUDA_XYZM;
        g.members = {{{{1, 2, 3, 4}}}, {{{-0.0, 5e-324, 1e300, -7}}}};
        add(g);
        g = Geometry{};
        g.family = MULTILINESTRING;
        g.dims = CUGEO_GEOMETRY_CUDA_XYM;
        g.members = {{{{0, 0, 0, 1}, {1, 1, 0, 2}}}, {{{2, 2, 0, 3}, {3, 3, 0, 4}, {4, 4, 0, 5}}}};
        add(g);
        g.empty = true;
        add(g);
        g.family = MULTIPOINT;
        add(g);
        compare_all("fixed", fixed, {CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_ANY});
        std::puts("text_differential: ok");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "text_differential: %s\n", e.what());
        return 1;
    }
}
