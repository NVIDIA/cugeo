// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// ESRI Shapefile test fixtures: an in-memory .shp/.shx writer that follows the
// ESRI whitepaper byte for byte, and an independent host reference for the
// normalized layout the decoder must produce (ESRI ring semantics, per-row
// LineString/MultiLineString, Z/M retention).
#include "cugeo/geometry/cuda/api.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace shapefile_fixture {
inline void expect(bool value, const std::string& message) { if (!value) throw std::runtime_error(message); }

using Coord = std::array<double, 4>; // x, y, z, m
using Ring = std::vector<Coord>;

// type 0 writes a Null record. parts holds the record's parts (rings, line
// parts, or for MultiPoint/Point a single part of points). m selects whether
// the optional M section is written (Z and M shape types only).
struct Record {
    int32_t type = 0;
    std::vector<Ring> parts;
    bool m = true;
};

inline Coord c(double x, double y) { return {x, y, 10 * x + y, 1000 + x}; }
// Clockwise (exterior) and counterclockwise (hole) axis-aligned squares.
inline Ring cw_square(double x, double y, double s) { return {c(x, y), c(x, y + s), c(x + s, y + s), c(x + s, y), c(x, y)}; }
inline Ring ccw_square(double x, double y, double s) { return {c(x, y), c(x + s, y), c(x + s, y + s), c(x, y + s), c(x, y)}; }

inline int base_of(int32_t t) {
    switch (t) {
    case 0: return 0;
    case 1: case 11: case 21: return 1;
    case 3: case 13: case 23: return 3;
    case 5: case 15: case 25: return 5;
    case 8: case 18: case 28: return 8;
    default: return -1;
    }
}
inline bool z_of(int32_t t) { return t == 11 || t == 13 || t == 15 || t == 18; }
inline bool m_of(int32_t t) { return t == 21 || t == 23 || t == 25 || t == 28; }

struct Writer {
    std::vector<uint8_t> b;
    void be32(uint32_t v) { for (int s = 24; s >= 0; s -= 8) b.push_back(uint8_t(v >> s)); }
    void le32(int32_t v) { uint32_t u = uint32_t(v); for (int s = 0; s < 32; s += 8) b.push_back(uint8_t(u >> s)); }
    void f64(double v) { uint8_t t[8]; std::memcpy(t, &v, 8); b.insert(b.end(), t, t + 8); }
};

struct Files { std::vector<uint8_t> shp, shx; };

inline std::vector<uint8_t> content(int32_t file_type, const Record& r) {
    Writer w;
    if (r.type == 0) { w.le32(0); return w.b; }
    w.le32(r.type);
    const int base = base_of(file_type);
    const bool z = z_of(file_type), m = (z || m_of(file_type)) && r.m;
    std::vector<Coord> points;
    for (const auto& p : r.parts) points.insert(points.end(), p.begin(), p.end());
    if (base == 1) {
        const auto& p = points.at(0);
        w.f64(p[0]); w.f64(p[1]);
        if (z) w.f64(p[2]);
        if (m_of(file_type) || (z && r.m)) w.f64(p[3]);
        return w.b;
    }
    double xmin = INFINITY, ymin = INFINITY, xmax = -INFINITY, ymax = -INFINITY;
    for (const auto& p : points) { xmin = std::fmin(xmin, p[0]); ymin = std::fmin(ymin, p[1]); xmax = std::fmax(xmax, p[0]); ymax = std::fmax(ymax, p[1]); }
    if (points.empty()) xmin = ymin = xmax = ymax = 0;
    w.f64(xmin); w.f64(ymin); w.f64(xmax); w.f64(ymax);
    if (base != 8) w.le32(int32_t(r.parts.size()));
    w.le32(int32_t(points.size()));
    if (base != 8) {
        int32_t start = 0;
        for (const auto& p : r.parts) { w.le32(start); start += int32_t(p.size()); }
    }
    for (const auto& p : points) { w.f64(p[0]); w.f64(p[1]); }
    if (points.empty()) return w.b;
    auto section = [&](unsigned k) {
        double lo = INFINITY, hi = -INFINITY;
        for (const auto& p : points) { lo = std::fmin(lo, p[k]); hi = std::fmax(hi, p[k]); }
        w.f64(lo); w.f64(hi);
        for (const auto& p : points) w.f64(p[k]);
    };
    if (z) section(2);
    if (m) section(3);
    return w.b;
}

// gap inserts that many filler bytes before every record (an even count keeps
// the .shx word addressing valid and misaligns every record by 2 bytes).
inline Files build(int32_t file_type, const std::vector<Record>& records, uint32_t gap = 0) {
    Writer shp, shx;
    std::vector<std::vector<uint8_t>> bodies;
    for (const auto& r : records) bodies.push_back(content(file_type, r));
    uint64_t shp_bytes = 100;
    for (const auto& body : bodies) shp_bytes += gap + 8 + body.size();
    const uint64_t shx_bytes = 100 + 8 * records.size();
    auto header = [&](Writer& w, uint64_t bytes) {
        w.be32(9994); for (int i = 0; i < 5; ++i) w.be32(0);
        w.be32(uint32_t(bytes / 2)); w.le32(1000); w.le32(file_type);
        for (int i = 0; i < 8; ++i) w.f64(0.0);
    };
    header(shp, shp_bytes); header(shx, shx_bytes);
    for (size_t i = 0; i < bodies.size(); ++i) {
        for (uint32_t g = 0; g < gap; ++g) shp.b.push_back(0xEE);
        shx.be32(uint32_t(shp.b.size() / 2)); shx.be32(uint32_t(bodies[i].size() / 2));
        shp.be32(uint32_t(i + 1)); shp.be32(uint32_t(bodies[i].size() / 2));
        shp.b.insert(shp.b.end(), bodies[i].begin(), bodies[i].end());
    }
    return {shp.b, shx.b};
}

// The expected normalized layout.
struct Layout {
    std::vector<double> coordinates; // 4 per vertex
    std::vector<uint8_t> states, dimensions, families;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    uint32_t family_mask = 0, axes_mask = 0;
    uint64_t parts() const { return part_rings.size() - 1; }
    uint64_t rings() const { return ring_coordinates.size() - 1; }
    uint64_t vertices() const { return coordinates.size() / 4; }
};

// Plain shoelace sum in source order.
inline double shoelace(const Ring& r) {
    double s = 0;
    for (size_t i = 0; i + 1 < r.size(); ++i) s += r[i][0] * r[i + 1][1] - r[i + 1][0] * r[i][1];
    return 0.5 * s;
}
// -1 boundary, 0 outside, 1 inside (classic even-odd with exact edge test).
inline int locate(const Ring& r, double x, double y) {
    bool inside = false;
    for (size_t i = 0; i + 1 < r.size(); ++i) {
        const double ax = r[i][0], ay = r[i][1], bx = r[i + 1][0], by = r[i + 1][1];
        const double cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
        if (cross == 0 && x >= std::fmin(ax, bx) && x <= std::fmax(ax, bx) && y >= std::fmin(ay, by) && y <= std::fmax(ay, by))
            return -1;
        if ((ay > y) != (by > y)) {
            const double xi = ax + (y - ay) * (bx - ax) / (by - ay);
            if (x < xi) inside = !inside;
        }
    }
    return inside ? 1 : 0;
}
inline bool contains(const Ring& outer, const Ring& inner) {
    double b[4] = {INFINITY, INFINITY, -INFINITY, -INFINITY}, h[4] = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (const auto& p : outer) { b[0] = std::fmin(b[0], p[0]); b[1] = std::fmin(b[1], p[1]); b[2] = std::fmax(b[2], p[0]); b[3] = std::fmax(b[3], p[1]); }
    for (const auto& p : inner) { h[0] = std::fmin(h[0], p[0]); h[1] = std::fmin(h[1], p[1]); h[2] = std::fmax(h[2], p[0]); h[3] = std::fmax(h[3], p[1]); }
    if (!(b[0] <= h[0] && b[1] <= h[1] && b[2] >= h[2] && b[3] >= h[3])) return false;
    for (size_t t = 0; t + 1 < inner.size(); ++t) {
        const int where = locate(outer, inner[t][0], inner[t][1]);
        if (where >= 0) return where == 1;
    }
    return true;
}

// Polygon record rings in output order: exteriors (including promoted orphan
// holes) in source order, each followed by its holes in source order.
inline std::vector<std::vector<Ring>> group_rings(const std::vector<Ring>& rings) {
    const size_t n = rings.size();
    std::vector<double> area(n);
    for (size_t i = 0; i < n; ++i) area[i] = shoelace(rings[i]);
    std::vector<size_t> parent(n);
    for (size_t i = 0; i < n; ++i) {
        parent[i] = i;
        if (!(area[i] > 0)) continue;
        double best = INFINITY;
        for (size_t e = 0; e < n; ++e) {
            if (e == i || area[e] > 0) continue;
            if (-area[e] < best && contains(rings[e], rings[i])) { best = -area[e]; parent[i] = e; }
        }
    }
    std::vector<std::vector<Ring>> polygons;
    for (size_t e = 0; e < n; ++e) {
        if (parent[e] != e) continue;
        polygons.push_back({rings[e]});
        for (size_t h = 0; h < n; ++h) if (h != e && parent[h] == e) polygons.back().push_back(rings[h]);
    }
    return polygons;
}

inline Layout reference(int32_t file_type, const std::vector<Record>& records, bool region_layout) {
    Layout out;
    const int base = base_of(file_type);
    const bool z = z_of(file_type), mt = m_of(file_type);
    const uint8_t default_dim = z ? CUGEO_GEOMETRY_CUDA_XYZ : (mt ? CUGEO_GEOMETRY_CUDA_XYM : CUGEO_GEOMETRY_CUDA_XY);
    const uint8_t default_family = base == 8 ? 4 : base == 3 ? 2 : 3;
    // ESRI "no data" M values (below -1e38) decode as a quiet NaN.
    auto push = [&](const Coord& p, uint8_t dim) {
        const double m = (dim & 2) ? (p[3] < -1e38 ? std::numeric_limits<double>::quiet_NaN() : p[3]) : 0.0;
        out.coordinates.insert(out.coordinates.end(), {p[0], p[1], (dim & 1) ? p[2] : 0.0, m});
    };
    for (const auto& r : records) {
        size_t points = 0;
        for (const auto& p : r.parts) points += p.size();
        uint8_t dim = default_dim;
        if (r.type != 0 && points) dim = uint8_t((z ? 1 : 0) | ((((z || mt) && r.m) || (mt && base == 1)) ? 2 : 0));
        // A Null record is a NULL row laid out as WKB lays one out: XY, in the
        // region layout with the lowest family of the column's family_mask
        // (the type's default family with no present row), set below.
        if (r.type == 0) {
            dim = CUGEO_GEOMETRY_CUDA_XY;
            out.axes_mask |= 1u << CUGEO_GEOMETRY_CUDA_XY;
        }
        out.dimensions.push_back(dim);
        if (!region_layout) {
            if (r.type == 0) { out.states.push_back(CUGEO_GEOMETRY_CUDA_NULL); push({0, 0, 0, 0}, 0); continue; }
            out.states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
            push(r.parts.at(0).at(0), dim);
            out.family_mask |= CUGEO_GEOMETRY_CUDA_FAMILY_POINT; out.axes_mask |= 1u << dim;
            continue;
        }
        uint8_t family = default_family;
        if (r.type == 0) {
            out.states.push_back(CUGEO_GEOMETRY_CUDA_NULL); out.families.push_back(0);
            out.row_parts.push_back(out.parts());
            continue;
        }
        auto add_ring = [&](const Ring& ring) {
            out.ring_coordinates.back() = out.vertices();
            for (const auto& p : ring) push(p, dim);
            out.ring_coordinates.push_back(out.vertices());
        };
        auto add_part = [&](const std::vector<Ring>& rings) {
            out.part_rings.back() = out.rings();
            for (const auto& ring : rings) add_ring(ring);
            out.part_rings.push_back(out.rings());
        };
        if (base == 8) {
            for (const auto& p : r.parts) for (const auto& q : p) add_part({{q}});
        } else if (base == 3) {
            family = r.parts.size() > 1 ? 5 : 2;
            for (const auto& p : r.parts) add_part({p});
        } else {
            const auto polygons = group_rings(r.parts);
            family = polygons.size() > 1 ? 6 : 3;
            for (const auto& polygon : polygons) add_part(polygon);
        }
        out.states.push_back(points ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY);
        out.families.push_back(family);
        out.row_parts.push_back(out.parts());
        out.family_mask |= 1u << (family - 1); out.axes_mask |= 1u << dim;
    }
    uint8_t null_family = default_family;
    for (uint8_t f = 1; f <= 6; ++f)
        if (out.family_mask & (1u << (f - 1))) { null_family = f; break; }
    if (region_layout)
        for (size_t row = 0; row < records.size(); ++row)
            if (records[row].type == 0) out.families[row] = null_family;
    return out;
}

// Seeded records of one shape type: about one in ten Null, one in twelve
// EMPTY (non-Point types), random Point/MultiPoint/PolyLine parts, and
// polygons of one to three far-apart clockwise exteriors each followed by up
// to two counterclockwise holes. Z types write the optional M section at
// random.
inline std::vector<Record> random_records(int32_t t, size_t rows, std::mt19937_64& rng) {
    auto coordinate = [&] { return double(int64_t(rng() % 2000001) - 1000000) / 1024.0; };
    auto random_line = [&](size_t minimum) {
        Ring r(minimum + rng() % 4);
        for (auto& p : r) p = c(coordinate(), coordinate());
        return r;
    };
    const int base = base_of(t);
    std::vector<Record> records;
    for (size_t i = 0; i < rows; ++i) {
        const bool m = z_of(t) ? (rng() & 1) != 0 : true;
        if (rng() % 10 == 0) { records.push_back(Record{0, {}, true}); continue; }
        if (base != 1 && rng() % 12 == 0) { records.push_back(Record{t, {}, m}); continue; }
        if (base == 1) { records.push_back(Record{t, {{c(coordinate(), coordinate())}}, m}); continue; }
        if (base == 8) { records.push_back(Record{t, {random_line(1)}, m}); continue; }
        if (base == 3) {
            std::vector<Ring> parts(1 + rng() % 3);
            for (auto& p : parts) p = random_line(2);
            records.push_back(Record{t, parts, m});
            continue;
        }
        std::vector<Ring> rings;
        const unsigned exteriors = 1 + unsigned(rng() % 3);
        for (unsigned e = 0; e < exteriors; ++e) {
            const double x = 1000.0 * e + double(rng() % 64) / 8.0, y = double(rng() % 64) / 8.0;
            rings.push_back(cw_square(x, y, 100));
            for (unsigned h = 0, holes = unsigned(rng() % 3); h < holes; ++h)
                rings.push_back(ccw_square(x + 10 + 30 * h, y + 10, 20));
        }
        records.push_back(Record{t, rings, m});
    }
    return records;
}

// ISO WKB (little endian) of a record: the geometry the Shapefile decoder
// must lay out, in the WKB decoder's canonical form (MultiPoint one member per
// point, PolyLine a LineString or a MultiLineString, Polygon grouped by ESRI
// ring semantics into a Polygon or a MultiPolygon) with the dimension the
// decoder assigns. Null records are NULL rows and have no WKB.
namespace wkb_encode {
inline void u32(std::vector<uint8_t>& o, uint32_t v) { for (int i = 0; i < 4; ++i) o.push_back(uint8_t(v >> (8 * i))); }
inline void f64(std::vector<uint8_t>& o, double v) {
    uint64_t b; std::memcpy(&b, &v, 8);
    for (int i = 0; i < 8; ++i) o.push_back(uint8_t(b >> (8 * i)));
}
inline void head(std::vector<uint8_t>& o, uint32_t family, unsigned dim) { o.push_back(1); u32(o, family + 1000u * dim); }
inline void vertex(std::vector<uint8_t>& o, const Coord& p, unsigned dim) {
    f64(o, p[0]); f64(o, p[1]);
    if (dim & 1) f64(o, p[2]);
    if (dim & 2) f64(o, p[3]);
}
inline void sequence(std::vector<uint8_t>& o, const Ring& r, unsigned dim) { u32(o, uint32_t(r.size())); for (auto& p : r) vertex(o, p, dim); }
inline void polygon_body(std::vector<uint8_t>& o, const std::vector<Ring>& rings, unsigned dim) {
    u32(o, uint32_t(rings.size())); for (auto& r : rings) sequence(o, r, dim);
}
// The record's WKB and the dimension the Shapefile decoder assigns it.
// multi writes every PolyLine record as a MultiLineString and every Polygon
// record as a MultiPolygon (the native GeoArrow type of a mixed column).
inline std::vector<uint8_t> record(int32_t type, const Record& r, bool multi = false) {
    const int base = base_of(type);
    const bool z = z_of(type), mt = m_of(type);
    size_t points = 0;
    for (const auto& p : r.parts) points += p.size();
    unsigned dim = z ? CUGEO_GEOMETRY_CUDA_XYZ : (mt ? CUGEO_GEOMETRY_CUDA_XYM : CUGEO_GEOMETRY_CUDA_XY);
    if (points) dim = (z ? 1u : 0u) | ((((z || mt) && r.m) || (mt && base == 1)) ? 2u : 0u);
    std::vector<uint8_t> o;
    if (base == 1) { head(o, 1, dim); vertex(o, r.parts.at(0).at(0), dim); }
    else if (base == 8) {
        head(o, 4, dim); u32(o, uint32_t(points));
        for (const auto& p : r.parts) for (const auto& q : p) { head(o, 1, dim); vertex(o, q, dim); }
    } else if (base == 3) {
        if (r.parts.size() <= 1 && !multi) { head(o, 2, dim); if (r.parts.empty()) u32(o, 0); else sequence(o, r.parts[0], dim); }
        else { head(o, 5, dim); u32(o, uint32_t(r.parts.size())); for (const auto& p : r.parts) { head(o, 2, dim); sequence(o, p, dim); } }
    } else {
        const auto polygons = group_rings(r.parts);
        if (polygons.size() <= 1 && !multi) { head(o, 3, dim); polygon_body(o, polygons.empty() ? std::vector<Ring>{} : polygons[0], dim); }
        else { head(o, 6, dim); u32(o, uint32_t(polygons.size())); for (const auto& p : polygons) { head(o, 3, dim); polygon_body(o, p, dim); } }
    }
    return o;
}
}  // namespace wkb_encode

} // namespace shapefile_fixture
