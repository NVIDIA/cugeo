// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../../src/runtime/runtime.h"
#include "exact_dyadic.hpp"

// Captured buffer/union fixtures (tools/geometry_buffer_oracle.py) use
// little-endian XY WKB/EWKB without SRID; EMPTY Multi members are ringless parts.
// Ring comparisons permit rotation; simplicity, crossings and hole placement are exact.


#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace buffer_fixture {

struct P {
    double x, y;
};
inline bool operator==(P a, P b) { return a.x == b.x && a.y == b.y; }
using Ring = std::vector<P>;     // closed: first == last
using Polygon = std::vector<Ring>;  // shell, then holes

struct Geometry {
    uint8_t family = 0;  // 1 Point .. 6 MultiPolygon
    std::vector<std::vector<Ring>> parts;  // an EMPTY member: no ring
    bool empty() const {
        return std::all_of(parts.begin(), parts.end(), [](const auto& p) { return p.empty(); });
    }
};

[[noreturn]] inline void fail(const std::string& message) { throw std::runtime_error(message); }
inline void expect(bool condition, const std::string& message) {
    if (!condition) fail(message);
}
inline void checked(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) fail(std::string(operation) + ": " + cudaGetErrorString(status));
}

using Row = std::map<std::string, std::string>;

inline std::vector<Row> read_tsv(const std::string& path) {
    std::ifstream in(path);
    expect(bool(in), "cannot open " + path);
    std::string line;
    std::getline(in, line);
    std::vector<std::string> header;
    {
        std::stringstream fields(line);
        std::string field;
        while (std::getline(fields, field, '\t')) header.push_back(field);
    }
    std::vector<Row> rows;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream fields(line);
        std::string field;
        Row row;
        for (const auto& name : header) {
            std::getline(fields, field, '\t');
            row[name] = field;
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

inline std::vector<uint8_t> decode_hex(const std::string& text) {
    auto nibble = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return uint8_t(c - '0');
        if (c >= 'a' && c <= 'f') return uint8_t(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return uint8_t(c - 'A' + 10);
        fail("invalid hex digit");
    };
    expect(text.size() % 2 == 0, "odd hex length");
    std::vector<uint8_t> bytes(text.size() / 2);
    for (size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = uint8_t((nibble(text[2 * i]) << 4) | nibble(text[2 * i + 1]));
    return bytes;
}

class WkbReader {
  public:
    explicit WkbReader(std::vector<uint8_t> bytes) : bytes_(std::move(bytes)) {}
    Geometry read() {
        Geometry g;
        g.family = 0;
        read_into(g, true);
        expect(at_ == bytes_.size(), "trailing WKB bytes");
        return g;
    }

  private:
    template <class T>
    T value() {
        expect(at_ + sizeof(T) <= bytes_.size(), "truncated WKB");
        T v;
        std::memcpy(&v, bytes_.data() + at_, sizeof(T));
        at_ += sizeof(T);
        return v;
    }
    uint32_t header() {
        expect(value<uint8_t>() == 1, "fixture WKB must be little-endian");
        const uint32_t type = value<uint32_t>();
        expect(type >= 1 && type <= 6, "fixture WKB must be an XY Point..MultiPolygon");
        return type;
    }
    Ring points() {
        Ring ring(value<uint32_t>());
        for (auto& p : ring) {
            p.x = value<double>();
            p.y = value<double>();
        }
        return ring;
    }
    void read_into(Geometry& g, bool top) {
        const uint32_t type = header();
        if (top) g.family = uint8_t(type);
        switch (type) {
            case 1: {
                P p{value<double>(), value<double>()};
                if (!std::isnan(p.x)) g.parts.push_back({Ring{p}});
                else if (!top) g.parts.emplace_back();
                break;
            }
            case 2: {
                Ring ring = points();
                if (!ring.empty()) g.parts.push_back({ring});
                else if (!top) g.parts.emplace_back();
                break;
            }
            case 3: {
                std::vector<Ring> rings(value<uint32_t>());
                for (auto& ring : rings) ring = points();
                if (!rings.empty() || !top) g.parts.push_back(rings);
                break;
            }
            default: {
                const uint32_t count = value<uint32_t>();
                for (uint32_t i = 0; i < count; ++i) read_into(g, false);
            }
        }
    }
    std::vector<uint8_t> bytes_;
    size_t at_ = 0;
};

inline Geometry parse_wkb_hex(const std::string& text) { return WkbReader(decode_hex(text)).read(); }

// The polygons of a result: a Polygon / MultiPolygon's parts; nothing for a
// lower-dimension result (the region engine's output is its areal part).
inline std::vector<Polygon> polygons_of(const Geometry& g) {
    return g.family == 3 || g.family == 6 ? g.parts : std::vector<Polygon>{};
}

// Rows of a region column as the SDK lays them out (4 slots per vertex).
struct HostColumn {
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    std::vector<uint8_t> states, families, dimensions;
    void add(const Geometry& g) {
        families.push_back(g.family);
        dimensions.push_back(0);
        states.push_back(g.empty() ? 1 : 2);
        for (const auto& part : g.parts) {
            for (const auto& ring : part) {
                for (const auto& p : ring) {
                    coordinates.insert(coordinates.end(), {p.x, p.y, 0.0, 0.0});
                }
                ring_coordinates.push_back(coordinates.size() / 4);
            }
            part_rings.push_back(ring_coordinates.size() - 1);
        }
        row_parts.push_back(part_rings.size() - 1);
    }
    void add_null() {
        families.push_back(3);
        dimensions.push_back(0);
        states.push_back(0);
        row_parts.push_back(part_rings.size() - 1);
    }
};

template <class T>
struct DeviceArray {
    T* data = nullptr;
    size_t count = 0;
    DeviceArray() = default;
    explicit DeviceArray(size_t n) : count(n) {
        checked(cudaMalloc(&data, std::max<size_t>(n, 1) * sizeof(T)), "cudaMalloc");
    }
    // Uploads on the legacy default stream: ordered before later legacy-stream
    // work only. A consumer on a non-blocking stream takes the stream form.
    explicit DeviceArray(const std::vector<T>& host) : DeviceArray(host.size()) {
        if (!host.empty())
            checked(cudaMemcpy(data, host.data(), host.size() * sizeof(T),
                               cudaMemcpyHostToDevice),
                    "upload");
    }
    // Uploads ordered on `stream`.
    DeviceArray(const std::vector<T>& host, cudaStream_t stream) : DeviceArray(host.size()) {
        if (!host.empty())
            checked(cudaMemcpyAsync(data, host.data(), host.size() * sizeof(T),
                                    cudaMemcpyHostToDevice, stream),
                    "upload");
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    DeviceArray(DeviceArray&& o) noexcept : data(o.data), count(o.count) { o.data = nullptr; }
    DeviceArray& operator=(DeviceArray&& o) noexcept {
        std::swap(data, o.data);
        std::swap(count, o.count);
        return *this;
    }
    ~DeviceArray() {
        if (data) cudaFree(data);
    }
    std::vector<T> host(size_t n) const {
        std::vector<T> out(n);
        if (n) checked(cudaMemcpy(out.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost),
                       "download");
        return out;
    }
    std::vector<T> host() const { return host(count); }
};

struct DeviceColumn {
    DeviceArray<double> coordinates;
    DeviceArray<uint64_t> row_parts, part_rings, ring_coordinates;
    DeviceArray<uint8_t> states, families, dimensions;
    uint64_t rows, parts, rings, vertices;
    explicit DeviceColumn(const HostColumn& h)
        : coordinates(h.coordinates), row_parts(h.row_parts), part_rings(h.part_rings),
          ring_coordinates(h.ring_coordinates), states(h.states), families(h.families),
          dimensions(h.dimensions), rows(h.states.size()), parts(h.part_rings.size() - 1),
          rings(h.ring_coordinates.size() - 1), vertices(h.coordinates.size() / 4) {}
    cugeo_geometry_cuda_rt_zones zones() const {
        cugeo_geometry_cuda_rt_zones z{};
        z.coordinates = coordinates.data;
        z.row_parts = row_parts.data;
        z.part_rings = part_rings.data;
        z.ring_coordinates = ring_coordinates.data;
        z.states = states.data;
        z.families = families.data;
        z.dimensions = dimensions.data;
        z.rows = rows;
        z.parts = parts;
        z.rings = rings;
        z.vertices = vertices;
        return z;
    }
};

// Ring equality up to the start vertex (both closed, same direction).
inline bool same_ring_rotated(const Ring& a, const Ring& b) {
    if (a.size() != b.size() || a.size() < 2) return a.size() == b.size() && a == b;
    const size_t m = a.size() - 1;
    for (size_t k = 0; k < m; ++k) {
        if (!(b[k] == a[0])) continue;
        bool all = true;
        for (size_t i = 0; i < m && all; ++i) all = b[(i + k) % m] == a[i];
        if (all) return true;
    }
    return false;
}

// Every expected ring equal to a distinct actual ring (start vertex aside).
inline bool same_ring_sets(const std::vector<Ring>& expected, const std::vector<Ring>& actual) {
    if (expected.size() != actual.size()) return false;
    std::vector<bool> used(actual.size(), false);
    for (const auto& ring : expected) {
        size_t j = 0;
        while (j < actual.size() && (used[j] || !same_ring_rotated(ring, actual[j]))) ++j;
        if (j == actual.size()) return false;
        used[j] = true;
    }
    return true;
}

// Largest distance from a vertex of one ring to the nearest vertex of the
// other (both ways): the size of a non-exact difference.
inline double vertex_distance(const Ring& a, const Ring& b) {
    auto one_way = [](const Ring& u, const Ring& v) {
        double worst = 0.0;
        for (const auto& p : u) {
            double best = INFINITY;
            for (const auto& q : v) best = std::min(best, std::hypot(p.x - q.x, p.y - q.y));
            worst = std::max(worst, best);
        }
        return worst;
    };
    return std::max(one_way(a, b), one_way(b, a));
}

// Signed area (counterclockwise positive), about the first point.
inline double ring_area(const Ring& r) {
    if (r.empty()) return 0.0;
    const P o = r[0];
    double sum = 0.0;
    for (size_t i = 0; i + 1 < r.size(); ++i)
        sum += (r[i].x - o.x) * (r[i + 1].y - o.y) - (r[i + 1].x - o.x) * (r[i].y - o.y);
    return sum / 2.0;
}

inline double polygons_area(const std::vector<Polygon>& polygons) {
    double total = 0.0;
    for (const auto& polygon : polygons)
        for (size_t i = 0; i < polygon.size(); ++i)
            total += (i == 0 ? 1.0 : -1.0) * std::fabs(ring_area(polygon[i]));
    return total;
}

// Matches every expected ring to a distinct actual ring; "" when all match
// exactly, else a description with the worst vertex distance.
inline std::string compare_ring_sets(const std::vector<Ring>& expected,
                                     const std::vector<Ring>& actual) {
    std::ostringstream out;
    if (expected.size() != actual.size())
        out << "ring count " << actual.size() << " != expected " << expected.size() << "; ";
    std::vector<bool> used(actual.size(), false);
    double worst = 0.0;
    size_t unmatched = 0;
    for (const auto& ring : expected) {
        size_t found = actual.size();
        for (size_t j = 0; j < actual.size() && found == actual.size(); ++j)
            if (!used[j] && same_ring_rotated(ring, actual[j])) found = j;
        if (found < actual.size()) {
            used[found] = true;
            continue;
        }
        ++unmatched;
        double best = INFINITY;
        size_t best_size = 0;
        for (size_t j = 0; j < actual.size(); ++j) {
            if (used[j]) continue;
            const double d = vertex_distance(ring, actual[j]);
            if (d < best) best = d, best_size = actual[j].size();
        }
        worst = std::max(worst, best);
        out << "ring of " << ring.size() << " unmatched (nearest " << best_size
            << " points at vertex distance " << best << "); ";
    }
    if (unmatched || expected.size() != actual.size()) return out.str();
    return "";
}

// The BUFFER coordinate tolerance (contracts/geometry-functions.md BUFFER)
// of a row: tau = 2^-46 max(S, |distance|), S the largest finite ordinate
// magnitude of its input.
inline double input_scale(const Geometry& input) {
    double scale = 0.0;
    for (const auto& part : input.parts)
        for (const auto& ring : part)
            for (const auto& p : ring)
                for (const double v : {p.x, p.y})
                    if (std::isfinite(v)) scale = std::max(scale, std::fabs(v));
    return scale;
}

inline double buffer_tolerance(const Geometry& input, double distance) {
    return 0x1p-46 * std::fmax(input_scale(input), std::fabs(distance));
}

// A row at a nonzero distance whose vertex filter distance (1e-4 |distance|)
// is below 2^-40 S: its vertex counts may differ from the reference's.
inline bool resolution_limited(const Geometry& input, double distance) {
    return distance != 0.0 && 1e-4 * std::fabs(distance) < 0x1p-40 * input_scale(input);
}

// The distance from p to the closed segment ab, and the fraction along ab of
// its nearest point.
inline std::pair<double, double> project(P p, P a, P b) {
    const double dx = b.x - a.x, dy = b.y - a.y, length2 = dx * dx + dy * dy;
    const double t = length2 > 0.0 ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / length2 : 0.0;
    const double u = std::clamp(t, 0.0, 1.0);
    return {std::hypot(p.x - (a.x + u * dx), p.y - (a.y + u * dy)), u};
}

// How a closed ring follows another. `distance` is the largest distance from
// a vertex of one to the boundary of the other. `in_order` holds when every
// vertex lies within the limit and their positions, in ring order, go once
// around the other ring: the first vertex at its nearest point, each next one
// at its point within the limit that steps least from the last, a step back
// of at most twice the limit counting as negative. A ring no longer than four
// times the limit has no order to follow.
struct Following {
    double distance;
    bool in_order;
};

// How `from` follows `to`, each vertex's distance exact when it is at most
// `limit` (the segments within `limit` of the vertex are found through a grid
// of `to`'s pieces, each no longer than a cell). Both rings are scaled by one
// power of two first, so products of large ordinates stay finite.
inline Following follow(const Ring& from, const Ring& to, double limit) {
    if (from.empty()) return {0.0, true};
    if (to.empty()) return {INFINITY, false};
    double magnitude = limit;
    for (const Ring* r : {&from, &to})
        for (const auto& p : *r) magnitude = std::max({magnitude, std::fabs(p.x), std::fabs(p.y)});
    const int shift = magnitude > 0.0 && std::isfinite(magnitude) ? -std::ilogb(magnitude) : 0;
    const auto scaled = [&](P p) { return P{std::ldexp(p.x, shift), std::ldexp(p.y, shift)}; };
    const double reach = std::ldexp(limit, shift);
    double x0 = INFINITY, y0 = INFINITY, x1 = -INFINITY, y1 = -INFINITY;
    std::vector<double> at(to.size(), 0.0);  // arc length from to[0] to to[i]
    for (size_t i = 0; i < to.size(); ++i) {
        const P p = scaled(to[i]);
        x0 = std::fmin(x0, p.x), y0 = std::fmin(y0, p.y), x1 = std::fmax(x1, p.x),
        y1 = std::fmax(y1, p.y);
        if (i) at[i] = at[i - 1] + std::hypot(p.x - scaled(to[i - 1]).x, p.y - scaled(to[i - 1]).y);
    }
    const double around = at.back();
    const double extent = std::fmax(x1 - x0, y1 - y0);
    double cell = std::max({4.0 * reach, around / double(std::max<size_t>(to.size(), 2) - 1),
                             extent / 4096.0});
    if (!(cell > 0.0) || !std::isfinite(cell)) cell = 1.0;
    using Cell = std::pair<int64_t, int64_t>;
    const auto cell_of = [&](double x, double y) {
        return Cell{int64_t(std::floor((x - x0) / cell)), int64_t(std::floor((y - y0) / cell))};
    };
    std::map<Cell, std::vector<uint32_t>> grid;
    for (size_t i = 0; i + 1 < to.size(); ++i) {
        const P a = scaled(to[i]), b = scaled(to[i + 1]);
        const double span = std::hypot(b.x - a.x, b.y - a.y);
        const size_t pieces = std::isfinite(span) ? size_t(std::ceil(span / cell)) + 1 : 1;
        for (size_t k = 0; k < pieces; ++k) {
            const double s0 = double(k) / pieces, s1 = double(k + 1) / pieces;
            const P c{a.x + s0 * (b.x - a.x), a.y + s0 * (b.y - a.y)};
            const P d{a.x + s1 * (b.x - a.x), a.y + s1 * (b.y - a.y)};
            const double lx = std::fmin(c.x, d.x) - reach, hx = std::fmax(c.x, d.x) + reach;
            const double ly = std::fmin(c.y, d.y) - reach, hy = std::fmax(c.y, d.y) + reach;
            if (!std::isfinite(lx + hx + ly + hy)) continue;
            const Cell low = cell_of(lx, ly), high = cell_of(hx, hy);
            for (int64_t x = low.first; x <= high.first; ++x)
                for (int64_t y = low.second; y <= high.second; ++y) {
                    auto& cells = grid[{x, y}];
                    if (cells.empty() || cells.back() != i) cells.push_back(uint32_t(i));
                }
        }
    }
    const bool ordered = around > 4.0 * reach;
    const auto step = [&](double a, double b) {
        double s = std::fmod(b - a, around);
        if (s < 0.0) s += around;
        return s > around - 2.0 * reach ? s - around : s;
    };
    const size_t vertices = from.size() > 1 && from.front().x == from.back().x &&
                                    from.front().y == from.back().y
                                ? from.size() - 1
                                : from.size();
    double worst = 0.0, first = 0.0, here = 0.0, walked = 0.0;
    for (size_t v = 0; v < from.size(); ++v) {
        const P p = scaled(from[v]);
        double best = INFINITY, position = 0.0, least = INFINITY;
        const auto it = std::isfinite(p.x + p.y) ? grid.find(cell_of(p.x, p.y)) : grid.end();
        if (it != grid.end())
            for (const uint32_t i : it->second) {
                const auto [d, t] = project(p, scaled(to[i]), scaled(to[i + 1]));
                const double s = at[i] + t * (at[i + 1] - at[i]);
                if (v == 0 ? d < best || (d == best && s < position)
                           : d <= reach && ordered && step(here, s) < least)
                    position = s, least = v == 0 ? least : step(here, s);
                best = std::fmin(best, d);
            }
        if (!(best <= reach))
            for (size_t i = 0; i + 1 < to.size(); ++i)
                best = std::fmin(best, project(p, scaled(to[i]), scaled(to[i + 1])).first);
        if (to.size() == 1) best = std::hypot(p.x - scaled(to[0]).x, p.y - scaled(to[0]).y);
        worst = std::fmax(worst, best);
        if (!ordered || !(best <= reach) || v >= vertices) continue;
        if (v == 0) first = here = position;
        else walked += least, here = position;
    }
    const bool in_order = worst <= reach && (!ordered || std::round((walked + step(here, first)) /
                                                                    around) == 1.0);
    return {std::ldexp(worst, -shift), in_order};
}

// How two rings follow each other: the larger distance, in order both ways.
inline Following follow_both(const Ring& a, const Ring& b, double limit) {
    const Following ab = follow(a, b, limit);
    if (!(ab.distance <= limit)) return {ab.distance, false};
    const Following ba = follow(b, a, limit);
    return {std::fmax(ab.distance, ba.distance), ab.in_order && ba.in_order};
}

struct Box {
    double x0 = INFINITY, y0 = INFINITY, x1 = -INFINITY, y1 = -INFINITY;
};
inline Box ring_box(const Ring& r) {
    Box b;
    for (const auto& p : r)
        b = {std::fmin(b.x0, p.x), std::fmin(b.y0, p.y), std::fmax(b.x1, p.x), std::fmax(b.y1, p.y)};
    return b;
}
// The largest difference of two boxes' sides: a lower bound of the rings'
// boundary distance.
inline double box_distance(const Box& a, const Box& b) {
    return std::fmax(std::fmax(std::fabs(a.x0 - b.x0), std::fabs(a.y0 - b.y0)),
                     std::fmax(std::fabs(a.x1 - b.x1), std::fabs(a.y1 - b.y1)));
}

// Rings of a buffer compared by the BUFFER tolerance: every expected ring
// matched to a distinct actual ring of the same direction (the sign of its
// area), the same vertex count when `same_count`, that follows it within
// `tolerance` in order both ways (follow_both); any ring order and start
// vertex. "" when the ring counts agree and every ring matches, else a
// description. *worst, when given, grows to the largest boundary distance of
// a matched pair.
inline std::string compare_ring_sets_within(const std::vector<Ring>& expected,
                                            const std::vector<Ring>& actual, double tolerance,
                                            bool same_count, double* worst = nullptr) {
    std::ostringstream out;
    if (expected.size() != actual.size()) {
        out << "ring count " << actual.size() << " != expected " << expected.size();
        return out.str();
    }
    std::vector<Box> boxes;
    for (const auto& ring : actual) boxes.push_back(ring_box(ring));
    std::vector<bool> used(actual.size(), false);
    for (size_t i = 0; i < expected.size(); ++i) {
        const Box box = ring_box(expected[i]);
        const bool ccw = ring_area(expected[i]) > 0.0;
        size_t found = actual.size(), nearest = actual.size();
        double found_distance = INFINITY, nearest_box = INFINITY;
        for (size_t j = 0; j < actual.size() && found == actual.size(); ++j) {
            if (used[j] || (same_count && actual[j].size() != expected[i].size()) ||
                (ring_area(actual[j]) > 0.0) != ccw)
                continue;
            const double apart = box_distance(box, boxes[j]);
            if (apart < nearest_box) nearest_box = apart, nearest = j;
            if (!(apart <= tolerance)) continue;
            const Following f = follow_both(expected[i], actual[j], tolerance);
            if (f.distance <= tolerance && f.in_order) found = j, found_distance = f.distance;
        }
        if (found == actual.size()) {
            out << "ring " << i << " of " << expected[i].size() << " points ("
                << (ccw ? "counterclockwise" : "clockwise") << "): ";
            if (nearest == actual.size()) {
                out << "no ring of the same direction" << (same_count ? " and count" : "");
                return out.str();
            }
            const Following f = follow_both(expected[i], actual[nearest], tolerance);
            out << "nearest ring of " << actual[nearest].size() << " points at boundary distance "
                << f.distance << " (tau " << tolerance << ")"
                << (f.distance <= tolerance ? ", out of order" : "");
            return out.str();
        }
        used[found] = true;
        if (worst) *worst = std::fmax(*worst, found_distance);
    }
    return "";
}

// The exact sign of (a - o) x (b - o): from binary64 when it clears that
// evaluation's error bound (with room for underflow), else in exact dyadic
// arithmetic. Points are finite.
inline int orientation(P o, P a, P b) {
    const double left = (a.x - o.x) * (b.y - o.y), right = (a.y - o.y) * (b.x - o.x);
    const double cross = left - right;
    const double bound = 4.0 * DBL_EPSILON * (std::fabs(left) + std::fabs(right)) + 0x1p-1060;
    if (std::isfinite(cross) && std::isfinite(bound) && std::fabs(cross) > bound)
        return cross > 0.0 ? 1 : -1;
    return exact_dyadic::cross(o.x, o.y, a.x, a.y, b.x, b.y).sign;
}

inline bool in_box(P a, P b, P p) {
    return std::fmin(a.x, b.x) <= p.x && p.x <= std::fmax(a.x, b.x) && std::fmin(a.y, b.y) <= p.y &&
           p.y <= std::fmax(a.y, b.y);
}

// How closed segments ab and cd meet, exactly: whether they cross at a point
// inside both, and the endpoints of either that lie on the other.
struct Meeting {
    bool proper = false;
    P ends[4];
    int count = 0;
};
inline Meeting meet(P a, P b, P c, P d) {
    const int o1 = orientation(a, b, c), o2 = orientation(a, b, d);
    const int o3 = orientation(c, d, a), o4 = orientation(c, d, b);
    Meeting m;
    m.proper = o1 * o2 < 0 && o3 * o4 < 0;
    const auto end = [&](P q, int o, P e, P f) {
        if (o == 0 && in_box(e, f, q)) m.ends[m.count++] = q;
    };
    end(c, o1, a, b);
    end(d, o2, a, b);
    end(a, o3, c, d);
    end(b, o4, c, d);
    return m;
}

// Whether the rays from o through p and through q point the same way, exactly.
inline bool along(P o, P p, P q) {
    const auto side = [](double v, double w) { return (v > w) - (v < w); };
    return orientation(o, p, q) == 0 && side(p.x, o.x) == side(q.x, o.x) &&
           side(p.y, o.y) == side(q.y, o.y);
}

// Whether the ray from o through w lies strictly inside the angle of at most
// half a turn between the rays through u and v (counterclockwise from u when
// they are opposite); w is on neither, and u and v do not point the same way.
inline bool within(P o, P u, P v, P w) {
    if (orientation(o, u, v) < 0) std::swap(u, v);
    return orientation(o, u, w) > 0 && orientation(o, w, v) > 0;
}

// The far ends of the two rays an open ring (no repeated first vertex) has at
// p, a point of its edge k: its neighbors where p is a vertex, else the edge's
// ends.
inline std::pair<P, P> rays(const Ring& v, size_t k, P p) {
    const size_t m = v.size();
    if (p == v[k]) return {v[(k + m - 1) % m], v[(k + 1) % m]};
    if (p == v[(k + 1) % m]) return {v[k], v[(k + 2) % m]};
    return {v[k], v[(k + 1) % m]};
}

// Whether two rings, one with rays from o through u and v and the other
// through w and x, share a segment or cross at o: two of the rays point the
// same way, or w and x lie on different sides of the first ring's rays.
inline bool crossing(P o, std::pair<P, P> first, std::pair<P, P> second) {
    const auto [u, v] = first;
    const auto [w, x] = second;
    if (along(o, u, v) || along(o, w, x) || along(o, u, w) || along(o, u, x) || along(o, v, w) ||
        along(o, v, x))
        return true;
    return within(o, u, v, w) != within(o, u, v, x);
}

// Where the rings of a polygon set meet as a valid polygonal result's
// cannot, decided exactly: a ring has fewer than three distinct vertices,
// two consecutive edges of it fold back over each other, or two other edges
// of it share a point; two rings share a segment or cross, at a point inside
// an edge of each or at a vertex, where the rays of one lie on both sides of
// the other's; or the touch points of one polygon's rings join them in a
// cycle (two rings touching twice, or a chain of touches back to its first
// ring), which disconnects its interior. Other touches pass. Repeated
// consecutive vertices are skipped; a non-finite vertex is reported. "" when
// there is none, else a description. Candidate pairs come from a sweep over
// the edges' x ranges.
inline std::string tangle(const std::vector<Polygon>& polygons) {
    struct Edge {
        double x0;
        size_t ring, index;
        P a, b;
    };
    std::vector<Ring> rings;
    std::vector<size_t> owner;
    std::vector<Edge> edges;
    for (size_t n = 0; n < polygons.size(); ++n)
        for (const auto& r : polygons[n]) {
            const size_t ring = rings.size();
            Ring v;
            for (const auto& p : r) {
                if (!std::isfinite(p.x) || !std::isfinite(p.y))
                    return "ring " + std::to_string(ring) + " has a non-finite vertex";
                if (v.empty() || !(p == v.back())) v.push_back(p);
            }
            while (v.size() > 1 && v.back() == v.front()) v.pop_back();
            if (v.size() < 3)
                return "ring " + std::to_string(ring) + " has fewer than 3 distinct vertices";
            for (size_t k = 0; k < v.size(); ++k) {
                const P a = v[k], b = v[(k + 1) % v.size()];
                edges.push_back({std::fmin(a.x, b.x), ring, k, a, b});
            }
            rings.push_back(std::move(v));
            owner.push_back(n);
        }
    std::set<std::pair<size_t, std::pair<double, double>>> contacts;
    std::stable_sort(edges.begin(), edges.end(),
                     [](const Edge& l, const Edge& r) { return l.x0 < r.x0; });
    for (size_t i = 0; i < edges.size(); ++i) {
        const Edge& e = edges[i];
        const double right = std::fmax(e.a.x, e.b.x);
        const double low = std::fmin(e.a.y, e.b.y), high = std::fmax(e.a.y, e.b.y);
        for (size_t j = i + 1; j < edges.size() && !(edges[j].x0 > right); ++j) {
            const Edge& f = edges[j];
            if (std::fmax(f.a.y, f.b.y) < low || std::fmin(f.a.y, f.b.y) > high) continue;
            const size_t m = rings[e.ring].size(), apart = (f.index + m - e.index) % m;
            const bool same = e.ring == f.ring;
            bool bad;
            if (same && (apart == 1 || apart == m - 1)) {
                bad = apart == 1 ? along(e.b, e.a, f.b) : along(e.a, e.b, f.a);
            } else {
                const Meeting g = meet(e.a, e.b, f.a, f.b);
                bad = g.proper;
                for (int q = 0; q < g.count && !bad; ++q)
                    bad = same || crossing(g.ends[q], rays(rings[e.ring], e.index, g.ends[q]),
                                           rays(rings[f.ring], f.index, g.ends[q]));
                for (int q = 0; q < g.count && !bad && owner[e.ring] == owner[f.ring]; ++q)
                    for (const size_t ring : {e.ring, f.ring})
                        contacts.insert({ring, {g.ends[q].x, g.ends[q].y}});
            }
            if (!bad) continue;
            std::ostringstream out;
            out.precision(17);
            if (same) out << "ring " << e.ring << " meets itself";
            else out << "rings " << e.ring << " and " << f.ring << " cross or share a segment";
            out << " (edges (" << e.a.x << " " << e.a.y << ", " << e.b.x << " " << e.b.y << ") and ("
                << f.a.x << " " << f.a.y << ", " << f.b.x << " " << f.b.y << "))";
            return out.str();
        }
    }
    std::vector<size_t> parent(rings.size());
    for (size_t k = 0; k < parent.size(); ++k) parent[k] = k;
    std::map<std::pair<size_t, std::pair<double, double>>, size_t> points;
    const auto root = [&](size_t node) {
        while (parent[node] != node) node = parent[node];
        return node;
    };
    for (const auto& [ring, q] : contacts) {
        const auto [at, fresh] = points.try_emplace({owner[ring], q}, parent.size());
        if (fresh) parent.push_back(parent.size());
        const size_t top = root(ring), other = root(at->second);
        if (top == other) {
            std::ostringstream out;
            out.precision(17);
            out << "polygon " << owner[ring]
                << ": its rings' touches disconnect its interior (ring " << ring << " at "
                << q.first << " " << q.second << ")";
            return out.str();
        }
        parent[top] = other;
    }
    return "";
}

// Whether p, on no edge of the closed ring v, lies inside it, exactly: the
// parity of v's crossings of the ray from p toward +x.
inline bool inside(P p, const Ring& v) {
    bool in = false;
    for (size_t i = 0; i + 1 < v.size(); ++i)
        if ((v[i].y > p.y) != (v[i + 1].y > p.y) &&
            (orientation(v[i], v[i + 1], p) > 0) == (v[i + 1].y > v[i].y))
            in = !in;
    return in;
}

// A vertex of the closed ring v on no edge of the closed ring w, if any.
inline std::optional<P> off(const Ring& v, const Ring& w) {
    for (const P& p : v) {
        bool on = false;
        for (size_t i = 0; i + 1 < w.size() && !on; ++i)
            on = orientation(w[i], w[i + 1], p) == 0 && in_box(w[i], w[i + 1], p);
        if (!on) return p;
    }
    return std::nullopt;
}

// Where a hole of a polygon set that is not tangled (tangle) lies outside its
// shell or inside another hole of its polygon, decided exactly. Two rings of
// such a polygon share at most one point and do not cross, so one has a
// vertex off the other and lies on that vertex's side of it. "" when there
// is none, else a description.
inline std::string misplaced(const std::vector<Polygon>& polygons) {
    for (size_t n = 0; n < polygons.size(); ++n)
        for (size_t h = 1; h < polygons[n].size(); ++h) {
            const Ring& hole = polygons[n][h];
            const auto p = off(hole, polygons[n][0]);
            const std::string at = "polygon " + std::to_string(n) + ": hole " + std::to_string(h);
            if (!p || !inside(*p, polygons[n][0])) return at + " lies outside its shell";
            for (size_t g = 1; g < polygons[n].size(); ++g) {
                if (g == h) continue;
                const auto q = off(hole, polygons[n][g]);
                if (!q || inside(*q, polygons[n][g]))
                    return at + " lies inside hole " + std::to_string(g);
            }
        }
    return "";
}

// Polygon sets compared by the BUFFER tolerance: every expected polygon
// matched to a distinct actual polygon whose shell matches (as
// compare_ring_sets_within) and whose holes match, and the actual rings not
// tangled (tangle) nor misplaced (misplaced).
inline std::string compare_polygons_within(const std::vector<Polygon>& expected,
                                           const std::vector<Polygon>& actual, double tolerance,
                                           bool same_count, double* worst = nullptr) {
    std::ostringstream out;
    if (expected.size() != actual.size()) {
        out << "polygon count " << actual.size() << " != expected " << expected.size();
        return out.str();
    }
    std::vector<bool> used(actual.size(), false);
    for (size_t i = 0; i < expected.size(); ++i) {
        size_t found = actual.size();
        double distance = 0.0;
        std::string why = "no polygon with as many holes";
        for (size_t j = 0; j < actual.size() && found == actual.size(); ++j) {
            if (used[j] || actual[j].size() != expected[i].size()) continue;
            distance = 0.0;
            const auto shell = compare_ring_sets_within({expected[i][0]}, {actual[j][0]},
                                                        tolerance, same_count, &distance);
            if (!shell.empty()) {
                why = "shell " + shell;
                continue;
            }
            const auto holes = compare_ring_sets_within(
                {expected[i].begin() + 1, expected[i].end()},
                {actual[j].begin() + 1, actual[j].end()}, tolerance, same_count, &distance);
            if (!holes.empty()) {
                why = "holes " + holes;
                continue;
            }
            found = j;
        }
        if (found == actual.size()) {
            out << "polygon " << i << " (" << expected[i].size() - 1 << " holes): " << why;
            return out.str();
        }
        used[found] = true;
        if (worst) *worst = std::fmax(*worst, distance);
    }
    std::string invalid = tangle(actual);
    if (invalid.empty()) invalid = misplaced(actual);
    return invalid.empty() ? "" : "actual " + invalid;
}

// The bound on the area difference of polygon sets whose boundaries lie
// within `tolerance` of each other: tolerance times the expected perimeter,
// plus the rounding of both shoelace sums (8 n eps times the sum of the
// magnitudes of their products, n the vertex count).
inline double area_bound(const std::vector<Polygon>& expected, const std::vector<Polygon>& actual,
                         double tolerance) {
    double perimeter = 0.0, rounding = 0.0;
    for (const auto* set : {&expected, &actual})
        for (const auto& polygon : *set)
            for (const auto& ring : polygon) {
                if (ring.empty()) continue;
                double magnitude = 0.0;
                const P o = ring[0];
                for (size_t i = 0; i + 1 < ring.size(); ++i) {
                    const P a = ring[i], b = ring[i + 1];
                    if (set == &expected) perimeter += std::hypot(b.x - a.x, b.y - a.y);
                    magnitude += std::fabs((a.x - o.x) * (b.y - o.y)) +
                                 std::fabs((b.x - o.x) * (a.y - o.y));
                }
                rounding += 8.0 * double(ring.size()) * DBL_EPSILON * magnitude;
            }
    return tolerance * perimeter + rounding;
}

// Polygon sets equal: shells and holes matched with their polygon.
inline std::string compare_polygons(const std::vector<Polygon>& expected,
                                    const std::vector<Polygon>& actual) {
    std::ostringstream out;
    if (expected.size() != actual.size())
        out << "polygon count " << actual.size() << " != expected " << expected.size() << "; ";
    std::vector<bool> used(actual.size(), false);
    for (const auto& polygon : expected) {
        size_t found = actual.size();
        for (size_t j = 0; j < actual.size() && found == actual.size(); ++j)
            if (!used[j] && same_ring_rotated(polygon[0], actual[j][0])) found = j;
        if (found == actual.size()) {
            std::vector<Ring> shells;
            for (size_t j = 0; j < actual.size(); ++j)
                if (!used[j]) shells.push_back(actual[j][0]);
            out << "shell: " << compare_ring_sets({polygon[0]}, shells);
            continue;
        }
        used[found] = true;
        const std::vector<Ring> holes(polygon.begin() + 1, polygon.end());
        const std::vector<Ring> actual_holes(actual[found].begin() + 1, actual[found].end());
        const auto diff = compare_ring_sets(holes, actual_holes);
        if (!diff.empty()) out << "holes: " << diff;
    }
    return out.str();
}

}  // namespace buffer_fixture
