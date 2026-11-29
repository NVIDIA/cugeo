// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the shape corpus of the region-pair candidate cost rows: the seeded
// generators of its families (F1 boxes, F2 Points, F4 stars, F10 boxes under
// ST_Intersects), their probes, the smoke, crossing and deep grids, and the
// estimated candidates per probe
//   c_hat = N (wL + wR + 2r)(hL + hR + 2r) / (W H),
// with wL, hL, wR, hR the mean box sides of the probes and the right rows,
// W x H the right rows' union box and r the ST_DWithin radius (0 for overlap).
// Every row comes from splitmix64 seeded by the shape name: names, seeds and
// each seed's stream of draws are identical on every host, and every value
// takes its draws in an order the code states, never one left to the
// compiler. The floating values derived from them can still differ in their
// last bits by compiler contraction and libm; the counts and c_hat derived
// from them can then differ by host, and each row records its own.
// Rows and probes are uniform in [0, kExtent]^2.
// Does not own: running, checking or timing cursors (candidate_cost_rows.cpp).

#include "../../tests/geometry/splitmix.hpp"
#include "../../tests/sdk/region_pair_cursor_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace cost_corpus {

using generated_rows::Random;
using region_pair_fixture::Point;
using region_pair_fixture::Ring;
using Part = std::vector<Ring>;

constexpr double kExtent = 1000;
constexpr uint64_t K = 1024, M = K * K;

struct Box {
    double xmin = INFINITY, ymin = INFINITY, xmax = -INFINITY, ymax = -INFINITY;
};

// A nonempty Region column in the SDK's layout, built row by row, with each
// row's box over all its vertices. With `store` false it keeps the counts and
// boxes but no coordinates, so a shape's size is known before it is built.
struct Column {
    bool store = true;
    uint64_t vertices = 0;
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    std::vector<uint8_t> states, families, dimensions;
    std::vector<Box> boxes;

    void row(uint8_t family, const std::vector<Part>& parts) {
        Box box;
        for (const auto& part : parts) {
            for (const auto& ring : part) {
                vertices += ring.size();
                for (const auto& [x, y] : ring) {
                    if (store) coordinates.insert(coordinates.end(), {x, y, 0, 0});
                    box = {std::min(box.xmin, x), std::min(box.ymin, y), std::max(box.xmax, x),
                           std::max(box.ymax, y)};
                }
                ring_coordinates.push_back(vertices);
            }
            part_rings.push_back(ring_coordinates.size() - 1);
        }
        row_parts.push_back(part_rings.size() - 1);
        states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
        families.push_back(family);
        dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
        boxes.push_back(box);
    }

    // Room for the rows `counted`, the same rows counted without storing.
    void reserve(const Column& counted) {
        coordinates.reserve(counted.vertices * 4);
        row_parts.reserve(counted.row_parts.size());
        part_rings.reserve(counted.part_rings.size());
        ring_coordinates.reserve(counted.ring_coordinates.size());
        states.reserve(counted.states.size());
        families.reserve(counted.states.size());
        dimensions.reserve(counted.states.size());
        boxes.reserve(counted.boxes.size());
    }

    // Bytes of the coordinates at the SDK's 32-byte stride.
    uint64_t coordinate_bytes() const { return vertices * 32; }

    cugeo_geometry_cuda_geometry_desc geometry(uint64_t version) const {
        if (!store) throw std::logic_error("a counted column has no coordinates to upload");
        auto out = region_pair_fixture::descriptor<cugeo_geometry_cuda_geometry_desc>();
        out.kind = CUGEO_GEOMETRY_CUDA_REGION;
        out.rows = states.size();
        out.parts = part_rings.size() - 1;
        out.rings = ring_coordinates.size() - 1;
        out.vertices = coordinates.size() / 4;
        out.coordinate_stride_bytes = 32;
        out.coordinates_bytes = coordinates.size() * sizeof(double);
        out.states_bytes = out.dimensions_bytes = out.families_bytes = states.size();
        out.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
        out.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
        out.ring_coordinates_bytes = ring_coordinates.size() * sizeof(uint64_t);
        out.coordinates = coordinates.data();
        out.states = states.data();
        out.dimensions = dimensions.data();
        out.families = families.data();
        out.row_parts = row_parts.data();
        out.part_rings = part_rings.data();
        out.ring_coordinates = ring_coordinates.data();
        out.identity = {version, 29, version, 29, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 4326};
        return out;
    }
};

// Probes: the right column itself, rectangles whose sides are 0.01, 0.1, 1
// or 10 times the right side, or squares sized for `target` candidates.
enum class Probe { Self, Tiny, Small, Matched, Wide, Candidates };

struct Shape {
    std::string family;
    uint64_t n = 0, q = 0;
    Probe probe = Probe::Matched;
    double target = 0;
    bool points = false;
    uint32_t operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    double radius_sides = 0;  // the ST_DWithin radius in mean right sides
    uint32_t key = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;

    std::string name() const {
        static const char* const probes[] = {"self", "tiny", "small", "matched", "wide", "c"};
        auto out = family + (points ? "-points" : "") + "/n" + std::to_string(n) + "/q" +
                   std::to_string(q) + "/" +
                   probes[int(probe)];
        if (probe == Probe::Candidates) out += std::to_string(target);
        return out;
    }
};

// FNV-1a, the seed of a name.
inline uint64_t seed_of(const std::string& name) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const unsigned char c : name) h = (h ^ c) * 0x100000001b3ull;
    return h;
}

inline double log_uniform(Random& r, double low, double high) {
    return low * std::pow(high / low, r.next());
}
// A uniform point of the extent, x drawn before y.
inline Point uniform(Random& r) { return {r.range(0, kExtent), r.range(0, kExtent)}; }

inline Ring box_ring(Point c, double w, double h) {
    return region_pair_fixture::rectangle(c.first - w / 2, c.second - h / 2, c.first + w / 2,
                                          c.second + h / 2);
}
// A box of side about `size` each way; the height is drawn before the width.
inline Ring jittered_box(Random& r, Point c, double size) {
    const double h = size * r.range(0.5, 2);
    const double w = size * r.range(0.5, 2);
    return box_ring(c, w, h);
}

// One right row of the family at `c`, for rows of mean side about `side`.
inline void right_row(const Shape& s, Random& r, Point c, double side, Column& out) {
    if (s.points) return out.row(1, {{Ring{c}}});
    if (s.family == "F4") {
        const double v = r.next() < 0.95 ? log_uniform(r, 5, 65) : log_uniform(r, 256, 10001);
        return out.row(3, {{region_pair_fixture::star(c.first, c.second, 0.5 * side * r.range(0.5, 2),
                                                      int(v), 0.25)}});
    }
    out.row(3, {{jittered_box(r, c, side)}});
}

struct Data {
    Column right, left;  // left is empty for a self-join
    double c_hat = 0, radius = 0;
    std::string params;
};

inline void means(const std::vector<Box>& boxes, double* w, double* h) {
    *w = *h = 0;
    for (const auto& b : boxes) *w += b.xmax - b.xmin, *h += b.ymax - b.ymin;
    *w /= boxes.size(), *h /= boxes.size();
}

inline Data generate(const Shape& s, bool store = true) {
    Data d;
    if (store) {
        // Counted first, so that a vertex-heavy column is allocated once
        // rather than doubled while it grows.
        const auto counted = generate(s, false);
        d.right.reserve(counted.right);
        d.left.reserve(counted.left);
    }
    d.right.store = d.left.store = store;
    const double side = kExtent / std::sqrt(double(s.n));
    Random r{seed_of(s.name())};
    for (uint64_t i = 0; i < s.n; ++i) right_row(s, r, uniform(r), side, d.right);
    Box u;
    for (const auto& b : d.right.boxes)
        u = {std::min(u.xmin, b.xmin), std::min(u.ymin, b.ymin), std::max(u.xmax, b.xmax),
             std::max(u.ymax, b.ymax)};
    double wr = 0, hr = 0, wl = 0, hl = 0;
    means(d.right.boxes, &wr, &hr);
    d.radius = s.radius_sides * (wr + hr) / 2;
    static const double scale[] = {0, 0.01, 0.1, 1, 10};
    const double square = std::sqrt(s.target * (u.xmax - u.xmin) * (u.ymax - u.ymin) / s.n);
    for (uint64_t i = 0; s.probe != Probe::Self && i < s.q; ++i) {
        const auto c = uniform(r);
        if (s.probe == Probe::Candidates) d.left.row(3, {{box_ring(c, square, square)}});
        else {
            const double size = scale[int(s.probe)] * side;
            d.left.row(3, {{jittered_box(r, c, size)}});
        }
    }
    means(s.probe == Probe::Self ? d.right.boxes : d.left.boxes, &wl, &hl);
    d.c_hat = s.n * (wl + wr + 2 * d.radius) * (hl + hr + 2 * d.radius) /
              ((u.xmax - u.xmin) * (u.ymax - u.ymin));
    d.params = "side=" + std::to_string(side) + ";clusters=0;sigma=0.000000;correlated=0";
    return d;
}

// The most coordinate bytes one column of a shape may hold.
constexpr uint64_t kMaxCoordinateBytes = uint64_t{10} << 30;

struct Oversize {
    std::string shape;
    uint64_t bytes;
};

// The first of `shapes` whose right or left coordinates, counted without
// being stored, exceed `bound` bytes; none when every column fits.
inline std::optional<Oversize> first_oversize(const std::vector<Shape>& shapes, uint64_t bound) {
    for (const auto& s : shapes) {
        const auto d = generate(s, false);
        for (const auto* column : {&d.right, &d.left})
            if (column->coordinate_bytes() > bound) return Oversize{s.name(), column->coordinate_bytes()};
    }
    return std::nullopt;
}

// Whether the comma-separated `families` names `family` or its letter.
inline bool selected(const std::string& family, const std::string& families) {
    std::stringstream list(families);
    for (std::string item; std::getline(list, item, ',');)
        if (item == family || item == family.substr(0, 1)) return true;
    return false;
}

// The grids. smoke: three tiny shapes that check the instrument; crossing:
// F1 matched boxes and F2 Points at one candidate per probe, at n = 2^19 and
// 2^21 and every doubling of q from 2^12 to 2^20, where the build rule's
// crossing lies; deep: few probes into deep trees, F1 tiny and matched boxes
// and F2 Points at 0.1, 1 and 30 candidates per probe, at n = 2^21 and 2^23
// and q = 2^10 and 2^14.
inline std::vector<Shape> grid(const std::string& name) {
    std::vector<Shape> out;
    const auto add = [&](const char* f, std::vector<uint64_t> ns, std::vector<uint64_t> qs,
                         Probe p, Shape base = {}) {
        for (const auto n : ns)
            for (const auto q : qs) {
                Shape s = base;
                s.family = f, s.n = n, s.q = p == Probe::Self ? n : q, s.probe = p;
                out.push_back(s);
            }
    };
    Shape points, intersects;
    points.points = true, points.target = 1;
    intersects.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    if (name == "smoke") {
        add("F10", {2 * K}, {512}, Probe::Matched, intersects);
        add("F4", {512}, {0}, Probe::Self);
        add("F2", {4 * K}, {512}, Probe::Candidates, points);
        return out;
    }
    if (name == "deep") {
        for (const auto p : {Probe::Tiny, Probe::Matched}) add("F1", {2 * M, 8 * M}, {K, 16 * K}, p);
        for (const double t : {0.1, 1.0, 30.0}) {
            points.target = t;
            add("F2", {2 * M, 8 * M}, {K, 16 * K}, Probe::Candidates, points);
        }
        return out;
    }
    if (name != "crossing") throw std::invalid_argument("unknown grid '" + name + "'");
    std::vector<uint64_t> doublings;
    for (uint64_t q = 4 * K; q <= M; q *= 2) doublings.push_back(q);
    add("F1", {512 * K, 2 * M}, doublings, Probe::Matched);
    add("F2", {512 * K, 2 * M}, doublings, Probe::Candidates, points);
    return out;
}

}  // namespace cost_corpus
