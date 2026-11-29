// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: generated ring corpora for the ring clip and ring facts
// differentials: two ring columns (4 doubles per vertex) and clip items
// (ring, column, box) built from noisy stars, random walks, zigzags across
// a box, rings on an integer grid (points on box sides, collinear runs,
// repeats), rings with repeated runs across chunk ends, short and unclosed
// rings, NaN, infinite and signed-zero coordinates, rings whose first
// points lie beyond one side of a box, huge rings against many small
// boxes, many small rings, and boxes that are degenerate, inverted, NaN,
// unbounded, or cut at ring coordinates.
// Does not own: the code under test or its oracle.

#include "src/device/segments/ring_clip.cuh"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace ring_corpus {

namespace seg = cugeo_geometry_cuda::segments;

struct P {
    double x, y;
};
using Ring = std::vector<P>;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double uniform() { return double(next() >> 11) * 0x1.0p-53; }
    double range(double a, double b) { return a + (b - a) * uniform(); }
    uint64_t below(uint64_t n) { return n ? next() % n : 0; }
    bool chance(double p) { return uniform() < p; }
};

struct Column {
    std::vector<double> coordinates;
    std::vector<uint64_t> ring_vertices{0};
    uint64_t rings() const { return ring_vertices.size() - 1; }
    uint64_t add(const Ring& ring) {
        for (const P& p : ring) {
            coordinates.push_back(p.x);
            coordinates.push_back(p.y);
            coordinates.push_back(0.0);
            coordinates.push_back(0.0);
        }
        ring_vertices.push_back(ring_vertices.back() + ring.size());
        return rings() - 1;
    }
    Ring ring(uint64_t r) const {
        Ring out;
        for (uint64_t v = ring_vertices[r]; v < ring_vertices[r + 1]; ++v)
            out.push_back({coordinates[4 * v], coordinates[4 * v + 1]});
        return out;
    }
};

struct Corpus {
    std::string name;
    Column column[2];
    std::vector<seg::Box> boxes;
    std::vector<seg::ClipItem> items;
    // The segments of every item (the clip's work without skipping).
    uint64_t segments() const {
        uint64_t total = 0;
        for (const auto& item : items) {
            const auto& rv = column[item.column].ring_vertices;
            const uint64_t n = rv[item.ring + 1] - rv[item.ring];
            total += n >= 2 ? n - 1 : 0;
        }
        return total;
    }
    struct Added {
        uint32_t column;
        uint64_t ring;
    };
    Added add(const Ring& ring, Rng& rng) {
        const uint32_t c = uint32_t(rng.below(2));
        return {c, column[c].add(ring)};
    }
    void clip(const Added& ring, const seg::Box& box) {
        boxes.push_back(box);
        items.push_back({ring.ring, boxes.size() - 1, items.size(), ring.column, 0});
    }
};

inline Ring closed(Ring r) {
    if (!r.empty()) r.push_back(r.front());
    return r;
}

inline seg::Box bounds(const Ring& r) {
    seg::Box b{INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (const P& p : r) {
        b.min_x = std::fmin(b.min_x, p.x);
        b.min_y = std::fmin(b.min_y, p.y);
        b.max_x = std::fmax(b.max_x, p.x);
        b.max_y = std::fmax(b.max_y, p.y);
    }
    return b;
}

inline Ring star(Rng& rng, P c, uint64_t n, double r0, double r1) {
    Ring out;
    for (uint64_t i = 0; i < n; ++i) {
        const double a = 2.0 * M_PI * double(i) / double(n);
        const double r = rng.range(r0, r1);
        out.push_back({c.x + r * std::cos(a), c.y + r * std::sin(a)});
    }
    return closed(out);
}

inline Ring walk(Rng& rng, P start, uint64_t n, double step) {
    Ring out{start};
    for (uint64_t i = 1; i < n; ++i) {
        const P p = out.back();
        out.push_back({p.x + rng.range(-step, step), p.y + rng.range(-step, step)});
    }
    return closed(out);
}

// Alternates inside and outside a box across a random edge.
inline Ring zigzag(Rng& rng, const seg::Box& b, uint64_t n) {
    Ring out;
    const double w = b.max_x - b.min_x, h = b.max_y - b.min_y;
    for (uint64_t i = 0; i < n; ++i) {
        const double t = double(i) / double(n);
        const bool out_side = i % 2;
        switch (rng.below(4)) {
            case 0: out.push_back({b.min_x + t * w, out_side ? b.min_y - rng.range(0, h) : b.min_y + rng.range(0, h)}); break;
            case 1: out.push_back({out_side ? b.max_x + rng.range(0, w) : b.max_x - rng.range(0, w), b.min_y + t * h}); break;
            case 2: out.push_back({b.max_x - t * w, out_side ? b.max_y + rng.range(0, h) : b.max_y - rng.range(0, h)}); break;
            default: out.push_back({out_side ? b.min_x - rng.range(0, w) : b.min_x + rng.range(0, w), b.max_y - t * h}); break;
        }
    }
    return closed(out);
}

// Integer coordinates in [0, 8]: points on box edges, collinear runs and
// repeats.
inline Ring grid_ring(Rng& rng, uint64_t n) {
    Ring out;
    for (uint64_t i = 0; i < n; ++i) {
        if (!out.empty() && rng.chance(0.2)) {
            out.push_back(out.back());
            continue;
        }
        out.push_back({double(rng.below(9)), double(rng.below(9))});
    }
    return closed(out);
}

// Runs of equal points of random lengths (some across 32-point chunk ends).
inline Ring repeats(Rng& rng, P c, uint64_t runs) {
    Ring out;
    for (uint64_t i = 0; i < runs; ++i) {
        const P p{c.x + rng.range(-5, 5), c.y + rng.range(-5, 5)};
        const uint64_t k = 1 + rng.below(rng.chance(0.3) ? 40 : 4);
        for (uint64_t j = 0; j < k; ++j) out.push_back(p);
    }
    if (rng.chance(0.5)) {
        const uint64_t k = rng.below(5);
        for (uint64_t j = 0; j < k; ++j) out.push_back(out.front());
    }
    return closed(out);
}

// A ring whose first `run` points lie beyond side `edge` of box b (0
// bottom, 1 right, 2 top, 3 left), then crosses the box and returns.
inline Ring origin_run(Rng& rng, const seg::Box& b, int edge, uint64_t run, uint64_t rest,
                       bool on_edge) {
    const double w = b.max_x - b.min_x, h = b.max_y - b.min_y;
    Ring out;
    for (uint64_t i = 0; i < run; ++i) {
        const double o = on_edge && rng.chance(0.3) ? 0.0 : rng.range(0.0, w);
        const double sx = b.min_x + rng.range(0.05, 0.95) * w;
        const double sy = b.min_y + rng.range(0.05, 0.95) * h;
        switch (edge) {
            case 0: out.push_back({sx + rng.range(-w, w), b.min_y - o}); break;
            case 1: out.push_back({b.max_x + o, sy}); break;
            case 2: out.push_back({sx, b.max_y + o}); break;
            default: out.push_back({b.min_x - o, sy}); break;
        }
    }
    for (uint64_t i = 0; i < rest; ++i)
        out.push_back({rng.range(b.min_x - w, b.max_x + w), rng.range(b.min_y - h, b.max_y + h)});
    return closed(out);
}

inline double special(Rng& rng, double v) {
    switch (rng.below(6)) {
        case 0: return NAN;
        case 1: return INFINITY;
        case 2: return -INFINITY;
        case 3: return -0.0;
        case 4: return 0.0;
        default: return v;
    }
}

// Boxes against a ring: a random part of its bounds, a small box at one of
// its points, one covering it, one disjoint from it, one cut at its
// coordinates, degenerate, inverted, NaN and unbounded boxes.
inline seg::Box box_for(Rng& rng, const Ring& ring) {
    seg::Box b = bounds(ring);
    if (!(b.min_x <= b.max_x) || !std::isfinite(b.max_x - b.min_x) ||
        !std::isfinite(b.max_y - b.min_y))
        b = {-10, -10, 10, 10};
    const double w = std::fmax(b.max_x - b.min_x, 1e-9), h = std::fmax(b.max_y - b.min_y, 1e-9);
    const P at = ring.empty() ? P{0, 0} : ring[rng.below(ring.size())];
    const P at2 = ring.empty() ? P{1, 1} : ring[rng.below(ring.size())];
    switch (rng.below(14)) {
        case 0:
        case 1:
        case 2: {
            const double x0 = rng.range(b.min_x - 0.2 * w, b.max_x), y0 = rng.range(b.min_y - 0.2 * h, b.max_y);
            return {x0, y0, x0 + rng.range(0.01, 0.8) * w, y0 + rng.range(0.01, 0.8) * h};
        }
        case 3:
        case 4: {
            const double s = rng.range(0.001, 0.05);
            return {at.x - s * w, at.y - s * h, at.x + s * w, at.y + s * h};
        }
        case 5: return {b.min_x - w, b.min_y - h, b.max_x + w, b.max_y + h};
        case 6: return {b.max_x + w, b.min_y, b.max_x + 2 * w, b.max_y};
        case 7: return {std::fmin(at.x, at2.x), std::fmin(at.y, at2.y), std::fmax(at.x, at2.x),
                        std::fmax(at.y, at2.y)};
        case 8: return {at.x, b.min_y, at.x, b.max_y};
        case 9: return {b.max_x, b.max_y, b.min_x, b.min_y};
        case 10: return {special(rng, b.min_x), special(rng, b.min_y), special(rng, b.max_x),
                         special(rng, b.max_y)};
        case 11: return {-INFINITY, -INFINITY, INFINITY, INFINITY};
        case 12: return {at.x, at.y, at.x + 0.5 * w, at.y + 0.5 * h};
        default: return {b.min_x + 0.25 * w, b.min_y + 0.25 * h, b.max_x - 0.25 * w,
                         b.max_y - 0.25 * h};
    }
}

// Random rings of every kind against several boxes each.
inline Corpus mixed(uint64_t seed, uint64_t rings) {
    Rng rng(seed);
    Corpus c;
    c.name = "mixed-" + std::to_string(seed);
    const seg::Box unit{0, 0, 10, 10};
    for (uint64_t i = 0; i < rings; ++i) {
        Ring r;
        const uint64_t n = rng.chance(0.2) ? rng.below(8) : 4 + rng.below(rng.chance(0.2) ? 3000 : 200);
        const P center{rng.range(-50, 50), rng.range(-50, 50)};
        switch (rng.below(9)) {
            case 0: r = star(rng, center, n, 1.0, 30.0); break;
            case 1: r = walk(rng, center, n + 1, 3.0); break;
            case 2: r = zigzag(rng, unit, n + 1); break;
            case 3: r = grid_ring(rng, n); break;
            case 4: r = repeats(rng, center, 1 + n / 4); break;
            case 5: r = origin_run(rng, unit, int(rng.below(4)), 5 + rng.below(80),
                                   rng.below(60), rng.chance(0.5)); break;
            case 6: {  // unclosed
                r = star(rng, center, n + 1, 1.0, 20.0);
                r.pop_back();
                break;
            }
            case 7: {  // special coordinates
                r = star(rng, center, n + 1, 1.0, 20.0);
                const uint64_t k = 1 + rng.below(3);
                for (uint64_t j = 0; j < k && !r.empty(); ++j) {
                    P& p = r[rng.below(r.size())];
                    if (rng.chance(0.5)) p.x = special(rng, p.x);
                    else p.y = special(rng, p.y);
                }
                break;
            }
            default: {  // chunk-end lengths: n - 1 = 32 k + 1..7
                const uint64_t m = 32 * (1 + rng.below(4)) + 1 + rng.below(7);
                r = rng.chance(0.5) ? star(rng, center, m, 1.0, 30.0)
                                    : origin_run(rng, unit, int(rng.below(4)), m - 10, 10, false);
                break;
            }
        }
        const auto added = c.add(r, rng);
        const uint64_t boxes = 1 + rng.below(4);
        for (uint64_t b = 0; b < boxes; ++b) {
            seg::Box box = (r.size() > 2 && rng.chance(0.15)) ? unit : box_for(rng, r);
            c.clip(added, box);
        }
    }
    return c;
}

// Huge rings (a noisy circle and a zigzag) against many small boxes along
// their boundary and a few large ones.
inline Corpus huge(uint64_t seed, uint64_t points, uint64_t boxes) {
    Rng rng(seed);
    Corpus c;
    c.name = "huge-" + std::to_string(points);
    const double radius = 1.0e4;
    const Ring circle = star(rng, {5.0e3, -2.0e3}, points, radius - 3.0, radius + 3.0);
    const auto a = c.add(circle, rng);
    const Ring zz = zigzag(rng, {0, 0, 1.0e3, 1.0e3}, points / 10);
    const auto z = c.add(zz, rng);
    for (uint64_t i = 0; i < boxes; ++i) {
        const P at = circle[rng.below(circle.size())];
        const double s = rng.range(1.0, 60.0);
        c.clip(a, {at.x - s, at.y - s, at.x + s, at.y + s});
        if (i % 4 == 0) {
            const P q = zz[rng.below(zz.size())];
            c.clip(z, {q.x - s, q.y - s, q.x + s, q.y + s});
        }
    }
    c.clip(a, {0.0, -2.0e3, 1.2e4, 3.0e3});
    c.clip(a, {-1.0e5, -1.0e5, 1.0e5, 1.0e5});
    c.clip(a, bounds(circle));
    c.clip(z, {100, 100, 900, 900});
    return c;
}

// Rings whose first runs lie beyond one side of the unit box, of lengths
// around chunk and group sizes.
inline Corpus origin_runs(uint64_t seed, uint64_t rings) {
    Rng rng(seed);
    Corpus c;
    c.name = "origin-runs-" + std::to_string(seed);
    const seg::Box unit{0, 0, 10, 10};
    const uint64_t lengths[] = {5, 6, 31, 32, 33, 34, 37, 64, 65, 70, 1024, 1025, 1100, 3000};
    for (uint64_t i = 0; i < rings; ++i) {
        const uint64_t run = lengths[rng.below(sizeof lengths / sizeof lengths[0])];
        const Ring r = origin_run(rng, unit, int(rng.below(4)), run, 1 + rng.below(12),
                                  rng.chance(0.3));
        const auto added = c.add(r, rng);
        c.clip(added, unit);
    }
    return c;
}

// Many small rings, one or two boxes each.
inline Corpus small(uint64_t seed, uint64_t rings) {
    Rng rng(seed);
    Corpus c;
    c.name = "small-" + std::to_string(rings);
    for (uint64_t i = 0; i < rings; ++i) {
        const P center{rng.range(-1e3, 1e3), rng.range(-1e3, 1e3)};
        const Ring r = rng.chance(0.7) ? star(rng, center, 4 + rng.below(36), 0.5, 8.0)
                                       : grid_ring(rng, 4 + rng.below(20));
        const auto added = c.add(r, rng);
        c.clip(added, box_for(rng, r));
        if (rng.chance(0.3)) c.clip(added, box_for(rng, r));
    }
    return c;
}

}  // namespace ring_corpus
