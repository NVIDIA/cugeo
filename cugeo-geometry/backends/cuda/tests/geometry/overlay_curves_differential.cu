// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "overlay_curves_reference.cuh"
#include "region_union_harness.hpp"
#include "tests/geometry/overlay_tolerance.hpp"
#include "ring_clip_model.hpp"
#include "ring_corpus.hpp"
#include "src/device/region_overlay.h"
#include "src/geometry/unbounded_orientation.cuh"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace buffer_fixture;
using union_harness::TestWorkspace;
namespace ov = cugeo_geometry_cuda::overlay;
namespace ref = overlay_reference;
namespace seg = cugeo_geometry_cuda::segments;
namespace ru = cugeo_geometry_cuda::region_union;
using ring_corpus::Rng;

constexpr uint64_t kNullRow = CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW;

class CountingWorkspace final : public TestWorkspace {
  public:
    void download(void* host, const void* device, uint64_t bytes) override {
        ++downloads;
        TestWorkspace::download(host, device, bytes);
    }
    uint64_t downloads = 0;
};

ov::GeometryColumn view(const DeviceColumn& d) {
    return {d.coordinates.data, d.row_parts.data, d.part_rings.data, d.ring_coordinates.data,
            d.states.data,      d.families.data,  d.dimensions.data, d.rows,
            d.parts,            d.rings,          d.vertices};
}

Ring star_ring(Rng& rng, P c, uint64_t n, double r0, double r1, bool reverse) {
    Ring out;
    for (uint64_t i = 0; i < n; ++i) {
        const double a = 2.0 * M_PI * double(i) / double(n);
        const double r = rng.range(r0, r1);
        out.push_back({c.x + r * std::cos(a), c.y + r * std::sin(a)});
    }
    if (reverse) std::reverse(out.begin(), out.end());
    out.push_back(out.front());
    return out;
}

Ring from_corpus(const ring_corpus::Ring& r) {
    Ring out;
    for (const auto& p : r) out.push_back({p.x, p.y});
    return out;
}

Geometry polygonal(Rng& rng, double spread, double size, uint64_t max_points) {
    Geometry g;
    g.family = 3;
    const uint64_t parts = rng.chance(0.25) ? 2 + rng.below(3) : 1;
    if (parts > 1) g.family = 6;
    for (uint64_t k = 0; k < parts; ++k) {
        const P c{rng.range(-spread, spread), rng.range(-spread, spread)};
        const double r = rng.range(0.2, 1.0) * size;
        Polygon polygon;
        const uint64_t n = 3 + rng.below(rng.chance(0.1) ? max_points : 60);
        switch (rng.below(8)) {
            case 0:
                polygon.push_back(from_corpus(ring_corpus::walk(rng, {c.x, c.y}, n, r / 4)));
                break;
            case 1:
                polygon.push_back(from_corpus(ring_corpus::grid_ring(rng, n)));
                for (auto& p : polygon.back()) p = {c.x + p.x * r / 8, c.y + p.y * r / 8};
                break;
            case 2:
                polygon.push_back(from_corpus(ring_corpus::repeats(rng, {c.x, c.y}, 1 + n / 3)));
                break;
            case 3: {  // fewer than four points
                Ring ring;
                const uint64_t m = 1 + rng.below(3);
                for (uint64_t i = 0; i < m; ++i) ring.push_back({c.x + rng.range(-r, r), c.y + rng.range(-r, r)});
                polygon.push_back(ring);
                break;
            }
            case 4: {
                Ring ring = star_ring(rng, c, n, 0.5 * r, r, rng.chance(0.5));
                const uint64_t k2 = 1 + rng.below(2);
                for (uint64_t j = 0; j < k2; ++j) {
                    P& p = ring[rng.below(ring.size())];
                    if (rng.chance(0.5)) p.x = ring_corpus::special(rng, p.x);
                    else p.y = ring_corpus::special(rng, p.y);
                }
                polygon.push_back(ring);
                break;
            }
            default: {
                polygon.push_back(star_ring(rng, c, n, 0.6 * r, r, rng.chance(0.3)));
                const uint64_t holes = rng.below(4);
                for (uint64_t h = 0; h < holes; ++h) {
                    const P hc{c.x + rng.range(-0.3, 0.3) * r, c.y + rng.range(-0.3, 0.3) * r};
                    polygon.push_back(star_ring(rng, hc, 3 + rng.below(30), 0.05 * r, 0.2 * r,
                                                rng.chance(0.7)));
                }
            }
        }
        g.parts.push_back(polygon);
    }
    return g;
}

void add_row(HostColumn& column, Rng& rng, double spread, double size, uint64_t max_points) {
    switch (rng.below(20)) {
        case 0: column.add_null(); return;
        case 1: column.add(Geometry{3, {}}); return;
        case 2: {
            Geometry line;
            line.family = 2;
            line.parts.push_back({star_ring(rng, {0, 0}, 8, 1, 2, false)});
            column.add(line);
            return;
        }
        default: column.add(polygonal(rng, spread, size, max_points));
    }
}

struct Case {
    std::string name;
    HostColumn left, right;
    bool self = false;  // the right operand is the left column
    std::vector<uint64_t> left_rows, right_rows;  // empty: row i
    uint64_t rows = 0;
    std::vector<uint64_t> declined;  // rows whose clip box must be the whole plane
    // Set: the clipped curves of rings longer than kStreamPoints number at
    // most this, and the batch's device memory is bounded by them.
    uint64_t long_curves = 0;
};

Case generated(uint64_t seed, uint64_t rows, bool self) {
    Rng rng(seed);
    Case c;
    c.name = std::string(self ? "self-" : "generated-") + std::to_string(seed);
    for (uint64_t i = 0; i < rows; ++i) add_row(c.left, rng, 60, 30, 3000);
    if (!self)
        for (uint64_t i = 0; i < rows; ++i) add_row(c.right, rng, 60, 30, 3000);
    c.self = self;
    const uint64_t pairs = rows * 3;
    for (uint64_t i = 0; i < pairs; ++i) {
        c.left_rows.push_back(rng.chance(0.03) ? kNullRow : rng.below(rows));
        c.right_rows.push_back(rng.chance(0.03) ? kNullRow : rng.below(rows));
    }
    c.rows = pairs;
    return c;
}

// A few huge shells (with holes) and many small rows on and near their
// boundaries, paired building by zone.
Case zones(uint64_t seed, uint64_t zone_points, uint64_t buildings) {
    Rng rng(seed);
    Case c;
    c.name = "zones-" + std::to_string(zone_points);
    const uint64_t zone_rows = 4;
    std::vector<std::pair<P, double>> shapes;
    for (uint64_t z = 0; z < zone_rows; ++z) {
        const P center{2.0e4 * double(z), 0.0};
        const double radius = 9.0e3;
        Geometry g;
        g.family = 3;
        Polygon polygon{star_ring(rng, center, zone_points, radius - 40.0, radius + 40.0, z % 2)};
        polygon.push_back(star_ring(rng, center, zone_points / 50, 1.0e3, 1.1e3, true));
        g.parts.push_back(polygon);
        c.right.add(g);
        shapes.push_back({center, radius});
    }
    for (uint64_t b = 0; b < buildings; ++b) {
        const uint64_t z = rng.below(zone_rows);
        const double a = rng.range(0, 2 * M_PI);
        const double d = shapes[z].second + rng.range(-120.0, 120.0);
        const P at{shapes[z].first.x + d * std::cos(a), shapes[z].first.y + d * std::sin(a)};
        Geometry g;
        g.family = 3;
        g.parts.push_back({star_ring(rng, at, 4 + rng.below(12), 5.0, 30.0, rng.chance(0.5))});
        c.left.add(g);
        c.left_rows.push_back(b);
        c.right_rows.push_back(z);
    }
    c.rows = buildings;
    return c;
}

// Many rows of two small overlapping octagons (short curves) and one row
// of a ring of 4000 points against a small polygon on its boundary (one
// long clipped curve).
Case mixed(uint64_t seed, uint64_t rows) {
    Rng rng(seed);
    Case c;
    c.name = "mixed-" + std::to_string(rows);
    auto add = [](HostColumn& column, Ring ring) {
        Geometry g;
        g.family = 3;
        g.parts.push_back({std::move(ring)});
        column.add(g);
    };
    for (uint64_t i = 0; i + 1 < rows; ++i) {
        const P at{3.0 * double(i % 1000), 3.0 * double(i / 1000)};
        add(c.left, star_ring(rng, at, 8, 0.9, 1.0, false));
        add(c.right, star_ring(rng, {at.x + 0.5, at.y + 0.25}, 8, 0.9, 1.0, false));
    }
    add(c.left, star_ring(rng, {-1.0e4, 0.0}, 4000, 990.0, 1000.0, false));
    add(c.right, star_ring(rng, {-1.0e4 + 995.0, 0.0}, 12, 20.0, 30.0, false));
    c.rows = rows;
    c.long_curves = 1;
    return c;
}

// Rows whose clip box is degenerate or extreme (contracts/geometry-overlay.md,
// "Clip box"): R a point, a horizontal or a vertical segment; touching
// boxes; a tiny operand a few ulps wide at 1e9 and at 2^52; subnormal and
// signed-zero ordinates; magnitudes near 2^1023 (a side overflows
// outward); infinite and NaN ordinates in a far ring and in a near ring;
// operand rings meeting the clip box's sides; a far ring of a huge
// magnitude beside a near one; long edges from a far vertex; a crossing no
// binary64 point certifies.
Case degenerate() {
    Case c;
    c.name = "degenerate";
    auto box = [](double x0, double y0, double x1, double y1) {
        return Ring{{x0, y0}, {x0, y1}, {x1, y1}, {x1, y0}, {x0, y0}};
    };
    auto add = [&](std::vector<Ring> a, std::vector<std::vector<Ring>> b_parts) {
        Geometry ga, gb;
        ga.family = 3;
        ga.parts.push_back(std::move(a));
        gb.family = b_parts.size() > 1 ? 6 : 3;
        gb.parts = std::move(b_parts);
        c.left.add(ga);
        c.right.add(gb);
    };
    auto pair = [&](Ring a, Ring b) { add({std::move(a)}, {{std::move(b)}}); };
    pair(box(0, 0, 1, 1), box(1, 1, 2, 2));                    // R a point
    pair(box(0, 0, 1, 1), box(0.5, 1, 2, 2));                  // R horizontal
    pair(box(0, 0, 1, 1), box(1, 0.25, 2, 0.75));              // R vertical
    pair(box(0, 0, 1, 1), box(1, 0, 2, 1));                    // touching sides
    pair(box(0, 0, 1, 1), box(-1, -1, 2, 2));                  // a inside b
    pair(box(-1, -1, 2, 2), box(0, 0, 1, 1));                  // b inside a
    for (const double at : {1e9, 0x1p52, -0x1p52}) {
        const double u = std::nextafter(std::fabs(at), INFINITY) - std::fabs(at);
        pair(box(at, at, at + 3 * u, at + 2 * u), box(at - 1e3, at - 1e3, at + 1e3, at + 1e3));
        pair(box(at - 1e3, at - 1e3, at + 1e3, at + 1e3), Ring{{at, at}, {at + 4 * u, at + u},
                                                               {at + u, at + 4 * u}, {at, at}});
    }
    const double d = 0x1p-1074;
    pair(box(-0.0, -0.0, 8 * d, 8 * d), box(2 * d, 2 * d, 16 * d, 16 * d));
    pair(box(0.0, -0.0, 1e-300, 1e-300), Ring{{-0.0, 0.0}, {2e-300, 0.0}, {0.0, 2e-300}, {-0.0, 0.0}});
    pair(box(-3 * d, -3 * d, 3 * d, 3 * d), box(-0.0, -0.0, 0.0, 5 * d));
    const double big = 0x1.fffffffffffffp1023;
    pair(box(1e308, 1e308, 1.5e308, 1.5e308), box(1.2e308, 1.2e308, big, big));
    pair(box(-big, -big, -1e308, -1e308), box(-1.6e308, -1.6e308, -1.2e308, -1.2e308));
    pair(box(0x1p1022, 0, big, 1), box(0x1.8p1022, -1, big, 2));
    // Non-finite ordinates in a far ring and in a near ring.
    const Ring near = box(0, 0, 1, 1), across = box(0.5, 0.5, 3, 3);
    add({near}, {{across}, {Ring{{1e6, 1e6}, {INFINITY, 1e6}, {1e6, 2e6}, {1e6, 1e6}}}});
    add({near}, {{across}, {Ring{{1e6, 1e6}, {1e6, -INFINITY}, {2e6, 1e6}, {1e6, 1e6}}}});
    add({near}, {{across}, {Ring{{1e6, 1e6}, {NAN, 1e6}, {1e6, NAN}, {2e6, 2e6}, {1e6, 1e6}}}});
    add({near}, {{Ring{{0.5, 0.5}, {0.5, 3}, {NAN, 2}, {3, 3}, {3, 0.5}, {0.5, 0.5}}}});
    // A clipped ring (C about [0.5, 2] x [0.5, 1.5]) with a NaN vertex whose
    // segments stay beyond C's top side, where the clip evaluates no
    // crossing: the certificate still declines the row.
    c.declined.push_back(c.left.states.size());
    add({near}, {{Ring{{0.5, 0.5}, {2, 0.5}, {2, 5}, {NAN, 6}, {1.5, 5}, {1.5, 1.5}, {0.5, 0.5}}}});
    add({near}, {{Ring{{0.5, 0.5}, {0.5, INFINITY}, {3, 3}, {3, 0.5}, {0.5, 0.5}}}});
    add({near}, {{across}, {Ring{{1e300, 1e300}, {1.5e300, 1e300}, {1e300, 1.5e300}, {1e300, 1e300}}}});
    // Rings of b a few margins outside R = [0, 1]^2, near the clip box's
    // sides.
    const double s = 1 + 0x1p-42, t = -0x1p-42;
    add({near}, {{across}, {Ring{{s, 0.25}, {2, 0.25}, {2, 0.75}, {s, 0.25}}},
                 {Ring{{t, 0.25}, {-2, 0.75}, {-2, 0.25}, {t, 0.25}}},
                 {Ring{{0.25, s}, {0.75, 2}, {0.25, 2}, {0.25, s}}}});
    add({near}, {{Ring{{-1, -1}, {-1, 2}, {s, 2}, {s, -1}, {-1, -1}}}});
    // R = [0.5, 1]^2, T's right side at e = 1 + 2^-43: the only segments of
    // b that leave T meet it on that side alone.
    const double e = 1 + 0x1p-43;
    pair(near, Ring{{0.5, 0.5}, {0.5, 0.9}, {e, 0.9}, {5, 3}, {e, 0.5}, {0.5, 0.5}});
    // b contains a; an edge of b from a vertex at 1e20 passes 3 above, 2
    // right of or 2 left of a.
    pair(near, Ring{{-2, -2}, {1e20, -2}, {1e20, 1e20}, {-2, 1.01}, {-2, -2}});
    pair(near, Ring{{-2, -2}, {-2, 1e20}, {1e20, 1e20}, {1.01, -2}, {-2, -2}});
    pair(near, Ring{{3, -2}, {3, 1e20}, {-1e20, 1e20}, {-0.01, -2}, {3, -2}});
    // a contains b: under intersection a's ring is the one clipped.
    pair(Ring{{-2, -2}, {1e20, -2}, {1e20, 1e20}, {-2, 1.01}, {-2, -2}}, near);
    // An edge from (1e19, 2225) passes 1.5 margins of R above a at C's right
    // side.
    pair(near, Ring{{-2, -2}, {1e19, -2}, {1e19, 2225}, {-2, 1 + 0x1.8p-43}, {-2, -2}});
    // A vertex of b at 1e20 on an edge through a widens the clip box to it;
    // b's next edge, which misses T, crosses the box's top side near
    // x = 1e20, where binary64 points lie 16384 apart, so no crossing of it
    // lies within beta of the exact one and the row is not clipped.
    c.declined.push_back(c.left.states.size());
    pair(near, Ring{{0.5, 0.5}, {1e20, 0.5}, {5e19, 1e20}, {-5, 3}, {0.25, 0.75}, {0.5, 0.5}});
    // b contains a, which lies near 1.4e308: the edge the clipper builds along
    // C's bottom from b's left side spans more than the largest binary64 to
    // C's right side.
    pair(box(1.3e308, 0, 1.5e308, 1),
         Ring{{-3e307, -1e300}, {1.7e308, -1e300}, {1.7e308, 1e300}, {0, 1e300}, {-3e307, 1e300},
              {-3e307, -1e300}});
    c.rows = c.left.states.size();
    return c;
}

// Rows whose operands hold no rings (EMPTY, NULL and NULL gather rows).
Case ringless(uint64_t rows) {
    Case c;
    c.name = "ringless";
    Geometry empty, square;
    empty.family = square.family = 3;
    square.parts.push_back({{{0, 0}, {0, 1}, {1, 1}, {1, 0}, {0, 0}}});
    c.left.add(empty);
    c.left.add_null();
    c.right.add(square);
    c.right.add(empty);
    for (uint64_t i = 0; i < rows; ++i) {
        c.left_rows.push_back(i % 5 == 4 ? kNullRow : i % 2);
        c.right_rows.push_back(i % 3 == 2 ? kNullRow : i % 2);
    }
    c.rows = rows;
    return c;
}

std::vector<Case> fixture_cases() {
    std::vector<Case> out(1);
    Case& c = out[0];
    c.name = "overlay-fixture";
    const std::string root = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/";
    for (const auto& row : read_tsv(root + "geometry-overlay-oracle.tsv")) {
        Geometry a, b;
        bool ok = true;
        try {
            a = parse_wkb_hex(row.at("a_wkb"));
            b = parse_wkb_hex(row.at("b_wkb"));
        } catch (const std::exception&) {
            ok = false;
        }
        if (ok) {
            c.left.add(a);
            c.right.add(b);
        } else {
            c.left.add_null();
            c.right.add_null();
        }
    }
    c.rows = c.left.states.size();
    return out;
}

template <class T>
std::vector<T> host(const T* device, uint64_t n) {
    std::vector<T> out(n);
    if (n) checked(cudaMemcpy(out.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
    return out;
}
template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// The 4-double envelopes of the flagged rows, in place; the other rows stay
// zero and are never compared.
std::vector<double> flagged_envelopes(const DeviceArray<double>& envelopes, uint64_t rows,
                                      const std::vector<uint8_t>& flagged) {
    std::vector<double> host(4 * rows, 0.0);
    for (uint64_t r = 0; r < rows;) {
        uint64_t end = r;
        while (end < rows && flagged[end]) ++end;
        if (end > r)
            checked(cudaMemcpy(host.data() + 4 * r, envelopes.data + 4 * r, 32 * (end - r),
                               cudaMemcpyDeviceToHost),
                    "envelope download");
        r = end + 1;
    }
    return host;
}

// The boxes of the rows a selection references; ov::row_boxes writes no
// other row.
std::vector<double> referenced_boxes(const DeviceArray<double>& boxes, uint64_t rows,
                                     const std::vector<uint64_t>& selection, uint64_t count) {
    std::vector<uint8_t> referenced(rows, 0);
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t row = selection.empty() ? i : selection[i];
        if (row < rows) referenced[row] = 1;
    }
    return flagged_envelopes(boxes, rows, referenced);
}


// The clip box contract (contracts/geometry-overlay.md, "Clip box") as a
// host model, exact binary64 and brute force over the operands' segments
// (64-segment block boxes only skip blocks that meet no query box): no NaN
// side, empty exactly when R is, P2/P3 separation of each C side from R's
// by more than half a pixel plus half a unit of the grid of C's magnitude,
// P1 strict coverage of every segment meeting T, and C equal to W grown by
// m(W), outward rounding taken from a TwoSum error.
struct HBox {
    double min_x = INFINITY, min_y = INFINITY, max_x = -INFINITY, max_y = -INFINITY;
    void add(double x, double y) {
        min_x = std::fmin(min_x, x);
        min_y = std::fmin(min_y, y);
        max_x = std::fmax(max_x, x);
        max_y = std::fmax(max_y, y);
    }
    bool empty() const { return min_x > max_x || min_y > max_y; }
};

bool segment_meets(const HBox& t, double ax, double ay, double bx, double by) {
    return std::fmin(ax, bx) <= t.max_x && std::fmax(ax, bx) >= t.min_x &&
           std::fmin(ay, by) <= t.max_y && std::fmax(ay, by) >= t.min_y;
}
bool boxes_meet(const HBox& a, const HBox& b) {
    return !a.empty() && !b.empty() && a.min_x <= b.max_x && b.min_x <= a.max_x &&
           a.min_y <= b.max_y && b.min_y <= a.max_y;
}
double box_magnitude(const HBox& b) {
    double m = 0;
    for (const double v : {b.min_x, b.min_y, b.max_x, b.max_y})
        if (std::isfinite(v)) m = std::fmax(m, std::fabs(v));
    return m;
}
// v + m (dir 1) or v - m (dir -1), m > 0, rounded away from v: the nearest
// sum, stepped outward when the TwoSum error shows it rounded inward.
double outward(double v, double m, double dir) {
    if (std::isinf(v)) return v;
    const double d = dir * m, s = v + d;
    if (std::isinf(s)) return s;
    const double bb = s - v, err = (v - (s - bb)) + (d - bb);
    return err * dir > 0 ? std::nextafter(s, dir * INFINITY) : s;
}
// b grown by m, each side rounded outward.
HBox grown(const HBox& b, double m) {
    return {outward(b.min_x, m, -1), outward(b.min_y, m, -1), outward(b.max_x, m, 1),
            outward(b.max_y, m, 1)};
}
// The contract's margin of a box of magnitude l: 2^(e-44) with
// 2^(e-1) <= l < 2^e, l taken as at least 2^-1022.
double margin(double l) {
    int e = 0;
    std::frexp(std::fmax(l, 0x1p-1022), &e);
    return std::ldexp(1.0, e - 44);
}
struct HostOperand {
    const HostColumn* h;
    std::vector<HBox> env;     // per row
    std::vector<HBox> blocks;  // per ring: blocks of 64 segments
    std::vector<uint64_t> ring_blocks{0};
    explicit HostOperand(const HostColumn& column) : h(&column) {
        const uint64_t rows = column.states.size();
        env.resize(rows);
        for (uint64_t row = 0; row < rows; ++row) {
            const uint64_t r0 = column.part_rings[column.row_parts[row]];
            const uint64_t r1 = column.part_rings[column.row_parts[row + 1]];
            for (uint64_t v = column.ring_coordinates[r0]; v < column.ring_coordinates[r1]; ++v)
                env[row].add(column.coordinates[4 * v], column.coordinates[4 * v + 1]);
        }
        const uint64_t rings = column.ring_coordinates.size() - 1;
        for (uint64_t r = 0; r < rings; ++r) {
            const uint64_t b = column.ring_coordinates[r], e = column.ring_coordinates[r + 1];
            for (uint64_t v = b; v + 1 < e; v += 64) {
                HBox box;
                for (uint64_t k = v; k <= std::min(v + 64, e - 1); ++k)
                    box.add(column.coordinates[4 * k], column.coordinates[4 * k + 1]);
                blocks.push_back(box);
            }
            ring_blocks.push_back(blocks.size());
        }
    }
    // Calls f(ax, ay, bx, by) for each segment of `row` in a block meeting q.
    template <class F>
    void segments(uint64_t row, const HBox& q, F&& f) const {
        const HostColumn& c = *h;
        for (uint64_t r = c.part_rings[c.row_parts[row]]; r < c.part_rings[c.row_parts[row + 1]]; ++r) {
            const uint64_t b = c.ring_coordinates[r], e = c.ring_coordinates[r + 1];
            for (uint64_t k = ring_blocks[r]; k < ring_blocks[r + 1]; ++k) {
                if (!boxes_meet(blocks[k], q)) continue;
                const uint64_t v0 = b + 64 * (k - ring_blocks[r]);
                for (uint64_t v = v0; v < std::min(v0 + 64, e - 1); ++v)
                    f(c.coordinates[4 * v], c.coordinates[4 * v + 1], c.coordinates[4 * v + 4],
                      c.coordinates[4 * v + 5]);
            }
        }
    }
};

// The first violation of the contract by clip box `cb` of a row with
// operand rows a and b, "" when none.
// A row whose crossings are not certified has the whole plane.
std::string clip_violation(const HostOperand& left, const HostOperand& right, uint32_t operation,
                           uint64_t a, uint64_t b, const double* cb) {
    const HBox c{cb[0], cb[1], cb[2], cb[3]};
    HBox r = left.env[a];
    if (operation == ov::kIntersection) {
        const HBox& e = right.env[b];
        r = {std::fmax(r.min_x, e.min_x), std::fmax(r.min_y, e.min_y), std::fmin(r.max_x, e.max_x),
             std::fmin(r.max_y, e.max_y)};
    }
    for (int k = 0; k < 4; ++k)
        if (std::isnan(cb[k])) return "NaN side";
    if (r.empty()) return c.empty() ? "" : "nonempty clip box for an empty R";
    if (c.empty()) return "empty clip box for a nonempty R";
    const double rs[4] = {r.min_x, r.min_y, r.max_x, r.max_y};
    const double gap = overlay_tolerance::half_pixel(box_magnitude(c));
    for (int k = 0; k < 4; ++k) {
        const double out = k < 2 ? rs[k] - cb[k] : cb[k] - rs[k];
        if (std::isinf(rs[k]) ? cb[k] != rs[k] : !(out > gap))
        {
            char text[160];
            std::snprintf(text, sizeof(text), "side %d at %a, R's at %a: not beyond by %a", k,
                          cb[k], rs[k], gap);
            return text;
        }
    }
    const HBox t = grown(r, margin(box_magnitude(r)));
    HBox w = t;
    std::string violation;
    auto strictly_in = [&](double v, double lo, double hi) {
        return std::isnan(v) || (lo < v && v < hi) || (std::isinf(v) && (v == lo || v == hi));
    };
    auto visit = [&](double ax, double ay, double bx, double by) {
        if (!segment_meets(t, ax, ay, bx, by)) return;
        w.add(ax, ay);
        w.add(bx, by);
        if (violation.empty() &&
            !(strictly_in(ax, c.min_x, c.max_x) && strictly_in(bx, c.min_x, c.max_x) &&
              strictly_in(ay, c.min_y, c.max_y) && strictly_in(by, c.min_y, c.max_y)))
            violation = "a segment meeting T is not strictly inside the clip box";
    };
    right.segments(b, t, visit);
    if (operation == ov::kIntersection) left.segments(a, t, visit);
    if (!violation.empty()) return violation;
    const HBox want = grown(w, margin(box_magnitude(w)));
    if (c.min_x == -INFINITY && c.min_y == -INFINITY && c.max_x == INFINITY && c.max_y == INFINITY)
        return "";
    if (!(c.min_x == want.min_x && c.min_y == want.min_y && c.max_x == want.max_x &&
          c.max_y == want.max_y))
        return "clip box is not W grown by m(W)";
    return "";
}

// Mutations of a valid clip box the model must reject (fail closed).
enum Mutation { kNoMargin, kInward, kUnwidened };

// Whether the model rejects clip box `cb` mutated by m.
bool mutation_rejected(const HostOperand& left, const HostOperand& right, uint32_t operation,
                       uint64_t a, uint64_t b, const double* cb, Mutation m) {
    HBox r = left.env[a];
    if (operation == ov::kIntersection) {
        const HBox& e = right.env[b];
        r = {std::fmax(r.min_x, e.min_x), std::fmax(r.min_y, e.min_y), std::fmin(r.max_x, e.max_x),
             std::fmin(r.max_y, e.max_y)};
    }
    if (r.empty()) return false;
    HBox c{cb[0], cb[1], cb[2], cb[3]};
    const double l = box_magnitude(r);
    if (m == kNoMargin) c = r;
    if (m == kInward)
        c = {r.min_x + margin(l), r.min_y + margin(l), r.max_x - margin(l), r.max_y - margin(l)};
    if (m == kUnwidened) {
        const HBox t = grown(r, margin(l));
        c = grown(t, margin(box_magnitude(t)));
    }
    const double mutated[4] = {c.min_x, c.min_y, c.max_x, c.max_y};
    return !clip_violation(left, right, operation, a, b, mutated).empty();
}

// Clip boxes the model checked, and whether it rejected each mutation on
// some row.
uint64_t g_clip_rows = 0;
bool g_mutated[3] = {false, false, false};
// Rows whose clip box is the whole plane, rings P2 was checked on, and
// whether ring_change rejected a clipped curve with a vertex moved into
// the other operand's box.
uint64_t g_declined_rows = 0, g_expected_declined = 0, g_changed_rings = 0;
bool g_moved_rejected = false;
// Clipped curves checked against the clip model (ring_clip_model.hpp), and
// those of rings longer than kModelPoints past the first kModelRows rows of
// a run, left to P2 and path equality.
uint64_t g_modelled = 0, g_unmodelled = 0;
constexpr uint64_t kModelPoints = 5000, kModelRows = 200;

// Whether segment uw misses closed box p (exact).
bool misses(const HBox& p, double ux, double uy, double wx, double wy) {
    if (std::fmax(ux, wx) < p.min_x || std::fmin(ux, wx) > p.max_x ||
        std::fmax(uy, wy) < p.min_y || std::fmin(uy, wy) > p.max_y)
        return true;
    int left = 0, right = 0;
    for (const double cx : {p.min_x, p.max_x})
        for (const double cy : {p.min_y, p.max_y}) {
            const int o = cugeo_geometry_cuda::geometry::orient_unbounded(ux, uy, wx, wy, cx, cy);
            left += o > 0;
            right += o < 0;
        }
    return left == 4 || right == 4;
}

using Edge = std::array<double, 4>;

// The directed edges of a ring of `count` points q[k * stride] read closed
// (its last point taken as its first), without zero-length edges, sorted.
std::vector<Edge> edges_of(const double* q, uint64_t count, uint64_t stride) {
    std::vector<Edge> out;
    for (uint64_t k = 0; k + 1 < count; ++k) {
        const uint64_t next = k + 2 == count ? 0 : k + 1;
        const Edge e{q[stride * k], q[stride * k + 1], q[stride * next], q[stride * next + 1]};
        if (e[0] != e[2] || e[1] != e[3]) out.push_back(e);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// Edge e's term of the winding number about (x, y), which it does not pass
// through (exact).
int winds(const Edge& e, double x, double y) {
    if (e[1] <= y)
        return e[3] > y && cugeo_geometry_cuda::geometry::orient_unbounded(e[0], e[1], e[2], e[3], x, y) > 0;
    return -(e[3] <= y && cugeo_geometry_cuda::geometry::orient_unbounded(e[0], e[1], e[2], e[3], x, y) < 0);
}

// An operand ring's sorted edges and, per band of its y range, the edges
// whose y range meets the band (band() is monotone, so an edge is listed in
// every band from band(its min y) to band(its max y)). Built once per ring:
// the rows that share a ring (a zone and its buildings) query it.
struct RingEdges {
    std::vector<Edge> edges;
    std::vector<uint64_t> starts;  // bands + 1
    std::vector<uint64_t> ids;
    double y0 = 0, scale = 0;

    RingEdges(const double* ring, uint64_t m) : edges(edges_of(ring, m, 4)) {
        const uint64_t bands = std::clamp<uint64_t>(edges.size() / 16, 1, 1 << 16);
        double y1 = 0;
        for (uint64_t k = 0; k < edges.size(); ++k) {
            const Edge& e = edges[k];
            y0 = k ? std::fmin(y0, std::fmin(e[1], e[3])) : std::fmin(e[1], e[3]);
            y1 = k ? std::fmax(y1, std::fmax(e[1], e[3])) : std::fmax(e[1], e[3]);
        }
        const double span = y1 - y0;
        scale = span > 0 && std::isfinite(span) ? double(bands) / span : 0;
        starts.assign(bands + 1, 0);
        for (const Edge& e : edges)
            for (uint64_t b = band(std::fmin(e[1], e[3])); b <= band(std::fmax(e[1], e[3])); ++b)
                ++starts[b + 1];
        for (uint64_t b = 0; b < bands; ++b) starts[b + 1] += starts[b];
        ids.resize(starts[bands]);
        std::vector<uint64_t> at(starts.begin(), starts.end() - 1);
        for (uint64_t k = 0; k < edges.size(); ++k)
            for (uint64_t b = band(std::fmin(edges[k][1], edges[k][3]));
                 b <= band(std::fmax(edges[k][1], edges[k][3])); ++b)
                ids[at[b]++] = k;
    }
    uint64_t band(double y) const {
        const double f = std::floor((y - y0) * scale);
        return f > 0 ? std::min<uint64_t>(uint64_t(std::fmin(f, 0x1p62)), starts.size() - 2) : 0;
    }
    uint64_t count(const Edge& e) const {
        const auto [lo, hi] = std::equal_range(edges.begin(), edges.end(), e);
        return uint64_t(hi - lo);
    }
};

// P2 on one ring, independent of the clipper (contracts/geometry-overlay.md,
// "Clip box"): the directed edges in which the curve (xy, n points, closed)
// and the operand ring differ (multisets) all miss the other operand's box p
// and wind about it alike, so the ring and its curve bound the same region
// on p with the same edges there. The ring's edges that meet p and its
// winding about p's corner come from the bands p and the corner lie in; the
// edges the curve shares with the ring are subtracted. "" when they do.
std::string ring_change(const RingEdges& ring, const double* xy, uint64_t n, const HBox& p) {
    const auto after = edges_of(xy, n, 2);
    const auto changed = [&](const Edge& e, const char* how) {
        char text[200];
        std::snprintf(text, sizeof(text),
                      "an edge (%a %a, %a %a) the clipper %s meets the other operand's box", e[0],
                      e[1], e[2], e[3], how);
        return std::string(text);
    };
    int64_t added = 0, shared = 0;
    for (uint64_t k = 0; k < after.size();) {
        uint64_t j = k;
        while (j < after.size() && after[j] == after[k]) ++j;
        const uint64_t in_ring = ring.count(after[k]), extra = j - k > in_ring ? j - k - in_ring : 0;
        if (extra && !misses(p, after[k][0], after[k][1], after[k][2], after[k][3]))
            return changed(after[k], "added");
        const int w = winds(after[k], p.min_x, p.min_y);
        added += int64_t(extra) * w;
        shared += int64_t(j - k - extra) * w;
        k = j;
    }
    const uint64_t b0 = ring.band(p.min_y), b1 = ring.band(p.max_y);
    for (uint64_t b = b0; b <= b1; ++b)
        for (uint64_t at = ring.starts[b]; at < ring.starts[b + 1]; ++at) {
            const Edge& e = ring.edges[ring.ids[at]];
            if (std::max(b0, ring.band(std::fmin(e[1], e[3]))) != b ||
                misses(p, e[0], e[1], e[2], e[3]))
                continue;
            const auto [lo, hi] = std::equal_range(after.begin(), after.end(), e);
            if (uint64_t(hi - lo) < ring.count(e)) return changed(e, "removed");
        }
    int64_t whole = 0;
    const uint64_t b = ring.band(p.min_y);
    for (uint64_t at = ring.starts[b]; at < ring.starts[b + 1]; ++at)
        whole += winds(ring.edges[ring.ids[at]], p.min_x, p.min_y);
    if (added != whole - shared)
        return "the curve winds about the other operand's box otherwise than the ring";
    return "";
}

// Whether every ring of a row is closed, of four or more finite points.
bool closed_finite(const HostColumn& h, uint64_t row) {
    const uint64_t r0 = h.part_rings[h.row_parts[row]];
    const uint64_t r1 = h.part_rings[h.row_parts[row + 1]];
    for (uint64_t r = r0; r < r1; ++r) {
        const uint64_t v0 = h.ring_coordinates[r], v1 = h.ring_coordinates[r + 1];
        if (v1 - v0 < 4 || h.coordinates[4 * v0] != h.coordinates[4 * (v1 - 1)] ||
            h.coordinates[4 * v0 + 1] != h.coordinates[4 * (v1 - 1) + 1])
            return false;
        for (uint64_t v = v0; v < v1; ++v)
            if (!std::isfinite(h.coordinates[4 * v]) || !std::isfinite(h.coordinates[4 * v + 1]))
                return false;
    }
    return true;
}

// The first ring of an output row (operand rows a and b; its curves, the
// rings of a then of b, from curve `first`) whose curve fails ring_change;
// "" when none does.
std::string row_change(const HostColumn& left, const HostColumn& right, const HostOperand& hl,
                       const HostOperand& hr, uint64_t a, uint64_t b, uint64_t first,
                       const std::vector<uint64_t>& points, const std::vector<double>& xy,
                       std::map<const double*, RingEdges>& rings) {
    uint64_t curve = first;
    const std::tuple<const HostColumn*, uint64_t, HBox> sides[2] = {{&left, a, hr.env[b]},
                                                                   {&right, b, hl.env[a]}};
    for (const auto& [h, row, p] : sides) {
        const uint64_t r0 = h->part_rings[h->row_parts[row]];
        const uint64_t r1 = h->part_rings[h->row_parts[row + 1]];
        for (uint64_t r = r0; r < r1; ++r, ++curve) {
            if (p.empty()) continue;
            const uint64_t v0 = h->ring_coordinates[r], v1 = h->ring_coordinates[r + 1];
            const double* ring = &h->coordinates[4 * v0];
            auto it = rings.find(ring);
            if (it == rings.end()) it = rings.try_emplace(ring, ring, v1 - v0).first;
            const std::string v = ring_change(it->second, xy.data() + 2 * points[curve],
                                              points[curve + 1] - points[curve], p);
            if (!v.empty()) return "ring " + std::to_string(r) + ": " + v;
            ++g_changed_rings;
        }
    }
    return "";
}

// Which clipped cases run the engine both ways: all of them in `small`;
// none in `small-curves`, the sanitizer runs, whose subject is the curve
// passes (the engine's own tests run it under the sanitizers); all but the
// generated columns in the larger modes, where four engine runs over their
// invalid and degenerate rows would dominate the time.
enum class Invariance { kAll, kNone, kNotGenerated };
Invariance g_invariance = Invariance::kNotGenerated;
// Clipped rows with the same output both ways, rows whose floating status
// clipping changed, rows outside the claim, and the cases not run
// unclipped (too large, or not among g_invariance's cases).
uint64_t g_invariant_rows = 0, g_invariance_skipped = 0, g_status_changed = 0,
         g_unclaimed_rows = 0;

// Rows, curves and points compared with the reference over the run.
uint64_t g_compared = 0;

// The input kinds and the outcomes the run compared, counted from the data;
// finish prints them so that a mode's coverage can be set beside another's.
enum Input {
    kRowNull, kRowEmpty, kRingHole, kRingShort, kRingOneThread, kRingSegmentParallel,
    kRingChunkGroups, kRingNaN, kRingInfinite, kRingNegativeZero, kRingRepeat, kOneColumn,
    kNullGather, kInputs
};
const char* const kInputNames[kInputs] = {
    "row NULL", "row EMPTY", "ring: hole", "ring: fewer than four points",
    "ring: one-thread clipping", "ring: segment-parallel clipping",
    "ring: segment-parallel clipping, over one chunk group", "ring: NaN coordinate",
    "ring: infinite coordinate", "ring: -0.0 coordinate", "ring: repeated point",
    "operands: one column", "operands: NULL gather row"};
enum Outcome {
    kNullOutput, kCopyLeft, kCopyRight, kConcatenation, kOverlaid, kOverlaidWithoutCurves,
    kCurveWithoutPoints, kCurveWithPoints, kOutcomes
};
const char* const kOutcomeNames[kOutcomes] = {
    "NULL row", "copy left", "copy right", "concatenation", "overlay", "overlay without curves",
    "curve without points", "curve with points"};
struct Tally {
    uint64_t input[kInputs] = {};
    uint64_t family[256] = {};  // nonempty rows by family
    // Indexed by operation (1 to 4).
    uint64_t outcome[5][kOutcomes] = {};
    uint64_t refusal[5][16] = {};
    uint64_t weight[5][256] = {};  // by the weight's byte
} g_tally;

// Rows by state and family; polygonal rings by size against the clippers'
// thresholds, by role, and by the coordinates they hold.
void tally_column(const HostColumn& h) {
    for (uint64_t row = 0; row < h.states.size(); ++row) {
        if (h.states[row] == 0) { ++g_tally.input[kRowNull]; continue; }
        if (h.states[row] == 1) { ++g_tally.input[kRowEmpty]; continue; }
        const uint8_t family = h.families[row];
        ++g_tally.family[family];
        if (family != 3 && family != 6) continue;
        for (uint64_t part = h.row_parts[row]; part < h.row_parts[row + 1]; ++part)
            for (uint64_t r = h.part_rings[part]; r < h.part_rings[part + 1]; ++r) {
                const uint64_t first = h.ring_coordinates[r];
                const uint64_t n = h.ring_coordinates[r + 1] - first;
                if (r > h.part_rings[part]) ++g_tally.input[kRingHole];
                ++g_tally.input[n < 4                      ? kRingShort
                                : n <= seg::kStreamPoints ? kRingOneThread
                                : n <= seg::kChunkPoints * seg::kGroupChunks
                                    ? kRingSegmentParallel
                                    : kRingChunkGroups];
                bool nan = false, inf = false, negative_zero = false, repeat = false;
                for (uint64_t i = 0; i < n; ++i) {
                    const double* p = &h.coordinates[4 * (first + i)];
                    for (int k = 0; k < 2; ++k) {
                        nan |= std::isnan(p[k]);
                        inf |= std::isinf(p[k]);
                        negative_zero |= p[k] == 0.0 && std::signbit(p[k]);
                    }
                    repeat |= i > 0 && p[0] == p[-4] && p[1] == p[-3];
                }
                g_tally.input[kRingNaN] += nan;
                g_tally.input[kRingInfinite] += inf;
                g_tally.input[kRingNegativeZero] += negative_zero;
                g_tally.input[kRingRepeat] += repeat;
            }
    }
}

void tally_case(const Case& c) {
    tally_column(c.left);
    if (c.self) ++g_tally.input[kOneColumn];
    else tally_column(c.right);
    for (const auto* rows : {&c.left_rows, &c.right_rows})
        for (const uint64_t row : *rows)
            g_tally.input[kNullGather] += row == kNullRow;
}

struct Totals {
    uint64_t curves = 0, points = 0;
    double old_ms = 0, new_ms = 0;
};

Totals run(const Case& c, uint32_t operation) {
    const DeviceColumn left(c.left);
    const DeviceColumn right_own(c.self ? c.left : c.right);
    const DeviceColumn& right = c.self ? left : right_own;
    DeviceArray<uint64_t> left_rows(c.left_rows), right_rows(c.right_rows);
    const ov::Operands op{view(left), view(right), c.left_rows.empty() ? nullptr : left_rows.data,
                          c.right_rows.empty() ? nullptr : right_rows.data, c.rows};
    CountingWorkspace ws;
    uint64_t launches = 0;
    const std::string what = c.name + " operation " + std::to_string(operation);
    auto sync = [&](const char* step) { checked(cudaDeviceSynchronize(), step); };
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    // Boxes.
    DeviceArray<double> old_lb(4 * left.rows), old_rb(4 * right.rows);
    DeviceArray<double> new_lb(4 * left.rows), new_rb(4 * right.rows);
    sync("upload");
    auto t0 = now();
    ref::row_boxes(op.left, old_lb.data, nullptr);
    ref::row_boxes(op.right, old_rb.data, nullptr);
    sync("old boxes");
    auto t1 = now();
    ov::OperandFacts facts;
    checked(cudaError_t(ov::operand_facts(op, facts, ws, &launches)), "operand facts");
    checked(cudaError_t(ov::row_boxes(op, facts, new_lb.data, new_rb.data, nullptr, &launches)),
            "row boxes");
    sync("new boxes");
    auto t2 = now();
    Totals totals;
    totals.old_ms += ms(t0, t1);
    totals.new_ms += ms(t1, t2);
    const auto olb = old_lb.host(), orb = old_rb.host();
    const auto nlb = referenced_boxes(new_lb, left.rows, c.left_rows, c.rows);
    const auto nrb = referenced_boxes(new_rb, right.rows, c.right_rows, c.rows);
    for (uint64_t i = 0; i < c.rows; ++i) {
        const uint64_t a = c.left_rows.empty() ? i : c.left_rows[i];
        const uint64_t b = c.right_rows.empty() ? i : c.right_rows[i];
        if (a < left.rows) {
            expect(std::memcmp(&olb[4 * a], &nlb[4 * a], 32) == 0,
                   what + ": left box of row " + std::to_string(a) + " differs");
            ++g_compared;
        }
        if (b < right.rows) {
            expect(std::memcmp(&orb[4 * b], &nrb[4 * b], 32) == 0,
                   what + ": right box of row " + std::to_string(b) + " differs");
            ++g_compared;
        }
    }

    // Plans (the same pass on either set of boxes).
    DeviceArray<ov::Plan> old_plans(c.rows), new_plans(c.rows);
    DeviceArray<uint64_t> old_curves(c.rows + 1), row_curves(c.rows + 1);
    const ov::Control initial{UINT64_MAX, 0};
    DeviceArray<ov::Control> control(std::vector<ov::Control>{initial, initial});
    checked(cudaError_t(ov::plan_rows(op, operation, old_lb.data, old_rb.data, old_plans.data,
                                      old_curves.data, control.data, nullptr, &launches)),
            "old plan");
    checked(cudaError_t(ov::plan_rows(op, operation, new_lb.data, new_rb.data, new_plans.data,
                                      row_curves.data, control.data + 1, nullptr, &launches)),
            "new plan");
    sync("plans");
    const auto plans = old_plans.host();
    expect(same_bytes(plans, new_plans.host()), what + ": plans differ");
    expect(same_bytes(old_curves.host(), row_curves.host()), what + ": ring counts differ");
    g_compared += c.rows;
    const auto controls = control.host();
    expect(std::memcmp(&controls[0], &controls[1], sizeof(ov::Control)) == 0,
           what + ": refusals differ");
    uint64_t curves = 0;
    checked(cudaError_t(cugeo_geometry_cuda::segments::exclusive_sum(row_curves.data, c.rows + 1, ws, curves)),
            "row curve scan");
    const auto rc = row_curves.host();
    uint64_t* outcomes = g_tally.outcome[operation];
    for (uint64_t i = 0; i < c.rows; ++i) {
        const ov::Plan& p = plans[i];
        ++outcomes[p.kind == ov::kNullRow  ? kNullOutput
                   : p.kind == ov::kCopy   ? (p.source[0] == ov::kLeft ? kCopyLeft : kCopyRight)
                   : p.kind == ov::kConcat ? kConcatenation
                   : rc[i + 1] != rc[i]    ? kOverlaid
                                           : kOverlaidWithoutCurves];
    }
    if (controls[0].refusal != UINT64_MAX) ++g_tally.refusal[operation][controls[0].refusal & 0xF];

    // Clip boxes: the contract's properties on every clipped row, the same
    // bits however many warps share a row, and the device boxes feed both
    // curve passes.
    const bool clipped = operation == ov::kIntersection || operation == ov::kDifference;
    DeviceArray<double> clips(clipped && curves ? 4 * c.rows : 1);
    std::vector<double> clips_host;
    if (clipped && curves) {
        checked(cudaError_t(ov::clip_boxes(op, facts, operation, new_lb.data, new_rb.data,
                                           row_curves.data, clips.data, nullptr, &launches)),
                "clip boxes");
        const auto got = clips.host();
        clips_host = got;
        for (const uint64_t slices : {uint64_t(1), uint64_t(3), uint64_t(64)}) {
            DeviceArray<double> other(4 * c.rows);
            checked(cudaError_t(ov::clip_boxes(op, facts, operation, new_lb.data, new_rb.data,
                                               row_curves.data, other.data, nullptr, &launches,
                                               slices)),
                    "clip boxes (slices)");
            expect(same_bytes(got, other.host()),
                   what + ": clip boxes differ under " + std::to_string(slices) + " slices");
        }
        const HostOperand hl(c.left), hr(c.self ? c.left : c.right);
        for (uint64_t i = 0; i < c.rows; ++i) {
            if (rc[i + 1] == rc[i]) continue;
            const uint64_t a = c.left_rows.empty() ? i : c.left_rows[i];
            const uint64_t b = c.right_rows.empty() ? i : c.right_rows[i];
            const std::string v = clip_violation(hl, hr, operation, a, b, &got[4 * i]);
            if (!v.empty()) fail(what + ": clip box of row " + std::to_string(i) + ": " + v);
            ++g_clip_rows;
            const bool whole = got[4 * i] == -INFINITY && got[4 * i + 1] == -INFINITY &&
                               got[4 * i + 2] == INFINITY && got[4 * i + 3] == INFINITY;
            g_declined_rows += whole;
            if (std::find(c.declined.begin(), c.declined.end(), i) != c.declined.end()) {
                expect(whole, what + ": row " + std::to_string(i) + " was clipped, not declined");
                ++g_expected_declined;
            }
            if (!g_mutated[kNoMargin]) g_mutated[kNoMargin] = mutation_rejected(hl, hr, operation, a, b, &got[4 * i], kNoMargin);
            if (!g_mutated[kInward]) g_mutated[kInward] = mutation_rejected(hl, hr, operation, a, b, &got[4 * i], kInward);
            if (!g_mutated[kUnwidened]) g_mutated[kUnwidened] = mutation_rejected(hl, hr, operation, a, b, &got[4 * i], kUnwidened);
        }
    }
    const double* old_clip_ptr = clipped && curves ? clips.data : nullptr;
    const double* new_clip_ptr = old_clip_ptr;

    // Curves: the model's kinds, whole curves and weights; then, per row,
    // the built curves are the rings the model selects, in order, the whole
    // ones the same points and weight, the clipped ones clips of their rings
    // by the clip model.
    DeviceArray<uint8_t> want_kinds(curves);
    DeviceArray<uint64_t> model_points(curves + 1);
    DeviceArray<int8_t> want_weights_d(curves);
    t0 = now();
    ref::curves(op, old_clip_ptr, row_curves.data, curves, want_kinds.data, model_points.data,
                want_weights_d.data, nullptr);
    uint64_t points = 0;
    checked(cudaError_t(cugeo_geometry_cuda::segments::exclusive_sum(model_points.data, curves + 1, ws, points)),
            "whole point scan");
    DeviceArray<double> whole_xy(2 * points);
    ref::write_whole(op, row_curves.data, curves, model_points.data, whole_xy.data, nullptr);
    sync("model curves");
    t1 = now();
    ov::Curves built;
    const uint64_t launched = launches, downloaded = ws.downloads;
    checked(cudaError_t(ov::build_curves(op, facts, new_clip_ptr, row_curves.data, curves, built,
                                         ws, &launches)),
            "build curves");
    sync("new curves");
    if (!curves)
        // region_overlay.h, build_curves: with no rings, no kernel runs and nothing is read back.
        expect(launches == launched && ws.downloads == downloaded && built.curves == 0,
               what + ": curves built, or a host read made, for rows without rings");
    t2 = now();
    totals.old_ms += ms(t0, t1);
    totals.new_ms += ms(t1, t2);
    const auto kinds = want_kinds.host();
    const auto want_points = model_points.host();
    const auto want_weights = want_weights_d.host();
    const auto want_xy = whole_xy.host();
    expect(built.curves <= curves, what + ": more curves than rings");
    const auto got_row_curves = host(built.row_curves, c.rows + 1);
    const auto got_points = host(built.curve_points, built.curves + 1);
    const auto got_weights = host(built.weights, built.curves);
    const auto got_xy = host(built.xy, 2 * built.points);
    // The built curves laid out by ring curve (none for a ring that is no
    // curve), for ring_change.
    std::vector<uint64_t> ring_points(curves + 1, 0);
    std::vector<double> ring_xy;
    ring_xy.reserve(got_xy.size());
    const HostColumn& hb_rows = c.self ? c.left : c.right;
    uint64_t modelled_rows = 0;
    for (uint64_t i = 0; i < c.rows; ++i) {
        uint64_t g = got_row_curves[i];
        const uint64_t a = c.left_rows.empty() ? i : c.left_rows[i];
        const uint64_t b = c.right_rows.empty() ? i : c.right_rows[i];
        bool modelled_row = false;
        for (uint64_t k = rc[i]; k < rc[i + 1]; ++k) {
            ring_points[k + 1] = ring_points[k];
            if (kinds[k] == ref::kNoCurve) continue;
            if (g == got_row_curves[i + 1])
                fail(what + ": row " + std::to_string(i) + " has fewer curves than rings it keeps");
            const uint64_t n = got_points[g + 1] - got_points[g];
            const double* xy = got_xy.data() + 2 * got_points[g];
            const std::string at = what + ": row " + std::to_string(i) + ", ring curve " +
                                   std::to_string(k - rc[i]);
            if (kinds[k] == ref::kWhole) {
                const uint64_t want = want_points[k + 1] - want_points[k];
                expect(n == want && std::memcmp(xy, want_xy.data() + 2 * want_points[k], 16 * n) == 0,
                       at + ": the whole ring's points differ");
            } else {
                // The ring curve's stored ring: ring k - rc[i] of the row's
                // left then right operand row.
                const uint64_t local = k - rc[i];
                const uint64_t left_rings = c.left.part_rings[c.left.row_parts[a + 1]] -
                                            c.left.part_rings[c.left.row_parts[a]];
                const HostColumn& h = local < left_rings ? c.left : hb_rows;
                const uint64_t row = local < left_rings ? a : b;
                const uint64_t r = h.part_rings[h.row_parts[row]] + (local < left_rings ? local : local - left_rings);
                const uint64_t v0 = h.ring_coordinates[r], v1 = h.ring_coordinates[r + 1];
                if (v1 - v0 <= kModelPoints || modelled_rows < kModelRows) {
                    modelled_row |= v1 - v0 > kModelPoints;
                    std::vector<ring_clip_model::Point> stored, q;
                    for (uint64_t v = v0; v < v1; ++v)
                        stored.push_back({h.coordinates[4 * v], h.coordinates[4 * v + 1]});
                    for (uint64_t t = 0; t < n; ++t) q.push_back({xy[2 * t], xy[2 * t + 1]});
                    const double* cb = &clips_host[4 * i];
                    const std::string v = ring_clip_model::check(stored, {cb[0], cb[1], cb[2], cb[3]}, q);
                    if (!v.empty()) fail(at + ": the clipped ring breaks the clip contract: " + v);
                    ++g_modelled;
                } else {
                    ++g_unmodelled;
                }
            }
            expect(got_weights[g] == (n ? want_weights[k] : int8_t(0)), at + ": weights differ");
            ring_xy.insert(ring_xy.end(), xy, xy + 2 * n);
            ring_points[k + 1] += n;
            ++g;
        }
        modelled_rows += modelled_row;
        if (g != got_row_curves[i + 1])
            fail(what + ": row " + std::to_string(i) + " has more curves than rings it keeps");
    }
    for (uint64_t k = 0; k < curves; ++k) {
        ++g_tally.weight[operation][uint8_t(want_weights[k])];
        ++outcomes[ring_points[k + 1] == ring_points[k] ? kCurveWithoutPoints : kCurveWithPoints];
    }
    // P2 on every clipped row of closed finite rings (ring_change), and its
    // rejection of a clipped curve with a vertex moved into the other
    // operand's box.
    std::optional<HostOperand> hl_own, hr_own;
    if (clipped && curves) {
        hl_own.emplace(c.left);
        hr_own.emplace(c.self ? c.left : c.right);
        const HostColumn& hb = c.self ? c.left : c.right;
        const auto rows_closed_finite = [](const HostColumn& h) {
            std::vector<bool> out(h.row_parts.size() - 1);
            for (uint64_t r = 0; r < out.size(); ++r) out[r] = closed_finite(h, r);
            return out;
        };
        const auto finite_a = rows_closed_finite(c.left), finite_b = rows_closed_finite(hb);
        std::map<const double*, RingEdges> ring_edges;
        for (uint64_t i = 0; i < c.rows; ++i) {
            if (rc[i + 1] == rc[i]) continue;
            const uint64_t a = c.left_rows.empty() ? i : c.left_rows[i];
            const uint64_t b = c.right_rows.empty() ? i : c.right_rows[i];
            if (!finite_a[a] || !finite_b[b]) continue;
            const std::string v = row_change(c.left, hb, *hl_own, *hr_own, a, b, rc[i],
                                             ring_points, ring_xy, ring_edges);
            if (!v.empty()) fail(what + ": clipped row " + std::to_string(i) + ", " + v);
            if (g_moved_rejected) continue;
            // A clipped curve of the left ring with a point moved to the
            // centre of the right operand row's box.
            const HBox& p = hr_own->env[b];
            const uint64_t k = rc[i];
            if (p.empty() || kinds[k] != ref::kClipped || ring_points[k + 1] - ring_points[k] < 4)
                continue;
            std::vector<double> moved = ring_xy;
            moved[2 * (ring_points[k] + 1)] = (p.min_x + p.max_x) / 2;
            moved[2 * (ring_points[k] + 1) + 1] = (p.min_y + p.max_y) / 2;
            g_moved_rejected = !row_change(c.left, hb, *hl_own, *hr_own, a, b, rc[i], ring_points,
                                           moved, ring_edges)
                                    .empty();
            if (!g_moved_rejected)
                fail(what + ": P2 accepts row " + std::to_string(i) +
                     " with a clipped vertex moved into the other operand's box");
        }
    }
    // Clip invariance: every row that nodes in floating point both clipped
    // and unclipped has the same output rows, bits, statuses and area bits
    // either way. A row that nodes in floating point only one way is
    // reported (the provider runs it again snap-rounded).
    uint64_t whole_points = 0;
    for (uint64_t i = 0; clipped && i < c.rows; ++i) {
        if (rc[i + 1] == rc[i]) continue;
        const HostColumn& hb = c.self ? c.left : c.right;
        const uint64_t a = c.left_rows.empty() ? i : c.left_rows[i];
        const uint64_t b = c.right_rows.empty() ? i : c.right_rows[i];
        for (const auto& [h, row] : {std::pair{&c.left, a}, std::pair{&hb, b}})
            whole_points += h->ring_coordinates[h->part_rings[h->row_parts[row + 1]]] -
                            h->ring_coordinates[h->part_rings[h->row_parts[row]]];
    }
    const bool generated_case = c.name.rfind("generated-", 0) == 0 || c.name.rfind("self-", 0) == 0;
    if (clipped && curves &&
        (g_invariance == Invariance::kNone ||
         (generated_case && g_invariance == Invariance::kNotGenerated))) {
        ++g_invariance_skipped;
    } else if (clipped && curves && whole_points > (uint64_t(1) << 24)) {
        ++g_invariance_skipped;
        std::printf("skip %s: clip invariance (%llu unclipped points)\n", what.c_str(),
                    (unsigned long long)whole_points);
    } else if (clipped && curves) {
        ov::Curves whole;
        checked(cudaError_t(ov::build_curves(op, facts, nullptr, row_curves.data, curves, whole,
                                             ws, &launches)),
                "build unclipped curves");
        sync("unclipped curves");
        {
            ru::Options options;
            options.ordering = ov::kOrdering;
            options.on_failure = ru::OnFailure::kDropRows;
            auto engine = [&](const ov::Curves& k, bool areas) {
                return union_harness::union_under(k.xy, k.points, k.curve_points, k.curves,
                                                  k.row_curves, c.rows, nullptr, k.weights,
                                                  ov::rule_of(operation), options, false, areas);
            };
            const auto with = engine(built, false), without = engine(whole, false);
            const auto with_areas = engine(built, true), without_areas = engine(whole, true);
            expect(with.rows.size() == c.rows && without.rows.size() == c.rows,
                   what + ": engine row counts differ");
            // The claim covers rows of closed rings of four or more finite
            // points: a dropped ring that is not one (a non-finite ordinate,
            // fewer than four points, unclosed) is no curve a polygon has,
            // and the engine may answer the row otherwise with it.
            for (uint64_t i = 0; i < c.rows; ++i) {
                if (rc[i + 1] == rc[i]) continue;
                const uint64_t a = c.left_rows.empty() ? i : c.left_rows[i];
                const uint64_t b = c.right_rows.empty() ? i : c.right_rows[i];
                if (!closed_finite(c.left, a) || !closed_finite(c.self ? c.left : c.right, b)) {
                    ++g_unclaimed_rows;
                    continue;
                }
                const uint32_t s0 = with_areas.statuses[i], s1 = without_areas.statuses[i];
                if (s0 != ru::kRowOk || s1 != ru::kRowOk) {
                    if (s0 != ru::kRowOk && s1 == ru::kRowOk)
                        fail(what + ": row " + std::to_string(i) +
                             " fails only clipped (status " + std::to_string(s0) + ")");
                    if (s0 != s1 && ++g_status_changed <= 20) {
                        std::printf("floating status of %s row %llu: clipped %x, unclipped %x\n",
                                    what.c_str(), (unsigned long long)i, s0, s1);
                    }
                    continue;
                }
                const auto& x = with.rows[i];
                const auto& y = without.rows[i];
                bool same = x.first == y.first && x.second.size() == y.second.size() &&
                            std::memcmp(&with_areas.areas[i], &without_areas.areas[i], 8) == 0;
                for (size_t k = 0; same && k < x.second.size(); ++k) {
                    same = x.second[k].size() == y.second[k].size();
                    for (size_t q = 0; same && q < x.second[k].size(); ++q)
                        same = x.second[k][q].size() == y.second[k][q].size() &&
                               std::memcmp(x.second[k][q].data(), y.second[k][q].data(),
                                           x.second[k][q].size() * sizeof(P)) == 0;
                }
                if (!same)
                    fail(what + ": clipping changed the engine's row " + std::to_string(i) +
                         " (operand rows " + std::to_string(a) + ", " + std::to_string(b) + ")");
                ++g_invariant_rows;
            }
        }
        ws.release(whole.row_curves);
        ws.release(whole.curve_points);
        ws.release(whole.weights);
        ws.release(whole.xy);
    }
    // Every ring clipped by the segment-parallel clipper, and every ring in
    // one thread: the same bytes.
    for (const uint64_t stream_points : {uint64_t(0), UINT64_MAX}) {
        ov::Curves other;
        checked(cudaError_t(ov::build_curves(op, facts, new_clip_ptr, row_curves.data, curves,
                                             other, ws, &launches, stream_points)),
                "build curves (clipper choice)");
        sync("other curves");
        const std::string which = what + (stream_points ? " (one-thread clipping)"
                                                        : " (segment-parallel clipping)");
        expect(same_bytes(got_row_curves, host(other.row_curves, c.rows + 1)) &&
                   same_bytes(got_points, host(other.curve_points, other.curves + 1)),
               which + ": curve offsets differ");
        expect(same_bytes(got_weights, host(other.weights, other.curves)),
               which + ": weights differ");
        expect(other.points == built.points && same_bytes(got_xy, host(other.xy, 2 * other.points)),
               which + ": point bits differ");
        ws.release(other.row_curves);
        ws.release(other.curve_points);
        ws.release(other.weights);
        ws.release(other.xy);
    }
    // The batch's device memory grows with its items, not with the curves:
    // build_curves' peak over its one-thread peak.
    if (c.long_curves && new_clip_ptr) {
        uint64_t peak[2] = {};
        for (int one_thread = 0; one_thread < 2; ++one_thread) {
            sync("peak");
            ws.reset_peak();
            const uint64_t held = ws.held();
            ov::Curves k;
            checked(cudaError_t(ov::build_curves(op, facts, new_clip_ptr, row_curves.data, curves,
                                                 k, ws, &launches,
                                                 one_thread ? UINT64_MAX : seg::kStreamPoints)),
                    "build curves (peak)");
            sync("peak curves");
            peak[one_thread] = ws.peak() - held;
            ws.release(k.row_curves);
            ws.release(k.curve_points);
            ws.release(k.weights);
            ws.release(k.xy);
        }
        std::printf("%s: build_curves peak %llu bytes (one-thread %llu) for %llu curves\n",
                    what.c_str(), (unsigned long long)peak[0], (unsigned long long)peak[1],
                    (unsigned long long)curves);
        expect(peak[0] <= peak[1] + (uint64_t(16) << 10) * c.long_curves + (uint64_t(64) << 10),
               what + ": the batch's device memory grows with the curves");
    }
    ov::release(facts, ws);
    ws.release(built.row_curves);
    ws.release(built.curve_points);
    ws.release(built.weights);
    ws.release(built.xy);
    sync("release");
    g_compared += curves + points;
    totals.curves = curves;
    totals.points = points;
    return totals;
}

// Union and symmetric difference keep every ring whole (clipped = false
// leaves them out where the reference's copies would not fit).
void check(const Case& c, bool timing, bool unclipped = true) {
    tally_case(c);
    for (const uint32_t operation :
         {uint32_t(ov::kIntersection), uint32_t(ov::kDifference), uint32_t(ov::kUnion),
          uint32_t(ov::kSymDifference)}) {
        if (!unclipped && (operation == ov::kUnion || operation == ov::kSymDifference)) continue;
        const uint64_t declined = g_declined_rows;
        const Totals t = run(c, operation);
        std::printf("ok %s operation %u: %llu curves, %llu points", c.name.c_str(), operation,
                    (unsigned long long)t.curves, (unsigned long long)t.points);
        if (g_declined_rows != declined)
            std::printf(", %llu rows with the whole plane",
                        (unsigned long long)(g_declined_rows - declined));
        if (timing) std::printf(" (model %.2f ms, passes %.2f ms)", t.old_ms, t.new_ms);
        std::printf("\n");
    }
}

// A run that compared no row, curve or point proves nothing.
void finish(const char* mode) {
    if (!g_compared)
        fail(std::string("overlay curves differential ") + mode + ": compared nothing");
    if (!g_clip_rows || (g_invariance != Invariance::kNone && !g_invariant_rows))
        fail(std::string("overlay curves differential ") + mode + ": checked no clip box");
    if (!g_declined_rows || !g_expected_declined || !g_moved_rejected || !g_changed_rings ||
        !g_modelled)
        fail(std::string("overlay curves differential ") + mode +
             ": no row was declined, or no row that must be, or P2 checked no ring or rejected "
             "no moved vertex, or no clipped ring was checked against the clip model");
    const char* names[3] = {"margin 0", "margin inward", "widening skipped"};
    for (int m = 0; m < 3; ++m)
        if (!g_mutated[m])
            fail(std::string("overlay curves differential ") + mode +
                 ": the clip box model accepted every box with " + names[m]);
    std::printf("clip boxes: %llu rows with the whole plane (crossings not certified), %llu "
                "rings checked for P2; %llu clipped rings checked against the clip model, %llu "
                "left to P2 and path equality\n",
                (unsigned long long)g_declined_rows, (unsigned long long)g_changed_rings,
                (unsigned long long)g_modelled, (unsigned long long)g_unmodelled);
    std::printf("clip boxes: %llu rows checked, %llu rows clip invariant, %llu rows of another "
                "floating status unclipped (none answered only unclipped), %llu rows with a ring outside the claim, %llu cases "
                "not run unclipped\n",
                (unsigned long long)g_clip_rows, (unsigned long long)g_invariant_rows,
                (unsigned long long)g_status_changed, (unsigned long long)g_unclaimed_rows,
                (unsigned long long)g_invariance_skipped);
    std::map<std::string, uint64_t> kinds;
    for (int k = 0; k < kInputs; ++k) kinds[kInputNames[k]] = g_tally.input[k];
    for (int f = 0; f < 256; ++f)
        kinds[f == 2   ? "row LineString"
              : f == 3 ? "row Polygon"
              : f == 6 ? "row MultiPolygon"
                       : "row family " + std::to_string(f)] = g_tally.family[f];
    for (int op = 1; op <= 4; ++op) {
        const std::string on = "operation " + std::to_string(op) + ": ";
        for (int k = 0; k < kOutcomes; ++k) kinds[on + kOutcomeNames[k]] = g_tally.outcome[op][k];
        for (int r = 0; r < 16; ++r)
            kinds[on + "refusal class " + std::to_string(r)] = g_tally.refusal[op][r];
        for (int w = 0; w < 256; ++w)
            kinds[on + "curve weight " + std::to_string(int(int8_t(w)))] = g_tally.weight[op][w];
    }
    for (const auto& [kind, n] : kinds)
        if (n) std::printf("kind %s: %llu\n", kind.c_str(), (unsigned long long)n);
    std::printf("overlay curves differential: ok (%llu comparisons)\n",
                (unsigned long long)g_compared);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        // "small": small columns, every clipped case also run through the
        // engine both ways. "small-curves": the same columns without the
        // engine, for compute-sanitizer.
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "small" || mode == "small-curves") {
            g_invariance = mode == "small" ? Invariance::kAll : Invariance::kNone;
            for (const Case& c : fixture_cases()) check(c, false);
            check(ringless(64), false);
            check(degenerate(), false);
            check(generated(1, 80, false), false);
            check(generated(101, 60, true), false);
            check(zones(8, 4000, 200), false);
            check(mixed(10, 5000), false);
            finish(argv[1]);
            return 0;
        }
        // "sample": the fixture, one of the default mode's four generated
        // rounds, and its smaller zones column under the clipped operations.
        if (argc > 1 && std::string(argv[1]) == "sample") {
            for (const Case& c : fixture_cases()) check(c, false);
            check(ringless(64), false);
            check(degenerate(), false);
            check(generated(1, 600, false), false);
            check(generated(101, 400, true), false);
            check(zones(8, 20000, 3000), false, false);
            check(mixed(10, 20000), false, false);
            finish("sample");
            return 0;
        }
        const uint64_t rounds = argc > 1 ? std::stoull(argv[1]) : 4;
        for (const Case& c : fixture_cases()) check(c, false);
        check(ringless(64), false);
        check(degenerate(), false);
        for (uint64_t seed = 1; seed <= rounds; ++seed) {
            check(generated(seed, 600, false), false);
            check(generated(100 + seed, 400, true), false);
        }
        check(zones(7, 200000, 20000), true, false);
        check(zones(9, 4000, 2000), false, false);
        check(zones(8, 20000, 3000), true);
        check(mixed(10, 100000), false, false);
        finish("default");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
