// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Snap-rounding comparisons use independent input-derived models for grid
// incidence, vertex representatives and frame restoration. The SQL-linked
// geometry library 3.14 also answers the sub-pixel invalid overlap (area 0.25).
// Tier: merge.

#include "region_union_harness.hpp"
#include "snap_order.hpp"
#include "cugeo/geometry/cuda/api.h"
#include "src/device/region_overlay.h"
#include "src/device/region_union_noder.cuh"
#include "src/geometry/grid_predicates.cuh"

#include <algorithm>
#include <cmath>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace union_harness;
namespace pg = cugeo_geometry_cuda::geometry::grid;
namespace detail = cugeo_geometry_cuda::region_union::detail;

uint64_t bits(double v) {
    uint64_t b;
    std::memcpy(&b, &v, 8);
    return b;
}

struct Random {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    double uniform() { return double(next() >> 11) * 0x1p-53; }
    int in(int lo, int hi) { return lo + int(next() % uint64_t(hi - lo + 1)); }
};

// A host column of curves (each row's polygons with their interior on the
// right, or curves as given), its rows' states and curve weights.
struct Column {
    std::vector<double> xy;
    std::vector<uint64_t> curve_points{0}, row_curves{0};
    std::vector<uint8_t> states;
    // `oriented`: rings already with their interior on the right.
    void add_polygons(const std::vector<Polygon>& polygons, bool oriented = false) {
        for (const auto& polygon : polygons)
            for (size_t i = 0; i < polygon.size(); ++i) {
                Ring ring = polygon[i];
                const bool ccw = ring_area(ring) > 0;
                if (!oriented && ccw == (i == 0)) std::reverse(ring.begin(), ring.end());
                for (const auto& p : ring) xy.insert(xy.end(), {p.x, p.y});
                curve_points.push_back(xy.size() / 2);
            }
        row_curves.push_back(curve_points.size() - 1);
        states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
    }
    // Row `row` of another column, as it is.
    void add_row(const Column& from, size_t row) {
        for (uint64_t c = from.row_curves[row]; c < from.row_curves[row + 1]; ++c) {
            for (uint64_t p = from.curve_points[c]; p < from.curve_points[c + 1]; ++p)
                xy.insert(xy.end(), {from.xy[2 * p], from.xy[2 * p + 1]});
            curve_points.push_back(xy.size() / 2);
        }
        row_curves.push_back(curve_points.size() - 1);
        states.push_back(from.states[row]);
    }
    size_t rows() const { return states.size(); }
    Column row(size_t r) const {
        Column one;
        one.add_row(*this, r);
        return one;
    }
};

Outcome run_column(const Column& c, const ru::Options& options, bool observe = false,
                   bool areas = false) {
    DeviceArray<double> xy(c.xy);
    DeviceArray<uint64_t> offsets(c.curve_points), rows(c.row_curves);
    DeviceArray<uint8_t> states(c.states);
    return union_under(xy.data, c.xy.size() / 2, offsets.data, c.curve_points.size() - 1,
                       rows.data, c.rows(), states.data, nullptr, at_least(1), options, observe,
                       areas);
}

ru::Options snapping() {
    ru::Options o;
    o.noder = ru::Noder::kSnapRounding;
    return o;
}
ru::Options renoding(ru::OnFailure on_failure = ru::OnFailure::kStop) {
    ru::Options o;
    o.renode = ru::Renode::kSnapRounding;
    o.on_failure = on_failure;
    return o;
}

// The unit of a row's frame, as the noder finds it (its largest |ordinate|).
int row_unit(const Column& c, size_t row) {
    uint64_t largest = 0;
    for (uint64_t p = c.curve_points[c.row_curves[row]]; p < c.curve_points[c.row_curves[row + 1]];
         ++p)
        for (int k = 0; k < 2; ++k)
            largest = std::max<uint64_t>(largest, bits(c.xy[2 * p + k]) & 0x7fffffffffffffffull);
    return pg::frame_unit(largest);
}

double perimeter(const Column& c, size_t row) {
    double sum = 0;
    for (uint64_t k = c.row_curves[row]; k < c.row_curves[row + 1]; ++k)
        for (uint64_t p = c.curve_points[k]; p + 1 < c.curve_points[k + 1]; ++p)
            sum += std::hypot(c.xy[2 * p + 2] - c.xy[2 * p], c.xy[2 * p + 3] - c.xy[2 * p + 1]);
    return sum;
}

// Whether a snapped row's output is a valid arrangement on its grid; the
// reason when it is not.
std::string grid_validity(const std::vector<Polygon>& polygons, int unit) {
    std::vector<std::pair<pg::IPoint, pg::IPoint>> edges;
    for (const auto& polygon : polygons)
        for (const auto& ring : polygon) {
            if (ring.size() < 4) return "a ring of fewer than 4 points";
            if (!(ring.front() == ring.back())) return "an open ring";
            for (size_t k = 0; k < ring.size(); ++k) {
                const int64_t x = pg::to_units(ring[k].x, unit), y = pg::to_units(ring[k].y, unit);
                if (pg::from_units(x, unit) != ring[k].x || pg::from_units(y, unit) != ring[k].y ||
                    x % pg::kPixel || y % pg::kPixel)
                    return "a vertex off the grid's pixel centres";
                if (k) {
                    const int64_t px = pg::to_units(ring[k - 1].x, unit);
                    const int64_t py = pg::to_units(ring[k - 1].y, unit);
                    if (px == x && py == y) return "a repeated point";
                    edges.push_back({{px, py}, {x, y}});
                }
            }
        }
    // Two edges meet only at endpoints of both (exact orientations).
    auto on = [](pg::IPoint a, pg::IPoint b, pg::IPoint p) {  // p in the closed segment ab
        return pg::orientation(a, b, p) == 0 && std::min(a.x, b.x) <= p.x &&
               p.x <= std::max(a.x, b.x) && std::min(a.y, b.y) <= p.y && p.y <= std::max(a.y, b.y);
    };
    auto same = [](pg::IPoint a, pg::IPoint b) { return a.x == b.x && a.y == b.y; };
    // Pairs whose x extents overlap, by a sweep over the edges sorted by
    // their least x.
    std::sort(edges.begin(), edges.end(), [](const auto& e, const auto& f) {
        return std::min(e.first.x, e.second.x) < std::min(f.first.x, f.second.x);
    });
    for (size_t i = 0; i < edges.size(); ++i)
        for (size_t j = i + 1; j < edges.size() &&
                               std::min(edges[j].first.x, edges[j].second.x) <=
                                   std::max(edges[i].first.x, edges[i].second.x);
             ++j) {
            const auto [a, b] = edges[i];
            const auto [c, d] = edges[j];
            if (std::max(a.y, b.y) < std::min(c.y, d.y) || std::max(c.y, d.y) < std::min(a.y, b.y))
                continue;
            const int o1 = pg::orientation(a, b, c), o2 = pg::orientation(a, b, d);
            const int o3 = pg::orientation(c, d, a), o4 = pg::orientation(c, d, b);
            if (o1 * o2 < 0 && o3 * o4 < 0) return "two edges cross";
            for (const auto& [p, s0, s1] : {std::tuple{c, a, b}, std::tuple{d, a, b},
                                            std::tuple{a, c, d}, std::tuple{b, c, d}})
                if (on(s0, s1, p) && !same(p, s0) && !same(p, s1))
                    return "a vertex in another edge's interior";
            if ((same(a, c) && same(b, d)) || (same(a, d) && same(b, c)))
                return "a repeated edge";
        }
    return "";
}

static_assert(std::numeric_limits<long double>::digits >= 64, "the snap model needs 64-bit significands");

// within(p, q) at t as the contract states it: kYes, kNo, or kEither where
// |p - q| is within the contract's ulp-level band of t (either answer is
// allowed there). Decided exactly where the contract's binary64 evaluation
// is exact: axis-aligned pairs and pairs whose scaled squares and their sum
// are binary64 numbers; otherwise in extended precision.
enum class Near { kNo, kYes, kEither };
Near near(P p, P q, double t) {
    const long double dx = (long double)p.x - q.x, dy = (long double)p.y - q.y;
    if (dx == 0 && dy == 0) return Near::kYes;
    if (t == 0) return Near::kNo;
    const bool binary = (long double)(double)dx == dx && (long double)(double)dy == dy;
    if (binary && (dx == 0 || dy == 0))
        return std::fabs(dx + dy) <= t ? Near::kYes : Near::kNo;
    const long double s = std::ldexp(1.0L, -std::ilogb(t));
    if (binary && std::fabs(dx) <= t && std::fabs(dy) <= t) {
        const double xs = double(std::fabs(dx) * s), ys = double(std::fabs(dy) * s), ts = double(t * s);
        const double x2 = xs * xs, y2 = ys * ys, t2 = ts * ts, d2 = x2 + y2;
        if (std::fma(xs, xs, -x2) == 0 && std::fma(ys, ys, -y2) == 0 &&
            std::fma(ts, ts, -t2) == 0 && (long double)d2 == (long double)x2 + y2)
            return d2 <= t2 ? Near::kYes : Near::kNo;
    }
    const long double d2 = dx * s * dx * s + dy * s * dy * s, t2 = t * s * t * s;
    if (d2 < t2 * (1 - 0x1p-46L)) return Near::kYes;
    if (d2 > t2 * (1 + 0x1p-46L)) return Near::kNo;
    return Near::kEither;
}
long double distance2(P p, P q) {
    const long double dx = (long double)p.x - q.x, dy = (long double)p.y - q.y;
    return dx * dx + dy * dy;
}

// The candidates of p among `points` that may be within t: every point of a
// small row; else those of the 3 x 3 cells of side t around p in `cells`.
struct HostCells {
    double t = 0;
    bool all = true;
    std::map<std::pair<long double, long double>, std::vector<size_t>> cells;
    std::pair<long double, long double> cell(P p) const {
        return {std::floor((long double)p.x / t), std::floor((long double)p.y / t)};
    }
    template <class Visit>
    void visit(P p, const std::vector<P>& points, Visit visit_point) const {
        if (all) {
            for (size_t i = 0; i < points.size(); ++i) visit_point(i);
            return;
        }
        const auto [cx, cy] = cell(p);
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const auto found = cells.find({cx + dx, cy + dy});
                if (found == cells.end()) continue;
                for (size_t i : found->second) visit_point(i);
            }
    }
    void insert(P p, size_t i) { if (!all) cells[cell(p)].push_back(i); }
};

// The nearest of `reps` within t of p (equal distances: lower x, then lower
// y), or SIZE_MAX; `ambiguous` when a within decision or the nearest choice
// is in the contract's band.
size_t nearest_of(P p, const std::vector<P>& reps, const HostCells& cells, double t,
                  bool& ambiguous) {
    size_t best = SIZE_MAX;
    cells.visit(p, reps, [&](size_t i) {
        const Near n = near(p, reps[i], t);
        if (n == Near::kNo) return;
        if (n == Near::kEither) ambiguous = true;
        if (best == SIZE_MAX) { best = i; return; }
        const long double a = distance2(p, reps[i]), b = distance2(p, reps[best]);
        if (std::fabs(a - b) <= std::max(a, b) * 0x1p-46L && a != b) ambiguous = true;
        if (a < b || (a == b && (reps[i].x < reps[best].x ||
                                 (reps[i].x == reps[best].x && reps[i].y < reps[best].y))))
            best = i;
    });
    return best;
}

HostCells host_cells(double t, size_t points) {
    HostCells cells;
    cells.t = t;
    cells.all = points <= 2000 || t == 0;
    return cells;
}

// A row's curves snapped as the contract states (representatives greedy in
// snap order, each vertex to its nearest one), then compacted as the noder
// compacts them; `ambiguous` when a decision fell in the contract's band.
std::vector<Ring> snap_model(const std::vector<Ring>& curves, double t, bool& ambiguous) {
    std::vector<P> points;
    for (const auto& curve : curves) points.insert(points.end(), curve.begin(), curve.end());
    std::vector<size_t> order(points.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return snap_order::priority(points[a]) < snap_order::priority(points[b]);
    });
    std::vector<P> reps;
    HostCells cells = host_cells(t, points.size());
    for (size_t i : order) {
        bool covered = false;
        cells.visit(points[i], reps, [&](size_t r) {
            const Near n = near(points[i], reps[r], t);
            if (n == Near::kEither) ambiguous = true;
            covered = covered || n == Near::kYes;
        });
        if (covered) continue;
        cells.insert(points[i], reps.size());
        reps.push_back(points[i]);
    }
    std::vector<Ring> out;
    for (const auto& curve : curves) {
        Ring snapped;
        for (P p : curve) {
            const size_t r = nearest_of(p, reps, cells, t, ambiguous);
            const P s = r == SIZE_MAX ? p : reps[r];
            if (snapped.empty() || !(snapped.back() == s)) snapped.push_back(s);
        }
        out.push_back(snapped);
    }
    return out;
}

// What a row's output must satisfy whatever its order rule: every point a
// copy of the row's input point (R2), no two distinct points within t (R3),
// and each curve the compaction of its vertices' nearest output points
// (R1, R4); "" when it does.
std::string snap_violation(const std::vector<Ring>& input, const std::vector<Ring>& output,
                           double t) {
    std::set<std::pair<uint64_t, uint64_t>> in_bits;
    size_t count = 0;
    for (const auto& curve : input)
        for (P p : curve) in_bits.insert({bits(p.x), bits(p.y)}), ++count;
    std::vector<P> reps;
    std::set<std::pair<uint64_t, uint64_t>> seen;
    for (const auto& curve : output)
        for (P p : curve) {
            if (!in_bits.count({bits(p.x), bits(p.y)})) return "an output point is no input point";
            if (seen.insert({bits(p.x), bits(p.y)}).second) reps.push_back(p);
        }
    HostCells cells = host_cells(t, count);
    for (size_t i = 0; i < reps.size(); ++i) {
        std::string failure;
        cells.visit(reps[i], reps, [&](size_t j) {
            if (j != i && near(reps[i], reps[j], t) == Near::kYes) failure = "two representatives within t";
        });
        if (!failure.empty()) return failure;
        cells.insert(reps[i], i);
    }
    for (size_t c = 0; c < input.size(); ++c) {
        Ring snapped;
        bool ambiguous = false;
        for (P p : input[c]) {
            const size_t r = nearest_of(p, reps, cells, t, ambiguous);
            if (r == SIZE_MAX) return "a vertex without a representative within t";
            if (snapped.empty() || !(snapped.back() == reps[r])) snapped.push_back(reps[r]);
        }
        if (ambiguous) continue;
        if (snapped.size() != output[c].size()) return "a curve is not its vertices' nearest representatives";
        for (size_t i = 0; i < snapped.size(); ++i)
            if (bits(snapped[i].x) != bits(output[c][i].x) || bits(snapped[i].y) != bits(output[c][i].y))
                return "a curve is not its vertices' nearest representatives";
    }
    return "";
}

// Numerically prepared curves against the production representative pass.
std::vector<std::vector<Ring>> snap_rows(const std::vector<std::vector<Ring>>& rows,
                                         const std::vector<double>& tolerance,
                                         const ru::Options& options) {
    std::vector<P> xy;
    std::vector<uint64_t> lines{0}, row_lines{0}, owner;
    for (const auto& row : rows) {
        for (const auto& curve : row) {
            for (P p : curve) {
                xy.push_back(p);
                owner.push_back(lines.size() - 1);
            }
            lines.push_back(xy.size());
        }
        row_lines.push_back(lines.size() - 1);
    }
    DeviceArray<P> d_xy(xy);
    DeviceArray<uint64_t> d_lines(lines), d_rows(row_lines), d_owner(owner);
    DeviceArray<double> d_tolerance(tolerance);
    detail::Lines input{reinterpret_cast<const detail::Point*>(d_xy.data), d_lines.data,
                        d_rows.data, d_owner.data, rows.size(), lines.size() - 1, xy.size()};
    TestWorkspace ws;
    ru::Scope keep(ws), scratch(ws);
    detail::tolerance_detail::Representatives reps;
    detail::Lines output{};
    checked(cudaError_t(detail::tolerance_detail::prepare_vertices(
                input, d_tolerance.data, keep, scratch, output, reps, options)),
            "tolerance vertex snapping");
    const auto offsets = DeviceView<uint64_t>{output.line_points}.host(output.lines + 1);
    const auto snapped = DeviceView<P>{reinterpret_cast<const P*>(output.xy)}.host(output.points);
    const auto owners = DeviceView<uint64_t>{output.line_of}.host(output.points);
    const auto output_rows = DeviceView<uint64_t>{output.row_lines}.host(output.rows + 1);
    expect(output.rows == rows.size() && output.lines == lines.size() - 1 && output_rows == row_lines,
           "tolerance snapping changes row or curve association");
    std::vector<std::vector<Ring>> out(rows.size());
    for (size_t r = 0; r < rows.size(); ++r)
        for (uint64_t line = row_lines[r]; line < row_lines[r + 1]; ++line) {
            Ring curve;
            for (uint64_t v = offsets[line]; v < offsets[line + 1]; ++v) {
                expect(owners[v] == line, "a snapped point leaves its curve");
                curve.push_back(snapped[v]);
            }
            expect(!curve.empty() || offsets[line] == offsets[line + 1], "curve offsets");
            out[r].push_back(curve);
        }
    return out;
}

bool same_bits(const std::vector<Ring>& a, const std::vector<Ring>& b) {
    if (a.size() != b.size()) return false;
    for (size_t c = 0; c < a.size(); ++c) {
        if (a[c].size() != b[c].size()) return false;
        for (size_t i = 0; i < a[c].size(); ++i)
            if (bits(a[c][i].x) != bits(b[c][i].x) || bits(a[c][i].y) != bits(b[c][i].y))
                return false;
    }
    return true;
}

// The tolerance noder's vertex snapping (contracts/region-union.md,
// "Tolerance noder"): every row against the order-rule model and the
// rule-free property check, under the default grid and one block; rows
// with their curves reversed snap each curve alike (order independence);
// copies of a row snap alike (row locality).
int tolerance_vertices() {
    std::vector<std::vector<Ring>> rows;
    std::vector<double> tolerance;
    auto add = [&](std::vector<Ring> row, double t) {
        rows.push_back(std::move(row));
        tolerance.push_back(t);
    };
    const double t_up = std::nextafter(1.0, 2.0), t_down = std::nextafter(1.0, 0.0);
    // t = 0: signed zeros are one point; points apart by subnormals or by
    // 1e-162 (whose squared distance underflows) stay apart.
    add({{{0, 0}, {-0.0, 0}, {0, -0.0}, {1, 1}}}, 0);
    add({{{3e-162, 0}, {0, 0}, {1.5e-162, 0}}}, 0);
    add({{{0x1p-1074, 0}, {0, 0}, {0x1p-1073, 0}, {0, 0x1p-1074}}}, 0);
    add({{{0x1p-1074, 0}, {0, 0}, {0x1p-1072, 0}}}, 0x1p-1074);
    add({{{3e-162, 0}, {0, 0}, {1.5e-162, 0}}}, 1e-170);
    // Distances t and the binary64 neighbours of t on both sides.
    add({{{0, 0}, {1, 0}}, {{10, 0}, {10, t_up}}, {{20, 0}, {20 + t_up, 0}}}, 1);
    add({{{0, 0}, {t_down, 0}}, {{0, 5}, {0, 5 + t_up}}}, t_down);
    add({{{0, 0}, {3, 4}}, {{10, 0}, {13, 4}}}, 5);
    add({{{0, 0}, {3, 4}}}, std::nextafter(5.0, 0.0));
    // Magnitudes near the binary64 limit: no overflow-driven snap or miss.
    add({{{0x1p1023, 0x1p1023}, {-0x1p1023, -0x1p1023}, {0x1p1023, -0x1p1023}}},
        std::numeric_limits<double>::max());
    add({{{0x1p1023, 0}, {0x1p1023 - 0x1p970, 0}, {0x1p1023, 0x1p969}}}, 0x1p971);
    add({{{0x1.fffffffffffffp1023, 1}, {0x1.ffffffffffffep1023, 1}}}, 0x1p971);
    // Non-transitive chains: which survive follows the order rule.
    add({{{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}}}, 1);
    add({{{0, 0}, {.75, 0}, {1.5, 0}, {2.25, 0}}, {{1.5, 0}, {1.5, .75}, {1.5, 1.5}}}, 1);
    {
        Ring chain;
        for (int i = 0; i < 201; ++i) chain.push_back({10000.0 + 10 * i, 0});
        chain[0] = {0.75, 0};
        chain[1] = {1.5, 0};
        chain[124] = {0, 0};
        add({chain}, 1);
    }
    // Bit-equal points on other curves and operands share a representative.
    add({{{0, 0}, {1, 0}, {1, 1}, {0, 0}}, {{1, 0}, {0.5, 0.25}, {1, 1}, {1, 0}},
         {{0.5, 0.2}, {0.5, 0.3}}}, 0.1);
    // A fan of near-coincident vertices around a shared one; repeated vertices.
    {
        Ring fan{{0, 0}}, other{{0, 0}};
        for (int i = 0; i < 40; ++i) {
            const double a = i * 0.157;
            fan.push_back({1e-9 * std::cos(a), 1e-9 * std::sin(a)});
            fan.push_back({0, 0});
            other.push_back({2e-9 * std::sin(a), 2e-9 * std::cos(a)});
        }
        add({fan, other}, 1.5e-9);
    }
    // An EMPTY row, a curve that collapses to one point, a one-point curve.
    add({}, 0);
    add({{{5, 5}, {5.1, 5}, {5, 5.1}}, {{7, 7}}}, 0.5);
    Random random{3005};
    for (int r = 0; r < 60; ++r) {
        std::vector<Ring> row;
        const int curves = random.in(1, 4);
        for (int c = 0; c < curves; ++c) {
            Ring curve;
            const int n = random.in(1, 40);
            for (int i = 0; i < n; ++i) {
                P p{std::round(random.uniform() * 64) / 8, std::round(random.uniform() * 64) / 8};
                if (!curve.empty() && random.in(0, 5) == 0) p = curve[random.in(0, int(curve.size()) - 1)];
                curve.push_back(p);
            }
            row.push_back(curve);
        }
        add(row, random.in(0, 4) * 0.25);
    }
    // A large row: about three neighbours within t per point, a tenth repeated.
    {
        std::vector<Ring> row;
        const double side = 1000, t = side * std::sqrt(3 / (3.14159265358979 * 1e5));
        for (int c = 0; c < 100; ++c) {
            Ring curve;
            for (int i = 0; i < 1000; ++i) {
                P p{random.uniform() * side, random.uniform() * side};
                if (i && random.in(0, 9) == 0) p = curve[random.in(0, i - 1)];
                curve.push_back(p);
            }
            row.push_back(curve);
        }
        add(row, t);
    }
    // Reversed curve order of every row but the large one (order rule) and
    // copies of every row (row locality).
    const size_t originals = rows.size();
    for (size_t r = 0; r + 1 < originals; ++r)
        add(std::vector<Ring>(rows[r].rbegin(), rows[r].rend()), tolerance[r]);
    for (size_t r = 0; r < originals; ++r) add(rows[r], tolerance[r]);

    int failures = 0;
    auto bad = [&](size_t row, const std::string& what) {
        if (++failures <= 10) std::cerr << "tolerance vertices row " << row << ": " << what << "\n";
    };
    {
        TestWorkspace ws;
        ru::Scope rejected(ws), scratch(ws);
        detail::tolerance_detail::Representatives reps;
        detail::Lines ignored{}, input{};
        ru::Options options;
        options.tolerance_grid_blocks = 0;
        expect(detail::tolerance_detail::prepare_vertices(
                   input, nullptr, rejected, scratch, ignored, reps, options) ==
                   int(cudaErrorInvalidValue),
               "invalid noding option did not fail closed");
    }
    std::vector<std::vector<Ring>> first;
    size_t ambiguous_rows = 0;
    for (int variant = 0; variant < 2; ++variant) {
        ru::Options options;
        if (variant) options.tolerance_grid_blocks = 1;
        const auto snapped = snap_rows(rows, tolerance, options);
        if (variant) {
            for (size_t r = 0; r < rows.size(); ++r)
                if (!same_bits(snapped[r], first[r])) bad(r, "one block differs from the default grid");
            continue;
        }
        first = snapped;
        for (size_t r = 0; r < originals; ++r) {
            bool ambiguous = false;
            const auto expected = snap_model(rows[r], tolerance[r], ambiguous);
            ambiguous_rows += ambiguous;
            if (!ambiguous && !same_bits(snapped[r], expected)) bad(r, "differs from the order-rule model");
            if (const auto why = snap_violation(rows[r], snapped[r], tolerance[r]); !why.empty()) bad(r, why);
        }
        for (size_t r = 0; r + 1 < originals; ++r) {
            const auto& reversed = snapped[originals + r];
            if (!same_bits(std::vector<Ring>(reversed.rbegin(), reversed.rend()), snapped[r]))
                bad(r, "reversing the curves changes their snapping");
        }
        for (size_t r = 0; r < originals; ++r)
            if (!same_bits(snapped[2 * originals - 1 + r], snapped[r])) bad(r, "a copy snaps otherwise");
    }
    std::printf("tolerance vertices: %zu rows (%zu with a decision in the contract's band), "
                "order-rule model, property check, one block, reversed curves and copies\n",
                rows.size(), ambiguous_rows);
    return failures;
}

// CUDA double pow has a 2-ULP bound; decimal parsing adds at most one ULP.
// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html
// The finite normalized powers [-295, 308] are normal and have disjoint bounds.
bool decimal_grid_matches(double actual, double scalar) {
    if (std::isnan(scalar)) return std::isnan(actual);
    if (scalar == 0.0 || std::isinf(scalar)) return bits(actual) == bits(scalar);
    if (!std::isfinite(actual) || actual <= 0.0 || scalar < 0.0) return false;
    if (actual >= 1.0) {
        const double integral = std::round(actual);
        if (std::fabs(actual - integral) < 1e-5 && actual != integral) return false;
    }
    const auto a = bits(actual), b = bits(scalar);
    return std::ilogb(actual) == std::ilogb(scalar) &&
           (a >= b ? a - b <= 3 : b - a <= 3);
}

__global__ void precision_parameters_kernel(const double* magnitude, uint64_t count,
                                            cugeo_geometry_cuda::geometry::planar::NodingPrecision* out, double* grid_probe) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x)
    {
        out[i] = cugeo_geometry_cuda::geometry::planar::noding_precision(magnitude[i]);
        grid_probe[i] = pg::decimal_units(4.9e-14, out[i].decimal_scale);
    }
}

int precision_parameters() {
    using Parameters = cugeo_geometry_cuda::geometry::planar::NodingPrecision;
    std::vector<double> magnitude{0, -0.0, 1, 10, 1000, 1e15,
        std::nextafter(1e15, 0.0), std::nextafter(1e15, INFINITY),
        0.001, 1e-100, 1e-295, 1e-300, 0x1p-1074, 0x1.fffffffffffffp+1023,
        INFINITY, -INFINITY, NAN, -1};
    for (int exponent = -323; exponent <= 308; ++exponent) {
        const double decade = std::pow(10.0, exponent);
        magnitude.insert(magnitude.end(), {std::nextafter(decade, 0.0), decade,
                                           std::nextafter(decade, INFINITY)});
    }
    expect(!decimal_grid_matches(1.1e13, 1e13), "different decimal grid admitted");
    const double discriminator = 4.9e-14;
    expect(std::round(discriminator * 1e13) != std::round(discriminator * 1.1e13),
           "precision discriminator does not distinguish the corrupted derived grid");
    DeviceArray<double> input(magnitude);
    DeviceArray<Parameters> output(magnitude.size());
    DeviceArray<double> grid_probe(magnitude.size());
    precision_parameters_kernel<<<1, 32>>>(input.data, magnitude.size(), output.data, grid_probe.data);
    checked(cudaGetLastError(), "original-magnitude precision parameters");
    const auto actual = output.host(magnitude.size());
    const auto rounded = grid_probe.host(magnitude.size());
    for (size_t row = 0; row < magnitude.size(); ++row) {
        const double value = magnitude[row];
        if (!std::isfinite(value) || value < 0) {
            for (double tolerance : actual[row].tolerance)
                expect(std::isnan(tolerance), "invalid magnitude manufactured a snapping tolerance");
            expect(std::isnan(actual[row].decimal_scale), "invalid magnitude manufactured a decimal scale");
            continue;
        }
        volatile double expected = value / 1e12;
        for (double tolerance : actual[row].tolerance) {
            expect(bits(tolerance) == bits(expected), "world tolerance differs from scalar derivation");
            expected = expected * 10.0;
        }
        if (value == 1.0)
            expect(rounded[row] == 0, "derived decimal scale moves 0.49 across a grid half-boundary");
        double scale = 0;
        if (value > 0) {
            volatile double logarithm = std::log(value) / std::log(10.0);
            const int digits = int(logarithm + 1.0);
            const int exponent = 14 - digits;
            if (exponent > 308) scale = INFINITY;
            else {
                const auto decimal = "1e" + std::to_string(exponent);
                const auto parsed = std::from_chars(decimal.data(), decimal.data() + decimal.size(), scale);
                expect(parsed.ec == std::errc{} && parsed.ptr == decimal.data() + decimal.size(),
                       "decimal scale oracle could not parse its finite domain");
            }
            if (std::isfinite(scale) && scale >= 1 && std::abs(scale - std::round(scale)) < 1e-5)
                scale = std::round(scale);
        }
        expect(decimal_grid_matches(actual[row].decimal_scale, scale),
               "safe decimal grid class differs from scalar precision-model derivation at " +
                   std::to_string(row));
    }
    std::printf("noding precision: %zu original-magnitude cases match the scalar derivation\n",
                magnitude.size());
    return 0;
}

struct DecimalPixelCase {
    int64_t ax, ay, bx, by, px, py, origin;
};

// Coordinates have denominator eight. Every crossing of a pixel boundary
// has a parameter with denominator dividing |dx dy|, so this lattice
// contains an interior sample of every nonempty segment/pixel intersection.
bool decimal_incidence_model(const DecimalPixelCase& c) {
    const int64_t dx = c.bx - c.ax, dy = c.by - c.ay;
    const int64_t steps = 2 * std::max<int64_t>(1, std::abs(dx)) *
                          std::max<int64_t>(1, std::abs(dy));
    for (int64_t k = 0; k <= steps; ++k) {
        const __int128 x = __int128(c.ax) * steps + __int128(dx) * k;
        const __int128 y = __int128(c.ay) * steps + __int128(dy) * k;
        if (__int128(8 * c.px - 4) * steps <= x && x < __int128(8 * c.px + 4) * steps &&
            __int128(8 * c.py - 4) * steps <= y && y < __int128(8 * c.py + 4) * steps)
            return true;
    }
    return false;
}

__global__ void decimal_pixels_kernel(const DecimalPixelCase* cases, uint64_t count,
                                      uint8_t* answer) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto c = cases[i];
        const double origin = double(c.origin);
        answer[i] = pg::decimal_segment_meets_pixel(
            {origin + double(c.ax) / 8, origin + double(c.ay) / 8},
            {origin + double(c.bx) / 8, origin + double(c.by) / 8},
            origin + double(c.px), origin + double(c.py));
    }
}

struct DecimalCoordinate {
    double world, scale, units, snapped;
};

__global__ void decimal_coordinates_kernel(const DecimalCoordinate* cases, const double* scales,
                                           const int32_t* row_units, uint64_t count,
                                           double* units, double* world, double* binary,
                                           double* identity) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        units[i] = pg::decimal_units(cases[i].world, cases[i].scale);
        using Frame = cugeo_geometry_cuda::region_union::detail::CoordinateFrame;
        const cugeo_geometry_cuda::geometry::planar::Point p{cases[i].units, cases[i].units};
        world[i] = Frame{nullptr, scales}.world(p, i).x;
        binary[i] = Frame{row_units, nullptr}.world(p, i).x;
        identity[i] = Frame{}.world(p, i).x;
    }
}

int decimal_pixels() {
    const std::vector<DecimalPixelCase> boundaries{
        {-8, 0, 8, 0, 0, 0, 0}, {0, -8, 0, 8, 0, 0, 0},
        {-4, -4, -4, 4, 0, 0, 0}, {4, -4, 4, 4, 0, 0, 0},
        {-4, -4, 4, -4, 0, 0, 0}, {-4, 4, 4, 4, 0, 0, 0},
        {-8, 0, 0, -8, 0, 0, 0}, {0, 8, 8, 0, 0, 0, 0},
        {-8, 0, 0, 8, 0, 0, 0}, {0, -8, 8, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0, 0}, {4, 4, 4, 4, 0, 0, 0},
        {-3, 5, 5, -3, 0, 0, 0}, {0, 8, 8, 0, 0, 0, 0},
    };
    std::vector<DecimalPixelCase> base = boundaries;
    Random random{72931};
    for (int k = 0; k < 512; ++k)
        base.push_back({random.in(-16, 16), random.in(-16, 16), random.in(-16, 16),
                        random.in(-16, 16), random.in(-1, 1), random.in(-1, 1), 0});
    std::vector<DecimalPixelCase> cases;
    for (int64_t origin : {int64_t(0), int64_t(1) << 45, -(int64_t(1) << 45)})
        for (auto c : base) {
            c.origin = origin;
            cases.push_back(c);
            std::swap(c.ax, c.bx);
            std::swap(c.ay, c.by);
            cases.push_back(c);
        }
    DeviceArray<DecimalPixelCase> input(cases);
    DeviceArray<uint8_t> output(cases.size());
    decimal_pixels_kernel<<<unsigned((cases.size() + 255) / 256), 256>>>(input.data,
                                                                         cases.size(), output.data);
    checked(cudaGetLastError(), "decimal pixel queries");
    const auto answers = output.host(cases.size());
    for (size_t i = 0; i < cases.size(); ++i)
        expect(bool(answers[i]) == decimal_incidence_model(cases[i]),
               "decimal pixel incidence differs from the exact input lattice at " +
                   std::to_string(i));
    expect(decimal_incidence_model(boundaries[12]) && !decimal_incidence_model(boundaries[13]),
           "rounding the diagonal first must remove its incidence with the origin pixel");
    auto changed = answers;
    changed[0] ^= 1;
    bool rejected = false;
    for (size_t i = 0; i < cases.size(); ++i)
        rejected = rejected || bool(changed[i]) != decimal_incidence_model(cases[i]);
    expect(rejected, "decimal incidence model accepted a valid altered answer");

    const std::vector<DecimalCoordinate> coordinates{
        {0.25, 2, 1, 0.5}, {-0.25, 2, -0.0, -0.0}, {0.75, 2, 2, 1}, {-0.75, 2, -1, -0.5},
        {0.125, 4, 1, 0.25}, {-0.125, 4, -0.0, -0.0}, {0.375, 4, 2, 0.5}, {-0.375, 4, -1, -0.25},
        {15, 0.1, 2, 20}, {-15, 0.1, -1, -10}, {25, 0.1, 3, 30}, {-25, 0.1, -2, -20},
        {0x1.fffffffffffffp-2, 1, 0, 0}, {-0x1.0000000000001p-1, 1, -1, -1},
        {0x1.dffffffffffffp+3, 0.1, 1, 10}, {15, 0.1, 2, 20},
    };
    std::vector<double> scales;
    std::vector<int32_t> row_units;
    const int32_t binary_units[] = {0, -1, -1074, pg::kNoFrame};
    for (size_t i = 0; i < coordinates.size(); ++i) {
        scales.push_back(coordinates[i].scale);
        row_units.push_back(binary_units[i % 4]);
    }
    DeviceArray<DecimalCoordinate> d_coordinates(coordinates);
    DeviceArray<double> d_scales(scales);
    DeviceArray<int32_t> d_row_units(row_units);
    DeviceArray<double> units(coordinates.size()), world(coordinates.size());
    DeviceArray<double> binary(coordinates.size()), identity(coordinates.size());
    decimal_coordinates_kernel<<<1, 32>>>(d_coordinates.data, d_scales.data, d_row_units.data,
                                          coordinates.size(), units.data, world.data,
                                          binary.data, identity.data);
    checked(cudaGetLastError(), "decimal frame coordinates");
    const auto got_units = units.host(coordinates.size());
    const auto got_world = world.host(coordinates.size());
    const auto got_binary = binary.host(coordinates.size());
    const auto got_identity = identity.host(coordinates.size());
    const size_t coarse_segment = coordinates.size() - 2;
    expect(got_units[coarse_segment] != got_units[coarse_segment + 1],
           "the coarse-grid segment collapses when reciprocal multiplication replaces grid division");
    for (size_t i = 0; i < coordinates.size(); ++i) {
        expect(bits(got_units[i]) == bits(coordinates[i].units),
               "decimal half rounding changes its grid node");
        expect(bits(got_world[i]) == bits(coordinates[i].snapped),
               "decimal frame unscaling changes the world ordinate");
        const double expected_binary = row_units[i] == pg::kNoFrame ? coordinates[i].units
            : std::ldexp(coordinates[i].units, row_units[i]);
        expect(bits(got_binary[i]) == bits(expected_binary),
               "binary frame changes a row's world coordinate");
        expect(bits(got_identity[i]) == bits(coordinates[i].units),
               "world frame changes an unscaled coordinate");
    }
    std::printf("decimal precision: %zu exact incidences, %zu coordinate cases, negative control passed\n",
                cases.size(), coordinates.size());
    return 0;
}

// --- adversarial rows --------------------------------------------------------

struct Adversarial {
    std::string name;
    std::vector<Polygon> polygons;  // in [0, 1]^2 before the placement
    double area;                    // exact union area there
};

double nudge(double v, Random& random, int ulps) {
    for (int k = random.in(-ulps, ulps); k; k += k > 0 ? -1 : 1)
        v = std::nextafter(v, k > 0 ? HUGE_VAL : -HUGE_VAL);
    return v;
}

std::vector<Adversarial> adversarial(Random& random) {
    std::vector<Adversarial> out;
    auto square = [](double x0, double y0, double x1, double y1) {
        return Polygon{{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}}};
    };
    {  // Copies of a square, each with extra vertices on its edges nudged by ulps.
        Adversarial a{"near-coincident squares", {}, 0.25};
        for (int copy = 0; copy < 12; ++copy) {
            Ring ring;
            const double x0 = 0.25, y0 = 0.25, s = 0.5;
            const int n = 7;
            for (int side = 0; side < 4; ++side)
                for (int k = 0; k < n; ++k) {
                    const double t = double(k) / n;
                    P p = side == 0   ? P{x0 + s * t, y0}
                          : side == 1 ? P{x0 + s, y0 + s * t}
                          : side == 2 ? P{x0 + s * (1 - t), y0 + s}
                                      : P{x0, y0 + s * (1 - t)};
                    ring.push_back({nudge(p.x, random, 3), nudge(p.y, random, 3)});
                }
            ring.push_back(ring.front());
            a.polygons.push_back({ring});
        }
        out.push_back(a);
    }
    {  // Thin rectangles through a common centre at angles 1e-13 apart.
        Adversarial a{"nearly-parallel overlaps", {}, 0.0};
        const double length = 0.8, width = 0.01;
        for (int k = 0; k < 16; ++k) {
            const double angle = 0.3 + 1e-13 * k, c = std::cos(angle), s = std::sin(angle);
            Ring ring;
            for (const auto& [u, v] : {std::pair{-0.5, -0.5}, std::pair{0.5, -0.5},
                                       std::pair{0.5, 0.5}, std::pair{-0.5, 0.5}})
                ring.push_back({0.5 + c * u * length - s * v * width,
                                0.5 + s * u * length + c * v * width});
            ring.push_back(ring.front());
            a.polygons.push_back({ring});
        }
        a.area = length * width;  // the extra wedges are below the bound
        out.push_back(a);
    }
    {  // A square with slivers of relative height 1e-14 on its edges.
        Adversarial a{"tiny slivers", {square(0.2, 0.2, 0.8, 0.8)}, 0.36};
        for (int k = 0; k < 24; ++k) {
            const double x0 = 0.2 + 0.6 * random.uniform(), x1 = x0 + 0.6 * random.uniform() * 0.3;
            const double h = 1e-14 * (1 + random.uniform());
            const double y = k % 2 ? 0.8 : 0.2;
            const double apex = k % 2 ? y + h : y - h;
            a.polygons.push_back({{{x0, y}, {x1, y}, {(x0 + x1) / 2, apex}, {x0, y}}});
            // And one crossing the edge at a tiny angle.
            a.polygons.push_back({{{x0, y - h}, {x1, y + h}, {x1, y + 2 * h}, {x0, y - h}}});
        }
        out.push_back(a);
    }
    {  // A fan of triangles whose apexes are the same point nudged by ulps.
        Adversarial a{"near-coincident fan", {}, 0.0};
        const int n = 40;
        const double r = 0.4;
        for (int k = 0; k < n; ++k) {
            const double t0 = 2 * M_PI * k / n, t1 = 2 * M_PI * (k + 1) / n;
            const P apex{nudge(0.5, random, 4), nudge(0.5, random, 4)};
            a.polygons.push_back({{apex,
                                   {0.5 + r * std::cos(t0), 0.5 + r * std::sin(t0)},
                                   {0.5 + r * std::cos(t1), 0.5 + r * std::sin(t1)},
                                   apex}});
        }
        a.area = 0.5 * n * r * r * std::sin(2 * M_PI / n);
        out.push_back(a);
    }
    return out;
}

struct Placement {
    std::string name;
    double scale, offset;
};

// Oriented where the rings' areas are representable, then placed.
Column placed(const Adversarial& a, const Placement& at) {
    Column c;
    std::vector<Polygon> polygons = a.polygons;
    for (auto& polygon : polygons)
        for (size_t i = 0; i < polygon.size(); ++i) {
            Ring& ring = polygon[i];
            if ((ring_area(ring) > 0) == (i == 0)) std::reverse(ring.begin(), ring.end());
            for (auto& p : ring) p = {at.offset + at.scale * p.x, at.offset + at.scale * p.y};
        }
    c.add_polygons(polygons, true);
    return c;
}

// Snap-rounded adversarial rows; the rows the floating noder refuses are
// added to `refused` for the column checks. `sanitizer` places them at the
// unit, 2^60 and 2^-1020 placements only.
int snapped_rows(Column& refused, bool sanitizer) {
    Random random{2026};
    const Placement placements[] = {{"unit", 1.0, 0.0},        {"1e6", 1.0, 1e6},
                                    {"1e9", 1.0, 1e9},         {"2^60", 0x1p22, 0x1p60},
                                    {"1e-300", 1e-300, 0.0},   {"2^-1000", 0x1p-1000, 0.0}, {"2^-500", 0x1p-500, 0.0}, {"2^-1020", 0x1p-1020, 0.0}, {"1e150", 1e150, 0.0},
                                    {"1e150 off", 1e150, 1e151}};
    int failures = 0, floating_refused = 0, checked_rows = 0;
    for (const auto& a : adversarial(random))
        for (const auto& at : placements) {
            if (sanitizer && at.name != "unit" && at.name != "2^60" && at.name != "2^-1020")
                continue;
            const std::string name = a.name + " at " + at.name;
            const Column c = placed(a, at);
            const Outcome got = run_column(c, snapping());
            if (got.result.failure != ru::kNone) {
                ++failures;
                std::cerr << name << ": snap-rounded failure " << got.result.failure << "\n";
                continue;
            }
            ++checked_rows;
            const int unit = row_unit(c, 0);
            const auto& polygons = got.rows.at(0).second;
            if (const std::string why = grid_validity(polygons, unit); !why.empty()) {
                ++failures;
                std::cerr << name << ": " << why << "\n";
            }
            // Areas in grid units (relative to the placement's offset, exact
            // integers), where the tiny and huge placements are representable.
            const int64_t origin = pg::to_units(at.offset, unit);
            std::vector<Polygon> in_units = polygons;
            for (auto& polygon : in_units)
                for (auto& ring : polygon)
                    for (auto& p : ring)
                        p = {double(pg::to_units(p.x, unit) - origin),
                             double(pg::to_units(p.y, unit) - origin)};
            const double to_unit = std::ldexp(at.scale, -unit);
            const double exact = a.area * to_unit * to_unit, area = polygons_area(in_units);
            const double bound = std::ldexp(perimeter(c, 0), -unit) * pg::kPixel;
            if (!(std::fabs(area - exact) <= bound)) {
                ++failures;
                std::cerr << name << ": area " << area << " vs " << exact << " beyond " << bound
                          << "\n";
            }
            // The same bits whatever the noding and depth strategies.
            for (int variant = 0; variant < 4; ++variant) {
                ru::Options o = snapping();
                o.block_noding_points = 0, o.ray_row_points = 0;
                if (variant == 1) o.noding = ru::NodingStrategy::kBlocks;
                if (variant == 2) o.depth = ru::DepthStrategy::kTreeRays, o.chunk_pairs = 4096;
                if (variant == 3) o.depth = ru::DepthStrategy::kBlockRays;
                const Outcome again = run_column(c, o);
                if (again.result.failure != ru::kNone ||
                    row_digest(again.rows.at(0).first, again.rows.at(0).second) !=
                        row_digest(got.rows.at(0).first, polygons)) {
                    ++failures;
                    std::cerr << name << ": strategy variant " << variant << " differs\n";
                }
            }
            const Outcome floating = run_column(c, ru::Options{});
            if (floating.result.failure != ru::kNone) {
                ++floating_refused;
                refused.add_row(c, 0);
            }
            std::printf("  %s: %zu polygons, area error %.3g of bound %.3g%s\n", name.c_str(),
                        polygons.size(), std::fabs(area - exact), bound,
                        floating.result.failure != ru::kNone ? " (floating refuses)" : "");
        }
    std::printf("adversarial rows: %d snap-rounded, %d refused by the floating noder, %d failures\n",
                checked_rows, floating_refused, failures);
    return failures;
}

// --- columns run again -------------------------------------------------------

std::vector<Row> fixture(const char* name) {
    return read_tsv(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/" + name);
}

// A buffer row's curves (one row) on the host.
Column buffer_curves(const std::string& wkb_hex, double distance) {
    HostColumn host;
    host.add(parse_wkb_hex(wkb_hex));
    DeviceColumn column(host);
    const DeviceCurves made(region_source_of(column), buffer::Params{distance, 8});
    const auto& m = made.curves;
    Column c;
    c.xy = DeviceView<double>{m.xy}.host(2 * m.points);
    c.curve_points = DeviceView<uint64_t>{m.curve_points}.host(m.curves + 1);
    c.row_curves = DeviceView<uint64_t>{m.row_curves}.host(2);
    c.states = DeviceView<uint8_t>{m.states}.host(1);
    return c;
}

std::vector<uint64_t> digests(const Outcome& o) {
    std::vector<uint64_t> out;
    for (const auto& [state, polygons] : o.rows) out.push_back(row_digest(state, polygons));
    return out;
}

// Per row, its observed edges' directions and depths in the last call that
// observed it, sorted, edges of fewer than 2 points left out (a column's
// noded edges end with an empty one, whichever its last row); rows without
// edges absent.
std::map<uint64_t, std::vector<int>> last_observations(const Outcome& o) {
    std::map<uint64_t, uint32_t> last;
    for (size_t e = 0; e < o.edge_rows.size(); ++e) last[o.edge_rows[e]] = o.edge_calls[e];
    std::map<uint64_t, std::vector<int>> out;
    for (size_t e = 0; e < o.edge_rows.size(); ++e)
        if (o.edge_calls[e] == last[o.edge_rows[e]] && o.edge_sizes[e] >= 2) {
            auto& v = out[o.edge_rows[e]];
            v.push_back(o.direction[e] * 65536 + o.depths[2 * e] * 256 + o.depths[2 * e + 1]);
        }
    for (auto& [row, v] : out) std::sort(v.begin(), v.end());
    return out;
}

int renoded_columns(const Column& adversarial_refused) {
    int failures = 0;
    auto fail = [&](const std::string& what) {
        ++failures;
        std::cerr << what << "\n";
    };
    // Ordinary rows, the fixture rows the floating noder refuses (twice) and
    // the refused adversarial rows, interleaved.
    const auto ordinary = fixture("buffer-oracle.tsv");
    const auto snap = fixture("buffer-snap-oracle.tsv");
    Column column;
    size_t next = 0;
    auto add_ordinary = [&](int n) {
        for (int k = 0; k < n && next < ordinary.size(); ++k, ++next)
            column.add_row(buffer_curves(ordinary[next].at("input_wkb"), 0.5), 0);
    };
    for (int pass = 0; pass < 2; ++pass)
        for (const auto& c : snap) {
            add_ordinary(2);
            if (c.at("expect") == "refused")
                column.add_row(buffer_curves(c.at("input_wkb"), std::stod(c.at("distance"))), 0);
        }
    for (size_t r = 0; r < adversarial_refused.rows(); ++r) {
        add_ordinary(1);
        column.add_row(adversarial_refused, r);
    }
    add_ordinary(3);
    const size_t rows = column.rows();

    // The floating run, dropping the rows it refuses.
    ru::Options drop;
    drop.on_failure = ru::OnFailure::kDropRows;
    const Outcome floating = run_column(column, drop, true);
    const Outcome floating_areas = run_column(column, drop, false, true);
    std::vector<size_t> failing;
    for (size_t r = 0; r < rows; ++r)
        if (floating_areas.statuses[r] != ru::kRowOk) failing.push_back(r);
    if (failing.size() < 4) fail("the floating noder refuses fewer than 4 rows of the column");

    // Each failing row snap-rounded alone.
    std::map<size_t, Outcome> alone, alone_areas, alone_observed;
    for (const size_t r : failing) {
        alone[r] = run_column(column.row(r), snapping());
        alone_areas[r] = run_column(column.row(r), snapping(), false, true);
        alone_observed[r] = run_column(column.row(r), snapping(), true);
        if (alone[r].result.failure != ru::kNone) fail("a failing row is refused snap-rounded");
    }
    const auto floating_digests = digests(floating);
    auto expected_digest = [&](size_t r) {
        return alone.count(r) ? row_digest(alone[r].rows.at(0).first, alone[r].rows.at(0).second)
                              : floating_digests[r];
    };

    // Run again: whole, dropping rows, in row ranges; and the floating
    // noder's own answer for a column without failing rows.
    // A selection of the column's rows run again: each row's bits and last
    // observation are those of the floating run or of the row alone.
    auto of = [](const std::map<uint64_t, std::vector<int>>& m, uint64_t r) {
        const auto it = m.find(r);
        return it == m.end() ? std::vector<int>{} : it->second;
    };
    const auto first = last_observations(floating);
    auto check = [&](const std::string& name, const std::vector<size_t>& selected,
                     const ru::Options& options) {
        Column sub;
        size_t refused = 0;
        for (const size_t r : selected) sub.add_row(column, r), refused += alone.count(r);
        const Outcome got = run_column(sub, options, true);
        if (got.result.failure != ru::kNone || got.result.exceeds_points) {
            fail(name + ": run again, the column fails at row " +
                 std::to_string(got.result.failed_row) + " (exceeds at row " +
                 std::to_string(got.result.exceeding_row) + ")");
            return got;
        }
        if (got.result.renoded != refused)
            fail(name + ": renoded " + std::to_string(got.result.renoded) + " rows, not " +
                 std::to_string(refused));
        const auto d = digests(got);
        const auto last = last_observations(got);
        for (size_t k = 0; k < selected.size(); ++k) {
            const size_t r = selected[k];
            if (d.at(k) != expected_digest(r))
                fail(name + ": row " + std::to_string(r) +
                     (alone.count(r) ? " differs from it snap-rounded alone"
                                     : " differs from the floating run"));
            const auto want = alone.count(r) ? of(last_observations(alone_observed[r]), 0)
                                             : of(first, r);
            if (of(last, k) != want)
                fail(name + ": row " + std::to_string(r) + " last observed differently");
        }
        return got;
    };
    std::vector<size_t> all(rows);
    for (size_t r = 0; r < rows; ++r) all[r] = r;
    check("stop", all, renoding());
    check("drop rows", all, renoding(ru::OnFailure::kDropRows));
    // In ranges of a few rows: the rows whose noded edges (floating, and
    // snap-rounded alone) are at most a quarter of the column's points, in
    // ranges of the largest of them.
    {
        std::map<size_t, uint64_t> noded, snapped;
        for (size_t e = 0; e < floating.edge_rows.size(); ++e)
            noded[floating.edge_rows[e]] += floating.edge_sizes[e];
        for (auto& [r, o] : alone_observed)
            for (const uint64_t n : o.edge_sizes) snapped[r] += n;
        for (auto& [r, n] : snapped) noded[r] = std::max(noded[r], n);
        std::vector<size_t> small;
        uint64_t largest = 0, points = 0;
        for (size_t r = 0; r < rows; ++r)
            if (noded[r] <= column.xy.size() / 2 / 4) {
                small.push_back(r);
                largest = std::max(largest, noded[r]);
                points += column.curve_points[column.row_curves[r + 1]] -
                          column.curve_points[column.row_curves[r]];
            }
        ru::Options ranges = renoding();
        ranges.max_points = largest;
        const Outcome got = check("ranges", small, ranges);
        if (got.result.ranges < 2)
            fail("ranges: the column of " + std::to_string(points) + " points ran whole");
        std::printf("  ranges: %zu rows of %llu points, %llu ranges of at most %llu points\n",
                    small.size(), static_cast<unsigned long long>(points),
                    static_cast<unsigned long long>(got.result.ranges),
                    static_cast<unsigned long long>(largest));
    }
    {
        const Outcome got = run_column(column, renoding(), false, true);
        for (size_t r = 0; r < rows; ++r) {
            const double want =
                alone.count(r) ? alone_areas[r].areas.at(0) : floating_areas.areas.at(r);
            if (got.statuses.at(r) != ru::kRowOk) fail("areas: row " + std::to_string(r) + " fails");
            if (bits(got.areas.at(r)) != bits(want))
                fail("areas: row " + std::to_string(r) + " area differs");
        }
    }
    // A column without failing rows runs once, as the floating noder.
    {
        Column clean;
        for (size_t r = 0; r < rows; ++r)
            if (!alone.count(r)) clean.add_row(column, r);
        const Outcome plain = run_column(clean, ru::Options{});
        const Outcome again = run_column(clean, renoding());
        if (again.result.renoded != 0 || digests(again) != digests(plain))
            fail("a column without failing rows differs run with renode");
    }
    // A row that still fails: a NaN ordinate.
    {
        Column bad;
        bad.add_polygons({{{{0, 0}, {1, 0}, {std::nan(""), 1}, {0, 0}}}});
        Column mixed;
        const size_t bad_row = rows / 2;
        for (size_t r = 0; r < rows; ++r) {
            if (r == bad_row) mixed.add_row(bad, 0);
            mixed.add_row(column, r);
        }
        const Outcome stopped = run_column(mixed, renoding());
        if (stopped.result.failure == ru::kNone || stopped.result.failed_row != bad_row ||
            !stopped.rows.empty())
            fail("a NaN row run again is not reported at its row with no output (row " +
                 std::to_string(stopped.result.failed_row) + ")");
        const Outcome dropped = run_column(mixed, renoding(ru::OnFailure::kDropRows));
        const Outcome dropped_areas =
            run_column(mixed, renoding(ru::OnFailure::kDropRows), false, true);
        const auto d = digests(dropped);
        for (size_t r = 0, from = 0; r < mixed.rows(); ++r) {
            if (r == bad_row) {
                if (dropped_areas.statuses.at(r) == ru::kRowOk) fail("the NaN row passes");
                continue;
            }
            if (d.at(r) != expected_digest(from) || dropped_areas.statuses.at(r) != ru::kRowOk)
                fail("drop rows with a NaN row: row " + std::to_string(r) + " differs");
            ++from;
        }
        std::printf("  a NaN row: failure %u at row %llu\n", stopped.result.failure,
                    static_cast<unsigned long long>(stopped.result.failed_row));
    }
    std::printf("columns run again: %zu rows, %zu run again, %d failures\n", rows, failing.size(),
                failures);
    return failures;
}

// Two squares of the left operand (weight 1) overlapping by `overlap`, and
// a right operand square (weight 4) across both, under the intersection rule.
int invalid_operands() {
    namespace ov = cugeo_geometry_cuda::overlay;
    int failures = 0;
    auto fail = [&](const std::string& what) {
        ++failures;
        std::cerr << "invalid operands: " << what << "\n";
    };
    auto square = [](double x0, double y0, double x1, double y1) {
        return Polygon{{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}}};
    };
    std::vector<std::vector<Polygon>> rows;
    std::vector<std::vector<int8_t>> weights;
    for (const double overlap : {1e-15, 1e-3}) {
        rows.push_back({square(0, 0, 0.5 + overlap, 1), square(0.5, 0, 1, 1),
                        square(0.25, 0.25, 0.75, 0.75)});
        weights.push_back({ov::kLeftWeight, ov::kLeftWeight, ov::kRightWeight});
    }
    const ru::Rule rule{ov::kLeftWeight + ov::kRightWeight, ov::kLeftWeight + ov::kRightWeight,
                        ov::kValidDepths};
    const Outcome floating = rows_under(rows, weights, rule, ru::Options{});
    if (floating.result.failure != ru::kInvalidOperand || floating.result.failed_row != 0)
        fail("the floating noder does not refuse the sub-pixel overlap as an invalid operand");
    const Outcome stopped = rows_under(rows, weights, rule, renoding());
    if (stopped.result.failure != ru::kInvalidOperand || stopped.result.failed_row != 1 ||
        stopped.result.renoded != 2 || !stopped.rows.empty())
        fail("run again under kStop, the wider overlap is not the failing row");
    const Outcome dropped = rows_under(rows, weights, rule, renoding(ru::OnFailure::kDropRows));
    if (dropped.result.failure != ru::kInvalidOperand || dropped.rows.size() != 2) {
        fail("run again dropping rows, the wider overlap does not fail");
    } else {
        const double area = polygons_area(dropped.rows[0].second);
        // Within the snapping bound: the boundary's length (2) times a pixel (2^-46).
        if (!(std::fabs(area - 0.25) <= 2 * 0x1p-46))
            fail("the sub-pixel overlap's area " + std::to_string(area) + " is not 0.25");
        if (!dropped.rows[1].second.empty()) fail("the wider overlap has polygons");
    }
    std::printf("invalid operands: %d failures\n", failures);
    return failures;
}

// Under the rule depth <= 0 (the complement of each row's region) a bounded
// row's outer ring is a hole no shell holds (kUnassignedHole at the hole
// check, 6) under either noder, and a NaN ordinate leaves the exact
// predicates' range at the depth check (kNumericRange, 1). A triangle at
// 1e300 fails the floating noder's depth check and, run again, the hole
// check. Run again under kStop, a column stops at its least check; a row's
// status is its own (its run alone) when it fails that check and kRowOk
// otherwise (region_union.h RowStatus), whatever the first run found for
// it; failure, failed_row and failed_stage are the least row's at that
// check. kDropRows gives every row its own status. The same in row ranges.
int stopped_statuses() {
    int failures = 0;
    auto fail = [&](const std::string& what) {
        ++failures;
        std::cerr << "stopped statuses: " << what << "\n";
    };
    const Polygon square{{{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0, 0}}};
    const Polygon nan{{{0, 0}, {1, 0}, {std::nan(""), 1}, {0, 0}}};
    const Polygon huge{{{0, 0}, {1e300, 0}, {1e300, 1e300}, {0, 0}}};
    const uint32_t hole = (6u << 8) | ru::kUnassignedHole;
    const uint32_t range = (1u << 8) | ru::kNumericRange;
    const ru::Rule complement{INT32_MIN, 0, 0};
    struct Case {
        std::string name;
        std::vector<std::vector<Polygon>> rows;
        std::vector<uint32_t> own;  // each row's status run alone
    };
    const std::vector<Case> cases = {
        {"both checks", {{}, {square}, {huge}, {nan}, {square}, {nan}, {}},
         {ru::kRowOk, hole, hole, range, hole, range, ru::kRowOk}},
        {"the hole check", {{square}, {}, {huge}, {square}, {huge}},
         {hole, ru::kRowOk, hole, hole, hole}},
    };
    auto stage_of = [](uint32_t status) { return status == ru::kRowOk ? 0u : status >> 8; };
    for (const auto& c : cases) {
        for (const uint64_t max_points : {uint64_t(0), uint64_t(8)}) {
            const std::string at = c.name + (max_points ? " in ranges: " : ": ");
            auto options = [&](ru::OnFailure on_failure) {
                ru::Options o = renoding(on_failure);
                if (max_points) o.max_points = max_points;
                return o;
            };
            const size_t rows = c.rows.size();
            uint32_t least = 0;
            for (size_t r = 0; r < rows; ++r) {
                const Outcome alone =
                    rows_under({c.rows[r]}, {}, complement, options(ru::OnFailure::kStop), false,
                               true);
                if (alone.statuses.at(0) != c.own[r])
                    fail(at + "row " + std::to_string(r) + " alone has status " +
                         std::to_string(alone.statuses.at(0)));
                const uint32_t stage = stage_of(c.own[r]);
                if (stage && (!least || stage < least)) least = stage;
            }
            uint64_t failed_row = UINT64_MAX;
            for (size_t r = 0; r < rows && failed_row == UINT64_MAX; ++r)
                if (stage_of(c.own[r]) == least) failed_row = r;
            const Outcome stopped =
                rows_under(c.rows, {}, complement, options(ru::OnFailure::kStop), false, true);
            const Outcome column =
                rows_under(c.rows, {}, complement, options(ru::OnFailure::kStop));
            if (stopped.result.renoded == 0) fail(at + "no row ran again");
            if (max_points && stopped.result.ranges < 2) fail(at + "the column ran at once");
            for (const Outcome* o : {&stopped, &column})
                if (o->result.failed_stage != least || o->result.failed_row != failed_row ||
                    o->result.failure != (c.own[failed_row] & 0xffu) ||
                    o->result.family_mask != 0)
                    fail(at + "stopped at check " + std::to_string(o->result.failed_stage) +
                         ", row " + std::to_string(o->result.failed_row));
            for (size_t r = 0; r < rows; ++r) {
                const uint32_t want = stage_of(c.own[r]) == least ? c.own[r] : ru::kRowOk;
                if (stopped.statuses.at(r) != want)
                    fail(at + "stopped: row " + std::to_string(r) + " has status " +
                         std::to_string(stopped.statuses.at(r)) + ", not " +
                         std::to_string(want));
            }
            const Outcome dropped =
                rows_under(c.rows, {}, complement, options(ru::OnFailure::kDropRows), false, true);
            for (size_t r = 0; r < rows; ++r)
                if (dropped.statuses.at(r) != c.own[r])
                    fail(at + "dropping: row " + std::to_string(r) + " has status " +
                         std::to_string(dropped.statuses.at(r)));
        }
    }
    std::printf("stopped statuses: %zu columns, %d failures\n", cases.size(), failures);
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc == 2 ? argv[1] : "";
        expect(argc == 1 || mode == "--noder-only" || mode == "--sanitizer",
               "usage: cugeo_geometry_cuda_region_union_snap [--noder-only | --sanitizer]");
        int failures = precision_parameters();
        failures += decimal_pixels();
        failures += tolerance_vertices();
        if (mode == "--noder-only") return failures ? 1 : 0;
        Column refused;
        failures += snapped_rows(refused, mode == "--sanitizer");
        failures += renoded_columns(refused);
        failures += invalid_operands();
        failures += stopped_statuses();
        if (failures) {
            std::cerr << failures << " failure(s)\n";
            return 1;
        }
        std::printf("region union snap rounding: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
