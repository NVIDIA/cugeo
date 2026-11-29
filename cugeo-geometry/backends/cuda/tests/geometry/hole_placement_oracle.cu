// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exact-integer containment on the input grid is invariant under the
// affine maps used here, so transformed cases retain the grid answers.

#include "region_union_harness.hpp"
#include "src/device/region_union_internal.cuh"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>

namespace {

using namespace union_harness;
namespace detail = cugeo_geometry_cuda::region_union::detail;
using detail::Point;
using detail::Ring;

constexpr uint64_t kNone = UINT64_MAX;

// Exact sign of (b - a) x (p - a) for integer-valued ordinates.
int turn(Point a, Point b, Point p) {
    const auto x = [](double v) { return static_cast<int64_t>(v); };
    const int64_t d = (x(b.x) - x(a.x)) * (x(p.y) - x(a.y)) - (x(b.y) - x(a.y)) * (x(p.x) - x(a.x));
    return (d > 0) - (d < 0);
}

// Retain the ring rule's NaN behavior: NaN Y crosses nothing; NaN X lies
// on every segment straddling its Y.
bool inside_or_on(const std::vector<Point>& pts, const Ring& ring, Point p) {
    bool inside = false;
    for (uint64_t i = ring.begin; i + 1 < ring.begin + ring.count; ++i) {
        const Point a = pts[i], b = pts[i + 1];
        const bool straddles = (a.y > p.y && !(b.y > p.y) && !std::isnan(b.y)) ||
                               (b.y > p.y && !(a.y > p.y) && !std::isnan(a.y));
        if (std::isnan(p.y)) continue;
        if (std::isnan(p.x)) {
            if (straddles) return true;
            continue;
        }
        if (turn(a, b, p) == 0 && std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) &&
            std::min(a.y, b.y) <= p.y && p.y <= std::max(a.y, b.y))
            return true;
        if (straddles && turn(a.y < b.y ? a : b, a.y < b.y ? b : a, p) > 0) inside = !inside;
    }
    return inside;
}

bool contains(const Ring& o, const Ring& i) {
    return i.min_x >= o.min_x && i.max_x <= o.max_x && i.min_y >= o.min_y && i.max_y <= o.max_y;
}
bool same_box(const Ring& a, const Ring& b) {
    return a.min_x == b.min_x && a.max_x == b.max_x && a.min_y == b.min_y && a.max_y == b.max_y;
}

struct Expected {
    std::vector<uint64_t> key;
    uint64_t word = kNone;
    std::vector<uint32_t> status;
};

// The placement of every ring of a grid case under the contract's rule.
Expected reference(const std::vector<Ring>& rings, const std::vector<Point>& pts, uint64_t rows,
                   uint64_t labels, uint32_t stage, uint64_t free_key) {
    Expected out;
    out.key.assign(rings.size(), 0);
    out.status.assign(rows, cugeo_geometry_cuda::region_union::kRowOk);
    const auto fail = [&](uint64_t row, uint32_t reason) {
        out.word = std::min(out.word, row * 16 + reason);
        out.status[row] = std::min(out.status[row], stage * 256 + reason);
    };
    std::vector<uint64_t> first_shell(labels, kNone);
    for (uint64_t r = 0; r < rings.size(); ++r) {
        if (rings[r].hole) continue;
        out.key[r] = 4 * r;
        uint64_t& shell = first_shell[rings[r].max_label];
        if (shell == kNone) shell = r;
        else fail(rings[r].row, cugeo_geometry_cuda::region_union::kSeveralShells);
    }
    for (uint64_t h = 0; h < rings.size(); ++h) {
        const Ring& hole = rings[h];
        if (!hole.hole) continue;
        if (first_shell[hole.max_label] != kNone) {
            out.key[h] = 4 * first_shell[hole.max_label] + 1;
            continue;
        }
        uint64_t choice = kNone;
        for (uint64_t s = 0; s < rings.size(); ++s) {
            const Ring& shell = rings[s];
            if (shell.hole || shell.row != hole.row || !contains(shell, hole) ||
                same_box(shell, hole))
                continue;
            const Point* test = nullptr;
            for (uint64_t i = hole.begin; i < hole.begin + hole.count && !test; ++i) {
                bool shared = false;
                for (uint64_t j = shell.begin; j < shell.begin + shell.count; ++j)
                    shared |= pts[i].x == pts[j].x && pts[i].y == pts[j].y;
                if (!shared) test = &pts[i];
            }
            if (!test || !inside_or_on(pts, shell, *test)) continue;
            if (choice == kNone || contains(rings[choice], shell)) choice = s;
        }
        if (choice == kNone) {
            fail(hole.row, cugeo_geometry_cuda::region_union::kUnassignedHole);
            out.key[h] = 4 * h + free_key;
        } else {
            out.key[h] = 4 * choice + free_key;
        }
    }
    return out;
}

// A ring record over `points` (closed), its box folded as the ring pass
// folds it.
void add_ring(std::vector<Point>& pts, std::vector<Ring>& rings, uint64_t row, uint64_t label,
              bool hole, std::vector<Point> points) {
    Ring ring{};
    ring.row = row;
    ring.leader = rings.size();
    ring.max_label = label;
    ring.begin = pts.size();
    ring.count = points.size();
    ring.hole = hole;
    ring.min_x = ring.min_y = INFINITY;
    ring.max_x = ring.max_y = -INFINITY;
    for (const auto& p : points) {
        ring.min_x = std::fmin(ring.min_x, p.x), ring.min_y = std::fmin(ring.min_y, p.y);
        ring.max_x = std::fmax(ring.max_x, p.x), ring.max_y = std::fmax(ring.max_y, p.y);
        pts.push_back(p);
    }
    rings.push_back(ring);
}

// A star-shaped ring of n points around (cx, cy) on the integer grid.
std::vector<Point> star(std::mt19937_64& rng, double cx, double cy, double radius, int n) {
    std::uniform_real_distribution<double> unit(0.3, 1.0);
    std::vector<Point> out;
    for (int i = 0; i < n; ++i) {
        const double a = 2 * 3.14159265358979 * i / n, r = radius * unit(rng);
        out.push_back({std::round(cx + r * std::cos(a)), std::round(cy + r * std::sin(a))});
    }
    out.push_back(out.front());
    return out;
}

struct Case {
    std::vector<Ring> rings;
    std::vector<Point> pts;
    uint64_t rows = 0, labels = 0;
};

Case random_case(uint64_t seed, uint64_t rows) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> coin(0, 99);
    Case c;
    c.rows = rows;
    for (uint64_t row = 0; row < rows; ++row) {
        const int shells = coin(rng) < 10 ? 0 : 1 + coin(rng) % 12;
        const int holes = coin(rng) % 20;
        std::vector<uint64_t> shell_labels, shell_rings;
        std::vector<int> order(shells + holes);
        for (int i = 0; i < shells + holes; ++i) order[i] = i < shells ? -1 : i;
        std::shuffle(order.begin(), order.end(), rng);
        for (int k : order) {
            const double cx = 8 + coin(rng) % 48, cy = 8 + coin(rng) % 48;
            const int n = 3 + coin(rng) % (coin(rng) < 20 ? 90 : 12);
            if (k < 0) {
                const bool shared = !shell_labels.empty() && coin(rng) < 3;
                const uint64_t label = shared ? shell_labels.back() : c.labels++;
                add_ring(c.pts, c.rings, row, label, false, star(rng, cx, cy, 4 + coin(rng) % 40, n));
                shell_labels.push_back(label);
                shell_rings.push_back(c.rings.size() - 1);
                continue;
            }
            const int kind = coin(rng);
            uint64_t label = c.labels++;
            std::vector<Point> points = star(rng, cx, cy, 1 + coin(rng) % 10, n);
            if (!shell_rings.empty() && kind < 40) {
                const Ring& s = c.rings[shell_rings[coin(rng) % shell_rings.size()]];
                std::vector<Point> shell(c.pts.begin() + s.begin, c.pts.begin() + s.begin + s.count);
                if (kind < 10) {
                    label = s.max_label;  // placed by its maximal ring
                } else if (kind < 25) {
                    // Starts with some of the shell's vertices.
                    const size_t prefix = 1 + coin(rng) % std::min<size_t>(shell.size(), 40);
                    std::vector<Point> mixed(shell.begin(), shell.begin() + prefix);
                    const Point centre{(s.min_x + s.max_x) / 2, (s.min_y + s.max_y) / 2};
                    for (int i = 0; i < 4; ++i)
                        mixed.push_back({std::round(centre.x + i - 1), std::round(centre.y + (i & 1))});
                    mixed.push_back(mixed.front());
                    points = mixed;
                } else if (kind < 32) {
                    points.assign(shell.rbegin(), shell.rend());  // the shell's own box
                } else {
                    // Inside the shell's box, small.
                    points = star(rng, std::round((s.min_x + s.max_x) / 2),
                                  std::round((s.min_y + s.max_y) / 2), 2, 3 + coin(rng) % 40);
                }
            }
            if (coin(rng) < 3) points[points.size() / 2].x = NAN;
            if (coin(rng) < 2) points[0] = {NAN, NAN};
            add_ring(c.pts, c.rings, row, label, true, points);
        }
    }
    // A label per maximal ring of the column, and a few to spare.
    c.labels += 3;
    return c;
}

// This exact affine map preserves orientation but makes fp32 resolution
// 2^27 grid units, forcing row-relative bounds to distinguish shells.
Case off_grid(Case c) {
    const double offset = 1048576.0, step = std::ldexp(1.0, -30);
    for (auto& p : c.pts) p = {offset + p.x * step, offset + p.y * step};
    for (auto& r : c.rings) {
        r.min_x = offset + r.min_x * step, r.max_x = offset + r.max_x * step;
        r.min_y = offset + r.min_y * step, r.max_y = offset + r.max_y * step;
    }
    return c;
}

constexpr uint32_t kStage = 6;

int run_case(const Case& c, const Expected& want, uint64_t chunk_pairs,
             cugeo_geometry_cuda::region_union::OrderingPolicy ordering, const char* name) {
    const uint32_t stage = kStage;
    const uint64_t free_key = detail::free_hole_key(ordering);
    TestWorkspace ws;
    const uint64_t n = c.rings.size();
    std::vector<uint64_t> shells, free_holes;
    std::vector<uint32_t> label_count(c.labels, 0);
    for (uint64_t r = 0; r < n; ++r)
        if (!c.rings[r].hole) shells.push_back(r), ++label_count[c.rings[r].max_label];
    for (uint64_t r = 0; r < n; ++r)
        if (c.rings[r].hole && label_count[c.rings[r].max_label] == 0) free_holes.push_back(r);
    DeviceArray<Ring> d_rings(c.rings);
    DeviceArray<Point> d_pts(c.pts);
    DeviceArray<uint64_t> d_shells(shells), d_free(free_holes), d_row_shells(c.rows + 1),
        d_key(n), d_label_shell(c.labels), d_word(std::vector<uint64_t>{kNone}),
        d_shell_count(std::vector<uint64_t>{shells.size()});
    DeviceArray<uint32_t> d_label_shells(std::vector<uint32_t>(c.labels, 0)),
        d_status(std::vector<uint32_t>(c.rows, cugeo_geometry_cuda::region_union::kRowOk));
    uint64_t launches = 0;
    const detail::Failures failure{d_word.data, d_status.data, stage};
    expect(detail::row_shell_offsets(d_rings.data, d_shells.data, d_shell_count.data, c.rows,
                                     d_row_shells.data, ws.stream, &launches) == 0,
           "row shells");
    expect(detail::label_rings(d_rings.data, n, d_label_shells.data, d_label_shell.data,
                               ws.stream, &launches) == 0,
           "label rings");
    expect(detail::hole_keys(d_rings.data, n, d_label_shells.data, d_label_shell.data, ordering,
                             d_key.data, failure, ws.stream, &launches) == 0,
           "hole keys");
    expect(detail::place_free_holes(d_rings.data, d_pts.data, c.pts.size(), d_shells.data,
                                    shells.size(), d_row_shells.data, c.rows, d_free.data,
                                    free_holes.size(), chunk_pairs,
                                    detail::free_hole_key(ordering), d_key.data, failure,
                                    ws) == 0,
           "place free holes");
    checked(cudaStreamSynchronize(ws.stream), "place holes");
    const auto key = d_key.host(n);
    const auto word = d_word.host(1)[0];
    const auto status = d_status.host(c.rows);
    int failures = 0;
    if (word != want.word) {
        ++failures;
        std::cerr << name << ": failure word " << word << ", expected " << want.word << "\n";
    }
    for (uint64_t row = 0; row < c.rows; ++row)
        if (status[row] != want.status[row] && failures++ < 10)
            std::cerr << name << ": row " << row << " status " << status[row] << ", expected "
                      << want.status[row] << "\n";
    uint64_t free_placed = 0;
    for (uint64_t r = 0; r < n; ++r) {
        // A hole of a maximal ring with several shells takes any of them.
        if (c.rings[r].hole && label_count[c.rings[r].max_label] > 1) continue;
        if (key[r] != want.key[r] && failures++ < 10) {
            std::cerr << name << ": ring " << r << " key " << key[r] << ", expected "
                      << want.key[r] << "\n";
        }
        free_placed += c.rings[r].hole && label_count[c.rings[r].max_label] == 0 &&
                       want.key[r] != 4 * r + free_key;
    }
    std::printf("%s: %zu rings, %zu shells, %zu free holes (%llu placed), chunk %llu: %s\n", name,
                size_t(n), shells.size(), free_holes.size(),
                static_cast<unsigned long long>(free_placed),
                static_cast<unsigned long long>(chunk_pairs), failures ? "FAILED" : "ok");
    return failures;
}

}  // namespace

int main() {
    try {
        int failures = 0;
        for (uint64_t seed = 1; seed <= 6; ++seed) {
            const Case c = random_case(seed, seed == 6 ? 400 : 40);
            const Case off = off_grid(c);
            for (uint64_t chunk : {uint64_t(1), uint64_t(3), uint64_t(1) << 24}) {
                for (auto ordering : {cugeo_geometry_cuda::region_union::OrderingPolicy::kEdgeOrder,
                                      cugeo_geometry_cuda::region_union::OrderingPolicy::kReferenceOrder}) {
                    const std::string name =
                        "seed " + std::to_string(seed) +
                        (ordering == cugeo_geometry_cuda::region_union::OrderingPolicy::kEdgeOrder
                             ? " edge order"
                             : " reference order");
                    const Expected want = reference(c.rings, c.pts, c.rows, c.labels, kStage,
                                                    detail::free_hole_key(ordering));
                    failures += run_case(c, want, chunk, ordering, name.c_str());
                    failures += run_case(off, want, chunk, ordering, (name + " off grid").c_str());
                }
            }
        }
        if (failures) {
            std::cerr << failures << " failure(s)\n";
            return 1;
        }
        std::printf("hole placement oracle: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
