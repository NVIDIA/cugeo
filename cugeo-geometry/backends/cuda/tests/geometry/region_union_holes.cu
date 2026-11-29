// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Hole placement uses an independent CPU model over output shells.
// `--bench <case> <size> [--reps N] [--dump <file>]` times warmed union calls
// and optionally writes output digests.

#include "region_union_harness.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

namespace {

using namespace union_harness;

constexpr double kPi = 3.14159265358979323846;

Ring square(double x0, double y0, double x1, double y1) {
    return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}};
}

// A circle of n vertices around (cx, cy).
Ring circle(double cx, double cy, double r, int n) {
    Ring ring;
    for (int i = 0; i < n; ++i) {
        const double a = 2 * kPi * i / n;
        ring.push_back({cx + r * std::cos(a), cy + r * std::sin(a)});
    }
    ring.push_back(ring.front());
    return ring;
}

// A row's input: its polygons and their weights (empty: all +1).
struct RowInput {
    std::vector<Polygon> polygons;
    std::vector<int8_t> weights;
    bool null = false;
    size_t parts = 0, holes = 0;  // expected output
};

// g x g separate donuts: g^2 shells, each with its own free hole.
RowInput donuts(int g) {
    RowInput row;
    for (int i = 0; i < g; ++i)
        for (int j = 0; j < g; ++j)
            row.polygons.push_back({square(3 * i, 3 * j, 3 * i + 2, 3 * j + 2),
                                    square(3 * i + 0.5, 3 * j + 0.5, 3 * i + 1.5, 3 * j + 1.5)});
    row.parts = row.holes = size_t(g) * g;
    return row;
}

// One shell of n vertices (a circle) around a g x g lattice of square holes.
RowInput lattice(int g, int n) {
    RowInput row;
    Polygon polygon{circle(g, g, 1.5 * g, n)};
    for (int i = 0; i < g; ++i)
        for (int j = 0; j < g; ++j)
            polygon.push_back(square(2 * i + 0.5, 2 * j + 0.5, 2 * i + 1.5, 2 * j + 1.5));
    row.polygons.push_back(std::move(polygon));
    row.parts = 1;
    row.holes = size_t(g) * g;
    return row;
}

// k x k groups of d concentric annuli: each hole's island is the next annulus.
RowInput islands(int k, int d) {
    RowInput row;
    const double size = 4.0 * d + 2;
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) {
            const double cx = i * size, cy = j * size;
            for (int a = 0; a < d; ++a) {
                const double outer = 2.0 * (d - a), inner = outer - 1;
                row.polygons.push_back({square(cx - outer, cy - outer, cx + outer, cy + outer),
                                        square(cx - inner, cy - inner, cx + inner, cy + inner)});
            }
        }
    row.parts = row.holes = size_t(k) * k * d;
    return row;
}

// A g x g grid of unit squares taken out of one square: an overlay
// difference (weights +1 and -1) with g^2 holes.
RowInput difference(int g) {
    RowInput row;
    row.polygons.push_back({square(0, 0, 2 * g + 1, 2 * g + 1)});
    row.weights.push_back(1);
    for (int i = 0; i < g; ++i)
        for (int j = 0; j < g; ++j) {
            row.polygons.push_back({square(2 * i + 1, 2 * j + 1, 2 * i + 2, 2 * j + 2)});
            row.weights.push_back(-1);
        }
    row.parts = 1;
    row.holes = size_t(g) * g;
    return row;
}

// Holes touching each other and their shell at a vertex, and an island in a
// hole touching that hole at a vertex.
RowInput touching() {
    RowInput row;
    row.polygons.push_back({square(0, 0, 20, 20), square(2, 2, 4, 4), square(4, 4, 6, 6),
                            Ring{{18, 9}, {20, 10}, {18, 11}, {18, 9}},
                            square(8, 8, 16, 16)});
    // The island touches its hole at (8, 12), and holds a hole of its own.
    row.polygons.push_back({Ring{{8, 12}, {12, 9}, {15, 12}, {12, 15}, {8, 12}},
                            square(11, 11, 13, 13)});
    // A second shell beside the first, touching it at a vertex, with a hole.
    row.polygons.push_back({Ring{{20, 20}, {30, 20}, {30, 30}, {20, 30}, {20, 20}},
                            square(22, 22, 28, 28)});
    row.parts = 3;
    row.holes = 6;
    return row;
}

bool on_segment(P p, P a, P b) {
    const double cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    return cross == 0 && p.x >= std::min(a.x, b.x) && p.x <= std::max(a.x, b.x) &&
           p.y >= std::min(a.y, b.y) && p.y <= std::max(a.y, b.y);
}
bool inside_or_on(const Ring& ring, P p) {
    bool inside = false;
    for (size_t i = 0; i + 1 < ring.size(); ++i) {
        const P a = ring[i], b = ring[i + 1];
        if (on_segment(p, a, b)) return true;
        if ((a.y > p.y) != (b.y > p.y) &&
            p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y))
            inside = !inside;
    }
    return inside;
}
struct Box {
    double x0, y0, x1, y1;
};
Box box_of(const Ring& r) {
    Box b{INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (const auto& p : r) {
        b.x0 = std::min(b.x0, p.x), b.y0 = std::min(b.y0, p.y);
        b.x1 = std::max(b.x1, p.x), b.y1 = std::max(b.y1, p.y);
    }
    return b;
}
bool box_contains(const Box& o, const Box& i) {
    return i.x0 >= o.x0 && i.x1 <= o.x1 && i.y0 >= o.y0 && i.y1 <= o.y1;
}
bool box_equal(const Box& a, const Box& b) {
    return a.x0 == b.x0 && a.y0 == b.y0 && a.x1 == b.x1 && a.y1 == b.y1;
}
size_t containing_shell(const std::vector<Polygon>& parts, const std::vector<Box>& boxes,
                        const Ring& hole) {
    const Box hb = box_of(hole);
    size_t best = SIZE_MAX;
    for (size_t s = 0; s < parts.size(); ++s) {
        const Ring& shell = parts[s][0];
        if (box_equal(boxes[s], hb) || !box_contains(boxes[s], hb)) continue;
        const P* test = nullptr;
        for (const auto& p : hole)
            if (std::find(shell.begin(), shell.end(), p) == shell.end()) {
                test = &p;
                break;
            }
        if (!test || !inside_or_on(shell, *test)) continue;
        if (best == SIZE_MAX || box_contains(boxes[best], boxes[s])) best = s;
    }
    return best;
}

// Every hole of a row is in the part the reference's hole placement gives it.
int check_row(const std::string& name, const std::vector<Polygon>& parts, size_t want_parts,
              size_t want_holes) {
    int failures = 0;
    size_t holes = 0;
    std::vector<Box> boxes;
    for (const auto& part : parts) boxes.push_back(box_of(part[0]));
    for (size_t s = 0; s < parts.size(); ++s)
        for (size_t h = 1; h < parts[s].size(); ++h, ++holes) {
            const size_t want = containing_shell(parts, boxes, parts[s][h]);
            if (want != s && failures++ < 5)
                std::cerr << name << ": hole " << h << " of part " << s << " placed, expected part "
                          << (want == SIZE_MAX ? -1 : long(want)) << "\n";
        }
    if (parts.size() != want_parts || holes != want_holes) {
        ++failures;
        std::cerr << name << ": " << parts.size() << " parts and " << holes << " holes, expected "
                  << want_parts << " and " << want_holes << "\n";
    }
    return failures;
}

// The rows as one column (NULL rows NULL), each polygon's curves of its
// weight, unioned under depth >= 1.
Outcome run_rows(const std::vector<RowInput>& rows, const ru::Options& options = {}) {
    std::vector<double> xy;
    std::vector<uint64_t> offsets{0}, row_curves{0};
    std::vector<int8_t> weights;
    std::vector<uint8_t> states;
    for (const auto& row : rows) {
        states.push_back(row.null ? 0 : (row.polygons.empty() ? 1 : 2));
        for (size_t k = 0; k < row.polygons.size() && !row.null; ++k) {
            const auto& polygon = row.polygons[k];
            for (size_t i = 0; i < polygon.size(); ++i) {
                Ring ring = polygon[i];
                if ((ring_area(ring) > 0) == (i == 0)) std::reverse(ring.begin(), ring.end());
                for (const auto& p : ring) xy.insert(xy.end(), {p.x, p.y});
                offsets.push_back(xy.size() / 2);
                weights.push_back(row.weights.empty() ? 1 : row.weights[k]);
            }
        }
        row_curves.push_back(offsets.size() - 1);
    }
    DeviceArray<double> d_xy(xy);
    DeviceArray<uint64_t> d_offsets(offsets), d_rows(row_curves);
    DeviceArray<int8_t> d_weights(weights);
    DeviceArray<uint8_t> d_states(states);
    return union_under(d_xy.data, xy.size() / 2, d_offsets.data, offsets.size() - 1, d_rows.data,
                       rows.size(), d_states.data, d_weights.data, at_least(1), options);
}

// A g x g lattice of square holes in one square, buffered by `distance`
// (the holes shrink and stay free holes of the one shell).
Outcome buffered_lattice(int g, double distance) {
    Geometry polygon;
    polygon.family = 3;
    polygon.parts.push_back({square(0, 0, 2 * g + 1, 2 * g + 1)});
    for (int i = 0; i < g; ++i)
        for (int j = 0; j < g; ++j)
            polygon.parts[0].push_back(square(2 * i + 1, 2 * j + 1, 2 * i + 2, 2 * j + 2));
    HostColumn host;
    host.add(polygon);
    host.add_null();
    host.add(Geometry{});
    DeviceColumn column(host);
    return buffer_of(column, buffer::Params{distance, 8});
}

int check_outcome(const std::string& name, const Outcome& got,
                  const std::vector<RowInput>& rows) {
    if (got.result.failure != ru::kNone) {
        std::cerr << name << ": engine failure " << got.result.failure << " at row "
                  << got.result.failed_row << "\n";
        return 1;
    }
    int failures = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        const auto& [state, parts] = got.rows.at(r);
        const uint8_t want = rows[r].null ? 0 : (rows[r].parts ? 2 : 1);
        if (state != want) {
            ++failures;
            std::cerr << name << " row " << r << ": state " << int(state) << ", expected "
                      << int(want) << "\n";
        }
        failures += check_row(name + " row " + std::to_string(r), parts, rows[r].parts,
                              rows[r].holes);
    }
    return failures;
}

int oracle() {
    int failures = 0;
    std::vector<RowInput> rows{donuts(12), RowInput{}, lattice(20, 2000), islands(3, 4),
                               touching(), difference(15), RowInput{}};
    rows[1].null = true;
    failures += check_outcome("column", run_rows(rows), rows);
    // The rows alone give the same bits as in the column.
    const auto all = run_rows(rows);
    for (size_t r = 0; r < rows.size(); ++r) {
        const auto alone = run_rows({rows[r]});
        if (row_digest(alone.rows[0].first, alone.rows[0].second) !=
            row_digest(all.rows[r].first, all.rows[r].second)) {
            ++failures;
            std::cerr << "row " << r << " alone differs from the column\n";
        }
    }
    const auto buffered = buffered_lattice(15, 0.1);
    std::vector<RowInput> want(3);
    want[0].parts = 1;
    want[0].holes = 15 * 15;
    want[1].null = true;
    failures += check_outcome("buffered lattice", buffered, want);
    std::printf("hole placement: %d failure(s)\n", failures);
    return failures;
}

// One scaled case, timed: union calls only (a buffer's curves included).
int bench(const std::string& name, int size, int reps, const std::string& dump) {
    std::vector<RowInput> rows;
    if (name == "donuts") rows = {donuts(size)};
    else if (name == "lattice") rows = {lattice(size, 64 * size)};
    else if (name == "islands") rows = {islands(size, 8)};
    else if (name == "difference") rows = {difference(size)};
    else if (name != "buffer") {
        std::cerr << "unknown case " << name << "\n";
        return 2;
    }
    auto once = [&] {
        return name == "buffer" ? buffered_lattice(size, 0.1) : run_rows(rows);
    };
    Outcome got = once();  // warm-up
    std::vector<double> ms;
    for (int rep = 0; rep < reps; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        got = once();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                               start)
                         .count());
    }
    std::sort(ms.begin(), ms.end());
    uint64_t digest = 0;
    size_t holes = 0;
    for (const auto& [state, parts] : got.rows) {
        digest = digest * 1099511628211ull ^ row_digest(state, parts);
        for (const auto& part : parts) holes += part.size() - 1;
    }
    std::printf("%s %d: median %.3f ms, min %.3f, max %.3f; %zu holes, failure %u, digest "
                "%016llx\n",
                name.c_str(), size, ms[ms.size() / 2], ms.front(), ms.back(), holes,
                got.result.failure, static_cast<unsigned long long>(digest));
    if (!dump.empty()) {
        std::ofstream out(dump, std::ios::app);
        out << name << "\t" << size << "\t" << got.result.failure << "\t" << std::hex << digest
            << "\n";
    }
    return 0;
}

}  // namespace

// Usage: cugeo_geometry_cuda_region_union_holes
//        cugeo_geometry_cuda_region_union_holes --bench donuts|lattice|islands|difference|buffer
//            <size> [--reps N] [--dump <file>]
int main(int argc, char** argv) {
    try {
        if (argc > 3 && std::string(argv[1]) == "--bench") {
            int reps = 3;
            std::string dump;
            for (int i = 4; i + 1 < argc; i += 2) {
                const std::string flag = argv[i];
                if (flag == "--reps") reps = std::max(1, std::stoi(argv[i + 1]));
                else if (flag == "--dump") dump = argv[i + 1];
            }
            return bench(argv[2], std::stoi(argv[3]), reps, dump);
        }
        return oracle() ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
