// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the bit-identity of the parallel buffer curve passes
// (src/device/geometry_buffer.h) with their sequential model
// (buffer_curve_model.cuh, a thread per part): every row's state and its
// curves, each one's points and bits, must be equal. Inputs: every oracle
// fixture as a column at distances of both signs, zero and extreme scales
// and several quadrant segment counts (up to 65536); large generated rows (noisy stars,
// zigzag and random-walk lines, closed lines, polygons with many holes,
// multi-part rows, points); rows that need many simplifier rounds (dense
// shallow circles); rows whose curves drop long runs of points (vertices far
// closer than the vertex filter's distance); rings whose curves run without
// anchors over many vertex filter tiles (evenly spaced, jittered, mixed with
// sparse arcs, several per row and per column); coordinates of extreme
// magnitude (the filter without anchors); offset ends and edge vectors
// beyond binary64 (a NaN outer-turn sweep); NaN and infinite coordinates;
// NULL, EMPTY and deselected rows.
// Does not own: agreement with the reference (buffer_curves.cu).

#include "buffer_curve_model.cuh"
#include "generated_rows.hpp"
#include "region_union_harness.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>

namespace {

using namespace union_harness;
using namespace generated_rows;

int compared = 0;
uint64_t compared_points = 0, most_passes = 0;

int agree(const std::string& name, const cugeo_geometry_cuda_cpp_function_source& source,
          const buffer::Params& params) {
    const auto expected = buffer_model::run(source, params);
    const DeviceCurves made(source, params);
    const auto& c = made.curves;
    checked(cudaDeviceSynchronize(), "curves");
    ++compared;
    most_passes = std::max(most_passes, c.simplify_passes);
    const auto offsets = DeviceView<uint64_t>{c.curve_points}.host(c.curves + 1);
    const auto row_curves = DeviceView<uint64_t>{c.row_curves}.host(source.rows + 1);
    const auto xy = DeviceView<double>{c.xy}.host(2 * c.points);
    compared_points += c.points;
    std::string why;
    if (DeviceView<uint8_t>{c.states}.host(source.rows) != expected.states) why = "row states";
    for (uint64_t row = 0; row < source.rows && why.empty(); ++row) {
        std::vector<buffer_model::Curve> got;
        for (uint64_t s = row_curves[row]; s < row_curves[row + 1]; ++s) {
            if (offsets[s + 1] == offsets[s]) continue;
            buffer_model::Curve curve;
            for (uint64_t k = offsets[s]; k < offsets[s + 1]; ++k)
                curve.push_back({xy[2 * k], xy[2 * k + 1]});
            got.push_back(std::move(curve));
        }
        const auto& want = expected.curves[row];
        if (got.size() != want.size()) {
            why = "row " + std::to_string(row) + " curve count " + std::to_string(got.size()) +
                  " vs " + std::to_string(want.size());
            break;
        }
        for (size_t k = 0; k < got.size() && why.empty(); ++k)
            if (got[k].size() != want[k].size())
                why = "row " + std::to_string(row) + " curve " + std::to_string(k) + " points " +
                      std::to_string(got[k].size()) + " vs " + std::to_string(want[k].size());
            else
                for (size_t i = 0; i < got[k].size() && why.empty(); ++i)
                    if (std::memcmp(&got[k][i], &want[k][i], sizeof(P)) != 0) {
                        std::ostringstream at;
                        at.precision(17);
                        at << "row " << row << " curve " << k << " point " << i << " of "
                           << got[k].size() << " (" << got[k][i].x << ' ' << got[k][i].y
                           << " vs " << want[k][i].x << ' ' << want[k][i].y << ") bits";
                        why = at.str();
                    }
    }
    if (why.empty()) return 0;
    std::cerr << name << " (distance " << params.distance << ", quadrant segments "
              << params.quadrant_segments << "): " << why << " differ\n";
    return 1;
}

int column_agrees(const std::string& name, const std::vector<Geometry>& rows,
                  const std::vector<buffer::Params>& params, bool with_null = false) {
    HostColumn host;
    for (size_t i = 0; i < rows.size(); ++i) {
        host.add(rows[i]);
        if (with_null && i == 1) host.add_null();
    }
    if (with_null) host.add(Geometry{3, {}});  // EMPTY
    DeviceColumn column(host);
    int failures = 0;
    for (const auto& p : params) failures += agree(name, region_source_of(column), p);
    return failures;
}

buffer::Params at(double distance, int quadrant_segments = 8) {
    return {distance, quadrant_segments};
}

int fixtures() {
    const std::string root = std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/";
    std::vector<Geometry> rows;
    for (const char* file : {"buffer-oracle.tsv", "buffer-snap-oracle.tsv", "region-union-oracle.tsv"})
        for (const auto& c : read_tsv(root + file))
            rows.push_back(parse_wkb_hex(c.at(c.count("input_wkb") ? "input_wkb" : "a_wkb")));
    return column_agrees("oracle fixtures", rows,
                         {at(0.5), at(-0.25), at(0.0), at(1e-9), at(3.0), at(-1e-3), at(0.5, 1),
                          at(0.2, 3), at(0.7, 30), at(-0.1, 2)},
                         true);
}

Geometry with_holes(int holes, uint64_t seed) {
    Random random{seed};
    Geometry g;
    g.family = 3;
    Ring shell{{0, 0}, {100, 0}, {100, 100}, {0, 100}, {0, 0}};
    std::vector<Ring> polygon{shell};
    for (int i = 0; i < holes; ++i) {
        const double x = 2 + 96 * random.next(), y = 2 + 96 * random.next(),
                     r = random.range(0.05, 1.0);
        Ring hole;
        const int n = 3 + int(random.next() * 40);
        for (int k = n; k > 0; --k) {
            const double t = 2.0 * M_PI * k / n;
            hole.push_back({x + r * std::cos(t), y + r * std::sin(t)});
        }
        hole.push_back(hole.front());
        polygon.push_back(hole);
    }
    g.parts.push_back(polygon);
    return g;
}

// A circle of n vertices with noise far below the simplifier tolerance:
// long runs of shallow concavities, deleted over many passes.
Geometry dense_circle(int n, double noise, uint64_t seed, bool as_line = false) {
    Random random{seed};
    Ring ring;
    for (int i = 0; i < n; ++i) {
        const double t = 2.0 * M_PI * i / n, r = 1.0 + random.range(-noise, noise);
        ring.push_back({r * std::cos(t), r * std::sin(t)});
    }
    if (!as_line) return polygon(ring);
    ring.push_back(ring.front());
    return line(ring);
}

// A circle of n vertices over a half turn and 32 over the other half when
// `mixed`, else n over the whole turn, each moved along the circle by up to
// half `jitter` of its spacing, about (x, 0).
Geometry spaced_circle(int n, double jitter, bool mixed, uint64_t seed, double x = 0) {
    Random random{seed};
    Ring ring;
    const double span = mixed ? M_PI : 2.0 * M_PI;
    for (int i = 0; i < n; ++i) {
        const double t = span * (i + random.range(-jitter, jitter) / 2) / n;
        ring.push_back({x + std::cos(t), std::sin(t)});
    }
    for (int i = 0; mixed && i < 32; ++i) {
        const double t = M_PI * (1.0 + i / 32.0);
        ring.push_back({x + std::cos(t), std::sin(t)});
    }
    return polygon(ring);
}

// A line whose vertices are `step` apart along a wavy path.
Geometry fine_line(int n, double step, uint64_t seed) {
    Random random{seed};
    Ring points{{0, 0}};
    double heading = 0;
    for (int i = 1; i < n; ++i) {
        heading += random.range(-0.3, 0.3);
        points.push_back({points.back().x + step * std::cos(heading),
                          points.back().y + step * std::sin(heading)});
    }
    return line(points);
}

Geometry scaled(Geometry g, double factor) {
    for (auto& part : g.parts)
        for (auto& ring : part)
            for (auto& p : ring) p = {p.x * factor, p.y * factor};
    return g;
}

Geometry multi(std::vector<Geometry> parts, uint8_t family) {
    Geometry g;
    g.family = family;
    for (auto& part : parts)
        for (auto& p : part.parts) g.parts.push_back(p);
    return g;
}

int generated() {
    int failures = 0;
    failures += column_agrees("stars", {star(3000, 1), star(10000, 2)},
                              {at(0.1), at(-0.2), at(0.6, 4)});
    failures += column_agrees("zigzags and walks",
                              {zigzag(1000, 3), walk(5000, 4), zigzag(40, 5)},
                              {at(0.05), at(0.3, 2)});
    failures += column_agrees("closed lines", {dense_circle(400, 0.2, 6, true), line({{0, 0}, {1, 0}, {1, 1}, {0, 0}})},
                              {at(0.05), at(0.5)});
    failures += column_agrees("holes", {with_holes(300, 7), with_holes(20, 8)},
                              {at(0.3), at(-0.3), at(2.0)});
    failures += column_agrees("dense circles",
                              {dense_circle(20000, 1e-7, 9), dense_circle(5000, 1e-5, 10),
                               dense_circle(3000, 1e-4, 11, true)},
                              {at(0.01), at(-0.01), at(0.1, 2)});
    failures += column_agrees("long filter runs",
                              {spaced_circle(1 << 18, 0, false, 23),
                               spaced_circle(1 << 18, 0.9, false, 24),
                               spaced_circle(1 << 17, 0.5, true, 25),
                               multi({spaced_circle(1 << 16, 0, false, 26, 3),
                                      spaced_circle(1 << 16, 0.9, true, 27, 6)},
                                     6)},
                              {at(10.0), at(1.0), at(0.1), at(40.0, 2)});
    failures += column_agrees("fine lines",
                              {fine_line(4000, 1e-10, 12), fine_line(3000, 3e-9, 13),
                               fine_line(2000, 1e-3, 14)},
                              {at(1e-2), at(1e-3, 30)});
    failures += column_agrees("extreme scales",
                              {scaled(star(500, 15), 0x1p-1000), scaled(walk(300, 16), 0x1p-1000)},
                              {at(0.3 * 0x1p-1000), at(-0.1 * 0x1p-1000)});
    failures += column_agrees("huge scales", {scaled(star(500, 17), 0x1p600)},
                              {at(0.3 * 0x1p600), at(0.3 * 0x1p990)});
    const double s = 1e308;
    failures += column_agrees("offset ends beyond binary64",
                              {Geometry{3, {{Ring{{0, 0}, {s, 0}, {s, s / 2}, {0, s}, {0, 0}}}}},
                               Geometry{3, {{Ring{{-s, -s}, {s, -s}, {s, 0}, {-s, s}, {-s, -s}}}}}},
                              {at(1e308), at(-1e308), at(1e150)});
    failures += column_agrees("non-finite coordinates", non_finite_rows(),
                              {at(0.05), at(0.3), at(-0.1), at(0.2, 2)});
    failures += column_agrees(
        "multi-part rows",
        {multi({star(200, 18), with_holes(5, 19), dense_circle(300, 1e-6, 20)}, 6),
         multi({zigzag(100, 21), walk(50, 22), line({{5, 5}})}, 5),
         Geometry{4, {{Ring{{1, 2}}}, {Ring{{3, 4}}}, {Ring{{1, 2}}}}},
         Geometry{1, {{Ring{{-1, -1}}}}}},
        {at(0.25), at(-0.25), at(0.0), at(0.25, 1000), at(-0.25, 20000)});
    // Many rows of very different sizes.
    std::vector<Geometry> mixed;
    for (int i = 0; i < 400; ++i)
        mixed.push_back(i % 97 == 5 ? star(2500, i) : (i % 3 ? star(8 + i % 13, i) : walk(5 + i % 7, i)));
    failures += column_agrees("mixed sizes", mixed, {at(0.4), at(-0.05)}, true);
    return failures;
}

int point_source() {
    const std::vector<double> coordinates{0, 0, 0, 0, 9, 9, 0, 0, 1.5, -2.25, 0, 0, 1e6, 2e6, 0, 0};
    std::vector<uint8_t> states{2, 0, 2, 2}, dimensions(4, 0), selected{1, 1, 0, 1};
    DeviceArray<double> device_coordinates(coordinates);
    DeviceArray<uint8_t> device_states(states), device_dimensions(dimensions),
        device_selected(selected);
    cugeo_geometry_cuda_cpp_function_source source{};
    source.points = {device_coordinates.data, device_states.data, device_dimensions.data, 4, {}};
    source.rows = 4;
    int failures = agree("points", source, at(0.75)) + agree("points", source, at(-1.0)) +
                   agree("points", source, at(0.75, 65536));
    source.selected = device_selected.data;
    return failures + agree("selected points", source, at(0.75, 3));
}

}  // namespace

int main() {
    try {
        const int failures = fixtures() + generated() + point_source();
        std::printf("buffer curves: %d columns, %llu points compared with the model "
                    "(up to %llu simplifier passes)\n",
                    compared, static_cast<unsigned long long>(compared_points),
                    static_cast<unsigned long long>(most_passes));
        if (failures) {
            std::cerr << failures << " difference(s)\n";
            return 1;
        }
        std::printf("buffer curves: identical to the model\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
