// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Prepared DWithin over regions of very different sizes: the Point-group BVH
// walk of the dense reduction and the pair cursor
// (fragments/proximity_group.cuh), the per-Point cursor's size-class Morton
// overlay (geometry/proximity_morton.h), which runs when the Point order is
// declined, and the part, edge-block and membership pruning of the refinement
// they share (fragments/proximity_traversal.cuh) must publish exactly the bag
// of the unindexed, unpruned pairs evaluator (cugeo_geometry_cuda_evaluate_dwithin_pairs,
// one sequential proximity::step per pair), at radii that take the Morton
// overlay, the BVH and exact vertex distances, across continuations of the
// smallest work quantum (configured work 1, 64 work units per launch) and
// with more Points than resident lanes.
#include "cugeo/geometry/cuda/api.hpp"
#include "row_ordinal_index.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "case_selection.hpp"
#include "host_allocator.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cuda;

#define EXPECT(value)                                                         \
    do {                                                                      \
        if (!(value))                                                         \
            throw std::runtime_error("line " + std::to_string(__LINE__) +    \
                                     ": " #value);                           \
    } while (0)
#define CUDA(value) EXPECT((value) == cudaSuccess)

namespace {

// <strings.h>, which host_allocator.hpp reaches through <cuda/memory_pool>
// and <cstring>, declares ::index; the using-directive above would make it
// ambiguous with cugeo::geometry::cuda::index.
using index = cugeo::geometry::cuda::index;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
using Pairs = std::vector<std::pair<uint64_t, uint64_t>>;

cugeo_geometry_cuda_context_options options(uint64_t work) {
    auto value = descriptor<cugeo_geometry_cuda_context_options>();
    value.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    value.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    value.owned_device_bytes = 2ull << 30;

    value.host_output_bytes = 256ull << 20;
    value.output_rows = 1ull << 24;
    value.point_tile = 4096;
    value.work_per_launch = work;
    return value;
}

// Hundreds of small and medium star Polygons (some with a hole, some
// two-part), a 30,000-edge star with a hole covering most of the domain, a
// MultiPolygon of 900 small islands spread over the domain, and NULL and
// EMPTY rows. Coordinates are on a 1/256 grid, Points on a 1/512 grid, so
// vertex and edge-midpoint Points are exact Boundary cases.
struct Scene {
    std::vector<double> point_xy, region_xy;
    std::vector<uint8_t> point_states, point_dimensions;
    std::vector<uint8_t> region_states, region_dimensions, region_families;
    std::vector<uint64_t> row_parts{}, part_rings{0}, ring_coordinates{0};
    std::vector<std::array<double, 2>> centers;
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();
    uint64_t rows = 0;

    static double snap(double value, double grid) {
        return std::round(value * grid) / grid;
    }
    void vertex(double x, double y) {
        region_xy.insert(region_xy.end(), {x, y, kNaN, kNaN});
    }
    void close_ring() { ring_coordinates.push_back(region_xy.size() / 4); }
    void close_part() { part_rings.push_back(ring_coordinates.size() - 1); }
    void begin_row(uint8_t state, uint8_t family) {
        row_parts.push_back(part_rings.size() - 1);
        region_states.push_back(state);
        region_families.push_back(family);
        ++rows;
    }
    void star(std::mt19937_64& random, double cx, double cy, double radius,
              uint64_t n, bool reverse) {
        std::uniform_real_distribution<double> unit(0.6, 1.0);
        std::vector<std::pair<double, double>> ring;
        for (uint64_t i = 0; i < n; ++i) {
            const double angle = 2 * 3.141592653589793 * double(i) / double(n);
            const double r = radius * unit(random);
            ring.emplace_back(snap(cx + r * std::cos(angle), 256),
                              snap(cy + r * std::sin(angle), 256));
        }
        if (reverse) std::reverse(ring.begin(), ring.end());
        ring.push_back(ring.front());
        for (const auto& [x, y] : ring) vertex(x, y);
        close_ring();
    }

    // 4097 squares, so the prepared tree has 8192 leaf slots and the root's
    // right subtree holds one square, at (1000, 1000), and 4095 padding
    // leaves. The other 4096 fill a strip at the top left, whose Morton
    // keys lie inside the key range of a wide window around (1000, 1000),
    // so a radius of 900 there fails the overlay's span admission and takes
    // the BVH while matching only the far square.
    static Scene padded(uint64_t point_count, uint64_t seed) {
        Scene scene;
        std::mt19937_64 random(seed);
        const auto square = [&](double x, double y, double side) {
            scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
            for (const auto& [vx, vy] :
                 {std::pair{x, y}, {x + side, y}, {x + side, y + side},
                  {x, y + side}, {x, y}})
                scene.vertex(vx, vy);
            scene.close_ring();
            scene.close_part();
        };
        for (int i = 0; i < 64 * 64; ++i)
            square(double(i % 64), 936.0 + double(i / 64), 0.5);
        square(1000, 1000, 1);
        scene.row_parts.push_back(scene.part_rings.size() - 1);
        scene.region_dimensions.assign(scene.rows, 0);
        std::uniform_real_distribution<double> near(998.0, 1003.0);
        scene.point_xy.assign(point_count * 4, kNaN);
        scene.point_states.assign(point_count, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        scene.point_dimensions.assign(point_count, 0);
        for (uint64_t row = 0; row < point_count; ++row) {
            scene.point_xy[4 * row] = snap(near(random), 512);
            scene.point_xy[4 * row + 1] = snap(near(random), 512);
        }
        scene.describe(seed);
        return scene;
    }

    // Twelve thin quads whose left edge measures exactly 2^40 from the
    // Point (-2^40, 0) in binary64, although each quad's fp32 box starts
    // above x = 2^-12, past nextup(2^40) from the Point. At radius 2^40
    // those rows match only through the finite-bounds guard of
    // proximity_index::rejects (64 ulps of the magnitude), which a group's
    // node reach must keep. One far square [1000, 1001] x [0, 1] does not
    // match. Three duplicate Points share one group.
    static Scene rounding_guard() {
        static constexpr double edges[][4] = {
            {0x1.355d4ad9e491cp-12, -0x1.7dca4fcfdc11dp+13, 0x1.355d4adbc746bp-12, 0x1.7dca4fcfdc11dp+13},
            {0x1.6df5d7a8236bdp-12, -0x1.70130b3630a53p+19, 0x1.6df5d7af64f76p-12, 0x1.70130b3630a53p+19},
            {0x1.1f455440ea945p-12, -0x1.4afcb666fa3fcp+18, 0x1.1f455448e6af5p-12, 0x1.4afcb666fa3fcp+18},
            {0x1.5e7d98cf28fap-12, -0x1.5f28b3551f31ep+17, 0x1.5e7d98d05a95ap-12, 0x1.5f28b3551f31ep+17},
            {0x1.1880989c873e5p-12, -0x1.71e1969e70ddep+20, 0x1.188098a0495cdp-12, 0x1.71e1969e70ddep+20},
            {0x1.40eab04fc496bp-12, -0x1.720bc22dc164ep+15, 0x1.40eab04fce7cp-12, 0x1.720bc22dc164ep+15},
            {0x1.444f10a1548e9p-12, -0x1.4e8b75a720b01p+17, 0x1.444f10a6e39c5p-12, 0x1.4e8b75a720b01p+17},
            {0x1.4327924f5f0acp-12, -0x1.5c8c382d7cad8p+14, 0x1.432792567515cp-12, 0x1.5c8c382d7cad8p+14},
            {0x1.3327ac905f468p-12, -0x1.747bd81d41e16p+16, 0x1.3327ac906dd5dp-12, 0x1.747bd81d41e16p+16},
            {0x1.0f873ef4c38b3p-12, -0x1.5f19f5e70f27cp+14, 0x1.0f873ef4e56a3p-12, 0x1.5f19f5e70f27cp+14},
            {0x1.65573adc55ddbp-12, -0x1.50ddd2ee103acp+13, 0x1.65573ae96a4c6p-12, 0x1.50ddd2ee103acp+13},
            {0x1.779658c224ec1p-12, -0x1.7e6fdc192a297p+13, 0x1.779658c23db46p-12, 0x1.7e6fdc192a297p+13},
        };
        Scene scene;
        for (const auto& [ax, ay, bx, by] : edges) {
            scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
            for (const auto& [vx, vy] : {std::pair{ax, ay}, {ax + 1, ay},
                                         {bx + 1, by}, {bx, by}, {ax, ay}})
                scene.vertex(vx, vy);
            scene.close_ring();
            scene.close_part();
        }
        scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        for (const auto& [vx, vy] : {std::pair{1000.0, 0.0}, {1001.0, 0.0},
                                     {1001.0, 1.0}, {1000.0, 1.0},
                                     {1000.0, 0.0}})
            scene.vertex(vx, vy);
        scene.close_ring();
        scene.close_part();
        scene.row_parts.push_back(scene.part_rings.size() - 1);
        scene.region_dimensions.assign(scene.rows, 0);
        scene.point_xy.assign(3 * 4, kNaN);
        scene.point_states.assign(3, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        scene.point_dimensions.assign(3, 0);
        for (uint64_t row = 0; row < 3; ++row) {
            scene.point_xy[4 * row] = -0x1p40;
            scene.point_xy[4 * row + 1] = 0.0;
        }
        scene.describe(81);
        return scene;
    }

    // Points at `xy`, on the 1/512 grid unless `exact`, then the
    // descriptors.
    void place(const std::vector<std::pair<double, double>>& xy,
               uint64_t seed, bool exact = false) {
        row_parts.push_back(part_rings.size() - 1);
        region_dimensions.assign(rows, 0);
        for (const auto& [x, y] : xy) {
            point_xy.insert(point_xy.end(),
                            {exact ? x : snap(x, 512), exact ? y : snap(y, 512),
                             kNaN, kNaN});
            point_states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
            point_dimensions.push_back(0);
        }
        describe(seed);
    }

    // A 20,000-edge star shell with a 4,000-edge star hole, and a far
    // square. Two clusters of 32 Points, one across the shell's boundary and
    // one across the hole's, include shell and hole vertices and an edge
    // midpoint, so in 32-Point groups (group_rings) several Points walk a
    // ring hundreds of blocks long together.
    static Scene long_ring() {
        Scene scene;
        std::mt19937_64 random(76);
        scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        scene.star(random, 32, 32, 20, 20000, false);
        const auto hole = scene.region_xy.size() / 4;
        scene.star(random, 32, 32, 4, 4000, true);
        scene.close_part();
        scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        for (const auto& [x, y] : {std::pair{60.0, 2.0}, {61.0, 2.0},
                                   {61.0, 3.0}, {60.0, 3.0}, {60.0, 2.0}})
            scene.vertex(x, y);
        scene.close_ring();
        scene.close_part();
        std::vector<std::pair<double, double>> xy;
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        const auto& v = scene.region_xy;
        for (const uint64_t first : {uint64_t(0), uint64_t(hole)}) {
            const double x = v[4 * first], y = v[4 * first + 1];
            const double spread = first ? 1.5 : 8.0;
            for (int i = 0; i < 26; ++i)
                xy.emplace_back(x - spread + 1.25 * spread * unit(random),
                                y - 0.25 + 0.5 * unit(random));
            for (uint64_t k = 0; k < 5; ++k)
                xy.emplace_back(v[4 * (first + k)], v[4 * (first + k) + 1]);
            xy.emplace_back(0.5 * (v[4 * first] + v[4 * first + 4]),
                            0.5 * (v[4 * first + 1] + v[4 * first + 5]));
        }
        scene.place(xy, 76);
        return scene;
    }

    // 64 Points whose lanes select rings of very different lengths in one
    // MultiPolygon: a 12,000-edge star shell with a square hole, a 60-edge
    // and a 3,000-edge star hole; a square part; a 600-edge star part; and a
    // far square row. Lanes sit outside the shell, in and on each hole, in
    // the interior and near the other parts, each place twice (the second
    // 1/64 up and right), so 32-Point groups (group_rings) hold Points bound
    // for different rings.
    static Scene uneven_rings() {
        Scene scene;
        std::mt19937_64 random(77);
        scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 6);
        scene.star(random, 20, 20, 12, 12000, false);
        for (const auto& [x, y] : {std::pair{16.0, 19.5}, {16.0, 20.5},
                                   {17.0, 20.5}, {17.0, 19.5}, {16.0, 19.5}})
            scene.vertex(x, y);
        scene.close_ring();
        scene.star(random, 24, 20, 1.5, 60, true);
        scene.star(random, 20, 24.5, 2, 3000, true);
        scene.close_part();
        for (const auto& [x, y] : {std::pair{40.0, 5.0}, {41.0, 5.0},
                                   {41.0, 6.0}, {40.0, 6.0}, {40.0, 5.0}})
            scene.vertex(x, y);
        scene.close_ring();
        scene.close_part();
        scene.star(random, 45, 20, 3, 600, false);
        scene.close_part();
        scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        for (const auto& [x, y] : {std::pair{60.0, 40.0}, {61.0, 40.0},
                                   {61.0, 41.0}, {60.0, 41.0}, {60.0, 40.0}})
            scene.vertex(x, y);
        scene.close_ring();
        scene.close_part();
        std::vector<std::pair<double, double>> xy = {
            {30.0, 20.0}, {31.0, 19.8}, {32.0, 20.1}, {33.0, 20.4},
            {30.5, 19.6}, {31.5, 20.3}, {16.5, 20.0}, {16.2, 19.7},
            {16.0, 20.0}, {17.0, 20.5}, {16.9, 20.4}, {24.0, 20.0},
            {24.9, 20.3}, {23.2, 19.4}, {22.4, 20.0}, {25.6, 21.0},
            {20.0, 24.5}, {21.0, 24.0}, {19.2, 25.1}, {20.4, 26.6},
            {18.1, 24.5}, {20.0, 22.4}, {20.0, 20.0}, {21.0, 19.0},
            {19.0, 21.0}, {22.0, 22.0}, {45.0, 20.0}, {48.5, 20.0},
            {44.0, 22.9}, {40.5, 5.5},  {41.2, 5.0},  {39.9, 6.1}};
        for (size_t k = 0, n = xy.size(); k < n; ++k)
            xy.emplace_back(xy[k].first + 1.0 / 64, xy[k].second + 1.0 / 64);
        scene.place(xy, 77);
        return scene;
    }

    // A 64 x 64 square whose first edge is its bottom, and a far square. 20
    // Points lie 0.25 below the bottom edge's middle and 20 more 1/512
    // farther, so at radius 0.25 a Point's verdict rests on that one edge's
    // interior and ties at exactly the radius. 32-Point groups (group_rings)
    // visit the square's 4-edge block with more lanes than edges, so its
    // edges are broadcast.
    static Scene broadcast_edge() {
        Scene scene;
        const auto square = [&](double x, double y, double side) {
            scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
            for (const auto& [vx, vy] :
                 {std::pair{x, y}, {x + side, y}, {x + side, y + side},
                  {x, y + side}, {x, y}})
                scene.vertex(vx, vy);
            scene.close_ring();
            scene.close_part();
        };
        square(0, 0, 64);
        square(100, 100, 1);
        std::vector<std::pair<double, double>> xy;
        for (int i = 0; i < 20; ++i) {
            xy.emplace_back(32.0 + (i - 10) / 64.0, -0.25);
            xy.emplace_back(32.0 + (i - 10) / 64.0, -0.25 - 1.0 / 512);
        }
        scene.place(xy, 78);
        return scene;
    }

    // A 40,000-edge circle of radius 20, and a far square. Two Points 0.1 and
    // 0.3 outside the circle at 300 degrees lie past edge 32,768, so the
    // metric's first round of 32 edge superblocks rejects all of them and
    // the next round must start at the very next superblock.
    static Scene superblock_window() {
        Scene scene;
        constexpr double pi = 3.141592653589793;
        scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        for (int i = 0; i <= 40000; ++i) {
            const double angle = 2 * pi * double(i % 40000) / 40000;
            scene.vertex(32 + 20 * std::cos(angle), 32 + 20 * std::sin(angle));
        }
        scene.close_ring();
        scene.close_part();
        scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        for (const auto& [x, y] : {std::pair{60.0, 60.0}, {61.0, 60.0},
                                   {61.0, 61.0}, {60.0, 61.0}, {60.0, 60.0}})
            scene.vertex(x, y);
        scene.close_ring();
        scene.close_part();
        const double c = std::cos(5 * pi / 3), s = std::sin(5 * pi / 3);
        scene.place({{32 + 20.1 * c, 32 + 20.1 * s},
                     {32 + 20.3 * c, 32 + 20.3 * s}},
                    79);
        return scene;
    }

    // A comb whose bottom is 1,500 horizontal teeth 0.75 wide at heights
    // drawn from [20, 24) off the binary32 grid, joined by vertical edges,
    // and a far square. Under 41 teeth, Points kTieRadius below the tooth
    // (the evaluator's distance is the exact difference), one unit in the
    // last place farther and one nearer, so at kTieRadius each tooth's
    // verdicts tie at the radius. kTieRadius is 7/8 of a binary32 unit in
    // the last place past 0.25 at these heights, so a tooth and its Points
    // sit at different offsets on the binary32 grid: rounding the tooth up
    // or the Points down to the nearest binary32 can widen their binary32
    // gap past the radius, which only outward rounding prevents.
    static constexpr double kTieRadius = 0x1.00007p-2;
    static Scene rounding_ties() {
        Scene scene;
        std::mt19937_64 random(80);
        std::uniform_real_distribution<double> height(20.0, 24.0);
        constexpr int teeth = 1500;
        std::vector<double> y(teeth);
        for (auto& value : y) value = height(random);
        const auto x = [](int k) { return 0.1 + 0.75 * k; };
        scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        for (int k = 0; k < teeth; ++k) {
            scene.vertex(x(k), y[k]);
            scene.vertex(x(k + 1), y[k]);
        }
        scene.vertex(x(teeth), 60.0);
        scene.vertex(x(0), 60.0);
        scene.vertex(x(0), y[0]);
        scene.close_ring();
        scene.close_part();
        scene.begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        for (const auto& [vx, vy] : {std::pair{2000.0, 0.0}, {2001.0, 0.0},
                                     {2001.0, 1.0}, {2000.0, 1.0},
                                     {2000.0, 0.0}})
            scene.vertex(vx, vy);
        scene.close_ring();
        scene.close_part();
        std::vector<std::pair<double, double>> xy;
        for (int k = 7; k < teeth; k += 37) {
            const double px = x(k) + 0.375, py = y[k] - kTieRadius;
            xy.emplace_back(px, py);
            xy.emplace_back(px, std::nextafter(py, -INFINITY));
            xy.emplace_back(px, std::nextafter(py, INFINITY));
        }
        scene.place(xy, 80, true);
        return scene;
    }

    Scene() = default;
    Scene(uint64_t point_count, uint64_t seed) {
        std::mt19937_64 random(seed);
        std::uniform_real_distribution<double> place(2.0, 62.0);
        // Small and medium stars.
        for (int i = 0; i < 360; ++i) {
            const bool medium = i % 6 == 0;
            const double cx = place(random), cy = place(random);
            const double radius =
                medium ? 1.0 + double(random() % 4) : 0.1 + 0.05 * (random() % 10);
            const uint64_t n = medium ? 50 + random() % 350 : 8 + random() % 32;
            const bool multi = i % 11 == 5;
            begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, multi ? 6 : 3);
            star(random, cx, cy, radius, n, false);
            if (i % 3 == 0) star(random, cx, cy, 0.4 * radius, n / 2 + 4, true);
            close_part();
            if (multi) {
                star(random, cx + 2.5 * radius, cy, 0.5 * radius, 12, false);
                close_part();
            }
            centers.push_back({cx, cy});
        }
        // One huge ring with a hole.
        begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 3);
        star(random, 32, 32, 28, 30000, false);
        star(random, 40, 30, 5, 2000, true);
        close_part();
        // 900 islands over the whole domain: part-level pruning.
        begin_row(CUGEO_GEOMETRY_CUDA_NONEMPTY, 6);
        for (int i = 0; i < 900; ++i) {
            const double x = 2.0 + 2.0 * double(i % 30);
            const double y = 2.0 + 2.0 * double(i / 30);
            vertex(x, y);
            vertex(x + 0.25, y);
            vertex(x + 0.25, y + 0.25);
            vertex(x, y + 0.25);
            vertex(x, y);
            close_ring();
            close_part();
        }
        begin_row(CUGEO_GEOMETRY_CUDA_NULL, 3);
        begin_row(CUGEO_GEOMETRY_CUDA_EMPTY, 3);
        row_parts.push_back(part_rings.size() - 1);
        region_dimensions.assign(rows, 0);

        const auto vertices = region_xy.size() / 4;
        std::uniform_real_distribution<double> uniform(-3.0, 67.0);
        std::normal_distribution<double> spread(0.0, 0.3);
        point_xy.assign(point_count * 4, kNaN);
        point_states.assign(point_count, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        point_dimensions.assign(point_count, 0);
        for (uint64_t row = 0; row < point_count; ++row) {
            double x = 0, y = 0;
            const auto kind = random() % 16;
            if (kind == 0) {
                point_states[row] = row % 2 ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_EMPTY;
                continue;
            } else if (kind <= 6) {
                x = uniform(random);
                y = uniform(random);
            } else if (kind <= 11) {
                const auto& c = centers[random() % centers.size()];
                x = c[0] + spread(random);
                y = c[1] + spread(random);
            } else {
                // A region vertex, or the midpoint of an edge.
                const auto v = random() % (vertices - 1);
                x = region_xy[4 * v];
                y = region_xy[4 * v + 1];
                if (kind >= 14 && std::isfinite(region_xy[4 * v + 4])) {
                    x = 0.5 * (x + region_xy[4 * v + 4]);
                    y = 0.5 * (y + region_xy[4 * v + 5]);
                }
            }
            point_xy[4 * row] = snap(x, 512);
            point_xy[4 * row + 1] = snap(y, 512);
        }

        describe(seed);
    }

    void describe(uint64_t seed) {
        const auto vertices = region_xy.size() / 4;
        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = point_states.size();
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.coordinate_stride_bytes = 4 * sizeof(double);
        points.states = point_states.data();
        points.states_bytes = point_states.size();
        points.dimensions = point_dimensions.data();
        points.dimensions_bytes = point_dimensions.size();
        points.identity = {seed + 51, 902, seed + 51, 902,
                           CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};

        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = rows;
        regions.parts = part_rings.size() - 1;
        regions.rings = ring_coordinates.size() - 1;
        regions.vertices = vertices;
        regions.coordinates = region_xy.data();
        regions.coordinates_bytes = region_xy.size() * sizeof(double);
        regions.coordinate_stride_bytes = 4 * sizeof(double);
        regions.states = region_states.data();
        regions.states_bytes = region_states.size();
        regions.dimensions = region_dimensions.data();
        regions.dimensions_bytes = region_dimensions.size();
        regions.families = region_families.data();
        regions.families_bytes = region_families.size();
        regions.row_parts = row_parts.data();
        regions.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
        regions.part_rings = part_rings.data();
        regions.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
        regions.ring_coordinates = ring_coordinates.data();
        regions.ring_coordinates_bytes =
            ring_coordinates.size() * sizeof(uint64_t);
        regions.identity = {seed + 57, 912, seed + 57, 912,
                            CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    }

};

cugeo_geometry_cuda_radius_desc scalar_radius(double value) {
    auto radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    radius.scalar_validity = 1;
    radius.scalar_value = value;
    radius.count = 1;
    return radius;
}

// Independent oracle: the unindexed pairs evaluator over every (Point of
// [first, first + count), region row) pair.
Pairs oracle_pairs(const context& owner, const geometry& points,
                   const geometry& regions, uint64_t region_rows,
                   uint64_t first, uint64_t count, double radius) {
    // Whole region rows per call, up to about 4M pairs: the evaluator is
    // unchanged, only the number of host round trips drops.
    const uint64_t rows_per_call =
        std::max<uint64_t>(1, (uint64_t(1) << 22) / std::max<uint64_t>(count, 1));
    Pairs out;
    std::vector<uint64_t> left, right;
    std::vector<uint8_t> values, validity;
    for (uint64_t begin = 0; begin < region_rows; begin += rows_per_call) {
        const uint64_t end = std::min(region_rows, begin + rows_per_call);
        const uint64_t pairs = (end - begin) * count;
        left.resize(pairs);
        right.resize(pairs);
        values.resize(pairs);
        validity.resize(pairs);
        for (uint64_t row = begin; row < end; ++row)
            for (uint64_t i = 0; i < count; ++i) {
                left[(row - begin) * count + i] = first + i;
                right[(row - begin) * count + i] = row;
            }
        auto request = descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();
        request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
        request.pair_count = pairs;
        request.left_indices = left.data();
        request.right_indices = right.data();
        request.left_indices_bytes = request.right_indices_bytes = pairs * 8;
        request.radius = scalar_radius(radius);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_evaluate_dwithin_pairs(owner.get(), points.get(),
                                           regions.get(), &request, &raw,
                                           nullptr, &d),
              d);
        result owned(raw);
        check(cugeo_geometry_cuda_result_copy_booleans_host(owned.get(), values.data(),
                                              validity.data(), pairs, &d),
              d);
        for (uint64_t k = 0; k < pairs; ++k)
            if (validity[k] && values[k]) out.emplace_back(left[k], right[k]);
    }
    std::sort(out.begin(), out.end());
    return out;
}

cugeo_geometry_cuda_prepared_request prepared_request(const index& prepared, uint64_t first,
                                        uint64_t count, double radius) {
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto metadata = descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(prepared.get(), &metadata, &d), d);
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    request.left_offset = first;
    request.left_count = count;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
    request.radius = scalar_radius(radius);
    return request;
}

Pairs cursor_pairs(const context& owner, const geometry& points,
                   const index& prepared, cugeo_geometry_cuda_prepared_request request,
                   cugeo_geometry_cuda_pair_cursor_telemetry* branch_telemetry = nullptr,
                   uint64_t page = 1 << 16) {
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    auto cursor = create_cursor(owner, points, prepared, request);
    if (branch_telemetry) *branch_telemetry = telemetry(cursor);
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    Pairs pairs;
    uint64_t matched = 0;
    do {
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_pair_cursor_next(cursor.get(), page, &raw, &stats, &d), d);
        result batch(raw);
        matched += stats.matched_pairs;
        const auto length = info(batch).length;
        std::vector<uint64_t> left(length), right(length);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(), left.data(),
                                           right.data(), length, &d),
              d);
        for (uint64_t row = 0; row < length; ++row)
            pairs.emplace_back(left[row], right[row]);
    } while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
    // A match is counted when it is decided, not when its pair is published,
    // so a pair held over a full page is counted once.
    EXPECT(matched == pairs.size());
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

std::vector<uint64_t> reduced_counts(
    const context& owner, const geometry& points, const index& prepared,
    const cugeo_geometry_cuda_prepared_request& spatial,
    const cugeo_geometry_cuda_geometry_identity& identity, uint64_t region_rows,
    cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry) {
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto count = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    auto request = descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    request.spatial = spatial;
    request.expected_point_identity = identity;
    request.accumulators = &count;
    request.accumulator_count = 1;
    request.accumulators_bytes = sizeof(count);
    // Owned so that a refused reduction, which throws, destroys it too.
    cudaStream_t stream{};
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> producer(
        stream, cudaStreamDestroy);
    request.producer_stream = reinterpret_cast<CUstream>(producer.get());
    check(cugeo_geometry_cuda_context_cuda_identity(owner.get(), &request.cuda_context,
                                      &request.device_ordinal, &d),
          d);
    *telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    cugeo_geometry_cuda_result* raw = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &request, &raw,
              telemetry, nullptr, &d),
          d);
    result output(raw);
    std::vector<uint64_t> rows(region_rows), valid(region_rows);
    std::vector<int64_t> values(region_rows);
    std::vector<uint8_t> validity(region_rows);
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              output.get(), rows.data(), values.data(), valid.data(),
              validity.data(), 1, region_rows, &d),
          d);
    return valid;
}

// Radii: zero (inside or on the boundary only), a fraction of the grid, a
// quarter unit (exact vertex distances on the grids exist), one unit, and a
// radius covering the domain (the Morton span exceeds admission: BVH).
// `declined` also runs the whole-domain cursor under a host device allocator
// that refuses every request past its budget with CAPACITY: with room for the
// group lanes but not the optional Point order, the cursor runs one Point per
// lane, and at the smallest budget under which it completes it returns the
// same pairs.
void differential(uint64_t point_count, uint64_t seed,
                  std::initializer_list<uint64_t> works,
                  std::initializer_list<double> radii, bool subranges,
                  bool declined = false) {
    Scene scene(point_count, seed);
    // The oracle runs in its own wide-quantum context, one per radius and
    // range: its launches do not depend on the cursor options under test.
    std::map<std::pair<double, uint64_t>, Pairs> oracle;
    auto oracle_owner = create_context(options(8192));
    auto oracle_points = upload(oracle_owner, scene.points);
    auto oracle_regions = upload(oracle_owner, scene.regions);
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    for (const auto work : works) {
        auto local_options = options(work);
        if (declined) local_options.device_allocator = &callbacks;
        auto owner = create_context(local_options);
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto identity = info(owner, points).identity;
        const auto index_bytes = [&] {
            auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
            auto metadata = descriptor<cugeo_geometry_cuda_index_info>();
            check(cugeo_geometry_cuda_index_get_info(prepared.get(), &metadata, &d), d);
            return metadata.retained_device_bytes;
        };
        // The Morton overlay is built by the first cursor that runs per-Point
        // lanes over proximity flags; a cursor that walks Point groups never
        // builds it (contracts/proximity-morton-range.md).
        bool morton_built = false;
        if (declined) {
            // A cursor that cannot walk Point groups (radius FLT_MAX on an
            // index without proximity flags) admits per-Point lanes only: one
            // 80-byte state per Point of a 256-Point domain, its control
            // words and a Point order smaller than the lane state. Group lanes,
            // 32 per Point, would exceed the 4096-lane tile and admit at
            // least 8192 lanes of 56 bytes each.
            constexpr uint64_t domain = 256;
            const uint64_t before = allocator.live;
            auto request =
                prepared_request(prepared, 0, domain, double(FLT_MAX));
            request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
            auto cursor = create_cursor(owner, points, prepared, request);
            const uint64_t held = allocator.live - before;
            std::cout << "size classes: per-Point cursor state " << held
                      << " bytes\n";
            EXPECT(held >= domain * 80 && held < 4 * domain * 80);
        }
        for (const double radius : radii) {
            std::vector<std::array<uint64_t, 2>> ranges = {{0, point_count}};
            if (subranges)
                ranges.push_back({point_count / 3, point_count / 2});
            for (const auto& range : ranges) {
                const std::pair<double, uint64_t> key{radius, range[0]};
                if (!oracle.count(key))
                    oracle[key] = oracle_pairs(oracle_owner, oracle_points,
                                               oracle_regions, scene.rows,
                                               range[0], range[1], radius);
                const auto& expected = oracle[key];
                const auto spatial =
                    prepared_request(prepared, range[0], range[1], radius);
                std::vector<uint64_t> per_region(scene.rows);
                for (const auto& pair : expected) ++per_region[pair.second];
                cugeo_geometry_cuda_point_region_reduction_telemetry telemetry{};
                EXPECT(reduced_counts(owner, points, prepared, spatial,
                                      identity, scene.rows,
                                      &telemetry) == per_region);
                EXPECT(telemetry.branch ==
                       CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
                // With the Point order, the cursor walks Point groups
                // (api.h, cugeo_geometry_cuda_point_region_branch).
                cugeo_geometry_cuda_pair_cursor_telemetry cursor_telemetry{};
                const auto groups_index_bytes = index_bytes();
                EXPECT(cursor_pairs(owner, points, prepared, spatial,
                                    &cursor_telemetry) == expected);
                EXPECT(cursor_telemetry.point_order_pages == 1 &&
                       cursor_telemetry.branch ==
                           CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
                if (!morton_built) EXPECT(index_bytes() == groups_index_bytes);
                if (declined && range[0] == 0) {
                    auto emit = spatial;
                    emit.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
                    // The group cursor's largest allocation is its lane
                    // state, 32 lanes per Point.
                    allocator.largest = 0;
                    {
                        auto cursor =
                            create_cursor(owner, points, prepared, emit);
                        EXPECT(cugeo::geometry::cuda::telemetry(cursor).branch ==
                               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
                    }
                    const uint64_t group_lanes = allocator.largest;
                    EXPECT(group_lanes >= 4 * range[1] * 80);
                    // With room for the group lanes and the control words but
                    // not the Point order, the cursor declines the order,
                    // releases the group lanes and runs per-Point lanes,
                    // building the Morton overlay the index lacks.
                    const auto per_point = [&](uint64_t room) {
                        allocator.budget = allocator.live + group_lanes + room;
                        auto cursor =
                            create_cursor(owner, points, prepared, emit);
                        return cugeo::geometry::cuda::telemetry(cursor)
                                   .point_order_declines == 1;
                    };
                    uint64_t room = 256;
                    while (room <= 8192 && !per_point(room)) room += 256;
                    EXPECT(room <= 8192);
                    if (!morton_built)
                        EXPECT(index_bytes() >=
                               groups_index_bytes + 32 * scene.rows);
                    morton_built = true;
                    // It holds one 80-byte per-Point state per Point and its
                    // control words.
                    {
                        const uint64_t before = allocator.live;
                        const auto index_before = index_bytes();
                        allocator.budget = before + group_lanes + room;
                        auto cursor =
                            create_cursor(owner, points, prepared, emit);
                        const uint64_t held = allocator.live - before;
                        std::cout << "size classes: declined group cursor "
                                     "state "
                                  << held << " bytes\n";
                        EXPECT(index_bytes() == index_before &&
                               cugeo::geometry::cuda::telemetry(cursor)
                                       .point_order_declines == 1);
                        EXPECT(held >= range[1] * 80 &&
                               held < 2 * range[1] * 80);
                    }
                    // Small pages, so full pages leave matches pending. The
                    // index retains the overlay; the branch reports that it
                    // is available (contracts/proximity-morton-range.md), not
                    // that a Point traversed it: each Point may still take
                    // the BVH.
                    const uint64_t page = 3;
                    EXPECT(cursor_pairs(owner, points, prepared, spatial,
                                        &cursor_telemetry, page) == expected);
                    EXPECT(cursor_telemetry.point_order_declines == 1 &&
                           cursor_telemetry.branch ==
                               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_MORTON_RANGE);
                    allocator.budget = UINT64_MAX;
                    // The smallest budget under which the cursor completes
                    // returns the same pairs on whichever traversal fits.
                    const auto completes = [&] {
                        try {
                            cursor_pairs(owner, points, prepared, spatial,
                                         nullptr, page);
                            return true;
                        } catch (const error& failure) {
                            EXPECT(failure.status() == CUGEO_GEOMETRY_CUDA_CAPACITY);
                            return false;
                        }
                    };
                    uint64_t refused = allocator.live, admitted = allocator.peak;
                    allocator.budget = refused;
                    EXPECT(!completes());
                    while (admitted - refused > 256) {
                        allocator.budget =
                            refused + std::max<uint64_t>(
                                          256, (admitted - refused) / 512 * 256);
                        (completes() ? admitted : refused) = allocator.budget;
                    }
                    allocator.budget = admitted;
                    EXPECT(cursor_pairs(owner, points, prepared, spatial,
                                        nullptr, page) == expected);
                    allocator.budget = UINT64_MAX;
                }
                std::cout << "size classes: points " << range[1]
                          << " work " << work << " radius " << radius
                          << ": " << expected.size() << " pairs\n";
            }
        }
    }
}

// Padding subtrees of the prepared BVH hold no row. A Point inside the
// right-spine boxes walks past them; pairs and reduced counts at the smallest
// work quantum (configured work 1, 64 work units per launch) must match the
// unindexed oracle.
struct PaddedTreeRun {
    Pairs pairs;
    std::vector<uint64_t> reduced;
    uint64_t launches = 0;
};

std::vector<PaddedTreeRun> padded_tree_runs(bool with_oracle,
                                            std::vector<Pairs>* oracle) {
    auto scene = Scene::padded(600, 75);
    auto owner = create_context(options(1));
    auto points = upload(owner, scene.points);
    auto regions = upload(owner, scene.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    // The oracle runs in its own wide-quantum context.
    auto oracle_owner = create_context(options(8192));
    auto oracle_points = upload(oracle_owner, scene.points);
    auto oracle_regions = upload(oracle_owner, scene.regions);
    std::vector<PaddedTreeRun> runs;
    for (const double radius : {0.25, 900.0}) {
        const auto spatial = prepared_request(prepared, 0, 600, radius);
        auto request = spatial;
        request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
        auto cursor = create_cursor(owner, points, prepared, request);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        PaddedTreeRun run;
        do {
            auto batch = next(cursor, 1 << 16);
            const auto length = info(batch).length;
            std::vector<uint64_t> left(length), right(length);
            check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(), left.data(),
                                               right.data(), length, &d),
                  d);
            for (uint64_t row = 0; row < length; ++row)
                run.pairs.emplace_back(left[row], right[row]);
        } while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
        std::sort(run.pairs.begin(), run.pairs.end());
        run.launches = telemetry(cursor).cursor_launches;
        cugeo_geometry_cuda_point_region_reduction_telemetry reduction{};
        run.reduced = reduced_counts(owner, points, prepared, spatial,
                                     info(owner, points).identity, scene.rows,
                                     &reduction);
        std::cout << "padded tree: radius " << radius << ": "
                  << run.pairs.size() << " pairs, " << run.launches
                  << " cursor launches\n";
        if (with_oracle)
            oracle->push_back(oracle_pairs(oracle_owner, oracle_points,
                                           oracle_regions, scene.rows, 0, 600,
                                           radius));
        runs.push_back(std::move(run));
    }
    return runs;
}

void padded_tree() {
    std::vector<Pairs> oracle;
    const auto runs = padded_tree_runs(true, &oracle);
    for (size_t k = 0; k < runs.size(); ++k) {
        EXPECT(runs[k].pairs == oracle[k]);
        std::vector<uint64_t> per_region(runs[k].reduced.size());
        for (const auto& pair : oracle[k]) ++per_region[pair.second];
        EXPECT(runs[k].reduced == per_region);
    }
}

// The first cursor on a cold index builds the proximity flags. With room for
// its control words (two 256-byte slots), per-Point lanes of the configured
// tile and all but one granule of the flags, it builds the flags, withdraws
// them when the lanes do not fit beside them and runs per-Point lanes rather
// than refusing the query (contracts/query-fragments.md); the index is left
// as it was.
void cold_index_budget() {
    constexpr uint64_t point_count = 6000;
    auto scene = Scene::padded(point_count, 73);
    cugeo::geometry::cuda::test::HostAllocator allocator;
    const auto callbacks = allocator.callbacks();
    auto local_options = options(8192);
    local_options.device_allocator = &callbacks;
    auto owner = create_context(local_options);
    auto points = upload(owner, scene.points);
    auto regions = upload(owner, scene.regions);
    auto prepared = row_ordinal_index::prepare(owner, regions);
    const auto index_bytes = [&] {
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto metadata = descriptor<cugeo_geometry_cuda_index_info>();
        check(cugeo_geometry_cuda_index_get_info(prepared.get(), &metadata, &d), d);
        return metadata.retained_device_bytes;
    };
    auto oracle_owner = create_context(options(8192));
    const auto expected =
        oracle_pairs(oracle_owner, upload(oracle_owner, scene.points),
                     upload(oracle_owner, scene.regions), scene.rows, 0,
                     point_count, 0.0);
    auto request = prepared_request(prepared, 0, point_count, 0.0);
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    uint64_t flags = 0;
    {
        // Same allocation granularity as the budgeted context.
        cugeo::geometry::cuda::test::HostAllocator probe_allocator;
        const auto probe_callbacks = probe_allocator.callbacks();
        auto probe_options = options(8192);
        probe_options.device_allocator = &probe_callbacks;
        auto probe = create_context(probe_options);
        auto warm = row_ordinal_index::prepare(probe, upload(probe, scene.regions));
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto metadata = descriptor<cugeo_geometry_cuda_index_info>();
        check(cugeo_geometry_cuda_index_get_info(warm.get(), &metadata, &d), d);
        flags = metadata.retained_device_bytes;
        auto warm_request = prepared_request(warm, 0, point_count, 0.0);
        warm_request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
        auto warm_points = upload(probe, scene.points);
        create_cursor(probe, warm_points, warm, warm_request);
        check(cugeo_geometry_cuda_index_get_info(warm.get(), &metadata, &d), d);
        flags = metadata.retained_device_bytes - flags;
    }
    std::cout << "cold index budget: flags " << flags << " bytes\n";
    EXPECT(flags > 256);
    const auto index_before = index_bytes();
    const uint64_t before = allocator.live;
    const uint64_t mandatory = 2 * 256 + local_options.point_tile * 80;
    allocator.budget = before + mandatory + flags - 256;
    allocator.peak = before;
    auto cursor = create_cursor(owner, points, prepared, request);
    EXPECT(allocator.peak - before >= flags &&
           allocator.live - before == mandatory &&
           index_bytes() == index_before);
    EXPECT(telemetry(cursor).branch ==
           CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC);
    // Pages need room of their own.
    allocator.budget = UINT64_MAX;
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    Pairs pairs;
    do {
        auto batch = next(cursor, 1 << 16);
        const auto length = info(batch).length;
        std::vector<uint64_t> left(length), right(length);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(), left.data(),
                                           right.data(), length, &d),
              d);
        for (uint64_t row = 0; row < length; ++row)
            pairs.emplace_back(left[row], right[row]);
    } while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
    std::sort(pairs.begin(), pairs.end());
    std::cout << "cold index budget: " << pairs.size() << " pairs\n";
    EXPECT(pairs == expected);
    cursor.reset();
    EXPECT(allocator.live == before && index_bytes() == index_before);
}

// Performance check, not a result check: at the smallest work quantum (64
// units per launch) the cursor's launch count follows its longest lane's
// work, which the 8190 padding
// nodes would dominate if a lane walked them (131 launches at radius 900
// without the skip, 3 with it).
void padded_tree_launches() {
    for (const auto& run : padded_tree_runs(false, nullptr))
        EXPECT(run.launches < 40);
}

// Runs `call` under the smallest budget, to 256 bytes above the bytes held
// on entry, under which it returns true, searching below the peak of one
// unbudgeted call; a CAPACITY refusal counts as false.
template <class Call>
void smallest_budget(cugeo::geometry::cuda::test::HostAllocator& allocator, Call call) {
    const uint64_t held = allocator.live;
    allocator.budget = UINT64_MAX;
    allocator.peak = held;
    EXPECT(call());
    const auto under = [&](uint64_t room) {
        allocator.budget = held + room;
        try {
            return call();
        } catch (const error& failure) {
            EXPECT(failure.status() == CUGEO_GEOMETRY_CUDA_CAPACITY);
            return false;
        }
    };
    uint64_t refused = 0, admitted = (allocator.peak - held + 255) / 256 * 256;
    while (admitted - refused > 256) {
        const uint64_t room = (refused + admitted) / 2 / 256 * 256;
        (under(room) ? admitted : refused) = room;
    }
    EXPECT(under(admitted));
    allocator.budget = UINT64_MAX;
}

// The dense reduction and the pair cursor over `scene`, at the smallest
// quantum (configured work 1, which both raise to 64 work units) and the
// widest (8192), against the unindexed oracle at each radius. Each radius
// must match some pairs and miss others, so the scene splits its lanes.
// Default contexts admit 32 lanes per Point, so small scenes run one
// Point per group with the warp's lanes on its edges. With `grouped` (more
// than 32 Points), each also runs on a 32-lane tile under the smallest
// device budget that still orders the Points: the optional wide lane state
// is refused, and one warp walks groups of up to 32 Points.
void group_rings(Scene scene, const std::vector<double>& radii,
                 bool grouped = true) {
    const uint64_t point_count = scene.point_states.size();
    auto oracle_owner = create_context(options(8192));
    auto oracle_points = upload(oracle_owner, scene.points);
    auto oracle_regions = upload(oracle_owner, scene.regions);
    for (const double radius : radii) {
        const auto expected =
            oracle_pairs(oracle_owner, oracle_points, oracle_regions,
                         scene.rows, 0, point_count, radius);
        EXPECT(!expected.empty() &&
               expected.size() < point_count * scene.rows);
        std::vector<uint64_t> per_region(scene.rows);
        for (const auto& pair : expected) ++per_region[pair.second];
        for (const uint64_t work : {uint64_t(1), uint64_t(8192)}) {
            auto owner = create_context(options(work));
            auto points = upload(owner, scene.points);
            auto regions = upload(owner, scene.regions);
            auto prepared = row_ordinal_index::prepare(owner, regions);
            const auto spatial =
                prepared_request(prepared, 0, point_count, radius);
            cugeo_geometry_cuda_point_region_reduction_telemetry telemetry{};
            EXPECT(reduced_counts(owner, points, prepared, spatial,
                                  info(owner, points).identity, scene.rows,
                                  &telemetry) == per_region);
            EXPECT(telemetry.branch ==
                   CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
            EXPECT(cursor_pairs(owner, points, prepared, spatial) ==
                   expected);
            if (!grouped) continue;
            EXPECT(point_count > 32);
            cugeo::geometry::cuda::test::HostAllocator allocator;
            const auto callbacks = allocator.callbacks();
            auto narrow = options(work);
            narrow.point_tile = 32;
            narrow.device_allocator = &callbacks;
            auto local = create_context(narrow);
            auto local_points = upload(local, scene.points);
            auto local_prepared =
                row_ordinal_index::prepare(local, upload(local, scene.regions));
            const auto local_spatial =
                prepared_request(local_prepared, 0, point_count, radius);
            const auto identity = info(local, local_points).identity;
            cugeo_geometry_cuda_point_region_reduction_telemetry reduction{};
            EXPECT(reduced_counts(local, local_points, local_prepared,
                                  local_spatial, identity, scene.rows,
                                  &reduction) == per_region);
            EXPECT(reduction.adaptive_state_logical_bytes > 0);
            smallest_budget(allocator, [&] {
                reduction = {};
                const auto counts =
                    reduced_counts(local, local_points, local_prepared,
                                   local_spatial, identity, scene.rows,
                                   &reduction);
                EXPECT(counts == per_region);
                return reduction.point_order_pages == 1;
            });
            EXPECT(reduction.adaptive_state_logical_bytes == 0 &&
                   reduction.admitted_point_tile_rows == 32 &&
                   reduction.branch ==
                       CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
            auto emit = local_spatial;
            emit.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
            const auto lane_bytes = [&] {
                const uint64_t before = allocator.live;
                auto cursor =
                    create_cursor(local, local_points, local_prepared, emit);
                return allocator.live - before;
            };
            const uint64_t wide = lane_bytes();
            cugeo_geometry_cuda_pair_cursor_telemetry cursor{};
            uint64_t held = 0;
            smallest_budget(allocator, [&] {
                held = lane_bytes();
                const auto pairs = cursor_pairs(local, local_points,
                                                local_prepared, local_spatial,
                                                &cursor, 64);
                EXPECT(pairs == expected);
                return cursor.point_order_pages == 1;
            });
            EXPECT(held < wide &&
                   cursor.branch ==
                       CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
        }
        std::cout << "group rings: radius " << radius << ": "
                  << expected.size() << " pairs\n";
    }
}

// The dense reduction and the pair cursor at the rounding-guard scene, at
// configured work 1 (64 work units) and 8192, against the unindexed oracle.
// The oracle must match every thin quad, which only the guard admits.
void rounding_guard() {
    auto scene = Scene::rounding_guard();
    auto oracle_owner = create_context(options(8192));
    auto oracle_points = upload(oracle_owner, scene.points);
    auto oracle_regions = upload(oracle_owner, scene.regions);
    const double radius = 0x1p40;
    const auto expected = oracle_pairs(oracle_owner, oracle_points,
                                       oracle_regions, scene.rows, 0, 3,
                                       radius);
    std::vector<uint64_t> per_region(scene.rows);
    for (const auto& pair : expected) ++per_region[pair.second];
    for (uint64_t row = 0; row + 1 < scene.rows; ++row)
        EXPECT(per_region[row] == 3);
    EXPECT(per_region[scene.rows - 1] == 0);
    for (const uint64_t work : {uint64_t(1), uint64_t(8192)}) {
        auto owner = create_context(options(work));
        auto points = upload(owner, scene.points);
        auto regions = upload(owner, scene.regions);
        auto prepared = row_ordinal_index::prepare(owner, regions);
        const auto spatial = prepared_request(prepared, 0, 3, radius);
        cugeo_geometry_cuda_point_region_reduction_telemetry telemetry{};
        EXPECT(reduced_counts(owner, points, prepared, spatial,
                              info(owner, points).identity, scene.rows,
                              &telemetry) == per_region);
        // The group walk ran (branch: contracts/prepared-point-region-
        // reduction.md, "Telemetry and checks").
        EXPECT(telemetry.branch ==
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);
        EXPECT(cursor_pairs(owner, points, prepared, spatial) == expected);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int device = 0, multiprocessors = 0, threads = 0;
        CUDA(cudaGetDevice(&device));
        CUDA(cudaDeviceGetAttribute(&multiprocessors,
                                    cudaDevAttrMultiProcessorCount, device));
        CUDA(cudaDeviceGetAttribute(
            &threads, cudaDevAttrMaxThreadsPerMultiProcessor, device));
        const auto resident = uint64_t(multiprocessors) * uint64_t(threads);
        // --sanitizer, first: the ring cases' representative radius only, for
        // the compute-sanitizer entries.
        const bool sanitizer =
            argc > 1 && std::string(argv[1]) == "--sanitizer";
        if (sanitizer) {
            argv[1] = argv[0];
            ++argv;
            --argc;
        }
        const auto ring_radii = [&](std::initializer_list<double> all) {
            return sanitizer ? std::vector<double>{0.25}
                             : std::vector<double>(all);
        };
        const cugeo::geometry::cuda::test::Case cases[] = {
            // The smallest work quantum (configured work 1, 64 units per
            // launch) and the widest, every radius. The smallest-quantum
            // radii are a case each, run side by side: each
            // (radius, range) takes about as long whatever its pair count.
            {"radii_one_step_zero",
             [] { differential(6000, 71, {1}, {0.0}, true); }},
            {"radii_one_step_grid",
             [] { differential(6000, 71, {1}, {1.0 / 128}, true); }},
            {"radii_one_step_quarter",
             [] { differential(6000, 71, {1}, {0.25}, true); }},
            {"radii_one_step_unit",
             [] { differential(6000, 71, {1}, {1.0}, true); }},
            {"radii_one_step_domain",
             [] { differential(6000, 71, {1}, {80.0}, true); }},
            {"radii_wide",
             [] {
                 differential(6000, 71, {8192},
                              {0.0, 1.0 / 128, 0.25, 1.0, 80.0}, true);
             }},
            // More Points than resident lanes: lanes claim several Points
            // and restart the class-range enumeration each time.
            {"lanes_below_points",
             [&] {
                 differential(resident + 777, 72, {8192}, {1.0 / 128, 0.25},
                              false);
             }},
            {"padded_tree", padded_tree},
            {"padded_tree_launches", padded_tree_launches},
            {"rounding_guard", rounding_guard},
            // Point groups walk rings far longer than the warp; one group's
            // lanes select rings of very different lengths; broadcast edges
            // decide a group's distances; the metric skips a whole round of
            // edge superblocks.
            {"long_ring",
             [&] {
                 group_rings(Scene::long_ring(),
                             ring_radii({0.0, 1.0 / 128, 0.25}));
             }},
            {"uneven_rings",
             [&] {
                 group_rings(Scene::uneven_rings(),
                             ring_radii({0.0, 1.0 / 128, 0.25, 1.5}));
             }},
            {"narrow_broadcast_edge",
             [] { group_rings(Scene::broadcast_edge(), {0.25}); }},
            {"superblock_window",
             [] { group_rings(Scene::superblock_window(), {0.25}, false); }},
            // Ties at the radius beside binary32 bounds that round both
            // ways, for the binary32 block and edge tests.
            {"rounding_ties",
             [] {
                 group_rings(Scene::rounding_ties(), {Scene::kTieRadius});
             }},
            {"cold_index_budget", cold_index_budget},
            // Small cases, also run under compute-sanitizer: the smallest
            // work quantum, and the widest for the slower tools.
            // Both also run the cursor with the Point order declined.
            {"small",
             [] { differential(700, 73, {1}, {0.0, 0.25}, true, true); }},
            {"small_wide",
             [] { differential(300, 74, {8192}, {0.0, 0.25}, true, true); }},
        };
        cugeo::geometry::cuda::test::run_selected_cases(argc, argv, cases);
        std::cout << "proximity size classes: ok\n";
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "proximity size classes: " << failure.what() << '\n';
        return 1;
    }
}
