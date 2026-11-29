// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The layout rule of cugeo_geometry_cuda_geometry_desc (src/geometry/region_layout.h) that
// upload, fill and the legacy index and point validators apply. A region
// column of NULL, EMPTY and NONEMPTY rows of the families upload accepts, with
// ringless parts, is admitted, also projected to two XY slots per vertex; each
// case breaks one clause of the rule in a copy of it and is refused. A row of
// too many parts or sequences, or a sequence of a wrong vertex count, is
// refused at both strides. A ring whose first and last vertices hold the
// same NaN ordinates is closed, and refused for its non-finite XY alone.
// MultiPoint and MultiLineString rows are admitted for fill only. A Point
// column admits any XY, NaN and infinities included, under every state; a
// region column admits only finite XY. Every verdict is computed on the host
// and in a kernel, and the two agree.
#include "../../src/geometry/region_layout.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace layout = cugeo_geometry_cuda::geometry;

namespace {

void expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
struct Managed {
    using value_type = T;
    Managed() = default;
    template <class U>
    Managed(const Managed<U>&) {}
    T* allocate(std::size_t n) {
        void* p = nullptr;
        check(cudaMallocManaged(&p, n * sizeof(T)));
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) { cudaFree(p); }
    bool operator==(const Managed&) const { return true; }
    bool operator!=(const Managed&) const { return false; }
};
template <class T>
using Vector = std::vector<T, Managed<T>>;

struct Column {
    Vector<double> coordinates;
    Vector<std::uint8_t> states, dimensions, families;
    Vector<std::uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    std::uint64_t stride = 4;
    bool points = false;
};

// Every offset, then every row once the offsets hold, then, when `vertices`,
// every vertex, as the validators read them.
__host__ __device__ bool admitted(const layout::GeometryColumn& g, uint64_t stride, bool points,
                                  uint32_t families, bool vertices) {
    for (uint64_t row = 0; points && row < g.rows; ++row)
        if (!layout::point_row(g.states, g.dimensions, row)) return false;
    if (points) return true;
    const auto count = g.rows > g.parts ? g.rows : g.parts;
    for (uint64_t i = 0; i <= (count > g.rings ? count : g.rings); ++i)
        if (!layout::region_offsets(g, i)) return false;
    for (uint64_t row = 0; row < g.rows; ++row)
        if (!layout::region_row(g, stride, row, families)) return false;
    for (uint64_t vertex = 0; vertices && vertex < g.vertices; ++vertex)
        if (!layout::finite_xy(g.coordinates, stride, vertex)) return false;
    return true;
}

__global__ void verdict(layout::GeometryColumn g, uint64_t stride, bool points, uint32_t families,
                        bool vertices, int* out) {
    *out = admitted(g, stride, points, families, vertices);
}

bool admitted(const Column& c, std::uint32_t families, const std::string& what,
              bool vertices = true) {
    const layout::GeometryColumn g{c.coordinates.data(), c.row_parts.data(), c.part_rings.data(),
                                   c.ring_coordinates.data(), c.states.data(), c.families.data(),
                                   c.dimensions.data(), c.states.size(), c.part_rings.size() - 1,
                                   c.ring_coordinates.size() - 1, c.coordinates.size() / c.stride};
    Vector<int> out(1, -1);
    verdict<<<1, 1>>>(g, c.stride, c.points, families, vertices, out.data());
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    const bool host = admitted(g, c.stride, c.points, families, vertices);
    expect(out[0] == int(host), what + ": host and device verdicts differ");
    return host;
}

using Sequence = std::vector<std::pair<double, double>>;

struct Row {
    std::uint8_t family, state;
    std::vector<std::vector<Sequence>> members;  // a member of no sequence is ringless
};

Column regions(const std::vector<Row>& rows, std::uint64_t stride = 4) {
    Column c;
    c.stride = stride;
    for (const auto& row : rows) {
        c.states.push_back(row.state);
        c.dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
        c.families.push_back(row.family);
        for (const auto& member : row.members) {
            for (const auto& sequence : member) {
                for (auto [x, y] : sequence) {
                    c.coordinates.insert(c.coordinates.end(), {x, y});
                    if (stride == 4) c.coordinates.insert(c.coordinates.end(), {0, 0});
                }
                c.ring_coordinates.push_back(c.coordinates.size() / stride);
            }
            c.part_rings.push_back(c.ring_coordinates.size() - 1);
        }
        c.row_parts.push_back(c.part_rings.size() - 1);
    }
    return c;
}

}  // namespace

int main() {
    try {
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        constexpr double inf = std::numeric_limits<double>::infinity();
        const Sequence square{{0, 0}, {1, 0}, {1, 1}, {0, 0}}, wide{{0, 0}, {2, 0}, {2, 2}, {0, 0}};
        // Vertices: 0 Point, 1-2 LineString, 3-6 Polygon, 7-10 and 11-14 the
        // MultiPolygon's two rings. Parts 3, 5, 6 and 7 are ringless.
        const std::vector<Row> rows{
            {1, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{5, 5}}}}},       {2, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{0, 0}, {1, 1}}}}},
            {3, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{square}}},         {6, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{}, {wide, square}, {}}},
            {3, CUGEO_GEOMETRY_CUDA_NULL, {}},                     {3, CUGEO_GEOMETRY_CUDA_EMPTY, {}},
            {6, CUGEO_GEOMETRY_CUDA_EMPTY, {{}, {}}}};
        const auto base = regions(rows);
        expect(admitted(base, layout::upload_families, "base"), "base refused");
        expect(admitted(regions(rows, 2), layout::upload_families, "two-slot base"), "two-slot base refused");
        auto open = rows;
        open[3].members[1][1].back().second = 0.5;
        expect(!admitted(regions(open, 2), layout::upload_families, "two-slot open ring"), "two-slot open ring admitted");
        const auto multi = regions({{4, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{}, {{{2, 2}}}}}, {5, CUGEO_GEOMETRY_CUDA_EMPTY, {{}}},
                                    {5, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{0, 0}, {1, 1}}}, {}}}});
        expect(admitted(multi, layout::fill_families, "fill of Multi"), "MultiPoint and MultiLineString refused for fill");
        expect(!admitted(multi, layout::upload_families, "upload of Multi"), "MultiPoint and MultiLineString admitted for upload");

        auto nan_closed = base;
        nan_closed.coordinates[4 * 3] = nan_closed.coordinates[4 * 6] = nan;
        expect(admitted(nan_closed, layout::upload_families, "ring closed at NaN X layout", false),
               "a ring closed at a NaN X is open");
        expect(!admitted(nan_closed, layout::upload_families, "ring closed at NaN X"),
               "a ring closed at a NaN X admitted");

        Column points;
        points.points = true;
        points.coordinates = {1, 2, 0, 0, nan, nan, 0, 0, inf, 0, 0, 0,
                              nan, 2, 0, 0, 1, -inf, 0, 0, inf, nan, 0, 0};
        points.states = {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL,
                         CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
        points.dimensions = {CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XYZ, CUGEO_GEOMETRY_CUDA_XYZM, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY};
        expect(admitted(points, 0, "points"), "Point column refused");

        using Edit = std::function<void(Column&)>;
        const std::vector<std::tuple<std::string, const Column*, Edit>> cases{
            // A leading part, ring or vertex no row reaches.
            {"row_parts not starting at 0", &base, [](Column& c) {
                 c.part_rings.insert(c.part_rings.begin(), 0);
                 for (auto& p : c.row_parts) ++p;
             }},
            {"part_rings not starting at 0", &base, [](Column& c) {
                 c.ring_coordinates.insert(c.ring_coordinates.begin(), 0);
                 for (auto& r : c.part_rings) ++r;
             }},
            {"ring_coordinates not starting at 0", &base, [](Column& c) {
                 c.coordinates.insert(c.coordinates.begin(), {9, 9, 0, 0});
                 for (auto& v : c.ring_coordinates) ++v;
             }},
            {"row_parts decreasing", &base, [](Column& c) { c.row_parts[2] = 0; }},
            {"row_parts ending short of parts", &base, [](Column& c) { c.row_parts.back() -= 1; }},
            {"part_rings ending past rings", &base, [](Column& c) { c.part_rings.back() += 1; }},
            {"part_rings decreasing", &base, [](Column& c) { c.part_rings[4] = 2; }},
            {"ring_coordinates ending short", &base, [](Column& c) { c.ring_coordinates.back() -= 1; }},
            {"a row of state 3", &base, [](Column& c) { c.states[0] = 3; }},
            {"a row of dimension 4", &base, [](Column& c) { c.dimensions[1] = 4; }},
            {"a NULL row of family 0", &base, [](Column& c) { c.families[4] = 0; }},
            {"a NULL row of family 7", &base, [](Column& c) { c.families[4] = 7; }},
            {"a NONEMPTY Polygon stated EMPTY", &base, [](Column& c) { c.states[2] = CUGEO_GEOMETRY_CUDA_EMPTY; }},
            {"a Polygon ring open in X", &base, [](Column& c) { c.coordinates[4 * 6] = 0.5; }},
            {"a Polygon ring open in Y", &base, [](Column& c) { c.coordinates[4 * 6 + 1] = 0.5; }},
            {"a MultiPolygon ring open", &base, [](Column& c) { c.coordinates[4 * 14 + 1] = 0.5; }},
            {"a NaN X", &base, [](Column& c) { c.coordinates[4 * 4] = nan; }},
            {"an infinite Y", &base, [](Column& c) { c.coordinates[4 * 9 + 1] = inf; }},
            {"a Point of state 3", &points, [](Column& c) { c.states[2] = 3; }},
            {"a Point of dimension 4", &points, [](Column& c) { c.dimensions[0] = 4; }},
        };
        for (const auto& [what, column, edit] : cases) {
            auto c = *column;
            edit(c);
            expect(!admitted(c, layout::fill_families, what), what + " admitted");
        }
        // The structure row_layout states, each case a row appended to the
        // base, read with four slots per vertex and with the two-slot XY
        // projection legacy index preparation validates.
        const Sequence line{{0, 0}, {1, 1}};
        const std::vector<std::pair<std::string, Row>> structures{
            {"a Point row of two parts", {1, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{5, 5}}}, {{{6, 6}}}}}},
            {"a LineString row of two parts", {2, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{line}, {line}}}},
            {"a Polygon row of two parts", {3, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{square}, {square}}}},
            {"a Point part of two sequences", {1, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{5, 5}}, {{6, 6}}}}}},
            {"a LineString part of two sequences", {2, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{line, line}}}},
            {"a MultiPoint part of two sequences", {4, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{5, 5}}, {{6, 6}}}}}},
            {"a MultiLineString part of two sequences", {5, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{line, line}}}},
            {"a Point of two vertices", {1, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{5, 5}, {6, 6}}}}}},
            {"a MultiPoint member of two vertices", {4, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{5, 5}, {6, 6}}}}}},
            {"a LineString of one vertex", {2, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{0, 0}}}}}},
            {"a MultiLineString member of one vertex", {5, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{0, 0}}}}}},
            {"a closed Polygon ring of three vertices", {3, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{0, 0}, {1, 0}, {0, 0}}}}}},
            {"a closed MultiPolygon ring of three vertices", {6, CUGEO_GEOMETRY_CUDA_NONEMPTY, {{{{0, 0}, {1, 0}, {0, 0}}}}}},
        };
        for (const auto& [what, row] : structures) {
            auto bad = rows;
            bad.push_back(row);
            for (const std::uint64_t stride : {4, 2})
                for (const auto families : {layout::upload_families, layout::fill_families})
                    expect(!admitted(regions(bad, stride), families, what),
                           what + " admitted (" + std::to_string(stride) + " slots)");
        }
        std::cout << "region layout: ok, " << cases.size() + structures.size() + 2
                  << " layouts refused\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "region layout: " << error.what() << '\n';
        return 1;
    }
}
