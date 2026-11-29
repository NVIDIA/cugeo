// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the no-lost-candidate guarantee of the region union's segment index
// (src/device/region_union_index.cuh), against brute force over the segments'
// binary64 boxes: the candidate pairs (in one chunk and in chunks of 7) hold
// every pair of segments of a row whose boxes meet, each once and none across
// rows; a box query (relative_box) visits every segment whose box meets it, a
// containment query (the same box) every segment whose box contains it, and a
// ray query (a box query reaching to +x infinity, through the warp traversal)
// every segment whose box reaches it. Rows sit at the origin, at (1e7, 1e7), at
// negative and mixed-sign offsets, at 1e9 and near 2^52; one spans -1e6 to 1e6
// with fine detail at both ends, one holds ordinates up to the largest finite
// double, one stays within a few ulps of it, one holds subnormal ordinates and
// one an infinite ordinate; in four, the first point, which gives the row's
// origin, has an infinite or NaN ordinate and the rest are finite; in two
// more, segments with both endpoints NaN in x (or in y, or in both) lie among
// finite ones, and queries beyond the row's extent in x or in y must still
// visit them (a NaN bound meets every box on its axis), while a containment
// query still finds the finite segments beside them (a NaN segment contains
// nothing). Vertices lie on a grid per row, so equal ordinates and touching
// boxes are common; queries include every segment's own box and boxes beyond
// the row's extent.
// Does not own: what the passes do with a candidate (the union oracles).

#include "region_union_harness.hpp"
#include "src/device/region_union_index.cuh"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <set>
#include <utility>

namespace {

using namespace union_harness;
namespace detail = cugeo_geometry_cuda::region_union::detail;
using detail::Point;

struct Query {
    uint64_t row;
    double min_x, min_y, max_x, max_y;
};

enum Kind { kMeets, kContains, kRay };

// Per query, the number of visits of each point's segment.
__global__ void query_kernel(detail::Lines lines, detail::SegmentIndex index, const Query* queries,
                             uint64_t count, Kind kind, uint32_t* visits) {
    const unsigned lane = threadIdx.x & 31;
    __shared__ uint32_t open[4][64];
    const uint64_t warp = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (warp >= count) return;
    const Query q = queries[warp];
    const Point o = index.row_origin[q.row];
    uint32_t* mine = visits + warp * lines.points;
    auto visit = [&](uint32_t, uint32_t v) { atomicAdd(mine + v, 1u); };
    if (kind == kRay) {
        const detail::Box ray = detail::relative_box(o, q.min_x, q.min_y, INFINITY, q.max_y);
        detail::for_each_segment_warp(
            index, q.row, [&](const detail::Box& b) { return detail::box_meets(ray, b); }, visit,
            open[threadIdx.x >> 5], lane);
        return;
    }
    if (lane != 0) return;
    if (kind == kMeets) {
        const detail::Box box = detail::relative_box(o, q.min_x, q.min_y, q.max_x, q.max_y);
        detail::for_each_segment(
            index, q.row, [&](const detail::Box& b) { return detail::box_meets(box, b); }, visit);
    } else {
        const detail::Box box = detail::relative_box(o, q.min_x, q.min_y, q.max_x, q.max_y);
        detail::for_each_segment(
            index, q.row,
            [&](const detail::Box& b) {
                return b.min_x <= box.min_x && b.min_y <= box.min_y && b.max_x >= box.max_x &&
                       b.max_y >= box.max_y;
            },
            visit);
    }
}

struct Input {
    std::vector<Point> xy;
    std::vector<uint64_t> line_points{0}, row_lines{0}, line_of;
};

// A row of `lines` polylines of `points` vertices at ox + xs[i], oy + ys[j].
void add_row(Input& in, std::mt19937_64& random, double ox, double oy,
             const std::vector<double>& xs, const std::vector<double>& ys, int lines, int points) {
    for (int k = 0; k < lines; ++k) {
        const uint64_t line = in.line_points.size() - 1;
        for (int i = 0; i < points; ++i) {
            in.xy.push_back({ox + xs[random() % xs.size()], oy + ys[random() % ys.size()]});
            in.line_of.push_back(line);
        }
        in.line_points.push_back(in.xy.size());
    }
    in.row_lines.push_back(in.line_points.size() - 1);
}

std::vector<double> grid(double step, int n) {
    std::vector<double> out;
    for (int i = 0; i < n; ++i) out.push_back(step * i);
    return out;
}

struct Seg {
    uint64_t row, v;
    double min_x, min_y, max_x, max_y;
};

bool meets(const Seg& a, const Seg& b) {
    return !(a.min_x > b.max_x || b.min_x > a.max_x || a.min_y > b.max_y || b.min_y > a.max_y);
}

bool qualifies(Kind kind, const Seg& s, const Query& q) {
    if (kind == kMeets)
        return !(s.min_x > q.max_x || q.min_x > s.max_x || s.min_y > q.max_y || q.min_y > s.max_y);
    if (kind == kContains)
        return s.min_x <= q.min_x && s.min_y <= q.min_y && s.max_x >= q.max_x &&
               s.max_y >= q.max_y;
    return !(s.max_x < q.min_x || s.max_y < q.min_y || s.min_y > q.max_y);
}

int run() {
    std::mt19937_64 random(936);
    Input in;
    const double big = DBL_MAX, ulp = std::ldexp(1.0, 971);
    const auto fine = grid(0.1, 24), third = grid(1.0 / 3.0, 24);
    for (const auto& o : std::vector<std::pair<double, double>>{
             {0, 0}, {1e7, 1e7}, {-1e7, -1e7}, {1e7, -1e7}, {-2.5e7, 3e6}, {1e9, -1e9}})
        for (const auto* g : {&fine, &third}) add_row(in, random, o.first, o.second, *g, *g, 4, 40);
    add_row(in, random, 4503599627370496.0, -4503599627370496.0, grid(1.0, 24), grid(1.0, 24), 4,
            40);
    std::vector<double> wide = fine;
    for (double d : fine) wide.push_back(2e6 + d);
    add_row(in, random, -1e6, -1e6, wide, wide, 6, 60);
    const std::vector<double> extreme{-big, -1e308, -1.5, 0.0, 1e-300, 3.0, 1e308, big};
    add_row(in, random, 0, 0, extreme, extreme, 3, 30);
    std::vector<double> top;
    for (int i = 0; i < 8; ++i) top.push_back(big - ulp * i);
    add_row(in, random, 0, 0, top, top, 3, 30);
    add_row(in, random, 0, 0, grid(5e-324, 24), grid(3 * 5e-324, 24), 3, 30);
    add_row(in, random, 1e7, 1e7, fine, fine, 3, 30);
    in.xy[in.xy.size() - 5].x = INFINITY;
    for (const auto& [axis, value] : std::vector<std::pair<int, double>>{
             {0, INFINITY}, {1, -INFINITY}, {0, NAN}, {1, NAN}}) {
        const uint64_t first = in.xy.size();
        add_row(in, random, 1e7, 1e7, fine, fine, 3, 30);
        (axis ? in.xy[first].y : in.xy[first].x) = value;
    }
    const std::vector<std::pair<double, double>> nan_rows{{0, 0}, {-1e7, 1e7}};
    for (const auto& o : nan_rows) {
        const uint64_t first = in.xy.size();
        add_row(in, random, o.first, o.second, fine, fine, 4, 40);
        for (uint64_t line = 0; line < 4; ++line)
            for (uint64_t k : {3, 10, 11, 25}) {
                const uint64_t v = first + 40 * line + k;
                const int axes = int((line + k + (o.first < 0 ? 1 : 0)) % 3);
                for (uint64_t end : {v, v + 1}) {
                    if (axes != 1) in.xy[end].x = NAN;
                    if (axes != 0) in.xy[end].y = NAN;
                }
            }
    }
    const uint64_t rows = in.row_lines.size() - 1, lines = in.line_points.size() - 1;
    const uint64_t points = in.xy.size();

    std::vector<Seg> segs;
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t k = in.row_lines[r]; k < in.row_lines[r + 1]; ++k)
            for (uint64_t v = in.line_points[k]; v + 1 < in.line_points[k + 1]; ++v) {
                const Point p = in.xy[v], q = in.xy[v + 1];
                segs.push_back({r, v, std::fmin(p.x, q.x), std::fmin(p.y, q.y),
                                std::fmax(p.x, q.x), std::fmax(p.y, q.y)});
            }

    TestWorkspace ws;
    DeviceArray<Point> d_xy(in.xy);
    DeviceArray<uint64_t> d_line_points(in.line_points), d_row_lines(in.row_lines),
        d_line_of(in.line_of);
    const detail::Lines view{d_xy.data, d_line_points.data, d_row_lines.data, d_line_of.data,
                             rows, lines, points};
    cugeo_geometry_cuda::region_union::Scope scope(ws);
    detail::SegmentIndex index;
    expect(detail::build_segment_index(view, scope, index) == 0 && index.usable,
           "index build failed");
    expect(index.segments == segs.size(), "index holds the wrong number of segments");
    std::vector<uint32_t> leaf_vertex(index.segments);
    checked(cudaMemcpyAsync(leaf_vertex.data(), index.leaf_vertex, leaf_vertex.size() * 4,
                            cudaMemcpyDeviceToHost, ws.stream),
            "leaf vertices");
    checked(cudaStreamSynchronize(ws.stream), "index");

    int failures = 0;
    std::vector<uint64_t> row_of(points, rows);
    for (const Seg& s : segs) row_of[s.v] = s.row;
    std::set<std::pair<uint64_t, uint64_t>> want;
    for (size_t i = 0; i < segs.size(); ++i)
        for (size_t j = i + 1; j < segs.size() && segs[j].row == segs[i].row; ++j)
            if (meets(segs[i], segs[j])) want.insert({segs[i].v, segs[j].v});
    for (const uint64_t chunk : {uint64_t(1) << 24, uint64_t(7)}) {
        std::set<std::pair<uint64_t, uint64_t>> got;
        uint64_t extra = 0;
        const int status = detail::for_each_pair_chunk(
            view, index, nullptr, chunk, ws, [&](const uint2* pairs, uint64_t count) {
                std::vector<uint2> host(count);
                checked(cudaMemcpyAsync(host.data(), pairs, count * sizeof(uint2),
                                        cudaMemcpyDeviceToHost, ws.stream),
                        "pairs");
                checked(cudaStreamSynchronize(ws.stream), "pairs");
                for (const uint2 p : host) {
                    const uint64_t a = leaf_vertex[p.x], b = p.y;
                    const auto key = std::make_pair(std::min(a, b), std::max(a, b));
                    if (a == b || row_of[a] == rows || row_of[a] != row_of[b] ||
                        !got.insert(key).second)
                        ++failures;
                    extra += want.count(key) == 0;
                }
                return 0;
            });
        expect(status == 0, "pair walk failed");
        uint64_t lost = 0;
        for (const auto& p : want) lost += got.count(p) == 0;
        if (lost) {
            std::cerr << "chunks of " << chunk << ": " << lost << " of " << want.size()
                      << " meeting pairs lost\n";
            ++failures;
        }
        std::printf("chunks of %llu: %zu meeting pairs, %llu more candidates\n",
                    (unsigned long long)chunk, want.size(), (unsigned long long)extra);
    }

    std::vector<Query> queries;
    std::vector<uint64_t> row_seg(rows + 1, 0);
    for (const Seg& s : segs) ++row_seg[s.row + 1];
    for (uint64_t r = 0; r < rows; ++r) row_seg[r + 1] += row_seg[r];
    for (uint64_t r = 0; r < rows; ++r) {
        const uint64_t begin = row_seg[r];
        for (uint64_t i = begin; i < row_seg[r + 1]; i += 3) {
            const Seg& s = segs[i];
            const Seg& t = segs[begin + random() % (row_seg[r + 1] - begin)];
            queries.push_back({r, s.min_x, s.min_y, s.max_x, s.max_y});
            queries.push_back({r, s.max_x, s.max_y, s.max_x, s.max_y});
            queries.push_back({r, std::fmin(s.min_x, t.min_x), std::fmin(s.max_y, t.max_y),
                               std::fmax(s.min_x, t.min_x), std::fmax(s.max_y, t.max_y)});
        }
        double hi_x = -big, hi_y = -big;
        for (uint64_t i = begin; i < row_seg[r + 1]; ++i) {
            if (std::isfinite(segs[i].max_x)) hi_x = std::fmax(hi_x, segs[i].max_x);
            if (std::isfinite(segs[i].max_y)) hi_y = std::fmax(hi_y, segs[i].max_y);
        }
        queries.push_back({r, hi_x + 100, -big, hi_x + 101, big});
        queries.push_back({r, -big, hi_y + 100, big, hi_y + 101});
        queries.push_back({r, hi_x + 100, hi_y + 100, hi_x + 101, hi_y + 101});
        queries.push_back({r, -big, -big, -big, -big});
        queries.push_back({r, big, big, big, big});
        queries.push_back({r, -INFINITY, -INFINITY, INFINITY, INFINITY});
    }
    DeviceArray<Query> d_queries(queries, ws.stream);
    DeviceArray<uint32_t> visits(queries.size() * points);
    for (const Kind kind : {kMeets, kContains, kRay}) {
        checked(cudaMemsetAsync(visits.data, 0, visits.count * 4, ws.stream), "clear");
        query_kernel<<<(queries.size() + 3) / 4, 128, 0, ws.stream>>>(
            view, index, d_queries.data, queries.size(), kind, visits.data);
        checked(cudaGetLastError(), "query launch");
        std::vector<uint32_t> host(visits.count);
        checked(cudaMemcpyAsync(host.data(), visits.data, host.size() * 4, cudaMemcpyDeviceToHost,
                                ws.stream),
                "visits");
        checked(cudaStreamSynchronize(ws.stream), "queries");
        uint64_t lost = 0, twice = 0, qualified = 0, nan_qualified = 0;
        for (size_t q = 0; q < queries.size(); ++q)
            for (const Seg& s : segs) {
                const uint32_t n = host[q * points + s.v];
                twice += n > 1;
                if (s.row != queries[q].row) {
                    twice += n > 0;
                    continue;
                }
                if (!qualifies(kind, s, queries[q])) continue;
                ++qualified;
                nan_qualified += std::isnan(s.min_x) || std::isnan(s.min_y);
                lost += n == 0;
            }
        if (lost || twice || !qualified || (kind != kContains && !nan_qualified)) {
            std::cerr << "query kind " << int(kind) << ": " << lost << " of " << qualified
                      << " qualifying segments lost, " << twice << " visited twice or off-row\n";
            ++failures;
        }
    }
    return failures;
}

}  // namespace

int main() {
    try {
        const int failures = run();
        if (failures) {
            std::cerr << failures << " failure(s)\n";
            return 1;
        }
        std::printf("region union index: no candidate lost\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
