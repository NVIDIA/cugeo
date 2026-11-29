// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the byte identity of the region union's ring records
// (classify_rings, src/device/region_union_rings.cu) with a per-ring serial
// classification: one thread per ring folding its box in stored order and
// calling planar::counterclockwise. Every Ring record, the failure word and the row
// statuses are compared bit for bit, on rings of 3 and 4 points, around
// 32-point chunk boundaries, of kSerialRingPoints and one more, and of 2^20
// points, of these shapes: circles both ways, random points on a small grid
// (tied extremes, repeated points, collinear runs), flat rings, rings of one
// repeated point, a top point repeated across a chunk boundary, equal peaks
// in distant chunks, rings starting at their top, open rings, NaN, signed
// zeros (also as long rings' box edges) and infinities. Also: ring_chunks
// and ring_chunk_facts refuse a vertex stride below 2, with rings and
// without.
// Does not own: the warp passes' facts on other columns
// (ring_clip_differential.cu) or building the rings from edges.

#include "region_union_harness.hpp"
#include "src/device/region_union_internal.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>

namespace {

using union_harness::TestWorkspace;
using buffer_fixture::DeviceArray;
using buffer_fixture::checked;
using buffer_fixture::expect;
namespace detail = cugeo_geometry_cuda::region_union::detail;
namespace planar = cugeo_geometry_cuda::geometry::planar;
namespace seg = cugeo_geometry_cuda::segments;
using detail::Point;
using detail::Ring;

constexpr uint32_t kStage = 5;

struct RingPoints {
    const Point* p;
    __device__ Point operator[](uint64_t i) const { return p[i]; }
};

// The serial classification: ring r is line r of row r.
__global__ void reference_kernel(const uint64_t* offsets, uint64_t rings, const Point* points,
                                 Ring* out) {
    for (uint64_t r = seg::thread_index(); r < rings; r += seg::thread_count()) {
        Ring ring{};
        ring.leader = r;
        ring.row = r;
        ring.max_label = r;
        ring.begin = offsets[r];
        ring.count = offsets[r + 1] - ring.begin;
        ring.min_x = ring.min_y = INFINITY;
        ring.max_x = ring.max_y = -INFINITY;
        const Point* p = points + ring.begin;
        for (uint64_t i = 0; i < ring.count; ++i) {
            ring.min_x = fmin(ring.min_x, p[i].x);
            ring.min_y = fmin(ring.min_y, p[i].y);
            ring.max_x = fmax(ring.max_x, p[i].x);
            ring.max_y = fmax(ring.max_y, p[i].y);
        }
        if (ring.count >= 4)
            ring.hole = planar::counterclockwise(RingPoints{p}, ring.count) ? 1u : 0u;
        out[r] = ring;
    }
}

struct Corpus {
    std::vector<Point> points;
    std::vector<uint64_t> offsets{0};
    std::vector<std::string> names;
    void add(std::string name, std::vector<Point> ring) {
        points.insert(points.end(), ring.begin(), ring.end());
        offsets.push_back(points.size());
        names.push_back(std::move(name));
    }
    uint64_t rings() const { return names.size(); }
};

std::vector<Point> circle(uint64_t n, bool ccw, uint64_t start) {
    std::vector<Point> r(n);
    const uint64_t m = n - 1;
    for (uint64_t i = 0; i < m; ++i) {
        const double t = 2 * M_PI * double((i + start) % m) / double(m) * (ccw ? 1 : -1);
        r[i] = {std::cos(t), std::sin(t)};
    }
    r[m] = r[0];
    return r;
}

Corpus corpus(std::mt19937_64& rng, bool large) {
    const uint64_t t = detail::kSerialRingPoints;
    std::vector<uint64_t> sizes{4, 5, 31, 32, 33, 63, 64, 65, 97, t - 1, t, t + 1, t + 2,
                                t + 31, t + 32, t + 33, 4 * t + 17};
    Corpus c;
    std::uniform_int_distribution<int> grid(0, 7), coin(0, 1);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    c.add("3 points", {{0, 0}, {1, 1}, {0, 0}});
    for (const uint64_t n : sizes) {
        const std::string at = " of " + std::to_string(n);
        for (uint64_t start : {uint64_t(0), n / 4, n / 3})
            for (bool ccw : {true, false})
                c.add(std::string(ccw ? "ccw" : "cw") + " circle from " + std::to_string(start) +
                          at,
                      circle(n, ccw, start));
        for (int k = 0; k < 4; ++k) {
            std::vector<Point> r(n);
            for (auto& p : r) p = {double(grid(rng)), double(grid(rng))};
            if (k < 3) r.back() = r.front();
            c.add("grid" + std::string(k < 3 ? "" : " open") + at, r);
        }
        {
            std::vector<Point> r(n);
            for (auto& p : r) p = {double(grid(rng)), 2.0};
            r.back() = r.front();
            c.add("flat" + at, r);
            c.add("one point" + at, std::vector<Point>(n, Point{3.0, -1.0}));
            for (uint64_t i = 0; i < n; ++i) r[i] = {double(i % 5), double(i % 5)};
            c.add("collinear" + at, r);
        }
        // The top vertex repeated across the first chunk boundary.
        if (n > 48) {
            auto r = circle(n - 16, coin(rng), 0);
            const uint64_t top = 24;
            r[top] = {0.25, 2.0};
            r.insert(r.begin() + top, 16, r[top]);
            r.back() = r.front();
            c.add("repeated top" + at, r);
        }
        // Equal peaks in the first and the last chunk, and a flat top run.
        {
            std::vector<Point> r(n);
            for (uint64_t i = 0; i < n; ++i) r[i] = {double(i), double(i % 7 == 3 ? 5 : i % 3)};
            r[1] = {1.0, 9.0};
            r[n - 3] = {-1.0, 9.0};
            r[n - 4] = {-2.0, 9.0};
            r.back() = r.front();
            c.add("equal peaks" + at, r);
        }
        // Starting at the strict top, closed and open.
        {
            auto r = circle(n, coin(rng), 0);
            r[0] = r.back() = {0.0, 3.0};
            c.add("from the top" + at, r);
            r.back() = {0.0, 1.0};
            c.add("open from the top" + at, r);
        }
        // NaN first, NaN inside, signed zeros, infinities.
        {
            auto r = circle(n, true, 0);
            r[0].y = r.back().y = nan;
            c.add("NaN first y" + at, r);
            r = circle(n, false, 0);
            r[n / 2] = {nan, nan};
            c.add("NaN inside" + at, r);
            r = circle(n, true, n / 4);
            for (uint64_t i = 0; i < n; ++i)
                if (i % 3 == 0) r[i] = {(i / 3) % 2 ? -0.0 : 0.0, (i / 3) % 2 ? 0.0 : -0.0};
            c.add("signed zeros" + at, r);
            r = circle(n, false, 0);
            r[n / 3] = {-inf, inf};
            r[n / 3 + 1] = {inf, -inf};
            c.add("infinities" + at, r);
        }
    }
    // Long rings whose box edges are zeros of both signs: -0 and +0 in
    // different chunks in both orders, and random points from sets whose
    // extremes are zeros.
    const std::vector<std::vector<double>> zero_sets{
        {0.0, -0.0}, {0.0, -0.0, 1.0}, {0.0, -0.0, -1.0}, {-0.0, -1.0}, {0.0, 1.0}};
    for (const uint64_t n : {t + 1, t + 32, t + 33, 2 * t - 64, 2 * t - 63, 8 * t, 8 * t + 1}) {
        const std::string at = " of " + std::to_string(n);
        for (const uint64_t split : {uint64_t(40), n - 40}) {
            std::vector<Point> r(n);
            for (uint64_t i = 0; i < n; ++i)
                r[i] = i < split ? Point{0.0, -0.0} : Point{-0.0, 0.0};
            c.add("zeros split at " + std::to_string(split) + at, r);
        }
        for (uint64_t k = 0; k < zero_sets.size(); ++k) {
            const auto& set = zero_sets[k];
            std::uniform_int_distribution<size_t> pick(0, set.size() - 1);
            std::vector<Point> r(n);
            for (auto& p : r) p = {set[pick(rng)], set[pick(rng)]};
            r.back() = r.front();
            c.add("zero set " + std::to_string(k) + at, r);
        }
    }
    if (large)
        for (bool ccw : {true, false}) {
            const uint64_t n = uint64_t(1) << 20;
            c.add(std::string(ccw ? "ccw" : "cw") + " circle of 2^20", circle(n, ccw, n / 5));
            std::vector<Point> r(n);
            for (auto& p : r) p = {double(grid(rng)), double(grid(rng))};
            r.back() = r.front();
            c.add("grid of 2^20", r);
        }
    return c;
}

std::string bits(const Ring& r) {
    char b[256];
    std::snprintf(b, sizeof b, "row %llu count %llu box %a %a %a %a hole %u",
                  (unsigned long long)r.row, (unsigned long long)r.count, r.min_x, r.min_y,
                  r.max_x, r.max_y, r.hole);
    return b;
}

// classify_rings as the region union's ring stage calls it, with the
// rings over kSerialRingPoints flagged and their 32-point chunks totalled
// as walk_rings leaves them, and again with a total above theirs (a bound
// for the chunk arrays, ring_facts.cuh).
void run(const Corpus& c) {
    const uint64_t rings = c.rings();
    TestWorkspace ws;
    std::vector<uint8_t> chunked(rings);
    std::vector<uint64_t> rows(rings + 1), ids(rings);
    uint64_t chunks = 0;
    for (uint64_t r = 0; r < rings; ++r) {
        const uint64_t n = c.offsets[r + 1] - c.offsets[r];
        chunked[r] = n > detail::kSerialRingPoints;
        if (chunked[r]) chunks += (n + seg::kChunkPoints - 1) / seg::kChunkPoints;
        rows[r] = ids[r] = r;
    }
    rows[rings] = rings;
    DeviceArray<Point> points(c.points);
    DeviceArray<uint64_t> offsets(c.offsets), row_lines(rows), labels(ids);
    DeviceArray<uint8_t> flags(chunked);
    DeviceArray<uint64_t> word(std::vector<uint64_t>{UINT64_MAX});
    DeviceArray<uint32_t> status(std::vector<uint32_t>(rings, cugeo_geometry_cuda::region_union::kRowOk));
    DeviceArray<Ring> got(rings), over(rings), want(rings);
    detail::Lines runs{};
    runs.row_lines = row_lines.data;
    runs.rows = rings;
    expect(detail::classify_rings(runs, labels.data, labels.data, rings, labels.data,
                                  offsets.data, points.data, flags.data, chunks, got.data,
                                  {word.data, status.data, kStage}, ws) == 0,
           "classify rings");
    expect(detail::classify_rings(runs, labels.data, labels.data, rings, labels.data,
                                  offsets.data, points.data, flags.data, 2 * chunks + 5,
                                  over.data, {word.data, status.data, kStage}, ws) == 0,
           "classify rings, chunk bound");
    for (const uint64_t stride : {0, 1})
        for (const uint64_t n : {rings, uint64_t(0)}) {
            const seg::RingColumn bad{reinterpret_cast<const double*>(points.data), offsets.data,
                                      n, stride};
            const std::string what = "stride " + std::to_string(stride) + " over " +
                                     std::to_string(n) + " rings is not refused by ";
            seg::RingFacts facts;
            uint64_t launches = 0;
            expect(seg::ring_chunks(bad, nullptr, facts, ws, &launches) == cudaErrorInvalidValue,
                   what + "ring_chunks");
            facts.rings = n;
            facts.chunks = chunks;
            expect(seg::ring_chunk_facts(bad, seg::empty_box(), facts, ws, &launches,
                                         seg::Extent::kBoxes) == cudaErrorInvalidValue,
                   what + "ring_chunk_facts");
            expect(launches == 0, what + "a launch");
        }
    reference_kernel<<<seg::grid(rings, 64), 64>>>(offsets.data, rings, points.data,
                                                   want.data);
    checked(cudaDeviceSynchronize(), "classify");
    const auto g = got.host(), o = over.host(), w = want.host();
    uint64_t long_rings = 0, failed = 0;
    for (uint64_t r = 0; r < rings; ++r) {
        long_rings += chunked[r];
        if (std::memcmp(&g[r], &w[r], sizeof(Ring)) != 0 && failed++ < 10)
            std::cerr << c.names[r] << ": " << bits(g[r]) << ", serial " << bits(w[r]) << "\n";
        if (std::memcmp(&o[r], &w[r], sizeof(Ring)) != 0 && failed++ < 10)
            std::cerr << c.names[r] << " (chunk bound): " << bits(o[r]) << ", serial "
                      << bits(w[r]) << "\n";
    }
    // The 3-point ring (ring 0) is the one collapsed ring.
    const uint32_t collapsed = cugeo_geometry_cuda::region_union::kCollapsedRing;
    const auto st = status.host();
    expect(word.host()[0] == collapsed, "failure word differs");
    for (uint64_t r = 0; r < rings; ++r)
        expect(st[r] == (r == 0 ? (kStage << 8 | collapsed) : cugeo_geometry_cuda::region_union::kRowOk),
               c.names[r] + ": row status differs");
    expect(failed == 0, std::to_string(failed) + " ring records differ from the serial ones");
    expect(long_rings != 0 && long_rings != rings, "no ring took one of the two paths");
    std::printf("%llu rings (%llu chunked, %llu points) equal the serial records\n",
                (unsigned long long)rings, (unsigned long long)long_rings,
                (unsigned long long)c.points.size());
}

}  // namespace

// usage: cugeo_geometry_cuda_ring_classify_differential [small]
// "small" leaves out the 2^20-point rings, for compute-sanitizer.
int main(int argc, char** argv) {
    try {
        const bool small = argc > 1 && std::string(argv[1]) == "small";
        const uint64_t seed = 723;
        std::printf("seed %llu\n", (unsigned long long)seed);
        std::mt19937_64 rng(seed);
        run(corpus(rng, !small));
        std::puts("ring classify differential: ok");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
