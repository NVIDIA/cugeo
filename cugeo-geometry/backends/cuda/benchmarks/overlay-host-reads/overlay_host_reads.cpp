// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Times cugeo_geometry_cuda_geometry_derive_device (buffer), cugeo_geometry_cuda_geometry_overlay_device
// (intersection) and cugeo_geometry_cuda_measure_region_pair_areas_device per call, over
// row selections of every row, 1% of the rows and 8 rows.
//
// usage: cugeo_geometry_cuda_overlay_host_reads [--smoke] [--reps N] [--workload NAME]
// Workloads: octagons (60000 rows of 8 vertices), polygons (2000 rows of
// 500 vertices, about a SpatialBench SF1 zone each) and circles (4 rows of
// 200000 vertices, whose overlaps are rings of about 200000 points); each
// row is a regular polygon against the same polygon shifted by (0.5, 0.25).
// --smoke runs 600 octagons, 20 polygons and 2 rows of 4000 vertices once. Prints one line
// per call: label, then the median, min and max wall milliseconds of N timed
// calls after one warm call; under 1 KiB in all, as ctest keeps 1 KiB of a
// passed test's output.
//
// Oracle: every published pair area equals the host model within 1e-9
// relative: the shoelace area of the operands and of their convex
// intersection, or, past kClipVertices, an overlap between the lens areas of
// the polygons' inscribed and circumscribed circles. Any mismatch,
// unpublished pair, refused call or empty comparison exits 1.
#include "tests/sdk/overlay_fixture.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>

using namespace overlay_fixture;

namespace {

struct Workload {
    const char* name;
    uint64_t rows;
    int vertices;
};

Ring polygon(double cx, double cy, int n) {
    Ring ring;
    for (int i = 0; i < n; ++i) {
        const double t = 2 * M_PI * i / n;
        ring.push_back({cx + std::cos(t), cy + std::sin(t)});
    }
    ring.push_back(ring.front());
    return ring;
}

double area(const Ring& ring) {
    double twice = 0;
    for (size_t i = 0; i + 1 < ring.size(); ++i)
        twice += ring[i].x * ring[i + 1].y - ring[i + 1].x * ring[i].y;
    return std::fabs(twice) / 2;
}

// Overlaps of polygons of more vertices are bracketed (the clip takes
// O(n^2) time).
constexpr int kClipVertices = 4000;

// The area of the intersection of two disks of radius r whose centers are d
// apart (d < 2 r).
double lens(double r, double d) {
    return 2 * r * r * std::acos(d / (2 * r)) - d / 2 * std::sqrt(4 * r * r - d * d);
}

// Sutherland-Hodgman clip of a closed ring by a closed counterclockwise
// convex ring, in O(n m) time.
Ring clip(Ring subject, const Ring& by) {
    for (size_t e = 0; e + 1 < by.size() && !subject.empty(); ++e) {
        const P a = by[e], b = by[e + 1];
        auto side = [&](P p) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); };
        Ring out;
        for (size_t i = 0; i + 1 < subject.size(); ++i) {
            const P p = subject[i], q = subject[i + 1];
            const double sp = side(p), sq = side(q);
            if (sp >= 0) out.push_back(p);
            if ((sp >= 0) != (sq >= 0)) {
                const double t = sp / (sp - sq);
                out.push_back({p.x + t * (q.x - p.x), p.y + t * (q.y - p.y)});
            }
        }
        if (!out.empty()) out.push_back(out.front());
        subject = out;
    }
    return subject;
}

struct Timer {
    int reps;
    cudaStream_t stream;
    void run(const std::string& label, const std::function<void()>& call) const {
        call();
        std::vector<double> ms;
        for (int i = 0; i < reps; ++i) {
            checked(cudaStreamSynchronize(stream), "sync");
            const auto t0 = std::chrono::steady_clock::now();
            call();
            checked(cudaStreamSynchronize(stream), "sync");
            ms.push_back(std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count());
        }
        std::sort(ms.begin(), ms.end());
        std::printf("%s %.3f %.3f %.3f\n", label.c_str(), ms[ms.size() / 2], ms.front(),
                    ms.back());
        std::fflush(stdout);
    }
};

// Returns the number of pairs compared with the host model; throws on a
// mismatch.
uint64_t bench(Fixture& f, const Timer& t, const Workload& w) {
    HostColumn left, right;
    std::vector<double> overlap_low(w.rows), overlap_high(w.rows), left_area(w.rows),
        right_area(w.rows);
    const uint64_t side = uint64_t(std::ceil(std::sqrt(double(w.rows))));
    for (uint64_t i = 0; i < w.rows; ++i) {
        const double x = double(i % side) * 3, y = double(i / side) * 3;
        Geometry a, b;
        a.family = b.family = 3;
        a.parts.push_back({polygon(x, y, w.vertices)});
        b.parts.push_back({polygon(x + 0.5, y + 0.25, w.vertices)});
        left_area[i] = area(a.parts[0][0]);
        right_area[i] = area(b.parts[0][0]);
        if (w.vertices <= kClipVertices) {
            overlap_low[i] = overlap_high[i] = area(clip(a.parts[0][0], b.parts[0][0]));
        } else {
            const double d = std::hypot(0.5, 0.25);
            overlap_low[i] = lens(std::cos(M_PI / w.vertices), d);
            overlap_high[i] = lens(1, d);
        }
        left.add(a);
        right.add(b);
    }
    Handle l = f.upload(left), r = f.upload(right);
    std::vector<uint64_t> all(w.rows), sparse, few;
    std::iota(all.begin(), all.end(), 0);
    for (uint64_t i = 0; i < w.rows; i += 100) sparse.push_back(i);
    for (uint64_t i = 0; i < std::min<uint64_t>(8, w.rows); ++i)
        few.push_back(i * std::max<uint64_t>(w.rows / 8, 1));
    std::printf("# %s %llux%d\n", w.name, (unsigned long long)w.rows, w.vertices);
    const std::string name = w.name;

    auto buffer = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    buffer.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER;
    buffer.distance = 0.1;
    buffer.quadrant_segments = 8;
    buffer.identity = identity(300);
    buffer.cuda_context = f.native;
    buffer.device_ordinal = f.ordinal;
    buffer.producer_stream = reinterpret_cast<CUstream>(f.stream);
    t.run(name + "/buffer/all", [&] {
        cugeo_geometry_cuda_geometry* out{};
        check(cugeo_geometry_cuda_geometry_derive_device(f.context, l.value, &buffer, &out, nullptr,
                                           &f.diagnostic),
              f.diagnostic);
        cugeo_geometry_cuda_geometry_release(out);
    });

    uint64_t compared = 0;
    for (const auto& [selection, rows] :
         {std::pair{"all", &all}, std::pair{"sparse", &sparse}, std::pair{"few", &few}}) {
        const uint64_t n = rows->size();
        DeviceArray<uint64_t> lr(*rows, f.stream), rr(*rows, f.stream);
        checked(cudaStreamSynchronize(f.stream), "sync");
        auto overlay = descriptor<cugeo_geometry_cuda_cuda_geometry_overlay_desc>();
        overlay.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION;
        overlay.count = n;
        overlay.left_rows = lr.data;
        overlay.right_rows = rr.data;
        overlay.left_rows_bytes = overlay.right_rows_bytes = 8 * n;
        overlay.identity = identity(200);
        overlay.cuda_context = f.native;
        overlay.device_ordinal = f.ordinal;
        overlay.producer_stream = reinterpret_cast<CUstream>(f.stream);
        t.run(name + "/overlay/" + selection, [&] {
            cugeo_geometry_cuda_geometry* out{};
            check(cugeo_geometry_cuda_geometry_overlay_device(f.context, l.value, r.value, &overlay, &out,
                                                nullptr, &f.diagnostic),
                  f.diagnostic);
            cugeo_geometry_cuda_geometry_release(out);
        });
        auto pairs = descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
        pairs.count = n;
        pairs.left_rows = lr.data;
        pairs.right_rows = rr.data;
        pairs.left_rows_bytes = pairs.right_rows_bytes = 8 * n;
        pairs.cuda_context = f.native;
        pairs.device_ordinal = f.ordinal;
        pairs.producer_stream = reinterpret_cast<CUstream>(f.stream);
        cugeo_geometry_cuda_result* result{};
        t.run(name + "/pair_areas/" + selection, [&] {
            cugeo_geometry_cuda_result_release(result);
            result = nullptr;
            check(cugeo_geometry_cuda_measure_region_pair_areas_device(f.context, l.value, r.value, &pairs,
                                                         &result, nullptr, &f.diagnostic),
                  f.diagnostic);
        });
        std::vector<uint64_t> a(n), b(n);
        std::vector<double> a1(n), a2(n), ov(n);
        std::vector<uint8_t> v1(n), v2(n), v3(n);
        const auto status = cugeo_geometry_cuda_result_copy_region_pair_areas_host(
            result, a.data(), b.data(), a1.data(), a2.data(), ov.data(), v1.data(), v2.data(),
            v3.data(), n, &f.diagnostic);
        cugeo_geometry_cuda_result_release(result);
        check(status, f.diagnostic);
        auto near = [](double got, double want) {
            return std::fabs(got - want) <= 1e-9 * std::max(std::fabs(want), 1e-300);
        };
        auto within = [](double got, double low, double high) {
            return got >= low * (1 - 1e-9) && got <= high * (1 + 1e-9);
        };
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t row = (*rows)[i];
            if (a[i] != row || b[i] != row || !v1[i] || !v2[i] || !v3[i] ||
                !near(a1[i], left_area[row]) || !near(a2[i], right_area[row]) ||
                !within(ov[i], overlap_low[row], overlap_high[row]))
                throw std::runtime_error(name + "/pair_areas/" + selection + ": pair " +
                                         std::to_string(i) + " (row " + std::to_string(row) +
                                         ") differs from the host model");
        }
        compared += n;
    }
    return compared;
}

}  // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    int reps = 7;
    const char* only = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke") == 0) smoke = true;
        else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--workload") == 0 && i + 1 < argc) only = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--smoke] [--reps N] [--workload NAME]\n", argv[0]);
            return 2;
        }
    }
    const std::vector<Workload> loads =
        smoke ? std::vector<Workload>{{"octagons", 600, 8}, {"polygons", 20, 500}, {"large", 2, 4000}}
              : std::vector<Workload>{{"octagons", 60000, 8}, {"polygons", 2000, 500},
                                      {"circles", 4, 200000}};
    if (only != nullptr &&
        std::none_of(loads.begin(), loads.end(),
                     [&](const Workload& w) { return std::strcmp(only, w.name) == 0; })) {
        std::fprintf(stderr, "unknown workload '%s' in this mode; workloads:", only);
        for (const auto& w : loads) std::fprintf(stderr, " %s", w.name);
        std::fprintf(stderr, "\n");
        return 2;
    }
    try {
        Fixture f(smoke ? UINT64_C(1) << 30 : UINT64_C(16) << 30, UINT64_C(1) << 30);
        const Timer t{smoke ? 1 : std::max(reps, 1), f.stream};
        uint64_t compared = 0;
        for (const auto& w : loads)
            if (only == nullptr || std::strcmp(only, w.name) == 0) compared += bench(f, t, w);
        if (compared == 0) throw std::runtime_error("no pair compared");
        std::printf("%llu pairs equal the host model\n", (unsigned long long)compared);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
