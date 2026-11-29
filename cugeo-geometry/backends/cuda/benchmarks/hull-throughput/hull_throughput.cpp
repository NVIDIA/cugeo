// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Times convex hulls per call: cugeo_geometry_cuda_geometry_derive_device (CONVEX_HULL) on
// Polygon rows and cugeo_geometry_cuda_compute_grouped_point_hull_areas_device on groups
// of Points, the previous call's output released outside the timed window.
//
// usage: cugeo_geometry_cuda_hull_throughput [--smoke | --reps N] [--only WORKLOAD]
// Workloads, each in a context of its own (rows or groups x vertices; every
// coordinate an integer, so the oracle's orientation is exact):
//   round    4 Polygons of 2^20 vertices on circles of radius 2^40: every
//            vertex extreme;
//   coast    4 star-shaped Polygons of 2^20 vertices whose radius wanders
//            by up to a quarter: most vertices interior;
//   medium   4096 coast-shaped Polygons of 1024 vertices;
//   small    2^18 coast-shaped Polygons of 16 vertices;
//   mixed    the small Polygons with one coast-shaped Polygon of 2^20
//            vertices among them;
//   rim      4 groups of 2^20 Points on circles of radius 2^40;
//   cloud    4 groups of 2^20 Points uniform in discs of radius 2^30;
//   groups   2^18 groups of 16 Points uniform in discs.
// --smoke runs each at 1/64 of its vertices per row once; --reps N (N >= 1,
// default 7) times N calls after one warm call; --only runs one workload.
// A malformed N, --smoke with --reps or an unknown workload exits 2 before
// any workload is built. Prints one line per workload: label, rows, input
// vertices, the median, min and max wall milliseconds and the input
// vertices per second at the median (Mvertex/s).
//
// Oracle: a host monotone chain over each row's or group's vertices with
// orientation exact in 128-bit integers, its ring clockwise from the lowest
// vertex. A Polygon row's output must be that ring, coordinate for
// coordinate; a group's area must lie within the area contract's bound of
// the hull's exact area (128-bit integers). A mismatch, refused call or empty
// comparison exits 1.
#include "tests/sdk/convex_hull_oracle.hpp"
#include "tests/sdk/overlay_fixture.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>

using namespace overlay_fixture;
using convex_hull_oracle::hull;

namespace {

using convex_hull_oracle::Points;

struct Workload {
    std::string name;
    bool grouped;
    std::vector<Points> rows;
};

Points round_ring(uint64_t n, double cx) {
    Points out;
    const double radius = std::ldexp(1.0, 40);
    for (uint64_t i = 0; i < n; ++i) {
        const double t = 2 * M_PI * double(i) / double(n);
        out.push_back({std::round(cx + radius * std::cos(t)), std::round(radius * std::sin(t))});
    }
    return out;
}

Points coast_ring(uint64_t n, double cx, std::mt19937_64& random) {
    Points out;
    std::uniform_real_distribution<double> noise(-1, 1);
    const double radius = std::ldexp(1.0, 30);
    for (uint64_t i = 0; i < n; ++i) {
        const double t = 2 * M_PI * double(i) / double(n);
        const double r = radius * (1 + 0.2 * std::sin(7 * t) + 0.05 * noise(random));
        out.push_back({std::round(cx + r * std::cos(t)), std::round(r * std::sin(t))});
    }
    return out;
}

Points disc(uint64_t n, double cx, std::mt19937_64& random) {
    Points out;
    std::uniform_real_distribution<double> unit(0, 1);
    const double radius = std::ldexp(1.0, 30);
    for (uint64_t i = 0; i < n; ++i) {
        const double r = radius * std::sqrt(unit(random)), t = 2 * M_PI * unit(random);
        out.push_back({std::round(cx + r * std::cos(t)), std::round(r * std::sin(t))});
    }
    return out;
}

Workload workload(const std::string& name, uint64_t scale) {
    std::mt19937_64 random(2395);
    Workload w{name, name == "rim" || name == "cloud" || name == "groups", {}};
    const uint64_t huge = (uint64_t(1) << 20) / scale;
    const auto rows = [&](uint64_t count, auto make) {
        for (uint64_t i = 0; i < count; ++i) w.rows.push_back(make(double(i) * 4e12));
    };
    if (name == "round" || name == "rim") rows(4, [&](double cx) { return round_ring(huge, cx); });
    if (name == "coast") rows(4, [&](double cx) { return coast_ring(huge, cx, random); });
    if (name == "cloud") rows(4, [&](double cx) { return disc(huge, cx, random); });
    if (name == "medium")
        rows(4096 / std::min<uint64_t>(scale, 64),
             [&](double cx) { return coast_ring(1024, cx, random); });
    if (name == "small")
        rows((uint64_t(1) << 18) / scale, [&](double cx) { return coast_ring(16, cx, random); });
    if (name == "groups")
        rows((uint64_t(1) << 18) / scale, [&](double cx) { return disc(16, cx, random); });
    if (name == "mixed") {
        rows((uint64_t(1) << 18) / scale, [&](double cx) { return coast_ring(16, cx, random); });
        w.rows.insert(w.rows.begin() + w.rows.size() / 2, coast_ring(huge, -4e12, random));
    }
    return w;
}

template <class Release, class Call>
std::vector<double> timed(int reps, Release release, Call call) {
    call();
    std::vector<double> ms;
    for (int i = 0; i < reps; ++i) {
        release();
        const auto t0 = std::chrono::steady_clock::now();
        call();
        ms.push_back(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count());
    }
    std::sort(ms.begin(), ms.end());
    return ms;
}

void report(const Workload& w, uint64_t vertices, const std::vector<double>& ms) {
    const double median = ms[ms.size() / 2];
    std::printf("%s rows=%llu vertices=%llu ms=%.3f min=%.3f max=%.3f Mvertex/s=%.1f\n",
                w.name.c_str(), (unsigned long long)w.rows.size(), (unsigned long long)vertices,
                median, ms.front(), ms.back(), double(vertices) / median / 1e3);
    std::fflush(stdout);
}

// Polygon rows (each ring closed); returns the rows compared.
uint64_t polygons(const Workload& w, int reps) {
    Fixture f(UINT64_C(32) << 30, UINT64_C(1) << 30);
    HostColumn column;
    uint64_t vertices = 0;
    for (const auto& points : w.rows) {
        Geometry g;
        g.family = 3;
        Ring ring;
        for (const auto& p : points) ring.push_back({p[0], p[1]});
        ring.push_back(ring.front());
        g.parts.push_back({ring});
        column.add(g);
        vertices += ring.size();
    }
    Handle in = f.upload(column);
    auto derive = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    derive.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL;
    derive.identity = identity(300);
    derive.cuda_context = f.native;
    derive.device_ordinal = f.ordinal;
    derive.producer_stream = reinterpret_cast<CUstream>(f.stream);
    checked(cudaStreamSynchronize(f.stream), "sync");
    Handle out;
    const auto release = [&] {
        cugeo_geometry_cuda_geometry_release(out.value);
        out.value = nullptr;
    };
    report(w, vertices, timed(reps, release, [&] {
               auto stats = descriptor<cugeo_geometry_cuda_stats>();
               check(cugeo_geometry_cuda_geometry_derive_device(f.context, in.value, &derive, &out.value,
                                                  &stats, &f.diagnostic),
                     f.diagnostic);
               checked(cudaStreamSynchronize(f.stream), "sync");
           }));
    const Rows rows = f.rows(out.value);
    for (uint64_t r = 0; r < w.rows.size(); ++r) {
        const auto& points = w.rows[r];
        const auto expected = hull(points);
        const auto actual = rows.polygons(r);
        expect(actual.size() == 1 && actual[0].size() == 1,
               w.name + ": row " + std::to_string(r) + " is one Polygon ring");
        const Ring& ring = actual[0][0];
        expect(ring.size() == expected.size() + 1,
               w.name + ": row " + std::to_string(r) + " has " + std::to_string(ring.size()) +
                   " ring vertices, the oracle " + std::to_string(expected.size() + 1));
        for (uint64_t k = 0; k <= expected.size(); ++k) {
            const auto& want = points[expected[k % expected.size()]];
            expect(ring[k].x == want[0] && ring[k].y == want[1],
                   w.name + ": row " + std::to_string(r) + " vertex " + std::to_string(k));
        }
    }
    return w.rows.size();
}

// Groups of Points, members in reverse row order; returns the groups compared.
uint64_t groups(const Workload& w, int reps) {
    Fixture f(UINT64_C(32) << 30, UINT64_C(1) << 30);
    std::vector<double> coordinates;
    std::vector<uint64_t> rows, offsets{0};
    for (const auto& points : w.rows) {
        const uint64_t first = coordinates.size() / 4;
        for (const auto& p : points) coordinates.insert(coordinates.end(), {p[0], p[1], 0, 0});
        for (uint64_t i = points.size(); i > 0; --i) rows.push_back(first + i - 1);
        offsets.push_back(rows.size());
    }
    const uint64_t count = coordinates.size() / 4;
    std::vector<uint8_t> states(count, CUGEO_GEOMETRY_CUDA_NONEMPTY), dimensions(count, CUGEO_GEOMETRY_CUDA_XY);
    auto input = descriptor<cugeo_geometry_cuda_geometry_desc>();
    input.kind = CUGEO_GEOMETRY_CUDA_POINT;
    input.rows = input.vertices = count;
    input.coordinate_stride_bytes = 32;
    input.coordinates = coordinates.data();
    input.coordinates_bytes = coordinates.size() * sizeof(double);
    input.states = states.data();
    input.states_bytes = count;
    input.dimensions = dimensions.data();
    input.dimensions_bytes = count;
    input.identity = identity(100);
    Handle in;
    check(cugeo_geometry_cuda_geometry_upload(f.context, &input, &in.value, &f.diagnostic), f.diagnostic);
    DeviceArray<uint64_t> device_rows(rows, f.stream), device_offsets(offsets, f.stream);
    auto members = descriptor<cugeo_geometry_cuda_cuda_grouped_point_rows_desc>();
    members.member_count = rows.size();
    members.point_rows = device_rows.data;
    members.point_rows_bytes = rows.size() * sizeof(uint64_t);
    members.group_count = w.rows.size();
    members.group_offsets = device_offsets.data;
    members.group_offsets_bytes = offsets.size() * sizeof(uint64_t);
    members.expected_point_identity = input.identity;
    members.cuda_context = f.native;
    members.device_ordinal = f.ordinal;
    members.producer_stream = reinterpret_cast<CUstream>(f.stream);
    checked(cudaStreamSynchronize(f.stream), "sync");
    cugeo_geometry_cuda_result* result = nullptr;
    const auto release = [&] {
        cugeo_geometry_cuda_result_release(result);
        result = nullptr;
    };
    report(w, rows.size(), timed(reps, release, [&] {
               check(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(f.context, in.value, &members,
                                                                   &result, nullptr,
                                                                   &f.diagnostic),
                     f.diagnostic);
               checked(cudaStreamSynchronize(f.stream), "sync");
           }));
    std::vector<double> areas(w.rows.size());
    std::vector<uint8_t> validity(w.rows.size());
    check(cugeo_geometry_cuda_result_copy_grouped_point_hull_areas_host(result, areas.data(), validity.data(),
                                                          areas.size(), &f.diagnostic),
          f.diagnostic);
    cugeo_geometry_cuda_result_release(result);
    for (uint64_t g = 0; g < w.rows.size(); ++g) {
        const auto& points = w.rows[g];
        const auto ring = hull(points);
        // The exact twice area in 128-bit integers, then the area contract's
        // bound gamma(h + 4) W L + h eta + 2u A* + eta, h counting the
        // closing vertex (contracts/grouped-point-hull-area.md).
        __int128 twice = 0;
        long double low_x = INFINITY, high_x = -INFINITY, low_y = INFINITY, high_y = -INFINITY;
        long double edges = 0;
        for (uint64_t k = 0; ring.size() >= 3 && k < ring.size(); ++k) {
            const auto& a = points[ring[k]];
            const auto& b = points[ring[(k + 1) % ring.size()]];
            twice += __int128(int64_t(a[0])) * int64_t(b[1]) - __int128(int64_t(b[0])) * int64_t(a[1]);
            low_x = std::min<long double>(low_x, a[0]);
            high_x = std::max<long double>(high_x, a[0]);
            low_y = std::min<long double>(low_y, a[1]);
            high_y = std::max<long double>(high_y, a[1]);
            edges += std::fabs((long double)b[0] - a[0]) + std::fabs((long double)b[1] - a[1]);
        }
        const long double exact = (long double)(twice < 0 ? -twice : twice) / 2;
        const long double u = 0x1p-53L, eta = 0x1p-1074L, h = ring.size() + 1;
        const long double side = ring.size() >= 3 ? std::max(high_x - low_x, high_y - low_y) : 0;
        const long double bound =
            (h + 4) * u / (1 - (h + 4) * u) * side * edges + (h + 1) * eta + 2 * u * exact;
        expect(validity[g] == 1 && std::fabs(areas[g] - exact) <= bound,
               w.name + ": group " + std::to_string(g) + " area " + std::to_string(areas[g]) +
                   ", the oracle's " + std::to_string(double(exact)));
    }
    return w.rows.size();
}

bool parse_reps(const char* text, int& out) {
    if (!std::isdigit(static_cast<unsigned char>(text[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (*end != '\0' || errno == ERANGE || value < 1 || value > INT_MAX) return false;
    out = int(value);
    return true;
}

const char* const kWorkloads[] = {"round", "coast", "medium", "small",
                                  "mixed", "rim",   "cloud",  "groups"};

int usage(const char* program) {
    std::fprintf(stderr, "usage: %s [--smoke | --reps N] [--only WORKLOAD]\n", program);
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    bool smoke = false, has_reps = false;
    int reps = 7;
    std::vector<std::string> names(std::begin(kWorkloads), std::end(kWorkloads));
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke") == 0) {
            smoke = true;
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            if (!parse_reps(argv[++i], reps)) return usage(argv[0]);
            has_reps = true;
        } else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
            const std::string name = argv[++i];
            if (std::find(names.begin(), names.end(), name) == names.end()) return usage(argv[0]);
            names = {name};
        } else {
            return usage(argv[0]);
        }
    }
    if (smoke && has_reps) return usage(argv[0]);
    try {
        uint64_t compared = 0;
        for (const auto& name : names) {
            const Workload w = workload(name, smoke ? 64 : 1);
            compared += w.grouped ? groups(w, smoke ? 1 : reps) : polygons(w, smoke ? 1 : reps);
        }
        expect(compared != 0, "no row compared");
        std::printf("%llu rows and groups match the oracle\n", (unsigned long long)compared);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
