// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Times cugeo_geometry_cuda_geometry_derive_device (buffer, distance 0.1, 8 quadrant
// segments) per call, the previous call's output released outside the
// timed window, and reports the memory and host reads each call costs.
//
// usage: cugeo_geometry_cuda_buffer_throughput [--smoke | --reps N] [--only WORKLOAD]
//                                       [--offset X,Y]
// Workloads, each in a context of its own (rows x vertices per ring):
//   small      64 octagons, every row: the fixed cost of a call;
//   octagons   60000 octagons: every row, and 8 selected rows;
//   polygons   2000 polygons of 500 vertices: every row, and 8 selected rows;
//   far        the polygons moved by (1e7, 1e7), or by --offset X,Y: the
//              same shapes at large magnitude;
//   large      4 polygons of 2^20 vertices;
//   ring       1 polygon of 2^22 vertices;
//   skewed     2048 triangles with 1 polygon of 2^22 - 1 vertices among
//              them (rings of 4 and 2^22 stored vertices): one long ring
//              in a column of short ones;
//   zigzag     1 LineString of 100000 vertices whose buffer overlaps itself
//              (segments 0.01 long, 0.05 high, distance 0.1);
//   sectorN    2000 sectors of radius 1 about the origin, each turned by
//              2 pi / 2000 from the last, whose arcs of 3000 vertices space
//              the offset arc's candidates N to a minimum vertex distance
//              (distance * 1e-4): short dense runs of the curve filter.
//              sector6, sector33, sector200 and sector1500 run by default;
//              --only takes any N in [1, 10^6].
// --smoke runs smaller forms of each once; --reps N (N >= 1, default 7) times
// N calls; --only runs one workload. A malformed or out-of-range N, --smoke
// with --reps, an unknown or empty workload name, or an offset that is not
// two finite numbers exits 2 before any workload is built. Prints one line
// per workload and selection, each in a fresh context: label, the median,
// min and max wall milliseconds of N timed calls after one warm call,
// input=<the context's owned bytes after the upload>, then over those bytes
// peak=<the context's owned_device_peak_bytes after the first call less the
// input> (output included; owned bytes count whole allocation granules) and
// scratch=<the call's scratch high-water mark, output excluded>, then
// d2h=<bytes downloaded> and reads=<scalar reads> of the last call
// (cugeo_geometry_cuda_stats).
//
// Oracle: every selected row's area lies between the area of the exact
// buffer of its input (polygon area, plus perimeter times distance, plus
// pi distance^2) less 2% of pi distance^2 (the curves' chords) and that
// exact area; a zigzag's area between its horizontal extent times twice
// the distance and its box grown by the distance. Any other row must be NULL.
// A mismatch, refused call or empty comparison exits 1.
#include "tests/sdk/overlay_fixture.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <numeric>

using namespace overlay_fixture;

namespace {

constexpr double kDistance = 0.1;

struct Shape {
    Geometry geometry;
    double low, high;  // the oracle's area bounds
};

// A convex counter-clockwise ring about (cx, cy), closed here.
Shape convex(Ring ring, double cx, double cy) {
    ring.push_back(ring.front());
    double twice = 0, perimeter = 0;
    for (size_t i = 0; i + 1 < ring.size(); ++i) {
        twice += (ring[i].x - cx) * (ring[i + 1].y - cy) - (ring[i + 1].x - cx) * (ring[i].y - cy);
        perimeter += std::hypot(ring[i + 1].x - ring[i].x, ring[i + 1].y - ring[i].y);
    }
    const double disc = M_PI * kDistance * kDistance;
    const double exact = std::fabs(twice) / 2 + perimeter * kDistance + disc;
    Shape s{{}, exact - 0.02 * disc, exact * (1 + 1e-9)};
    s.geometry.family = 3;
    s.geometry.parts.push_back({ring});
    return s;
}

Shape polygon(double cx, double cy, int n) {
    Ring ring;
    for (int i = 0; i < n; ++i) {
        const double t = 2 * M_PI * i / n;
        ring.push_back({cx + std::cos(t), cy + std::sin(t)});
    }
    return convex(ring, cx, cy);
}

// The sector of radius 1 about the origin from angle `start`, whose arc of
// n vertices puts the offset arc's (radius 1 + distance) candidates `per`
// to a minimum distance.
Shape sector(double start, int n, double per) {
    const double step = (kDistance * 1e-4) / per / (1 + kDistance);
    Ring ring{{0, 0}};
    for (int i = 0; i < n; ++i)
        ring.push_back({std::cos(start + step * i), std::sin(start + step * i)});
    return convex(ring, 0, 0);
}

Shape zigzag(int n) {
    Ring line;
    for (int i = 0; i < n; ++i) line.push_back({0.01 * i, (i % 2) * 0.05});
    const double width = line.back().x + 2 * kDistance, height = 0.05 + 2 * kDistance;
    Shape s{{}, 0.01 * (n - 1) * 2 * kDistance, width * height};
    s.geometry.family = 2;
    s.geometry.parts.push_back({line});
    return s;
}

struct Workload {
    std::string name;
    std::vector<Shape> shapes;
    bool selections;  // also time 8 selected rows
};

std::vector<Shape> polygons(uint64_t rows, int vertices, double x = 0, double y = 0) {
    std::vector<Shape> out;
    const uint64_t side = uint64_t(std::ceil(std::sqrt(double(rows))));
    for (uint64_t i = 0; i < rows; ++i)
        out.push_back(polygon(x + double(i % side) * 3, y + double(i / side) * 3, vertices));
    return out;
}

uint64_t owned_peak(Fixture& f, uint64_t* owned = nullptr) {
    auto info = descriptor<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(f.context, &info, &f.diagnostic), f.diagnostic);
    if (owned) *owned = info.owned_device_bytes;
    return info.owned_device_peak_bytes;
}

// One selection of a workload in a context of its own. Returns the number
// of rows compared with the oracle; throws on a mismatch.
uint64_t bench(const Workload& w, const char* selection, int reps, uint64_t device_bytes) {
    Fixture f(device_bytes, UINT64_C(1) << 30);
    HostColumn column;
    for (const auto& s : w.shapes) column.add(s.geometry);
    const uint64_t rows = w.shapes.size();
    std::vector<uint8_t> mask(rows, 1);
    if (std::strcmp(selection, "selected") == 0) {
        std::fill(mask.begin(), mask.end(), 0);
        for (uint64_t i = 0; i < std::min<uint64_t>(8, rows); ++i)
            mask[i * std::max<uint64_t>(rows / 8, 1)] = 1;
    }
    Handle in = f.upload(column);
    DeviceArray<uint8_t> selected(mask, f.stream);
    auto buffer = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    buffer.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER;
    buffer.distance = kDistance;
    buffer.quadrant_segments = 8;
    buffer.identity = identity(300);
    buffer.cuda_context = f.native;
    buffer.device_ordinal = f.ordinal;
    buffer.producer_stream = reinterpret_cast<CUstream>(f.stream);
    buffer.selected = selected.data;
    buffer.selected_bytes = rows;
    checked(cudaStreamSynchronize(f.stream), "sync");
    Handle out;
    cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
    auto release = [&] {
        cugeo_geometry_cuda_geometry_release(out.value);
        out.value = nullptr;
    };
    auto call = [&] {
        stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_geometry_derive_device(f.context, in.value, &buffer, &out.value, &stats,
                                           &f.diagnostic),
              f.diagnostic);
        checked(cudaStreamSynchronize(f.stream), "sync");
    };
    uint64_t input = 0;
    owned_peak(f, &input);
    call();
    const uint64_t peak = owned_peak(f) - input;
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
    std::printf("%s/%s %.3f %.3f %.3f input=%.1fMiB peak=%.3f scratch=%.3f d2h=%llu "
                "reads=%llu\n",
                w.name.c_str(), selection, ms[ms.size() / 2], ms.front(), ms.back(),
                double(input) / (1 << 20), double(peak) / double(input),
                double(stats.scratch_bytes) / double(input), (unsigned long long)stats.d2h_bytes,
                (unsigned long long)stats.scalar_reads);
    std::fflush(stdout);

    const auto states = f.rows(out.value).states;
    const auto areas = f.measure<double>(out.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, rows);
    uint64_t compared = 0;
    for (uint64_t i = 0; i < rows; ++i) {
        const bool read = mask[i] != 0;
        const bool ok = read ? states[i] == 2 && areas[i] >= w.shapes[i].low &&
                                   areas[i] <= w.shapes[i].high
                             : states[i] == 0;
        if (!ok)
            throw std::runtime_error(w.name + "/" + selection + ": row " + std::to_string(i) +
                                     " area " + std::to_string(areas[i]) +
                                     " outside the oracle's bounds");
        compared += read;
    }
    return compared;
}

// A whole decimal argument in [1, INT_MAX].
bool parse_reps(const char* text, int& out) {
    if (!std::isdigit(static_cast<unsigned char>(text[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (*end != '\0' || errno == ERANGE || value < 1 || value > INT_MAX) return false;
    out = int(value);
    return true;
}

const char* const kWorkloads[] = {"small",     "octagons", "polygons", "far",
                                  "large",     "ring",     "skewed",   "zigzag",
                                  "sector6",   "sector33", "sector200", "sector1500"};

// Two finite numbers "X,Y".
bool parse_offset(const char* text, double& x, double& y) {
    char* end = nullptr;
    x = std::strtod(text, &end);
    if (end == text || *end != ',') return false;
    const char* rest = end + 1;
    y = std::strtod(rest, &end);
    return end != rest && *end == '\0' && std::isfinite(x) && std::isfinite(y);
}

// N of a workload named sectorN, N in [1, 10^6]; 0 for any other name.
int sector_density(const char* name) {
    if (std::strncmp(name, "sector", 6) != 0) return 0;
    int n = 0;
    return parse_reps(name + 6, n) && n <= 1000000 ? n : 0;
}

// The workload `name` (one of kWorkloads or sectorN), its sizes divided by
// `scale`, "far" moved by (far_x, far_y).
Workload workload(const std::string& name, int scale, double far_x, double far_y) {
    if (const int per = sector_density(name.c_str())) {
        std::vector<Shape> shapes;
        const uint64_t rows = 2000 / scale;
        for (uint64_t i = 0; i < rows; ++i)
            shapes.push_back(sector(2 * M_PI * double(i) / double(rows), 3000, per));
        return {name, shapes, false};
    }
    if (name == "small") return {name, polygons(64, 8), false};
    if (name == "octagons") return {name, polygons(60000 / scale, 8), true};
    if (name == "polygons") return {name, polygons(2000 / scale, 500), true};
    if (name == "far") return {name, polygons(2000 / scale, 500, far_x, far_y), true};
    if (name == "large") return {name, polygons(4, (1 << 20) / scale), false};
    if (name == "ring") return {name, polygons(1, (1 << 22) / scale), false};
    if (name == "skewed") {
        std::vector<Shape> shapes = polygons(2048 / scale, 3);
        shapes.insert(shapes.begin() + shapes.size() / 2, polygon(-3, -3, (1 << 22) / scale - 1));
        return {name, shapes, false};
    }
    return {name, {zigzag(100000 / scale)}, false};
}

int usage(const char* program) {
    std::fprintf(stderr, "usage: %s [--smoke | --reps N] [--only WORKLOAD] [--offset X,Y]\n",
                 program);
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    bool smoke = false, has_reps = false;
    int reps = 7;
    std::string only;
    bool has_only = false;
    double far_x = 1e7, far_y = 1e7;
    for (int i = 1; i < argc; ++i) {
        const char* option = argv[i];
        if (std::strcmp(option, "--smoke") == 0) {
            smoke = true;
            continue;
        }
        if (std::strcmp(option, "--offset") == 0) {
            if (i + 1 >= argc || !parse_offset(argv[++i], far_x, far_y)) return usage(argv[0]);
            continue;
        }
        const bool is_reps = std::strcmp(option, "--reps") == 0;
        if ((!is_reps && std::strcmp(option, "--only") != 0) || i + 1 >= argc)
            return usage(argv[0]);
        const char* value = argv[++i];
        if (is_reps) {
            if (!parse_reps(value, reps)) return usage(argv[0]);
            has_reps = true;
            continue;
        }
        if (!sector_density(value) &&
            std::none_of(std::begin(kWorkloads), std::end(kWorkloads),
                         [&](const char* name) { return std::strcmp(name, value) == 0; })) {
            std::fprintf(stderr, "unknown workload '%s'\n", value);
            return usage(argv[0]);
        }
        only = value;
        has_only = true;
    }
    if (smoke && has_reps) return usage(argv[0]);
    const int scale = smoke ? 16 : 1;
    try {
        uint64_t compared = 0;
        std::vector<std::string> names(std::begin(kWorkloads), std::end(kWorkloads));
        if (has_only) names = {only};
        for (const auto& name : names) {
            const Workload w = workload(name, scale, far_x, far_y);
            for (const char* selection : {"all", "selected"})
                if (w.selections || std::strcmp(selection, "all") == 0)
                    compared += bench(w, selection, smoke ? 1 : reps,
                                      smoke ? UINT64_C(2) << 30 : UINT64_C(16) << 30);
        }
        if (compared == 0) throw std::runtime_error("no row compared");
        std::printf("%llu rows within the oracle's bounds\n", (unsigned long long)compared);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
