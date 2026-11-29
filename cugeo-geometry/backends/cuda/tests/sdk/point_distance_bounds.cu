// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/point_threshold_ellipsoid.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {
using cugeo_geometry_cuda::geography::Point;
using cugeo_geometry_cuda::geography::PointDistanceBounds;
struct Pair { Point left, right; };
constexpr unsigned sequence = 3;

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
    std::exit(2);
}

__global__ void measure(const Pair* pairs, size_t count, PointDistanceBounds* bounds) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count * sequence) return;
    const double errors[] = {0., 1e-7, INFINITY};
    const Pair pair = pairs[i / sequence];
    bounds[i] = cugeo_geometry_cuda::geography::point_distance_bounds(pair.left, pair.right, errors[i % sequence]);
}

using cugeo_geometry_cuda::geography::threshold::Ball;
using cugeo_geometry_cuda::geography::threshold::DD;
using cugeo_geometry_cuda::geography::threshold::PrecisePoint;
struct PreciseCase {
    const char* name;
    PrecisePoint left, right;
    DD expected;
    double reference_error, max_error, radius;
    int within, rounded_within;
};
#include "precise_point_cases.hpp"

struct PreciseResult { Ball distance; PointDistanceBounds interval; int within, rounded_within; };
constexpr double precise_targets[] = {0., 1e-15, 1e-7, INFINITY};
constexpr size_t precise_sequence = 2*sizeof(precise_targets)/sizeof(*precise_targets);

__global__ void precise_measure(const PreciseCase* cases, size_t count, PreciseResult* out) {
    using namespace cugeo_geometry_cuda::geography::threshold;
    using cugeo_geometry_cuda::geography::PointWithin;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count*precise_sequence) return;
    const auto c = cases[i/precise_sequence];
    const double targets[] = {0., 1e-15, 1e-7, INFINITY};
    const double target = targets[i/2%4];
    const auto a = i%2 ? c.right : c.left, b = i%2 ? c.left : c.right;
    const Ball distance = ellipsoid_ball(a, b, target);
    const Ball rounded = ellipsoid_ball(Point{a.longitude.center.hi, a.latitude.center.hi},
                                        Point{b.longitude.center.hi, b.latitude.center.hi}, 0.);
    const double upper = __dadd_ru(__dadd_ru(distance.center.hi, distance.center.lo), distance.error);
    out[i] = {distance, {lower(distance), upper}, int(sign(subtract(exact(c.radius), distance))),
              int(sign(subtract(exact(c.radius), rounded)))};
}

unsigned check_precise() {
    constexpr size_t count = sizeof(precise_cases)/sizeof(*precise_cases);
    PreciseCase* in;
    PreciseResult* out;
    check(cudaMalloc(&in, sizeof(precise_cases)));
    check(cudaMalloc(&out, count*precise_sequence*sizeof(PreciseResult)));
    check(cudaMemcpy(in, precise_cases, sizeof(precise_cases), cudaMemcpyHostToDevice));
    precise_measure<<<(count*precise_sequence+63)/64, 64>>>(in, count, out);
    check(cudaGetLastError());
    std::vector<PreciseResult> results(count*precise_sequence);
    check(cudaMemcpy(results.data(), out, results.size()*sizeof(PreciseResult), cudaMemcpyDeviceToHost));
    check(cudaFree(out));
    check(cudaFree(in));
    unsigned failures = 0, limb_signs = 0, retained_signs = 0;
    double max_error = 0.;
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& c = precise_cases[i/precise_sequence];
        const double target = precise_targets[i/2%4];
        const auto r = results[i];
        const auto d = r.distance;
        const long double residual = (static_cast<long double>(d.center.hi)-c.expected.hi) +
                                      (static_cast<long double>(d.center.lo)-c.expected.lo);
        bool valid = std::isfinite(d.center.hi) && std::isfinite(d.center.lo) && std::isfinite(d.error) &&
                     d.error >= 0 && d.error <= target+c.max_error &&
                     std::fabs(residual) <= static_cast<long double>(d.error)+c.reference_error;
        if (c.within >= 0 && target == 0) {
            valid = valid && r.within == c.within && r.rounded_within == c.rounded_within;
            limb_signs += c.within != c.rounded_within;
            retained_signs += r.within != int(cugeo_geometry_cuda::geography::PointWithin::refine) &&
                              c.radius >= r.interval.lower && c.radius < r.interval.upper;
            max_error = std::fmax(max_error, d.error);
        }
        if (!valid && ++failures <= 10)
            std::fprintf(stderr, "%s order %zu: residual %.21Lg error %.17g, signs %d/%d expected %d/%d\n",
                c.name, i%2, residual, d.error, r.within, r.rounded_within, c.within, c.rounded_within);
    }
    if (limb_signs == 0 || retained_signs == 0) ++failures;
    std::printf("%zu PrecisePoint enclosures, %u low-limb radius changes, %u signs lost to binary64 intervals, "
                "max radius-case error %.17g m, %u failures\n",
                results.size(), limb_signs, retained_signs, max_error, failures);
    return failures;
}

struct InvalidCase { PrecisePoint left, right; };

__global__ void invalid_measure(const InvalidCase* cases, size_t count, Ball* out) {
    const size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count*precise_sequence) return;
    const auto c = cases[i/precise_sequence];
    const double targets[] = {0., 1e-15, 1e-7, INFINITY};
    out[i] = cugeo_geometry_cuda::geography::threshold::ellipsoid_ball(
        i%2 ? c.right : c.left, i%2 ? c.left : c.right, targets[i/2%4]);
}

unsigned check_invalid() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double huge = std::numeric_limits<double>::max();
    std::vector<InvalidCase> cases;
    for (int coordinate = 0; coordinate < 4; ++coordinate) {
        const double limit = coordinate%2 ? 90 : 180;
        for (const Ball invalid : {Ball{{nan, 0}, 0}, Ball{{0, nan}, 0}, Ball{{0, 0}, nan},
                Ball{{INFINITY, 0}, 0}, Ball{{0, INFINITY}, 0}, Ball{{0, 0}, INFINITY},
                Ball{{0, 0}, -0x1p-1074}, Ball{{huge, huge}, 0},
                Ball{{limit, 0x1p-60}, 0}, Ball{{-limit, -0x1p-60}, 0},
                Ball{{limit, 0}, 0x1p-60}, Ball{{-limit, 0}, 0x1p-60},
                Ball{{0, 0}, 1e6}}) {
            if (coordinate%2 == 0 && std::isfinite(invalid.error) && invalid.error > 0) continue;
            InvalidCase c{{{{2, 0}, 0}, {{20, 0}, 0}}, {{{22, 0}, 0}, {{25, 0}, 0}}};
            Ball* coordinates[] = {&c.left.longitude, &c.left.latitude, &c.right.longitude, &c.right.latitude};
            *coordinates[coordinate] = invalid;
            cases.push_back(c);
        }
    }
    InvalidCase* in;
    Ball* out;
    check(cudaMalloc(&in, cases.size()*sizeof(InvalidCase)));
    check(cudaMalloc(&out, cases.size()*precise_sequence*sizeof(Ball)));
    check(cudaMemcpy(in, cases.data(), cases.size()*sizeof(InvalidCase), cudaMemcpyHostToDevice));
    invalid_measure<<<(cases.size()*precise_sequence+63)/64, 64>>>(in, cases.size(), out);
    check(cudaGetLastError());
    std::vector<Ball> results(cases.size()*precise_sequence);
    check(cudaMemcpy(results.data(), out, results.size()*sizeof(Ball), cudaMemcpyDeviceToHost));
    check(cudaFree(in));
    check(cudaFree(out));
    unsigned failures = 0;
    // point-geography.md: invalid centers/intervals require the full conservative Ball.
    for (size_t i = 0; i < results.size(); ++i) {
        const auto d = results[i];
        if (d.center.hi == 10500000 && d.center.lo == 0 && d.error == 10500000) continue;
        if (++failures <= 10) std::fprintf(stderr, "invalid case %zu order %zu: %.17g + %.17g +/- %.17g\n",
            i/precise_sequence, i%2, d.center.hi, d.center.lo, d.error);
    }
    std::printf("%zu invalid-input enclosures, %u failures\n", results.size(), failures);
    return failures;
}

}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream input(argv[1]);
    std::vector<Pair> pairs;
    std::vector<long double> expected;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream row(line);
        std::string fields[5], extra;
        if (!(row >> fields[0] >> fields[1] >> fields[2] >> fields[3] >> fields[4]) || row >> extra)
            return 2;
        Pair pair{};
        double* coordinates[] = {&pair.left.longitude, &pair.left.latitude, &pair.right.longitude, &pair.right.latitude};
        char* end;
        for (unsigned i = 0; i < 4; ++i) {
            *coordinates[i] = std::strtod(fields[i].c_str(), &end);
            if (end != fields[i].c_str() + fields[i].size() || !std::isfinite(*coordinates[i])) return 2;
        }
        const long double meters = std::strtold(fields[4].c_str(), &end);
        if (end != fields[4].c_str() + fields[4].size() || !std::isfinite(meters) || meters < 0) return 2;
        expected.push_back(meters);
        pairs.push_back(pair);
    }
    if (!input.eof() || pairs.empty()) return 2;
    Pair* in;
    PointDistanceBounds* out;
    std::vector<PointDistanceBounds> bounds(pairs.size() * sequence);
    check(cudaMalloc(&in, pairs.size() * sizeof(Pair)));
    check(cudaMalloc(&out, bounds.size() * sizeof(PointDistanceBounds)));
    check(cudaMemcpy(in, pairs.data(), pairs.size() * sizeof(Pair), cudaMemcpyHostToDevice));
    measure<<<(bounds.size() + 63) / 64, 64>>>(in, pairs.size(), out);
    check(cudaGetLastError());
    check(cudaMemcpy(bounds.data(), out, bounds.size() * sizeof(PointDistanceBounds), cudaMemcpyDeviceToHost));
    check(cudaFree(in));
    check(cudaFree(out));

    unsigned failures = 0;
    for (size_t i = 0; i < bounds.size(); ++i) {
        const auto interval = bounds[i];
        const auto meters = expected[i / sequence];
        if (interval.lower >= 0. && interval.upper <= 21000000. &&
            interval.lower <= meters && meters <= interval.upper) continue;
        if (++failures <= 10)
            std::fprintf(stderr, "row %zu target %zu: [%0.17g, %0.17g] misses %0.21Lg\n",
                         i / sequence, i % sequence, interval.lower, interval.upper, meters);
    }
    failures += check_precise();
    failures += check_invalid();
    std::printf("%zu WGS84 Point enclosures, %u failures\n", bounds.size(), failures);
    return failures != 0;
}
