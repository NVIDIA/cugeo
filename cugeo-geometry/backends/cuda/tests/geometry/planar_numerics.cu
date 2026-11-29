// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the oracle test of the planar primitives
// (src/geometry/planar_numerics.cuh) and the error-free transformations
// (src/geometry/double_double.cuh) against host models written from their
// contracts over exact dyadic arithmetic (exact_dyadic.hpp):
// - single operations and distance: the host's unfused binary64 bits;
// - two_sum, two_diff and two_product: the host's binary64 sum, difference
//   or product as hi, then hi + lo exact (two_sum and two_diff: whenever lo
//   is finite, lo +0 when hi is exact, a lo that is not finite only for an
//   operand of at least 2^1023, and the header's two threshold examples;
//   two_product within 2^-1075 below the exponent sum -970), NaN or -hi lo
//   past the binary64 range, on special values, any two exponents, close
//   exponents, opposite signs at the overflow threshold and the exponent sum
//   -970; quick_two_sum, not error-free when |a| < |b|, is a control the
//   two_sum check must reject;
// - orientation: the exact sign on random, near-collinear, shared-vertex,
//   subnormal, near-largest-finite and widely spread inputs, 0 on NaN and
//   infinite ones, negated by a swap and kept by a rotation;
// - point_to_segment: distance() to an end bit for bit where p projects
//   clearly beyond it, the perpendicular distance within 8 eps |p - a|
//   otherwise, NaN;
// - intersect: every pair of segments with endpoints on a 4 x 4 grid
//   (disjoint, touching, T-junctions, collinear overlap in every
//   arrangement, zero-length segments), with +0 or -0 ordinates, on the
//   grid, off it (2^20 + x 2^-30), scaled to 2^1020 and to subnormals:
//   count, proper and copied points bit for bit against the contract's
//   classification; the same pairs with one ordinate NaN or infinite: count
//   and proper, collinear points bit for bit, the same bits on every run;
// - proper crossings (those of the grid, random ones at extents 2^-1060 to
//   2^1000, at the origin and far from it, at angles down to 2^-60,
//   crossings whose binary64 determinant cancels to zero, and pairs whose
//   double-double computation cannot meet its bound: overflowing
//   differences, a much shorter segment, a sine below 2^-48): the point lies
//   in both closed boxes, keeps its bits and flag when the segments are
//   exchanged or reversed, and is within 1 ulp plus 4 eps S of the exact
//   point (S the largest |ordinate|; plus one subnormal spacing); a point
//   flagged extended is faithful, and so is every kExtended point; any other
//   double-double point has a sine of at least 2^-49 and is within 1 ulp
//   plus 2^-98 S / sine; the unsafe pairs are flagged;
// - line_intersection within 32 eps S / sine of the exact point of random
//   crossings, false on parallel and collinear lines;
// - counterclockwise, and counterclockwise_at the host's peak, against a
//   host model of the rule (the exact turn at the greatest point by y, x,
//   index, between its nearest distinct neighbours) on degenerate,
//   non-simple and NaN rings, and against the exact signed area on simple
//   rings, rotated, reversed, with repeated points, off the grid and scaled
//   past the area's overflow;
// - along_compare against the lexicographic order along the travel, and
//   against the order of points along one segment;
// - RayCrossings folded forward, backward and in two parts against an exact
//   crossing-number test on the simple rings and rings with a NaN vertex,
//   on and off the grid, and test points with a NaN or infinite ordinate.
// Tier: every merge, memcheck included.
// Does not own: noding_precision (region_union_snap.cu) or the callers'
// use of the primitives (the noding, ring, buffer and validity suites).

#include "src/geometry/planar_numerics.cuh"

#include "buffer_fixture.hpp"
#include "exact_dyadic.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace planar = cugeo_geometry_cuda::geometry::planar;
using planar::Point;
using buffer_fixture::DeviceArray;

constexpr double kEps = 0x1p-52;

int failures = 0;
uint64_t checks = 0;

std::string describe(const std::string& what) { return what; }
template <class F>
auto describe(F&& what) -> decltype(std::string(what())) {
    return what();
}

// `what` is a message or a function returning one, called on failure only.
template <class What>
void expect(bool ok, What&& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 40) std::fprintf(stderr, "FAILED: %s\n", describe(what).c_str());
}

std::string show(double v) {
    char text[64];
    std::snprintf(text, sizeof text, "%a", v);
    return text;
}
std::string show(Point p) { return "(" + show(p.x) + ", " + show(p.y) + ")"; }

bool same_bits(double a, double b) {
    uint64_t x = 0, y = 0;
    std::memcpy(&x, &a, sizeof x);
    std::memcpy(&y, &b, sizeof y);
    return x == y;
}
bool same_bits(Point a, Point b) { return same_bits(a.x, b.x) && same_bits(a.y, b.y); }
bool equal(Point a, Point b) { return a.x == b.x && a.y == b.y; }

void check(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "FAILED: %s: %s\n", what, cudaGetErrorString(status));
    std::exit(1);
}

uint32_t blocks(uint64_t n) { return uint32_t((n + 255) / 256); }
void finish(const char* what) {
    check(cudaGetLastError(), what);
    check(cudaDeviceSynchronize(), what);
}

struct Random {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    double unit() { return double(next() >> 11) * 0x1p-53; }
    double symmetric() { return 2.0 * unit() - 1.0; }
    int below(int n) { return int(next() % uint64_t(n)); }
    // A random sign and 53-bit significand at binary exponent e.
    double at(int e) { return (next() & 1 ? -1.0 : 1.0) * std::ldexp(1.0 + unit(), e); }
};

using exact_dyadic::approximate;
using exact_dyadic::Exact;
using exact_dyadic::exact;
using exact_dyadic::magnitude_of;

Exact cross(Point o, Point a, Point b) { return exact_dyadic::cross(o.x, o.y, a.x, a.y, b.x, b.y); }

int exact_orientation(Point p1, Point p2, Point q) { return cross(p1, p2, q).sign; }

// ---- single operations and distance ----

struct Pair {
    double a, b;
};
struct Ops {
    double add, sub, mul, div, root, distance;
};

__global__ void ops_kernel(const Pair* in, uint64_t n, Ops* out) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double a = in[i].a, b = in[i].b;
    out[i] = {planar::add(a, b), planar::sub(a, b), planar::mul(a, b), planar::div(a, b),
              planar::root(a), planar::distance({a, b}, {b, -a})};
}

double host_distance(Point a, Point b) {
    const double dx = a.x - b.x, dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

bool same_value(double device, double host) {
    return std::isnan(host) ? std::isnan(device) : same_bits(device, host);
}

void test_operations() {
    const double special[] = {0.0,     -0.0,     1.0,     -1.0,         3.0,        0.1,
                              INFINITY, -INFINITY, NAN,    DBL_MIN,      DBL_TRUE_MIN, DBL_MAX,
                              -DBL_MAX, 1e154,    1e-160, 0x1.fffffffffffffp-1};
    std::vector<Pair> in;
    for (const double a : special)
        for (const double b : special) in.push_back({a, b});
    Random random{1};
    for (int k = 0; k < 20000; ++k) in.push_back({random.at(random.below(2098) - 1074), random.at(random.below(2098) - 1074)});
    for (int k = 0; k < 20000; ++k) in.push_back({random.at(random.below(40) - 20), random.at(random.below(40) - 20)});
    DeviceArray<Pair> device_in(in);
    DeviceArray<Ops> device_out(in.size());
    ops_kernel<<<blocks(in.size()), 256>>>(device_in.data, in.size(), device_out.data);
    finish("ops_kernel");
    const std::vector<Ops> out = device_out.host();
    for (size_t i = 0; i < in.size(); ++i) {
        const double a = in[i].a, b = in[i].b;
        const auto at = [&](const char* op) { return std::string(op) + " at (" + show(a) + ", " + show(b) + ")"; };
        expect(same_value(out[i].add, a + b) && same_value(planar::add(a, b), a + b), [&] { return at("add"); });
        expect(same_value(out[i].sub, a - b) && same_value(planar::sub(a, b), a - b), [&] { return at("sub"); });
        expect(same_value(out[i].mul, a * b) && same_value(planar::mul(a, b), a * b), [&] { return at("mul"); });
        expect(same_value(out[i].div, a / b) && same_value(planar::div(a, b), a / b), [&] { return at("div"); });
        expect(same_value(out[i].root, std::sqrt(a)), [&] { return at("root"); });
        expect(same_value(out[i].distance, host_distance({a, b}, {b, -a})), [&] { return at("distance"); });
    }
}

// ---- error-free transformations ----

struct Eft {
    planar::Dd sum, difference, product;
};

struct TwoSum {
    __device__ planar::Dd operator()(double a, double b) const { return planar::two_sum(a, b); }
};
// Exact only when |a| >= |b|: the control the two_sum check must reject.
struct QuickTwoSum {
    __device__ planar::Dd operator()(double a, double b) const {
        return planar::detail::quick_two_sum(a, b);
    }
};

template <class Sum>
__global__ void eft_kernel(const Pair* in, uint64_t n, Sum sum, Eft* out) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = {sum(in[i].a, in[i].b), planar::two_diff(in[i].a, in[i].b),
              planar::two_product(in[i].a, in[i].b)};
}

template <class Sum>
std::vector<Eft> run_eft(const std::vector<Pair>& in, Sum sum) {
    DeviceArray<Pair> device_in(in);
    DeviceArray<Eft> device_out(in.size());
    eft_kernel<<<blocks(in.size()), 256>>>(device_in.data, in.size(), sum, device_out.data);
    finish("eft_kernel");
    return device_out.host();
}

bool exactly(const Exact& a, const Exact& b) { return (a - b).sign == 0; }

// two_sum's contract (double_double.cuh): hi = fl(a + b); a finite lo
// certifies hi + lo == a + b exactly, +0 when hi is exact; lo is not finite
// only after an overflow, which needs a non-finite hi or |a| or |b| at least
// 2^1023; a non-finite hi gives a NaN lo. two_diff's is two_sum's for a - b.
bool sum_holds(double a, double b, planar::Dd s) {
    const double hi = a + b;
    if (!same_value(s.hi, hi)) return false;
    if (!std::isfinite(hi)) return std::isnan(s.lo);
    if (!std::isfinite(s.lo)) return std::fmax(std::fabs(a), std::fabs(b)) >= 0x1p1023;
    if (!exactly(exact(s.hi) + exact(s.lo), exact(a) + exact(b))) return false;
    return exactly(exact(hi), exact(a) + exact(b)) ? same_bits(s.lo, 0.0) : true;
}

// two_product's contract: hi = fl(a b); for finite operands, lo = -hi when hi
// overflows, hi + lo == a b exactly when ilogb(a) + ilogb(b) >= -970, and
// within 2^-1075 of it below that.
bool product_holds(Pair p, planar::Dd s) {
    const double hi = p.a * p.b;
    if (!same_value(s.hi, hi)) return false;
    if (!std::isfinite(p.a) || !std::isfinite(p.b)) return true;
    if (std::isinf(hi)) return same_bits(s.lo, -hi);
    if (!std::isfinite(s.lo)) return false;
    const Exact error = exact(s.hi) + exact(s.lo) - exact(p.a) * exact(p.b);
    if (p.a == 0.0 || p.b == 0.0 || std::ilogb(p.a) + std::ilogb(p.b) >= -970) return error.sign == 0;
    return (magnitude_of(error) * exact(2.0) - exact(DBL_TRUE_MIN)).sign <= 0;
}

void test_error_free_transformations() {
    const double special[] = {0.0,      -0.0,      1.0,     -1.0,         3.0,          0.1,
                              INFINITY, -INFINITY, NAN,     DBL_MIN,      DBL_TRUE_MIN, -DBL_TRUE_MIN,
                              DBL_MAX,  -DBL_MAX,  0x1p1023, 0x1.fffffffffffffp-1, 0x1p-537, 0x1p-485};
    std::vector<Pair> in;
    for (const double a : special)
        for (const double b : special) in.push_back({a, b});
    Random random{11};
    // Any two exponents, the far ends of the range and the subnormals included.
    for (int k = 0; k < 20000; ++k)
        in.push_back({random.at(random.below(2098) - 1074), random.at(random.below(2098) - 1074)});
    // Close exponents, where sums cancel and lo carries the low bits.
    for (int k = 0; k < 20000; ++k) {
        const int e = random.below(2000) - 1000;
        in.push_back({random.at(e), random.at(e + random.below(60) - 30)});
    }
    // Next to the overflow threshold, with either sign.
    for (int k = 0; k < 2000; ++k) in.push_back({random.at(1023), random.at(1023 - random.below(60))});
    // Opposite signs at the overflow threshold, where fl(a + b) is finite and
    // an intermediate operation can overflow.
    for (int k = 1; k <= 64; ++k)
        for (const double big : {DBL_MAX, -DBL_MAX}) {
            in.push_back({-std::copysign(k * 0x1p969, big), big});
            in.push_back({big, -std::copysign(k * 0x1p969, big)});
        }
    // Products around the exponent sum -970 where two_product stops being exact.
    for (int k = 0; k < 4000; ++k) {
        const int e = random.below(1000) - 500;
        in.push_back({random.at(e), random.at(-970 - e + random.below(8) - 4)});
    }

    const std::vector<Eft> out = run_eft(in, TwoSum{});
    for (size_t i = 0; i < in.size(); ++i) {
        const auto at = [&](const char* op) {
            return std::string(op) + " at (" + show(in[i].a) + ", " + show(in[i].b) + ")";
        };
        expect(sum_holds(in[i].a, in[i].b, out[i].sum), [&] { return at("two_sum"); });
        expect(sum_holds(in[i].a, -in[i].b, out[i].difference), [&] { return at("two_diff"); });
        expect(product_holds(in[i], out[i].product), [&] { return at("two_product"); });
    }

    // double_double.cuh's threshold examples: finite hi, an overflowed
    // intermediate operation, so a lo that is not finite.
    const std::vector<Pair> threshold = {{-0x1.8p971, DBL_MAX}, {-0x1.8p971, -DBL_MAX}};
    const std::vector<Eft> at_threshold = run_eft(threshold, TwoSum{});
    expect(std::isfinite(at_threshold[0].sum.hi) && !std::isfinite(at_threshold[0].sum.lo),
           "two_sum(-0x1.8p971, DBL_MAX) overflows an intermediate operation");
    expect(std::isfinite(at_threshold[1].difference.hi) && !std::isfinite(at_threshold[1].difference.lo),
           "two_diff(-0x1.8p971, -DBL_MAX) overflows an intermediate operation");
    for (size_t i = 0; i < threshold.size(); ++i) {
        expect(sum_holds(threshold[i].a, threshold[i].b, at_threshold[i].sum), "two_sum at the threshold");
        expect(sum_holds(threshold[i].a, -threshold[i].b, at_threshold[i].difference), "two_diff at the threshold");
    }

    const std::vector<Eft> control = run_eft(in, QuickTwoSum{});
    size_t rejected = 0;
    for (size_t i = 0; i < in.size(); ++i) rejected += !sum_holds(in[i].a, in[i].b, control[i].sum);
    expect(rejected != 0, "the two_sum check rejects quick_two_sum, which is not error-free when |a| < |b|");
}

// ---- orientation ----

struct Six {
    double v[6];
};

__global__ void orientation_kernel(const Six* in, uint64_t n, int* out) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* v = in[i].v;
    out[i] = planar::orientation_index(v[0], v[1], v[2], v[3], v[4], v[5]);
}

std::vector<int> orientations(const std::vector<Six>& in) {
    DeviceArray<Six> device_in(in);
    DeviceArray<int> device_out(in.size());
    orientation_kernel<<<blocks(in.size()), 256>>>(device_in.data, in.size(), device_out.data);
    finish("orientation_kernel");
    return device_out.host();
}

void test_orientation() {
    Random random{2};
    std::vector<Six> base;
    const auto add = [&](double a, double b, double c, double d, double e, double f) {
        base.push_back({{a, b, c, d, e, f}});
    };
    // Random at one scale, and across the whole range.
    for (int k = 0; k < 4000; ++k) {
        const int e = random.below(60) - 30;
        add(random.at(e), random.at(e), random.at(e), random.at(e), random.at(e), random.at(e));
    }
    for (int k = 0; k < 4000; ++k) {
        double v[6];
        for (double& x : v) x = random.at(random.below(2098) - 1074);
        add(v[0], v[1], v[2], v[3], v[4], v[5]);
    }
    // Near-collinear: q rounded from a point of the line, then moved by up
    // to two ulps, at ordinary, subnormal and near-largest scales.
    for (const int e : {0, 40, -1060, -1040, 1000, 1022}) {
        for (int k = 0; k < 1500; ++k) {
            const double p1x = random.at(e - random.below(3)), p1y = random.at(e - random.below(3));
            const double p2x = random.at(e - random.below(3)), p2y = random.at(e - random.below(3));
            const double t = random.unit();
            double qx = p1x + t * (p2x - p1x), qy = p1y + t * (p2y - p1y);
            if (!std::isfinite(qx) || !std::isfinite(qy)) {
                qx = p1x * 0.5 + p2x * 0.5;
                qy = p1y * 0.5 + p2y * 0.5;
            }
            for (int step = random.below(5) - 2; step != 0; step += step > 0 ? -1 : 1)
                qx = std::nextafter(qx, step > 0 ? INFINITY : -INFINITY);
            add(p1x, p1y, p2x, p2y, qx, qy);
        }
    }
    // Integer multiples of 2^-1074 and of 2^970: exactly collinear and
    // one-unit turns where every product underflows or overflows.
    for (const double unit : {DBL_TRUE_MIN, 0x1p970}) {
        for (int k = 0; k < 500; ++k) {
            const double ax = random.below(64) - 32, ay = random.below(64) - 32;
            const double dx = random.below(16) - 8, dy = random.below(16) - 8;
            const double s = random.below(4) - 1, nudge = random.below(3) - 1;
            add(ax * unit, ay * unit, (ax + dx) * unit, (ay + dy) * unit, (ax + s * dx + nudge) * unit,
                (ay + s * dy) * unit);
        }
    }
    // Shared vertices and repeated points.
    for (int k = 0; k < 500; ++k) {
        const int e = random.below(2000) - 1000;
        const double a = random.at(e), b = random.at(e), c = random.at(e), d = random.at(e);
        add(a, b, c, d, a, b);
        add(a, b, c, d, c, d);
        add(a, b, a, b, c, d);
    }
    // Non-finite: one ordinate NaN or infinite.
    const double odd[] = {NAN, INFINITY, -INFINITY};
    for (int k = 0; k < 600; ++k) {
        Six six{{random.at(0), random.at(0), random.at(0), random.at(0), random.at(0), random.at(0)}};
        six.v[random.below(6)] = odd[random.below(3)];
        base.push_back(six);
    }
    add(INFINITY, 0.0, -INFINITY, 0.0, 0.0, 1.0);
    add(0.0, 0.0, 1.0, 0.0, INFINITY, INFINITY);
    // Each case, its swap (p2, p1, q) and its rotation (p2, q, p1).
    std::vector<Six> in;
    for (const Six& s : base) {
        in.push_back(s);
        in.push_back({{s.v[2], s.v[3], s.v[0], s.v[1], s.v[4], s.v[5]}});
        in.push_back({{s.v[2], s.v[3], s.v[4], s.v[5], s.v[0], s.v[1]}});
    }
    const std::vector<int> out = orientations(in);
    uint64_t signs[3] = {0, 0, 0};
    for (size_t i = 0; i < base.size(); ++i) {
        const double* v = base[i].v;
        bool finite = true;
        for (int k = 0; k < 6; ++k) finite = finite && std::isfinite(v[k]);
        const int want = finite ? exact_orientation({v[0], v[1]}, {v[2], v[3]}, {v[4], v[5]}) : 0;
        ++signs[want + 1];
        const auto at = [&](const std::string& what) {
            std::string text = "orientation of";
            for (int k = 0; k < 6; ++k) text += " " + show(v[k]);
            return text + what + ", exact " + std::to_string(want);
        };
        expect(out[3 * i] == want, [&] { return at(": " + std::to_string(out[3 * i])); });
        expect(out[3 * i + 1] == -want, [&] { return at(" swapped: " + std::to_string(out[3 * i + 1])); });
        expect(out[3 * i + 2] == want, [&] { return at(" rotated: " + std::to_string(out[3 * i + 2])); });
    }
    expect(signs[0] > 0 && signs[1] > 0 && signs[2] > 0, "orientation cases reach every sign");
}

// ---- point_to_segment ----

struct Three {
    Point p, a, b;
};

__global__ void segment_distance_kernel(const Three* in, uint64_t n, double* out) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = planar::point_to_segment(in[i].p, in[i].a, in[i].b);
}

void test_point_to_segment() {
    Random random{3};
    std::vector<Three> in;
    for (const int e : {-1000, -30, 0, 30, 1000}) {
        for (const int offset : {0, 20}) {
            for (int k = 0; k < 3000; ++k) {
                const double cx = offset ? random.at(e + offset) : 0.0, cy = offset ? random.at(e + offset) : 0.0;
                const auto point = [&] {
                    return Point{cx + std::ldexp(random.symmetric(), e), cy + std::ldexp(random.symmetric(), e)};
                };
                const Point a = point(), b = point();
                in.push_back({point(), a, b});
                if (k % 10 == 0) in.push_back({point(), a, a});
                if (k % 10 == 1) in.push_back({a, a, b});
            }
        }
    }
    in.push_back({{NAN, 0.0}, {0.0, 0.0}, {1.0, 0.0}});
    in.push_back({{0.5, 1.0}, {0.0, NAN}, {1.0, 0.0}});
    in.push_back({{0.5, 1.0}, {0.0, 0.0}, {NAN, NAN}});
    DeviceArray<Three> device_in(in);
    DeviceArray<double> device_out(in.size());
    segment_distance_kernel<<<blocks(in.size()), 256>>>(device_in.data, in.size(), device_out.data);
    finish("segment_distance_kernel");
    const std::vector<double> out = device_out.host();
    uint64_t ends = 0, interiors = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        const Point p = in[i].p, a = in[i].a, b = in[i].b;
        const auto at = [&](const std::string& what) {
            return "point_to_segment " + show(p) + " " + show(a) + " " + show(b) + ": " + what;
        };
        if (std::isnan(p.x + p.y + a.x + a.y + b.x + b.y)) {
            expect(std::isnan(out[i]), [&] { return at("not NaN"); });
            continue;
        }
        if (equal(a, b)) {
            expect(same_bits(out[i], host_distance(p, a)), [&] { return at("not distance(p, a)"); });
            ++ends;
            continue;
        }
        const Exact ux = exact(b.x) - exact(a.x), uy = exact(b.y) - exact(a.y);
        const Exact vx = exact(p.x) - exact(a.x), vy = exact(p.y) - exact(a.y);
        const Exact along = vx * ux + vy * uy, length2 = ux * ux + uy * uy;
        const double margin = 0x1p-30 * approximate(length2);
        if (approximate(along) < -margin) {
            expect(same_bits(out[i], host_distance(p, a)), [&] { return at("not distance(p, a)"); });
            ++ends;
        } else if (approximate(along - length2) > margin) {
            expect(same_bits(out[i], host_distance(p, b)), [&] { return at("not distance(p, b)"); });
            ++ends;
        } else if (approximate(along) > margin && approximate(length2 - along) > margin) {
            const Exact c = vx * uy - vy * ux;
            const Exact bound = exact(8.0 * kEps * host_distance(p, a));
            const Exact lo = exact(out[i]) - bound, hi = exact(out[i]) + bound;
            const bool below_hi = (hi * hi * length2 - c * c).sign >= 0;
            const bool above_lo = lo.sign <= 0 || (c * c - lo * lo * length2).sign >= 0;
            expect(below_hi && above_lo, [&] { return at(show(out[i]) + " beyond 8 eps |p - a|"); });
            ++interiors;
        }
    }
    expect(ends > 0 && interiors > 0, "point_to_segment cases reach the ends and the interior");
}

// ---- segment intersection ----

struct Segments {
    Point p1, p2, q1, q2;
};
struct Record {
    int count, proper, extended;
    Point point[2];
};

__global__ void intersect_kernel(const Segments* in, uint64_t n, planar::Crossing mode, Record* out) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const planar::Intersection r = planar::intersect(in[i].p1, in[i].p2, in[i].q1, in[i].q2, mode);
    Record record;
    record.count = r.count;
    record.proper = r.proper;
    record.extended = r.extended;
    record.point[0] = r.point[0];
    record.point[1] = r.point[1];
    out[i] = record;
}

std::vector<Record> intersections(const std::vector<Segments>& in, planar::Crossing mode) {
    DeviceArray<Segments> device_in(in);
    DeviceArray<Record> device_out(in.size());
    intersect_kernel<<<blocks(in.size()), 256>>>(device_in.data, in.size(), mode, device_out.data);
    finish("intersect_kernel");
    return device_out.host();
}

std::string show(const Segments& s) {
    return show(s.p1) + "-" + show(s.p2) + " x " + show(s.q1) + "-" + show(s.q2);
}

bool host_in_box(Point a, Point b, Point q) {
    return std::fmin(a.x, b.x) <= q.x && q.x <= std::fmax(a.x, b.x) && std::fmin(a.y, b.y) <= q.y &&
           q.y <= std::fmax(a.y, b.y);
}

// The contract's classification of finite segments; points name inputs:
// 0 p1, 1 p2, 2 q1, 3 q2.
struct Classified {
    int count = 0;
    bool proper = false;
    int point[2] = {-1, -1};
};

Classified classify(const Segments& s, int o1, int o2, int o3, int o4) {
    Classified out;
    const Point p1 = s.p1, p2 = s.p2, q1 = s.q1, q2 = s.q2;
    const auto apart = [](double a1, double a2, double b1, double b2) {
        return std::fmax(a1, a2) < std::fmin(b1, b2) || std::fmax(b1, b2) < std::fmin(a1, a2);
    };
    if (apart(p1.x, p2.x, q1.x, q2.x) || apart(p1.y, p2.y, q1.y, q2.y)) return out;
    if ((o1 != 0 && o1 == o2) || (o3 != 0 && o3 == o4)) return out;
    if (o1 == 0 && o2 == 0 && o3 == 0 && o4 == 0) {
        const bool q1_on = host_in_box(p1, p2, q1), q2_on = host_in_box(p1, p2, q2);
        const bool p1_on = host_in_box(q1, q2, p1), p2_on = host_in_box(q1, q2, p2);
        if (q1_on && q2_on) {
            out.count = 2;
            out.point[0] = 2;
            out.point[1] = 3;
        } else if (p1_on && p2_on) {
            out.count = 2;
            out.point[0] = 0;
            out.point[1] = 1;
        } else if ((q1_on || q2_on) && (p1_on || p2_on)) {
            out.point[0] = q1_on ? 2 : 3;
            out.point[1] = p1_on ? 0 : 1;
            out.count = equal(q1_on ? q1 : q2, p1_on ? p1 : p2) ? 1 : 2;
        }
        return out;
    }
    out.count = 1;
    if (o1 == 0 || o2 == 0 || o3 == 0 || o4 == 0) {
        const bool on[4] = {o3 == 0 && host_in_box(q1, q2, p1), o4 == 0 && host_in_box(q1, q2, p2),
                            o1 == 0 && host_in_box(p1, p2, q1), o2 == 0 && host_in_box(p1, p2, q2)};
        for (int k = 3; k >= 0; --k)
            if (on[k]) out.point[0] = k;
        return out;
    }
    out.proper = true;
    return out;
}

Classified classify_exact(const Segments& s) {
    return classify(s, exact_orientation(s.p1, s.p2, s.q1), exact_orientation(s.p1, s.p2, s.q2),
                    exact_orientation(s.q1, s.q2, s.p1), exact_orientation(s.q1, s.q2, s.p2));
}

Point endpoint(const Segments& s, int k) { return k == 0 ? s.p1 : k == 1 ? s.p2 : k == 2 ? s.q1 : s.q2; }

void expect_classified(const Segments& s, const Classified& want, const Record& got, const std::string& where) {
    const auto at = [&](const std::string& what) { return where + " " + show(s) + ": " + what; };
    if (want.point[0] < 0 && want.count == 1 && !want.proper) {
        expect(false, [&] { return at("the model finds no endpoint on the other segment"); });
        return;
    }
    expect(got.count == want.count && bool(got.proper) == want.proper, [&] {
        return at("count " + std::to_string(got.count) + " proper " + std::to_string(got.proper) + ", want " +
                  std::to_string(want.count) + " " + std::to_string(want.proper));
    });
    if (got.count != want.count || want.proper) return;
    for (int k = 0; k < want.count; ++k)
        expect(same_bits(got.point[k], endpoint(s, want.point[k])), [&] {
            return at("point " + std::to_string(k) + " " + show(got.point[k]) + ", want " +
                      show(endpoint(s, want.point[k])));
        });
}

// ---- crossings ----

// The eight orders of a pair: exchanged, and either segment reversed.
Segments permuted(const Segments& s, int k) {
    Point p1 = s.p1, p2 = s.p2, q1 = s.q1, q2 = s.q2;
    if (k & 1) std::swap(p1, p2);
    if (k & 2) std::swap(q1, q2);
    if (k & 4) return {q1, q2, p1, p2};
    return {p1, p2, q1, q2};
}

// Exact crossing point (x / den, y / den) of the lines of a pair.
struct ExactPoint {
    Exact x, y, den;
};

ExactPoint exact_crossing(const Segments& s) {
    const Exact dx = exact(s.p2.x) - exact(s.p1.x), dy = exact(s.p2.y) - exact(s.p1.y);
    const Exact ex = exact(s.q2.x) - exact(s.q1.x), ey = exact(s.q2.y) - exact(s.q1.y);
    const Exact wx = exact(s.q1.x) - exact(s.p1.x), wy = exact(s.q1.y) - exact(s.p1.y);
    const Exact den = dx * ey - dy * ex, num = wx * ey - wy * ex;
    return {exact(s.p1.x) * den + num * dx, exact(s.p1.y) * den + num * dy, den};
}

// Sign of c - n / den.
int side(double c, const Exact& n, const Exact& den) { return (exact(c) * den - n).sign * den.sign; }

// The sine of the angle between the segments, from their directions.
double sine(const Segments& s) {
    const double dx = s.p2.x - s.p1.x, dy = s.p2.y - s.p1.y, ex = s.q2.x - s.q1.x, ey = s.q2.y - s.q1.y;
    const int e = std::max({std::ilogb(dx), std::ilogb(dy), std::ilogb(ex), std::ilogb(ey)});
    const double ux = std::ldexp(dx, -e), uy = std::ldexp(dy, -e), vx = std::ldexp(ex, -e), vy = std::ldexp(ey, -e);
    return std::fabs(ux * vy - uy * vx) / (std::hypot(ux, uy) * std::hypot(vx, vy));
}

struct CrossingStats {
    uint64_t cases = 0, extended = 0, ordinary = 0, faithful = 0;  // ordinary: double-double, sine >= 1/4
    double worst = 0.0;  // ordinary double-double error / (eps S)
};

// Checks proper crossings in both modes: the same bits and flag in all
// eight orders, in both closed boxes, within 1 ulp plus 4 eps S of the
// exact point (S the largest |ordinate|; plus one subnormal spacing); an
// extended point (every kExtended one, and those kDoubleDouble flags)
// faithful; any other double-double point at a sine of at least 2^-49 and
// within 1 ulp plus 2^-98 S / sine. `extend`: kDoubleDouble must flag
// every case.
void check_crossings(const std::vector<Segments>& cases, const std::string& where, CrossingStats& stats,
                     bool extend = false) {
    if (cases.empty()) return;
    std::vector<Segments> in;
    for (const Segments& s : cases)
        for (int k = 0; k < 8; ++k) in.push_back(permuted(s, k));
    for (const planar::Crossing mode : {planar::Crossing::kDoubleDouble, planar::Crossing::kExtended}) {
        const bool extended = mode == planar::Crossing::kExtended;
        const std::vector<Record> out = intersections(in, mode);
        for (size_t i = 0; i < cases.size(); ++i) {
            const Segments& s = cases[i];
            const auto at = [&](const std::string& what) {
                return where + (extended ? " extended " : " double-double ") + show(s) + ": " + what;
            };
            const Record& r = out[8 * i];
            ++stats.cases;
            if (!(r.count == 1 && r.proper)) {
                expect(false, [&] { return at("not a proper crossing"); });
                continue;
            }
            bool symmetric = true;
            for (int k = 1; k < 8; ++k)
                symmetric = symmetric && out[8 * i + k].count == 1 && out[8 * i + k].proper &&
                            out[8 * i + k].extended == r.extended &&
                            same_bits(out[8 * i + k].point[0], r.point[0]);
            expect(symmetric, [&] { return at("bits or flag change with the order of the segments"); });
            const Point c = r.point[0];
            expect(host_in_box(s.p1, s.p2, c) && host_in_box(s.q1, s.q2, c),
                   [&] { return at(show(c) + " outside a box"); });
            const ExactPoint x = exact_crossing(s);
            const bool faithful = side(std::nextafter(c.x, -INFINITY), x.x, x.den) < 0 &&
                                  side(std::nextafter(c.x, INFINITY), x.x, x.den) > 0 &&
                                  side(std::nextafter(c.y, -INFINITY), x.y, x.den) < 0 &&
                                  side(std::nextafter(c.y, INFINITY), x.y, x.den) > 0;
            const auto exact_text = [&] {
                return "(" + show(approximate(x.x) / approximate(x.den)) + ", " +
                       show(approximate(x.y) / approximate(x.den)) + "), sine " + show(sine(s));
            };
            double scale = 0.0;
            for (int k = 0; k < 4; ++k)
                scale = std::max({scale, std::fabs(endpoint(s, k).x), std::fabs(endpoint(s, k).y)});
            // |c - exact| <= ulp(c) + absolute, per ordinate.
            const auto within = [&](double absolute) {
                const auto one = [&](double v, const Exact& n) {
                    const double ulp = std::nextafter(std::fabs(v), INFINITY) - std::fabs(v);
                    return (magnitude_of(x.den) * (exact(ulp) + exact(absolute)) -
                            magnitude_of(exact(v) * x.den - n)).sign >= 0;
                };
                return one(c.x, x.x) && one(c.y, x.y);
            };
            expect(within(4.0 * kEps * scale + 0x1p-1074),
                   [&] { return at(show(c) + " beyond 1 ulp plus 4 eps S of " + exact_text()); });
            if (extended || r.extended) {
                expect(r.extended, [&] { return at("kExtended point not flagged extended"); });
                expect(faithful, [&] { return at(show(c) + " not within 1 ulp of " + exact_text()); });
                if (!extended) ++stats.extended;
                continue;
            }
            expect(!extend, [&] { return at(show(c) + " not computed by the extended method"); });
            expect(sine(s) >= 0x1p-49, [&] { return at("double-double at sine " + show(sine(s))); });
            expect(within(0x1p-98 * scale / sine(s)), [&] {
                return at(show(c) + " beyond 1 ulp plus 2^-98 S / sine of " + exact_text());
            });
            if (sine(s) < 0.25) continue;
            ++stats.ordinary;
            stats.faithful += faithful;
            const Exact ex = magnitude_of(exact(c.x) * x.den - x.x), ey = magnitude_of(exact(c.y) * x.den - x.y);
            const double ratio = std::max(approximate(ex), approximate(ey)) / std::fabs(approximate(x.den)) /
                                 (kEps * scale);
            if (std::isfinite(ratio) && kEps * scale >= DBL_MIN) stats.worst = std::max(stats.worst, ratio);
        }
    }
}

// Every pair of segments with endpoints on a 4 x 4 grid, ordinates of 0
// as +0 or -0, on the grid, off it and scaled: the classification of the
// grid case, the copied points bit for bit, and every proper crossing.
void test_grid_intersections() {
    const double grid[4] = {-1.0, 0.0, 1.0, 2.0};
    struct Index {
        int a, b, c, d;
    };
    std::vector<Index> pairs;
    std::vector<Classified> want;
    const auto at = [&](int k) { return Point{grid[k & 3], grid[k >> 2]}; };
    const auto turn = [](Point o, Point a, Point b) {
        const int64_t v = int64_t((a.x - o.x) * (b.y - o.y)) - int64_t((a.y - o.y) * (b.x - o.x));
        return int(v > 0) - int(v < 0);
    };
    for (int a = 0; a < 16; ++a)
        for (int b = 0; b < 16; ++b)
            for (int c = 0; c < 16; ++c)
                for (int d = 0; d < 16; ++d) {
                    const Segments s{at(a), at(b), at(c), at(d)};
                    pairs.push_back({a, b, c, d});
                    want.push_back(classify(s, turn(s.p1, s.p2, s.q1), turn(s.p1, s.p2, s.q2),
                                            turn(s.q1, s.q2, s.p1), turn(s.q1, s.q2, s.p2)));
                }
    const struct {
        const char* name;
        double offset, scale;
    } transforms[] = {{"grid", 0.0, 1.0}, {"off-grid", 0x1p20, 0x1p-30}, {"2^1020", 0.0, 0x1p1020}, {"2^-1072", 0.0, 0x1p-1072}};
    uint64_t kinds[4] = {0, 0, 0, 0};
    CrossingStats stats;
    for (const auto& transform : transforms) {
        for (int zeros = 0; zeros < 3; ++zeros) {
            // No offset added where there is none: 0.0 + -0.0 is +0.0.
            const auto map = [&](double v, bool negative) {
                const double w = (v == 0.0 && negative) ? -0.0 : v;
                return transform.offset == 0.0 ? w * transform.scale : transform.offset + w * transform.scale;
            };
            std::vector<Segments> in;
            for (const Index& i : pairs) {
                const Point a = at(i.a), b = at(i.b), c = at(i.c), d = at(i.d);
                const bool np = zeros == 1, nq = zeros == 2;
                in.push_back({{map(a.x, np), map(a.y, np)}, {map(b.x, np), map(b.y, np)},
                              {map(c.x, nq), map(c.y, nq)}, {map(d.x, nq), map(d.y, nq)}});
            }
            const std::string where = std::string("grid ") + transform.name + (zeros ? " with -0" : "");
            std::vector<Segments> proper;
            for (const planar::Crossing mode : {planar::Crossing::kDoubleDouble, planar::Crossing::kExtended}) {
                const std::vector<Record> out = intersections(in, mode);
                for (size_t k = 0; k < in.size(); ++k) {
                    expect_classified(in[k], want[k], out[k], where);
                    if (mode == planar::Crossing::kDoubleDouble && transform.scale == 1.0 && zeros == 0)
                        ++kinds[want[k].proper ? 3 : want[k].count];
                    if (mode == planar::Crossing::kDoubleDouble && want[k].proper) proper.push_back(in[k]);
                }
            }
            check_crossings(proper, where, stats);
        }
    }
    expect(kinds[0] > 0 && kinds[1] > 0 && kinds[2] > 0 && kinds[3] > 0,
           "grid pairs reach no point, one point, overlaps and crossings");
    std::printf("grid crossings: %llu checked, double-double worst %.3f eps S\n", (unsigned long long)stats.cases,
                stats.worst);
}

// Every grid pair with one ordinate NaN, +inf or -inf: count and proper by
// the contract's classification with no orientation through a non-finite
// point and boxes by minNum/maxNum, the points of a collinear answer bit for
// bit (an endpoint's or a crossing's point is unspecified), and every answer
// the same bits when computed again.
void test_non_finite_intersections() {
    const double grid[4] = {-1.0, 0.0, 1.0, 2.0};
    const auto at = [&](int k) { return Point{grid[k & 3], grid[k >> 2]}; };
    const auto turn = [](Point o, Point a, Point b) {
        for (const double v : {o.x, o.y, a.x, a.y, b.x, b.y})
            if (!std::isfinite(v)) return 0;
        const int64_t v = int64_t((a.x - o.x) * (b.y - o.y)) - int64_t((a.y - o.y) * (b.x - o.x));
        return int(v > 0) - int(v < 0);
    };
    const double odd[3] = {NAN, INFINITY, -INFINITY};
    std::vector<Segments> in;
    for (int value = 0; value < 3; ++value)
        for (int k = 0; k < 65536; ++k) {
            Segments s{at(k & 15), at((k >> 4) & 15), at((k >> 8) & 15), at(k >> 12)};
            double* const ordinates[8] = {&s.p1.x, &s.p1.y, &s.p2.x, &s.p2.y,
                                          &s.q1.x, &s.q1.y, &s.q2.x, &s.q2.y};
            *ordinates[(k + value) % 8] = odd[value];
            in.push_back(s);
        }
    uint64_t kinds[4] = {0, 0, 0, 0};  // none, collinear, endpoint, proper
    for (const planar::Crossing mode : {planar::Crossing::kDoubleDouble, planar::Crossing::kExtended}) {
        const std::vector<Record> out = intersections(in, mode), again = intersections(in, mode);
        for (size_t k = 0; k < in.size(); ++k) {
            const Segments& s = in[k];
            const int o1 = turn(s.p1, s.p2, s.q1), o2 = turn(s.p1, s.p2, s.q2);
            const int o3 = turn(s.q1, s.q2, s.p1), o4 = turn(s.q1, s.q2, s.p2);
            const Classified want = classify(s, o1, o2, o3, o4);
            const bool collinear = want.count != 0 && o1 == 0 && o2 == 0 && o3 == 0 && o4 == 0;
            const Record &got = out[k], &second = again[k];
            const auto where = [&](const std::string& what) { return "non-finite " + show(s) + ": " + what; };
            expect(got.count == want.count && bool(got.proper) == want.proper, [&] {
                return where("count " + std::to_string(got.count) + " proper " + std::to_string(got.proper) +
                             ", want " + std::to_string(want.count) + " " + std::to_string(want.proper));
            });
            if (got.count != want.count) continue;
            for (int i = 0; i < got.count; ++i) {
                expect(same_bits(got.point[i], second.point[i]), [&] { return where("another run differs"); });
                if (collinear)
                    expect(same_bits(got.point[i], endpoint(s, want.point[i])), [&] {
                        return where("point " + std::to_string(i) + " " + show(got.point[i]));
                    });
            }
            if (mode == planar::Crossing::kDoubleDouble)
                ++kinds[want.count == 0 ? 0 : collinear ? 1 : want.proper ? 3 : 2];
        }
    }
    expect(kinds[0] > 0 && kinds[1] > 0 && kinds[2] > 0,
           "non-finite pairs reach no point, collinear answers and endpoint answers");
    std::printf("non-finite pairs: %zu (none %llu, collinear %llu, endpoint %llu, proper %llu)\n", in.size(),
                (unsigned long long)kinds[0], (unsigned long long)kinds[1], (unsigned long long)kinds[2],
                (unsigned long long)kinds[3]);
}

// Random proper crossings at extents 2^e, centered at the origin or offset
// by 2^(e + k), at random angles and at angles near 2^-j; and crossings
// whose binary64 determinant cancels to zero.
void test_random_crossings() {
    Random random{4};
    CrossingStats stats;
    for (const int e : {-1060, -1000, -500, -40, 0, 40, 500, 1000}) {
        for (const int offset : {-1, 0, 20, 40}) {
            if (e + std::max(offset, 0) > 1020) continue;
            std::vector<Segments> cases;
            const auto origin = [&] { return offset < 0 ? 0.0 : random.at(e + offset); };
            for (int tries = 0; tries < 6000 && cases.size() < 600; ++tries) {
                const double cx = origin(), cy = origin();
                const auto point = [&] {
                    return Point{cx + std::ldexp(random.symmetric(), e), cy + std::ldexp(random.symmetric(), e)};
                };
                Segments s{point(), point(), point(), point()};
                if (tries % 3 == 0) {
                    // q through a point of p, turned from it by about 2^-j.
                    const double angle = std::ldexp(1.0 + random.unit(), -(random.below(60) + 1));
                    const double t = random.unit(), dx = s.p2.x - s.p1.x, dy = s.p2.y - s.p1.y;
                    const double c = std::cos(angle), sn = std::sin(angle);
                    const double mx = s.p1.x + t * dx, my = s.p1.y + t * dy;
                    const double rx = dx * c - dy * sn, ry = dx * sn + dy * c;
                    const double u = 0.25 + 0.5 * random.unit();
                    s.q1 = {mx - u * rx, my - u * ry};
                    s.q2 = {mx + (1.0 - u) * rx, my + (1.0 - u) * ry};
                }
                bool finite = true;
                for (int k = 0; k < 4; ++k) finite = finite && std::isfinite(endpoint(s, k).x) && std::isfinite(endpoint(s, k).y);
                if (!finite || !classify_exact(s).proper) continue;
                cases.push_back(s);
            }
            expect(!cases.empty(), "random crossings at 2^" + std::to_string(e));
            check_crossings(cases, "random 2^" + std::to_string(e) + " offset " + std::to_string(offset), stats);
        }
    }
    // dx ey = 2^54 and dy ex = 2^54 - 1 round to the same binary64, so a
    // binary64 determinant is 0 for this proper crossing: translated,
    // scaled and reflected.
    std::vector<Segments> cancelling;
    const Segments unit{{0.0, 0.0}, {0x1p27, 0x1p27 + 1.0}, {0.5, 0.5}, {0x1p27 - 0.5, 0x1p27 + 0.5}};
    for (const double shift : {0.0, 0x1p30, -0x1p40})
        for (const int power : {0, -500, 500, -1000, 900})
            for (int mirror = 0; mirror < 4; ++mirror) {
                const auto map = [&](Point p) {
                    const double x = (mirror & 1) ? -p.x : p.x, y = (mirror & 2) ? -p.y : p.y;
                    return Point{std::ldexp(x + shift, power), std::ldexp(y + shift, power)};
                };
                const Segments s{map(unit.p1), map(unit.p2), map(unit.q1), map(unit.q2)};
                expect(classify_exact(s).proper, "cancelling pair is a proper crossing: " + show(s));
                cancelling.push_back(s);
            }
    check_crossings(cancelling, "cancelling", stats);
    expect(stats.extended != 0, "a random double-double crossing is extended");
    std::printf("random crossings: %llu checked, %llu double-double extended, %llu at sine >= 1/4 (worst %.3f eps S, "
                "%llu faithful)\n",
                (unsigned long long)stats.cases, (unsigned long long)stats.extended, (unsigned long long)stats.ordinary,
                stats.worst, (unsigned long long)stats.faithful);
}

// Pairs whose double-double computation cannot meet its bound: endpoint
// differences that overflow (a direction; or, at an ordinary angle, only
// the difference of the two segments' first endpoints), a segment so much
// shorter than the other that its products round in the subnormal range
// (the scaled direction underflowing to 0, or only partly), and a sine
// below 2^-48. kDoubleDouble must return their faithful extended point.
void test_unsafe_crossings() {
    const double u = 0x1p-60;
    const std::vector<Segments> cases{
        {{-1e308, 0.0}, {1e308, 1.0}, {0.0, -1.0}, {1.0, 2.0}},
        {{-1e308, 0.0}, {1e308, 0.0}, {0.0, -1e308}, {0.0, 1e308}},
        {{-0x1p1000, 0.0}, {0x1p1000, 0.0}, {0x1p-1000, -0x1p-1000}, {0x1p-1000, 0x1p-1000}},
        {{-0x1p1000, -0x1p999}, {0x1p1000, 0x1p999}, {-3 * u, 5 * u}, {5 * u, -3 * u}},
        {{0.0, 0.0}, {4.0, 0x1p-50}, {0.0, 0x1p-51}, {4.0, 0.0}},
        // Finite directions and first endpoints 3 * 2^1023 apart, at a sine
        // below 2^-48.
        {{-1.0, -0x1.8p1023}, {4.0, 0x1.8p1021}, {-1.0, 0x1.8p1023}, {4.0, -0x1.8p1021}},
        // Finite directions at an ordinary angle; only the first endpoints'
        // difference, 2.25 * 2^1023 in y, overflows.
        {{-0x1p1022, -0x1.2p1023}, {0x1p1022, 0x1.8p1021}, {-0x1p1022, 0x1.2p1023}, {0x1p1022, -0x1.8p1021}},
    };
    for (const Segments& s : cases)
        expect(classify_exact(s).proper, "unsafe pair is a proper crossing: " + show(s));
    CrossingStats stats;
    check_crossings(cases, "unsafe", stats, true);
    // Exact crossings that are binary64 values.
    const std::vector<Record> out =
        intersections({cases[1], cases[2], cases[5], cases[6]}, planar::Crossing::kDoubleDouble);
    expect(same_bits(out[0].point[0], Point{0.0, 0.0}), "the +-1e308 crossing is (0, 0)");
    expect(same_bits(out[1].point[0], Point{0x1p-1000, 0.0}), "the mixed-scale crossing is (2^-1000, 0)");
    expect(same_bits(out[2].point[0], Point{3.0, 0.0}), "the near-parallel far-apart crossing is (3, 0)");
    expect(same_bits(out[3].point[0], Point{0x1p1021, 0.0}),
           "the crossing whose first endpoints' difference overflows is (2^1021, 0)");
    std::printf("unsafe crossings: %zu, %llu double-double extended\n", cases.size(),
                (unsigned long long)stats.extended);
}

// ---- line_intersection ----

struct LineRecord {
    int found;
    Point point;
};

__global__ void line_kernel(const Segments* in, uint64_t n, LineRecord* out) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Point point{-7.0, -7.0};
    const bool found = planar::line_intersection(in[i].p1, in[i].p2, in[i].q1, in[i].q2, point);
    out[i] = {int(found), point};
}

// line_intersection on random proper crossings at extents 2^-500, 1 and
// 2^500 and angles down to 2^-30: within 32 eps S / sine of the exact
// point; parallel and collinear lines: false, the output untouched.
void test_line_intersection() {
    Random random{11};
    std::vector<Segments> in;
    for (const int e : {-500, 0, 500}) {
        for (int found = 0, tries = 0; tries < 20000 && found < 500; ++tries) {
            const auto point = [&] { return Point{std::ldexp(random.symmetric(), e), std::ldexp(random.symmetric(), e)}; };
            Segments s{point(), point(), point(), point()};
            if (tries % 2 == 0) {
                const double angle = std::ldexp(1.0 + random.unit(), -(random.below(30) + 1));
                const double dx = s.p2.x - s.p1.x, dy = s.p2.y - s.p1.y, t = 0.25 + 0.5 * random.unit();
                const double mx = s.p1.x + t * dx, my = s.p1.y + t * dy;
                const double rx = dx * std::cos(angle) - dy * std::sin(angle), ry = dx * std::sin(angle) + dy * std::cos(angle);
                s.q1 = {mx - 0.5 * rx, my - 0.5 * ry};
                s.q2 = {mx + 0.5 * rx, my + 0.5 * ry};
            }
            if (!classify_exact(s).proper) continue;
            in.push_back(s);
            ++found;
        }
    }
    const size_t crossings = in.size();
    in.push_back({{0.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}, {1.0, 2.0}});
    in.push_back({{0.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}, {3.0, 3.0}});
    in.push_back({{1e300, -1e300}, {-1e300, 1e300}, {0.0, 0.0}, {-1.0, 1.0}});
    DeviceArray<Segments> device_in(in);
    DeviceArray<LineRecord> device_out(in.size());
    line_kernel<<<blocks(in.size()), 256>>>(device_in.data, in.size(), device_out.data);
    finish("line_kernel");
    const std::vector<LineRecord> out = device_out.host();
    for (size_t i = 0; i < in.size(); ++i) {
        const Segments& s = in[i];
        const LineRecord& r = out[i];
        if (i >= crossings) {
            expect(!r.found && same_bits(r.point, Point{-7.0, -7.0}),
                   [&] { return "line_intersection of parallel " + show(s) + " found " + show(r.point); });
            continue;
        }
        double scale = 0.0;
        for (int k = 0; k < 4; ++k)
            scale = std::max({scale, std::fabs(endpoint(s, k).x), std::fabs(endpoint(s, k).y)});
        const ExactPoint x = exact_crossing(s);
        const Exact limit = magnitude_of(x.den) * exact(32.0 * kEps * scale / sine(s));
        expect(r.found && (limit - magnitude_of(exact(r.point.x) * x.den - x.x)).sign >= 0 &&
                   (limit - magnitude_of(exact(r.point.y) * x.den - x.y)).sign >= 0,
               [&] { return "line_intersection of " + show(s) + ": " + show(r.point) + ", sine " + show(sine(s)); });
    }
    std::printf("line_intersection: %zu crossings, %zu parallel\n", crossings, in.size() - crossings);
}

// ---- rings ----

struct RingRef {
    const Point* xy;
    __device__ Point operator[](uint64_t i) const { return xy[i]; }
};

__global__ void ring_kernel(const Point* xy, const uint64_t* begin, const uint64_t* peak, uint64_t rings,
                            uint8_t* ccw, uint8_t* ccw_at) {
    const uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rings) return;
    const RingRef ring{xy + begin[r]};
    const uint64_t n = begin[r + 1] - begin[r];
    ccw[r] = planar::counterclockwise(ring, n);
    ccw_at[r] = planar::counterclockwise_at(ring, n, peak[r]);
}

using Ring = std::vector<Point>;

// The ring's peak: of the points whose y is not NaN, the greatest by y, then
// x (a NaN x below every number), then position; none when every y is NaN.
std::optional<uint64_t> model_peak(const Ring& ring) {
    std::optional<uint64_t> peak;
    const auto key = [&](uint64_t i) {
        const Point p = ring[i];
        return std::make_tuple(p.y, !std::isnan(p.x), std::isnan(p.x) ? 0.0 : p.x, i);
    };
    for (uint64_t i = 0; i < ring.size(); ++i)
        if (!std::isnan(ring[i].y) && (!peak || key(*peak) < key(i))) peak = i;
    return peak;
}

// The exact turn at ring[h] from the nearest points on either side, the
// ring read as a cycle, that differ from it; false without such a point or
// with a non-finite ordinate among the three.
bool model_turn(const Ring& ring, uint64_t h) {
    const uint64_t n = ring.size();
    std::optional<Point> before, after;
    for (uint64_t d = 1; d < n && !before; ++d)
        if (!equal(ring[(h + n - d) % n], ring[h])) before = ring[(h + n - d) % n];
    for (uint64_t d = 1; d < n && !after; ++d)
        if (!equal(ring[(h + d) % n], ring[h])) after = ring[(h + d) % n];
    if (!before || !after) return false;
    for (const Point p : {*before, ring[h], *after})
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
    return exact_orientation(*before, ring[h], *after) > 0;
}

bool model_ccw(const Ring& ring) {
    const std::optional<uint64_t> peak = model_peak(ring);
    return peak && model_turn(ring, *peak);
}

int area_sign(const Ring& ring) {
    Exact twice;
    for (size_t i = 0; i + 1 < ring.size(); ++i)
        twice = twice + exact(ring[i].x) * exact(ring[i + 1].y) - exact(ring[i + 1].x) * exact(ring[i].y);
    return twice.sign;
}

// Closed rings on the integer grid [0, 6]^2 whose closed edges meet only
// where consecutive edges share their vertex: star-shaped point sets in
// angular order, checked with the exact classification.
std::vector<Ring> simple_rings(Random& random, int count) {
    std::vector<Ring> rings;
    while (int(rings.size()) < count) {
        const int k = 3 + random.below(8);
        std::vector<Point> points;
        for (int i = 0; i < k; ++i) points.push_back({double(random.below(7)), double(random.below(7))});
        std::sort(points.begin(), points.end(), [](Point a, Point b) {
            return std::atan2(a.y - 3.05, a.x - 3.1) < std::atan2(b.y - 3.05, b.x - 3.1);
        });
        points.erase(std::unique(points.begin(), points.end(), equal), points.end());
        if (points.size() < 3) continue;
        Ring ring = points;
        ring.push_back(points[0]);
        const size_t edges = ring.size() - 1;
        bool simple = true;
        for (size_t i = 0; i < edges && simple; ++i)
            for (size_t j = i + 1; j < edges && simple; ++j) {
                const Segments s{ring[i], ring[i + 1], ring[j], ring[j + 1]};
                const Classified c = classify_exact(s);
                const bool next = j == i + 1, wrap = i == 0 && j == edges - 1;
                if (next)
                    simple = c.count == 1 && equal(endpoint(s, c.point[0]), ring[j]);
                else if (wrap)
                    simple = c.count == 1 && equal(endpoint(s, c.point[0]), ring[0]);
                else
                    simple = c.count == 0;
            }
        if (simple && area_sign(ring) != 0) rings.push_back(ring);
    }
    return rings;
}

void run_rings(const std::vector<Ring>& rings, const std::vector<int>& area, const std::string& where) {
    std::vector<Point> xy;
    std::vector<uint64_t> begin{0}, peak;
    for (const Ring& ring : rings) {
        xy.insert(xy.end(), ring.begin(), ring.end());
        begin.push_back(xy.size());
        peak.push_back(model_peak(ring).value_or(0));
    }
    DeviceArray<Point> device_xy(xy);
    DeviceArray<uint64_t> device_begin(begin), device_peak(peak);
    DeviceArray<uint8_t> device_ccw(rings.size()), device_ccw_at(rings.size());
    ring_kernel<<<blocks(rings.size()), 256>>>(device_xy.data, device_begin.data, device_peak.data, rings.size(),
                                              device_ccw.data, device_ccw_at.data);
    finish("ring_kernel");
    const std::vector<uint8_t> ccw = device_ccw.host(), ccw_at = device_ccw_at.host();
    for (size_t r = 0; r < rings.size(); ++r) {
        const bool want = model_ccw(rings[r]), want_at = model_turn(rings[r], peak[r]);
        const auto at = [&](const std::string& what) {
            std::string text = where + " ring";
            for (const Point p : rings[r]) text += " " + show(p);
            return text + ": " + what;
        };
        expect(ccw[r] == want,
               [&] { return at("counterclockwise " + std::to_string(ccw[r]) + ", rule " + std::to_string(want)); });
        expect(ccw_at[r] == want_at, [&] {
            return at("counterclockwise_at " + std::to_string(ccw_at[r]) + ", rule " + std::to_string(want_at));
        });
        if (area[r] != 0) expect(want == (area[r] > 0), [&] { return at("rule disagrees with the signed area"); });
    }
}

void test_rings(const std::vector<Ring>& simple) {
    // Degenerate, non-simple and NaN rings, with the outcomes the contract
    // or the rule states.
    struct Listed {
        Ring ring;
        int outcome;  // 0 false, 1 true, -1 the rule's
    };
    const std::vector<Listed> listed = {
        {{{0, 0}, {1, 0}, {2, 0}, {0, 0}}, 0},                                          // flat
        {{{0, 0}, {1, 1}, {2, 2}, {0, 0}}, 0},                                          // collinear
        {{{0, 0}, {4, 0}, {4, 2}, {2, 2}, {2, 5}, {2, 2}, {0, 2}, {0, 0}}, 0},          // top spike
        {{{0, 0}, {2, 0}, {1, 2}, {1, 2}, {0, 0}}, 1},                                  // repeated top
        {{{0, 0}, {1, 2}, {1, 2}, {2, 0}, {0, 0}}, 0},
        {{{0, 0}, {2, 2}, {2, 0}, {0, 2}, {0, 0}}, -1},                                 // bow tie
        {{{0, 0}, {2, 0}, {0, 2}, {2, 2}, {0, 0}}, -1},
        {{{0, 0}, {1, 1}, {2, 0}, {3, 1}, {2, 2}, {1, 1}, {0, 2}, {0, 0}}, -1},        // figure eight
        {{{0, NAN}, {1, 0}, {1, 1}, {0, NAN}}, 0},                                      // NaN first y
        {{{0, NAN}, {2, 0}, {1, 2}, {0, 1}, {0, NAN}}, 1},
        {{{0, 0}, {2, 0}, {1, NAN}, {1, 2}, {0, 0}}, -1},
        {{{0, 0}, {2, 0}, {NAN, 2}, {0, 0}}, -1},
        {{{0, 0}, {2, 0}, {1, 2}, {0, 1}, {NAN, 2}, {0, 0}}, 1},                       // NaN x at the peak's y
        {{{0, NAN}, {1, NAN}, {2, NAN}, {0, NAN}}, 0},                                  // every y NaN
        {{{0, 0}, {2, 2}, {1, 2}, {3, 2}, {0, 0}}, 0},                                  // retracing top run
        {{{0, 0}, {2, 2}, {1, 2}, {2, 2}, {0, 0}}, 0},                                  // top run back to the top, spike
        {{{0, 0}, {10, 0}, {10, 10}, {15, 10}, {10, 10}, {0, 10}, {0, 0}}, 0},          // spike along the top
        {{{2, 2}, {3, 2}, {3, 0}, {0, 0}, {0, 2}, {1, 2}, {2, 2}}, 0},                  // top run wraps past the closing position
        {{{0, 2}, {0, 0}, {3, 0}, {3, 2}, {0, 2}}, 1},                                  // top run along the closing edge
        {{{0, 0}, {2, 2}, {1, 2}, {1, NAN}, {0, 0}}, 1},                                // NaN y after a top run
        {{{0, 0}, {2, 2}, {2, 2}, {1, NAN}, {0, 0}}, 0},                                // NaN y in the turn after repeats
        {{{0, 0}, {2, 0}, {1, 2}, {0, NAN}, {0, 0}}, 0},                                // NaN y in the turn
        {{{0, 0}, {2, 0}, {2, 2}, {0, 2}, {0, 0}}, 1},                                  // horizontal tops
        {{{0, 0}, {0, 2}, {2, 2}, {2, 0}, {0, 0}}, 0},
        {{{1e200, 1e200}, {3e200, 1e200}, {2e200, 3e200}, {1e200, 1e200}}, 1},          // overflowing area
        {{{1e200, 1e200}, {2e200, 3e200}, {3e200, 1e200}, {1e200, 1e200}}, 0},
        {{{-DBL_MAX, -DBL_MAX}, {DBL_MAX, -DBL_MAX}, {0, DBL_MAX}, {-DBL_MAX, -DBL_MAX}}, 1},
    };
    std::vector<Ring> rings;
    for (const Listed& l : listed) {
        rings.push_back(l.ring);
        if (l.outcome >= 0)
            expect(model_ccw(l.ring) == bool(l.outcome),
                   "the rule's outcome on listed ring " + std::to_string(rings.size() - 1));
    }
    run_rings(rings, std::vector<int>(rings.size(), 0), "listed");
    // Simple rings: rotated, reversed, with a repeated point, off the grid
    // and scaled past the area's overflow, against the exact signed area.
    Random random{5};
    for (const auto& transform : {std::pair<double, double>{0.0, 1.0}, {0x1p20, 0x1p-30}, {0.0, 0x1p1000}}) {
        std::vector<Ring> cases;
        for (const Ring& base : simple) {
            for (int reverse = 0; reverse < 2; ++reverse) {
                std::vector<Point> open(base.begin(), base.end() - 1);
                if (reverse) std::reverse(open.begin(), open.end());
                for (size_t start = 0; start < open.size(); ++start) {
                    std::vector<Point> turned(open.begin() + start, open.end());
                    turned.insert(turned.end(), open.begin(), open.begin() + start);
                    if (random.below(3) == 0) {
                        const int at = random.below(int(turned.size()));
                        turned.insert(turned.begin() + at, turned[at]);
                    }
                    Ring ring;
                    for (const Point p : turned)
                        ring.push_back({transform.first + p.x * transform.second, transform.first + p.y * transform.second});
                    ring.push_back(ring[0]);
                    cases.push_back(ring);
                }
            }
        }
        std::vector<int> area;
        for (const Ring& ring : cases) area.push_back(area_sign(ring));
        run_rings(cases, area, "simple");
    }
}

// ---- order along a segment ----

struct Along {
    double dx, dy;
    Point a, b;
};

__global__ void along_kernel(const Along* in, uint64_t n, int* out) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = planar::along_compare(planar::octant(in[i].dx, in[i].dy), in[i].a, in[i].b);
}

int model_along(double dx, double dy, Point a, Point b) {
    if (equal(a, b)) return 0;
    const auto key = [](double u, double v, bool up) {
        const int c = int(u > v) - int(u < v);
        return up ? c : -c;
    };
    const bool x_major = std::fabs(dx) >= std::fabs(dy), x_up = dx >= 0.0, y_up = dy >= 0.0;
    const int first = x_major ? key(a.x, b.x, x_up) : key(a.y, b.y, y_up);
    if (first != 0) return first;
    return x_major ? key(a.y, b.y, y_up) : key(a.x, b.x, x_up);
}

void test_along() {
    Random random{6};
    std::vector<Along> in;
    std::vector<int> position;  // for points of one segment: sign of k - k', else 2
    const double directions[][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {-0.0, 1}, {1, -0.0}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}, {2, 1}, {1, 2}, {-2, 1}, {-1, -2}};
    for (int k = 0; k < 3000; ++k) {
        double dx, dy;
        if (k < 14 * 50) {
            dx = directions[k % 14][0];
            dy = directions[k % 14][1];
        } else {
            dx = random.at(random.below(20) - 10);
            dy = random.at(random.below(20) - 10);
        }
        const Point p1{random.at(4), random.at(4)};
        std::vector<Point> nodes;
        for (int j = 0; j <= 16; ++j) nodes.push_back({p1.x + j / 16.0 * dx, p1.y + j / 16.0 * dy});
        for (int j = 0; j < 6; ++j) {
            const int u = random.below(17), v = random.below(17);
            in.push_back({dx, dy, nodes[u], nodes[v]});
            position.push_back(u == v ? 0 : u < v ? -1 : 1);
        }
        const Point a{random.below(4) - 1.5, random.below(4) - 1.5}, b{random.below(4) - 1.5, random.below(4) - 1.5};
        in.push_back({dx, dy, a, b});
        position.push_back(2);
        in.push_back({dx, dy, {NAN, a.y}, b});
        position.push_back(2);
        in.push_back({dx, dy, a, {NAN, NAN}});
        position.push_back(2);
    }
    DeviceArray<Along> device_in(in);
    DeviceArray<int> device_out(in.size());
    along_kernel<<<blocks(in.size()), 256>>>(device_in.data, in.size(), device_out.data);
    finish("along_kernel");
    const std::vector<int> out = device_out.host();
    for (size_t i = 0; i < in.size(); ++i) {
        const Along& c = in[i];
        const auto at = [&](const std::string& what) {
            return "along_compare (" + show(c.dx) + ", " + show(c.dy) + ") " + show(c.a) + " " + show(c.b) + ": " +
                   std::to_string(out[i]) + what;
        };
        expect(out[i] == model_along(c.dx, c.dy, c.a, c.b), [&] { return at(""); });
        if (position[i] != 2)
            expect(equal(c.a, c.b) ? out[i] == 0 : out[i] == position[i],
                   [&] { return at(" against the position along the segment"); });
    }
}

// ---- ray crossings ----

struct Query {
    uint32_t ring;
    Point p;
};
struct Located {
    uint32_t on[3], crossings[3];  // forward, backward, two parts
};

__global__ void ray_kernel(const Point* xy, const uint64_t* begin, const Query* query, uint64_t n, Located* out) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t b = begin[query[i].ring], e = begin[query[i].ring + 1], middle = b + (e - b) / 2;
    const Point p = query[i].p;
    planar::RayCrossings forward, backward, first, second;
    for (uint64_t v = b; v + 1 < e; ++v) forward.add(xy[v], xy[v + 1], p);
    for (uint64_t v = e - 1; v > b; --v) backward.add(xy[v - 1], xy[v], p);
    for (uint64_t v = b; v < middle; ++v) first.add(xy[v], xy[v + 1], p);
    for (uint64_t v = middle; v + 1 < e; ++v) second.add(xy[v], xy[v + 1], p);
    out[i] = {{forward.on, backward.on, first.on || second.on},
              {forward.crossings, backward.crossings, first.crossings + second.crossings}};
}

// 0 exterior, 1 interior, 2 boundary, by an exact crossing-number test on
// grid coordinates (integers and halves). Under RayCrossings' rule for
// non-finite operands, a NaN or infinite one has orientation 0, an end
// with a NaN y straddles nothing, and a box takes the IEEE minNum and
// maxNum of the ends' ordinates.
int model_location(const Ring& ring, Point p) {
    const auto twice = [](double v) { return int64_t(2.0 * v); };
    const auto finite = [](Point q) { return std::isfinite(q.x) && std::isfinite(q.y); };
    bool on = false, inside = false;
    for (size_t v = 0; v + 1 < ring.size(); ++v) {
        const Point a = ring[v], b = ring[v + 1];
        const int64_t turn =
            finite(a) && finite(b) && finite(p)
                ? (twice(b.x) - twice(a.x)) * (twice(p.y) - twice(a.y)) -
                      (twice(b.y) - twice(a.y)) * (twice(p.x) - twice(a.x))
                : 0;
        const bool straddles = !std::isnan(a.y) && !std::isnan(b.y) && (a.y > p.y) != (b.y > p.y);
        const bool boxed = std::fmin(a.x, b.x) <= p.x && p.x <= std::fmax(a.x, b.x) &&
                           std::fmin(a.y, b.y) <= p.y && p.y <= std::fmax(a.y, b.y);
        on |= turn == 0 && (boxed || (straddles && std::isnan(p.x)));
        // p is left of the edge's crossing of y = p.y.
        if (straddles) inside ^= b.y > a.y ? turn > 0 : turn < 0;
    }
    return on ? 2 : inside ? 1 : 0;
}

void test_ray_crossings(const std::vector<Ring>& simple) {
    // Rings with a NaN vertex, whose straddle counts can be odd.
    std::vector<Ring> rings = simple;
    rings.push_back({{0, 0}, {2, 0}, {2, 2}, {NAN, NAN}, {0, 0}});
    rings.push_back({{0, 0}, {4, 0}, {4, 4}, {NAN, 2}, {0, 4}, {0, 0}});
    rings.push_back({{0, 0}, {4, 0}, {4, 4}, {1, NAN}, {0, 0}});
    for (const auto& transform : {std::pair<double, double>{0.0, 1.0}, {0x1p20, 0x1p-30}}) {
        std::vector<Point> xy;
        std::vector<uint64_t> begin{0};
        std::vector<Query> queries;
        std::vector<int> want;
        const auto add = [&](size_t r, Point p) {
            queries.push_back({uint32_t(r), {transform.first + p.x * transform.second, transform.first + p.y * transform.second}});
            want.push_back(model_location(rings[r], p));
        };
        for (size_t r = 0; r < rings.size(); ++r) {
            for (const Point p : rings[r])
                xy.push_back({transform.first + p.x * transform.second, transform.first + p.y * transform.second});
            begin.push_back(xy.size());
            for (int y = -2; y <= 14; ++y) {
                for (int x = -2; x <= 14; ++x) add(r, {x * 0.5, y * 0.5});
                for (const double odd : {double(NAN), double(INFINITY), -double(INFINITY)}) {
                    add(r, {odd, y * 0.5});
                    add(r, {y * 0.5, odd});
                }
            }
            add(r, {NAN, NAN});
        }
        DeviceArray<Point> device_xy(xy);
        DeviceArray<uint64_t> device_begin(begin);
        DeviceArray<Query> device_queries(queries);
        DeviceArray<Located> device_out(queries.size());
        ray_kernel<<<blocks(queries.size()), 256>>>(device_xy.data, device_begin.data, device_queries.data,
                                                   queries.size(), device_out.data);
        finish("ray_kernel");
        const std::vector<Located> out = device_out.host();
        uint64_t seen[3] = {0, 0, 0};
        for (size_t i = 0; i < queries.size(); ++i) {
            const Located& l = out[i];
            const auto at = [&](const std::string& what) {
                return "ray crossings of ring " + std::to_string(queries[i].ring) + " at " + show(queries[i].p) + ": " + what;
            };
            expect(l.on[0] == l.on[1] && l.on[0] == l.on[2] && l.crossings[0] == l.crossings[1] &&
                       l.crossings[0] == l.crossings[2],
                   [&] { return at("the folds disagree"); });
            const int got = l.on[0] ? 2 : int(l.crossings[0] & 1u);
            ++seen[want[i]];
            expect(got == want[i], [&] { return at(std::to_string(got) + ", want " + std::to_string(want[i])); });
        }
        expect(seen[0] > 0 && seen[1] > 0 && seen[2] > 0, "ray queries reach every location");
    }
}

}  // namespace

int main() {
    try {
        test_operations();
        test_error_free_transformations();
        test_orientation();
        test_point_to_segment();
        test_grid_intersections();
        test_non_finite_intersections();
        test_random_crossings();
        test_unsafe_crossings();
        test_line_intersection();
        Random random{7};
        const std::vector<Ring> simple = simple_rings(random, 300);
        test_rings(simple);
        test_along();
        test_ray_crossings(simple);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
    if (failures != 0 || checks == 0) {
        std::fprintf(stderr, "%d of %llu checks failed\n", failures, (unsigned long long)checks);
        return 1;
    }
    std::printf("planar_numerics: %llu checks passed\n", (unsigned long long)checks);
    return 0;
}
