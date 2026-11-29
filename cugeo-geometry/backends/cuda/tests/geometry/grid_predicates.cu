// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the tests of the snap-rounding grid arithmetic
// (src/geometry/grid_predicates.cuh) against independent oracles:
// - frame_unit: every finite ordinate below 2^1023 fits 53 bits of its unit,
//   the unit is the least such (or the least subnormal), non-finite and
//   too-large ordinates have no frame; to_units/from_units round trip.
// - segment_meets_pixel on small integer coordinates against a sampling
//   oracle exact on that lattice (every parameter where the segment crosses
//   a pixel line is a multiple of 1/(|dx| |dy|), so the points at multiples
//   of 1/(2 |dx| |dy|) include a point of every piece of the segment), and
//   at coordinates near 2^53 by translation by whole pixels.
// - crossing_pixel on small coordinates against Cramer's rule in exact
//   rationals (properness by strict parameters), and near 2^53 by
//   translation.
// - The device agrees with the host on every case.
// Does not own: the snap-rounding passes (region_union_snap.cu).

#include "src/geometry/grid_predicates.cuh"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace pg = cugeo_geometry_cuda::geometry::grid;
using pg::i128;
using pg::IPoint;

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void checked(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

struct Random {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    int64_t in(int64_t lo, int64_t hi) { return lo + int64_t(next() % uint64_t(hi - lo + 1)); }
};

i128 floor_div(i128 n, i128 d) {  // d > 0
    i128 q = n / d;
    if (n % d != 0 && n < 0) --q;
    return q;
}

// --- oracles -----------------------------------------------------------------

bool meets_oracle(IPoint a, IPoint b, int64_t px, int64_t py) {
    const int64_t x0 = px * pg::kPixel - pg::kHalfPixel, y0 = py * pg::kPixel - pg::kHalfPixel;
    const int64_t x1 = x0 + pg::kPixel, y1 = y0 + pg::kPixel;
    const int64_t dx = b.x - a.x, dy = b.y - a.y;
    const int64_t n = 2 * (dx ? (dx < 0 ? -dx : dx) : 1) * (dy ? (dy < 0 ? -dy : dy) : 1);
    for (int64_t k = 0; k <= n; ++k) {  // the point a + (b - a) * k / n
        const i128 x = i128(a.x) * n + i128(dx) * k, y = i128(a.y) * n + i128(dy) * k;
        if (i128(x0) * n <= x && x < i128(x1) * n && i128(y0) * n <= y && y < i128(y1) * n)
            return true;
    }
    return false;
}

i128 cross(int64_t ax, int64_t ay, int64_t bx, int64_t by) {
    return i128(ax) * by - i128(ay) * bx;
}

bool crossing_oracle(IPoint p0, IPoint p1, IPoint q0, IPoint q1, int64_t* px, int64_t* py) {
    const int64_t rx = p1.x - p0.x, ry = p1.y - p0.y, sx = q1.x - q0.x, sy = q1.y - q0.y;
    i128 den = cross(rx, ry, sx, sy);
    i128 t = cross(q0.x - p0.x, q0.y - p0.y, sx, sy), u = cross(q0.x - p0.x, q0.y - p0.y, rx, ry);
    if (den == 0) return false;
    if (den < 0) den = -den, t = -t, u = -u;
    if (!(0 < t && t < den && 0 < u && u < den)) return false;
    // x = p0.x + rx * t / den; pixel = floor((x + half) / pixel).
    const i128 nx = (i128(p0.x) + pg::kHalfPixel) * den + i128(rx) * t;
    const i128 ny = (i128(p0.y) + pg::kHalfPixel) * den + i128(ry) * t;
    *px = int64_t(floor_div(nx, den * pg::kPixel));
    *py = int64_t(floor_div(ny, den * pg::kPixel));
    return true;
}

// --- device ------------------------------------------------------------------

struct Case {
    IPoint a, b, c, d;
    int64_t px, py;
};
struct Answer {
    int meets, crosses;
    int64_t cx, cy;
};

__global__ void evaluate(const Case* cases, size_t n, Answer* out) {
    const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const Case c = cases[i];
    Answer r{};
    r.meets = pg::segment_meets_pixel(c.a, c.b, c.px, c.py);
    r.crosses = pg::crossing_pixel(c.a, c.b, c.c, c.d, &r.cx, &r.cy);
    out[i] = r;
}

Answer host_answer(const Case& c) {
    Answer r{};
    r.meets = pg::segment_meets_pixel(c.a, c.b, c.px, c.py);
    r.crosses = pg::crossing_pixel(c.a, c.b, c.c, c.d, &r.cx, &r.cy);
    return r;
}

std::vector<Answer> device_answers(const std::vector<Case>& cases) {
    Case* d_cases = nullptr;
    Answer* d_out = nullptr;
    checked(cudaMalloc(&d_cases, cases.size() * sizeof(Case)), "malloc");
    checked(cudaMalloc(&d_out, cases.size() * sizeof(Answer)), "malloc");
    checked(cudaMemcpy(d_cases, cases.data(), cases.size() * sizeof(Case), cudaMemcpyHostToDevice),
            "upload");
    evaluate<<<unsigned((cases.size() + 255) / 256), 256>>>(d_cases, cases.size(), d_out);
    checked(cudaGetLastError(), "launch");
    std::vector<Answer> out(cases.size());
    checked(cudaMemcpy(out.data(), d_out, out.size() * sizeof(Answer), cudaMemcpyDeviceToHost),
            "download");
    cudaFree(d_cases);
    cudaFree(d_out);
    return out;
}

bool same(const Answer& a, const Answer& b) {
    return a.meets == b.meets && a.crosses == b.crosses &&
           (!a.crosses || (a.cx == b.cx && a.cy == b.cy));
}

// --- checks ------------------------------------------------------------------

int frames() {
    int failures = 0;
    auto bits = [](double v) {
        uint64_t b;
        std::memcpy(&b, &v, 8);
        return b & 0x7fffffffffffffffull;
    };
    const double values[] = {0.0,     5e-324, 1e-310, 2.2250738585072014e-308,
                             1e-300,  0.5,    1.0,    1.5,
                             3.0,     1e6,    9007199254740991.0, 9007199254740992.0,
                             1e15,    1e300,  8.98846567431158e307, 1.7976931348623157e308};
    for (const double v : values) {
        const int u = pg::frame_unit(bits(v));
        if (v >= 8.98846567431158e307) {  // 2^1023: no frame
            if (u != pg::kNoFrame) ++failures, std::cerr << "frame of " << v << "\n";
            continue;
        }
        // |v| / 2^u < 2^53, and the unit is the least (or the least subnormal).
        const bool fits = std::ldexp(v, -u) < 9007199254740992.0;
        const bool least =
            v == 0 || u == -1074 || std::ldexp(v, -(u - 1)) >= 9007199254740992.0;
        const bool exact = pg::from_units(pg::to_units(v, u), u) == v;
        if (!fits || !least || !exact) {
            ++failures;
            std::cerr << "frame of " << v << ": unit " << u << "\n";
        }
    }
    for (const double v : {std::nan(""), HUGE_VAL})
        if (pg::frame_unit(bits(v)) != pg::kNoFrame) ++failures, std::cerr << "frame of " << v << "\n";
    // Rounding to units is half to even; pixels are half-open.
    if (pg::to_units(2.5, 0) != 2 || pg::to_units(3.5, 0) != 4 || pg::to_units(-2.5, 0) != -2)
        ++failures, std::cerr << "to_units does not round half to even\n";
    if (pg::pixel_of(pg::kHalfPixel - 1) != 0 || pg::pixel_of(pg::kHalfPixel) != 1 ||
        pg::pixel_of(-pg::kHalfPixel) != 0 || pg::pixel_of(-pg::kHalfPixel - 1) != -1)
        ++failures, std::cerr << "pixel_of is not half-open\n";
    std::printf("frames: %d failures\n", failures);
    return failures;
}

IPoint shifted(IPoint p, int64_t sx, int64_t sy) { return {p.x + sx, p.y + sy}; }

int predicates() {
    Random random{42};
    std::vector<Case> cases;
    std::vector<Answer> expected;
    int failures = 0, meets = 0, crosses = 0;
    const int64_t span = 3 * pg::kPixel;
    auto near = [&](IPoint p, int64_t r) {
        return IPoint{p.x + random.in(-r, r), p.y + random.in(-r, r)};
    };
    for (int i = 0; i < 30000; ++i) {
        Case c{};
        // Short segments (the sampling oracle's cost grows with |dx| |dy|)
        // anywhere in a few pixels, some axis-parallel or a point, and a
        // second segment near the first, some through its first point.
        const int64_t r = i % 3 == 0 ? span : (i % 3 == 1 ? 40 : 200);
        c.a = {random.in(-r, r), random.in(-r, r)};
        c.b = near(c.a, 64);
        if (i % 11 == 0) c.b.x = c.a.x;
        if (i % 13 == 0) c.b.y = c.a.y;
        if (i % 17 == 0) c.b = c.a;
        c.c = near(c.a, 64);
        c.d = i % 7 == 0 ? IPoint{2 * c.a.x - c.c.x, 2 * c.a.y - c.c.y} : near(c.a, 64);
        c.px = pg::pixel_of(c.a.x + random.in(-64, 64));
        c.py = pg::pixel_of(c.a.y + random.in(-64, 64));
        Answer want{};
        want.meets = meets_oracle(c.a, c.b, c.px, c.py);
        want.crosses = crossing_oracle(c.a, c.b, c.c, c.d, &want.cx, &want.cy);
        const Answer got = host_answer(c);
        if (!same(got, want)) {
            if (++failures < 10)
                std::cerr << "case " << i << ": meets " << got.meets << "/" << want.meets
                          << " crosses " << got.crosses << "/" << want.crosses << " pixel "
                          << got.cx << "," << got.cy << " / " << want.cx << "," << want.cy << "\n";
        }
        meets += want.meets;
        crosses += want.crosses;
        cases.push_back(c);
        expected.push_back(want);
        // The same, translated by whole pixels to near +-2^52: pixels
        // translate.
        Case far = c;
        const int64_t kx = (int64_t(1) << 45) - 8 - random.in(0, 1000);
        const int64_t ky = -((int64_t(1) << 45) - 8) + random.in(0, 1000);
        const int64_t sx = kx * pg::kPixel, sy = ky * pg::kPixel;
        far.a = shifted(c.a, sx, sy), far.b = shifted(c.b, sx, sy);
        far.c = shifted(c.c, sx, sy), far.d = shifted(c.d, sx, sy);
        far.px += kx, far.py += ky;
        Answer moved = want;
        moved.cx += kx, moved.cy += ky;
        const Answer at_far = host_answer(far);
        if (!same(at_far, moved) && ++failures < 10)
            std::cerr << "case " << i << " translated differs\n";
        cases.push_back(far);
        expected.push_back(moved);
    }
    // Long segments spanning the whole frame, crossing near its corners.
    const int64_t big = (int64_t(1) << 53) - 1;
    for (int i = 0; i < 2000; ++i) {
        Case c{};
        c.a = {-big + random.in(0, 1 << 20), -big + random.in(0, 1 << 20)};
        c.b = {big - random.in(0, 1 << 20), big - random.in(0, 1 << 20)};
        c.c = {-big + random.in(0, 1 << 20), big - random.in(0, 1 << 20)};
        c.d = {big - random.in(0, 1 << 20), -big + random.in(0, 1 << 20)};
        c.px = pg::pixel_of(random.in(-big, big));
        c.py = c.px + random.in(-1, 1);
        cases.push_back(c);
        Answer h = host_answer(c);
        expected.push_back(h);
        // The crossing (near the origin: the segments are nearly the frame's
        // diagonals, numerators of about 160 bits) lies in a pixel both
        // segments meet, and both meet it.
        if (!h.crosses || !pg::segment_meets_pixel(c.a, c.b, h.cx, h.cy) ||
            !pg::segment_meets_pixel(c.c, c.d, h.cx, h.cy) || h.cx < -(1 << 15) ||
            h.cx > (1 << 15) || h.cy < -(1 << 15) || h.cy > (1 << 15))
            if (++failures < 10) std::cerr << "frame-wide crossing " << i << " is wrong\n";
    }
    const auto device = device_answers(cases);
    int differ = 0;
    for (size_t i = 0; i < cases.size(); ++i)
        if (!same(device[i], expected[i])) ++differ;
    if (differ) std::cerr << differ << " device answers differ from the host's\n";
    std::printf("predicates: %zu cases (%d meet, %d cross), %d failures, %d device differences\n",
                cases.size(), meets, crosses, failures, differ);
    return failures + differ;
}

}  // namespace

int main() {
    try {
        const int failures = frames() + predicates();
        if (failures) {
            std::cerr << failures << " failure(s)\n";
            return 1;
        }
        std::printf("grid predicates: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
