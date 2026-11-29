// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Binary64 midpoint enclosures against exact dyadic integer arithmetic.
// Ray-box checks retain every exact intersection and coincident copy, and
// reject separated boxes that the whole-segment bounds retain.
#include "src/device/region_union_ray_bounds.cuh"

#include <cuda_runtime.h>

#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace mid = cugeo_geometry_cuda::geometry::midpoint;

void expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void checked(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

uint64_t bits(double value) {
    uint64_t out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}
double value_of(uint64_t value) {
    double out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

// Magnitudes in units of 2^-1075. A finite binary64 has at most 2099
// bits in these units; 2176 bits also hold the sum of three such terms.
using Integer = std::array<uint64_t, 34>;
void add_bit(Integer& sum, unsigned bit) {
    size_t at = bit / 64;
    uint64_t carry = uint64_t(1) << (bit % 64);
    while (carry) {
        expect(at < sum.size(), "exact oracle overflow");
        const uint64_t before = sum[at];
        sum[at++] += carry;
        carry = sum[at - 1] < before;
    }
}
void add_value(Integer& positive, Integer& negative, double value, bool negate, bool twice) {
    const uint64_t raw = bits(value);
    const unsigned exponent = unsigned((raw >> 52) & 0x7ffu);
    expect(exponent != 0x7ffu, "non-finite exact oracle input");
    const uint64_t mantissa = (raw & 0xfffffffffffffull) | (exponent ? uint64_t(1) << 52 : 0);
    const unsigned shift = (exponent ? exponent : 1) + unsigned(twice);
    Integer& target = (bool(raw >> 63) != negate) ? negative : positive;
    for (unsigned bit = 0; bit < 53; ++bit)
        if ((mantissa >> bit) & 1u) add_bit(target, shift + bit);
}

// sign(2 v - a - b), obtained without any floating arithmetic.
int compare_midpoint(double v, double a, double b) {
    Integer positive{}, negative{};
    add_value(positive, negative, v, false, true);
    add_value(positive, negative, a, true, false);
    add_value(positive, negative, b, true, false);
    for (size_t i = positive.size(); i-- > 0;)
        if (positive[i] != negative[i]) return positive[i] > negative[i] ? 1 : -1;
    return 0;
}

struct Pair { double a, b; };
bool enclosed(const Pair& p, const mid::Interval& interval) {
    if (!std::isfinite(p.a) || !std::isfinite(p.b))
        return interval.lower == -INFINITY && interval.upper == INFINITY;
    return std::isfinite(interval.lower) && std::isfinite(interval.upper) &&
           compare_midpoint(interval.lower, p.a, p.b) <= 0 &&
           compare_midpoint(interval.upper, p.a, p.b) >= 0;
}

__global__ void evaluate(const Pair* pairs, size_t count, mid::Interval* out) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = mid::enclosure(pairs[i].a, pairs[i].b);
}

template<class Input, class Output, class Launch>
std::vector<Output> device_answers(const std::vector<Input>& input, Launch launch) {
    expect(!input.empty(), "empty numerical test corpus");
    Input* device_input = nullptr;
    Output* device_output = nullptr;
    checked(cudaMalloc(&device_input, input.size() * sizeof(Input)));
    checked(cudaMalloc(&device_output, input.size() * sizeof(Output)));
    checked(cudaMemcpy(device_input, input.data(), input.size() * sizeof(Input), cudaMemcpyHostToDevice));
    launch(device_input, input.size(), device_output);
    checked(cudaGetLastError());
    std::vector<Output> out(input.size());
    checked(cudaMemcpy(out.data(), device_output, out.size() * sizeof(Output), cudaMemcpyDeviceToHost));
    checked(cudaFree(device_output));
    checked(cudaFree(device_input));
    return out;
}

struct BoxCase { double ax, ay, bx, by, min_y, max_x, max_y; int expected; };
__global__ void boxes(const BoxCase* cases, size_t count, int* out) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto c = cases[i];
        out[i] = cugeo_geometry_cuda::region_union::detail::ray_bounds(c.ax, c.ay, c.bx, c.by).reaches(c.min_y, c.max_x, c.max_y);
    }
}

void ray_boxes() {
    std::vector<BoxCase> cases{
        {0, 0, 16, 16, 0, 16, 7, 0},
        {0, 0, 16, 16, 9, 16, 16, 0},
        {0, 0, 16, 16, 0, 7, 16, 0},
        {0, 0, 16, 16, 8, 8, 8, 1},
        {0, 0, 16, 16, 8, 20, 8, 1},
        {0, 0, 16, 16, 0, 16, 16, 1},
        {16, 16, 0, 0, 0, 16, 16, 1},
        {0, -0.0, 16, 0.0, 0, 16, 0, 1},
        {0, -8, 0, 8, -8, 0, 8, 1},
        {DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX, 1},
        {0, 0, DBL_TRUE_MIN, DBL_TRUE_MIN, 0, DBL_TRUE_MIN, DBL_TRUE_MIN, 1},
        {INFINITY, 0, 1, 0, 0, -DBL_MAX, 0, 1},
        {0, NAN, 0, 1, -DBL_MAX, 0, -DBL_MAX, 1},
    };
    const size_t witnesses = cases.size();
    uint64_t state = 7919;
    auto ordinate = [&]() {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        return double(int64_t(state % 4097) - 2048) * 0.5;
    };
    for (int i = 0; i < 10000; ++i) {
        BoxCase c{ordinate(), ordinate(), ordinate(), ordinate(), ordinate(), ordinate(), ordinate(), -1};
        if (c.min_y > c.max_y) std::swap(c.min_y, c.max_y);
        cases.push_back(c);
    }
    const auto answers = device_answers<BoxCase, int>(cases, [](auto* in, size_t n, auto* out) {
        boxes<<<unsigned((n + 127) / 128), 128>>>(in, n, out);
    });
    size_t separated = 0, intersections = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto c = cases[i];
        if (i < witnesses) expect(answers[i] == c.expected, "ray-box expected decision differs");
        if (!std::isfinite(c.ax) || !std::isfinite(c.ay) ||
            !std::isfinite(c.bx) || !std::isfinite(c.by)) continue;
        const bool exact = compare_midpoint(c.max_x, c.ax, c.bx) >= 0 &&
                           compare_midpoint(c.max_y, c.ay, c.by) >= 0 &&
                           compare_midpoint(c.min_y, c.ay, c.by) <= 0;
        expect(!exact || answers[i], "ray filter discarded an exact intersection");
        intersections += exact;
        const bool loose = !(c.max_x < std::fmin(c.ax, c.bx) ||
                             c.max_y < std::fmin(c.ay, c.by) || c.min_y > std::fmax(c.ay, c.by));
        separated += loose && !answers[i];
    }
    expect(separated >= 3 && intersections >= 6, "ray-box checks did not exercise pruning and equality");
}

void enclosures() {
    const double extremes[] = {0.0, -0.0, DBL_TRUE_MIN, -DBL_TRUE_MIN,
        2 * DBL_TRUE_MIN, -3 * DBL_TRUE_MIN, DBL_MIN, -DBL_MIN,
        1.0, std::nextafter(1.0, INFINITY), -1.0, DBL_MAX, -DBL_MAX,
        std::nextafter(DBL_MAX, 0.0), INFINITY, -INFINITY, NAN};
    std::vector<Pair> pairs;
    for (double a : extremes) for (double b : extremes) pairs.push_back({a, b});
    uint64_t random = 0x9e3779b97f4a7c15ull;
    auto next = [&]() {
        random ^= random << 13; random ^= random >> 7; random ^= random << 17;
        return random;
    };
    for (int i = 0; i < 20000; ++i) {
        const double a = value_of(next()), b = value_of(next());
        pairs.push_back({a, b});
        if (std::isfinite(a)) {
            pairs.push_back({a, -a});
            pairs.push_back({a, std::nextafter(a, 0.0)});
        }
    }
    const auto answers = device_answers<Pair, mid::Interval>(pairs, [](auto* in, size_t n, auto* out) {
        evaluate<<<unsigned((n + 127) / 128), 128>>>(in, n, out);
    });
    for (size_t i = 0; i < pairs.size(); ++i)
        expect(enclosed(pairs[i], answers[i]), "interval does not enclose exact rational midpoint");
    expect(!enclosed({0, DBL_TRUE_MIN}, {0, 0}), "oracle accepted a rounded subnormal midpoint");
    expect(!enclosed({DBL_MAX, DBL_MAX}, {INFINITY, INFINITY}), "oracle accepted midpoint overflow");
    const double adjacent = std::nextafter(1.0, INFINITY);
    expect(!enclosed({1, adjacent}, {1, 1}), "oracle accepted a rounded adjacent midpoint");
    expect(compare_midpoint(0, DBL_MAX, -DBL_MAX) == 0 &&
           compare_midpoint(DBL_TRUE_MIN, 0, DBL_TRUE_MIN) > 0 &&
           compare_midpoint(-DBL_TRUE_MIN, 0, -DBL_TRUE_MIN) < 0,
           "independent dyadic oracle anchor failed");
    std::cout << pairs.size() << " exact rational midpoint enclosures\n";
}
}  // namespace

int main() {
    try {
        enclosures();
        ray_boxes();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
