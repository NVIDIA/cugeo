// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// float_down / float_up, the binary32 box sides the order-key hash and the
// distance part boxes read, against fixed vectors and a host model of the
// contract in serialized_box.cuh: the binary32 neighbours of d by
// round-to-nearest conversion and nextafterf, clamped to +-FLT_MAX, every NaN
// 7fffffff.

#include "../../src/geometry/serialized_box.cuh"
#include "splitmix.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void round_sides(const double* in, uint64_t n, uint32_t* down, uint32_t* up) {
    for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        down[i] = __float_as_uint(cugeo_geometry_cuda::geometry::float_down(in[i]));
        up[i] = __float_as_uint(cugeo_geometry_cuda::geometry::float_up(in[i]));
    }
}

uint32_t bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

double from_bits(uint64_t b) {
    double d;
    std::memcpy(&d, &b, 8);
    return d;
}

float from_bits32(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// The model's conversion stays inside the binary32 range, where it is
// defined; past it the contract's clamp decides.
uint32_t model(double d, bool upward) {
    if (std::isnan(d)) return 0x7fffffffu;
    if (d >= double(FLT_MAX)) return bits(FLT_MAX);
    if (d <= -double(FLT_MAX)) return bits(-FLT_MAX);
    const float nearest = float(d);
    if (double(nearest) == d) return bits(nearest);
    const bool past = upward ? double(nearest) < d : double(nearest) > d;
    return bits(past ? std::nextafterf(nearest, upward ? INFINITY : -INFINITY) : nearest);
}

struct Vector {
    double in;
    uint32_t down, up;
};

}  // namespace

int main() try {
    // Box sides at the binary32 boundaries: exact values, a rounding step,
    // the clamp past FLT_MAX (infinities and DBL_MAX included), subnormal
    // results below 2^-126 and signed zeros.
    const Vector vectors[] = {
        {1.0, 0x3f800000u, 0x3f800000u},
        {999.99997, 0x4479ffffu, 0x447a0000u},
        {3.4028234663852882e38, 0x7f7ffffeu, 0x7f7fffffu},
        {3.402823466385289e38, 0x7f7fffffu, 0x7f7fffffu},
        {1e39, 0x7f7fffffu, 0x7f7fffffu},
        {-1e39, 0xff7fffffu, 0xff7fffffu},
        {INFINITY, 0x7f7fffffu, 0x7f7fffffu},
        {-INFINITY, 0xff7fffffu, 0xff7fffffu},
        {DBL_MAX, 0x7f7fffffu, 0x7f7fffffu},
        {1e-50, 0x00000000u, 0x00000001u},
        {-1e-50, 0x80000001u, 0x80000000u},
        {4.9e-324, 0x00000000u, 0x00000001u},
        {0.0, 0x00000000u, 0x00000000u},
        {-0.0, 0x80000000u, 0x80000000u},
        {0x1p-149, 0x00000001u, 0x00000001u},
        {0x1.8p-149, 0x00000001u, 0x00000002u},
        {-0x1.8p-149, 0x80000002u, 0x80000001u},
        {0x1.fffffep-127, 0x007fffffu, 0x00800000u},
        {NAN, 0x7fffffffu, 0x7fffffffu},
        {-NAN, 0x7fffffffu, 0x7fffffffu},
        {from_bits(0x7ff0000000000001ull), 0x7fffffffu, 0x7fffffffu},
        {from_bits(0xfff8dead0000beefull), 0x7fffffffu, 0x7fffffffu},
    };
    std::vector<double> in;
    for (const auto& v : vectors) in.push_back(v.in);
    const size_t fixed = in.size();
    for (int e = -1100; e <= 1030; ++e)
        for (const double s : {1.0, -1.0}) {
            const double p = s * std::ldexp(1.0, e);
            in.insert(in.end(), {p, std::nextafter(p, 0.0), std::nextafter(p, s * INFINITY)});
        }
    generated_rows::Random random{2994};
    auto word = [&random] { return uint64_t(random.next() * 0x1p53) ^ (uint64_t(random.next() * 0x1p53) << 11); };
    for (int i = 0; i < (1 << 20); ++i) {
        in.push_back(from_bits(word()));
        const double f = from_bits32(uint32_t(word()));
        in.insert(in.end(), {f, std::nextafter(f, -INFINITY), std::nextafter(f, INFINITY)});
    }

    const uint64_t n = in.size();
    double* d_in = nullptr;
    uint32_t *d_down = nullptr, *d_up = nullptr;
    check(cudaMalloc(&d_in, n * sizeof(double)));
    check(cudaMalloc(&d_down, n * sizeof(uint32_t)));
    check(cudaMalloc(&d_up, n * sizeof(uint32_t)));
    check(cudaMemcpy(d_in, in.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    round_sides<<<256, 256>>>(d_in, n, d_down, d_up);
    check(cudaGetLastError());
    std::vector<uint32_t> down(n), up(n);
    check(cudaMemcpy(down.data(), d_down, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(up.data(), d_up, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    check(cudaFree(d_in));
    check(cudaFree(d_down));
    check(cudaFree(d_up));

    uint64_t failures = 0;
    auto fail = [&failures](const char* what, uint64_t i, double d, uint32_t got, uint32_t want) {
        if (failures++ < 10)
            std::fprintf(stderr, "%s [%llu] %a: got %08x want %08x\n", what,
                         static_cast<unsigned long long>(i), d, got, want);
    };
    for (size_t i = 0; i < fixed; ++i) {
        if (down[i] != vectors[i].down) fail("vector float_down", i, in[i], down[i], vectors[i].down);
        if (up[i] != vectors[i].up) fail("vector float_up", i, in[i], up[i], vectors[i].up);
    }
    for (uint64_t i = 0; i < n; ++i) {
        const uint32_t want_down = model(in[i], false), want_up = model(in[i], true);
        if (down[i] != want_down) fail("model float_down", i, in[i], down[i], want_down);
        if (up[i] != want_up) fail("model float_up", i, in[i], up[i], want_up);
    }
    if (failures) {
        std::cerr << "serialized box: " << failures << " mismatches of " << 2 * n << "\n";
        return 1;
    }
    std::cout << "serialized box: ok (" << 2 * n << " sides)\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "serialized box: " << error.what() << "\n";
    return 1;
}
