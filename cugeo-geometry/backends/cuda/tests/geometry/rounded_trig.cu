// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the test that the fast path of geometry/rounded_trig.cuh returns
// exactly what the full double-double evaluation returns, for sin, cos and
// atan2 over random arguments (wide magnitudes, near multiples of pi/2, near
// the axes), and how often it falls back.
// Does not own: the correct rounding of the full evaluation itself.

#include "src/geometry/rounded_trig.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace trig = cugeo_geometry_cuda::geometry::rounded_trig;

__device__ uint64_t mix(uint64_t v) {
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdull;
    v ^= v >> 33;
    v *= 0xc4ceb9fe1a85ec53ull;
    return v ^ (v >> 33);
}

// A double in [-1, 1) scaled by 2^e, from the bits of `v`.
__device__ double scaled(uint64_t v, int e) {
    const double unit = double(int64_t(v) >> 11) * 0x1p-52;
    return ldexp(unit, e);
}

// Argument i of set `set`: 0 angles in [-8, 8), 1 near multiples of pi/2,
// 2 magnitudes 2^-30..2^20.
__device__ double angle(int set, uint64_t i) {
    const uint64_t v = mix(i * 0x9e3779b97f4a7c15ull + uint64_t(set));
    if (set == 0) return scaled(v, 3);
    if (set == 1) {
        const double k = double(int64_t(mix(v) % 2001) - 1000);
        return __dadd_rn(__dmul_rn(k, 0x1.921fb54442d18p+0), scaled(v, -int(v % 40) - 10));
    }
    return scaled(v, int(mix(v) % 51) - 30);
}

struct Counts {
    unsigned long long mismatches, sin_fallbacks;
};

__global__ void sin_cos_kernel(int set, uint64_t n, Counts* counts) {
    unsigned long long mismatches = 0, fallbacks = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const double x = angle(set, i);
        if (trig::sin(x) != trig::sin_full(x)) ++mismatches;
        if (trig::cos(x) != trig::cos_full(x)) ++mismatches;
        if (x != 0.0 && fabs(x) <= 0x1p20) {
            const auto red = trig::reduce(x);
            const bool series_sine = (red.quadrant & 1) == 0;
            const auto v = trig::series_fast(red, series_sine);
            if (!trig::rounds_to_hi(v, ldexp(fabs(v.hi), -74))) ++fallbacks;
        }
    }
    atomicAdd(&counts->mismatches, mismatches);
    atomicAdd(&counts->sin_fallbacks, fallbacks);
}

// (y, x) of set `set`: 0 random magnitudes 2^-40..2^40 each, 1 near the
// axes (one coordinate 2^-60..2^-10 of the other), 2 near the diagonals.
__global__ void atan2_kernel(int set, uint64_t n, Counts* counts) {
    unsigned long long mismatches = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t v = mix(i * 0x9e3779b97f4a7c15ull + 7919u * uint64_t(set + 1));
        const uint64_t w = mix(v);
        double y = scaled(v, int(w % 81) - 40), x = scaled(w, int(v % 81) - 40);
        if (set == 1) {
            if (v & 1) y = __dmul_rn(x, scaled(mix(w), -int(w % 51) - 10));
            else x = __dmul_rn(y, scaled(mix(w), -int(w % 51) - 10));
        } else if (set == 2) {
            y = __dmul_rn(x, __dadd_rn(1.0, scaled(mix(w), -int(w % 40) - 10)));
            if (v & 1) y = -y;
        }
        if (trig::atan2(y, x) != trig::atan2_full(y, x)) ++mismatches;
    }
    atomicAdd(&counts->mismatches, mismatches);
}

void checked(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

}  // namespace

// Usage: cugeo_geometry_cuda_rounded_trig [arguments per set, default 2^22]
int main(int argc, char** argv) {
    try {
        const uint64_t n = argc > 1 ? std::stoull(argv[1]) : (uint64_t(1) << 22);
        Counts* counts = nullptr;
        checked(cudaMalloc(&counts, sizeof(Counts)), "allocate");
        int failures = 0;
        for (int set = 0; set < 3; ++set) {
            Counts host{};
            checked(cudaMemset(counts, 0, sizeof(Counts)), "clear");
            sin_cos_kernel<<<1024, 128>>>(set, n, counts);
            checked(cudaMemcpy(&host, counts, sizeof(Counts), cudaMemcpyDeviceToHost), "sin/cos");
            std::printf("sin/cos set %d: %llu of %llu arguments differ; sin fallbacks %llu\n", set,
                        host.mismatches, static_cast<unsigned long long>(n), host.sin_fallbacks);
            failures += host.mismatches != 0;
            checked(cudaMemset(counts, 0, sizeof(Counts)), "clear");
            atan2_kernel<<<1024, 128>>>(set, n, counts);
            checked(cudaMemcpy(&host, counts, sizeof(Counts), cudaMemcpyDeviceToHost), "atan2");
            std::printf("atan2 set %d: %llu of %llu arguments differ\n", set, host.mismatches,
                        static_cast<unsigned long long>(n));
            failures += host.mismatches != 0;
        }
        cudaFree(counts);
        if (failures) {
            std::cerr << "the fast path differs from the full evaluation\n";
            return 1;
        }
        std::printf("rounded trig: fast path equals the full evaluation\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
