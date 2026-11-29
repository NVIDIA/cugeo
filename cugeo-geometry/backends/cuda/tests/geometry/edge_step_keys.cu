// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// edge_step_xy compares coordinates through order_key, skips the orientation
// outside the edge's X interval and filters it; on adversarial finite inputs
// it must match binary64 coordinate comparisons with the integer-only exact
// sign (orient_unbounded) on every edge.
#include "geometry/point_region.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

__device__ int reference_step(int64_t& winding, double ax, double ay,
                              double bx, double by, double px, double py) {
    if ((ax == bx && ay == by) || py < fmin(ay, by) || py > fmax(ay, by))
        return -1;
    const int side = cugeo_geometry_cuda::geometry::orient_unbounded(ax, ay, bx, by, px, py);
    if (side == 0 && px >= fmin(ax, bx) && px <= fmax(ax, bx))
        return cugeo_geometry_cuda::geometry::Boundary;
    if (ay <= py && py < by && side > 0)
        ++winding;
    else if (by <= py && py < ay && side < 0)
        --winding;
    return -1;
}

__device__ uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

__global__ void compare(const double* pool, uint32_t pool_size, uint64_t cases,
                        unsigned long long* mismatches,
                        unsigned long long* evaluated) {
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < cases; i += stride) {
        double v[6];
        auto state = mix(i + 0x9e3779b97f4a7c15ULL);
        for (auto& value : v) {
            state = mix(state);
            value = pool[state % pool_size];
            // Half the cases share a coordinate with another slot, so
            // ties, repeated vertices and on-edge points are frequent.
            if ((state >> 40) % 4 == 0) value = v[(state >> 20) % 6];
        }
        int64_t expected_winding = 0, winding = 0;
        const auto expected = reference_step(expected_winding, v[0], v[1],
                                             v[2], v[3], v[4], v[5]);
        const auto got = cugeo_geometry_cuda::geometry::edge_step_xy(
            winding, v[0], v[1], v[2], v[3], v[4], v[5]);
        if (got != expected || winding != expected_winding)
            atomicAdd(mismatches, 1ull);
        if (expected >= 0 || expected_winding) atomicAdd(evaluated, 1ull);
    }
}

}  // namespace

int main() {
    std::vector<double> pool = {0.0,
                                -0.0,
                                DBL_MIN,
                                -DBL_MIN,
                                DBL_TRUE_MIN,
                                -DBL_TRUE_MIN,
                                4 * DBL_TRUE_MIN,
                                1.0,
                                -1.0,
                                std::nextafter(1.0, 2.0),
                                std::nextafter(1.0, 0.0),
                                -std::nextafter(1.0, 2.0),
                                2.0,
                                0.5,
                                -0.5,
                                1e-300,
                                -1e-300,
                                1e300,
                                -1e300,
                                DBL_MAX,
                                -DBL_MAX,
                                1e154,
                                -1e154,
                                73.99,
                                -73.99,
                                40.75,
                                std::nextafter(40.75, 41.0)};
    uint64_t seed = 12345;
    for (int i = 0; i < 4000; ++i) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        const double unit = double(seed >> 11) / double(1ULL << 53);
        pool.push_back((unit - 0.5) * 360.0);
        pool.push_back(std::ldexp(unit - 0.5, int(seed % 2000) - 1000));
    }
    double* device_pool = nullptr;
    unsigned long long* counters = nullptr;
    if (cudaMalloc(&device_pool, pool.size() * sizeof(double)) ||
        cudaMalloc(&counters, 2 * sizeof(unsigned long long)) ||
        cudaMemcpy(device_pool, pool.data(), pool.size() * sizeof(double),
                   cudaMemcpyHostToDevice) ||
        cudaMemset(counters, 0, 2 * sizeof(unsigned long long))) {
        std::fprintf(stderr, "edge_step_keys: CUDA setup failed\n");
        return 1;
    }
    constexpr uint64_t cases = uint64_t(1) << 26;
    compare<<<1024, 256>>>(device_pool, uint32_t(pool.size()), cases,
                           counters, counters + 1);
    unsigned long long host[2]{};
    if (cudaMemcpy(host, counters, sizeof(host), cudaMemcpyDeviceToHost)) {
        std::fprintf(stderr, "edge_step_keys: CUDA run failed\n");
        return 1;
    }
    cudaFree(device_pool);
    cudaFree(counters);
    if (host[0] || host[1] < cases / 64) {
        std::fprintf(stderr,
                     "edge_step_keys: %llu mismatches, %llu evaluated\n",
                     host[0], host[1]);
        return 1;
    }
    std::printf("edge_step_keys: %llu cases identical (%llu non-trivial)\n",
                static_cast<unsigned long long>(cases), host[1]);
    return 0;
}
