// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "cugeo/geometry/cuda/device/ring_classification.cuh"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using cugeo::geometry::cuda::device::PointLocation;
using cugeo::geometry::cuda::device::classify_ring_binary64;
struct Vertex { double x, y; };
struct Direct {
    const Vertex* vertices;
    __device__ Vertex operator()(uint64_t i) const { return vertices[i]; }
};
struct Indirect {
    const Vertex* vertices;
    const uint64_t* indices;
    __device__ Vertex operator()(uint64_t i) const { return vertices[indices[i]]; }
};
struct Ring {
    Vertex direct[6];
    Vertex indirect[6];
    uint64_t indices[6];
    uint64_t count;
};
constexpr unsigned width = 37, height = 57, probes = width * height;
constexpr unsigned special = 10;

__global__ void locate(Ring ring, PointLocation* output) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= probes) return;
    const double x = -1.0 + (i % width) * 0.25;
    const double y = -4.0 + (i / width) * 0.25;
    output[2 * i] = classify_ring_binary64(ring.count, Direct{ring.direct}, x, y);
    output[2 * i + 1] = classify_ring_binary64(ring.count,
        Indirect{ring.indirect, ring.indices}, x, y);
}

__global__ void exceptional(Ring ring, PointLocation* output) {
    const unsigned i = threadIdx.x;
    if (i < 4) output[i] = classify_ring_binary64(i, Direct{nullptr}, 3, 0);
    if (i == 4) output[i] = classify_ring_binary64(5, Direct{nullptr}, nan(""), 0);
    if (i == 5) output[i] = classify_ring_binary64(5, Direct{nullptr}, 0, nan(""));
    if (i == 6) output[i] = classify_ring_binary64(5, Direct{ring.direct},
        __dadd_rn(0x1.fffffffffffffp+1023, 0x1.fffffffffffffp+1023), 0);
    if (i == 7) output[i] = classify_ring_binary64(5, Direct{ring.direct}, 3,
        __dadd_rn(-0x1.fffffffffffffp+1023, -0x1.fffffffffffffp+1023));
    if (i == 8) output[i] = classify_ring_binary64(5, Direct{ring.direct},
        0x1.fffffffffffffp+1023, 0);
    if (i == 9) {
        const Vertex repeated[4]{{0, 0}, {0, 0}, {0, 0}, {0, 0}};
        output[i] = classify_ring_binary64(4, Direct{repeated}, -0.0, 0.0);
    }
}

void cuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

PointLocation rectangle(double x, double y) {
    // Independent axis-aligned interval model; no edge or crossing arithmetic.
    if (x < 1.25 || x > 6.75 || y < -2.5 || y > 8.5) return PointLocation::outside;
    if (x == 1.25 || x == 6.75 || y == -2.5 || y == 8.5) return PointLocation::boundary;
    return PointLocation::interior;
}
}  // namespace

int main() {
    PointLocation* device = nullptr;
    try {
        cuda(cudaMalloc(&device, 2 * probes * sizeof(PointLocation)));
        std::vector<PointLocation> output(2 * probes);
        size_t checked = 0;
        for (bool reverse : {false, true}) {
            for (bool duplicate : {false, true}) {
                std::vector<Vertex> vertices{{1.25, -2.5}, {6.75, -2.5},
                                             {6.75, 8.5}, {1.25, 8.5}, {1.25, -2.5}};
                if (reverse) std::reverse(vertices.begin(), vertices.end());
                if (duplicate) vertices.insert(vertices.begin() + 2, vertices[1]);
                Ring ring{};
                ring.count = vertices.size();
                const uint64_t indices[]{2, 4, 1, 3, 0, 5};
                for (size_t i = 0; i < vertices.size(); ++i) {
                    ring.direct[i] = vertices[i];
                    ring.indices[i] = indices[i];
                    ring.indirect[indices[i]] = vertices[i];
                }
                locate<<<(probes + 127) / 128, 128>>>(ring, device);
                cuda(cudaGetLastError());
                cuda(cudaMemcpy(output.data(), device, output.size() * sizeof(PointLocation), cudaMemcpyDeviceToHost));
                for (unsigned i = 0; i < probes; ++i) {
                    const auto expected = rectangle(-1.0 + (i % width) * 0.25,
                                                    -4.0 + (i / width) * 0.25);
                    for (unsigned access = 0; access < 2; ++access) {
                        if (output[2 * i + access] != expected) {
                            std::fprintf(stderr, "rectangle location differs: reverse=%d duplicate=%d probe=%u access=%u\n",
                                         reverse, duplicate, i, access);
                            throw std::runtime_error("rectangle location mismatch");
                        }
                        ++checked;
                    }
                }
                if (!reverse && !duplicate) {
                    exceptional<<<1, 32>>>(ring, device);
                    cuda(cudaGetLastError());
                    cuda(cudaMemcpy(output.data(), device, special * sizeof(PointLocation), cudaMemcpyDeviceToHost));
                    for (unsigned i = 0; i < special; ++i) {
                        if (output[i] != PointLocation::outside) {
                            std::fprintf(stderr, "exceptional location differs: probe=%u\n", i);
                            throw std::runtime_error("exceptional location mismatch");
                        }
                        ++checked;
                    }
                }
            }
        }
        cuda(cudaFree(device)); device = nullptr;
        std::printf("ring classification: %zu independent location checks passed\n", checked);
        return 0;
    } catch (const std::exception& error) {
        if (device) cudaFree(device);
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
