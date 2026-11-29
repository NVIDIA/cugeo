// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the device contract of cugeo_geometry_cuda_cpp_count_empty_parts
// (src/device/empty_parts.h) against a host count of the same offsets: the
// parts p < n with part_rings[p] == part_rings[p + 1], n being `parts` or the
// device bound when smaller, and one launch when parts != 0. Offsets of
// 1200001 parts outnumber the threads the count keeps resident on any GPU
// the gate runs, so its threads stride and every warp's sum combines.
// Does not own: the producers that publish the count
// (tests/sdk/geometry_empty_parts_producers.cpp).

#include "src/device/empty_parts.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::fprintf(stderr, "empty parts count: %s\n", message.c_str());
        ++failures;
    }
}

void cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "empty parts count: %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

std::uint64_t host_count(const std::vector<std::uint64_t>& part_rings, std::uint64_t n) {
    std::uint64_t count = 0;
    for (std::uint64_t p = 0; p < n; ++p) count += part_rings[p] == part_rings[p + 1];
    return count;
}

// Offsets of `parts` parts where part p holds rings(p) rings.
template <class Rings>
std::vector<std::uint64_t> offsets(std::uint64_t parts, Rings rings) {
    std::vector<std::uint64_t> out{0};
    for (std::uint64_t p = 0; p < parts; ++p) out.push_back(out.back() + rings(p));
    return out;
}

// The device count of `part_rings` over `parts` parts, bounded by `bound`
// (no bound when negative), and its launches.
void check(const std::vector<std::uint64_t>& part_rings, std::uint64_t parts, long long bound,
           const std::string& what, cudaStream_t stream) {
    std::uint64_t *rings = nullptr, *count = nullptr, *bound_word = nullptr;
    cuda(cudaMalloc(&rings, part_rings.size() * 8), "allocate offsets");
    cuda(cudaMalloc(&count, 8), "allocate count");
    cuda(cudaMalloc(&bound_word, 8), "allocate bound");
    cuda(cudaMemcpyAsync(rings, part_rings.data(), part_rings.size() * 8, cudaMemcpyHostToDevice, stream),
         "upload offsets");
    const std::uint64_t bound_value = bound < 0 ? 0 : std::uint64_t(bound);
    cuda(cudaMemcpyAsync(bound_word, &bound_value, 8, cudaMemcpyHostToDevice, stream), "upload bound");
    cuda(cudaMemsetAsync(count, 0xff, 8, stream), "poison count");
    std::uint64_t launches = 0;
    cuda(cudaError_t(cugeo_geometry_cuda_cpp_count_empty_parts(parts ? rings : nullptr, parts,
                                                 bound < 0 ? nullptr : bound_word, count, stream,
                                                 &launches)),
         "count");
    std::uint64_t device = 0;
    cuda(cudaMemcpyAsync(&device, count, 8, cudaMemcpyDeviceToHost, stream), "download count");
    cuda(cudaStreamSynchronize(stream), "synchronize");
    const std::uint64_t n = bound >= 0 && bound_value < parts ? bound_value : parts;
    const auto expected = host_count(part_rings, n);
    expect(device == expected, what + ": count " + std::to_string(device) + ", host " +
                                   std::to_string(expected));
    expect(launches == (parts ? 1u : 0u), what + ": launches " + std::to_string(launches));
    cudaFree(rings);
    cudaFree(count);
    cudaFree(bound_word);
    std::printf("%s: parts=%llu count=%llu\n", what.c_str(), static_cast<unsigned long long>(parts),
                static_cast<unsigned long long>(device));
}

}  // namespace

int main() {
    cuda(cudaFree(nullptr), "initialize");
    cudaStream_t stream{};
    cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const auto every_third = [](std::uint64_t p) { return p % 3 == 1 ? 0u : 1u + p % 2; };
    check({0}, 0, -1, "no part", stream);
    check(offsets(1, [](std::uint64_t) { return 0u; }), 1, -1, "one ringless part", stream);
    check(offsets(37, every_third), 37, -1, "37 parts, every third ringless", stream);
    const auto large = offsets(1200001, every_third);
    check(large, 1200001, -1, "1200001 parts, every third ringless", stream);
    check(offsets(1200001, [](std::uint64_t) { return 0u; }), 1200001, -1, "1200001 ringless parts",
          stream);
    check(large, 1200001, 700000, "bounded below the parts", stream);
    check(large, 1200001, 0, "bounded at zero", stream);
    check(large, 1200001, 5000000, "bound above the parts", stream);
    cudaStreamDestroy(stream);
    if (failures) return 1;
    std::puts("empty parts count: ok");
    return 0;
}
