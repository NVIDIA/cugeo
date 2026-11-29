// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Helpers shared by the index traversal benchmark's translation units:
// fail-fast REQUIRE and CUDA checks, an owning device array, host timing
// and the timed-run count that --runs sets.

#include "index/candidate_index.h"
#include "primitives/bridge.h"
#include "index/quadtree.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace traversal_benchmark {

using namespace cugeo_geometry_cuda::index;
namespace qt = cugeo_geometry_cuda::index::quadtree;
using Clock = std::chrono::steady_clock;

#define REQUIRE(value)                                                    \
    do {                                                                  \
        if (!(value)) {                                                   \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #value); \
            std::exit(1);                                                 \
        }                                                                 \
    } while (0)
#define CUDA(value) REQUIRE((value) == cudaSuccess)

inline int timed_runs = 3;

template <class T>
struct Device {
    T* data = nullptr;
    std::uint64_t count = 0;
    Device() = default;
    explicit Device(std::uint64_t n) : count(n) {
        if (n) CUDA(cudaMalloc(&data, sizeof(T) * n));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&& other) noexcept
        : data(std::exchange(other.data, nullptr)),
          count(std::exchange(other.count, 0)) {}
    Device& operator=(Device&& other) noexcept {
        if (this != &other) {
            if (data) cudaFree(data);
            data = std::exchange(other.data, nullptr);
            count = std::exchange(other.count, 0);
        }
        return *this;
    }
    ~Device() {
        if (data) cudaFree(data);
    }
    void upload(const std::vector<T>& host) {
        REQUIRE(host.size() == count);
        if (count)
            CUDA(cudaMemcpy(data, host.data(), sizeof(T) * count,
                            cudaMemcpyHostToDevice));
    }
    std::vector<T> download(std::uint64_t n) const {
        std::vector<T> host(n);
        if (n)
            CUDA(cudaMemcpy(host.data(), data, sizeof(T) * n,
                            cudaMemcpyDeviceToHost));
        return host;
    }
};

inline double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

inline double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

using Pairs = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

template <class T>
Device<T> upload(const std::vector<T>& host) {
    Device<T> out(host.size());
    out.upload(host);
    return out;
}

// The candidate box {xmin, ymin, xmax, ymax} of each of `boxes`, in order.
template <class Box>
std::vector<CandidateBox> candidate_boxes(const std::vector<Box>& boxes) {
    std::vector<CandidateBox> out;
    out.reserve(boxes.size());
    for (const auto& b : boxes) out.push_back({b.xmin, b.ymin, b.xmax, b.ymax});
    return out;
}

// The C++ primitive provider's context on the current device and driver
// context, with the default stream. Initializes the runtime; exits when no
// driver context is current.
inline cugeo_geometry_cuda_primitive_context primitive_context() {
    CUDA(cudaFree(nullptr));
    int device = -1;
    CUDA(cudaGetDevice(&device));
    CUcontext current = nullptr;
    REQUIRE(cuCtxGetCurrent(&current) == CUDA_SUCCESS && current);
    return {sizeof(cugeo_geometry_cuda_primitive_context), CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER, device, 0, current, nullptr};
}

// The batch cursor storage bytes `view` needs for `count` queries under
// Continuation paging. Exits unless the query succeeds with nonzero bytes.
inline std::uint64_t batch_storage_bytes(const CandidateIndexView& view,
                                         std::uint64_t count) {
    CandidateCursorRequirements required{};
    REQUIRE(candidate_batch_requirements(view, count,
                                         CandidateBatchPaging::Continuation,
                                         &required) ==
                CandidateStatus::Success &&
            required.bytes);
    return required.bytes;
}

// Owner callbacks for a build whose input outlives the index.
inline bool retain_nothing(void*) noexcept { return true; }
inline void release_nothing(void*) noexcept {}

}  // namespace traversal_benchmark
