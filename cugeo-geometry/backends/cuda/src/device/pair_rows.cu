// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the range pass over device pair row maps (device/pair_rows.h).
// Does not own: the range rule (device/pair_rows.cuh).
#include "pair_rows.h"

#include "pair_rows.cuh"

#include "../fragments/persistent_lanes.cuh"

#include <cuda_runtime.h>

namespace {

constexpr unsigned kThreads = 256;

__global__ void __launch_bounds__(kThreads)
    check(cugeo_geometry_cuda_cpp_pair_rows left, cugeo_geometry_cuda_cpp_pair_rows right, uint64_t count,
          unsigned long long* key) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const auto bad =
            cugeo_geometry_cuda::pair_rows::bad_key(left.rows[i], left.extent, right.rows[i], right.extent, i);
        if (bad == ~0ull) continue;
        // A thread's later pairs have larger keys.
        atomicMin(key, bad);
        return;
    }
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_pair_rows_ready() {
    cudaFuncAttributes attributes{};
    return int(cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(check)));
}

extern "C" int cugeo_geometry_cuda_cpp_pair_rows_check(cugeo_geometry_cuda_cpp_pair_rows left, cugeo_geometry_cuda_cpp_pair_rows right,
                                         uint64_t count, unsigned long long* key, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(key, 0xff, sizeof(*key), s);
    if (status || !count) return int(status);
    // One resident wave of the device; the grid-stride loop covers the rest.
    uint64_t lanes = count;
    if (const auto resident = cugeo_geometry_cuda::fragments::fold_resident_lanes(check, kThreads, &lanes))
        return resident;
    const auto blocks = static_cast<unsigned>((lanes + kThreads - 1) / kThreads);
    check<<<blocks, kThreads, 0, s>>>(left, right, count, key);
    return int(cudaGetLastError());
}
