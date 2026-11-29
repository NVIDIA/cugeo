// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace {
std::atomic<unsigned long long> allocations{0}, frees{0}, allocated_bytes{0};
std::atomic<bool> enabled{false};
template<class T> T next(const char* name) {
    auto symbol = dlsym(RTLD_NEXT, name);
    if (!symbol) std::abort();
    return reinterpret_cast<T>(symbol);
}
}
extern "C" void cugeo_test_allocation_begin() {
    allocations = 0; frees = 0; allocated_bytes = 0; enabled = true;
}
extern "C" void cugeo_test_allocation_end(unsigned long long* result) {
    enabled = false;
    result[0] = allocations; result[1] = frees; result[2] = allocated_bytes;
}
extern "C" cudaError_t cudaMalloc(void** pointer, size_t bytes) {
    static auto call = next<decltype(&cudaMalloc)>("cudaMalloc");
    auto code = call(pointer, bytes);
    if (enabled && code == cudaSuccess) { ++allocations; allocated_bytes += bytes; }
    return code;
}
extern "C" cudaError_t cudaFree(void* pointer) {
    static auto call = next<decltype(&cudaFree)>("cudaFree");
    auto code = call(pointer);
    if (enabled && pointer && code == cudaSuccess) ++frees;
    return code;
}
