// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Only SDK-originated calls are counted or failed; fixture calls pass
// through. Arming and counters are process-global and unsynchronized: arm
// immediately before a single-threaded SDK call.
#include "runtime_faults.hpp"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <vector>

namespace {

using namespace cugeo::geometry::cuda::test;
using Api = RuntimeApi;

std::atomic<int> armed_api{-1};
std::atomic<uint32_t> armed_sites{0};
std::atomic<uint32_t> excluded_sites{0};
std::atomic<uint64_t> countdown{0};
std::atomic<int> armed_code{0};
std::atomic<bool> fired{false};
std::atomic<uint32_t> fired_sites{0};
std::atomic<bool> without_cooperative{false};
std::atomic<int> misreported_device{-1};
std::atomic<uint64_t> calls[kApiCount];
// The sites of each call since the last reset, by API, in call order.
std::vector<uint32_t> call_sites[kApiCount];
// How deep the calling thread is inside each site.
thread_local uint32_t depth[32];

uint32_t current_sites() {
    uint32_t sites = 0;
    for (uint32_t site = 0; site < 32; ++site)
        if (depth[site]) sites |= uint32_t{1} << site;
    return sites;
}

using cugeo::geometry::cuda::test_support::called_from_sdk;
template <class F>
F real(const char* name) {
    return cugeo::geometry::cuda::test_support::next_symbol<F>(name);
}

bool inject(Api api, const void* caller) {
    if (!called_from_sdk(caller)) return false;
    calls[api].fetch_add(1, std::memory_order_relaxed);
    const auto sites = current_sites();
    call_sites[api].push_back(sites);
    if (armed_api.load() != api) return false;
    const auto required = armed_sites.load();
    if ((sites & required) != required || (sites & excluded_sites.load())) return false;
    if (countdown.fetch_sub(1) != 1) return false;
    armed_api = -1;
    fired_sites = sites;
    fired = true;
    return true;
}

}  // namespace

extern "C" {

// The hook of src/primitives/call_site.h: the calling thread enters or
// leaves `site`.
void cugeo_geometry_cuda_test_call_site(uint32_t site, int entered) {
    if (site >= 32) return;
    if (entered)
        ++depth[site];
    else if (depth[site])
        --depth[site];
}

void runtime_fault_arm(int api, uint64_t nth, int code) {
    fired = false;
    countdown = nth;
    armed_code = code;
    armed_sites = 0;
    excluded_sites = 0;
    armed_api = api;
}
void runtime_fault_arm_at(int api, uint32_t sites, uint32_t excluded, uint64_t nth, int code) {
    fired = false;
    countdown = nth;
    armed_code = code;
    armed_sites = sites;
    excluded_sites = excluded;
    armed_api = api;
}
void runtime_fault_disarm() { armed_api = -1; }
int runtime_fault_fired() { return fired.load() ? 1 : 0; }
// The site mask of the call that last fired.
uint32_t runtime_fault_fired_sites() { return fired_sites.load(); }
void runtime_fault_reset_counts() {
    for (auto& count : calls) count = 0;
    for (auto& sites : call_sites) sites.clear();
}
uint64_t runtime_fault_calls(int api) { return calls[api].load(); }
// Nonzero: the device reports no cooperative launch; 0: as it is.
void runtime_fault_without_cooperative_launch(int without) { without_cooperative = without != 0; }
// Nonnegative: the armed cudaGetDevice that fires succeeds and reports this
// ordinal; negative: it fails with the armed code.
void runtime_fault_misreport_device(int ordinal) { misreported_device = ordinal; }
// The site mask of the nth (1-based) call of `api` since the last reset.
uint32_t runtime_fault_call_sites(int api, uint64_t nth) {
    return nth && nth <= call_sites[api].size() ? call_sites[api][nth - 1] : 0;
}

cudaError_t cudaMemsetAsync(void* pointer, int value, size_t bytes, cudaStream_t stream) {
    static const auto fn = real<cudaError_t (*)(void*, int, size_t, cudaStream_t)>("cudaMemsetAsync");
    if (inject(kMemsetAsync, __builtin_return_address(0))) return static_cast<cudaError_t>(armed_code.load());
    return fn(pointer, value, bytes, stream);
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    static const auto fn =
        real<cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t)>("cudaMemcpyAsync");
    if (inject(kMemcpyAsync, __builtin_return_address(0))) return static_cast<cudaError_t>(armed_code.load());
    return fn(dst, src, bytes, kind, stream);
}
cudaError_t cudaGetDevice(int* device) {
    static const auto fn = real<cudaError_t (*)(int*)>("cudaGetDevice");
    if (inject(kGetDevice, __builtin_return_address(0))) {
        if (misreported_device.load() < 0) return static_cast<cudaError_t>(armed_code.load());
        *device = misreported_device.load();
        return cudaSuccess;
    }
    return fn(device);
}
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device) {
    static const auto fn = real<cudaError_t (*)(int*, cudaDeviceAttr, int)>("cudaDeviceGetAttribute");
    if (inject(kDeviceGetAttribute, __builtin_return_address(0))) return static_cast<cudaError_t>(armed_code.load());
    const auto status = fn(value, attribute, device);
    if (status == cudaSuccess && attribute == cudaDevAttrCooperativeLaunch && without_cooperative) *value = 0;
    return status;
}
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attributes, const void* function) {
    static const auto fn = real<cudaError_t (*)(cudaFuncAttributes*, const void*)>("cudaFuncGetAttributes");
    if (inject(kFuncGetAttributes, __builtin_return_address(0))) return static_cast<cudaError_t>(armed_code.load());
    return fn(attributes, function);
}
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* pointer) {
    static const auto fn = real<cudaError_t (*)(cudaPointerAttributes*, const void*)>("cudaPointerGetAttributes");
    if (inject(kPointerGetAttributes, __builtin_return_address(0)))
        return static_cast<cudaError_t>(armed_code.load());
    return fn(attributes, pointer);
}
// A driver entry point: an armed failure returns CUDA_ERROR_INVALID_VALUE.
CUresult cuStreamGetCtx(CUstream stream, CUcontext* context) {
    static const auto fn = cugeo::geometry::cuda::test_support::driver_symbol<CUresult (*)(CUstream, CUcontext*)>(
        "cuStreamGetCtx");
    if (inject(kStreamGetCtx, __builtin_return_address(0))) return CUDA_ERROR_INVALID_VALUE;
    return fn(stream, context);
}

}  // extern "C"
