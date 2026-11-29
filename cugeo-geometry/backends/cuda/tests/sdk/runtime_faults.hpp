// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <cstdint>

namespace cugeo::geometry::cuda::test {

// kStreamGetCtx is the driver's cuStreamGetCtx, failed with
// CUDA_ERROR_INVALID_VALUE whatever code is armed.
enum RuntimeApi : int {
    kMemsetAsync,
    kMemcpyAsync,
    kGetDevice,
    kDeviceGetAttribute,
    kFuncGetAttributes,
    kPointerGetAttributes,
    kStreamGetCtx,
    kApiCount
};
inline constexpr const char* kApiNames[kApiCount] = {
    "cudaMemsetAsync",       "cudaMemcpyAsync",          "cudaGetDevice", "cudaDeviceGetAttribute",
    "cudaFuncGetAttributes", "cudaPointerGetAttributes", "cuStreamGetCtx"};

// Fault ordinals are 1-based, one-shot, and count only SDK calls. Site masks
// use CallSite enum bits; all included sites and no excluded site must match.
// without_cooperative_launch(0) restores the actual device answer; misreport_device
// changes a fired cudaGetDevice into success for d >= 0, failure for -1.
struct RuntimeFaults {
    void (*arm)(int, uint64_t, int);
    void (*arm_at)(int, uint32_t, uint32_t, uint64_t, int);
    void (*disarm)();
    int (*fired)();
    uint32_t (*fired_sites)();
    void (*reset)();
    uint64_t (*calls)(int);
    uint32_t (*call_sites)(int, uint64_t);
    void (*without_cooperative_launch)(int);
    void (*misreport_device)(int);
};

// The seam's entry points; aborts naming the library when it is not preloaded.
inline RuntimeFaults load_runtime_faults() {
    constexpr const char* how = "run with cugeo_geometry_cuda_runtime_faults preloaded";
    using cugeo::geometry::cuda::test_support::seam_symbol;
    return {seam_symbol<void (*)(int, uint64_t, int)>("runtime_fault_arm", how),
            seam_symbol<void (*)(int, uint32_t, uint32_t, uint64_t, int)>("runtime_fault_arm_at", how),
            seam_symbol<void (*)()>("runtime_fault_disarm", how),
            seam_symbol<int (*)()>("runtime_fault_fired", how),
            seam_symbol<uint32_t (*)()>("runtime_fault_fired_sites", how),
            seam_symbol<void (*)()>("runtime_fault_reset_counts", how),
            seam_symbol<uint64_t (*)(int)>("runtime_fault_calls", how),
            seam_symbol<uint32_t (*)(int, uint64_t)>("runtime_fault_call_sites", how),
            seam_symbol<void (*)(int)>("runtime_fault_without_cooperative_launch", how),
            seam_symbol<void (*)(int)>("runtime_fault_misreport_device", how)};
}

}  // namespace cugeo::geometry::cuda::test
