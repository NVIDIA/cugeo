// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Include in one exported test translation unit. Records SDK host waits,
// per-thread stream_waits and last_sdk_stream, and calling-thread runtime
// submissions with their physical launched thread counts, forwarding each unchanged.
// An optional kernel_observer receives runtime-reported names and launch shapes.
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include <cuda_runtime_api.h>
#include <cstdint>
#include <atomic>
#include <cuda.h>

namespace cugeo::geometry::cuda::test_support {
inline thread_local uint64_t stream_waits = 0;
inline thread_local cudaStream_t last_sdk_stream = nullptr;
inline std::atomic<uint64_t> recorded_host_waits{0};
struct KernelDispatches {
    uint64_t launches = 0, threads = 0;
    KernelDispatches operator-(const KernelDispatches& earlier) const {
        return {launches - earlier.launches, threads - earlier.threads};
    }
};
inline thread_local KernelDispatches recorded_kernel_dispatches;
inline KernelDispatches kernel_dispatches() { return recorded_kernel_dispatches; }
inline thread_local void (*kernel_observer)(const char*, dim3, dim3) = nullptr;
inline void note_kernel_dispatch(const void* caller, const void* function, dim3 grid, dim3 block) {
    if (!called_from_sdk(caller)) return;
    ++recorded_kernel_dispatches.launches;
    recorded_kernel_dispatches.threads +=
        uint64_t(grid.x) * grid.y * grid.z * block.x * block.y * block.z;
    if (kernel_observer) {
        const char* name = nullptr;
        if (cudaFuncGetName(&name, function) != cudaSuccess) name = nullptr;
        kernel_observer(name, grid, block);
    }
}
inline uint64_t blocking_host_waits() { return recorded_host_waits.load(); }
inline void note_host_wait(const void* caller) {
    if (called_from_sdk(caller)) ++recorded_host_waits;
}
}
extern "C" __attribute__((visibility("default"))) cudaError_t
cudaStreamSynchronize(cudaStream_t stream) {
    static const auto real = cugeo::geometry::cuda::test_support::next_symbol<
        cudaError_t (*)(cudaStream_t)>("cudaStreamSynchronize");
    const bool sdk=cugeo::geometry::cuda::test_support::called_from_sdk(__builtin_return_address(0));
    if (sdk) {
        ++cugeo::geometry::cuda::test_support::stream_waits;
        cugeo::geometry::cuda::test_support::last_sdk_stream=stream;
    }
    cugeo::geometry::cuda::test_support::note_host_wait(__builtin_return_address(0));
    const auto status=real(stream);
    auto& activity=cugeo::geometry::cuda::test_support::stream_activity;
    if (sdk && status==cudaSuccess && activity.enqueue_stream==stream)
        activity.last_wait=++activity.sequence;
    return status;
}
extern "C" __attribute__((visibility("default"))) cudaError_t
cudaLaunchKernel(const void* function,dim3 grid,dim3 block,void** args,size_t shared,cudaStream_t stream) {
    static const auto real=cugeo::geometry::cuda::test_support::next_symbol<
        cudaError_t (*)(const void*,dim3,dim3,void**,size_t,cudaStream_t)>("cudaLaunchKernel");
    const auto status=real(function,grid,block,args,shared,stream);
    if (status==cudaSuccess) {
        cugeo::geometry::cuda::test_support::note_enqueue(__builtin_return_address(0),stream,true);
        cugeo::geometry::cuda::test_support::note_kernel_dispatch(__builtin_return_address(0),function,grid,block);
    }
    return status;
}
extern "C" __attribute__((visibility("default"))) cudaError_t
__cudaLaunchKernel(cudaKernel_t kernel,dim3 grid,dim3 block,void** args,size_t shared,cudaStream_t stream) {
    static const auto real=cugeo::geometry::cuda::test_support::next_symbol<decltype(&__cudaLaunchKernel)>("__cudaLaunchKernel");
    const auto status=real(kernel,grid,block,args,shared,stream);
    if (status==cudaSuccess) {
        cugeo::geometry::cuda::test_support::note_enqueue(__builtin_return_address(0),stream,true);
        cugeo::geometry::cuda::test_support::note_kernel_dispatch(__builtin_return_address(0),
            reinterpret_cast<const void*>(kernel),grid,block);
    }
    return status;
}
extern "C" __attribute__((visibility("default"))) cudaError_t
cudaLaunchKernelExC(const cudaLaunchConfig_t* config,const void* function,void** args) {
    static const auto real=cugeo::geometry::cuda::test_support::next_symbol<decltype(&cudaLaunchKernelExC)>("cudaLaunchKernelExC");
    const auto status=real(config,function,args);
    if (status==cudaSuccess) {
        cugeo::geometry::cuda::test_support::note_enqueue(__builtin_return_address(0),config->stream,true);
        cugeo::geometry::cuda::test_support::note_kernel_dispatch(__builtin_return_address(0),function,
            config->gridDim,config->blockDim);
    }
    return status;
}

extern "C" __attribute__((visibility("default"))) cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    static const auto real=cugeo::geometry::cuda::test_support::next_symbol<cudaError_t(*)(cudaEvent_t)>("cudaEventSynchronize");
    cugeo::geometry::cuda::test_support::note_host_wait(__builtin_return_address(0));return real(event);
}
extern "C" __attribute__((visibility("default"))) cudaError_t cudaDeviceSynchronize() {
    static const auto real=cugeo::geometry::cuda::test_support::next_symbol<cudaError_t(*)()>("cudaDeviceSynchronize");
    cugeo::geometry::cuda::test_support::note_host_wait(__builtin_return_address(0));return real();
}
extern "C" __attribute__((visibility("default"))) CUresult CUDAAPI cuStreamSynchronize(CUstream stream) {
    static const auto real=cugeo::geometry::cuda::test_support::driver_symbol<CUresult(CUDAAPI*)(CUstream)>("cuStreamSynchronize");
    cugeo::geometry::cuda::test_support::note_host_wait(__builtin_return_address(0));return real(stream);
}
extern "C" __attribute__((visibility("default"))) CUresult CUDAAPI cuEventSynchronize(CUevent event) {
    static const auto real=cugeo::geometry::cuda::test_support::driver_symbol<CUresult(CUDAAPI*)(CUevent)>("cuEventSynchronize");
    cugeo::geometry::cuda::test_support::note_host_wait(__builtin_return_address(0));return real(event);
}
