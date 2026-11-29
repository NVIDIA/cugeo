// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test-only physical reservation for sanitizer tracking. Never linked into the
// SDK, never used for ordinary tests/timing, and never fabricates cudaMemGetInfo.
#include "cugeo/geometry/cuda/device_arena.hpp"
#include "sanitizer_budget.h"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include <cuda_runtime.h>
#include <memory>

namespace {
thread_local std::unique_ptr<sx::DeviceArena> pending;
thread_local preparation_test::BudgetStats stats{256ull<<20,0,0,0,0,0,0};
void retire(bool launch) {
    if(!pending)return;
    pending.reset();stats.live=0;
    if(launch)++stats.launch_releases;else ++stats.scope_releases;
}
}
extern "C" int preparation_sanitizer_budget_begin() {
    if(pending){++stats.errors;return 1;}
    try {
        sx::check(cudaSetDevice(0));
        auto owner=std::make_unique<sx::DeviceArena>();owner->reserve(stats.allowance,stats.allowance,0);
        stats.live=owner->physical_bytes();stats.peak=std::max(stats.peak,stats.live);
        pending=std::move(owner);++stats.windows;return 0;
    } catch(...){++stats.errors;return 1;}
}
extern "C" void preparation_sanitizer_budget_end(){retire(false);}
extern "C" void preparation_sanitizer_budget_stats(preparation_test::BudgetStats* out){*out=stats;}
#undef cudaLaunchKernel
extern "C" cudaError_t cudaLaunchKernel(const void* function,dim3 grid,dim3 block,void** args,size_t shared,cudaStream_t stream) {
    using Launch=cudaError_t(*)(const void*,dim3,dim3,void**,size_t,cudaStream_t);
    static auto real=cugeo::geometry::cuda::test_support::next_symbol<Launch>("cudaLaunchKernel");
    // No device operation uses this reservation. Retiring it cannot invalidate
    // queued input/index work; its physical bytes were present during admission.
    retire(true);
    return real(function,grid,block,args,shared,stream);
}
extern "C" cudaError_t cudaLaunchKernel_ptsz(const void* function,dim3 grid,dim3 block,void** args,size_t shared,cudaStream_t stream) {
    using Launch=cudaError_t(*)(const void*,dim3,dim3,void**,size_t,cudaStream_t);
    static auto real=cugeo::geometry::cuda::test_support::next_symbol<Launch>("cudaLaunchKernel_ptsz");
    retire(true);
    return real(function,grid,block,args,shared,stream);
}
// CUDA 13 compiler-generated stubs use cudaKernel_t handles and may select the
// per-thread-default-stream entry points. Keep one-shot reservation retirement
// independent of the runtime launch spelling and stream mode.
extern "C" cudaError_t __cudaLaunchKernel(cudaKernel_t function,dim3 grid,dim3 block,void** args,size_t shared,cudaStream_t stream) {
    using Launch=cudaError_t(*)(cudaKernel_t,dim3,dim3,void**,size_t,cudaStream_t);
    static auto real=cugeo::geometry::cuda::test_support::next_symbol<Launch>("__cudaLaunchKernel");
    retire(true);
    return real(function,grid,block,args,shared,stream);
}
extern "C" cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t function,dim3 grid,dim3 block,void** args,size_t shared,cudaStream_t stream) {
    using Launch=cudaError_t(*)(cudaKernel_t,dim3,dim3,void**,size_t,cudaStream_t);
    static auto real=cugeo::geometry::cuda::test_support::next_symbol<Launch>("__cudaLaunchKernel_ptsz");
    retire(true);
    return real(function,grid,block,args,shared,stream);
}
#undef cudaLaunchKernelExC
extern "C" cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config,const void* function,void** args) {
    using Launch=cudaError_t(*)(const cudaLaunchConfig_t*,const void*,void**);
    static auto real=cugeo::geometry::cuda::test_support::next_symbol<Launch>("cudaLaunchKernelExC");
    retire(true);
    return real(config,function,args);
}
extern "C" cudaError_t cudaLaunchKernelExC_ptsz(const cudaLaunchConfig_t* config,const void* function,void** args) {
    using Launch=cudaError_t(*)(const cudaLaunchConfig_t*,const void*,void**);
    static auto real=cugeo::geometry::cuda::test_support::next_symbol<Launch>("cudaLaunchKernelExC_ptsz");
    retire(true);
    return real(config,function,args);
}
