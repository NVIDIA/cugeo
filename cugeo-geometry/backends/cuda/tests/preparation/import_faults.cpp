// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../allocation/faults.cpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include "grouping_trace.h"
#include "launch_tally.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstring>
namespace {
using cugeo::geometry::cuda::test_support::next_symbol;
using cugeo::geometry::cuda::test_support::StreamGate;
thread_local bool grouping_trace_active = false;
thread_local unsigned grouping_launches = 0;
// launch_tally.h states what the tally counts. cudaFuncGetName returns the
// mangled name, so a CCCL kernel is one whose name starts with the mangled
// namespace cub or thrust (_ZN3cub, _ZN6thrust).
thread_local bool launch_tally_active = false;
thread_local LaunchCounts tally{};
std::atomic<void*> cancellation_token{nullptr};
void (*request_cancellation)(void*)=nullptr;
std::atomic<const char*> cancellation_kernel{nullptr};
// Each arm installs a new gate and opens the previous one. Gates are never
// freed: a concurrent state query or release may still hold the previous
// pointer.
std::atomic<StreamGate*> gate{new StreamGate(std::chrono::seconds(10))};
void rearm_gate() {gate.exchange(new StreamGate(std::chrono::seconds(10)))->open();}
bool cccl_kernel(const char* name) {
    return !std::strncmp(name,"_ZN3cub",7) || !std::strncmp(name,"_ZN6thrust",10);
}
thread_local const char* failing_kernel=nullptr;
thread_local cudaError_t failing_status=cudaSuccess,pending_failure=cudaSuccess;
thread_local bool failure_fired=false;
const char* kernel_name(const void* function) {
    using Name=cudaError_t(*)(const char**,const void*);
    static auto get_name=next_symbol<Name>("cudaFuncGetName");
    const char* name=nullptr;
    return get_name(&name,function)==cudaSuccess ? name : nullptr;
}
bool rejected(const void* function,cudaError_t* status) {
    if (!failing_kernel) return false;
    const char* name=kernel_name(function);
    if (!name || !std::strstr(name,failing_kernel)) return false;
    failing_kernel=nullptr;failure_fired=true;
    *status=pending_failure=failing_status;
    return true;
}
cudaError_t after_launch(cudaError_t result,cudaStream_t stream) {
    if (result!=cudaSuccess) return result;
    auto* token=cancellation_token.load(std::memory_order_acquire);
    const auto* needle=cancellation_kernel.load(std::memory_order_acquire);
    if (token && needle) return result;
    if (token && cancellation_token.compare_exchange_strong(
            token,nullptr,std::memory_order_acq_rel)) {
        const auto status=gate.load()->hold(stream);
        request_cancellation(token);
        return status;
    }
    return result;
}
cudaError_t after_kernel_launch(cudaError_t result,const void* function,cudaStream_t stream) {
    if (result!=cudaSuccess) return result;
    const auto* needle=cancellation_kernel.load(std::memory_order_acquire);
    if (grouping_trace_active || launch_tally_active || needle) {
        const char* name=kernel_name(function);
        const auto status=name ? cudaSuccess : cudaErrorInvalidDeviceFunction;
        if (grouping_trace_active) {
            using namespace preparation_test;
            if (status!=cudaSuccess || !name) grouping_launches|=GroupingNameError;
            else if (std::strstr(name,"increasing_groups")) grouping_launches|=IncreasingLaunch;
            else if (std::strstr(name,"cugeo_geometry_cuda_group_dictionary") && std::strstr(name,"encode"))
                grouping_launches|=DictionaryLaunch;
            else if (std::strstr(name,"scatter_groups")) grouping_launches|=GenericLaunch;
            else if (std::strstr(name,"singleton_group")) grouping_launches|=SingletonLaunch;
        }
        if (launch_tally_active) {
            if (status!=cudaSuccess || !name) ++tally.unnamed;
            else if (std::strstr(name,"project_xy_bits")) ++tally.projections;
            else if (cccl_kernel(name)) ++tally.cccl;
            else ++tally.custom;
        }
        if (needle) {
            if (status==cudaSuccess && name && std::strstr(name,needle)) cancellation_kernel=nullptr;
            else return result;
        }
    }
    return after_launch(result,stream);
}
}
extern "C" int preparation_grouping_trace_begin() {
    if (grouping_trace_active) return 1;
    grouping_launches=0;grouping_trace_active=true;return 0;
}
extern "C" unsigned preparation_grouping_trace_end() {
    grouping_trace_active=false;return grouping_launches;
}
namespace {
bool device_to_host(const void* destination,const void* source,cudaMemcpyKind kind) {
    if (kind==cudaMemcpyDeviceToHost) return true;
    if (kind!=cudaMemcpyDefault) return false;
    cudaPointerAttributes to{},from{};
    using F=cudaError_t(*)(cudaPointerAttributes*,const void*);
    static auto attributes=next_symbol<F>("cudaPointerGetAttributes");
    if (attributes(&to,destination)!=cudaSuccess || attributes(&from,source)!=cudaSuccess) {
        static auto clear=next_symbol<cudaError_t(*)()>("cudaGetLastError");
        clear();++tally.unnamed;return false;
    }
    const auto device=[](const cudaPointerAttributes& a) {return a.type==cudaMemoryTypeDevice || a.type==cudaMemoryTypeManaged;};
    return device(from) && !device(to);
}
cudaError_t after_copy(cudaError_t result,void* destination,const void* source,size_t bytes,cudaMemcpyKind kind) {
    if (result==cudaSuccess && launch_tally_active && bytes && device_to_host(destination,source,kind)) {
        ++tally.reads;tally.read_bytes+=bytes;
    }
    return result;
}
}
extern "C" int preparation_launch_tally_begin() {
    if (launch_tally_active) return 1;
    tally={};launch_tally_active=true;return 0;
}
extern "C" void preparation_launch_tally_end(LaunchCounts* counts) {
    launch_tally_active=false;*counts=tally;
}
#undef cudaMemcpy
extern "C" cudaError_t cudaMemcpy(void* destination,const void* source,size_t bytes,cudaMemcpyKind kind) {
    using F=cudaError_t(*)(void*,const void*,size_t,cudaMemcpyKind);
    static auto real=next_symbol<F>("cudaMemcpy");
    return after_copy(real(destination,source,bytes,kind),destination,source,bytes,kind);
}
#undef cudaMemcpyAsync
extern "C" cudaError_t cudaMemcpyAsync(void* destination,const void* source,size_t bytes,cudaMemcpyKind kind,cudaStream_t stream) {
    using F=cudaError_t(*)(void*,const void*,size_t,cudaMemcpyKind,cudaStream_t);
    static auto real=next_symbol<F>("cudaMemcpyAsync");
    return after_copy(real(destination,source,bytes,kind,stream),destination,source,bytes,kind);
}
extern "C" cudaError_t cudaMemcpyAsync_ptsz(void* destination,const void* source,size_t bytes,cudaMemcpyKind kind,cudaStream_t stream) {
    using F=cudaError_t(*)(void*,const void*,size_t,cudaMemcpyKind,cudaStream_t);
    static auto real=next_symbol<F>("cudaMemcpyAsync_ptsz");
    return after_copy(real(destination,source,bytes,kind,stream),destination,source,bytes,kind);
}
#undef cudaStreamSynchronize
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    static auto real=next_symbol<cudaError_t(*)(cudaStream_t)>("cudaStreamSynchronize");
    if (launch_tally_active) ++tally.syncs;
    return real(stream);
}
#undef cudaEventSynchronize
extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    static auto real=next_symbol<cudaError_t(*)(cudaEvent_t)>("cudaEventSynchronize");
    if (launch_tally_active) ++tally.waits;
    return real(event);
}
extern "C" CUresult cuEventSynchronize(CUevent event) {
    static auto real=next_symbol<CUresult(*)(CUevent)>("cuEventSynchronize");
    if (launch_tally_active) ++tally.waits;
    return real(event);
}
extern "C" CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr* device,void* host,unsigned flags) {
    static auto real=next_symbol<CUresult(*)(CUdeviceptr*,void*,unsigned)>("cuMemHostGetDevicePointer_v2");
    if (launch_tally_active) ++tally.mappings;
    return real(device,host,flags);
}
extern "C" void preparation_cancel_arm(void* token,void(*request)(void*)) {
    rearm_gate();
    request_cancellation=request; cancellation_kernel=nullptr;
    cancellation_token.store(token,std::memory_order_release);
}
extern "C" void preparation_cancel_arm_kernel(
    void* token,void(*request)(void*),const char* kernel) {
    rearm_gate();
    request_cancellation=request; cancellation_kernel=kernel;
    cancellation_token.store(token,std::memory_order_release);
}
// Gate-state bits: 0 entered, 1 expired, 2 held.
extern "C" unsigned preparation_gate_state() {
    const auto* current=gate.load();
    return unsigned(current->entered()) | (unsigned(current->expired())<<1) | (unsigned(current->held())<<2);
}
extern "C" void preparation_gate_release() {gate.load()->open();}
extern "C" void preparation_launch_fail_arm(const char* kernel,int status) {
    failure_fired=false;failing_status=static_cast<cudaError_t>(status);failing_kernel=kernel;
}
extern "C" int preparation_launch_fail_disarm() {
    failing_kernel=nullptr;pending_failure=cudaSuccess;return failure_fired;
}
#undef cudaGetLastError
extern "C" cudaError_t cudaGetLastError() {
    static auto real=next_symbol<cudaError_t(*)()>("cudaGetLastError");
    const auto pending=pending_failure;
    pending_failure=cudaSuccess;
    return pending!=cudaSuccess ? pending : real();
}
#undef cudaPeekAtLastError
extern "C" cudaError_t cudaPeekAtLastError() {
    static auto real=next_symbol<cudaError_t(*)()>("cudaPeekAtLastError");
    return pending_failure!=cudaSuccess ? pending_failure : real();
}
#undef cudaLaunchKernel
extern "C" cudaError_t cudaLaunchKernel(const void* function,dim3 grid,dim3 block,void** args,size_t shared,cudaStream_t stream) {
    using F=cudaError_t(*)(const void*,dim3,dim3,void**,size_t,cudaStream_t);
    static auto real=next_symbol<F>("cudaLaunchKernel");
    if (cudaError_t status; rejected(function,&status)) return status;
    return after_kernel_launch(real(function,grid,block,args,shared,stream),function,stream);
}
extern "C" cudaError_t cudaLaunchKernel_ptsz(const void* function,dim3 grid,dim3 block,void** args,size_t shared,cudaStream_t stream) {
    using F=cudaError_t(*)(const void*,dim3,dim3,void**,size_t,cudaStream_t);
    static auto real=next_symbol<F>("cudaLaunchKernel_ptsz");
    if (cudaError_t status; rejected(function,&status)) return status;
    return after_kernel_launch(real(function,grid,block,args,shared,stream),function,stream);
}
// CUDA compiler stubs may use kernel handles and per-thread default streams.
extern "C" cudaError_t __cudaLaunchKernel(cudaKernel_t function,dim3 grid,dim3 block,void** args,size_t shared,cudaStream_t stream) {
    using F=cudaError_t(*)(cudaKernel_t,dim3,dim3,void**,size_t,cudaStream_t);
    static auto real=next_symbol<F>("__cudaLaunchKernel");
    if (cudaError_t status; rejected(function,&status)) return status;
    return after_kernel_launch(real(function,grid,block,args,shared,stream),function,stream);
}
extern "C" cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t function,dim3 grid,dim3 block,void** args,size_t shared,cudaStream_t stream) {
    using F=cudaError_t(*)(cudaKernel_t,dim3,dim3,void**,size_t,cudaStream_t);
    static auto real=next_symbol<F>("__cudaLaunchKernel_ptsz");
    if (cudaError_t status; rejected(function,&status)) return status;
    return after_kernel_launch(real(function,grid,block,args,shared,stream),function,stream);
}
#undef cudaLaunchKernelExC
extern "C" cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config,const void* function,void** args) {
    using F=cudaError_t(*)(const cudaLaunchConfig_t*,const void*,void**);
    static auto real=next_symbol<F>("cudaLaunchKernelExC");
    if (cudaError_t status; rejected(function,&status)) return status;
    return after_kernel_launch(real(config,function,args),function,config->stream);
}
extern "C" cudaError_t cudaLaunchKernelExC_ptsz(const cudaLaunchConfig_t* config,const void* function,void** args) {
    using F=cudaError_t(*)(const cudaLaunchConfig_t*,const void*,void**);
    static auto real=next_symbol<F>("cudaLaunchKernelExC_ptsz");
    if (cudaError_t status; rejected(function,&status)) return status;
    return after_kernel_launch(real(config,function,args),function,config->stream);
}
