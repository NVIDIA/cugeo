// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../../src/runtime/runtime.h"
#include <cuda.h>
#include <cstdlib>
#include <cstring>

namespace native_fence {
enum InfoKey {
    copies=7,
    fences=8,
    diagnostics=9,
    frees=10,
    early_host=11,
    destination=12,
    creates=13,
    destroys=14,
    retiring=15,
    copy_errors=16,
    reads=17,
};
}

extern "C" {
int __real_cugeo_geometry_cuda_rt_runtime_copy(void*,const void*,uint64_t,int,void*);
int __real_cugeo_geometry_cuda_rt_runtime_stream_sync(void*);
const char* __real_cugeo_geometry_cuda_rt_query_error();
void __real_cugeo_geometry_cuda_rt_runtime_free(cugeo_geometry_cuda_rt_runtime_buffer*);
CUresult __real_cuStreamSynchronize(CUstream);
CUresult __real_cuEventCreate(CUevent*,unsigned);
CUresult __real_cuEventDestroy_v2(CUevent);
CUresult __real_cuEventRecord(CUevent,CUstream);
void cugeo_geometry_cuda_test_fence_arm(int,void*);
void cugeo_geometry_cuda_test_fence_release();
int cugeo_geometry_cuda_test_fence_info(int);
void cugeo_geometry_cuda_test_fence_host_retire(const void*);
}

#ifndef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE_OWNER
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
namespace native_fence {
// Opens the armed gate and joins a worker that runs the faulted call.
struct Join {
    std::thread& worker;
    ~Join(){cugeo_geometry_cuda_test_fence_release();if(worker.joinable())worker.join();}
};
// One armed fault mode of tests/sdk/fence_faults.cpp, disarmed on exit.
struct Fault {
    Fault(int mode,void* stream){cugeo_geometry_cuda_test_fence_arm(mode,stream);}
    ~Fault(){cugeo_geometry_cuda_test_fence_release();cugeo_geometry_cuda_test_fence_arm(0,nullptr);}
    int info(int key) const{return cugeo_geometry_cuda_test_fence_info(key);}
    // Waits until the provider holds the gate; `completed` names a call that
    // may finish while held.
    void pending(const std::atomic<bool>* completed=nullptr) const {
        const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        // Opening at injection alone can race an invalid host destruction.
        const auto reached=[&]{return info(0)&&info(1)&&
            (info(retiring)||info(3)||info(early_host)||
             (completed && completed->load(std::memory_order_acquire)));};
        while(!reached() && std::chrono::steady_clock::now()<until)std::this_thread::yield();
        if(!reached()||info(4))throw std::runtime_error("provider interception never reached a held, unexpired gate");
    }
};
}
#endif

#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE_OWNER
namespace {
template<class F> F symbol(const char* name) {
#define CUGEO_GEOMETRY_CUDA_FORWARD(name_) if(std::strcmp(name,#name_)==0) return reinterpret_cast<F>(&__real_##name_)
    CUGEO_GEOMETRY_CUDA_FORWARD(cugeo_geometry_cuda_rt_runtime_copy);
    CUGEO_GEOMETRY_CUDA_FORWARD(cugeo_geometry_cuda_rt_runtime_stream_sync);
    CUGEO_GEOMETRY_CUDA_FORWARD(cugeo_geometry_cuda_rt_query_error);
    CUGEO_GEOMETRY_CUDA_FORWARD(cugeo_geometry_cuda_rt_runtime_free);
    CUGEO_GEOMETRY_CUDA_FORWARD(cuStreamSynchronize);
    CUGEO_GEOMETRY_CUDA_FORWARD(cuEventCreate);
    CUGEO_GEOMETRY_CUDA_FORWARD(cuEventDestroy_v2);
    CUGEO_GEOMETRY_CUDA_FORWARD(cuEventRecord);
#undef CUGEO_GEOMETRY_CUDA_FORWARD
    std::abort();
}
}
#define cugeo_geometry_cuda_rt_runtime_copy __wrap_cugeo_geometry_cuda_rt_runtime_copy
#define cugeo_geometry_cuda_rt_runtime_stream_sync __wrap_cugeo_geometry_cuda_rt_runtime_stream_sync
#define cugeo_geometry_cuda_rt_query_error __wrap_cugeo_geometry_cuda_rt_query_error
#define cugeo_geometry_cuda_rt_runtime_free __wrap_cugeo_geometry_cuda_rt_runtime_free
#define cuStreamSynchronize __wrap_cuStreamSynchronize
#define cuEventCreate __wrap_cuEventCreate
#define cuEventDestroy_v2 __wrap_cuEventDestroy_v2
#define cuEventRecord __wrap_cuEventRecord
#endif

#ifdef CUGEO_GEOMETRY_CUDA_TEST_PRODUCER_GATE
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
namespace native_fence {
// Releases a borrowed producer gate at the first consumer D2H readback.
// With a matching producer-event wait the gate opens before readback; without
// one, consumer work retires first to expose stale demand deterministically.
// After-copy mode releases at the submitted wait because initcheck can
// synchronize producer-dependent work before the consumer readback.
// Registration and the gate remain alive through the blocking consumer call.
void producer_readback(void* consumer,CUstream producer,cugeo::geometry::cuda::test_support::StreamGate* gate);
}
extern "C" CUresult __real_cuStreamWaitEvent(CUstream,CUevent,unsigned);
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE_OWNER
#define cuStreamWaitEvent __wrap_cuStreamWaitEvent
#endif
#endif
