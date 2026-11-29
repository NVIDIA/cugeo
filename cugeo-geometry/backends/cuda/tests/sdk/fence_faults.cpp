// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test-only fault injection. The real GPU work remains valid and pending;
// reported fence failures never poison the shared device context.
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include <cuda.h>
#include <atomic>
#include <chrono>
#include <cstdlib>
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
#include "../../src/runtime/runtime.h"
#define CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE_OWNER
#include "../metadata/native_fence.hpp"
#endif
namespace {
using cugeo::geometry::cuda::test_support::StreamGate;
#ifndef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
template<class T>T symbol(const char* n){return cugeo::geometry::cuda::test_support::next_symbol<T>(n);}
#endif
StreamGate* opened_gate(){auto* gate=new StreamGate(std::chrono::seconds(10));gate->open();return gate;}
std::atomic<int> mode{0},active{0},injected{0},retired{0},early_free{0},events{0};
std::atomic<void*> target{nullptr};
// Each arm installs a new gate and opens the previous one. Gates are never
// freed: a concurrent info() or release() may still hold the previous pointer.
std::atomic<StreamGate*> gate{opened_gate()};
void* pinned_destination=nullptr;
int after_copy=0;
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
std::atomic<int> copies{0},reads{0},fences{0},diagnostics{0},frees{0},early_host{0},creates{0},destroys{0},retiring{0},copy_errors{0};
std::atomic<const void*> destination{nullptr};
bool copy_failure=false;
#ifdef CUGEO_GEOMETRY_CUDA_TEST_PRODUCER_GATE
struct ProducerReadback {
 void* consumer=nullptr;CUstream producer=nullptr;StreamGate* gate=nullptr;
 CUevent ready=nullptr;bool waited=false;
} producer_readback;
#endif
#endif
}
#ifdef CUGEO_GEOMETRY_CUDA_TEST_PRODUCER_GATE
void native_fence::producer_readback(void* consumer,CUstream producer,StreamGate* gate) {
 ::producer_readback={consumer,producer,gate,nullptr,false};
}
// The consumer's first readback or synchronization releases the delayed demand
// write. Without a producer dependency, the real consumer work retires first;
// the test then compares stale output semantics.
static int release_producer(void* stream) {
 if(!producer_readback.gate || stream!=producer_readback.consumer) return 0;
 if(!producer_readback.waited)
  if(const auto status=__real_cugeo_geometry_cuda_rt_runtime_stream_sync(stream)) return status;
 producer_readback.gate->open();producer_readback.gate=nullptr;
 return 0;
}
extern "C" CUresult cuStreamWaitEvent(CUstream stream,CUevent event,unsigned flags) {
 const auto status=__real_cuStreamWaitEvent(stream,event,flags);
 if(!status && producer_readback.gate && stream==producer_readback.consumer && event==producer_readback.ready) {
  producer_readback.waited=true;
  if(after_copy) { producer_readback.gate->open();producer_readback.gate=nullptr; }
 }
 return status;
}
#endif
extern "C" void cugeo_geometry_cuda_test_fence_arm(int next,void* stream){
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
copy_failure=next==7 || next==8;
if(next==7)next=1;
if(next==8)next=4;
copies=0;reads=0;fences=0;diagnostics=0;frees=0;early_host=0;creates=0;destroys=0;retiring=0;copy_errors=0;destination=nullptr;
#endif
after_copy=std::getenv("CUGEO_GEOMETRY_CUDA_TEST_FENCE_AFTER_COPY")!=nullptr;mode=next;target=stream;active=0;auto* fresh=new StreamGate(std::chrono::seconds(10));if(next==2)fresh->open();gate.exchange(fresh)->open();injected=0;retired=0;early_free=0;}
extern "C" void cugeo_geometry_cuda_test_fence_release(){gate.load()->open();}
extern "C" int cugeo_geometry_cuda_test_fence_info(int which){switch(which){
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
case native_fence::copies:return copies;
case native_fence::fences:return fences;
case native_fence::diagnostics:return diagnostics;
case native_fence::frees:return frees;
case native_fence::early_host:return early_host;
case native_fence::destination:return destination!=nullptr;
case native_fence::creates:return creates;
case native_fence::destroys:return destroys;
case native_fence::retiring:return retiring;
case native_fence::copy_errors:return copy_errors;
case native_fence::reads:return reads;
#endif
case 0:return injected;case 1:return gate.load()->held();case 2:return retired;case 3:return early_free;case 4:return gate.load()->expired();case 5:return events;case 6:return after_copy;default:return 0;}}
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
extern "C" int cugeo_geometry_cuda_rt_runtime_copy(void* dst,const void* src,uint64_t bytes,int kind,void* stream){
 static auto real=symbol<int(*)(void*,const void*,uint64_t,int,void*)>("cugeo_geometry_cuda_rt_runtime_copy");
 constexpr int failure=3,success=0;
#else
extern "C" cudaError_t cudaMemcpyAsync(void* dst,const void* src,size_t bytes,cudaMemcpyKind kind,cudaStream_t stream){
 static auto real=symbol<decltype(&cudaMemcpyAsync)>("cudaMemcpyAsync");
 constexpr auto failure=cudaErrorUnknown,success=cudaSuccess;
#endif
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
 ++copies;if(kind==2)++reads;
#ifdef CUGEO_GEOMETRY_CUDA_TEST_PRODUCER_GATE
 if(kind==2) if(const auto status=release_producer(stream)) return status;
#endif
#endif
 int expected=kind==2 ? 1 : 4;if((kind==2 || kind==3) && mode.compare_exchange_strong(expected,0)){
  target=stream;active=expected==1 ? 1 : 2;if(expected==4)injected=1;
  // Pageable D2H may block inside cudaMemcpyAsync. Pin this exact temporary
  // host span before the gate so the actual D2H remains pending at the fence.
  if(expected==1){const auto pin=cuMemHostRegister(dst,bytes,0);if(pin)return failure;pinned_destination=dst;
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
   destination=dst;
#endif
  }
  // Initcheck may synchronize D2H itself to inspect initialization. Its
  // explicitly labelled mode keeps a real stream callback pending after that
  // copy; normal/memcheck retain the stronger pending-D2H ordering above.
  if(after_copy){const auto copied=real(dst,src,bytes,kind,stream);if(copied)return copied;const auto queued=gate.load()->hold(static_cast<cudaStream_t>(stream));
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
   if(!queued && copy_failure){++copy_errors;injected=1;return failure;}
#endif
   return queued ? failure : success;}
  const auto status=gate.load()->hold(static_cast<cudaStream_t>(stream));if(status)return failure;
 }
 const auto status=real(dst,src,bytes,kind,stream);
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
 if(!status && active && target==stream && copy_failure){++copy_errors;injected=1;return failure;}
#endif
 return status;
}
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
extern "C" int cugeo_geometry_cuda_rt_runtime_stream_sync(void* stream){
 static auto real=symbol<int(*)(void*)>("cugeo_geometry_cuda_rt_runtime_stream_sync");
 constexpr int failure=3;
#else
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream){
 static auto real=symbol<decltype(&cudaStreamSynchronize)>("cudaStreamSynchronize");
 constexpr auto failure=cudaErrorUnknown;
#endif
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
 ++fences;
#endif
#ifdef CUGEO_GEOMETRY_CUDA_TEST_PRODUCER_GATE
 if(const auto status=release_producer(stream)) return status;
#endif
 int expected=6;
 if(mode.compare_exchange_strong(expected,5))return real(stream);
 expected=5;
 if(mode.compare_exchange_strong(expected,0)){
  target=stream;active=1;
  const auto status=gate.load()->hold(static_cast<cudaStream_t>(stream));if(status)return failure;
 }
 if(active==1 && target==stream && !injected.exchange(1))return failure;
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
 if(active && target==stream)retiring=1;
#endif
 const auto status=real(stream);if(active && target==stream && !status){retired=1;if(pinned_destination){cuMemHostUnregister(pinned_destination);pinned_destination=nullptr;}}return status;
}
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
extern "C" const char* cugeo_geometry_cuda_rt_query_error(){
 static auto real=symbol<const char*(*)()>("cugeo_geometry_cuda_rt_query_error");
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
 ++diagnostics;
 if(retired)return real();
#endif
 return active&&injected ? "injected pending stream fence failure" : real();
}
extern "C" void cugeo_geometry_cuda_rt_runtime_free(cugeo_geometry_cuda_rt_runtime_buffer* buffer){
 static auto real=symbol<void(*)(cugeo_geometry_cuda_rt_runtime_buffer*)>("cugeo_geometry_cuda_rt_runtime_free");
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
 ++frees;
#endif
 if(active && !retired && target && cuStreamQuery(static_cast<CUstream>(target.load()))==CUDA_ERROR_NOT_READY)++early_free;
 real(buffer);
}
#else
extern "C" CUresult cuMemUnmap(CUdeviceptr address,size_t bytes){
 static auto real=symbol<decltype(&cuMemUnmap)>("cuMemUnmap");
 if(active && !retired && target && cuStreamQuery(static_cast<CUstream>(target.load()))==CUDA_ERROR_NOT_READY)++early_free;
 return real(address,bytes);
}
#endif
extern "C" CUresult cuStreamSynchronize(CUstream stream){
 static auto real=symbol<CUresult(*)(CUstream)>("cuStreamSynchronize");
 int expected=2;if(target==stream && mode.compare_exchange_strong(expected,0)){injected=1;return CUDA_ERROR_UNKNOWN;}
 return real(stream);
}

extern "C" CUresult cuEventCreate(CUevent* event,unsigned flags){static auto real=symbol<CUresult(*)(CUevent*,unsigned)>("cuEventCreate");const auto status=real(event,flags);
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
 if(!status)++creates;
#endif
 if(!status)++events;return status;}
extern "C" CUresult cuEventDestroy_v2(CUevent event){static auto real=symbol<CUresult(*)(CUevent)>("cuEventDestroy_v2");const auto status=real(event);
#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
 if(!status)++destroys;
#endif
 if(!status)--events;return status;}
extern "C" CUresult cuEventRecord(CUevent event,CUstream stream){static auto real=symbol<CUresult(*)(CUevent,CUstream)>("cuEventRecord");const auto status=real(event,stream);
#ifdef CUGEO_GEOMETRY_CUDA_TEST_PRODUCER_GATE
 if(!status && producer_readback.gate && stream==producer_readback.producer) producer_readback.ready=event;
#endif
 int expected=3;if(!status&&mode.compare_exchange_strong(expected,0)){injected=1;return CUDA_ERROR_UNKNOWN;}return status;}

#ifdef CUGEO_GEOMETRY_CUDA_TEST_NATIVE_FENCE
extern "C" void cugeo_geometry_cuda_test_fence_host_retire(const void* pointer){
 // The copy can be queued before the gate's host function enters.
 if(pointer==destination && active && !retired)++early_host;
}
#endif
