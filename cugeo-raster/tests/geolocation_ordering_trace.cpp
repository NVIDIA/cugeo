// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Real-runtime stream gates release on dependency, later submission or completion
// observation. The backstop only prevents orphaned callback work.
#include <cuda_runtime_api.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <thread>
#include <mutex>
#include <unordered_map>

namespace {
struct Gate {
  std::atomic<bool> entered{false}, released{true}, forced{false};
  void reset() { entered.store(false); released.store(false); forced.store(false); }
};
Gate producer_gate, resource_gate, seed_gate;
std::atomic<const void *> seed_function{nullptr}, seed_kernel{nullptr};
std::atomic<std::uintptr_t> seed_stream{0};
std::atomic<bool> seed_active{false}, seed_submitted{false}, seed_later{false};
std::atomic<bool> active{false};
std::atomic<std::uintptr_t> producer{0}, consumer{0};
std::atomic<std::uintptr_t> expected_event{0};
std::atomic<unsigned> observed{0};
template <typename Function> Function real(const char *name) {
  auto pointer = reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
  if (!pointer) std::abort();
  return pointer;
}
extern "C" void CUDARTAPI __cudaRegisterFunction(void **handle, const char *host,
    char *device, const char *name, int limit, uint3 *tid, uint3 *bid,
    dim3 *block, dim3 *grid, int *warp) {
  using Function=void (CUDARTAPI *)(void **,const char *,char *,const char *,int,
      uint3 *,uint3 *,dim3 *,dim3 *,int *);
  static const auto function=real<Function>("__cudaRegisterFunction");
  function(handle,host,device,name,limit,tid,bid,block,grid,warp);
  if(std::strstr(name,"geolocation_planning_seed_map")) seed_function.store(host);
}
extern "C" int cugeo_geolocation_trace_seed_begin(std::uintptr_t stream) {
  const auto function=seed_function.load();
  if(!function) return static_cast<int>(cudaErrorInvalidDeviceFunction);
#if CUDART_VERSION >= 13000
  cudaKernel_t kernel=nullptr;
  const auto code=cudaGetKernel(&kernel,function);
  if(code!=cudaSuccess) return static_cast<int>(code);
  seed_kernel.store(kernel);
#endif
  seed_stream.store(stream); seed_submitted.store(false); seed_later.store(false);
  seed_gate.reset(); seed_active.store(true);
  return 0;
}
extern "C" void cugeo_geolocation_trace_seed_end() {
  seed_active.store(false); seed_gate.released.store(true);
}
extern "C" unsigned cugeo_geolocation_trace_seed_entered() { return seed_gate.entered.load(); }
extern "C" unsigned cugeo_geolocation_trace_seed_later() { return seed_later.load(); }
extern "C" unsigned cugeo_geolocation_trace_seed_forced() { return seed_gate.forced.load(); }
void CUDART_CB hold(void *value) {
  auto &gate=*static_cast<Gate *>(value);
  gate.entered.store(true, std::memory_order_release);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (!gate.released.load(std::memory_order_acquire)) {
    if (std::chrono::steady_clock::now() >= deadline) {
      gate.forced.store(true, std::memory_order_release);
      break;
    }
    std::this_thread::yield();
  }
}
}
extern "C" void cugeo_geolocation_trace_configure(std::uintptr_t p, std::uintptr_t c) {
  active.store(false); producer.store(p); consumer.store(c);
  producer_gate.reset(); observed.store(0);
  expected_event.store(0);
  active.store(true, std::memory_order_release);
}
extern "C" void cugeo_geolocation_trace_expect_event(std::uintptr_t event) {
  if (!event || !active.load(std::memory_order_acquire)) std::abort();
  expected_event.store(event, std::memory_order_release);
}
extern "C" int cugeo_geolocation_trace_block() {
  return static_cast<int>(cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(producer.load()), hold, &producer_gate));
}
extern "C" void cugeo_geolocation_trace_release() { producer_gate.released.store(true, std::memory_order_release); }
extern "C" void cugeo_geolocation_trace_disable() { active.store(false, std::memory_order_release); }
extern "C" unsigned cugeo_geolocation_trace_entered() { return producer_gate.entered.load(std::memory_order_acquire); }
extern "C" unsigned cugeo_geolocation_trace_forced() { return producer_gate.forced.load(std::memory_order_acquire); }
extern "C" unsigned cugeo_geolocation_trace_observed() { return observed.load(std::memory_order_acquire); }
extern "C" cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned flags) {
  static const auto function = real<decltype(&cudaStreamWaitEvent)>("cudaStreamWaitEvent");
  const auto code = function(stream, event, flags);
  if (code == cudaSuccess && active.load(std::memory_order_acquire) &&
      reinterpret_cast<std::uintptr_t>(stream) == consumer.load() &&
      event != nullptr && reinterpret_cast<std::uintptr_t>(event) ==
          expected_event.load(std::memory_order_acquire)) {
    observed.fetch_add(1, std::memory_order_relaxed);
    producer_gate.released.store(true, std::memory_order_release);
  }
  return code;
}
extern "C" int cugeo_geolocation_trace_wait(std::uintptr_t event) {
  return cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(consumer.load()),
                             reinterpret_cast<cudaEvent_t>(event), 0);
}

namespace {
std::atomic<unsigned> failure_count{0}, unsafe_free{0}, launches_until_failure{0};
std::atomic<bool> track_allocations{false}, needs_drain{false}, submitted_held{false}, pending_at_failure{false};
thread_local bool forwarding_launch=false;
std::atomic<std::uintptr_t> failing_stream{0};
std::mutex allocations_mutex;
std::unordered_map<void *,size_t> allocations;
thread_local cudaError_t injected_error=cudaSuccess;
}
extern "C" void cugeo_geolocation_trace_resource_begin(unsigned launch) {
  std::lock_guard<std::mutex> lock(allocations_mutex);
  if (!allocations.empty()) std::abort();
  failure_count.store(0); unsafe_free.store(0); needs_drain.store(false);
  submitted_held.store(false); pending_at_failure.store(false);
  launches_until_failure.store(launch); resource_gate.reset();
  track_allocations.store(true);
}
extern "C" void cugeo_geolocation_trace_resource_fail(unsigned launch) {
  launches_until_failure.store(launch);
}
extern "C" size_t cugeo_geolocation_trace_resource_bytes() {
  std::lock_guard<std::mutex> lock(allocations_mutex);
  size_t bytes=0; for(const auto &entry:allocations) bytes+=entry.second;
  return bytes;
}
extern "C" unsigned cugeo_geolocation_trace_resource_failures() { return failure_count.load(); }
extern "C" unsigned cugeo_geolocation_trace_resource_unsafe_free() { return unsafe_free.load(); }
extern "C" unsigned cugeo_geolocation_trace_resource_pending() { return pending_at_failure.load(); }
extern "C" unsigned cugeo_geolocation_trace_resource_forced() { return resource_gate.forced.load(); }
extern "C" void cugeo_geolocation_trace_resource_end() {
  launches_until_failure.store(0); track_allocations.store(false);
  resource_gate.released.store(true);
}
extern "C" cudaError_t CUDARTAPI cudaMalloc(void **pointer,size_t bytes) {
  static const auto function=real<decltype(&cudaMalloc)>("cudaMalloc");
  auto code=function(pointer,bytes);
  if(code==cudaSuccess && track_allocations.load()) {
    std::lock_guard<std::mutex> lock(allocations_mutex); allocations.emplace(*pointer,bytes);
  }
  return code;
}
extern "C" cudaError_t CUDARTAPI cudaFree(void *pointer) {
  static const auto function=real<decltype(&cudaFree)>("cudaFree");
  if(track_allocations.load() && needs_drain.load()) {
    static const auto query=real<decltype(&cudaStreamQuery)>("cudaStreamQuery");
    if(query(reinterpret_cast<cudaStream_t>(failing_stream.load()))!=cudaSuccess)
      unsafe_free.fetch_add(1);
    resource_gate.released.store(true);
  }
  auto code=function(pointer);
  if(code==cudaSuccess && track_allocations.load()) {
    std::lock_guard<std::mutex> lock(allocations_mutex); allocations.erase(pointer);
  }
  return code;
}
namespace {
struct LaunchScope {
  bool outer=!forwarding_launch;
  LaunchScope() { forwarding_launch=true; }
  ~LaunchScope() { if(outer) forwarding_launch=false; }
};
bool fail_launch(cudaStream_t stream,cudaError_t &code) {
  unsigned remaining=launches_until_failure.load();
  if(remaining && launches_until_failure.fetch_sub(1)==1) {
    failure_count.fetch_add(1); injected_error=cudaErrorMemoryAllocation;
    pending_at_failure.store(needs_drain.load() && submitted_held.load());
    code=cudaErrorMemoryAllocation; return true;
  }
  if(remaining==2) {
    failing_stream.store(reinterpret_cast<std::uintptr_t>(stream));
    code=cudaLaunchHostFunc(stream,hold,&resource_gate);
    if(code!=cudaSuccess) return true;
    needs_drain.store(true);
  }
  return false;
}
void submitted(cudaError_t code,cudaStream_t stream) {
  if(code==cudaSuccess && needs_drain.load() &&
      reinterpret_cast<std::uintptr_t>(stream)==failing_stream.load()) submitted_held.store(true);
}
bool seed_replay(const void *function,void **arguments,cudaStream_t stream) {
  return seed_active.load() && reinterpret_cast<std::uintptr_t>(stream)==seed_stream.load() &&
      (function==seed_function.load() || function==seed_kernel.load()) &&
      *static_cast<const size_t *>(arguments[8])!=0;
}
void seed_before(bool replay) {
  if(replay && seed_submitted.load()) {
    seed_later.store(true); seed_gate.released.store(true);
  }
}
cudaError_t seed_after(bool replay,cudaError_t code,cudaStream_t stream) {
  if(replay && code==cudaSuccess && !seed_submitted.exchange(true))
    return cudaLaunchHostFunc(stream,hold,&seed_gate);
  return code;
}
}
extern "C" cudaError_t CUDARTAPI cudaLaunchKernel(const void *function,dim3 grid,dim3 block,
    void **arguments,size_t shared,cudaStream_t stream) {
  using Function=cudaError_t (CUDARTAPI *)(const void *,dim3,dim3,void **,size_t,cudaStream_t);
  static const auto launch=real<Function>("cudaLaunchKernel");
  LaunchScope scope; cudaError_t code;
  if(scope.outer && fail_launch(stream,code)) return code;
  const bool replay=scope.outer && seed_replay(function,arguments,stream);
  seed_before(replay);
  code=launch(function,grid,block,arguments,shared,stream);
  if(scope.outer) submitted(code,stream);
  return seed_after(replay,code,stream);
}
#if CUDART_VERSION >= 13000
extern "C" cudaError_t CUDARTAPI __cudaLaunchKernel(cudaKernel_t kernel,dim3 grid,dim3 block,
    void **arguments,size_t shared,cudaStream_t stream) {
  using Function=cudaError_t (CUDARTAPI *)(cudaKernel_t,dim3,dim3,void **,size_t,cudaStream_t);
  static const auto launch=real<Function>("__cudaLaunchKernel");
  LaunchScope scope; cudaError_t code;
  if(scope.outer && fail_launch(stream,code)) return code;
  const bool replay=scope.outer && seed_replay(kernel,arguments,stream);
  seed_before(replay);
  code=launch(kernel,grid,block,arguments,shared,stream);
  if(scope.outer) submitted(code,stream);
  return seed_after(replay,code,stream);
}
#endif
extern "C" cudaError_t CUDARTAPI cudaGetLastError() {
  static const auto function=real<decltype(&cudaGetLastError)>("cudaGetLastError");
  auto code=function();
  if(injected_error==cudaSuccess) return code;
  if(code!=cudaSuccess) std::abort();
  auto injected=injected_error; injected_error=cudaSuccess;
  return injected;
}
extern "C" cudaError_t CUDARTAPI cudaPeekAtLastError() {
  static const auto function=real<decltype(&cudaPeekAtLastError)>("cudaPeekAtLastError");
  auto code=function();
  if(injected_error==cudaSuccess) return code;
  if(code!=cudaSuccess) std::abort();
  return injected_error;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
  static const auto function=real<decltype(&cudaStreamSynchronize)>("cudaStreamSynchronize");
  bool release=needs_drain.load() && reinterpret_cast<std::uintptr_t>(stream)==failing_stream.load();
  if(release) resource_gate.released.store(true);
  auto code=function(stream);
  if(release && code==cudaSuccess) { needs_drain.store(false); submitted_held.store(false); }
  return code;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void *destination,const void *source,
    size_t bytes,cudaMemcpyKind kind,cudaStream_t stream) {
  static const auto function=real<decltype(&cudaMemcpyAsync)>("cudaMemcpyAsync");
  // A pageable report copy can block before the explicit synchronization call.
  if(kind==cudaMemcpyDeviceToHost && needs_drain.load() &&
      reinterpret_cast<std::uintptr_t>(stream)==failing_stream.load())
    resource_gate.released.store(true);
  return function(destination,source,bytes,kind,stream);
}
