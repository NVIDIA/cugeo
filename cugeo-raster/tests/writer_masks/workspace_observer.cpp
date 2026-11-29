// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Observe the real backing-creation boundary; never replace allocation policy.
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <cuda_runtime_api.h>

namespace { std::atomic<std::uint64_t> allocations{0}; }
extern "C" void cugeo_test_writer_mask_workspace_begin() { allocations.store(0); }
extern "C" std::uint64_t cugeo_test_writer_mask_workspace_allocations() { return allocations.load(); }
extern "C" cudaError_t cudaHostAlloc(void **pointer, std::size_t bytes, unsigned flags) {
  using Function = decltype(&cudaHostAlloc);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaHostAlloc"));
  if (original == nullptr) std::abort();
  allocations.fetch_add(1);
  return original(pointer, bytes, flags);
}

#include <condition_variable>
#include <mutex>
namespace {
struct Gate {
  std::mutex mutex;
  std::condition_variable changed;
  unsigned mode = 0;
  bool queued = false, released = false, done = true;
  cudaStream_t consumer = nullptr;
  cudaEvent_t event = nullptr;
} gate;
void release_gate() {
  { std::lock_guard lock(gate.mutex); gate.released = true; }
  gate.changed.notify_all();
}
void CUDART_CB hold_stream(void *) {
  std::unique_lock lock(gate.mutex);
  gate.changed.wait(lock, [] { return gate.released; });
  gate.done = true;
  gate.changed.notify_all();
}
cudaError_t queue_gate(cudaStream_t stream) {
  { std::lock_guard lock(gate.mutex); gate.queued = true; gate.done = false; }
  const auto result = cudaLaunchHostFunc(stream, hold_stream, nullptr);
  if (result != cudaSuccess) {
    std::lock_guard lock(gate.mutex); gate.queued = false; gate.done = true;
  }
  return result;
}
}
extern "C" int cugeo_test_writer_mask_gate_begin(cudaStream_t producer,
    cudaStream_t consumer, cudaEvent_t event, unsigned mode) {
  {
    std::lock_guard lock(gate.mutex);
    if (gate.queued || (mode != 1 && mode != 2)) return cudaErrorInvalidValue;
    gate.mode = mode; gate.consumer = consumer; gate.event = event;
    gate.released = false;
  }
  return mode == 1 ? queue_gate(producer) : cudaSuccess;
}
extern "C" void cugeo_test_writer_mask_gate_end() {
  release_gate();
  std::unique_lock lock(gate.mutex);
  gate.changed.wait(lock, [] { return gate.done; });
  gate.mode = 0; gate.queued = false;
}
extern "C" cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned flags) {
  using Function = decltype(&cudaStreamWaitEvent);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaStreamWaitEvent"));
  if (original == nullptr) std::abort();
  bool release = false;
  {
    std::lock_guard lock(gate.mutex);
    if (gate.mode == 1 && stream == gate.consumer && event == gate.event) {
      release = true;
    }
  }
  if (release) release_gate();
  return original(stream, event, flags);
}
extern "C" cudaError_t cudaMemcpyAsync(void *destination, const void *source,
    std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
  using Function = decltype(&cudaMemcpyAsync);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaMemcpyAsync"));
  if (original == nullptr) std::abort();
  const auto result = original(destination, source, bytes, kind, stream);
  bool hold = false;
  {
    std::lock_guard lock(gate.mutex);
    hold = gate.mode == 2 && !gate.queued && kind == cudaMemcpyDeviceToHost && stream == gate.consumer;
  }
  return result == cudaSuccess && hold ? queue_gate(stream) : result;
}
extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  using Function = decltype(&cudaEventSynchronize);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaEventSynchronize"));
  if (original == nullptr) std::abort();
  bool release = false;
  {
    std::lock_guard lock(gate.mutex);
    release = gate.mode == 2 && gate.queued && event == gate.event;
  }
  if (release) release_gate();
  return original(event);
}
extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  using Function = decltype(&cudaEventRecord);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaEventRecord"));
  if (original == nullptr) std::abort();
  const auto result = original(event, stream);
  if (result == cudaSuccess) {
    std::lock_guard lock(gate.mutex);
    if (gate.mode == 2 && gate.queued && gate.event == nullptr && stream == gate.consumer)
      gate.event = event;
  }
  return result;
}
extern "C" cudaError_t cudaEventQuery(cudaEvent_t event) {
  using Function = decltype(&cudaEventQuery);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaEventQuery"));
  if (original == nullptr) std::abort();
  const auto result = original(event);
  bool release = false;
  {
    std::lock_guard lock(gate.mutex);
    release = gate.mode == 2 && gate.queued && event == gate.event && result == cudaErrorNotReady;
  }
  if (release) release_gate();
  return result;
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  using Function = decltype(&cudaStreamSynchronize);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaStreamSynchronize"));
  if (original == nullptr) std::abort();
  bool release = false;
  {
    std::lock_guard lock(gate.mutex);
    release = gate.mode == 2 && gate.queued && stream == gate.consumer;
  }
  if (release) release_gate();
  return original(stream);
}
extern "C" int cugeo_test_writer_mask_not_ready_status() { return cudaErrorNotReady; }
