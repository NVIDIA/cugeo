// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Real SDK boundary failure control used by the registered batch GPU test.
#include <nvjpeg2k.h>
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <thread>
#include <cuda_runtime_api.h>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <set>
#include <unordered_map>

static std::atomic<unsigned> remaining{0}, successes{0}, affine_record_failure{0};
static std::atomic<bool> fail_decode_cleanup{false}, fail_event_destroy{false};
static std::atomic<unsigned> event_query_failure{0};
static std::atomic<bool> fail_stream_sync{false};
extern "C" void cugeo_test_event_query_failure(unsigned ordinal) {
  event_query_failure.store(ordinal);
}
extern "C" void cugeo_test_stream_sync_failure(unsigned enabled) {
  fail_stream_sync.store(enabled != 0);
}
static std::mutex producer_mutex;
static unsigned producer_failure = 0, producer_waits = 0;
static cudaStream_t producer_streams[2] = {nullptr, nullptr};
static cudaEvent_t producer_target = nullptr;
static std::set<cudaEvent_t> producer_events;
extern "C" void cugeo_test_producer_failure(unsigned mode, uintptr_t first, uintptr_t second) {
  std::lock_guard<std::mutex> lock(producer_mutex);
  producer_failure = mode; producer_waits = 0; producer_target = nullptr;
  producer_streams[0] = reinterpret_cast<cudaStream_t>(first);
  producer_streams[1] = reinterpret_cast<cudaStream_t>(second);
  producer_events.clear();
}
extern "C" void cugeo_test_decode_cleanup_failure(unsigned enabled) {
  fail_event_destroy.store(false);
  fail_decode_cleanup.store(enabled != 0);
}
extern "C" void cugeo_test_event_destroy_failure(unsigned enabled) {
  fail_event_destroy.store(enabled != 0);
}
static std::atomic<bool> prior_finished{false};
static std::atomic<bool> track_events{false}, gate_inserted{false}, query_failure{false}, unsafe_drain{false}, synchronize_gather{false};
static cudaStream_t gated_stream = nullptr;
static std::mutex gate_mutex, event_mutex;
static std::condition_variable gate_changed;
static bool gate_released = true, gate_entered = false;
static std::set<cudaEvent_t> events;
extern "C" void cugeo_test_gather_failure(unsigned mode, uintptr_t stream) {
  std::lock_guard<std::mutex> lock(gate_mutex);
  gated_stream = reinterpret_cast<cudaStream_t>(stream);
  gate_inserted.store(false); query_failure.store(mode != 0); unsafe_drain.store(mode == 2);
  synchronize_gather.store(mode == 3);
  track_events.store(mode != 0); gate_entered = false; gate_released = mode == 0;
  gate_changed.notify_all();
}
extern "C" void cugeo_test_release_gather_gate() {
  std::unique_lock<std::mutex> lock(gate_mutex);
  gate_changed.wait(lock, [] { return gate_entered || !track_events.load(); });
  gate_released = true; gate_changed.notify_all();
}
extern "C" void cugeo_test_affine_record_failure(uintptr_t stream, unsigned ordinal) {
  cugeo_test_gather_failure(ordinal == 0 ? 0 : 4, stream);
  query_failure.store(false);
  affine_record_failure.store(ordinal);
}
extern "C" size_t cugeo_test_retained_events() {
  std::lock_guard<std::mutex> lock(event_mutex);
  return events.size();
}
static void CUDART_CB gather_gate(void *) {
  std::unique_lock<std::mutex> lock(gate_mutex);
  gate_entered = true; gate_changed.notify_all();
  gate_changed.wait(lock, [] { return gate_released; });
}
extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  static auto next = reinterpret_cast<decltype(&cudaEventRecord)>(dlsym(RTLD_NEXT, "cudaEventRecord"));
  if (next == nullptr) std::abort();
  if (stream == gated_stream && affine_record_failure.load() != 0 &&
      affine_record_failure.fetch_sub(1) == 1) {
    gate_inserted.store(true);
    const auto status = cudaLaunchHostFunc(stream, gather_gate, nullptr);
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  const auto status = next(event, stream);
  if (status == cudaSuccess) {
    std::lock_guard<std::mutex> lock(producer_mutex);
    if (producer_failure && (stream == producer_streams[0] || stream == producer_streams[1]))
      producer_events.insert(event);
  }
  if (status == cudaSuccess && stream == gated_stream && gate_inserted.load() && synchronize_gather.load())
    return cudaStreamSynchronize(stream);
  return status;
}
extern "C" cudaError_t cudaMemcpyAsync(void *destination, const void *source,
    size_t size, cudaMemcpyKind kind, cudaStream_t stream) {
  static auto next = reinterpret_cast<decltype(&cudaMemcpyAsync)>(dlsym(RTLD_NEXT, "cudaMemcpyAsync"));
  if (next == nullptr) std::abort();
  if (track_events.load() && stream == gated_stream && kind == cudaMemcpyHostToDevice &&
      !gate_inserted.exchange(true)) {
    const auto status = cudaLaunchHostFunc(stream, gather_gate, nullptr);
    if (status != cudaSuccess) return status;
  }
  return next(destination, source, size, kind, stream);
}
extern "C" cudaError_t cudaEventCreate(cudaEvent_t *event) {
  static auto next = reinterpret_cast<decltype(&cudaEventCreate)>(dlsym(RTLD_NEXT, "cudaEventCreate"));
  if (next == nullptr) std::abort();
  const auto status = next(event);
  if (status == cudaSuccess && track_events.load()) {
    std::lock_guard<std::mutex> lock(event_mutex); events.insert(*event);
  }
  return status;
}
extern "C" cudaError_t cudaEventDestroy(cudaEvent_t event) {
  static auto next = reinterpret_cast<decltype(&cudaEventDestroy)>(dlsym(RTLD_NEXT, "cudaEventDestroy"));
  if (next == nullptr) std::abort();
  {
    std::lock_guard<std::mutex> lock(producer_mutex);
    if (producer_failure == 2 && event == producer_target) return cudaErrorInvalidValue;
  }
  if (fail_event_destroy.load()) return cudaErrorInvalidValue;
  const auto status = next(event);
  if (status == cudaSuccess) { std::lock_guard<std::mutex> lock(event_mutex); events.erase(event); }
  return status;
}
extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  static auto next = reinterpret_cast<decltype(&cudaEventSynchronize)>(dlsym(RTLD_NEXT, "cudaEventSynchronize"));
  if (next == nullptr) std::abort();
  {
    std::lock_guard<std::mutex> lock(producer_mutex);
    if (producer_failure && producer_events.count(event)) {
      if (producer_target == nullptr && ++producer_waits == 2) producer_target = event;
      if (producer_failure == 1 && event == producer_target) return cudaErrorInvalidValue;
    }
  }
  return next(event);
}
extern "C" cudaError_t cudaEventQuery(cudaEvent_t event) {
  static auto next = reinterpret_cast<decltype(&cudaEventQuery)>(dlsym(RTLD_NEXT, "cudaEventQuery"));
  if (next == nullptr) std::abort();
  if (event_query_failure.load() != 0 && event_query_failure.fetch_sub(1) == 1)
    return cudaErrorInvalidValue;
  if (gate_inserted.load() && query_failure.exchange(false)) {
    std::fputs("injected gather observation failure\n", stderr);
    return cudaErrorInvalidValue;
  }
  if (gate_inserted.load() && unsafe_drain.exchange(false)) {
    std::fputs("injected unsafe gather drain failure\n", stderr);
    return cudaErrorInvalidValue;
  }
  return next(event);
}
extern "C" void cugeo_test_decode_failure_after(unsigned calls) {
  successes.store(0);
  prior_finished.store(calls == 0);
  remaining.store(calls);
}
extern "C" unsigned cugeo_test_successful_decodes() { return successes.load(); }
static std::atomic<void (*)()> wait_host_hook{nullptr};
static std::atomic<uintptr_t> wait_host_stream{0};
extern "C" void cugeo_test_wait_host_gate(void (*hook)()) {
  wait_host_stream.store(0);
  wait_host_hook.store(hook);
}
static void track_sdk_stream(cudaStream_t stream, nvjpeg2kStatus_t status) {
  if (status == NVJPEG2K_STATUS_SUCCESS && wait_host_hook.load() != nullptr) {
    uintptr_t empty = 0;
    wait_host_stream.compare_exchange_strong(empty, reinterpret_cast<uintptr_t>(stream));
  }
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  static auto next = reinterpret_cast<decltype(&cudaStreamSynchronize)>(dlsym(RTLD_NEXT, "cudaStreamSynchronize"));
  if (next == nullptr) std::abort();
  if (fail_stream_sync.load()) return cudaErrorInvalidValue;
  if (reinterpret_cast<uintptr_t>(stream) == wait_host_stream.load()) {
    if (auto hook = wait_host_hook.exchange(nullptr)) hook();
  }
  return next(stream);
}
static std::atomic<uintptr_t> decode_host_stream{0};
static std::atomic<bool> decode_any{false};
static void (*decode_host_hook)() = nullptr;
extern "C" void cugeo_test_decode_host_gate(uintptr_t stream, void (*hook)()) {
  decode_host_stream = stream;
  decode_any.store(stream == UINTPTR_MAX);
  decode_host_hook = hook;
}
static void observe_decode_host(cudaStream_t stream) {
  if (decode_host_hook != nullptr &&
      (reinterpret_cast<uintptr_t>(stream) == decode_host_stream.load() || decode_any.exchange(false)))
    decode_host_hook();
}
static std::mutex allocator_mutex;
static std::unordered_map<nvjpeg2kHandle_t, nvjpeg2kDeviceAllocatorV2_t> allocators;
static std::atomic<size_t> decode_allocation{0};
extern "C" void cugeo_test_decode_allocation(size_t bytes) {
  decode_allocation.store(bytes);
}
extern "C" nvjpeg2kStatus_t nvjpeg2kCreateV2(nvjpeg2kBackend_t backend,
    nvjpeg2kDeviceAllocatorV2_t *device, nvjpeg2kPinnedAllocatorV2_t *pinned,
    nvjpeg2kHandle_t *handle) {
  static auto next = reinterpret_cast<decltype(&nvjpeg2kCreateV2)>(dlsym(RTLD_NEXT, "nvjpeg2kCreateV2"));
  if (next == nullptr) std::abort();
  const auto status = next(backend, device, pinned, handle);
  if (status == NVJPEG2K_STATUS_SUCCESS && device != nullptr) {
    std::lock_guard<std::mutex> lock(allocator_mutex);
    allocators.emplace(*handle, *device);
  }
  return status;
}
extern "C" nvjpeg2kStatus_t nvjpeg2kDestroy(nvjpeg2kHandle_t handle) {
  static auto next = reinterpret_cast<decltype(&nvjpeg2kDestroy)>(dlsym(RTLD_NEXT, "nvjpeg2kDestroy"));
  if (next == nullptr) std::abort();
  {
    std::lock_guard<std::mutex> lock(allocator_mutex);
    allocators.erase(handle);
  }
  return next(handle);
}
static bool reject_decode_allocation(nvjpeg2kHandle_t handle, cudaStream_t stream) {
  const auto bytes = decode_allocation.exchange(0);
  if (bytes == 0) return false;
  nvjpeg2kDeviceAllocatorV2_t allocator{};
  {
    std::lock_guard<std::mutex> lock(allocator_mutex);
    auto entry = allocators.find(handle);
    if (entry == allocators.end()) std::abort();
    allocator = entry->second;
  }
  void *pointer = nullptr;
  if (allocator.device_malloc(allocator.device_ctx, &pointer, bytes, stream) == 0) std::abort();
  return true;
}
static bool fail_decode(unsigned &before) {
  before = remaining.load();
  if (before != 0 && remaining.fetch_sub(1) == 1) {
    while (!prior_finished.load()) std::this_thread::yield();
    return true;
  }
  return false;
}
static void record_decode(cudaStream_t stream, nvjpeg2kStatus_t status, unsigned before) {
  if (status == NVJPEG2K_STATUS_SUCCESS && fail_decode_cleanup.load())
    fail_event_destroy.store(true);
  track_sdk_stream(stream, status);
  if (before != 0) {
    if (status == NVJPEG2K_STATUS_SUCCESS) successes.fetch_add(1);
    prior_finished.store(true);
  }
}
extern "C" nvjpeg2kStatus_t nvjpeg2kDecodeTile(nvjpeg2kHandle_t handle,
    nvjpeg2kDecodeState_t state, nvjpeg2kStream_t source, nvjpeg2kDecodeParams_t params,
    uint32_t tile, uint32_t levels, nvjpeg2kImage_t *output, cudaStream_t stream) {
  observe_decode_host(stream);
  if (reject_decode_allocation(handle, stream)) return NVJPEG2K_STATUS_ALLOCATOR_FAILURE;
  unsigned before;
  if (fail_decode(before)) return NVJPEG2K_STATUS_EXECUTION_FAILED;
  static auto next = reinterpret_cast<decltype(&nvjpeg2kDecodeTile)>(dlsym(RTLD_NEXT, "nvjpeg2kDecodeTile"));
  if (next == nullptr) std::abort();
  const auto status = next(handle, state, source, params, tile, levels, output, stream);
  record_decode(stream, status, before);
  return status;
}

extern "C" nvjpeg2kStatus_t nvjpeg2kDecodeImage(nvjpeg2kHandle_t handle,
    nvjpeg2kDecodeState_t state, nvjpeg2kStream_t source, nvjpeg2kDecodeParams_t params,
    nvjpeg2kImage_t *output, cudaStream_t stream) {
  observe_decode_host(stream);
  if (reject_decode_allocation(handle, stream)) return NVJPEG2K_STATUS_ALLOCATOR_FAILURE;
  unsigned before;
  if (fail_decode(before)) return NVJPEG2K_STATUS_EXECUTION_FAILED;
  static auto next = reinterpret_cast<decltype(&nvjpeg2kDecodeImage)>(dlsym(RTLD_NEXT, "nvjpeg2kDecodeImage"));
  if (next == nullptr) std::abort();
  const auto status = next(handle, state, source, params, output, stream);
  record_decode(stream, status, before);
  return status;
}
