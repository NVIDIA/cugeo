// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand process-isolated observer of actual CUDA host wait calls.
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <new>
#include <cugeo/raster/raster.h>
#include <cuda_runtime_api.h>

namespace {
std::atomic<uint64_t> waits{0}, stream_waits{0}, records{0}, cpp_allocations{0};
}

extern "C" void cugeo_test_mask_wait_begin() { waits.store(0); stream_waits.store(0); records.store(0); cpp_allocations.store(0); }
extern "C" uint64_t cugeo_test_mask_wait_count() { return waits.load(); }

extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  using Function = decltype(&cudaEventSynchronize);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaEventSynchronize"));
  if (original == nullptr) std::abort();
  waits.fetch_add(1);
  return original(event);
}

namespace {
std::atomic<uint64_t> downloaded{0};
std::atomic<unsigned> copy_failure{0};
std::atomic<uint64_t> uploaded{0}, assembled{0};
std::atomic<unsigned> assembly_failure{0};
}
extern "C" void cugeo_test_mask_storage_begin(unsigned failure) {
  uploaded.store(0);
  assembled.store(0);
  assembly_failure.store(failure);
}
extern "C" uint64_t cugeo_test_mask_storage_uploaded() { return uploaded.load(); }
extern "C" uint64_t cugeo_test_mask_storage_assembled() { return assembled.load(); }
extern "C" void cugeo_test_mask_copy_begin(unsigned failure) {
  downloaded.store(0);
  copy_failure.store(failure);
}
extern "C" uint64_t cugeo_test_mask_copy_bytes() { return downloaded.load(); }
extern "C" cudaError_t cudaMemcpyAsync(void *destination, const void *source,
    size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
  using Function = cudaError_t (*)(void *, const void *, size_t, cudaMemcpyKind, cudaStream_t);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaMemcpyAsync"));
  if (original == nullptr) std::abort();
  if (kind == cudaMemcpyDeviceToHost && copy_failure.load() != 0 &&
      copy_failure.fetch_sub(1) == 1) return cudaErrorInvalidValue;
  const auto result = original(destination, source, bytes, kind, stream);
  if (result == cudaSuccess && kind == cudaMemcpyDeviceToHost) downloaded.fetch_add(bytes);
  if (result == cudaSuccess && kind == cudaMemcpyHostToDevice) uploaded.fetch_add(bytes);
  return result;
}

extern "C" cudaError_t cudaMemcpy2DAsync(void *destination, size_t destination_pitch,
    const void *source, size_t source_pitch, size_t width, size_t height,
    cudaMemcpyKind kind, cudaStream_t stream) {
  using Function = decltype(&cudaMemcpy2DAsync);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaMemcpy2DAsync"));
  if (original == nullptr) std::abort();
  if (kind == cudaMemcpyDeviceToDevice && assembly_failure.load() != 0 &&
      assembly_failure.fetch_sub(1) == 1) return cudaErrorInvalidValue;
  const auto result = original(destination, destination_pitch, source, source_pitch,
                               width, height, kind, stream);
  if (result == cudaSuccess && kind == cudaMemcpyDeviceToDevice)
    assembled.fetch_add(width * height);
  return result;
}

extern "C" uint64_t cugeo_test_mask_all_wait_count() { return waits.load()+stream_waits.load(); }
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  using Function = decltype(&cudaStreamSynchronize);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaStreamSynchronize"));
  if (original == nullptr) std::abort();
  stream_waits.fetch_add(1);
  return original(stream);
}

extern "C" uint64_t cugeo_test_mask_event_record_count() { return records.load(); }
extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  using Function = decltype(&cudaEventRecord);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaEventRecord"));
  if (original == nullptr) std::abort();
  const auto result = original(event, stream);
  if (result == cudaSuccess) records.fetch_add(1);
  return result;
}

extern "C" uint64_t cugeo_test_mask_cpp_allocation_count() { return cpp_allocations.load(); }
void *operator new(std::size_t bytes) {
  using Function = void *(*)(std::size_t);
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "_Znwm"));
  if (original == nullptr) std::abort();
  cpp_allocations.fetch_add(1);
  return original(bytes);
}
void *operator new(std::size_t bytes, const std::nothrow_t &tag) noexcept {
  using Function = void *(*)(std::size_t, const std::nothrow_t &) noexcept;
  static const auto original = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "_ZnwmRKSt9nothrow_t"));
  if (original == nullptr) std::abort();
  cpp_allocations.fetch_add(1);
  return original(bytes, tag);
}
