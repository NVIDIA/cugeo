// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>

static thread_local bool fail_close = false;
static std::atomic<bool> fail_query{false};
static std::atomic<bool> fail_wait{false};
static std::atomic<uintptr_t> caller_stream{0};
static std::atomic<unsigned> record_count{0};

extern "C" void cugeo_test_nvtiff_wait_failure(unsigned enabled) {
  fail_wait.store(enabled != 0);
}
extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  static auto next = reinterpret_cast<decltype(&cudaEventSynchronize)>(dlsym(RTLD_NEXT, "cudaEventSynchronize"));
  if (next == nullptr) std::abort();
  return fail_wait.load() ? cudaErrorInvalidValue : next(event);
}
extern "C" void cugeo_test_nvtiff_query_failure(unsigned enabled) {
  fail_query.store(enabled != 0);
}
extern "C" cudaError_t cudaEventQuery(cudaEvent_t event) {
  static auto next = reinterpret_cast<decltype(&cudaEventQuery)>(dlsym(RTLD_NEXT, "cudaEventQuery"));
  if (next == nullptr) std::abort();
  return fail_query.load() ? cudaErrorInvalidValue : next(event);
}
extern "C" void cugeo_test_nvtiff_close_failure(unsigned enabled) {
  fail_close = enabled != 0;
}
extern "C" void cugeo_test_nvtiff_sampling_record_failure(uintptr_t stream) {
  caller_stream.store(stream);
  record_count.store(2);
}
extern "C" cudaError_t cudaEventDestroy(cudaEvent_t event) {
  static auto next = reinterpret_cast<decltype(&cudaEventDestroy)>(dlsym(RTLD_NEXT, "cudaEventDestroy"));
  if (next == nullptr) std::abort();
  return fail_close ? cudaErrorInvalidValue : next(event);
}
extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  static auto next = reinterpret_cast<decltype(&cudaEventRecord)>(dlsym(RTLD_NEXT, "cudaEventRecord"));
  if (next == nullptr) std::abort();
  if (reinterpret_cast<uintptr_t>(stream) == caller_stream.load() && record_count.load() != 0 &&
      record_count.fetch_sub(1) == 1) return cudaErrorInvalidValue;
  return next(event, stream);
}
