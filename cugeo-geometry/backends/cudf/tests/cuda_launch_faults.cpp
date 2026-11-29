// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test-only CUDA kernel launch and attribute-query fault injection,
// preloaded in front of libcudart.
//
// Kernel launches or attribute queries made from the image that armed the seam (the
// test executable, which links the cugeo-geometry-cudf runtime with the Thrust and
// CUB kernels it instantiates) are counted; the armed call is not forwarded
// and returns the armed error, which the calling thread's next
// cudaPeekAtLastError reports and its next cudaGetLastError reports and
// clears, as the runtime reports a failed call. Calls from other images
// (libcudf, the SDK) are forwarded untouched. Counters are process-wide; the
// pending error is per thread, as the runtime's is.
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstdint>

namespace {

std::atomic<void*> armed_image{nullptr};
std::atomic<std::uint64_t> countdown{0};
std::atomic<int> armed_code{0};
std::atomic<bool> fired{false};
std::atomic<std::uint64_t> launches{0};
std::atomic<bool> attributes{false};
thread_local cudaError_t pending = cudaSuccess;

void* image_of(const void* address) {
  Dl_info info{};
  return ::dladdr(address, &info) != 0 ? info.dli_fbase : nullptr;
}

template <class F>
F real(const char* name) {
  return cugeo::geometry::cuda::test_support::next_symbol<F>(name);
}

// Whether this selected call, from `caller`, is the armed one.
bool inject(const void* caller) {
  auto* const image = armed_image.load();
  if (image == nullptr || image_of(caller) != image) return false;
  launches.fetch_add(1, std::memory_order_relaxed);
  if (countdown.load() == 0 || countdown.fetch_sub(1) != 1) return false;
  fired = true;
  pending = static_cast<cudaError_t>(armed_code.load());
  return true;
}

void arm(std::uint64_t nth, int code, bool attribute_query, const void* caller) {
  fired = false;
  launches = 0;
  armed_code = code;
  countdown = nth;
  attributes = attribute_query;
  armed_image = image_of(caller);
}

}

extern "C" {

// Fail the nth launch from the caller's image after arming, using `code`.
// Counting starts at 1. Zero disables the fault.
__attribute__((noinline)) void launch_fault_arm(std::uint64_t nth, int code) {
  arm(nth, code, false, __builtin_return_address(0));
}
// Counts attribute queries from the caller's image and fails the nth one.
__attribute__((noinline)) void attribute_fault_arm(std::uint64_t nth, int code) {
  arm(nth, code, true, __builtin_return_address(0));
}
void launch_fault_disarm() {
  armed_image = nullptr;
  countdown = 0;
}
int launch_fault_fired() { return fired.load() ? 1 : 0; }
std::uint64_t launch_fault_launches() { return launches.load(); }

cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block, void** args,
                               size_t shared_bytes, cudaStream_t stream) {
  static const auto fn =
      real<cudaError_t (*)(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t)>(
          "__cudaLaunchKernel");
  if (!attributes.load() && inject(__builtin_return_address(0))) return pending;
  return fn(kernel, grid, block, args, shared_bytes, stream);
}

cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* result, const void* function) {
  static const auto fn = real<cudaError_t (*)(cudaFuncAttributes*, const void*)>(
      "cudaFuncGetAttributes");
  if (attributes.load() && inject(__builtin_return_address(0))) return pending;
  return fn(result, function);
}

cudaError_t cudaPeekAtLastError() {
  static const auto fn = real<cudaError_t (*)()>("cudaPeekAtLastError");
  if (pending != cudaSuccess) return pending;
  return fn();
}

cudaError_t cudaGetLastError() {
  static const auto fn = real<cudaError_t (*)()>("cudaGetLastError");
  if (pending != cudaSuccess) {
    auto const error = pending;
    pending = cudaSuccess;
    static_cast<void>(fn());
    return error;
  }
  return fn();
}

}  // extern "C"
