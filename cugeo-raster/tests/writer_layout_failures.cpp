// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <nvjpeg2k.h>
#include <nvtiff.h>
#include <cstdlib>
#include <dlfcn.h>

namespace {
thread_local unsigned failure = 0;
thread_local unsigned reached = 0;
thread_local void *scratch = nullptr;
thread_local cudaStream_t operation = nullptr;
thread_local bool unsafe_release = false;

template <typename Function> Function next(const char *name) {
  auto function = reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
  if (function == nullptr) std::abort();
  return function;
}
}

extern "C" void cugeo_test_writer_layout_failure(unsigned mode, uintptr_t stream) {
  failure = mode;
  reached = 0;
  scratch = nullptr;
  operation = reinterpret_cast<cudaStream_t>(stream);
  unsafe_release = false;
}

extern "C" unsigned cugeo_test_writer_layout_result() {
  return unsafe_release || scratch != nullptr ? 0 : reached;
}

extern "C" cudaError_t cudaMallocFromPoolAsync(void **pointer, size_t bytes,
                                               cudaMemPool_t pool, cudaStream_t stream) {
  if (stream == operation && failure == 1) {
    failure = 0;
    ++reached;
    *pointer = nullptr;
    return cudaErrorMemoryAllocation;
  }
  using Allocate = cudaError_t (*)(void **, size_t, cudaMemPool_t, cudaStream_t);
  const auto status = next<Allocate>("cudaMallocFromPoolAsync")(
      pointer, bytes, pool, stream);
  if (status == cudaSuccess && stream == operation && failure == 2 && scratch == nullptr)
    scratch = *pointer;
  return status;
}

extern "C" cudaError_t cudaFreeAsync(void *pointer, cudaStream_t stream) {
  if (pointer == scratch && scratch != nullptr) {
    unsafe_release = cudaStreamQuery(operation) != cudaSuccess;
    scratch = nullptr;
  }
  return next<decltype(&cudaFreeAsync)>("cudaFreeAsync")(pointer, stream);
}

extern "C" nvtiffStatus_t nvtiffEncode(nvtiffEncoder_t encoder,
    nvtiffEncodeParams_t *params, uint32_t count, cudaStream_t stream) {
  const auto status = next<decltype(&nvtiffEncode)>("nvtiffEncode")(
      encoder, params, count, stream);
  if (status == NVTIFF_STATUS_SUCCESS && stream == operation && failure == 2) {
    failure = 0;
    ++reached;
    return NVTIFF_STATUS_EXECUTION_FAILED;
  }
  return status;
}

extern "C" nvjpeg2kStatus_t nvjpeg2kEncode(nvjpeg2kEncoder_t encoder,
    nvjpeg2kEncodeState_t state, nvjpeg2kEncodeParams_t params,
    const nvjpeg2kImage_t *image, cudaStream_t stream) {
  const auto status = next<decltype(&nvjpeg2kEncode)>("nvjpeg2kEncode")(
      encoder, state, params, image, stream);
  if (status == NVJPEG2K_STATUS_SUCCESS && stream == operation && failure == 2) {
    failure = 0;
    ++reached;
    return NVJPEG2K_STATUS_EXECUTION_FAILED;
  }
  return status;
}
