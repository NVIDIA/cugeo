// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test-only shared library that raises the CUDA errors libcudf, Thrust and
// CCCL raise, built with hidden visibility as libcudf is: it holds its own
// Thrust CUDA category object, so the classifier sees a CUDA error from
// another shared library, as boundary() does for libcudf's.
#include <cudf/utilities/error.hpp>

#include <thrust/system/cuda/error.h>
#include <thrust/system/error_code.h>
#include <thrust/system_error.h>

#include <cuda/std/__exception/cuda_error.h>

#include <cuda_runtime_api.h>

extern "C" {

// The kinds of cuda_error_producer_raise.
enum cuda_error_producer_kind : int {
  thrust_cuda_category = 0,
  thrust_system_category = 1,
  cudf_cuda_error = 2,
  cccl_cuda_error = 3,
};

// Throws `code` as the exception of `kind`.
__attribute__((visibility("default"))) void cuda_error_producer_raise(int kind, int code) {
  auto const status = static_cast<cudaError_t>(code);
  switch (kind) {
    case thrust_cuda_category:
      throw thrust::system_error(code, thrust::cuda_category(), "producer");
    case thrust_system_category:
      throw thrust::system_error(code, thrust::system_category(), "producer");
    case cudf_cuda_error:
      throw ::cudf::cuda_error("producer", status);
    case cccl_cuda_error:
      throw ::cuda::cuda_error(status, "producer");
    default:
      break;
  }
}

// This library's Thrust CUDA category object.
__attribute__((visibility("default"))) void const* cuda_error_producer_category() {
  return &thrust::cuda_category();
}

}  // extern "C"
