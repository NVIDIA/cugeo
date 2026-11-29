// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cugeo/proj/proj.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

// Status of the internal `int` helpers that src/cuda/runtime.rs `invoke`
// classifies. Values are internal; only cugeo_proj_native_error_code turns
// them into public codes.
enum cugeo_proj_native_status : int {
  CUGEO_PROJ_NATIVE_OK = 0,
  CUGEO_PROJ_NATIVE_FAILED = 1,
  CUGEO_PROJ_NATIVE_UNAVAILABLE = 2,
  CUGEO_PROJ_NATIVE_OUT_OF_MEMORY = 3,
  CUGEO_PROJ_NATIVE_CAPTURE = 4,
  CUGEO_PROJ_NATIVE_INVALID = 5,
};

// The one classification of a CUDA failure: only allocation exhaustion is
// OUT_OF_MEMORY, whatever owns the memory budget.
__host__ inline int cugeo_proj_runtime_failure(cudaError_t error) {
  return error == cudaErrorMemoryAllocation ? CUGEO_PROJ_NATIVE_OUT_OF_MEMORY
                                            : CUGEO_PROJ_NATIVE_FAILED;
}

__host__ inline int cugeo_proj_driver_failure(CUresult error) {
  return error == CUDA_ERROR_OUT_OF_MEMORY ? CUGEO_PROJ_NATIVE_OUT_OF_MEMORY
                                           : CUGEO_PROJ_NATIVE_FAILED;
}

__host__ inline cugeo_proj_error_code cugeo_proj_native_error_code(int status) {
  switch (status) {
    case CUGEO_PROJ_NATIVE_OK:
      return CUGEO_PROJ_SUCCESS;
    case CUGEO_PROJ_NATIVE_UNAVAILABLE:
      return CUGEO_PROJ_CUDA_UNAVAILABLE;
    case CUGEO_PROJ_NATIVE_OUT_OF_MEMORY:
      return CUGEO_PROJ_OUT_OF_MEMORY;
    case CUGEO_PROJ_NATIVE_CAPTURE:
      return CUGEO_PROJ_CAPTURE_ERROR;
    case CUGEO_PROJ_NATIVE_INVALID:
      return CUGEO_PROJ_INVALID_ARGUMENT;
    default:
      return CUGEO_PROJ_CUDA_ERROR;
  }
}

__host__ inline cugeo_proj_error_code cugeo_proj_runtime_error_code(
    cudaError_t error) {
  return cugeo_proj_native_error_code(cugeo_proj_runtime_failure(error));
}

// A failed launch, record or synchronization helper keeps CUDA_ERROR unless
// CUDA reported exhaustion.
__host__ inline cugeo_proj_error_code cugeo_proj_native_cuda_error_code(
    int status) {
  return status == CUGEO_PROJ_NATIVE_OUT_OF_MEMORY ? CUGEO_PROJ_OUT_OF_MEMORY
                                                   : CUGEO_PROJ_CUDA_ERROR;
}

__host__ inline cugeo_proj_error_code cugeo_proj_driver_error_code(
    CUresult error) {
  return cugeo_proj_native_cuda_error_code(cugeo_proj_driver_failure(error));
}
