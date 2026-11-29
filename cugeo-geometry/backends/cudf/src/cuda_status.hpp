// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The class of a failed CUDA runtime or driver call: device memory
// exhaustion (cudaErrorMemoryAllocation, CUDA_ERROR_OUT_OF_MEMORY: an
// allocation the device or a pool could not serve, a scratch allocation a CUB
// or Thrust algorithm could not take, or a kernel launch the device could not
// back with memory) is a resource error; every other CUDA error (a sticky
// fault, an invalid value) is a broken invariant.

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace cugeo::geometry::cudf::detail {

[[nodiscard]] constexpr bool cuda_out_of_memory(cudaError_t status) noexcept {
  return status == cudaErrorMemoryAllocation;
}

// The class of `status`: CUGEO_GEOMETRY_CUDF_SUCCESS for cudaSuccess,
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED for exhaustion, else CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE.
[[nodiscard]] constexpr cugeo_geometry_cudf_status cuda_status_class(cudaError_t status) noexcept {
  if (status == cudaSuccess) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  return cuda_out_of_memory(status) ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}

// cuda_status_class(status) for a returning caller. On a failure it also
// clears the calling thread's last CUDA error, which the failed call set, so
// the caller's later work, or a retry, reads only its own errors; a sticky
// error stays on the context.
[[nodiscard]] inline cugeo_geometry_cudf_status cuda_status(cudaError_t status) noexcept {
  if (status != cudaSuccess) static_cast<void>(cudaGetLastError());
  return cuda_status_class(status);
}

[[nodiscard]] constexpr bool cuda_out_of_memory(CUresult status) noexcept {
  return status == CUDA_ERROR_OUT_OF_MEMORY;
}

// The status of a driver-API `status`: CUGEO_GEOMETRY_CUDF_SUCCESS for CUDA_SUCCESS,
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED for exhaustion, else `other`. `other` is
// CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE unless the failed call judges a handle the caller
// supplied, whose mismatch class the caller names (a foreign pointer, a
// producer's event). A failed driver call sets no runtime last error, so
// nothing is cleared.
[[nodiscard]] constexpr cugeo_geometry_cudf_status cuda_status_class(
    CUresult status, cugeo_geometry_cudf_status other = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) noexcept {
  if (status == CUDA_SUCCESS) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  return cuda_out_of_memory(status) ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED : other;
}

}
