// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Whether an exception libcudf, Thrust or CCCL raised for a failed CUDA call
// is device memory exhaustion, by cuda_status.hpp's test on its cudaError_t.

#include "cuda_status.hpp"

#include <cudf/utilities/error.hpp>

#include <thrust/system/cuda/error.h>
#include <thrust/system_error.h>

#include <cuda/stream_ref>

#include <exception>
#include <typeinfo>

namespace cugeo::geometry::cudf::detail {

// True for ::cudf::cuda_error (libcudf), thrust::system_error in Thrust's CUDA
// category, and ::cuda::cuda_error (CCCL) carrying cudaErrorMemoryAllocation,
// whichever shared library raised it; false for every other exception. RMM's
// own exhaustion is rmm::out_of_memory, a std::bad_alloc, and needs no test.
[[nodiscard]] inline bool cuda_out_of_memory(std::exception const& error) noexcept {
  if (auto const* cudf_error = dynamic_cast<::cudf::cuda_error const*>(&error)) {
    return cuda_out_of_memory(cudf_error->error_code());
  }
  if (auto const* cccl_error = dynamic_cast<::cuda::cuda_error const*>(&error)) {
    return cuda_out_of_memory(cccl_error->status());
  }
  if (auto const* thrust_error = dynamic_cast<thrust::system_error const*>(&error)) {
    // Thrust's categories compare by address, and a library built with hidden
    // visibility (libcudf) holds its own CUDA category object: match its type.
    return typeid(thrust_error->code().category()) == typeid(thrust::cuda_category()) &&
           cuda_out_of_memory(static_cast<cudaError_t>(thrust_error->code().value()));
  }
  return false;
}

}
