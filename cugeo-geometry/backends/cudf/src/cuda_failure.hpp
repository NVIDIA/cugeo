// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// How the native runtime raises a failed CUDA runtime call, by its class
// (cuda_status.hpp).

#include "api_boundary.hpp"
#include "cuda_status.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <string>

namespace cugeo::geometry::cudf::detail {

// Raises nothing for cudaSuccess. Exhaustion clears the calling thread's
// last CUDA error, which the failed call also set, so a retry's launch check
// reads only its own launches, and raises rmm::out_of_memory, the exception
// the spill and retry paths catch and boundary() reports as
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED; any other error raises
// StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE). The message is "`subject`: <error
// name>".
inline void require_cuda(cudaError_t status, char const* subject) {
  if (status == cudaSuccess) return;
  auto const message = std::string{subject} + ": " + cudaGetErrorName(status);
  if (cuda_out_of_memory(status)) {
    static_cast<void>(cudaGetLastError());
    throw rmm::out_of_memory{message};
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, message);
}

}
