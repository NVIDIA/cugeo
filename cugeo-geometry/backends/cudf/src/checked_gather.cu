// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "checked_gather_kernels.hpp"
#include "cuda_status.hpp"

#include <cuda_runtime_api.h>

namespace cugeo::geometry::cudf::detail {
namespace {

__global__ void validate_and_narrow(DeviceCheckedGatherRequest request,
                                    std::uint32_t* status) {
  auto const* input = reinterpret_cast<std::uint64_t const*>(request.input);
  auto* output = reinterpret_cast<std::int32_t*>(request.output);
  for (auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < request.map_rows;
       row += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    auto const value = input[row];
    if (value == ~std::uint64_t{0} ||
        value >= request.source_rows) {
      atomicMax(status, kDeviceGatherInvalidIndex);
    } else {
      output[row] = static_cast<std::int32_t>(value);
    }
  }
}

unsigned grid_size(std::uint64_t rows) noexcept {
  if (rows == 0) return 0;
  auto const blocks = (rows + 255) / 256;
  return static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
}

}

cugeo_geometry_cudf_status launch_checked_gather_validation_kernel(
    DeviceCheckedGatherRequest const& request, void* status,
    ::cuda::stream_ref stream) noexcept {
  auto const blocks = grid_size(request.map_rows);
  if (blocks == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (request.input == 0 || request.output == 0 || status == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  (void)cudaGetLastError();
  validate_and_narrow<<<blocks, 256, 0, stream.get()>>>(
      request, static_cast<std::uint32_t*>(status));
  return cuda_status(cudaGetLastError());
}

}
