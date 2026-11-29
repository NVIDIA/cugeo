// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "literal_materialization_kernels.hpp"
#include "cuda_status.hpp"

#include <cub/device/device_transform.cuh>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>

namespace cugeo::geometry::cudf::detail {
namespace {

template <class T>
cugeo_geometry_cudf_status launch(std::uint64_t rows, std::uint64_t value_bits,
                    CUdeviceptr values, CUstream stream) noexcept
{
  auto const result = cub::DeviceTransform::Fill(
    reinterpret_cast<T*>(values), rows, static_cast<T>(value_bits),
    reinterpret_cast<cudaStream_t>(stream));
  return cuda_status(result);
}

__global__ void deliberate_invalid_launch_probe() {}

}

cugeo_geometry_cudf_status launch_literal_materialization(
  std::uint32_t logical_type, std::uint64_t rows, std::uint64_t value_bits,
  bool valid, CUdeviceptr values, CUdeviceptr null_mask,
  std::uint64_t null_mask_bytes, CUstream stream,
  bool* work_may_be_enqueued) noexcept
{
  if (work_may_be_enqueued == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  *work_may_be_enqueued = false;
  if (rows == 0) {
    return values == 0 && null_mask == 0 && null_mask_bytes == 0
             ? CUGEO_GEOMETRY_CUDF_SUCCESS
             : CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (values == 0 || stream == nullptr ||
      null_mask_bytes > std::numeric_limits<std::size_t>::max() ||
      (valid && (null_mask != 0 || null_mask_bytes != 0)) ||
      (!valid && (null_mask == 0 || null_mask_bytes == 0))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  // CUDA launch errors are thread-local sticky state. Clear a stale caller
  // error before any runtime enqueue and consume this call's immediate launch
  // status below so neither neighboring request can poison the other.
  (void)cudaGetLastError();
  if (!valid) {
    *work_may_be_enqueued = true;
    auto const status = cudaMemsetAsync(
      reinterpret_cast<void*>(null_mask), 0,
      static_cast<std::size_t>(null_mask_bytes),
      reinterpret_cast<cudaStream_t>(stream));
    if (status != cudaSuccess) {
      return cuda_status(status);
    }
  }
  switch (logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
      if (value_bits > 1) return CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
      // A checked kernel-launch failure does not prove that the runtime
      // submitted no work, so poison the transaction before the launch.
      *work_may_be_enqueued = true;
      return launch<std::uint8_t>(rows, value_bits, values, stream);
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
      *work_may_be_enqueued = true;
      return launch<std::uint32_t>(rows, value_bits, values, stream);
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
      *work_may_be_enqueued = true;
      return launch<std::uint64_t>(rows, value_bits, values, stream);
    default: return CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
  }
}

cugeo_geometry_cudf_status poison_literal_materialization_launch_error(CUstream stream) noexcept
{
  if (stream == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  (void)cudaGetLastError();
  deliberate_invalid_launch_probe<<<0, 1, 0,
                                    reinterpret_cast<cudaStream_t>(stream)>>>();
  // Peek verifies the poison without consuming it. The next production launch
  // must deliberately clear this state before enqueue.
  return cudaPeekAtLastError() == cudaSuccess ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
                                              : CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status checked_literal_materialization_launch_error(CUstream stream) noexcept
{
  if (stream == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  (void)cudaGetLastError();
  deliberate_invalid_launch_probe<<<0, 1, 0,
                                    reinterpret_cast<cudaStream_t>(stream)>>>();
  return cudaGetLastError() == cudaErrorInvalidConfiguration
           ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
           : CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
}

}
