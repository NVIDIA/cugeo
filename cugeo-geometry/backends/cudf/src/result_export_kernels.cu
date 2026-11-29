// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "result_export_kernels.hpp"
#include "cub_launch_limit.hpp"
#include "cuda_status.hpp"

#include <cub/device/device_transform.cuh>
#include <cuda/iterator>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace cugeo::geometry::cudf::detail {
namespace {

// A DECIMAL128 value copied as its bits. The host staging places each
// values buffer at an 8-byte boundary, so the copy needs no 16-byte alignment.
struct Bits128 final {
  std::uint64_t low;
  std::uint64_t high;
};

template <class T>
__global__ void normalize_nullable(std::uint64_t rows, T const* input,
                                   std::uint8_t const* mask, T* output,
                                   std::uint8_t* validity)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row >= rows) return;
  auto const valid = static_cast<std::uint8_t>((mask[row >> 3] >> (row & 7)) & 1);
  validity[row] = valid;
  output[row] = valid == 0 ? T{} : input[row];
}

// Row `row`'s validity byte (1 valid, 0 NULL) from the LSB0 bitmask `mask`.
struct UnpackValidity final {
  std::uint8_t const* mask;
  __device__ std::uint8_t operator()(std::uint64_t row) const {
    return static_cast<std::uint8_t>((mask[row >> 3] >> (row & 7)) & 1);
  }
};

cugeo_geometry_cudf_status launch_validity(std::uint64_t rows, CUdeviceptr mask,
                             CUdeviceptr validity, CUstream stream) noexcept
{
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (rows > kCubLaunchItems) return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  (void)cudaGetLastError();
  return cuda_status(cub::DeviceTransform::Transform(
      ::cuda::counting_iterator<std::uint64_t>{0}, reinterpret_cast<std::uint8_t*>(validity),
      rows, UnpackValidity{reinterpret_cast<std::uint8_t const*>(mask)},
      reinterpret_cast<cudaStream_t>(stream)));
}

__global__ void widen_decimal128(std::uint64_t rows, std::int64_t const* input,
                                 std::uint8_t const* mask, Bits128* output)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  if (mask != nullptr && ((mask[row >> 3] >> (row & 7)) & 1) == 0) {
    output[row] = {};
    return;
  }
  auto const value = input[row];
  output[row] = {static_cast<std::uint64_t>(value), value < 0 ? ~std::uint64_t{} : 0};
}

template <class T>
cugeo_geometry_cudf_status launch(std::uint64_t rows, CUdeviceptr input,
                    CUdeviceptr mask, CUdeviceptr output,
                    CUdeviceptr validity, CUstream stream) noexcept
{
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  constexpr unsigned threads = 256;
  auto const blocks64 = (rows + threads - 1) / threads;
  if (blocks64 > static_cast<std::uint64_t>(UINT32_MAX)) return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  (void)cudaGetLastError();
  normalize_nullable<<<static_cast<unsigned>(blocks64), threads, 0,
                       reinterpret_cast<cudaStream_t>(stream)>>>(
    rows, reinterpret_cast<T const*>(input),
    reinterpret_cast<std::uint8_t const*>(mask),
    reinterpret_cast<T*>(output), reinterpret_cast<std::uint8_t*>(validity));
  return cuda_status(cudaGetLastError());
}

}

cugeo_geometry_cudf_status launch_host_normalize(std::uint64_t value_bytes, std::uint64_t rows,
                                   CUdeviceptr input, CUdeviceptr mask,
                                   CUdeviceptr output, CUdeviceptr validity,
                                   CUstream stream) noexcept
{
  switch (value_bytes) {
    case 0: return launch_validity(rows, mask, validity, stream);
    case 1: return launch<std::uint8_t>(rows, input, mask, output, validity, stream);
    case 4: return launch<std::uint32_t>(rows, input, mask, output, validity, stream);
    case 8: return launch<std::uint64_t>(rows, input, mask, output, validity, stream);
    case 16: return launch<Bits128>(rows, input, mask, output, validity, stream);
    default: return CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
  }
}

cugeo_geometry_cudf_status launch_decimal128_widen(std::uint64_t rows, CUdeviceptr input, CUdeviceptr mask,
                                     CUdeviceptr output, CUstream stream) noexcept
{
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  constexpr unsigned threads = 256;
  auto const blocks64 = (rows + threads - 1) / threads;
  if (blocks64 > static_cast<std::uint64_t>(UINT32_MAX)) return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  (void)cudaGetLastError();
  widen_decimal128<<<static_cast<unsigned>(blocks64), threads, 0,
                     reinterpret_cast<cudaStream_t>(stream)>>>(
    rows, reinterpret_cast<std::int64_t const*>(input),
    reinterpret_cast<std::uint8_t const*>(mask), reinterpret_cast<Bits128*>(output));
  return cuda_status(cudaGetLastError());
}

}
