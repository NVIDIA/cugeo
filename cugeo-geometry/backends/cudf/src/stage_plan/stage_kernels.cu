// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_kernels.hpp"

#include "cuda_status.hpp"
#include "stage_plan/float64_total_order.cuh"

#include <cub/device/device_for.cuh>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <limits>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

__global__ void total_order_keys(double const* input, std::int64_t* output,
                                 std::uint64_t rows) {
  for (auto row = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       row < rows; row += std::uint64_t(gridDim.x) * blockDim.x) {
    output[row] = float64_order_key(input[row]);
  }
}

__global__ void from_total_order_keys(std::int64_t const* input, double* output,
                                      std::uint64_t rows) {
  for (auto row = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       row < rows; row += std::uint64_t(gridDim.x) * blockDim.x) {
    output[row] = float64_from_order_key(input[row]);
  }
}

unsigned blocks(std::uint64_t rows) {
  auto const wanted = (rows + 255) / 256;
  return static_cast<unsigned>(wanted == 0 ? 1 : (wanted > 65535 ? 65535 : wanted));
}

cugeo_geometry_cudf_status launched() noexcept {
  return cuda_status(cudaGetLastError());
}

template <typename T>
struct Sequence final {
  T* output;
  T first;
  __device__ void operator()(std::uint64_t row) const {
    output[row] = first + static_cast<T>(row);
  }
};

template <typename T>
cugeo_geometry_cudf_status sequence(T* output, T first, std::uint64_t rows, CUstream stream) noexcept {
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cuda_status(cub::DeviceFor::Bulk(rows, Sequence<T>{output, first},
                                          reinterpret_cast<cudaStream_t>(stream)));
}

struct MicrosToMillis final {
  std::int64_t const* input;
  std::uint32_t const* mask;
  std::int32_t offset;
  bool ceil;
  std::int64_t* output;
  std::int64_t* remainder;
  __device__ void operator()(std::uint64_t row) const {
    auto const bit = static_cast<std::uint64_t>(offset) + row;
    auto const present = mask == nullptr || ((mask[bit / 32] >> (bit % 32)) & 1u) != 0;
    std::int64_t millis = 0;
    std::int64_t rest = 0;
    if (present) {
      auto const micros = input[row];
      millis = micros / 1000;
      rest = micros % 1000;
      if (rest < 0) {
        --millis;
        rest += 1000;
      }
      if (ceil && rest != 0) ++millis;
    }
    output[row] = millis;
    if (remainder != nullptr) remainder[row] = rest;
  }
};

struct BoundKeys final {
  double const* input;
  std::int64_t* output;
  bool maximum;
  __device__ void operator()(std::uint64_t row) const {
    output[row] = float64_bound_key(input[row], maximum);
  }
};

struct FromBoundKeys final {
  std::int64_t const* input;
  double* output;
  __device__ void operator()(std::uint64_t row) const {
    output[row] = float64_from_bound_key(input[row]);
  }
};

}

cugeo_geometry_cudf_status launch_micros_to_millis(std::int64_t const* input, std::uint32_t const* mask,
                                     std::int32_t offset, std::uint64_t rows, MillisFold fold,
                                     std::int64_t* output, std::int64_t* remainder,
                                     CUstream stream) noexcept {
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (input == nullptr || output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cuda_status(cub::DeviceFor::Bulk(
      rows, MicrosToMillis{input, mask, offset, fold == MillisFold::kCeil, output, remainder},
      reinterpret_cast<cudaStream_t>(stream)));
}

cugeo_geometry_cudf_status launch_sequence(std::uint64_t* output, std::uint64_t first, std::uint64_t rows,
                             CUstream stream) noexcept {
  return sequence(output, first, rows, stream);
}

cugeo_geometry_cudf_status launch_sequence(std::int32_t* output, std::int32_t first, std::uint64_t rows,
                             CUstream stream) noexcept {
  return sequence(output, first, rows, stream);
}

std::int64_t float64_total_order_key(double value) noexcept {
  return float64_order_key(value);
}

double float64_from_total_order_key(std::int64_t key) noexcept {
  return float64_from_order_key(key);
}

cugeo_geometry_cudf_status launch_float64_total_order_keys(double const* input,
                                             std::int64_t* output,
                                             std::uint64_t rows,
                                             CUstream stream) noexcept {
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (input == nullptr || output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (auto const failed = cudaPeekAtLastError(); failed != cudaSuccess) {
    return cuda_status(failed);
  }
  total_order_keys<<<blocks(rows), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      input, output, rows);
  return launched();
}

cugeo_geometry_cudf_status launch_float64_from_total_order_keys(std::int64_t const* input,
                                                  double* output,
                                                  std::uint64_t rows,
                                                  CUstream stream) noexcept {
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (input == nullptr || output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (auto const failed = cudaPeekAtLastError(); failed != cudaSuccess) {
    return cuda_status(failed);
  }
  from_total_order_keys<<<blocks(rows), 256, 0,
                          reinterpret_cast<cudaStream_t>(stream)>>>(input, output,
                                                                    rows);
  return launched();
}

cugeo_geometry_cudf_status launch_float64_bound_keys(double const* input, std::int64_t* output,
                                       std::uint64_t rows, bool maximum,
                                       CUstream stream) noexcept {
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (input == nullptr || output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cuda_status(cub::DeviceFor::Bulk(rows, BoundKeys{input, output, maximum},
                                          reinterpret_cast<cudaStream_t>(stream)));
}

cugeo_geometry_cudf_status launch_float64_from_bound_keys(std::int64_t const* input, double* output,
                                            std::uint64_t rows, CUstream stream) noexcept {
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (input == nullptr || output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cuda_status(cub::DeviceFor::Bulk(rows, FromBoundKeys{input, output},
                                          reinterpret_cast<cudaStream_t>(stream)));
}

}
