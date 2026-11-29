// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "result_geoarrow_repeat.hpp"

#include <algorithm>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr unsigned kThreads = 256;

unsigned blocks_for(std::uint64_t count)
{
  return static_cast<unsigned>(std::min<std::uint64_t>((count + kThreads - 1) / kThreads, 65535));
}

__global__ void repeat_offsets_kernel(std::int64_t const* input, std::uint64_t n,
                                      std::int64_t child, std::uint64_t rows, std::int64_t* output)
{
  auto const total = rows * n;
  for (std::uint64_t j = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j <= total; j += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    output[j] = j == total ? static_cast<std::int64_t>(rows) * child
                           : static_cast<std::int64_t>(j / n) * child + input[j % n];
  }
}

__global__ void repeat_ordinates_kernel(double const* input, std::uint64_t n, std::uint64_t total,
                                        double* output)
{
  for (std::uint64_t j = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < total; j += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    output[j] = input[j % n];
  }
}

}

cudaError_t repeat_geoarrow_offsets(std::int64_t const* input, std::uint64_t n, std::int64_t child,
                                    std::uint64_t rows, std::int64_t* output, cudaStream_t stream)
{
  auto const entries = rows * n + 1;
  repeat_offsets_kernel<<<blocks_for(entries), kThreads, 0, stream>>>(input, n, child, rows,
                                                                      output);
  return cudaGetLastError();
}

cudaError_t repeat_geoarrow_ordinates(double const* input, std::uint64_t n, std::uint64_t rows,
                                      double* output, cudaStream_t stream)
{
  auto const total = rows * n;
  if (total == 0) return cudaSuccess;
  repeat_ordinates_kernel<<<blocks_for(total), kThreads, 0, stream>>>(input, n, total, output);
  return cudaGetLastError();
}

}
