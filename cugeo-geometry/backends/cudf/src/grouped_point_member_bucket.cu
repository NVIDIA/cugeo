// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "grouped_point_member_bucket.hpp"
#include "cuda_status.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cugeo::geometry::cudf::detail {
namespace {

__global__ void member_bucket_keys(std::int32_t const* labels,
                                   std::uint64_t rows,
                                   std::uint32_t bucket_bits,
                                   std::uint16_t* keys,
                                   std::int32_t* positions)
{
  auto const stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                  threadIdx.x;
       row < rows; row += stride) {
    keys[row] = static_cast<std::uint16_t>(
        grouped_point_member_bucket(labels[row], bucket_bits));
    positions[row] = static_cast<std::int32_t>(row);
  }
}

__global__ void member_bucket_offsets(std::uint16_t const* sorted,
                                      std::uint64_t rows,
                                      std::uint32_t buckets,
                                      std::uint64_t* offsets)
{
  auto const bucket = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (bucket > buckets) return;
  auto low = std::uint64_t{};
  auto high = rows;
  while (low < high) {
    auto const middle = low + (high - low) / 2;
    if (sorted[middle] < bucket) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  offsets[bucket] = low;
}

constexpr std::uint64_t kScratchAlignment = 256;

std::uint64_t aligned(std::uint64_t bytes)
{
  return (bytes + kScratchAlignment - 1) / kScratchAlignment *
         kScratchAlignment;
}

// Radix passes cover at least one bit, even for a single bucket.
int sort_bits(std::uint32_t bucket_bits)
{
  return std::max<int>(1, static_cast<int>(bucket_bits));
}

unsigned grid_for(std::uint64_t rows, unsigned threads)
{
  constexpr std::uint64_t maximum_blocks = 65'535;
  return static_cast<unsigned>(std::max<std::uint64_t>(
      1, std::min<std::uint64_t>(maximum_blocks,
                                 (rows + threads - 1) / threads)));
}

}

cugeo_geometry_cudf_status query_grouped_point_member_bucket_scratch(
    std::uint64_t rows, std::uint32_t bucket_bits,
    std::uint64_t* bytes) noexcept
{
  if (bytes == nullptr || bucket_bits > 16 ||
      rows > static_cast<std::uint64_t>(
                 std::numeric_limits<std::int32_t>::max())) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  std::size_t sort_bytes{};
  if (auto const failed = cub::DeviceRadixSort::SortPairs(
          nullptr, sort_bytes, static_cast<std::uint16_t const*>(nullptr),
          static_cast<std::uint16_t*>(nullptr), static_cast<std::int32_t const*>(nullptr),
          static_cast<std::int32_t*>(nullptr), static_cast<std::int64_t>(rows), 0,
          sort_bits(bucket_bits));
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  *bytes = 2 * aligned(rows * sizeof(std::uint16_t)) +
           aligned(rows * sizeof(std::int32_t)) + aligned(sort_bytes);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status launch_grouped_point_member_bucket_order(
    std::int32_t const* labels, std::uint64_t rows, std::uint32_t bucket_bits,
    void* scratch, std::uint64_t scratch_bytes, std::int32_t* order,
    std::uint64_t* bucket_offsets, CUstream stream) noexcept
{
  std::uint64_t required{};
  auto const sized =
      query_grouped_point_member_bucket_scratch(rows, bucket_bits, &required);
  if (sized != CUGEO_GEOMETRY_CUDF_SUCCESS) return sized;
  auto const buckets = std::uint32_t{1} << bucket_bits;
  if (stream == nullptr || bucket_offsets == nullptr ||
      scratch_bytes < required ||
      (rows != 0 && (labels == nullptr || order == nullptr ||
                     scratch == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  auto const cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  constexpr unsigned threads = 256;
  (void)cudaGetLastError();
  if (rows != 0) {
    auto* base = static_cast<std::uint8_t*>(scratch);
    auto* keys = reinterpret_cast<std::uint16_t*>(base);
    base += aligned(rows * sizeof(std::uint16_t));
    auto* sorted = reinterpret_cast<std::uint16_t*>(base);
    base += aligned(rows * sizeof(std::uint16_t));
    auto* positions = reinterpret_cast<std::int32_t*>(base);
    base += aligned(rows * sizeof(std::int32_t));
    auto sort_bytes = static_cast<std::size_t>(
        scratch_bytes - static_cast<std::uint64_t>(
                            base - static_cast<std::uint8_t*>(scratch)));
    member_bucket_keys<<<grid_for(rows, threads), threads, 0, cuda_stream>>>(
        labels, rows, bucket_bits, keys, positions);
    if (auto const failed = cudaGetLastError(); failed != cudaSuccess) return cuda_status(failed);
    if (auto const failed = cub::DeviceRadixSort::SortPairs(base, sort_bytes, keys, sorted,
                                                            positions, order,
                                                            static_cast<std::int64_t>(rows), 0,
                                                            sort_bits(bucket_bits), cuda_stream);
        failed != cudaSuccess) {
      return cuda_status(failed);
    }
    member_bucket_offsets<<<grid_for(std::uint64_t{buckets} + 1, threads),
                            threads, 0, cuda_stream>>>(sorted, rows, buckets,
                                                       bucket_offsets);
  } else if (auto const failed = cudaMemsetAsync(
                 bucket_offsets, 0, (std::uint64_t{buckets} + 1) * sizeof(std::uint64_t),
                 cuda_stream);
             failed != cudaSuccess) {
    return cuda_status(failed);
  }
  return cuda_status(cudaGetLastError());
}

}
