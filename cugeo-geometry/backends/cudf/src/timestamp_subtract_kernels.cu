// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "timestamp_subtract_kernels.hpp"
#include "cuda_status.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>

namespace cugeo::geometry::cudf::detail {
namespace {

__device__ bool valid(std::uint8_t const* mask, std::uint64_t bit)
{
  return mask == nullptr || (mask[bit / 8] & (std::uint8_t{1} << (bit % 8))) != 0;
}

__global__ void subtract_to_microseconds(
    std::int64_t const* end, std::int64_t end_scale, std::int64_t const* start,
    std::int64_t start_scale, std::uint8_t const* end_validity,
    std::uint64_t end_validity_offset, std::uint8_t const* start_validity,
    std::uint64_t start_validity_offset, std::uint64_t rows,
    std::int64_t* output, std::uint32_t* overflow, std::uint8_t* row_errors)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row >= rows) return;
  // Null payload bytes remain observable to downstream gather/groupby kernels
  // even though validity excludes them. Keep them deterministic and fully
  // initialized for sanitizer-clean composition.
  output[row] = 0;
  if (!valid(end_validity, end_validity_offset + row) ||
      !valid(start_validity, start_validity_offset + row)) {
    return;
  }
  // Each operand is at most 2^63 in magnitude and scales by at most 1000,
  // so the exact difference needs fewer than 75 bits.
  auto const difference =
      static_cast<__int128_t>(end[row]) * end_scale -
      static_cast<__int128_t>(start[row]) * start_scale;
  if (difference < INT64_MIN || difference > INT64_MAX) {
    if (row_errors != nullptr) {
      row_errors[row] = 1;
    } else {
      atomicExch(overflow, 1U);
    }
    return;
  }
  output[row] = static_cast<std::int64_t>(difference);
}

}

cugeo_geometry_cudf_status launch_timestamp_subtract_to_microseconds(
    std::int64_t const* end, std::int64_t end_microseconds_per_unit,
    std::int64_t const* start, std::int64_t start_microseconds_per_unit,
    std::uint8_t const* end_validity, std::uint64_t end_validity_offset,
    std::uint8_t const* start_validity, std::uint64_t start_validity_offset,
    std::uint64_t rows, std::int64_t* output, std::uint32_t* overflow,
    std::uint8_t* row_errors, CUstream stream) noexcept
{
  auto const unit = [](std::int64_t scale) {
    return scale == 1 || scale == 1000;
  };
  if (!unit(end_microseconds_per_unit) || !unit(start_microseconds_per_unit)) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (end == nullptr || start == nullptr || output == nullptr ||
      overflow == nullptr || stream == nullptr ||
      (end_validity == nullptr && end_validity_offset != 0) ||
      (start_validity == nullptr && start_validity_offset != 0) ||
      end_validity_offset > std::numeric_limits<std::uint64_t>::max() - rows ||
      start_validity_offset >
          std::numeric_limits<std::uint64_t>::max() - rows) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  constexpr unsigned threads = 256;
  auto const blocks = rows / threads + (rows % threads == 0 ? 0 : 1);
  if (blocks > std::numeric_limits<unsigned>::max()) return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  // Clear a stale launch error another caller left on this thread.
  (void)cudaGetLastError();
  subtract_to_microseconds<<<static_cast<unsigned>(blocks), threads, 0,
                             reinterpret_cast<cudaStream_t>(stream)>>>(
      end, end_microseconds_per_unit, start, start_microseconds_per_unit,
      end_validity, end_validity_offset, start_validity,
      start_validity_offset, rows, output, overflow, row_errors);
  return cuda_status(cudaGetLastError());
}

cugeo_geometry_cudf_status launch_timestamp_subtract_milliseconds(
    std::int64_t const* end, std::int64_t const* start,
    std::uint8_t const* end_validity, std::uint64_t end_validity_offset,
    std::uint8_t const* start_validity, std::uint64_t start_validity_offset,
    std::uint64_t rows, std::int64_t* output, std::uint32_t* overflow,
    CUstream stream) noexcept
{
  return launch_timestamp_subtract_to_microseconds(
      end, 1000, start, 1000, end_validity, end_validity_offset,
      start_validity, start_validity_offset, rows, output, overflow, nullptr,
      stream);
}

}
