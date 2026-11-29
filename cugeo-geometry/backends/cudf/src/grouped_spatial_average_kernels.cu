// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "grouped_spatial_average_kernels.hpp"

#include "cuda_status.hpp"
#include "interval_average_core.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>

namespace cugeo::geometry::cudf::detail {
namespace {

__global__ void finalize_interval_average(
    __int128_t const* microsecond_sums, __int128_t const* whole_day_sums,
    std::int64_t const* counts, std::uint64_t rows,
    std::int64_t* microseconds, bool* valid, std::uint32_t* errors)
{
  auto const stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                  threadIdx.x;
       row < rows; row += stride) {
    auto const average = exact_core::interval_average(
        microsecond_sums[row], whole_day_sums[row], counts[row]);
    std::int64_t value{};
    bool is_valid{};
    std::uint32_t error{};
    switch (average.status) {
      case exact_core::IntervalAverageStatus::kValue:
        if (exact_core::interval_total(average.days, average.microseconds,
                                       &value)) {
          is_valid = true;
        } else {
          value = 0;
          error = kIntervalAverageDurationRange;
        }
        break;
      case exact_core::IntervalAverageStatus::kNull:
        break;
      case exact_core::IntervalAverageStatus::kInvalidCount:
        error = kIntervalAverageInvalidCount;
        break;
      case exact_core::IntervalAverageStatus::kOverflow:
        error = kIntervalAverageOverflow;
        break;
    }
    microseconds[row] = value;
    valid[row] = is_valid;
    if (error != 0) atomicOr(errors, error);
  }
}

}

cugeo_geometry_cudf_status launch_interval_average_finalize(
    __int128_t const* microsecond_sums, __int128_t const* whole_day_sums,
    std::int64_t const* counts, std::uint64_t rows,
    std::int64_t* microseconds, bool* valid, std::uint32_t* errors,
    CUstream stream) noexcept
{
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (microsecond_sums == nullptr || whole_day_sums == nullptr ||
      counts == nullptr || microseconds == nullptr || valid == nullptr ||
      errors == nullptr || stream == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  constexpr unsigned threads = 256;
  auto const wanted = rows / threads + (rows % threads == 0 ? 0 : 1);
  auto const blocks = static_cast<unsigned>(
      wanted > 65535 ? 65535 : wanted);
  // Clear a stale launch error another caller left on this thread.
  (void)cudaGetLastError();
  finalize_interval_average<<<blocks, threads, 0,
                              reinterpret_cast<cudaStream_t>(stream)>>>(
      microsecond_sums, whole_day_sums, counts, rows, microseconds, valid,
      errors);
  return cuda_status(cudaGetLastError());
}

}
