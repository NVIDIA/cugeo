// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "date_trunc_kernels.hpp"
#include "cuda_status.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>

namespace cugeo::geometry::cudf::detail {
namespace {

__device__ bool valid(std::uint8_t const* mask, std::uint64_t row) {
  return mask == nullptr ||
         (mask[row / 8] & (std::uint8_t{1} << (row % 8))) != 0;
}

template <DateTruncUnit Unit>
__global__ void date_trunc_kernel(std::int64_t const* input,
                                  std::uint8_t const* validity,
                                  std::uint64_t rows, bool milliseconds,
                                  std::int64_t* output,
                                  std::uint32_t* faults,
                                  std::uint8_t* row_errors) {
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row >= rows) return;
  output[row] = 0;
  if (!valid(validity, row)) return;
  std::int64_t truncated{};
  auto const fault =
      date_trunc_calendar::truncate<Unit>(input[row], milliseconds, &truncated);
  if (fault != date_trunc_calendar::kTimestampFits) {
    if (fault == date_trunc_calendar::kOutsidePostgres && row_errors != nullptr) {
      row_errors[row] = 1;
    } else {
      atomicOr(faults, fault);
    }
    return;
  }
  output[row] = truncated;
}

template <DateTruncUnit Unit>
void enqueue(unsigned blocks, unsigned threads, cudaStream_t stream,
             std::int64_t const* input, std::uint8_t const* validity,
             std::uint64_t rows, bool milliseconds, std::int64_t* output,
             std::uint32_t* faults, std::uint8_t* row_errors) {
  date_trunc_kernel<Unit><<<blocks, threads, 0, stream>>>(
      input, validity, rows, milliseconds, output, faults, row_errors);
}

}

cugeo_geometry_cudf_status launch_date_trunc(DateTruncOperation operation,
                               std::int64_t const* input,
                               std::uint8_t const* input_validity,
                               std::uint64_t rows, std::int64_t* output,
                               std::uint32_t* faults, std::uint8_t* row_errors,
                               CUstream stream) noexcept {
  if (!valid_date_trunc_operation(operation) ||
      (operation.nullable == 0 && input_validity != nullptr)) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (input == nullptr || output == nullptr || faults == nullptr ||
      stream == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  constexpr unsigned threads = 256;
  auto const blocks = rows / threads + (rows % threads == 0 ? 0 : 1);
  if (blocks > std::numeric_limits<unsigned>::max()) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  (void)cudaGetLastError();
  auto const grid = static_cast<unsigned>(blocks);
  auto const cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  auto const milliseconds =
      operation.input_time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
  switch (operation.unit) {
#define CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(unit)                                        \
  case DateTruncUnit::unit:                                                \
    enqueue<DateTruncUnit::unit>(grid, threads, cuda_stream, input,        \
                                 input_validity, rows, milliseconds,       \
                                 output, faults, row_errors);            \
    break;
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kMicroseconds)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kMilliseconds)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kSecond)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kMinute)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kHour)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kDay)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kWeek)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kMonth)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kQuarter)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kYear)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kDecade)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kCentury)
    CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE(kMillennium)
#undef CUGEO_GEOMETRY_CUDF_DATE_TRUNC_CASE
  }
  return cuda_status(cudaGetLastError());
}

}
