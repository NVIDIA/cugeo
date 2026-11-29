// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "timestamp_subtract_kernels.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <utility>

namespace {

void check(cudaError_t status) { assert(status == cudaSuccess); }

void null_rows_do_not_overflow_and_valid_rows_scale_exactly()
{
  constexpr std::array<std::int64_t, 3> end{
      1, std::numeric_limits<std::int64_t>::max(), 5};
  constexpr std::array<std::int64_t, 3> start{0, -1, 2};
  constexpr std::uint8_t end_validity = 0b00000101;
  constexpr std::uint8_t start_validity = 0b00000111;
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::int64_t* device_end{};
  std::int64_t* device_start{};
  std::int64_t* device_output{};
  std::uint8_t* device_end_validity{};
  std::uint8_t* device_start_validity{};
  std::uint32_t* device_overflow{};
  check(cudaMalloc(reinterpret_cast<void**>(&device_end), sizeof(end)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_start), sizeof(start)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_output), sizeof(end)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_end_validity), 1));
  check(cudaMalloc(reinterpret_cast<void**>(&device_start_validity), 1));
  check(cudaMalloc(reinterpret_cast<void**>(&device_overflow),
                   sizeof(std::uint32_t)));
  check(cudaMemcpyAsync(device_end, end.data(), sizeof(end),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(device_start, start.data(), sizeof(start),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(device_end_validity, &end_validity, 1,
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(device_start_validity, &start_validity, 1,
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemsetAsync(device_output, 0xa5, sizeof(end), stream));
  check(cudaMemsetAsync(device_overflow, 0, sizeof(std::uint32_t), stream));
  assert(cugeo::geometry::cudf::detail::launch_timestamp_subtract_milliseconds(
             device_end, device_start, device_end_validity, 0,
             device_start_validity, 0,
             end.size(), device_output, device_overflow,
             reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  std::array<std::int64_t, 3> output{};
  std::uint32_t overflow{};
  check(cudaMemcpyAsync(output.data(), device_output, sizeof(output),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaMemcpyAsync(&overflow, device_overflow, sizeof(overflow),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  assert((output == std::array<std::int64_t, 3>{1000, 0, 3000}));
  assert(overflow == 0);

  check(cudaMemsetAsync(device_overflow, 0, sizeof(std::uint32_t), stream));
  assert(cugeo::geometry::cudf::detail::launch_timestamp_subtract_milliseconds(
             device_end, device_start, nullptr, 0, nullptr, 0, end.size(),
             device_output, device_overflow,
             reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  check(cudaMemcpyAsync(&overflow, device_overflow, sizeof(overflow),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  assert(overflow == 1);

  constexpr auto maximum_scaled =
      std::numeric_limits<std::int64_t>::max() / 1000;
  constexpr std::array<std::int64_t, 2> scale_boundary{
      maximum_scaled, maximum_scaled + 1};
  constexpr std::array<std::int64_t, 2> zeros{0, 0};
  check(cudaMemcpyAsync(device_end, scale_boundary.data(),
                        sizeof(scale_boundary), cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(device_start, zeros.data(), sizeof(zeros),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemsetAsync(device_output, 0xa5, sizeof(scale_boundary), stream));
  check(cudaMemsetAsync(device_overflow, 0, sizeof(std::uint32_t), stream));
  assert(cugeo::geometry::cudf::detail::launch_timestamp_subtract_milliseconds(
             device_end, device_start, nullptr, 0, nullptr, 0,
             scale_boundary.size(), device_output, device_overflow,
             reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  check(cudaMemcpyAsync(output.data(), device_output, sizeof(scale_boundary),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaMemcpyAsync(&overflow, device_overflow, sizeof(overflow),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  assert(output[0] == maximum_scaled * 1000);
  assert(output[1] == 0);
  assert(overflow == 1);
  check(cudaFree(device_overflow));
  check(cudaFree(device_start_validity));
  check(cudaFree(device_end_validity));
  check(cudaFree(device_output));
  check(cudaFree(device_start));
  check(cudaFree(device_end));
  check(cudaStreamDestroy(stream));
}

// A sliced cudf column addresses its data through data<T>() (head + offset)
// but keeps the unshifted null_mask(); logical row r is mask bit offset + r.
// Parent end rows 2 and 4 and parent start row 13 are NULL, so slice rows 1
// and 3 are NULL. An offset-ignoring read would instead null slice row 2 and
// subtract the wrong parent rows.
void sliced_inputs_honor_data_and_mask_offsets()
{
  constexpr std::uint64_t end_offset = 3;
  constexpr std::uint64_t start_offset = 10;
  constexpr std::uint64_t rows = 5;
  std::array<std::int64_t, 8> end_parent{};
  std::array<std::int64_t, 16> start_parent{};
  for (std::size_t row = 0; row < end_parent.size(); ++row) {
    end_parent[row] = static_cast<std::int64_t>(100 + row);
  }
  for (std::size_t row = 0; row < start_parent.size(); ++row) {
    start_parent[row] = static_cast<std::int64_t>(row);
  }
  std::array<std::uint8_t, 1> const end_mask{
      static_cast<std::uint8_t>(0xff & ~(1U << 4) & ~(1U << 2))};
  std::array<std::uint8_t, 2> const start_mask{
      0xff, static_cast<std::uint8_t>(0xff & ~(1U << (13 - 8)))};
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::int64_t* device_end{};
  std::int64_t* device_start{};
  std::int64_t* device_output{};
  std::uint8_t* device_end_mask{};
  std::uint8_t* device_start_mask{};
  std::uint32_t* device_overflow{};
  check(cudaMalloc(reinterpret_cast<void**>(&device_end), sizeof(end_parent)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_start),
                   sizeof(start_parent)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_output),
                   rows * sizeof(std::int64_t)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_end_mask),
                   sizeof(end_mask)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_start_mask),
                   sizeof(start_mask)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_overflow),
                   sizeof(std::uint32_t)));
  check(cudaMemcpyAsync(device_end, end_parent.data(), sizeof(end_parent),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(device_start, start_parent.data(),
                        sizeof(start_parent), cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(device_end_mask, end_mask.data(), sizeof(end_mask),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(device_start_mask, start_mask.data(),
                        sizeof(start_mask), cudaMemcpyHostToDevice, stream));
  check(cudaMemsetAsync(device_output, 0xa5, rows * sizeof(std::int64_t),
                        stream));
  check(cudaMemsetAsync(device_overflow, 0, sizeof(std::uint32_t), stream));
  assert(cugeo::geometry::cudf::detail::launch_timestamp_subtract_milliseconds(
             device_end + end_offset, device_start + start_offset,
             device_end_mask, end_offset, device_start_mask, start_offset,
             rows, device_output, device_overflow,
             reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  std::array<std::int64_t, rows> output{};
  std::uint32_t overflow{};
  check(cudaMemcpyAsync(output.data(), device_output, sizeof(output),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaMemcpyAsync(&overflow, device_overflow, sizeof(overflow),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  // Slice row r: (100 + 3 + r) - (10 + r) = 93 ms; rows 1 and 3 are NULL.
  assert((output ==
          std::array<std::int64_t, rows>{93'000, 0, 93'000, 0, 93'000}));
  assert(overflow == 0);

  // A stale launch error from another caller is cleared before enqueue: the
  // request succeeds, writes its output, and leaves no error pending.
  check(cudaMemsetAsync(device_output, 0xa5, rows * sizeof(std::int64_t),
                        stream));
  check(cudaStreamSynchronize(stream));
  assert(cudaSetDevice(-1) == cudaErrorInvalidDevice);
  assert(cugeo::geometry::cudf::detail::launch_timestamp_subtract_milliseconds(
             device_end + end_offset, device_start + start_offset,
             device_end_mask, end_offset, device_start_mask, start_offset,
             rows, device_output, device_overflow,
             reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(cudaPeekAtLastError() == cudaSuccess);
  check(cudaMemcpyAsync(output.data(), device_output, sizeof(output),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  assert((output ==
          std::array<std::int64_t, rows>{93'000, 0, 93'000, 0, 93'000}));

  // A mask offset without a mask is a contract error.
  assert(cugeo::geometry::cudf::detail::launch_timestamp_subtract_milliseconds(
             device_end, device_start, nullptr, 1, nullptr, 0, rows,
             device_output, device_overflow,
             reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  check(cudaFree(device_overflow));
  check(cudaFree(device_start_mask));
  check(cudaFree(device_end_mask));
  check(cudaFree(device_output));
  check(cudaFree(device_start));
  check(cudaFree(device_end));
  check(cudaStreamDestroy(stream));
}

}

// Timestamp(us) operands are already microseconds; mixed units scale each
// operand before subtracting; a unit other than ms or us is rejected.
void microsecond_and_mixed_units_are_exact()
{
  constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
  constexpr std::array<std::int64_t, 3> end{1'500'000, maximum, 7};
  constexpr std::array<std::int64_t, 3> start{500'000, -1, 2};
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::int64_t* device_end{};
  std::int64_t* device_start{};
  std::int64_t* device_output{};
  std::uint32_t* device_overflow{};
  check(cudaMalloc(reinterpret_cast<void**>(&device_end), sizeof(end)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_start), sizeof(start)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_output), sizeof(end)));
  check(cudaMalloc(reinterpret_cast<void**>(&device_overflow),
                   sizeof(std::uint32_t)));
  check(cudaMemcpyAsync(device_end, end.data(), sizeof(end),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(device_start, start.data(), sizeof(start),
                        cudaMemcpyHostToDevice, stream));
  auto run = [&](std::int64_t end_scale, std::int64_t start_scale,
                 std::uint64_t rows) {
    check(cudaMemsetAsync(device_output, 0xa5, sizeof(end), stream));
    check(cudaMemsetAsync(device_overflow, 0, sizeof(std::uint32_t), stream));
    assert(cugeo::geometry::cudf::detail::launch_timestamp_subtract_to_microseconds(
               device_end, end_scale, device_start, start_scale, nullptr, 0,
               nullptr, 0, rows, device_output, device_overflow, nullptr,
               reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    std::array<std::int64_t, 3> output{};
    std::uint32_t overflow{};
    check(cudaMemcpyAsync(output.data(), device_output, sizeof(output),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(&overflow, device_overflow, sizeof(overflow),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return std::pair{output, overflow};
  };
  // us - us: exact; the int64 maximum minus -1 overflows.
  auto [micro, micro_overflow] = run(1, 1, 3);
  assert(micro[0] == 1'000'000 && micro[1] == 0 && micro[2] == 5);
  assert(micro_overflow == 1);
  // ms end - us start, first row only: 1'500'000 ms - 500'000 us.
  auto [mixed, mixed_overflow] = run(1000, 1, 1);
  assert(mixed[0] == 1'500'000'000 - 500'000);
  assert(mixed_overflow == 0);
  assert(cugeo::geometry::cudf::detail::launch_timestamp_subtract_to_microseconds(
             device_end, 1'000'000, device_start, 1, nullptr, 0, nullptr, 0,
             3, device_output, device_overflow, nullptr,
             reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  check(cudaFree(device_overflow));
  check(cudaFree(device_output));
  check(cudaFree(device_start));
  check(cudaFree(device_end));
  check(cudaStreamDestroy(stream));
}

int main()
{
  check(cudaSetDevice(0));
  microsecond_and_mixed_units_are_exact();
  null_rows_do_not_overflow_and_valid_rows_scale_exactly();
  sliced_inputs_honor_data_and_mask_offsets();
  return 0;
}
