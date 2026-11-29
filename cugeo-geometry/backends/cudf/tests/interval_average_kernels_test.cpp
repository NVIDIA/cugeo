// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Device interval AVG finalization must be bit-identical to the host
// PostgreSQL reference (finalize_interval_average + interval_total_microseconds)
// for every group, including NULL, overflow, Duration-range, and rounding-tie
// inputs, and must not observe the host floating-point rounding mode.
#include "exact_aggregate_arithmetic.hpp"
#include "grouped_spatial_average_kernels.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cassert>
#include <cfenv>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::ExactArithmeticError;
using cugeo::geometry::cudf::detail::WideInteger;

void runtime(cudaError_t status) { assert(status == cudaSuccess); }

struct Case final {
  WideInteger microseconds{};
  WideInteger days{};
  std::int64_t count{};
};

struct Expected final {
  bool valid{};
  std::int64_t value{};
  std::uint32_t error{};
};

Expected host_reference(Case const& input)
{
  auto const average = cugeo::geometry::cudf::detail::finalize_interval_average(
      input.microseconds, input.days, input.count);
  if (!average.ok()) {
    return {false, 0,
            average.error == ExactArithmeticError::kOverflow
                ? cugeo::geometry::cudf::detail::kIntervalAverageOverflow
                : cugeo::geometry::cudf::detail::kIntervalAverageInvalidCount};
  }
  if (average.is_null) return {false, 0, 0};
  auto const total =
      cugeo::geometry::cudf::detail::interval_total_microseconds(average.value);
  if (!total.ok()) {
    return {false, 0, cugeo::geometry::cudf::detail::kIntervalAverageDurationRange};
  }
  return {true, total.value, 0};
}

// Builds consistent (sum, day-sum) pairs from explicit per-row differences,
// exactly as the grouped producers accumulate them.
Case from_rows(std::vector<std::int64_t> const& rows)
{
  constexpr std::int64_t day = 86'400'000'000;
  Case output{};
  for (auto const value : rows) {
    output.microseconds += value;
    output.days += value / day;
  }
  output.count = static_cast<std::int64_t>(rows.size());
  return output;
}

}

int main()
{
  constexpr std::int64_t hour = 3'600'000'000;
  constexpr std::int64_t day = 86'400'000'000;
  auto const max64 = std::numeric_limits<std::int64_t>::max();
  auto const min64 = std::numeric_limits<std::int64_t>::min();
  std::vector<Case> cases;
  cases.push_back(from_rows({}));                       // NULL
  cases.push_back(from_rows({47 * hour, 23 * hour}));   // 35:00:00
  cases.push_back(from_rows({72'057'594'037'929'000}));  // > 2^56
  cases.push_back(from_rows({max64}));
  cases.push_back(from_rows({min64 + 1}));
  cases.push_back(from_rows({-47 * hour, 23 * hour, 1}));
  cases.push_back(from_rows({1, 2}));                   // 1.5 us tie
  cases.push_back(from_rows({1, 4}));                   // 2.5 us tie
  cases.push_back(from_rows({-1, -2}));
  cases.push_back(from_rows({day - 1, day + 1, 3}));
  cases.push_back(from_rows({5 * day + 7, 3 * day + 11, 2 * day + 13}));
  cases.push_back({0, 0, -1});                          // invalid count
  cases.push_back({0, WideInteger{3'000'000'000}, 1});  // day field overflow
  cases.push_back({WideInteger{max64} * 4, 0, 1});      // time field overflow
  // In-range interval whose collapsed total leaves Duration(us).
  cases.push_back({WideInteger{2'000'000'000} * day,
                   WideInteger{2'000'000'000}, 1});
  std::mt19937_64 generator{0x5eed1234};
  std::uniform_int_distribution<std::int64_t> duration{-400 * day, 400 * day};
  std::uniform_int_distribution<int> length{1, 64};
  for (int sample = 0; sample < 20000; ++sample) {
    std::vector<std::int64_t> rows(static_cast<std::size_t>(length(generator)));
    for (auto& value : rows) value = duration(generator);
    if (sample % 7 == 0) {
      // Short trips: exercise sub-day remainders and ties.
      for (auto& value : rows) value %= 3 * hour;
    }
    cases.push_back(from_rows(rows));
  }

  auto const rows = cases.size();
  std::vector<__int128_t> sums(rows), days(rows);
  std::vector<std::int64_t> counts(rows);
  for (std::size_t row = 0; row < rows; ++row) {
    sums[row] = cases[row].microseconds;
    days[row] = cases[row].days;
    counts[row] = cases[row].count;
  }
  runtime(cudaSetDevice(0));
  cudaStream_t stream{};
  runtime(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  void* device_sums{};
  void* device_days{};
  void* device_counts{};
  void* device_values{};
  void* device_valid{};
  void* device_errors{};
  runtime(cudaMalloc(&device_sums, rows * sizeof(__int128_t)));
  runtime(cudaMalloc(&device_days, rows * sizeof(__int128_t)));
  runtime(cudaMalloc(&device_counts, rows * sizeof(std::int64_t)));
  runtime(cudaMalloc(&device_values, rows * sizeof(std::int64_t)));
  runtime(cudaMalloc(&device_valid, rows * sizeof(bool)));
  runtime(cudaMalloc(&device_errors, sizeof(std::uint32_t)));
  runtime(cudaMemcpy(device_sums, sums.data(), rows * sizeof(__int128_t),
                     cudaMemcpyHostToDevice));
  runtime(cudaMemcpy(device_days, days.data(), rows * sizeof(__int128_t),
                     cudaMemcpyHostToDevice));
  runtime(cudaMemcpy(device_counts, counts.data(),
                     rows * sizeof(std::int64_t), cudaMemcpyHostToDevice));
  // A pageable legacy-stream copy may return before its DMA lands, and the
  // nonblocking kernel stream does not wait for it: complete the uploads.
  runtime(cudaDeviceSynchronize());

  // Run the device kernel under a hostile host rounding mode: it must not
  // observe it, and the host reference restores FE_TONEAREST internally.
  for (int const mode : {FE_TONEAREST, FE_UPWARD, FE_TOWARDZERO}) {
    // cudaMemset is asynchronous on the legacy stream; order it before the
    // nonblocking kernel stream by queuing it there instead.
    runtime(cudaMemsetAsync(device_errors, 0, sizeof(std::uint32_t), stream));
    assert(std::fesetround(mode) == 0);
    auto const status = cugeo::geometry::cudf::detail::launch_interval_average_finalize(
        static_cast<__int128_t const*>(device_sums),
        static_cast<__int128_t const*>(device_days),
        static_cast<std::int64_t const*>(device_counts), rows,
        static_cast<std::int64_t*>(device_values),
        static_cast<bool*>(device_valid),
        static_cast<std::uint32_t*>(device_errors),
        reinterpret_cast<CUstream>(stream));
    assert(status == CUGEO_GEOMETRY_CUDF_SUCCESS);
    std::vector<std::int64_t> values(rows);
    std::vector<unsigned char> valid(rows);
    std::uint32_t errors{};
    runtime(cudaMemcpyAsync(values.data(), device_values,
                            rows * sizeof(std::int64_t),
                            cudaMemcpyDeviceToHost, stream));
    runtime(cudaMemcpyAsync(valid.data(), device_valid, rows * sizeof(bool),
                            cudaMemcpyDeviceToHost, stream));
    runtime(cudaMemcpyAsync(&errors, device_errors, sizeof(errors),
                            cudaMemcpyDeviceToHost, stream));
    runtime(cudaStreamSynchronize(stream));
    std::uint32_t expected_errors{};
    for (std::size_t row = 0; row < rows; ++row) {
      auto const expected = host_reference(cases[row]);
      expected_errors |= expected.error;
      assert((valid[row] != 0) == expected.valid);
      assert(values[row] == expected.value);
    }
    assert(errors == expected_errors);
    assert(std::fegetround() == mode);
    assert(std::fesetround(FE_TONEAREST) == 0);
  }
  // Spot-check the documented PostgreSQL results.
  assert(host_reference(cases[1]).value == 35 * hour);
  assert(host_reference(cases[2]).value == 72'057'594'037'929'000);
  assert(host_reference(cases[3]).value == max64);
  assert(host_reference(cases[6]).value == 2);  // rint(1.5) ties to even
  assert(host_reference(cases[7]).value == 2);  // rint(2.5) ties to even
  assert(host_reference(cases[11]).error ==
         cugeo::geometry::cudf::detail::kIntervalAverageInvalidCount);
  assert(host_reference(cases[12]).error ==
         cugeo::geometry::cudf::detail::kIntervalAverageOverflow);
  assert(host_reference(cases[13]).error ==
         cugeo::geometry::cudf::detail::kIntervalAverageOverflow);
  assert(host_reference(cases[14]).error ==
         cugeo::geometry::cudf::detail::kIntervalAverageDurationRange);

  // Zero rows enqueue nothing; malformed spans fail closed.
  assert(cugeo::geometry::cudf::detail::launch_interval_average_finalize(
             nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
             reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(cugeo::geometry::cudf::detail::launch_interval_average_finalize(
             nullptr, nullptr, nullptr, 1, nullptr, nullptr, nullptr,
             reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

  for (auto* pointer : {device_sums, device_days, device_counts, device_values,
                        device_valid, device_errors}) {
    runtime(cudaFree(pointer));
  }
  runtime(cudaStreamDestroy(stream));
  std::puts("device interval AVG finalization is bit-identical to the host "
            "PostgreSQL reference");
  return 0;
}
