// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "date_trunc_kernels.hpp"
#include "fixtures/date_trunc_oracle/date_trunc_oracle.inc"

#include <cuda_runtime_api.h>

#include <cassert>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::DateTruncOperation;
using cugeo::geometry::cudf::detail::DateTruncUnit;
using cugeo::geometry::cudf::detail::date_trunc_unit_from_name;
using cugeo::geometry::cudf::detail::launch_date_trunc;

void check(cudaError_t status) { assert(status == cudaSuccess); }

struct Launch final {
  std::vector<std::int64_t> output;
  std::uint32_t overflow{};
};

// Runs one launch; `validity` is a packed LSB-first mask or empty for none.
Launch run(DateTruncOperation operation, std::vector<std::int64_t> const& input,
           std::vector<std::uint8_t> const& validity) {
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  auto const bytes = input.size() * sizeof(std::int64_t);
  std::int64_t* device_input{};
  std::int64_t* device_output{};
  std::uint8_t* device_validity{};
  std::uint32_t* device_overflow{};
  check(cudaMalloc(reinterpret_cast<void**>(&device_input), bytes));
  check(cudaMalloc(reinterpret_cast<void**>(&device_output), bytes));
  check(cudaMalloc(reinterpret_cast<void**>(&device_overflow),
                   sizeof(std::uint32_t)));
  if (!validity.empty()) {
    check(cudaMalloc(reinterpret_cast<void**>(&device_validity),
                     validity.size()));
    check(cudaMemcpyAsync(device_validity, validity.data(), validity.size(),
                          cudaMemcpyHostToDevice, stream));
  }
  check(cudaMemcpyAsync(device_input, input.data(), bytes,
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemsetAsync(device_output, 0xa5, bytes, stream));
  check(cudaMemsetAsync(device_overflow, 0, sizeof(std::uint32_t), stream));
  assert(launch_date_trunc(operation, device_input, device_validity,
                           input.size(), device_output, device_overflow,
                           nullptr, reinterpret_cast<CUstream>(stream)) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  Launch result{std::vector<std::int64_t>(input.size()), 0};
  check(cudaMemcpyAsync(result.output.data(), device_output, bytes,
                        cudaMemcpyDeviceToHost, stream));
  check(cudaMemcpyAsync(&result.overflow, device_overflow,
                        sizeof(result.overflow), cudaMemcpyDeviceToHost,
                        stream));
  check(cudaStreamSynchronize(stream));
  check(cudaFree(device_validity));
  check(cudaFree(device_overflow));
  check(cudaFree(device_output));
  check(cudaFree(device_input));
  check(cudaStreamDestroy(stream));
  return result;
}

// Every oracle row of one input unit, every unit, with every seventh row NULL
// (NULL rows must read as zero and never raise overflow). Rows PostgreSQL
// rejects for a unit are launched on their own and must raise overflow.
void every_unit_matches_postgresql(bool milliseconds) {
  std::vector<date_trunc_oracle::Row const*> rows;
  for (auto const& row : date_trunc_oracle::kRows) {
    if (row.milliseconds == milliseconds) rows.push_back(&row);
  }
  assert(rows.size() > 50);
  std::size_t rejected = 0;
  for (std::size_t unit = 0; unit < date_trunc_oracle::kUnits; ++unit) {
    auto const parsed =
        date_trunc_unit_from_name(date_trunc_oracle::kUnitNames[unit]);
    assert(parsed.has_value());
    auto const time_unit = milliseconds
                               ? std::uint32_t{CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND}
                               : std::uint32_t{CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND};
    std::vector<date_trunc_oracle::Row const*> accepted;
    for (auto const* row : rows) {
      auto const refused = row->timestamp[unit].sqlstate != nullptr;
      assert(refused == (row->timestamptz_utc[unit].sqlstate != nullptr));
      if (!refused) {
        accepted.push_back(row);
        continue;
      }
      ++rejected;
      auto const alone = run({*parsed, time_unit, 0}, {row->input}, {});
      assert(alone.overflow == 1);
      // A NULL row with the same payload does not raise.
      auto const masked = run({*parsed, time_unit, 1}, {row->input}, {0});
      assert(masked.overflow == 0 && masked.output[0] == 0);
    }
    std::vector<std::int64_t> input;
    std::vector<std::uint8_t> validity((accepted.size() + 7) / 8, 0);
    for (std::size_t index = 0; index < accepted.size(); ++index) {
      input.push_back(accepted[index]->input);
      if (index % 7 != 3) {
        validity[index / 8] |= std::uint8_t(1u << (index % 8));
      }
    }
    for (auto const& mask : {validity, std::vector<std::uint8_t>{}}) {
      auto const nullable = !mask.empty();
      auto const launched =
          run({*parsed, time_unit, nullable ? 1u : 0u}, input, mask);
      assert(launched.overflow == 0);
      for (std::size_t index = 0; index < accepted.size(); ++index) {
        if (nullable && index % 7 == 3) {
          assert(launched.output[index] == 0);
          continue;
        }
        assert(launched.output[index] ==
               accepted[index]->timestamp[unit].microseconds);
        assert(launched.output[index] ==
               accepted[index]->timestamptz_utc[unit].microseconds);
      }
    }
  }
  assert(rejected >= 10);
}

// 294250-06-01 12:00 is a PostgreSQL timestamp past signed 64-bit Unix
// microseconds (PostgreSQL 18.6: date_trunc('year', ...) is
// 294250-01-01 00:00:00 and date_trunc('millennium', ...) 294001-01-01).
// 294300-06-01 is past PostgreSQL's range. One launch records both faults.
void milliseconds_past_microseconds_record_their_fault() {
  namespace calendar = cugeo::geometry::cudf::detail::date_trunc_calendar;
  constexpr std::int64_t gap = 9'223'479'028'800'000;
  constexpr std::int64_t beyond = 9'225'056'822'400'000;
  auto launched =
      run({DateTruncUnit::kYear, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND, 0}, {gap}, {});
  assert(launched.overflow == calendar::kPastMicroseconds);
  launched = run({DateTruncUnit::kMillennium, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND, 0},
                 {gap}, {});
  assert(launched.overflow == 0 &&
         launched.output[0] == 106'662'133LL * 86'400'000'000LL);
  launched =
      run({DateTruncUnit::kYear, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND, 0}, {beyond}, {});
  assert(launched.overflow == calendar::kOutsidePostgres);
  launched = run({DateTruncUnit::kYear, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND, 0},
                 {gap, 0, beyond}, {});
  assert(launched.overflow ==
         (calendar::kPastMicroseconds | calendar::kOutsidePostgres));
}

void valid_overflow_is_signaled_and_contract_fails_closed() {
  constexpr auto minimum = std::numeric_limits<std::int64_t>::min();
  // A NULL row holding an overflowing payload does not raise.
  auto launched = run({DateTruncUnit::kYear, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 1},
                      {0, minimum}, {0b01});
  assert(launched.overflow == 0);
  assert(launched.output[0] == 0 && launched.output[1] == 0);
  for (auto const unit : {DateTruncUnit::kSecond, DateTruncUnit::kWeek,
                          DateTruncUnit::kMonth, DateTruncUnit::kCentury}) {
    launched = run({unit, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 0}, {minimum}, {});
    assert(launched.overflow == 1);
  }
  launched = run({DateTruncUnit::kMicroseconds, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND, 0},
                 {std::numeric_limits<std::int64_t>::max() / 1000 + 1}, {});
  assert(launched.overflow == cugeo::geometry::cudf::detail::date_trunc_calendar::kPastMicroseconds);
  // PostgreSQL's minimum, 4714-11-24 00:00:00 BC: day keeps it, one
  // microsecond earlier or its month start is out of range.
  constexpr std::int64_t postgres_minimum = -2'440'588LL * 86'400'000'000LL;
  launched = run({DateTruncUnit::kDay, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 0},
                 {postgres_minimum}, {});
  assert(launched.overflow == 0 && launched.output[0] == postgres_minimum);
  launched = run({DateTruncUnit::kMicroseconds, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 0},
                 {postgres_minimum - 1}, {});
  assert(launched.overflow == 1);
  launched = run({DateTruncUnit::kMonth, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 0},
                 {postgres_minimum}, {});
  assert(launched.overflow == 1);

  auto const fake_stream = reinterpret_cast<CUstream>(std::uintptr_t{0x10});
  auto const* fake_input =
      reinterpret_cast<std::int64_t const*>(std::uintptr_t{0x30});
  auto* fake_output = reinterpret_cast<std::int64_t*>(std::uintptr_t{0x40});
  auto* fake_overflow = reinterpret_cast<std::uint32_t*>(std::uintptr_t{0x50});
  assert(launch_date_trunc({DateTruncUnit{}, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 0},
                           fake_input, nullptr, 1, fake_output, fake_overflow,
                           nullptr, fake_stream) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(launch_date_trunc({DateTruncUnit::kMonth, 0, 0}, fake_input, nullptr,
                           1, fake_output, fake_overflow, nullptr,
                           fake_stream) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  auto const* fake_mask =
      reinterpret_cast<std::uint8_t const*>(std::uintptr_t{0x20});
  assert(launch_date_trunc(
             {DateTruncUnit::kMonth, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 0},
             fake_input, fake_mask, 1, fake_output, fake_overflow, nullptr,
             fake_stream) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(launch_date_trunc(
             {DateTruncUnit::kMonth, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, 0},
             nullptr, nullptr, 0, nullptr, nullptr, nullptr,
             nullptr) == CUGEO_GEOMETRY_CUDF_SUCCESS);
}

}

int main() {
  check(cudaSetDevice(0));
  every_unit_matches_postgresql(false);
  every_unit_matches_postgresql(true);
  valid_overflow_is_signaled_and_contract_fails_closed();
  milliseconds_past_microseconds_record_their_fault();
  return 0;
}
