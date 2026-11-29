// SPDX-FileCopyrightText: Portions Copyright (c) 1996-2025, PostgreSQL Global Development Group
// SPDX-FileCopyrightText: Portions Copyright (c) 1994, Regents of the University of California
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND PostgreSQL
// iso_week and iso_year are adapted from PostgreSQL's date2isoweek and
// date2isoyear, and the decade, century and millennium fields from
// timestamp_part_common, in timestamp.c; see cugeo-geometry/NOTICE.


#include "stage_plan/stage_extract_field.hpp"
#include "cuda_failure.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "date_trunc_calendar.hpp"
#include "text_offsets.hpp"

#include <cub/device/device_for.cuh>
#include <cub/device/device_scan.cuh>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/convert/convert_fixed_point.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage::values_internal {
namespace {

namespace calendar = cugeo::geometry::cudf::detail::date_trunc_calendar;

constexpr std::int64_t kMicrosPerDay = calendar::kMicrosecondsPerDay;
constexpr std::int64_t kMicrosPerHour = 3'600'000'000LL;
constexpr std::int64_t kMicrosPerMinute = 60'000'000LL;
constexpr std::int64_t kUnixEpochJulianDay = 2'440'588;

// Unix day of (year, month, day).
__device__ std::int64_t date(std::int64_t year, std::int64_t month, std::int64_t day) {
  return calendar::days_from_civil(year, month) + day - 1;
}

// PostgreSQL j2day over Unix days: 0 = Sunday.
__device__ std::int64_t weekday(std::int64_t unix_day) {
  return calendar::floor_modulo(unix_day + 4, 7);
}

// PostgreSQL date2isoweek.
__device__ std::int64_t iso_week(std::int64_t year, std::int64_t month, std::int64_t day) {
  auto const dayn = date(year, month, day);
  auto day4 = date(year, 1, 4);
  auto day0 = weekday(day4 - 1);
  if (dayn < day4 - day0) {
    day4 = date(year - 1, 1, 4);
    day0 = weekday(day4 - 1);
  }
  auto result = (dayn - (day4 - day0)) / 7 + 1;
  if (result >= 52) {
    day4 = date(year + 1, 1, 4);
    day0 = weekday(day4 - 1);
    if (dayn >= day4 - day0) result = (dayn - (day4 - day0)) / 7 + 1;
  }
  return result;
}

// PostgreSQL date2isoyear.
__device__ std::int64_t iso_year(std::int64_t year, std::int64_t month, std::int64_t day) {
  auto const dayn = date(year, month, day);
  auto day4 = date(year, 1, 4);
  auto day0 = weekday(day4 - 1);
  if (dayn < day4 - day0) {
    day4 = date(year - 1, 1, 4);
    day0 = weekday(day4 - 1);
    --year;
  }
  auto const result = (dayn - (day4 - day0)) / 7 + 1;
  if (result >= 52) {
    day4 = date(year + 1, 1, 4);
    day0 = weekday(day4 - 1);
    if (dayn >= day4 - day0) ++year;
  }
  return year;
}

struct Fields final {
  std::int64_t unscaled;  // extract: the NUMERIC value times 10^scale
  double value;           // date_part
};

__device__ Fields field_of(ExtractField field, std::int64_t micros) {
  auto const unix_day = calendar::floor_divide(micros, kMicrosPerDay);
  auto const time = micros - unix_day * kMicrosPerDay;
  auto const civil = calendar::civil_from_days(unix_day);
  auto const year = civil.year;
  auto const month = civil.month;
  auto const day = unix_day - calendar::days_from_civil(year, month) + 1;
  auto const second_micros = time % kMicrosPerMinute;  // seconds and fraction, in µs
  auto const seconds = second_micros / 1'000'000;
  auto const fraction = second_micros % 1'000'000;
  std::int64_t integer{};
  switch (field) {
    case ExtractField::kMicrosecond:
      return {second_micros, static_cast<double>(second_micros)};
    case ExtractField::kMillisecond:
      return {second_micros, __dadd_rn(__dmul_rn(static_cast<double>(seconds), 1000.0),
                                       __ddiv_rn(static_cast<double>(fraction), 1000.0))};
    case ExtractField::kSecond:
      return {second_micros, __dadd_rn(static_cast<double>(seconds),
                                       __ddiv_rn(static_cast<double>(fraction), 1000000.0))};
    case ExtractField::kEpoch:
      return {micros, __ddiv_rn(static_cast<double>(micros), 1000000.0)};
    case ExtractField::kJulian: {
      auto const whole_seconds = time / 1'000'000;
      auto const seconds_of_day =
          __dadd_rn(static_cast<double>(whole_seconds),
                    __ddiv_rn(static_cast<double>(time - whole_seconds * 1'000'000), 1000000.0));
      return {0, __dadd_rn(static_cast<double>(unix_day + kUnixEpochJulianDay),
                           __ddiv_rn(seconds_of_day, 86400.0))};
    }
    case ExtractField::kMinute:
      integer = time / kMicrosPerMinute % 60;
      break;
    case ExtractField::kHour:
      integer = time / kMicrosPerHour;
      break;
    case ExtractField::kDay:
      integer = day;
      break;
    case ExtractField::kDow:
      integer = weekday(unix_day);
      break;
    case ExtractField::kIsoDow:
      integer = weekday(unix_day);
      if (integer == 0) integer = 7;
      break;
    case ExtractField::kDoy:
      integer = unix_day - date(year, 1, 1) + 1;
      break;
    case ExtractField::kWeek:
      integer = iso_week(year, month, day);
      break;
    case ExtractField::kIsoYear:
      integer = iso_year(year, month, day);
      if (integer <= 0) integer -= 1;  // BC years
      break;
    case ExtractField::kMonth:
      integer = month;
      break;
    case ExtractField::kQuarter:
      integer = (month - 1) / 3 + 1;
      break;
    case ExtractField::kYear:
      integer = year > 0 ? year : year - 1;
      break;
    case ExtractField::kDecade:
      integer = year >= 0 ? year / 10 : -((8 - (year - 1)) / 10);
      break;
    case ExtractField::kCentury:
      integer = year > 0 ? (year + 99) / 100 : -((99 - (year - 1)) / 100);
      break;
    case ExtractField::kMillennium:
      integer = year > 0 ? (year + 999) / 1000 : -((999 - (year - 1)) / 1000);
      break;
  }
  return {integer, static_cast<double>(integer)};
}

// The microsecond instant of `tick`; a millisecond tick beyond the
// microsecond range records its fault in `faults` and reads as 0. In
// row-error mode (`row_errors`) a tick outside PostgreSQL's range sets the
// row's byte instead.
__device__ void microseconds_of(std::int64_t tick, bool milliseconds, std::int64_t& micros,
                                std::uint32_t* faults, std::uint8_t* row_errors,
                                std::int64_t row) {
  if (!milliseconds) {
    micros = tick;
    return;
  }
  constexpr std::int64_t limit = calendar::kInt64Max / 1000;
  constexpr std::int64_t postgres_end =
      calendar::kPostgresEndUnixDay * calendar::kMillisecondsPerDay;
  if (tick > limit || tick < -limit) {
    auto const fault = tick > limit && tick < postgres_end ? calendar::kPastMicroseconds
                                                          : calendar::kOutsidePostgres;
    if (fault == calendar::kOutsidePostgres && row_errors != nullptr) {
      row_errors[row] = 1;
    } else {
      atomicOr(faults, fault);
    }
    micros = 0;
    return;
  }
  micros = tick * 1000;
}

// One thread per row. Millisecond ticks beyond the microsecond range record
// their calendar::TimestampFault in `faults`. A NULL row (its bit clear in
// `mask` at `mask_offset + row`; no mask: none) has a zero payload, and its
// ticks, which may be unwritten, are not read.
__global__ void extract_rows(ExtractField field, std::int64_t const* ticks,
                             ::cudf::bitmask_type const* mask, ::cudf::size_type mask_offset,
                             bool milliseconds, ::cudf::size_type rows, std::int64_t* unscaled,
                             double* values, std::uint32_t* faults, std::uint8_t* row_errors) {
  for (auto row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
       row += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    auto const bit = static_cast<::cudf::size_type>(mask_offset + row);
    if (mask != nullptr && !::cudf::bit_is_set(mask, bit)) {
      if (unscaled != nullptr) unscaled[row] = 0;
      if (values != nullptr) values[row] = 0.0;
      continue;
    }
    std::int64_t micros{};
    microseconds_of(ticks[row], milliseconds, micros, faults, row_errors, row);
    auto const result = field_of(field, micros);
    if (unscaled != nullptr) unscaled[row] = result.unscaled;
    if (values != nullptr) values[row] = result.value;
  }
}

__device__ __int128_t pow10_128(int exponent) {
  __int128_t result = 1;
  for (int i = 0; i < exponent; ++i) result *= 10;
  return result;
}

// The display scale PostgreSQL's numeric_div (select_div_scale) gives
// `time` / 86400000000: sixteen significant digits from the quotient's
// leading base-10000 digit, at least the operands' scale 0.
__device__ int julian_display_scale(std::int64_t time) {
  int weight = 0;
  auto first = time;
  while (first >= 10'000) {
    first /= 10'000;
    ++weight;
  }
  constexpr int kDividendWeight = 2;     // 86400000000 = [864][0000][0000]
  constexpr int kDividendFirst = 864;
  auto quotient_weight = weight - kDividendWeight;
  if (first <= kDividendFirst) --quotient_weight;
  return max(16 - quotient_weight * 4, 0);
}

// The text of the julian NUMERIC of `micros` at its display scale: its
// length, and its characters written to `out` unless `out` is null. The
// value is the Julian day number plus numeric_div's rounded quotient,
// scaled to that display scale, with at least one digit before the point.
__device__ std::int64_t julian_text(std::int64_t micros, char* out) {
  constexpr std::int64_t kDay = kMicrosPerDay;
  auto const unix_day = calendar::floor_divide(micros, kDay);
  auto const time = micros - unix_day * kDay;
  auto const scale = julian_display_scale(time);
  auto const numerator = static_cast<__int128_t>(time) * pow10_128(scale);
  auto const fraction = (2 * numerator + kDay) / (2 * static_cast<__int128_t>(kDay));
  auto const value =
      static_cast<__int128_t>(unix_day + kUnixEpochJulianDay) * pow10_128(scale) + fraction;
  auto magnitude = value < 0 ? -value : value;
  int digits = 1;
  for (auto rest = magnitude / 10; rest != 0; rest /= 10) ++digits;
  digits = max(digits, scale + 1);
  auto const sign = value < 0 ? 1 : 0;
  auto const length = sign + digits + (scale > 0 ? 1 : 0);
  if (out != nullptr) {
    if (sign != 0) out[0] = '-';
    auto* cursor = out + length;
    for (int digit = 0; digit < digits; ++digit) {
      if (digit == scale && scale > 0) *--cursor = '.';
      *--cursor = static_cast<char>('0' + static_cast<int>(magnitude % 10));
      magnitude /= 10;
    }
  }
  return length;
}

// The julian text length of each row (0 for a NULL row, whose ticks are not
// read). Millisecond ticks beyond the microsecond range record their fault.
struct JulianLengths final {
  std::int64_t const* ticks;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type mask_offset;
  bool milliseconds;
  std::int64_t* lengths;
  std::uint32_t* faults;
  std::uint8_t* row_errors;
  __device__ void operator()(::cudf::size_type row) const {
    lengths[row] = 0;
    if (mask != nullptr && !::cudf::bit_is_set(mask, mask_offset + row)) return;
    std::int64_t micros{};
    microseconds_of(ticks[row], milliseconds, micros, faults, row_errors, row);
    lengths[row] = julian_text(micros, nullptr);
  }
};

// Each present row's julian text at its offset.
struct JulianChars final {
  std::int64_t const* ticks;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type mask_offset;
  bool milliseconds;
  std::int64_t const* offsets;
  char* chars;
  std::uint32_t* faults;
  std::uint8_t* row_errors;
  __device__ void operator()(::cudf::size_type row) const {
    if (mask != nullptr && !::cudf::bit_is_set(mask, mask_offset + row)) return;
    std::int64_t micros{};
    microseconds_of(ticks[row], milliseconds, micros, faults, row_errors, row);
    julian_text(micros, chars + offsets[row]);
  }
};

// EXTRACT(julian): NUMERIC text written once at each row's display scale.
std::unique_ptr<::cudf::column> julian_column(::cudf::column_view timestamps,
                                            std::uint8_t* row_errors, ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr) {
  auto const rows = timestamps.size();
  if (rows == 0) return ::cudf::make_empty_column(::cudf::type_id::STRING);
  auto const milliseconds = timestamps.type().id() == ::cudf::type_id::TIMESTAMP_MILLISECONDS;
  auto const* mask = timestamps.nullable() ? timestamps.null_mask() : nullptr;
  auto const* ticks = timestamps.data<std::int64_t>();
  rmm::device_buffer faults{sizeof(std::uint32_t), stream, mr};
  require_cuda(cudaMemsetAsync(faults.data(), 0, sizeof(std::uint32_t), stream.get()),
               "initialize julian faults");
  auto* const fault_bits = static_cast<std::uint32_t*>(faults.data());
  rmm::device_uvector<std::int64_t> offsets(static_cast<std::size_t>(rows) + 1, stream, mr);
  require_cuda(cub::DeviceFor::Bulk(rows,
                                    JulianLengths{ticks, mask, timestamps.offset(), milliseconds,
                                                  offsets.data(), fault_bits, row_errors},
                                    stream.get()),
               "julian text lengths");
  require_cuda(cudaMemsetAsync(offsets.data() + rows, 0, sizeof(std::int64_t), stream.get()),
               "julian text terminal length");
  std::size_t bytes{};
  require_cuda(cub::DeviceScan::ExclusiveSum(nullptr, bytes, offsets.data(), offsets.data(),
                                             rows + 1, stream.get()),
               "size julian text offsets");
  {
    rmm::device_buffer temporary{bytes, stream, mr};
    require_cuda(cub::DeviceScan::ExclusiveSum(temporary.data(), bytes, offsets.data(),
                                               offsets.data(), rows + 1, stream.get()),
                 "julian text offsets");
  }
  std::uint32_t faulted{};
  require_cuda(cudaMemcpyAsync(&faulted, faults.data(), sizeof(faulted),
                               cudaMemcpyDeviceToHost, stream.get()),
               "julian faults read");
  require_cuda(cudaStreamSynchronize(stream.get()), "julian lengths complete");
  raise_timestamp_faults(faulted, "timestamp out of range");
  auto const total = offsets.back_element(stream);
  rmm::device_buffer chars{static_cast<std::size_t>(total), stream, mr};
  require_cuda(cub::DeviceFor::Bulk(rows,
                                    JulianChars{ticks, mask, timestamps.offset(), milliseconds,
                                                offsets.data(), static_cast<char*>(chars.data()),
                                                fault_bits, row_errors},
                                    stream.get()),
               "julian text");
  auto column = text_column(std::move(offsets), std::move(chars), stream, mr);
  if (timestamps.nullable()) {
    column->set_null_mask(::cudf::copy_bitmask(timestamps, stream, mr), timestamps.null_count());
  }
  return column;
}

}

std::unique_ptr<::cudf::column> extract_column(ExtractField field, bool numeric,
                                             ::cudf::column_view timestamps,
                                             std::uint8_t* row_errors, ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr) {
  auto const rows = timestamps.size();
  auto const milliseconds = timestamps.type().id() == ::cudf::type_id::TIMESTAMP_MILLISECONDS;
  if (numeric && field == ExtractField::kJulian) {
    return julian_column(timestamps, row_errors, stream, mr);
  }
  auto const scale = extract_scale(field);
  auto const storage =
      numeric ? (scale == 0 ? ::cudf::data_type{::cudf::type_id::INT64}
                            : ::cudf::data_type{::cudf::type_id::DECIMAL64, ::numeric::scale_type{-scale}})
              : ::cudf::data_type{::cudf::type_id::FLOAT64};
  auto out = ::cudf::make_fixed_width_column(storage, rows, ::cudf::mask_state::UNALLOCATED,
                                           stream, mr);
  rmm::device_buffer faults{sizeof(std::uint32_t), stream, mr};
  require_cuda(cudaMemsetAsync(faults.data(), 0, sizeof(std::uint32_t), stream.get()),
               "initialize extract faults");
  if (rows > 0) {
    constexpr int kThreads = 256;
    auto const blocks = static_cast<int>(
        std::min<std::int64_t>((std::int64_t{rows} + kThreads - 1) / kThreads, 65535));
    auto* target = out->mutable_view().head<void>();
    auto const* null_mask = timestamps.nullable() ? timestamps.null_mask() : nullptr;
    extract_rows<<<blocks, kThreads, 0, stream.get()>>>(
        field, timestamps.data<std::int64_t>(), null_mask, timestamps.offset(), milliseconds,
        rows, numeric ? static_cast<std::int64_t*>(target) : nullptr,
        numeric ? nullptr : static_cast<double*>(target),
        static_cast<std::uint32_t*>(faults.data()), row_errors);
    require_cuda(cudaGetLastError(), "extract launch");
  }
  std::uint32_t faulted{};
  require_cuda(cudaMemcpyAsync(&faulted, faults.data(), sizeof(faulted),
                               cudaMemcpyDeviceToHost, stream.get()),
               "extract faults read");
  require_cuda(cudaStreamSynchronize(stream.get()), "extract complete");
  raise_timestamp_faults(faulted, "timestamp out of range");
  if (timestamps.nullable()) {
    out->set_null_mask(::cudf::copy_bitmask(timestamps, stream, mr),
                       timestamps.null_count());
  }
  if (!numeric) return out;
  // NUMERIC text at the field's display scale.
  return scale == 0 ? ::cudf::strings::from_integers(out->view(), stream, mr)
                    : ::cudf::strings::from_fixed_point(out->view(), stream, mr);
}

Column extract(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  // StagePlan admitted the field literal's canonical name.
  auto const field = extract_field(
      env.plan.operation(env.plan.expressions()[arguments[0]].op_index).semantic_name);
  if (!field) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "validated extract field");
  auto const numeric = expression.call == Call::kExtract;
  auto const value = evaluate(env, arguments[1], relation);
  if (value.kind == Column::Kind::kScalar) {
    return scalar_row_errors(env, relation.rows, physical_type(expression.type), [&] {
      auto const one = ::cudf::make_column_from_scalar(*value.scalar, 1, env.stream, env.mr);
      auto const converted =
          extract_column(*field, numeric, one->view(), nullptr, env.stream, env.mr);
      return scalar_column(::cudf::get_element(converted->view(), 0, env.stream, env.mr));
    });
  }
  std::shared_ptr<::cudf::column> keep;
  auto const source = as_column(env, value, relation.rows, keep);
  return value_column(
      extract_column(*field, numeric, source, env.row_errors, env.stream, env.mr));
}

}
