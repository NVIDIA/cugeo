// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Dates 294247-01-11 through 294276-12-31 are valid SQL timestamps but exceed
// signed 64-bit Unix-epoch microseconds: return CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED.

#include "cuda_failure.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "date_trunc_calendar.hpp"
#include "spatial_status.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>

#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage::values_internal {
namespace {

namespace calendar = cugeo::geometry::cudf::detail::date_trunc_calendar;

// PostgreSQL's ranges in days since 1970-01-01: a date runs from
// 4714-11-24 BC to 5874897-12-31, a timestamp to 294276-12-31. A timestamp
// here is a signed 64-bit microsecond count from 1970, whose last whole day
// is 294247-01-10, so the dates after it that PostgreSQL still converts are
// calendar::kPastMicroseconds.
constexpr std::int64_t kMinimumDate = calendar::kPostgresMinimumUnixDay;
constexpr std::int64_t kMaximumDate = 2145042905;
constexpr std::int64_t kMaximumTimestampDate = 106751991;
constexpr std::int64_t kMicrosecondsPerDay = calendar::kMicrosecondsPerDay;

enum class CalendarOp : std::uint8_t { kToTimestamp, kAddDays, kSubtractDays, kSubtractDate };

struct CalendarRow final {
  CalendarOp op;
  std::int32_t const* left;
  ::cudf::bitmask_type const* left_mask;
  ::cudf::size_type left_offset;
  std::int32_t const* right;
  ::cudf::bitmask_type const* right_mask;
  ::cudf::size_type right_offset;
  void* output;
  std::uint32_t* faults;
  // Row-error mode (Env::row_errors): a row outside PostgreSQL's range sets
  // its byte instead of its fault.
  std::uint8_t* row_errors;

  __device__ void operator()(::cudf::size_type row) const {
    // Null rows keep a deterministic payload for downstream kernels; their
    // operand payload is never read (it may be uninitialized).
    auto const present = [](::cudf::bitmask_type const* mask, ::cudf::size_type bit) {
      return mask == nullptr || ::cudf::bit_is_set(mask, bit);
    };
    auto const valid = present(left_mask, left_offset + row) &&
                       (right == nullptr || present(right_mask, right_offset + row));
    std::int64_t result = 0;
    std::uint32_t fault = calendar::kTimestampFits;
    if (valid) {
      auto const days = static_cast<std::int64_t>(left[row]);
      switch (op) {
        case CalendarOp::kToTimestamp:
          if (days < kMinimumDate || days >= calendar::kPostgresEndUnixDay) {
            fault = calendar::kOutsidePostgres;
          } else if (days > kMaximumTimestampDate) {
            fault = calendar::kPastMicroseconds;
          }
          result = days * kMicrosecondsPerDay;
          break;
        case CalendarOp::kAddDays:
        case CalendarOp::kSubtractDays: {
          auto const offset = static_cast<std::int64_t>(right[row]);
          result = op == CalendarOp::kAddDays ? days + offset : days - offset;
          if (result < kMinimumDate || result > kMaximumDate) fault = calendar::kOutsidePostgres;
          break;
        }
        case CalendarOp::kSubtractDate:
          result = days - static_cast<std::int64_t>(right[row]);
          if (result < INT32_MIN || result > INT32_MAX) fault = calendar::kOutsidePostgres;
          break;
      }
    }
    if (fault != calendar::kTimestampFits) {
      if (fault == calendar::kOutsidePostgres && row_errors != nullptr) {
        row_errors[row] = 1;
      } else {
        atomicOr(faults, fault);
      }
      result = 0;
    }
    if (op == CalendarOp::kToTimestamp) {
      static_cast<std::int64_t*>(output)[row] = result;
    } else {
      static_cast<std::int32_t*>(output)[row] = static_cast<std::int32_t>(result);
    }
  }
};

}

Column calendar(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  CalendarOp op{};
  ::cudf::type_id output_type{};
  char const* error = "date out of range";
  cugeo_geometry_cudf_status error_status = CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE;
  switch (expression.call) {
    case Call::kToTimestamp:
      op = CalendarOp::kToTimestamp;
      output_type = ::cudf::type_id::TIMESTAMP_MICROSECONDS;
      error = "date out of range for timestamp";
      break;
    case Call::kAddDays:
      op = CalendarOp::kAddDays;
      output_type = ::cudf::type_id::TIMESTAMP_DAYS;
      break;
    case Call::kSubtractDays:
      op = CalendarOp::kSubtractDays;
      output_type = ::cudf::type_id::TIMESTAMP_DAYS;
      break;
    case Call::kSubtractDate:
      op = CalendarOp::kSubtractDate;
      output_type = ::cudf::type_id::INT32;
      error = "integer out of range";
      error_status = CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE;
      break;
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "calendar call");
  }
  auto const rows = relation.rows;
  std::vector<Column> values;
  std::vector<std::shared_ptr<::cudf::column>> keep(arguments.size());
  std::vector<::cudf::column_view> views;
  for (std::size_t i = 0; i < arguments.size(); ++i) {
    values.push_back(evaluate(env, arguments[i], relation));
    views.push_back(as_column(env, values.back(), rows, keep[i]));
    if (::cudf::size_of(views.back().type()) != sizeof(std::int32_t)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "calendar operand width");
    }
  }
  auto output = ::cudf::make_fixed_width_column(::cudf::data_type{output_type}, rows,
                                              ::cudf::mask_state::UNALLOCATED, env.stream,
                                              env.mr);
  auto const nullable = std::any_of(views.begin(), views.end(),
                                    [](auto const& view) { return view.nullable(); });
  if (nullable) {
    auto [mask, nulls] = ::cudf::bitmask_and(::cudf::table_view{views}, env.stream, env.mr);
    output->set_null_mask(std::move(mask), nulls);
  }
  if (rows == 0) return value_column(std::move(output));
  rmm::device_buffer faults{sizeof(std::uint32_t), env.stream, env.mr};
  require_cuda(cudaMemsetAsync(faults.data(), 0, faults.size(), env.stream.get()),
               "initialize calendar faults");
  auto const& left = views[0];
  auto const* right = views.size() > 1 ? &views[1] : nullptr;
  CalendarRow const functor{
      op,
      left.head<std::int32_t>() + left.offset(),
      left.nullable() ? left.null_mask() : nullptr,
      left.offset(),
      right != nullptr ? right->head<std::int32_t>() + right->offset() : nullptr,
      right != nullptr && right->nullable() ? right->null_mask() : nullptr,
      right != nullptr ? right->offset() : 0,
      output->mutable_view().head<void>(),
      static_cast<std::uint32_t*>(faults.data()),
      env.row_errors};
  thrust::for_each(thrust::cuda::par_nosync.on(env.stream.get()),
                   thrust::make_counting_iterator(::cudf::size_type{0}),
                   thrust::make_counting_iterator(rows), functor);
  std::uint32_t faulted{};
  require_cuda(cudaMemcpyAsync(&faulted, faults.data(), sizeof(faulted),
                               cudaMemcpyDeviceToHost, env.stream.get()),
               "read calendar faults");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "complete calendar arithmetic");
  raise_timestamp_faults(faulted, error, error_status);
  return value_column(std::move(output));
}

}
