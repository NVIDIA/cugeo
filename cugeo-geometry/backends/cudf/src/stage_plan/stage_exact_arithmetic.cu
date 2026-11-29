// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Device kernels of stage_exact_arithmetic.hpp: int4/int8 `+ - * / %`.

#include "stage_plan/stage_exact_arithmetic.hpp"

#include "cuda_failure.hpp"
#include "stage_plan/stage_exact_columns.cuh"

#include <cub/device/device_for.cuh>
#include <cuda/numeric>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

__device__ bool row_valid(::cudf::bitmask_type const* valid, ::cudf::size_type row) {
  return valid == nullptr || ((valid[row / 32] >> (row % 32)) & 1u) != 0;
}

template <typename T>
struct IntegerArithmetic final {
  T const* a;
  T const* b;
  ::cudf::bitmask_type const* valid;
  IntegerOp op;
  T* out;
  unsigned long long* first_error;
  std::uint8_t* row_errors;

  __device__ void operator()(::cudf::size_type row) const {
    out[row] = 0;
    if (!row_valid(valid, row)) return;
    auto const x = a[row];
    auto const y = b[row];
    ::cuda::overflow_result<T> result{};
    switch (op) {
      case IntegerOp::kAdd: result = ::cuda::add_overflow(x, y); break;
      case IntegerOp::kSubtract: result = ::cuda::sub_overflow(x, y); break;
      case IntegerOp::kMultiply: result = ::cuda::mul_overflow(x, y); break;
      case IntegerOp::kDivide:
      case IntegerOp::kModulo: {
        if (y == 0) {
          exact::raise(first_error, row, exact::Status::kDivisionByZero, row_errors);
          return;
        }
        // MIN / -1 overflows; MIN % -1 is 0 (and is undefined in C++).
        if (y == -1) {
          result = op == IntegerOp::kModulo ? ::cuda::overflow_result<T>{0, false}
                                            : ::cuda::sub_overflow(T{0}, x);
          break;
        }
        // C++ integer division truncates toward zero and the remainder takes
        // the dividend's sign, as PostgreSQL's int4div/int8div and
        // int4mod/int8mod.
        result.value = op == IntegerOp::kModulo ? x % y : x / y;
        break;
      }
    }
    if (result.overflow) {
      exact::raise(first_error, row, exact::Status::kOutOfRange, row_errors);
      return;
    }
    out[row] = result.value;
  }
};

template <typename T>
void run(T const* a, T const* b, ::cudf::bitmask_type const* valid, ::cudf::size_type rows,
         IntegerOp op, T* out, std::uint8_t* row_errors, char const* out_of_range,
         ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (rows == 0) return;
  rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
  require_cuda(
      cub::DeviceFor::Bulk(
          rows, IntegerArithmetic<T>{a, b, valid, op, out, first.data(), row_errors},
          stream.get()),
      "integer arithmetic");
  exact::raise_first(first, stream, out_of_range);
}

}

void integer_arithmetic(std::int32_t const* a, std::int32_t const* b,
                        ::cudf::bitmask_type const* valid, ::cudf::size_type rows, IntegerOp op,
                        std::int32_t* out, std::uint8_t* row_errors, ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) {
  run(a, b, valid, rows, op, out, row_errors, "integer out of range", stream, mr);
}

void integer_arithmetic(std::int64_t const* a, std::int64_t const* b,
                        ::cudf::bitmask_type const* valid, ::cudf::size_type rows, IntegerOp op,
                        std::int64_t* out, std::uint8_t* row_errors, ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) {
  run(a, b, valid, rows, op, out, row_errors, "bigint out of range", stream, mr);
}

}
