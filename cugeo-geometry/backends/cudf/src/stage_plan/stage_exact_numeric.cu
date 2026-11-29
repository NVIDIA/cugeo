// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exact numeric column operations (stage_exact_numeric.hpp): per-row
// numeric `+ - * / %` into a Decimal or NUMERIC text column, comparison and
// float8 conversion, at 38 digits and, when a value needs more, at 154
// (stage_exact_columns.cuh tiered()).

#include "stage_plan/stage_exact_numeric.hpp"

#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_exact_columns.cuh"
#include "text_offsets.hpp"

#include <cub/device/device_for.cuh>
#include <cub/device/device_scan.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cstdlib>
#include <type_traits>
#include <string>
#include <vector>

#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "CUB_DETAIL_DEBUG_ENABLE_SYNC changes asynchronous query execution semantics"
#endif

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using exact::Number;
using exact::Operand;
using exact::Status;
using exact::WideNumber;

template <typename Value>
__device__ Status apply(NumericOp op, Value const& a, Value const& b, Value& out) {
  switch (op) {
    case NumericOp::kAdd: return exact::add(a, b, false, out);
    case NumericOp::kSubtract: return exact::add(a, b, true, out);
    case NumericOp::kMultiply: return exact::multiply(a, b, out);
    case NumericOp::kDivide: return exact::divide(a, b, out);
    case NumericOp::kModulo: return exact::modulo(a, b, out);
  }
  return Status::kMalformed;
}

// Loads both operands of a row valid in both; false (no value) otherwise or
// on a raised error.
template <typename Value>
__device__ bool load_pair(Operand const& a, Operand const& b, ::cudf::size_type row,
                          unsigned long long* first, Value& x, Value& y) {
  if (!a.valid(row) || !b.valid(row)) return false;
  auto status = exact::load(a, row, x);
  if (status == Status::kOk) status = exact::load(b, row, y);
  if (status == Status::kOk) return true;
  exact::raise(first, row, status);
  return false;
}

// Decimal output: the result coefficient at the output scale.
template <typename T>
struct ToDecimal final {
  NumericOp op;
  Operand a;
  Operand b;
  int scale;
  exact::u128 bound;  // 10^precision
  T* out;
  unsigned long long* first;
  std::uint8_t* row_errors;

  __device__ void operator()(::cudf::size_type row) const {
    out[row] = 0;
    Number x{}, y{}, value{};
    if (!load_pair(a, b, row, first, x, y)) return;
    auto status = apply(op, x, y, value);
    if (status == Status::kOk && value.scale != scale) {
      exact::U256 wide{};
      exact::u128 magnitude = 0;
      if (value.scale > scale || !exact::aligned(value, scale, wide) ||
          !exact::narrow(wide, magnitude)) {
        status = Status::kOverflow;
      } else {
        value.magnitude = magnitude;
      }
    }
    if (status == Status::kOk && value.magnitude >= bound) status = Status::kOverflow;
    if (status != Status::kOk) {
      exact::raise(first, row, status, row_errors);
      return;
    }
    auto const magnitude = static_cast<T>(value.magnitude);
    out[row] = value.negative ? -magnitude : magnitude;
  }
};

// NUMERIC output, pass 1: each row's value and printed size (0 when NULL or
// raising).
template <typename Value>
struct ToNumber final {
  NumericOp op;
  Operand a;
  Operand b;
  Value* values;
  std::int64_t* sizes;
  unsigned long long* first;
  std::uint8_t* row_errors;

  __device__ void operator()(::cudf::size_type row) const {
    sizes[row] = 0;
    Value x{}, y{}, value{};
    if (!load_pair(a, b, row, first, x, y)) return;
    auto const status = apply(op, x, y, value);
    if (status != Status::kOk) {
      exact::raise(first, row, status, row_errors);
      return;
    }
    values[row] = value;
    sizes[row] = exact::text_size(value);
  }
};

template <typename Value>
struct WriteText final {
  Value const* values;
  std::int64_t const* offsets;
  char* chars;

  __device__ void operator()(::cudf::size_type row) const {
    if (offsets[row + 1] == offsets[row]) return;
    exact::write_text(values[row], chars + offsets[row]);
  }
};

template <typename Value>
struct Compare final {
  NumericCompare op;
  Operand a;
  Operand b;
  bool* out;
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type row) const {
    out[row] = false;
    Value x{}, y{};
    if (!load_pair(a, b, row, first, x, y)) return;
    auto const order = exact::compare(x, y);
    out[row] = op == NumericCompare::kEqual  ? order == 0
               : op == NumericCompare::kLess ? order < 0
                                             : order <= 0;
  }
};

// float8 conversion; `host` marks the rows left to the host (scale > 38).
template <typename Value>
struct ToFloat final {
  Operand value;
  double* out;
  bool* host;
  unsigned long long* first;
  unsigned long long* host_rows;

  __device__ void operator()(::cudf::size_type row) const {
    out[row] = 0.0;
    host[row] = false;
    if (!value.valid(row)) return;
    Value number{};
    auto const status = exact::load(value, row, number);
    if (status != Status::kOk) {
      exact::raise(first, row, status);
      return;
    }
    host[row] = !exact::to_double(number, out[row]);
    if (host[row]) atomicAdd(host_rows, 1ull);
  }
};

void require_pair(::cudf::column_view a, ::cudf::column_view b) {
  if (a.size() != b.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact numeric operand rows");
  }
}

// The NULL mask of rows valid in both operands.
std::pair<rmm::device_buffer, ::cudf::size_type> pair_mask(::cudf::column_view a,
                                                         ::cudf::column_view b,
                                                         ::cuda::stream_ref stream,
                                                         rmm::device_async_resource_ref mr) {
  return ::cudf::bitmask_and(::cudf::table_view{{a, b}}, stream, mr);
}

void set_mask(::cudf::column& column, std::pair<rmm::device_buffer, ::cudf::size_type> mask) {
  if (mask.second != 0) column.set_null_mask(std::move(mask.first), mask.second);
}

std::unique_ptr<::cudf::column> text_result(NumericOp op, Operand const& a, Operand const& b,
                                          ::cudf::size_type rows, std::uint8_t* row_errors,
                                          ::cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr) {
  return exact::tiered([&](auto tier) -> std::unique_ptr<::cudf::column> {
    using Value = decltype(tier);
    rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
    rmm::device_uvector<Value> values(static_cast<std::size_t>(rows), stream, mr);
    rmm::device_uvector<std::int64_t> offsets(static_cast<std::size_t>(rows) + 1, stream, mr);
    require_cuda(
        cub::DeviceFor::Bulk(
            rows,
            ToNumber<Value>{op, a, b, values.data(), offsets.data(), first.data(), row_errors},
            stream.get()),
        "numeric arithmetic");
    if (!exact::settle<Value>(first, stream)) return nullptr;
    return exact::numeric_text(values.data(), std::move(offsets), rows, stream, mr);
  });
}

}

template <typename Value>
std::unique_ptr<::cudf::column> exact::numeric_text(Value const* values,
                                                  rmm::device_uvector<std::int64_t> offsets,
                                                  ::cudf::size_type rows, ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr) {
  if (rows == 0) return ::cudf::make_empty_column(::cudf::type_id::STRING);
  require_cuda(cudaMemsetAsync(offsets.data() + rows, 0, sizeof(std::int64_t),
                                     stream.get()),
                      "numeric text terminal length");
  std::size_t bytes{};
  require_cuda(cub::DeviceScan::ExclusiveSum(nullptr, bytes, offsets.data(),
                                                    offsets.data(), rows + 1, stream.get()),
                      "size numeric text offsets");
  {
    rmm::device_buffer temporary{bytes, stream, mr};
    require_cuda(cub::DeviceScan::ExclusiveSum(temporary.data(), bytes, offsets.data(),
                                                      offsets.data(), rows + 1, stream.get()),
                        "numeric text offsets");
  }
  auto const total = offsets.back_element(stream);
  rmm::device_buffer chars{static_cast<std::size_t>(total), stream, mr};
  require_cuda(
      cub::DeviceFor::Bulk(
          rows, WriteText<Value>{values, offsets.data(), static_cast<char*>(chars.data())},
          stream.get()),
      "numeric text");
  return text_column(std::move(offsets), std::move(chars), stream, mr);
}

template std::unique_ptr<::cudf::column> exact::numeric_text<Number>(
    Number const*, rmm::device_uvector<std::int64_t>, ::cudf::size_type, ::cuda::stream_ref,
    rmm::device_async_resource_ref);
template std::unique_ptr<::cudf::column> exact::numeric_text<WideNumber>(
    WideNumber const*, rmm::device_uvector<std::int64_t>, ::cudf::size_type, ::cuda::stream_ref,
    rmm::device_async_resource_ref);

std::unique_ptr<::cudf::column> numeric_arithmetic(NumericOp op, ::cudf::column_view a,
                                                 ::cudf::column_view b, ::cudf::data_type output,
                                                 std::int32_t precision, std::uint8_t* row_errors,
                                                 ::cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr) {
  require_pair(a, b);
  auto const rows = a.size();
  auto const x = exact::operand(a, stream);
  auto const y = exact::operand(b, stream);
  std::unique_ptr<::cudf::column> result;
  if (output.id() == ::cudf::type_id::STRING) {
    result = rows == 0 ? ::cudf::make_empty_column(output)
                       : text_result(op, x, y, rows, row_errors, stream, mr);
  } else {
    // A Decimal result has at most 38 digits, and so do its Decimal operands.
    rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
    if (precision < 1 || precision > exact::kMaxDigits) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact numeric result precision");
    }
    result = ::cudf::make_fixed_point_column(output, rows, ::cudf::mask_state::UNALLOCATED, stream,
                                           mr);
    auto const scale = -output.scale();
    auto const bound = exact::pow10(precision);
    auto* first_error = first.data();
    auto launch = [&](auto* out) {
      using T = std::remove_pointer_t<decltype(out)>;
      if (rows == 0) return;
      require_cuda(
          cub::DeviceFor::Bulk(
              rows, ToDecimal<T>{op, x, y, scale, bound, out, first_error, row_errors},
              stream.get()),
          "numeric arithmetic");
    };
    auto view = result->mutable_view();
    switch (output.id()) {
      case ::cudf::type_id::DECIMAL32: launch(view.data<std::int32_t>()); break;
      case ::cudf::type_id::DECIMAL64: launch(view.data<std::int64_t>()); break;
      case ::cudf::type_id::DECIMAL128: launch(view.data<__int128_t>()); break;
      default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact numeric result type");
    }
    exact::raise_first(first, stream);
  }
  set_mask(*result, pair_mask(a, b, stream, mr));
  return result;
}

std::unique_ptr<::cudf::column> numeric_comparison(NumericCompare op, ::cudf::column_view a,
                                                 ::cudf::column_view b, ::cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr) {
  require_pair(a, b);
  auto const rows = a.size();
  auto result = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::BOOL8}, rows,
                                              ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (rows != 0) {
    auto const x = exact::operand(a, stream);
    auto const y = exact::operand(b, stream);
    auto* out = result->mutable_view().data<bool>();
    exact::tiered([&](auto tier) -> std::unique_ptr<bool> {
      using Value = decltype(tier);
      rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
      require_cuda(
          cub::DeviceFor::Bulk(rows, Compare<Value>{op, x, y, out, first.data()}, stream.get()),
          "numeric comparison");
      if (!exact::settle<Value>(first, stream)) return nullptr;
      return std::make_unique<bool>(true);
    });
  }
  set_mask(*result, pair_mask(a, b, stream, mr));
  return result;
}

std::unique_ptr<::cudf::column> exact_float64(::cudf::column_view text, ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr) {
  auto const rows = text.size();
  auto result = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::FLOAT64}, rows,
                                              ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (rows == 0) return result;
  auto host = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::BOOL8}, rows,
                                            ::cudf::mask_state::UNALLOCATED, stream, mr);
  // [0]: the packed first error; [1]: the rows left to the host. Read once
  // per tier.
  unsigned long long status[2]{exact::kNoError, 0};
  rmm::device_uvector<unsigned long long> device_status(2, stream, mr);
  auto const value = exact::operand(text, stream);
  auto convert = [&](auto tier) {
    using Value = decltype(tier);
    status[0] = exact::kNoError;
    status[1] = 0;
    require_cuda(cudaMemcpyAsync(device_status.data(), status, sizeof(status),
                                        cudaMemcpyHostToDevice, stream.get()),
                        "numeric to float8 status");
    require_cuda(
        cub::DeviceFor::Bulk(rows,
                             ToFloat<Value>{value, result->mutable_view().data<double>(),
                                            host->mutable_view().data<bool>(),
                                            device_status.data(), device_status.data() + 1},
                             stream.get()),
        "numeric to float8");
    require_cuda(cudaMemcpyAsync(status, device_status.data(), sizeof(status),
                                        cudaMemcpyDeviceToHost, stream.get()),
                        "numeric to float8 status");
    require_cuda(cudaStreamSynchronize(stream.get()), "numeric to float8 status");
  };
  convert(Number{});
  if (status[0] != exact::kNoError && static_cast<Status>(status[0] & 7u) == Status::kOverflow) {
    convert(WideNumber{});
  }
  exact::raise_packed(status[0]);
  if (status[1] == 0) {
    if (text.nullable() && text.null_count() != 0) {
      result->set_null_mask(::cudf::copy_bitmask(text, stream, mr), text.null_count());
    }
    return result;
  }
  if (text.type().id() != ::cudf::type_id::STRING) {
    // A Decimal's scale is at most 38, so the device converts every row.
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Decimal to float8 beyond scale 38");
  }
  // Rows whose value needs a divisor beyond 10^38: strtod on their text,
  // which is correctly rounded as PostgreSQL's numeric_float8.
  auto positions = ::cudf::sequence(rows, *::cudf::make_fixed_width_scalar<::cudf::size_type>(0, stream),
                                  stream, mr);
  auto const picked = cudf_compat::apply_retention_mask(
      ::cudf::table_view{{text, positions->view()}}, host->view(), stream, mr);
  auto const count = picked->num_rows();
  if (count != 0) {
    ::cudf::strings_column_view const strings{picked->get_column(0).view()};
    std::vector<double> values(static_cast<std::size_t>(count));
    // strtod over each row's text, its offsets read at their width.
    auto parse = [&](auto width) {
      using T = decltype(width);
      std::vector<T> offsets(values.size() + 1);
      require_cuda(cudaMemcpyAsync(offsets.data(), strings.offsets().data<T>(),
                                   offsets.size() * sizeof(T), cudaMemcpyDeviceToHost,
                                   stream.get()),
                   "read numeric text offsets");
      require_cuda(cudaStreamSynchronize(stream.get()), "read numeric text offsets");
      std::string chars(static_cast<std::size_t>(offsets.back()), '\0');
      require_cuda(cudaMemcpyAsync(chars.data(), strings.chars_begin(stream), chars.size(),
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "read numeric text");
      require_cuda(cudaStreamSynchronize(stream.get()), "read numeric text");
      for (std::size_t i = 0; i < values.size(); ++i) {
        std::string const row =
            chars.substr(static_cast<std::size_t>(offsets[i]),
                         static_cast<std::size_t>(offsets[i + 1] - offsets[i]));
        values[i] = std::strtod(row.c_str(), nullptr);
      }
    };
    switch (strings.offsets().type().id()) {
      case ::cudf::type_id::INT64: parse(std::int64_t{}); break;
      case ::cudf::type_id::INT32: parse(std::int32_t{}); break;
      default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage Numeric text offsets");
    }
    rmm::device_uvector<double> device(values.size(), stream, mr);
    require_cuda(cudaMemcpyAsync(device.data(), values.data(),
                                        values.size() * sizeof(double), cudaMemcpyHostToDevice,
                                        stream.get()),
                        "write numeric float8");
    require_cuda(cudaStreamSynchronize(stream.get()), "write numeric float8");
    ::cudf::column_view const source{::cudf::data_type{::cudf::type_id::FLOAT64}, count, device.data(),
                                   nullptr, 0};
    auto scattered = ::cudf::scatter(::cudf::table_view{{source}}, picked->get_column(1).view(),
                                   ::cudf::table_view{{result->view()}}, stream, mr);
    result = std::move(scattered->release().front());
  }
  if (text.nullable() && text.null_count() != 0) {
    result->set_null_mask(::cudf::copy_bitmask(text, stream, mr), text.null_count());
  }
  return result;
}

}
