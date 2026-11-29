// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_numeric_keys.hpp"

#include "cuda_failure.hpp"
#include "stage_plan/stage_exact_columns.cuh"
#include "text_offsets.hpp"

#include <cub/device/device_for.cuh>
#include <cub/device/device_scan.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <optional>

#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "CUB_DETAIL_DEBUG_ENABLE_SYNC changes asynchronous query execution semantics"
#endif

namespace cugeo::geometry::cudf::detail::stage {
namespace {

struct RowKey final {
  exact::Operand value;
  std::int32_t* high;
  __int128_t* low;
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type row) const {
    high[row] = 0;
    low[row] = 0;
    if (!value.valid(row)) return;
    exact::Number number{};
    auto const status = value.load(row, number);
    if (status != exact::Status::kOk) {
      exact::raise(first, row, status);
      return;
    }
    auto const key = exact::key(number);
    high[row] = key.high;
    low[row] = key.low;
  }
};

// The wide tier's keys, pass 1: the leading key columns, each row's value
// and its tail's size (0 when NULL).
struct WideKey final {
  exact::Operand value;
  std::int32_t* high;
  __int128_t* low;
  exact::WideNumber* values;
  std::int64_t* sizes;
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type row) const {
    high[row] = 0;
    low[row] = 0;
    sizes[row] = 0;
    if (!value.valid(row)) return;
    exact::WideNumber number{};
    auto const status = exact::load(value, row, number);
    if (status != exact::Status::kOk) {
      exact::raise(first, row, status);
      return;
    }
    char digits[exact::kWideDigits + 1];
    int length = 0, start = 0, end = 0;
    auto const key = exact::key(number, digits, length, start, end);
    high[row] = key.high;
    low[row] = key.low;
    values[row] = number;
    sizes[row] = exact::tail_size(number, start, end);
  }
};

// Pass 2: each valid row's tail.
struct WideTail final {
  exact::Operand value;
  exact::WideNumber const* values;
  std::int64_t const* offsets;
  char* chars;

  __device__ void operator()(::cudf::size_type row) const {
    if (!value.valid(row)) return;
    char digits[exact::kWideDigits + 1];
    int length = 0, start = 0, end = 0;
    (void)exact::key(values[row], digits, length, start, end);
    exact::write_tail(values[row], digits, start, end, chars + offsets[row]);
  }
};

// The wide tier's tail column from pass 1's values and sizes.
std::unique_ptr<::cudf::column> tails(exact::Operand const& value,
                                    rmm::device_uvector<exact::WideNumber> const& values,
                                    rmm::device_uvector<std::int64_t> offsets,
                                    ::cudf::size_type rows, ::cuda::stream_ref stream,
                                    rmm::device_async_resource_ref mr) {
  require_cuda(cudaMemsetAsync(offsets.data() + rows, 0, sizeof(std::int64_t), stream.get()),
               "Numeric sort key terminal length");
  std::size_t bytes{};
  require_cuda(cub::DeviceScan::ExclusiveSum(nullptr, bytes, offsets.data(),
                                                    offsets.data(), rows + 1, stream.get()),
                      "size Numeric sort key tails");
  {
    rmm::device_buffer temporary{bytes, stream, mr};
    require_cuda(cub::DeviceScan::ExclusiveSum(temporary.data(), bytes, offsets.data(),
                                                      offsets.data(), rows + 1, stream.get()),
                        "Numeric sort key tail offsets");
  }
  auto const total = offsets.back_element(stream);
  rmm::device_buffer chars{static_cast<std::size_t>(total), stream, mr};
  require_cuda(
      cub::DeviceFor::Bulk(rows,
                           WideTail{value, values.data(), offsets.data(),
                                    static_cast<char*>(chars.data())},
                           stream.get()),
      "Numeric sort key tails");
  return text_column(std::move(offsets), std::move(chars), stream, mr);
}

// The key columns of an exact numeric column (Decimal or NUMERIC text): the
// narrow form unless `wide` or a value needs more than 38 digits.
std::vector<std::unique_ptr<::cudf::column>> exact_keys(::cudf::column_view value_view, bool wide,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr) {
  auto const rows = value_view.size();
  std::vector<std::unique_ptr<::cudf::column>> keys;
  keys.push_back(::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, rows,
                                               ::cudf::mask_state::UNALLOCATED, stream, mr));
  keys.push_back(::cudf::make_fixed_point_column(::cudf::data_type{::cudf::type_id::DECIMAL128, 0},
                                               rows, ::cudf::mask_state::UNALLOCATED, stream, mr));
  if (rows == 0) {
    if (wide) keys.push_back(::cudf::make_empty_column(::cudf::type_id::STRING));
    return keys;
  }
  auto const value = exact::operand(value_view, stream);
  auto* high = keys[0]->mutable_view().data<std::int32_t>();
  auto* low = keys[1]->mutable_view().data<__int128_t>();
  if (!wide) {
    rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
    require_cuda(
        cub::DeviceFor::Bulk(rows, RowKey{value, high, low, first.data()}, stream.get()),
        "Numeric sort keys");
    wide = !exact::settle<exact::Number>(first, stream);
  }
  if (wide) {
    // Every row's key at the wide tier, with the digits after the leading
    // 38 as a third column.
    rmm::device_scalar<unsigned long long> wide_first{exact::kNoError, stream, mr};
    rmm::device_uvector<exact::WideNumber> values(static_cast<std::size_t>(rows), stream, mr);
    rmm::device_uvector<std::int64_t> offsets(static_cast<std::size_t>(rows) + 1, stream, mr);
    require_cuda(
        cub::DeviceFor::Bulk(rows,
                             WideKey{value, high, low, values.data(), offsets.data(),
                                     wide_first.data()},
                             stream.get()),
        "Numeric sort keys");
    exact::raise_first(wide_first, stream);
    keys.push_back(tails(value, values, std::move(offsets), rows, stream, mr));
  }
  if (value_view.nullable() && value_view.null_count() != 0) {
    for (auto& key : keys) {
      key->set_null_mask(::cudf::copy_bitmask(value_view, stream, mr), value_view.null_count());
    }
  }
  return keys;
}

}

std::vector<std::unique_ptr<::cudf::column>> numeric_order_keys(
    ::cudf::column_view text, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (text.type().id() != ::cudf::type_id::STRING) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage Numeric value is not text");
  }
  return exact_keys(text, false, stream, mr);
}

std::vector<std::unique_ptr<::cudf::column>> numeric_equality_keys(
    ::cudf::column_view value, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  return exact_keys(value, true, stream, mr);
}

}
