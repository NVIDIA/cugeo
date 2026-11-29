// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "ordered_limit.hpp"
#include "streaming_ordered_limit.hpp"
#include "streaming_ordered_limit_kernels.hpp"
#include "support/expect_status.hpp"
#include "validity_aware_views.hpp"

#include <cub/version.cuh>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace cugeo::geometry::cudf::detail;

namespace {

using cugeo::geometry::cudf::test::expect_status;

void driver(CUresult status) { assert(status == CUDA_SUCCESS); }
void runtime(cudaError_t status) { assert(status == cudaSuccess); }

class PrimaryContext final {
 public:
  PrimaryContext()
  {
    driver(cuInit(0));
    driver(cuDeviceGet(&device_, 0));
    driver(cuDevicePrimaryCtxRetain(&context_, device_));
    driver(cuCtxPushCurrent(context_));
  }
  PrimaryContext(PrimaryContext const&) = delete;
  PrimaryContext& operator=(PrimaryContext const&) = delete;
  ~PrimaryContext()
  {
    CUcontext popped{};
    driver(cuCtxPopCurrent(&popped));
    assert(popped == context_);
    driver(cuDevicePrimaryCtxRelease(device_));
  }

 private:
  CUdevice device_{};
  CUcontext context_{};
};

std::unique_ptr<::cudf::column> int64_column(
    std::vector<std::int64_t> const& values, bool nullable,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  auto result = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT64},
      static_cast<::cudf::size_type>(values.size()),
      nullable ? ::cudf::mask_state::ALL_VALID : ::cudf::mask_state::UNALLOCATED,
      stream, resource);
  if (!values.empty()) {
    runtime(cudaMemcpyAsync(result->mutable_view().data<std::int64_t>(),
                            values.data(),
                            values.size() * sizeof(values.front()),
                            cudaMemcpyHostToDevice, stream.get()));
  }
  return result;
}

std::unique_ptr<::cudf::column> uint64_column(
    std::vector<std::uint64_t> const& values, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto result = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::UINT64},
      static_cast<::cudf::size_type>(values.size()),
      ::cudf::mask_state::UNALLOCATED, stream, resource);
  if (!values.empty()) {
    runtime(cudaMemcpyAsync(
        result->mutable_view().data<std::uint64_t>(), values.data(),
        values.size() * sizeof(values.front()), cudaMemcpyHostToDevice,
        stream.get()));
  }
  return result;
}

std::unique_ptr<::cudf::column> float64_column(
    std::vector<double> const& values, bool nullable, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto result = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::FLOAT64},
      static_cast<::cudf::size_type>(values.size()),
      nullable ? ::cudf::mask_state::ALL_VALID : ::cudf::mask_state::UNALLOCATED,
      stream, resource);
  if (!values.empty()) {
    runtime(cudaMemcpyAsync(result->mutable_view().data<double>(),
                            values.data(),
                            values.size() * sizeof(values.front()),
                            cudaMemcpyHostToDevice, stream.get()));
  }
  return result;
}

std::vector<std::int64_t> copy_int64(::cudf::column_view const& column,
                                     ::cuda::stream_ref stream)
{
  assert(column.type().id() == ::cudf::type_id::INT64 ||
         column.type().id() == ::cudf::type_id::DECIMAL64);
  std::vector<std::int64_t> result(static_cast<std::size_t>(column.size()));
  if (!result.empty()) {
    runtime(cudaMemcpyAsync(result.data(), column.data<std::int64_t>(),
                            result.size() * sizeof(result.front()),
                            cudaMemcpyDeviceToHost, stream.get()));
  }
  return result;
}

std::vector<std::uint64_t> copy_uint64(::cudf::column_view const& column,
                                       ::cuda::stream_ref stream)
{
  assert(column.type().id() == ::cudf::type_id::UINT64);
  std::vector<std::uint64_t> result(static_cast<std::size_t>(column.size()));
  if (!result.empty()) {
    runtime(cudaMemcpyAsync(result.data(), column.data<std::uint64_t>(),
                            result.size() * sizeof(result.front()),
                            cudaMemcpyDeviceToHost, stream.get()));
  }
  return result;
}

std::vector<std::uint64_t> copy_float_bits(::cudf::column_view const& column,
                                           ::cuda::stream_ref stream)
{
  assert(column.type().id() == ::cudf::type_id::FLOAT64);
  std::vector<std::uint64_t> result(static_cast<std::size_t>(column.size()));
  if (!result.empty()) {
    runtime(cudaMemcpyAsync(result.data(), column.data<double>(),
                            result.size() * sizeof(result.front()),
                            cudaMemcpyDeviceToHost, stream.get()));
  }
  return result;
}

std::unique_ptr<::cudf::column> string_column(
    std::vector<std::string> const& values, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  std::vector<::cudf::size_type> offsets(values.size() + 1);
  std::string chars;
  for (std::size_t index = 0; index < values.size(); ++index) {
    chars += values[index];
    offsets[index + 1] = static_cast<::cudf::size_type>(chars.size());
  }
  auto offsets_column = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT32},
      static_cast<::cudf::size_type>(offsets.size()),
      ::cudf::mask_state::UNALLOCATED, stream, resource);
  runtime(cudaMemcpyAsync(offsets_column->mutable_view().data<::cudf::size_type>(),
                          offsets.data(),
                          offsets.size() * sizeof(offsets.front()),
                          cudaMemcpyHostToDevice, stream.get()));
  rmm::device_buffer chars_buffer(chars.size(), stream, resource);
  if (!chars.empty()) {
    runtime(cudaMemcpyAsync(chars_buffer.data(), chars.data(), chars.size(),
                            cudaMemcpyHostToDevice, stream.get()));
  }
  return ::cudf::make_strings_column(
      static_cast<::cudf::size_type>(values.size()), std::move(offsets_column),
      std::move(chars_buffer), 0, rmm::device_buffer{});
}

std::vector<std::string> copy_strings(::cudf::column_view const& column,
                                      ::cuda::stream_ref stream)
{
  assert(column.type().id() == ::cudf::type_id::STRING);
  ::cudf::strings_column_view strings{column};
  auto const offsets_view = strings.offsets();
  std::vector<::cudf::size_type> offsets(
      static_cast<std::size_t>(column.size()) + 1);
  runtime(cudaMemcpyAsync(offsets.data(),
                          offsets_view.data<::cudf::size_type>(),
                          offsets.size() * sizeof(offsets.front()),
                          cudaMemcpyDeviceToHost, stream.get()));
  auto const chars_size = static_cast<std::size_t>(strings.chars_size(stream));
  std::string chars(chars_size, '\0');
  if (!chars.empty()) {
    runtime(cudaMemcpyAsync(chars.data(), strings.chars_begin(stream),
                            chars.size(), cudaMemcpyDeviceToHost,
                            stream.get()));
  }
  runtime(cudaStreamSynchronize(stream.get()));
  std::vector<std::string> result(static_cast<std::size_t>(column.size()));
  for (std::size_t row = 0; row < result.size(); ++row) {
    result[row] = chars.substr(static_cast<std::size_t>(offsets[row]),
                               static_cast<std::size_t>(offsets[row + 1] -
                                                        offsets[row]));
  }
  return result;
}

std::vector<::cudf::bitmask_type> copy_mask(::cudf::column_view const& column,
                                         ::cuda::stream_ref stream)
{
  auto constexpr bits = sizeof(::cudf::bitmask_type) * 8;
  std::vector<::cudf::bitmask_type> result(
      (static_cast<std::size_t>(column.size()) + bits - 1) / bits);
  if (!result.empty()) {
    runtime(cudaMemcpyAsync(result.data(), column.null_mask(),
                            result.size() * sizeof(result.front()),
                            cudaMemcpyDeviceToHost, stream.get()));
  }
  return result;
}

bool valid(std::vector<::cudf::bitmask_type> const& mask, std::size_t row)
{
  auto constexpr bits = sizeof(::cudf::bitmask_type) * 8;
  return (mask[row / bits] &
          (::cudf::bitmask_type{1} << static_cast<unsigned>(row % bits))) != 0;
}

void set_invalid(::cudf::column& column,
                 std::span<std::size_t const> invalid_rows,
                 ::cuda::stream_ref stream)
{
  assert(column.nullable());
  auto constexpr bits = sizeof(::cudf::bitmask_type) * 8;
  std::vector<::cudf::bitmask_type> mask(
      (static_cast<std::size_t>(column.size()) + bits - 1) / bits,
      std::numeric_limits<::cudf::bitmask_type>::max());
  for (auto const row : invalid_rows) {
    assert(row < static_cast<std::size_t>(column.size()));
    mask[row / bits] &=
        ~(::cudf::bitmask_type{1} << static_cast<unsigned>(row % bits));
  }
  runtime(cudaMemcpyAsync(column.mutable_view().null_mask(), mask.data(),
                          mask.size() * sizeof(mask.front()),
                          cudaMemcpyHostToDevice, stream.get()));
  column.set_null_count(static_cast<::cudf::size_type>(invalid_rows.size()));
}

void assert_same_column(::cudf::column_view const& actual,
                        ::cudf::column_view const& expected,
                        ::cuda::stream_ref stream)
{
  assert(actual.type() == expected.type());
  assert(actual.size() == expected.size());
  assert(actual.null_count() == expected.null_count());
  auto actual_mask =
      actual.nullable() ? copy_mask(actual, stream)
                        : std::vector<::cudf::bitmask_type>{};
  auto expected_mask =
      expected.nullable() ? copy_mask(expected, stream)
                          : std::vector<::cudf::bitmask_type>{};
  std::vector<bool> row_valid(static_cast<std::size_t>(actual.size()));
  for (std::size_t row = 0; row < static_cast<std::size_t>(actual.size());
       ++row) {
    auto const actual_valid = !actual.nullable() || valid(actual_mask, row);
    auto const expected_valid = !expected.nullable() || valid(expected_mask, row);
    assert(actual_valid == expected_valid);
    row_valid[row] = actual_valid;
  }
  switch (actual.type().id()) {
    case ::cudf::type_id::INT64:
    case ::cudf::type_id::DECIMAL64: {
      auto actual_values = copy_int64(actual, stream);
      auto expected_values = copy_int64(expected, stream);
      for (std::size_t row = 0; row < row_valid.size(); ++row) {
        if (row_valid[row]) assert(actual_values[row] == expected_values[row]);
      }
      break;
    }
    case ::cudf::type_id::UINT64: {
      auto actual_values = copy_uint64(actual, stream);
      auto expected_values = copy_uint64(expected, stream);
      for (std::size_t row = 0; row < row_valid.size(); ++row) {
        if (row_valid[row]) assert(actual_values[row] == expected_values[row]);
      }
      break;
    }
    case ::cudf::type_id::FLOAT64: {
      auto actual_values = copy_float_bits(actual, stream);
      auto expected_values = copy_float_bits(expected, stream);
      for (std::size_t row = 0; row < row_valid.size(); ++row) {
        if (row_valid[row]) assert(actual_values[row] == expected_values[row]);
      }
      break;
    }
    case ::cudf::type_id::STRING:
      assert(copy_strings(actual, stream) == copy_strings(expected, stream));
      break;
    case ::cudf::type_id::STRUCT:
      assert(actual.num_children() == expected.num_children());
      for (::cudf::size_type child = 0; child < actual.num_children(); ++child) {
        assert_same_column(actual.child(child), expected.child(child), stream);
      }
      break;
    default: assert(false);
  }
}

void assert_same_table(::cudf::table_view const& actual,
                       ::cudf::table_view const& expected,
                       ::cuda::stream_ref stream)
{
  assert(actual.num_columns() == expected.num_columns());
  assert(actual.num_rows() == expected.num_rows());
  for (::cudf::size_type column = 0; column < actual.num_columns(); ++column) {
    if (actual.num_rows() == 0) {
      // Empty strings columns may omit their offsets child.
      assert(actual.column(column).type() == expected.column(column).type());
      continue;
    }
    assert_same_column(actual.column(column), expected.column(column), stream);
  }
  runtime(cudaStreamSynchronize(stream.get()));
}

// The selector exists from CCCL 3.4; below it the owner sorts.
constexpr std::uint64_t kSelector = CUB_VERSION >= 300400 ? 1 : 0;

struct OwnerRows final {
  std::unique_ptr<::cudf::table> ordered;
  BoundaryOrderedLimitTelemetry telemetry;
};

// The ordered-limit owner's rows of `values` under `keys` against the libcudf
// sort (execute_ordered_limit), one scratch reused by both calls:
// order_ordered_limit's rows in their order, and, for 0 < limit < rows,
// select_ordered_limit's rows as a set (sorted before the comparison). With
// `total`, every column is compared; without (keys that tie complete rows),
// the first `compared` columns.
OwnerRows assert_owner_matches(::cudf::table_view const& values,
                               std::span<OrderedLimitKey const> keys,
                               std::uint64_t limit, ::cuda::stream_ref stream,
                               rmm::device_async_resource_ref resource,
                               ::cudf::size_type compared = -1)
{
  OrderedLimitRequest request{&values, keys, limit, keys.size() >= 2};
  auto expected = execute_ordered_limit(request, stream, resource);
  auto const columns = operation_validity_aware_columns(values);
  auto const source = ::cudf::table_view{columns};
  auto const assert_same = [&](::cudf::table_view const& actual) {
    if (compared < 0) {
      assert_same_table(actual, expected->view(), stream);
      return;
    }
    assert(actual.num_rows() == expected->num_rows());
    for (::cudf::size_type column = 0; column < compared; ++column) {
      assert_same_column(actual.column(column), expected->view().column(column), stream);
    }
  };
  BoundaryOrderedLimitScratch scratch;
  OwnerRows result;
  auto const ordered_rows = order_ordered_limit(values, keys, limit, scratch, stream,
                                                resource, result.telemetry);
  result.ordered = ::cudf::gather(source, ordered_rows->view(),
                                ::cudf::out_of_bounds_policy::DONT_CHECK, stream, resource);
  assert_same(result.ordered->view());
  if (limit > 0 && limit < static_cast<std::uint64_t>(values.num_rows())) {
    auto const selected_rows = select_ordered_limit(values, keys, limit, scratch, stream,
                                                    resource, result.telemetry);
    auto const selected = ::cudf::gather(source, selected_rows->view(),
                                       ::cudf::out_of_bounds_policy::DONT_CHECK, stream,
                                       resource);
    auto const selected_view = selected->view();
    auto const sorted =
        execute_ordered_limit({&selected_view, keys, limit, keys.size() >= 2}, stream, resource);
    assert_same(sorted->view());
  }
  return result;
}

void numeric_keys_all_limits(::cuda::stream_ref stream,
                              rmm::device_async_resource_ref resource)
{
  constexpr std::size_t rows = 4097;
  std::vector<double> floating(rows);
  std::vector<std::uint64_t> unsigned_key(rows);
  std::vector<std::int64_t> decimal_key(rows), ids(rows);
  std::vector<std::string> payload(rows);
  std::vector<std::size_t> nulls;
  for (std::size_t row = 0; row < rows; ++row) {
    auto const mixed = (row * UINT64_C(6364136223846793005) + 1442695040888963407);
    floating[row] = row % 17 == 0 ? std::numeric_limits<double>::quiet_NaN()
                    : row % 7 == 0 ? (row % 2 == 0 ? -0.0 : 0.0)
                    : static_cast<double>(static_cast<std::int64_t>(mixed % 23) - 11);
    unsigned_key[row] = mixed % 5;
    decimal_key[row] = static_cast<std::int64_t>(mixed % 19) - 9;
    ids[row] = static_cast<std::int64_t>(row);
    payload[row] = "event:" + std::to_string(row);
    if (row % 11 == 0) nulls.push_back(row);
  }
  auto a = float64_column(floating, true, stream, resource);
  set_invalid(*a, nulls, stream);
  auto b = uint64_column(unsigned_key, stream, resource);
  auto c = ::cudf::make_fixed_point_column(
      ::cudf::data_type{::cudf::type_id::DECIMAL64, -5}, rows,
      ::cudf::mask_state::UNALLOCATED, stream, resource);
  runtime(cudaMemcpyAsync(c->mutable_view().head(), decimal_key.data(),
                          rows * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                          stream.get()));
  auto d = int64_column(ids, false, stream, resource);
  auto e = string_column(payload, stream, resource);
  ::cudf::table_view const values{{a->view(), b->view(), c->view(), d->view(), e->view()}};
  for (bool const descending : {false, true}) {
    for (bool const first : {false, true}) {
      std::array<OrderedLimitKey, 4> const keys{
          OrderedLimitKey{1, 0, descending ? ::cudf::order::DESCENDING : ::cudf::order::ASCENDING,
              first != descending ? ::cudf::null_order::BEFORE : ::cudf::null_order::AFTER},
          OrderedLimitKey{2, 1, ::cudf::order::DESCENDING, ::cudf::null_order::AFTER},
          OrderedLimitKey{3, 2, ::cudf::order::ASCENDING, ::cudf::null_order::AFTER},
          OrderedLimitKey{4, 3, ::cudf::order::ASCENDING, ::cudf::null_order::AFTER}};
      std::vector<std::size_t> expected(rows);
      std::iota(expected.begin(), expected.end(), 0);
      std::sort(expected.begin(), expected.end(), [&](auto left, auto right) {
        auto const left_null = left % 11 == 0, right_null = right % 11 == 0;
        if (left_null != right_null) return left_null == first;
        if (!left_null) {
          auto const x = floating[left], y = floating[right];
          if (std::isnan(x) != std::isnan(y)) return std::isnan(x) == descending;
          if (!std::isnan(x) && x != y) return descending ? x > y : x < y;
        }
        if (unsigned_key[left] != unsigned_key[right]) return unsigned_key[left] > unsigned_key[right];
        if (decimal_key[left] != decimal_key[right]) return decimal_key[left] < decimal_key[right];
        return ids[left] < ids[right];
      });
      for (std::uint64_t const limit : {0, 1, 17, 2049, 4097, 5000}) {
        auto result = execute_ordered_limit({&values, keys, limit}, stream, resource);
        assert(result->num_columns() == values.num_columns());
        assert(result->num_rows() ==
               static_cast<::cudf::size_type>(std::min<std::uint64_t>(rows, limit)));
        if (limit == 0) continue;
        auto got_float = copy_float_bits(result->view().column(0), stream);
        auto got_unsigned = copy_uint64(result->view().column(1), stream);
        auto got_decimal = copy_int64(result->view().column(2), stream);
        auto got_ids = copy_int64(result->view().column(3), stream);
        auto got_payload = copy_strings(result->view().column(4), stream);
        auto got_mask = copy_mask(result->view().column(0), stream);
        runtime(cudaStreamSynchronize(stream.get()));
        assert(got_ids.size() == std::min<std::uint64_t>(rows, limit));
        for (std::size_t row = 0; row < got_ids.size(); ++row) {
          auto const source = expected[row];
          assert(got_ids[row] == ids[source] && got_payload[row] == payload[source]);
          assert(got_unsigned[row] == unsigned_key[source] && got_decimal[row] == decimal_key[source]);
          assert(valid(got_mask, row) == (source % 11 != 0));
          if (source % 11 != 0) assert(got_float[row] == std::bit_cast<std::uint64_t>(floating[source]));
        }
      }
    }
  }
}

// select_ordered_limit over `values` of `type` (NULL every 13th row, many
// ties), then a unique id, for each direction and NULL placement: the
// selected rows are the first `limit` rows of a CPU sort of the same values,
// as a set, since the selection's order is unspecified, and
// order_ordered_limit's in order; one scratch serves every call. The
// selection path is guarded where CCCL provides it.
template <typename Host>
void selector_key_type(::cudf::data_type type, std::vector<Host> const& values,
                       ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref resource)
{
  auto const rows = values.size();
  auto key = ::cudf::is_fixed_point(type)
                 ? ::cudf::make_fixed_point_column(
                       type, static_cast<::cudf::size_type>(rows),
                       ::cudf::mask_state::ALL_VALID, stream, resource)
                 : ::cudf::make_fixed_width_column(
                       type, static_cast<::cudf::size_type>(rows),
                       ::cudf::mask_state::ALL_VALID, stream, resource);
  runtime(cudaMemcpyAsync(key->mutable_view().head(), values.data(),
                          rows * sizeof(Host), cudaMemcpyHostToDevice,
                          stream.get()));
  std::vector<std::size_t> nulls;
  for (std::size_t row = 0; row < rows; row += 13) nulls.push_back(row);
  set_invalid(*key, nulls, stream);
  std::vector<std::int64_t> ids(rows);
  std::iota(ids.begin(), ids.end(), 0);
  auto id = int64_column(ids, false, stream, resource);
  ::cudf::table_view const table{{key->view(), id->view()}};
  BoundaryOrderedLimitScratch scratch;
  for (bool const descending : {false, true}) {
    for (bool const first : {false, true}) {
      std::array<OrderedLimitKey, 2> const keys{
          OrderedLimitKey{1, 0,
                          descending ? ::cudf::order::DESCENDING : ::cudf::order::ASCENDING,
                          first != descending ? ::cudf::null_order::BEFORE
                                              : ::cudf::null_order::AFTER},
          OrderedLimitKey{2, 1, ::cudf::order::ASCENDING, ::cudf::null_order::AFTER}};
      std::vector<std::size_t> expected(rows);
      std::iota(expected.begin(), expected.end(), 0);
      std::sort(expected.begin(), expected.end(), [&](auto left, auto right) {
        auto const left_null = left % 13 == 0, right_null = right % 13 == 0;
        if (left_null != right_null) return left_null == first;
        if (!left_null && values[left] != values[right]) {
          return descending ? values[left] > values[right] : values[left] < values[right];
        }
        return left < right;
      });
      for (std::size_t const limit : {std::size_t{1}, std::size_t{7}, rows / 2, rows - 1}) {
        auto const positions = [&](::cudf::column const& column) {
          std::vector<std::int32_t> host(static_cast<std::size_t>(column.size()));
          runtime(cudaMemcpyAsync(host.data(), column.view().data<std::int32_t>(),
                                  host.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                  stream.get()));
          runtime(cudaStreamSynchronize(stream.get()));
          return host;
        };
        BoundaryOrderedLimitTelemetry telemetry;
        auto selected = positions(
            *select_ordered_limit(table, keys, limit, scratch, stream, resource, telemetry));
        auto const ordered = positions(
            *order_ordered_limit(table, keys, limit, scratch, stream, resource, telemetry));
        assert(telemetry.selection_calls == kSelector && telemetry.order_calls == kSelector);
        std::vector<std::int32_t> want(expected.begin(),
                                       expected.begin() + static_cast<std::ptrdiff_t>(limit));
        assert(ordered == want);
        std::sort(selected.begin(), selected.end());
        std::sort(want.begin(), want.end());
        assert(selected == want);
      }
    }
  }
}

// The key representations stage frames hold beyond the 64-bit integers:
// BOOL8, INT32, DATE (TIMESTAMP_DAYS) and DECIMAL128, ordered by two 64-bit
// words, with values on both sides of the low word's sign bit and of zero.
void selector_key_types(::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  constexpr std::size_t rows = 301;
  std::vector<std::uint8_t> booleans(rows);
  std::vector<std::int32_t> integers(rows);
  std::vector<__int128_t> wide(rows);
  __int128_t const two64 = static_cast<__int128_t>(1) << 64;
  std::array<__int128_t, 8> const wide_values{
      -two64 - 1, -two64, -1, 0, static_cast<__int128_t>(INT64_MAX) + 1,
      two64 - 1, two64, two64 + 3};
  for (std::size_t row = 0; row < rows; ++row) {
    auto const mixed = row * UINT64_C(6364136223846793005) + 1442695040888963407;
    booleans[row] = static_cast<std::uint8_t>((mixed >> 33) & 1);
    integers[row] = static_cast<std::int32_t>((mixed >> 33) % 41) - 20;
    wide[row] = wide_values[(mixed >> 33) % wide_values.size()];
  }
  selector_key_type(::cudf::data_type{::cudf::type_id::BOOL8}, booleans, stream, resource);
  selector_key_type(::cudf::data_type{::cudf::type_id::INT32}, integers, stream, resource);
  selector_key_type(::cudf::data_type{::cudf::type_id::TIMESTAMP_DAYS}, integers, stream, resource);
  selector_key_type(::cudf::data_type{::cudf::type_id::DECIMAL128, -2}, wide, stream, resource);
}

void null_order_keys(::cuda::stream_ref stream,
                     rmm::device_async_resource_ref resource)
{
  constexpr ::cudf::size_type rows = 18, offset = 5, limit = 5;
  std::vector<std::int64_t> primary(offset + rows), ties(offset + rows);
  std::vector<std::int64_t> null_values(offset + rows, 17);
  std::vector<std::string> payload(offset + rows);
  for (::cudf::size_type row = 0; row < rows; ++row) {
    primary[offset + row] = row % 3;
    ties[offset + row] = rows - row;
    payload[offset + row] = "occurrence:" + std::to_string(row);
  }
  auto a = int64_column(primary, false, stream, resource);
  auto b = int64_column(ties, false, stream, resource);
  auto carried = string_column(payload, stream, resource);
  for (auto const mode : {0, 1, 2, 3}) {
    bool const partial = mode >= 2;
    bool const known = mode % 2 == 0;
    auto nulls = int64_column(null_values, true, stream, resource);
    std::vector<std::size_t> invalid(rows - (partial ? 1 : 0));
    std::iota(invalid.begin(), invalid.end(), offset);
    set_invalid(*nulls, invalid, stream);
    auto const storage = nulls->view();
    ::cudf::column_view const nullable{
        storage.type(), rows, storage.head(), storage.null_mask(),
        known ? static_cast<::cudf::size_type>(invalid.size()) : ::cudf::size_type{-1}, offset};
    auto const av = ::cudf::slice(a->view(), {offset, offset + rows}, stream).front();
    auto const bv = ::cudf::slice(b->view(), {offset, offset + rows}, stream).front();
    auto const pv = ::cudf::slice(carried->view(), {offset, offset + rows}, stream).front();
    ::cudf::table_view const values{{nullable, av, bv, pv}};
    for (auto const null_position : {0, 1, 2}) {
      for (bool const descending : {false, true}) {
        for (bool const first : {false, true}) {
          std::vector<OrderedLimitKey> keys{
              {1, 1, ::cudf::order::ASCENDING, ::cudf::null_order::AFTER},
              {2, 2, ::cudf::order::ASCENDING, ::cudf::null_order::AFTER}};
          keys.insert(keys.begin() + null_position,
                      {0, 0, descending ? ::cudf::order::DESCENDING : ::cudf::order::ASCENDING,
                       first != descending ? ::cudf::null_order::BEFORE : ::cudf::null_order::AFTER});
          auto const less = [&](::cudf::size_type left, ::cudf::size_type right) {
            for (auto const& key : keys) {
              if (key.column_index == 0) {
                bool const ln = !partial || left != rows - 1;
                bool const rn = !partial || right != rows - 1;
                if (ln != rn) return ln == first;
              } else {
                auto const& input = key.column_index == 1 ? primary : ties;
                if (input[offset + left] != input[offset + right]) {
                  return input[offset + left] < input[offset + right];
                }
              }
            }
            return false;
          };
          std::vector<::cudf::size_type> expected(rows);
          std::iota(expected.begin(), expected.end(), 0);
          std::stable_sort(expected.begin(), expected.end(), less);
          expected.resize(limit);
          auto result = execute_ordered_limit({&values, keys, limit}, stream, resource);
          auto got_nulls = copy_int64(result->view().column(0), stream);
          auto got_primary = copy_int64(result->view().column(1), stream);
          auto got_ties = copy_int64(result->view().column(2), stream);
          auto got_payload = copy_strings(result->view().column(3), stream);
          auto got_mask = copy_mask(result->view().column(0), stream);
          runtime(cudaStreamSynchronize(stream.get()));
          assert(result->num_columns() == 4 && result->num_rows() == limit);
          std::vector<::cudf::size_type> actual;
          for (::cudf::size_type row = 0; row < limit; ++row) {
            auto const found = std::find(payload.begin() + offset, payload.end(), got_payload[row]);
            assert(found != payload.end());
            auto const source = static_cast<::cudf::size_type>(found - payload.begin()) - offset;
            assert(got_primary[row] == primary[offset + source]);
            assert(got_ties[row] == ties[offset + source]);
            assert(valid(got_mask, row) == (partial && source == rows - 1));
            if (valid(got_mask, row)) assert(got_nulls[row] == null_values[offset + source]);
            if (!actual.empty()) assert(!less(source, actual.back()));
            actual.push_back(source);
          }
          std::sort(actual.begin(), actual.end());
          std::sort(expected.begin(), expected.end());
          assert(actual == expected);
        }
      }
    }
  }
}

}

int main(int argc, char** argv)
{
  PrimaryContext primary;
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  ::cuda::stream_ref const stream_ref = stream;
  rmm::mr::cuda_memory_resource resource;
  auto const resource_ref = rmm::device_async_resource_ref{resource};

  // Sanitizer-only entry point for the shared boundary selector. Direct input
  // avoids libcudf concatenate/gather/sort dependency kernels, which are
  // audited separately, so sanitizer findings identify this selector alone.
  if (argc == 2 && std::string_view{argv[1]} == "--selector-only") {
    std::vector<std::int64_t> const primary_values{9, 3, 8, 1, 7, 2,
                                                   6, 2, 5, 4, 11, 10};
    std::vector<std::int64_t> secondary_values(primary_values.size());
    std::iota(secondary_values.begin(), secondary_values.end(), 100);
    auto primary_key =
        int64_column(primary_values, false, stream_ref, resource_ref);
    auto secondary_key =
        int64_column(secondary_values, false, stream_ref, resource_ref);
    ::cudf::table_view const selector_values{
        {primary_key->view(), secondary_key->view()}};
    std::array<OrderedLimitKey, 2> const selector_order{
        OrderedLimitKey{1, 0, ::cudf::order::ASCENDING,
                        ::cudf::null_order::AFTER},
        OrderedLimitKey{2, 1, ::cudf::order::DESCENDING,
                        ::cudf::null_order::AFTER}};
    BoundaryOrderedLimitScratch selector_scratch;
    BoundaryOrderedLimitTelemetry selector_telemetry;
    auto selected = selector_scratch.select(
        selector_values, selector_order, 5, stream_ref, resource_ref,
        selector_telemetry);
    runtime(cudaStreamSynchronize(stream_ref.get()));
    assert(selected != nullptr && selected->size() == 5);
    assert(selector_telemetry.selection_calls == 1);
    assert(selector_telemetry.host_reads == 1);
    return 0;
  }

  numeric_keys_all_limits(stream_ref, resource_ref);
  null_order_keys(stream_ref, resource_ref);
  selector_key_types(stream_ref, resource_ref);

  constexpr std::size_t rows = 105;
  std::vector<std::int64_t> key_values(rows);
  std::vector<std::string> payload(rows);
  std::vector<std::int64_t> counts(rows);
  std::iota(key_values.begin(), key_values.end(), 0);
  for (std::size_t row = 0; row < rows; ++row) {
    payload[row] = "payload-" + std::to_string(row);
    counts[row] = 1'000 - static_cast<std::int64_t>(row);
  }
  key_values[0] = 9;
  key_values[1] = 3;
  key_values[2] = 0;
  counts[0] = 1'000;
  counts[1] = 1'000;
  counts[2] = 1'000;

  auto key = int64_column(key_values, true, stream_ref, resource_ref);
  auto constexpr bits = sizeof(::cudf::bitmask_type) * 8;
  std::vector<::cudf::bitmask_type> key_mask(
      (rows + bits - 1) / bits,
      std::numeric_limits<::cudf::bitmask_type>::max());
  key_mask[2 / bits] &=
      ~(::cudf::bitmask_type{1} << static_cast<unsigned>(2 % bits));
  runtime(cudaMemcpyAsync(key->mutable_view().null_mask(), key_mask.data(),
                          key_mask.size() * sizeof(key_mask.front()),
                          cudaMemcpyHostToDevice, stream_ref.get()));
  key->set_null_count(1);

  // A conservative positive sentinel is invalid for a zero-row column. Empty
  // nullable parents and descendants normalize recursively to an exact zero.
  auto const key_storage = key->view();
  ::cudf::column_view const empty_unknown_leaf{
      key_storage.type(), 0, key_storage.head(), key_storage.null_mask(),
      ::cudf::size_type{-1}, 0};
  std::vector<::cudf::column_view> const empty_children{empty_unknown_leaf};
  ::cudf::column_view const empty_unknown_struct{
      ::cudf::data_type{::cudf::type_id::STRUCT}, 0, nullptr,
      key_storage.null_mask(), ::cudf::size_type{-1}, 0, empty_children};
  auto const safe_empty = operation_validity_aware_view(empty_unknown_struct);
  assert(safe_empty.null_count() == 0);
  assert(safe_empty.num_children() == 1);
  assert(safe_empty.child(0).null_count() == 0);
  auto carried = string_column(payload, stream_ref, resource_ref);
  auto count = int64_column(counts, false, stream_ref, resource_ref);
  ::cudf::table_view values{{key->view(), carried->view(), count->view()}};
  std::array<OrderedLimitKey, 2> const ordering_keys{
      OrderedLimitKey{30, 2, ::cudf::order::DESCENDING,
                      ::cudf::null_order::AFTER},
      OrderedLimitKey{10, 0, ::cudf::order::ASCENDING,
                      ::cudf::null_order::AFTER}};
  OrderedLimitRequest request{&values, ordering_keys, 100};

  auto const checked = preflight_ordered_limit(request);
  assert(checked.input_rows == static_cast<::cudf::size_type>(rows));
  assert(checked.output_rows == 100);
  assert(checked.key_count == 2);

  auto result = execute_ordered_limit(request, stream_ref, resource_ref);
  assert(result != nullptr && result->num_columns() == 3 &&
         result->num_rows() == 100);
  auto const view = result->view();
  auto actual_keys = copy_int64(view.column(0), stream_ref);
  auto actual_payload = copy_strings(view.column(1), stream_ref);
  auto actual_counts = copy_int64(view.column(2), stream_ref);
  auto actual_key_mask = copy_mask(view.column(0), stream_ref);
  runtime(cudaStreamSynchronize(stream_ref.get()));

  std::vector<std::size_t> expected_rows{1, 0, 2};
  for (std::size_t row = 3; row < 100; ++row) {
    expected_rows.push_back(row);
  }
  assert(expected_rows.size() == 100);
  for (std::size_t output_row = 0; output_row < expected_rows.size();
       ++output_row) {
    auto const input_row = expected_rows[output_row];
    assert(actual_payload[output_row] == payload[input_row]);
    assert(actual_counts[output_row] == counts[input_row]);
    assert(valid(actual_key_mask, output_row) == (input_row != 2));
    if (input_row != 2) {
      assert(actual_keys[output_row] == key_values[input_row]);
    }
  }

  // The owner matches the sort over nullable and tied keys with carried
  // strings.
  auto const owner = assert_owner_matches(values, ordering_keys, 100, stream_ref,
                                          resource_ref);
  assert(owner.telemetry.selection_calls == kSelector);
  assert(owner.telemetry.order_calls == kSelector);
  assert(owner.telemetry.host_reads == kSelector);

  // Unsupported ordering types retain exactness through the same terminal
  // authority instead of growing a second type-specific algorithm.
  std::array<OrderedLimitKey, 2> const string_order{
      OrderedLimitKey{20, 1, ::cudf::order::DESCENDING,
                      ::cudf::null_order::BEFORE},
      OrderedLimitKey{30, 2, ::cudf::order::ASCENDING,
                      ::cudf::null_order::AFTER}};
  auto const strings = assert_owner_matches(values, string_order, 7, stream_ref,
                                            resource_ref);
  assert(strings.telemetry.selection_calls == 0 && strings.telemetry.order_calls == 0);

  // Borrowed slices may carry UNKNOWN_NULL_COUNT while retaining a valid
  // mask. The comparator must still honor that mask on a later key, and the
  // gathered output must report the real null metadata rather than the
  // conservative comparator-only value.
  std::vector<std::int64_t> tied_values(rows, 1);
  auto tied_key = int64_column(tied_values, false, stream_ref, resource_ref);
  ::cudf::column_view unknown_count_key{
      key->type(), key->size(), key->view().head(), key->view().null_mask(),
      ::cudf::size_type{-1}, key->view().offset()};
  ::cudf::table_view unknown_count_values{
      {tied_key->view(), unknown_count_key, carried->view()}};
  std::array<OrderedLimitKey, 2> const unknown_count_order{
      OrderedLimitKey{75, 0, ::cudf::order::ASCENDING,
                      ::cudf::null_order::AFTER},
      OrderedLimitKey{76, 1, ::cudf::order::ASCENDING,
                      ::cudf::null_order::BEFORE}};
  OrderedLimitRequest unknown_count_request{
      &unknown_count_values, unknown_count_order, 4, true};
  auto unknown_count_result = execute_ordered_limit(
      unknown_count_request, stream_ref, resource_ref);
  auto unknown_payload =
      copy_strings(unknown_count_result->view().column(2), stream_ref);
  assert(unknown_payload.front() == payload[2]);
  auto const unknown_output_key = unknown_count_result->view().column(1);
  assert(unknown_output_key.nullable());
  assert(unknown_output_key.null_count(0, unknown_output_key.size(),
                                       stream_ref) == 1);
  auto unknown_output_mask = copy_mask(unknown_output_key, stream_ref);
  assert(!valid(unknown_output_mask, 0));

  // Normalize validity recursively. The ordering key advertises
  // UNKNOWN_NULL_COUNT, the carried STRUCT is all-valid/count-zero at its
  // parent, and its nullable child also advertises UNKNOWN_NULL_COUNT. No
  // gather of the owner's rows may discard either mask.
  std::vector<std::int64_t> const nested_key_values{9, 8, 7, 6, 5, 4, 3, 2};
  std::vector<std::int64_t> const nested_ids{0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<std::int64_t> const nested_leaf_values{100, 101, 102, 103,
                                                     104, 105, 106, 107};
  auto nested_key = int64_column(nested_key_values, true, stream_ref,
                                 resource_ref);
  std::array<std::size_t, 1> const nested_key_nulls{6};
  set_invalid(*nested_key, nested_key_nulls, stream_ref);
  auto nested_id = int64_column(nested_ids, false, stream_ref, resource_ref);
  auto nested_leaf = int64_column(nested_leaf_values, true, stream_ref,
                                  resource_ref);
  std::array<std::size_t, 2> const nested_leaf_nulls{1, 5};
  set_invalid(*nested_leaf, nested_leaf_nulls, stream_ref);
  auto parent_mask_owner = int64_column(nested_ids, true, stream_ref,
                                        resource_ref);
  auto const key_source = nested_key->view();
  ::cudf::column_view const unknown_nested_key{
      key_source.type(), key_source.size(), key_source.head(),
      key_source.null_mask(), ::cudf::size_type{-1}, key_source.offset()};
  auto const leaf_source = nested_leaf->view();
  ::cudf::column_view const unknown_nested_leaf{
      leaf_source.type(), leaf_source.size(), leaf_source.head(),
      leaf_source.null_mask(), ::cudf::size_type{-1}, leaf_source.offset()};
  std::vector<::cudf::column_view> const nested_children{
      unknown_nested_leaf};
  auto const parent_mask = parent_mask_owner->view();
  ::cudf::column_view const nested_struct{
      ::cudf::data_type{::cudf::type_id::STRUCT},
      static_cast<::cudf::size_type>(nested_ids.size()), nullptr,
      parent_mask.null_mask(), ::cudf::size_type{0}, 0, nested_children};
  ::cudf::table_view const nested_values{
      {unknown_nested_key, nested_id->view(), nested_struct}};
  std::array<OrderedLimitKey, 2> const nested_order{
      OrderedLimitKey{77, 0, ::cudf::order::ASCENDING,
                      ::cudf::null_order::AFTER},
      OrderedLimitKey{78, 1, ::cudf::order::ASCENDING,
                      ::cudf::null_order::AFTER}};
  auto const nested = assert_owner_matches(nested_values, nested_order, 5, stream_ref,
                                           resource_ref);
  auto const& nested_actual = nested.ordered;
  auto const nested_actual_view = nested_actual->view();
  assert(copy_int64(nested_actual_view.column(1), stream_ref) ==
         (std::vector<std::int64_t>{7, 5, 4, 3, 2}));
  auto const output_struct = nested_actual_view.column(2);
  assert(output_struct.nullable());
  assert(output_struct.null_count(0, output_struct.size(), stream_ref) == 0);
  assert(output_struct.num_children() == 1);
  auto const output_leaf = output_struct.child(0);
  assert(output_leaf.nullable());
  assert(output_leaf.null_count(0, output_leaf.size(), stream_ref) == 1);
  auto output_leaf_mask = copy_mask(output_leaf, stream_ref);
  assert(valid(output_leaf_mask, 0));
  assert(!valid(output_leaf_mask, 1));

  // Limits below, at and above the input: LIMIT 0, k < rows, every row and a
  // bigint LIMIT; selection runs only below the input.
  auto const short_values = ::cudf::slice(values, {0, 5}, stream_ref).front();
  assert(assert_owner_matches(short_values, ordering_keys, 7, stream_ref, resource_ref)
             .telemetry.selection_calls == 0);
  assert(assert_owner_matches(values, ordering_keys, 0, stream_ref, resource_ref)
             .telemetry.selection_calls == 0);
  assert(assert_owner_matches(values, ordering_keys, 7, stream_ref, resource_ref)
             .telemetry.selection_calls == kSelector);
  auto const bigint_limit =
      static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()) +
      1;
  assert(assert_owner_matches(values, ordering_keys, bigint_limit, stream_ref, resource_ref)
             .telemetry.selection_calls == 0);

  // Every direction/null-precedence pair crosses a nullable boundary at k.
  // A secondary key refines that boundary, covering SQL NULLS FIRST/LAST
  // translation rather than only placing nulls wholly outside the result.
  std::vector<std::int64_t> const nullable_values{
      40, 10, 30, 20, 100, 101, 102, 103, 104, 105, 106, 107};
  std::vector<std::int64_t> nullable_ties(nullable_values.size());
  std::iota(nullable_ties.begin(), nullable_ties.end(), 0);
  auto nullable_primary =
      int64_column(nullable_values, true, stream_ref, resource_ref);
  std::array<std::size_t, 8> const nullable_rows{4, 5, 6, 7, 8, 9, 10, 11};
  set_invalid(*nullable_primary, nullable_rows, stream_ref);
  auto nullable_secondary =
      int64_column(nullable_ties, false, stream_ref, resource_ref);
  ::cudf::table_view nullable_table{
      {nullable_primary->view(), nullable_secondary->view()}};
  for (auto const direction :
       {::cudf::order::ASCENDING, ::cudf::order::DESCENDING}) {
    for (auto const null_order :
         {::cudf::null_order::BEFORE, ::cudf::null_order::AFTER}) {
      std::array<OrderedLimitKey, 2> const null_boundary_order{
          OrderedLimitKey{80, 0, direction, null_order},
          OrderedLimitKey{81, 1, ::cudf::order::DESCENDING,
                          ::cudf::null_order::AFTER}};
      auto const nullable = assert_owner_matches(nullable_table, null_boundary_order, 7,
                                                 stream_ref, resource_ref);
      assert(nullable.telemetry.selection_calls == kSelector);
      assert(nullable.telemetry.host_reads == kSelector);
    }
  }

  // FLOAT64 normalization matches libcudf across infinities, signed zero,
  // distinct NaN payloads, descending order, nullable values, and a
  // page-spanning secondary-key refinement (the Q7 ratio shape).
  auto const nan_a = std::bit_cast<double>(UINT64_C(0x7ff8000000000001));
  auto const nan_b = std::bit_cast<double>(UINT64_C(0x7ff8000000000042));
  auto const nan_c = std::bit_cast<double>(UINT64_C(0xfff8000000000007));
  std::vector<double> const float_values{
      -std::numeric_limits<double>::infinity(), -4.0, -0.0, 0.0, 1.5,
      std::numeric_limits<double>::infinity(), nan_a, nan_b, nan_c, 5.0,
      5.0, 5.0, nan_a, 3.0};
  std::vector<std::uint64_t> float_ids(float_values.size());
  std::iota(float_ids.begin(), float_ids.end(), UINT64_C(100));
  auto float_key =
      float64_column(float_values, true, stream_ref, resource_ref);
  std::array<std::size_t, 1> const float_nulls{13};
  set_invalid(*float_key, float_nulls, stream_ref);
  auto float_id = uint64_column(float_ids, stream_ref, resource_ref);
  ::cudf::table_view float_table{{float_key->view(), float_id->view()}};
  std::array<OrderedLimitKey, 2> const float_order{
      OrderedLimitKey{90, 0, ::cudf::order::DESCENDING,
                      ::cudf::null_order::BEFORE},
      OrderedLimitKey{91, 1, ::cudf::order::ASCENDING,
                      ::cudf::null_order::AFTER}};
  assert(assert_owner_matches(float_table, float_order, 7, stream_ref, resource_ref)
             .telemetry.selection_calls == kSelector);

  // Complete ordering-key ties may straddle page boundaries. SQL does not
  // distinguish which tied occurrences survive, so compare the ordered key
  // bag to full-table authority while checking that exactly k complete source
  // rows are retained.
  std::vector<std::int64_t> const tied_primary(12, 5);
  std::vector<std::int64_t> const tied_secondary(12, 9);
  std::vector<std::uint64_t> tied_ids(12);
  std::iota(tied_ids.begin(), tied_ids.end(), UINT64_C(200));
  auto tied_a = int64_column(tied_primary, false, stream_ref, resource_ref);
  auto tied_b = int64_column(tied_secondary, false, stream_ref, resource_ref);
  auto tied_id = uint64_column(tied_ids, stream_ref, resource_ref);
  ::cudf::table_view tied_table{
      {tied_a->view(), tied_b->view(), tied_id->view()}};
  std::array<OrderedLimitKey, 2> const tied_order{
      OrderedLimitKey{100, 0, ::cudf::order::ASCENDING,
                      ::cudf::null_order::AFTER},
      OrderedLimitKey{101, 1, ::cudf::order::DESCENDING,
                      ::cudf::null_order::BEFORE}};
  auto const tied = assert_owner_matches(tied_table, tied_order, 5, stream_ref,
                                         resource_ref, 2);
  auto const& tied_actual = tied.ordered;
  auto selected_tied_ids =
      copy_uint64(tied_actual->view().column(2), stream_ref);
  std::sort(selected_tied_ids.begin(), selected_tied_ids.end());
  assert(std::adjacent_find(selected_tied_ids.begin(),
                            selected_tied_ids.end()) ==
         selected_tied_ids.end());
  assert((selected_tied_ids ==
          std::vector<std::uint64_t>{200, 201, 202, 203, 204}));

  std::array<OrderedLimitKey, 1> const invalid_column{
      OrderedLimitKey{10, 3, ::cudf::order::ASCENDING,
                      ::cudf::null_order::BEFORE}};
  OrderedLimitRequest invalid_key{&values, invalid_column, 1};
  expect_status(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, [&] {
    (void)preflight_ordered_limit(invalid_key);
  });

  std::array<OrderedLimitKey, 1> const nullable_key{
      OrderedLimitKey{10, 0, ::cudf::order::ASCENDING,
                      ::cudf::null_order::BEFORE}};
  OrderedLimitRequest null_first{&values, nullable_key, 1};
  auto first_null = execute_ordered_limit(null_first, stream_ref, resource_ref);
  auto first_payload = copy_strings(first_null->view().column(1), stream_ref);
  assert(first_payload.size() == 1 && first_payload.front() == payload[2]);

  auto excessive_limit = request;
  excessive_limit.limit =
      static_cast<std::uint64_t>(
          std::numeric_limits<::cudf::size_type>::max()) +
      1;
  // A bigint LIMIT above the signed row domain is clamped to the input rows.
  auto untruncated =
      execute_ordered_limit(excessive_limit, stream_ref, resource_ref);
  assert(untruncated->num_rows() == values.num_rows());

  auto zero = request;
  zero.limit = 0;
  auto empty = execute_ordered_limit(zero, stream_ref, resource_ref);
  assert(empty->num_columns() == values.num_columns());
  assert(empty->num_rows() == 0);

  // DECIMAL(15,5) is ordered in its native DECIMAL64 type. Fractional
  // distinctions, negatives, ties, scale, and validity remain exact without
  // an Int64 relabel or Float64 cast.
  std::vector<std::int64_t> const decimal_representations{
      123456, -100001, 123456, 0, 999999, 777777};
  std::vector<std::int64_t> const trip_keys{30, 20, 10, 40, 50, 60};
  auto decimal = ::cudf::make_fixed_point_column(
      ::cudf::data_type{::cudf::type_id::DECIMAL64, -5},
      static_cast<::cudf::size_type>(decimal_representations.size()),
      ::cudf::mask_state::ALL_VALID, stream_ref, resource_ref);
  runtime(cudaMemcpyAsync(decimal->mutable_view().head(),
                          decimal_representations.data(),
                          decimal_representations.size() * sizeof(std::int64_t),
                          cudaMemcpyHostToDevice, stream_ref.get()));
  std::vector<::cudf::bitmask_type> decimal_mask(
      (decimal_representations.size() + bits - 1) / bits,
      std::numeric_limits<::cudf::bitmask_type>::max());
  decimal_mask[5 / bits] &=
      ~(::cudf::bitmask_type{1} << static_cast<unsigned>(5 % bits));
  runtime(cudaMemcpyAsync(decimal->mutable_view().null_mask(),
                          decimal_mask.data(),
                          decimal_mask.size() * sizeof(decimal_mask.front()),
                          cudaMemcpyHostToDevice, stream_ref.get()));
  decimal->set_null_count(1);
  auto decimal_trip_key =
      int64_column(trip_keys, false, stream_ref, resource_ref);
  ::cudf::table_view decimal_values_table{
      {decimal->view(), decimal_trip_key->view()}};
  std::array<OrderedLimitKey, 2> const decimal_order{
      OrderedLimitKey{70, 0, ::cudf::order::DESCENDING,
                      ::cudf::null_order::BEFORE},
      OrderedLimitKey{71, 1, ::cudf::order::ASCENDING,
                      ::cudf::null_order::AFTER}};
  OrderedLimitRequest decimal_request{&decimal_values_table, decimal_order, 6};
  auto decimal_result =
      execute_ordered_limit(decimal_request, stream_ref, resource_ref);
  assert((decimal_result->view().column(0).type() ==
          ::cudf::data_type{::cudf::type_id::DECIMAL64, -5}));
  auto actual_decimal = copy_int64(decimal_result->view().column(0), stream_ref);
  auto actual_trip_keys =
      copy_int64(decimal_result->view().column(1), stream_ref);
  auto actual_decimal_mask =
      copy_mask(decimal_result->view().column(0), stream_ref);
  runtime(cudaStreamSynchronize(stream_ref.get()));
  std::array<std::size_t, 6> const decimal_rows{4, 2, 0, 3, 1, 5};
  for (std::size_t output_row = 0; output_row < decimal_rows.size();
       ++output_row) {
    auto const input_row = decimal_rows[output_row];
    assert(actual_trip_keys[output_row] == trip_keys[input_row]);
    assert(valid(actual_decimal_mask, output_row) == (input_row != 5));
    if (input_row != 5)
      assert(actual_decimal[output_row] == decimal_representations[input_row]);
  }

  // A nullable DECIMAL64 cutoff spanning multiple pages preserves its scale,
  // signed representation, validity, secondary-key order, and carried payload.
  std::vector<std::int64_t> const streaming_decimal_representations{
      -900001, 700005, -3, 0, 700005, 42, -900001,
      880000, -900001, 700005, -42, 999999, 100000, -1};
  std::vector<std::int64_t> streaming_decimal_ids(
      streaming_decimal_representations.size());
  std::iota(streaming_decimal_ids.begin(), streaming_decimal_ids.end(), 10);
  std::vector<std::string> streaming_decimal_payload;
  streaming_decimal_payload.reserve(streaming_decimal_ids.size());
  for (auto const id : streaming_decimal_ids) {
    streaming_decimal_payload.push_back("decimal-" + std::to_string(id));
  }
  auto streaming_decimal = ::cudf::make_fixed_point_column(
      ::cudf::data_type{::cudf::type_id::DECIMAL64, -5},
      static_cast<::cudf::size_type>(streaming_decimal_representations.size()),
      ::cudf::mask_state::ALL_VALID, stream_ref, resource_ref);
  runtime(cudaMemcpyAsync(streaming_decimal->mutable_view().head(),
                          streaming_decimal_representations.data(),
                          streaming_decimal_representations.size() *
                              sizeof(std::int64_t),
                          cudaMemcpyHostToDevice, stream_ref.get()));
  std::array<std::size_t, 3> const streaming_decimal_nulls{1, 10, 13};
  set_invalid(*streaming_decimal, streaming_decimal_nulls, stream_ref);
  auto streaming_decimal_id = int64_column(
      streaming_decimal_ids, false, stream_ref, resource_ref);
  auto streaming_decimal_carried = string_column(
      streaming_decimal_payload, stream_ref, resource_ref);
  ::cudf::table_view streaming_decimal_table{
      {streaming_decimal->view(), streaming_decimal_id->view(),
       streaming_decimal_carried->view()}};
  std::array<OrderedLimitKey, 2> const streaming_decimal_order{
      OrderedLimitKey{110, 0, ::cudf::order::DESCENDING,
                      ::cudf::null_order::BEFORE},
      OrderedLimitKey{111, 1, ::cudf::order::ASCENDING,
                      ::cudf::null_order::AFTER}};
  assert(assert_owner_matches(streaming_decimal_table, streaming_decimal_order, 7,
                              stream_ref, resource_ref)
             .telemetry.selection_calls == kSelector);
}
