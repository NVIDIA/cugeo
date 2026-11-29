// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "current_resource_denial.hpp"
#include "flat_key_groups.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/bit.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::FlatKeyGroups;
using cugeo::geometry::cudf::detail::group_flat_keys;

void runtime(cudaError_t status)
{
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
    std::abort();
  }
}

// A key column as the host sees it; strings is used only for STRING.
struct HostColumn final {
  ::cudf::type_id type;
  std::vector<std::uint8_t> bytes;
  std::vector<std::string> strings;
  std::vector<bool> valid;

  [[nodiscard]] std::size_t rows() const { return valid.size(); }
};

template <typename T>
HostColumn fixed(::cudf::type_id type, std::vector<T> const& values,
                 std::vector<bool> valid = {})
{
  HostColumn column{type, {}, {}, valid.empty()
                                      ? std::vector<bool>(values.size(), true)
                                      : std::move(valid)};
  column.bytes.resize(values.size() * sizeof(T));
  if (!values.empty()) {
    std::memcpy(column.bytes.data(), values.data(), column.bytes.size());
  }
  return column;
}

HostColumn strings(std::vector<std::string> values,
                   std::vector<bool> valid = {})
{
  auto const rows = values.size();
  return {::cudf::type_id::STRING, {}, std::move(values),
          valid.empty() ? std::vector<bool>(rows, true) : std::move(valid)};
}

::cudf::data_type type_of(::cudf::type_id id)
{
  return id == ::cudf::type_id::DECIMAL128 ? ::cudf::data_type{id, 0}
                                         : ::cudf::data_type{id};
}

rmm::device_buffer null_mask(HostColumn const& host, ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref resource,
                             ::cudf::size_type& nulls)
{
  constexpr std::size_t kBits = sizeof(::cudf::bitmask_type) * 8;
  std::vector<::cudf::bitmask_type> mask((host.rows() + kBits - 1) / kBits, 0);
  nulls = 0;
  for (std::size_t row = 0; row < host.rows(); ++row) {
    if (host.valid[row]) {
      mask[row / kBits] |= ::cudf::bitmask_type{1} << (row % kBits);
    } else {
      ++nulls;
    }
  }
  if (nulls == 0) return rmm::device_buffer{0, stream, resource};
  mask.resize(::cudf::bitmask_allocation_size_bytes(
                  static_cast<::cudf::size_type>(host.rows())) /
              sizeof(mask[0]));
  rmm::device_buffer device{mask.size() * sizeof(mask[0]), stream, resource};
  runtime(cudaMemcpyAsync(device.data(), mask.data(), device.size(),
                          cudaMemcpyHostToDevice, stream.get()));
  runtime(cudaStreamSynchronize(stream.get()));
  return device;
}

std::unique_ptr<::cudf::column> to_device(HostColumn const& host,
                                        ::cuda::stream_ref stream,
                                        rmm::device_async_resource_ref resource,
                                        bool wide_offsets = false)
{
  auto const rows = static_cast<::cudf::size_type>(host.rows());
  ::cudf::size_type nulls{};
  auto mask = null_mask(host, stream, resource, nulls);
  if (host.type == ::cudf::type_id::STRING) {
    std::vector<std::int64_t> offsets{0};
    std::string chars;
    for (std::size_t row = 0; row < host.rows(); ++row) {
      if (host.valid[row]) chars += host.strings[row];
      offsets.push_back(static_cast<std::int64_t>(chars.size()));
    }
    auto offsets_column = ::cudf::make_fixed_width_column(
        ::cudf::data_type{wide_offsets ? ::cudf::type_id::INT64
                                     : ::cudf::type_id::INT32},
        rows + 1, ::cudf::mask_state::UNALLOCATED, stream, resource);
    if (wide_offsets) {
      runtime(cudaMemcpyAsync(
          offsets_column->mutable_view().data<std::int64_t>(), offsets.data(),
          offsets.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice,
          stream.get()));
    } else {
      std::vector<std::int32_t> narrow(offsets.begin(), offsets.end());
      runtime(cudaMemcpyAsync(
          offsets_column->mutable_view().data<std::int32_t>(), narrow.data(),
          narrow.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
          stream.get()));
      runtime(cudaStreamSynchronize(stream.get()));
    }
    rmm::device_buffer chars_buffer{chars.size(), stream, resource};
    if (!chars.empty()) {
      runtime(cudaMemcpyAsync(chars_buffer.data(), chars.data(), chars.size(),
                              cudaMemcpyHostToDevice, stream.get()));
    }
    runtime(cudaStreamSynchronize(stream.get()));
    return ::cudf::make_strings_column(rows, std::move(offsets_column),
                                     std::move(chars_buffer), nulls,
                                     std::move(mask));
  }
  auto column = ::cudf::make_fixed_width_column(
      type_of(host.type), rows, ::cudf::mask_state::UNALLOCATED,
      stream, resource);
  if (!host.bytes.empty()) {
    runtime(cudaMemcpyAsync(column->mutable_view().head(), host.bytes.data(),
                            host.bytes.size(), cudaMemcpyHostToDevice,
                            stream.get()));
  }
  runtime(cudaStreamSynchronize(stream.get()));
  if (nulls != 0) column->set_null_mask(std::move(mask), nulls);
  return column;
}

// The key of one element as one canonical byte string per equality class.
std::string canonical(HostColumn const& column, std::size_t row)
{
  if (!column.valid[row]) return std::string{"N"};
  std::string out{"V"};
  auto element = [&](std::size_t width) {
    return std::string(
        reinterpret_cast<char const*>(column.bytes.data()) + row * width,
        width);
  };
  switch (column.type) {
    case ::cudf::type_id::STRING:
      return out + std::to_string(column.strings[row].size()) + ":" +
             column.strings[row];
    case ::cudf::type_id::BOOL8:
      return out + (column.bytes[row] != 0 ? "t" : "f");
    case ::cudf::type_id::FLOAT32: {
      float value{};
      std::memcpy(&value, column.bytes.data() + row * 4, 4);
      if (std::isnan(value)) return out + "nan";
      if (value == 0.0F) return out + "zero";
      return out + element(4);
    }
    case ::cudf::type_id::FLOAT64: {
      double value{};
      std::memcpy(&value, column.bytes.data() + row * 8, 8);
      if (std::isnan(value)) return out + "nan";
      if (value == 0.0) return out + "zero";
      return out + element(8);
    }
    default:
      return out + element(::cudf::size_of(type_of(column.type)));
  }
}

struct Expected final {
  std::vector<std::int32_t> labels;
  std::vector<std::int32_t> first_rows;
};

Expected oracle(std::vector<HostColumn> const& columns, std::size_t first,
                std::size_t rows)
{
  Expected expected;
  std::unordered_map<std::string, std::int32_t> groups;
  for (std::size_t row = first; row < first + rows; ++row) {
    std::string key;
    for (auto const& column : columns) {
      auto const part = canonical(column, row);
      key += std::to_string(part.size()) + "|" + part;
    }
    auto const [it, inserted] = groups.emplace(
        key, static_cast<std::int32_t>(expected.first_rows.size()));
    if (inserted) {
      expected.first_rows.push_back(static_cast<std::int32_t>(row - first));
    }
    expected.labels.push_back(it->second);
  }
  return expected;
}

std::vector<std::int32_t> copy_int32(void const* device, std::size_t count,
                                     ::cuda::stream_ref stream)
{
  std::vector<std::int32_t> host(count);
  if (count != 0) {
    runtime(cudaMemcpyAsync(host.data(), device, count * sizeof(host[0]),
                            cudaMemcpyDeviceToHost, stream.get()));
  }
  runtime(cudaStreamSynchronize(stream.get()));
  return host;
}

// Groups rows [first, first + rows) of the columns, the device columns
// sliced to that range, with every current-resource allocation counted.
void check(char const* name, std::vector<HostColumn> const& columns,
           ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
           std::size_t first = 0, std::size_t rows = SIZE_MAX,
           bool wide_offsets = false)
{
  if (rows == SIZE_MAX) rows = columns.front().rows() - first;
  std::vector<std::unique_ptr<::cudf::column>> owned;
  std::vector<::cudf::column_view> views;
  for (auto const& column : columns) {
    owned.push_back(to_device(column, stream, resource, wide_offsets));
    views.push_back(::cudf::slice(owned.back()->view(),
                                {static_cast<::cudf::size_type>(first),
                                 static_cast<::cudf::size_type>(first + rows)},
                                stream)
                        .front());
  }
  auto const expected = oracle(columns, first, rows);
  DenialState denied;
  std::optional<FlatKeyGroups> groups;
  {
    CurrentResourceDenial denial{denied};
    groups = group_flat_keys(::cudf::table_view{views}, stream, resource);
    runtime(cudaStreamSynchronize(stream.get()));
  }
  assert(denied.allocations == 0 && denied.forwarded == 0);
  auto const labels = copy_int32(groups->labels.data(), rows, stream);
  auto const first_rows =
      copy_int32(groups->first_rows.data(), groups->groups, stream);
  if (groups->groups != expected.first_rows.size() ||
      labels != expected.labels || first_rows != expected.first_rows) {
    std::fprintf(stderr, "%s: %zu groups, expected %zu\n", name,
                 static_cast<std::size_t>(groups->groups),
                 expected.first_rows.size());
    std::abort();
  }
  std::printf("%s: %zu rows, %zu groups\n", name, rows,
              expected.first_rows.size());
}

struct Lcg final {
  std::uint64_t state;
  std::uint64_t next()
  {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state >> 11;
  }
};

void floating_keys(::cuda::stream_ref stream,
                   rmm::device_async_resource_ref resource)
{
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  double payload_nan{};
  std::uint64_t const payload_bits = 0x7ff0000000000123ULL;
  std::memcpy(&payload_nan, &payload_bits, sizeof(payload_nan));
  check("float64 NaN, signed zero, NULL",
        {fixed<double>(::cudf::type_id::FLOAT64,
                       {1.5, nan, -0.0, 0.0, -nan, payload_nan, 1.5, 0.0,
                        2.5, nan, -1.5},
                       {true, true, true, true, true, true, true, false,
                        true, true, false})},
        stream, resource);
  auto const nan32 = std::numeric_limits<float>::quiet_NaN();
  check("float32 NaN and signed zero",
        {fixed<float>(::cudf::type_id::FLOAT32,
                      {-0.0F, nan32, 0.0F, -nan32, 3.0F, 3.0F})},
        stream, resource);
}

void multi_column_and_string_keys(::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref resource)
{
  check("strings with NULL and empty",
        {strings({"a", "", "ab", "a", "", "b", "ab", "x", "", "a"},
                 {true, true, true, true, false, true, true, false, false,
                  true})},
        stream, resource);
  // NULL in one column only never matches a row that is valid there.
  std::vector<HostColumn> mixed{
      fixed<std::int32_t>(::cudf::type_id::INT32,
                          {1, 1, 2, 1, 1, 2, 0, 0, 1},
                          {true, true, true, true, true, true, false, false,
                           true}),
      strings({"p", "q", "p", "p", "", "p", "p", "p", "q"},
              {true, true, true, true, false, true, true, true, true}),
      fixed<double>(::cudf::type_id::FLOAT64,
                    {0.0, 1.0, 0.0, -0.0, 5.0, 0.0, 7.0, 7.0, 1.0})};
  check("int32, string, float64", mixed, stream, resource);
  check("sliced int32, string, float64", mixed, stream, resource, 2, 6);
  check("wide string offsets", {strings({"long", "x", "long", "", "x"})},
        stream, resource, 0, SIZE_MAX, true);

  // Strings of shared prefixes and lengths straddling word sizes.
  std::vector<std::string> values;
  Lcg random{7};
  for (int row = 0; row < 3000; ++row) {
    values.push_back(std::string(random.next() % 40, 'k') +
                     static_cast<char>('a' + random.next() % 3));
  }
  check("prefix-sharing strings", {strings(values)}, stream, resource);
}

void bitwise_keys(::cuda::stream_ref stream,
                  rmm::device_async_resource_ref resource)
{
  // Little-endian two's complement words of 1, -1, 2^100, 1, 2^100 + 1, -1.
  std::vector<std::uint64_t> const words{
      1, 0, ~0ULL, ~0ULL, 0, 1ULL << 36, 1, 0, 1, 1ULL << 36, ~0ULL, ~0ULL};
  HostColumn decimal{::cudf::type_id::DECIMAL128, {}, {},
                     std::vector<bool>(words.size() / 2, true)};
  decimal.bytes.resize(words.size() * sizeof(std::uint64_t));
  std::memcpy(decimal.bytes.data(), words.data(), decimal.bytes.size());
  check("decimal128 and bool8",
        {decimal, fixed<std::uint8_t>(::cudf::type_id::BOOL8,
                                      {1, 2, 0, 3, 1, 1})},
        stream, resource);
  check("timestamp and int8",
        {fixed<std::int64_t>(::cudf::type_id::TIMESTAMP_MICROSECONDS,
                             {5, 5, 6, 5, 6}),
         fixed<std::int8_t>(::cudf::type_id::INT8, {-1, -1, -1, 2, -1})},
        stream, resource);
}

void distinct_equal_and_random_keys(::cuda::stream_ref stream,
                                    rmm::device_async_resource_ref resource)
{
  std::vector<std::int64_t> distinct(20000);
  std::vector<std::string> distinct_strings;
  for (std::size_t row = 0; row < distinct.size(); ++row) {
    distinct[row] = static_cast<std::int64_t>(row * 7919 % 20011);
    distinct_strings.push_back(std::to_string(row));
  }
  check("all distinct int64 and strings",
        {fixed<std::int64_t>(::cudf::type_id::INT64, distinct),
         strings(distinct_strings)},
        stream, resource);
  check("all equal strings",
        {strings(std::vector<std::string>(20000, "same"))}, stream, resource);
  check("all NULL", {fixed<std::int64_t>(::cudf::type_id::INT64,
                                          std::vector<std::int64_t>(500, 9),
                                          std::vector<bool>(500, false))},
        stream, resource);
  check("one row", {strings({"only"})}, stream, resource);

  Lcg random{11};
  std::vector<std::int8_t> small(200000);
  std::vector<double> floats(small.size());
  std::vector<bool> valid(small.size());
  std::vector<std::string> words(small.size());
  for (std::size_t row = 0; row < small.size(); ++row) {
    small[row] = static_cast<std::int8_t>(random.next() % 13);
    auto const pick = random.next() % 5;
    floats[row] = pick == 0   ? std::numeric_limits<double>::quiet_NaN()
                  : pick == 1 ? -0.0
                              : static_cast<double>(pick);
    valid[row] = random.next() % 17 != 0;
    words[row] = std::string(random.next() % 3, 'w');
  }
  check("random collisions",
        {fixed<std::int8_t>(::cudf::type_id::INT8, small, valid),
         fixed<double>(::cudf::type_id::FLOAT64, floats), strings(words)},
        stream, resource);
}

void dictionary_keys_are_refused(::cuda::stream_ref stream,
                                 rmm::device_async_resource_ref resource)
{
  auto plain = to_device(fixed<std::int32_t>(::cudf::type_id::INT32, {1, 2, 1}),
                         stream, resource);
  auto dictionary = ::cudf::dictionary::encode(
      plain->view(), ::cudf::data_type{::cudf::type_id::INT32}, stream, resource);
  try {
    (void)group_flat_keys(::cudf::table_view{{dictionary->view()}}, stream,
                          resource);
    std::abort();
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    assert(error.status() == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  }
}

}

int main()
{
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  ::cuda::stream_ref const stream_ref = stream;
  rmm::mr::cuda_memory_resource cuda_resource;
  rmm::device_async_resource_ref const resource{cuda_resource};
  floating_keys(stream_ref, resource);
  multi_column_and_string_keys(stream_ref, resource);
  bitwise_keys(stream_ref, resource);
  distinct_equal_and_random_keys(stream_ref, resource);
  dictionary_keys_are_refused(stream_ref, resource);
  std::puts("flat key groups: ok");
  return 0;
}
