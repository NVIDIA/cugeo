// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone diagnostic: the process-current resource is deliberately made unusable.
#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/streaming_hash_join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Any   = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
using Stats = rmm::mr::statistics_resource_adaptor;

void require(bool value, char const* message)
{
  if (!value) { throw std::runtime_error(message); }
}

void runtime(cudaError_t status)
{
  if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}

template <typename Resource>
class ProcessResource final {
 public:
  explicit ProcessResource(Resource const& resource)
    : previous_{rmm::mr::set_current_device_resource(Any{resource})}
  {
  }
  ProcessResource(ProcessResource const&)            = delete;
  ProcessResource& operator=(ProcessResource const&) = delete;
  ~ProcessResource() { rmm::mr::set_current_device_resource(std::move(previous_)); }

 private:
  Any previous_;
};

template <typename T>
std::unique_ptr<::cudf::column> numeric_column(std::vector<T> const& values,
                                             std::vector<bool> const& valid,
                                             ::cudf::type_id type,
                                             ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  auto result = ::cudf::make_numeric_column(
    ::cudf::data_type{type},
    static_cast<::cudf::size_type>(values.size()),
    valid.empty() ? ::cudf::mask_state::UNALLOCATED : ::cudf::mask_state::ALL_VALID,
    stream,
    mr);
  if (!values.empty()) {
    runtime(cudaMemcpyAsync(result->mutable_view().template data<T>(),
                            values.data(),
                            values.size() * sizeof(T),
                            cudaMemcpyHostToDevice,
                            stream.get()));
  }
  if (!valid.empty()) {
    require(valid.size() == values.size(), "numeric validity dimensions");
    std::vector<::cudf::bitmask_type> words((valid.size() + 31) / 32,
                                          ~::cudf::bitmask_type{0});
    ::cudf::size_type null_count = 0;
    for (std::size_t row = 0; row < valid.size(); ++row) {
      if (!valid[row]) {
        words[row / 32] &= ~(::cudf::bitmask_type{1} << (row % 32));
        ++null_count;
      }
    }
    runtime(cudaMemcpyAsync(result->mutable_view().null_mask(),
                            words.data(),
                            words.size() * sizeof(words.front()),
                            cudaMemcpyHostToDevice,
                            stream.get()));
    result->set_null_count(null_count);
  }
  stream.sync();
  return result;
}

std::unique_ptr<::cudf::column> string_column(std::vector<std::string> const& values,
                                            ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  std::vector<::cudf::size_type> offsets(values.size() + 1);
  std::string chars;
  for (std::size_t index = 0; index < values.size(); ++index) {
    chars += values[index];
    offsets[index + 1] = static_cast<::cudf::size_type>(chars.size());
  }
  auto offsets_column = numeric_column(offsets, {}, ::cudf::type_id::INT32, stream, mr);
  rmm::device_buffer chars_buffer(chars.size(), stream, mr);
  if (!chars.empty()) {
    runtime(cudaMemcpyAsync(chars_buffer.data(),
                            chars.data(),
                            chars.size(),
                            cudaMemcpyHostToDevice,
                            stream.get()));
  }
  stream.sync();
  return ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                   std::move(offsets_column),
                                   std::move(chars_buffer),
                                   0,
                                   rmm::device_buffer{});
}

std::unique_ptr<::cudf::column> nullable_string_column(
  std::vector<std::string> const& values,
  std::vector<bool> const& valid,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  require(values.size() == valid.size(), "string validity dimensions");
  std::vector<::cudf::size_type> offsets(values.size() + 1);
  std::string chars;
  for (std::size_t index = 0; index < values.size(); ++index) {
    chars += values[index];
    offsets[index + 1] = static_cast<::cudf::size_type>(chars.size());
  }
  auto offsets_column = numeric_column(offsets, {}, ::cudf::type_id::INT32, stream, mr);
  rmm::device_buffer chars_buffer(chars.size(), stream, mr);
  if (!chars.empty()) {
    runtime(cudaMemcpyAsync(chars_buffer.data(),
                            chars.data(),
                            chars.size(),
                            cudaMemcpyHostToDevice,
                            stream.get()));
  }
  std::vector<::cudf::bitmask_type> words((valid.size() + 31) / 32,
                                        ~::cudf::bitmask_type{0});
  ::cudf::size_type null_count = 0;
  for (std::size_t row = 0; row < valid.size(); ++row) {
    if (!valid[row]) {
      words[row / 32] &= ~(::cudf::bitmask_type{1} << (row % 32));
      ++null_count;
    }
  }
  rmm::device_buffer null_mask(words.size() * sizeof(::cudf::bitmask_type), stream, mr);
  if (!words.empty()) {
    runtime(cudaMemcpyAsync(null_mask.data(),
                            words.data(),
                            words.size() * sizeof(words.front()),
                            cudaMemcpyHostToDevice,
                            stream.get()));
  }
  stream.sync();
  return ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                   std::move(offsets_column),
                                   std::move(chars_buffer),
                                   null_count,
                                   std::move(null_mask));
}

std::unique_ptr<::cudf::table> table(std::vector<std::unique_ptr<::cudf::column>> columns)
{
  return std::make_unique<::cudf::table>(std::move(columns));
}

std::unique_ptr<::cudf::table> table(std::unique_ptr<::cudf::column> column)
{
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::move(column));
  return table(std::move(columns));
}

std::unique_ptr<::cudf::table> table(std::unique_ptr<::cudf::column> first,
                                   std::unique_ptr<::cudf::column> second)
{
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::move(first));
  columns.push_back(std::move(second));
  return table(std::move(columns));
}

template <typename T>
std::vector<T> copy(::cudf::column_view const& column, ::cuda::stream_ref stream)
{
  std::vector<T> result(static_cast<std::size_t>(column.size()));
  if (!result.empty()) {
    runtime(cudaMemcpyAsync(result.data(),
                            column.data<T>(),
                            result.size() * sizeof(T),
                            cudaMemcpyDeviceToHost,
                            stream.get()));
  }
  stream.sync();
  return result;
}

void check_sort(::cudf::table_view input,
                std::vector<::cudf::order> const& directions,
                std::vector<::cudf::null_order> const& nulls,
                std::vector<::cudf::size_type> const& expected,
                ::cuda::stream_ref stream,
                ::cudf::memory_resources mr)
{
  auto order = ::cudf::sorted_order_with_resources(input, directions, nulls, stream, mr);
  require(copy<::cudf::size_type>(order->view(), stream) == expected,
          "explicit sorted order values");
}

void check_partition(::cudf::table_view input,
                     ::cudf::column_view partition_map,
                     ::cuda::stream_ref stream,
                     ::cudf::memory_resources mr)
{
  auto [output, offsets] =
    ::cudf::partition_with_resources(input, partition_map, 2, stream, mr);
  require(offsets == std::vector<::cudf::size_type>{0, 2, 4}, "partition offsets");
  auto ids = copy<std::int64_t>(output->view().column(0), stream);
  std::sort(ids.begin(), ids.begin() + 2);
  std::sort(ids.begin() + 2, ids.end());
  require(ids == std::vector<std::int64_t>{11, 13, 10, 12}, "partition membership");
}

void explicit_partition_sort_cases(rmm::device_async_resource_ref query_mr,
                                   ::cuda::stream_ref stream)
{
  auto temp_mr = query_mr;
  auto ids = numeric_column<std::int64_t>({10, 11, 12, 13},
                                          {},
                                          ::cudf::type_id::INT64,
                                          stream,
                                          query_mr);
  auto map = numeric_column<::cudf::size_type>({1, 0, 1, 0},
                                             {},
                                             ::cudf::type_id::INT32,
                                             stream,
                                             query_mr);
  auto input = table(std::move(ids));
  check_partition(input->view(), map->view(), stream, {query_mr, temp_mr});

  auto numbers = numeric_column<std::int64_t>({2, 1, 0, 1, 2},
                                              {true, true, false, true, true},
                                              ::cudf::type_id::INT64,
                                              stream,
                                              query_mr);
  auto strings = string_column({"b", "z", "a", "a", "a"}, stream, query_mr);
  auto keys    = table(std::move(numbers), std::move(strings));
  auto orders  = std::vector<::cudf::order>{::cudf::order::ASCENDING, ::cudf::order::DESCENDING};
  auto nulls = std::vector<::cudf::null_order>{::cudf::null_order::AFTER, ::cudf::null_order::BEFORE};
  check_sort(keys->view(), orders, nulls, {1, 3, 0, 4, 2}, stream, {query_mr, temp_mr});

  auto empty_ids = numeric_column<std::int64_t>(
    {}, {}, ::cudf::type_id::INT64, stream, query_mr);
  auto empty_map = numeric_column<::cudf::size_type>(
    {}, {}, ::cudf::type_id::INT32, stream, query_mr);
  auto empty_table = table(std::move(empty_ids));
  auto [empty_partition, empty_offsets] = ::cudf::partition_with_resources(
    empty_table->view(), empty_map->view(), 2, stream, {query_mr, temp_mr});
  require(empty_partition->num_rows() == 0 &&
            empty_offsets == std::vector<::cudf::size_type>{0, 0, 0},
          "empty partition contract");
  auto empty_strings = string_column({}, stream, query_mr);
  auto empty_numbers = numeric_column<std::int64_t>(
    {}, {}, ::cudf::type_id::INT64, stream, query_mr);
  auto empty_keys = table(std::move(empty_numbers), std::move(empty_strings));
  check_sort(empty_keys->view(), orders, nulls, {}, stream, {query_mr, temp_mr});
}

void legacy_forwarding_cases(rmm::device_async_resource_ref query_mr,
                             ::cuda::stream_ref stream)
{
  auto ids = numeric_column<std::int64_t>({10, 11, 12, 13},
                                          {},
                                          ::cudf::type_id::INT64,
                                          stream,
                                          query_mr);
  auto map = numeric_column<::cudf::size_type>({1, 0, 1, 0},
                                             {},
                                             ::cudf::type_id::INT32,
                                             stream,
                                             query_mr);
  auto input = table(std::move(ids));
  bool partition_rejected = false;
  try {
    (void)::cudf::partition(input->view(), map->view(), 2, stream, query_mr);
  } catch (std::bad_alloc const&) {
    partition_rejected = true;
  }
  require(partition_rejected, "legacy partition no longer forwards scratch to current MR");

  auto numbers = numeric_column<std::int64_t>(
    {2, 1, 0}, {true, true, false}, ::cudf::type_id::INT64, stream, query_mr);
  auto strings = string_column({"b", "z", "a"}, stream, query_mr);
  auto keys    = table(std::move(numbers), std::move(strings));
  bool sort_rejected = false;
  try {
    (void)::cudf::sorted_order(keys->view(),
                             {::cudf::order::ASCENDING, ::cudf::order::DESCENDING},
                             {::cudf::null_order::AFTER, ::cudf::null_order::BEFORE},
                             stream,
                             query_mr);
  } catch (std::bad_alloc const&) {
    sort_rejected = true;
  }
  require(sort_rejected, "legacy sorted_order no longer forwards scratch to current MR");
  stream.sync();
}

void bounded_join_cases(Stats& query, ::cuda::stream_ref stream)
{
  auto query_mr = rmm::device_async_resource_ref{query};
  Stats temporary{Any{rmm::mr::cuda_memory_resource{}}};
  auto temp_mr = rmm::device_async_resource_ref{temporary};
  auto right_column = numeric_column<std::int64_t>(
    {1, 1, 1}, {}, ::cudf::type_id::INT64, stream, query_mr);
  auto right = table(std::move(right_column));
  std::array<::cudf::size_type, 1> const key_indices{0};
  ::cudf::streaming_hash_join join{right->view(),
                                 std::span<::cudf::size_type const>{key_indices},
                                 3,
                                 1,
                                 ::cudf::nullable_join::NO,
                                 ::cudf::null_equality::EQUAL,
                                 0.5,
                                 stream,
                                 ::cudf::memory_resources{query_mr, temp_mr}};
  join.insert(right->view(), stream);
  stream.sync();

  auto no_match_column = numeric_column<std::int64_t>(
    {2}, {}, ::cudf::type_id::INT64, stream, query_mr);
  auto no_match = table(std::move(no_match_column));
  auto const no_match_total = query.get_allocations_counter().total;
  {
    auto result = join.inner_join_with_max_output_size(
      no_match->view(), 0, stream, {query_mr, temp_mr});
    require(result.first->size() == 0 && result.second.first->size() == 0 &&
              result.second.second->size() == 0,
            "cap zero no-match");
  }
  stream.sync();
  require(query.get_allocations_counter().total == no_match_total + 1,
          "cap-zero no-match allocated beyond the bounded CUCO count counter");

  auto left_column = numeric_column<std::int64_t>(
    {1, 1}, {}, ::cudf::type_id::INT64, stream, query_mr);
  auto left = table(std::move(left_column));
  auto const baseline_bytes       = query.get_bytes_counter().value;
  auto const baseline_allocations = query.get_allocations_counter().value;
  auto reject = [&](std::size_t cap) {
    auto const total_before = query.get_allocations_counter().total;
    bool rejected = false;
    try {
      (void)join.inner_join_with_max_output_size(
        left->view(), cap, stream, {query_mr, temp_mr});
    } catch (std::overflow_error const&) {
      rejected = true;
    }
    stream.sync();
    require(rejected, "bounded join accepted an undersized cap");
    require(query.get_bytes_counter().value == baseline_bytes &&
              query.get_allocations_counter().value == baseline_allocations,
            "bounded join rejection left resource residue");
    require(query.get_allocations_counter().total == total_before + 1,
            "bounded join rejection allocated result maps before enforcing the cap");
  };
  reject(0);
  reject(5);

  for (std::size_t cap : {std::size_t{6}, std::size_t{7}}) {
    {
      auto result = join.inner_join_with_max_output_size(
        left->view(), cap, stream, {query_mr, temp_mr});
      require(result.first->size() == 6 && result.second.first->size() == 6 &&
                result.second.second->size() == 6,
              "bounded join exact/over-cap result size");
    }
    stream.sync();
    require(query.get_bytes_counter().value == baseline_bytes &&
              query.get_allocations_counter().value == baseline_allocations,
            "bounded join success left resource residue");
  }
  require(temporary.get_bytes_counter().value == 0 &&
            temporary.get_allocations_counter().value == 0,
          "bounded join temporary resource residue");
}

void nullable_join_schema_case(Stats& query, ::cuda::stream_ref stream)
{
  auto query_mr = rmm::device_async_resource_ref{query};
  auto right_column = numeric_column<std::int64_t>(
    {1, 2}, {true, false}, ::cudf::type_id::INT64, stream, query_mr);
  auto right = table(std::move(right_column));
  std::array<::cudf::size_type, 1> const key_indices{0};
  auto const baseline_bytes       = query.get_bytes_counter().value;
  auto const baseline_allocations = query.get_allocations_counter().value;
  {
    ::cudf::streaming_hash_join join{right->view(),
                                   std::span<::cudf::size_type const>{key_indices},
                                   2,
                                   1,
                                   ::cudf::nullable_join::YES,
                                   ::cudf::null_equality::EQUAL,
                                   0.5,
                                   stream,
                                   ::cudf::memory_resources{query_mr, query_mr}};
  }
  stream.sync();
  require(query.get_bytes_counter().value == baseline_bytes &&
            query.get_allocations_counter().value == baseline_allocations,
          "nullable streaming-join schema construction left resource residue");
}

void row_preprocessing_cases(Stats& output, Stats& temporary, ::cuda::stream_ref stream)
{
  auto output_mr = rmm::device_async_resource_ref{output};
  auto temp_mr   = rmm::device_async_resource_ref{temporary};
  auto const output_baseline_bytes       = output.get_bytes_counter().value;
  auto const output_baseline_allocations = output.get_allocations_counter().value;
  auto const temp_baseline_bytes         = temporary.get_bytes_counter().value;
  auto const temp_baseline_allocations   = temporary.get_allocations_counter().value;

  {
    auto right_nullable = numeric_column<std::int64_t>(
      {1, 2, 3}, {true, false, true}, ::cudf::type_id::INT64, stream, output_mr);
    auto right_fixed = numeric_column<std::int64_t>(
      {10, 20, 30}, {}, ::cudf::type_id::INT64, stream, output_mr);
    auto right = table(std::move(right_nullable), std::move(right_fixed));
    std::array<::cudf::size_type, 2> const key_indices{0, 1};
    ::cudf::streaming_hash_join join{right->view(),
                                   std::span<::cudf::size_type const>{key_indices},
                                   3,
                                   1,
                                   ::cudf::nullable_join::YES,
                                   ::cudf::null_equality::UNEQUAL,
                                   0.5,
                                   stream,
                                   ::cudf::memory_resources{output_mr, temp_mr}};
    auto const temp_total_before = temporary.get_allocations_counter().total;
    join.insert(right->view(), stream);
    stream.sync();
    require(temporary.get_allocations_counter().total > temp_total_before,
            "NULL-UNEQUAL insert did not use the temporary resource");
    require(temporary.get_bytes_counter().value == temp_baseline_bytes &&
              temporary.get_allocations_counter().value == temp_baseline_allocations,
            "NULL-UNEQUAL insert left temporary residue");
    auto result = join.inner_join_with_max_output_size(
      right->view(), 2, stream, ::cudf::memory_resources{output_mr, temp_mr});
    require(result.first->size() == 2 && result.second.first->size() == 2 &&
              result.second.second->size() == 2,
            "NULL-UNEQUAL join retained a null-key match");
  }
  stream.sync();

  {
    auto right_name = nullable_string_column(
      {"alpha", "name-null", "beta"}, {true, false, true}, stream, output_mr);
    auto right = table(std::move(right_name));
    std::array<::cudf::size_type, 1> const key_indices{0};
    ::cudf::streaming_hash_join join{right->view(),
                                   std::span<::cudf::size_type const>{key_indices},
                                   3,
                                   1,
                                   ::cudf::nullable_join::YES,
                                   ::cudf::null_equality::EQUAL,
                                   0.5,
                                   stream,
                                   ::cudf::memory_resources{output_mr, temp_mr}};
    auto const temp_total_before = temporary.get_allocations_counter().total;
    join.insert(right->view(), stream);
    auto result = join.inner_join_with_max_output_size(
      right->view(), 3, stream, ::cudf::memory_resources{output_mr, temp_mr});
    require(result.first->size() == 3 && result.second.first->size() == 3 &&
              result.second.second->size() == 3,
            "dirty-null NULL-EQUAL join did not preserve the null match");
    stream.sync();
    require(temporary.get_allocations_counter().total > temp_total_before,
            "nullable-string join did not use the temporary resource");
  }
  stream.sync();

  {
    auto keys = nullable_string_column({"alpha", "name-null", "alpha", "beta"},
                                       {true, false, true, true},
                                       stream,
                                       output_mr);
    auto batch = table(std::move(keys));
    std::vector<::cudf::size_type> key_indices{0};
    std::vector<::cudf::groupby::streaming_aggregation_request> requests;
    requests.push_back({0,
                        ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(
                          ::cudf::null_policy::INCLUDE)});
    ::cudf::groupby::streaming_groupby grouping{
      key_indices, requests, 4, ::cudf::null_policy::INCLUDE, temp_mr};
    grouping.aggregate(batch->view(), stream);
    auto next_keys = nullable_string_column(
      {"gamma", "alpha"}, {true, true}, stream, output_mr);
    auto next_batch = table(std::move(next_keys));
    grouping.aggregate(next_batch->view(), stream);
    auto finalized =
      grouping.finalize(stream, ::cudf::memory_resources{output_mr, temp_mr});
    require(finalized.first->num_rows() == 4 && finalized.second.size() == 1 &&
              finalized.second.front().results.size() == 1,
            "nullable-string streaming groupby shape");
    require(finalized.second.front().results.front()->type().id() == ::cudf::type_id::INT32,
            "nullable-string streaming groupby count type");
    auto counts =
      copy<::cudf::size_type>(finalized.second.front().results.front()->view(), stream);
    std::sort(counts.begin(), counts.end());
    require(counts == std::vector<::cudf::size_type>{1, 1, 1, 3},
            "nullable-string streaming groupby counts");

    ::cudf::strings_column_view const finalized_keys{finalized.first->view().column(0)};
    auto const offsets = copy<::cudf::size_type>(finalized_keys.offsets(), stream);
    std::vector<::cudf::bitmask_type> validity(
      (static_cast<std::size_t>(finalized_keys.size()) + 31) / 32);
    runtime(cudaMemcpyAsync(validity.data(),
                            finalized_keys.null_mask(),
                            validity.size() * sizeof(validity.front()),
                            cudaMemcpyDeviceToHost,
                            stream.get()));
    stream.sync();
    bool saw_null = false;
    for (::cudf::size_type row = 0; row < finalized_keys.size(); ++row) {
      if ((validity[static_cast<std::size_t>(row) / 32] &
           (::cudf::bitmask_type{1} << (row % 32))) == 0) {
        saw_null = true;
        require(offsets[static_cast<std::size_t>(row)] ==
                  offsets[static_cast<std::size_t>(row) + 1],
                "finalized dirty-null string key retained hidden bytes");
      }
    }
    require(saw_null, "finalized nullable-string keys lost the null group");
  }
  stream.sync();

  {
    auto keys = numeric_column<std::int32_t>(
      {1, 1, 2}, {}, ::cudf::type_id::INT32, stream, output_mr);
    auto values = numeric_column<std::int32_t>(
      {9, 4, 8}, {false, true, false}, ::cudf::type_id::INT32, stream, output_mr);
    auto batch = table(std::move(keys), std::move(values));
    std::vector<::cudf::size_type> key_indices{0};
    std::vector<::cudf::groupby::streaming_aggregation_request> requests;
    requests.push_back(
      {1, ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>()});
    ::cudf::groupby::streaming_groupby grouping{
      key_indices, requests, 3, ::cudf::null_policy::INCLUDE, temp_mr};
    grouping.aggregate(batch->view(), stream);
    auto finalized =
      grouping.finalize(stream, ::cudf::memory_resources{output_mr, temp_mr});
    require(finalized.second.size() == 1 &&
              finalized.second.front().results.size() == 1 &&
              finalized.second.front().results.front()->nullable() &&
              finalized.second.front().results.front()->null_count() == 1,
            "nullable aggregate finalization null count");
  }
  stream.sync();
  require(output.get_bytes_counter().value == output_baseline_bytes &&
            output.get_allocations_counter().value == output_baseline_allocations &&
            temporary.get_bytes_counter().value == temp_baseline_bytes &&
            temporary.get_allocations_counter().value == temp_baseline_allocations,
          "row preprocessing left resource residue");
}

void row_preprocessing_legacy_cases(rmm::device_async_resource_ref query_mr,
                                    ::cuda::stream_ref stream)
{
  auto first = numeric_column<std::int64_t>(
    {1, 2}, {true, false}, ::cudf::type_id::INT64, stream, query_mr);
  auto second = numeric_column<std::int64_t>(
    {3, 4}, {true, true}, ::cudf::type_id::INT64, stream, query_mr);
  auto masks = table(std::move(first), std::move(second));
  bool bitmask_rejected = false;
  try {
    (void)::cudf::bitmask_and(masks->view(), stream, query_mr);
  } catch (std::bad_alloc const&) {
    bitmask_rejected = true;
  }
  require(bitmask_rejected, "legacy bitmask_and no longer uses current scratch");

  auto dirty = nullable_string_column(
    {"alpha", "name-null"}, {true, false}, stream, query_mr);
  bool dirty_check_rejected = false;
  try {
    (void)::cudf::has_nonempty_nulls(dirty->view(), stream);
  } catch (std::bad_alloc const&) {
    dirty_check_rejected = true;
  }
  require(dirty_check_rejected, "legacy nonempty-null check no longer uses current scratch");

  auto legacy_keys = nullable_string_column(
    {"alpha", "name-null", "alpha"}, {true, false, true}, stream, query_mr);
  auto legacy_batch = table(std::move(legacy_keys));
  std::vector<::cudf::size_type> key_indices{0};
  std::vector<::cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back({0,
                      ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(
                        ::cudf::null_policy::INCLUDE)});
  ::cudf::groupby::streaming_groupby grouping{
    key_indices, requests, 3, ::cudf::null_policy::INCLUDE, query_mr};
  grouping.aggregate(legacy_batch->view(), stream);
  bool finalize_rejected = false;
  try {
    (void)grouping.finalize(stream, query_mr);
  } catch (std::bad_alloc const&) {
    finalize_rejected = true;
  }
  require(finalize_rejected, "legacy streaming-groupby finalize no longer uses current scratch");
}

void concurrent_cases()
{
  std::array<std::exception_ptr, 2> errors{};
  std::array<std::thread, 2> threads;
  for (int index = 0; index < 2; ++index) {
    threads[index] = std::thread([&, index] {
      try {
        runtime(cudaSetDevice(0));
        rmm::cuda_stream stream;
        Stats query{Any{rmm::mr::cuda_memory_resource{}}};
        Stats temporary{Any{rmm::mr::cuda_memory_resource{}}};
        explicit_partition_sort_cases(rmm::device_async_resource_ref{query}, stream);
        row_preprocessing_cases(query, temporary, stream);
        stream.synchronize();
        require(query.get_bytes_counter().value == 0 &&
                  query.get_allocations_counter().value == 0 &&
                  temporary.get_bytes_counter().value == 0 &&
                  temporary.get_allocations_counter().value == 0,
                "concurrent explicit-resource residue");
      } catch (...) {
        errors[index] = std::current_exception();
      }
    });
  }
  for (auto& thread : threads) { thread.join(); }
  for (auto const& error : errors) {
    if (error) { std::rethrow_exception(error); }
  }
}
}  // namespace

int main()
{
  try {
    runtime(cudaSetDevice(0));
    Stats process_upstream{Any{rmm::mr::cuda_memory_resource{}}};
    rmm::mr::limiting_resource_adaptor zero_current{Any{process_upstream}, 0, 256};
    ProcessResource process_owner{zero_current};

    rmm::cuda_stream stream;
    Stats query{Any{rmm::mr::cuda_memory_resource{}}};
    Stats temporary{Any{rmm::mr::cuda_memory_resource{}}};
    auto query_mr = rmm::device_async_resource_ref{query};
    explicit_partition_sort_cases(query_mr, stream);
    legacy_forwarding_cases(query_mr, stream);
    nullable_join_schema_case(query, stream);
    bounded_join_cases(query, stream);
    row_preprocessing_cases(query, temporary, stream);
    row_preprocessing_legacy_cases(query_mr, stream);
    stream.synchronize();
    require(query.get_bytes_counter().value == 0 &&
              query.get_allocations_counter().value == 0 &&
              temporary.get_bytes_counter().value == 0 &&
              temporary.get_allocations_counter().value == 0,
            "serial explicit-resource residue");
    concurrent_cases();
    require(process_upstream.get_allocations_counter().total == 0 &&
              process_upstream.get_bytes_counter().total == 0 &&
              zero_current.get_allocated_bytes() == 0,
            "an allocation reached the zero-budget process-current resource");

    std::cout << "{\"passed\":true,\"qualification\":false,"
                 "\"partition\":true,\"mixed_nullable_string_sort\":true,"
                 "\"legacy_forwarding\":true,\"concurrent\":true,"
                 "\"empty\":true,\"nullable_join_schema\":true,\"bounded_join\":true,"
                 "\"row_preprocessing\":true,\"dirty_null_string\":true,"
                 "\"null_equal_group_join\":true,\"null_unequal_insert\":true,"
                 "\"current_allocations\":0,\"live_query_bytes\":0}\n";
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
