// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Process-owned diagnostic: concurrent queries never replace the current resource.
#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda_runtime_api.h>

#include <array>
#include <barrier>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <latch>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Any   = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
using Stats = rmm::mr::statistics_resource_adaptor;
using Bag   = std::map<std::optional<int64_t>, int64_t>;

constexpr int query_iterations = 32;

void require(bool value, char const* message)
{
  if (!value) { throw std::runtime_error(message); }
}

void check(cudaError_t value)
{
  if (value != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(value)); }
}

struct ProcessResource {
  Any previous;

  explicit ProcessResource(Stats const& resource)
    : previous{rmm::mr::set_current_device_resource(Any{resource})}
  {
  }

  ~ProcessResource() { rmm::mr::set_current_device_resource(std::move(previous)); }
};

struct CaseResult {
  int query{};
  int iteration{};
  bool include_null{};
  size_t budget{};
  bool rejected{};
  bool values_correct{};
  int64_t live_bytes{};
  int64_t live_allocations{};
  size_t charged_bytes{};
  Bag result{};
};

auto input(int query,
           bool second,
           ::cuda::stream_ref stream,
           rmm::device_async_resource_ref mr)
{
  constexpr ::cudf::size_type rows = 4;
  auto keys = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64},
                                        rows,
                                        ::cudf::mask_state::ALL_VALID,
                                        stream,
                                        mr);
  auto values = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64},
                                          rows,
                                          ::cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);
  auto const base = int64_t{10 + query * 100};
  std::array<int64_t, rows> const host_keys = second
                                                ? std::array<int64_t, rows>{base + 10,
                                                                            base + 20,
                                                                            base + 99,
                                                                            base + 20}
                                                : std::array<int64_t, rows>{base,
                                                                            base,
                                                                            base + 99,
                                                                            base + 10};
  std::array<int64_t, rows> const host_values{1, 1, 1, 1};
  ::cudf::bitmask_type const valid = 0b1011;
  check(cudaMemcpyAsync(keys->mutable_view().data<int64_t>(),
                        host_keys.data(),
                        sizeof(host_keys),
                        cudaMemcpyHostToDevice,
                        stream.get()));
  check(cudaMemcpyAsync(values->mutable_view().data<int64_t>(),
                        host_values.data(),
                        sizeof(host_values),
                        cudaMemcpyHostToDevice,
                        stream.get()));
  check(cudaMemcpyAsync(keys->mutable_view().null_mask(),
                        &valid,
                        sizeof(valid),
                        cudaMemcpyHostToDevice,
                        stream.get()));
  stream.sync();
  keys->set_null_count(1);

  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::move(keys));
  columns.push_back(std::move(values));
  return std::make_unique<::cudf::table>(std::move(columns));
}

Bag expected_bag(int query, bool include_null)
{
  auto const base = int64_t{10 + query * 100};
  Bag expected{{base, 2}, {base + 10, 2}, {base + 20, 2}};
  if (include_null) { expected.emplace(std::nullopt, 2); }
  return expected;
}

Bag result_bag(::cudf::groupby::streaming_groupby const& group,
               ::cuda::stream_ref stream,
               rmm::device_async_resource_ref mr)
{
  auto result = group.finalize(stream, mr);
  require(result.first->num_columns() == 1 && result.second.size() == 1 &&
            result.second[0].results.size() == 1,
          "group result shape");
  auto const keys   = result.first->view().column(0);
  auto const counts = result.second[0].results[0]->view();
  require(keys.type().id() == ::cudf::type_id::INT64 &&
            counts.type().id() == ::cudf::type_id::INT64 && counts.null_count() == 0 &&
            keys.size() == counts.size() && keys.size() <= 4,
          "group output types or dimensions");

  std::array<int64_t, 4> host_keys{};
  std::array<int64_t, 4> host_counts{};
  ::cudf::bitmask_type valid = ~::cudf::bitmask_type{0};
  if (keys.size() != 0) {
    check(cudaMemcpyAsync(host_keys.data(),
                          keys.data<int64_t>(),
                          sizeof(int64_t) * keys.size(),
                          cudaMemcpyDeviceToHost,
                          stream.get()));
    check(cudaMemcpyAsync(host_counts.data(),
                          counts.data<int64_t>(),
                          sizeof(int64_t) * counts.size(),
                          cudaMemcpyDeviceToHost,
                          stream.get()));
    if (keys.nullable()) {
      check(cudaMemcpyAsync(&valid,
                            keys.null_mask(),
                            sizeof(valid),
                            cudaMemcpyDeviceToHost,
                            stream.get()));
    }
  }
  stream.sync();

  Bag actual;
  for (::cudf::size_type row = 0; row < keys.size(); ++row) {
    auto key = (valid & (::cudf::bitmask_type{1} << row)) != 0
                 ? std::optional<int64_t>{host_keys[row]}
                 : std::nullopt;
    require(actual.emplace(key, host_counts[row]).second, "duplicate group output key");
  }
  return actual;
}

void print_bag(Bag const& bag)
{
  bool comma = false;
  for (auto const& [key, count] : bag) {
    if (comma) { std::cout << ','; }
    comma = true;
    std::cout << "{\"key\":";
    if (key) {
      std::cout << *key;
    } else {
      std::cout << "null";
    }
    std::cout << ",\"count\":" << count << '}';
  }
}
}  // namespace

int main()
{
  try {
    check(cudaSetDevice(0));
    Stats current{Any{rmm::mr::cuda_memory_resource{}}};
    ProcessResource owner{current};
    std::barrier ready{3};
    std::latch queries_finished{2};
    std::array<std::exception_ptr, 3> errors{};
    std::array<std::vector<CaseResult>, 2> cases{};
    std::array<int, 2> successes{};
    std::array<int, 2> rejections{};
    std::array<int64_t, 2> peaks{};

    auto query = [&](int index) {
      bool entered = false;
      try {
        check(cudaSetDevice(0));
        rmm::cuda_stream stream;
        rmm::mr::cuda_memory_resource input_resource;
        Stats query_resource{Any{rmm::mr::cuda_memory_resource{}}};
        auto first = input(index,
                           false,
                           ::cuda::stream_ref{stream},
                           rmm::device_async_resource_ref{input_resource});
        auto second = input(index,
                            true,
                            ::cuda::stream_ref{stream},
                            rmm::device_async_resource_ref{input_resource});
        std::vector<::cudf::size_type> indices{0};
        std::vector<::cudf::groupby::streaming_aggregation_request> requests;
        requests.push_back({1, ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>()});
        bool const include_null = index == 1;
        auto const policy = include_null ? ::cudf::null_policy::INCLUDE : ::cudf::null_policy::EXCLUDE;
        auto const expected = expected_bag(index, include_null);
        cases[index].reserve(query_iterations);
        entered = true;
        ready.arrive_and_wait();

        for (int iteration = 0; iteration < query_iterations; ++iteration) {
          bool const reject = index == 1 && iteration % 2 == 0;
          size_t const budget = reject ? size_t{0} : size_t{1048576};
          rmm::mr::limiting_resource_adaptor limit{Any{query_resource}, budget, 256};
          auto mr = rmm::device_async_resource_ref{limit};
          bool rejected = false;
          bool correct  = false;
          Bag actual;
          try {
            ::cudf::groupby::streaming_groupby group{indices, requests, 8, policy, mr};
            group.aggregate(first->view(), ::cuda::stream_ref{stream});
            group.aggregate(second->view(), ::cuda::stream_ref{stream});
            actual  = result_bag(group, ::cuda::stream_ref{stream}, mr);
            correct = actual == expected;
          } catch (std::bad_alloc const&) {
            rejected = true;
          }
          stream.synchronize();

          auto const live_bytes       = query_resource.get_bytes_counter().value;
          auto const live_allocations = query_resource.get_allocations_counter().value;
          auto const charged_bytes    = limit.get_allocated_bytes();
          require(rejected == reject, "concurrent groupby allocation outcome");
          require((rejected || correct) && live_bytes == 0 && live_allocations == 0 &&
                    charged_bytes == 0,
                  "concurrent groupby result or resource retirement");
          cases[index].push_back(CaseResult{index,
                                            iteration,
                                            include_null,
                                            budget,
                                            rejected,
                                            correct,
                                            live_bytes,
                                            live_allocations,
                                            charged_bytes,
                                            std::move(actual)});
          if (rejected) {
            ++rejections[index];
          } else {
            ++successes[index];
          }
        }
        peaks[index] = query_resource.get_bytes_counter().peak;
      } catch (...) {
        errors[index] = std::current_exception();
        if (!entered) { ready.arrive_and_drop(); }
      }
      queries_finished.count_down();
    };

    auto unrelated = [&] {
      bool entered = false;
      try {
        check(cudaSetDevice(0));
        rmm::cuda_stream stream;
        // This current-resource allocation remains live while both queries execute.
        rmm::device_buffer held{4096, ::cuda::stream_ref{stream}};
        check(cudaMemsetAsync(held.data(), 0x5a, held.size(), stream.value()));
        stream.synchronize();
        entered = true;
        ready.arrive_and_wait();
        queries_finished.wait();
        std::array<unsigned char, 4096> result{};
        check(cudaMemcpyAsync(result.data(),
                              held.data(),
                              result.size(),
                              cudaMemcpyDeviceToHost,
                              stream.value()));
        stream.synchronize();
        for (auto value : result) {
          require(value == 0x5a, "unrelated current-resource allocation was modified");
        }
      } catch (...) {
        errors[2] = std::current_exception();
        if (!entered) { ready.arrive_and_drop(); }
      }
    };

    {
      std::jthread first{query, 0};
      std::jthread second{query, 1};
      std::jthread other{unrelated};
    }
    for (auto const& error : errors) {
      if (error) { std::rethrow_exception(error); }
    }

    require(cases[0].size() == query_iterations && cases[1].size() == query_iterations,
            "concurrent groupby case count");
    require(successes == std::array<int, 2>{query_iterations, query_iterations / 2} &&
              rejections == std::array<int, 2>{0, query_iterations / 2},
            "concurrent groupby query domain");
    require(peaks[0] > 0 && peaks[1] > 0,
            "concurrent groupbys did not allocate through explicit resources");
    auto const bytes       = current.get_bytes_counter();
    auto const allocations = current.get_allocations_counter();
    require(allocations.total == 1 && bytes.total == 4096 && allocations.value == 0 &&
              bytes.value == 0,
            "unexpected current-resource use");

    for (int query_index = 0; query_index < 2; ++query_index) {
      for (auto const& result : cases[query_index]) {
        std::cout << "{\"query\":" << result.query << ",\"iteration\":" << result.iteration
                  << ",\"include_null\":" << (result.include_null ? "true" : "false")
                  << ",\"budget\":" << result.budget
                  << ",\"rejected\":" << (result.rejected ? "true" : "false")
                  << ",\"values_correct\":" << (result.values_correct ? "true" : "false")
                  << ",\"live_bytes\":" << result.live_bytes
                  << ",\"live_allocations\":" << result.live_allocations
                  << ",\"charged_bytes\":" << result.charged_bytes << ",\"result\":[";
        print_bag(result.result);
        std::cout << "],\"passed\":true}\n";
      }
    }
    std::cout << "{\"passed\":true,\"qualification\":false,\"query_calls\":"
              << query_iterations * 2 << ",\"successes\":" << successes[0] + successes[1]
              << ",\"rejections\":" << rejections[0] + rejections[1]
              << ",\"current_total_allocations\":" << allocations.total
              << ",\"current_total_bytes\":" << bytes.total
              << ",\"current_live_bytes\":" << bytes.value
              << ",\"unrelated_buffer_preserved\":true,\"query_peak_requested_bytes\":["
              << peaks[0] << ',' << peaks[1] << "],\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"};
    bool comma = false;
    for (std::string line; std::getline(maps, line);) {
      if (comma) { std::cout << ','; }
      comma = true;
      std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
