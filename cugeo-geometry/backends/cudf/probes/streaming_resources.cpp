// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone diagnostic: process resource changes occur only during diagnostic setup.
#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
using Stats = rmm::mr::statistics_resource_adaptor;
using Bag = std::map<std::optional<int64_t>, int64_t>;
void require(bool value, char const* message) {
  if (!value) throw std::runtime_error(message);
}
void check(cudaError_t value) {
  if (value != cudaSuccess) throw std::runtime_error(cudaGetErrorString(value));
}
struct ProcessResource {
  Any previous;
  explicit ProcessResource(Stats const& resource)
    : previous{rmm::mr::set_current_device_resource(Any{resource})} {}
  ~ProcessResource() { rmm::mr::set_current_device_resource(std::move(previous)); }
};

auto input(bool second, bool empty, ::cuda::stream_ref stream,
           rmm::device_async_resource_ref mr) {
  auto const rows = empty ? 0 : 4;
  auto keys = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, rows,
                                        ::cudf::mask_state::ALL_VALID, stream, mr);
  auto values = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, rows,
                                          ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (!empty) {
    std::array<int64_t, 4> host_keys = second ? std::array<int64_t, 4>{2, 3, 99, 3}
                                             : std::array<int64_t, 4>{1, 1, 99, 2};
    std::array<int64_t, 4> const host_values{1, 1, 1, 1};
    ::cudf::bitmask_type const valid = 0b1011;
    check(cudaMemcpyAsync(keys->mutable_view().data<int64_t>(), host_keys.data(), sizeof(host_keys),
                          cudaMemcpyHostToDevice, stream.get()));
    check(cudaMemcpyAsync(values->mutable_view().data<int64_t>(), host_values.data(), sizeof(host_values),
                          cudaMemcpyHostToDevice, stream.get()));
    check(cudaMemcpyAsync(keys->mutable_view().null_mask(), &valid, sizeof(valid),
                          cudaMemcpyHostToDevice, stream.get()));
    stream.sync();
    keys->set_null_count(1);
  }
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::move(keys)); columns.push_back(std::move(values));
  return std::make_unique<::cudf::table>(std::move(columns));
}

Bag result_bag(::cudf::groupby::streaming_groupby const& group, ::cuda::stream_ref stream,
               rmm::device_async_resource_ref mr) {
  auto result = group.finalize(stream, mr);
  require(result.first->num_columns() == 1 && result.second.size() == 1 &&
          result.second[0].results.size() == 1, "group result shape");
  auto const keys = result.first->view().column(0);
  auto const counts = result.second[0].results[0]->view();
  require(keys.type().id() == ::cudf::type_id::INT64 && counts.type().id() == ::cudf::type_id::INT64 &&
          counts.null_count() == 0 && keys.size() == counts.size() && keys.size() <= 4,
          "group output types or dimensions");
  std::array<int64_t, 4> host_keys{}, host_counts{};
  ::cudf::bitmask_type valid = ~::cudf::bitmask_type{0};
  if (keys.size() != 0) {
    check(cudaMemcpyAsync(host_keys.data(), keys.data<int64_t>(), sizeof(int64_t)*keys.size(),
                          cudaMemcpyDeviceToHost, stream.get()));
    check(cudaMemcpyAsync(host_counts.data(), counts.data<int64_t>(), sizeof(int64_t)*counts.size(),
                          cudaMemcpyDeviceToHost, stream.get()));
    if (keys.nullable()) check(cudaMemcpyAsync(&valid, keys.null_mask(), sizeof(valid),
                                               cudaMemcpyDeviceToHost, stream.get()));
  }
  stream.sync();
  Bag actual;
  for (int row = 0; row < keys.size(); ++row) {
    auto key = (valid & (::cudf::bitmask_type{1} << row)) ? std::optional<int64_t>{host_keys[row]}
                                                     : std::nullopt;
    require(actual.emplace(key, host_counts[row]).second, "duplicate group output key");
  }
  return actual;
}
}

int main() {
  try {
    check(cudaSetDevice(0));
    Stats current{Any{rmm::mr::cuda_memory_resource{}}};
    ProcessResource owner{current};
    rmm::mr::cuda_memory_resource input_resource;
    rmm::cuda_stream stream;
    auto first = input(false, false, ::cuda::stream_ref{stream}, rmm::device_async_resource_ref{input_resource});
    auto second = input(true, false, ::cuda::stream_ref{stream}, rmm::device_async_resource_ref{input_resource});
    auto empty = input(false, true, ::cuda::stream_ref{stream}, rmm::device_async_resource_ref{input_resource});
    std::vector<::cudf::size_type> indices{0};
    std::vector<::cudf::groupby::streaming_aggregation_request> requests;
    requests.push_back({1, ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>()});
    int cases = 0;
    for (bool include_null : {false, true}) {
      auto policy = include_null ? ::cudf::null_policy::INCLUDE : ::cudf::null_policy::EXCLUDE;
      Bag expected{{1, 2}, {2, 2}, {3, 2}};
      if (include_null) expected.emplace(std::nullopt, 2);
      for (int mode = 0; mode < 3; ++mode) {
        bool saw_success = false;
        for (size_t budget : {size_t{0}, size_t{256}, size_t{512}, size_t{1024}, size_t{4096},
                              size_t{65536}, size_t{1048576}}) {
          Stats query{Any{rmm::mr::cuda_memory_resource{}}};
          rmm::mr::limiting_resource_adaptor limit{Any{query}, budget, 256};
          auto mr = rmm::device_async_resource_ref{limit};
          auto const before = current.get_allocations_counter().total;
          bool rejected = false;
          bool correct = false;
          Bag actual;
          try {
            ::cudf::groupby::streaming_groupby group{indices, requests, 8, policy, mr};
            if (mode == 2) group.aggregate(empty->view(), ::cuda::stream_ref{stream});
            group.aggregate(first->view(), ::cuda::stream_ref{stream});
            if (mode == 1) {
              ::cudf::groupby::streaming_groupby other{indices, requests, 8, policy, mr};
              other.aggregate(second->view(), ::cuda::stream_ref{stream});
              group.merge(other, ::cuda::stream_ref{stream});
            } else {
              group.aggregate(second->view(), ::cuda::stream_ref{stream});
            }
            actual = result_bag(group, ::cuda::stream_ref{stream}, mr);
            correct = actual == expected;
          } catch (std::bad_alloc const&) { rejected = true; }
          stream.synchronize();
          auto const unexpected = current.get_allocations_counter().total - before;
          bool const passed = (rejected || correct) && !(saw_success && rejected) &&
            (budget != 0 || rejected) && unexpected == 0 &&
            query.get_bytes_counter().value == 0 && query.get_allocations_counter().value == 0 &&
            limit.get_allocated_bytes() == 0;
          std::cout << "{\"include_null\":" << (include_null ? "true" : "false")
                    << ",\"mode\":" << mode << ",\"budget\":" << budget
                    << ",\"rejected\":" << (rejected ? "true" : "false")
                    << ",\"values_correct\":" << (correct ? "true" : "false")
                    << ",\"unexpected_current_allocations\":" << unexpected
                    << ",\"peak_requested_bytes\":" << query.get_bytes_counter().peak
                    << ",\"live_bytes\":" << query.get_bytes_counter().value
                    << ",\"live_allocations\":" << query.get_allocations_counter().value
                    << ",\"charged_bytes\":" << limit.get_allocated_bytes()
                    << ",\"result\":[";
          bool comma = false;
          for (auto const& [key, count] : actual) {
            if (comma) std::cout << ',';
            comma = true;
            std::cout << "{\"key\":";
            if (key) std::cout << *key;
            else std::cout << "null";
            std::cout << ",\"count\":" << count << '}';
          }
          std::cout << "],\"passed\":" << (passed ? "true" : "false") << "}\n";
          require(passed, "streaming resource routing, bag, failure or retirement");
          saw_success = saw_success || !rejected;
          ++cases;
        }
        require(saw_success, "no successful groupby within tested budgets");
      }
      Stats query{Any{rmm::mr::cuda_memory_resource{}}};
      auto const before = current.get_allocations_counter().total;
      bool empty_rejected = false;
      {
        ::cudf::groupby::streaming_groupby group{indices, requests, 8, policy,
                                              rmm::device_async_resource_ref{query}};
        group.aggregate(empty->view(), ::cuda::stream_ref{stream});
        try { (void)group.finalize(::cuda::stream_ref{stream}, rmm::device_async_resource_ref{query}); }
        catch (::cudf::logic_error const&) { empty_rejected = true; }
      }
      stream.synchronize();
      require(empty_rejected && query.get_bytes_counter().value == 0 &&
              query.get_allocations_counter().value == 0 &&
              current.get_allocations_counter().total == before, "empty groupby contract or retirement");
      ++cases;
    }
    require(current.get_bytes_counter().value == 0 && current.get_allocations_counter().value == 0,
            "current resource retirement");
    std::cout << "{\"passed\":true,\"qualification\":false,\"cases\":" << cases
              << ",\"empty_finalize_rejections\":2,\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"}; bool comma = false;
    for (std::string line; std::getline(maps, line);) {
      if (comma) std::cout << ',';
      comma = true; std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 0;
  } catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
