// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exercise cumulative Int64 SUM-of-ones beyond INT32_MAX with bounded tables.
#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok, char const* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}

int main() {
  try {
    check(cudaSetDevice(0));
    rmm::cuda_stream stream;
    rmm::mr::cuda_memory_resource resource;
    rmm::device_async_resource_ref mr{resource};
    constexpr ::cudf::size_type batch_rows = 1 << 20;
    constexpr int full_batches = 2048;
    constexpr ::cudf::size_type tail_rows = 7;
    constexpr int64_t expected = int64_t{batch_rows} * full_batches + tail_rows;
    static_assert(expected > INT32_MAX && int64_t{batch_rows} * 2 <= INT32_MAX);
    auto keys = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, batch_rows,
                                          ::cudf::mask_state::UNALLOCATED, ::cuda::stream_ref{stream}, mr);
    auto ones = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, batch_rows,
                                          ::cudf::mask_state::UNALLOCATED, ::cuda::stream_ref{stream}, mr);
    std::vector<int64_t> const host_ones(batch_rows, 1);
    check(cudaMemcpyAsync(keys->mutable_view().data<int64_t>(), host_ones.data(),
                          host_ones.size()*sizeof(int64_t), cudaMemcpyHostToDevice, stream.value()));
    check(cudaMemcpyAsync(ones->mutable_view().data<int64_t>(), host_ones.data(),
                          host_ones.size()*sizeof(int64_t), cudaMemcpyHostToDevice, stream.value()));
    stream.synchronize();
    std::vector<::cudf::groupby::streaming_aggregation_request> requests;
    requests.push_back({1, ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>()});
    std::vector<::cudf::size_type> const key_indices{0};
    ::cudf::groupby::streaming_groupby group{key_indices, requests, batch_rows, ::cudf::null_policy::INCLUDE};
    ::cudf::table_view batch{{keys->view(), ones->view()}};
    for (int i=0; i<full_batches; ++i) {
      group.aggregate(batch, ::cuda::stream_ref{stream});
      if ((i+1)%256 == 0) {
        stream.synchronize();
        std::cout << "{\"completed_batches\":" << i+1 << ",\"input_rows\":"
                  << int64_t{i+1} * batch_rows << "}\n" << std::flush;
      }
    }
    std::vector<::cudf::size_type> range{0, tail_rows};
    auto tail = ::cudf::slice(batch, range, ::cuda::stream_ref{stream}).front();
    group.aggregate(tail, ::cuda::stream_ref{stream});
    auto result = group.finalize(::cuda::stream_ref{stream}, mr);
    require(result.first->num_rows() == 1 && result.first->num_columns() == 1 &&
            result.second.size() == 1 && result.second[0].results.size() == 1, "wide count result shape");
    auto const& counts = *result.second[0].results[0];
    require(counts.size() == 1 && counts.type().id() == ::cudf::type_id::INT64 &&
            counts.null_count() == 0, "wide count type or validity differs");
    int64_t key{}, count{};
    check(cudaMemcpyAsync(&key, result.first->view().column(0).data<int64_t>(), sizeof(key),
                          cudaMemcpyDeviceToHost, stream.value()));
    check(cudaMemcpyAsync(&count, counts.view().data<int64_t>(), sizeof(count),
                          cudaMemcpyDeviceToHost, stream.value()));
    stream.synchronize();
    require(key == 1 && count == expected, "cumulative Int64 count differs");
    std::cout << "{\"passed\":true,\"qualification\":false,\"batch_rows\":" << batch_rows
              << ",\"batches\":" << full_batches+1 << ",\"tail_rows\":" << tail_rows
              << ",\"input_rows\":" << expected << ",\"result\":[{\"key\":" << key
              << ",\"count\":" << count << "}],\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"}; bool first=true;
    for (std::string line; std::getline(maps,line);) {
      if (!first) std::cout << ',';
      first=false; std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 0;
  } catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
