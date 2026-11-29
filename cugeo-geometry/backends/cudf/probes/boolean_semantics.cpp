// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exhaustive SQL three-valued Boolean semantics for the pinned libcudf release.
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/unary.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda_runtime_api.h>

#include <algorithm>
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

// -1 denotes SQL NULL. Vary its hidden payload to catch validity-blind evaluation.
auto upload(std::vector<int> const& values, int null_payload, int offset,
            ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  std::vector<int8_t> data(static_cast<size_t>(offset), 0);
  ::cudf::bitmask_type mask = offset == 0 ? 0 : 1;
  for (auto value : values) {
    if (value >= 0) mask |= ::cudf::bitmask_type{1} << data.size();
    data.push_back(static_cast<int8_t>(value < 0 ? null_payload : value));
  }
  auto col = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8},
      static_cast<::cudf::size_type>(data.size()), ::cudf::mask_state::ALL_VALID, stream, mr);
  check(cudaMemcpyAsync(col->mutable_view().data<int8_t>(), data.data(), data.size(),
                        cudaMemcpyHostToDevice, stream.get()));
  check(cudaMemcpyAsync(col->mutable_view().null_mask(), &mask, sizeof(mask),
                        cudaMemcpyHostToDevice, stream.get()));
  stream.sync();
  col->set_null_count(static_cast<::cudf::size_type>(std::count(values.begin(), values.end(), -1)));
  return col;
}

std::vector<int> download(::cudf::column const& col, ::cuda::stream_ref stream) {
  require(col.type().id() == ::cudf::type_id::BOOL8, "Boolean output type differs");
  std::vector<int8_t> data(static_cast<size_t>(col.size()));
  ::cudf::bitmask_type mask = ~::cudf::bitmask_type{0};
  if (!data.empty()) {
    check(cudaMemcpyAsync(data.data(), col.view().data<int8_t>(), data.size(),
                          cudaMemcpyDeviceToHost, stream.get()));
    if (col.nullable()) {
      check(cudaMemcpyAsync(&mask, col.view().null_mask(), sizeof(mask),
                            cudaMemcpyDeviceToHost, stream.get()));
    }
  }
  stream.sync();
  std::vector<int> result;
  for (size_t i = 0; i < data.size(); ++i) {
    bool const valid = (mask & (::cudf::bitmask_type{1} << i)) != 0;
    require(!valid || data[i] == 0 || data[i] == 1, "noncanonical Boolean output");
    result.push_back(valid ? data[i] : -1);
  }
  require(col.null_count() == std::count(result.begin(), result.end(), -1), "null count differs");
  return result;
}

void emit(char const* operation, int payload, int offset, std::vector<int> const& values) {
  std::cout << "{\"operation\":\"" << operation << "\",\"null_payload\":" << payload
            << ",\"offset\":" << offset << ",\"result\":[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    if (values[i] < 0) std::cout << "null";
    else std::cout << (values[i] ? "true" : "false");
  }
  std::cout << "],\"passed\":true}\n";
}

void execute(::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  // Literal truth tables are independent of the libcudf operators under test.
  std::vector<int> const lhs{0,0,0,1,1,1,-1,-1,-1};
  std::vector<int> const rhs{0,1,-1,0,1,-1,0,1,-1};
  std::vector<int> const expected_and{0,0,0,0,1,-1,0,-1,-1};
  std::vector<int> const expected_or{0,1,-1,1,1,1,-1,1,-1};
  std::vector<int> const unary{0,1,-1}, expected_not{1,0,-1};
  for (int payload : {0,1}) {
    for (int offset : {0,1}) {
      auto left = upload(lhs, payload, offset, stream, mr);
      auto right = upload(rhs, payload, offset, stream, mr);
      auto input = upload(unary, payload, offset, stream, mr);
      std::vector<::cudf::size_type> const range{offset, offset+9}, unary_range{offset, offset+3};
      auto lv = ::cudf::slice(left->view(), range, stream).front();
      auto rv = ::cudf::slice(right->view(), range, stream).front();
      auto uv = ::cudf::slice(input->view(), unary_range, stream).front();
      for (bool is_and : {true,false}) {
        auto result = ::cudf::binary_operation(lv, rv,
            is_and ? ::cudf::binary_operator::NULL_LOGICAL_AND : ::cudf::binary_operator::NULL_LOGICAL_OR,
            ::cudf::data_type{::cudf::type_id::BOOL8}, stream, mr);
        auto actual = download(*result, stream);
        require(actual == (is_and ? expected_and : expected_or), "SQL binary truth table differs");
        emit(is_and ? "and" : "or", payload, offset, actual);
      }
      auto result = ::cudf::unary_operation(uv, ::cudf::unary_operator::NOT, stream, mr);
      auto actual = download(*result, stream);
      require(actual == expected_not, "SQL NOT truth table differs");
      emit("not", payload, offset, actual);
    }
  }
  auto empty = ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::BOOL8});
  for (auto operation : {::cudf::binary_operator::NULL_LOGICAL_AND, ::cudf::binary_operator::NULL_LOGICAL_OR}) {
    auto result = ::cudf::binary_operation(empty->view(), empty->view(), operation,
        ::cudf::data_type{::cudf::type_id::BOOL8}, stream, mr);
    require(download(*result, stream).empty(), "empty binary result differs");
  }
  auto result = ::cudf::unary_operation(empty->view(), ::cudf::unary_operator::NOT, stream, mr);
  require(download(*result, stream).empty(), "empty NOT result differs");
}
}

int main() {
  try {
    check(cudaSetDevice(0));
    rmm::cuda_stream stream;
    using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
    rmm::mr::statistics_resource_adaptor stats{Any{rmm::mr::cuda_memory_resource{}}};
    execute(::cuda::stream_ref{stream}, rmm::device_async_resource_ref{stats});
    stream.synchronize();
    require(stats.get_bytes_counter().value == 0 && stats.get_allocations_counter().value == 0,
            "Boolean probe explicit allocations not retired");
    std::cout << "{\"passed\":true,\"qualification\":false,\"truth_rows\":84,\"empty_cases\":3,"
                 "\"explicit_live_bytes\":0,\"explicit_live_allocations\":0,\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"};
    bool first = true;
    for (std::string line; std::getline(maps, line);) {
      if (!first) std::cout << ',';
      first = false;
      std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
