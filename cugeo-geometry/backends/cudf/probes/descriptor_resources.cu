// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone diagnostic only: owns its current RMM resource for allocation observation.
#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/table/table_view.hpp>
#include <cudf/detail/row_operator/preprocessed_table.cuh>
#include <cudf/detail/row_operator/lexicographic.cuh>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
using Stats = rmm::mr::statistics_resource_adaptor;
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

__global__ void read_column(::cudf::column_device_view column, int depth, int64_t* output) {
  for (int level = 0; level < depth; ++level) column = column.child(0);
  for (int row = 0; row < column.size(); ++row) output[row] = column.element<int64_t>(row);
}
__global__ void write_column(::cudf::mutable_column_device_view column, int depth) {
  for (int level = 0; level < depth; ++level) column = column.child(0);
  for (int row = 0; row < column.size(); ++row) column.element<int64_t>(row) += 10;
}
__global__ void read_table(::cudf::table_device_view table, int depth, int64_t* output) {
  auto column = table.column(0);
  for (int level = 0; level < depth; ++level) column = column.child(0);
  for (int row = 0; row < column.size(); ++row) output[row] = column.element<int64_t>(row);
}
__global__ void write_table(::cudf::mutable_table_device_view table, int depth) {
  auto column = table.column(0);
  for (int level = 0; level < depth; ++level) column = column.child(0);
  for (int row = 0; row < column.size(); ++row) column.element<int64_t>(row) += 10;
}

auto make_input(int depth, int rows, ::cuda::stream_ref stream,
                rmm::device_async_resource_ref mr) {
  auto column = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, rows,
                                         ::cudf::mask_state::UNALLOCATED, stream, mr);
  int64_t const values[]{-9, 0, 17};
  if (rows != 0) {
    check(cudaMemcpyAsync(column->mutable_view().data<int64_t>(), values, sizeof(values),
                          cudaMemcpyHostToDevice, stream.get()));
    stream.sync();
  }
  for (int level = 0; level < depth; ++level) {
    std::vector<std::unique_ptr<::cudf::column>> children;
    children.push_back(std::move(column));
    column = ::cudf::make_structs_column(rows, std::move(children), 0,
                                       rmm::device_buffer{0, stream, mr}, stream, mr);
  }
  return column;
}

void exercise(int factory, int depth, int rows, bool legacy, size_t budget,
              Stats& current, ::cuda::stream_ref stream,
              rmm::device_async_resource_ref input_mr) {
  auto input = make_input(depth, rows, stream, input_mr);
  rmm::device_buffer output{sizeof(int64_t)*3, stream, input_mr};
  check(cudaMemsetAsync(output.data(), 0, output.size(), stream.get()));
  Stats query{Any{rmm::mr::cuda_memory_resource{}}};
  rmm::mr::limiting_resource_adaptor limit{Any{query}, budget, 256};
  auto mr = rmm::device_async_resource_ref{limit};
  auto const current_before = current.get_allocations_counter().total;
  bool rejected = false;
  try {
    if (factory == 0) {
      auto view = legacy ? ::cudf::column_device_view::create(input->view(), stream)
                         : ::cudf::column_device_view::create_with_resource(input->view(), stream, mr);
      read_column<<<1, 1, 0, stream.get()>>>(*view, depth, static_cast<int64_t*>(output.data()));
      check(cudaGetLastError());
      stream.sync();
    } else if (factory == 1) {
      auto view = legacy ? ::cudf::mutable_column_device_view::create(input->mutable_view(), stream)
                         : ::cudf::mutable_column_device_view::create_with_resource(input->mutable_view(), stream, mr);
      write_column<<<1, 1, 0, stream.get()>>>(*view, depth);
      check(cudaGetLastError());
      stream.sync();
    } else if (factory == 2) {
      ::cudf::table_view table{{input->view()}};
      auto view = legacy ? ::cudf::table_device_view::create(table, stream)
                         : ::cudf::table_device_view::create_with_resource(table, stream, mr);
      read_table<<<1, 1, 0, stream.get()>>>(*view, depth, static_cast<int64_t*>(output.data()));
      check(cudaGetLastError());
      stream.sync();
    } else {
      ::cudf::mutable_table_view table{{input->mutable_view()}};
      auto view = legacy ? ::cudf::mutable_table_device_view::create(table, stream)
                         : ::cudf::mutable_table_device_view::create_with_resource(table, stream, mr);
      write_table<<<1, 1, 0, stream.get()>>>(*view, depth);
      check(cudaGetLastError());
      stream.sync();
    }
  } catch (std::bad_alloc const&) { rejected = true; }
  stream.sync();
  bool const needs_storage = factory >= 2 || depth > 0;
  require(rejected == (!legacy && budget == 0 && needs_storage), "descriptor allocation outcome");
  auto leaf = input->view();
  for (int level = 0; level < depth; ++level) leaf = leaf.child(0);
  int64_t actual[3]{}, source[3]{};
  if (rows != 0) {
    check(cudaMemcpyAsync(source, leaf.data<int64_t>(), sizeof(source),
                          cudaMemcpyDeviceToHost, stream.get()));
    check(cudaMemcpyAsync(actual, output.data(), sizeof(actual),
                          cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    int64_t const values[]{-9, 0, 17};
    for (int row = 0; row < rows; ++row) {
      auto const written = !rejected && (factory == 1 || factory == 3);
      require(source[row] == values[row] + (written ? 10 : 0), "source write or preservation");
      require(actual[row] == (!rejected && !written ? values[row] : 0), "device descriptor read");
    }
  }
  auto const current_allocations = current.get_allocations_counter().total - current_before;
  require(current_allocations == (legacy && needs_storage ? 1 : 0), "descriptor resource routing");
  require(query.get_allocations_counter().value == 0 && query.get_bytes_counter().value == 0 &&
          limit.get_allocated_bytes() == 0, "descriptor query allocation retirement");
  require(current.get_allocations_counter().value == 0 && current.get_bytes_counter().value == 0,
          "legacy descriptor allocation retirement");
  std::cout << "{\"factory\":" << factory << ",\"depth\":" << depth << ",\"rows\":" << rows
            << ",\"legacy\":" << (legacy ? "true" : "false") << ",\"budget\":" << budget
            << ",\"rejected\":" << (rejected ? "true" : "false")
            << ",\"current_allocations\":" << current_allocations
            << ",\"passed\":true}\n";
}
}

int main() {
  try {
    check(cudaSetDevice(0));
    Stats current{Any{rmm::mr::cuda_memory_resource{}}};
    ProcessResource owner{current};
    rmm::mr::cuda_memory_resource input_resource;
    rmm::cuda_stream stream;
    int cases = 0;
    for (int factory = 0; factory < 4; ++factory) {
      for (int depth = 0; depth < 3; ++depth) {
        for (int rows : {0, 3}) {
          for (size_t budget : {size_t{0}, size_t{65536}}) {
            exercise(factory, depth, rows, false, budget, current, ::cuda::stream_ref{stream},
                     rmm::device_async_resource_ref{input_resource});
            ++cases;
          }
          exercise(factory, depth, rows, true, 0, current, ::cuda::stream_ref{stream},
                   rmm::device_async_resource_ref{input_resource});
          ++cases;
        }
      }
    }
    std::cout << "{\"passed\":true,\"qualification\":false,\"cases\":" << cases
              << ",\"process_maps\":[";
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
