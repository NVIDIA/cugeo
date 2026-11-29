// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda_runtime_api.h>

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string_view>

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool ok, char const* message) {
  if (!ok) throw std::runtime_error(message);
}
}

int main(int argc, char** argv) {
  try {
    require(argc == 2, "expected one output-allocation budget");
    std::string_view arg{argv[1]};
    size_t budget{};
    auto parsed = std::from_chars(arg.data(), arg.data()+arg.size(), budget);
    require(parsed.ec == std::errc{} && parsed.ptr == arg.data()+arg.size() &&
            budget <= 1024 && budget % 256 == 0, "expected budget 0/256/512/768/1024");
    check(cudaSetDevice(0));
    rmm::cuda_stream stream;
    auto input = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, 3,
                                           ::cudf::mask_state::UNALLOCATED, ::cuda::stream_ref{stream});
    int64_t const values[]{1, 2, 3};
    check(cudaMemcpyAsync(input->mutable_view().data<int64_t>(), values, sizeof(values),
                          cudaMemcpyHostToDevice, stream.value()));
    stream.synchronize();
    using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
    rmm::mr::statistics_resource_adaptor stats{Any{rmm::mr::cuda_memory_resource{}}};
    rmm::mr::limiting_resource_adaptor limiter{Any{stats}, budget, 256};
    bool rejected = false;
    bool values_correct = false;
    try {
      auto result = ::cudf::minmax(input->view(), ::cuda::stream_ref{stream},
                                 rmm::device_async_resource_ref{limiter});
      auto const& minimum = dynamic_cast<::cudf::numeric_scalar<int64_t> const&>(*result.first);
      auto const& maximum = dynamic_cast<::cudf::numeric_scalar<int64_t> const&>(*result.second);
      values_correct = minimum.is_valid(::cuda::stream_ref{stream}) && maximum.is_valid(::cuda::stream_ref{stream}) &&
                       minimum.value(::cuda::stream_ref{stream}) == 1 && maximum.value(::cuda::stream_ref{stream}) == 3;
    } catch (std::bad_alloc const&) {
      rejected = true;
    }
    stream.synchronize();
    auto bytes = stats.get_bytes_counter();
    auto allocations = stats.get_allocations_counter();
    auto charged = limiter.get_allocated_bytes();
    bool const passed = rejected == (budget < 1024) && (rejected || values_correct) && bytes.value == 0 &&
                        allocations.value == 0 && charged == 0;
    // Retain evidence before a failed retirement check terminates the process.
    std::cout << "{\"budget\":" << budget << ",\"rejected\":" << (rejected ? "true" : "false")
              << ",\"values_correct\":" << (values_correct ? "true" : "false")
              << ",\"live_bytes\":" << bytes.value << ",\"live_allocations\":" << allocations.value
              << ",\"charged_bytes\":" << charged << ",\"passed\":" << (passed ? "true" : "false")
              << ",\"qualification\":false,\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"};
    bool first = true;
    for (std::string line; std::getline(maps, line);) {
      if (!first) std::cout << ',';
      first = false;
      std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    require(passed, "minmax result or allocation-failure cleanup failed");
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
