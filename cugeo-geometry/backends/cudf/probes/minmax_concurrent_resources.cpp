// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Process-owned diagnostic: concurrent queries never replace the current resource.
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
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
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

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
}

int main() {
  try {
    check(cudaSetDevice(0));
    Stats current{Any{rmm::mr::cuda_memory_resource{}}};
    ProcessResource owner{current};
    std::barrier ready{3};
    std::latch queries_finished{2};
    std::array<std::exception_ptr, 3> errors{};
    std::array<int, 2> successes{}, rejections{};
    std::array<int64_t, 2> peaks{};
    auto query = [&](int index) {
      bool entered = false;
      try {
        check(cudaSetDevice(0));
        rmm::cuda_stream stream;
        rmm::mr::cuda_memory_resource input_resource;
        Stats query_resource{Any{rmm::mr::cuda_memory_resource{}}};
        auto input = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, 3,
          ::cudf::mask_state::UNALLOCATED, ::cuda::stream_ref{stream},
          rmm::device_async_resource_ref{input_resource});
        int64_t const values[]{-19 - index, 7, 31 + index};
        check(cudaMemcpyAsync(input->mutable_view().data<int64_t>(), values, sizeof(values),
                              cudaMemcpyHostToDevice, stream.value()));
        stream.synchronize();
        entered = true;
        ready.arrive_and_wait();
        for (int iteration = 0; iteration < 64; ++iteration) {
          bool const reject = index == 1 && iteration % 2 == 0;
          rmm::mr::limiting_resource_adaptor limit{
            Any{query_resource}, reject ? size_t{0} : size_t{1048576}, 256};
          bool rejected = false;
          try {
            auto result = ::cudf::minmax(input->view(), ::cuda::stream_ref{stream},
                                       rmm::device_async_resource_ref{limit});
            auto const& minimum = dynamic_cast<::cudf::numeric_scalar<int64_t> const&>(*result.first);
            auto const& maximum = dynamic_cast<::cudf::numeric_scalar<int64_t> const&>(*result.second);
            require(minimum.is_valid(::cuda::stream_ref{stream}) && maximum.is_valid(::cuda::stream_ref{stream}) &&
                    minimum.value(::cuda::stream_ref{stream}) == values[0] &&
                    maximum.value(::cuda::stream_ref{stream}) == values[2], "concurrent query result");
          } catch (std::bad_alloc const&) { rejected = true; }
          stream.synchronize();
          require(rejected == reject, "concurrent query allocation outcome");
          require(query_resource.get_bytes_counter().value == 0 &&
                  query_resource.get_allocations_counter().value == 0 &&
                  limit.get_allocated_bytes() == 0, "concurrent query resource retirement");
          if (rejected) ++rejections[index];
          else ++successes[index];
        }
        peaks[index] = query_resource.get_bytes_counter().peak;
      } catch (...) {
        errors[index] = std::current_exception();
        if (!entered) ready.arrive_and_drop();
      }
      queries_finished.count_down();
    };
    auto unrelated = [&] {
      bool entered = false;
      try {
        check(cudaSetDevice(0));
        rmm::cuda_stream stream;
        // Allocated from the current resource and kept alive throughout both queries.
        rmm::device_buffer held{4096, ::cuda::stream_ref{stream}};
        check(cudaMemsetAsync(held.data(), 0x5a, held.size(), stream.value()));
        stream.synchronize();
        entered = true;
        ready.arrive_and_wait();
        queries_finished.wait();
        std::array<unsigned char, 4096> result{};
        check(cudaMemcpyAsync(result.data(), held.data(), result.size(),
                              cudaMemcpyDeviceToHost, stream.value()));
        stream.synchronize();
        for (auto value : result) require(value == 0x5a, "unrelated allocation was modified");
      } catch (...) {
        errors[2] = std::current_exception();
        if (!entered) ready.arrive_and_drop();
      }
    };
    {
      std::jthread first{query, 0};
      std::jthread second{query, 1};
      std::jthread other{unrelated};
    }
    for (auto const& error : errors) if (error) std::rethrow_exception(error);
    auto const bytes = current.get_bytes_counter();
    auto const allocations = current.get_allocations_counter();
    require(successes == std::array<int, 2>{64, 32} &&
            rejections == std::array<int, 2>{0, 32}, "concurrent query domain");
    require(allocations.total == 1 && bytes.total == 4096 &&
            allocations.value == 0 && bytes.value == 0, "unexpected current-resource use");
    require(peaks[0] > 0 && peaks[1] > 0, "queries did not allocate through explicit resources");
    std::cout << "{\"passed\":true,\"qualification\":false,\"query_calls\":128,"
                 "\"successes\":96,\"rejections\":32,\"current_total_allocations\":"
              << allocations.total << ",\"current_total_bytes\":" << bytes.total
              << ",\"current_live_bytes\":" << bytes.value
              << ",\"unrelated_buffer_preserved\":true,\"query_peak_requested_bytes\":["
              << peaks[0] << ',' << peaks[1] << "],\"process_maps\":[";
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
