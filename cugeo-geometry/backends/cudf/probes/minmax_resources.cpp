// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone routing diagnostic: the process resource is owned only by this executable.
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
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
#include <new>
#include <stdexcept>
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
    rmm::mr::cuda_memory_resource input_resource;
    rmm::cuda_stream stream;
    constexpr std::array<size_t, 12> budgets{
      0, 256, 512, 768, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 1048576};
    int cases = 0;
    for (int mode = 0; mode < 3; ++mode) {
      auto input = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, 3,
        mode == 0 ? ::cudf::mask_state::UNALLOCATED : ::cudf::mask_state::ALL_VALID,
        ::cuda::stream_ref{stream}, rmm::device_async_resource_ref{input_resource});
      int64_t const values[]{1, -9, 7};
      check(cudaMemcpyAsync(input->mutable_view().data<int64_t>(), values, sizeof(values),
                            cudaMemcpyHostToDevice, stream.value()));
      if (mode != 0) {
        ::cudf::bitmask_type const mask = mode == 1 ? 5 : 0;
        check(cudaMemcpyAsync(input->mutable_view().null_mask(), &mask, sizeof(mask),
                              cudaMemcpyHostToDevice, stream.value()));
        stream.synchronize();
        input->set_null_count(mode == 1 ? 1 : 3);
      }
      stream.synchronize();
      bool saw_success = false;
      for (auto budget : budgets) {
        Stats query{Any{rmm::mr::cuda_memory_resource{}}};
        rmm::mr::limiting_resource_adaptor limit{Any{query}, budget, 256};
        auto const before = current.get_allocations_counter().total;
        bool rejected = false;
        bool correct = false;
        try {
          auto result = ::cudf::minmax(input->view(), ::cuda::stream_ref{stream},
                                     rmm::device_async_resource_ref{limit});
          auto const& minimum = dynamic_cast<::cudf::numeric_scalar<int64_t> const&>(*result.first);
          auto const& maximum = dynamic_cast<::cudf::numeric_scalar<int64_t> const&>(*result.second);
          if (mode == 2) {
            correct = !minimum.is_valid(::cuda::stream_ref{stream}) && !maximum.is_valid(::cuda::stream_ref{stream});
          } else {
            correct = minimum.is_valid(::cuda::stream_ref{stream}) && maximum.is_valid(::cuda::stream_ref{stream}) &&
                      minimum.value(::cuda::stream_ref{stream}) == (mode == 0 ? -9 : 1) &&
                      maximum.value(::cuda::stream_ref{stream}) == 7;
          }
        } catch (std::bad_alloc const&) { rejected = true; }
        stream.synchronize();
        auto const bytes = query.get_bytes_counter();
        auto const allocations = query.get_allocations_counter();
        auto const unexpected = current.get_allocations_counter().total - before;
        bool const passed = (rejected || correct) && !(saw_success && rejected) &&
          unexpected == 0 && bytes.value == 0 && allocations.value == 0 &&
          limit.get_allocated_bytes() == 0 && (budget != 0 || rejected);
        std::cout << "{\"mode\":" << mode << ",\"budget\":" << budget
                  << ",\"rejected\":" << (rejected ? "true" : "false")
                  << ",\"values_correct\":" << (correct ? "true" : "false")
                  << ",\"unexpected_current_allocations\":" << unexpected
                  << ",\"query_peak_requested_bytes\":" << bytes.peak
                  << ",\"query_total_allocations\":" << allocations.total
                  << ",\"live_bytes\":" << bytes.value
                  << ",\"live_allocations\":" << allocations.value
                  << ",\"charged_bytes\":" << limit.get_allocated_bytes()
                  << ",\"passed\":" << (passed ? "true" : "false") << "}\n";
        require(passed, "minmax routing, result, budget monotonicity or retirement failed");
        saw_success = saw_success || !rejected;
        ++cases;
      }
      require(saw_success, "no successful minmax within the diagnostic budget range");
    }
    require(current.get_bytes_counter().value == 0 &&
            current.get_allocations_counter().value == 0, "current resource did not retire");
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
    std::cout << "{\"passed\":false,\"qualification\":false,\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"};
    bool first = true;
    for (std::string line; std::getline(maps, line);) {
      if (!first) std::cout << ',';
      first = false;
      std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 1;
  }
}
