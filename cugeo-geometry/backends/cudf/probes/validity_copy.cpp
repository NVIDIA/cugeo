// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Isolate validity-mask padding copied by public libcudf APIs under initcheck.
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
void require(bool ok, char const* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}

int main(int argc, char** argv) {
  try {
    require(argc == 2, "expected direct, gather or gather-zero-padding");
    std::string_view mode{argv[1]};
    require(mode == "direct" || mode == "gather" || mode == "gather-zero-padding", "unknown mode");
    check(cudaSetDevice(0));
    rmm::cuda_stream stream;
    rmm::mr::cuda_memory_resource resource;
    rmm::device_async_resource_ref mr{resource};
    auto input = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, 3,
                                          ::cudf::mask_state::ALL_VALID, ::cuda::stream_ref{stream}, mr);
    std::array<int64_t, 3> const values{11, 22, 33};
    ::cudf::bitmask_type const valid = 5;
    check(cudaMemcpyAsync(input->mutable_view().data<int64_t>(), values.data(), sizeof(values),
                          cudaMemcpyHostToDevice, stream.value()));
    check(cudaMemcpyAsync(input->mutable_view().null_mask(), &valid, sizeof(valid),
                          cudaMemcpyHostToDevice, stream.value()));
    input->set_null_count(1);
    auto indices = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32}, 3,
                                             ::cudf::mask_state::UNALLOCATED, ::cuda::stream_ref{stream}, mr);
    std::array<int32_t, 3> const ids{2, 1, 0};
    check(cudaMemcpyAsync(indices->mutable_view().data<int32_t>(), ids.data(), sizeof(ids),
                          cudaMemcpyHostToDevice, stream.value()));
    stream.synchronize();
    std::unique_ptr<::cudf::table> gathered;
    ::cudf::column_view source = input->view();
    if (mode != "direct") {
      gathered = ::cudf::gather(::cudf::table_view{{source}}, indices->view(),
          ::cudf::out_of_bounds_policy::DONT_CHECK, ::cudf::negative_index_policy::NOT_ALLOWED,
          ::cuda::stream_ref{stream}, mr);
      source = gathered->view().column(0);
      if (mode == "gather-zero-padding") {
        // Diagnostic only: initialize bytes beyond all logical mask words.
        // This does not alter row validity or the final word's unused bits.
        auto const used = static_cast<size_t>(::cudf::num_bitmask_words(source.size())) * sizeof(::cudf::bitmask_type);
        auto const allocated = ::cudf::bitmask_allocation_size_bytes(source.size());
        require(allocated > used, "fixture must have trailing mask padding");
        auto mask = reinterpret_cast<std::byte*>(gathered->get_column(0).mutable_view().null_mask());
        check(cudaMemsetAsync(mask + used, 0, allocated - used, stream.value()));
      }
    }
    // Public copy constructor, matching the operation seen during finalization.
    ::cudf::column copy{source, ::cuda::stream_ref{stream}, mr};
    std::array<int64_t, 3> result{};
    ::cudf::bitmask_type mask{};
    check(cudaMemcpyAsync(result.data(), copy.view().data<int64_t>(), sizeof(result),
                          cudaMemcpyDeviceToHost, stream.value()));
    check(cudaMemcpyAsync(&mask, copy.view().null_mask(), sizeof(mask),
                          cudaMemcpyDeviceToHost, stream.value()));
    stream.synchronize();
    require(copy.size() == 3 && copy.null_count() == 1 && (mask & 7U) == valid, "copy validity differs");
    require(result[0] == (mode == "direct" ? 11 : 33) &&
            result[2] == (mode == "direct" ? 33 : 11), "copy values differ");
    std::cout << "{\"mode\":\"" << mode << "\",\"result\":[" << result[0] << ",null," << result[2]
              << "],\"passed\":true,\"qualification\":false,\"process_maps\":[";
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
