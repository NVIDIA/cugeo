// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The exact numeric kernels read the offsets of a NUMERIC text column from the
// offsets child's own first element, as ::cudf::column_view::data<T>() does.
#include "stage_plan/stage_exact_numeric.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

template <class Offset>
void run(::cudf::type_id offsets_type) {
  std::vector<std::string> const rows{"1.5", "2.25", "-3", "700.125"};
  std::string payload;
  std::vector<Offset> allocation{9000, 9001, 9002};
  allocation.push_back(0);
  for (auto const& row : rows) {
    payload += row;
    allocation.push_back(static_cast<Offset>(payload.size()));
  }
  auto stream = ::cudf::get_default_stream();
  auto offsets = ::cudf::make_numeric_column(::cudf::data_type{offsets_type},
                                           static_cast<::cudf::size_type>(allocation.size()));
  assert(cudaMemcpy(offsets->mutable_view().head<void>(), allocation.data(),
                    allocation.size() * sizeof(Offset), cudaMemcpyHostToDevice) == cudaSuccess);
  rmm::device_buffer chars{payload.size(), stream, ::cudf::get_current_device_resource_ref()};
  assert(cudaMemcpy(chars.data(), payload.data(), payload.size(), cudaMemcpyHostToDevice) ==
         cudaSuccess);
  auto const child = ::cudf::slice(offsets->view(), {3, 3 + static_cast<::cudf::size_type>(rows.size()) + 1})[0];
  assert(child.offset() == 3);
  ::cudf::column_view const text{::cudf::data_type{::cudf::type_id::STRING},
                               static_cast<::cudf::size_type>(rows.size()), chars.data(), nullptr, 0, 0,
                               {child}};

  auto read = [&](::cudf::column_view view) {
    auto const result = cugeo::geometry::cudf::detail::stage::exact_float64(
        view, stream, ::cudf::get_current_device_resource_ref());
    std::vector<double> host(static_cast<std::size_t>(result->size()));
    assert(cudaMemcpy(host.data(), result->view().head<void>(), host.size() * sizeof(double),
                      cudaMemcpyDeviceToHost) == cudaSuccess);
    return host;
  };
  assert((read(text) == std::vector<double>{1.5, 2.25, -3.0, 700.125}));
  assert((read(::cudf::slice(text, {1, 4})[0]) == std::vector<double>{2.25, -3.0, 700.125}));
}

}

int main() {
  run<std::int32_t>(::cudf::type_id::INT32);
  run<std::int64_t>(::cudf::type_id::INT64);
}
