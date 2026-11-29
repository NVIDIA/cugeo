// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Emit exact output bits for independently checked canonical ToFloat64 casts.
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/unary.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <cuda_runtime_api.h>

#include <bit>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
void require(bool ok, char const* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
size_t run(char const* kind, ::cudf::type_id type, std::vector<T> const& values, int offset,
           ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  std::vector<T> data(static_cast<size_t>(offset), T{});
  data.insert(data.end(), values.begin(), values.end());
  data.push_back(T{});  // A final SQL NULL is distinct from the valid zero fixture.
  auto n = static_cast<::cudf::size_type>(data.size());
  auto input = ::cudf::make_numeric_column(::cudf::data_type{type}, n,
                                        ::cudf::mask_state::ALL_VALID, stream, mr);
  std::vector<::cudf::bitmask_type> mask(static_cast<size_t>(::cudf::num_bitmask_words(n)), ~0U);
  auto last = data.size()-1;
  mask[last/32] &= ~(::cudf::bitmask_type{1} << (last%32));
  check(cudaMemcpyAsync(input->mutable_view().template data<T>(), data.data(), data.size()*sizeof(T),
                        cudaMemcpyHostToDevice, stream.get()));
  check(cudaMemcpyAsync(input->mutable_view().null_mask(), mask.data(), mask.size()*sizeof(mask[0]),
                        cudaMemcpyHostToDevice, stream.get()));
  input->set_null_count(1);
  stream.sync();
  std::vector<::cudf::size_type> range{offset, n};
  auto view = ::cudf::slice(input->view(), range, stream).front();
  auto result = ::cudf::cast(view, ::cudf::data_type{::cudf::type_id::FLOAT64}, stream, mr);
  require(result->size() == n-offset && result->null_count() == 1 && result->nullable() &&
          result->type().id() == ::cudf::type_id::FLOAT64, "cast shape, type or validity differs");
  std::vector<uint64_t> bits(static_cast<size_t>(result->size()));
  std::vector<::cudf::bitmask_type> result_mask(static_cast<size_t>(::cudf::num_bitmask_words(result->size())));
  check(cudaMemcpyAsync(bits.data(), result->view().data<double>(), bits.size()*sizeof(uint64_t),
                        cudaMemcpyDeviceToHost, stream.get()));
  check(cudaMemcpyAsync(result_mask.data(), result->view().null_mask(), result_mask.size()*sizeof(result_mask[0]),
                        cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  for (size_t i=0; i<bits.size(); ++i) {
    bool const valid = (result_mask[i/32] & (::cudf::bitmask_type{1} << (i%32))) != 0;
    require(valid == (i < values.size()), "cast row validity differs");
    std::cout << "{\"kind\":\"" << kind << "\",\"offset\":" << offset << ",\"input\":";
    if (!valid) std::cout << "null";
    else if constexpr (std::is_same_v<T,double>) std::cout << std::bit_cast<uint64_t>(values[i]);
    else std::cout << values[i];
    std::cout << ",\"output_bits\":";
    if (!valid) std::cout << "null";
    else std::cout << bits[i];
    std::cout << "}\n";
  }
  return bits.size();
}
}

int main() {
  try {
    check(cudaSetDevice(0));
    rmm::cuda_stream stream;
    rmm::mr::cuda_memory_resource resource;
    rmm::device_async_resource_ref mr{resource};
    std::set<int64_t> domain{0, std::numeric_limits<int64_t>::min(),
      std::numeric_limits<int64_t>::min()+1, std::numeric_limits<int64_t>::max()-1,
      std::numeric_limits<int64_t>::max()};
    for (int power=0; power<=62; ++power) {
      int64_t center = int64_t{1} << power;
      for (int delta=-3; delta<=3; ++delta) {
        auto value = center + delta;
        domain.insert(value); domain.insert(-value);
      }
    }
    std::vector<int64_t> wide(domain.begin(), domain.end());
    std::vector<int32_t> narrow;
    for (auto value : wide) {
      if (value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max())
        narrow.push_back(static_cast<int32_t>(value));
    }
    std::vector<uint64_t> const identity_bits{0, 0x8000000000000000ULL, 1, 0x8000000000000001ULL,
      0x0010000000000000ULL, 0x7fefffffffffffffULL, 0x7ff0000000000000ULL,
      0xfff0000000000000ULL, 0x7ff8000000000001ULL, 0xfff8000000000042ULL,
      0x7ff0000000000001ULL, 0xfff0000000000001ULL};
    std::vector<double> identity;
    for (auto bits : identity_bits) identity.push_back(std::bit_cast<double>(bits));
    size_t rows=0;
    for (int offset : {0,1}) {
      rows += run("int32", ::cudf::type_id::INT32, narrow, offset, ::cuda::stream_ref{stream}, mr);
      rows += run("int64", ::cudf::type_id::INT64, wide, offset, ::cuda::stream_ref{stream}, mr);
      rows += run("identity", ::cudf::type_id::FLOAT64, identity, offset, ::cuda::stream_ref{stream}, mr);
    }
    stream.synchronize();
    std::cout << "{\"emitted\":true,\"qualification\":false,\"rows\":" << rows
              << ",\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"}; bool first=true;
    for (std::string line; std::getline(maps,line);) {
      if (!first) std::cout << ',';
      first=false; std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 0;
  } catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
