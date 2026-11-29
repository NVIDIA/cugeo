// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Qualify a libcudf composition for canonical PostgreSQL Float64 equality.
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/unary.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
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
bool nan(uint64_t bits) {
  return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
         (bits & 0x000fffffffffffffULL) != 0;
}
bool equal(uint64_t a, uint64_t b) {
  return (nan(a) && nan(b)) || a == b ||
         ((a & 0x7fffffffffffffffULL) == 0 && (b & 0x7fffffffffffffffULL) == 0);
}
auto upload(std::vector<uint64_t> const& bits, std::vector<bool> const& valid, int offset,
            ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  std::vector<double> data(static_cast<size_t>(offset), 0.0);
  for (auto value : bits) data.push_back(std::bit_cast<double>(value));
  auto n = static_cast<::cudf::size_type>(data.size());
  std::vector<::cudf::bitmask_type> mask(static_cast<size_t>(::cudf::num_bitmask_words(n)), ~0U);
  for (size_t i = 0; i < valid.size(); ++i) {
    if (!valid[i]) mask[(i+offset)/32] &= ~(::cudf::bitmask_type{1} << ((i+offset)%32));
  }
  auto col = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::FLOAT64}, n,
                                       ::cudf::mask_state::ALL_VALID, stream, mr);
  check(cudaMemcpyAsync(col->mutable_view().data<double>(), data.data(), data.size()*sizeof(double),
                        cudaMemcpyHostToDevice, stream.get()));
  check(cudaMemcpyAsync(col->mutable_view().null_mask(), mask.data(), mask.size()*sizeof(mask[0]),
                        cudaMemcpyHostToDevice, stream.get()));
  col->set_null_count(static_cast<::cudf::size_type>(std::count(valid.begin(), valid.end(), false)));
  stream.sync();
  return col;
}
std::vector<int> download(::cudf::column const& col, ::cuda::stream_ref stream) {
  require(col.type().id() == ::cudf::type_id::BOOL8, "equality output type differs");
  std::vector<int8_t> data(static_cast<size_t>(col.size()));
  std::vector<::cudf::bitmask_type> mask(static_cast<size_t>(::cudf::num_bitmask_words(col.size())), ~0U);
  check(cudaMemcpyAsync(data.data(), col.view().data<int8_t>(), data.size(),
                        cudaMemcpyDeviceToHost, stream.get()));
  if (col.nullable()) {
    check(cudaMemcpyAsync(mask.data(), col.view().null_mask(), mask.size()*sizeof(mask[0]),
                          cudaMemcpyDeviceToHost, stream.get()));
  }
  stream.sync();
  std::vector<int> result;
  for (size_t i = 0; i < data.size(); ++i) {
    bool valid = (mask[i/32] & (::cudf::bitmask_type{1} << (i%32))) != 0;
    require(!valid || data[i] == 0 || data[i] == 1, "noncanonical Boolean output");
    result.push_back(valid ? data[i] : -1);
  }
  require(col.null_count() == std::count(result.begin(), result.end(), -1), "null count differs");
  return result;
}
void emit(std::vector<int> const& values) {
  std::cout << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    if (values[i] < 0) std::cout << "null";
    else std::cout << (values[i] ? "true" : "false");
  }
  std::cout << ']';
}
}

int main() {
  try {
    check(cudaSetDevice(0));
    rmm::cuda_stream stream;
    rmm::mr::cuda_memory_resource resource;
    rmm::device_async_resource_ref mr{resource};
    // Final slot is NULL; its hidden payload is varied separately.
    std::vector<uint64_t> const domain{0, 0x8000000000000000ULL, 0x3ff0000000000000ULL,
      0xbff0000000000000ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL,
      0x7ff8000000000001ULL, 0x7ff8000000000042ULL, 0xfff8000000000001ULL,
      0x7ff0000000000001ULL, 1, 0};
    std::cout << "{\"domain_bits\":[";
    for (size_t i=0; i<domain.size(); ++i) { if(i) std::cout << ','; std::cout << domain[i]; }
    std::cout << "],\"null_index\":11}\n";
    size_t mismatches = 0;
    for (uint64_t payload : {uint64_t{0}, uint64_t{0x7ff8000000000001ULL}}) {
      for (int offset : {0,1}) {
        std::vector<uint64_t> left_bits, right_bits;
        std::vector<bool> left_valid, right_valid;
        std::vector<int> expected;
        for (size_t a=0; a<domain.size(); ++a) {
          for (size_t b=0; b<domain.size(); ++b) {
            bool av = a+1 != domain.size(), bv = b+1 != domain.size();
            left_bits.push_back(av ? domain[a] : payload); right_bits.push_back(bv ? domain[b] : payload);
            left_valid.push_back(av); right_valid.push_back(bv);
            expected.push_back(av && bv ? static_cast<int>(equal(domain[a], domain[b])) : -1);
          }
        }
        auto left = upload(left_bits, left_valid, offset, ::cuda::stream_ref{stream}, mr);
        auto right = upload(right_bits, right_valid, offset, ::cuda::stream_ref{stream}, mr);
        std::vector<::cudf::size_type> range{offset, offset+static_cast<::cudf::size_type>(expected.size())};
        auto lv = ::cudf::slice(left->view(), range, ::cuda::stream_ref{stream}).front();
        auto rv = ::cudf::slice(right->view(), range, ::cuda::stream_ref{stream}).front();
        auto direct = ::cudf::binary_operation(lv, rv, ::cudf::binary_operator::EQUAL,
            ::cudf::data_type{::cudf::type_id::BOOL8}, ::cuda::stream_ref{stream}, mr);
        auto ln = ::cudf::is_nan(lv, ::cuda::stream_ref{stream}, mr), rn = ::cudf::is_nan(rv, ::cuda::stream_ref{stream}, mr);
        auto both_nan = ::cudf::binary_operation(ln->view(), rn->view(), ::cudf::binary_operator::LOGICAL_AND,
            ::cudf::data_type{::cudf::type_id::BOOL8}, ::cuda::stream_ref{stream}, mr);
        // Ordinary OR preserves EQUAL's NULL validity, even with a hidden NaN payload.
        auto composed = ::cudf::binary_operation(direct->view(), both_nan->view(), ::cudf::binary_operator::LOGICAL_OR,
            ::cudf::data_type{::cudf::type_id::BOOL8}, ::cuda::stream_ref{stream}, mr);
        auto raw = download(*direct, ::cuda::stream_ref{stream}), actual = download(*composed, ::cuda::stream_ref{stream});
        require(actual == expected, "PostgreSQL Float64 equality differs");
        for (size_t i=0; i<raw.size(); ++i) mismatches += raw[i] != expected[i];
        std::cout << "{\"offset\":" << offset << ",\"null_payload_bits\":" << payload << ",\"direct\":";
        emit(raw); std::cout << ",\"composed\":"; emit(actual); std::cout << ",\"passed\":true}\n";
      }
    }
    stream.synchronize();
    std::cout << "{\"passed\":true,\"qualification\":false,\"rows\":576,\"direct_mismatches\":"
              << mismatches << ",\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"}; bool first = true;
    for (std::string line; std::getline(maps,line);) {
      if (!first) std::cout << ',';
      first = false;
      std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 0;
  } catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
