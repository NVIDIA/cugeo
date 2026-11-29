// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Boundary and allocation-failure regression for the proposed mask-copy patch.
#include <cudf/null_mask.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
void require(bool ok, char const* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
uint32_t word(int pattern, size_t index) {
  return pattern == 0 ? 0 : pattern == 1 ? ~uint32_t{0} :
    (uint32_t{0x9e3779b9} * static_cast<uint32_t>(index+1)) ^ uint32_t{0xa5a5a5a5};
}
struct Input {
  rmm::device_buffer buffer;
  std::vector<uint32_t> words;
  size_t padded;
  Input(int bits, int pattern, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr)
    : buffer{::cudf::bitmask_allocation_size_bytes(bits)+64, stream, mr},
      words(static_cast<size_t>(::cudf::num_bitmask_words(bits))),
      padded{::cudf::bitmask_allocation_size_bytes(bits)} {
    for (size_t i=0; i<words.size(); ++i) words[i] = word(pattern,i);
    if (!words.empty()) {
      check(cudaMemcpyAsync(buffer.data(), words.data(), words.size()*sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream.get()));
    }
    // Leave source allocation padding undefined, as a gather output may do.
    check(cudaMemsetAsync(static_cast<std::byte*>(buffer.data())+padded, 0xa5, 64, stream.get()));
    stream.sync();
  }
  void unchanged(::cuda::stream_ref stream) const {
    std::array<uint8_t,64> guard{};
    std::vector<uint32_t> actual(words.size());
    if (!actual.empty()) {
      check(cudaMemcpyAsync(actual.data(), buffer.data(), actual.size()*sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream.get()));
    }
    check(cudaMemcpyAsync(guard.data(), static_cast<std::byte const*>(buffer.data())+padded, 64,
                          cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    require(actual == words && std::all_of(guard.begin(), guard.end(), [](auto x){return x==0xa5;}),
            "source words or guard changed");
  }
};
std::vector<uint32_t> inspect(rmm::device_buffer const& result, Input const& input,
                              int offset, int length, ::cuda::stream_ref stream) {
  auto const padded = ::cudf::bitmask_allocation_size_bytes(length);
  auto const used = static_cast<size_t>(::cudf::num_bitmask_words(length));
  require(result.size() == padded, "mask allocation size differs");
  std::vector<uint8_t> bytes(padded);
  if (padded) check(cudaMemcpyAsync(bytes.data(), result.data(), padded, cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  std::vector<uint32_t> words(used);
  if (used) std::memcpy(words.data(), bytes.data(), used*sizeof(uint32_t));
  for (int i=0; i<length; ++i) {
    auto const src = static_cast<size_t>(offset+i);
    require(((words[static_cast<size_t>(i)/32] >> (i%32)) & 1U) ==
            ((input.words[src/32] >> (src%32)) & 1U), "logical validity bit differs");
  }
  require(std::all_of(bytes.begin()+static_cast<std::ptrdiff_t>(used*sizeof(uint32_t)), bytes.end(),
                      [](auto x){return x==0;}), "destination padding not initialized to zero");
  // Report only logical bits; unused bits inside the last word are unspecified.
  if (length%32) words.back() &= (uint32_t{1} << (length%32))-1;
  return words;
}
void retired(Stats const& stats) {
  require(stats.get_bytes_counter().value == 0 && stats.get_allocations_counter().value == 0,
          "mask output allocations not retired");
}
}

int main() {
  try {
    check(cudaSetDevice(0));
    rmm::cuda_stream stream;
    rmm::mr::cuda_memory_resource upstream;
    rmm::device_async_resource_ref source_mr{upstream};
    int cases=0, failures=0, nulls=0, invalids=0;
    for (int offset : {0,1,7,31,32,33,63,64,65,511}) {
      for (int length : {0,1,2,31,32,33,63,64,65,511,512,513,1023,1024,1025,2049}) {
        for (int pattern : {0,1,2}) {
          Input input{offset+length, pattern, ::cuda::stream_ref{stream}, source_mr};
          Stats stats{Any{rmm::mr::cuda_memory_resource{}}};
          std::vector<uint32_t> words;
          {
            rmm::device_async_resource_ref mr{stats};
            auto result = ::cudf::copy_bitmask(static_cast<uint32_t const*>(input.buffer.data()),
                offset, offset+length, ::cuda::stream_ref{stream}, mr);
            words = inspect(result,input,offset,length,::cuda::stream_ref{stream});
            auto again = ::cudf::copy_bitmask(static_cast<uint32_t const*>(result.data()),
                0,length,::cuda::stream_ref{stream},mr);
            require(inspect(again,input,offset,length,::cuda::stream_ref{stream}) == words, "round-trip copy differs");
          }
          stream.synchronize(); retired(stats); input.unchanged(::cuda::stream_ref{stream});
          std::cout << "{\"offset\":" << offset << ",\"length\":" << length << ",\"pattern\":"
                    << pattern << ",\"words\":[";
          for (size_t i=0; i<words.size(); ++i) { if(i) std::cout << ','; std::cout << words[i]; }
          std::cout << "],\"padding_zero\":true,\"retired\":true}\n";
          ++cases;
        }
      }
    }
    for (int offset : {0,1,31}) {
      for (int length : {1,512,513,2049}) {
        Input input{offset+length,2,::cuda::stream_ref{stream},source_mr};
        for (size_t budget : {size_t{0},size_t{256},size_t{512}}) {
          Stats stats{Any{rmm::mr::cuda_memory_resource{}}};
          rmm::mr::limiting_resource_adaptor limiter{Any{stats},budget,256};
          bool rejected=false;
          try {
            auto result = ::cudf::copy_bitmask(static_cast<uint32_t const*>(input.buffer.data()),
                offset,offset+length,::cuda::stream_ref{stream},rmm::device_async_resource_ref{limiter});
            inspect(result,input,offset,length,::cuda::stream_ref{stream});
          } catch (std::bad_alloc const&) { rejected=true; }
          stream.synchronize(); retired(stats);
          auto const charged = (::cudf::bitmask_allocation_size_bytes(length)+255)/256*256;
          require(rejected == (budget < charged) && limiter.get_allocated_bytes() == 0,
                  "mask allocation rejection or cleanup differs");
          input.unchanged(::cuda::stream_ref{stream});
          std::cout << "{\"failure_case\":true,\"offset\":" << offset << ",\"length\":" << length
                    << ",\"budget\":" << budget << ",\"rejected\":" << (rejected?"true":"false")
                    << ",\"retired\":true}\n";
          ++failures;
        }
      }
    }
    Stats stats{Any{rmm::mr::cuda_memory_resource{}}};
    rmm::mr::limiting_resource_adaptor limiter{Any{stats},0,256};
    for (int length : {0,1,32,513}) {
      auto result = ::cudf::copy_bitmask(nullptr,0,length,::cuda::stream_ref{stream},rmm::device_async_resource_ref{limiter});
      require(result.size()==0, "null pointer copy must be empty"); ++nulls;
    }
    for (auto range : {std::pair{-1,0},std::pair{2,1}}) {
      bool rejected=false;
      try { auto ignored = ::cudf::copy_bitmask(nullptr,range.first,range.second,::cuda::stream_ref{stream},
                                              rmm::device_async_resource_ref{limiter}); }
      catch (::cudf::logic_error const&) { rejected=true; }
      require(rejected,"invalid bit range accepted"); ++invalids;
    }
    stream.synchronize(); retired(stats);
    std::cout << "{\"passed\":true,\"qualification\":false,\"cases\":" << cases
              << ",\"failure_cases\":" << failures << ",\"null_cases\":" << nulls
              << ",\"invalid_ranges\":" << invalids << ",\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"}; bool first=true;
    for (std::string line; std::getline(maps,line);) {
      if (!first) std::cout << ',';
      first=false; std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 0;
  } catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
