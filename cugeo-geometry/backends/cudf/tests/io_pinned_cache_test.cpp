// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"

#include <kvikio/bounce_buffer.hpp>
#include <kvikio/file_handle.hpp>
#include <cuda.h>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace {

void cuda_ok(CUresult status) { assert(status == CUDA_SUCCESS); }

std::uint64_t trim() {
  CUcontext before{}, after{};
  cuda_ok(cuCtxGetCurrent(&before));
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  std::uint64_t released = UINT64_MAX;
  auto const status = cugeo_geometry_cudf_io_pinned_cache_trim(0, &released, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::fprintf(stderr, "%s\n", diagnostic.message);
  assert(status == CUGEO_GEOMETRY_CUDF_SUCCESS && diagnostic.status == status);
  cuda_ok(cuCtxGetCurrent(&after));
  assert(before == after);
  return released;
}

void read_file(std::vector<char> const& expected) {
  CUdeviceptr device{};
  cuda_ok(cuMemAlloc(&device, expected.size()));
  {
    kvikio::FileHandle file{CUGEO_GEOMETRY_CUDF_IO_CACHE_INPUT, "r"};
    assert(file.pread(reinterpret_cast<void*>(device), expected.size()).get() == expected.size());
  }
  std::vector<char> actual(expected.size());
  cuda_ok(cuMemcpyDtoH(actual.data(), device, actual.size()));
  assert(actual == expected);
  cuda_ok(cuMemFree(device));
}

}

int main() {
  std::ifstream input{CUGEO_GEOMETRY_CUDF_IO_CACHE_INPUT, std::ios::binary};
  assert(input);
  std::vector<char> expected{std::istreambuf_iterator<char>{input}, {}};
  assert(!expected.empty() && !input.bad());
  cuda_ok(cuInit(0));
  CUdevice device{};
  CUcontext primary{};
  cuda_ok(cuDeviceGet(&device, 0));
  cuda_ok(cuDevicePrimaryCtxRetain(&primary, device));
  cuda_ok(cuCtxPushCurrent(primary));
  auto& pool = kvikio::CudaPinnedBounceBufferPool::instance();
  static_cast<void>(trim());
  std::uint64_t buffer_bytes{};
  {
    auto borrower = pool.get();
    buffer_bytes = borrower.size();
    std::vector<unsigned char> pattern(buffer_bytes);
    for (std::size_t i = 0; i < pattern.size(); ++i) pattern[i] = (i * 17 + 31) % 251;
    std::memcpy(borrower.get(), pattern.data(), pattern.size());
    read_file(expected);
    read_file(expected);
    auto const released = trim();
    assert(released == buffer_bytes);
    assert(std::memcmp(borrower.get(), pattern.data(), pattern.size()) == 0);
    CUdeviceptr copy{};
    cuda_ok(cuMemAlloc(&copy, buffer_bytes));
    cuda_ok(cuMemcpyHtoD(copy, borrower.get(), buffer_bytes));
    std::vector<unsigned char> actual(buffer_bytes);
    cuda_ok(cuMemcpyDtoH(actual.data(), copy, buffer_bytes));
    assert(actual == pattern);
    cuda_ok(cuMemFree(copy));
    assert(trim() == 0);
    std::printf("input_bytes=%zu cached_trim_bytes=%llu borrower_bytes=%llu\n", expected.size(),
                static_cast<unsigned long long>(released),
                static_cast<unsigned long long>(buffer_bytes));
  }
  // Returned borrowers remain reusable after a trim (api.h).
  {
    auto reused = pool.get();
    assert(reused.size() == buffer_bytes);
  }
  assert(trim() == buffer_bytes);
  read_file(expected);
  assert(trim() == buffer_bytes);
  assert(trim() == 0);
  CUcontext popped{};
  cuda_ok(cuCtxPopCurrent(&popped));
  assert(popped == primary);
  cuda_ok(cuDevicePrimaryCtxRelease(device));
}
