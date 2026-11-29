// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test-only LD_PRELOAD shim: the copies libcudf makes through
// ::cudf::detail::memcpy_batch_async, memcpy_async and cuda_memcpy_async_impl
// run through the SDK's late host-to-device write library.
//
// libcudf links its CUDA runtime statically, so no preload sees the CUDA calls
// libcudf makes. This shim defines those three exported functions in front of
// libcudf's, with the stream type of libcudf's own declarations, so a call
// that libcudf or its caller binds by symbol reaches the shim. Copies libcudf
// makes any other way (its copy kernels, RMM, Thrust, a direct
// cudaMemcpyAsync) are not forwarded. Each forwarded copy runs on a default
// stream (cudaStreamDefault, cudaStreamLegacy or cudaStreamPerThread) through
// cudaMemcpyAsync, and otherwise through cugeo_geometry_cuda_test_late_h2d_forward with
// origin "libcudf", which reads a host source in stream order after the delay
// (backends/cuda/tests/io/late_h2d_copies.cpp, "Forwarded copies").
// That is how libcudf with CUDA 13 runs a pageable or a large pinned copy
// off the default stream; a small pinned copy, which libcudf runs as a
// kernel, also reads its source in stream order. A host buffer that its owner
// frees or changes before the stream reaches the copy is then read freed or
// changed, as on a device whose driver defers that read.
//
// cugeo_late_h2d_cudf_entered(entry) returns how many calls reached the
// shim's definition of entry 0 (memcpy_batch_async), 1 (memcpy_async) or 2
// (cuda_memcpy_async_impl), and -1 for any other entry, so a test can show
// that each symbol resolves to the shim.
//
// Preload it after libcugeo_geometry_cuda_late_h2d_copies.so, with
// cugeo_geometry_cuda_late_h2d_test(... FORWARDER <this target> FORWARDED libcudf);
// without that library the first copy off a default stream aborts naming
// cugeo_geometry_cuda_test_late_h2d_forward. Its version script exports only these four
// functions. A libcudf whose declarations of the three differ from the
// definitions below, or that declares one of them no more, fails to compile
// this file (-Wmissing-declarations, LateH2dCudf.cmake).
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace {

template <class Function>
struct fourth_parameter;
template <class Result, class First, class Second, class Third, class Fourth>
struct fourth_parameter<Result (*)(First, Second, Third, Fourth)> {
  using type = Fourth;
};

using Stream = typename fourth_parameter<decltype(&::cudf::detail::memcpy_async)>::type;

using Forward = cudaError_t (*)(char const*, void*, void const*, std::size_t, cudaStream_t);

std::atomic<std::int64_t> entered[3];

void enter(int entry) { entered[entry].fetch_add(1, std::memory_order_relaxed); }

cudaError_t copy(void* destination, void const* source, std::size_t bytes, Stream stream)
{
  cudaStream_t const handle = cuda::stream_ref{stream}.get();
  if (handle == cudaStreamDefault || handle == cudaStreamLegacy || handle == cudaStreamPerThread) {
    return cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDefault, handle);
  }
  static auto const forward = cugeo::geometry::cuda::test_support::seam_symbol<Forward>(
    "cugeo_geometry_cuda_test_late_h2d_forward", "preload libcugeo_geometry_cuda_late_h2d_copies.so before this shim");
  return forward("libcudf", destination, source, bytes, handle);
}

cudaError_t copy_batch(void* const* dsts,
                       void const* const* srcs,
                       std::size_t const* sizes,
                       std::size_t count,
                       Stream stream)
{
  for (std::size_t index = 0; index < count; ++index) {
    if (dsts[index] == nullptr || srcs[index] == nullptr || sizes[index] == 0) continue;
    if (auto const status = copy(dsts[index], srcs[index], sizes[index], stream); status != cudaSuccess) {
      return status;
    }
  }
  return cudaSuccess;
}

}  // namespace

namespace cudf::detail {

cudaError_t memcpy_batch_async(void* const* dsts,
                               void const* const* srcs,
                               std::size_t const* sizes,
                               std::size_t count,
                               Stream stream)
{
  enter(0);
  return copy_batch(dsts, srcs, sizes, count, stream);
}

cudaError_t memcpy_async(void* dst, void const* src, std::size_t count, Stream stream)
{
  enter(1);
  return count == 0 ? cudaSuccess : copy(dst, src, count, stream);
}

void cuda_memcpy_async_impl(
  void* dst, void const* src, std::size_t size, host_memory_kind kind, Stream stream)
{
  enter(2);
  CUDF_EXPECTS(kind == host_memory_kind::PINNED || kind == host_memory_kind::PAGEABLE,
               "Unsupported host memory kind");
  if (size != 0) { CUDF_CUDA_TRY(copy(dst, src, size, stream)); }
}

}  // namespace cudf::detail

// Each address names one function only when the definition above is the one
// libcudf declares; a definition that drifts from libcudf's declaration adds
// an overload, and taking its address does not compile.
static_assert(std::is_same_v<decltype(&::cudf::detail::memcpy_batch_async),
                             cudaError_t (*)(void* const*, void const* const*, std::size_t const*,
                                             std::size_t, Stream)>);
static_assert(std::is_same_v<decltype(&::cudf::detail::memcpy_async),
                             cudaError_t (*)(void*, void const*, std::size_t, Stream)>);
static_assert(std::is_same_v<decltype(&::cudf::detail::cuda_memcpy_async_impl),
                             void (*)(void*, void const*, std::size_t, ::cudf::detail::host_memory_kind,
                                      Stream)>);

extern "C" std::int64_t cugeo_late_h2d_cudf_entered(int entry);
extern "C" std::int64_t cugeo_late_h2d_cudf_entered(int entry)
{
  if (entry < 0 || entry > 2) return -1;
  return entered[entry].load(std::memory_order_relaxed);
}
