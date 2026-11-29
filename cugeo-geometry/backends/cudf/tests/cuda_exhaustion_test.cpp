// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The class boundary() gives a CUDA error raised by another shared library
// (tests/cuda_error_producer.cpp, built with hidden visibility as libcudf
// is) and a thrown value that is no std::exception, the class of
// require_cuda's raises, and that a failed check leaves no
// last error pending on the thread: require_cuda's retryable exhaustion,
// cuda_status, and a returning launcher (cugeo_geometry_cudf_launch_reset_knn_extrema).
#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cuda_status.hpp"
#include "point_region_knn_average_top_k_kernels.hpp"

#include <thrust/system/cuda/error.h>
#include <thrust/system_error.h>

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

extern "C" void cuda_error_producer_raise(int kind, int code);
extern "C" void const* cuda_error_producer_category();

namespace {

using cugeo::geometry::cudf::detail::boundary;
using cugeo::geometry::cudf::detail::cuda_status;
using cugeo::geometry::cudf::detail::cuda_status_class;
using cugeo::geometry::cudf::detail::require_cuda;

static_assert(cuda_status_class(cudaSuccess) == CUGEO_GEOMETRY_CUDF_SUCCESS);
static_assert(cuda_status_class(cudaErrorMemoryAllocation) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
static_assert(cuda_status_class(cudaErrorInvalidConfiguration) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
static_assert(cuda_status_class(cudaErrorIllegalAddress) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);

int failures = 0;
int checks = 0;

void expect(bool ok, char const* what) {
  ++checks;
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAIL %s\n", what);
}

template <class F>
cugeo_geometry_cudf_status status_of(F&& function) {
  return boundary(nullptr, function);
}

cugeo_geometry_cudf_status produced(int kind, cudaError_t code) {
  return status_of([&] { cuda_error_producer_raise(kind, static_cast<int>(code)); });
}

void shared_library_errors() {
  expect(cuda_error_producer_category() != &thrust::cuda_category(),
         "the producer holds its own Thrust CUDA category object");
  expect(produced(0, cudaErrorMemoryAllocation) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
         "shared-library Thrust exhaustion is ALLOCATION_FAILED");
  expect(produced(0, cudaErrorIllegalAddress) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
         "shared-library Thrust illegal address is INTERNAL_FAILURE");
  expect(produced(1, cudaErrorMemoryAllocation) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
         "the exhaustion code in Thrust's system category is INTERNAL_FAILURE");
  expect(produced(2, cudaErrorMemoryAllocation) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
         "shared-library ::cudf::cuda_error exhaustion is ALLOCATION_FAILED");
  expect(produced(2, cudaErrorInvalidConfiguration) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
         "shared-library ::cudf::cuda_error invalid configuration is INTERNAL_FAILURE");
  expect(produced(3, cudaErrorMemoryAllocation) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
         "shared-library ::cuda::cuda_error exhaustion is ALLOCATION_FAILED");
  expect(produced(3, cudaErrorIllegalAddress) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
         "shared-library ::cuda::cuda_error illegal address is INTERNAL_FAILURE");
  expect(status_of([] {
           throw thrust::system_error(cudaErrorMemoryAllocation, thrust::cuda_category(), "local");
         }) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
         "local Thrust exhaustion is ALLOCATION_FAILED");
}

// A value that is no std::exception is CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, in the
// diagnostic too, and does not reach the C caller.
void non_exception_values() {
  cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  expect(boundary(&diagnostic, [] { throw 7; }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
         "a thrown int is INTERNAL_FAILURE");
  expect(diagnostic.status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
         "the diagnostic of a thrown int is INTERNAL_FAILURE");
}

void require_cuda_classes() {
  expect(status_of([] { require_cuda(cudaErrorMemoryAllocation, "probe"); }) ==
             CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
         "require_cuda exhaustion is ALLOCATION_FAILED");
  expect(status_of([] { require_cuda(cudaErrorInvalidConfiguration, "probe"); }) ==
             CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
         "require_cuda invalid configuration is INTERNAL_FAILURE");
}

// A failed allocation sets the thread's last error; require_cuda's
// exhaustion raise leaves none pending.
void require_cuda_clears_last_error() {
  void* pointer = nullptr;
  auto const status = cudaMalloc(&pointer, std::numeric_limits<std::size_t>::max() / 2);
  expect(status == cudaErrorMemoryAllocation, "an oversized cudaMalloc is exhaustion");
  expect(cudaPeekAtLastError() == cudaErrorMemoryAllocation,
         "the failed cudaMalloc left its error pending");
  bool raised = false;
  try {
    require_cuda(status, "oversized allocation");
  } catch (rmm::out_of_memory const&) {
    raised = true;
  }
  expect(raised, "require_cuda raised rmm::out_of_memory");
  expect(cudaPeekAtLastError() == cudaSuccess, "require_cuda cleared the pending error");
}

// A failed allocation's pending error is cleared by cuda_status, and the
// next check after valid work reads success.
void cuda_status_clears_last_error() {
  void* pointer = nullptr;
  auto const status = cudaMalloc(&pointer, std::numeric_limits<std::size_t>::max() / 2);
  expect(cudaPeekAtLastError() == cudaErrorMemoryAllocation,
         "the failed cudaMalloc left its error pending");
  expect(cuda_status(status) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, "cuda_status of exhaustion");
  expect(cudaPeekAtLastError() == cudaSuccess, "cuda_status cleared the pending error");
  void* block = nullptr;
  expect(cudaMalloc(&block, 64) == cudaSuccess, "a valid allocation");
  expect(cudaMemset(block, 0, 64) == cudaSuccess, "valid work");
  expect(cuda_status(cudaGetLastError()) == CUGEO_GEOMETRY_CUDF_SUCCESS,
         "the check after valid work reads success");
  static_cast<void>(cudaFree(block));
}

// A returning launcher whose runtime call fails reports the failure and
// leaves nothing pending: a following valid reset, and the launch check
// after it, succeed.
void returning_launcher_clears_last_error() {
  cudaStream_t stream{};
  expect(cudaStreamCreate(&stream) == cudaSuccess, "a stream");
  std::uint64_t* extrema = nullptr;
  expect(cudaMalloc(reinterpret_cast<void**>(&extrema), 4 * sizeof(std::uint64_t)) == cudaSuccess,
         "extrema");
  // A range far past the allocation: cudaMemsetAsync refuses it before
  // enqueueing and sets the thread's last error.
  auto const refused =
      cugeo_geometry_cudf_launch_reset_knn_extrema(extrema, std::uint64_t{1} << 40, true, stream);
  expect(refused == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "the out-of-range reset is INTERNAL_FAILURE");
  expect(cudaPeekAtLastError() == cudaSuccess, "the refused reset left no error pending");
  expect(cugeo_geometry_cudf_launch_reset_knn_extrema(extrema, 4, true, stream) == CUGEO_GEOMETRY_CUDF_SUCCESS,
         "a valid reset after the refused one");
  expect(cuda_status(cudaGetLastError()) == CUGEO_GEOMETRY_CUDF_SUCCESS,
         "the launch check after the valid reset reads success");
  expect(cudaStreamSynchronize(stream) == cudaSuccess, "the valid reset completes");
  static_cast<void>(cudaFree(extrema));
  static_cast<void>(cudaStreamDestroy(stream));
}

}

int main() {
  shared_library_errors();
  non_exception_values();
  require_cuda_classes();
  require_cuda_clears_last_error();
  cuda_status_clears_last_error();
  returning_launcher_clears_last_error();
  std::printf("cuda_exhaustion_test: %d checks, %d failed\n", checks, failures);
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
