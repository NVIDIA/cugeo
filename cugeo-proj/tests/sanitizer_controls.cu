// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Deliberate-violation controls for the Compute Sanitizer lane. The program
// uses only the CUDA runtime and driver. tools/cugeo_proj_dev/qa/memcheck.py
// runs each mode with the options of each of its passes before the harnesses
// and fails unless memcheck decides each mode as that pass must: `clean`
// reports no error in either pass, `memory-violation` reports a device memory
// access error in both passes, and `api-failure` reports a CUDA API error in
// the reporting pass and nothing in the probe pass.
//
// Modes, from argv[1]:
//   clean             a valid allocation, launch and copy;
//   memory-violation  a kernel writes one element past its allocation;
//   api-failure       a 2048-thread block launch outside any API-error probe.
// Exit status: 0 when the mode ran, 1 when the clean mode failed, 2 for an
// unknown mode, 77 when no CUDA device is usable. The violating modes exit 0
// whatever the CUDA calls return; the sanitizer report is their result.

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstring>

namespace {

constexpr int kCount = 64;

__global__ void write_index(int* values, int count) {
  const int index = static_cast<int>(threadIdx.x);
  if (index <= count) values[index] = index;
}

__global__ void empty_kernel() {}

int clean() {
  int* values = nullptr;
  if (cudaMalloc(&values, kCount * sizeof(int)) != cudaSuccess) return 1;
  write_index<<<1, kCount>>>(values, kCount - 1);
  int host[kCount] = {};
  const bool ok =
      cudaGetLastError() == cudaSuccess &&
      cudaMemcpy(host, values, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess &&
      host[kCount - 1] == kCount - 1;
  return cudaFree(values) == cudaSuccess && ok ? 0 : 1;
}

int memory_violation() {
  int* values = nullptr;
  if (cudaMalloc(&values, kCount * sizeof(int)) != cudaSuccess) return 1;
  write_index<<<1, kCount + 1>>>(values, kCount);
  cudaDeviceSynchronize();
  cudaFree(values);
  return 0;
}

int api_failure() {
  empty_kernel<<<1, 2048>>>();
  cudaGetLastError();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s clean|memory-violation|api-failure\n", argv[0]);
    return 2;
  }
  int (*mode)() = nullptr;
  if (std::strcmp(argv[1], "clean") == 0) mode = clean;
  if (std::strcmp(argv[1], "memory-violation") == 0) mode = memory_violation;
  if (std::strcmp(argv[1], "api-failure") == 0) mode = api_failure;
  if (mode == nullptr) {
    std::fprintf(stderr, "unknown control mode '%s'\n", argv[1]);
    return 2;
  }
  int devices = 0;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&devices) != CUDA_SUCCESS ||
      devices == 0) {
    std::puts("UNTESTED: no usable CUDA device");
    return 77;
  }
  return mode();
}
