// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Failure reporting, buffer descriptors and device setup shared by the native
// CUDA test harnesses. Each harness is one translation unit; a failed check
// prints one line to stderr and exits with status 1.
#pragma once

#include "cugeo/proj/proj.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

namespace cugeo_proj_test {

// Label printed before the operation of every failure line; empty for none.
inline std::string& failure_scope() {
  static std::string scope;
  return scope;
}

// Sets the failure label for its lifetime and restores the previous label.
class FailureScope {
 public:
  explicit FailureScope(std::string label)
      : previous_(std::move(failure_scope())) {
    failure_scope() = std::move(label);
  }
  ~FailureScope() { failure_scope() = std::move(previous_); }
  FailureScope(const FailureScope&) = delete;
  FailureScope& operator=(const FailureScope&) = delete;

 private:
  std::string previous_;
};

// Prints "[<scope> ]<operation>: <detail>" and exits with status 1. A null
// detail prints as empty.
[[noreturn]] inline void fail(const char* operation, const char* detail) {
  const std::string& scope = failure_scope();
  std::fprintf(stderr, "%s%s%s: %s\n", scope.c_str(), scope.empty() ? "" : " ",
               operation, detail == nullptr ? "" : detail);
  std::exit(1);
}

// Fails with the library's error message unless result is CUGEO_PROJ_SUCCESS.
inline void check(cugeo_proj_error_code result, const cugeo_proj_error& error,
                  const char* operation) {
  if (result != CUGEO_PROJ_SUCCESS) fail(operation, error.message);
}

// Fails unless the call returned exactly the expected error code.
inline void expect(cugeo_proj_error_code expected, cugeo_proj_error_code result,
                   const cugeo_proj_error& error, const char* operation) {
  if (result == expected) return;
  const std::string detail =
      "expected error " + std::to_string(static_cast<unsigned>(expected)) +
      ", got " + std::to_string(static_cast<unsigned>(result)) + " (" +
      error.message + ")";
  fail(operation, detail.c_str());
}

// Fails with the runtime error string unless result is cudaSuccess.
inline void check_cuda(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) fail(operation, cudaGetErrorString(result));
}

// Fails with the driver error name and string unless result is CUDA_SUCCESS.
inline void check_driver(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* name = nullptr;
  const char* detail = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &detail);
  const std::string message = std::string(name == nullptr ? "CUDA_ERROR" : name) +
                              " (" + (detail == nullptr ? "no detail" : detail) +
                              ")";
  fail(operation, message.c_str());
}

// Blocks until every earlier synchronous cudaMemcpy and cudaMemset has
// completed on the device. Those calls run on the legacy stream and a
// host-to-device copy from pageable memory may return before its transfer
// finishes; a kernel on a non-blocking stream is not ordered after them. Call
// it after the last such upload and before the first enqueue that reads it.
inline void complete_device_writes(const char* operation) {
  check_cuda(cudaDeviceSynchronize(), operation);
}

// A coordinate descriptor over `extent` bytes at `data`; `offset` and
// `stride` are in bytes.
inline cugeo_proj_buffer buffer(void* data, size_t extent, size_t offset,
                                size_t stride, size_t count) {
  return cugeo_proj_buffer{sizeof(cugeo_proj_buffer), 0, data, extent, offset,
                           stride, count};
}

// A row-status descriptor over `extent` bytes at `data`; `offset` and
// `stride` are in bytes.
inline cugeo_proj_status_buffer statuses(uint8_t* data, size_t extent,
                                         size_t offset, size_t stride,
                                         size_t count) {
  return cugeo_proj_status_buffer{sizeof(cugeo_proj_status_buffer), 0, data,
                                  extent, offset, stride, count};
}

// `count` packed fp64 coordinates at `data`.
inline cugeo_proj_buffer contiguous(void* data, size_t count) {
  return buffer(data, count * sizeof(double), 0, sizeof(double), count);
}

// `count` packed one-byte row statuses at `data`.
inline cugeo_proj_status_buffer contiguous_status(uint8_t* data, size_t count) {
  return statuses(data, count, 0, 1, count);
}

// A row status followed by guard bytes that a strided write must not touch.
struct StatusSlot {
  uint8_t value;
  uint8_t guard[3];
};

// Longitude and latitude in degrees, ellipsoidal height in metres.
struct Geographic3 {
  double lon;
  double lat;
  double height;
};

// Retains device 0's primary context and makes it current. Without a usable
// device it prints the UNTESTED reason and returns false; the harness then
// exits 77.
inline bool open_primary_context(CUdevice* device, CUcontext* context) {
  if (cuInit(0) != CUDA_SUCCESS) {
    std::puts("UNTESTED: CUDA driver initialization failed");
    return false;
  }
  int device_count = 0;
  if (cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count == 0) {
    std::puts("UNTESTED: no CUDA device");
    return false;
  }
  if (cuDeviceGet(device, 0) != CUDA_SUCCESS ||
      cuDevicePrimaryCtxRetain(context, *device) != CUDA_SUCCESS ||
      cuCtxSetCurrent(*context) != CUDA_SUCCESS) {
    std::puts("UNTESTED: CUDA context unavailable");
    return false;
  }
  return true;
}

}  // namespace cugeo_proj_test
