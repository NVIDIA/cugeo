// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>

// Error text and status helpers shared by the codec adapters. Each writes a
// NUL-terminated, possibly truncated message into the caller's buffer and
// writes nothing when the buffer is null or its capacity is zero.
namespace cugeo::raster::io_internal {
namespace {

// Writes "<operation> failed with status <status>".
inline void set_error(char *error, size_t capacity, const char *operation,
                      int status) {
  if (error != nullptr && capacity != 0)
    std::snprintf(error, capacity, "%s failed with status %d", operation,
                  status);
}

// Writes "<operation> failed with <library> status <status>".
inline void set_library_error(char *error, size_t capacity, const char *library,
                              const char *operation, int status) {
  if (error != nullptr && capacity != 0)
    std::snprintf(error, capacity, "%s failed with %s status %d", operation,
                  library, status);
}

// Writes `format` with its one `%s` replaced by `detail`, or by "unknown"
// when `detail` is null.
inline void set_detail_error(char *error, size_t capacity, const char *format,
                             const char *detail) {
  if (error != nullptr && capacity != 0)
    std::snprintf(error, capacity, format,
                  detail == nullptr ? "unknown" : detail);
}

// Writes "<operation> failed: <cudaGetErrorString(status)>" and returns
// 1000 + status, the adapters' CUDA status range.
inline int cuda_error(char *error, size_t capacity, const char *operation,
                      cudaError_t status) {
  if (error != nullptr && capacity != 0)
    std::snprintf(error, capacity, "%s failed: %s", operation,
                  cudaGetErrorString(status));
  return 1000 + static_cast<int>(status);
}

}  // namespace
}  // namespace cugeo::raster::io_internal
