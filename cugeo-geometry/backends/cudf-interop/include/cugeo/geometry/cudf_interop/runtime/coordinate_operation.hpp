// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda.h>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

namespace cugeo::geometry::cudf_interop {

// A failed cugeo-proj call. code() is the cugeo_proj_error_code it returned:
// CUGEO_PROJ_OUT_OF_MEMORY when the caller's resource threw
// rmm::out_of_memory or CUDA reported device memory exhaustion, never for
// another failure. what() names the call and cugeo-proj's message. Consumers
// classify on code(), never on what().
class coordinate_operation_error : public std::runtime_error {
 public:
  coordinate_operation_error(std::uint32_t code, const std::string& message)
      : std::runtime_error(message), code_(code) {}
  [[nodiscard]] std::uint32_t code() const noexcept { return code_; }

 private:
  std::uint32_t code_;
};

// The loaded cugeo-proj library's ABI (cugeo_proj_abi_version) is not the
// CUGEO_PROJ_ABI_VERSION this adapter was built against, so its statuses and
// failure causes cannot be read. code() is CUGEO_PROJ_UNSUPPORTED; consumers
// classify the dependency mismatch by this type.
class coordinate_operation_abi_error : public coordinate_operation_error {
 public:
  coordinate_operation_abi_error(std::uint32_t loaded, std::uint32_t built);
  [[nodiscard]] std::uint32_t loaded() const noexcept { return loaded_; }
  [[nodiscard]] std::uint32_t built() const noexcept { return built_; }

 private:
  std::uint32_t loaded_;
  std::uint32_t built_;
};

// The device memory of a coordinate operation: `resource` supplies, on
// `stream`, every allocation of its preparation (grids, tables, kernel preload
// buffers) and of each transform's workspace. `stream` is an explicit stream
// of `context` (not the legacy or per-thread default stream). The resource and
// the stream must outlive every operation prepared with them.
struct coordinate_operation_memory {
  CUcontext context = nullptr;
  ::cuda::stream_ref stream;
  rmm::device_async_resource_ref resource;
};

// Device rows of binary64 ordinates: row i's x at base + x_offset_bytes +
// i * stride_bytes and its y at base + y_offset_bytes + i * stride_bytes, all
// inside [base, base + extent_bytes).
struct device_xy_rows {
  const void* base = nullptr;
  std::size_t extent_bytes = 0;
  std::size_t x_offset_bytes = 0;
  std::size_t y_offset_bytes = 0;
  std::size_t stride_bytes = 0;
  std::size_t rows = 0;
};

// One two-dimensional operation from a source to a target CRS, x and y in
// always_xy order (longitude or easting first), prepared on one CUDA context.
// Immutable: transform() may run on several threads at once, each call with
// its own workspace.
class coordinate_operation {
 public:
  coordinate_operation(const coordinate_operation&) = delete;
  coordinate_operation& operator=(const coordinate_operation&) = delete;
  ~coordinate_operation();

  // Transforms `input` into `output` (x at row * 16, y at row * 16 + 8, rows
  // entries) and writes one cugeo_proj_row_status byte per row to `status`
  // and its cugeo_proj_row_failure cause to `cause`: the check that failed
  // the row, which tells a row PROJ rejects (OUTSIDE_OPERATION_DOMAIN and
  // the grid causes) from one only cugeo-proj refuses
  // (OUTSIDE_IMPLEMENTATION_LIMITS).
  // `validity` is an Arrow LSB-first bitmap of input.rows bits at bit offset
  // 0 in ceil(input.rows / 8) bytes; null when every row is valid. A row
  // whose bit is clear gets ROW_NULL_INPUT; it and every failed row get
  // quiet-NaN ordinates. Every buffer is device memory of this operation's
  // context. Allocates a workspace for input.rows rows from the operation's
  // memory, enqueues on `stream`, which must be the stream of that memory
  // (CUGEO_PROJ_INVALID_ARGUMENT otherwise), and waits for the execution
  // before returning; reads no coordinates on the host and copies none between
  // host and device. The context must be current. Throws
  // coordinate_operation_error.
  void transform(const device_xy_rows& input, double* output, std::uint8_t* status,
                 std::uint8_t* cause, const std::uint8_t* validity,
                 ::cuda::stream_ref stream) const;

 private:
  friend class coordinate_operation_cache;
  struct handles;
  coordinate_operation(std::unique_ptr<handles> prepared, ::cuda::stream_ref stream) noexcept;
  std::unique_ptr<handles> handles_;
  ::cuda::stream_ref stream_;
};

// Prepared coordinate operations, one per (source definition, target
// definition, CUDA context). Definitions are CRS strings PROJ reads, such as
// "EPSG:4326". Thread-safe.
class coordinate_operation_cache {
 public:
  // The operation of the pair on memory.context, which must be current:
  // resolved through PROJ (cugeo_proj_resolution_create), its executor
  // selected for always_xy order and prepared for CUDA with `memory` on first
  // use (synchronizing memory.stream), then shared until the cache drops it;
  // a later call for the pair and context gets it with the memory it was
  // prepared with and allocates nothing. Calls for one pair and context that
  // miss at once prepare it once: the others wait for that preparation and
  // share its operation; calls for other keys do not wait. A pair whose CRSs
  // have three ordinates is refused with CUGEO_PROJ_UNSUPPORTED. A failed
  // resolution or preparation is not kept and throws
  // coordinate_operation_error; a waiting or later call tries again. Every
  // call first compares the loaded library's ABI with the built one and,
  // when they differ, throws coordinate_operation_abi_error before any lookup
  // or cugeo-proj call.
  [[nodiscard]] std::shared_ptr<const coordinate_operation> get(
      std::string_view source, std::string_view target, const coordinate_operation_memory& memory);
  // Operations the cache holds.
  [[nodiscard]] std::size_t size() const;
  // Drops every operation the cache holds; one a caller still shares lives
  // until that caller drops it. Call with each operation's context current
  // and no get() running.
  void clear() noexcept;

 private:
  using key = std::tuple<std::string, std::string, CUcontext>;
  // A new operation of the pair on memory.context.
  static std::shared_ptr<const coordinate_operation> prepare(
      std::string_view source, std::string_view target, const coordinate_operation_memory& memory);
  mutable std::mutex mutex_;
  std::map<key, std::shared_ptr<const coordinate_operation>> operations_;
  // Held while a key's operation is prepared; present while one is running
  // or after one failed.
  std::map<key, std::shared_ptr<std::mutex>> preparing_;
};

}  // namespace cugeo::geometry::cudf_interop
