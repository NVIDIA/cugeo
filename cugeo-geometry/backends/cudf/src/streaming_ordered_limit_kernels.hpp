// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ordered_limit.hpp"

#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <span>

namespace cudf {
class column;
class table_view;
}

namespace cugeo::geometry::cudf::detail {

struct BoundaryOrderedLimitTelemetry final {
  std::uint64_t selection_calls{};
  std::uint64_t order_calls{};
  // Device-to-host reads that wait on the stream: one per selection.
  std::uint64_t host_reads{};
  // Workspace buffers allocated or grown; a reused scratch adds none for
  // inputs no larger than an earlier one.
  std::uint64_t scratch_allocations{};
};

// Query-resource-owned CCCL workspace for exact lexicographic ordered-limit
// row selection, kept by its owner across calls so capacity is reused. It
// binds the first resource and stream it is given; another one is
// CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH. Keys are the types boundary_ordered_limit_supports
// takes; NULLs and directions follow OrderedLimitKey.
class BoundaryOrderedLimitScratch final {
 public:
  BoundaryOrderedLimitScratch();
  ~BoundaryOrderedLimitScratch();
  BoundaryOrderedLimitScratch(BoundaryOrderedLimitScratch const&) = delete;
  BoundaryOrderedLimitScratch& operator=(BoundaryOrderedLimitScratch const&) =
      delete;
  BoundaryOrderedLimitScratch(BoundaryOrderedLimitScratch&&) noexcept;
  BoundaryOrderedLimitScratch& operator=(BoundaryOrderedLimitScratch&&) noexcept;

  // Positions (INT32) of the first `limit` rows, 0 < limit < rows, in no
  // particular order. DeviceTopK finds the first key's boundary value, a
  // stable partition takes the rows before it, and the later keys order the
  // rows tied at it on the device; one host read per call. Requires CCCL 3.4.
  [[nodiscard]] std::unique_ptr<::cudf::column> select(
      ::cudf::table_view const& values,
      std::span<OrderedLimitKey const> keys,
      ::cudf::size_type limit,
      ::cuda::stream_ref stream,
      rmm::device_async_resource_ref resource,
      BoundaryOrderedLimitTelemetry& telemetry);

  // Positions (INT32) of the first min(limit, rows) rows in key order, by a
  // device merge sort of every row; no host read. For small inputs, such as
  // merged TopK candidates.
  [[nodiscard]] std::unique_ptr<::cudf::column> order(
      ::cudf::table_view const& values,
      std::span<OrderedLimitKey const> keys,
      ::cudf::size_type limit,
      ::cuda::stream_ref stream,
      rmm::device_async_resource_ref resource,
      BoundaryOrderedLimitTelemetry& telemetry);

  // Frees every workspace buffer, stream-ordered on the bound stream, and
  // returns the device bytes freed; the next call allocates again. Not while
  // a call runs.
  std::uint64_t release() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] bool boundary_ordered_limit_supports(
    ::cudf::table_view const& values,
    std::span<OrderedLimitKey const> keys) noexcept;

}
