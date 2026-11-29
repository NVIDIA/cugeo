// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Per-left-row known and unresolved pair membership. A known match settles
// SEMI / ANTI membership. LEFT joins retain possible matched pairs and,
// without a known match, a possible null extension. Error names are retained
// per left row and consumed only when such an output is required.

#include "api_boundary.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <unordered_set>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

struct Env;
struct Column;
struct Frame;
struct RowErrorName;

class MatchState final {
 public:
  // `rows` preserved rows, none matched or errored.
  MatchState(::cudf::size_type rows, ::cuda::stream_ref stream,
             rmm::device_async_resource_ref mr);

  [[nodiscard]] ::cudf::size_type rows() const noexcept { return rows_; }
  // Marks the rows at `positions` (INT32, non-null, each in [0, rows))
  // matched.
  void mark(::cudf::column_view positions, ::cuda::stream_ref stream);
  // Marks every row matched.
  void mark_all(::cuda::stream_ref stream);
  // Retains an error witness for each unresolved left row. Positions may
  // repeat; any demanded witness of that row is sufficient. List entries
  // plus distinct witness rows stay within 3*rows() plus the largest append.
  void mark_errored(Env& env, ::cudf::column_view positions, Column const& errors);
  // Current unresolved names and witnesses, unchanged by later marks or clear().
  [[nodiscard]] Column unresolved_errors(Env& env) const;
  // Every row back to neither matched nor errored, and no error held (the
  // next root pass recomputes the matches).
  void clear(::cuda::stream_ref stream);
  // Moves the per-row states to host memory and releases their device bytes;
  // returns the device bytes released. restore() brings them back before
  // any other use. Retained error witnesses stay on the device.
  std::uint64_t spill(::cuda::stream_ref stream);
  void restore(::cuda::stream_ref stream, rmm::device_async_resource_ref mr);
  [[nodiscard]] bool spilled() const noexcept { return spilled_; }
  // Possible SEMI outputs when `matched`: known or unresolved matches.
  // Otherwise possible ANTI / null-extended outputs: no known match.
  // Returns ascending INT32 left positions, preserving the input order.
  // `unresolved`, when given, receives the rows whose error witness no match
  // resolved, counted in the same device read.
  [[nodiscard]] std::unique_ptr<::cudf::column> possible_rows(
      bool matched, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr,
      std::int32_t* unresolved = nullptr) const;

 private:
  void set(::cudf::column_view positions, std::uint8_t bit, ::cuda::stream_ref stream);
  void compact_errors(Env& env);

  ::cudf::size_type rows_{};
  rmm::device_buffer states_;
  std::vector<std::uint8_t> host_states_;
  bool spilled_{};
  std::shared_ptr<::cudf::column> error_names_;
  std::shared_ptr<std::vector<RowErrorName>> error_list_;
  std::unordered_set<Frame const*> error_witnesses_;
  std::uint64_t error_witness_rows_{};
  std::uint64_t maximum_error_append_{};
};

}
