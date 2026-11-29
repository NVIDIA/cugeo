// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda/std/span>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail {

// flags[row] = 1 iff keys[row] is in sorted_set (ascending); a NULL row is a
// member iff null_member. keys is INT64 and flags holds keys.size() bytes.
void mark_members(::cudf::column_view const& keys,
                  ::cuda::std::span<std::int64_t const> sorted_set,
                  bool null_member, ::cuda::std::span<std::uint8_t> flags,
                  ::cuda::stream_ref stream);

// One INT64 per row of a group-key table such that rows with the same SQL
// group key (NULL equals NULL, NaN equals NaN, -0.0 equals +0.0, as libcudf
// grouping decides) get the same id. Distinct keys may share an id only in
// the hashed case, which makes a disjointness certificate merely conservative.
//  - One INT64 column: that column itself (exact; NULL stays NULL).
//  - One column of another fixed-width integer representation of at most 64
//    bits (integers, BOOL8, chrono, DECIMAL32/64): its value widened or
//    reinterpreted as INT64 (exact; NULL stays NULL).
//  - Otherwise: the 64-bit xxhash of the row after normalizing NaN and -0.0,
//    never NULL. A NULL element hashes to a fixed value, so an all-NULL key
//    tuple is one id like any other tuple, and a partly NULL tuple still
//    distinguishes its non-NULL elements.
class GroupKeyRowIds final {
 public:
  GroupKeyRowIds(::cudf::table_view const& keys, ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref resource);

  [[nodiscard]] ::cudf::column_view view() const noexcept { return view_; }
  // Whether equal ids may come from distinct keys.
  [[nodiscard]] bool hashed() const noexcept { return hashed_; }

 private:
  std::unique_ptr<::cudf::column> owned_;
  ::cudf::column_view view_;
  bool hashed_{};
};

}
