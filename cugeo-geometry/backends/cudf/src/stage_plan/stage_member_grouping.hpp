// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>

#include <cstddef>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

// Columns [first, first + count) of `rows`.
[[nodiscard]] ::cudf::table_view leading(::cudf::table_view rows, std::size_t count,
                                       std::size_t first = 0);

// The rows of `keys` in a group, grouped: rows (INT32 row ids, group by
// group) and offsets (UINT64, groups + 1).
struct Grouping final {
  std::unique_ptr<::cudf::column> rows;
  std::unique_ptr<::cudf::column> offsets;
  ::cudf::size_type groups{};
};

// The groups are `targets` (`target_groups` distinct rows; a row of no target
// group is left out) or else the distinct keys; NULL keys equal. Rows keep
// their order within a group. With no key column there is one group holding
// every row (`target_groups` of them with targets). One host synchronization
// with keys.
[[nodiscard]] Grouping grouping(Env& env, ::cudf::table_view keys, ::cudf::size_type rows,
                                ::cudf::table_view const* targets, ::cudf::size_type target_groups);

}
