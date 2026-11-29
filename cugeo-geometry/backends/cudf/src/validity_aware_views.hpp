// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>

#include <vector>

namespace cugeo::geometry::cudf::detail {

inline ::cudf::column_view operation_validity_aware_view(
    ::cudf::column_view const& source)
{
  std::vector<::cudf::column_view> children;
  children.reserve(static_cast<std::size_t>(source.num_children()));
  for (auto child = source.child_begin(); child != source.child_end(); ++child) {
    children.push_back(operation_validity_aware_view(*child));
  }

  auto const operation_null_count =
      source.nullable() && source.size() == 0
          ? ::cudf::size_type{0}
          : (source.nullable() && source.null_count() <= 0
                 ? ::cudf::size_type{1}
                 : source.null_count());
  if (children.empty() && operation_null_count == source.null_count()) {
    return source;
  }

  // Borrowed slices may carry UNKNOWN_NULL_COUNT (-1), and external views may
  // carry a stale zero, to avoid a host fence. libcudf uses has_nulls() to
  // decide whether comparisons, copies, and gathers inspect validity masks.
  // Give only this operation-facing view a conservative positive count,
  // preserving the source metadata, offsets, and recursively normalized child
  // hierarchy. Owned/output columns are never mutated.
  return {source.type(), source.size(), source.head(), source.null_mask(),
          operation_null_count, source.offset(), children};
}

inline std::vector<::cudf::column_view> operation_validity_aware_columns(
    ::cudf::table_view const& source)
{
  std::vector<::cudf::column_view> columns;
  columns.reserve(static_cast<std::size_t>(source.num_columns()));
  for (auto const& column : source) {
    columns.push_back(operation_validity_aware_view(column));
  }
  return columns;
}

}
