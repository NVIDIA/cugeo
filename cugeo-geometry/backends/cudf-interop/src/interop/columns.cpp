// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: physical schema checks over sliced device columns.
// Does not own: semantic binding, geometry validation or resource lifetime.
#include <cugeo/geometry/cudf_interop/interop/columns.hpp>
#include "cudf_compat.hpp"

namespace cugeo::geometry::cudf_interop {
std::optional<column_mismatch> find_column_mismatch(::cudf::table_view table,
    std::span<const column_declaration> declarations, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (size_t(table.num_columns()) != declarations.size()) {
    return column_mismatch{column_mismatch::reason::count, declarations.size()};
  }
  for (size_t column = 0; column < declarations.size(); ++column) {
    auto value = table.column(column);
    if (value.type() != declarations[column].type) return column_mismatch{column_mismatch::reason::type, column};
    if (!declarations[column].nullable && value.nullable()) {
      const auto mask=value.null_mask();
      const auto counts=detail::batch_null_count(::cudf::host_span<::cudf::bitmask_type const* const>{&mask,1},
          value.offset(),value.offset()+value.size(),stream,mr);
      if (counts.at(0) != 0) return column_mismatch{column_mismatch::reason::null, column};
    }
  }
  return std::nullopt;
}
} // namespace cugeo::geometry::cudf_interop
