// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: checks of a device table against its column declarations.
// Does not own: the declarations' meaning, admission or the refusal a
// consumer raises for a mismatch.
#pragma once
#include <cugeo/geometry/cudf_interop/contracts/columns.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>
#include <optional>
#include <span>

namespace cugeo::geometry::cudf_interop {
// One declared column: its physical cuDF type, and whether it may hold NULL.
struct column_declaration {
  ::cudf::data_type type;
  bool nullable = true;
};
// The first mismatch between table and declarations, in this order: the
// column count, then per column its type and, for a non-nullable
// declaration, a NULL inside the column's slice. NULLs outside a sliced
// column's rows are not seen. Counting NULLs enqueues work on stream,
// allocates temporaries from mr and blocks on stream; with a libcudf whose
// batch_null_count takes no resource, such as stock libcudf 26.08, the
// temporaries come from ::cudf::get_current_device_resource_ref() instead.
// nullopt when the table matches.
std::optional<column_mismatch> find_column_mismatch(::cudf::table_view table,
    std::span<const column_declaration> declarations, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);
} // namespace cugeo::geometry::cudf_interop
