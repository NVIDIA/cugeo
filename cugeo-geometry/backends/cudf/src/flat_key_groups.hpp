// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include <cudf/table/table_view.hpp>

#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

struct FlatKeyGroups final {
  std::uint64_t groups{};
  // INT32 per row: its group, numbered in order of each group's first row.
  rmm::device_buffer labels;
  // INT32 per row, of which the first `groups` hold each group's first row,
  // ascending.
  rmm::device_buffer first_rows;
};

// Rows group together when every key column is equal, where NULL equals
// NULL, NaN equals NaN, -0.0 equals +0.0 and strings compare bytewise.
// Synchronizes the stream to read the group count. Throws StatusError
// CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH for a nested or dictionary key column.
FlatKeyGroups group_flat_keys(::cudf::table_view const& keys,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref resource);

}
