// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_window_kernels.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage::window {

// Each row's frame [start, end) (INT32) under `function`'s RANGE frame with
// offsets. `keys` is the ordering key's value at every sorted row (its
// SQL NULLs are the NULL peer group, first or last by `nulls_first`), in
// `descending` order within each partition. A NULL row's offset bounds are
// its peer group, as in PostgreSQL. Raises
// CUGEO_GEOMETRY_CUDF_INVALID_PRECEDING_OR_FOLLOWING_SIZE for a negative or NaN offset
// when some key is not NULL, and
// CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE when a date key or a date/timestamp bound
// that PostgreSQL evaluates leaves the timestamp range.
[[nodiscard]] std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>>
range_frame_bounds(WindowRows const& rows, WindowSpec const& function, ::cudf::column_view keys,
                   bool descending, bool nulls_first, ::cuda::stream_ref stream,
                   rmm::device_async_resource_ref mr);

}
