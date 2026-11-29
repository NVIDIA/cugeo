// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <memory>

namespace cugeo::geometry::cudf::detail::stage::window {

// Each frame's sum of FLOAT64 `values` (no NULLs; 0 for an empty frame), as
// a pairwise sum: every block's sum adds its two halves, and a frame adds
// its blocks' sums to +0 in a fixed order. The rounding error is at most
// about 2 log2(frame rows) units of rounding of the frame's sum of absolute
// values, not one per row as a running sum's.
[[nodiscard]] std::unique_ptr<::cudf::column> block_sums(::cudf::column_view values,
                                                       ::cudf::column_view start,
                                                       ::cudf::column_view end,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr);

// Each frame's MIN (or, with `maximum`, MAX) of `values` (a fixed-width
// integer, Decimal up to 18 digits, Date, Timestamp or Duration column
// compares by value; any other type by its dense rank), NULL when the frame
// holds no non-NULL value. Among equal values the frame's last row's value
// is taken, as PostgreSQL's MIN/MAX keep the later of equal values.
[[nodiscard]] std::unique_ptr<::cudf::column> block_extremes(::cudf::column_view values,
                                                           bool maximum,
                                                           ::cudf::column_view start,
                                                           ::cudf::column_view end,
                                                           ::cuda::stream_ref stream,
                                                           rmm::device_async_resource_ref mr);

}
