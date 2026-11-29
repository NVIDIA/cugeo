// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Rows must already be sorted by partition and ordering keys; frame extents are half-open.

#include "stage_plan/stage_plan.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage::window {

// Per sorted row (INT32 columns without nulls): the label of its partition
// (0, 1, ... in row order) and the partition's rows [partition_start,
// partition_end), and likewise for its peer group (the rows of its
// partition with equal ordering keys; the whole partition without ORDER BY).
// peer_offsets holds the first row of each peer group, then `rows`, so a
// peer label g spans [peer_offsets[g], peer_offsets[g + 1]) and a
// partition's groups are consecutive labels.
struct WindowRows final {
  ::cudf::size_type rows{};
  ::cudf::size_type partitions{};
  std::unique_ptr<::cudf::column> partition;
  std::unique_ptr<::cudf::column> partition_start;
  std::unique_ptr<::cudf::column> partition_end;
  std::unique_ptr<::cudf::column> peer;
  std::unique_ptr<::cudf::column> peer_start;
  std::unique_ptr<::cudf::column> peer_end;
  std::unique_ptr<::cudf::column> peer_offsets;
};

// From the group offsets (first row of each group, then `rows`) of the
// partitions and of the peer groups.
[[nodiscard]] WindowRows window_rows(std::vector<::cudf::size_type> const& partition_offsets,
                                     std::vector<::cudf::size_type> const& peer_offsets,
                                     ::cudf::size_type rows, ::cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr);

// Each row's frame [start, end) under `function`'s frame (INT32; an empty
// frame has end == start): ROWS offsets count rows, GROUPS offsets count
// peer groups, a RANGE or GROUPS CURRENT ROW bound extends to the row's
// peers; every frame stays inside the partition.
[[nodiscard]] std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>>
frame_bounds(WindowRows const& rows, WindowSpec const& function, ::cuda::stream_ref stream,
             rmm::device_async_resource_ref mr);

// ROW_NUMBER, RANK, DENSE_RANK (INT64) or PERCENT_RANK, CUME_DIST (FLOAT64),
// as PostgreSQL computes them over the sorted partition.
[[nodiscard]] std::unique_ptr<::cudf::column> ranking(WindowKind kind, WindowRows const& rows,
                                                    ::cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr);

// NTILE: `buckets` is the bucket count at each partition's first row
// (INT32, NULL rows give NULL). A non-NULL count below 1 raises
// CUGEO_GEOMETRY_CUDF_INVALID_NTILE_ARGUMENT ("argument of ntile must be greater than zero").
[[nodiscard]] std::unique_ptr<::cudf::column> ntile(WindowRows const& rows,
                                                  ::cudf::column_view buckets,
                                                  ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr);

// LAG (or, with `lead`, LEAD) by `offset` rows: the INT32 row each row reads
// (`rows` when it is outside the partition) and whether it is inside (BOOL8).
[[nodiscard]] std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>>
offset_rows(WindowRows const& rows, std::uint64_t offset, bool lead, ::cuda::stream_ref stream,
            rmm::device_async_resource_ref mr);

// The frame's first (or, with `last`, last) row, or `rows` when the frame is
// empty (INT32, for a NULLIFY gather).
[[nodiscard]] std::unique_ptr<::cudf::column> frame_pick(::cudf::column_view start,
                                                       ::cudf::column_view end, bool last,
                                                       ::cudf::size_type rows,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr);

// The (preceding, following) INT32 extents of libcudf's variable rolling
// window that reads exactly each frame [start, end) (row r reads rows
// [r - preceding + 1, r + following]; an empty frame reads none).
[[nodiscard]] std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>>
rolling_extents(::cudf::column_view start, ::cudf::column_view end, ::cuda::stream_ref stream,
                rmm::device_async_resource_ref mr);

// The frame's row count (INT64).
[[nodiscard]] std::unique_ptr<::cudf::column> frame_counts(::cudf::column_view start,
                                                         ::cudf::column_view end,
                                                         ::cuda::stream_ref stream,
                                                         rmm::device_async_resource_ref mr);

// The frame's exact sum from an inclusive prefix sum over all rows (INT64
// or DECIMAL128, no nulls): prefix[end - 1] - prefix[start - 1], 0 for an
// empty frame; the result has the prefix's type.
[[nodiscard]] std::unique_ptr<::cudf::column> frame_differences(::cudf::column_view prefix,
                                                              ::cudf::column_view start,
                                                              ::cudf::column_view end,
                                                              ::cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr);

// 1 where a FLOAT64 value is +-Infinity or NaN, else 0 (NULL too), as INT64.
[[nodiscard]] std::unique_ptr<::cudf::column> infinite_flags(::cudf::column_view values,
                                                           ::cuda::stream_ref stream,
                                                           rmm::device_async_resource_ref mr);

// Whether some frame's Float64 sum overflowed: it is +-Infinity (or NaN, an
// overflow to +Infinity added to one to -Infinity) while its frame holds a
// value and no infinite or NaN one (PostgreSQL's float8pl raises "value out
// of range: overflow" there).
[[nodiscard]] bool sum_overflowed(::cudf::column_view sums, ::cudf::column_view counts,
                                  ::cudf::column_view infinite, ::cuda::stream_ref stream);

// PostgreSQL's float8 MIN/MAX keep the frame's last value among equal ones,
// so a zero extreme takes the sign of the frame's last zero: `extremes`
// (MIN/MAX of FLOAT64 `values` over each frame) with each zero replaced by
// values[last zero at or before end - 1]. `last_zero` is the inclusive
// running maximum of (row if values[row] is a zero, else -1), INT32.
void sign_zero_extremes(::cudf::mutable_column_view extremes, ::cudf::column_view values,
                        ::cudf::column_view last_zero, ::cudf::column_view start,
                        ::cudf::column_view end, ::cuda::stream_ref stream);

// Row positions of FLOAT64 zeros (+0 or -0, not NULL), else -1 (INT32).
[[nodiscard]] std::unique_ptr<::cudf::column> zero_positions(::cudf::column_view values,
                                                           ::cuda::stream_ref stream,
                                                           rmm::device_async_resource_ref mr);

// One display-scale bin of NUMERIC SUM/AVG side rows (numeric_sum_rows:
// `side` holds bins, low and high parts in planes of `rows` rows): per row,
// the parts of its entry at that bin (DECIMAL128 scale 0, 0 where it has
// none) and whether it has one (INT64 1/0).
struct BinColumns final {
  std::unique_ptr<::cudf::column> low;
  std::unique_ptr<::cudf::column> high;
  std::unique_ptr<::cudf::column> present;
};
[[nodiscard]] BinColumns bin_parts(::cudf::table_view side, ::cudf::size_type rows, std::int32_t bin,
                                   ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

// Partition labels of the rows in reverse order, ascending again:
// out[r] = partitions - 1 - labels[rows - 1 - r].
[[nodiscard]] std::unique_ptr<::cudf::column> reversed_labels(::cudf::column_view labels,
                                                            ::cudf::size_type partitions,
                                                            ::cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr);

}
