// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

// The pairs of query rows [begin, until) in query-major order. Each query
// holds `fill_k` places: its cursor pairs in cursor order, then NULL or
// EMPTY targets, then present targets it has no cursor pair with, each in
// ascending frame position. The first `earlier` places of query `begin` are
// its cursor pairs already emitted (`earlier_targets`); the sequence starts
// after them. Every column is INT32 without nulls except `distances`
// (FLOAT64, no nulls). `queries` (ascending, all in [begin, until)),
// `targets` and `distances` are the cursor pairs of those queries not yet
// emitted; no query has more than `fill_k` cursor pairs in total, and its
// targets are distinct members of `present_targets`. `absent_targets` and
// `present_targets` are ascending and together hold at least `fill_k` rows.
struct RankedRows final {
  ::cudf::size_type begin{};
  std::int64_t fill_k{};
  std::int64_t earlier{};
  ::cudf::column_view queries;
  ::cudf::column_view targets;
  ::cudf::column_view distances;
  ::cudf::column_view earlier_targets;
  ::cudf::column_view absent_targets;
  ::cudf::column_view present_targets;
};

// The cursor targets of `rows` (`earlier_targets`, then `targets`), each
// keyed by its query (high 32 bits) and its rank in `present_targets` (low
// 32 bits), sorted: one radix sort, so a query's present NULL-distance
// places each take one binary search over its own ranks. Stream-ordered on
// `stream`; no host wait.
[[nodiscard]] rmm::device_uvector<std::uint64_t> paired_ranks(RankedRows const& rows,
                                                              ::cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr);

// Rows [first, first + count) of `rows`' sequence: INT32 query positions,
// INT32 target positions and FLOAT64 distances, NULL exactly on the
// NULL-distance places. `paired` is paired_ranks(rows). `cursor_rows` is how
// many of them are cursor pairs, the caller's count, which sets the
// distances' null count. Stream-ordered on `stream`; no host wait.
[[nodiscard]] std::unique_ptr<::cudf::table> ranked_rows(
    RankedRows const& rows, rmm::device_uvector<std::uint64_t> const& paired, std::int64_t first,
    ::cudf::size_type count, ::cudf::size_type cursor_rows, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

}
