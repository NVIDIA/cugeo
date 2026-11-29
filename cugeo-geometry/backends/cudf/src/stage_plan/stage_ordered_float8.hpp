// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Each group's transition state must follow delivery order; merging unordered
// partial sums violates cugeo-geometry/backends/cudf/contracts/ordered-average.md.

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <array>
#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

// Folds row r of `values` (FLOAT64; NULL rows are skipped, as PostgreSQL's
// strict transition skips them) into group labels[r] (INT32 in [0, groups))
// of the state columns (FLOAT64, non-null, `groups` rows each), rows of one
// group in ascending r. Returns true when finite inputs overflowed (the
// caller raises PostgreSQL's "value out of range: overflow").
[[nodiscard]] bool fold_ordered_float8(::cudf::column_view labels, ::cudf::column_view values,
                                       ::cudf::mutable_column_view counts,
                                       ::cudf::mutable_column_view sums,
                                       ::cudf::mutable_column_view sum_squares,
                                       ::cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr);

// ids[i] = first + rows[i] for each of the `count` rows whose rows[i] is a
// build row of a level probe (not ::cudf::JoinNoMatch); other ids unchanged.
void mark_level_ids(::cudf::size_type const* rows, ::cudf::size_type first, std::int32_t* ids,
                    ::cudf::size_type count, ::cuda::stream_ref stream);

// Numbers the rows whose ids[i] is negative (no level holds the key) in row
// order: the r-th gets id `groups` + r and positions[r] = i. Returns how many
// there are, read back with one synchronization of `stream`. `positions`
// holds `count` INT32; the scan's scratch comes from `mr`.
[[nodiscard]] ::cudf::size_type number_new_groups(std::int32_t* ids, ::cudf::size_type count,
                                                ::cudf::size_type groups, std::int32_t* positions,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr);

// scratch[c][i] = states[c][ids[i]] where ids[i] < groups, else 0 (a new
// group's PostgreSQL initial state), for the `count` ids and the three
// components {N, Sx, Sxx}.
void gather_ordered_states(std::int32_t const* ids, ::cudf::size_type count,
                           ::cudf::size_type groups, std::array<double const*, 3> states,
                           std::array<double*, 3> scratch, ::cuda::stream_ref stream);

// states[c][ids[i]] = scratch[c][i] for the `count` distinct ids, in place:
// allocates nothing. A launch error is StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE).
void write_ordered_states(std::int32_t const* ids, ::cudf::size_type count,
                          std::array<double const*, 3> scratch, std::array<double*, 3> states,
                          ::cuda::stream_ref stream);

// PostgreSQL float8_avg per group: Sx / N, NULL where N is 0.
[[nodiscard]] std::unique_ptr<::cudf::column> ordered_float8_average(
    ::cudf::column_view counts, ::cudf::column_view sums, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

}
