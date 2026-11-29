// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Exact integer bin addition makes the state independent of chunk and merge
// order. Round the sum once to nearest-even before dividing by the AVG count.

#include <cudf/column/column.hpp>
#include <rmm/device_buffer.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

// The most non-NULL values one group may hold: kExactFloat8MaxValues, or the
// bound a test set with set_exact_float8_max_values (0 restores it).
// Process-wide.
[[nodiscard]] std::int64_t exact_float8_max_values() noexcept;
void set_exact_float8_max_values(std::int64_t values) noexcept;

// Per row of `values` (FLOAT64): bin INT32, digit DECIMAL128(0). The bin is
// NULL where the row contributes nothing (a NULL value or +0).
[[nodiscard]] std::unique_ptr<::cudf::table> exact_float8_digit_rows(
    ::cudf::column_view values, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

struct ExactFloat8Result final {
  std::unique_ptr<::cudf::column> values;  // FLOAT64, no null mask
  bool overflow{};  // a finite sum rounded to +-inf (no non-finite input)
};

// Finalizes `groups` groups from digit rows (the layout above, bins
// non-NULL; rows may share a (group, bin)) where labels[r] (INT32,
// in [0, groups)) is the group of row r. counts (INT64, `groups` rows) is
// the number of non-NULL values of each group. SUM (`average` false) or AVG;
// a group without values yields 0 (the caller masks it NULL). Throws
// CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED for a group above exact_float8_max_values()
// values.
[[nodiscard]] ExactFloat8Result finalize_exact_float8(::cudf::column_view labels,
                                                      ::cudf::table_view digits,
                                                      ::cudf::column_view counts, bool average,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr);

// Digit rows keyed by exact_float8_key in device memory: keys (uint64) and
// digits (__int128), `rows` of each.
struct ExactFloat8KeyedRows final {
  std::uint64_t const* keys{};
  __int128_t const* digits{};
  std::size_t rows{};
};

// Writes one keyed digit row per value (values[i] under labels[i], i <
// rows; every label in [0, 2^31)) to keys/digits, summing each run of
// consecutive equal keys into one row, and returns the rows written (at
// most `rows`). Every value writes a row (+0 as a zero digit), so each
// labelled group keeps a row. Feeding a group's values consecutively (a
// page sorted by group) is what makes the runs short.
[[nodiscard]] std::size_t exact_float8_label_runs(std::int32_t const* labels,
                                                  double const* values, std::size_t rows,
                                                  std::uint64_t* keys, __int128_t* digits,
                                                  ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr);

// One row per distinct key of `in` (labels below `groups`), in key order:
// the exact sum of that key's digits. The buffers hold `in.rows` entries;
// the first `rows` are valid.
struct ExactFloat8Runs final {
  rmm::device_buffer keys;
  rmm::device_buffer digits;
  std::size_t rows{};
};
[[nodiscard]] ExactFloat8Runs compact_exact_float8(ExactFloat8KeyedRows in, std::size_t groups,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr);

// finalize_exact_float8 over keyed rows (labels below counts.size()).
[[nodiscard]] ExactFloat8Result finalize_exact_float8(ExactFloat8KeyedRows rows,
                                                      ::cudf::column_view counts, bool average,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr);

}
