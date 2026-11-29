// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Coefficient parts below 10^19 keep DECIMAL128 SUM exact below 1.7e19 rows.
// SUM retains the largest display scale; AVG rounds half away from zero at
// select_div_scale. Beyond 154 result digits, or 38 for a NUMERIC MIN/MAX
// argument, CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED is not retryable.

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// The parts of each coefficient c of a Decimal column: c = high * 10^19 +
// low, both with c's sign. Two DECIMAL128 columns at the input's scale,
// without nulls (0 where the input is NULL).
[[nodiscard]] std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>>
split_coefficients(::cudf::column_view decimal, ::cuda::stream_ref stream,
                   rmm::device_async_resource_ref mr);

// NUMERIC SUM/AVG side rows: the INT32 bin (NULL for no entry), then the
// low and high parts (DECIMAL128 scale 0, as split_coefficients) of a value
// (low + high * 10^19) * 10^-bin. When every coefficient fits 38 digits,
// row r is value r at bin = its display scale (NULL where the value is
// NULL). Otherwise the table holds P planes of text.size() rows each, plane
// p's row r (row p * text.size() + r) holding block p of value r's
// coefficient c = sum of block_p * 10^(38p) at bin = display scale - 38p,
// or no entry when value r has no block p (plane 0 always has its entry).
// Every bin is at most the value's display scale, so a group's largest bin
// is its display scale.
[[nodiscard]] std::unique_ptr<::cudf::table> numeric_sum_rows(::cudf::column_view text,
                                                            ::cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr);

// NUMERIC MIN/MAX side rows, one per row of `text`: the INT32 display scale
// (NULL where the value is NULL), then the signed coefficient (DECIMAL128
// scale 0). Within one display scale the coefficient orders the values.
[[nodiscard]] std::unique_ptr<::cudf::table> numeric_extreme_rows(::cudf::column_view text,
                                                                ::cuda::stream_ref stream,
                                                                rmm::device_async_resource_ref mr);

// SUM over a Decimal wider than 18 digits: low + high * 10^19 per group at
// low's scale, as NUMERIC text. No null mask.
[[nodiscard]] std::unique_ptr<::cudf::column> wide_sums(::cudf::column_view low,
                                                      ::cudf::column_view high,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr);

// AVG over Int32/Int64/Decimal: each group's exact sum (DECIMAL128 `low`,
// plus `high` * 10^19 unless `high` is an empty column_view{}) divided by its INT64 count, as
// NUMERIC text; NULL where the count is 0.
[[nodiscard]] std::unique_ptr<::cudf::column> exact_averages(::cudf::column_view low,
                                                           ::cudf::column_view high,
                                                           ::cudf::column_view counts,
                                                           ::cuda::stream_ref stream,
                                                           rmm::device_async_resource_ref mr);

// NUMERIC SUM (or, with `average`, AVG) of each of counts.size() groups from
// side rows (`labels[r]` is side row r's group; `rows` holds the display
// scale, low and high columns of numeric_sum_rows, merged or not): the sum
// at the group's largest display scale, or that sum divided by the group's
// count. NUMERIC text, NULL where the count is 0.
[[nodiscard]] std::unique_ptr<::cudf::column> numeric_side_sums(::cudf::column_view labels,
                                                              ::cudf::table_view rows,
                                                              ::cudf::column_view counts,
                                                              bool average,
                                                              ::cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr);

// NUMERIC MIN (or, with `maximum`, MAX) of each of `groups` groups from side
// rows (`labels` as above; `rows` holds the display scale and coefficient
// columns of numeric_extreme_rows). Among equal values (1.5, 1.50) the
// largest display scale is the result, whatever the input order. NUMERIC
// text, NULL for a group without rows.
[[nodiscard]] std::unique_ptr<::cudf::column> numeric_side_extremes(
    ::cudf::column_view labels, ::cudf::table_view rows, ::cudf::size_type groups, bool maximum,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

// NUMERIC grouping keys of `text` (defined in stage_numeric_group_keys.cu): each value printed at its smallest display
// scale (fraction trailing zeros dropped), so equal values have equal keys,
// and its own display scale (INT32). Both NULL where the value is NULL.
[[nodiscard]] std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>>
numeric_group_keys(::cudf::column_view text, ::cuda::stream_ref stream,
                   rmm::device_async_resource_ref mr);

// Each canonical key (numeric_group_keys) printed at `scales` (INT32, at
// least the key's own scale): a group's displayed key. NULL where the key is.
[[nodiscard]] std::unique_ptr<::cudf::column> numeric_key_display(::cudf::column_view keys,
                                                                ::cudf::column_view scales,
                                                                ::cuda::stream_ref stream,
                                                                rmm::device_async_resource_ref mr);

// The INT64 limbs (defined in stage_exact_limbs.cu) of each value v of
// `values`: high = v >> 32 (arithmetic) and low = v mod 2^32, so
// v = high * 2^32 + low; both 0 where v is NULL, without null masks. `values`
// is INT64 storage (INT64, DECIMAL64, DURATION_MICROSECONDS,
// DURATION_MILLISECONDS) or DECIMAL128 with every |v| < 2^64. Summed over at
// most 2^31 - 1 rows the limbs stay exact in INT64 (|sum of high| < 2^63,
// sum of low < 2^63), so a hash group-by adds them with native 64-bit
// atomics: no 128-bit compare-and-swap loop that rows of one hot group
// serialize on. One cub::DeviceFor on `stream`.
[[nodiscard]] std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>>
sum_limbs(::cudf::column_view values, ::cuda::stream_ref stream,
          rmm::device_async_resource_ref mr);

// Each group's exact sum high * 2^32 + low (defined in stage_exact_limbs.cu)
// from INT64 limb sums (`low` alone where `high` is an empty column_view{}),
// as a non-null DECIMAL128 column at libcudf scale `scale`; a NULL limb sum (a
// group without a value) reads as 0. One cub::DeviceFor on `stream`.
[[nodiscard]] std::unique_ptr<::cudf::column> limb_total(::cudf::column_view high,
                                                       ::cudf::column_view low,
                                                       std::int32_t scale,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr);

}
