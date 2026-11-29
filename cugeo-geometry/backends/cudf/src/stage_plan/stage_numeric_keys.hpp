// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// Ordering keys for a stage NUMERIC value column: the value each row prints
// (AVG's select_div_scale quotient, a numeric division, or exact numeric
// arithmetic), whose display scale differs per row. SQL orders by that
// printed value, so two groups whose averages round equal tie and the next
// key decides; equal values at different scales (1.5, 1.50) tie too.
//
// The key is two columns, compared lexicographically: an INT32 holding the
// sign and decimal exponent (zero for zero) and a DECIMAL128 (scale 0)
// holding the signed coefficient's leading 38 digits, left-aligned. When a
// value's coefficient needs more than 38 digits (the wide tier,
// stage_exact_wide.cuh), a third STRING column follows for every row: the
// digits after the leading 38, trailing zeros dropped, as text whose byte
// order continues the value order (the digits when positive; their nines'
// complement and a closing '~' when negative, so a longer magnitude sorts
// lower). Each row's key depends on that row alone, so the order of any two
// values is the same whichever rows share their batch; the column count is
// per call, and every row of one call has the same form. NULL rows are NULL
// in every column. Text whose coefficient needs more than 154 digits
// raises CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED; text that is not `[-]digits[.digits]` is an
// internal failure (the stage produced it).
[[nodiscard]] std::vector<std::unique_ptr<::cudf::column>> numeric_order_keys(
    ::cudf::column_view text, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

// Hash-join keys of an exact numeric column (Decimal or NUMERIC text): the
// order keys always in their three-column form, so that two columns' keys
// are equal exactly when their values are, whatever each column's widest
// value (a value of at most 38 digits has an empty tail, or "~" when
// negative, in that form; its first two columns are the narrow form's).
// NULL rows are NULL in every column. A value beyond 154 digits raises
// CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, as numeric_order_keys.
[[nodiscard]] std::vector<std::unique_ptr<::cudf::column>> numeric_equality_keys(
    ::cudf::column_view value, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

}
