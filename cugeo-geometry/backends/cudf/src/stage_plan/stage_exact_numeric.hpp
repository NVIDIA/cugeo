// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

enum class NumericOp : std::uint8_t { kAdd, kSubtract, kMultiply, kDivide, kModulo };
enum class NumericCompare : std::uint8_t { kEqual, kLess, kLessEqual };

// `op` over `a` and `b` (DECIMAL32/64/128 or NUMERIC STRING columns of equal
// size) where both are valid; NULL where either is. `output` is a Decimal
// type of `precision` digits (the value must have the output's scale or a
// smaller one, and fit the precision) or STRING (NUMERIC text at the value's
// own display scale). With `row_errors` (row-error mode, Env::row_errors) a
// row PostgreSQL raises for ("division by zero") sets its byte there instead
// of raising; a value past 154 digits still raises.
[[nodiscard]] std::unique_ptr<::cudf::column> numeric_arithmetic(
    NumericOp op, ::cudf::column_view a, ::cudf::column_view b, ::cudf::data_type output,
    std::int32_t precision, std::uint8_t* row_errors, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

// `a op b` as BOOL8 over two exact numeric columns, NULL where either is.
[[nodiscard]] std::unique_ptr<::cudf::column> numeric_comparison(
    NumericCompare op, ::cudf::column_view a, ::cudf::column_view b, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

// A Decimal or NUMERIC text column as FLOAT64, the nearest binary64 (ties
// to even) as PostgreSQL's numeric_float8.
[[nodiscard]] std::unique_ptr<::cudf::column> exact_float64(::cudf::column_view value,
                                                          ::cuda::stream_ref stream,
                                                          rmm::device_async_resource_ref mr);

}
