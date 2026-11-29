// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage {

// kExactAdd, kExactSubtract, kMultiply, kExactDivide or kModulo over
// `relation`.
[[nodiscard]] Column exact_arithmetic(Env& env, Expr const& expression,
                                      Frame const& relation);

// kToNumeric: the integer operand as NUMERIC text (scale zero).
[[nodiscard]] Column to_numeric(Env& env, Expr const& expression, Frame const& relation);

// kToText: the integer operand as its PostgreSQL decimal text.
[[nodiscard]] Column to_text(Env& env, Expr const& expression, Frame const& relation);

// kToDecimal: the integer operand as Decimal(10,0) / Decimal(19,0).
[[nodiscard]] Column to_decimal(Env& env, Expr const& expression, Frame const& relation);

// A Decimal or NUMERIC value (column or scalar) as FLOAT64, correctly
// rounded.
[[nodiscard]] Column exact_to_float64(Env& env, Column const& value);

// --- device launchers (stage_exact_arithmetic.cu) -------------------------

enum class IntegerOp : std::uint8_t { kAdd, kSubtract, kMultiply, kDivide, kModulo };

// out[row] = a[row] op b[row] where `valid` (may be null: all valid) is set;
// raises the error of the first raising row ("division by zero", "integer
// out of range" / "bigint out of range"). With `row_errors` (row-error mode,
// Env::row_errors) each raising row sets its byte there instead and nothing
// raises.
void integer_arithmetic(std::int32_t const* a, std::int32_t const* b,
                        ::cudf::bitmask_type const* valid, ::cudf::size_type rows, IntegerOp op,
                        std::int32_t* out, std::uint8_t* row_errors, ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr);
void integer_arithmetic(std::int64_t const* a, std::int64_t const* b,
                        ::cudf::bitmask_type const* valid, ::cudf::size_type rows, IntegerOp op,
                        std::int64_t* out, std::uint8_t* row_errors, ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr);

}
