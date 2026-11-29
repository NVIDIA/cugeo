// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <limits>
#include <memory>

namespace cugeo::geometry::cudf::detail {

struct ParquetDecimal final {
  std::int32_t precision{};
  std::int32_t scale{};
};

[[nodiscard]] constexpr bool parquet_decimal_rep_fits_int64(
    ParquetDecimal value) noexcept {
  return value.precision > 0 && value.precision <= 18 && value.scale >= 0 &&
         value.scale <= value.precision;
}

/* Relabel an exact DECIMAL64 scaled representation as INT64 without changing
 * values or validity. This is an ordering-key adapter, not general SQL decimal
 * coercion: the consumer must not expose the scaled representation as a
 * projected numeric value or apply integer comparison/arithmetic semantics. */
[[nodiscard]] std::unique_ptr<::cudf::column>
normalize_parquet_decimal_order_key(std::unique_ptr<::cudf::column>,
                                    ParquetDecimal);

// The word a decimal range check leaves when no row fails.
inline constexpr std::int64_t kNoDecimalOverflow = std::numeric_limits<std::int64_t>::max();

/* Writes to the device word `failure` the first present row of `decimals`
 * (DECIMAL32, DECIMAL64 or DECIMAL128) whose unscaled value v has
 * |v| >= 10^precision, or kNoDecimalOverflow; `failure` is left untouched
 * when the column has no row. A NULL row's payload is not read. precision is
 * 1 to 38. Enqueued on stream; resource serves the reduction's scratch. */
void find_decimal_overflow(::cudf::column_view const& decimals, std::int32_t precision,
                           std::int64_t* failure, ::cuda::stream_ref stream,
                           rmm::device_async_resource_ref resource);

/* The Parquet BYTE_ARRAY decimals `bytes` (a STRING column, each value the
 * big-endian two's-complement unscaled integer in any number of bytes) as a
 * column of `type` (DECIMAL64 or DECIMAL128) with the validity of `bytes`,
 * allocated from resource. Writes to the device word `failure` the first
 * present row whose value v has |v| >= 10^precision, however many bytes
 * encode it, or kNoDecimalOverflow (untouched when there is no row). Such a
 * row, a NULL row and an empty value hold 0. Enqueued on stream. */
[[nodiscard]] std::unique_ptr<::cudf::column> decode_byte_array_decimals(
    ::cudf::column_view const& bytes, ::cudf::data_type type, std::int32_t precision,
    std::int64_t* failure, ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);

}
