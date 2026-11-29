// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>

#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage {

// PostgreSQL float8 total order as a signed 64-bit key: -inf < ... < -0 = +0 <
// ... < +inf < NaN, every NaN equal. Comparisons, grouping, MIN/MAX and
// ordering of Float64 values run on these keys, so neither IEEE comparison
// (NaN unordered, -0 != +0 bitwise) nor a library comparator's NaN policy can
// leak into SQL results. Elementwise; NULL payloads map to arbitrary keys.
[[nodiscard]] std::int64_t float64_total_order_key(double value) noexcept;
[[nodiscard]] double float64_from_total_order_key(std::int64_t key) noexcept;

// [first, first + rows) into `output`; no host synchronization.
cugeo_geometry_cudf_status launch_sequence(std::uint64_t* output, std::uint64_t first, std::uint64_t rows,
                             CUstream stream) noexcept;
cugeo_geometry_cudf_status launch_sequence(std::int32_t* output, std::int32_t first, std::uint64_t rows,
                             CUstream stream) noexcept;

// Microsecond counts as millisecond counts, never widened, so a comparison
// with a millisecond operand cannot overflow: rows [0, rows) of `input`
// (validity `mask` at bit `offset`, null when every row is present) into
// `output`, floored or (kCeil) rounded up; `remainder`, when not null, gets
// each count minus its floor times 1000 (0 to 999). A NULL row gets 0 in
// both.
enum class MillisFold : std::uint8_t { kFloor, kCeil };
cugeo_geometry_cudf_status launch_micros_to_millis(std::int64_t const* input, std::uint32_t const* mask,
                                     std::int32_t offset, std::uint64_t rows, MillisFold fold,
                                     std::int64_t* output, std::int64_t* remainder,
                                     CUstream stream) noexcept;

cugeo_geometry_cudf_status launch_float64_total_order_keys(double const* input,
                                             std::int64_t* output,
                                             std::uint64_t rows,
                                             CUstream stream) noexcept;
cugeo_geometry_cudf_status launch_float64_from_total_order_keys(std::int64_t const* input,
                                                  double* output,
                                                  std::uint64_t rows,
                                                  CUstream stream) noexcept;
// Box extreme keys (float64_bound_key) and their values.
cugeo_geometry_cudf_status launch_float64_bound_keys(double const* input, std::int64_t* output,
                                       std::uint64_t rows, bool maximum,
                                       CUstream stream) noexcept;
cugeo_geometry_cudf_status launch_float64_from_bound_keys(std::int64_t const* input, double* output,
                                            std::uint64_t rows, CUstream stream) noexcept;

}
