// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>
#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Computes exact (end_ms - start_ms) * 1000 into signed microseconds. Null
// rows do not participate in overflow detection. The caller owns and zeros the
// one-word overflow flag and synchronizes before publishing the column.
// `end`/`start` address logical row 0 (column_view::data<T>()); each validity
// mask is the unshifted column null_mask() with its row offset
// (column_view::offset()), so sliced columns are read at the right bits.
// A launch error already pending on the calling thread is reported before
// any enqueue and left in place for its owner.
// Timestamp(ms) or Timestamp(us) end/start, each given as microseconds per
// unit (1000 or 1), into exact signed microseconds (PostgreSQL timestamp -
// timestamp), computed exactly, so `overflow` is set exactly when the
// microsecond difference leaves signed 64 bits (PostgreSQL's "interval out
// of range"). With `row_errors` (one device byte per row, or nullptr), such a
// row sets its byte to 1 instead of `overflow`.
cugeo_geometry_cudf_status launch_timestamp_subtract_to_microseconds(
    std::int64_t const* end, std::int64_t end_microseconds_per_unit,
    std::int64_t const* start, std::int64_t start_microseconds_per_unit,
    std::uint8_t const* end_validity, std::uint64_t end_validity_offset,
    std::uint8_t const* start_validity, std::uint64_t start_validity_offset,
    std::uint64_t rows, std::int64_t* output, std::uint32_t* overflow,
    std::uint8_t* row_errors, CUstream stream) noexcept;

// launch_timestamp_subtract_to_microseconds of two Timestamp(ms) columns,
// without `row_errors`.
cugeo_geometry_cudf_status launch_timestamp_subtract_milliseconds(
    std::int64_t const* end, std::int64_t const* start,
    std::uint8_t const* end_validity, std::uint64_t end_validity_offset,
    std::uint8_t const* start_validity, std::uint64_t start_validity_offset,
    std::uint64_t rows, std::int64_t* output, std::uint32_t* overflow,
    CUstream stream) noexcept;

}
