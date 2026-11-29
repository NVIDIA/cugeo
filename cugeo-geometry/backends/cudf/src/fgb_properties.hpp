// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Device decode of FlatGeobuf feature properties into libcudf columns. The
// features buffer holds size-prefixed Feature FlatBuffers at the given byte
// offsets (device); nothing in it is trusted.

#include "fgb_format.hpp"

#include <cudf/column/column.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace cugeo::geometry::cudf::detail::fgb {

struct DeviceFeatures final {
  std::uint8_t const* data{};
  std::uint64_t bytes{};
  std::uint64_t const* offsets{};  // rows entries
  std::uint64_t rows{};
};

// One projected column: its header column index.
struct Projected final {
  std::uint32_t column{};
};

// cudf type of a column: BOOL8; INT32 for Byte, UByte, Short, UShort and
// Int; INT64 for UInt, Long and ULong (range-checked); FLOAT64 for Float
// (widened exactly) and Double; STRING for String, Json, DateTime (the
// stored ISO 8601 text) and Binary (raw bytes).
//
// Reads every projected column of every row. The property buffer of each
// feature is walked (u16 column index, then a fixed-width value or a u32
// length and bytes); a malformed FlatBuffer, an unknown column index, a
// value past the buffer, a projected column given twice, a missing value
// of a non-nullable column, text that is not UTF-8, a Bool other than 0/1,
// a ULong above INT64_MAX or per-feature columns is CUGEO_GEOMETRY_CUDF_IO_ERROR naming
// "feature F (selected row R)": F = feature_index[R], the file-order
// feature ordinal, and R the lowest failing row.
std::vector<std::unique_ptr<::cudf::column>> read_properties(
    DeviceFeatures const& features, std::vector<Column> const& columns,
    std::vector<Projected> const& projected,
    std::vector<std::uint64_t> const& feature_index, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);

}
