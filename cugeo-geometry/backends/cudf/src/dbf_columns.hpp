// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dbf_format.hpp"

#include <cudf/column/column.hpp>

#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail::dbf {

// A device-resident .dbf record area. Record r starts at
// bytes + r * record_bytes with its deletion flag; live maps each table row to
// its record ordinal (null: row r is record r).
struct DeviceRecords final {
  std::uint8_t const* bytes{};
  std::uint64_t record_bytes{};
  std::uint64_t const* live{};
  std::uint64_t rows{};
};

// Copies the deletion flag byte of every record whose flag lies in a staged
// chunk: chunk holds bytes [chunk_offset, chunk_offset + chunk_bytes) of the
// record area, and flags[r] receives the byte at r * record_bytes.
void extract_flags(std::uint8_t const* chunk, std::uint64_t chunk_offset,
                   std::uint64_t chunk_bytes, std::uint64_t record_bytes,
                   std::uint64_t records, std::uint8_t* flags,
                   ::cuda::stream_ref stream);

// The live-row map from one flag byte per record: ' ' is live and '*'
// deleted, selected in record order with cub::DeviceSelect::Flagged. Any
// other flag is CUGEO_GEOMETRY_CUDF_IO_ERROR naming the lowest such record. live is empty
// when no record is deleted (row r is then record r). One synchronization.
struct LiveRows final {
  rmm::device_buffer live;
  std::uint64_t rows{};
};
[[nodiscard]] LiveRows select_live(std::uint8_t const* flags,
                                   std::uint64_t records,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref resource);

// Parses `fields` of every live row into libcudf columns on `stream`, all in
// one pass per field and one blocking synchronization for the whole
// projection (errors, null counts and text sizes). Int32/Int64/Decimal/
// Float64/Date/Logical/Text fields only; the caller rejects opaque fields and
// UNSUPPORTED codepages. A malformed value is CUGEO_GEOMETRY_CUDF_IO_ERROR naming the
// lowest failing row (and, within it, the first failing field).
[[nodiscard]] std::vector<std::unique_ptr<::cudf::column>> read_columns(
    DeviceRecords const& records, std::span<Field const* const> fields,
    std::uint32_t codepage, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);

}
