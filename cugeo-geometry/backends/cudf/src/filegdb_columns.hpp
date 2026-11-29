// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "filegdb_format.hpp"

#include <cudf/column/column.hpp>
#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <span>

namespace cugeo::geometry::cudf::detail::filegdb {

struct DeviceRecords final {
  std::uint8_t const* data{};
  std::uint64_t bytes{};
  RowSpan const* records{};
  std::uint64_t rows{};
};
struct FieldRequest final {
  std::uint32_t field{};
  bool payload_only{};
};
struct ValueSpan final {
  std::uint64_t offset{};
  std::uint32_t bytes{};
  bool valid{};
};
struct DecodedColumns final {
  // Request order; payload-only requests have no materialized column.
  std::vector<std::unique_ptr<::cudf::column>> columns;
  // Device ValueSpan[requests][rows], addressed within DeviceRecords::data.
  rmm::device_buffer spans;
  bool text_contains_nul{};
};

// CPU-only request/type/extent admission; allocates only host metadata.
// Uses the same typed refusals as read_columns, before source staging.
void validate_columns(Schema const&, std::span<FieldRequest const>, std::uint64_t rows);

// Requests are unique schema indices; invalid selections are
// CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. Text is STRING; Binary is LIST<UINT8>.
// Walks each schema-ordered record once through its last demanded field.
// Null fields consume no payload. Integers and finite floats widen losslessly to INT32/FLOAT64;
// signed zero is preserved. OIDs
// become INT64 from RowSpan::object_id, independently of dense row position.
// Ordinary DateTime rounds days since 1899-12-30 to whole seconds, then
// TIMESTAMP_MILLISECONDS without timezone. Nonfinite days are CUGEO_GEOMETRY_CUDF_IO_ERROR.
// Milliseconds beyond Int64 raise CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, "timestamp out of range".
// Payload requests expose bounded bytes, without geometry evaluation.
// Corrupt consumed spans raise CUGEO_GEOMETRY_CUDF_IO_ERROR; unsupported demanded columns
// raise CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Input counts beyond libcudf extents raise
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED. Actual host exhaustion raises HostAllocationFailed.
// Allocations use resource/stream. The call retires all queued input reads,
// including on failure. Inputs must be ready on stream and live for the call;
// a later consumer of returned spans must retain the original input bytes.
DecodedColumns read_columns(Schema const& schema, DeviceRecords const& records,
                            std::span<FieldRequest const> requests, ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref resource);

}
