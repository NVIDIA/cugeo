// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "filegdb_columns.hpp"

namespace cugeo::geometry::cudf::detail::filegdb {
struct VariableRequest final {
  ValueSpan const* spans;
  FieldType type;
};
struct VariableColumns final {
  std::vector<std::unique_ptr<::cudf::column>> columns;
  bool text_contains_nul{};
};
// Materializes already bounded spans as STRING or LIST<UINT8>. String fields
// honor the table encoding; XML is UTF-8. GUIDs use uppercase brace/hyphen
// spelling and little-endian GUID components. NULL and empty remain distinct.
// Batches count and validation readbacks across requests. Reports embedded NUL
// in text without rejecting or changing its bytes.
// Uses the supplied resource/stream and retires all queued source reads before
// return or failure. Malformed Unicode is CUGEO_GEOMETRY_CUDF_IO_ERROR; output extents beyond
// libcudf's offsets/child limits are CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED.
VariableColumns read_variables(DeviceRecords const& input,
    std::span<VariableRequest const> requests, bool strings_utf8,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);
}
