// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/geometry/cudf_interop/interop/bytes.hpp>

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail {

/* The byte layout of view (cudf_interop view_bytes) for a native record. For
 * slices, offsets points at the slice's first offset while chars remains the
 * allocation base that those (possibly nonzero) offsets address. libcudf large
 * string/binary columns publish Int64 offsets (offset_width 8). A column of no
 * byte layout, when not `binary`, gives an empty span (offsets null).
 * Throws StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH) for offsets that are not INT32 or
 * INT64, a binary LIST without non-null byte children and a binary column of
 * another type. */
[[nodiscard]] cugeo::geometry::cudf_interop::byte_span parquet_byte_span(::cudf::column_view, bool binary,
                                                               ::cuda::stream_ref);

/* parquet_byte_span without the read (cudf_interop view_layout): a STRING
 * column's chars_bytes is 0. Reads no device memory; throws as
 * parquet_byte_span does. */
[[nodiscard]] cugeo::geometry::cudf_interop::byte_span parquet_byte_layout(::cudf::column_view, bool binary);

/* cudf_interop attach_empty_text_offsets for a native source: every zero-row
 * STRING column of `table` without offsets gains one zero offset, allocated
 * from `resource` on `stream`, and the table is returned. All or nothing.
 * Throws StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) when a write cannot be enqueued. */
[[nodiscard]] std::unique_ptr<::cudf::table> attach_empty_text_offsets(
    std::unique_ptr<::cudf::table> table, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);

}
