// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the byte layout and validity bitmap of cuDF STRING and binary columns
// as the SDK's column descriptors take them, and the zero offsets of zero-row
// text columns.
// Does not own: what the bytes mean, or the refusal a consumer raises for a
// fault.
#pragma once
#include <cugeo/geometry/cudf_interop/contracts/columns.hpp>
#include <cugeo/geometry/cuda/api.h>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <rmm/resource_ref.hpp>
#include <cuda/stream_ref>
#include <memory>

namespace cugeo::geometry::cudf_interop {
// Writes to *span the byte layout of column, whose rows are addressed by the
// column's slice offset:
// - STRING: the offsets child must be INT32 or INT64, else
//   byte_span_fault::offsets_type. Reading the character count blocks on
//   stream. A zero-row STRING column must carry its offsets child (see
//   attach_empty_text_offsets).
// - LIST, when binary: the bytes child must be non-null UINT8 or INT8, else
//   byte_span_fault::list_bytes; chars_bytes is the child's offset plus size.
// - any other type: byte_span_fault::no_layout when binary, otherwise
//   byte_span_fault::none with *span empty (offsets null).
// *span is empty on every fault. Device memory is only described, never read
// or copied.
[[nodiscard]] byte_span_fault view_bytes(::cudf::column_view column, bool binary,
    ::cuda::stream_ref stream, byte_span* span);

// The layout view_bytes writes, with the same faults, without the read: a
// STRING column's chars_bytes is 0, for a caller that addresses the bytes
// through the offsets or knows their count. Reads no device memory and never
// blocks.
[[nodiscard]] byte_span_fault view_layout(::cudf::column_view column, bool binary, byte_span* span);

// The address of the first element of an INT32 or INT64 offsets child,
// honouring the child's own offset as ::cudf::column_view::data<T>() does. The
// parent column's slice offset is not added. Reads no device memory.
[[nodiscard]] const void* offsets_origin(::cudf::column_view offsets) noexcept;

// The validity bitmap of column's rows: empty for a column without a null
// mask, else the mask, ceil((offset + size) / 8) bytes and bit offset
// column.offset(). Reads no device memory.
[[nodiscard]] validity_bitmap column_validity(::cudf::column_view column) noexcept;

// Writes to *output an INT32 column of one zero, allocated from mr and written
// on stream. Returns CUGEO_GEOMETRY_CUDA_SUCCESS, or CUGEO_GEOMETRY_CUDA_DEVICE_ERROR with diagnostic
// naming the CUDA error when the write cannot be enqueued, leaving *output
// null. cuDF and RMM exceptions propagate.
[[nodiscard]] cugeo_geometry_cuda_status zero_offsets(::cuda::stream_ref stream, rmm::device_async_resource_ref mr,
    std::unique_ptr<::cudf::column>* output, cugeo_geometry_cuda_diagnostic* diagnostic);

// libcudf represents a zero-row STRING column without its offsets child (a
// file, row range or filter with no rows; make_empty_column; a gather that
// selects nothing). Gives every zero-row STRING column without children of
// *table one zero offset, so rows + 1 offsets exist for each variable-width
// column; other columns and tables with rows pass through. A rebuilt column
// keeps its data and null-mask buffers, so nullability is preserved.
// All or nothing: every offset is allocated from mr and written on stream
// before *table is released, so *table is unchanged on a failure. Returns
// CUGEO_GEOMETRY_CUDA_SUCCESS, or CUGEO_GEOMETRY_CUDA_DEVICE_ERROR with diagnostic when a write cannot be
// enqueued. A null *table passes through.
[[nodiscard]] cugeo_geometry_cuda_status attach_empty_text_offsets(std::unique_ptr<::cudf::table>* table,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref mr, cugeo_geometry_cuda_diagnostic* diagnostic);
} // namespace cugeo::geometry::cudf_interop
