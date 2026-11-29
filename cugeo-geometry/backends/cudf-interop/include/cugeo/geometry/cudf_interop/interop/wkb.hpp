// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: conversion between cuDF byte columns of WKB and owned SDK geometry.
// Does not own: topology assurance, query policy, streams or index lifecycle.
#pragma once
#include <cugeo/geometry/cudf_interop/contracts/columns.hpp>
#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <rmm/resource_ref.hpp>
#include <cuda/stream_ref>
#include <cstdint>
#include <memory>
#include <optional>

namespace cugeo::geometry::cudf_interop {
// Sets the column fields of *description for a STRING column of WKB, or of hex
// WKB text, whose byte layout is bytes (view_bytes): rows, offsets, payload,
// CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64 added to flags for Int64 offsets, and the Arrow
// validity bitmap (CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP when the column has a null
// mask; otherwise the all-valid default stays). Every other field, including
// the other flags, is the caller's. The descriptor borrows the column's device
// memory.
// With bytes empty (offsets null) the column must have no rows: its single
// zero offset is allocated from mr on producer and kept in *empty_offsets,
// which must outlive the SDK call that reads the descriptor; the descriptor
// then carries no payload and no validity. Returns CUGEO_GEOMETRY_CUDA_SUCCESS, or the
// status of zero_offsets with diagnostic filled. Throws std::invalid_argument
// for empty bytes of a column with rows. *empty_offsets is null whenever
// bytes was used.
[[nodiscard]] cugeo_geometry_cuda_status describe_wkb_column(::cudf::column_view column, const byte_span& bytes,
    ::cuda::stream_ref producer, rmm::device_async_resource_ref mr, cugeo_geometry_cuda_cuda_wkb_column_desc* description,
    std::unique_ptr<::cudf::column>* empty_offsets, cugeo_geometry_cuda_diagnostic* diagnostic);

// Decodes a borrowed cuDF STRING column of WKB (Int32 or Int64 offsets, any
// slice offset, NULL rows by its null mask) as geometry of the declared
// family with identity (SRID, assurance, version), on the SDK context
// (any admits every XY root family, including GeometryCollection transport),
// `context` bound to CUDA context `cuda` and device ordinal `device`. Row
// states (NULL, EMPTY, nonempty) follow cugeo_geometry_cuda_geometry_decode_wkb_device.
// The SDK orders its reads after the work enqueued on producer before the
// call and copies what it keeps, with no host copy of payload, offsets or
// row IDs: the column's owner may release it once the call returns. mr
// allocates, on producer, the single zero offset an empty column needs.
// diagnostic is an initialized cugeo_geometry_cuda_diagnostic. options adds its SDK decode
// flags (wkb_decode_options): with project_xy a record with Z or M decodes as
// XY and is no mismatch; with explicit_srid a record's EWKB SRID gives way to
// identity.srid instead of failing with CUGEO_GEOMETRY_CUDA_CRS_MISMATCH.
//
// Publishes owned geometry in *output only when status is CUGEO_GEOMETRY_CUDA_SUCCESS and
// mismatch is false. A failed decode returns its SDK status with diagnostic
// filled: CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR for malformed WKB, CUGEO_GEOMETRY_CUDA_CAPACITY when the
// context's device budget or its resource is exhausted. mismatch reports
// data that decodes but contradicts the declared family or XY axes. Throws
// std::invalid_argument for a null output, a column that is not STRING or
// offsets that are neither INT32 nor INT64; cuDF and RMM exceptions
// propagate. *output is null on every path that publishes nothing.
[[nodiscard]] wkb_decode decode_wkb(cugeo_geometry_cuda_context* context, CUcontext cuda, int32_t device,
    ::cudf::column_view column, wkb_family family, cugeo_geometry_cuda_geometry_identity identity,
    ::cuda::stream_ref producer, rmm::device_async_resource_ref mr,
    cugeo_geometry_cuda_geometry** output, cugeo_geometry_cuda_diagnostic* diagnostic, wkb_decode_options options = {});

// Exports the first `rows` rows of geometry as a cuDF STRING column of WKB
// (EWKB for WKB-kind storage with nonzero identity SRID, ISO otherwise)
// with the geometry's NULL rows as NULL, copied on stream into memory from
// mr: Int32 offsets while the payload is at most INT32_MAX bytes, Int64
// offsets past it (copy_wkb_export with the default bounds and no measured
// row). Blocks on stream before returning or throwing, after which the
// column owns no SDK storage. Returns CUGEO_GEOMETRY_CUDA_SUCCESS and sets *output, or a
// status with *output null and diagnostic filled: the SDK export's, or
// CUGEO_GEOMETRY_CUDA_UNSUPPORTED (missing capability) when rows is INT32_MAX or more,
// which the offsets of a cuDF STRING column cannot index (before any SDK
// call or allocation), or when one row is longer than INT32_MAX bytes.
// Throws std::runtime_error when the SDK's Arrow array is not the large
// Binary layout it documents; cuDF and RMM exceptions propagate.
[[nodiscard]] cugeo_geometry_cuda_status export_wkb(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry,
    uint64_t rows, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr,
    std::unique_ptr<::cudf::column>* output, cugeo_geometry_cuda_diagnostic* diagnostic);

// The byte bounds of copy_wkb_export, each at most INT32_MAX: the largest
// payload kept with Int32 offsets, and the longest row a libcudf string
// holds. With keep_int64, an absent row bound copies private WKB state
// without imposing the libcudf string-view length limit.
struct wkb_copy_bounds {
  uint64_t int32_payload = uint64_t(INT32_MAX);
  std::optional<uint64_t> row = uint64_t(INT32_MAX);
  bool keep_int64 = false;
};

// Copies the rows, bytes and NULL rows of a WKB, EWKB, ORDER_KEY or WKT export
// taken with Int64 offsets into *output, from mr on stream: Int32 offsets
// when !bounds.keep_int64 and payload_bytes is at most bounds.int32_payload,
// else Int64 offsets.
// With a row bound, a longer row returns CUGEO_GEOMETRY_CUDA_UNSUPPORTED (missing capability)
// with *output null and diagnostic filled, before any column is built. No
// row can be longer while payload_bytes is at most bounds.row, so only a
// larger payload is checked: against longest_row, the caller's measurement
// of the export's longest row in bytes, or, without one, by copying the
// rows + 1 Int64 offsets (8 bytes per row) to the host and reading their
// largest difference, which waits for stream. The copy is enqueued on
// stream and not waited for: on every exit, throwing included, retention
// holds exported until the work enqueued on stream so far completes, and
// *output is ready on stream. Retaining releases the owners retention has
// seen complete, whose destructors may block (stream_retention). Returns
// CUGEO_GEOMETRY_CUDA_SUCCESS otherwise. Throws std::invalid_argument for a null export,
// when a bound exceeds INT32_MAX, an absent row bound lacks keep_int64,
// or the export's schema is neither large binary
// ("Z") nor large utf8 ("U"); cuDF and RMM exceptions propagate.
[[nodiscard]] cugeo_geometry_cuda_status copy_wkb_export(std::shared_ptr<const geometry_export> exported,
    const wkb_copy_bounds& bounds, std::optional<uint64_t> longest_row, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr, stream_retention& retention, std::unique_ptr<::cudf::column>* output,
    cugeo_geometry_cuda_diagnostic* diagnostic);
} // namespace cugeo::geometry::cudf_interop
