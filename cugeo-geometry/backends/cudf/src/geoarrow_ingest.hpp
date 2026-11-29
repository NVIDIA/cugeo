// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "geoarrow_schema.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda/stream_ref>
#include <cudf/column/column_view.hpp>

#include <cstdint>
#include <span>
#include <string>
#include <memory>
#include <memory_resource>
#include <vector>

namespace cudf {
class column;
}

namespace cugeo::geometry::cudf::detail {
class NativeContextState;

struct GeoArrowInput final {
  ::cudf::column_view column;
  GeoArrowFamily family;
  GeoArrowDimensions dimensions;
};

// Normalizes one batch's native fields into owned private EWKB columns in
// field order through the Arrow source import owner. Fields share a row
// count; their families and dimensions are independent. Writes precede the
// blocking call on the context stream; input buffers may be released on
// return, including failure. The source owns its CRS/edge facts separately.
// The host resource owns the result container and outlives it.
[[nodiscard]] std::pmr::vector<std::unique_ptr<::cudf::column>> normalize_geoarrow_columns(
    NativeContextState&, std::span<GeoArrowInput const>, ::cuda::stream_ref,
    std::pmr::memory_resource*);

// Native GeoArrow ingest. Every geometry the backend hands to CugeoGeometryCuda from
// device memory enters through cugeo_geometry_cuda_geometry_import_arrow_device; these
// helpers are the only producers of the Arrow C Device records it reads.

// Metadata declaring only the native GeoArrow extension's storage layout.
// The caller admits and retains CRS/edge interpretation before using this
// temporary metadata for an SDK import; the returned bytes outlive that call.
[[nodiscard]] std::string geoarrow_storage_metadata(std::string_view extension);

// Length of one Arrow C metadata blob (int32 count, then length-prefixed key
// and value bytes), or StatusError(TYPE_MISMATCH) when it is negative or
// exceeds the recognizer's bounds. A null blob has length zero.
[[nodiscard]] std::span<char const> arrow_metadata_blob(char const* metadata);

// Imports one libcudf column holding a native GeoArrow geometry of `family`
// (not wkb) and `dimensions`: LIST levels (INT32 or INT64 offsets) over a
// STRUCT of FLOAT64 x, y[, z][, m] children. Only the top level may carry
// nulls. The view's buffers are exported zero-copy as an Arrow C Device array,
// admitted by recognize_geoarrow_layout, ordered after `stream` with an event
// and copied into provider-owned storage by the blocking SDK import. The
// column may be released as soon as this returns. The returned geometry holds
// one caller reference.
[[nodiscard]] cugeo_geometry_cuda_geometry* import_geoarrow_column(
    cugeo_geometry_cuda_context* spatial_context, ::cudf::column_view const& column,
    GeoArrowFamily family, GeoArrowDimensions dimensions, std::uint32_t kind,
    cugeo_geometry_cuda_geometry_identity identity, std::int32_t device_ordinal,
    ::cuda::stream_ref stream);

// Same-image bridge for a caller-built cugeo_geometry_cuda_cuda_geoarrow_desc: the schema
// must first be admitted by recognize_geoarrow_layout, then the SDK import
// runs on the context's CugeoGeometryCuda child context.
[[nodiscard]] cugeo_geometry_cuda_geometry* import_geoarrow_descriptor(
    cugeo_geometry_cuda_context* spatial_context, cugeo_geometry_cuda_cuda_geoarrow_desc const& descriptor);

// import_geoarrow_descriptor of a descriptor whose array has no sync_event,
// enqueued on `stream` without a host wait (the stream-ordered import of
// cugeo/geometry/cuda/cuda_interop/geometry_import.h): the array's buffers are read
// after every write enqueued on `stream` before the call and stay borrowed
// until `stream` passes the import. A row failure is written to the device
// word `failure` (zero when the import succeeds) for the caller to decode with
// cugeo_geometry_cuda_stream_failure_status; the returned geometry is pending, so only a
// stream-ordered export, retain and release accept it. Throws
// StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) for an array with a sync_event or a null
// `failure`, and the import's status for a refusal before any work is queued.
[[nodiscard]] cugeo_geometry_cuda_geometry* import_geoarrow_descriptor(
    cugeo_geometry_cuda_context* spatial_context, cugeo_geometry_cuda_cuda_geoarrow_desc const& descriptor,
    ::cuda::stream_ref stream, std::uint64_t* failure);

}
