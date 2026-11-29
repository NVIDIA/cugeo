// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the mapping of fragment field, assurance and profile codes to cuDF
// types, interop WKB families, SDK assurances, geometry identities, SDK
// profiles and WKB decode options, the declaration check of a runtime table, and the Velox errors of
// WKB decode and export.
// Does not own: canonical admission, spatial computation or operator state.
#pragma once
#include <cugeo/geometry/fragment.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/cudf_interop/contracts/columns.hpp>
#include <cugeo/geometry/cudf_interop/contracts/session_options.hpp>
#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <memory>
#include <vector>
namespace cugeo::geometry::velox {
// The physical cuDF type of an admitted field kind; VELOX_FAIL for any other.
::cudf::data_type physicalColumnType(uint32_t kind);
// The WKB type code of an admitted single-family Geometry declaration.
// Select owns operand admission; a non-Geometry or nonsingleton declaration
// violates the admitted-input invariant and raises VELOX_CHECK.
CuGeoGeometryFamily declaredFamily(const CuGeoGeometryFragmentField&);
// The interop family of an admitted geometry family (1 Point, 3 Polygon);
// VELOX_FAIL for any other.
cudf_interop::wkb_family wkbFamily(uint32_t family);
// The SDK assurance of a declared CUGEO_GEOMETRY_ASSURANCE_* value.
inline uint32_t sdkAssurance(uint32_t declared) {
  return declared == CUGEO_GEOMETRY_ASSURANCE_VALID     ? CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID
         : declared == CUGEO_GEOMETRY_ASSURANCE_INVALID ? CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID
                                               : CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
}
// A new geometry identity for a column with the declared CUGEO_GEOMETRY_ASSURANCE_*
// value, in SRID 0 as both CUGEO_GEOMETRY_PROFILE_* values declare.
inline cugeo_geometry_cuda_geometry_identity geometryIdentity(uint32_t declared) {
  return cudf_interop::geometry_identity(sdkAssurance(declared), 0);
}
// The SDK behavior profile a recipe's CUGEO_GEOMETRY_PROFILE_* value runs
// under: both supported profiles use cudf_interop::postgis. Presto meaning
// reaches the SDK through wkbDecodeOptions. Other values raise
// RefusalClass::MissingCapability.
inline cudf_interop::semantic_profile sdkProfile(uint32_t declared) {
  require(declared == CUGEO_GEOMETRY_PROFILE_POSTGIS || declared == CUGEO_GEOMETRY_PROFILE_PRESTO,
      RefusalClass::MissingCapability, "cuGeo profile", "the SDK executes the PostGIS and Presto profiles only");
  return cudf_interop::postgis;
}
// The WKB decode options of a recipe's CUGEO_GEOMETRY_PROFILE_* value: under
// Presto, Z and M are dropped and an EWKB SRID is ignored for the declared
// SRID 0, as Velox decodes WKB; the other profile applies neither option.
inline cudf_interop::wkb_decode_options wkbDecodeOptions(uint32_t declared) {
  const bool presto = declared == CUGEO_GEOMETRY_PROFILE_PRESTO;
  return {.project_xy = presto, .explicit_srid = presto};
}
// Raises RefusalClass::UnsupportedMeaning when the table's column count,
// a column's physical type, or a NULL in a non-nullable column contradicts
// the fields. Counting NULLs runs on stream with temporaries from mr.
void validateColumns(::cudf::table_view, const std::vector<CuGeoGeometryFragmentField>&,
    ::cuda::stream_ref,rmm::device_async_resource_ref);
// Decodes a declared WKB column with cudf_interop::decode_wkb under options
// (wkbDecodeOptions of the recipe's profile) after the work queued on
// producer; temporaries come from mr. Raises what checkDecode maps the status
// to under the identity's SRID (malformed WKB is kInvalidGeometry, an EWKB
// SRID other than a nonzero declared one kSridMismatch and under SRID 0
// kDataContract, an exhausted budget ResourceLimit), and
// RefusalClass::UnsupportedMeaning when the data holds another family, or Z
// or M coordinates without options.project_xy.
cugeo::geometry::cuda::geometry decodeWkb(const cudf_interop::spatial_session&, ::cudf::column_view,
    uint32_t family, cugeo_geometry_cuda_geometry_identity, ::cuda::stream_ref producer, rmm::device_async_resource_ref,
    cudf_interop::wkb_decode_options options = {});
// Exports rows of geometry to a WKB STRING column allocated from mr, through
// cudf_interop::export_wkb. Raises what checkSpatial maps the status to.
std::unique_ptr<::cudf::column> exportWkb(const cudf_interop::spatial_session&, cugeo_geometry_cuda_geometry*,
    uint64_t rows, ::cuda::stream_ref, rmm::device_async_resource_ref);
} // namespace cugeo::geometry::velox
