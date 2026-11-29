// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The cugeo_geometry_cudf_status a failure with each CugeoGeometryCuda status reports in each
// context of backends/cudf/contracts/status-classes.toml, written by
// hand from the meaning of the statuses in cugeo/geometry/cuda/api.h and
// cugeo/geometry/cudf/api.h and the contexts' docs: the oracle the generated mappers
// and their call sites are tested against. It never reads the generated rows,
// so a changed table row fails the tests until this table changes with it.
#pragma once

#include "cugeo/geometry/cudf/api.h"
#include "status_classes.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <cstdio>
#include <cstdlib>

namespace sdk_status_expectations {

using cugeo::geometry::cudf::detail::SdkStatusMap;

// One context of the table, as a member of SdkStatusMap.
using Context = cugeo_geometry_cudf_status SdkStatusMap::*;

struct Expected final {
  cugeo_geometry_cuda_status status;
  SdkStatusMap map;
};

inline constexpr Expected kExpected[] = {
    // A success raised as a failure is the provider's broken contract.
    {CUGEO_GEOMETRY_CUDA_SUCCESS,
     {.spatial = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}},
    // Only a decoded row is the input's; a descriptor cugeo-geometry-cudf built, or a
    // GeoJSON frame the report does not explain, is its own defect.
    {CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
     {.spatial = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .decode = CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}},
    {CUGEO_GEOMETRY_CUDA_CAPACITY,
     {.spatial = CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
      .decode = CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
      .geometry_export = CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED}},
    {CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
     {.spatial = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}},
    // An operation on held state the SDK does not execute, evaluations
    // included, is a backend mismatch: a missing capability planning refuses
    // where the program or the declared inputs show it. Rows it does not
    // decode or export are routed elsewhere.
    {CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
     {.spatial = CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH,
      .decode = CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE}},
    {CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
     {.spatial = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
      .decode = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
      .geometry_export = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH}},
    // No cugeo-geometry-cudf call passes a cancel token.
    {CUGEO_GEOMETRY_CUDA_CANCELLED,
     {.spatial = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}},
    {CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
     {.spatial = CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH,
      .decode = CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH,
      .geometry_export = CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH}},
    {CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
     {.spatial = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
      .decode = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
      .geometry_export = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH}},
    {CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,
     {.spatial = CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
      .decode = CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
      .geometry_export = CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED}},
    {CUGEO_GEOMETRY_CUDA_NOT_READY,
     {.spatial = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}},
    // Encoded-label retention gaps differ from contradictory normalized declarations.
    {CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
     {.spatial = CUGEO_GEOMETRY_CUDF_MIXED_SRID,
      .decode = CUGEO_GEOMETRY_CUDF_SRID_MISMATCH,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_DATA_CONTRACT,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_MIXED_SRID,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}},
    {CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,
     {.spatial = CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS,
      .decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}},
    {CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE,
     {.spatial = CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE,
      .decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}},
    {CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED,
     {.spatial = CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED,
      .decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}},
    {CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED,
     {.spatial = CUGEO_GEOMETRY_CUDF_GEOMETRY_EVALUATION_FAILED,
      .decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .undeclared_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      .geometry_export = CUGEO_GEOMETRY_CUDF_GEOMETRY_EVALUATION_FAILED,
      .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE}},
};

// What a value the SDK status enum does not define reports.
inline constexpr SdkStatusMap kExpectedUndefined{
    .spatial = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
    .decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
    .undeclared_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
    .encoded_srid_decode = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
    .geometry_export = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
    .geojson_frame = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE};

// Whether cugeo/geometry/cuda/api.h defines status, by the generated enumerator list.
inline bool defined(cugeo_geometry_cuda_status status) noexcept {
  for (auto const& row : cugeo::geometry::cudf::detail::kSdkStatusRows)
    if (row.status == status) return true;
  return false;
}

// The expected cugeo_geometry_cudf_status of a failure with status in context; aborts for a
// status the header defines and this table omits.
inline cugeo_geometry_cudf_status expected(cugeo_geometry_cuda_status status, Context context) {
  for (auto const& row : kExpected)
    if (row.status == status) return row.map.*context;
  if (defined(status)) {
    std::fprintf(stderr, "SDK status %d has no row in sdk_status_expectations.hpp\n",
                 static_cast<int>(status));
    std::abort();
  }
  return kExpectedUndefined.*context;
}

// Independent expectations from the SDK status contracts. Unknown values and
// a success without output are provider failures, never fast-path declines.
inline bool declines(cugeo_geometry_cuda_status status) {
  switch (status) {
    case CUGEO_GEOMETRY_CUDA_CAPACITY:
    case CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED:
    case CUGEO_GEOMETRY_CUDA_UNSUPPORTED:
    case CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION: return true;
    case CUGEO_GEOMETRY_CUDA_SUCCESS:
    case CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR:
    case CUGEO_GEOMETRY_CUDA_DEVICE_ERROR:
    case CUGEO_GEOMETRY_CUDA_STALE_RESOURCE:
    case CUGEO_GEOMETRY_CUDA_CANCELLED:
    case CUGEO_GEOMETRY_CUDA_WRONG_OWNER:
    case CUGEO_GEOMETRY_CUDA_NOT_READY:
    case CUGEO_GEOMETRY_CUDA_CRS_MISMATCH:
    case CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS:
    case CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE:
    case CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED:
    case CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED: return false;
  }
  if (defined(status)) std::abort();
  return false;
}

}
