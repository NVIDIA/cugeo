// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: typed scalar-fragment requests and immutable authority lifetime.
// Does not own: canonical binding, GPU values, evaluation or engine types.
#pragma once
#include <cugeo/geometry/fragment.h>
#ifdef __cplusplus
extern "C" {
#endif
// The scalar operation vocabulary. Area, Centroid, XMin and NPoints take one
// geometry argument; Distance and DWithin take two over the same row domain.
typedef uint32_t CuGeoGeometryFunctionOperation;
enum {
  CUGEO_GEOMETRY_FUNCTION_AREA = 1, CUGEO_GEOMETRY_FUNCTION_CENTROID = 2,
  CUGEO_GEOMETRY_FUNCTION_DISTANCE = 3, CUGEO_GEOMETRY_FUNCTION_XMIN = 4,
  CUGEO_GEOMETRY_FUNCTION_NPOINTS = 5, CUGEO_GEOMETRY_FUNCTION_DWITHIN = 6
};
// The trailing Float64 constant argument (DWithin's radius): ABSENT for calls
// without one, NULL for a typed NULL (the call yields NULL without
// evaluating) or VALUE for the exact binary64 radius.
typedef uint32_t CuGeoGeometryRadiusState;
enum {
  CUGEO_GEOMETRY_RADIUS_ABSENT = 0, CUGEO_GEOMETRY_RADIUS_NULL = 1, CUGEO_GEOMETRY_RADIUS_VALUE = 2
};
// The meaning the call executes where the profiles' references differ; the
// compile derives it from the operation and the profile. CATALOG is the
// operation's catalog meaning. NPOINTS_OMIT_RING_CLOSURE: NPoints counts each
// Polygon ring without its closing point. CENTROID_EMPTY_AS_NULL: Centroid of
// an EMPTY geometry is NULL, not POINT EMPTY.
typedef uint32_t CuGeoGeometryFunctionVariant;
enum {
  CUGEO_GEOMETRY_FUNCTION_VARIANT_CATALOG = 0, CUGEO_GEOMETRY_FUNCTION_VARIANT_NPOINTS_OMIT_RING_CLOSURE = 1,
  CUGEO_GEOMETRY_FUNCTION_VARIANT_CENTROID_EMPTY_AS_NULL = 2
};
// operation(fields[arguments[0]], ...[, radius]) over every row, as one
// column. guard_channel is UINT32_MAX or a Boolean field: where the guard is
// FALSE or NULL the column is NULL and the call is not evaluated. Unused
// argument slots and an ABSENT or NULL radius are zero.
typedef struct {
  uint32_t struct_size;
  // Borrowed for compile only; NULL is accepted when field_count is 0.
  const CuGeoGeometryFragmentField* fields;
  uint32_t field_count;
  CuGeoGeometryFunctionOperation operation;
  uint32_t argument_count;
  uint32_t arguments[2], guard_channel;
  CuGeoGeometryRadiusState radius_state;
  double radius;
  CuGeoGeometryProfile profile;
} CuGeoGeometryFunctionRequest;
// The canonical result type (result_kind and, for geometry, result_family),
// each geometry argument's declared family and assurance, and the variant the
// embedding executes.
typedef struct {
  CuGeoGeometryFunctionOperation operation;
  uint32_t argument_count, arguments[2];
  CuGeoGeometryFamily families[2];
  CuGeoGeometryAssurance assurance[2];
  CuGeoGeometryFieldKind result_kind;
  CuGeoGeometryFamily result_family;
  uint32_t guard_channel;
  CuGeoGeometryRadiusState radius_state;
  double radius;
  CuGeoGeometryProfile profile;
  CuGeoGeometryFunctionVariant variant;
} CuGeoGeometryFunctionRecipe;
typedef struct CuGeoGeometryCompiledFunction CuGeoGeometryCompiledFunction;
// Statuses, diagnostics, limits, request lifetime and threads follow
// fragment.h. request and output are required, diagnostic is optional; NULL
// request/output returns INVALID_ARGUMENT. Success transfers one owned handle;
// failure clears a supplied *output. No request storage is retained.
CuGeoGeometryFragmentStatus cugeo_geometry_function_compile(const CuGeoGeometryFunctionRequest* request,
                                                            CuGeoGeometryCompiledFunction** output,
                                                            CuGeoGeometryFragmentDiagnostic* diagnostic);
// Borrow function for this call; recipe is caller-owned writable storage whose
// value survives handle release. SUCCESS, or INVALID_ARGUMENT for a NULL argument;
// a non-NULL recipe is zeroed before validating function.
CuGeoGeometryFragmentStatus cugeo_geometry_function_recipe(const CuGeoGeometryCompiledFunction* function,
                                                           CuGeoGeometryFunctionRecipe* recipe);
// Consume one owned handle after all readers finish; NULL is a no-op.
void cugeo_geometry_function_release(CuGeoGeometryCompiledFunction* function);
#ifdef __cplusplus
}
#endif
