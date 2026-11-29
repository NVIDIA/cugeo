// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: typed fragment declarations, statuses, diagnostics and opaque
// compiled ownership.
// Does not own: binding, Select, runtime buffers or engine types.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Every compile, recipe and projection call returns one status. A refusal
// status is the class the refusing layer's code decides:
// UNSUPPORTED_MEANING (the request means nothing valid; retrying it fails
// again), MISSING_CAPABILITY (valid meaning this library or the fragment
// runtime does not execute) or RESOURCE_LIMIT (a size limit: a declared list
// over 4096 entries or a binder bound; the same request fails again). INVALID_ARGUMENT is ABI misuse: a NULL pointer, a
// struct_size other than the declaring sizeof, an undefined enumerator or a
// flag other than 0 or 1. INTERNAL is a caught library panic.
typedef int32_t CuGeoGeometryFragmentStatus;
enum {
  CUGEO_GEOMETRY_FRAGMENT_SUCCESS = 0,
  CUGEO_GEOMETRY_FRAGMENT_INVALID_ARGUMENT = 1,
  CUGEO_GEOMETRY_FRAGMENT_UNSUPPORTED_MEANING = 2,
  CUGEO_GEOMETRY_FRAGMENT_MISSING_CAPABILITY = 3,
  CUGEO_GEOMETRY_FRAGMENT_RESOURCE_LIMIT = 4,
  CUGEO_GEOMETRY_FRAGMENT_INTERNAL = 5
};
// The layer that decided a refusal; NONE for success, INVALID_ARGUMENT and
// INTERNAL.
typedef uint32_t CuGeoGeometryFragmentLayer;
enum {
  CUGEO_GEOMETRY_FRAGMENT_LAYER_NONE = 0,
  CUGEO_GEOMETRY_FRAGMENT_LAYER_REQUEST = 1,
  CUGEO_GEOMETRY_FRAGMENT_LAYER_BINDER = 2,
  CUGEO_GEOMETRY_FRAGMENT_LAYER_SELECT = 3
};
// Written by compile when non-NULL: status repeats the return value, and
// subject and reason are NUL-terminated, truncated UTF-8 for people. Callers
// decide on status and layer, never on the text. The caller sets struct_size.
typedef struct {
  uint32_t struct_size;
  CuGeoGeometryFragmentStatus status;
  CuGeoGeometryFragmentLayer layer;
  char subject[128];
  char reason[884];
} CuGeoGeometryFragmentDiagnostic;
typedef uint32_t CuGeoGeometryFieldKind;
enum {
  CUGEO_GEOMETRY_FIELD_BOOLEAN = 1, CUGEO_GEOMETRY_FIELD_INT32 = 2, CUGEO_GEOMETRY_FIELD_INT64 = 3,
  CUGEO_GEOMETRY_FIELD_FLOAT64 = 4, CUGEO_GEOMETRY_FIELD_TEXT = 5, CUGEO_GEOMETRY_FIELD_BINARY = 6,
  CUGEO_GEOMETRY_FIELD_GEOMETRY = 7
};
// Single-family recipe identities use WKB type codes; NONE for ordinary results
// and unused or non-geometry argument slots.
typedef uint32_t CuGeoGeometryFamily;
enum {
  CUGEO_GEOMETRY_FAMILY_NONE = 0, CUGEO_GEOMETRY_FAMILY_POINT = 1,
  CUGEO_GEOMETRY_FAMILY_LINESTRING = 2, CUGEO_GEOMETRY_FAMILY_POLYGON = 3,
  CUGEO_GEOMETRY_FAMILY_MULTIPOINT = 4,
  CUGEO_GEOMETRY_FAMILY_MULTILINESTRING = 5, CUGEO_GEOMETRY_FAMILY_MULTIPOLYGON = 6,
  CUGEO_GEOMETRY_FAMILY_GEOMETRYCOLLECTION = 7
};
// The SDK's assurance tags (cugeo_geometry_cuda_geometry_identity). VALID and INVALID are
// the embedding's topology evidence, never inferred by WKB parsing; ordinary
// fields and unchecked geometry declare MISSING. No fragment requires VALID:
// unchecked and invalid geometry compile and run, and the SDK answers
// invalid polygons by backends/cuda/contracts/validity.md.
typedef uint32_t CuGeoGeometryAssurance;
enum {
  CUGEO_GEOMETRY_ASSURANCE_MISSING = 0, CUGEO_GEOMETRY_ASSURANCE_VALID = 1,
  CUGEO_GEOMETRY_ASSURANCE_INVALID = 2
};
typedef uint32_t CuGeoGeometryPredicate;
enum {
  CUGEO_GEOMETRY_PREDICATE_INTERSECTS = 1, CUGEO_GEOMETRY_PREDICATE_CONTAINS = 2,
  CUGEO_GEOMETRY_PREDICATE_WITHIN = 3, CUGEO_GEOMETRY_PREDICATE_COVERS = 4,
  CUGEO_GEOMETRY_PREDICATE_COVERED_BY = 5
};
typedef uint32_t CuGeoGeometryJoinKind;
enum { CUGEO_GEOMETRY_JOIN_INNER = 0, CUGEO_GEOMETRY_JOIN_LEFT = 1 };
// The semantic profile a request binds under; geometry is WKB, planar XY,
// SRID 0. CUGEO_GEOMETRY_PROFILE_POSTGIS binds `postgis:3.6.4:geometry:xy`.
// CUGEO_GEOMETRY_PROFILE_PRESTO binds `presto:velox-7a876d3:geometry:xy`.
// It admits no operation. The binder
// refuses each one as UNSUPPORTED_MEANING at BINDER.
typedef uint32_t CuGeoGeometryProfile;
enum { CUGEO_GEOMETRY_PROFILE_POSTGIS = 1, CUGEO_GEOMETRY_PROFILE_PRESTO = 2 };
// One declared column. id is unique within its input; nullable is 0 or 1.
// family_mask bit (WKB type code - 1) declares a family from codes 1..7.
// Geometry requires a nonempty mask; ordinary fields require zero and MISSING
// assurance. Undefined bits are INVALID_ARGUMENT; inconsistent geometry facts
// are UNSUPPORTED_MEANING at REQUEST. Carried geometry retains its encoded bytes;
// this declaration does not widen the runtime's evaluated operand capabilities.
typedef struct {
  uint32_t id;
  CuGeoGeometryFieldKind kind;
  uint32_t nullable;
  uint32_t family_mask;
  CuGeoGeometryAssurance assurance;
} CuGeoGeometryFragmentField;
// fields is borrowed for compile only; NULL is accepted exactly when count is 0.
typedef struct {
  const CuGeoGeometryFragmentField* fields;
  uint32_t count, geometry_channel;
} CuGeoGeometryFragmentInput;
typedef struct { uint32_t input, channel; } CuGeoGeometryProjection;
// operation(inputs[0] geometry, inputs[1] geometry) with join_kind; each
// output row holds the projections in order.
typedef struct {
  uint32_t struct_size;
  CuGeoGeometryFragmentInput inputs[2];
  CuGeoGeometryPredicate operation;
  CuGeoGeometryJoinKind join_kind;
  CuGeoGeometryProfile profile;
  // Borrowed for compile only; NULL is accepted when projection_count is 0.
  const CuGeoGeometryProjection* projections;
  uint32_t projection_count;
} CuGeoGeometryFragmentRequest;
// operation and join_kind are the request's, as Select admitted them;
// operand_order is the Point operand's position in operation (0 Point first);
// point_input is the input holding the Point geometry; assurance is each
// input's declared geometry evidence.
typedef struct {
  CuGeoGeometryPredicate operation;
  CuGeoGeometryJoinKind join_kind;
  uint32_t operand_order, point_input;
  CuGeoGeometryProfile profile;
  uint32_t geometry_channels[2];
  CuGeoGeometryAssurance assurance[2];
  uint32_t projection_count;
} CuGeoGeometryFragmentRecipe;
typedef struct CuGeoGeometryCompiledFragment CuGeoGeometryCompiledFragment;
// request and output are required; NULL returns INVALID_ARGUMENT. diagnostic
// is optional; supplied storage stays writable for the call and carries its size.
// Requests borrow aligned immutable arrays only during the call; each input
// declares at most 4096 fields and a join at most 4096 projections, beyond
// which compile returns RESOURCE_LIMIT before reading the arrays. No files,
// CUDA or runtime allocation. Compile writes a non-NULL output first: *output
// is NULL on every status but SUCCESS, including a rejected diagnostic. A refused
// compile may be retried with another request. The output handle is owned;
// release exactly once.
// Threads: compile is reentrant and may run concurrently. Recipe and
// projection calls may run concurrently on one live handle; release must not
// race them.
CuGeoGeometryFragmentStatus cugeo_geometry_fragment_compile(const CuGeoGeometryFragmentRequest* request,
                                                            CuGeoGeometryCompiledFragment** output,
                                                            CuGeoGeometryFragmentDiagnostic* diagnostic);
// Borrow fragment for this call; recipe is caller-owned writable storage whose
// value survives handle release. SUCCESS, or INVALID_ARGUMENT for a NULL argument;
// a non-NULL recipe is zeroed before validating fragment.
CuGeoGeometryFragmentStatus cugeo_geometry_fragment_recipe(const CuGeoGeometryCompiledFragment* fragment,
                                                           CuGeoGeometryFragmentRecipe* recipe);
// Borrow fragment for this call; projection is caller-owned writable storage
// whose value survives handle release. INVALID_ARGUMENT for NULL or an index at
// or past projection_count; a non-NULL projection is zeroed before validation.
CuGeoGeometryFragmentStatus cugeo_geometry_fragment_projection(const CuGeoGeometryCompiledFragment* fragment,
                                                               uint32_t index,
                                                               CuGeoGeometryProjection* projection);
// Consume one owned handle after all readers finish; NULL is a no-op.
void cugeo_geometry_fragment_release(CuGeoGeometryCompiledFragment* fragment);
#ifdef __cplusplus
}
#endif
