// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_PROJ_CRS_H
#define CUGEO_PROJ_CRS_H
#include "proj.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct cugeo_proj_crs cugeo_proj_crs;


/* Resolve an EPSG identifier through the selected native authority. Geographic
 * 2D and projected 2D definitions succeed; other valid kinds return UNSUPPORTED.
 * Unknown identifiers return INVALID_CRS; database failures retain PROJ_ERROR.
 * No coordinate operation or CUDA state is created. */
uint32_t cugeo_proj_validate_horizontal_epsg(uint32_t code, cugeo_proj_error *error);

typedef enum cugeo_proj_crs_export_format {
  CUGEO_PROJ_CRS_WKT1_GDAL = 0,
  CUGEO_PROJ_CRS_WKT2_2015 = 1,
  CUGEO_PROJ_CRS_WKT2_2019 = 2,
  CUGEO_PROJ_CRS_PROJJSON = 3,
  CUGEO_PROJ_CRS_PROJ4 = 4,
  CUGEO_PROJ_CRS_DEFINITION = 5,
  CUGEO_PROJ_CRS_PROJ_MAPPING = 6
} cugeo_proj_crs_export_format;

/* Host-only interpretation with a private, network-disabled PROJ context.
 * The selected native payload's dependencies and PROJ database must be loadable.
 * No operation registry match, grids or CUDA initialization is required.
 * Calls sharing a CRS handle, including comparison and release, require caller
 * serialization. Inputs are borrowed for the call; all outputs are copied.
 *
 * request is UTF-8 JSON with exactly one of:
 * {"format":"definition"|"wkt"|"proj4", "value":"..."},
 * {"format":"mapping", "value":{...}}, or
 * {"format":"authority", "authority":"EPSG", "code":"4326"}.
 * A mapping with proj/init selects scalar PROJ parameters, otherwise PROJJSON.
 * PROJ parameters follow linked PROJ parsing, including ignored unused/unknown
 * parameters; no cuGeo parameter allowlist is applied. Request envelope options
 * are separate and unknown envelope fields return INVALID_ARGUMENT.
 * Definition admits authority identifiers, WKT, PROJ parameters or JSON mapping
 * text; paths, URL fetching and free-text names are outside the input scope.
 * Empty definitions and definitions rejected as a CRS return INVALID_CRS; valid coordinate
 * metadata returns UNSUPPORTED (missing capability); unavailable databases return
 * PROJ_ERROR. Malformed request envelopes return INVALID_ARGUMENT.
 * out is initialized to NULL on every failure; success transfers one owned
 * handle, released exactly once by cugeo_proj_crs_release. Release accepts NULL.
 * memory_budget_bytes=0 leaves preparation unbounded; a positive cap includes
 * retained_input_bytes and known request/parser/construction workspace before
 * growth. RESOURCE_LIMIT refuses capacity; it does not classify invalid CRS
 * semantics. memory_info may be NULL. Input request storage is borrowed and
 * external unless the caller includes it in retained_input_bytes. PROJ's
 * private allocations remain unknown. No allocator or process-isolation
 * guarantee is implied.
 */
uint32_t cugeo_proj_crs_create(const char *request, size_t memory_budget_bytes,
                             size_t retained_input_bytes,
                             cugeo_proj_preparation_info *memory_info, cugeo_proj_crs **out,
                             cugeo_proj_error *error);
void cugeo_proj_crs_release(cugeo_proj_crs *crs);

/* Text queries: buffer=NULL/capacity=0 queries required bytes including NUL.
 * A short non-NULL buffer returns BUFFER_ERROR and the required length, with no
 * buffer write. required is set to zero before validation, then to the length
 * after producing text, including on buffer validation errors.
 * All JSON/text is UTF-8 and owned by the caller after the copy.
 * Info admits copied metadata before construction and counts/writes its JSON
 * without a full native JSON transport buffer. Its preparation cap includes
 * retained_input_bytes; the output buffer is caller storage unless included
 * there. Runtime and other diagnostic queries do not select preparation caps.
 *
 * Info JSON: kind (PROJ PJ_TYPE integer), optional name, type_name, axis_info,
 * is_geographic, is_projected, optional horizontal_unit [name, SI factor], and
 * component_count, and optional prime_meridian_longitude_radians (geographic
 * horizontal meridian east of Greenwich). Each axis has optional name, abbrev,
 * direction, unit_name,
 * unit_conversion_factor, unit_auth_code and unit_code. Axes retain declared
 * order, including compound axes; angular factors convert to radians and linear
 * factors to metres. Missing fields are JSON null. Predicates follow GDAL's
 * horizontal/source component inspection without changing the enclosing CRS.
 *
 * Runtime JSON: proj_version, database_path and database_metadata (layout,
 * EPSG, PROJ and PROJ-data versions/dates; unavailable metadata is null).
 */
uint32_t cugeo_proj_crs_info(const cugeo_proj_crs *crs, size_t memory_budget_bytes,
                           size_t retained_input_bytes,
                           cugeo_proj_preparation_info *memory_info, char *buffer,
                           size_t capacity, size_t *required, cugeo_proj_error *error);
/* Writes the is_geographic predicate from cugeo_proj_crs_info as 0 or 1.
 * The output is initialized to 0 on failure. A null handle or output is invalid. */
uint32_t cugeo_proj_crs_is_geographic(const cugeo_proj_crs *crs, uint32_t *is_geographic,
                                    cugeo_proj_error *error);
uint32_t cugeo_proj_crs_runtime(const cugeo_proj_crs *crs, char *buffer,
                              size_t capacity, size_t *required, cugeo_proj_error *error);

/* JSON array of {authority, code, confidence}, in PROJ identification order.
 * authority=NULL searches all authorities. threshold must be 0..100 inclusive.
 * No matches returns []; identification never authorizes replacing a CRS.
 */
uint32_t cugeo_proj_crs_identify(const cugeo_proj_crs *crs, const char *authority,
                               int32_t threshold, char *buffer, size_t capacity,
                               size_t *required, cugeo_proj_error *error);

/* WKT and PROJJSON must round-trip under axis-aware equivalence or return
 * UNSUPPORTED (missing capability). PROJ4/PROJ_MAPPING are explicitly lossy;
 * they may discard axes, names, identifiers, datum ensembles and other metadata.
 * DEFINITION returns an equivalent authority identifier or full WKT2_2019.
 * Unknown format returns INVALID_ARGUMENT. Serialization is runtime-dependent.
 * WKT size queries and copies borrow PROJ text within this serialized call;
 * they create no full Rust transport string. Opaque PROJ export/validation
 * storage is unreported. Caller buffers are borrowed only until return.
 */
uint32_t cugeo_proj_crs_export(const cugeo_proj_crs *crs, uint32_t format,
                             char *buffer, size_t capacity, size_t *required,
                             cugeo_proj_error *error);

/* Full native semantic equivalence. criterion=0 preserves declared axis order;
 * criterion=1 ignores only geographic axis order for format-specific admission.
 * Datum, dimension and component differences remain significant.
 * Unknown criteria return INVALID_ARGUMENT.
 * equal is initialized to 0, including on failure, and is 0 or 1 on success.
 */
uint32_t cugeo_proj_crs_equals(const cugeo_proj_crs *left, const cugeo_proj_crs *right,
                             uint32_t criterion, uint32_t *equal, cugeo_proj_error *error);

typedef enum cugeo_proj_crs_family_kind {
  CUGEO_PROJ_FAMILY_UNLISTED = 0,
  CUGEO_PROJ_FAMILY_WGS84_GEOGRAPHIC = 1,
  CUGEO_PROJ_FAMILY_WGS84_UTM = 2,
  CUGEO_PROJ_FAMILY_WEB_MERCATOR = 3,
  CUGEO_PROJ_FAMILY_WORLD_MERCATOR = 4,
  CUGEO_PROJ_FAMILY_EQUIDISTANT_CYLINDRICAL = 5
} cugeo_proj_crs_family_kind;

/* Semantic family through the coordinate owner's complete equivalence matcher.
 * Temporary projected metre/visualization-axis normalization ignores only
 * projected units/axes; geographic admission retains WGS84 degrees with either
 * declared axis order. Datum, ellipsoid, prime meridian, projection parameters
 * and components remain significant. No retained CRS is replaced and no
 * operation is selected. Family membership does not establish equivalence.
 * Unlisted is not a general execution refusal; noop and other registered
 * operations retain their own admission. family receives a family kind and
 * is initialized to UNLISTED on failure. A null handle/output is invalid.
 * Scalar preparation admission covers temporary equivalence/query state;
 * successful retained facts contain only declared retained_input_bytes. */
uint32_t cugeo_proj_crs_family(const cugeo_proj_crs *crs, size_t memory_budget_bytes, size_t retained_input_bytes, cugeo_proj_preparation_info *memory_info,  uint32_t *family,
                                     cugeo_proj_error *error);

/* Equivalent EPSG definition under the same criterion as crs_equals. Database
 * identification supplies candidates; complete semantic comparison decides.
 * code is initialized to zero, including on failure. Success with no equivalent
 * definition returns code=0. This is not a confidence-based authority match.
 */
uint32_t cugeo_proj_crs_equivalent_epsg(const cugeo_proj_crs *crs, uint32_t criterion, size_t memory_budget_bytes, size_t retained_input_bytes, cugeo_proj_preparation_info *memory_info,
                                     uint32_t *code, cugeo_proj_error *error);

/* role=0: compound component at index; role=1/2: bound source/target at index=0.
 * Success returns an independently owned handle, or NULL when absent/out of
 * range. An invalid role or nonzero bound index returns INVALID_ARGUMENT.
 * The child outlives the parent. out is initialized to NULL on failure.
 */
uint32_t cugeo_proj_crs_component(const cugeo_proj_crs *crs, uint32_t role,
                                size_t index, cugeo_proj_crs **out,
                                cugeo_proj_error *error);
#ifdef __cplusplus
}
#endif
#endif
