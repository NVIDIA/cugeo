// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDF_API_H
#define CUGEO_GEOMETRY_CUDF_API_H

#include <stddef.h>
#include <stdint.h>
#include "cugeo/geometry/cudf/contract_digest.h"
#include "cugeo/geometry/cudf/arrow_c_abi.h"

#if defined(_WIN32)
#if defined(CUGEO_GEOMETRY_CUDF_BUILDING_LIBRARY)
#define CUGEO_GEOMETRY_CUDF_API __declspec(dllexport)
#else
#define CUGEO_GEOMETRY_CUDF_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define CUGEO_GEOMETRY_CUDF_API __attribute__((visibility("default")))
#else
#define CUGEO_GEOMETRY_CUDF_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* C99 ABI; CUDA driver handles are carried as uintptr_t, without CUDA headers.
 * Initialize each descriptor and output-info record with CUGEO_GEOMETRY_CUDF_STRUCT_INIT.
 * First call cugeo_geometry_cudf_get_build_identity with this header's contract digest.
 * struct_size is exactly sizeof the declared type; reserved members and
 * unused payload slots are zero. Unknown tags are rejected. */
#define CUGEO_GEOMETRY_CUDF_DIGEST_SHA256 1u
#define CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES 256u
#define CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES 1024u
#define CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES 8388608u
#define CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT 2u
#define CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_MASK 15u
#define CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS 12u
#define CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS 1000000u
#define CUGEO_GEOMETRY_CUDF_SEMANTIC_ARGUMENTS 8u
#ifdef __cplusplus
#define CUGEO_GEOMETRY_CUDF_STRUCT_INIT(T)                                                   \
    [] {                                                                      \
        T cugeo_geometry_cudf_value{};                                                      \
        cugeo_geometry_cudf_value.struct_size = static_cast<uint32_t>(sizeof(T));           \
        return cugeo_geometry_cudf_value;                                                   \
    }()
#else
#define CUGEO_GEOMETRY_CUDF_STRUCT_INIT(T)                                                   \
    {.struct_size = (uint32_t)sizeof(T)}
#endif

typedef int32_t cugeo_geometry_cudf_status;
enum {
    CUGEO_GEOMETRY_CUDF_SUCCESS = 0,
    CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT = 1,
    CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO = 3,
    CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED = 4,
    CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY = 5,
    CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD = 6,
    CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH = 7,
    CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH = 8,
    CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH = 9,
    CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY = 10,
    CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH = 11,
    CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH = 12,
    CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH = 13,
    CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH = 14,
    CUGEO_GEOMETRY_CUDF_STALE_DATA = 15,
    CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH = 16,
    CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED = 17,
    CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE = 18,
    CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH = 19,
    CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH = 20,
    CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH = 21,
    CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL = 22,
    CUGEO_GEOMETRY_CUDF_IO_ERROR = 23,
    CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION = 24,
    CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE = 25,
    /* Observed data violates a declared contract PostgreSQL does not check
     * (for example a chunk whose observed geometry family is outside the
     * declared GeoParquet families, or a normalized import whose SRID
     * contradicts an SRID-0 declaration). */
    CUGEO_GEOMETRY_CUDF_DATA_CONTRACT = 26,
    /* The values decide a failure in one of two classes, by one rule: does
     * PostgreSQL raise an error for the same query and data?
     * Yes: a value-domain error, one status per PostgreSQL condition, each
     * with PostgreSQL's SQLSTATE and message. CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE:
     * a numeric result outside its type's range (22003);
     * CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO: a zero divisor (22012);
     * CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE: a date, timestamp or interval result
     * outside PostgreSQL's range (22008). The SQL oracle's value errors of
     * SQLSTATE XX000 have statuses of their own: CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS,
     * CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE, CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED and
     * CUGEO_GEOMETRY_CUDF_GEOMETRY_EVALUATION_FAILED. */
    CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE = 27,
    /* No: PostgreSQL answers, but the data passes a bound of cuGeo's
     * implementation, so cuGeo cannot compute the answer (a missing
     * capability, not a SQL error). Examples: a numeric value past 154
     * digits, a timestamp past signed 64-bit Unix microseconds, more than
     * 2^42 values in one exact Float64 SUM or AVG group, more than
     * 2^31 - 1 rows in one stage output relation. A numeric or temporal
     * call whose rows in one evaluated batch hold both classes reports the
     * value-domain error; execution stops at the first failing
     * batch, so CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED may stand where a later batch
     * holds a row PostgreSQL rejects. That the query fails depends on no
     * memory, spill, partitioning or retry; CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, in
     * contrast, is a resource or extent refusal that a smaller unit of work
     * may fit. */
    CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED = 29,
    /* Decoded input carries an SRID that contradicts the nonzero SRID
     * declared for it: an EWKT or EWKB row's own SRID, a FlatGeobuf header
     * CRS, a GeoJSON "crs" member, or a GeoJSON decode declared other than
     * 4326 (RFC 7946). The SQL oracle raises SQLSTATE 22023 ("Geometry SRID (x) does
     * not match column SRID (y)") when such a geometry meets a column typed
     * with the declared SRID. Without an explicit label override, final typed
     * row evidence of an encoded SRID an undeclared uniform SRID-0 decode
     * cannot retain selects CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE (SQLSTATE 0A000).
     * Normalized-import contradictions under SRID 0 remain CUGEO_GEOMETRY_CUDF_DATA_CONTRACT. */
    CUGEO_GEOMETRY_CUDF_SRID_MISMATCH = 30,
    /* A spatial operation (a predicate, distance, overlay or collection)
     * meets operands of two SRIDs. The SQL oracle raises SQLSTATE XX000 ("Operation
     * on mixed SRID geometries ..."); the diagnostic carries its message. */
    CUGEO_GEOMETRY_CUDF_MIXED_SRID = 31,
    /* Host memory ran out: no pinned or pageable host memory could serve a
     * host allocation (libcudf's pinned staging when its pageable fallback
     * failed too or cannot be used on this platform, a host_allocator's
     * refusal, the cugeo-geometry-cuda child's CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED). A
     * resource limit, like CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, which reports device
     * memory; a smaller unit of work may fit. */
    CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED = 32,
    /* ST_DWithin evaluates a row whose radius is below zero (negative zero
     * is not), EMPTY operands included; a NULL operand or radius suppresses
     * it. The SQL oracle raises SQLSTATE XX000 ("Tolerance cannot be less than
     * zero"); the diagnostic carries its message. */
    CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS = 33,
    /* ST_Buffer evaluates a row that is neither NULL nor EMPTY at a NaN or
     * infinite distance. The SQL oracle raises SQLSTATE XX000 ("GEOSBuffer:
     * IllegalArgumentException: BufferOp::getResultGeometry distance must be
     * a finite value"); the diagnostic carries its message. EMPTY rows give
     * POLYGON EMPTY at such a distance. */
    CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE = 34,
    /* NTILE evaluates a nonpositive bucket count at the partition's first
     * row. A NULL bucket count gives NULL for the partition. PostgreSQL
     * raises SQLSTATE 22014; the diagnostic carries its message. */
    CUGEO_GEOMETRY_CUDF_INVALID_NTILE_ARGUMENT = 35,
    /* A RANGE frame evaluates a negative or NaN PRECEDING/FOLLOWING size
     * while comparing non-NULL ordering keys. PostgreSQL raises SQLSTATE
     * 22013; the diagnostic carries its message. */
    CUGEO_GEOMETRY_CUDF_INVALID_PRECEDING_OR_FOLLOWING_SIZE = 36,
    /* Invalid Buffer style on a demanded non-NULL, nonempty row with a
     * non-NULL distance. SQLSTATE XX000; precedes nonfinite distance. */
    CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE = 37,
    /* An evaluated distance ring fails IEEE XY closure: SQLSTATE XX000. */
    CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED = 38,
    /* geom_from_wkb evaluates a row whose bytes the SQL oracle's WKB parser rejects
     * too (a truncated record, an invalid byte order, an unclosed ring, too
     * few points, a member whose family or dimension differs from its
     * parent's). The SQL oracle raises SQLSTATE XX000 ("WKB structure does not
     * match expected size!" and kin); the diagnostic names the cause. A row
     * the query does not evaluate raises nothing. */
    CUGEO_GEOMETRY_CUDF_INVALID_WKB = 39,
    /* A geometry operation's engine fails to evaluate a demanded row where
     * the SQL oracle raises SQLSTATE XX000 too (ST_UnaryUnion on a polygon
     * rejected by the geometry oracle's overlay); the diagnostic names the row. */
    CUGEO_GEOMETRY_CUDF_GEOMETRY_EVALUATION_FAILED = 40,
    /* ST_MakeValid evaluates a non-NULL row with an option string the SQL oracle
     * rejects (a token without '=', or a method or keepcollapsed value it
     * does not name). The SQL oracle raises SQLSTATE XX000; a NULL row raises
     * nothing. */
    CUGEO_GEOMETRY_CUDF_INVALID_MAKEVALID_PARAMETERS = 41,
    CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO = 42,
    CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE = 43,
    /* ST_Transform evaluates a non-NULL row (EMPTY included) whose SRIDs
     * the SQL oracle cannot resolve: target 0, source 0, or, unless the source and
     * target are equal, a source then target that is no stored SRID below
     * 999000, an invalid reserved SRID, or the reserved LAEA band 999283.
     * The SQL oracle raises SQLSTATE XX000; the diagnostic carries its message. */
    CUGEO_GEOMETRY_CUDF_TRANSFORM_SRID = 44,
    /* ST_Transform evaluates a row with a vertex outside the domain the
     * runtime PROJ accepts for the selected operation. The SQL oracle raises
     * SQLSTATE XX000 ("transform: Invalid coordinate"); the diagnostic
     * carries its message. */
    CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE = 45,
    /* Explicit geography construction meets a resolved non-geographic CRS
     * on a demanded non-NULL row. PostGIS raises SQLSTATE 22023. */
    CUGEO_GEOMETRY_CUDF_INVALID_GEOGRAPHY_CRS = 46
};
typedef uint32_t cugeo_geometry_cudf_build_component_kind;
enum {
    CUGEO_GEOMETRY_CUDF_BUILD_LIBCUDF = 1,
    CUGEO_GEOMETRY_CUDF_BUILD_RMM = 2,
    CUGEO_GEOMETRY_CUDF_BUILD_CCCL = 3,
    CUGEO_GEOMETRY_CUDF_BUILD_CUDA_RUNTIME = 4,
    CUGEO_GEOMETRY_CUDF_BUILD_CUDA_TOOLKIT = 5,
    CUGEO_GEOMETRY_CUDF_BUILD_CUDA_SDK = 6,
    CUGEO_GEOMETRY_CUDF_BUILD_COMPILER_ABI = 7,
    CUGEO_GEOMETRY_CUDF_BUILD_ARCHITECTURE = 8,
    CUGEO_GEOMETRY_CUDF_BUILD_PATCH_MANIFEST = 9,
    CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE = 10,
    /* Loaded-SDK records, appended only by native (non descriptor-only)
     * builds. They are derived from the cugeo-geometry-cuda and source-closure
     * inputs, so complete_backend_digest covers components 1-10 only.
     * CUDA_PROVIDER: version = provider name for cugeo_geometry_cudf_context_desc,
     * identity = cugeo-geometry-cuda component digest (provider_identity).
     * CUDA_PROFILE: version = profile name for cugeo_geometry_cudf_context_desc,
     * identity = spatial qualification digest (qualification_identity). */
    CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER = 11,
    CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE = 12
};
typedef uint32_t cugeo_geometry_cudf_boundary_domain;
enum { CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR = 1, CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS = 2, CUGEO_GEOMETRY_CUDF_BOUNDARY_JOIN_PAIRS = 3 };
/* Ordinary column storage: FIXED_WIDTH values for Boolean, Int32, Int64,
 * Float64, Decimal, Timestamp and Duration; UTF8_TEXT for
 * Text and Numeric, and CANONICAL for Binary, both as text_offsets
 * (row_count + 1 entries) plus text_chars bytes. Binary bytes are arbitrary.
 * Input columns (cugeo_geometry_cudf_column_desc) carry Int32 or Int64 offsets, as their
 * text_offset_width declares; result columns (cugeo_geometry_cudf_column_view,
 * cugeo_geometry_cudf_mutable_host_column_desc) carry Int64 offsets.
 * A relation result's Geometry column is stored the same way, one encoded
 * geometry per row: GEOMETRY_SIDECAR rows are EWKB (geometry_send's
 * bytes; SRID 0 omitted) and GEOMETRY_WKB rows are little-endian ISO WKB
 * (Z/M as the +1000/+2000/+3000 type codes, no SRID).
 * A GEOMETRY_GEOARROW result column is native GeoArrow of the one geometry
 * type its geometry_type names (cugeo_geometry_cudf_geometry_type): separated binary64
 * ordinates and Int64 list offsets, with no per-row encoding. A
 * GEOMETRY_GEOARROW_OR_WKB program field, whose geometry_type is
 * MultiLineString or MultiPolygon at some dimension, publishes a
 * GEOMETRY_GEOARROW column of that type only when the family mask
 * CugeoGeometryCuda records for the geometry of the column's rows holds no
 * LineString (for MultiLineString) or Polygon (for MultiPolygon), proving
 * that no published row changes type, and a GEOMETRY_WKB column otherwise.
 * The mask is conservative: NULL rows can set the single family, so a
 * column with a NULL row can publish GEOMETRY_WKB, and a constant is decided
 * on the geometry it comes from, which may hold other rows. The mask is of
 * the geometry gathered for a filtered or reordered frame, as either
 * encoding's export gathers it, and reading it adds no device wait. A result
 * stream (cugeo_geometry_cudf_execute_result_stream) publishes such a field as
 * GEOMETRY_WKB in its schema and every batch. No column has that layout.
 * Only a relation Result's field takes GEOMETRY_WKB, GEOMETRY_GEOARROW or
 * GEOMETRY_GEOARROW_OR_WKB. */
typedef uint32_t cugeo_geometry_cudf_layout;
/* A Decimal of precision 1 to CUGEO_GEOMETRY_CUDF_DECIMAL64_MAX_PRECISION stores each
 * value as its 8-byte little-endian two's-complement unscaled integer
 * (DECIMAL64); one of precision up to CUGEO_GEOMETRY_CUDF_DECIMAL_MAX_PRECISION stores 16
 * bytes (DECIMAL128), in input columns (cugeo_geometry_cudf_column_desc) and results
 * alike. */
#define CUGEO_GEOMETRY_CUDF_DECIMAL64_MAX_PRECISION 18u
#define CUGEO_GEOMETRY_CUDF_DECIMAL_MAX_PRECISION 38u
enum { CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL = 1, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH = 2, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR = 3, CUGEO_GEOMETRY_CUDF_LAYOUT_PAIR_ROWS = 4, CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT = 5, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB = 6, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW = 7, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB = 8 };
/* The geometry type of a GEOMETRY_GEOARROW field or column (and of a
 * GEOMETRY_GEOARROW_OR_WKB field's GeoArrow publication), as the ISO WKB
 * type code: the family (1 Point, 2 LineString, 3 Polygon, 4 MultiPoint,
 * 5 MultiLineString, 6 MultiPolygon) plus 1000 for XYZ, 2000 for XYM or
 * 3000 for XYZM. 0 on a program field leaves the type to the rows at
 * execution, and is the value of every field and column of another layout.
 * A LineString row of a MultiLineString column is published as one part, a
 * Polygon row of a MultiPolygon column likewise; any other row whose family
 * or dimension differs refuses the execution (CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE). */
typedef uint32_t cugeo_geometry_cudf_geometry_type;
typedef uint32_t cugeo_geometry_cudf_srid_source;
enum { CUGEO_GEOMETRY_CUDF_SRID_DECLARED = 0, CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS = 1 };
typedef uint32_t cugeo_geometry_cudf_ordering;
enum {
    CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED = 1,
    CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT = 2,
    CUGEO_GEOMETRY_CUDF_ORDER_CANONICAL_PAIRS = 3,
    CUGEO_GEOMETRY_CUDF_ORDER_GROUP_KEYS = 4,
    CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS = 5
};

typedef uint32_t cugeo_geometry_cudf_logical_type;
enum {
    CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN = 1,
    CUGEO_GEOMETRY_CUDF_TYPE_INT32 = 2,
    CUGEO_GEOMETRY_CUDF_TYPE_INT64 = 3,
    CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 = 4,
    CUGEO_GEOMETRY_CUDF_TYPE_TEXT = 5,
    CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY = 6,
    CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY = 7,
    CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE = 8,
    CUGEO_GEOMETRY_CUDF_TYPE_BINARY = 9,
    CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL = 10,
    CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC = 11,
    CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP = 12,
    CUGEO_GEOMETRY_CUDF_TYPE_DURATION = 13,
    /* PostgreSQL date: signed 32-bit days since 1970-01-01 (cudf
     * TIMESTAMP_DAYS). No decimal or time metadata. Admitted for import,
     * field projection, host result export, comparisons, keys, MIN/MAX,
     * CASE and the date calls (core:to_timestamp, core:add_days,
     * core:subtract_days, core:subtract_date). */
    CUGEO_GEOMETRY_CUDF_TYPE_DATE = 14
};
typedef uint32_t cugeo_geometry_cudf_time_unit;
enum {
    CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE = 0,
    CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND = 1,
    CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND = 2
};
/* A Parquet TIMESTAMP(NANOS) column that is not UTC-adjusted is discovered
 * and read as CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND: each value is rounded to the
 * nearest microsecond, ties to even. */
typedef uint32_t cugeo_geometry_cudf_timestamp_adjusted;
enum {
    CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE = 0,
    CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE = 1,
    CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE = 2
};
typedef uint32_t cugeo_geometry_cudf_source_type;
enum {
    CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8 = 1,
    CUGEO_GEOMETRY_CUDF_SOURCE_INT8 = 2,
    CUGEO_GEOMETRY_CUDF_SOURCE_INT16 = 3,
    CUGEO_GEOMETRY_CUDF_SOURCE_INT32 = 4,
    CUGEO_GEOMETRY_CUDF_SOURCE_INT64 = 5,
    CUGEO_GEOMETRY_CUDF_SOURCE_UINT8 = 6,
    CUGEO_GEOMETRY_CUDF_SOURCE_UINT16 = 7,
    CUGEO_GEOMETRY_CUDF_SOURCE_UINT32 = 8,
    CUGEO_GEOMETRY_CUDF_SOURCE_UINT64 = 9,
    CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32 = 10,
    CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64 = 11,
    CUGEO_GEOMETRY_CUDF_SOURCE_TEXT = 12,
    CUGEO_GEOMETRY_CUDF_SOURCE_BINARY = 13,
    CUGEO_GEOMETRY_CUDF_SOURCE_DATE32 = 14,
    CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP = 15,
    CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL = 16,
    CUGEO_GEOMETRY_CUDF_SOURCE_LIST = 17,
    CUGEO_GEOMETRY_CUDF_SOURCE_STRUCT = 18,
    /* A legacy Parquet INT96 timestamp: an opaque column. Its writers differ
     * on whether a value is a UTC instant or a local time, so it has no
     * timestamp-without-time-zone meaning to bind. */
    CUGEO_GEOMETRY_CUDF_SOURCE_INT96 = 19,
    CUGEO_GEOMETRY_CUDF_SOURCE_OTHER = 255
};
typedef uint32_t cugeo_geometry_cudf_pinned_host_policy;
enum { CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE = 1, CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE = 2 };
typedef uint32_t cugeo_geometry_cudf_memory_domain;
enum {
    CUGEO_GEOMETRY_CUDF_MEMORY_INPUT = 1,
    CUGEO_GEOMETRY_CUDF_MEMORY_SPATIAL = 2,
    CUGEO_GEOMETRY_CUDF_MEMORY_RELATIONAL = 3,
    CUGEO_GEOMETRY_CUDF_MEMORY_EXPORT = 4
};
typedef uint32_t cugeo_geometry_cudf_semantic_kind;
enum {
    CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE = 0,
    CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL = 1,
    CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER = 2,
    CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL = 3,
    CUGEO_GEOMETRY_CUDF_SEMANTIC_READ = 4
};
typedef uint32_t cugeo_geometry_cudf_reference_kind;
enum {
    CUGEO_GEOMETRY_CUDF_REF_RELATION = 1,
    CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE = 2,
    CUGEO_GEOMETRY_CUDF_REF_FIELD = 3,
    CUGEO_GEOMETRY_CUDF_REF_REQUIREMENT = 4,
    CUGEO_GEOMETRY_CUDF_REF_BOUNDARY = 5,
    CUGEO_GEOMETRY_CUDF_REF_AGGREGATE = 6,
    /* A WINDOW function: id is its output field id, auxiliary its
     * CUGEO_GEOMETRY_CUDF_WINDOW_* kind in the low 32 bits and its argument count in the
     * high 32 bits; that many CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE argument references
     * follow it. */
    CUGEO_GEOMETRY_CUDF_REF_WINDOW = 7
};
typedef uint32_t cugeo_geometry_cudf_operation_kind;
enum {
    CUGEO_GEOMETRY_CUDF_OP_UNIT = 1,
    CUGEO_GEOMETRY_CUDF_OP_READ = 2,
    CUGEO_GEOMETRY_CUDF_OP_PROJECT = 3,
    CUGEO_GEOMETRY_CUDF_OP_FIELD = 4,
    CUGEO_GEOMETRY_CUDF_OP_LITERAL = 5,
    CUGEO_GEOMETRY_CUDF_OP_PARAMETER = 6,
    CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL = 7,
    CUGEO_GEOMETRY_CUDF_OP_FILTER = 8,
    CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN = 9,
    CUGEO_GEOMETRY_CUDF_OP_AGGREGATE = 10,
    CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION = 11,
    CUGEO_GEOMETRY_CUDF_OP_RESULT = 12,
    CUGEO_GEOMETRY_CUDF_OP_TOP_K = 13,
    CUGEO_GEOMETRY_CUDF_OP_LIMIT = 14,
    CUGEO_GEOMETRY_CUDF_OP_SCALARIZE = 15,
    CUGEO_GEOMETRY_CUDF_OP_SORT = 16,
    CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN = 17,
    /* input0 the input relation, input1 the PARTITION BY key count, input2
     * the ORDER BY key count. References: the partition keys
     * (CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, auxiliary 0), the ordering keys (auxiliary
     * direction << 32 | nulls, as SORT's), then each function's
     * CUGEO_GEOMETRY_CUDF_REF_WINDOW and its arguments. Its value inputs are the input
     * relation's fields, the keys and every function's arguments in that
     * order; its outputs the input fields then one value per function. One
     * CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION per function follows them. */
    CUGEO_GEOMETRY_CUDF_OP_WINDOW = 18
};
/* Stage implementation (cugeo_geometry_cudf_program_stage.implementation). Each stage owns
 * a contiguous, nonempty run of operations and names the implementation that
 * executes it; any other value is CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. */
typedef uint64_t cugeo_geometry_cudf_stage_implementation;
enum {
    CUGEO_GEOMETRY_CUDF_IMPL_READ = 1,
    CUGEO_GEOMETRY_CUDF_IMPL_FILTER = 2,
    CUGEO_GEOMETRY_CUDF_IMPL_PROJECT = 3,
    CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN = 4,
    CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE = 5,
    CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE = 6,
    CUGEO_GEOMETRY_CUDF_IMPL_SORT = 7,
    CUGEO_GEOMETRY_CUDF_IMPL_TOP_K = 8,
    CUGEO_GEOMETRY_CUDF_IMPL_LIMIT = 9,
    CUGEO_GEOMETRY_CUDF_IMPL_RESULT = 10,
    CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN = 14,
    CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN = 17,
    CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN = 18,
    /* One WINDOW over every row of its input (a pipeline breaker). */
    CUGEO_GEOMETRY_CUDF_IMPL_WINDOW = 24,
    /* One UNIT: exactly one row, zero value columns and no input. */
    CUGEO_GEOMETRY_CUDF_IMPL_UNIT = 25
};
/* Stage output boundary kind (cugeo_geometry_cudf_program_stage.output_kind).
 * PAIRS is a stream of matched row pairs, produced by SPATIAL_JOIN, KNN_JOIN
 * and EQUI_JOIN; a KNN_JOIN frame also carries each pair's FLOAT64 distance. */
typedef uint64_t cugeo_geometry_cudf_stage_output_kind;
enum {
    CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS = 1,
    CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE = 2,
    CUGEO_GEOMETRY_CUDF_STAGE_OUT_AGG_STATE = 3,
    CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS = 4,
    CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K = 5,
    CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR = 6,
    CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT = 7,
    CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS = 8
};
/* Stage flags (cugeo_geometry_cudf_program_stage.flags); any other bit is
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT.
 * MATERIALIZED: every consumer reads the stage's whole output at once. A
 * stage whose rows would move (a pair join's PAIRS pages, a row-local stage
 * over them, or a stage over the streamed input) collects every page or
 * chunk first and is then an ordinary resident frame, like a breaker's
 * output; a resident stage already is. It lets a consumer that needs a
 * resident input (a SPATIAL_JOIN region side, an EQUI_JOIN build side, a
 * KNN_JOIN target, a grid side) read another join's PAIRS. Not on RESULT. */
typedef uint64_t cugeo_geometry_cudf_stage_flags;
enum { CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED = 1 };
/* Consumer demand kind (cugeo_geometry_cudf_stage_demand.kind): what the result needs of a
 * stage's output, named by the consumer operation whose records carry the
 * parameters. REDUCE: only the groups of AGGREGATE operation `consumer`.
 * BOUND: only the rows (with REDUCE, the groups) TOP_K operation `consumer`
 * keeps. VALUE: SCALAR_CALL operation `consumer` re-reads the operands of
 * operation `producer`, or reads its output. Any other value is
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. */
typedef uint32_t cugeo_geometry_cudf_demand_kind;
enum {
    CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE = 1,
    CUGEO_GEOMETRY_CUDF_DEMAND_BOUND = 2,
    CUGEO_GEOMETRY_CUDF_DEMAND_VALUE = 3
};
typedef uint32_t cugeo_geometry_cudf_sort_direction;
enum { CUGEO_GEOMETRY_CUDF_SORT_ASCENDING = 1, CUGEO_GEOMETRY_CUDF_SORT_DESCENDING = 2 };
typedef uint32_t cugeo_geometry_cudf_null_order;
enum { CUGEO_GEOMETRY_CUDF_NULLS_FIRST = 1, CUGEO_GEOMETRY_CUDF_NULLS_LAST = 2 };
typedef uint32_t cugeo_geometry_cudf_residency;
enum { CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST = 1, CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA = 2 };
typedef uint32_t cugeo_geometry_cudf_validity_encoding;
enum {
    CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID = 1,
    CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW = 2,
    CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0 = 3
};
typedef uint32_t cugeo_geometry_cudf_producer_kind;
enum {
    CUGEO_GEOMETRY_CUDF_PRODUCER_READY = 1,
    CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM = 2,
    CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT = 3
};
typedef uint32_t cugeo_geometry_cudf_shape;
enum {
    CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR = 1,
    CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR = 2,
    CUGEO_GEOMETRY_CUDF_SHAPE_RELATION = 3
};
/* READ_FIELD arguments[7]: a checked physical source decode, separate from
 * canonical type facts. Every chunk must satisfy it before execution. */
typedef uint64_t cugeo_geometry_cudf_read_decode_fact;
enum { CUGEO_GEOMETRY_CUDF_READ_DECODE_NONE = 0, CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY = 1 };
typedef uint32_t cugeo_geometry_cudf_record_kind;
enum {
    CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN = 1,
    CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY = 2,
    CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY = 3,
    CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY_KEY = 4,
    CUGEO_GEOMETRY_CUDF_RECORD_ROW_INDEX = 5,
    CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY = 6,
    CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT = 7,
    CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT = 8,
    CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN = 9,
    CUGEO_GEOMETRY_CUDF_RECORD_COUNT = 10,
    CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT = 11,
    CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND = 12,
    CUGEO_GEOMETRY_CUDF_RECORD_RESULT = 13,
    CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION = 14,
    CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING = 15,
    CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD = 16,
    CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE = 17,
    CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY = 18,
    CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN = 19,
    /* SUM/MIN/MAX value contract; payload in cugeo_geometry_cudf_semantic_record. */
    CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE = 20,
    /* One WINDOW function, in function order: tag its CUGEO_GEOMETRY_CUDF_WINDOW_* kind;
     * arguments [0] ordinal, [1] CUGEO_GEOMETRY_CUDF_FRAME_ROWS/RANGE/GROUPS in bits 0..31
     * and, for a RANGE frame with a PRECEDING or FOLLOWING bound, the
     * CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_* type of its offsets in bits 32..63 (0 otherwise),
     * [2] the frame start CUGEO_GEOMETRY_CUDF_FRAME_* bound and [3] its offset, [4] the
     * frame end bound and [5] its offset (offsets are 0 unless the bound is
     * PRECEDING or FOLLOWING), [6] the LAG/LEAD offset (0 for other kinds),
     * [7] the argument count. text0/text1 hold the start/end offset of a
     * CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC frame or the months and days of a
     * CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL offset (empty otherwise). */
    CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION = 21,
    CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY = 22
};
typedef uint32_t cugeo_geometry_cudf_domain_kind;
enum { CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR = 1, CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS = 2, CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS = 3, CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR = 4 };
typedef uint32_t cugeo_geometry_cudf_pair_policy;
enum { CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_SCALAR = 1, CUGEO_GEOMETRY_CUDF_PAIR_POSITIONAL = 2, CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_BROADCAST = 3, CUGEO_GEOMETRY_CUDF_PAIR_SINGLETON_BROADCAST = 4, CUGEO_GEOMETRY_CUDF_PAIR_EXTERNAL = 5, CUGEO_GEOMETRY_CUDF_PAIR_DECLARATIVE = 6 };
typedef uint64_t cugeo_geometry_cudf_side;
enum { CUGEO_GEOMETRY_CUDF_SIDE_NONE = 0, CUGEO_GEOMETRY_CUDF_SIDE_LEFT = 1, CUGEO_GEOMETRY_CUDF_SIDE_RIGHT = 2 };
typedef uint32_t cugeo_geometry_cudf_row_identity;
enum { CUGEO_GEOMETRY_CUDF_ROW_UNIT = 1, CUGEO_GEOMETRY_CUDF_ROW_SOURCE = 2, CUGEO_GEOMETRY_CUDF_ROW_PRESERVE = 3, CUGEO_GEOMETRY_CUDF_ROW_JOIN = 4, CUGEO_GEOMETRY_CUDF_ROW_GROUP = 5, CUGEO_GEOMETRY_CUDF_ROW_SCALARIZE = 6 };
typedef uint64_t cugeo_geometry_cudf_row_index_type;
enum { CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED32 = 1, CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED64 = 2, CUGEO_GEOMETRY_CUDF_INDEX_SIGNED32 = 3, CUGEO_GEOMETRY_CUDF_INDEX_SIGNED64 = 4 };
typedef uint32_t cugeo_geometry_cudf_row_index_role;
enum { CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT = 1, CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT = 2 };
typedef uint32_t cugeo_geometry_cudf_join_kind;
enum { CUGEO_GEOMETRY_CUDF_JOIN_INNER = 1, CUGEO_GEOMETRY_CUDF_JOIN_LEFT = 2, CUGEO_GEOMETRY_CUDF_JOIN_RIGHT = 3, CUGEO_GEOMETRY_CUDF_JOIN_FULL = 4, CUGEO_GEOMETRY_CUDF_JOIN_SEMI = 5, CUGEO_GEOMETRY_CUDF_JOIN_ANTI = 6 };
typedef uint64_t cugeo_geometry_cudf_null_extension;
enum { CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE = 1, CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_LEFT = 2, CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_RIGHT = 3, CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_BOTH = 4 };
typedef uint32_t cugeo_geometry_cudf_null_conversion;
enum { CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE = 1, CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_FALSE = 2 };
typedef uint64_t cugeo_geometry_cudf_row_behavior;
enum { CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_NOT_APPLICABLE = 1, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN = 2, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_UNIT = 3, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE = 4, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT = 5, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN = 6, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_GROUP = 7, CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SCALARIZE = 8 };
typedef uint64_t cugeo_geometry_cudf_null_behavior;
enum { CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT = 1, CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED = 2, CUGEO_GEOMETRY_CUDF_NULL_FILTER_KEEPS_TRUE = 3, CUGEO_GEOMETRY_CUDF_NULL_GROUPS_TOGETHER = 4, CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY = 5, CUGEO_GEOMETRY_CUDF_NULL_NOT_APPLICABLE = 6, CUGEO_GEOMETRY_CUDF_NULL_SCALARIZE_EMPTY_TO_NULL = 7, CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY = 8, CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST = 9 };
typedef uint64_t cugeo_geometry_cudf_synchronization;
enum { CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED = 1, CUGEO_GEOMETRY_CUDF_SYNC_CALLER_WAITS = 2 };
typedef uint64_t cugeo_geometry_cudf_device_resource;
enum { CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_EXPLICIT_QUERY = 1, CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_SPATIAL_ENVELOPE = 2, CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE = 3 };
typedef uint64_t cugeo_geometry_cudf_pinned_resource;
enum { CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_PROCESS_ENVELOPE = 1, CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE = 2 };
typedef uint64_t cugeo_geometry_cudf_output_ownership;
enum { CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM = 1, CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM = 2 };
typedef uint32_t cugeo_geometry_cudf_operand_policy;
enum { CUGEO_GEOMETRY_CUDF_OPERANDS_CANONICAL = 1, CUGEO_GEOMETRY_CUDF_OPERANDS_SYMMETRIC_RETAINED = 2 };
typedef uint32_t cugeo_geometry_cudf_pair_emission;
enum { CUGEO_GEOMETRY_CUDF_PAIR_EMIT_TRUE = 1, CUGEO_GEOMETRY_CUDF_PAIR_EMIT_CANDIDATES = 2 };
typedef uint64_t cugeo_geometry_cudf_count_kind;
enum { CUGEO_GEOMETRY_CUDF_COUNT_ROWS = 1, CUGEO_GEOMETRY_CUDF_COUNT_VALID = 2 };
typedef uint32_t cugeo_geometry_cudf_aggregate_kind;
enum { CUGEO_GEOMETRY_CUDF_AGGREGATE_AVERAGE = 3, CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY = 4, CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM = 5, CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN = 6, CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX = 7, CUGEO_GEOMETRY_CUDF_AGGREGATE_UNION_GEOMETRY = 8 };
typedef uint64_t cugeo_geometry_cudf_count_accumulation;
enum { CUGEO_GEOMETRY_CUDF_COUNT_DIRECT = 1, CUGEO_GEOMETRY_CUDF_COUNT_SIGNED_I64_ONES = 2 };
/* WINDOW functions (PostgreSQL 17 semantics; see the stage contracts).
 * Ranking, NTILE and LAG/LEAD read the partition in its ORDER BY order and
 * ignore the frame; FIRST_VALUE, LAST_VALUE and the aggregates read the
 * row's frame (RANGE CURRENT ROW bounds extend to the row's ORDER BY peers;
 * without ORDER BY every row of the partition is a peer). */
typedef uint32_t cugeo_geometry_cudf_window_kind;
enum {
    CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER = 1,
    CUGEO_GEOMETRY_CUDF_WINDOW_RANK = 2,
    CUGEO_GEOMETRY_CUDF_WINDOW_DENSE_RANK = 3,
    CUGEO_GEOMETRY_CUDF_WINDOW_PERCENT_RANK = 4,
    CUGEO_GEOMETRY_CUDF_WINDOW_CUME_DIST = 5,
    CUGEO_GEOMETRY_CUDF_WINDOW_NTILE = 6,
    CUGEO_GEOMETRY_CUDF_WINDOW_LAG = 7,
    CUGEO_GEOMETRY_CUDF_WINDOW_LEAD = 8,
    CUGEO_GEOMETRY_CUDF_WINDOW_FIRST_VALUE = 9,
    CUGEO_GEOMETRY_CUDF_WINDOW_LAST_VALUE = 10,
    CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS = 11,
    CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_VALID = 12,
    CUGEO_GEOMETRY_CUDF_WINDOW_SUM = 13,
    CUGEO_GEOMETRY_CUDF_WINDOW_AVERAGE = 14,
    CUGEO_GEOMETRY_CUDF_WINDOW_MIN = 15,
    CUGEO_GEOMETRY_CUDF_WINDOW_MAX = 16
};
/* Frame units: ROWS offsets count rows and GROUPS offsets peer groups (a
 * nonnegative int64); a RANGE CURRENT ROW bound is the row's peer group and
 * a RANGE offset is added to or subtracted from the single ordering key, as
 * PostgreSQL's in_range does. */
typedef uint32_t cugeo_geometry_cudf_frame_unit;
enum { CUGEO_GEOMETRY_CUDF_FRAME_ROWS = 1, CUGEO_GEOMETRY_CUDF_FRAME_RANGE = 2, CUGEO_GEOMETRY_CUDF_FRAME_GROUPS = 3 };
/* RANGE offset types, by ordering key: INTEGER (Int32, Int64) a signed
 * int64; NUMERIC (Decimal) text "[-]<coefficient>e<exponent>" in text0 or
 * text1, the coefficient at most 38 digits without leading zeros, the
 * argument slot 0; FLOAT64 (Float64) the IEEE bits; INTERVAL (Date,
 * Timestamp, Duration) a PostgreSQL interval: signed microseconds in the
 * argument slot and "<months> <days>" (two decimal int32s without leading
 * zeros or '+') in text0 or text1. A Date or Timestamp key adds or
 * subtracts it as PostgreSQL's timestamp +/- interval does: months first,
 * clamping the day to the target month's last day, then days, then
 * microseconds, raising CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE when a step leaves the
 * timestamp range for a bound PostgreSQL evaluates; a Duration key compares
 * by the interval's span (a month is 30 days, a day 24 hours). As in
 * PostgreSQL, each frame start and end never moves back within a partition:
 * a row's bound is the furthest of its own and the preceding rows' (which
 * differs from the row's own only for a calendar offset, whose bound is not
 * monotone in the key at month ends). A negative or NaN offset (an
 * interval's span below zero) raises CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT when the input
 * has a non-NULL ordering key. */
typedef uint32_t cugeo_geometry_cudf_range_offset_type;
enum { CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER = 1, CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC = 2, CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_FLOAT64 = 3, CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL = 4 };
typedef uint64_t cugeo_geometry_cudf_frame_bound;
enum { CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_PRECEDING = 1, CUGEO_GEOMETRY_CUDF_FRAME_PRECEDING = 2, CUGEO_GEOMETRY_CUDF_FRAME_CURRENT_ROW = 3, CUGEO_GEOMETRY_CUDF_FRAME_FOLLOWING = 4, CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_FOLLOWING = 5 };

typedef uint64_t cugeo_geometry_cudf_overflow_policy;
enum { CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP = 1 };
/* AVERAGE rounding (arguments[3]). Both Float8 modes keep PostgreSQL float8
 * AVG's NaN, infinity and signed-zero results. TOLERANCE_FLOAT8 does not
 * follow PostgreSQL's summation order, so the result may differ from
 * PostgreSQL in the last bits and is compared within a relative tolerance:
 * the generic AGGREGATE and the fused KNN average round the exact sum of the
 * group's values once (then divide by the count), so the result depends only
 * on the group's multiset of values, never on row order, chunking, merge
 * order or the execution path. It raises finite overflow only when that exact
 * total rounds past DBL_MAX. This deliberately differs from PostgreSQL, whose
 * running-sum and Sxx (sum of squares) overflow checks depend on the scan
 * order: TOLERANCE does not model them, so avg(1e200, -1e200) is 0 and
 * sum(DBL_MAX, DBL_MAX, -DBL_MAX) is DBL_MAX, where PostgreSQL raises (for
 * the sum, in the orders whose running sum overflows).
 * ORDERED_FLOAT8 is the PostgreSQL-bitwise mode: it applies PostgreSQL's
 * float8_accum transition (Youngs-Cramer) in the input order the producing
 * stage defines, including its running-sum and Sxx overflow errors, and is
 * bitwise equal to PostgreSQL over that order. NULL values do not enter the
 * transition; a group with no present values returns NULL.
 *
 * ORDERED requires a defined native input order: Read; row-local FILTER or
 * PROJECT over a defined input; generic SORT, TOP_K or LIMIT over a defined
 * input; CONSTANT_JOIN's row side; or KNN_JOIN with both sides defined.
 * KNN pairs arrive by query frame row, distance, target geometry row, then
 * target frame row.
 * Other producers, including EQUI_JOIN, SPATIAL_JOIN and fused aggregate
 * outputs, refuse ORDERED with CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.
 *
 * Native order alone does not promise PostgreSQL's SQL fold order. Rust
 * Select emits ORDERED only for KNN pairs through row-local FILTER/PROJECT,
 * with both sides reaching one Read through FILTER/PROJECT/SORT/LIMIT, all
 * grouping keys reading only the query-side Read, and one plain query-side
 * key declared unique and never NULL by the embedding. Each group then
 * contains one query row's neighbours. Select does not emit ORDERED for a
 * point-hull Aggregate, whose member state ORDERED holds in one
 * device-resident range. Undeclared, keyless and target-keyed SQL groups
 * keep TOLERANCE.
 * PostgreSQL leaves equal-distance neighbours unordered unless SQL adds a
 * tie key; averaging different target values at those ties need not match
 * its last bits. Averaging the tied distances has no such difference. */
typedef uint64_t cugeo_geometry_cudf_average_rounding;
enum { CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_NUMERIC_DIVISION = 1, CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_INTERVAL_MICROSECOND_DIVISION = 2, CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8 = 3, CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8 = 4 };
typedef uint64_t cugeo_geometry_cudf_average_overflow;
enum { CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_ARBITRARY_PRECISION = 1, CUGEO_GEOMETRY_CUDF_AVERAGE_ERROR_BEFORE_MICROSECOND_WRAP = 2, CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_FLOAT8_FINITE_OVERFLOW = 3 };
typedef uint32_t cugeo_geometry_cudf_knn_distance;
enum { CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR = 1 };
typedef uint32_t cugeo_geometry_cudf_knn_selection;
enum { CUGEO_GEOMETRY_CUDF_KNN_FIXED_K = 0, CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM = 1 };
typedef uint32_t cugeo_geometry_cudf_requirement_kind;
enum { CUGEO_GEOMETRY_CUDF_REQUIREMENT_COMPATIBLE_CRS = 1, CUGEO_GEOMETRY_CUDF_REQUIREMENT_INTERPRETATION = 2, CUGEO_GEOMETRY_CUDF_REQUIREMENT_PROFILE = 3, CUGEO_GEOMETRY_CUDF_REQUIREMENT_EQUAL_LENGTH = 4, CUGEO_GEOMETRY_CUDF_REQUIREMENT_LENGTH_ONE = 5 };
typedef uint64_t cugeo_geometry_cudf_requirement_guard;
enum { CUGEO_GEOMETRY_CUDF_GUARD_ALWAYS = 1, CUGEO_GEOMETRY_CUDF_GUARD_OPERANDS_NON_NULL = 2 };
typedef uint32_t cugeo_geometry_cudf_requirement_operand_role;
enum { CUGEO_GEOMETRY_CUDF_REQUIREMENT_GUARD_OPERAND = 1, CUGEO_GEOMETRY_CUDF_REQUIREMENT_SUBJECT = 2 };
typedef uint64_t cugeo_geometry_cudf_requirement_error_site;
enum { CUGEO_GEOMETRY_CUDF_ERROR_DESCRIPTOR_BINDING = 1, CUGEO_GEOMETRY_CUDF_ERROR_OPERATION_BODY = 2 };
typedef uint32_t cugeo_geometry_cudf_dependency_kind;
enum { CUGEO_GEOMETRY_CUDF_DEPENDENCY_INPUT = 101, CUGEO_GEOMETRY_CUDF_DEPENDENCY_FIELD = 102, CUGEO_GEOMETRY_CUDF_DEPENDENCY_INTERPRETATION = 103, CUGEO_GEOMETRY_CUDF_DEPENDENCY_PAIRING = 104, CUGEO_GEOMETRY_CUDF_DEPENDENCY_PARAMETER = 105, CUGEO_GEOMETRY_CUDF_DEPENDENCY_HOST = 106 };
typedef uint32_t cugeo_geometry_cudf_result_record_kind;
enum { CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT = 1, CUGEO_GEOMETRY_CUDF_RESULT_RESTORATION = 2 };
/* CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION is a READ_FIELD geometry_family_mask: the decode
 * the planner chose for the field from its declared, observed or derived
 * family. CUGEO_GEOMETRY_CUDF_FAMILY_POINT is the Point-layout decode,
 * CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION the region-layout decode (every family but Point
 * and GeometryCollection), and 0 the decode that takes its layout from the
 * records (also every field no decode reads). Native admission chooses
 * layout-dependent stage strategies from it; each chunk's decode still checks
 * its records. geometry_srid and geometry_flags are zero. */
typedef uint32_t cugeo_geometry_cudf_family_mask;
enum { CUGEO_GEOMETRY_CUDF_FAMILY_POINT = 1u << 0, CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING = 1u << 1, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON = 1u << 2, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT = 1u << 3, CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING = 1u << 4, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON = 1u << 5, CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION = 1u << 6, CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION = (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) };
/* How much of a Parquet Binary column its row-group min/max statistics cover
 * (cugeo_geometry_cudf_parquet_column_info.statistics_coverage). */
typedef uint32_t cugeo_geometry_cudf_statistics_coverage;
enum { CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_NONE = 0, CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_PARTIAL = 1, CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_COMPLETE = 2 };
/* ANY declares all four dimension sets; individual rows retain their axes. */
typedef uint32_t cugeo_geometry_cudf_axes;
enum { CUGEO_GEOMETRY_CUDF_AXES_XY = 1, CUGEO_GEOMETRY_CUDF_AXES_XYZ = 2, CUGEO_GEOMETRY_CUDF_AXES_XYM = 3, CUGEO_GEOMETRY_CUDF_AXES_XYZM = 4, CUGEO_GEOMETRY_CUDF_AXES_ANY = 5 };
typedef uint32_t cugeo_geometry_cudf_provider_object_kind;
enum { CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY = 1 };
/* The state of a result stream (cugeo_geometry_cudf_result_stream_info.state). */
typedef uint32_t cugeo_geometry_cudf_result_stream_state;
enum { CUGEO_GEOMETRY_CUDF_RESULT_STREAM_OPEN = 1, CUGEO_GEOMETRY_CUDF_RESULT_STREAM_ENDED = 2, CUGEO_GEOMETRY_CUDF_RESULT_STREAM_FAILED = 3, CUGEO_GEOMETRY_CUDF_RESULT_STREAM_CLOSED = 4 };

typedef struct cugeo_geometry_cudf_context cugeo_geometry_cudf_context;
typedef struct cugeo_geometry_cudf_external_owner cugeo_geometry_cudf_external_owner;
typedef struct cugeo_geometry_cudf_table cugeo_geometry_cudf_table;
typedef struct cugeo_geometry_cudf_parquet_source cugeo_geometry_cudf_parquet_source;
typedef struct cugeo_geometry_cudf_shapefile_source cugeo_geometry_cudf_shapefile_source;
typedef struct cugeo_geometry_cudf_flatgeobuf_source cugeo_geometry_cudf_flatgeobuf_source;
typedef struct cugeo_geometry_cudf_filegdb_source cugeo_geometry_cudf_filegdb_source;
typedef struct cugeo_geometry_cudf_kml_source cugeo_geometry_cudf_kml_source;
typedef struct cugeo_geometry_cudf_geopackage_source cugeo_geometry_cudf_geopackage_source;
typedef struct cugeo_geometry_cudf_osm_pbf_source cugeo_geometry_cudf_osm_pbf_source;
typedef struct cugeo_geometry_cudf_csv_source cugeo_geometry_cudf_csv_source;
typedef struct cugeo_geometry_cudf_geojson_source cugeo_geometry_cudf_geojson_source;
typedef struct cugeo_geometry_cudf_prepared_geometry cugeo_geometry_cudf_prepared_geometry;
typedef struct cugeo_geometry_cudf_program cugeo_geometry_cudf_program;
typedef struct cugeo_geometry_cudf_result cugeo_geometry_cudf_result;
typedef struct cugeo_geometry_cudf_result_lease cugeo_geometry_cudf_result_lease;
typedef struct cugeo_geometry_cudf_result_stream cugeo_geometry_cudf_result_stream;
typedef struct cugeo_geometry_cudf_arrow_import cugeo_geometry_cudf_arrow_import;
struct cugeo_geometry_cuda_geometry;
struct cugeo_geometry_cuda_context;

/* Equality/invalidation tokens, not ownership or execution authority. Required
 * identities are nonzero. Keep tokens stable while the named data is unchanged
 * and change them when its contents or row domain change. */
typedef struct { uint64_t hi, lo; } cugeo_geometry_cudf_identity;
/* Borrowed byte span, not NUL-terminated. Metadata names are exact UTF-8 bytes
 * bounded by CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES; optional empty spans have data NULL.
 * Input spans stay readable and unchanged for the call unless stated otherwise.
 * Returned metadata spans remain owned by the queried handle (build identity
 * spans by the library until unload); retain that owner while reading them. */
typedef struct { const uint8_t *data; uint64_t size; } cugeo_geometry_cudf_bytes;
typedef struct { uint8_t bytes[32]; } cugeo_geometry_cudf_digest256;
typedef struct {
    uint32_t algorithm;
    cugeo_geometry_cudf_digest256 result_contract;
    cugeo_geometry_cudf_digest256 physical_program_seal;
} cugeo_geometry_cudf_result_contract_identity;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_build_component_kind component_kind;
    uint32_t reserved0;
    cugeo_geometry_cudf_bytes name;
    /* Resolved dependency release for kinds 1-6; lowercase SHA-256 of the
     * canonical component schema for kinds 7-10; provider/profile name for
     * kinds 11-12. Missing or mismatched component schemas are rejected. */
    cugeo_geometry_cudf_bytes version;
    cugeo_geometry_cudf_digest256 identity;
    uint64_t reserved[4];
} cugeo_geometry_cudf_build_component;

typedef struct {
    uint32_t struct_size;
    uint8_t contract_digest[64];
    uint32_t component_count;
    uint32_t reserved0;
    const cugeo_geometry_cudf_build_component *components;
    cugeo_geometry_cudf_digest256 complete_backend_digest;
    uint64_t reserved[4];
} cugeo_geometry_cudf_build_identity_info;

/* device_memory_limit_bytes (0: none) caps every device byte the context
 * holds at once. On an integrated device (cudaDevAttrIntegrated) a bound
 * read when the context is created, the device's allocatable memory less a
 * host reserve of max(total / 8, 2 GiB) and at least 1 GiB, caps the bytes
 * the context holds beyond those its upstream's reserve (the process pool's,
 * or what device_allocator's available callback reports) lends it; a lent
 * byte is charged once, and allocations past the bound fail as past the
 * limit. An upstream that serves a lending allocation by growing (a
 * fragmented reserve, a growth granule) puts that growth past the bound,
 * unchecked (contracts/device-memory.md). cugeo_geometry_cudf_context_info's
 * device_memory_limit_bytes echoes the descriptor;
 * cugeo_geometry_cudf_context_get_device_memory's limit_bytes is the limit, at most the
 * bound on an integrated device. The
 * limit covers input tables, query and scratch allocations, results,
 * exports, the cugeo-geometry-cuda child's geometry, indexes and scratch, and the
 * libcudf temporaries routed to it (below). An allocation past the limit
 * fails as real exhaustion does: the same spill and retry paths run, and a
 * call that still cannot fit fails with CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, leaving the
 * context usable (with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED when the refused allocation is
 * the cugeo-geometry-cuda child's, as for its real exhaustion). Every figure the
 * context sizes its own work from free device memory with (spill
 * thresholds, page and chunk sizes) reads min(limit - bytes in use, device
 * free bytes + pool reserve) plus what device_reclaimer reports reclaimable,
 * the pool reserve being the process pool's or, with device_allocator, what
 * its available callback reports (none without one),
 * and the context's composite, input and export envelopes and each
 * execution's export envelope are bounded by the limit (not by an
 * integrated device's bound). A nonzero limit
 * below CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES fails with
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT.
 *
 * The backend allocates everything it owns from its context's resource: the
 * process device pool by default, or device_allocator when one is given;
 * never from RMM's current device resource. libcudf allocates its
 * temporaries from RMM's current device resource. The first context on a
 * device installs, once, a forwarding router as that device's current
 * resource, but only if RMM's initial resource is still current. The router
 * passes through every allocation except those made on a thread inside a call
 * on a context, which come from that context's resource (its device_allocator
 * when it has one) and are charged to it. If an application installed its
 * own resource first, the backend leaves it untouched: libcudf temporaries go
 * to that resource and are not counted toward the limit, and the context
 * reports libcudf_temporaries_routed = 0. An application resource installed
 * later replaces the router with the same effect. The backend never replaces,
 * wraps, restores or re-installs an application's resource. A resource that
 * compares equal to RMM's initial resource (an application's plain
 * rmm::mr::cuda_memory_resource) counts as no application resource: the
 * router installs over it.
 *
 * The limit counts allocations from the context's resource as they are made,
 * including the cugeo-geometry-cuda child's geometry, indexes, results and scratch
 * when it uses the process pool or device_allocator. With device_allocator,
 * these allocations all come from it. The context records its allocations
 * through the allocator while they are live: table import accepts memory
 * inside one of them as the context's own whatever CUDA context or memory
 * pool the driver reports for
 * it, charging that allocation's extent, and the cugeo-geometry-cuda child accepts
 * it as a device span (cugeo_geometry_cuda_device_allocator.owns). The allocator must stay
 * valid until its release is called.
 *
 * The process device pool is one stream-ordered CUDA memory pool per device,
 * shared by the process's contexts on it. A
 * context's bytes are charged when an allocation takes them from the pool
 * and uncharged when it is freed; the pool keeps freed blocks as its reserve
 * for reuse by any of the process's contexts, and returns the reserve to the
 * device when a streamed read needs it (the driver may also reclaim it for
 * other allocations of the process), when asked
 * (cugeo_geometry_cudf_device_reserve_release), and, unless the process retains it
 * (cugeo_geometry_cudf_device_reserve_policy_set), once the process has run no execution
 * on a context that allocates from it for the idle interval and when a
 * context is destroyed. It starts empty and
 * grows as allocations need it,
 * or, on an integrated device at the process owner's request, ahead of them
 * (cugeo_geometry_cudf_device_reserve_grow). Devices without
 * stream-ordered pools allocate with cudaMalloc instead. Pool memory has no
 * CUDA context, so table import admits memory of the process pool by its
 * pool; any other pool's is foreign unless the context allocated it through
 * its device_allocator.
 *
 * Not counted: CUDA's own context, module and runtime memory, libcudf's
 * pinned host pool, allocations libcudf makes on threads of its own, the
 * context's 16-byte input validation word, and, on devices without
 * stream-ordered pools and without device_allocator, transient scratch the
 * cugeo-geometry-cuda runtime sizes from the limit but does not charge to the child's
 * owned bytes. See
 * cugeo_geometry_cudf_context_get_device_memory.
 *
 * Each allocation is charged at its size rounded up to a multiple of
 * CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES, and uncharged by the same amount when
 * freed; used_bytes, peak_bytes and the limit compare charged bytes. */
#define CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES 1073741824u
#define CUGEO_GEOMETRY_CUDF_DEVICE_CHARGE_GRANULE_BYTES 256u

/* The memory an allocator supplies (cugeo_geometry_cudf_allocator.kind). */
typedef uint32_t cugeo_geometry_cudf_allocator_kind;
enum { CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE = 1, CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST = 2 };

/* An application's allocator. The context copies this struct at creation;
 * user_data and the callbacks must stay valid until release is called.
 * kind names the memory allocate returns; each cugeo_geometry_cudf_context_desc slot takes
 * one kind (device_allocator: CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE, host_allocator:
 * CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST) and refuses any other with CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT.
 * allocate returns CUGEO_GEOMETRY_CUDF_SUCCESS with *out set to `bytes` of that memory,
 * aligned to `alignment` (a power of two), or CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED; any
 * other status counts as CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED. From the deallocate call
 * on, the block is no longer the context's: the context uncharges it and
 * never uses or frees it again, whether or not the allocator freed it.
 * allocate, deallocate and available may be called from any thread,
 * concurrently, and must not call back into the backend. release (optional;
 * null means user_data needs no release) is called once, after the last
 * allocation made through the allocator is freed and the context and
 * everything that retains it (results, exports, tables, sources) are
 * released; it is not called when cugeo_geometry_cudf_context_create fails. A context
 * quarantined because its device work could not be retired keeps its
 * allocations, so release is then never called.
 *
 * CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE: memory on the context's device, usable in stream
 * order on `stream` (a CUstream; 0 is CUDA's legacy default stream). A
 * refusal runs the spill and retry paths, as the device's own exhaustion
 * does, and a call that still cannot fit fails with CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED.
 * deallocate frees in stream order on `stream`. available (optional) sets
 * *bytes to what allocate can still lend from memory the allocator already
 * holds and has not lent (a pool's free reserve) and returns CUGEO_GEOMETRY_CUDF_SUCCESS;
 * any other status counts as 0. The context adds it to the device's free
 * bytes wherever it sizes work, as it adds the process pool's reserve.
 * Without it, memory the allocator holds unlent is invisible to sizing, so a
 * pool holding most of the device leaves the context little room: work
 * spills sooner or fails with CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED. A report above what
 * allocate then supplies is safe: the refusal runs the spill and retry paths.
 *
 * CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST: page-locked host memory with a device address in
 * the context's CUDA context (the device's primary context): memory from
 * cudaHostAlloc or cuMemHostAlloc, or registered with cudaHostRegister, that
 * the context can address (allocated or registered in it, or portable).
 * libcudf copies to and from it asynchronously and may read and write it from
 * kernels, so pageable memory breaks the contract. The first block the
 * context receives is checked (cuPointerGetAttributes,
 * cuMemHostGetDevicePointer); a block that is not page-locked or has no
 * device address is returned through deallocate, and the call fails with
 * CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED, its message naming the reason. When a check
 * query itself fails, the block is returned the same way. If the block was
 * libcudf's staging, the call fails with CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED for
 * CUDA_ERROR_OUT_OF_MEMORY and CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE for any other error;
 * if it was the cugeo-geometry-cuda child's, the child reports every refused block
 * as CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED, and the call fails with
 * CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED. Blocks are not
 * stream-ordered: `stream` is 0 in every call, and deallocate is called only
 * after every copy and kernel the backend enqueued on the block has completed
 * (an event recorded on the stream the block was released on, waited for by
 * the end of the call that released it, or that stream's synchronization), so
 * the allocator may reuse or free the block at once. A block freed inside a
 * call goes back, and leaves used_bytes, only at that thread's next routed
 * allocation or free that finds its event complete, or when the call ends; it
 * counts toward used_bytes and peak_bytes until then. When the allocator
 * refuses, the backend waits for and returns the blocks the refused thread
 * freed, then asks once more; it does not return blocks other threads freed,
 * so concurrent calls on one context can be refused while another thread
 * still holds completed blocks. If that synchronization
 * fails, or any wait that shows the block's transfers complete, the backend
 * keeps the block and release is never called. A refusal
 * fails the call with CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED and leaves the context
 * usable; the backend never stages through other memory instead, pinned or
 * pageable, the pinned host staging fallback (cugeo_geometry_cudf_pinned_host_staging_get)
 * included. available is never called.
 *
 * The context's host staging, with a host_allocator: libcudf's pinned
 * allocations made on a thread inside a call on the context (host vectors,
 * Parquet and Shapefile read staging, the Arrow device export), and the
 * cugeo-geometry-cuda child's page-locked copy destinations. The allocator is the
 * context's only host staging source. Without one, libcudf's process pinned
 * resource (::cudf::set_pinned_memory_resource), wrapped in the backend's
 * pageable fallback (cugeo_geometry_cudf_pinned_host_staging_get), and the child's own
 * cudaHostAlloc serve them. libcudf allocates pinned memory from its process
 * resource, not one a call passes: while at least one call on a context with
 * a host_allocator runs, the backend makes a router that resource, over the
 * resource current when the first of those calls began, and restores that
 * resource when the last returns, normally or by an error. The router passes
 * through every allocation except those made on a thread inside such a call,
 * which come from that call's allocator, and frees each block through the
 * allocator that lent it, from any thread. Between calls the process
 * resource is the application's (or libcudf's default), wrapped in the
 * pageable fallback since a context's creation, and libcudf's
 * pinned-allocation threshold (::cudf::set_allocate_host_as_pinned_threshold)
 * is the application's, except that when any visible device reads pageable
 * memory through the host's page tables
 * (cudaDevAttrPageableMemoryAccessUsesHostPageTables, as on Grace), context
 * creation and the start of every call on a context raise it to 16 MiB
 * (16777216 bytes) when it is lower, for every context in the process. A
 * larger value stays; a lower one the application sets afterwards holds until
 * the next call starts. The raise reads the threshold and then sets it, so an
 * application that sets the threshold concurrently with context creation or
 * a call's start may have a larger value replaced by 16 MiB. libcudf copies
 * host memory with cudaMemcpyBatchAsync in stream order, pageable sources
 * included, and some of its calls free a pageable host vector before the copy
 * runs; such a device reads the source when the copy runs. libcudf host
 * vectors up to the threshold are pinned, and freed in stream order; larger
 * ones, and libcudf's pageable sources that are no host vector, stay exposed.
 * Host vectors up to the threshold are pinned staging, so inside a call on a
 * context with a host_allocator they come from that allocator, and its
 * refusal fails the call.
 * The application must not set libcudf's pinned resource while such a call
 * is in flight (Sirius sets it at initialization and shutdown). A violation
 * found when a call returns, or by the exchange that installs or restores the
 * router, is reported on every context whose call was in flight
 * (libcudf_staging_routed = 0); the application's resource is left in place,
 * and that call's later staging went to it. A resource set and set back
 * within one call is not detected. Not covered: pinned memory
 * libcudf and KvikIO allocate on threads of their own, KvikIO's bounce
 * buffers, and the CUDA driver's own staging of pageable copies.
 *
 * Host bytes count toward neither device_memory_limit_bytes nor
 * pinned_host_bytes, except that the cugeo-geometry-cuda child's blocks count
 * toward the child's host budget (pinned_host_bytes) as its own pinned blocks
 * do without one. cugeo_geometry_cudf_context_get_host_memory reports them, each at the
 * size requested. */
typedef cugeo_geometry_cudf_status (*cugeo_geometry_cudf_allocate_fn)(
    void *user_data, uint64_t bytes, uint64_t alignment, uintptr_t stream,
    void **out);
typedef void (*cugeo_geometry_cudf_deallocate_fn)(
    void *user_data, void *pointer, uint64_t bytes, uint64_t alignment,
    uintptr_t stream);
typedef void (*cugeo_geometry_cudf_allocator_release_fn)(void *user_data);
typedef cugeo_geometry_cudf_status (*cugeo_geometry_cudf_allocator_available_fn)(void *user_data, uint64_t *bytes);
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_allocator_kind kind;
    uint32_t reserved0;
    void *user_data;
    cugeo_geometry_cudf_allocate_fn allocate;
    cugeo_geometry_cudf_deallocate_fn deallocate;
    cugeo_geometry_cudf_allocator_release_fn release;
    cugeo_geometry_cudf_allocator_available_fn available;
    uint64_t reserved[4];
} cugeo_geometry_cudf_allocator;

/* An application's owner of device memory it keeps through a context for
 * later calls and can give back (for example retained geometry and indexes
 * of prepared geometry objects no running call uses). The context copies
 * this struct at creation; user_data and the callbacks must stay valid until
 * release is called.
 *
 * reclaim is called when a device allocation through the context's resource
 * (its own and the libcudf temporaries routed to it) is refused by
 * device_memory_limit_bytes or by its upstream's exhaustion, with the bytes
 * requested. The cugeo-geometry-cuda child's allocations are not reclaimed for:
 * they run under the child's context lock, which releasing its geometry or
 * indexes takes, so their refusal propagates. reclaim releases what it
 * keeps, in its own order, until at least `bytes` are released or nothing is
 * left, and returns the bytes released (0: none). The allocation is retried
 * after every call that returns nonzero, and its refusal propagates once one
 * returns 0. reclaimable (optional) returns the bytes reclaim could release
 * now; every figure the context sizes its own work with adds it (see
 * device_memory_limit_bytes), and cugeo_geometry_cudf_context_get_device_memory's
 * available_bytes includes it. Work the cugeo-geometry-cuda child allocates fits
 * in those bytes only once reclaim has released them, so a caller that
 * sizes such work from available_bytes reclaims the shortfall first.
 *
 * Both run on the allocating thread, which may be any thread inside any call
 * on the context, concurrently with each other, and with no lock of the
 * context held. They may release objects of the context
 * (cugeo_geometry_cudf_prepared_geometry_evict_index, cugeo_geometry_cudf_prepared_geometry_release) and
 * read them (cugeo_geometry_cudf_prepared_geometry_get_info), and must make no other call
 * on the backend and must not allocate through the context: an allocation
 * refused while reclaim runs on its thread fails without calling reclaim. A
 * block released this way is freed in stream order on the stream its owner
 * frees it on, so it must hold no work of a running call: release only what
 * no call uses. release (optional) is called once, after the context and
 * every allocation path through its resource are gone; it is not called when
 * cugeo_geometry_cudf_context_create fails. */
typedef uint64_t (*cugeo_geometry_cudf_reclaim_fn)(void *user_data, uint64_t bytes);
typedef uint64_t (*cugeo_geometry_cudf_reclaimable_fn)(void *user_data);
typedef void (*cugeo_geometry_cudf_reclaimer_release_fn)(void *user_data);
typedef struct {
    uint32_t struct_size;
    void *user_data;
    cugeo_geometry_cudf_reclaim_fn reclaim;
    cugeo_geometry_cudf_reclaimable_fn reclaimable;
    cugeo_geometry_cudf_reclaimer_release_fn release;
    uint64_t reserved[4];
} cugeo_geometry_cudf_device_reclaimer;

/* The CRS of one stored SRID (a spatial_ref_sys row of the SQL oracle) for
 * ST_Transform: definition is a CRS string PROJ reads, such as "EPSG:4326"
 * for authority EPSG code 4326 (UTF-8, no terminating NUL), or empty for an
 * SRID stored with no definition a coordinate transformation reproduces. */
typedef struct {
    int32_t srid;
    uint32_t reserved0;
    cugeo_geometry_cudf_bytes definition;
} cugeo_geometry_cudf_crs_definition;

typedef struct {
    uint32_t struct_size;
    int32_t device_ordinal;
    cugeo_geometry_cudf_pinned_host_policy pinned_host_policy;
    uint64_t process_id;
    uint64_t maximum_rows;
    uint64_t input_device_bytes;
    uint64_t spatial_device_bytes;
    uint64_t relational_device_bytes;
    uint64_t export_device_bytes;
    uint64_t composite_device_bytes;
    uint64_t pinned_host_bytes;
    uint64_t device_memory_limit_bytes;
    cugeo_geometry_cudf_bytes spatial_provider;
    cugeo_geometry_cudf_bytes spatial_profile;
    cugeo_geometry_cudf_digest256 spatial_qualification_digest;
    cugeo_geometry_cudf_digest256 complete_backend_digest;
    /* Optional CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE allocator (null: the process device
     * pool). */
    const cugeo_geometry_cudf_allocator *device_allocator;
    /* Optional CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST allocator (null: libcudf's process pinned
     * resource and the cugeo-geometry-cuda child's own pinned memory). */
    const cugeo_geometry_cudf_allocator *host_allocator;
    /* Optional reclaimer of the application's retained device memory (null:
     * an allocation the context cannot make fails without one). */
    const cugeo_geometry_cudf_device_reclaimer *device_reclaimer;
    /* Optional SRID catalog for ST_Transform (null with count 0: none):
     * crs_definition_count records in strictly ascending srid order, each
     * reserved0 zero and every SRID below 999000; the context copies them at
     * creation. An SRID absent from it is no stored SRID. A context without
     * one, or an image built without coordinate transformation, compiles no
     * program with a TRANSFORM call (CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE). */
    const cugeo_geometry_cudf_crs_definition *crs_definitions;
    uint64_t crs_definition_count;
    uint64_t reserved[4];
} cugeo_geometry_cudf_context_desc;

typedef struct {
    uint32_t struct_size;
    int32_t device_ordinal;
    cugeo_geometry_cudf_pinned_host_policy pinned_host_policy;
    uint64_t process_id;
    uint64_t maximum_rows;
    uint64_t input_device_bytes;
    uint64_t spatial_device_bytes;
    uint64_t relational_device_bytes;
    uint64_t export_device_bytes;
    uint64_t composite_device_bytes;
    uint64_t pinned_host_bytes;
    uint64_t device_memory_limit_bytes;
    uintptr_t cuda_context;
    uintptr_t execution_stream;
    cugeo_geometry_cudf_identity context_identity;
    cugeo_geometry_cudf_digest256 spatial_qualification_digest;
    cugeo_geometry_cudf_digest256 complete_backend_digest;
    uint64_t reserved[4];
} cugeo_geometry_cudf_context_info;

/* The outcome of a context's last cugeo_geometry_cudf_device_reserve_grow. NONE: never
 * requested on the context. RESERVED: the process device pool's reserve
 * grew to at least the target. NOT_APPLICABLE: the device is not integrated,
 * the context has a device_allocator, or the device has no process pool; nothing
 * was reserved. REFUSED: either the pool's allocation of the target failed
 * and the pool was trimmed back to the bytes it held before (the call
 * succeeds), or a usage reading, the release, the synchronization or the
 * trim back failed (the call fails), which can leave the pool grown or
 * holding the allocation (see cugeo_geometry_cudf_device_reserve_grow). */
typedef uint32_t cugeo_geometry_cudf_device_reservation_outcome;
enum {
    CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_NONE = 0,
    CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED = 1,
    CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_NOT_APPLICABLE = 2,
    CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_REFUSED = 3
};

/* Device bytes a context holds (see device_memory_limit_bytes), sampled at
 * the call. used_bytes counts the context's allocations live (through its
 * resource, and the libcudf temporaries routed to it) and the bytes its
 * cugeo-geometry-cuda child owns (through the context's resource with a process pool
 * or device_allocator); peak_bytes is the most used_bytes seen at any
 * allocation since the context was created. limit_bytes is the descriptor's
 * limit, or on an integrated device min(the descriptor's limit, the bound)
 * (contracts/device-memory.md, "Integrated devices"); 0: none. On a discrete
 * device, allocations through the context's resource cannot pass a nonzero
 * limit_bytes. On an integrated device the bytes the upstream's reserve lends
 * the context are charged on top of the bound, so used_bytes can pass
 * limit_bytes by up to the bytes lent, never past a nonzero descriptor
 * limit. Without a process pool or
 * device_allocator, the child sizes its work from the bytes in use when it
 * starts; calls on that context must run one at a time to keep that sample
 * current. libcudf_temporaries_routed is 1 while every call on the context
 * (this one included) found the router current, so libcudf's temporaries
 * were charged to it; 0 once one did not. It never fails a call.
 * reservation_outcome, reservation_requested_bytes and
 * reservation_target_bytes are the outcome, requested_bytes and target_bytes
 * of the context's last cugeo_geometry_cudf_device_reserve_grow; NONE and 0 without one. */
typedef struct {
    uint32_t struct_size;
    uint64_t limit_bytes;
    uint64_t used_bytes;
    uint64_t peak_bytes;
    /* min(ceiling - used, device free + reserve) + reclaimable, saturating at
     * 0; the ceiling is the descriptor's limit, or on an integrated device
     * min(the descriptor's limit, the bound + bytes lent + the reserve read
     * at this call), which can exceed limit_bytes. */
    uint64_t available_bytes;
    uint32_t libcudf_temporaries_routed;
    cugeo_geometry_cudf_device_reservation_outcome reservation_outcome;
    uint64_t reservation_requested_bytes;
    uint64_t reservation_target_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cudf_device_memory_info;

/* Host bytes a context holds through its host_allocator, sampled at the call:
 * used_bytes counts its blocks live (libcudf's staging routed to it and the
 * cugeo-geometry-cuda child's), each at the size requested, including blocks freed
 * inside a call and not yet returned (see host_allocator); peak_bytes is the most
 * used_bytes seen at any allocation since the context was created.
 * libcudf_staging_routed is 1 while the router stayed libcudf's pinned
 * resource through every call on the context, so libcudf's staging came from
 * the allocator; 0 once the application set libcudf's pinned resource while
 * one was in flight, against the staging contract.
 * Without a host_allocator every field is 0. It never fails a call. */
typedef struct {
    uint32_t struct_size;
    uint64_t used_bytes;
    uint64_t peak_bytes;
    uint32_t libcudf_staging_routed;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cudf_host_memory_info;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_reference_kind kind;
    uint32_t flags;
    uint64_t id;
    uint64_t auxiliary;
    uint64_t reserved[2];
} cugeo_geometry_cudf_program_reference;

typedef struct {
    uint32_t struct_size;
    uint32_t field_id;
    cugeo_geometry_cudf_logical_type logical_type;
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    uint32_t nullable;
    cugeo_geometry_cudf_layout layout;
    cugeo_geometry_cudf_bytes name;
    cugeo_geometry_cudf_digest256 type_digest;
    cugeo_geometry_cudf_geometry_type geometry_type;
    /* Uniform catalog SRID of a geometry field, 0 without a uniform label.
     * EWKB rows retain their own SRID; this metadata does not relabel them.
     * ISO WKB/GeoArrow publish a nonzero label as extension metadata
     * {"crs":"<srid>","crs_type":"srid"}, else {}. Zero on ordinary
     * fields and with CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS; negative is CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH. */
    int32_t srid;
    /* Where the published SRID comes from. CUGEO_GEOMETRY_CUDF_SRID_DECLARED: srid.
     * CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS, on a GEOMETRY_WKB, GEOMETRY_GEOARROW or
     * GEOMETRY_GEOARROW_OR_WKB field only: the one SRID the field's
     * geometry carries at execution (0 for a geometry with no row), which
     * a published result and its Arrow metadata report as if declared.
     * Any other value, or FROM_ROWS on another layout, is
     * CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH. */
    cugeo_geometry_cudf_srid_source srid_source;
    uint32_t reserved0;
    uint64_t reserved[3];
} cugeo_geometry_cudf_program_field;

typedef struct {
    uint32_t struct_size;
    /* kind/tag select the CUGEO_GEOMETRY_CUDF_RECORD_* payload. arguments are logical
     * integers, not a packed host byte stream. Unused arguments and spans
     * are zero/empty. The capability record stores domain, ordering, row
     * identity, null extension, null contract, synchronization, resource
     * contract, then input_count << 32 | output_count. Resource bytes at
     * shifts 0, 8 and 16 name device, pinned-host and output ownership.
     * READ_BINDING stores shape, field count and four little-endian u64
     * words of the source-contract digest; text0 is input ID, text1 the
     * source row-domain name. READ_FIELD stores ordinal, source field ID,
     * output field ID, four little-endian source-type digest words, then a
     * cugeo_geometry_cudf_read_decode_fact; its geometry_family_mask is the planned decode
     * (CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION). POINT_XY permits specialization only through an
     * exact decoded-sidecar binding. The source adapter must check each
     * chunk's original records are XY Points (NULL allowed) before projection.
     * Native binding checks the sidecar's post-projection family and axes.
     * Raw/program-decoded routes supply no checked fact. This is physical
     * evidence, not a canonical type fact.
     * Source types precede field-ID remapping; boundary types follow it.
     * READ_BINDING and READ_FIELD use tag 1; READ_BINDING arguments[6..7]
     * are zero.
     *
     * The spatial:transform SCALAR_CALL uses detail geometry_target_literal,
     * two ordered occurrence references (Geometry, Int32 literal or NULL),
     * one Geometry output and CANONICAL_STRICT NULL behavior. The target is
     * the literal's signed int4 payload, without SRID normalization or
     * catalog lookup. The output preserves geometry facts except for CRS.
     * Coordinate transformation availability does not affect structural
     * admission.
     *
     * Other record payloads (arguments listed from index 0):
     * DOMAIN, tag CUGEO_GEOMETRY_CUDF_DOMAIN_*: SCALAR has no arguments; ROWS holds a
     * relation ID; JOIN_PAIRS holds join, left relation, right relation;
     * PAIR holds left/right relation IDs and left/right presence Booleans
     * (an absent ID is 0), followed by its PAIR_POLICY record.
     * PAIR_POLICY, tag CUGEO_GEOMETRY_CUDF_PAIR_*: arguments are broadcast side and policy
     * version. Broadcasts require LEFT/RIGHT side, version 0; EXTERNAL uses
     * side/version 0 and text0 pairing name; DECLARATIVE uses side 0,
     * nonzero version and text0 policy name; other policies use 0/0.
     * ROW_IDENTITY, tag CUGEO_GEOMETRY_CUDF_ROW_*: UNIT and SOURCE hold an occurrence
     * relation ID; SOURCE also has input ID/domain name in text0/text1.
     * PRESERVE and SCALARIZE hold the input relation ID. JOIN holds left/
     * right relation IDs and a null-extended Boolean. GROUP holds input
     * relation ID and key count, followed by that many ROW_IDENTITY_KEY
     * records (tag 1, arguments ordinal and key occurrence ID).
     * ROW_INDEX, tag CUGEO_GEOMETRY_CUDF_INDEX_ROLE_*: index type, inclusive maximum,
     * missing sentinel, sentinel-present Boolean, checked-conversion Boolean.
     * Maximum and sentinel must fit the nonnegative range of the index type;
     * a present sentinel exceeds the maximum, an absent sentinel is 0.
     *
     * CAPABILITY, tag CUGEO_GEOMETRY_CUDF_OP_*: uses the argument mapping above; null
     * extension is 0 except for JOIN row behavior. VALUE_INPUT/OUTPUT,
     * tag 2: ordinal, logical type, nullable Boolean, residency, layout,
     * decimal precision/scale as u32 values, then time_unit in low 32 bits
     * and timestamp_adjusted_to_utc in high 32 bits. text0 is the value-type
     * digest as 64 lowercase hexadecimal bytes. Operation semantics start
     * with CAPABILITY, then ordered inputs, ordered outputs and the tail.
     *
     * RELATIONAL_JOIN, tag CUGEO_GEOMETRY_CUDF_JOIN_*: null extension (RIGHT for LEFT
     * join, LEFT for RIGHT join, BOTH for FULL, NONE otherwise).
     * KNN_JOIN, tag CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR: k in [1, INT32_MAX], INNER,
     * NONE null extension, stable-target-row-ties 1, keeps-duplicates 1,
     * selection CUGEO_GEOMETRY_CUDF_KNN_*, has-cutoff Boolean, cutoff binary64 bits.
     * FIXED_K requires the last three arguments zero. ALL_MINIMUM requires
     * k=0, SKIPS_NULL_EMPTY, and a positive finite cutoff when has-cutoff=1;
     * otherwise cutoff bits are zero. Exact native minima and inclusive cutoff
     * apply; demanded unresolved distance is a missing capability.
     * COUNT, tag 1: aggregate ordinal, CUGEO_GEOMETRY_CUDF_COUNT_ROWS/VALID, lowering,
     * result-nullable 0, CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP. COUNT_VALID
     * uses DIRECT lowering. Aggregate tails contain one record per aggregate
     * in output order; grouping keys come first among inputs and outputs.
     * AVERAGE, tag 1: ordinal, argument/result logical types, rounding,
     * overflow, ignores-NULLs 1, result-nullable 1, 0. text0/text1 are the
     * argument/result type digests as 64 lowercase hexadecimal bytes.
     * AGGREGATE_VALUE, tag CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM/MIN/MAX: ordinal, argument/
     * result types, overflow policy (ERROR_BEFORE_I64_WRAP for SUM, 0 for
     * MIN/MAX), ignores-NULLs 1, result-nullable 1, 0, 0; text0/text1 are
     * argument/result type digests in the same hexadecimal form.
     * COLLECT_GEOMETRY, tag 1: ordinal, GEOMETRY argument/result types,
     * ignores-NULLs 1, keeps-duplicates 1, keeps-input-geometries 1,
     * result-nullable 1, 0; text0/text1 are argument/result type digests.
     * UNION_GEOMETRY, tag 1: ordinal, GEOMETRY argument/result types,
     * ignores-NULLs 1, result-nullable 1, then 0, 0, 0; text0/text1 are
     * argument/result type digests. ST_Union(geometry): typed EMPTY
     * for all-EMPTY members, a lone polygon unchanged, else the union.
     * WINDOW_FUNCTION payloads are specified at CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION.
     *
     * REQUIREMENT, tag CUGEO_GEOMETRY_CUDF_REQUIREMENT_*: requirement ID, optional side,
     * 0, guard, error phase, dependency count,
     * occurrence-present Boolean, occurrence ID (0 if absent). Side is
     * LEFT/RIGHT only for LENGTH_ONE, 0 otherwise. text0 is the property for
     * INTERPRETATION only; text1 is the registered semantic profile SHA-256
     * identity as 64 lowercase hexadecimal bytes. Missing, unknown or mismatched
     * profile identities are rejected before admission. Each requirement
     * tail is REQUIREMENT, SUBJECT operand, DOMAIN (and PAIR_POLICY for
     * PAIR), ordered guard operands, then dependency-count dependencies.
     * REQUIREMENT_OPERAND, tag SUBJECT: subject kind (1 field, 2 expression,
     * 3 relation, 4 pairing) and ID; pairing uses ID 0 and text0 name.
     * With an occurrence, SUBJECT is that expression. Without one, it is
     * a relation: the join ID for JOIN_PAIRS or the present left relation
     * ID for PAIR.
     * GUARD_OPERAND: ordinal, expression occurrence ID; ALWAYS has none,
     * OPERANDS_NON_NULL has at least one. Dependency tags CUGEO_GEOMETRY_CUDF_DEPENDENCY_*:
     * ordinal and field ID for FIELD/INTERPRETATION, ordinal alone otherwise;
     * text0 is the interpretation property or INPUT/PAIRING/PARAMETER name
     * or HOST token; FIELD has empty text0. Dependency order follows the
     * requirement's dependency records, with consecutive ordinals from 0.
     *
     * RESULT, tag CONTRACT: shape, restoration-present Boolean; text0/text1
     * are nonempty multiplicity/order contract strings. If restoration is
     * present, the next RESULT has tag RESTORATION, no arguments, text0 the
     * restoration contract. An evaluated result then has DOMAIN (plus
     * PAIR_POLICY for PAIR), followed by NULL_CONVERSION with no arguments,
     * tag PRESERVE or FALSE. PRESERVE keeps the input value contract; FALSE
     * requires Boolean input and nonnullable Boolean output with unchanged
     * residency/layout. SCALAR results require a SCALAR domain; VECTOR
     * results require a non-SCALAR domain. A relation result has no
     * evaluation-domain tail.
     * Boundary semantics are DOMAIN, then ROW_IDENTITY and its GROUP keys
     * for relation rows, or left/right ROW_INDEX records for join pairs.
     * Scalar boundaries contain the evaluation domain and any pair policy.
     * Unlisted argument slots and text spans are zero/empty throughout.
     *
     * The Read source-contract SHA-256 frames the NUL-terminated ASCII domain
     * spatial-execution/read-source-contract, shape as u64, input-ID byte
     * length and bytes, then domain-name byte length and bytes. Integers are
     * little-endian; the occurrence-specific relation ID is excluded. Reads
     * of one input agree on shape/domain/contract and shared source types;
     * each Read maps distinct source and output field IDs. */
    cugeo_geometry_cudf_record_kind kind;
    uint32_t tag;
    uint32_t flags;
    uint32_t reserved0;
    uint64_t arguments[CUGEO_GEOMETRY_CUDF_SEMANTIC_ARGUMENTS];
    cugeo_geometry_cudf_bytes text0;
    cugeo_geometry_cudf_bytes text1;
    /* VALUE_INPUT/OUTPUT: exact canonical geometry type facts, checked
     * against text0's type digest (READ_FIELD: the family mask alone is the
     * planned decode, CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION). A nonzero family mask declares those
     * facts; geometry_flags bit 0 is may_be_empty, bit 1 unknown CRS, and
     * bits 2..5 are the nonempty axes mask (XY, XYZ, XYM, XYZM in order).
     * Declared axes are allowed source dimensions, not an observation or
     * permission to execute unsupported dimensions. geometry_srid is
     * nonnegative and 0 for unknown/absent CRS. All three are zero for
     * other types or geometry interpretations. */
    cugeo_geometry_cudf_family_mask geometry_family_mask;
    int32_t geometry_srid;
    uint64_t geometry_flags;
    uint64_t reserved[2];
} cugeo_geometry_cudf_semantic_record;

typedef struct {
    uint32_t struct_size;
    uint32_t boundary_id;
    cugeo_geometry_cudf_boundary_domain domain_kind;
    cugeo_geometry_cudf_residency residency;
    cugeo_geometry_cudf_ordering ordering;
    uint64_t domain0;
    uint64_t domain1;
    uint64_t domain2;
    uint64_t field_offset;
    uint64_t field_count;
    uint64_t semantic_offset;
    uint64_t semantic_count;
    cugeo_geometry_cudf_digest256 domain_digest;
    uint64_t reserved[4];
} cugeo_geometry_cudf_program_boundary;

typedef struct {
    uint32_t struct_size;
    uint32_t stage_id;
    uint32_t output_boundary_id;
    uint64_t input_offset;
    uint64_t input_count;
    uint64_t operation_offset;
    uint64_t operation_count;
    cugeo_geometry_cudf_stage_implementation implementation;
    cugeo_geometry_cudf_stage_output_kind output_kind;
    cugeo_geometry_cudf_stage_flags flags;
    /* The stage's slice of cugeo_geometry_cudf_program_desc.demands. */
    uint64_t demand_offset;
    uint64_t demand_count;
} cugeo_geometry_cudf_program_stage;

/* One consumer demand term of a stage (cugeo_geometry_cudf_program_desc.demands).
 * `producer` and `consumer` index cugeo_geometry_cudf_program_desc.operations. The
 * producer belongs to the stage that owns the term; for REDUCE and BOUND it
 * is the stage's relational operation. The consumer belongs to a later stage,
 * reached from the producer's stage along single-consumer, non-materialized
 * stage edges through pass-through stages only: PROJECT for REDUCE; PROJECT,
 * and the AGGREGATE of a REDUCE term the stage also carries, for BOUND;
 * PROJECT and FILTER for VALUE. A VALUE consumer call re-reads the
 * producer's operands (in order, or exchanged for symmetric geometry
 * operands) or reads its output. A term that does not bind so is
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. A term changes no result: it admits a strategy
 * that returns what the stage's default returns to that consumer. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_demand_kind kind;
    uint64_t producer;
    uint64_t consumer;
    uint64_t reserved[2];
} cugeo_geometry_cudf_stage_demand;

typedef struct {
    uint32_t struct_size;
    uint32_t stage_id;
    uint32_t operation_index;
    cugeo_geometry_cudf_operation_kind operation_kind;
    uint32_t flags;
    cugeo_geometry_cudf_semantic_kind semantic_kind;
    cugeo_geometry_cudf_logical_type logical_type;
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    cugeo_geometry_cudf_digest256 type_digest;
    uint32_t nullable;
    uint32_t value_valid;
    uint64_t value_bits;
    /* A present Decimal literal carries its unscaled coefficient in
     * value_bits as a signed 64-bit integer at every decimal_precision; a
     * precision above 18 widens it to Decimal128 exactly. Other literal
     * payloads use semantic_name as their exact byte payload. Text
     * literals require empty semantic_detail. A present GeometryWkt literal
     * is CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, non-null, value_bits == 0, and uses one exact
     * detail token: geometry_wkt_point_xy_srid_0 or
     * geometry_wkt_polygon_xy_srid_0. The WKT must be a finite, nonempty XY
     * POINT/POLYGON of that family; srid_0 denotes canonical absent CRS. The
     * type digest must identify the matching singular-family, nonempty,
     * non-null ValueType. Consumers must use the validated program-execution
     * geometry-literal handoff rather than reinterpret these bytes as a text
     * result column. */
    cugeo_geometry_cudf_bytes semantic_name;
    cugeo_geometry_cudf_bytes semantic_detail;
    cugeo_geometry_cudf_digest256 semantic_digest;
    uint64_t subject_id;
    uint64_t input0;
    uint64_t input1;
    uint64_t input2;
    uint64_t reference_offset;
    uint64_t reference_count;
    uint64_t semantic_offset;
    uint64_t semantic_count;
    uint64_t reserved[4];
} cugeo_geometry_cudf_program_operation;

typedef struct {
    uint32_t struct_size;
    /* contract_digest is exactly the 64 lowercase-hex bytes of
     * CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST and is checked before any record access.
     * Records form an ordered graph:
     * stage_id and output_boundary_id equal the stage array ordinal; each
     * stage owns a nonempty contiguous operation slice and one boundary.
     * Inputs name distinct earlier boundaries. Stage inputs, operations,
     * fields, references and demands have gap-free canonical partitions,
     * demands in stage order like stage inputs. Semantic
     * slices interleave each boundary with its stage's operations in order.
     * The terminal RESULT stage owns the sole terminal Result operation.
     * Counts are bounded by CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS. An array pointer is
     * NULL exactly when its count is zero. Each element has its exact ABI
     * size; all subranges are checked before use.
     *
     * Field names and semantic spans share CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES, not
     * separate budgets. Literal text may use that full budget; Read,
     * parameter and call names use CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES. Boolean bits
     * are 0/1, Int32 bits sign-extend, Int64 and Float64 preserve all bits,
     * and NULL scalar payloads have zero bits and empty spans. Text is UTF-8.
     * Digests are nonzero expected contracts; only a compiled handle grants
     * execution authority. No JSON or serialized C struct is executable input. */
    uint8_t contract_digest[64];
    uint64_t stage_count;
    const cugeo_geometry_cudf_program_stage *stages;
    uint64_t stage_input_count;
    const uint32_t *stage_inputs;
    uint64_t boundary_count;
    const cugeo_geometry_cudf_program_boundary *boundaries;
    uint64_t field_count;
    const cugeo_geometry_cudf_program_field *fields;
    uint64_t operation_count;
    const cugeo_geometry_cudf_program_operation *operations;
    uint64_t reference_count;
    const cugeo_geometry_cudf_program_reference *references;
    uint64_t semantic_count;
    const cugeo_geometry_cudf_semantic_record *semantics;
    uint64_t demand_count;
    const cugeo_geometry_cudf_stage_demand *demands;
    cugeo_geometry_cudf_digest256 canonical_plan_digest;
    cugeo_geometry_cudf_digest256 declaration_digest;
    cugeo_geometry_cudf_digest256 physical_program_seal;
    cugeo_geometry_cudf_digest256 result_contract_digest;
    cugeo_geometry_cudf_digest256 required_backend_digest;
    uint64_t reserved[4];
} cugeo_geometry_cudf_program_desc;

typedef struct {
    uint32_t struct_size;
    uint8_t contract_digest[64];
    uint32_t reserved0;
    uint64_t operation_count;
    uint64_t reference_count;
    cugeo_geometry_cudf_identity program_identity;
    cugeo_geometry_cudf_digest256 physical_program_seal;
    cugeo_geometry_cudf_digest256 result_contract_digest;
    cugeo_geometry_cudf_digest256 bound_backend_digest;
    /* Native SHA-256 of canonical records.
     * Pointers, reserved slots, reconstructible offsets and descriptive
     * plan/declaration/seal/result/semantic/domain digests are excluded.
     * Field/operation type digests, Read source type words, stage flags,
     * demand terms and the required backend digest are included. Compare with the same
     * record format; this digest alone never authorizes execution. */
    cugeo_geometry_cudf_digest256 normalized_record_digest;
    uint64_t reserved[4];
} cugeo_geometry_cudf_program_info;

typedef struct {
    uint32_t struct_size;
    /* Execute supplies exactly four records in INPUT, SPATIAL, RELATIONAL,
     * EXPORT order, each no larger than its context ceiling. Zero is explicit.
     * Imported input residency is already accounted and is not charged again.
     * The result keeps EXPORT as a per-export ceiling: idle results reserve
     * no export bytes and concurrent exports admit their new allocations
     * independently against it and the context's live limits. */
    cugeo_geometry_cudf_memory_domain domain;
    uint32_t reserved0;
    uint64_t bytes;
    uint64_t reserved[3];
} cugeo_geometry_cudf_memory_envelope;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_logical_type logical_type;
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    cugeo_geometry_cudf_digest256 type_digest;
    uint32_t nullable;
    uint32_t valid;
    cugeo_geometry_cudf_bytes name;
    uint64_t value_bits;
    cugeo_geometry_cudf_bytes text;
    uint64_t reserved[4];
} cugeo_geometry_cudf_parameter_value;

/* Optional selection for a paired geometry Read. source and its echoed
 * identities/extent bind the immutable UINT64 Arrow C Device column to the
 * original registered geometry. UINT64_MAX means missing; every other row
 * must be below source_row_count. The paired operation validates positions
 * on device, without narrowing them. source_ordinal selects one decoded XY
 * Point/polygonal field. The Read exposes row_count ordered occurrences under
 * the fresh selected row domain; it does not materialize selected geometry.
 * schema/array and their CUDA readiness event remain live and unchanged until
 * storage_owner's final release. The execution retains source and storage_owner
 * through retirement, including failure/quarantine. Whole paired Intersects
 * and Distance support selection. An unsupported shape or source layout
 * reports CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. A bad source_ordinal reports
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, an inconsistent source identity or domain
 * CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, and an invalid selected domain CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY.
 * An array length different from row_count reports CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH.
 * row_count above INT32_MAX or the context maximum reports
 * CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED. A nonmissing position outside the source row extent
 * reports CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH. */
typedef struct {
    uint32_t struct_size;
    uint32_t reserved0;
    cugeo_geometry_cudf_table *source;
    uint64_t source_ordinal;
    uint64_t source_row_count;
    cugeo_geometry_cudf_identity source_version;
    cugeo_geometry_cudf_identity source_owner;
    cugeo_geometry_cudf_identity source_row_domain_version;
    cugeo_geometry_cudf_identity source_row_domain_owner;
    uint64_t row_count;
    cugeo_geometry_cudf_identity row_domain_version;
    cugeo_geometry_cudf_identity row_domain_owner;
    const void *schema;
    const void *array;
    cugeo_geometry_cudf_external_owner *storage_owner;
    uint64_t reserved[4];
} cugeo_geometry_cudf_geometry_occurrences;

/* The table one Read of the program reads. read_id is that Read's relation
 * ID (the subject_id of its CUGEO_GEOMETRY_CUDF_OP_READ operation), unique among the
 * descriptor's inputs; input_id is the source the Read's binding record
 * names, and the table's own input ID. Each Read takes its own input: two
 * Reads of one source are two inputs with one input_id, which may name one
 * table, and each binds only the fields its Read declares. Every input
 * naming a partitioned or streamed table reads each partition or chunk,
 * respectively, under that Read's own field and source requirements. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes input_id;
    uint64_t read_id;
    cugeo_geometry_cudf_table *table;
    cugeo_geometry_cudf_identity table_version;
    cugeo_geometry_cudf_identity table_owner;
    uint64_t reserved[4];
    const cugeo_geometry_cudf_geometry_occurrences *geometry_occurrences;
} cugeo_geometry_cudf_execution_input;


typedef struct {
    uint32_t struct_size;
    uint64_t input_count;
    const cugeo_geometry_cudf_execution_input *inputs;
    uint64_t envelope_count;
    const cugeo_geometry_cudf_memory_envelope *envelopes;
    uint64_t parameter_count;
    const cugeo_geometry_cudf_parameter_value *parameters;
    cugeo_geometry_cudf_identity expected_program_identity;
    cugeo_geometry_cudf_identity result_version;
    cugeo_geometry_cudf_identity result_owner;
    cugeo_geometry_cudf_identity result_row_domain_version;
    cugeo_geometry_cudf_identity result_row_domain_owner;
    cugeo_geometry_cudf_result_contract_identity result_contract;
    uint64_t reserved[4];
} cugeo_geometry_cudf_execute_desc;

typedef uint32_t cugeo_geometry_cudf_diagnostic_reason;
enum {
    CUGEO_GEOMETRY_CUDF_REASON_NONE = 0,
    CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL = 1,
    CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED = 2
};

/* reason is NONE except in two cases:
 * - NOT_EXECUTABLE with OBSERVED_FAMILY_REFUSAL: a later SPATIAL_JOIN
 *   operand chunk contradicts the chosen family, or the observed families
 *   contradict a partitioned SPATIAL_JOIN side (see cugeo_geometry_cudf_execute_streamed).
 *   Only that status/reason pair permits observed-family replanning.
 * - A failure status with INPUT_ROW_REJECTED: an execution raises the
 *   rejection a geometry column of an input table carries (a sidecar's
 *   rejection_status and rejection_message): a Read of that column no LIMIT
 *   decides the row errors of, or a LIMIT that keeps fewer rows than its
 *   count without the rejected rows (backends/cudf/contracts/limit.md).
 *   The status and message are the rejection's, and the failure is the
 *   input's decode, not the program's. It permits no recovery.
 * Unknown or inconsistent pairs permit no recovery. message is display text
 * only. Calls clear reason on success and on every other failure. A
 * diagnostic with a wrong struct_size is left untouched. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_status status;
    cugeo_geometry_cudf_diagnostic_reason reason;
    char message[CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES];
    uint64_t reserved[2];
} cugeo_geometry_cudf_diagnostic;

/* Pull-based producer of one streamed execution input, in the spirit of the
 * Arrow C stream interface. next() runs on the calling thread, inside
 * cugeo_geometry_cudf_execute_streamed, and only after the consumer has retired all device
 * work reading the previous chunk and released every reference to it; the one
 * exception is the call made once the declared total_rows have been received,
 * during which the consumer may keep the last chunk bound for result
 * publication. On success next() either transfers one reference to the next
 * chunk table and sets *first_source_row to that chunk's first dataset row, or
 * sets *chunk to NULL at the end of the stream. A nonzero status aborts execution; the producer
 * may describe it in diagnostic. The one exception, for any producer (whatever reads or builds
 * its chunks), is CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, or CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED (as a WKB decode the
 * cugeo-geometry-cuda child refuses past its capacity returns), with *chunk NULL: the producer must
 * not have advanced, and the consumer may free device memory it holds (spilling its own state
 * to the host) and call next() again for the same chunk, until it can free no more (then the
 * execution fails with that status). A retried chunk whose *first_source_row is not
 * the refused chunk's, or an early end, fails with CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH. The consumer
 * sizes the room it keeps for the next chunk from the device bytes of the chunks returned so
 * far. The producer may call Parquet read, WKB
 * decode, table import/alias-owner and retain/release functions on the same
 * context, but must not execute programs. While the consumer holds the
 * current chunk, the producer may read the next one ahead on a thread of its
 * own bound to the context's input stream
 * (cugeo_geometry_cudf_context_bind_input_stream) and unbound before next()
 * returns it, with Parquet reads that create no spatial geometry (no native
 * geometry column): executions reconcile the spatial child's memory around
 * their own work, so WKB decodes, geometry imports and native geometry reads
 * stay on the calling thread. A chunk read ahead charges the context's input
 * memory beside the current one; the producer frees it when it does not
 * return it. */
typedef cugeo_geometry_cudf_status (*cugeo_geometry_cudf_table_chunk_next_fn)(
    void *state, cugeo_geometry_cudf_table **chunk, uint64_t *first_source_row,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Repositions a REWINDABLE producer at the start of its input: the next
 * next() call yields the chunk that starts at the stream's first_source_row,
 * and the chunks that follow are the same rows, in the same order and with
 * the same chunk boundaries, as the first pass produced. rewind() runs on
 * the calling thread, inside cugeo_geometry_cudf_execute_streamed, only after the consumer
 * has retired all device work reading earlier chunks and released every
 * reference to them. It may be called at any chunk boundary, including after
 * the end of the stream, and any number of times. A nonzero status aborts
 * execution; the producer may describe it in diagnostic. */
typedef cugeo_geometry_cudf_status (*cugeo_geometry_cudf_table_chunk_rewind_fn)(
    void *state, cugeo_geometry_cudf_diagnostic *diagnostic);

/* Whether a chunk stream can be scanned more than once. A FORWARD_ONLY
 * producer supplies no rewind; a REWINDABLE one must. Consumers that need a
 * second pass over a FORWARD_ONLY input choose a single-pass strategy. */
typedef uint32_t cugeo_geometry_cudf_chunk_stream_replay;
enum { CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY = 1, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE = 2 };

/* input_ordinal names a cugeo_geometry_cudf_execute_desc input supplied in chunks. Every
 * input naming that same table belongs to the stream; inputs naming other
 * tables stay resident. The named table is the first chunk and starts at
 * first_source_row. Every
 * chunk binds to the program exactly like a complete input (same input ID,
 * row-domain name, fields and types) under its own identities. Chunks are
 * contiguous (each starts where the previous ended) and together contain
 * exactly total_rows rows. Empty chunks are admitted. The first chunk is
 * the descriptor's table only on the first pass: after rewind() the consumer
 * pulls it again through next(). */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_chunk_stream_replay replay;
    uint32_t reserved0;
    uint64_t input_ordinal;
    uint64_t total_rows;
    uint64_t first_source_row;
    void *state;
    cugeo_geometry_cudf_table_chunk_next_fn next;
    cugeo_geometry_cudf_table_chunk_rewind_fn rewind;
    uint64_t reserved[4];
} cugeo_geometry_cudf_table_chunk_stream;

/* A resident execution input supplied in partitions: an input too large to
 * hold whole on the device, read by its consumer one partition at a time and
 * as many times as it needs. input_ordinal names the cugeo_geometry_cudf_execute_desc input
 * supplied in partitions; that input's descriptor table has no rows and
 * binds the program like any complete input (the schema every partition
 * repeats). Every partition comes from next() (same callback contract as a
 * chunk stream's next(), including the CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED /
 * CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED retry) and binds like a complete input under its own
 * identities. Partitions are contiguous row ranges starting at dataset row 0
 * that together hold exactly total_rows rows; empty partitions are admitted.
 * A consumer holds at most one partition: next() runs only after it retired
 * all device work reading the previous partition and released every
 * reference to it. rewind() (same contract as a chunk stream's rewind())
 * starts the next scan at partition 0; every scan repeats the first scan's
 * rows, order and partition boundaries. The result is identical to
 * cugeo_geometry_cudf_execute with the input supplied whole. */
typedef struct {
    uint32_t struct_size;
    uint64_t input_ordinal;
    uint64_t total_rows;
    void *state;
    cugeo_geometry_cudf_table_chunk_next_fn next;
    cugeo_geometry_cudf_table_chunk_rewind_fn rewind;
    uint64_t reserved[4];
} cugeo_geometry_cudf_table_partition_stream;

typedef struct {
    uint32_t struct_size;
    int32_t device_ordinal;
    /* cugeo_geometry_cudf_table_import and cugeo_geometry_cudf_table_import_provider_spatial: READY
     * requires zero producer_handle/producer_identity and already-ready data;
     * CUDA_STREAM requires both nonzero and bridges an explicit stream in
     * this context to the execution stream by a private event; the legacy
     * default stream, 0 or CU_STREAM_LEGACY, is CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH.
     * CUDA_EVENT returns CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH because event origin is not
     * proven. Arrow batch imports instead accept READY or CUDA_EVENT and
     * reject CUDA_STREAM; see cugeo_geometry_cudf_arrow_import_desc.batch_access. Output
     * column views report CUDA_STREAM with the context's execution stream. */
    cugeo_geometry_cudf_producer_kind producer_kind;
    uintptr_t cuda_context;
    uintptr_t producer_handle;
    cugeo_geometry_cudf_identity context_identity;
    cugeo_geometry_cudf_identity producer_identity;
    uint64_t reserved[4];
} cugeo_geometry_cudf_cuda_access;

typedef struct {
    uint32_t struct_size;
    /* ALL_VALID: NULL data, zero byte_length and bit_offset; required for
     * nonnullable columns and permitted for nullable ones. BYTE_PER_ROW:
     * exactly row_count bytes, each 0 or 1, bit_offset 0. BITMASK_LSB0:
     * accessible bytes cover bit_offset + row_count, checked for overflow.
     * Import owns any padding or conversion needed by libcudf; a caller's
     * null count is never authoritative. */
    cugeo_geometry_cudf_validity_encoding encoding;
    uint32_t reserved0;
    const void *data;
    uint64_t byte_length;
    uint64_t bit_offset;
    uint64_t reserved[4];
} cugeo_geometry_cudf_validity_desc;

typedef struct {
    uint32_t struct_size;
    uint32_t field_id;
    cugeo_geometry_cudf_logical_type logical_type;
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    cugeo_geometry_cudf_digest256 type_digest;
    uint32_t nullable;
    cugeo_geometry_cudf_residency residency;
    cugeo_geometry_cudf_layout layout;
    /* The byte width of each text_offsets value: 4 (Int32) or 8 (Int64) for
     * Text, Numeric and Binary, 0 for every fixed-width column; any other
     * value fails with CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH. text_offsets is aligned to it. */
    uint32_t text_offset_width;
    cugeo_geometry_cudf_bytes field_name;
    uint64_t row_count;
    const void *values;
    uint64_t values_bytes;
    /* CUGEO_GEOMETRY_CUDF_TYPE_TEXT alone uses canonical PostgreSQL text storage:
     * offsets[row_count + 1] of text_offset_width bytes each plus UTF-8
     * chars, text_offsets_bytes being (row_count + 1) * text_offset_width.
     * With Int32 offsets text_chars_bytes is at most 2^31 - 1, else the
     * column fails with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED. Offsets are nonnegative and
     * monotonic, may start nonzero for a sliced view, do not exceed
     * text_chars_bytes, and delimit complete UTF-8 strings.
     * NULL rows have an empty byte range. Equality/order are binary bytewise;
     * no locale or nondeterministic collation semantics are implied. Fixed-
     * width columns leave all text members null/zero; text leaves values
     * null/zero. CUDA-resident text borrows both offsets and chars under the
     * same storage owner and CUDA access claim as fixed-width values. */
    const void *text_offsets;
    uint64_t text_offsets_bytes;
    const uint8_t *text_chars;
    uint64_t text_chars_bytes;
    cugeo_geometry_cudf_validity_desc validity;
    cugeo_geometry_cudf_identity column_version;
    cugeo_geometry_cudf_identity column_owner;
    cugeo_geometry_cudf_external_owner *storage_owner;
    const cugeo_geometry_cudf_cuda_access *cuda;
    uint64_t reserved[4];
} cugeo_geometry_cudf_column_desc;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes input_id;
    cugeo_geometry_cudf_bytes row_domain_name;
    uint64_t row_count;
    uint64_t column_count;
    const cugeo_geometry_cudf_column_desc *columns;
    cugeo_geometry_cudf_identity table_version;
    cugeo_geometry_cudf_identity table_owner;
    cugeo_geometry_cudf_identity row_domain_version;
    cugeo_geometry_cudf_identity row_domain_owner;
    uint64_t reserved[4];
} cugeo_geometry_cudf_table_desc;

/* Opening a source reads only Parquet footer/schema metadata. The context is
 * retained by the source and supplies the CUDA stream/resource for later reads. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes path;
    uint64_t reserved[4];
} cugeo_geometry_cudf_parquet_source_desc;

/* A strict plan-derived projection. Names and labels are copied during the
 * call. Missing projected columns are errors. */
typedef struct {
    uint32_t struct_size;
    uint64_t column_count;
    const cugeo_geometry_cudf_bytes *columns;
    cugeo_geometry_cudf_bytes input_id;
    cugeo_geometry_cudf_bytes row_domain_name;
    uint64_t reserved[4];
} cugeo_geometry_cudf_parquet_projection;

/* Row selection pushed into a projected Parquet read: an optional exact row
 * predicate (kind) and an optional conservative row-group prune (prune). At
 * least one must be present. All bytes are copied during the call.
 *
 * CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL is SQL `column = literal` over one
 * projected, source-typed TEXT column with byte-wise UTF-8 comparison (the
 * planner's text_binary equality): NULL and unequal rows are excluded, exactly
 * as a SQL TRUE filter. CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL is SQL
 * `column = literal` over one projected column of any signed or unsigned
 * integer source type (CUGEO_GEOMETRY_CUDF_SOURCE_INT8 to CUGEO_GEOMETRY_CUDF_SOURCE_UINT64). The
 * literal's value is integer_literal when integer_literal_unsigned is 0, and
 * integer_literal's 64 bits read as uint64_t when it is 1, so it names any
 * INT64 or UINT64 value. Key and literal compare by value, across signedness
 * and without wraparound: NULL and unequal rows are excluded, and a literal
 * outside the column type's range (a negative one against an unsigned
 * column, one above INT64_MAX against a signed column) selects no row. Its
 * row groups are first narrowed by libcudf's Parquet row-group filter: a row
 * group whose column-chunk min/max statistics (or bloom filter, where the
 * file has one) exclude the literal is not decoded, and one without them is
 * read. An unsigned column's statistics count only as min_value/max_value
 * under a TYPE_ORDER column order; its deprecated min/max, which legacy
 * writers ordered as signed, are ignored. literal is empty for this kind;
 * integer_literal_unsigned is 0 or 1. integer_literal and
 * integer_literal_unsigned are zero for every other kind, and reserved0 is
 * zero.
 * CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_NONE selects every row.
 *
 * CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX drops whole row groups whose Parquet
 * column-chunk statistics prove that no geometry in prune_column intersects
 * the planar envelope [prune_xmin, prune_xmax] x [prune_ymin, prune_ymax]
 * (finite, min <= max). prune_column names a GeoParquet geometry column of the
 * source; it need not be projected (a native point column, which is nested,
 * cannot be), although a caller normally prunes by the projected column its
 * exact predicate reads. The Rust planner only ever passes such a projected
 * column. The bounds come from the GeoParquet 1.1
 * covering bbox leaves of that column, or from the x/y leaves of the native
 * point encoding. A row group is kept unless all four bounds (minimum of the
 * lower-x and lower-y leaves, maximum of the upper-x and upper-y leaves) are
 * present, finite, non-inverted FLOAT/DOUBLE statistics under a
 * type-defined column order (or, without footer column_orders, the legacy
 * deprecated min/max) disjoint from the envelope. A column whose edges are not
 * the string "planar", or with neither a well-formed covering nor the point
 * encoding, keeps every group; malformed covering or edges metadata disables
 * pruning without failing the open. Pruning is a candidate reduction only: the
 * caller must still evaluate an exact predicate that is false for every
 * geometry whose bounding box is disjoint from the envelope. A pruned row
 * group is never decoded, so a malformed value in it raises no error. */
typedef uint32_t cugeo_geometry_cudf_parquet_row_filter_kind;
enum {
    CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_NONE = 0,
    CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL = 1,
    CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL = 2
};
typedef uint32_t cugeo_geometry_cudf_parquet_row_prune;
enum { CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_NONE = 0, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX = 1 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_parquet_row_filter_kind kind;
    cugeo_geometry_cudf_parquet_row_prune prune;
    cugeo_geometry_cudf_bytes column;
    cugeo_geometry_cudf_bytes literal;
    int64_t integer_literal;
    uint32_t integer_literal_unsigned;
    uint32_t reserved0;
    cugeo_geometry_cudf_bytes prune_column;
    double prune_xmin, prune_ymin, prune_xmax, prune_ymax;
    uint64_t reserved[4];
} cugeo_geometry_cudf_parquet_row_filter;

/* Evidence for one filtered projected read. source_row_count is the complete
 * dataset row count; selected_rows is the returned table's row count.
 * row_groups_pruned counts row groups excluded before any column of theirs
 * was decoded: by the bbox prune, by the integer filter's row-group filter,
 * or all of them for an integer literal outside the column type's range (zero
 * without a bbox prune or an integer filter). Only row groups that survive the
 * prune and contain a selected row are decoded for the projected
 * columns; row_groups_read counts them, except for a complete read (a prune
 * alone that excludes nothing), where it equals row_groups_total and so
 * includes zero-row groups, even those of files not handed to the decoder.
 * files_read counts the dataset files that projected decode was given: only
 * files holding a decoded row group (at least one file, for the schema, when
 * nothing is selected); zero for an empty projection. An integer filter whose
 * projection is its filter column alone returns the filter's own read of that
 * column and decodes nothing more; row_groups_read and files_read still count
 * the row groups holding a selected row and the files holding them. */
typedef struct {
    uint32_t struct_size;
    uint64_t source_row_count;
    uint64_t selected_rows;
    uint64_t row_groups_total;
    uint64_t row_groups_read;
    uint64_t row_groups_pruned;
    uint64_t files_read;
    uint64_t reserved[4];
} cugeo_geometry_cudf_parquet_filtered_read_info;

/* One contiguous source row range [first_row, first_row + row_count) in
 * dataset order: zero-based across files in dataset order, then row groups in
 * file order. A range read returns exactly these rows, in order, under a
 * fresh row-domain identity; row_count is at most the libcudf size_type
 * bound and the context's maximum_rows, while first_row and the dataset row
 * count are 64-bit. cugeo_geometry_cudf_table_select_source_columns reads a range of a
 * source table's rows, from its first row. */
typedef struct {
    uint32_t struct_size;
    uint64_t first_row;
    uint64_t row_count;
    uint64_t reserved[4];
} cugeo_geometry_cudf_parquet_row_range;

/* Evidence for one row-range projected read. source_row_count is the
 * complete dataset row count; first_row/row_count echo the returned table's
 * exact source rows; row_groups_read counts row groups overlapping them.
 * files_read counts the dataset files decoded for them: only files with a row
 * overlapping the range (one file, for the schema, for a zero-row range);
 * zero for an empty projection. Every dataset file is still checked for
 * modification since open. */
typedef struct {
    uint32_t struct_size;
    uint64_t source_row_count;
    uint64_t first_row;
    uint64_t row_count;
    uint64_t row_groups_total;
    uint64_t row_groups_read;
    uint64_t files_read;
    uint64_t reserved[4];
} cugeo_geometry_cudf_parquet_range_read_info;

/* Bounded-scan planning request. Chunks are contiguous row ranges covering
 * the complete dataset in order. maximum_chunk_bytes bounds each chunk's
 * estimated device residency: the projected columns' decoded bytes from the
 * footers (fixed widths, unencoded byte-array sizes or uncompressed page
 * bytes, offsets and validity) plus additional_row_bytes per row for
 * caller-derived state such as decoded geometry. Native GeoParquet sums all
 * nested leaf chunks and estimates overlapping transport, normalization and
 * retained geometry storage, including compressed-page decode costs. These
 * conservative estimates are not an exact peak-memory guarantee.
 * Zero means no byte bound.
 * maximum_chunk_rows bounds rows per chunk; zero means the per-table bound
 * (the smaller of the libcudf size_type bound and the context's
 * maximum_rows), which is also enforced for any larger value. Whole row groups are
 * packed while both bounds hold; a row group exceeding either bound is split
 * into near-equal row ranges. */
typedef struct {
    uint32_t struct_size;
    uint64_t maximum_chunk_bytes;
    uint64_t maximum_chunk_rows;
    uint64_t additional_row_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cudf_parquet_scan_request;

typedef struct {
    uint32_t struct_size;
    uint64_t source_row_count;
    uint64_t row_groups_total;
    uint64_t estimated_bytes;
    uint64_t chunk_count;
    uint64_t maximum_chunk_rows;
    uint64_t maximum_chunk_estimated_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cudf_parquet_scan_plan_info;

/* geoparquet_metadata is the first dataset file's GeoParquet `geo` value;
 * cugeo_geometry_cudf_parquet_source_get_metadata returns every file's key-value metadata
 * under its source_index. file_count counts the dataset files, in path order
 * (cugeo_geometry_cudf_parquet_source_get_file_stamp). */
typedef struct {
    uint32_t struct_size;
    uint64_t row_count;
    uint64_t column_count;
    uint64_t metadata_count;
    uint64_t file_count;
    cugeo_geometry_cudf_bytes path;
    cugeo_geometry_cudf_bytes geoparquet_metadata;
    uint64_t reserved[4];
} cugeo_geometry_cudf_parquet_source_info;

/* The change detectors of one opened dataset file, from stat(2) when its
 * source was opened: the file's device and inode, its size in bytes, and its
 * modification and status-change times in nanoseconds since the Unix epoch.
 * Every read of the source, and every check and execution of a prepared
 * geometry object that retains it (cugeo_geometry_cudf_prepared_geometry_check_source),
 * stats each dataset file again and fails with CUGEO_GEOMETRY_CUDF_IO_ERROR when any field
 * differs. They detect a replaced, truncated, rewritten or touched file under
 * POSIX filesystem semantics; they do not prove the contents unchanged: a
 * write that restores size, mtime and ctime (or a filesystem that does not
 * maintain them) goes undetected. */
typedef struct {
    uint32_t struct_size;
    uint64_t device;
    uint64_t inode;
    uint64_t size_bytes;
    int64_t modified_ns;
    int64_t changed_ns;
    uint64_t reserved[4];
} cugeo_geometry_cudf_file_stamp;

/* A prepared geometry object: one decoded geometry column that a caller
 * holds across executions on one context, and the region index the context
 * prepares over it on first use and retains for it. The object retains its
 * context, its geometry and its optional source.
 *
 * Binding. A geometry sidecar of cugeo_geometry_cudf_table_import_provider_spatial binds
 * the object when it names the object's geometry (provider_object) with
 * geometry_version and geometry_owner equal to the object's geometry_version
 * and identity (cugeo_geometry_cudf_prepared_geometry_info) and row_count equal to its
 * row_count; the import then states that table row i is geometry row i. The
 * caller keeps that alignment, for an object with a source by importing a
 * complete read of that source, in dataset order. A sidecar that names the
 * geometry under other identities binds the geometry alone.
 *
 * Executions. An execution that reads a bound geometry checks the object's
 * source first, as cugeo_geometry_cudf_prepared_geometry_check_source does, and fails with
 * its CUGEO_GEOMETRY_CUDF_IO_ERROR. A join's region index over a frame dense over the bound
 * geometry (frame row i reads geometry row i, every row, no group keys) is
 * the object's retained index, prepared and retained by the first execution
 * that needs it. A frame that selects, reorders or repeats geometry rows, or
 * one with group keys, prepares its own index for that execution, as for an
 * unbound geometry; results are the same either way.
 *
 * Memory. The geometry and the retained index are device bytes of the
 * context: counted once by cugeo_geometry_cudf_context_get_device_memory and against its
 * device_memory_limit_bytes, with no limit of their own. The geometry lives
 * until the object's last release. The retained index lives until that
 * release or cugeo_geometry_cudf_prepared_geometry_evict_index, and an execution using it
 * holds it until the execution ends; an evicted index is prepared again by
 * the next execution that needs it. Objects, their checks and executions may
 * run on different threads; releasing the context does not release an
 * object, which keeps the context alive.
 *
 * geometry is a cugeo_geometry_cuda_geometry* of this context's CugeoGeometryCuda child (from
 * cugeo_geometry_cudf_context_decode_wkb_device or cugeo_geometry_cudf_context_import_geoarrow_device);
 * the object takes its own reference. source, when not null, is a Parquet
 * source of this context from whose complete read, in dataset order, the
 * caller decoded the geometry, field_name naming that source column; its
 * row_count equals the geometry's rows. Without a source field_name is
 * empty. */
typedef struct {
    uint32_t struct_size;
    void *geometry;
    cugeo_geometry_cudf_parquet_source *source;
    cugeo_geometry_cudf_bytes field_name;
    uint64_t reserved[4];
} cugeo_geometry_cudf_prepared_geometry_desc;

/* identity is minted when the object is created and differs from every other
 * identity of the process; geometry_version is the geometry's identity
 * (cugeo_geometry_cuda_geometry_identity hi and lo). geometry_device_bytes is the
 * geometry's owned device footprint and index_device_bytes the retained
 * index's at the time of the call, including the candidate overlays
 * region-pair cursors stored on it (0 without one); index_leases counts the
 * leases held on the retained index now, each by a stage of a running
 * execution. index_preparations counts the indexes prepared and retained for
 * the object, index_hits the leases taken on an already retained index
 * instead of preparing one (an execution may take several), and
 * index_evictions the retained indexes cugeo_geometry_cudf_prepared_geometry_evict_index
 * released.
 * file_count is the source's file count, 0 without a source.
 * cugeo_geometry_cudf_prepared_geometry_get_info clears *output on entry, keeping its
 * struct_size, and fills it only on success. When the SDK
 * cannot report the retained index's footprint (cugeo_geometry_cuda_index_get_info fails)
 * it returns that SDK status mapped to its cugeo_geometry_cudf_status class
 * (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE for a device error) and leaves *output cleared. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_identity identity;
    cugeo_geometry_cudf_identity geometry_version;
    uint64_t row_count;
    uint64_t file_count;
    uint64_t geometry_device_bytes;
    uint64_t index_device_bytes;
    uint32_t index_retained;
    uint32_t index_leases;
    uint64_t index_preparations;
    uint64_t index_hits;
    uint64_t index_evictions;
    uint64_t reserved[4];
} cugeo_geometry_cudf_prepared_geometry_info;

typedef uint32_t cugeo_geometry_cudf_geometry_edges;
enum {
    CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_NONE = 0,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR = 1,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_SPHERICAL = 2,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_OTHER = 3
};
typedef uint32_t cugeo_geometry_cudf_geometry_crs_state;
enum {
    CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE = 0,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OMITTED = 1,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL = 2,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT = 3,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER = 4
};
typedef uint32_t cugeo_geometry_cudf_geometry_crs_format;
enum {
    CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_NONE = 0,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON = 1,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_WKT = 2,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_POSTGIS_SRID = 3,
    CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_TEXT = 4
};
typedef struct {
    uint32_t struct_size;
    uint64_t ordinal;
    cugeo_geometry_cudf_source_type source_type;
    cugeo_geometry_cudf_logical_type logical_type;
    uint32_t nullable;
    uint32_t is_geometry;
    /* Declared families (0 means unknown) and axes. For native GeoParquet
     * encodings, an empty geometry_types array leaves axes unknown (0); a
     * native read infers them from physical coordinates and reports them on
     * its source table. WKB with empty geometry_types defaults to XY axes. */
    cugeo_geometry_cudf_family_mask geometry_family_mask;
    cugeo_geometry_cudf_axes geometry_axes;
    int32_t geometry_srid;
    /* Observed evidence for a Binary column, never a declaration: the
     * CUGEO_GEOMETRY_CUDF_FAMILY_* families of the well-formed WKB headers that the
     * TYPE_ORDER min_value/max_value statistics of its row groups admit
     * (union over the covered row groups; 0 when none admits one), and how
     * many row groups those statistics cover (CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_*; a
     * row group whose values are all NULL is covered). A planner may decode
     * by these families; the decode still checks every row, and a row of
     * another family refuses that decode (CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE), as for any
     * undeclared column. */
    cugeo_geometry_cudf_family_mask statistics_family_mask;
    /* Union of allowed axes over the same covered row groups: bits 0..3
     * mean XY, XYZ, XYM, XYZM. This is observed evidence, never a declaration. */
    uint32_t statistics_axes_mask;
    cugeo_geometry_cudf_statistics_coverage statistics_coverage;
    /* Set only for CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL. Precision and scale come from the
     * Parquet logical type. A decimal exposed as CUGEO_GEOMETRY_CUDF_TYPE_INT64 is the exact
     * signed, scaled integer representation and is admitted only when
     * decimal_precision <= 18. */
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    cugeo_geometry_cudf_digest256 type_digest;
    cugeo_geometry_cudf_bytes name;
    cugeo_geometry_cudf_bytes geometry_encoding;
    cugeo_geometry_cudf_bytes geometry_crs;
    /* 1 when CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX can use this geometry column: it has
     * planar edges and a GeoParquet 1.1 covering bbox or the native point
     * encoding. Whether a given row group has usable statistics is decided per
     * read. 0 for every other column. */
    uint32_t bbox_prunable;
    /* For a GeoParquet geometry column, geometry_srid is the captured
     * catalog's stored SRID for a root EPSG or ESRI CRS object id, or 0 for
     * an absent pair or any other CRS. The raw JSON stays in geometry_crs.
     * geometry_edges is the parsed `edges` member: an absent member is
     * planar; a string other than "planar"/"spherical", or a non-string,
     * is OTHER.
     * geometry_crs_state distinguishes an omitted `crs` member (OGC:CRS84 by
     * GeoParquet default), an explicit `null` (unknown CRS), an object (then
     * in geometry_crs) and any other value. geometry_edges and
     * geometry_crs_state also describe other declared geometry sources;
     * geometry_crs_format states how to interpret their declaration. */
    cugeo_geometry_cudf_geometry_edges geometry_edges;
    cugeo_geometry_cudf_geometry_crs_state geometry_crs_state;
    /* The declaration in geometry_crs: a GeoArrow/GeoParquet JSON CRS member,
     * raw source WKT, or an opaque spatial_ref_sys identity. NONE
     * carries no definition; geometry_crs_state still distinguishes absent
     * and unknown. Coordinate values and their stored SRID are unchanged. */
    cugeo_geometry_cudf_geometry_crs_format geometry_crs_format;
    /* 1 for the authoritative primary geometry column; otherwise 0. */
    uint32_t primary_geometry;
    /* 1 when the rows of a registered WKB geometry column whose CRS is
     * unknown (geometry_crs_state NULL) carry their own labels: it is
     * declared EWKB, whose records carry their SRIDs, or registration
     * observed a present record whose EWKB header carries an SRID other
     * than 0. 0 otherwise, including every column a file source describes. */
    uint32_t geometry_record_labels;
} cugeo_geometry_cudf_parquet_column_info;

typedef uint32_t cugeo_geometry_cudf_shapefile_staging;
enum { CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_AUTO = 0, CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_HOST = 1 };
/* ESRI Shapefile source (.shp + .shx + .dbf, optional .cpg). Opening reads
 * the .shp header, the complete .shx index, the .cpg and the .dbf header on
 * the host; no .dbf record and no device memory is touched, so the live
 * (not deleted) row count is known only to reads and decodes, which derive
 * it on the device from the staged deletion flags. The .shp and .dbf stay
 * open and every later read goes through those handles; their device,
 * inode, size and modification time are recorded at open and checked again
 * after each staging, so a component replaced, truncated, extended or
 * rewritten with a new modification time fails with CUGEO_GEOMETRY_CUDF_IO_ERROR. A
 * concurrent in-place writer that keeps the size and modification time is
 * not detected. path names
 * the .shp (extension matched case-insensitively); its siblings share the
 * stem, with the extension spelled in the .shp extension's case, then in the
 * other case. read_chunk_bytes bounds each staged file read (0 selects
 * 64 MiB); every later read streams its file to the device in such chunks.
 * The .dbf is required: a missing sibling or a .dbf whose record count
 * differs from the .shx is CUGEO_GEOMETRY_CUDF_IO_ERROR. A non-dBASE-III table (version
 * byte low bits != 3) is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes path;
    uint64_t read_chunk_bytes;
    /* CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_*: AUTO follows the datasource's device-read
     * preference (KvikIO for local files); HOST reads each chunk into one of
     * two pinned host buffers (pageable when pinned memory is unavailable)
     * and copies it on the context stream, overlapping the next read with the
     * previous transfer. The staged bytes are identical either way. */
    cugeo_geometry_cudf_shapefile_staging staging;
    uint32_t reserved0;
    uint64_t reserved[3];
} cugeo_geometry_cudf_shapefile_source_desc;

/* Text codepage of the .dbf character fields. A .cpg file wins over the
 * header language driver byte (LDID). UTF-8/UTF8/65001, ISO-8859-1/LATIN1/
 * 28591 and CP1252/WINDOWS-1252/1252/ANSI 1252 are supported, case- and
 * space-insensitively; LDID 0x57 is LATIN1 and 0x03 CP1252. LDID 0 with no
 * .cpg is ASCII: a non-ASCII byte in a projected text field is then a data
 * error, never guessed. Any other .cpg or LDID is UNSUPPORTED: opening
 * succeeds, but projecting a character field is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. */
typedef uint32_t cugeo_geometry_cudf_dbf_codepage;
enum {
    CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_ASCII = 1,
    CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8 = 2,
    CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1 = 3,
    CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252 = 4,
    CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UNSUPPORTED = 255
};

typedef struct {
    uint32_t struct_size;
    /* All .shx/.dbf records, deleted ones included. Reads and decodes cover
     * the live records only (deletion flag ' '; '*' is deleted and any other
     * flag byte is CUGEO_GEOMETRY_CUDF_IO_ERROR when a read or decode stages the .dbf). */
    uint64_t record_count;
    /* DBF fields plus the trailing geometry column. */
    uint64_t column_count;
    /* ESRI shape type of the .shp header (0 Null ... 28 MultiPointM). */
    uint32_t shape_type;
    cugeo_geometry_cudf_dbf_codepage codepage;
    uint32_t dbf_version;
    uint32_t dbf_language_driver;
    cugeo_geometry_cudf_bytes path;
    /* Trimmed .cpg text, empty without a .cpg. */
    cugeo_geometry_cudf_bytes codepage_name;
    uint64_t reserved[4];
} cugeo_geometry_cudf_shapefile_source_info;

/* Source geometry decode policy. Zero preserves source/encoded SRID checks.
 * EXPLICIT_SRID labels decoded geometry with the caller's identity.srid,
 * including zero, without changing coordinates or dimensions. Unknown bits
 * return CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO. */
typedef uint32_t cugeo_geometry_cudf_source_geometry_decode_flags;
enum { CUGEO_GEOMETRY_CUDF_SOURCE_GEOMETRY_EXPLICIT_SRID = 1u << 0 };

/* FlatGeobuf source (.fgb, format v3). Opening reads the 12-byte prefix,
 * verifies and parses the header FlatBuffer (every offset, vtable, vector
 * and string bounds-checked) on the host and keeps the file open; no
 * feature and no device memory is touched. The file's device, inode, size
 * and modification time are recorded at open and checked again after every
 * later read, so a replaced, truncated or rewritten file fails with
 * CUGEO_GEOMETRY_CUDF_IO_ERROR. A malformed header, an unknown column type, duplicate
 * column names or a column named "geometry" (ASCII-case-insensitively) is
 * CUGEO_GEOMETRY_CUDF_IO_ERROR at open. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes path;
    uint64_t reserved[4];
} cugeo_geometry_cudf_flatgeobuf_source_desc;

typedef uint32_t cugeo_geometry_cudf_flatgeobuf_flags;
enum {
    CUGEO_GEOMETRY_CUDF_FLATGEOBUF_HAS_Z = 1u << 0,
    CUGEO_GEOMETRY_CUDF_FLATGEOBUF_HAS_M = 1u << 1,
    CUGEO_GEOMETRY_CUDF_FLATGEOBUF_HAS_T = 1u << 2,
    CUGEO_GEOMETRY_CUDF_FLATGEOBUF_HAS_TM = 1u << 3,
    /* The file carries a packed Hilbert R-tree (index_node_size > 0 and a
     * nonzero features_count). */
    CUGEO_GEOMETRY_CUDF_FLATGEOBUF_INDEXED = 1u << 4
};

typedef struct {
    uint32_t struct_size;
    /* The header features_count (0: unknown, counted by a full scan). */
    uint64_t features_count;
    /* Header columns plus the trailing geometry column. */
    uint64_t column_count;
    /* FlatGeobuf GeometryType: 0 Unknown, 1 Point ... 6 MultiPolygon,
     * 7 GeometryCollection, 8..17 curves, surfaces, TIN, Triangle. */
    uint32_t geometry_type;
    uint32_t index_node_size;
    /* 0 without a CRS; a recognized positive EPSG code (org "EPSG" with a
     * positive code, or code_string "EPSG:<code>"); -1 when the numeric
     * identity is unresolved. This differs from the column's display SRID 0. */
    int32_t srid;
    cugeo_geometry_cudf_flatgeobuf_flags flags;
    cugeo_geometry_cudf_bytes path;
    /* Full header WKT when present, otherwise a recognized "EPSG:<code>" or empty. */
    cugeo_geometry_cudf_bytes crs;
    uint64_t reserved[4];
} cugeo_geometry_cudf_flatgeobuf_source_info;

/* Feature selection of cugeo_geometry_cudf_flatgeobuf_source_read (its properties and
 * geometry alike); a null selection is ALL.
 *
 * ALL reads every feature in file order: the features section is walked by
 * its size prefixes, which must tile it exactly (and match a nonzero
 * features_count).
 *
 * BBOX with an indexed file searches the packed Hilbert R-tree on the host,
 * reading only the node ranges of intersecting nodes, and selects, in file
 * order, the features whose index box intersects the closed box
 * [min_x, max_x] x [min_y, max_y] (a NaN box coordinate never excludes).
 * Only the selected features are staged and decoded: a pruned feature is
 * never read, so its corruption goes undetected and its index box is
 * trusted, as in flatgeobuf and GDAL. The selection is a conservative
 * prefilter for a planner that also applies the exact predicate: every
 * feature whose geometry intersects the box is selected when the index is
 * correct. The index offsets must tile the features section: at open, leaf 0
 * must be at offset 0 and the last leaf's feature must end the file; on a
 * read, each selected feature's size prefix must end exactly at the next
 * leaf's offset. Offsets between unselected features are not read. BBOX
 * without an index is a full scan identical to ALL. The box must be finite
 * with min <= max. */
typedef uint32_t cugeo_geometry_cudf_flatgeobuf_selection_kind;
enum { CUGEO_GEOMETRY_CUDF_FLATGEOBUF_SELECT_ALL = 0, CUGEO_GEOMETRY_CUDF_FLATGEOBUF_SELECT_BBOX = 1 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_flatgeobuf_selection_kind kind;
    uint32_t reserved0;
    double min_x, min_y, max_x, max_y;
    uint64_t reserved[2];
} cugeo_geometry_cudf_flatgeobuf_selection;

/* Exact nonempty logical layer: points, lines, multilinestrings,
 * multipolygons or other_relations. Opens a local snapshot, decoding raw/zlib
 * payloads, attributes and topology on the context stream/resource. Malformed
 * data is IO_ERROR; unsupported required features/codecs are NOT_EXECUTABLE. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes path, layer;
    uint64_t reserved[4];
} cugeo_geometry_cudf_osm_pbf_source_desc;
typedef struct {
    uint32_t struct_size;
    uint64_t row_count, column_count, file_bytes;
    uint32_t family_mask, axes;
    /* Borrowed through the source's last release. */
    cugeo_geometry_cudf_bytes path, layer;
    uint64_t reserved[4];
} cugeo_geometry_cudf_osm_pbf_source_info;

/* Read-only ordinary v3 FileGDB directory and nonempty exact logical layer.
 * Opening reads bounded host catalog/schema/index metadata and retains the
 * relevant components; no row/device payload is materialized. Missing or
 * ambiguous layers are INVALID_ARGUMENT, unsupported storage/metadata is
 * NOT_EXECUTABLE, corrupt or changed components are IO_ERROR. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes path;
    cugeo_geometry_cudf_bytes layer;
    uint64_t reserved[4];
} cugeo_geometry_cudf_filegdb_source_desc;

typedef struct {
    uint32_t struct_size;
    uint64_t row_count, column_count;
    /* Sum of live record payload bytes, excluding record-length prefixes. */
    uint64_t record_bytes;
    /* Declared FileGDB family: 0 nonspatial, 1 Point, 2 MultiPoint,
     * 3 Polyline, 4 Polygon; other tags remain identifiable metadata.
     * Lines/polygons may produce their Multi family. axes is an
     * CUGEO_GEOMETRY_CUDF_AXES_* admission set, not an observed per-row dimension. */
    uint32_t geometry_type, axes;
    /* Explicit catalog identifier; 0 when absent. CRS WKT is unchanged. */
    int32_t wkid;
    cugeo_geometry_cudf_identity schema_identity, row_identity, geometry_identity, cache_identity;
    /* Borrowed until the source's last release. */
    cugeo_geometry_cudf_bytes path, layer, crs;
    uint64_t reserved[4];
} cugeo_geometry_cudf_filegdb_source_info;

/* Dense live-row positions [first_row,first_row+row_count), independent of
 * ObjectIDs; row_count=0 selects zero rows. A null selection selects all.
 * Every returned OID retains the original uint32 value, widened to Int64. */
typedef struct {
    uint32_t struct_size;
    uint64_t first_row, row_count;
    uint64_t reserved[4];
} cugeo_geometry_cudf_filegdb_selection;

/* Local uncompressed KML. layer is an exact LIBKML logical layer name;
 * an absent layer selects the sole layer, otherwise INVALID_ARGUMENT.
 * Namespace/schema/layer planning uses bounded host reads. Payload bytes
 * are staged with KvikIO and decoded on the context stream/resource. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes path, layer;
    uint64_t reserved[4];
} cugeo_geometry_cudf_kml_source_desc;

typedef struct {
    uint32_t struct_size;
    uint64_t row_count, column_count, file_bytes;
    cugeo_geometry_cudf_family_mask family_mask;
    cugeo_geometry_cudf_axes axes;
    /* Borrowed until the source's final release. */
    cugeo_geometry_cudf_bytes path, layer;
    uint64_t reserved[4];
} cugeo_geometry_cudf_kml_source_info;

/* Clean caller-quiescent local GeoPackage and a required exact feature layer.
 * Host metadata/page planning does not decode feature payloads. Sidecars and
 * detected file changes are IO_ERROR; no transactional snapshot is promised. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes path, layer;
    uint64_t reserved[4];
} cugeo_geometry_cudf_geopackage_source_desc;

typedef struct {
    uint32_t struct_size;
    uint64_t row_count, column_count;
    /* Sum of reconstructed feature-record payload bytes, excluding SQLite pages and metadata. */
    uint64_t record_bytes;
    cugeo_geometry_cudf_family_mask family_mask;
    cugeo_geometry_cudf_axes axes;
    /* Local header identifier and independently resolved EPSG authority.
     * srid is 0 for undefined or non-EPSG CRS; crs retains the definition. */
    int32_t source_srs_id, srid;
    /* Borrowed until the source's final release. */
    cugeo_geometry_cudf_bytes path, layer, crs;
    uint64_t reserved[4];
} cugeo_geometry_cudf_geopackage_source_info;

/* CSV source: one delimited text file with a header row, read by libcudf's
 * CSV reader (quoted fields may contain delimiters and line breaks; a doubled
 * quote is a literal quote). The caller declares the geometry mapping; no
 * column role is inferred.
 *
 *   POINT_XY  x_column, y_column (and z_column when nonempty) hold decimal
 *             text; each row is a Point, NULL when any of its ordinates is
 *             NULL. Ordinates are converted by cugeo-geometry-cuda's exactly
 *             rounded binary64 parser (cugeo_geometry_cuda_decimal_parse_binary64_device),
 *             not by libcudf's float parser, which is not correctly rounded.
 *   WKT       geometry_column holds WKT/EWKT, decoded zero-copy from the
 *             libcudf strings column by cugeo_geometry_cuda_geometry_decode_wkt_device.
 *   HEX_WKB   geometry_column holds hexadecimal WKB/EWKB, decoded zero-copy
 *             by cugeo_geometry_cuda_geometry_decode_wkb_device with CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX.
 *   NONE      no geometry column.
 *
 * srid is the declared SRID of the geometry; an EWKT/EWKB row whose SRID
 * contradicts a nonzero declaration is CUGEO_GEOMETRY_CUDF_SRID_MISMATCH. Without an
 * explicit label override, final typed row evidence of an encoded SRID an
 * undeclared uniform SRID-0 decode cannot retain selects
 * CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE (SQLSTATE 0A000).
 * geometry_name names the exposed geometry column (empty: "geometry"); it
 * must not equal a CSV column name.
 * delimiter and quote default (0) to ',' and '"'; each is a tab or a
 * printable non-space ASCII byte, and they differ. */
typedef uint32_t cugeo_geometry_cudf_csv_geometry_mode;
enum {
    CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE = 0,
    CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY = 1,
    CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT = 2,
    CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB = 3
};
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes path;
    cugeo_geometry_cudf_csv_geometry_mode geometry_mode;
    int32_t srid;
    cugeo_geometry_cudf_bytes geometry_column;
    cugeo_geometry_cudf_bytes x_column;
    cugeo_geometry_cudf_bytes y_column;
    cugeo_geometry_cudf_bytes z_column;
    cugeo_geometry_cudf_bytes geometry_name;
    uint8_t delimiter;
    uint8_t quote;
    uint16_t reserved0;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cudf_csv_source_desc;

typedef struct {
    uint32_t struct_size;
    uint64_t row_count;
    /* CSV columns in file order, then the geometry column unless NONE. */
    uint64_t column_count;
    cugeo_geometry_cudf_csv_geometry_mode geometry_mode;
    int32_t srid;
    cugeo_geometry_cudf_bytes path;
    uint64_t file_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cudf_csv_source_info;

/* Which cugeo-geometry-cuda status vocabulary cugeo_geometry_cudf_csv_geometry_report uses. */
typedef uint32_t cugeo_geometry_cudf_csv_status_domain;
enum {
    CUGEO_GEOMETRY_CUDF_CSV_STATUS_NONE = 0,
    CUGEO_GEOMETRY_CUDF_CSV_STATUS_DECIMAL = 1, /* CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_* (POINT_XY ordinates) */
    CUGEO_GEOMETRY_CUDF_CSV_STATUS_WKT = 2,     /* CUGEO_GEOMETRY_CUDA_WKT_ROW_* */
    CUGEO_GEOMETRY_CUDF_CSV_STATUS_WKB = 3      /* CUGEO_GEOMETRY_CUDA_WKB_ROW_* (hex WKB) */
};
/* Host summary of cugeo_geometry_cudf_csv_source_decode_geometry, cleared on entry.
 * row_statuses_final is 1 when every row was validated (on success and on a
 * row rejection); failed_rows counts rejected rows and first_failure_row /
 * first_failure_status name the lowest one (0 when none), in status_domain's
 * vocabulary. For POINT_XY, first_failure_column is the ordinate column of
 * that row (0 x, 1 y, 2 z) and failed_rows counts rows with any rejected
 * ordinate. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_csv_status_domain status_domain;
    uint32_t row_statuses_final;
    uint64_t failed_rows, first_failure_row;
    uint32_t first_failure_status, first_failure_column;
    uint64_t reserved[2];
} cugeo_geometry_cudf_csv_geometry_report;

/* GeoJSON source: one local file holding an RFC 7946 FeatureCollection, or a
 * GeoJSON text sequence of Feature objects (RFC 8142 RS-separated or
 * newline-delimited). Opening reads the whole file to the device in bounded
 * chunks and keeps it resident for the source's lifetime (with the framed
 * spans and the decoded properties table), frames and validates it with
 * cugeo_geometry_cuda_geojson_frame_device on the context's CugeoGeometryCuda child context (a
 * defect is CUGEO_GEOMETRY_CUDF_IO_ERROR naming the byte and Feature; a legacy "crs" other
 * than OGC CRS84 is CUGEO_GEOMETRY_CUDF_SRID_MISMATCH), and reads the Features' "id" and
 * "properties" into libcudf columns with the libcudf JSON reader over
 * device-built JSON lines. No row is materialized on the host. */
typedef uint32_t cugeo_geometry_cudf_geojson_format;
enum { CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION = 1, CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE = 2 };
typedef uint32_t cugeo_geometry_cudf_geojson_staging;
enum { CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_AUTO = 0, CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_HOST = 1 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes path;
    /* CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION or CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE */
    cugeo_geometry_cudf_geojson_format format;
    /* CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_*: AUTO follows the datasource's device-read
     * preference (KvikIO for local files); HOST reads each chunk into
     * pageable host memory and copies it on the context stream (slower; its
     * copies are visible to compute-sanitizer initcheck, KvikIO's batched
     * copies are not). */
    cugeo_geometry_cudf_geojson_staging staging;
    uint64_t reserved[4];
} cugeo_geometry_cudf_geojson_source_desc;

/* cugeo_geometry_cudf_geojson_source_info.document_flags (the SDK's document flags) */
typedef uint32_t cugeo_geometry_cudf_geojson_document_flags;
enum { CUGEO_GEOMETRY_CUDF_GEOJSON_DOCUMENT_BOM = 1u << 0, CUGEO_GEOMETRY_CUDF_GEOJSON_DOCUMENT_CRS84 = 1u << 1 };
typedef struct {
    uint32_t struct_size;
    uint64_t feature_count;
    /* Feature id column (when any Feature has one), property columns, then
     * the geometry column. */
    uint64_t column_count;
    uint64_t file_bytes;
    cugeo_geometry_cudf_geojson_format format;
    cugeo_geometry_cudf_geojson_document_flags document_flags;
    cugeo_geometry_cudf_bytes path;
    uint64_t reserved[4];
} cugeo_geometry_cudf_geojson_source_info;

/* Table/source accessor bytes are borrowed from the corresponding handle and
 * remain valid until that handle's final release. */
typedef struct {
    uint32_t struct_size;
    uint64_t row_count;
    uint64_t column_count;
    uint64_t metadata_count;
    uint64_t owned_device_bytes;
    cugeo_geometry_cudf_identity table_version;
    cugeo_geometry_cudf_identity table_owner;
    cugeo_geometry_cudf_identity row_domain_version;
    cugeo_geometry_cudf_identity row_domain_owner;
    uint64_t reserved[4];
} cugeo_geometry_cudf_table_info;

typedef struct {
    uint32_t struct_size;
    uint64_t ordinal;
    uint32_t field_id;
    cugeo_geometry_cudf_source_type source_type;
    cugeo_geometry_cudf_logical_type logical_type;
    uint32_t nullable;
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    cugeo_geometry_cudf_digest256 type_digest;
    cugeo_geometry_cudf_bytes name;
    uint64_t reserved[3];
} cugeo_geometry_cudf_table_column_info;

typedef struct {
    uint32_t struct_size;
    uint64_t ordinal;
    uint64_t source_index;
    cugeo_geometry_cudf_bytes key;
    cugeo_geometry_cudf_bytes value;
    uint64_t reserved[4];
} cugeo_geometry_cudf_table_metadata_info;

/* cugeo_geometry_cudf_table_cuda_column_view.view_flags (see below). */
typedef uint32_t cugeo_geometry_cudf_view_flags;
enum { CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS = 1 };

/* A borrowed CUDA column view. All pointers remain valid while the caller
 * retains the table. Binary/WKB columns use offsets + chars whether libcudf
 * materialized Parquet BYTE_ARRAY as STRING or LIST<UINT8>. offsets names the
 * row span and contains row_count + 1 signed values of offset_width bytes:
 * 4 for Int32 offsets, or 8 for Int64 offsets, which libcudf uses for large
 * string/binary columns (at least LIBCUDF_LARGE_STRINGS_THRESHOLD payload
 * bytes, at most and by default 2^31 - 1). offsets_bytes is (row_count + 1) *
 * offset_width, and the pointer stays typed const int32_t * for ABI
 * stability; Int64 offsets are 8-byte aligned. offset_width is 0 for columns
 * without offsets. Int64 offsets are an explicit consumer opt-in: set
 * CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS in view_flags before
 * cugeo_geometry_cudf_table_borrow_column_cuda (the only input field of this otherwise
 * output record; it is echoed back). Without it a column with Int64 offsets
 * fails with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, so a consumer written for Int32 offsets
 * never receives them; unknown flag bits fail with CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO.
 * Values are indices from chars (so offsets[0] may be
 * nonzero for a sliced view); chars_bytes covers the addressable prefix of
 * that base allocation. Empty columns may expose null pointers and zero byte
 * extents. Fixed-width columns use values. The embedded producer access is the
 * context-owned nonblocking stream that ordered the read. */
typedef struct {
    uint32_t struct_size;
    uint64_t ordinal;
    cugeo_geometry_cudf_source_type source_type;
    cugeo_geometry_cudf_logical_type logical_type;
    uint32_t nullable;
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    cugeo_geometry_cudf_digest256 type_digest;
    cugeo_geometry_cudf_bytes name;
    uint64_t row_count;
    const void *values;
    uint64_t values_bytes;
    const int32_t *offsets;
    uint64_t offsets_bytes;
    const uint8_t *chars;
    uint64_t chars_bytes;
    cugeo_geometry_cudf_validity_desc validity;
    cugeo_geometry_cudf_cuda_access cuda;
    uint32_t offset_width;
    cugeo_geometry_cudf_view_flags view_flags;
    uint64_t reserved[2];
} cugeo_geometry_cudf_table_cuda_column_view;

typedef uint32_t cugeo_geometry_cudf_rejection_encoding;
/* Zero is unrejected in every encoding. UNIFORM uses the record's status
 * for every nonzero byte. WKB_RECORDS admits marks 1..3 and the failure
 * marks CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE..CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX (10..26).
 * Binary consumers classify failure marks; marks 1..3 and typed Geometry
 * use the supplied status/message. Marks 4..9 and above 26 fail with
 * INVALID_ARGUMENT at the binding Read, outside row-error absorption.
 * NATIVE_STATUS carries one complete native status per nonzero byte. Its
 * bounded domain is IO_ERROR or TYPE_MISMATCH; unknown values/tags refuse.
 * Its message is common source/field context, never one code's row fault. */
enum {
    CUGEO_GEOMETRY_CUDF_REJECTION_UNIFORM = 0,
    CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS = 1,
    CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS = 2
};

/* Provider-neutral spatial field descriptor. Provider adapters interpret
 * provider_object only after matching the provider and qualification digests.
 *
 * rejected, when not null, marks the rows a decode under
 * CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED returned as NULL rows for a malformed
 * record (cugeo_geometry_cudf_decode_rejections): one byte per row, nonzero for such a row
 * as cugeo_geometry_cudf_decode_rejections marks it and 0 otherwise, in device memory of
 * the table's device, rejected_bytes equal to row_count, readable for the
 * import, which copies it. rejection_status and rejection_message are the
 * status and diagnostic the decode without that option fails with, the
 * message after any rewrite of its row numbers; the import copies the message.
 * A sidecar binds to typed Geometry or the decoded form of Binary. A Read
 * carries marked rows separately from genuine NULL; evaluating the typed field
 * or geom_from_wkb consumes the rejection with CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED.
 * Under WKB_RECORDS for Binary, a failure mark (10..26) raises its record's error
 * (CUGEO_GEOMETRY_CUDF_INVALID_WKB for a record the SQL oracle rejects too, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
 * for one it decodes). Marks 1..3, typed WKB and uniform masks use rejection_status
 * and rejection_message. Native status marks raise their individual codes.
 * A LIMIT above decides
 * its row errors (backends/cudf/contracts/limit.md).
 * A Geography field with rejected rows fails with CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH.
 * Without rejected rows,
 * rejected is null, rejected_bytes zero, rejection_status CUGEO_GEOMETRY_CUDF_SUCCESS and
 * rejection_message empty. */
typedef struct {
    uint32_t struct_size;
    uint32_t field_id;
    cugeo_geometry_cudf_logical_type logical_type;
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    uint32_t nullable;
    cugeo_geometry_cudf_layout layout;
    cugeo_geometry_cudf_bytes field_name;
    cugeo_geometry_cudf_digest256 type_digest;
    cugeo_geometry_cudf_family_mask family_mask;
    cugeo_geometry_cudf_axes axes;
    int32_t srid;
    uint64_t row_count;
    void *provider_object;
    cugeo_geometry_cudf_provider_object_kind provider_object_kind;
    uint64_t provider_object_version;
    cugeo_geometry_cudf_digest256 provider_identity;
    cugeo_geometry_cudf_digest256 qualification_identity;
    cugeo_geometry_cudf_identity geometry_version;
    cugeo_geometry_cudf_identity geometry_owner;
    cugeo_geometry_cudf_identity row_domain_version;
    cugeo_geometry_cudf_identity row_domain_owner;
    cugeo_geometry_cudf_external_owner *storage_owner;
    const cugeo_geometry_cudf_cuda_access *cuda;
    const uint8_t *rejected;
    uint64_t rejected_bytes;
    cugeo_geometry_cudf_status rejection_status;
    cugeo_geometry_cudf_rejection_encoding rejection_encoding;
    cugeo_geometry_cudf_bytes rejection_message;
    uint64_t reserved[4];
} cugeo_geometry_cudf_provider_geometry_sidecar_desc;

/* Source-family integrity for one ordinary Binary WKB column. A program
 * decode checks present evaluated rows against declared_family_mask. Zero
 * declarations on a table means unrestricted input. Masks are nonzero known
 * CUGEO_GEOMETRY_CUDF_FAMILY_* bits; fields are unique and must name Binary columns.
 * No geometry is decoded during descriptor validation. */
typedef struct {
    uint32_t struct_size;
    uint32_t field_id;
    cugeo_geometry_cudf_family_mask declared_family_mask;
    uint64_t reserved[2];
} cugeo_geometry_cudf_provider_wkb_declaration_desc;

/* A geometry sidecar normally has its own field_id. It may instead share the
 * field_id of a nullable-equal Binary column of the same name in `table`: the
 * WKB that sidecar was decoded from. Such a table carries both forms of one
 * source field, so a program can read it raw in one Read and decoded in
 * another. That provenance is trusted, not checked: the import does not
 * decode the WKB to compare it with the sidecar, so a sidecar that is not the
 * decode of its Binary column gives a Read that decodes the field values
 * that differ from a Read that publishes it raw. The table's info and column
 * enumeration count both forms, so two of its columns report one field_id. */
typedef struct {
    uint32_t struct_size;
    const cugeo_geometry_cudf_table_desc *table;
    uint64_t geometry_count;
    const cugeo_geometry_cudf_provider_geometry_sidecar_desc *geometries;
    uint64_t reserved[4];
    uint64_t wkb_declaration_count;
    const cugeo_geometry_cudf_provider_wkb_declaration_desc *wkb_declarations;
} cugeo_geometry_cudf_provider_spatial_table_desc;

/* A column cugeo_geometry_cudf_table_import_arrow registers as geometry by name: its
 * Arrow binary ("z") or large binary ("Z") values are ISO WKB (WKB) or
 * EWKB. */
typedef uint32_t cugeo_geometry_cudf_arrow_geometry_encoding;
enum { CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB = 1, CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB = 2 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_bytes column_name;
    cugeo_geometry_cudf_arrow_geometry_encoding encoding;
    uint32_t reserved0;
    uint64_t reserved[2];
} cugeo_geometry_cudf_arrow_geometry_declaration;

/* Source CRS facts for an unchanged geometry column of an immutable result.
 * Bytes are borrowed for registration and copied into the retained table.
 * The stored SRID must agree with the result; coordinates are unchanged. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_geometry_crs_state state;
    cugeo_geometry_cudf_geometry_crs_format format;
    int32_t srid;
    cugeo_geometry_cudf_bytes column_name;
    cugeo_geometry_cudf_bytes definition;
    uint64_t reserved[2];
} cugeo_geometry_cudf_source_geometry_crs;

typedef uint32_t cugeo_geometry_cudf_arrow_import_flags;
enum {
    /* Copy every column into storage the table owns, as a stream or host
     * batch always is. Without it a single CUDA batch is borrowed where its
     * layout is canonical. */
    CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY = 1u << 0
};
/* One registration source. Exactly one of (schema, batches) and result is
 * set. schema is an exact struct ArrowSchema of format "+s" whose children
 * are the columns; batches points at batch_count exact struct
 * ArrowDeviceArray records of that schema, all of one device_type (CPU or
 * CUDA), with batch_access[i] the CUDA access of batch i: producer_kind
 * CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT with producer_handle the cudaEvent_t its
 * sync_event names, or CUGEO_GEOMETRY_CUDF_PRODUCER_READY; a CPU batch's access is
 * ignored. The records are read during the call and never released by it:
 * storage_owner keeps the producer's buffers live and runs the producer's
 * releases when its last reference drops; the table retains it only while it
 * borrows a producer buffer (a single CUDA batch without
 * CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY). result is a result of the same context; the
 * table retains it. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_arrow_import_flags flags;
    uint32_t reserved0;
    const void *schema;
    uint64_t batch_count;
    const void *batches;
    const cugeo_geometry_cudf_cuda_access *batch_access;
    cugeo_geometry_cudf_result *result;
    uint64_t geometry_count;
    const cugeo_geometry_cudf_arrow_geometry_declaration *geometries;
    cugeo_geometry_cudf_external_owner *storage_owner;
    cugeo_geometry_cudf_bytes input_id;
    cugeo_geometry_cudf_bytes row_domain_name;
    /* Optional source declarations, only for result registration. */
    uint64_t geometry_crs_count;
    const cugeo_geometry_cudf_source_geometry_crs *geometry_crs;
    uint64_t reserved[2];
} cugeo_geometry_cudf_arrow_table_import_desc;

/* An incremental registration source (cugeo_geometry_cudf_table_import_arrow_begin):
 * schema is an exact struct ArrowSchema of format "+s" whose children are
 * the columns, borrowed until the import is finished or released; the other
 * fields are those of cugeo_geometry_cudf_arrow_table_import_desc. */
typedef struct {
    uint32_t struct_size;
    const void *schema;
    uint64_t geometry_count;
    const cugeo_geometry_cudf_arrow_geometry_declaration *geometries;
    cugeo_geometry_cudf_bytes input_id;
    cugeo_geometry_cudf_bytes row_domain_name;
    uint64_t reserved[4];
} cugeo_geometry_cudf_arrow_import_begin_desc;

typedef void (*cugeo_geometry_cudf_external_release_fn)(void *state);
typedef struct {
    uint32_t struct_size;
    void *state;
    cugeo_geometry_cudf_external_release_fn release;
    uint64_t reserved[4];
} cugeo_geometry_cudf_external_owner_desc;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_shape shape;
    cugeo_geometry_cudf_residency residency;
    uint64_t row_count;
    uint64_t column_count;
    cugeo_geometry_cudf_result_contract_identity contract;
    cugeo_geometry_cudf_identity result_version;
    cugeo_geometry_cudf_identity result_owner;
    cugeo_geometry_cudf_identity row_domain_version;
    cugeo_geometry_cudf_identity row_domain_owner;
    uint64_t retained_device_bytes;
    uint64_t retained_host_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cudf_result_info;

/* A result stream as cugeo_geometry_cudf_result_stream_get_info reads it. published_batches
 * and published_rows count the batches next() returned; held_batches and
 * held_device_bytes the batches still live (each until its last reference and
 * every export of it are released) and their retained device bytes. A FAILED
 * stream's error is the status every later next() returns, and
 * error_held_device_bytes the held device bytes when that error was raised
 * (0 when none were held). */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_result_stream_state state;
    cugeo_geometry_cudf_status error;
    uint64_t column_count;
    cugeo_geometry_cudf_result_contract_identity contract;
    uint64_t published_batches;
    uint64_t published_rows;
    uint64_t held_batches;
    uint64_t held_device_bytes;
    uint64_t error_held_device_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cudf_result_stream_info;

/* consumer_stream is an explicit stream of cuda_context. 0 and
 * CU_STREAM_PER_THREAD are CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT in cugeo_geometry_cudf_result_borrow_cuda
 * and cugeo_geometry_cudf_result_export_arrow_device; CU_STREAM_LEGACY is
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT in cugeo_geometry_cudf_result_borrow_cuda and a valid consumer
 * stream of cugeo_geometry_cudf_result_export_arrow_device. */
typedef struct {
    uint32_t struct_size;
    int32_t device_ordinal;
    uint32_t reserved0;
    uintptr_t cuda_context;
    uintptr_t consumer_stream;
    cugeo_geometry_cudf_identity context_identity;
    uint64_t reserved[4];
} cugeo_geometry_cudf_cuda_consumer;

/* The Arrow type an Arrow export gives each Decimal column.
 * BY_PRECISION: decimal64 ("d:p,s,64") for precision 1 to
 * CUGEO_GEOMETRY_CUDF_DECIMAL64_MAX_PRECISION, whose buffer aliases the result's;
 * decimal128 ("d:p,s") above it. DECIMAL128: decimal128 for every Decimal;
 * a column of precision up to CUGEO_GEOMETRY_CUDF_DECIMAL64_MAX_PRECISION is widened into
 * device storage the export owns, which the export's memory admission
 * counts and its array release frees. The values are the same either way. */
typedef uint32_t cugeo_geometry_cudf_arrow_decimal_width;
enum { CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION = 0, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128 = 1 };

/* Options of an Arrow schema or device export; NULL selects the defaults
 * (every member 0). Every export of one result with the same options
 * publishes the same schema. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_arrow_decimal_width decimal_width;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cudf_arrow_export_options;

/* A result column. A GEOMETRY_GEOARROW column's view names its
 * geometry_type and validity and no other buffer (values, text_offsets and
 * text_chars null, their byte counts 0): its nested buffers are published by
 * cugeo_geometry_cudf_result_export_arrow_device and cugeo_geometry_cudf_result_to_host. */
typedef struct {
    uint32_t struct_size;
    uint32_t field_id;
    cugeo_geometry_cudf_logical_type logical_type;
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    cugeo_geometry_cudf_digest256 type_digest;
    uint32_t nullable;
    cugeo_geometry_cudf_layout layout;
    cugeo_geometry_cudf_geometry_type geometry_type;
    cugeo_geometry_cudf_bytes field_name;
    uint64_t row_count;
    const void *values;
    uint64_t values_bytes;
    const int64_t *text_offsets;
    uint64_t text_offsets_bytes;
    const uint8_t *text_chars;
    uint64_t text_chars_bytes;
    cugeo_geometry_cudf_validity_desc validity;
    cugeo_geometry_cudf_identity column_version;
    cugeo_geometry_cudf_identity column_owner;
    uint64_t reserved[4];
} cugeo_geometry_cudf_column_view;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_shape shape;
    uint32_t reserved0;
    uint64_t row_count;
    uint64_t column_count;
    const cugeo_geometry_cudf_column_view *columns;
    cugeo_geometry_cudf_result_contract_identity contract;
    uint64_t reserved[4];
} cugeo_geometry_cudf_table_view;

/* Exact result-dependent host sizes. The caller initializes the table record,
 * sets column_count from cugeo_geometry_cudf_result_info, and supplies that many initialized
 * column records. Discovery reads no destination pointer or capacity. */
typedef struct {
    uint32_t struct_size;
    uint32_t field_id;
    cugeo_geometry_cudf_logical_type logical_type;
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    cugeo_geometry_cudf_digest256 type_digest;
    uint32_t nullable;
    cugeo_geometry_cudf_layout layout;
    cugeo_geometry_cudf_geometry_type geometry_type;
    cugeo_geometry_cudf_bytes field_name;
    uint64_t row_count;
    uint64_t values_bytes;
    uint64_t text_offsets_bytes;
    uint64_t text_chars_bytes;
    uint64_t validity_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cudf_host_column_layout;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_shape shape;
    uint32_t reserved0;
    uint64_t row_count;
    uint64_t column_count;
    cugeo_geometry_cudf_host_column_layout *columns;
    uint64_t reserved[4];
} cugeo_geometry_cudf_host_table_layout;

/* Caller-owned host output spans. Nullable output validity is one byte per row.
 * Call cugeo_geometry_cudf_result_get_host_layout first; it fills required byte lengths while
 * leaving all output pointers null. Allocate exactly those spans, preserve the
 * returned contract fields/sizes, then call cugeo_geometry_cudf_result_to_host once.
 * A GEOMETRY_GEOARROW column is written as its Arrow buffers, packed:
 * text_offsets holds the Int64 offsets of each list level, outermost first
 * (none for Point; one level for LineString and MultiPoint; two for Polygon
 * and MultiLineString; three for MultiPolygon), the first level row_count + 1
 * entries and each later one 1 + the last entry of the level before it;
 * values holds the ordinate arrays x, y, then z and m as geometry_type has
 * them, each of one binary64 per coordinate (row_count coordinates for Point,
 * the last entry of the innermost level otherwise); text_chars is empty.
 * Values under a NULL row are unspecified. On a status other than
 * CUGEO_GEOMETRY_CUDF_SUCCESS the spans' contents are unspecified. cugeo_geometry_cudf_result_to_host
 * returns after every copy it enqueued into the spans has completed, waiting
 * on the stream when its event wait fails. When the stream wait fails too
 * (the CUDA context is broken), it returns CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE and
 * quarantines the result's context: later executions and exports on that
 * context return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, and its release leaks its CUDA
 * state, including its retain of the device's primary CUDA context, rather
 * than free memory work may still use. A copy may then still write the spans until that
 * primary context is reset or destroyed (cuDevicePrimaryCtxReset,
 * cudaDeviceReset) or the process exits; releasing the cugeo_geometry_cudf_context is not
 * such a point. No status distinguishes this case from another
 * CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, so after CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE a caller that
 * cannot rule it out must neither reuse nor free the spans before that
 * point. */
typedef struct {
    uint32_t struct_size;
    uint32_t field_id;
    cugeo_geometry_cudf_logical_type logical_type;
    int32_t decimal_precision;
    int32_t decimal_scale;
    cugeo_geometry_cudf_time_unit time_unit;
    cugeo_geometry_cudf_timestamp_adjusted timestamp_adjusted_to_utc;
    cugeo_geometry_cudf_digest256 type_digest;
    uint32_t nullable;
    cugeo_geometry_cudf_layout layout;
    cugeo_geometry_cudf_geometry_type geometry_type;
    cugeo_geometry_cudf_bytes field_name;
    uint64_t row_count;
    void *values;
    uint64_t values_bytes;
    int64_t *text_offsets;
    uint64_t text_offsets_bytes;
    uint8_t *text_chars;
    uint64_t text_chars_bytes;
    uint8_t *validity;
    uint64_t validity_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cudf_mutable_host_column_desc;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_shape shape;
    uint32_t reserved0;
    uint64_t row_count;
    uint64_t column_count;
    cugeo_geometry_cudf_mutable_host_column_desc *columns;
    uint64_t reserved[4];
} cugeo_geometry_cudf_mutable_host_table_desc;

/* The compiled SDK public contract when the linked SDK matches it, or NULL
 * on mismatch or in descriptor-validation mode.
 * Reads no descriptors. The string lives with the loaded image. */
CUGEO_GEOMETRY_CUDF_API const char* cugeo_geometry_cudf_spatial_contract_digest(void);

/* Discovery first compares the readable expected span with the generated
 * contract before accessing output or diagnostic or entering runtime wrappers.
 * NULL data or length other than 64 returns CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT; unequal
 * bytes return CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH. Both leave output and diagnostic
 * untouched. The caller trusts the loaded image and this exact signature.
 * On equality, discovery exports the same 64-byte contract_digest and build
 * identity; the spans it returns live until image unload. Each loaded image
 * requires this handshake before descriptor-dependent calls.
 *
 * Handle-producing calls set a supplied output handle to NULL before checking
 * the optional diagnostic's size. Info calls clear payloads while preserving
 * struct_size. Arrow exports clear release callbacks. Initialize
 * output info and diagnostics with CUGEO_GEOMETRY_CUDF_STRUCT_INIT; a diagnostic with a
 * mismatched header returns CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT without writing it.
 * Host-copy destination descriptors and buffers follow cugeo_geometry_cudf_result_to_host.
 * Exceptions do not cross the C boundary; branch on status, not message text. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_get_build_identity(
    const uint8_t *expected_contract_digest, uint64_t expected_contract_digest_size,
    cugeo_geometry_cudf_build_identity_info *, cugeo_geometry_cudf_diagnostic *);

/* libcudf's pinned host staging, process-wide. Creating a context wraps
 * libcudf's current process pinned resource (::cudf::get_pinned_memory_resource)
 * in the backend's fallback unless it already is one of the backend's
 * fallbacks (an application that restores the resource it replaced restores
 * the fallback, which is reused, not wrapped again); an application resource
 * set later is wrapped by the next context creation. The application sets
 * libcudf's pinned resource before creating a context, or at least never
 * concurrently with a context creation: a resource it sets between the
 * creation's read of the current resource and its wrap is replaced by that
 * wrap. The fallback passes every allocation to the wrapped
 * resource; when one fails (a cudaHostAlloc failing under host memory
 * pressure, or the application's resource refusing), it serves the request
 * from pageable host memory instead, where the device rule below permits:
 * the call's results are unchanged and its copies slower. A pageable block is
 * freed only after its deallocation stream has completed prior work. When
 * the pageable allocation fails too, or a call of this library's may not be
 * served pageable memory (below), the call fails with
 * CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED. A context's host_allocator is the context's
 * only staging source: its refusal fails the call with
 * CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED, never served pageable.
 *
 * Obtaining libcudf's resource makes it create its default pinned pool,
 * whose creation reserves the pool's initial block with one pinned
 * allocation, unless the application set a resource or configured the pool
 * (::cudf::config_default_pinned_memory_resource, LIBCUDF_PINNED_POOL_SIZE)
 * first; the backend configures the pool's initial size first when the
 * process owner chose one (cugeo_geometry_cudf_pinned_host_pool_size_set). If that
 * reservation fails, the backend configures the default resource without a
 * pool (pool size 0) and wraps it: each staging allocation is then a pinned
 * allocation of its own, for the rest of the process
 * (default_pool_unreserved). LIBCUDF_PINNED_POOL_SIZE overrides both sizes, so
 * with it set a failed reservation leaves libcudf no pinned resource: context
 * creation fails with CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED, naming libcudf's default
 * pinned pool reservation, counts it in host_allocation_failures, and a later
 * creation tries again. libcudf rejecting the requested size (larger than
 * LIBCUDF_PINNED_POOL_MAX_SIZE) is handled as a failed reservation; libcudf
 * rejecting the environment's sizes themselves fails context creation with
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. While a call on a context with a host_allocator is
 * in flight, a context is created without wrapping and a later creation
 * wraps.
 *
 * Device rule. Pageable memory is usable from kernels only on devices with
 * cudaDevAttrPageableMemoryAccess (HMM or ATS), and libcudf can hand a pinned
 * block to a kernel: its tdigest aggregation always, other code when its
 * kernel pinned-copy threshold is nonzero or its integrated-memory
 * optimization is enabled. Each failed pinned allocation is decided by the
 * device it is made for (the device of the context whose call makes it, else
 * the thread's current CUDA device; the attribute is read once per device):
 *  - with pageable access, it is served pageable for every caller;
 *  - without it, a caller outside this library's calls (an application's
 *    own libcudf work) gets the failure exactly as libcudf raises it without
 *    the fallback; a call of this library's (which runs no tdigest
 *    aggregation) is served pageable, unless libcudf's kernel pinned-copy
 *    threshold is nonzero or its integrated-memory optimization is enabled at
 *    that allocation (read from libcudf), when the call fails with
 *    CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED naming the setting.
 * pageable_permitted is 1 when every visible device has pageable access, so
 * every caller is served. libcudf work this library starts on threads of its
 * own (not the calling thread) counts as outside its calls.
 *
 * wrapped is 1 when libcudf's current resource is the fallback the backend
 * installed or reused last; it says which resource libcudf allocates from,
 * not which callers the fallback serves (the device rule decides that). It
 * reads 0 while a call on a context with a
 * host_allocator is in flight, because the router is libcudf's resource
 * then (allocations on other threads still pass through the fallback beneath
 * it), and after the application sets a resource of its own, until the next
 * context creation wraps that.
 *
 * Counters are cumulative over every fallback the process installed:
 * pinned_allocations served by the wrapped resources, pageable_allocations
 * served from pageable memory (and pageable_live of those not yet freed),
 * pageable_retained blocks kept because their release stream could not be
 * synchronized, and host_allocation_failures, requests neither could serve
 * and context creations that found no pinned resource. */
typedef struct {
    uint32_t struct_size;
    uint32_t wrapped;
    uint32_t pageable_permitted;
    uint32_t default_pool_unreserved;
    uint32_t reserved0;
    uint64_t pinned_allocations;
    uint64_t pageable_allocations;
    uint64_t pageable_live;
    uint64_t pageable_retained;
    uint64_t host_allocation_failures;
    uint64_t reserved[4];
} cugeo_geometry_cudf_pinned_host_staging_info;

/* The process's pinned host staging state (above), sampled at the call. It
 * never changes the staging. CPU-only stubs return NOT_OPERATIONAL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_pinned_host_staging_get(
    cugeo_geometry_cudf_pinned_host_staging_info *, cugeo_geometry_cudf_diagnostic *);

/* The initial size, in bytes, of libcudf's default pinned pool for this
 * process. The next context creation that obtains libcudf's pinned resource
 * before libcudf has created its default one configures it
 * (::cudf::config_default_pinned_memory_resource); the pool still grows to 16
 * times this, and 0 creates the default resource without a pool. It has no
 * effect once libcudf's default resource exists, and LIBCUDF_PINNED_POOL_SIZE,
 * when set, overrides it. It is the process owner's choice, like the device
 * reserve policy below; libraries embedded in another application leave it
 * alone. CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, changing nothing, when 16 times
 * initial_bytes rounded up to 256 bytes does not fit in size_t (above
 * (SIZE_MAX - 255) / 16, just under 2^60 on 64-bit hosts). CPU-only stubs
 * return NOT_OPERATIONAL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_pinned_host_pool_size_set(
    uint64_t initial_bytes, cugeo_geometry_cudf_diagnostic *);

/* Process-wide policy for the process device pool's reserve (the free blocks
 * the pool keeps for reuse, described with the device memory limit before
 * cugeo_geometry_cudf_allocator) once the process is idle and when a context is destroyed.
 * CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE, the default, returns the reserve to the device
 * at both points: once the process has run no execution on a context that
 * allocates from a process pool, on any device, for the idle interval (1 s),
 * and before a context's destruction returns. The idle release returns the
 * blocks then free, including those freed on a context's stream before it runs,
 * while executions that follow one another within the interval reuse the
 * reserve. Memory freed after it has run, such as a result released later,
 * stays in the reserve until the next execution's idle release or a context's
 * destruction. A library thread returns it; such an execution that starts while
 * it does waits for it to finish, and no release runs while an execution on a
 * pool context runs. An execution on another context, one with a
 * device_allocator or on a device without a process pool, neither waits for it
 * nor holds it off. A reservation (cugeo_geometry_cudf_device_reserve_grow) cancels a pending
 * idle release, and its reserve waits for the next such execution's end.
 * CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN keeps it for later executions of any context of
 * the process; the driver returns it when the process exits, and its idle
 * release synchronizes no stream. Retaining saves the trim at both points and
 * the remapping an execution after an idle interval would otherwise pay; it
 * suits a process that exits after its last execution or pauses longer than the
 * interval between executions. Under either policy
 * the reserve counts as free device memory for admission, sizing and the
 * device memory limit, and is still returned when a streamed read needs the
 * memory, and by cugeo_geometry_cudf_device_reserve_release; a caller that sizes the
 * budget of a context that allocates from the process pool adds it
 * (cugeo_geometry_cudf_device_reserve_get) to the device's free memory, reading the
 * reserve before and after the free memory and again when the two reserve
 * readings differ, since a release moves bytes from the reserve to the free
 * memory. Contexts with a device_allocator use no process pool and are
 * unaffected; a caller sizes their budgets from the free memory and the
 * allocator's available report, never the pool's reserve.
 * The policy applies from the next idle release or context destruction; it
 * is the process owner's choice, so libraries embedded in another
 * application should leave it alone. Any other policy value fails with
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, and a call from a process other than the one that
 * loaded this library with CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH. CPU-only stubs return
 * NOT_OPERATIONAL. */
typedef uint32_t cugeo_geometry_cudf_device_reserve_policy;
enum { CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE = 0, CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN = 1 };
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_policy_set(cugeo_geometry_cudf_device_reserve_policy policy, cugeo_geometry_cudf_diagnostic *);

/* Returns the process device pool's reserve on device_ordinal to the device
 * now, whatever the policy, under the device's primary context, and stores
 * the bytes returned in *released_bytes. When no context has made the
 * device's pool yet, any nonnegative ordinal succeeds with 0 and no device
 * lookup. Blocks whose frees are still in flight on a stream stay in the
 * reserve. A pool that cannot report or trim its reserve succeeds with 0:
 * 0 then means the bytes returned could not be measured, and the reserve
 * may already be returned. A negative ordinal or a null released_bytes fails
 * with CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, an ordinal the driver has no device for, once
 * a pool exists and the lookup runs, with CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, a call from
 * a process other than the one that loaded this library or a popped context
 * other than the one pushed with CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, and a failure of the driver's device lookup or of
 * the primary context's retain, push, pop or release with
 * CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, or CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED for exhaustion. A
 * failure leaves *released_bytes 0, though the reserve may already be
 * returned. CPU-only stubs return NOT_OPERATIONAL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_release(
    int32_t device_ordinal, uint64_t *released_bytes, cugeo_geometry_cudf_diagnostic *);

/* The record cugeo_geometry_cudf_device_reserve_grow fills. requested_bytes is as passed;
 * target_bytes is min(requested_bytes, the context's limit in force,
 * cugeo_geometry_cudf_device_memory_info.limit_bytes), 0 when NOT_APPLICABLE;
 * reserve_before_bytes and reserve_after_bytes are the process device pool's
 * reserve before and after the call, as cugeo_geometry_cudf_device_reserve_get reads it (0
 * when NOT_APPLICABLE or when that reading failed); elapsed_ns is the call's
 * time; cuda_status is the refused allocation's CUresult, or else the
 * CUresult of the first failed usage reading, release, synchronization or
 * trim back, 0 otherwise. */
typedef struct {
    uint32_t struct_size;
    uint64_t requested_bytes;
    uint64_t target_bytes;
    uint64_t reserve_before_bytes;
    uint64_t reserve_after_bytes;
    uint64_t elapsed_ns;
    cugeo_geometry_cudf_device_reservation_outcome outcome;
    int32_t cuda_status;
    uint64_t reserved[2];
} cugeo_geometry_cudf_device_reservation;

/* Grows the process device pool's reserve ahead of work, at the process
 * owner's request; nothing calls it by default. It acts only where the
 * device is integrated (cudaDevAttrIntegrated, or
 * CUGEO_GEOMETRY_CUDF_TEST_DEVICE_INTEGRATED=1) and the context allocates from the process
 * device pool: there it allocates target_bytes from the pool on the
 * context's execution stream, frees them and synchronizes the stream, so the
 * pool keeps them as its reserve (RESERVED). The reserve is not charged to
 * the context's limit: bytes are charged when an allocation takes them from
 * the pool. When the allocation fails the pool is trimmed back to the bytes
 * it held before, cuda_status records the allocation's CUresult, and the
 * call succeeds with REFUSED: later work grows the pool on demand, as without
 * a request. A discrete device, a context with a device_allocator or a
 * device without a process pool reserves nothing and succeeds with
 * NOT_APPLICABLE. The reserve then follows the reserve policy
 * (cugeo_geometry_cudf_device_reserve_policy_set): under RELEASE it is returned once the
 * process has run no execution on a context that allocates from a process
 * pool for the idle interval after the next such execution ends, or when a
 * context is destroyed; under
 * RETAIN it stays until cugeo_geometry_cudf_device_reserve_release or process exit. The
 * call needs no execution running on the device in the process; with one
 * running, it waits for the context's stream, and the
 * reserve it reports is a reading, as cugeo_geometry_cudf_device_reserve_get's is. Under
 * CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1 it prints a "device_reserve" profile record. The
 * context records the call (cugeo_geometry_cudf_device_memory_info.reservation_outcome).
 * A null context or output, requested_bytes 0, or an output whose
 * struct_size is not this header's fails with
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT and changes nothing; a context of another process
 * fails with CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH. A failed usage reading, before or after
 * the growth, or a failed release, synchronization or trim back fails with
 * CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, or CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED for exhaustion; the
 * record, filled as far as it was read, says REFUSED and the context records
 * it. Such a failure can leave the pool as the failed step left it: grown,
 * when the reading after a served allocation failed; holding the allocation,
 * when its release failed; holding what a refused allocation mapped, when
 * the trim back failed. CPU-only stubs return NOT_OPERATIONAL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_grow(
    cugeo_geometry_cudf_context *, uint64_t requested_bytes, cugeo_geometry_cudf_device_reservation *, cugeo_geometry_cudf_diagnostic *);

/* Frees currently available buffers in KvikIO's process-wide CUDA-pinned
 * POSIX bounce cache under its mutex. Outstanding borrowers remain valid,
 * may return later, and later work may refill the cache. device_ordinal
 * supplies a live primary CUDA context for portable host frees; it does not
 * select a per-device cache. This call neither drains I/O nor synchronizes
 * streams. Callers seeking clean exit must complete their work and return
 * its buffers before trimming, while CUDA remains available.
 * On success, *released_bytes is the bytes this clear freed, published after
 * context pop and primary release succeed. Zero is no stable empty-cache
 * guarantee. Every failure leaves the output zero, even after partial frees;
 * there is no rollback. Negative ordinal or NULL output: INVALID_ARGUMENT;
 * unavailable device: DEVICE_MISMATCH; forked process or wrong popped
 * context: CONTEXT_MISMATCH; driver exhaustion or std::bad_alloc:
 * ALLOCATION_FAILED; other driver or KvikIO runtime failures:
 * INTERNAL_FAILURE. Pop and release are attempted after throwing work;
 * cleanup failures take precedence over a work exception. The caller's
 * context is restored when cleanup succeeds; driver failure can prevent it.
 * diagnostic is optional; an invalid diagnostic size returns INVALID_ARGUMENT.
 * CPU-only stubs return NOT_OPERATIONAL. Device reserve, libcudf's default
 * pinned pool and other KvikIO caches are unaffected. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_io_pinned_cache_trim(
    int32_t device_ordinal, uint64_t *released_bytes, cugeo_geometry_cudf_diagnostic *);

/* Stores in *free_bytes the free bytes of device_ordinal from which this
 * library sizes work, read now under the device's primary context: the
 * driver's free figure (cuMemGetInfo), or on an integrated device
 * (cudaDevAttrIntegrated), whose free figure leaves out the page cache the
 * kernel reclaims for device allocations, the larger of that and the bytes
 * /proc/meminfo leaves allocatable (MemAvailable, plus what of the host's
 * allocations free swap can take where the kernel reports the device's
 * allocations as NvMapMemUsed), at most CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES when
 * that test hook is set (contracts/device-memory.md; a malformed value fails
 * with CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT naming it). It excludes the process device pool's
 * reserve (cugeo_geometry_cudf_device_reserve_get); a caller that sizes the budget of a
 * context that allocates from the pool adds both, as one sample
 * (cugeo_geometry_cudf_device_reserve_policy_set), and of a context with a device_allocator
 * adds the allocator's available report instead. A device with nothing free
 * succeeds with 0. A negative
 * ordinal or a null free_bytes fails with CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, an ordinal
 * the driver has no device for with CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, a call from a
 * process other than the one that loaded this library or a popped context
 * other than the one pushed with CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, and any other
 * driver failure, the primary context's push, pop and release included,
 * with CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, or CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED for exhaustion.
 * CPU-only stubs return NOT_OPERATIONAL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_device_free_get(
    int32_t device_ordinal, uint64_t *free_bytes, cugeo_geometry_cudf_diagnostic *);

/* Stores in *reserve_bytes the bytes the process device pool on
 * device_ordinal holds as its reserve now (0 when no context has made the
 * device's pool yet), without returning any of it. The reserve is device
 * memory a context that allocates from the pool can use but the device does
 * not report as free, so a caller that sizes such a context's budget from
 * the device's free memory (cugeo_geometry_cudf_device_free_get) adds it, as admission
 * does; under the retain policy it can be most of the memory a previous
 * execution used. A release moves bytes from the reserve to the free memory,
 * so the caller reads the reserve before and after the free memory and reads
 * again when the two differ, taking the smaller budget if they never agree.
 * A context with a device_allocator takes nothing from the pool: its budget
 * counts the allocator's available report instead, never this reserve. A
 * negative ordinal or a null reserve_bytes fails with CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
 * and a call from a process other than the one that loaded this library with
 * CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH.
 * CPU-only stubs return NOT_OPERATIONAL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_get(
    int32_t device_ordinal, uint64_t *reserve_bytes, cugeo_geometry_cudf_diagnostic *);

/* The requested qualification digest is an expected value only. Creation must
 * match it against native trusted qualification state; nonzero caller bytes do
 * not authorize a provider/profile. CPU-only stubs return NOT_OPERATIONAL. */
/* Clears output and prepares diagnostics, then checks
 * header/reserved fields, device/process, row bound, device envelopes,
 * device-memory limit, pinned-host policy, provider/profile and nonzero
 * expected digests. Native creation then refuses a malformed
 * CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES (contracts/device-memory.md) with
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT naming it, and verifies process usability, loaded
 * SDK qualification and complete backend identity before creating CUDA state.
 * Caller digests are expected values, not authority. Success retains the
 * device's primary context and owns a nondefault execution stream.
 * maximum_rows is in [1, INT32_MAX]. Each domain ceiling may be zero and
 * may independently use the whole nonzero composite ceiling; their sum need
 * not fit it. Live allocations still share the composite cap. Descriptor
 * bytes may be freed on return; allocator callback state follows
 * cugeo_geometry_cudf_allocator's lifetime. Descriptor-validation builds return
 * CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL and publish no context. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_context_create(
    const cugeo_geometry_cudf_context_desc *, cugeo_geometry_cudf_context **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_context_retain(cugeo_geometry_cudf_context *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_context_release(cugeo_geometry_cudf_context *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_context_get_info(
    cugeo_geometry_cudf_context *, cugeo_geometry_cudf_context_info *, cugeo_geometry_cudf_diagnostic *);
/* Orders work queued on producer_stream before this call ahead of later work
 * on public ::cudf::get_default_stream(), without a host wait. Call before a
 * data-dependent cuDF producer. The caller owns and keeps the stream live
 * throughout the call; CUDA default-stream handles are accepted. No stream
 * ownership transfers. The incoming current CUDA context is preserved.
 * A null context is INVALID_ARGUMENT. A foreign process, absent or different
 * current context/device is CONTEXT_MISMATCH; the current context must be the
 * selected context. A foreign or unqueryable producer stream is
 * PRODUCER_MISMATCH. Capturing producer/default streams are INVALID_ARGUMENT.
 * Validation precedes event recording. Driver exhaustion is ALLOCATION_FAILED;
 * other event failures are PRODUCER_MISMATCH. Diagnostic size errors are
 * INVALID_ARGUMENT. Descriptor-validation builds return NOT_OPERATIONAL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_context_order_cudf_producer(
    cugeo_geometry_cudf_context *, uint64_t producer_stream, cugeo_geometry_cudf_diagnostic *);
/* bound nonzero binds the calling thread to the context's input stream: its
 * later calls on the context enqueue their device work there instead of on
 * the execution stream, so a chunk producer can read ahead on its own thread
 * while an execution runs (cugeo_geometry_cudf_table_chunk_next_fn). Executions, results and exports
 * never run on a bound thread. bound zero synchronizes the input stream and
 * unbinds the thread: every table the thread produced while bound is then
 * complete and usable on the execution stream. The thread is unbound after
 * that call even when its synchronization fails. A bound thread's call that
 * would create spatial geometry (a WKB decode, a GeoArrow geometry or Arrow
 * table import, the read of a native geometry column) fails with
 * CONTRACT_MISMATCH before it creates any. A null context is
 * INVALID_ARGUMENT; a foreign process is CONTEXT_MISMATCH; a failed
 * synchronization is its CUDA status class. Descriptor-validation builds
 * return NOT_OPERATIONAL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_context_bind_input_stream(
    cugeo_geometry_cudf_context *, uint32_t bound, cugeo_geometry_cudf_diagnostic *);
/* CPU-only stubs return NOT_OPERATIONAL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_context_get_device_memory(
    cugeo_geometry_cudf_context *, cugeo_geometry_cudf_device_memory_info *, cugeo_geometry_cudf_diagnostic *);
/* CPU-only stubs return NOT_OPERATIONAL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_context_get_host_memory(
    cugeo_geometry_cudf_context *, cugeo_geometry_cudf_host_memory_info *, cugeo_geometry_cudf_diagnostic *);
/* Borrows the exact CugeoGeometryCuda child context owned by this context. The
 * returned pointer is valid only while the cugeo_geometry_cudf_context remains alive and may
 * be used to create provider objects for
 * cugeo_geometry_cudf_table_import_provider_spatial. No reference is transferred. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(
    cugeo_geometry_cudf_context *, struct cugeo_geometry_cuda_context **, cugeo_geometry_cudf_diagnostic *);
/* Options of the geometry decodes cugeo_geometry_cudf_context_decode_wkb_device,
 * cugeo_geometry_cudf_shapefile_source_decode_geometry, cugeo_geometry_cudf_flatgeobuf_source_read and
 * cugeo_geometry_cudf_csv_source_decode_geometry. */
typedef uint32_t cugeo_geometry_cudf_decode_options;
enum {
    /* A row the decode rejects as malformed decodes as a NULL row, reported
     * in cugeo_geometry_cudf_decode_rejections, instead of failing the call. Each decode
     * names the rows it rejects as malformed. */
    CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED = 1u << 0
};

/* The rows a decode under CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED returned as NULL rows;
 * every field after the header is an output. rejected_rows counts them and
 * first_rejected_row is the lowest. rejected marks them, one byte per row of
 * the decoded geometry (rejected_bytes), 0 for a row not rejected. encoding
 * selects uniform marks, WKB record marks or native status bytes as defined
 * by cugeo_geometry_cudf_rejection_encoding. A WKB decode publishes only 0 or failure
 * marks 10..26 under WKB_RECORDS. The mask is in device memory of the context's
 * device, complete when the call returns
 * and live while rejected_owner, which carries one caller reference, is
 * retained. Uniform/WKB status and message describe the strict decode's
 * failure. Native status encoding reports the lowest rejected row's code
 * in status and common source/field context in message. With no such row,
 * encoding is UNIFORM, rejected_rows is 0,
 * rejected and rejected_owner are null, rejected_bytes and
 * first_rejected_row are 0, status is CUGEO_GEOMETRY_CUDF_SUCCESS and message is empty.
 * A decode that takes options requires rejections under the option and
 * null without it (CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT); other option bits are
 * CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, and a failed call leaves rejections as for no
 * rejected row. */
typedef struct {
    uint32_t struct_size;
    uint64_t rejected_rows;
    uint64_t first_rejected_row;
    const uint8_t *rejected;
    uint64_t rejected_bytes;
    cugeo_geometry_cudf_external_owner *rejected_owner;
    cugeo_geometry_cudf_status status;
    cugeo_geometry_cudf_rejection_encoding encoding;
    char message[CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES];
    uint64_t reserved[4];
} cugeo_geometry_cudf_decode_rejections;

/* Same-image bridge for the composed backend. wkb_descriptor and
 * geometry_info are exact cugeo_geometry_cuda_cuda_wkb_column_desc/cugeo_geometry_cuda_geometry_info v1
 * records from the linked CugeoGeometryCuda SDK. On success geometry receives one
 * caller reference; release it only through cugeo_geometry_cudf_spatial_geometry_release.
 * SDK failures use the contexts of
 * backends/cudf/contracts/status-classes.toml. A CUGEO_GEOMETRY_CUDA_SRID_UNIFORM
 * identity.srid, 0 included, is the caller's declaration: records label the
 * column only under CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID or CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE. Without an
 * explicit label override, final typed row evidence of a per-value label
 * outside 0..999999 selects encoded_srid_decode: CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
 * (SQLSTATE 0A000). Other failures use decode, or undeclared_decode when the
 * declared SRID is 0: an encoded SRID contradicting a nonzero declaration is
 * CUGEO_GEOMETRY_CUDF_SRID_MISMATCH and one contradicting a declared SRID 0
 * CUGEO_GEOMETRY_CUDF_DATA_CONTRACT.
 *
 * Under CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED (cugeo_geometry_cudf_decode_rejections) a row the SDK
 * rejects as a malformed record decodes as a NULL row
 * (CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED). The descriptor never carries
 * CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED, and
 * under the option carries no row_status span (CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT): the
 * bridge sets both. Under the option a capability or CRS rejection still
 * fails the call as above, and a decode that rejects no row runs the device
 * passes and host reads of one without the option; the descriptor's
 * producer stream first waits, on the device, for the context's execution
 * stream, on which the bridge allocates the row statuses. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_context_decode_wkb_device(
    cugeo_geometry_cudf_context *, const void *wkb_descriptor, cugeo_geometry_cudf_decode_options options,
    cugeo_geometry_cudf_decode_rejections *rejections, void **geometry,
    void *geometry_info, cugeo_geometry_cudf_diagnostic *);
/* Same-image native GeoArrow bridge. geoarrow_descriptor is an exact
 * cugeo_geometry_cuda_cuda_geoarrow_desc v1 record (Arrow C Device schema + array) and
 * geometry_info a cugeo_geometry_cuda_geometry_info v1 record from the linked SDK. The
 * import blocks: a descriptor with a stream or a failure word is
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. The field is first admitted by this backend's GeoArrow layout recognizer
 * (a non-GeoArrow field is CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, a malformed GeoArrow layout
 * CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, list/binary views CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE), then
 * imported by cugeo_geometry_cuda_geometry_import_arrow_device on this context's
 * CugeoGeometryCuda child context, whose failures map as for the WKB bridge. On
 * success geometry receives one caller reference; release it only through
 * cugeo_geometry_cudf_spatial_geometry_release. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_context_import_geoarrow_device(
    cugeo_geometry_cudf_context *, const void *geoarrow_descriptor, void **geometry,
    void *geometry_info, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_spatial_geometry_release(void *geometry);

/* GeoParquet 1.1 writer. Writes one Parquet file through libcudf's chunked
 * Parquet writer: the selected attribute columns of an optional table, in the
 * given order, then each geometry column as ISO WKB (Parquet BYTE_ARRAY,
 * encoded on device by cugeo_geometry_cuda_geometry_export_arrow_device), each directly
 * followed by its optional bbox covering column, a nullable struct of
 * float64 xmin, ymin, xmax, ymax holding the row's planar bounds (NULL for a
 * NULL or EMPTY geometry). The footer carries the GeoParquet `geo` metadata:
 * version "1.1.0", primary_column, and per geometry column encoding "WKB",
 * geometry_types (the family/dimension combinations present, e.g.
 * "Polygon Z"), bbox (the column's planar bounds, omitted when no row is
 * nonempty), edges "planar", the covering {"bbox": {"xmin": [covering,
 * "xmin"], ...}} when a covering column is named, and crs.
 *
 * GeoParquet 1.1 geometry_types admit only an optional " Z" suffix, so a
 * geometry column with any present M or ZM row is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
 * detected by the pre-pass before any output is created.
 *
 * geometry is a cugeo_geometry_cuda_geometry* of this context's CugeoGeometryCuda child context
 * (from cugeo_geometry_cudf_context_decode_wkb_device, cugeo_geometry_cudf_context_import_geoarrow_device
 * or a provider object of the borrowed child); every geometry column and the
 * attribute table have the same row count. crs, when not empty, must be a
 * well-formed JSON object or the literal null and is copied verbatim as the
 * column's crs value. An empty crs writes `"crs": null` (CRS unknown), unless
 * the column sets CUGEO_GEOMETRY_CUDF_GEOPARQUET_COLUMN_OMIT_CRS, which requires an empty
 * crs and omits the member (OGC:CRS84 by GeoParquet default). A caller must
 * only omit the member when the geometry is known to be CRS84.
 *
 * Rows are written in chunks of at most chunk_rows rows (zero means 65536);
 * each chunk is one libcudf write and therefore starts a new Parquet row group
 * whose column-chunk statistics bound the covering column, so readers can
 * prune by bbox. A chunk whose WKB payload in any column exceeds chunk_bytes
 * (zero or anything above INT32_MAX means INT32_MAX) is split in halves until
 * it fits; a single row that does not fit is CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED. Every
 * other CugeoGeometryCuda capacity failure (budget exhaustion, size overflow) is
 * returned as CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED with the SDK's message and never splits a
 * chunk. The global bounds and types are computed by a bbox pre-pass over the
 * same chunks before the file is opened.
 *
 * The output is written to a new, uniquely named temporary file in path's
 * directory (created exclusively, never through a symlink), flushed with
 * fsync and only then published. With CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_REPLACE it is
 * renamed over path; otherwise it is published without replacement
 * (renameat2 RENAME_NOREPLACE, or link then unlink where unsupported), so a
 * path created meanwhile is never overwritten and the call fails with
 * CUGEO_GEOMETRY_CUDF_IO_ERROR. Every failure removes the temporary and leaves path as it
 * was. Output names must be distinct (CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD).
 *
 * With CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_ALL_ATTRIBUTES, attribute_columns must be null
 * and every column of attributes is written in table order; otherwise
 * attribute_columns lists attribute_column_count table column ordinals.
 * Timestamp attributes keep their Parquet isAdjustedToUTC declaration; since
 * libcudf writes one declaration per file, attributes mixing adjusted and
 * local timestamps are CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.
 * The call blocks until the file is closed. libcudf writer temporaries are
 * allocated from the current device resource, not charged to the context's
 * envelopes. */
typedef uint32_t cugeo_geometry_cudf_geoparquet_write_flags;
enum {
    CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_REPLACE = 1u << 0,
    CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_ALL_ATTRIBUTES = 1u << 1
};
typedef uint32_t cugeo_geometry_cudf_geoparquet_column_flags;
enum { CUGEO_GEOMETRY_CUDF_GEOPARQUET_COLUMN_OMIT_CRS = 1u << 0 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_geoparquet_column_flags flags;
    uint32_t reserved0;
    cugeo_geometry_cudf_bytes name;
    cugeo_geometry_cudf_bytes covering_name;
    cugeo_geometry_cudf_bytes crs;
    void *geometry;
    uint64_t reserved[4];
} cugeo_geometry_cudf_geoparquet_geometry_column;
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cudf_geoparquet_write_flags flags;
    uint32_t reserved0;
    cugeo_geometry_cudf_bytes path;
    cugeo_geometry_cudf_table *attributes;
    const uint64_t *attribute_columns;
    uint64_t attribute_column_count;
    const cugeo_geometry_cudf_geoparquet_geometry_column *geometry_columns;
    uint64_t geometry_column_count;
    uint64_t primary_column;
    uint64_t chunk_rows;
    uint64_t chunk_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cudf_geoparquet_write_desc;
/* rows written; chunks is the number of libcudf writes (row groups at least);
 * wkb_bytes the total WKB payload over every geometry column. */
typedef struct {
    uint32_t struct_size;
    uint64_t rows;
    uint64_t chunks;
    uint64_t wkb_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cudf_geoparquet_write_info;
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_geoparquet_write(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_geoparquet_write_desc *,
    cugeo_geometry_cudf_geoparquet_write_info *, cugeo_geometry_cudf_diagnostic *);

/* Scans the root WKB/EWKB header of every present row of one Binary table
 * column on the device and sets dimension_mask bit d for each CugeoGeometryCuda
 * dimension d (CUGEO_GEOMETRY_CUDA_XY 0, CUGEO_GEOMETRY_CUDA_XYZ 1, CUGEO_GEOMETRY_CUDA_XYM 2, CUGEO_GEOMETRY_CUDA_XYZM 3) observed:
 * ISO type codes by thousands, EWKB by its Z/M flags. Rows too short for a
 * header or with an unknown byte order or code set bit 4. A caller uses it
 * to detect ordinates a decode would drop before it decodes. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_scan_wkb_dimensions(
    cugeo_geometry_cudf_table *, uint64_t ordinal, uint32_t *dimension_mask,
    cugeo_geometry_cudf_diagnostic *);

/* Clears the output handle, prepares the optional diagnostic, then checks
 * context/process and descriptor presence. Record validation checks
 * the descriptor header/reserved fields, the generated contract digest, counts,
 * arrays and digests; then semantic payloads and field metadata; then stage
 * topology, partitions, operation contracts and Read bindings; finally full
 * coverage and reference headers/tags. The required backend digest must
 * equal the context's or compilation returns CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH.
 * A TRANSFORM call returns CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE after structural record,
 * execution-schema and stage validation, before any row is evaluated, when
 * the image was built without coordinate transformation or the context has
 * no SRID catalog (cugeo_geometry_cudf_context_desc.crs_definitions).
 * Success deep-copies every record and byte span, builds its execution
 * schema, computes the normalized digest and mints program_identity.
 * The program retains its context; caller records may be freed on return.
 * Compile success does not promise executable admission: cugeo_geometry_cudf_execute
 * checks stage implementations and bindings and may return
 * CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE before device work. Failure leaves the output NULL
 * and consumes no caller reference. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_program_compile_records(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_program_desc *, cugeo_geometry_cudf_program **,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_program_retain(cugeo_geometry_cudf_program *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_program_release(cugeo_geometry_cudf_program *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_program_get_info(
    cugeo_geometry_cudf_program *, cugeo_geometry_cudf_program_info *, cugeo_geometry_cudf_diagnostic *);

/* Success transfers one future release(state) callback to the new owner;
 * failure consumes nothing. release is required and must not unwind. It runs
 * once on final release in the creating process, outside internal locks, on
 * an unspecified thread, after dependent work retires. A retirement failure
 * may quarantine the retained owner rather than free memory still in use.
 * The descriptor is copied; state stays live until the callback. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_external_owner_create(
    const cugeo_geometry_cudf_external_owner_desc *, cugeo_geometry_cudf_external_owner **,
    cugeo_geometry_cudf_diagnostic *);
/* Creates an owner that retains one native table and authenticates borrowed
 * column spans as aliases of that table's already-accounted input residency.
 * It is valid only for pointers returned by that table's CUDA accessors. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_create_alias_owner(
    cugeo_geometry_cudf_table *, cugeo_geometry_cudf_external_owner **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_external_owner_retain(cugeo_geometry_cudf_external_owner *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_external_owner_release(cugeo_geometry_cudf_external_owner *);

/* Clears output and prepares diagnostics, then checks context/process and
 * descriptor presence. Table metadata is checked in this order:
 * - table header/reserved fields, row/column bounds and descriptor extent;
 * - input/domain UTF-8 names, table/domain identities and column array;
 * - each column's header/reserved fields, name, nullability, type, row count,
 *   layout/value extents, validity metadata, column identities and residency;
 *   then its field ID's uniqueness. Names may repeat; column order is kept.
 * Native admission then checks context/row limits, retains physical
 * owners, inspects CUDA allocation ranges/alignment and provider objects,
 * rejects event producers and bridges stream producers. Materialization
 * validates contents (validity before present Boolean payloads), reserves
 * memory and copies or borrows buffers before metadata/handle publication.
 * Host metadata is copied. Enqueued reads of caller-owned host buffers must
 * retire before return, including failure and unwinding; failure leaves
 * caller ownership intact. On success host values may be freed on return.
 * Implementation limitation: repeated CUDA synchronization failure can leave
 * copies pending after return, violating that retirement requirement.
 * Quarantining internal state does not by itself retain caller-owned host
 * buffers.
 * The API exposes no completion handle or indication that establishes when
 * those buffers can be reused in this case.
 * CUDA columns require storage_owner and cuda; borrowed device buffers must
 * remain unchanged while the table or any dependent execution/result retains
 * them. A logical column_owner token does
 * not retain storage. Success retains the context and physical owners without
 * consuming caller references; failure publishes NULL. Rows must fit both
 * INT32_MAX and the context maximum, even for a table with zero columns. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_table_desc *, cugeo_geometry_cudf_table **,
    cugeo_geometry_cudf_diagnostic *);
/* Imports the base table through the same metadata/native checks as
 * cugeo_geometry_cudf_table_import, with provider-neutral geometry sidecars. Geometry rows
 * and row-domain tokens match the base exactly; native inspection verifies
 * provider/profile identities and the opaque object's type, device/context
 * and lifetime. storage_owner retains physical storage independently of
 * geometry_owner/version tokens. A sidecar may reuse its Binary WKB source's
 * field ID only with the same field name and nullability; other duplicate
 * IDs fail with CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD. The table retains its dependencies. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_provider_spatial(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_provider_spatial_table_desc *, cugeo_geometry_cudf_table **,
    cugeo_geometry_cudf_diagnostic *);
/* Registers an Arrow source (or a result) as a source table of this context,
 * the table cugeo_geometry_cudf_table_get_source_column_info, cugeo_geometry_cudf_table_borrow_column_cuda
 * and cugeo_geometry_cudf_table_select_source_columns read. The call blocks until every
 * normalization is complete; the table then holds no pending producer work.
 * It waits on the device at most twice per batch, or per row slice of a CPU
 * batch normalized in slices (below) and three times per slice retried, and
 * once more for the table, whatever the column count, plus the waits of the
 * blocking CugeoGeometryCuda decode of each native GeoArrow column the table keeps
 * decoded,
 * and once each time CugeoGeometryCuda refuses a batch's next GeoArrow import or
 * export for capacity while its earlier exports are held, which that wait
 * releases. The CugeoGeometryCuda import and export of a native GeoArrow column
 * are stream-ordered and make no wait of their own.
 *
 * Identity: the table owner and version and the row-domain owner and version
 * are minted here (producer metadata such as spatial-cudf.column-owner is
 * never read as identity); a result source gets a new row domain.
 *
 * Columns, in schema order, get the source and logical types of the Parquet
 * source: Boolean is unpacked to one byte per row; Int32, Int64, Float64 and
 * Date32 keep their values; UTF-8 and binary (Int32/Int64 offsets or string/binary views) become
 * text and binary whose offsets start at zero: Int64 offsets when the column
 * holds at least libcudf's LIBCUDF_LARGE_STRINGS_THRESHOLD bytes (at most and
 * by default INT32_MAX), Int32 offsets below it; Decimal32/64/128/256
 * of precision 1 to 38 and scale 0 to the precision becomes DECIMAL64 up to
 * precision 18 and DECIMAL128 above, at its scale, a decimal of that width
 * kept as it is and any other resized (a present value outside the stored
 * width, 64 bits up to precision 18 and 128 bits above, is
 * CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE; a NULL slot of a resized decimal reads as 0 and
 * is never checked); timestamp and duration seconds become milliseconds (an
 * out-of-range value is CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE), nanoseconds become
 * microseconds rounded half to even. Every other type (any other decimal,
 * such as one beyond precision 38 or with a scale above its precision, a time
 * zone the canonical types do not hold, small and unsigned integers, Float32,
 * Date64, nested, fixed-size binary, extension types other than GeoArrow) is
 * an opaque column: the source registers, and selecting the column is
 * CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Slices and validity bit offsets are applied; a
 * nullable column with nulls gets a
 * mask the table owns. A row count above INT32_MAX is
 * CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED; a non-nullable field with nulls
 * CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH; a batch whose structure differs from the
 * schema, or decreasing offsets, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH. Batches are
 * concatenated in order into storage the table owns, as
 * cugeo_geometry_cudf_table_import_arrow_finish concatenates them; every batch is read
 * during this call, so the producer holds all of them at once
 * (cugeo_geometry_cudf_table_import_arrow_begin takes them one at a time).
 *
 * Geometry: a field of a GeoArrow extension (ARROW:extension:name
 * "geoarrow.*") or named in geometries is a geometry column. Its storage
 * is Binary WKB; a native GeoArrow layout is imported
 * through CugeoGeometryCuda and exported as ISO WKB, declaring its type's family
 * and axes; in a batch of no rows it is an empty WKB column, and CugeoGeometryCuda
 * is not called. A row the import refuses (offsets that decrease or leave
 * their child, a short sequence, an unclosed ring, a non-finite coordinate
 * outside a Point)
 * is CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, for the first such column of a batch in schema
 * order, with CugeoGeometryCuda's message. When that layout is planar XY and the table has rows, the
 * WKB is then decoded once as a query decodes it
 * (cugeo_geometry_cuda_geometry_decode_wkb_device with CUGEO_GEOMETRY_CUDA_ANY,
 * CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY and the declared geometry_srid) and the table
 * keeps the decoded geometry instead of the WKB
 * (cugeo_geometry_cudf_table_get_source_geometry): CugeoGeometryCuda device memory of the
 * context, not input envelope storage. Storage still reports Binary. A
 * planar XY native layout whose CRS is unknown or names a catalog SRID
 * reports geometry_encoding "GeoArrow"; SQL catalog construction declares
 * it Geometry with that family, XY axes and fixed SRID (or SRID 0/absent SQL
 * CRS when external CRS is unspecified). A geoarrow.wkb field not named in
 * geometries whose CRS is unknown or names a catalog SRID, including a
 * result's GEOMETRY_WKB column, reports geometry_encoding "GeometryWKB";
 * SQL catalog construction declares it Geometry of every family with that
 * SRID, decoded when a query reads it.
 * Other layouts and physical WKB, a declared column and EWKB among them,
 * report "WKB" and stay Binary in SQL; one-argument ST_GeomFromWKB does not
 * inherit their declared CRS.
 * A selection exports the ISO WKB again, and cugeo_geometry_cudf_table_borrow_column_cuda
 * and the GeoParquet writer refuse it with CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. When that
 * decode fails the column keeps its WKB, as XYZ, XYM and XYZM layouts do. A result's GEOMETRY_GEOARROW column is imported as the
 * GeoArrow field its Arrow export publishes, so the table holds the
 * published values: one-part Multi rows promoted from LineString or Polygon
 * stay Multi, so ST_GeometryType and GeometryType over the table can answer
 * differently than the producing query. A GEOMETRY_GEOARROW_OR_WKB field
 * publishes no promoted row, and a result published as GEOMETRY_WKB or
 * GEOMETRY_SIDECAR keeps the producing query's types; a result's GEOMETRY_WKB
 * and GEOMETRY_GEOARROW columns take the CRS of the extension metadata their
 * export publishes. The extension metadata gives the column's CRS state and
 * JSON (cugeo::geometry::metadata::parseGeoArrowMetadata: an omitted or null crs is
 * unknown), its geometry_srid (the captured catalog's stored SRID for a
 * root EPSG or ESRI CRS object id, independently of crs_type; otherwise the
 * SRID the SQL oracle stores for a crs_type "srid" string declaration; 0 when neither
 * names a label) and its edges; the raw CRS JSON remains the declaration. Edges
 * other than planar are CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. An EWKB column whose
 * declared CRS names an EPSG code (cugeo::geometry::metadata::epsgCode) is scanned:
 * a row SRID other than 0 or that code is CUGEO_GEOMETRY_CUDF_SRID_MISMATCH.
 *
 * Refusals before any buffer is read: list_view ("+vl"), large_list_view
 * ("+vL") and dictionaries anywhere in the schema, and a device_type other
 * than CPU and CUDA, are CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE; a CUDA buffer in managed
 * memory is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE; one on another device
 * CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH; one of another CUDA context (pool memory of this
 * device is admitted) CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH; a pointer that is not device
 * memory CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH. The final variadic-size metadata buffer
 * of a CUDA string/binary view may be host memory, staged on the import
 * stream, or device memory subject to the same device/context checks.
 * Validity, view records and variadic payloads must be device memory.
 * A geometry declaration naming no column
 * or a column that is not binary, a duplicate column name, a malformed
 * GeoArrow layout or extension metadata, and a result of another context are
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH and
 * CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH. Storage the table owns is charged to the
 * context's input envelope (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED or
 * CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED when it does not fit); borrowed producer memory is
 * not. Copied batches are charged one by one as they are normalized, as
 * cugeo_geometry_cudf_table_import_arrow_append charges them. A CPU batch is normalized
 * in consecutive row slices, each the most rows whose normalization is
 * estimated to fit the device memory the context has available when it
 * starts (cugeo_geometry_cudf_device_memory_info.available_bytes), one row at least; a
 * batch that fits is one slice. A slice of several rows that fails with
 * CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED or CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED is freed and retried from
 * its first row in slices of at most half its rows; a one-row slice that
 * fails so refuses the batch. The normalization's peak is one slice's plus
 * the slices already normalized; each stored column is then assembled whole
 * beside its slices' storage, as for a source of several batches. A NULL
 * count the producer declares for a column, a native GeoArrow root's
 * included, is checked against its validity bitmap over the whole batch
 * (CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY). The table and its charge are those of a whole
 * normalization. A batch with one fault is refused with the status and
 * reason a whole normalization gives, either resource status for device
 * memory; of a batch with several faults, which one is reported may differ.
 * When the batch takes several slices, a refusal raised with a status names
 * in its message the batch row its slice starts from. Borrowed buffers must
 * not be written while the table is live. Failure leaves the output NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_arrow_table_import_desc *, cugeo_geometry_cudf_table **,
    cugeo_geometry_cudf_diagnostic *);
/* An incremental Arrow source registration: cugeo_geometry_cudf_table_import_arrow with
 * CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY over batches handed over one at a time, so the
 * producer can release each batch once its append returns. The columns,
 * geometry, identities, refusals and table are those of that call over the
 * same batches in append order.
 *
 * begin plans the columns of `descriptor->schema` and its geometry
 * declarations as cugeo_geometry_cudf_table_import_arrow does, with its refusals, and
 * retains the context; it reads no buffer and does no device work. The
 * schema stays live and unchanged until the import is finished or released.
 *
 * append reads `batch`, an exact struct ArrowDeviceArray of the schema, CPU
 * or CUDA, of the device_type of the import's first batch; `access` is its
 * CUDA access as cugeo_geometry_cudf_arrow_table_import_desc.batch_access describes it and
 * may be NULL for a CPU batch. Before any buffer is read it checks the
 * batch's structure and device, and refuses with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED a
 * batch that takes the import's rows past INT32_MAX or the context maximum.
 * It then normalizes the batch into storage the import owns, in row slices
 * as cugeo_geometry_cudf_table_import_arrow normalizes a CPU batch, and blocks until that
 * is done, waiting on the device as cugeo_geometry_cudf_table_import_arrow names for one
 * batch. append never releases
 * the batch and never reads it after returning, on success or failure: the
 * caller may release it then. The batch's normalized storage is charged to
 * the context's input envelope when append returns (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED or
 * CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED when it does not fit) and stays charged until
 * finish or release. Until its next append, finish or release the import
 * also holds the ISO WKB exports of the batch's native GeoArrow columns in
 * the context's CugeoGeometryCuda device memory.
 *
 * finish concatenates the normalized batches column by column, in append
 * order, into storage the table owns, freeing each column's batches once its
 * concatenation is enqueued: its peak is the normalized batches plus one
 * concatenated column. It then runs the EWKB SRID scans and the decode of
 * planar XY native GeoArrow columns, waiting on the device once plus the
 * CugeoGeometryCuda decode waits; returns the batches' charge; and publishes the
 * table, whose storage is charged as cugeo_geometry_cudf_table_import_arrow charges it.
 * An import of no batch publishes a table of no rows. A failed finish leaves
 * the output NULL.
 *
 * An import is OPEN after begin. A failed append or finish makes it FAILED
 * and frees its normalized batches: every later append and finish returns
 * the same status. A successful finish makes it FINISHED, where append and
 * finish are CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. Calls on one import are serialized by
 * the caller and run on the context as cugeo_geometry_cudf_table_import_arrow does;
 * between them other calls may use the context. release frees the import in
 * any state, with its normalized batches, their charge, its held GeoArrow
 * exports and its context reference, so an import abandoned between calls
 * holds nothing once released. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow_begin(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_arrow_import_begin_desc *, cugeo_geometry_cudf_arrow_import **,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow_append(
    cugeo_geometry_cudf_arrow_import *, const void *batch, const cugeo_geometry_cudf_cuda_access *access,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow_finish(
    cugeo_geometry_cudf_arrow_import *, cugeo_geometry_cudf_table **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_arrow_import_release(cugeo_geometry_cudf_arrow_import *);
/* A source table of the columns `ordinals` (in that order, each at most
 * once) of a source table over its rows [rows->first_row, rows->first_row +
 * rows->row_count), in order, counted from the source table's first row:
 * field IDs 1..count, and the source's storage, retained, not copied and not
 * charged again, except that a column holding decoded geometry
 * (cugeo_geometry_cudf_table_get_source_geometry) is exported as ISO WKB, the bytes the
 * source exported for those rows, with Int64 offsets at or above
 * libcudf's LIBCUDF_LARGE_STRINGS_THRESHOLD (at most INT32_MAX bytes), Int32
 * below. Borrow Int64 offsets with CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS. The
 * selection owns the export storage and charges it to the context input
 * envelope, one blocking
 * CugeoGeometryCuda export per such column of one or more rows. Native GeoParquet
 * also retains the original geometry, including EMPTY members that ISO WKB
 * normalizes away: a whole selection shares it, a partial selection gathers
 * it through CugeoGeometryCuda. This SDK storage is charged to the context's
 * CugeoGeometryCuda resources separately from input-envelope export storage.
 * A borrowed column
 * of the selection (cugeo_geometry_cudf_table_borrow_column_cuda) addresses the source's
 * storage from the first selected row: its values, its offsets (indices into
 * the source's chars) and the source's validity mask from that row's
 * bit_offset, which need not be byte-aligned. Represented decimals are
 * selectable, including DECIMAL128 at precision 19 to 38.
 *
 * A range of every row keeps the source's table and row-domain identities and
 * row domain. Any other range has fresh identities, and its row domain maps
 * each selected row to its row in the source's: to the source's dataset row
 * for a Parquet range or filtered read, and to its source table row
 * otherwise, as cugeo_geometry_cudf_table_copy_source_rows_host reports.
 *
 * A null rows is CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT; a record of another size returns CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT; nonzero reserved words
 * CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO; a range past the source's rows, whose end
 * overflows included, CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH. Selecting a column without a
 * native representation (including an opaque column as
 * cugeo_geometry_cudf_table_import_arrow defines it) is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE; an ordinal
 * out of range or repeated is CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT; released storage is
 * CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH. Column storage of the selection
 * is never released through cugeo_geometry_cudf_table_release_column_storage. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_select_source_columns(
    cugeo_geometry_cudf_table *, const uint64_t *ordinals, uint64_t count,
    const cugeo_geometry_cudf_parquet_row_range *rows, cugeo_geometry_cudf_table **, cugeo_geometry_cudf_diagnostic *);
/* Select geometry columns by ordinal, retaining their canonical native storage.
 * Encoded inputs decode once; ordinary attributes are not admitted. Output has
 * fresh owner/version/row identities and retains the context. Exact row family,
 * NULL/EMPTY, members, CRS and coordinates are preserved. XY Point, LineString,
 * Polygon and MultiPolygon inputs only. In columns containing LineString,
 * every MultiPolygon row must be EMPTY; Point/Polygon/MultiPolygon mixtures
 * admit nonempty MultiPolygon. Canonical source CRS metadata is retained independently of
 * the stored SRID. Unsupported profiles return CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Duplicate or
 * out-of-range ordinals return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. SDK row-state metadata
 * leases use the context host budget; exhaustion returns CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_geometry_source(
    cugeo_geometry_cudf_table *, const uint64_t *ordinals, uint64_t count,
    cugeo_geometry_cudf_table **, cugeo_geometry_cudf_diagnostic *);
/* Export one retained geometry field into independent CPU Arrow C Data records.
 * schema is ArrowSchema*, array is ArrowArray* or NULL for metadata only.
 * Point/Polygon uses native GeoArrow; lines, multipart and mixed columns use EWKB,
 * preserving all EMPTY members. The table's retained context performs export;
 * no open query/session is required. Output release callbacks are NULL on
 * failure. Source and context may be released after success. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_export_geometry_arrow(
    cugeo_geometry_cudf_table *, uint64_t ordinal, void *schema, void *array, cugeo_geometry_cudf_diagnostic *);
/* Gather columns admitted by cugeo_geometry_cudf_table_geometry_source, preserving per-column source CRS, of
 * a registered source through an
 * Arrow C Device uint64 column: rows are positional, ordered, may repeat, and
 * UINT64_MAX inserts NULL. expected binds the map to the exact table owner,
 * version, row-domain owner/version and row extent. A mismatch returns
 * CONTRACT_MISMATCH before device work. schema and array borrow live standard
 * ArrowSchema/ArrowDeviceArray records through this blocking call; the map's
 * CUDA event is waited on before reads. The caller keeps its buffers unchanged.
 * The output owns its geometry independently of the source and map. Geometry
 * family, NULL/EMPTY, members, coordinates and SRID are preserved by direct
 * adoption of the SDK gather. Row-state leases use the context host budget;
 * real exhaustion returns LIMIT_EXCEEDED. Other geometry profiles and non-geometry source columns
 * return NOT_EXECUTABLE; ordinary attributes belong to the host engine.
 * Map row counts beyond the context or libcudf limit return LIMIT_EXCEEDED
 * before buffer reads. Invalid maps return INVALID_ARGUMENT or the SDK's
 * mapped status and publish nothing. NULL output is written on every failure. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_gather_geometry(
    cugeo_geometry_cudf_table *, const cugeo_geometry_cudf_table_info *expected, const void *schema,
    const void *array, cugeo_geometry_cudf_table **, cugeo_geometry_cudf_diagnostic *);
/* Validate one immutable Arrow CUDA uint64 occurrence map against a decoded
 * XY Point/polygonal source column without reading or copying geometry. Source
 * identity/extent, Arrow layout, device and row-limit checks match gather;
 * source_ordinal out of range returns INVALID_ARGUMENT. UINT64_MAX is missing;
 * every other position must be below the original source row count, otherwise
 * TYPE_MISMATCH. NULL/EMPTY source values do not waive position checks.
 * Blocking: waits for the array's CUDA event and retires map reads on every
 * exit; records and buffers remain unchanged and live until return. Uses the
 * source context's execution stream and resource; exhaustion is a resource
 * refusal. No output or retained map storage is created. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_validate_geometry_occurrences(
    cugeo_geometry_cudf_table *, const cugeo_geometry_cudf_table_info *expected, uint64_t source_ordinal,
    const void *schema, const void *array, cugeo_geometry_cudf_diagnostic *);
/* Exact within-column factorization of retained XY Point or polygonal
 * source columns. Each output is nullable INT32:
 * NULL exactly for a NULL geometry; two non-NULL rows have equal labels iff
 * their little-endian member-preserving EWKB exports are byte-equal. EMPTY is a value;
 * coordinate/ring order and signed zero participate. Labels have no ordering,
 * cross-column/call identity or persistence guarantee. Source rows and selected
 * column names/order are preserved; the source is unchanged. The output owns
 * its scalar storage independently of the source. This blocking call uses the
 * source context's execution stream and input resource. Ordinals must be a
 * nonempty unique in-range list (INVALID_ARGUMENT otherwise). Other geometry
 * profiles or undecoded/non-geometry columns return NOT_EXECUTABLE. SDK export
 * failures retain their mapped status. No WKB is published as UTF-8. NULL
 * output is written on every failure. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_factorize_geometry(
    cugeo_geometry_cudf_table *, const uint64_t *ordinals, uint64_t count,
    cugeo_geometry_cudf_table **, cugeo_geometry_cudf_diagnostic *);
/* The source table cugeo_geometry_cudf_table_select_source_columns returns for the same
 * columns over every row, with the same column facts, declared geometry,
 * field IDs and column statuses, of zero rows: fresh table and row-domain
 * identities, no storage of the source retained, and no export, copy or
 * allocation that grows with its rows. Each column is empty in its own
 * storage; a text, binary or decoded geometry column holds one zero Int32
 * offset (4 bytes charged to the context input envelope), which its borrowed
 * view addresses. Those offsets are written in the order of the context's
 * execution stream, the producer stream of the borrowed views; the call does
 * not wait for them. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_select_source_columns_zero_rows(
    cugeo_geometry_cudf_table *, const uint64_t *ordinals, uint64_t count, cugeo_geometry_cudf_table **,
    cugeo_geometry_cudf_diagnostic *);
/* Opens a local .parquet file, or a directory whose top-level .parquet files
 * form one dataset in path order. The files must agree on the Parquet schema,
 * on every member of the GeoParquet `geo` value except each column's bbox,
 * which describes its own file (GeoParquet 1.1), and on the decoded
 * ARROW:schema: its fields (names, types, nullability, dictionary encodings,
 * children, metadata) and its schema metadata, whose `geo` entry is compared
 * as the `geo` value is and whose pyarrow `pandas` entry is compared without
 * the start, stop and step of each RangeIndex, which describe its own file's
 * rows. JSON member order and whitespace do not matter. A disagreement, or
 * malformed `geo` metadata, a `pandas` entry that is not JSON or holds a
 * malformed RangeIndex, or an ARROW:schema that does not begin with an Arrow
 * IPC Schema message in any file, is CUGEO_GEOMETRY_CUDF_IO_ERROR; an ARROW:schema field
 * type newer than the Arrow format this build decodes is
 * CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Incompatible files form a malformed source because
 * they cannot be read as one table. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_open(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_parquet_source_desc *, cugeo_geometry_cudf_parquet_source **,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_parquet_source_retain(cugeo_geometry_cudf_parquet_source *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_parquet_source_release(cugeo_geometry_cudf_parquet_source *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_info(
    cugeo_geometry_cudf_parquet_source *, cugeo_geometry_cudf_parquet_source_info *, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_column_info(
    cugeo_geometry_cudf_parquet_source *, uint64_t, cugeo_geometry_cudf_parquet_column_info *,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_metadata(
    cugeo_geometry_cudf_parquet_source *, uint64_t, cugeo_geometry_cudf_table_metadata_info *,
    cugeo_geometry_cudf_diagnostic *);
/* The stamp of dataset file file_index (path order, below
 * cugeo_geometry_cudf_parquet_source_info.file_count) taken when the source was opened. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_file_stamp(
    cugeo_geometry_cudf_parquet_source *, uint64_t file_index, cugeo_geometry_cudf_file_stamp *,
    cugeo_geometry_cudf_diagnostic *);
/* Creates a prepared geometry object (cugeo_geometry_cudf_prepared_geometry_desc). A null
 * context, descriptor, geometry or output, a field_name without a source or a
 * source without one, or a source whose row count differs from the
 * geometry's rows is CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT; a geometry of another context's
 * child or a source of another context is CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH; a source
 * column field_name does not name, or one that is neither Binary nor a
 * recognized native GeoParquet geometry column, is CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. The source's files are checked as
 * cugeo_geometry_cudf_prepared_geometry_check_source checks them. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_create(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_prepared_geometry_desc *,
    cugeo_geometry_cudf_prepared_geometry **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_prepared_geometry_retain(cugeo_geometry_cudf_prepared_geometry *);
/* The last release frees the geometry reference, the retained index and the
 * source reference the object holds, and its context reference. */
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_prepared_geometry_release(cugeo_geometry_cudf_prepared_geometry *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_get_info(
    cugeo_geometry_cudf_prepared_geometry *, cugeo_geometry_cudf_prepared_geometry_info *,
    cugeo_geometry_cudf_diagnostic *);
/* Stats every file of the object's source again: CUGEO_GEOMETRY_CUDF_IO_ERROR when one
 * cannot be read or its stamp (cugeo_geometry_cudf_file_stamp) differs from the one taken
 * when the source was opened; CUGEO_GEOMETRY_CUDF_SUCCESS for an object without a source. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_check_source(
    cugeo_geometry_cudf_prepared_geometry *, cugeo_geometry_cudf_diagnostic *);
/* Releases the retained index unless an execution holds it. *evicted_bytes
 * receives the index's footprint, as index_device_bytes reports it, when it
 * was released, else 0 (no retained index, or one an execution holds).
 * Device memory returns to the context as the index's last holder releases
 * it. When the SDK cannot report the footprint (cugeo_geometry_cuda_index_get_info fails)
 * it returns that SDK status mapped to its cugeo_geometry_cudf_status class
 * (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE for a device error), releases nothing, keeps the
 * index retained and leaves *evicted_bytes 0, which every failure does. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_evict_index(
    cugeo_geometry_cudf_prepared_geometry *, uint64_t *evicted_bytes, cugeo_geometry_cudf_diagnostic *);
/* Projections of cugeo_geometry_cudf_parquet_source_read, _read_filtered, _read_rows and
 * _plan_scan: a column the source lacks is CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. The native
 * GeoParquet encodings point, linestring, polygon, multipoint,
 * multilinestring and multipolygon read their nested columns through libcudf
 * and the CugeoGeometryCuda GeoArrow importer. Their source tables retain original
 * geometry (including typed EMPTY and EMPTY members), source axes and SRID;
 * normalization and retention are device-side. Physical layout type errors
 * are CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH; declared axes that differ from the physical
 * coordinates are CUGEO_GEOMETRY_CUDF_DATA_CONTRACT. Unsupported encodings or nonplanar edges are
 * CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE only when projected. Other LIST,
 * STRUCT or unrecognized source types, or a DECIMAL beyond precision 38, have
 * no native column representation and is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE; decimal
 * metadata outside its own precision and scale bounds is CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH.
 * A DECIMAL reads as DECIMAL64 up to precision 18 and as DECIMAL128 up to 38;
 * a present value with more digits than its declared precision, in any
 * Parquet physical type, including a BYTE_ARRAY value of any length, is
 * CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE (PostgreSQL's 22003). Only values the read decodes
 * are checked: unprojected columns, NULL slots and skipped row groups are not.
 * Other OPAQUE columns read in their libcudf representation. */
/* Complete read: one table holding every dataset row. A dataset with more
 * rows than the libcudf size_type bound or the context's maximum_rows fails
 * with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED before any I/O; read it in row ranges. Failure
 * leaves the output NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_read(
    cugeo_geometry_cudf_parquet_source *, const cugeo_geometry_cudf_parquet_projection *, cugeo_geometry_cudf_table **,
    cugeo_geometry_cudf_diagnostic *);
/* Filtered row domain. The returned table holds exactly the rows satisfying
 * the filter kind in row groups kept by the prune, in original dataset order,
 * under a fresh row-domain identity distinct from any complete read of the
 * same source. Each row keeps its original dataset row ordinal (zero-based,
 * across files in dataset order), observable through
 * cugeo_geometry_cudf_table_copy_source_rows_host. Exception: a prune without a filter kind
 * (CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_NONE) that prunes no row group is a complete read,
 * exactly as cugeo_geometry_cudf_parquet_source_read (same row limit, no row domain;
 * cugeo_geometry_cudf_table_copy_source_rows_host reports CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH), with
 * selected_rows == source_row_count, row_groups_read == row_groups_total and
 * row_groups_pruned == 0. Otherwise a row filter's column is read over the
 * kept row groups, and then the projected columns of the row groups holding
 * a selected row are decoded, each in consecutive batches: each batch is the
 * most of those row groups, one at least, whose read is estimated to fit the
 * device memory the context has available when it starts
 * (cugeo_geometry_cudf_device_memory_info.available_bytes) and whose rows fit the
 * libcudf size_type bound, and a read whose row groups fit is one batch. The
 * dataset may hold any number of rows; a selection of more rows than the
 * libcudf size_type bound or the context's maximum_rows fails with
 * CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED. The decode's device peak is one batch's pages and
 * columns, plus the rows kept so far, plus one more column of the kept rows
 * while several batches are joined. The estimate leaves out libcudf's reader
 * workspace, which the retry covers: a batch of several row groups that
 * fails with CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED or CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED is freed and
 * retried in batches of at most half its row groups; a one-row-group batch
 * that fails so refuses the read. The table, its row order and the info
 * counters are those of one batch. Failure leaves the output NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_read_filtered(
    cugeo_geometry_cudf_parquet_source *, const cugeo_geometry_cudf_parquet_projection *,
    const cugeo_geometry_cudf_parquet_row_filter *, cugeo_geometry_cudf_table **,
    cugeo_geometry_cudf_parquet_filtered_read_info *, cugeo_geometry_cudf_diagnostic *);
/* Row-range read: exactly the dataset rows described by range (see
 * cugeo_geometry_cudf_parquet_row_range), decoding only overlapping row groups. The
 * dataset files must be unchanged since the source was opened. Failure
 * leaves the output NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_read_rows(
    cugeo_geometry_cudf_parquet_source *, const cugeo_geometry_cudf_parquet_projection *,
    const cugeo_geometry_cudf_parquet_row_range *, cugeo_geometry_cudf_table **,
    cugeo_geometry_cudf_parquet_range_read_info *, cugeo_geometry_cudf_diagnostic *);
/* Plans a bounded scan of a projection (see cugeo_geometry_cudf_parquet_scan_request).
 * info->chunk_count always receives the planned chunk count; ranges are
 * written only when capacity >= chunk_count, otherwise CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
 * is returned. ranges may be null only when capacity is 0. A dataset with no
 * rows plans zero chunks. Planning reads only the footers parsed at open. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_plan_scan(
    cugeo_geometry_cudf_parquet_source *, const cugeo_geometry_cudf_parquet_projection *,
    const cugeo_geometry_cudf_parquet_scan_request *, cugeo_geometry_cudf_parquet_row_range *ranges,
    uint64_t capacity, cugeo_geometry_cudf_parquet_scan_plan_info *, cugeo_geometry_cudf_diagnostic *);
/* Column records use the Parquet column layout. DBF fields come first, in
 * file order, named by their header names transcoded to UTF-8; the last
 * column is the geometry, named "geometry" (a DBF field of that name,
 * compared ASCII-case-insensitively, is CUGEO_GEOMETRY_CUDF_IO_ERROR at open). Its
 * source/logical type is BINARY with is_geometry 1, geometry_encoding
 * "Shapefile", the family mask and axes implied by the .shp shape type and
 * SRID 0; it has no byte representation and is materialized only by
 * cugeo_geometry_cudf_shapefile_source_decode_geometry.
 * DBF typing: N with 0 decimals and width <= 9 is INT32, <= 18 INT64;
 * otherwise N is DECIMAL(width - (decimals ? 1 : 0), decimals), stored as
 * DECIMAL64 up to precision 18 and DECIMAL128 up to 38 (wider is opaque).
 * F is FLOAT64, correctly rounded; a value with more than 19 significant
 * digits or a decimal exponent beyond +-19 (+-22 on the exact fast path) is a
 * data error rather than an approximation. D is DATE32 (CUGEO_GEOMETRY_CUDF_TYPE_DATE),
 * L BOOLEAN, C TEXT (transcoded to UTF-8; a value ends
 * at its first NUL and is trimmed of spaces at both ends). A C field wider
 * than 255 bytes keeps the width's high byte in the decimal-count byte
 * (Clipper/FoxPro); that reading is used only when the plain one does not
 * add up to the record length. Every other field type is opaque. All DBF columns are
 * nullable: a blank or '*'-filled numeric, a blank or zero date, '?' or a
 * blank logical and an empty trimmed text are NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_open(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_shapefile_source_desc *,
    cugeo_geometry_cudf_shapefile_source **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_shapefile_source_retain(cugeo_geometry_cudf_shapefile_source *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_shapefile_source_release(cugeo_geometry_cudf_shapefile_source *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_get_info(
    cugeo_geometry_cudf_shapefile_source *, cugeo_geometry_cudf_shapefile_source_info *,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_get_column_info(
    cugeo_geometry_cudf_shapefile_source *, uint64_t, cugeo_geometry_cudf_parquet_column_info *,
    cugeo_geometry_cudf_diagnostic *);
/* Reads the projected DBF fields of every live record into one scanner table
 * with the Parquet read contract (field IDs 1..n in projection order, one
 * fresh table/row-domain identity). column_count may be 0, which yields a
 * zero-column table carrying only the live row count and identities. The
 * .dbf record area is staged to the device and the live-row map and every
 * value are derived there; a malformed value is CUGEO_GEOMETRY_CUDF_IO_ERROR naming the
 * live row and field. Projecting the geometry
 * column, an opaque field, or a character field under an UNSUPPORTED
 * codepage is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Failure leaves the output NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_read(
    cugeo_geometry_cudf_shapefile_source *, const cugeo_geometry_cudf_parquet_projection *, cugeo_geometry_cudf_table **,
    cugeo_geometry_cudf_diagnostic *);
/* Decodes the .shp geometry of every live record on the device through
 * cugeo_geometry_cuda_geometry_decode_shapefile_device on this source's context. kind is a
 * CUGEO_GEOMETRY_CUDA_POINT/REGION/ANY layout kind; identity is an exact
 * cugeo_geometry_cuda_geometry_identity v1 record and geometry_info a cugeo_geometry_cuda_geometry_info
 * v1 record from the linked SDK. The .dbf deletion flags are staged in
 * read_chunk_bytes chunks to build the device-resident live-record selection
 * the SDK consumes. The call is blocking: the staged bytes are released
 * before it returns. Failures map as for
 * cugeo_geometry_cudf_context_decode_wkb_device (a malformed record names its live row).
 * Under CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED (cugeo_geometry_cudf_decode_rejections, one byte per
 * live row) a malformed record decodes as a NULL row
 * (CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED); a record over a hole-assignment work
 * bound still fails. The records decode as without the option; only when
 * that decode fails with a malformed record do they decode again under
 * CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED, writing one status byte per live row, then
 * run one more kernel and one 16-byte read.
 * On success geometry receives one caller reference; release it only through
 * cugeo_geometry_cudf_spatial_geometry_release. Failure leaves geometry NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_decode_geometry(
    cugeo_geometry_cudf_shapefile_source *, uint32_t kind, const void *identity,
    cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections *rejections,
    void **geometry, void *geometry_info, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_open(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_osm_pbf_source_desc *,
    cugeo_geometry_cudf_osm_pbf_source **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_osm_pbf_source_retain(cugeo_geometry_cudf_osm_pbf_source *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_osm_pbf_source_release(cugeo_geometry_cudf_osm_pbf_source *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_get_info(
    cugeo_geometry_cudf_osm_pbf_source *, cugeo_geometry_cudf_osm_pbf_source_info *, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_get_column_info(
    cugeo_geometry_cudf_osm_pbf_source *, uint64_t, cugeo_geometry_cudf_parquet_column_info *, cugeo_geometry_cudf_diagnostic *);
/* Projection selects ordinary fields only. A null range selects every row;
 * a range selects dense source positions, with zero rows permitted. Optional
 * geometry supplies all three SDK identity/geometry/info records. Coordinates
 * are planar XY longitude/latitude, SRID 4326. other_relations attributes are
 * usable; demanding collection geometry is NOT_EXECUTABLE. The call blocks
 * on the context stream. Returned tables and geometry outlive the source.
 * Output handles are cleared on failure; geometry_info changes only on success.
 * CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED retains malformed assembled WKB with its selected
 * occurrence and TYPE_MISMATCH rejection; zero options decode strictly.
 * Blob/protobuf/string-table/framing failures remain fatal. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_read(
    cugeo_geometry_cudf_osm_pbf_source *, const cugeo_geometry_cudf_parquet_projection *,
    const cugeo_geometry_cudf_parquet_row_range *, uint32_t geometry_kind,
    const void *geometry_identity, cugeo_geometry_cudf_decode_options geometry_options,
    cugeo_geometry_cudf_decode_rejections *geometry_rejections, cugeo_geometry_cudf_table **, void **geometry,
    void *geometry_info, cugeo_geometry_cudf_diagnostic *);

CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_open(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_filegdb_source_desc *,
    cugeo_geometry_cudf_filegdb_source **, cugeo_geometry_cudf_diagnostic *);

CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_open(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_kml_source_desc *, cugeo_geometry_cudf_kml_source **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_kml_source_retain(cugeo_geometry_cudf_kml_source *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_kml_source_release(cugeo_geometry_cudf_kml_source *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_get_info(
    cugeo_geometry_cudf_kml_source *, cugeo_geometry_cudf_kml_source_info *, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_get_column_info(
    cugeo_geometry_cudf_kml_source *, uint64_t, cugeo_geometry_cudf_parquet_column_info *, cugeo_geometry_cudf_diagnostic *);
/* Ordinary projected columns and optional source-owned Geometry share source
 * row occurrences in [first_row, first_row+row_count); null range means all.
 * Geometry has SRID 4326, longitude/latitude and optional altitude, preserved
 * part/ring order and NULL/EMPTY. No altitude-mode or terrain evaluation runs.
 * An identity, geometry and geometry_info are either all present or all absent.
 * Geometry uses the existing CugeoGeometryCuda kind/identity/info records via void
 * pointers. Demanded collections/unsupported geometry are NOT_EXECUTABLE;
 * malformed XML or coordinates are IO_ERROR. Geometry is never decoded for
 * an ordinary-only projection. Outputs own their storage independently of
 * the source handle, and are complete on the context execution stream.
 * CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED retains recoverable coordinates (IO_ERROR) and
 * WKB (TYPE_MISMATCH) per occurrence with NATIVE_STATUS encoding. XML text,
 * namespace/framing, unsupported geometry and source failures remain fatal.
 * Zero options decode strictly. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_read(
    cugeo_geometry_cudf_kml_source *, const cugeo_geometry_cudf_parquet_projection *, const cugeo_geometry_cudf_parquet_row_range *,
    uint32_t geometry_kind, const void *identity, cugeo_geometry_cudf_decode_options geometry_options,
    cugeo_geometry_cudf_decode_rejections *geometry_rejections, cugeo_geometry_cudf_table **,
    void **geometry, void *geometry_info, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_open(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_geopackage_source_desc *, cugeo_geometry_cudf_geopackage_source **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_geopackage_source_retain(cugeo_geometry_cudf_geopackage_source *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_geopackage_source_release(cugeo_geometry_cudf_geopackage_source *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_get_info(
    cugeo_geometry_cudf_geopackage_source *, cugeo_geometry_cudf_geopackage_source_info *, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_get_column_info(
    cugeo_geometry_cudf_geopackage_source *, uint64_t, cugeo_geometry_cudf_parquet_column_info *, cugeo_geometry_cudf_diagnostic *);
/* Projected typed scalars and optional XY Geometry for dense row occurrences.
 * A null row range selects all; count=0 selects zero. The identity's SRID must
 * match the resolved catalog authority, independently of local header SRS IDs.
 * Known CRS without an EPSG authority refuses demanded geometry. NULL/EMPTY,
 * row/part/ring order and copied coordinates are preserved. Ordinary-only reads
 * do not interpret geometry. Valid unsupported records/geometry return
 * NOT_EXECUTABLE; malformed records/WKB return IO_ERROR; actual allocation or
 * extent refusals use the resource statuses. Geometry uses the SDK records
 * through void pointers, all present or all absent. Outputs own their storage,
 * use the context resource/stream and are complete at return. Output handles
 * clear on failure and geometry_info changes only on success.
 * CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED retains isolated malformed BLOB/header/WKB and
 * EMPTY-consistency rows with IO_ERROR rejections and NULL placeholders.
 * Rowid/record framing, schema/CRS, unsupported meaning and source/resource
 * failures remain fatal. Zero options decode strictly. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_read(
    cugeo_geometry_cudf_geopackage_source *, const cugeo_geometry_cudf_parquet_projection *, const cugeo_geometry_cudf_parquet_row_range *,
    uint32_t geometry_kind, const void *identity, cugeo_geometry_cudf_decode_options geometry_options,
    cugeo_geometry_cudf_decode_rejections *geometry_rejections, cugeo_geometry_cudf_table **,
    void **geometry, void *geometry_info, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_filegdb_source_retain(cugeo_geometry_cudf_filegdb_source *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_filegdb_source_release(cugeo_geometry_cudf_filegdb_source *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_get_info(
    cugeo_geometry_cudf_filegdb_source *, cugeo_geometry_cudf_filegdb_source_info *, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_get_column_info(
    cugeo_geometry_cudf_filegdb_source *, uint64_t, cugeo_geometry_cudf_parquet_column_info *, cugeo_geometry_cudf_diagnostic *);
/* One bounded row selection serves attributes and optional canonical geometry.
 * The projection selects ordinary fields only; geometry has no raw-byte
 * representation. A geometry request supplies all of geometry, identity and
 * info, with the linked SDK's records; kind is ANY, POINT or REGION. No request
 * uses kind=0 and null geometry outputs. Coordinates are never transformed.
 * Text is SQL text: a demanded value with U+0000 is IO_ERROR; Binary preserves
 * every byte. Unrepresentable timestamp values are DATETIME_VALUE_OUT_OF_RANGE; extents
 * are LIMIT_EXCEEDED and real allocation exhaustion retains its typed class.
 * Unsupported demanded kinds are refused before device staging. Changed
 * components fail IO_ERROR before publication; no transaction is promised.
 * The call is blocking on the context's stream, including failure retirement.
 * Published tables/geometry own their storage past source release. A caller
 * cancels batching by making no further read and releasing its source; already
 * published batches stay valid. Handle outputs are cleared on failure;
 * geometry_info is written only on success. With CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED,
 * geometry_rejections is required and recoverable malformed geometry retains
 * its selected row as a NULL placeholder with an IO_ERROR rejection. The
 * caller must retain that rejection until value demand is settled. Bounds,
 * unsupported meaning, source changes and resource failures remain fatal.
 * Zero options require a null rejection output and keep strict decode. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_read(
    cugeo_geometry_cudf_filegdb_source *, const cugeo_geometry_cudf_parquet_projection *,
    const cugeo_geometry_cudf_filegdb_selection *, uint32_t geometry_kind,
    const void *geometry_identity, cugeo_geometry_cudf_decode_options geometry_options,
    cugeo_geometry_cudf_decode_rejections *geometry_rejections, cugeo_geometry_cudf_table **, void **geometry,
    void *geometry_info, cugeo_geometry_cudf_diagnostic *);

CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_open(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_flatgeobuf_source_desc *,
    cugeo_geometry_cudf_flatgeobuf_source **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_flatgeobuf_source_retain(cugeo_geometry_cudf_flatgeobuf_source *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_flatgeobuf_source_release(cugeo_geometry_cudf_flatgeobuf_source *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_get_info(
    cugeo_geometry_cudf_flatgeobuf_source *, cugeo_geometry_cudf_flatgeobuf_source_info *,
    cugeo_geometry_cudf_diagnostic *);
/* Column records use the Parquet column layout. Header columns come first,
 * in header order, then the geometry column "geometry": BINARY with
 * is_geometry 1, geometry_encoding "FlatGeobuf", the header family mask and
 * axes, geometry_srid max(srid, 0), geometry_crs the info crs and
 * bbox_prunable 1 when the file is indexed. It has no byte representation
 * and is materialized only as the geometry of cugeo_geometry_cudf_flatgeobuf_source_read.
 * Property typing (nullable per the header column): Bool is BOOLEAN; Byte,
 * UByte, Short, UShort and Int are INT32 (widened exactly); UInt and Long are
 * INT64; ULong is INT64 with each value range-checked (a value above
 * INT64_MAX is a data error, never wrapped); Float (widened exactly) and
 * Double are FLOAT64; String and Json are TEXT; DateTime is TEXT holding the
 * stored ISO 8601 string unparsed (FlatGeobuf datetimes may mix offsets and
 * zone-less values, which no single PostgreSQL timestamp type represents);
 * Binary is BINARY. The source_type records the FlatGeobuf width (INT8,
 * UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64, FLOAT32, FLOAT64,
 * BOOL8, TEXT, BINARY). */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_get_column_info(
    cugeo_geometry_cudf_flatgeobuf_source *, uint64_t, cugeo_geometry_cudf_parquet_column_info *,
    cugeo_geometry_cudf_diagnostic *);
/* Reads the selected features once: the projected properties into one
 * scanner table and, on request, their geometry, both from one staging.
 *
 * Staging: the selected features are read on the host and copied to the
 * device. The row count must fit the context's maximum_rows (and the
 * libcudf size_type bound) and the staged bytes its input_device_bytes;
 * otherwise CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, checked before the features are read
 * whenever the header count or the index determines them (a full scan of a
 * file whose header count is 0, unknown, is bounded by its bytes first and
 * its walked count after).
 *
 * Properties: one scanner table with the Parquet read contract (field IDs
 * 1..n in projection order, one fresh table/row-domain identity);
 * column_count may be 0. Every value is located and decoded on the device;
 * a malformed feature or value is CUGEO_GEOMETRY_CUDF_IO_ERROR. A feature carrying its
 * own column schema is CUGEO_GEOMETRY_CUDF_IO_ERROR. Projecting the geometry column is
 * CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.
 *
 * Geometry: requested by a non-null geometry, which then needs
 * geometry_identity and geometry_info (all three null, geometry_kind and decode_flags 0,
 * otherwise). It is decoded on the device through
 * cugeo_geometry_cuda_geometry_decode_flatgeobuf_device on this source's context.
 * geometry_kind is a CUGEO_GEOMETRY_CUDA_POINT/REGION/ANY layout kind; geometry_identity
 * is an exact cugeo_geometry_cuda_geometry_identity v1 record and geometry_info a
 * cugeo_geometry_cuda_geometry_info v1 record from the linked SDK. With decode_flags 0,
 * identity SRID 0
 * decodes without binding the header CRS (the SRID-0 result of a
 * one-argument ST_GeomFromWKB). Under a nonzero identity, a recognized
 * positive EPSG label must match it: a known contradiction is
 * CUGEO_GEOMETRY_CUDF_SRID_MISMATCH (22023), a match decodes, and absent CRS inherits the
 * declaration. Valid non-EPSG/WKT metadata whose numeric identity the source
 * cannot establish is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE (MissingCapability, 0A000), not
 * evidence of a contradiction. Numeric labels are compared without CRS
 * normalization or coordinate transformation. Malformed header FlatBuffer
 * structure and non-UTF-8 WKT selected as info.crs cause CUGEO_GEOMETRY_CUDF_IO_ERROR at
 * open; parsing does not validate WKT syntax.
 * CUGEO_GEOMETRY_CUDF_SOURCE_GEOMETRY_EXPLICIT_SRID overrides the header CRS instead:
 * no header numeric identity is required or compared.
 * SDK failures map as for
 * cugeo_geometry_cudf_context_decode_wkb_device; the SDK reports a GeometryCollection,
 * curve or t/tm file and a family outside kind as CUGEO_GEOMETRY_CUDA_UNSUPPORTED.
 * Under an Unknown header CUGEO_GEOMETRY_CUDA_ANY admits Point mixed with regions in the
 * region layout; strict CUGEO_GEOMETRY_CUDA_POINT or CUGEO_GEOMETRY_CUDA_REGION refuses that mix.
 * The geometry is decoded before the properties are
 * read. On success geometry receives one caller reference; release it only
 * through cugeo_geometry_cudf_spatial_geometry_release. Failure leaves the table output
 * and geometry NULL.
 *
 * Row errors name "feature F (selected row R)": the file-order feature
 * ordinal and its row in the selection.
 *
 * geometry_options and geometry_rejections apply to the geometry decode and
 * need a geometry request. Under CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED
 * (cugeo_geometry_cudf_decode_rejections, one byte per selected row) a malformed feature
 * geometry decodes as a NULL row (CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED); a feature the
 * SDK reports as CUGEO_GEOMETRY_CUDA_UNSUPPORTED and a CRS contradiction still fail, as
 * does a malformed feature or value the properties read reports. The
 * geometry decodes as without the option; only when that decode fails with
 * a malformed feature does it decode again under CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED,
 * then run one more kernel and one 16-byte read.
 *
 * The call is blocking: the staged features are released before it
 * returns. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_read(
    cugeo_geometry_cudf_flatgeobuf_source *, const cugeo_geometry_cudf_parquet_projection *,
    const cugeo_geometry_cudf_flatgeobuf_selection *, uint32_t geometry_kind,
    cugeo_geometry_cudf_source_geometry_decode_flags decode_flags,
    const void *geometry_identity, cugeo_geometry_cudf_decode_options geometry_options,
    cugeo_geometry_cudf_decode_rejections *geometry_rejections, cugeo_geometry_cudf_table **,
    void **geometry, void *geometry_info, cugeo_geometry_cudf_diagnostic *);
/* Opens a CSV source. The file is read from disk once into a transient
 * device buffer. Its record structure is checked first
 * (cugeo_geometry_cuda_csv_structure_device): a record whose field count differs from the
 * header's, a quoted field still open at the end of the file, text after a
 * closing quote, or a record starting with a bare carriage return is
 * CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, whose diagnostic names the first such record as a
 * 0-based data row (or the header) and its byte offset. libcudf's CSV
 * reader then reads the buffer, every column as text, so no value is
 * converted by libcudf; empty fields (quoted or not) are NULL and no other
 * spelling is. Column names come from the header row; duplicate names, a
 * missing declared geometry column and a geometry_name collision are
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, and a file that cannot be read is CUGEO_GEOMETRY_CUDF_IO_ERROR.
 *
 * Attribute column types are decided from the whole column,
 * deterministically, after trimming each value's leading and trailing ASCII
 * whitespace (space, \t, \n, \v, \f, \r, as PostgreSQL's int8 and float8
 * input do, so "  5" is the integer 5):
 *   TEXT    an all-NULL column; any value with a leading zero before another
 *           digit ("007", "-01", "00.5"; a lone "0" or "-0" is a number);
 *           any integer-looking value ([+-]?digits) beyond int64, whether
 *           the other values are integers or decimals; any value that is
 *           not a number;
 *   INT64   every non-NULL value an optionally signed decimal integer within
 *           int64;
 *   FLOAT64 every non-NULL value a decimal number that
 *           cugeo_geometry_cuda_decimal_parse_binary64_device accepts as finite.
 * Declared geometry columns are not inferred: a WKT/HEX_WKB column is TEXT,
 * and a POINT_XY ordinate column is FLOAT64 when the exact parser accepts
 * every non-NULL value, TEXT otherwise.
 *
 * INT64 and FLOAT64 columns are converted once, at open, and only their
 * typed values stay resident (8 bytes per row plus the validity bitmap);
 * TEXT columns keep the text libcudf produced (the characters plus 4 or 8
 * offset bytes per row and the bitmap), header row included. The resident
 * bytes are admitted to the context input envelope until the source's final
 * release; the file is not read again. Failure leaves the output NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_open(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_csv_source_desc *, cugeo_geometry_cudf_csv_source **,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_csv_source_retain(cugeo_geometry_cudf_csv_source *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_csv_source_release(cugeo_geometry_cudf_csv_source *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_get_info(
    cugeo_geometry_cudf_csv_source *, cugeo_geometry_cudf_csv_source_info *, cugeo_geometry_cudf_diagnostic *);
/* Column records use the Parquet column layout (all columns nullable). The
 * geometry column is BINARY with is_geometry 1, geometry_encoding "CSV", the
 * declared SRID, and family mask Point with XY/XYZ axes for POINT_XY (0 and 0,
 * decided per decode, otherwise); it has no byte representation. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_get_column_info(
    cugeo_geometry_cudf_csv_source *, uint64_t, cugeo_geometry_cudf_parquet_column_info *,
    cugeo_geometry_cudf_diagnostic *);
/* Copies the projected attribute columns into one scanner table with the
 * Parquet read contract (field IDs 1..n in projection order, fresh table and
 * row-domain identities): the INT64/FLOAT64 values converted at open, TEXT as
 * the file's text. Every read is a device copy of the resident columns (a
 * scanner table owns its columns exclusively); nothing is parsed again.
 * Projecting the geometry column is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Failure leaves the
 * output NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_read(
    cugeo_geometry_cudf_csv_source *, const cugeo_geometry_cudf_parquet_projection *, cugeo_geometry_cudf_table **,
    cugeo_geometry_cudf_diagnostic *);
/* Builds the geometry of every row on the device (see the modes above).
 * kind is a CUGEO_GEOMETRY_CUDA_POINT/REGION/ANY layout kind (POINT_XY admits POINT and
 * ANY); identity is an exact cugeo_geometry_cuda_geometry_identity v1 record whose srid
 * must equal the declared SRID unless decode_flags includes
 * CUGEO_GEOMETRY_CUDF_SOURCE_GEOMETRY_EXPLICIT_SRID, which overrides declared and encoded
 * labels; geometry_info a cugeo_geometry_cuda_geometry_info v1
 * record from the linked SDK; report is optional. The decode fails closed:
 * a rejected row fails the call naming the lowest rejected row, mapped as
 * for cugeo_geometry_cudf_context_decode_wkb_device. Without EXPLICIT_SRID, an EWKT/EWKB
 * SRID contradicting a nonzero declaration is CUGEO_GEOMETRY_CUDF_SRID_MISMATCH; final
 * typed row evidence of an encoded SRID an undeclared uniform SRID-0
 * decode cannot retain selects CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE (SQLSTATE 0A000).
 * An unrepresentable ordinate (POINT_XY) is CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH.
 *
 * Under CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED (cugeo_geometry_cudf_decode_rejections, one byte per
 * row) a rejected row decodes as a NULL row: a POINT_XY row with a rejected
 * ordinate as a NULL Point (CUGEO_GEOMETRY_CUDA_DECIMAL_ADMIT_REJECTED), a WKT row
 * rejected as malformed text (CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED) and a hex WKB row
 * rejected as a malformed record (CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED). Capability gaps
 * and SRID contradictions still fail, and report is the report of the call
 * without the option. A WKT column decodes as without the option; only when
 * that decode fails with malformed text does it decode again under
 * CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED. A decode that rejects a row then runs one more
 * kernel and one 16-byte read; one that rejects none runs as without the
 * option.
 *
 * On success geometry receives one caller reference; release it only
 * through cugeo_geometry_cudf_spatial_geometry_release. A source without geometry is
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. Failure leaves geometry NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_decode_geometry(
    cugeo_geometry_cudf_csv_source *, uint32_t kind, cugeo_geometry_cudf_source_geometry_decode_flags decode_flags,
    const void *identity, cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections *rejections,
    void **geometry, void *geometry_info, cugeo_geometry_cudf_csv_geometry_report *report,
    cugeo_geometry_cudf_diagnostic *);
/* Column records use the Parquet column layout, one row per Feature in
 * document order. When any Feature has an "id", the first column is "id";
 * then one column per top-level property name in first-appearance order;
 * the last column is "geometry". A property named "geometry", or "id" while
 * Features carry ids, is CUGEO_GEOMETRY_CUDF_IO_ERROR at open (property names are
 * otherwise unique per Feature: a repeated name is a framing defect). Each
 * property column is typed from the JSON values of all its rows: only
 * strings is TEXT (unescaped UTF-8), only integers within int64 is INT64,
 * integers and fractions with at least one fraction (all finite as binary64,
 * integers beyond int64 included) are FLOAT64, only true/false is BOOLEAN,
 * and a column no row sets (absent or null everywhere) is TEXT. Every other
 * mix (string and number, number and boolean, an object or array, integers
 * beyond int64 with no fraction, a number beyond binary64) is a type
 * conflict: the column is OPAQUE and projecting it is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
 * naming the column. The id column follows the same rules. Absent, null and
 * empty properties give NULLs; every property column is nullable. The
 * geometry column is BINARY with is_geometry 1, geometry_encoding "GeoJSON",
 * family mask 0 (decided per row at decode), XY|XYZ axes and SRID 4326; it
 * has no byte representation and is materialized only by
 * cugeo_geometry_cudf_geojson_source_decode_geometry. FLOAT64 properties are converted
 * from their source text by the cugeo-geometry-cuda decimal parser, correctly
 * rounded (bit-identical to strtod), as are coordinates. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_open(
    cugeo_geometry_cudf_context *, const cugeo_geometry_cudf_geojson_source_desc *,
    cugeo_geometry_cudf_geojson_source **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_geojson_source_retain(cugeo_geometry_cudf_geojson_source *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_geojson_source_release(cugeo_geometry_cudf_geojson_source *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_get_info(
    cugeo_geometry_cudf_geojson_source *, cugeo_geometry_cudf_geojson_source_info *, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_get_column_info(
    cugeo_geometry_cudf_geojson_source *, uint64_t, cugeo_geometry_cudf_parquet_column_info *,
    cugeo_geometry_cudf_diagnostic *);
/* Copies the projected id/property columns of every Feature into one
 * scanner table with the Parquet read contract (field IDs 1..n in
 * projection order, one fresh table/row-domain identity). column_count may
 * be 0 (a zero-column table carrying the Feature count). Projecting the
 * geometry or an OPAQUE column is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Failure leaves the
 * output NULL. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_read(
    cugeo_geometry_cudf_geojson_source *, const cugeo_geometry_cudf_parquet_projection *, cugeo_geometry_cudf_table **,
    cugeo_geometry_cudf_diagnostic *);
/* Decodes every Feature's "geometry" (null is a NULL row) through
 * cugeo_geometry_cuda_geometry_decode_geojson_device with the framed row spans, on this
 * source's context. kind is a CUGEO_GEOMETRY_CUDA_POINT/REGION/ANY layout kind; identity
 * is an exact cugeo_geometry_cuda_geometry_identity v1 record whose srid must be 4326
 * (RFC 7946: GeoJSON is OGC CRS84 whether or not a "crs" member names it;
 * SRID 0 is CUGEO_GEOMETRY_CUDF_DATA_CONTRACT and any other CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, with no
 * override) and
 * geometry_info a cugeo_geometry_cuda_geometry_info v1 record from the linked SDK.
 * Failures map as for cugeo_geometry_cudf_context_decode_wkb_device (a rejected row names
 * its Feature; a row "crs" other than CRS84 is CUGEO_GEOMETRY_CUDF_SRID_MISMATCH). A
 * redundant CRS84 member changes nothing but the informational
 * CUGEO_GEOMETRY_CUDF_GEOJSON_DOCUMENT_CRS84 flag. On success
 * geometry receives one caller reference; release it only through
 * cugeo_geometry_cudf_spatial_geometry_release. Failure leaves geometry NULL.
 * Under CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, malformed Features decode as NULL
 * and are reported separately in rejections; capability, CRS and descriptor
 * failures still fail the call. Genuine NULL and EMPTY rows are not rejected. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_decode_geometry(
    cugeo_geometry_cudf_geojson_source *, uint32_t kind, const void *identity,
    cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections *rejections,
    void **geometry, void *geometry_info, cugeo_geometry_cudf_diagnostic *);
/* Copies the strictly increasing original dataset row ordinals of a table
 * produced by cugeo_geometry_cudf_parquet_source_read_filtered or
 * cugeo_geometry_cudf_parquet_source_read_rows, or the source rows of a selection with a
 * row domain (cugeo_geometry_cudf_table_select_source_columns). *count always receives
 * the table row count; rows are written only when capacity >= *count, otherwise
 * CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED is returned. rows may be null only when capacity is 0.
 * Tables without a filtered or range row domain report
 * CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_copy_source_rows_host(
    cugeo_geometry_cudf_table *, uint64_t *rows, uint64_t capacity, uint64_t *count,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_info(
    cugeo_geometry_cudf_table *, cugeo_geometry_cudf_table_info *, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_column_info(
    cugeo_geometry_cudf_table *, uint64_t, cugeo_geometry_cudf_table_column_info *, cugeo_geometry_cudf_diagnostic *);
/* The source facts of one column of a source table, as
 * cugeo_geometry_cudf_parquet_source_get_column_info states them for a Parquet source:
 * types, geometry declaration, CRS state and JSON, and edges. Bytes are
 * borrowed from the table. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_source_column_info(
    cugeo_geometry_cudf_table *, uint64_t, cugeo_geometry_cudf_parquet_column_info *, cugeo_geometry_cudf_diagnostic *);
/* Retain a source column's canonical SDK geometry and copy its SDK info.
 * A column not stored solely as native geometry returns *geometry=NULL. geometry_info and
 * decode_report point to initialized linked-SDK records. has_decode_report is
 * 1 only when a genuine WKB decode produced the source; otherwise the report
 * is untouched. present_family_mask contains actual present root families,
 * zero for all-NULL or zero rows. Direct adoption/gather never fabricates provenance.
 * A successful nonnull geometry transfers one SDK reference to the caller.
 * Invalid records, missing source metadata or ordinal return INVALID_ARGUMENT. */
typedef struct {
    uint32_t struct_size;
    uint32_t kind;
    uint32_t flags;
    int32_t srid;
    uint32_t has_decode_report;
    uint32_t present_family_mask;
    uint64_t reserved[2];
} cugeo_geometry_cudf_source_geometry_info;
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_source_geometry(
    cugeo_geometry_cudf_table *, uint64_t ordinal, cugeo_geometry_cudf_source_geometry_info *,
    void **geometry, void *geometry_info, void *decode_report,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_metadata(
    cugeo_geometry_cudf_table *, uint64_t, cugeo_geometry_cudf_table_metadata_info *, cugeo_geometry_cudf_diagnostic *);
/* Borrows a column of a source table (a file-source read or Arrow source
 * registration), including a cugeo_geometry_cudf_table_select_source_columns selection.
 * Ordinary tables created by cugeo_geometry_cudf_table_import are not source tables.
 * A null table or view output, a table from another process, missing source
 * metadata or an out-of-range ordinal is CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT.
 * Output record size and view_flags are checked before the table:
 * see cugeo_geometry_cudf_table_cuda_column_view for offset opt-in and flag errors.
 * CPU-only stub calls that reach the runtime return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;
 * wrapper output, diagnostic record and flag checks still apply.
 * A column without a native representation (including an opaque column as
 * cugeo_geometry_cudf_table_import_arrow defines it), or held only as decoded geometry,
 * is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE; released storage is CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH.
 * Read decoded columns through cugeo_geometry_cudf_table_get_source_geometry, or select
 * them through cugeo_geometry_cudf_table_select_source_columns, whose contract specifies
 * storage retention and ISO WKB export.
 * The borrow transfers no ownership. Retain the table for the complete
 * borrow; layout, pointer lifetime and producer stream follow
 * cugeo_geometry_cudf_table_cuda_column_view. Storage release invalidates earlier views as
 * cugeo_geometry_cudf_table_release_column_storage specifies. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_borrow_column_cuda(
    cugeo_geometry_cudf_table *, uint64_t, cugeo_geometry_cudf_table_cuda_column_view *,
    cugeo_geometry_cudf_diagnostic *);
/* Frees the device storage of one Binary column of a table returned by a
 * Parquet source read, keeping its rows, schema and identities. It is meant
 * for WKB columns once cugeo_geometry_cudf_context_decode_wkb_device (a blocking call) has
 * returned. The caller's handle must be the table's only reference (no
 * retained handle, alias owner, import or execution may reach it), otherwise
 * CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH. Views borrowed earlier from the column become
 * invalid, later borrows of it fail with CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, and
 * cugeo_geometry_cudf_table_get_info reports owned_device_bytes without it. The bytes return
 * to the context input envelope and are written to *released_bytes. Native
 * geometry-only columns have no releasable Binary storage and return
 * CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Ordinary Binary columns in a mixed native/WKB
 * Parquet table retain this release contract. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_table_release_column_storage(
    cugeo_geometry_cudf_table *, uint64_t ordinal, uint64_t *released_bytes,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_table_retain(cugeo_geometry_cudf_table *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_table_release(cugeo_geometry_cudf_table *);

/* Clears output and prepares diagnostics, then checks context/program/process,
 * descriptor header/arrays, nonzero identities, result-contract shape, exact
 * program identity and input element metadata. Native stage-plan and binder
 * admission follows, checking stage implementation contracts before live
 * input binding. A compiled program may fail here with CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.
 * Next, execution preflight binds live input tables to the program, checks
 * the four envelopes in INPUT/SPATIAL/RELATIONAL/EXPORT order, matches the
 * exact parameter name/type inventory and payloads, compares result-contract/
 * seal digests, and validates result fields, row-domain identities and known
 * row counts. Final executability checks cover the admitted stages and
 * delivery mode before device work. Missing, extra or stale inputs fail; an
 * input of a read_id no Read has, or a missing Read, is CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
 * two inputs of one read_id CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, and an input whose
 * input_id is not its Read's source CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH.
 * Descriptor arrays/bytes stay live and unchanged through the call; native
 * bindings retain their tables. Success publishes one result reference that
 * retains its context, columns and completion state. Releasing the caller's
 * context, program or table references does not invalidate that result.
 * Failure leaves output NULL and consumes no caller reference. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_execute(
    cugeo_geometry_cudf_context *, cugeo_geometry_cudf_program *, const cugeo_geometry_cudf_execute_desc *,
    cugeo_geometry_cudf_result **, cugeo_geometry_cudf_diagnostic *);
/* Executes a program whose stream->input_ordinal input arrives in chunks
 * (see cugeo_geometry_cudf_table_chunk_stream) and whose partitioned inputs (partitions[0,
 * partition_count), distinct inputs, see cugeo_geometry_cudf_table_partition_stream)
 * arrive in partitions. stream may be NULL when partition_count is nonzero.
 * Only programs whose physical execution reduces the streamed input into
 * mergeable state admit streaming; the input must be the streamed
 * (point-side) input of such an execution, otherwise CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH
 * is returned before any device work. A partitioned input must reach,
 * through row-local stages, only one side of an INNER SPATIAL_JOIN under any
 * predicate, whose other side may be an upstream join's pairs; one side of
 * an ST_DWithin LEFT, SEMI or ANTI SPATIAL_JOIN that is not its preserved
 * side and whose other side is no upstream join's pairs; the preserved
 * region side of a LEFT Point x region SPATIAL_JOIN whose other side is no
 * upstream join's pairs; or the target side
 * of a KNN_JOIN whose query side is no upstream join's pairs. An input
 * partitioned under a SPATIAL_JOIN or KNN_JOIN is read by no other
 * partitioned consumer; the other
 * side of such a SPATIAL_JOIN, and the constant side of a CONSTANT_JOIN
 * whose row side is partitioned, derive from no stage that reads a
 * partitioned input.
 * Otherwise CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE before any device work. Each frame of such
 * a stage's other input (the join's other side, the KNN query side) is
 * joined with or searched against every
 * partition in turn; a KNN_JOIN ranks each query row's k nearest across
 * every partition before it emits a pair, and keeping candidate target rows
 * of partitions whose geometry decodes in different layouts is
 * CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE when observed. The SPATIAL_JOIN's partitioned side
 * is the grid of a Point x Point ST_DWithin join or, in an INNER join, the
 * region side of a Point x region join: operands observed as any other
 * family pair are CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE with reason
 * CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL when observed, and the join may run
 * with that input resident.
 * Resident inputs, prepared indexes and aggregate state persist across
 * chunks, and the result is finalized once after the last chunk. The result
 * is identical to cugeo_geometry_cudf_execute over the concatenated inputs. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_execute_streamed(
    cugeo_geometry_cudf_context *, cugeo_geometry_cudf_program *, const cugeo_geometry_cudf_execute_desc *,
    const cugeo_geometry_cudf_table_chunk_stream *stream,
    const cugeo_geometry_cudf_table_partition_stream *partitions, uint64_t partition_count,
    cugeo_geometry_cudf_result **, cugeo_geometry_cudf_diagnostic *);

/* Executes a program over complete inputs and returns its result as a stream
 * of bounded batches, published before the whole result exists. Admission is
 * CPU-only, before any device work: the program streams its result when its
 * RESULT stage folds the pages of a pair join (SPATIAL_JOIN, EQUI_JOIN,
 * KNN_JOIN) through row-local stages, or reads through PROJECT and FILTER
 * a SORT that folds them (the sort completes before the first batch), and
 * no RESULT field is GEOMETRY_GEOARROW of geometry_type 0 (a type the rows
 * would decide after the stream's schema is fixed); any other program is
 * CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE and runs through cugeo_geometry_cudf_execute. The execution runs in
 * cugeo_geometry_cudf_result_stream_next and cugeo_geometry_cudf_result_stream_close, on a thread of the
 * stream's own that enters the context's CUDA context; it never runs between
 * those calls. chunk_read_limit bounds the retained device bytes of each
 * batch (cugeo_geometry_cudf_result_info.retained_device_bytes), as libcudf's chunked
 * readers bound each chunk: a batch holds as many rows as fit it, and at least
 * one row even when that row alone exceeds it; 0 leaves the batches as the
 * plan breaks them (a page of the join, or a slice of the sorted rows sized as
 * the join's pages are). The stream retains the context, program and input tables until
 * it ends, fails or is closed, and then frees the execution's state; the
 * handle lives until its last release, and the last release of a stream that
 * is still OPEN closes it. Calls on one stream are serialized by the caller;
 * retain, release and get_info run on any thread of the creating process.
 * The execution runs as a call on its context only inside next(),
 * export_arrow_schema() and close(): calls on the context between them (on
 * a batch, or another execution) do not run concurrently with it. The device
 * memory such calls still hold when the execution resumes is not available
 * to it; a page or batch it can then no longer fit fails the stream with
 * CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED or CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_execute_result_stream(
    cugeo_geometry_cudf_context *, cugeo_geometry_cudf_program *, const cugeo_geometry_cudf_execute_desc *,
    uint64_t chunk_read_limit, cugeo_geometry_cudf_result_stream **, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_result_stream_retain(cugeo_geometry_cudf_result_stream *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_result_stream_release(cugeo_geometry_cudf_result_stream *);
/* The next batch: CUGEO_GEOMETRY_CUDF_SUCCESS with *batch a result the caller owns one
 * reference to, or with *batch NULL once every row was published (again on
 * every later call). A batch is a result of its own: every batch has the
 * same columns and Arrow schema (cugeo_geometry_cudf_result_export_arrow_schema) but for
 * the column owner and version identities, which are each batch's own; it
 * has at least one row unless the whole result is empty (then one zero-row
 * batch), and stays valid after the stream is closed or released. Unordered results promise the
 * multiset of rows; a sorted result publishes its rows in order. The batches
 * the caller still holds count against the context's device memory beside the
 * execution: when another batch is to be built while batches are held and the
 * context cannot fit one as large as the largest published, the call fails
 * with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, which ends the stream, and
 * info.error_held_device_bytes names them (a stream with no batch left to
 * build ends normally whatever the caller holds); a row that does not fit
 * the device memory alone is CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED. Any failure ends the
 * stream (FAILED): every later call returns the same status, and no row is
 * published twice. A CLOSED stream is CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_stream_next(
    cugeo_geometry_cudf_result_stream *, cugeo_geometry_cudf_result **batch, cugeo_geometry_cudf_diagnostic *);
/* Cancels the work not yet done and frees the execution's state before it
 * returns; batches already returned stay valid. Idempotent; an ENDED or
 * FAILED stream becomes CLOSED. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_stream_close(cugeo_geometry_cudf_result_stream *, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_stream_get_info(
    cugeo_geometry_cudf_result_stream *, cugeo_geometry_cudf_result_stream_info *, cugeo_geometry_cudf_diagnostic *);
/* The stream's Arrow schema, as cugeo_geometry_cudf_result_export_arrow_schema exports a
 * zero-row result of the program's RESULT columns under the same options:
 * every batch's schema under those options equals it but for the column
 * owner and version identities, which are each batch's own. On a stream that has not started, the call starts the
 * execution and builds the schema before any stage runs; it runs no join.
 * When a RESULT field's srid_source is CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS, the stream
 * agrees the field's SRID per published frame, before building that
 * frame's batches, and builds the schema once every such field has one
 * (the execution runs up to that frame), else at the end: the schema and
 * every batch name the SRID of the first frame with a non-NULL row of the
 * field, 0 when there is none, and a later frame whose non-NULL rows carry
 * another SRID fails the stream with CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. The batches of
 * earlier frames, whose rows of the field are all NULL, wait in the stream
 * and are returned in order once the SRID is agreed; they count against
 * the context's device memory as held batches do, a next batch that cannot
 * fit beside them fails the stream with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, and close
 * releases them. A
 * FAILED stream before its schema was built returns its error; a CLOSED
 * stream is CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. The live root retains its source until
 * released, as cugeo_geometry_cudf_result_export_arrow_schema's. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_stream_export_arrow_schema(
    cugeo_geometry_cudf_result_stream *, const cugeo_geometry_cudf_arrow_export_options *, struct ArrowSchema *,
    cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_result_retain(cugeo_geometry_cudf_result *);
CUGEO_GEOMETRY_CUDF_API void cugeo_geometry_cudf_result_release(cugeo_geometry_cudf_result *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_get_info(
    cugeo_geometry_cudf_result *, cugeo_geometry_cudf_result_info *, cugeo_geometry_cudf_diagnostic *);
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_get_host_layout(
    cugeo_geometry_cudf_result *, cugeo_geometry_cudf_host_table_layout *, cugeo_geometry_cudf_diagnostic *);
/* Borrows device buffers without copying or charging them again. consumer
 * names this result's exact device/context/identity and an explicit stream
 * in that context. The stream waits for result completion before this call
 * succeeds. The lease retains the result and view metadata; keep that stream
 * live and submit every read before successful lease release. On failure the
 * lease output is NULL and the view payload is cleared. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_borrow_cuda(
    cugeo_geometry_cudf_result *, const cugeo_geometry_cudf_cuda_consumer *, cugeo_geometry_cudf_table_view *,
    cugeo_geometry_cudf_result_lease **, cugeo_geometry_cudf_diagnostic *);
/* Caller-serialized release records consumer completion and synchronizes its
 * stream before destroying the lease and its view. On failure the lease
 * remains live for retry; a quarantined context can prevent retirement.
 * Final release must not race with active use of the lease. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_lease_release(
    cugeo_geometry_cudf_result_lease *, cugeo_geometry_cudf_diagnostic *);
/* Copies the columns selected by destination field_id, in destination order,
 * into caller-owned host buffers sized by cugeo_geometry_cudf_result_get_host_layout.
 * The row count matches the result; zero selected columns preserves it.
 * An unknown field_id returns CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH before copying.
 * Validates all descriptors, exact extents and nonoverlap before copying;
 * caller pointer fields are never rewritten. NULL payloads are deterministic
 * and do not read undefined device values. Preparation failures leave buffers
 * unchanged; after copying starts, a later failure leaves contents unspecified
 * and transfers no device ownership. The call waits for its copies; if both
 * event and stream retirement fail, destination storage must remain live
 * because a device copy may still write it. Export staging is charged against
 * the result's per-export ceiling and the context, separately from input and
 * retained result storage. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_to_host(
    cugeo_geometry_cudf_result *, cugeo_geometry_cudf_mutable_host_table_desc *, cugeo_geometry_cudf_diagnostic *);
/* Export the same schema as cugeo_geometry_cudf_result_export_arrow_device with the same
 * options, from result metadata. Allocates host schema storage only: no device array, device
 * buffers, export-memory reservation, events or stream work. Formats,
 * nullability and field metadata follow the device export contract below.
 * The live schema root retains the result and its context until released
 * through ArrowSchema.release; it stays valid after the caller releases the
 * result. Release runs on any thread of the creating process; in another
 * process it is a no-op. A failure publishes no live root. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_export_arrow_schema(
    cugeo_geometry_cudf_result *, const cugeo_geometry_cudf_arrow_export_options *, struct ArrowSchema *,
    cugeo_geometry_cudf_diagnostic *);
/* Schema and device array release independently, in either order.
 * sync_event is the address of stable retained storage containing a cudaEvent_t
 * value; libcudf casts it to cudaEvent_t const* and dereferences it. Both the
 * storage and event live until ArrowDeviceArray.array.release runs. The array
 * root holds a reference to the result (and so its context) until it is
 * released; the schema root holds only its own host storage, stays valid
 * after the array, the result and its context are released, and keeps no
 * device memory live while a consumer holds it or never releases it.
 * A child the consumer moves out of the array root, as the Arrow C data
 * interface allows, keeps the export's device storage, its event and the
 * result until that child is released too: the last of the array root and the
 * moved children to be released frees them. The array root's release
 * releases each child still in it through that child's release callback.
 * Bound export (a consumer): consumer_stream is a stream of the result's
 * context, or CU_STREAM_LEGACY for that context's legacy default stream from
 * any thread; NULL and CU_STREAM_PER_THREAD are CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. The
 * consumer stream waits on sync_event before this returns, and the array
 * root's release synchronizes that stream; the stream must stay live until
 * then. A release bound to CU_STREAM_LEGACY waits for the work queued before
 * it on every blocking stream of the context, per-thread default streams
 * included. A child moved out of the root and released after it is unbound:
 * the consumer completes its reads of that child before releasing it, and its
 * release names no consumer stream. A consumer stream that is capturing is
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT before any work. Unbound export (consumer NULL, as the Arrow PyCapsule
 * protocol): the consumer waits on sync_event itself and completes every
 * read of the buffers before it releases the array; the release synchronizes
 * sync_event, not the consumer's streams. The export and its releases run
 * in relaxed stream-capture mode, so a capture of another stream is not
 * invalidated. Releases run on any thread of the creating process; in another
 * process they are no-ops.
 * Options (cugeo_geometry_cudf_arrow_export_options, NULL for the defaults) with a
 * struct_size other than this header's are
 * CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, nonzero reserved members CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO and
 * another decimal_width CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, before any work.
 * Arrow formats by logical type: Boolean "b" (a packed bitmap the export
 * allocates), Int32 "i", Int64 "l", Float64 "g", Decimal "d:p,s,64" or
 * "d:p,s" as the options' decimal_width selects, Date
 * "tdD", Timestamp "tsm:"/"tsu:" ("UTC" appended when adjusted), Duration
 * "tDm"/"tDu", Text and Numeric "U", Binary and Geometry "Z"; a
 * GEOMETRY_GEOARROW Geometry is the GeoArrow native type of its
 * geometry_type: a Point a struct ("+s") of non-nullable binary64 children
 * x, y[, z][, m], every other family that struct nested in non-nullable
 * large lists ("+L") named vertices, rings, points, linestrings or polygons
 * as GeoArrow names them. A zero-row offsets column gets an export-owned
 * one-entry offsets buffer, and a Decimal the options widen an export-owned
 * decimal128 buffer; every other buffer aliases the result's. Every
 * field carries the spatial-cudf.field-id, column-owner and column-version
 * metadata; Numeric adds spatial-cudf.logical-type=numeric, a
 * GEOMETRY_SIDECAR field spatial-cudf.geometry-encoding=ewkb, a GEOMETRY_WKB
 * field the geoarrow.wkb extension type and a GEOMETRY_GEOARROW field the
 * geoarrow.point, geoarrow.linestring, geoarrow.polygon, geoarrow.multipoint,
 * geoarrow.multilinestring or geoarrow.multipolygon extension type, each
 * with extension metadata {"crs":"<srid>","crs_type":"srid"} when the
 * program field's srid is nonzero and "{}" otherwise. The nested children of a GEOMETRY_GEOARROW field live as
 * long as the root that holds the field. */
CUGEO_GEOMETRY_CUDF_API cugeo_geometry_cudf_status cugeo_geometry_cudf_result_export_arrow_device(
    cugeo_geometry_cudf_result *, const cugeo_geometry_cudf_cuda_consumer *, const cugeo_geometry_cudf_arrow_export_options *,
    struct ArrowSchema *, struct ArrowDeviceArray *, cugeo_geometry_cudf_diagnostic *);

#ifdef __cplusplus
}
#endif
#endif
