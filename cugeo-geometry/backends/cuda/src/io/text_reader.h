// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>

/* Private CUDA bridge types shared by the plan-then-emit text geometry
 * readers (WKT, GeoJSON). Every reader follows the same design. A
 * row-parallel planning pass validates every row completely (grammar,
 * dimensions, cardinality, family admission, ring closure and binary64
 * overflow) and counts its {parts, rings, vertices}; each ordinate is
 * converted by the workspace-free fast paths (Clinger, then Eisel-Lemire)
 * and a row with any token they decline is marked for the exact pass. Those
 * rows are compacted with CUB and resolved one per thread with a
 * shared-memory workspace, which proves every such token converges and
 * decides ring closure exactly. One CUB exclusive scan turns the counts into
 * offsets; a single host read of the contiguous totals+status tail then sizes
 * the exact output. Emission writes the normalized layout (each ordinate
 * token's byte position in its coordinate slot), converts the slots in place
 * with the fast paths, compacts the slots they decline with CUB, and converts
 * those one per thread exactly.
 *
 * Rows address one character buffer through row_width:
 *   4 or 8: an Arrow/libcudf strings column, rows+1 signed byte offsets of
 *           that width, with an optional LSB-first validity bitmap;
 *   16:     rows {begin, end} pairs of uint64_t byte positions (spans, which
 *           may be in any order and may overlap), without a bitmap.
 *
 * Normalized layout (families use the WKB codes 1..6):
 *   Point layout: one four-slot [x, y, z, m] record per row.
 *   Region layout: row_parts[rows+1], part_rings[parts+1],
 *     ring_coordinates[rings+1], four slots per vertex, as the WKB decoder
 *     lays it out. LineString is one part holding one open sequence;
 *     Polygon one part of closed rings; MultiPolygon one part per polygon;
 *     MultiPoint one part per point, each one sequence of one vertex;
 *     MultiLineString one part per line string, each one open sequence. An
 *     EMPTY member of a Multi row is a part with no sequence, as in the WKB
 *     decoder, and a row is EMPTY exactly when it holds no vertex.
 *     Unused ordinate slots hold 0.0 (XYM leaves z at 0.0).
 *
 * kind is CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION or CUGEO_GEOMETRY_CUDA_ANY as in the public
 * descriptors, with the WKB decoder's family admission: CUGEO_GEOMETRY_CUDA_POINT admits
 * Point, CUGEO_GEOMETRY_CUDA_REGION the other five families and CUGEO_GEOMETRY_CUDA_ANY all six (a
 * Point/region mix is the caller's column-level decision).
 *
 * Row status codes are shared: 0 NULL, 1 VALID, 2 EMPTY, and rejections from
 * 16 with the numbering of CUGEO_GEOMETRY_CUDA_WKT_ROW_* (each format adds its own codes
 * above 26). */

typedef struct {
    uint64_t parts, rings, vertices;
} cugeo_geometry_cuda_cpp_text_counts;

/* Placed immediately after counts[rows] (the scanned totals), so one 80-byte
 * read returns the whole planning packet, which ends before refusal_error.
 * Error slots hold the bitwise complement of (row << 8 | code) combined with
 * atomicMax: zero means none, otherwise the lowest row (then lowest code)
 * wins. */
typedef struct {
    uint64_t offset_error;      /* a present row's offsets leave [0, chars_bytes] */
    uint64_t row_error;         /* first rejected present row and its status */
    uint64_t rejected_rows;
    uint64_t exact_rows;        /* rows planning sent to the exact pass */
    uint64_t exact_slots;       /* ordinates of those rows the fast paths decline:
                                   an upper bound on emission's exact slots */
    uint32_t family_mask;       /* 1 << (family-1) over admitted present rows;
                                   NULL rows contribute nothing (as for WKB) */
    uint32_t axes_mask;         /* 1 << dimension over every emitted row (NULL and
                                   rejected rows are XY); zero only for no rows */
    uint32_t present_axes_mask; /* 1 << dimension over admitted present rows */
    uint32_t present_point_axes_mask; /* the same over admitted Point rows */
    uint64_t refusal_error;     /* first row rejected as a capability gap or a CRS
                                   mismatch, not as malformed text: SRID_MISMATCH
                                   (GeoJSON: CRS), GEOMETRY_COLLECTION or
                                   UNSUPPORTED_FAMILY */
    uint64_t refusal_rows;
} cugeo_geometry_cuda_cpp_text_status;

/* Largest item count (rows+1) the {parts,rings,vertices} struct scan admits:
 * INT_MAX tiles of at least 32 items. */
#define CUGEO_GEOMETRY_CUDA_CPP_TEXT_SCAN_COUNT_LIMIT ((uint64_t)2147483647u * 32u)

/* The row status value for rows whose row_width addressing leaves the
 * character buffer (CUGEO_GEOMETRY_CUDA_WKT_ROW_BAD_OFFSETS and its GeoJSON twin). */
#define CUGEO_GEOMETRY_CUDA_CPP_TEXT_ROW_BAD_OFFSETS 25u

/* One in-place CUB exclusive scan over counts. count <= the limit above. */
extern "C" int cugeo_geometry_cuda_cpp_text_scan_scratch(uint64_t count, uint64_t* bytes, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_text_exclusive_scan(
    cugeo_geometry_cuda_cpp_text_counts* values, uint64_t count, void* scratch, uint64_t scratch_bytes,
    void* stream, uint64_t* primitive_calls);
/* Emission scratch for vertices and the planning packet's exact_slots bound
 * (256-byte aligned). The same for every format. */
extern "C" int cugeo_geometry_cuda_cpp_text_emit_scratch(uint64_t vertices, uint64_t exact_slots, uint64_t* bytes, void* stream);
/* Planning scratch for rows (the exact pass's row compaction). */
extern "C" int cugeo_geometry_cuda_cpp_text_plan_scratch(uint64_t rows, uint64_t* bytes, void* stream);
