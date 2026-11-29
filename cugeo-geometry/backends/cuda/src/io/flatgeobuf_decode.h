// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>

/* Private CUDA bridge for FlatGeobuf geometry decode. Every pointer is device
 * resident in the current context and every operation is submitted to stream.
 *
 * data holds size-prefixed Feature FlatBuffers and offsets[row] the byte
 * offset of row's uint32 size prefix. Nothing in data is trusted: every
 * FlatBuffer offset, vtable and vector is bounds-checked against its feature
 * (flatgeobuf_decode.cu), and every multi-byte load is unaligned-safe.
 *
 * The normalized output is the provider's private layout: four binary64 slots
 * per vertex, uint64 row_parts/part_rings/ring_coordinates, one state,
 * dimension and WKB family code per row (the FlatGeobuf GeometryType codes 1..6
 * equal the WKB family codes).
 *
 * status holds one uint32 CUGEO_GEOMETRY_CUDA_FGB_ROW_* code per row. The structural scan
 * writes every row; the emit passes raise a row's code with atomicMax.
 * evidence->error holds the bitwise complement of (row << 8 | code) combined
 * with atomicMax, so zero means no failure and the lowest failing row (then
 * the lowest code) wins. Rows must be below 2^56. */
typedef struct {
    const uint8_t* data;
    uint64_t bytes;
    const uint64_t* offsets;
    uint64_t rows;
    uint32_t geometry_type; /* header GeometryType 0..6 */
    uint32_t dimension;     /* CUGEO_GEOMETRY_CUDA_XY..CUGEO_GEOMETRY_CUDA_XYZM */
    uint32_t kind;          /* requested CUGEO_GEOMETRY_CUDA_POINT/REGION/ANY (row admission) */
    uint32_t reserved;
    const uint8_t* null_rows; /* null, or one byte per row: nonzero reads the row
                                 as a feature without a geometry, unread */
} cugeo_geometry_cuda_cpp_fgb_column;

typedef struct {
    uint64_t parts, rings, vertices;
} cugeo_geometry_cuda_cpp_fgb_counts;

/* Placed immediately after counts[rows] so one read returns the scanned totals
 * and the evidence. family_mask is the CUGEO_GEOMETRY_CUDA_FAMILY_* union of decoded rows
 * (NULL rows add no family); axes_mask the CUGEO_GEOMETRY_CUDA_AXES_MASK_* union of row
 * dimensions (decoded rows the header dimension, NULL rows XY). */
typedef struct {
    uint64_t error;
    uint32_t family_mask, axes_mask;
} cugeo_geometry_cuda_cpp_fgb_evidence;

/* Per-ring source: absolute byte offsets in data of the ring's first x, z and
 * m (UINT64_MAX when absent) and the ring's row. */
typedef struct {
    uint64_t xy, z, m, row;
} cugeo_geometry_cuda_cpp_fgb_source;

/* Largest item count (rows+1) the {parts,rings,vertices} CUB scan admits:
 * INT_MAX tiles of at least 32 items, as for the WKB decoder. */
#define CUGEO_GEOMETRY_CUDA_CPP_FGB_SCAN_COUNT_LIMIT ((uint64_t)2147483647u * 32u)

/* Structural validation of every row: writes status[rows], counts[rows+1]
 * (counts[rows] = 0, the scan endpoint; Point rows count zero) and ORs the
 * family of every decoded row into evidence->family_mask and every row's
 * dimension (NULL rows XY) into evidence->axes_mask. Checks everything
 * but XY finiteness of non-Point rows, which the vertex pass checks. */
extern "C" int cugeo_geometry_cuda_cpp_fgb_scan_rows(const cugeo_geometry_cuda_cpp_fgb_column* column, cugeo_geometry_cuda_cpp_fgb_counts* counts,
                                       uint32_t* status, cugeo_geometry_cuda_cpp_fgb_evidence* evidence, void* stream,
                                       uint64_t* launches);
extern "C" int cugeo_geometry_cuda_cpp_fgb_scan_scratch(uint64_t count, uint64_t* bytes, void* stream);
/* One in-place CUB exclusive scan over the {parts,rings,vertices} struct. */
extern "C" int cugeo_geometry_cuda_cpp_fgb_exclusive_scan(cugeo_geometry_cuda_cpp_fgb_counts* values, uint64_t count, void* scratch,
                                            uint64_t scratch_bytes, void* stream, uint64_t* primitive_calls);
/* Point layout: requires a successful scan. Writes coordinates, states and
 * dimensions. */
extern "C" int cugeo_geometry_cuda_cpp_fgb_emit_points(const cugeo_geometry_cuda_cpp_fgb_column* column, double* coordinates,
                                         uint8_t* states, uint8_t* dimensions, void* stream,
                                         uint64_t* launches);
/* Region layout: requires a successful scan and the exclusive scan of counts.
 * A row pass writes states, dimensions, families, the three offset arrays and
 * one source per ring; a vertex-parallel pass then gathers the ordinates and
 * checks XY finiteness. A NULL row holds no part, is XY and takes family
 * null_family: pass null_family (geometry/region_layout.h) of the scan's
 * family_mask and the family the column publishes without a present row. */
extern "C" int cugeo_geometry_cuda_cpp_fgb_emit_regions(
    const cugeo_geometry_cuda_cpp_fgb_column* column, const cugeo_geometry_cuda_cpp_fgb_counts* counts, double* coordinates,
    uint8_t* states, uint8_t* dimensions, uint8_t* families, uint64_t* row_parts, uint64_t* part_rings,
    uint64_t parts, uint64_t* ring_coordinates, uint64_t rings, uint64_t vertices,
    cugeo_geometry_cuda_cpp_fgb_source* sources, uint32_t* status, cugeo_geometry_cuda_cpp_fgb_evidence* evidence, uint8_t null_family,
    void* stream, uint64_t* launches);
/* Sets null_rows[row] to 1 for each row whose status is a malformed feature: a
 * failure other than UNSUPPORTED_TYPE, UNSUPPORTED_ORDINATE,
 * FAMILY_NOT_REQUESTED and CAPACITY. Other bytes keep their value. */
extern "C" int cugeo_geometry_cuda_cpp_fgb_malformed_rows(const uint32_t* status, uint64_t rows, uint8_t* null_rows, void* stream,
                                            uint64_t* launches);
/* Narrows the uint32 statuses into the caller's byte-per-row output, skipping
 * the rows `skip` (null, or one byte per row) marks nonzero. */
extern "C" int cugeo_geometry_cuda_cpp_fgb_export_status(const uint32_t* status, uint64_t rows, const uint8_t* skip, uint8_t* out,
                                           void* stream, uint64_t* launches);
