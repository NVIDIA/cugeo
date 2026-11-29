// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>

/* Private CUDA bridge for Shapefile geometry decode. Every pointer is device
 * resident in the current context and every operation is submitted to stream.
 *
 * records holds three uint64 words per row: the byte offset of the record
 * header in shp, the content length in bytes (both from the .shx) and the
 * expected one-based record number. Kernels read the .shp bytes in place,
 * with unaligned-safe loads, and write the provider's normalized layout:
 * four binary64 slots per vertex, uint64 row_parts/part_rings/ring_coordinates,
 * one state, dimension and WKB family code per row.
 *
 * status holds one uint32 CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_* code per row. The row scan
 * (or the Point pass) writes every row; later phases raise a row's code with
 * atomicMax. evidence->error holds the bitwise complement of (row << 8 | code)
 * combined with atomicMax, so zero means no failure and the lowest failing
 * row (then the lowest code) wins. Rows must be below 2^56. */
typedef struct {
    const uint8_t* shp;
    uint64_t shp_bytes;
    const uint64_t* records;
    uint64_t rows;
    int32_t shape_type; /* the file's shape type */
    uint32_t base;      /* 0 Null, 1 Point, 3 PolyLine, 5 Polygon, 8 MultiPoint */
    uint32_t z, m;      /* Z shape type; M shape type */
    const uint8_t* null_rows; /* null, or one byte per row: nonzero reads the row's
                                 record as a Null record without inspecting it */
} cugeo_geometry_cuda_cpp_shp_column;

typedef struct {
    uint64_t parts, rings, vertices;
} cugeo_geometry_cuda_cpp_shp_counts;

/* Placed immediately after counts[rows] so one read returns the scanned totals
 * and the evidence. family_mask is the CUGEO_GEOMETRY_CUDA_FAMILY_* union over non-NULL
 * rows; axes_mask the 1 << dimension union over every row (a NULL row is XY)
 * and present_axes_mask that over non-NULL rows; parts is the polygon part
 * total. spans is at least the record area plus one when the selected
 * records' in-bounds byte spans (8-byte header plus content, overlap counted
 * each time) exceed the record area shp_bytes - 100, and their exact total
 * otherwise: spans > shp_bytes - 100 refuses the column. */
typedef struct {
    uint64_t error;
    uint64_t parts;
    uint32_t family_mask, axes_mask;
    uint32_t selection; /* nonzero: the record selection is invalid */
    uint32_t present_axes_mask;
    uint64_t spans;
} cugeo_geometry_cuda_cpp_shp_evidence;

/* The family (WKB code) a region-layout file of base type `base` publishes
 * with no present row: MultiPoint, LineString, else Polygon. */
static inline uint32_t cugeo_geometry_cuda_cpp_shp_default_family(uint32_t base) {
    return base == 8 ? 4u : base == 3 ? 2u : 3u;
}

/* Per-row record geometry: absolute byte offsets of the XY, Z and M arrays and
 * of parts[] (0 = absent), the row's dimension, and present = 0 for a Null
 * record. */
typedef struct {
    uint64_t xy, z, m, parts;
    uint32_t dimension, present;
} cugeo_geometry_cuda_cpp_shp_source;

/* Largest item count (rows+1, rings+1) the struct scans admit: INT_MAX tiles
 * of at least 32 items, as for the WKB decoder. */
#define CUGEO_GEOMETRY_CUDA_CPP_SHP_SCAN_COUNT_LIMIT ((uint64_t)2147483647u * 32u)

/* Builds column->records (three words per row) from the .shx entries (two
 * words per .shx record: byte offset and content bytes) and the optional
 * device selection (rows zero-based record indices, strictly increasing and
 * below entry_count). A row violating the selection rule gets an all-zero
 * triple (it then reports CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_BOUNDS) and sets
 * evidence->selection. Adds each row's span within shp_bytes (100 <= shp_bytes
 * < 2^48) to evidence->spans. */
extern "C" int cugeo_geometry_cuda_cpp_shp_select_records(const uint64_t* entries, uint64_t entry_count, const uint64_t* selection,
                                            uint64_t rows, uint64_t shp_bytes, uint64_t* records,
                                            cugeo_geometry_cuda_cpp_shp_evidence* evidence, void* stream, uint64_t* launches);
/* Point files (base 1, or Null in the Point layout): one pass writes
 * coordinates, states, dimensions and statuses. */
extern "C" int cugeo_geometry_cuda_cpp_shp_points(const cugeo_geometry_cuda_cpp_shp_column* column, double* coordinates,
                                    uint8_t* states, uint8_t* dimensions, uint32_t* status,
                                    cugeo_geometry_cuda_cpp_shp_evidence* evidence, void* stream, uint64_t* launches);
/* Region files: validates every record (including its parts[] array) and
 * writes counts[rows+1] (counts[rows] = 0, the scan endpoint), sources[rows]
 * and statuses. Polygon rows count rings and vertices only; their parts are
 * decided by cugeo_geometry_cuda_cpp_shp_emit_polygons. When evidence->spans exceeds the
 * record area, no row reads its parts[] array and every row counts zero. */
extern "C" int cugeo_geometry_cuda_cpp_shp_scan_rows(const cugeo_geometry_cuda_cpp_shp_column* column, cugeo_geometry_cuda_cpp_shp_counts* counts,
                                       cugeo_geometry_cuda_cpp_shp_source* sources, uint32_t* status,
                                       cugeo_geometry_cuda_cpp_shp_evidence* evidence, void* stream, uint64_t* launches);
extern "C" int cugeo_geometry_cuda_cpp_shp_scan_scratch(uint64_t count, uint64_t* bytes, void* stream);
/* One in-place CUB exclusive scan over the {parts,rings,vertices} struct. */
extern "C" int cugeo_geometry_cuda_cpp_shp_exclusive_scan(cugeo_geometry_cuda_cpp_shp_counts* values, uint64_t count, void* scratch,
                                            uint64_t scratch_bytes, void* stream, uint64_t* primitive_calls);
/* MultiPoint, PolyLine (and Null in the region layout): a row pass writes
 * states, dimensions, per-row families (PolyLine: LineString for one part,
 * MultiLineString otherwise) and offsets; a vertex pass gathers ordinates.
 * A NULL row holds null_family (geometry/region_layout.h) of the present
 * rows' families and cugeo_geometry_cuda_cpp_shp_default_family. */
extern "C" int cugeo_geometry_cuda_cpp_shp_emit_lines(
    const cugeo_geometry_cuda_cpp_shp_column* column, const cugeo_geometry_cuda_cpp_shp_counts* counts,
    const cugeo_geometry_cuda_cpp_shp_source* sources, double* coordinates, uint8_t* states, uint8_t* dimensions,
    uint8_t* families, uint64_t* row_parts, uint64_t* part_rings, uint64_t parts,
    uint64_t* ring_coordinates, uint64_t rings, uint64_t vertices, uint32_t* status,
    cugeo_geometry_cuda_cpp_shp_evidence* evidence, void* stream, uint64_t* launches);
/* Scratch for cugeo_geometry_cuda_cpp_shp_emit_polygons over rings rings. */
extern "C" int cugeo_geometry_cuda_cpp_shp_polygon_scratch(uint64_t rows, uint64_t rings, uint64_t* bytes, void* stream);
/* Polygon rows: classify each ring by orientation, assign each hole to the
 * smallest containing exterior of its record (orphans become exteriors; the
 * search is bounded by record_work_limit/hole_work_limit edge tests, see
 * CUGEO_GEOMETRY_CUDA_SHAPEFILE_*_WORK_LIMIT, failing the row with
 * CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RING_WORK),
 * order rings exterior-then-holes with a stable radix sort, and emit the
 * layout. part_rings needs capacity for rings+1 entries; the part total is
 * returned in evidence->parts. A NULL row's family follows
 * cugeo_geometry_cuda_cpp_shp_emit_lines. */
extern "C" int cugeo_geometry_cuda_cpp_shp_emit_polygons(
    const cugeo_geometry_cuda_cpp_shp_column* column, const cugeo_geometry_cuda_cpp_shp_counts* counts,
    const cugeo_geometry_cuda_cpp_shp_source* sources, double* coordinates, uint8_t* states, uint8_t* dimensions,
    uint8_t* families, uint64_t* row_parts, uint64_t* part_rings, uint64_t* ring_coordinates,
    uint64_t rings, uint64_t vertices, void* scratch, uint64_t scratch_bytes, uint64_t record_work_limit,
    uint64_t hole_work_limit, uint32_t* status,
    cugeo_geometry_cuda_cpp_shp_evidence* evidence, void* stream, uint64_t* launches, uint64_t* primitive_calls);
/* Writes null_rows[rows] for cugeo_geometry_cuda_cpp_shp_column.null_rows: 1 for a row whose
 * status is a malformed record (RECORD_BOUNDS through NONFINITE), 0 otherwise. */
extern "C" int cugeo_geometry_cuda_cpp_shp_malformed_rows(const uint32_t* status, uint64_t rows, uint8_t* null_rows,
                                            void* stream, uint64_t* launches);
/* Narrows the uint32 statuses into the caller's byte-per-row output. */
extern "C" int cugeo_geometry_cuda_cpp_shp_export_status(const uint32_t* status, uint64_t rows, uint8_t* out,
                                           void* stream, uint64_t* launches);
