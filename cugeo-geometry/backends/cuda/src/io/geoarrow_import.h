// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>

/* Private CUDA bridge for native GeoArrow import. The host recognizer turns an
 * ArrowSchema/ArrowDeviceArray pair into one cugeo_geometry_cuda_cpp_geoarrow_column whose
 * pointers are already adjusted for every array offset, so element i of the
 * top-level array is row i, offsets[level][j] is the logical child index of
 * element j at that level, and coordinate j reads ordinate[k][j] (separated)
 * or values[j*ordinates+k] (interleaved). Every pointer is device-resident in
 * the current context and every operation is submitted to stream.
 *
 * The normalized output is the provider's private region layout: four binary64
 * slots per vertex, uint64 row_parts/part_rings/ring_coordinates offsets, one
 * state, dimension and WKB family code per row.
 *
 * Failure slots hold the bitwise complement of (row << 8 | code) combined with
 * atomicMax, so a zero slot means no failure and the lowest failing row (then
 * the lowest code) wins. Rows must therefore be below 2^56. */
enum {
    CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_NESTED_NULL=0,  /* row 0 code 0, the largest complement: a
                                          nested null outranks every row failure */
    CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_OFFSET=1,       /* offsets decrease or leave the child */
    CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SHORT=2,        /* LineString < 2 or ring < 4 coordinates */
    CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_RING=3,         /* ring is not XY-closed */
    CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_COORDINATE=4,   /* nonfinite XY */
    CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_EMPTY_POINT=5   /* Point or MultiPoint member: NaN XY with a
                                          non-NaN ordinate */
};

typedef struct {
    uint32_t family;      /* WKB family code 1..6 */
    uint32_t dimension;   /* CUGEO_GEOMETRY_CUDA_XY..CUGEO_GEOMETRY_CUDA_XYZM */
    uint32_t ordinates;   /* 2..4 */
    uint32_t interleaved; /* 0 separated, 1 interleaved */
    uint64_t rows;
    const uint8_t* validity; /* Arrow LSB bitmap or null for all-valid */
    uint64_t validity_bit_offset;
    uint32_t depth;       /* list levels above the coordinates: 0..3 */
    uint32_t widths[3];   /* 4 or 8 bytes per offset */
    const void* offsets[3];
    uint64_t lengths[3];  /* logical length of each level's child */
    const double* ordinate[4];
    const double* values;
    uint64_t coordinates; /* addressable logical coordinates */
    uint32_t slot[4];     /* output slot of ordinate k */
} cugeo_geometry_cuda_cpp_geoarrow_column;

typedef struct {
    uint64_t parts, rings, vertices;
} cugeo_geometry_cuda_cpp_geoarrow_counts;

/* Largest item count (rows+1) the {parts,rings,vertices} CUB scan admits:
 * INT_MAX tiles of at least 32 items, as for the WKB decoder. */
#define CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SCAN_COUNT_LIMIT ((uint64_t)2147483647u * 32u)

/* Records CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_NESTED_NULL in the failure slot error when any
 * bit of bits[bit_offset, bit_offset+length) is clear. Proves a nested
 * validity bitmap with an unknown null count is all-valid. */
extern "C" int cugeo_geometry_cuda_cpp_geoarrow_check_all_valid(
    const uint8_t* bits, uint64_t bit_offset, uint64_t length, uint64_t* error,
    void* stream, uint64_t* launches);
/* Point family: one pass writes coordinates, states and dimensions. */
extern "C" int cugeo_geometry_cuda_cpp_geoarrow_points(
    const cugeo_geometry_cuda_cpp_geoarrow_column* column, double* coordinates,
    uint8_t* states, uint8_t* dimensions, uint64_t* error, void* stream,
    uint64_t* launches);
/* Region families: counts[rows+1] (counts[rows] = 0, the scan endpoint) and
 * sources[rows], the first logical coordinate of each row. Also validates
 * every offset level that the row reaches, a NULL row's included, sequence
 * lengths and the spelling of MultiPoint members. Every Multi member is one
 * part: an EMPTY member (a MultiLineString member with no coordinate, a
 * MultiPolygon member with no ring, a MultiPoint member of all-NaN
 * ordinates) is a ringless part. Without a failure the totals are within the
 * children's lengths. */
extern "C" int cugeo_geometry_cuda_cpp_geoarrow_scan_rows(
    const cugeo_geometry_cuda_cpp_geoarrow_column* column, cugeo_geometry_cuda_cpp_geoarrow_counts* counts,
    uint64_t* sources, uint64_t* error, void* stream, uint64_t* launches);
extern "C" int cugeo_geometry_cuda_cpp_geoarrow_scan_scratch(uint64_t count, uint64_t* bytes,
                                               void* stream);
/* One in-place CUB exclusive scan over the {parts,rings,vertices} struct. */
extern "C" int cugeo_geometry_cuda_cpp_geoarrow_exclusive_scan(
    cugeo_geometry_cuda_cpp_geoarrow_counts* values, uint64_t count, void* scratch,
    uint64_t scratch_bytes, void* stream, uint64_t* primitive_calls);
/* Requires the scan and exclusive scan; counts[rows] then holds the totals,
 * which the outputs must hold (part_rings parts+1, ring_coordinates rings+1,
 * coordinates 4*vertices slots). A row the scan failed is written EMPTY, so
 * the passes read only offsets the scan validated. A row pass writes states
 * (NONEMPTY exactly when the row holds a vertex), dimensions, families and
 * the three offset arrays and checks ring closure; a vertex-parallel pass
 * (part-parallel for MultiPoint), its grid sized for gather_bound >= the
 * vertex total (the part total for MultiPoint), then gathers the ordinates
 * and checks that XY is finite. gate, when not null, is the failure slot
 * as the scan left it, in a word the passes do not write: when it is nonzero
 * the totals may exceed the outputs, so the row pass writes every row EMPTY
 * (NULL rows stay NULL) with zero offsets, records nothing, and the vertex
 * pass writes nothing. */
extern "C" int cugeo_geometry_cuda_cpp_geoarrow_emit_regions(
    const cugeo_geometry_cuda_cpp_geoarrow_column* column,
    const cugeo_geometry_cuda_cpp_geoarrow_counts* counts, const uint64_t* sources,
    double* coordinates, uint8_t* states, uint8_t* dimensions,
    uint8_t* families, uint64_t* row_parts, uint64_t* part_rings,
    uint64_t* ring_coordinates, uint64_t gather_bound, const uint64_t* gate,
    uint64_t* error, void* stream, uint64_t* launches);
