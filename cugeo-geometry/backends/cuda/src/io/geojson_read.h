// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "text_reader.h"

/* Private CUDA bridge for the GPU GeoJSON geometry reader, one plan-then-emit
 * text geometry reader (text_reader.h describes the design, the row
 * addressing and the normalized layout). Every pointer is device-resident in
 * the current context and every operation is submitted to stream.
 *
 * Each row is one RFC 7946 Geometry object or the JSON literal null (a NULL
 * row), with optional surrounding JSON whitespace. row_width is 4 or 8 for a
 * strings column (with an optional validity bitmap) or 16 for {begin, end}
 * spans, which is how the document framer (geojson_frame.h) hands over each
 * Feature's "geometry" value. Row statuses are the public CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_*
 * values. */

/* Zero when every reader kernel loads and uses no local memory. The result
 * is computed once per device and cached. */
extern "C" int cugeo_geometry_cuda_cpp_geojson_ready(void);

/* Planning, exactly as cugeo_geometry_cuda_cpp_wkt_plan_rows: row_status, row_info,
 * counts[rows+1] and the accumulated status (zeroed by the caller); scratch
 * holds cugeo_geometry_cuda_cpp_text_plan_scratch(rows) bytes. srid is the column's SRID,
 * always 4326 (RFC 7946; the provider rejects any other binding); a non-null
 * legacy "crs" member other than OGC CRS84 is rejected
 * (CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS). */
extern "C" int cugeo_geometry_cuda_cpp_geojson_plan_rows(
    const uint8_t* chars, uint64_t chars_bytes, const void* rows_addressing, uint32_t row_width,
    const uint8_t* validity, uint64_t validity_bit_offset, uint64_t rows, int32_t srid, uint32_t kind,
    uint8_t* row_status, uint32_t* row_info, cugeo_geometry_cuda_cpp_text_counts* counts, cugeo_geometry_cuda_cpp_text_status* status,
    void* scratch, uint64_t scratch_bytes, void* stream, uint64_t* launches, uint32_t flags);
/* Emission, exactly as cugeo_geometry_cuda_cpp_wkt_emit. */
extern "C" int cugeo_geometry_cuda_cpp_geojson_emit(
    const uint8_t* chars, uint64_t chars_bytes, const void* rows_addressing, uint32_t row_width,
    uint64_t rows, const uint32_t* row_info, const cugeo_geometry_cuda_cpp_text_counts* counts, uint32_t kind,
    double* coordinates, uint64_t vertices, uint8_t* states, uint8_t* dimensions, uint8_t* families,
    uint8_t null_family, uint64_t* row_parts, uint64_t* part_rings, uint64_t parts,
    uint64_t* ring_coordinates, uint64_t rings, uint64_t exact_slots, void* scratch,
    uint64_t scratch_bytes, void* stream, uint64_t* launches);
