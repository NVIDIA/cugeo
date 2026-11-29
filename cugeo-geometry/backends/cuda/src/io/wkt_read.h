// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "text_reader.h"

/* Private CUDA bridge for the GPU WKT reader, one plan-then-emit text
 * geometry reader (text_reader.h describes the design, the row addressing
 * and the normalized layout). Every pointer is device-resident in the current
 * context and every operation is submitted to stream.
 *
 * Input is an Arrow/libcudf strings column: rows+1 signed byte offsets of
 * offset_width bytes (4 or 8) into chars, and an optional LSB-first validity
 * bitmap. Row statuses are the public CUGEO_GEOMETRY_CUDA_WKT_ROW_* values. */

/* Zero when every reader kernel loads and uses no local memory. The result
 * is computed once per device and cached. */
extern "C" int cugeo_geometry_cuda_cpp_wkt_ready(void);

/* Planning. Writes row_status[rows], row_info[rows] (private packed row
 * facts consumed by emission), counts[rows+1] (counts[rows] = 0, the scan
 * endpoint; rejected and NULL rows count zero) and accumulates status, which
 * the caller zeroes first. srid is the output SRID under
 * CUGEO_GEOMETRY_CUDA_WKT_EXPLICIT_SRID, which compares no EWKT prefix with it, and the
 * expected EWKT prefix SRID otherwise. scratch holds
 * cugeo_geometry_cuda_cpp_text_plan_scratch(rows) bytes (256-byte aligned) for the exact
 * pass's row compaction. No kernel uses a stack, and the exact pass reads its
 * row count on the device: planning has no host synchronization. */
extern "C" int cugeo_geometry_cuda_cpp_wkt_plan_rows(
    const uint8_t* chars, uint64_t chars_bytes, const void* offsets, uint32_t offset_width,
    const uint8_t* validity, uint64_t validity_bit_offset, uint64_t rows, int32_t srid, uint32_t kind,
    uint8_t* row_status, uint32_t* row_info, cugeo_geometry_cuda_cpp_text_counts* counts, cugeo_geometry_cuda_cpp_text_status* status,
    void* scratch, uint64_t scratch_bytes, void* stream, uint64_t* launches, uint32_t flags);
/* Emission of the admitted rows (status VALID or EMPTY; every other row is
 * emitted as NULL). kind is CUGEO_GEOMETRY_CUDA_POINT or CUGEO_GEOMETRY_CUDA_REGION; for CUGEO_GEOMETRY_CUDA_POINT the
 * offset/family arrays are unused (pass NULL) and vertices must equal rows.
 * A NULL row of the region layout holds no part, is XY and takes family
 * null_family: pass null_family (geometry/region_layout.h) of the planning
 * family_mask and the family the column publishes without a present row.
 * Requires planning and the exclusive scan (cugeo_geometry_cuda_cpp_text_exclusive_scan)
 * of the same immutable column, and that no admitted row's family conflicts
 * with kind. exact_slots is the planning packet's bound; scratch holds
 * cugeo_geometry_cuda_cpp_text_emit_scratch(vertices, exact_slots) bytes (256-byte
 * aligned). */
extern "C" int cugeo_geometry_cuda_cpp_wkt_emit(
    const uint8_t* chars, uint64_t chars_bytes, const void* offsets, uint32_t offset_width,
    uint64_t rows, const uint32_t* row_info, const cugeo_geometry_cuda_cpp_text_counts* counts, uint32_t kind,
    double* coordinates, uint64_t vertices, uint8_t* states, uint8_t* dimensions, uint8_t* families,
    uint8_t null_family, uint64_t* row_parts, uint64_t* part_rings, uint64_t parts,
    uint64_t* ring_coordinates, uint64_t rings, uint64_t exact_slots, void* scratch,
    uint64_t scratch_bytes, void* stream, uint64_t* launches);
