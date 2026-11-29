// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>

/* Private CUDA bridge for hexadecimal WKB/EWKB text (CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX).
 * Every pointer is device-resident in the current context and every
 * operation is submitted to stream.
 *
 * Input is an Arrow/libcudf strings column: rows+1 signed byte offsets of
 * offset_width bytes (4 or 8) into chars, and an optional LSB-first validity
 * bitmap. A present row is valid hex when its offsets lie in
 * [0, chars_bytes], its digit count is even and every byte is 0-9, a-f or
 * A-F; it then decodes to digits/2 bytes. hex_status receives 0 for a NULL
 * or valid row, CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS or CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX
 * otherwise; such rows decode to zero bytes. */

/* CUB scratch for the in-place exclusive scan of rows+1 int64 lengths. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_hex_scan_scratch(uint64_t rows, uint64_t* bytes, void* stream);
/* Validates every row (one warp per row), writes hex_status[rows] and the
 * decoded binary offsets (rows+1 int64; decoded_offsets[rows] is the total
 * payload size) by one CUB exclusive scan. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_hex_plan(
    const uint8_t* chars, uint64_t chars_bytes, const void* offsets, uint32_t offset_width,
    const uint8_t* validity, uint64_t validity_bit_offset, uint64_t rows, uint8_t* hex_status,
    int64_t* decoded_offsets, void* scratch, uint64_t scratch_bytes, void* stream, uint64_t* launches,
    uint64_t* primitive_calls);
/* Decodes the valid present rows into payload (one warp per row, coalesced
 * two-digit reads). Requires the plan of the same immutable column. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_hex_decode(
    const uint8_t* chars, const void* offsets, uint32_t offset_width, uint64_t rows,
    const uint8_t* hex_status, const int64_t* decoded_offsets, uint8_t* payload, void* stream,
    uint64_t* launches);
/* After the WKB structural scan: every row with a nonzero hex_status takes
 * that status (its zero-byte record was rejected and owns nothing), and its
 * row_srid entry, when present, is 0. */
extern "C" int cugeo_geometry_cuda_cpp_wkb_hex_apply(
    const uint8_t* hex_status, uint64_t rows, uint8_t* row_status, int32_t* row_srid, void* stream,
    uint64_t* launches);
