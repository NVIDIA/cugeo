// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>

/* Private CUDA bridge for cugeo_geometry_cuda_decimal_parse_binary64_device. Every pointer
 * is device-resident in the current context and every operation is submitted
 * to stream.
 *
 * Input is an Arrow/libcudf strings column: rows+1 signed byte offsets of
 * offset_width bytes (4 or 8) into chars and an optional LSB-first validity
 * bitmap. A row-parallel pass trims each present row, validates the decimal
 * grammar, decides overflow exactly and converts with the workspace-free
 * fast paths (Clinger, then Eisel-Lemire); rows those decline are compacted
 * with CUB (the count stays on the device) and converted one per thread with
 * a shared-memory workspace by exact midpoint refinement. row_status holds the
 * public CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_* values when parse returns; no host
 * synchronization happens inside. */

/* Error slots hold the bitwise complement of (row << 8 | code) combined with
 * atomicMax: zero means none, otherwise the lowest row wins. */
typedef struct {
    uint64_t offset_error;   /* a present row's offsets leave [0, chars_bytes] */
    uint64_t row_error;      /* first rejected present row and its status */
    uint64_t rejected_rows;  /* every rejected present row, BAD_OFFSETS included */
} cugeo_geometry_cuda_cpp_decimal_status;

/* Zero when every kernel loads and uses no local memory (cached per device). */
extern "C" int cugeo_geometry_cuda_cpp_decimal_ready(void);
/* Scratch for the exact pass's row compaction (256-byte aligned). */
extern "C" int cugeo_geometry_cuda_cpp_decimal_scratch(uint64_t rows, uint64_t* bytes, void* stream);
/* values may be null (validation only). status must be zeroed by the caller. */
extern "C" int cugeo_geometry_cuda_cpp_decimal_parse(
    const uint8_t* chars, uint64_t chars_bytes, const void* offsets, uint32_t offset_width,
    const uint8_t* validity, uint64_t validity_bit_offset, uint64_t rows, double* values,
    uint8_t* row_status, cugeo_geometry_cuda_cpp_decimal_status* status, void* scratch, uint64_t scratch_bytes,
    void* stream, uint64_t* launches, uint64_t* primitive_calls);
