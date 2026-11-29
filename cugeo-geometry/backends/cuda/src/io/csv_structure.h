// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>

/* Private CUDA bridge for cugeo_geometry_cuda_csv_structure_device. Every pointer is
 * device-resident in the current context and every operation is submitted to
 * stream.
 *
 * The CSV field state machine (text/scan.cuh CsvFields) is scanned over the
 * bytes in chunks with a device carry; a byte-parallel pass then flags record
 * ends (a line feed outside a quoted field), malformed quoting and opening
 * quotes, CUB compacts the record ends, a segmented CUB sum counts each
 * record's unquoted delimiters, and a record-parallel pass compares every
 * non-blank record's field count with the first non-blank record's. Blank
 * records follow libcudf's skip_blank_lines: a record whose first byte is a
 * line feed or a carriage return. A record that starts with a carriage
 * return but holds more than that one byte is reported (libcudf would drop
 * it silently). */

/* Failure slots hold the bitwise complement of a byte offset combined with
 * atomicMax: zero means none, otherwise the lowest offset wins. */
typedef struct {
    uint64_t records;          /* non-blank records */
    uint64_t header_record;    /* complement of the first non-blank record's raw index (0: none) */
    uint64_t header_fields;
    uint64_t bad_records;      /* non-blank records whose field count differs */
    uint64_t field_count;      /* complement of the first differing record's start byte */
    uint64_t malformed_quote;  /* complement of the first malformed quoting byte */
    uint64_t carriage_record;  /* complement of the first carriage-return record's start */
    uint64_t opening_quote;    /* last opening quote + 1 (0: none) */
    uint64_t record_count;     /* raw records, blank included (counted by the byte pass) */
    uint8_t final_state;       /* CsvFieldState after the last byte */
    uint8_t pad[7];
} cugeo_geometry_cuda_cpp_csv_structure_status;

/* Where a byte lies: its raw record, that record's start, the number of
 * non-blank records before it and, for a record start, its field count. */
typedef struct {
    uint64_t record, record_start, nonblank_before, fields;
} cugeo_geometry_cuda_cpp_csv_location;

/* Zero when every kernel loads and uses no local memory (cached per device). */
extern "C" int cugeo_geometry_cuda_cpp_csv_structure_ready(void);

/* Phase 1: the field-state scan (bytes of state kept in scan scratch) and the
 * byte pass. status must be zeroed by the caller; afterwards
 * status->record_count holds the raw record count. bytes > 0. */
extern "C" int cugeo_geometry_cuda_cpp_csv_scan_scratch(uint64_t bytes, uint64_t* scratch_bytes, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_csv_scan(const uint8_t* chars, uint64_t bytes, uint8_t delimiter, uint8_t quote,
                                  cugeo_geometry_cuda_cpp_csv_structure_status* status, void* scratch, uint64_t scratch_bytes,
                                  void* stream, uint64_t* launches, uint64_t* primitive_calls);
/* Phase 2, with the host-read record count: record ends, per-record field
 * counts and the comparison with the header. scan_scratch is phase 1's. */
extern "C" int cugeo_geometry_cuda_cpp_csv_records_scratch(uint64_t bytes, uint64_t records, uint64_t* scratch_bytes,
                                             void* stream);
extern "C" int cugeo_geometry_cuda_cpp_csv_records(const uint8_t* chars, uint64_t bytes, uint8_t delimiter,
                                     const void* scan_scratch, uint64_t records,
                                     cugeo_geometry_cuda_cpp_csv_structure_status* status, void* scratch, uint64_t scratch_bytes,
                                     void* stream, uint64_t* launches, uint64_t* primitive_calls);
/* After phase 2 on the same record scratch: locate byte (below bytes). */
extern "C" int cugeo_geometry_cuda_cpp_csv_locate(const uint8_t* chars, uint64_t bytes, uint64_t records, uint64_t byte,
                                    const cugeo_geometry_cuda_cpp_csv_structure_status* status,
                                    cugeo_geometry_cuda_cpp_csv_location* location, const void* scratch,
                                    uint64_t scratch_bytes, void* stream, uint64_t* launches);
