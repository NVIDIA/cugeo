// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>

/* Private CUDA bridge for the GeoJSON document framer (public contract:
 * cugeo_geometry_cuda_geojson_frame_device). Every pointer is device-resident in the
 * current context and every operation is submitted to stream.
 *
 * Passes, with no host synchronization between them:
 *   1. string-literal state of every byte (scan_primitives quote_state, in
 *      chunks with a device carry) into a byte array;
 *   2. FEATURE_COLLECTION: one thread validates the root object up to the
 *      "features" array and records where it opens;
 *   3. JSON bracket depth in bounded chunks (bracket_depth_chunked over
 *      JsonBrackets); per chunk, a kernel overwrites the chunk's quote bytes
 *      with Feature-start flags ('{' outside strings at depth 3 inside the
 *      "features" array, or depth 1 for a sequence) and atomically finds the
 *      array's closing bracket;
 *   4. CUB compaction of the flags below the closing bracket into the
 *      Feature starts (bounded by capacity; the count is written on the
 *      device);
 *   5. one thread per Feature validates it (its top-level member names
 *      against each other; property names are left to the duplicate pass)
 *      and the separator after it, and writes its spans;
 *   6. FEATURE_COLLECTION: one thread validates the root after the array;
 *   7. one thread per Feature counts its properties object's members, and a
 *      CUB scan writes their offsets and total (state->members).
 * The caller reads the state record, and when members > 1 runs the
 * duplicate pass (cugeo_geometry_cuda_cpp_geojson_duplicates, with the same frame scratch)
 * and reads it again. A size query (capacity 0) runs passes 1-3 and a CUB
 * count instead of 4-7. */

typedef struct {
    uint64_t features;       /* Feature candidates (compacted or counted) */
    uint64_t array_open;     /* the "features" '[' (FEATURE_COLLECTION) or UINT64_MAX */
    uint64_t array_close;    /* its matching ']' (atomicMin), or UINT64_MAX */
    uint64_t root_error;     /* (offset << 8 | status) of the first root-level defect, or UINT64_MAX */
    uint64_t feature_error;  /* the same for Feature and separator defects */
    uint64_t feature_index;  /* the lowest Feature with a defect, or UINT64_MAX */
    uint64_t body_begin;     /* first byte after an optional BOM */
    uint32_t flags;          /* CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_BOM | _CRS84 */
    uint32_t root_members;   /* private: root "type"/"crs" counts and "type" validity */
    uint64_t members;        /* properties members over all framed Features */
} cugeo_geometry_cuda_cpp_geojson_frame_state;

/* Zero when every framer kernel loads and uses no local memory (cached per
 * device). */
extern "C" int cugeo_geometry_cuda_cpp_geojson_frame_ready(void);
/* Scratch bytes (256-byte aligned) for a document of chars_bytes and a
 * framing capacity (0 for a size query). */
extern "C" int cugeo_geometry_cuda_cpp_geojson_frame_scratch(uint64_t chars_bytes, uint64_t capacity, uint64_t* bytes, void* stream);
/* Frames the document (mode CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION or
 * CUGEO_GEOMETRY_CUDA_GEOJSON_SEQUENCE) into the non-null span arrays (capacity pairs
 * each), or counts candidates when capacity is 0. state is written
 * completely (no caller initialization). chars_bytes must be below 2^56. */
extern "C" int cugeo_geometry_cuda_cpp_geojson_frame(
    const uint8_t* chars, uint64_t chars_bytes, uint32_t mode, uint64_t capacity, uint64_t* feature_spans,
    uint64_t* geometry_spans, uint64_t* properties_spans, uint64_t* id_spans, cugeo_geometry_cuda_cpp_geojson_frame_state* state,
    void* scratch, uint64_t scratch_bytes, void* stream, uint64_t* launches);

/* The duplicate-property-name pass, after a framing call (capacity > 0)
 * whose state reports members: every member key of every properties object
 * is hashed by decoded name, the hashes are sorted within each Feature (CUB
 * segmented stable sort) and equal-hash neighbours are compared exactly. A
 * repeated name is recorded as a Feature defect (DUPLICATE_MEMBER at the
 * later key), combined by lowest offset with the framing defects.
 * frame_scratch is the framing call's scratch, unmodified. members must be
 * below 2^32. */
extern "C" int cugeo_geometry_cuda_cpp_geojson_duplicates_scratch(uint64_t members, uint64_t capacity, uint64_t* bytes,
                                                    void* stream);
extern "C" int cugeo_geometry_cuda_cpp_geojson_duplicates(const uint8_t* chars, uint64_t chars_bytes, uint64_t capacity,
                                            const void* frame_scratch, uint64_t frame_scratch_bytes,
                                            cugeo_geometry_cuda_cpp_geojson_frame_state* state, uint64_t members, void* scratch,
                                            uint64_t scratch_bytes, void* stream, uint64_t* launches);
