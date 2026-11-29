// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Owns: the passes of ST_CollectionExtract(geometry, family) over WKB rows
// (contracts/collection-extract.md): the plan of each output row's bytes,
// copied components and NaN Point claims, the write of its root header,
// offsets and row facts, and the batched copy of the components.
// Does not own: descriptor checks, the WKB image of a normalized input or
// publication (providers/geometry_collection_extract.cpp), or the record
// walk (io/wkb_walk.cuh).
#include "../io/wkb_states.h"

#include <stdint.h>

// Output row i extracts from input row rows[i] (row i when rows is null). A
// NULL row id (CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW), a zero selected[i] byte and a NULL
// input row give a NULL row. input.offsets/payload/states (and nan_points,
// the sorted payload offsets of NONEMPTY NaN Point headers) are read;
// families and dimensions come from the record headers. family is 1..3.
struct cugeo_geometry_cuda_cpp_extract_request {
    cugeo_geometry_cuda_cpp_wkb_view input;
    const uint64_t* rows;
    const uint8_t* selected;
    uint64_t count;
    uint32_t family;
    const uint64_t* failure;
};

// Per output row: payload bytes, copied components and copied NaN Point
// claims. After the plan, an exclusive scan over count+1 entries turns them
// into positions; entry count is then the totals.
struct cugeo_geometry_cuda_cpp_extract_plan {
    uint64_t bytes, components, claims;
};

// The plan pass writes plan[count+1] (plan[count] zero) and stores into
// *bad the lowest output row whose row id is at or beyond input.rows, or
// leaves it at UINT64_MAX (the caller initializes it).
extern "C" int cugeo_geometry_cuda_cpp_extract_plan_rows(cugeo_geometry_cuda_cpp_extract_request request, cugeo_geometry_cuda_cpp_extract_plan* plan,
                                           unsigned long long* bad, void* stream, uint64_t* launches);
extern "C" int cugeo_geometry_cuda_cpp_extract_scan_scratch(uint64_t count, uint64_t* bytes, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_extract_scan(cugeo_geometry_cuda_cpp_extract_plan* plan, uint64_t count, void* scratch,
                                      uint64_t scratch_bytes, void* stream, uint64_t* primitive_calls);

// Writes output's offsets, states, dimensions, families, NaN Point claims,
// root headers and EMPTY rows from the scanned plan, and copies the
// components (sources, destinations and sizes: one element per component,
// device scratch) into output.payload. components is the plan's total. A null
// scratch stores the copy's scratch bytes in *scratch_bytes and launches
// nothing.
extern "C" int cugeo_geometry_cuda_cpp_extract_write(cugeo_geometry_cuda_cpp_extract_request request, const cugeo_geometry_cuda_cpp_extract_plan* plan,
                                       cugeo_geometry_cuda_cpp_wkb_view output, uint64_t components, const uint8_t** sources,
                                       uint8_t** destinations, uint64_t* sizes, void* scratch,
                                       uint64_t* scratch_bytes, void* stream, uint64_t* launches,
                                       uint64_t* primitive_calls);

extern "C" int cugeo_geometry_cuda_cpp_extract_publish(const cugeo_geometry_cuda_cpp_extract_plan* plan,uint64_t rows,
    const unsigned long long* refused,const uint64_t* input_failure,
    const cugeo_geometry_cuda_cpp_wkb_validation* validation,uint64_t* failure,
    void* stream,uint64_t* launches);

extern "C" int cugeo_geometry_cuda_cpp_extract_demand(cugeo_geometry_cuda_cpp_extract_request request,uint64_t input_rows,
    const uint64_t* input_map,const uint8_t* input_states,uint64_t* map,uint8_t* demanded,
    unsigned long long* refused,void* stream,uint64_t* launches);
extern "C" int cugeo_geometry_cuda_cpp_extract_map(cugeo_geometry_cuda_cpp_wkb_view physical,cugeo_geometry_cuda_cpp_wkb_view logical,
    const uint64_t* map,cugeo_geometry_cuda_cpp_extract_plan* plan,void* stream,uint64_t* launches);
extern "C" int cugeo_geometry_cuda_cpp_extract_compact(cugeo_geometry_cuda_cpp_wkb_view source,cugeo_geometry_cuda_cpp_wkb_view output,
    const cugeo_geometry_cuda_cpp_extract_plan* plan,const uint8_t** sources,uint8_t** destinations,uint64_t* sizes,
    void* scratch,uint64_t* scratch_bytes,void* stream,uint64_t* launches,uint64_t* primitives);
