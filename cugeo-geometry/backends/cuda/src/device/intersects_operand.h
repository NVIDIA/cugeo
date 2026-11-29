// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Owns: the passes of CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND over WKB
// rows: the plan of each output row's bytes and its facts, and the write
// of its record, row facts and source family. A Point, LineString, Polygon
// or MultiPolygon root is copied as stored, and a MultiPoint root with one
// nonempty Point becomes that Point in its leaf's byte order. Any other root
// becomes a little-endian MultiPolygon of the same point set whose members
// are, in record order at any nesting depth, each nonempty Polygon leaf as
// stored, each nonempty LineString leaf v0..vn-1 as the ring
// v0..vn-1,vn-1..v0 and each nonempty Point leaf p as the ring p,p,p,p, each
// in its leaf's byte order.
// Does not own: descriptor checks, the WKB image of a normalized input,
// validation or normalization (providers/geometry_intersects_operand.cpp),
// the record walk (io/wkb_walk.cuh) or the plan's scan
// (segments::exclusive_sum).
#include "../io/wkb_states.h"
#include "../geometry/geometry_column.h"

#include <stdint.h>

// Output row i is the image of input row i; a zero selected[i] byte (selected
// is null or rows bytes) and a NULL input row give a NULL row. input.offsets,
// payload, states and nan_points are read; families and dimensions come from
// the record headers.
struct cugeo_geometry_cuda_cpp_intersects_operand_request {
    cugeo_geometry_cuda_cpp_wkb_view input;
    const uint8_t* selected;
    const uint8_t* source_families = nullptr;
    cugeo_geometry_cuda::geometry::OperandRows source_rows{};
};

// The smallest selected row of each kind, or UINT64_MAX: an image whose ring
// vertex count or member count exceeds UINT32_MAX, and a row that is not
// copied as stored.
struct cugeo_geometry_cuda_cpp_intersects_operand_facts {
    uint64_t unrepresentable_row;
    uint64_t imaged_row;
};

// Writes bytes[rows + 1] (bytes[rows] zero), each output row's payload
// bytes, and *facts (device memory, which may follow bytes[rows] so that one
// read returns the scanned total with the facts).
extern "C" int cugeo_geometry_cuda_cpp_intersects_operand_plan(cugeo_geometry_cuda_cpp_intersects_operand_request request,
                                                 uint64_t* bytes,
                                                 cugeo_geometry_cuda_cpp_intersects_operand_facts* facts,
                                                 void* stream, uint64_t* launches);
// Writes output's offsets (the plan after its exclusive scan), payload,
// states, dimensions and families, and source_families[rows]: each present
// row's original root family, 0 for a NULL or unselected row.
extern "C" int cugeo_geometry_cuda_cpp_intersects_operand_write(cugeo_geometry_cuda_cpp_intersects_operand_request request,
                                                  const uint64_t* offsets,
                                                  cugeo_geometry_cuda_cpp_wkb_view output,
                                                  uint8_t* source_families, void* stream,
                                                  uint64_t* launches);
