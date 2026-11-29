// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the route pass of the per-row areal unary union
// (contracts/areal-unary-union.md): which rows are NULL, which are copied,
// which are their one leaf, which the scalar cascade unions and which are
// outside the operation's scope, as the cascade's member states and offsets
// and the final gather's row and source maps; and the leaf view the gather
// reads a one-leaf row from.
// Does not own: the cascade (grouped_region_union.h), the gather
// (providers/geometry_gather.hpp) or publication
// (providers/geometry_unary_union.cpp).

#include "../geometry/geometry_column.h"

#include <cuda_runtime.h>
#include <stdint.h>

namespace cugeo_geometry_cuda::unary_union {

// The gather row of a NULL output row (CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW).
constexpr uint64_t kNullRow = UINT64_MAX;
// Gather sources: the input column, the leaf view (one row per input part,
// leaf_view()) and the cascade's output column.
constexpr uint32_t kInput = 0, kLeaf = 1, kUnion = 2;

// The rows the pass reads: per storage slot state, family (null for a
// Point-layout source) and dimension codes, and a region source's part and
// ring offsets; row r reads slot map.slot(r). A row whose selected byte is
// zero is suppressed (no selection: none is).
struct Rows {
    const uint8_t* states;
    const uint8_t* families;
    const uint8_t* dimensions;
    const uint64_t* row_parts;
    const uint64_t* part_rings;
    const uint64_t* ring_coordinates;
    const uint8_t* selected;
    geometry::OperandRows map;
    uint64_t rows, storage_rows;
};

// Device outputs. members and offsets (storage_rows and storage_rows + 1
// entries) are the cascade's input: one group per storage slot, the slot of
// a unioned row NONEMPTY and every other slot NULL. gather_rows and
// gather_sources (rows entries) select row r of the output: kNullRow for a
// suppressed or NULL row, else the row's slot of kInput (a row without a
// vertex, copied), its leaf's part of kLeaf (a row with exactly one leaf, a
// polygon whose shell has a vertex: the cascade's answer for a group of one)
// or its slot of kUnion (any other NONEMPTY row).
struct Routes {
    uint8_t* members;
    uint64_t* offsets;
    uint64_t* gather_rows;
    uint32_t* gather_sources;
};

// Read back once. unsupported is the least selected present row outside the
// operation's scope (a Point-layout row, a family other than Polygon and
// MultiPolygon, or a dimension other than XY); leaf the least row routed to
// kLeaf; unioned the least row routed to kUnion. UINT64_MAX when there is
// none.
struct Control {
    uint64_t unsupported, leaf, unioned;
};

// Queues the pass on `stream`; launches counts kernel and primitive calls.
// Reads the part and ring offsets of a selected XY areal NONEMPTY row until
// its second leaf, and no coordinate. Returns a cudaError_t.
int route(const Rows& rows, const Routes& routes, Control* control, cudaStream_t stream,
          uint64_t* launches);

// The kLeaf source's per-row arrays over a column of `parts` parts: row p is
// part p (row_parts, parts + 1 entries, the identity), a NONEMPTY XY Polygon
// (states, families, dimensions, parts entries). Returns a cudaError_t.
int leaf_view(uint64_t parts, uint64_t* row_parts, uint8_t* states, uint8_t* families,
              uint8_t* dimensions, cudaStream_t stream, uint64_t* launches);

}  // namespace cugeo_geometry_cuda::unary_union
