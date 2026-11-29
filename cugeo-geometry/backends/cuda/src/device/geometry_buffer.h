// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the device passes that turn the rows of a geometry column into the
// offset curves whose union is their buffer: per ring, which curves exist
// (shell and hole erosion, ring orientation, a closed line's outer side and
// its inner one unless eroded, points and collapsed lines as circles), the
// repeated-point removal and simplification passes, the curves themselves
// and the discard of inverted ring curves.
// Every stage is parallel within a row: per vertex, per ring, per
// simplifier triple, per curve item and per candidate point
// (contracts/region-union.md, "Buffer curves"). Every curve is written with
// the buffer's interior on its right, so the union of the curves
// (region_union.h, weight +1, threshold 1) is the buffer.
// Does not own: the per-item curve units (geometry/buffer_curve.cuh), the
// union, allocation policy (a Workspace supplies device memory), building
// the operand from a descriptor (providers/buffer_operand.hpp) or
// publication (providers/geometry_buffer.cpp).

#include "region_union.h"

#include "../geometry/geometry_column.h"

#include <cuda_runtime.h>
#include <stdint.h>

namespace cugeo_geometry_cuda::buffer {

using region_union::Workspace;

// The buffer distance (finite) and the arc segments per quarter turn
// (1 .. 65536); caps and joins are round.
struct Params {
    double distance;
    int32_t quadrant_segments;
};

// The column a buffer reads. A region column (`region`) is read as laid
// out; a point column has one four-slot vertex per row, and only its
// coordinates, states and rows are read (offsets and families are null).
// A row whose `selected` byte is zero reads as NULL (no selection: every
// row as stored).
struct Operand {
    geometry::GeometryColumn column;
    const uint8_t* selected;
    bool region;
    bool ranged = false;
};

// The curves of a column as the union engine reads them: two curve slots
// per input ring (a closed line's second side is slot 1; a point source has
// one one-vertex ring per row), an empty slot for no curve.
struct Curves {
    double* xy;              // 2 doubles per point
    uint64_t* curve_points;  // curves + 1 offsets into the points
    uint64_t* row_curves;    // rows + 1: the row's first slot
    uint8_t* states;         // per row, as read (an unselected row NULL)
    uint64_t rows, curves, points;
    uint64_t simplify_passes;  // simplifier passes run (the most any sequence needed)
};

// Builds the curves of `operand`. Scratch comes from the workspace and is
// released stage by stage; the four arrays of `out` stay allocated until
// release_curves. Returns a cudaError_t (out-of-memory from the workspace
// propagates as the workspace reports it).
int make_curves(const Operand& operand, const Params& params,
                Workspace& workspace, Curves& out);
void release_curves(Curves& curves, Workspace& workspace);

// Row chunks (buffer_rows.cu): a column too large for its device budget is
// buffered a range of rows at a time; every row's curves and union depend
// on that row alone, so the chunks' outputs, appended in row order
// (region_union::append_output), are the column's output.

// Rows [begin, end) of `operand` (begin < end <= operand.column.rows) as an
// operand of their own: a region column's offsets are copied, rebased to
// zero, into workspace memory (released by release_rows); every other array
// is a view into `operand`.
struct RowRange {
    Operand operand;
    uint64_t* offsets;  // workspace memory, or null
};
int slice_rows(const Operand& operand, uint64_t begin, uint64_t end, Workspace& workspace,
               RowRange& out);
void release_rows(RowRange& range, Workspace& workspace);

// The lowest row of `operand` that is neither NULL nor EMPTY, an
// unselected row reading as NULL, into `row`; operand.column.rows when every
// row is NULL or EMPTY. With `nonfinite` (a Point operand only), the lowest
// such row whose X or Y is NaN or infinite. Downloads the row (the workspace
// synchronizes its stream). Returns a cudaError_t.
int first_nonempty_row(const Operand& operand, Workspace& workspace, uint64_t& row,
                       bool nonfinite = false);

}  // namespace cugeo_geometry_cuda::buffer
