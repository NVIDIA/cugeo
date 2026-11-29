// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: buffer_operand(), the buffer operation's operand (device/
// geometry_buffer.h) of a geometry-function source: a region source's
// column as stored, or a point source's coordinates and states, with the
// source's row count and selection.
// Does not own: the function-source descriptor (device/geometry_functions.h)
// or its validation (providers/geometry_functions.cpp).

#include "../device/geometry_buffer.h"
#include "../device/geometry_functions.h"
#include "../geometry/zones_view.h"

namespace cugeo_geometry_cuda::buffer {

inline Operand buffer_operand(const cugeo_geometry_cuda_cpp_function_source& source) {
    Operand operand{};
    operand.region = source.region != 0;
    operand.selected = source.selected;
    if (operand.region) {
        operand.column = geometry::column_of(source.zones);
    } else {
        operand.column.coordinates = source.points.coordinates;
        operand.column.states = source.points.states;
        operand.column.dimensions = source.points.dimensions;
        operand.column.operand_rows = source.points.operand_rows;
        operand.column.parts = operand.column.rings = operand.column.vertices = source.rows;
    }
    operand.column.rows = source.rows;
    return operand;
}

}  // namespace cugeo_geometry_cuda::buffer
