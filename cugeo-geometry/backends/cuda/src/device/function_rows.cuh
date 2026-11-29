// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: Rows, the device reading of one input of the per-row geometry
// functions (cugeo_geometry_cuda_cpp_function_source): a row's state (NULL where the
// selection leaves it out), family and dimension, and a vertex's X and Y in
// either layout, with report_row, which adds an output row's family and
// dimension to the passes' control.
// Does not own: the passes (geometry_functions.cu, geometry_hull.cu) or the
// layouts (geometry/region_layout.h, geometry/zones_view.h).

#include "geometry_functions.h"

#include "../geometry/region_layout.h"
#include "../geometry/zones_view.h"

#include <cstdint>

namespace cugeo_geometry_cuda::functions {

struct Rows {
    cugeo_geometry_cuda_cpp_function_source s;
    cugeo_geometry_cuda::geometry::RegionView zones;
    __device__ uint8_t state(uint64_t row) const {
        if (s.selected != nullptr && s.selected[row] == 0) return CUGEO_GEOMETRY_CUDA_NULL;
        return s.region ? s.zones.states[s.zones.operand_rows.slot(row)]
                        : s.points.states[s.points.operand_rows.slot(row)];
    }
    __device__ uint8_t family(uint64_t row) const {
        return s.region ? s.zones.families[s.zones.operand_rows.slot(row)] : 1;
    }
    __device__ uint8_t dimension(uint64_t row) const {
        return s.region ? s.zones.dimensions[s.zones.operand_rows.slot(row)]
                        : s.points.dimensions[s.points.operand_rows.slot(row)];
    }
    // A region vertex ID, or a Point layout's row.
    __device__ double x(uint64_t vertex) const {
        return s.region ? cugeo_geometry_cuda::geometry::xy(zones, vertex, 0)
                        : s.points.coordinates[4 * s.points.operand_rows.slot(vertex)];
    }
    __device__ double y(uint64_t vertex) const {
        return s.region ? cugeo_geometry_cuda::geometry::xy(zones, vertex, 1)
                        : s.points.coordinates[4 * s.points.operand_rows.slot(vertex) + 1];
    }
};

inline Rows rows_of(const cugeo_geometry_cuda_cpp_function_source& source) {
    return Rows{source, cugeo_geometry_cuda::geometry::region_view(source.zones)};
}

__device__ inline void report_row(cugeo_geometry_cuda_cpp_function_control* control, uint32_t family,
                                  uint32_t dimension) {
    atomicOr(&control->family_mask, 1u << (family - 1));
    atomicOr(&control->axes_mask, 1u << dimension);
}

__device__ inline void report_present_row(cugeo_geometry_cuda_cpp_function_control* control, uint32_t family,
                                          uint32_t dimension) {
    atomicOr(&control->present_families, 1u << (family - 1));
    atomicOr(&control->present_axes, 1u << dimension);
    if (family == 1) atomicOr(&control->present_point_axes, 1u << dimension);
}

}  // namespace cugeo_geometry_cuda::functions
