// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../geometry/zones_view.h"

#include <cstdint>

enum cugeo_geometry_cuda_region_intersects_error : uint32_t {
    CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK = 0,
    CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_BAD_STATE = 1,
    CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_LITERAL = 2,
    CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_ROW = 3,
    CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_NUMERIC = 4,
    CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_CRS_MISMATCH = 5,
};

struct cugeo_geometry_cuda_region_intersects_request {
    uint64_t literal_row;
    uint64_t first_row;
    uint64_t row_count;
};

struct cugeo_geometry_cuda_region_intersects_control {
    uint64_t error_row;
    uint64_t selected_rows;
    uint64_t processed_rows;
    uint64_t refinement_rows;
    uint32_t error;
    uint32_t literal_holed;  // the literal has a hole
    float literal_shell[4];  // outward fp32 box of the literal's shell
};

// Asynchronous: inspect control after stream completion and discard outputs
// unless error is OK. source_rows[i] is first_row+i.
extern "C" int cugeo_geometry_cuda_cpp_region_intersects_ready();
extern "C" int cugeo_geometry_cuda_cpp_region_intersects_launch(
    const cugeo_geometry_cuda::geometry::ZonesView* literal,
    const cugeo_geometry_cuda::geometry::ZonesView* rows,
    const cugeo_geometry_cuda_region_intersects_request* request,
    uint64_t* source_rows,
    uint8_t* selection_mask,
    cugeo_geometry_cuda_region_intersects_control* control,
    void* stream);
