// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../geometry/region_view.cuh"
#include "cugeo/geometry/cuda/api.h"

struct cugeo_geometry_cuda_relate_source {
    cugeo_geometry_cuda::geometry::RegionView region;
    const double* coordinates;
    const uint8_t* states;
    const uint8_t* dimensions;
    cugeo_geometry_cuda::geometry::OperandRows operand_rows;
    uint64_t rows;
    int32_t srid;
    bool point;
};
struct cugeo_geometry_cuda_relate_control {
    unsigned long long bad_key, error;
};
extern "C" int cugeo_geometry_cuda_cpp_selected_relate(
    cugeo_geometry_cuda_relate_source, cugeo_geometry_cuda_relate_source, cugeo_geometry_cuda_relate_request,
    const uint64_t*, const uint64_t*, uint64_t, uint8_t*, uint8_t*, uint8_t*,
    cugeo_geometry_cuda_relate_control*, void*);
