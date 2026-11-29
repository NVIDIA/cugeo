// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"


#include <stdint.h>

struct cugeo_geometry_cuda_point_gather_control {
    uint64_t invalid_selection_position;
};

extern "C" int cugeo_geometry_cuda_cpp_point_gather_ready();
extern "C" int cugeo_geometry_cuda_cpp_point_gather(
    const cugeo_geometry_cuda_rt_points* points, const uint64_t* rows, uint64_t count,
    double* x, double* y, uint8_t* validity,
    cugeo_geometry_cuda_point_gather_control* control, void* stream);
