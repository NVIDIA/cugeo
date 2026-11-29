// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"


#include <stdint.h>

struct cugeo_geometry_cuda_point_metric_control {
    uint64_t output_count;
    uint64_t scanned_rows;
    uint64_t null_rows;
    uint64_t empty_rows;
    uint64_t evaluated_rows;
    uint64_t sentinel_rows;
};

struct cugeo_geometry_cuda_point_metric_preflight {
    uint64_t present_rows;
    uint64_t nonempty_rows;
    uint64_t first_mixed;
};

extern "C" int cugeo_geometry_cuda_cpp_point_metric_filter_ready();
// Preflight reads only source states; coordinates/dimensions are not required.
extern "C" int cugeo_geometry_cuda_cpp_point_metric_preflight(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_rt_points* literal, uint64_t literal_row,
    uint64_t first_row, uint64_t row_count,
    cugeo_geometry_cuda_point_metric_preflight* output, void* stream);
// reset begins a page; later windows append output and totals in control.
extern "C" int cugeo_geometry_cuda_cpp_point_metric_filter(const cugeo_geometry_cuda_rt_points *points, const cugeo_geometry_cuda_rt_points *literal,
                                             uint64_t literal_row, uint64_t first_row, uint64_t row_count,
                                             double radius, uint64_t *source_rows, double *distances,
                                             cugeo_geometry_cuda_point_metric_control *control, bool reset, void *stream);
