// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"


#include <stdint.h>

struct cugeo_geometry_cuda_point_pair_metric_control {
    uint64_t scanned_rows;
    uint64_t null_rows;
    uint64_t empty_rows;
    uint64_t evaluated_rows;
    uint64_t valid_rows;
    uint64_t invalid_rows;
};
struct cugeo_geometry_cuda_point_pair_metric_preflight {
    uint64_t present_pairs, first_rejected;
};

extern "C" int cugeo_geometry_cuda_cpp_point_pair_metric_ready();
// Preflight reads each operand row's state and effective SRID (row_srid when
// set, else identity.srid; with GEOGRAPHY in `flags` an SRID of 0 reads as
// 4326, as the geography cast labels it); coordinates and dimensions are not
// read and may be null. present_pairs counts rows where neither side is NULL;
// first_rejected is the least such row whose two SRIDs differ or, with
// GEOGRAPHY, either of whose SRIDs is not 4326, else UINT64_MAX.
extern "C" int cugeo_geometry_cuda_cpp_point_pair_metric_preflight(
    const cugeo_geometry_cuda_rt_points* left, const cugeo_geometry_cuda_rt_points* right, uint64_t first_row,
    uint64_t row_count, uint32_t flags, cugeo_geometry_cuda_point_pair_metric_preflight*, void* stream);
// `flags` (cugeo_geometry_cuda_point_pair_metric_flags): DISTANCE, ST_Distance's
// Point/Point accumulator; SPHERE, the unit-sphere central angle of lon/lat
// degrees (geometry/sphere.cuh), of the Points cast to geography with
// GEOGRAPHY; neither, the segment length.
// reset begins a page; later windows accumulate totals in control.
extern "C" int cugeo_geometry_cuda_cpp_point_pair_metric_evaluate(const cugeo_geometry_cuda_rt_points *left, const cugeo_geometry_cuda_rt_points *right,
                                                    uint64_t first_row, uint64_t row_count,
                                                    uint64_t *source_rows, double *distances,
                                                    uint8_t *validity,
                                                    cugeo_geometry_cuda_point_pair_metric_control *control,
                                                    uint32_t flags, bool reset, void *stream);
