// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "device/region_pair_cursor.h"
#include "relate_work.cuh"

extern "C" int cugeo_geometry_cuda_study_relate_lane_count(uint64_t* lanes);
extern "C" int cugeo_geometry_cuda_study_region_pair_relate(
    const cugeo_geometry_cuda_prepared_view*,const cugeo_geometry_cuda_region_pair_topology*,
    const cugeo_geometry_cuda_prepared_view*,const cugeo_geometry_cuda_region_pair_topology*,
    uint32_t,const cugeo_geometry_cuda_region_pair_candidate*,uint64_t,uint8_t*,void*,size_t,
    cugeo_geometry_cuda_region_pair_control*,cugeo_geometry_cuda_region_pair_work*,void*,const uint64_t*,
    const cugeo_geometry_cuda_cpp_gather_counts*,const cugeo_geometry_cuda_cpp_gather_counts*,
    relate_study::Counts*,relate_study::Counts* const*,relate_study::Launch*);
