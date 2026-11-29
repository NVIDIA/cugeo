// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"
#include <stdint.h>
#include "../fragments/pair_domain.h"
struct cugeo_geometry_cuda_classification_control {
    uint64_t error_row,candidates,matches;
    int32_t pending,reserved;
};
extern "C" uint64_t cugeo_geometry_cuda_cpp_classification_state_bytes();
// The device address of the region row pair `i` of the current tile reads,
// in the states cugeo_geometry_cuda_cpp_classification_start wrote.
extern "C" const uint64_t* cugeo_geometry_cuda_cpp_classification_region(const void* states,uint64_t i);
extern "C" const uint64_t* cugeo_geometry_cuda_cpp_classification_point(const void* states,uint64_t i);
extern "C" int cugeo_geometry_cuda_cpp_classification_ready();
extern "C" int cugeo_geometry_cuda_cpp_classification_start(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_rt_zones*,const cugeo_geometry_cuda_pair_domain*,uint64_t,uint64_t,
    uint32_t,uint32_t,void*,uint8_t*,uint8_t*,cugeo_geometry_cuda_classification_control*,void*);
extern "C" int cugeo_geometry_cuda_cpp_classification_step(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_rt_zones*,uint64_t,uint64_t,uint64_t,
    uint32_t,uint32_t,void*,uint8_t*,cugeo_geometry_cuda_classification_control*,void*);
