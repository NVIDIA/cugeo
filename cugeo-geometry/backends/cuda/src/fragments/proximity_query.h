// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "query.h"
#include "point_region_group.h"
#include "../geometry/proximity_morton.h"
extern "C" uint64_t cugeo_geometry_cuda_cpp_proximity_query_state_bytes();
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_ready();
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_start(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_query_domain*,uint64_t,uint64_t,double,const uint8_t*,const cugeo_geometry_cuda::proximity_morton::View*,void*,void*);
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_pairs_resident_lanes(uint64_t*);
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_lanes_idle(void*,uint64_t,void*);
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_pairs_lanes_step(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_prepared_view*,const cugeo_geometry_cuda_query_domain*,uint64_t,double,const uint8_t*,const cugeo_geometry_cuda::proximity_morton::View*,const uint32_t*,uint32_t,uint64_t,void*,uint64_t*,uint64_t*,uint64_t*,uint64_t,cugeo_geometry_cuda_query_control*,void*);
// Warp-cooperative Point groups (fragments/proximity_group.cuh) over the
// proximity flags: resident lanes, storage bytes for `lanes` lanes, park, and
// one bounded step. `groups` null runs groups of 32 consecutive Points.
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_groups_resident_lanes(uint64_t*);
extern "C" uint64_t cugeo_geometry_cuda_cpp_proximity_query_group_state_bytes(uint64_t lanes);
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_groups_idle(void*,uint64_t,void*);
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_groups_step(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_prepared_view*,const cugeo_geometry_cuda_query_domain*,uint64_t,double,const uint8_t*,const cugeo_geometry_cuda::fragments::PointRegionGroups*,uint32_t,uint64_t,void*,uint64_t*,uint64_t*,uint64_t*,uint64_t,cugeo_geometry_cuda_query_control*,void*);
