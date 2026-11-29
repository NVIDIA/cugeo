// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "prepared_view.h"
#include "count_bound.h"
#include "point_region_group.h"
struct cugeo_geometry_cuda_query_domain {
    uint64_t point_begin,point_count,region_begin,region_count;
    uint32_t bounded_metrics,bounded_counts;
};
constexpr bool cugeo_geometry_cuda_cpp_pair_count_fits(uint64_t points,uint64_t regions) { return !points || regions<=UINT64_MAX/points; }
struct cugeo_geometry_cuda_query_control {
    uint64_t first_point,first_region;
    uint64_t candidates,refinements,matches,output_count;
    uint64_t edge_visits,edge_skips;
    int32_t pending,error;
};
// `error` values: 2 is a checked count or telemetry overflow; this one a
// non-deferring consumer lane that stopped with a live Point.
constexpr int32_t CUGEO_GEOMETRY_CUDA_QUERY_LANE_STALLED=3;
extern "C" uint64_t cugeo_geometry_cuda_cpp_query_state_bytes();
extern "C" int cugeo_geometry_cuda_cpp_query_ready();
extern "C" int cugeo_geometry_cuda_cpp_query_clear(void*,uint64_t,void*);
extern "C" int cugeo_geometry_cuda_cpp_query_reset(cugeo_geometry_cuda_query_control*,void*);
extern "C" int cugeo_geometry_cuda_cpp_query_guard(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_prepared_view*,uint64_t,uint64_t,uint64_t,uint64_t,uint32_t,cugeo_geometry_cuda_query_control*,void*);
// CountRows/Exists/NotExists continuations. Resident lanes on the current
// device of the group step kernel (true) or the per-Point one (false).
extern "C" int cugeo_geometry_cuda_cpp_query_resident_lanes(bool,uint64_t*);
// Region-to-Point per-Point lanes (query.cu advance_consumer_lanes): one
// launch over the Points [base, base+limit) with `lanes` parked or carried
// states and the window's claim counter `next`.
extern "C" int cugeo_geometry_cuda_cpp_query_lanes_step(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_prepared_view*,const cugeo_geometry_cuda_query_domain*,uint64_t,uint64_t,uint64_t,uint32_t,uint32_t,uint64_t,void*,uint64_t*,uint64_t*,cugeo_geometry_cuda_query_control*,void*);
// Point-to-Region groups (query.cu advance_consumer_groups): parks the group
// storage of `lanes` lanes, and one launch over the Points of `domain` with
// that storage, the group layout (null: 32 consecutive entries) and the
// window's group claim counter `next`. Exists/NotExists flag Point row r at
// output[r - point_base]; CountRows counts at output[region group code].
extern "C" int cugeo_geometry_cuda_cpp_query_groups_park(void*,uint64_t,void*);
extern "C" int cugeo_geometry_cuda_cpp_query_groups_step(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_prepared_view*,const cugeo_geometry_cuda_query_domain*,uint64_t,uint32_t,uint32_t,uint64_t,uint64_t,
                                           void*,const cugeo_geometry_cuda::fragments::PointRegionGroups*,uint64_t*,uint64_t*,cugeo_geometry_cuda_query_control*,void*);
extern "C" int cugeo_geometry_cuda_cpp_query_assemble(const cugeo_geometry_cuda_prepared_view*,const uint64_t*,const uint64_t*,const uint64_t*,int64_t*,uint8_t*,int64_t*,void*);

extern "C" int cugeo_geometry_cuda_cpp_query_invert(uint64_t*,uint64_t,void*);
extern "C" int cugeo_geometry_cuda_cpp_query_selection(const uint64_t*,uint64_t,uint64_t,const uint64_t*,uint64_t*,void*);

// Persistent-lane pair continuation (see query.cu advance_lanes). The
// resident lane count is that of the kernel cugeo_geometry_cuda_cpp_query_pairs_lanes_step
// launches for the same view and operation.
extern "C" int cugeo_geometry_cuda_cpp_query_pairs_resident_lanes(const cugeo_geometry_cuda_prepared_view*,uint32_t,uint64_t*);
extern "C" int cugeo_geometry_cuda_cpp_query_lanes_idle(void*,uint64_t,void*);
extern "C" int cugeo_geometry_cuda_cpp_query_pairs_lanes_step(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_prepared_view*,const cugeo_geometry_cuda_query_domain*,uint64_t,uint32_t,uint32_t,uint64_t,void*,uint64_t*,uint64_t*,uint64_t*,uint64_t,cugeo_geometry_cuda_query_control*,void*);
