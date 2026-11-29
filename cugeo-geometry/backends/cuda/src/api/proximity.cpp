// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "proximity_internal.hpp"
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_dwithin_pairs(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* left,cugeo_geometry_cuda_geometry* right,const cugeo_geometry_cuda_dwithin_pairs_request* request,cugeo_geometry_cuda_result** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        dwithin_pairs_descriptor(c,left,right,request); result_metadata(stats,out);
        auto result=std::make_unique<cugeo_geometry_cuda_result>(c); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
            status=c->provider->evaluate_dwithin_pairs(c->state,left->state,right->state,request,nullptr,&result->state,&s,d); }
        stats_copy(stats,s); if (status) return status; *out=result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
