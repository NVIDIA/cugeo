// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_selected_relate_device(
    cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_relate_request* request, const cugeo_geometry_cuda_cuda_region_pair_selection_desc* selection,
    cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        owner(c,static_cast<Resource*>(left)); owner(c,static_cast<Resource*>(right));
        descriptor(request); descriptor(selection); stats_init(stats);
        require(out && !selection->flags && !selection->reserved0 && !selection->reserved1,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid relation selection output/flags/reserved");
        require(request->result_kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS || request->result_kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid relation output kind");
        for (auto byte:request->reserved0) require(!byte,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero relation reserved byte");
        for (auto mask:request->requirements)
            require(!(mask & ~15u) && (request->result_kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS || !mask),
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid canonical relation requirement");
        require((left->geometry_kind==CUGEO_GEOMETRY_CUDA_POINT || left->geometry_kind==CUGEO_GEOMETRY_CUDA_REGION) &&
                (right->geometry_kind==CUGEO_GEOMETRY_CUDA_POINT || right->geometry_kind==CUGEO_GEOMETRY_CUDA_REGION),
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"relation requires completed normalized storage");
        require(c->provider->evaluate_selected_relate_device,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider lacks selected relations");
        auto result=std::make_unique<cugeo_geometry_cuda_result>(c);
        cugeo_geometry_cuda_stats local=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
          status=c->provider->evaluate_selected_relate_device(c->state,left->state,right->state,
              request,selection,&result->state,stats ? &local : nullptr,d); }
        stats_copy(stats,local); if (status) return status;
        *out=result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
