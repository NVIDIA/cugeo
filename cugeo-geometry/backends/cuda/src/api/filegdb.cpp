// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_filegdb_device(cugeo_geometry_cuda_context* c,
    const cugeo_geometry_cuda_cuda_filegdb_desc* input,cugeo_geometry_cuda_geometry** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out=nullptr;
    return boundary(diagnostic,[&]() -> cugeo_geometry_cuda_status {
        require(c && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing context or FileGDB geometry output");
        require(input && input->struct_size==sizeof(*input),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid FileGDB descriptor size");
        descriptor(input); stats_init(stats);
        require(!(input->flags&~CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown FileGDB decode flags");
        for (auto word:input->reserved) require(!word,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero FileGDB reserved word");
        require(input->kind==CUGEO_GEOMETRY_CUDA_POINT || input->kind==CUGEO_GEOMETRY_CUDA_REGION || input->kind==CUGEO_GEOMETRY_CUDA_ANY,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported FileGDB geometry kind");
        require(c->provider->geometry_decode_filegdb,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"provider FileGDB decode unavailable");
        auto geometry=std::make_unique<cugeo_geometry_cuda_geometry>(c,input->kind,0);
        auto local=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(c->mutex);
            status=c->provider->geometry_decode_filegdb(c->state,input,&geometry->state,&local,diagnostic);
            if (!status) {
                auto info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
                status=c->provider->geometry_info(c->state,geometry->state,&info,diagnostic);
                if (!status) {
                    geometry->geometry_kind=info.kind; geometry->rows=info.rows;
                    geometry->executable=!(info.family_mask&(CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING));
                }
            }
        }
        stats_copy(stats,local);
        if (status) return status;
        *out=geometry.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
