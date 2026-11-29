// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_construct_device(cugeo_geometry_cuda_context* context,
    const cugeo_geometry_cuda_cuda_geometry_construct_desc* request,cugeo_geometry_cuda_geometry** out,
    cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out=nullptr;
    return boundary(diagnostic,[&]() -> cugeo_geometry_cuda_status {
        require(context && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing constructor context or output");
        descriptor(request);stats_init(stats);
        require(!request->flags,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown constructor flags");
        for (auto byte:request->reserved0)
            require(!byte,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero constructor reserved field");
        require(request->operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT ||
            request->operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_ENVELOPE,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported constructor operation");
        const auto active=request->operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT ? 2 : 4;
        for (int i=0;i<4;++i) {
            const auto& col=request->ordinates[i];
            if (i<active) {
                require(col.struct_size==sizeof(col),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"constructor column requires exact size");
                descriptor(&col);
            } else {
                const auto* bytes=reinterpret_cast<const uint8_t*>(&col);
                for (size_t j=0;j<sizeof(col);++j)
                    require(!bytes[j],CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"inactive constructor column is nonzero");
            }
        }
        require(context->provider->geometry_construct_device,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement coordinate constructors");
        auto geometry=std::make_unique<cugeo_geometry_cuda_geometry>(context,CUGEO_GEOMETRY_CUDA_WKB,request->rows);
        cugeo_geometry_cuda_stats local=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status=context->provider->geometry_construct_device(context->state,request,&geometry->state,&local,diagnostic);
            if (!status) status=context->provider->geometry_info(context->state,geometry->state,&info,diagnostic);
        }
        stats_copy(stats,local);
        if (status) return status;
        geometry->operand_kind=cugeo_geometry_cuda_geometry_operand_kind(info.kind,info.family_mask);
        geometry->executable=true;
        *out=geometry.release();return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
