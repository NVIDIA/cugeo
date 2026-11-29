// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_measure_region_pair_areas_device(
    cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* left,cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_cuda_region_pair_selection_desc* selection,cugeo_geometry_cuda_result** out,
    cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out=nullptr;
    return boundary(diagnostic,[&]() -> cugeo_geometry_cuda_status {
        owner(context,left);owner(context,right);descriptor(selection);
        stats_init(stats);require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "missing region pair area output");
        require(!(selection->flags&~uint32_t{CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY}) &&
                !selection->reserved0 && !selection->reserved1,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown region pair area flags or reserved field");
        require(operation_kind(left, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION && operation_kind(right, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "region pair area requires region geometry");
        require(context->provider->measure_region_pair_areas_device,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement device region pair area");
        auto result=std::make_unique<cugeo_geometry_cuda_result>(context);
        cugeo_geometry_cuda_stats local=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            status=context->provider->measure_region_pair_areas_device(
                context->state,left->state,right->state,selection,&result->state,
                &local,diagnostic);
        }
        stats_copy(stats,local);if (status) return status;
        *out=result.release();return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_region_pair_areas_host(
    cugeo_geometry_cuda_result* result,uint64_t* left_rows,uint64_t* right_rows,
    double* area1,double* area2,double* overlap,uint8_t* area1_validity,
    uint8_t* area2_validity,uint8_t* overlap_validity,uint64_t capacity,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    return boundary(diagnostic,[&]() -> cugeo_geometry_cuda_status {
        require(result,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result");
        require(result->provider->result_copy_region_pair_areas,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement region pair area host export");
        std::lock_guard<std::mutex> lock(result->owner->mutex);
        return result->provider->result_copy_region_pair_areas(
            result->owner->state,result->state,left_rows,right_rows,area1,area2,
            overlap,area1_validity,area2_validity,overlap_validity,capacity,
            diagnostic);
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_region_pair_areas_device(
    cugeo_geometry_cuda_result* result,CUstream consumer,
    cugeo_geometry_cuda_cuda_region_pair_area_result_view* view,cugeo_geometry_cuda_device_lease** out,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
    if (out) *out=nullptr;
    return boundary(diagnostic,[&]() -> cugeo_geometry_cuda_status {
        require(result && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "missing result or lease output");descriptor(view);
        require(!view->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        require(result->provider->result_borrow_region_pair_areas,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement region pair area device export");
        auto lease=std::make_unique<cugeo_geometry_cuda_device_lease>(result);
        cugeo_geometry_cuda_cuda_region_pair_area_result_view internal=
            CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_region_pair_area_result_view);
        cugeo_geometry_cuda_status status;
        {
            std::lock_guard<std::mutex> lock(result->owner->mutex);
            cugeo_geometry_cuda_result_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
            status=result->provider->result_info(result->owner->state,
                                                  result->state,&info,diagnostic);
            if (!status) {
                require(info.kind==CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                    "result does not contain region pair areas");
                status=lease->borrow([&](void** private_lease) {
                    return result->provider->result_borrow_region_pair_areas(
                        result->owner->state,result->state,consumer,&internal,
                        private_lease,diagnostic);
                });
            }
            if (!status) {
                void* expected_context=nullptr;int32_t expected_device=-1;
                status=result->provider->context_identity(result->owner->state,
                    &expected_context,&expected_device,diagnostic);
                const bool valid=!status &&
                    internal.struct_size==sizeof(internal) &&
                    internal.kind==CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS &&
                    internal.provider==result->provider->provider &&
                    internal.length<=internal.capacity &&
                    internal.cuda_context==expected_context &&
                    internal.device_ordinal==expected_device &&
                    !internal.reserved0;
                bool pointers=internal.length==0 ||
                    (internal.left_rows && internal.right_rows && internal.area1 &&
                     internal.area2 && internal.overlap && internal.area1_validity &&
                     internal.area2_validity && internal.overlap_validity);
                bool reserved=true;for (auto word:internal.reserved) reserved&=!word;
                if (!valid || !pointers || !reserved) {
                    lease->retire_unpublished();
                    require(false,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                        "provider region pair area result-view ABI");
                }
            }
        }
        if (status) return status;
        const auto size=view->struct_size;*view=internal;view->struct_size=size;
        *out=lease.release();return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
