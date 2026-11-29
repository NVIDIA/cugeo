// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Shared public-envelope validation, before result/staging allocation. These
// builders read host metadata/spans only; evaluated geometry guards stay in
// the provider's GPU preflight. Resource lifetime is held by the public caller.
#include "api_internal.hpp"
#include "../fragments/pair_domain.h"
#include "../fragments/radius.h"
namespace {
bool inactive_radius(const cugeo_geometry_cuda_radius_desc& radius) {
    if (radius.struct_size || radius.mode || radius.scalar_validity ||
        radius.scalar_value!=0 || radius.count || radius.host_values || radius.host_validity ||
        radius.host_values_bytes || radius.host_validity_bytes) return false;
    for (auto word:radius.reserved) if (word) return false;
    return true;
}
void scalar_radius_metadata(const cugeo_geometry_cuda_radius_desc& radius) {
    require(radius.struct_size==sizeof(radius),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"embedded radius requires exact structure size");
    descriptor(&radius);
    require(radius.mode==CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"prepared DWithin supports scalar radius only");
    const char* message=nullptr;
    const auto status=cugeo_geometry_cuda_cpp_radius_validate(&radius,1,&message); require(!status,status,message);
}
void result_metadata(cugeo_geometry_cuda_stats* stats,const void* out) {
    stats_init(stats); require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result output");
}
template<class Request>
void pairing_tuple(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,const Request* request) {
    owner(c,points); owner(c,regions); descriptor(request);
    require(!request->flags,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown pairing flags");
    require(request->operand_order <= CUGEO_GEOMETRY_CUDA_REGION_POINT &&
                ((request->operation >= CUGEO_GEOMETRY_CUDA_INTERSECTS && request->operation <= CUGEO_GEOMETRY_CUDA_COVERED_BY) ||
                 request->operation == CUGEO_GEOMETRY_CUDA_TOUCHES) &&
                operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT &&
                (operation_kind(regions, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION || operation_kind(regions) == CUGEO_GEOMETRY_CUDA_POINT),
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unsupported operation/geometry tuple");
}
void pairing_metadata(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,
                      const cugeo_geometry_cuda_pairing_request* request) {
    pairing_tuple(c,points,regions,request);
    require(c->provider->evaluate_pairing,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"provider does not implement pair domains");
    const char* message=nullptr; const auto status=cugeo_geometry_cuda_cpp_pair_domain_validate(points->rows,regions->rows,request,&message);
    require(!status,status,message);
}
void prepared_metadata(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_index* index,
                       const cugeo_geometry_cuda_prepared_request* request,bool cursor=false,
                       bool require_prepared_dispatch=true,
                       bool allow_reduction_proximity=false) {
    owner(c,points); owner(c,index); descriptor(request);
    require(!request->flags,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown prepared flags");
    require(request->operand_order <= CUGEO_GEOMETRY_CUDA_REGION_POINT && operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unsupported operation/geometry tuple");
    const bool topology=(request->operation>=CUGEO_GEOMETRY_CUDA_INTERSECTS && request->operation<=CUGEO_GEOMETRY_CUDA_COVERED_BY) ||
        request->operation==CUGEO_GEOMETRY_CUDA_TOUCHES;
    const bool proximity=request->operation==CUGEO_GEOMETRY_CUDA_DWITHIN;
    require(topology || ((cursor || allow_reduction_proximity) && proximity),CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported operation/geometry tuple");
    if (topology) require(inactive_radius(request->radius),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"topology requires an inactive radius descriptor");
    else scalar_radius_metadata(request->radius);
    require(cursor ? request->consumer==CUGEO_GEOMETRY_CUDA_EMIT_PAIRS : request->consumer>=CUGEO_GEOMETRY_CUDA_COUNT_ROWS && request->consumer<=CUGEO_GEOMETRY_CUDA_NOT_EXISTS,
        CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported fragment consumer");
    if (require_prepared_dispatch) {
        if (cursor) require(c->provider->cursor_create && c->provider->cursor_destroy && c->provider->cursor_next,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"provider does not implement pair cursors");
        else require(c->provider->execute_prepared,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"provider does not implement prepared fragments");
    }
}
void point_region_reduction_metadata(
    cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_cuda_point_region_reduction_desc* request) {
    descriptor(request);
    require(!request->flags && !request->reserved0 && !request->reserved1,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "unknown point-region reduction flags or reserved field");
    require(request->spatial.struct_size==sizeof(request->spatial),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "embedded prepared request requires exact structure size");
    prepared_metadata(context,points,index,&request->spatial,false,false,true);
    require(request->spatial.operand_order==CUGEO_GEOMETRY_CUDA_POINT_REGION &&
                request->spatial.consumer==CUGEO_GEOMETRY_CUDA_COUNT_ROWS,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "reduction requires Point-to-Region CountRows spatial metadata");
    require(request->accumulator_count>0 &&
                request->accumulator_count<=CUGEO_GEOMETRY_CUDA_POINT_REGION_MAX_ACCUMULATORS,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "point-region reduction accumulator count is unsupported");
    require(request->accumulator_count<=
                UINT64_MAX/sizeof(cugeo_geometry_cuda_cuda_point_region_accumulator_desc) &&
                request->accumulators_bytes==request->accumulator_count*
                    sizeof(cugeo_geometry_cuda_cuda_point_region_accumulator_desc) &&
                request->accumulators,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "point-region reduction accumulator descriptor span mismatch");
    require(reinterpret_cast<uintptr_t>(request->accumulators)%
                    alignof(cugeo_geometry_cuda_cuda_point_region_accumulator_desc)==0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "misaligned point-region reduction accumulator descriptors");
    for(uint64_t i=0;i<request->accumulator_count;++i) {
        require(request->accumulators[i].struct_size==
                    sizeof(cugeo_geometry_cuda_cuda_point_region_accumulator_desc),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "accumulator descriptors require exact structure size");
        descriptor(request->accumulators+i);
    }
    require(context->provider->reduce_prepared_point_regions,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
            "provider does not implement prepared point-region reduction");
}
}
