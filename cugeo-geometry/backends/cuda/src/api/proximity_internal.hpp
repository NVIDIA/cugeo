// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "request_metadata.hpp"
#include "../fragments/pair_domain.h"
#include "../fragments/radius.h"
namespace {
void radius_descriptor(const cugeo_geometry_cuda_radius_desc& radius,uint64_t pairs) {
    require(radius.struct_size==sizeof(radius),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"embedded radius requires exact structure size");
    descriptor(&radius); const char* message=nullptr;
    const auto status=cugeo_geometry_cuda_cpp_radius_validate(&radius,pairs,&message); require(!status,status,message);
}
void dwithin_pairs_descriptor(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* left,cugeo_geometry_cuda_geometry* right,const cugeo_geometry_cuda_dwithin_pairs_request* request) {
    owner(c,left); owner(c,right); descriptor(request);
    require(!request->flags,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown DWithin pair flags");
    require((operation_kind(left) == CUGEO_GEOMETRY_CUDA_POINT &&
             (operation_kind(right) == CUGEO_GEOMETRY_CUDA_POINT || operation_kind(right, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION)) ||
                (operation_kind(left, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION && operation_kind(right) == CUGEO_GEOMETRY_CUDA_POINT),
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unsupported DWithin geometry tuple");
    const cugeo_geometry_cuda_pair_span span{request->mode,request->pair_count,request->left_indices,request->right_indices,
        request->left_indices_bytes,request->right_indices_bytes};
    const char* message=nullptr; const auto status=cugeo_geometry_cuda_cpp_pair_span_validate(left->rows,right->rows,&span,&message);
    require(!status,status,message); radius_descriptor(request->radius,request->pair_count);
    require(c->provider->evaluate_dwithin_pairs,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"provider does not implement DWithin pairs");
}
}
