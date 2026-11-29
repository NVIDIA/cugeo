// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pair_domain.h"
#include <cstddef>
#include <cstdint>
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_cpp_pair_span_validate(uint64_t points,uint64_t regions,const cugeo_geometry_cuda_pair_span* r,const char** message) {
    auto reject=[&](cugeo_geometry_cuda_status status,const char* text) { *message=text; return status; };
    *message="";
    if (r->mode<CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED || r->mode>CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT) return reject(CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported pair domain mode");
    if (r->mode!=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED) {
        if (r->left_indices || r->right_indices || r->left_indices_bytes || r->right_indices_bytes)
            return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"aligned/broadcast pairing does not accept index maps");
        if (r->mode==CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED && (points!=regions || r->pair_count!=points))
            return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"aligned pairing requires equal lengths and matching pair_count");
        if (r->mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT && (points!=1 || r->pair_count!=regions))
            return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"left broadcast requires exactly one left row and matching right count");
        if (r->mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT && (regions!=1 || r->pair_count!=points))
            return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"right broadcast requires exactly one right row and matching left count");
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    if (r->pair_count>UINT64_MAX/8 || r->pair_count>SIZE_MAX/8) return reject(CUGEO_GEOMETRY_CUDA_CAPACITY,"pair index byte extent overflow");
    const uint64_t bytes=r->pair_count*8;
    if (r->left_indices_bytes!=bytes || r->right_indices_bytes!=bytes || (bytes && (!r->left_indices || !r->right_indices)))
        return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"indexed pairing requires two exact index spans");
    if (reinterpret_cast<uintptr_t>(r->left_indices)%8 || reinterpret_cast<uintptr_t>(r->right_indices)%8)
        return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned pair index span");
    for (uint64_t i=0;i<r->pair_count;++i)
        if ((r->left_indices[i]!=UINT64_MAX && r->left_indices[i]>=points) ||
            (r->right_indices[i]!=UINT64_MAX && r->right_indices[i]>=regions))
            return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"pair map index outside original input rows");
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_cpp_pair_domain_validate(uint64_t points,uint64_t regions,const cugeo_geometry_cuda_pairing_request* r,const char** message) {
    const cugeo_geometry_cuda_pair_span span{r->mode,r->pair_count,r->point_indices,r->region_indices,r->point_indices_bytes,r->region_indices_bytes};
    return cugeo_geometry_cuda_cpp_pair_span_validate(points,regions,&span,message);
}
