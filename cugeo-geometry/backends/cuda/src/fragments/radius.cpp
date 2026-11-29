// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "radius.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_cpp_radius_validate(const cugeo_geometry_cuda_radius_desc* r,uint64_t pairs,const char** message) {
    auto reject=[&](cugeo_geometry_cuda_status status,const char* text) { *message=text; return status; };
    *message="";
    if (r->mode==CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR) {
        if (r->count!=1 || r->scalar_validity>1 || r->host_values || r->host_validity || r->host_values_bytes || r->host_validity_bytes)
            return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"scalar radius requires count one, validity 0/1 and inactive host spans");
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    if (r->mode!=CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR) return reject(CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported radius mode");
    uint64_t bits=0; std::memcpy(&bits,&r->scalar_value,sizeof(bits));
    if (r->scalar_validity || bits || r->count!=pairs)
        return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"per-pair radius requires zero scalar fields and declared occurrence count");
    if (r->count>UINT64_MAX/8 || r->count>SIZE_MAX/8)
        return reject(CUGEO_GEOMETRY_CUDA_CAPACITY,"radius byte extent overflow");
    const uint64_t bytes=r->count*8;
    if (r->host_values_bytes!=bytes || r->host_validity_bytes!=r->count || (r->count && (!r->host_values || !r->host_validity)))
        return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"per-pair radius requires exact host value/validity spans");
    if (reinterpret_cast<uintptr_t>(r->host_values)%alignof(double))
        return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned radius value span");
    for (uint64_t i=0;i<r->count;++i)
        if (r->host_validity[i]>1) return reject(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"radius validity must contain only zero or one");
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
