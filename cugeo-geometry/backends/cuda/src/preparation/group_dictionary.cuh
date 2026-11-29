// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "group_domain.h"
#include <cub/block/block_reduce.cuh>

namespace cugeo_geometry_cuda_group_dictionary {

struct AnyUnknown {
    __device__ unsigned operator()(unsigned a,unsigned b) const {return a|b;}
};
template<bool TrackMembers>
__device__ __forceinline__ unsigned encode_rows(const int64_t* keys,const uint8_t* valid,uint64_t count,
    const Dictionary& dictionary,uint64_t* codes,int64_t* group_keys,uint8_t* group_valid) {
    const uint64_t start=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(uint64_t j=start;j<dictionary.count;j+=stride) {
        group_keys[j]=dictionary.keys[j];group_valid[j]=dictionary.valid[j];
    }
    unsigned local_unknown=0;
    for(uint64_t i=start;i<count;i+=stride) {
        const auto present=valid[i];
        const int64_t key=present ? keys[i] : 0;
        unsigned j=0;
        for(;j<dictionary.count;++j)
            if(dictionary.valid[j]==present && (!present || dictionary.keys[j]==key)) break;
        codes[i]=j;
        if constexpr (TrackMembers) local_unknown|=j==dictionary.count ? (1u<<capacity) : (1u<<j);
        else local_unknown|=unsigned(j==dictionary.count);
    }
    return local_unknown;
}

__global__ void encode(const int64_t* keys,const uint8_t* valid,uint64_t count,
    Dictionary dictionary,uint64_t* codes,int64_t* group_keys,uint8_t* group_valid,int* unknown) {
    const auto local_unknown=encode_rows<false>(keys,valid,count,dictionary,codes,group_keys,group_valid);
    // All 128 threads participate after their potentially unequal row loops.
    using Reduce=cub::BlockReduce<unsigned,128>;
    __shared__ Reduce::TempStorage reduction_storage;
    const auto any=Reduce(reduction_storage).Reduce(local_unknown,AnyUnknown{});
    if(threadIdx.x==0 && any)atomicExch(unknown,1);
}
// Each proposed member must occur, and no device key may be outside the domain.
// This guards missing as well as extra values in stale private host hints.
__global__ void encode_verified(const int64_t* keys,const uint8_t* valid,uint64_t count,
    Dictionary dictionary,uint64_t* codes,int64_t* group_keys,uint8_t* group_valid,unsigned* observed) {
    const auto local=encode_rows<true>(keys,valid,count,dictionary,codes,group_keys,group_valid);
    using Reduce=cub::BlockReduce<unsigned,128>;
    __shared__ Reduce::TempStorage storage;
    const auto mask=Reduce(storage).Reduce(local,AnyUnknown{});
    if(threadIdx.x==0 && mask) atomicOr(observed,mask);
}
} // namespace cugeo_geometry_cuda_group_dictionary
