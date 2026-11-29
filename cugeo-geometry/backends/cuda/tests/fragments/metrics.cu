// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/fragments/query.h"
#include "../../src/fragments/consumers.cuh"
#include "../../src/fragments/count_bound.h"
#include <iostream>
static_assert(cugeo_geometry_cuda_cpp_pair_count_fits(0,UINT64_MAX));
static_assert(cugeo_geometry_cuda_cpp_pair_count_fits(UINT64_MAX,1));
static_assert(!cugeo_geometry_cuda_cpp_pair_count_fits(UINT64_MAX,2));
static_assert(!cugeo_geometry_cuda_cpp_pair_count_fits(1ull<<32,1ull<<32));
static_assert(cugeo_geometry_cuda_cpp_pair_count_fits((1ull<<32)-1,(1ull<<32)+1));
static_assert(cugeo_geometry_cuda_cpp_signed_pair_count_fits(0,UINT64_MAX));
static_assert(cugeo_geometry_cuda_cpp_signed_pair_count_fits(UINT64_MAX,0));
static_assert(cugeo_geometry_cuda_cpp_signed_pair_count_fits(1,INT64_MAX));
static_assert(!cugeo_geometry_cuda_cpp_signed_pair_count_fits(1,uint64_t(INT64_MAX)+1));
static_assert(cugeo_geometry_cuda_cpp_signed_pair_count_fits(2,INT64_MAX/2));
static_assert(!cugeo_geometry_cuda_cpp_signed_pair_count_fits(2,uint64_t(INT64_MAX)/2+1));
static_assert(cugeo_geometry_cuda_cpp_signed_pair_count_fits(3037000499,3037000499));
static_assert(!cugeo_geometry_cuda_cpp_signed_pair_count_fits(3037000500,3037000500));
static_assert(!cugeo_geometry_cuda_cpp_signed_pair_count_fits(UINT64_MAX,2));
static_assert(!cugeo_geometry_cuda_cpp_signed_pair_count_fits(1ull<<32,1ull<<31));
__global__ void accumulate(unsigned long long* values,int* error) {
    cugeo_geometry_cuda::fragments::metric_increment(values,error,true);
    if (!blockIdx.x && !threadIdx.x) {
        cugeo_geometry_cuda::fragments::metric_increment(values+1,error+1,true);
        cugeo_geometry_cuda::fragments::metric_increment(values+2,error+2,false);
        cugeo_geometry_cuda::fragments::checked_increment(values+3,1,error+3);
    }
}
int main() {
    unsigned long long *values=nullptr,host[]={0,UINT64_MAX-1,UINT64_MAX,INT64_MAX}; int *error=nullptr,errors[4]{};
    if (cudaMalloc(&values,sizeof(host)) || cudaMalloc(&error,sizeof(errors)) || cudaMemcpy(values,host,sizeof(host),cudaMemcpyHostToDevice) || cudaMemset(error,0,sizeof(errors))) return 1;
    accumulate<<<32,128>>>(values,error);
    if (cudaGetLastError() || cudaMemcpy(host,values,sizeof(host),cudaMemcpyDeviceToHost) || cudaMemcpy(errors,error,sizeof(errors),cudaMemcpyDeviceToHost)) return 1;
    if (host[0]!=4096 || errors[0] || host[1]!=UINT64_MAX || errors[1] || host[2]!=UINT64_MAX || errors[2]!=2 || host[3]!=INT64_MAX || errors[3]!=2) return 1;
    if (cudaFree(values) || cudaFree(error)) return 1;
    std::cout<<"Cartesian telemetry bound extremes, parallel bounded accumulation, unbounded telemetry and signed count overflow rejection pass\n";
}
