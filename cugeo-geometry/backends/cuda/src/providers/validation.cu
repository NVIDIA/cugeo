// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include "../geometry/region_layout.h"
#include "../device/srid_labels.h"
#include <cuda_runtime.h>
#include <algorithm>

namespace {
using cugeo_geometry_cuda::geometry::column_of;
__global__ void offsets_kernel(cugeo_geometry_cuda_geometry_desc d,int* error) {
    const auto g=column_of(d);
    const auto count=max(d.rows,max(d.parts,d.rings));
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<=count;i+=uint64_t(gridDim.x)*blockDim.x)
        if (!cugeo_geometry_cuda::geometry::region_offsets(g,i)) atomicExch(error,1);
}
// Every row, NULL rows included, must hold a family of family_mask (a subset
// of fill_families; Point rows have none) and a dimension of axes_mask.
// present[0] and present[1] gain the family and dimension bits of the rows
// that are not NULL, and present[2] the dimension bits of those that are
// Points.
__global__ void contents_kernel(cugeo_geometry_cuda_geometry_desc d,uint32_t family_mask,uint32_t axes_mask,int* error,
                                unsigned long long* empty_parts,uint32_t* present) {
    if (atomicAdd(error,0)) return;
    const auto begin=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x,step=uint64_t(gridDim.x)*blockDim.x;
    const auto g=column_of(d);
    uint64_t ringless=0;
    uint32_t present_families=0,present_axes=0,point_axes=0;
    for (uint64_t row=begin;row<d.rows;row+=step) {
        if (d.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE && d.states[row]<=CUGEO_GEOMETRY_CUDA_NONEMPTY && d.states[row]!=CUGEO_GEOMETRY_CUDA_NULL &&
            (d.row_srid[row]<0 || d.row_srid[row]>999999)) {
            atomicExch(error,1);
            continue;
        }
        if (d.kind==CUGEO_GEOMETRY_CUDA_POINT ? !cugeo_geometry_cuda::geometry::point_row(d.states,d.dimensions,row)
                                : !cugeo_geometry_cuda::geometry::region_row(g,4,row,family_mask)) {
            atomicExch(error,1);
            continue;
        }
        if (!(axes_mask >> d.dimensions[row] & 1u)) {
            atomicExch(error,1);
            continue;
        }
        if (d.states[row]!=CUGEO_GEOMETRY_CUDA_NULL) {
            const bool point=d.kind==CUGEO_GEOMETRY_CUDA_POINT || d.families[row]==1;
            present_families|=point ? uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT) : 1u<<(d.families[row]-1);
            present_axes|=1u<<d.dimensions[row];
            if (point) point_axes|=1u<<d.dimensions[row];
        }
        if (d.kind==CUGEO_GEOMETRY_CUDA_POINT) continue;
        ringless+=cugeo_geometry_cuda::geometry::ringless_parts(d.part_rings,d.row_parts[row],d.row_parts[row+1]);
    }
    if (ringless) atomicAdd(empty_parts,static_cast<unsigned long long>(ringless));
    if (present_families) atomicOr(present,present_families);
    if (present_axes) atomicOr(present+1,present_axes);
    if (point_axes) atomicOr(present+2,point_axes);
    if (d.kind==CUGEO_GEOMETRY_CUDA_POINT) return;
    for (uint64_t vertex=begin;vertex<d.vertices;vertex+=step)
        if (!cugeo_geometry_cuda::geometry::finite_xy(d.coordinates,4,vertex)) atomicExch(error,1);
}
unsigned blocks(uint64_t n) { return unsigned(std::max<uint64_t>(1,std::min<uint64_t>(256,(n+127)/128))); }
}
extern "C" int cugeo_geometry_cuda_cpp_validation_ready() {
    cudaFuncAttributes attributes{};
    auto status=cudaFuncGetAttributes(&attributes,offsets_kernel);
    if (status!=cudaSuccess) return int(status);
    if (attributes.localSizeBytes) return int(cudaErrorNotSupported);
    status=cudaFuncGetAttributes(&attributes,contents_kernel);
    if (status!=cudaSuccess) return int(status);
    return attributes.localSizeBytes ? int(cudaErrorNotSupported) : int(cudaSuccess);
}
extern "C" int cugeo_geometry_cuda_cpp_validate_geometry_device(const cugeo_geometry_cuda_geometry_desc* d,uint32_t family_mask,
                                                  uint32_t axes_mask,void* stream,int* error,
                                                  uint64_t* empty_parts,uint32_t* present,uint64_t* launches) {
    auto status=cudaMemsetAsync(error,0,4,static_cast<cudaStream_t>(stream));
    if (status!=cudaSuccess) return int(status);
    status=cudaMemsetAsync(empty_parts,0,8,static_cast<cudaStream_t>(stream));
    if (status!=cudaSuccess) return int(status);
    status=cudaMemsetAsync(present,0,12,static_cast<cudaStream_t>(stream));
    if (status!=cudaSuccess) return int(status);
    *launches=0;
    if (d->kind==CUGEO_GEOMETRY_CUDA_REGION) {
        offsets_kernel<<<blocks(std::max({d->rows,d->parts,d->rings})+1),128,0,static_cast<cudaStream_t>(stream)>>>(*d,error);
        status=cudaGetLastError(); if (status!=cudaSuccess) return int(status); ++*launches;
    }
    contents_kernel<<<blocks(std::max({d->rows,d->vertices,d->rings})),128,0,static_cast<cudaStream_t>(stream)>>>(
        *d,family_mask,axes_mask,error,reinterpret_cast<unsigned long long*>(empty_parts),present);
    status=cudaGetLastError(); if (status==cudaSuccess) ++*launches; return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_srid_bounds(cugeo_geometry_cuda_srid_domain domain,void* scratch,uint64_t* bytes,
                                     cugeo_geometry_cuda_srid_bounds* result,void* stream) {
    return cugeo_geometry_cuda::srid_labels::bounds(domain,scratch,bytes,result,stream);
}
extern "C" int cugeo_geometry_cuda_cpp_srid_pair_labels(cugeo_geometry_cuda_srid_domain left,cugeo_geometry_cuda_srid_domain right,
    uint64_t count,int32_t uniform,uint32_t per_value,int32_t* output,
    cugeo_geometry_cuda_srid_pair_control* control,void* stream) {
    return cugeo_geometry_cuda::srid_labels::pair_labels(left,right,count,uniform,per_value,output,control,stream);
}
extern "C" int cugeo_geometry_cuda_cpp_srid_group_bounds(cugeo_geometry_cuda_srid_domain domain,const uint64_t* offsets,
    uint64_t groups,void* scratch,uint64_t* bytes,cugeo_geometry_cuda_srid_bounds* result,void* stream) {
    return cugeo_geometry_cuda::srid_labels::group_bounds(domain,offsets,groups,scratch,bytes,result,stream);
}

extern "C" int cugeo_geometry_cuda_cpp_srid_gather(const int32_t* source,const uint64_t* keys,
    const uint8_t* states,uint64_t count,int32_t* output,uint32_t key_shift,void* stream) {
    return int(cub::DeviceFor::Bulk(count,cugeo_geometry_cuda::srid_labels::GatherLabels{source,keys,states,output,key_shift},
        static_cast<cudaStream_t>(stream)));
}
