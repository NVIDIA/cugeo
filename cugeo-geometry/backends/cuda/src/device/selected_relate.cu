// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "selected_relate.h"
#include "../geometry/region_region.cuh"
#include "../fragments/persistent_lanes.cuh"
#include "pair_rows.cuh"
#include <cuda_runtime.h>
#include <algorithm>

namespace {
struct Row {
    cugeo_geometry_cuda_relate_source source;
    uint64_t row, slot;
    uint8_t state, family;
    __device__ Row(cugeo_geometry_cuda_relate_source s,uint64_t r):source(s),row(r),
        slot(s.operand_rows.slot(r)),state(s.states[slot]),
        family(s.point ? 1 : s.region.families[slot]) {}
    __device__ uint64_t vertex() const {
        return source.point ? slot : source.region.ring_coordinates[
            source.region.part_rings[source.region.row_parts[source.region.operand_rows.offset(row,false)]]];
    }
    __device__ double coordinate(unsigned axis) const { return source.coordinates[4*vertex()+axis]; }
    __device__ bool finite() const {
        if (state==CUGEO_GEOMETRY_CUDA_EMPTY) return true;
        if (family==1) return isfinite(coordinate(0)) && isfinite(coordinate(1));
        const auto& z=source.region;
        const auto first=z.row_parts[z.operand_rows.offset(row,false)];
        const auto last=z.row_parts[z.operand_rows.offset(row,true)];
        for (auto v=z.ring_coordinates[z.part_rings[first]];
             v<z.ring_coordinates[z.part_rings[last]];++v)
            if (!isfinite(source.coordinates[4*v]) || !isfinite(source.coordinates[4*v+1])) return false;
        return true;
    }
};
// The Point/areal profile uses nominal areal dimensions independently of validity.
__device__ unsigned cells(const Row& left,const Row& right,uint8_t* matrix) {
    const auto admitted=[] (uint8_t family) { return family==1 || family==3 || family==6; };
    if (!admitted(left.family) || !admitted(right.family) || (left.family!=1 && right.family!=1) ||
        (!left.source.point && left.source.region.imaged(left.slot)) ||
        (!right.source.point && right.source.region.imaged(right.slot))) return 1;
    if (left.source.dimensions[left.slot]!=CUGEO_GEOMETRY_CUDA_XY || right.source.dimensions[right.slot]!=CUGEO_GEOMETRY_CUDA_XY) return 1;
    if (left.source.srid!=right.source.srid) return 2;
    if (!left.finite() || !right.finite()) return 1;
    for (unsigned j=0;j<9;++j) matrix[j]='F';
    matrix[8]='2';
    if (left.state==CUGEO_GEOMETRY_CUDA_EMPTY || right.state==CUGEO_GEOMETRY_CUDA_EMPTY) {
        if (left.state!=CUGEO_GEOMETRY_CUDA_EMPTY) {
            matrix[2]=left.family==1 ? '0' : '2';
            if (left.family!=1) matrix[5]='1';
        }
        if (right.state!=CUGEO_GEOMETRY_CUDA_EMPTY) {
            matrix[6]=right.family==1 ? '0' : '2';
            if (right.family!=1) matrix[7]='1';
        }
        return 0;
    }
    if (left.family==1 && right.family==1) {
        if (left.coordinate(0)==right.coordinate(0) && left.coordinate(1)==right.coordinate(1)) matrix[0]='0';
        else { matrix[2]='0'; matrix[6]='0'; }
        return 0;
    }
    const bool transpose=left.family!=1;
    const auto& point=transpose ? right : left;
    const auto& area=transpose ? left : right;
    auto support=cugeo_geometry_cuda::geometry::region_region::OrientationSupport::supported;
    const auto location=cugeo_geometry_cuda::geometry::region_region::classify_row<true,true>(
        area.source.region,area.row,point.coordinate(0),point.coordinate(1),support);
    using Location=cugeo_geometry_cuda::geometry::region_region::PointLocation;
    matrix[location==Location::interior ? 0 : location==Location::boundary ? 1 : 2]='0';
    matrix[6]='2'; matrix[7]='1';
    if (transpose) for (unsigned r=0;r<3;++r) for (unsigned c=r+1;c<3;++c) {
        const auto value=matrix[r*3+c]; matrix[r*3+c]=matrix[c*3+r]; matrix[c*3+r]=value;
    }
    return 0;
}
__device__ bool matches(const uint8_t* matrix,const cugeo_geometry_cuda_relate_request& request) {
    for (unsigned j=0;j<9;++j) {
        const auto bit=matrix[j]=='F' ? 1u : 2u << (matrix[j]-'0');
        if (!(request.requirements[j] & bit)) return false;
    }
    return true;
}
__global__ void evaluate(cugeo_geometry_cuda_relate_source left,cugeo_geometry_cuda_relate_source right,
    cugeo_geometry_cuda_relate_request request,const uint64_t* lrows,const uint64_t* rrows,
    uint64_t count,uint8_t* values,uint8_t* valid,uint8_t* bitmap,cugeo_geometry_cuda_relate_control* control) {
    // Each spatial lane owns eight occurrences and their Arrow validity byte.
    for (uint64_t group=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
         group<count/8+(count%8!=0);group+=uint64_t(gridDim.x)*blockDim.x) {
        uint8_t bits=0;
        for (uint64_t i=group*8;i<count && i<group*8+8;++i) {
            const auto lrow=lrows[i],rrow=rrows[i];
            const auto bad=cugeo_geometry_cuda::pair_rows::bad_key(lrow,left.rows,rrow,right.rows,i);
            if (bad!=~0ull) atomicMin(&control->bad_key,bad);
            if (!values) continue;
            valid[i]=0;
            if (request.result_kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS) values[i]=0;
            else for (unsigned j=0;j<9;++j) values[9*i+j]='F';
            if (bad!=~0ull || lrow==UINT64_MAX || rrow==UINT64_MAX) continue;
            const Row l(left,lrow),r(right,rrow);
            if (l.state==CUGEO_GEOMETRY_CUDA_NULL || r.state==CUGEO_GEOMETRY_CUDA_NULL) continue;
            uint8_t matrix[9];
            const auto status=cells(l,r,matrix);
            if (status) { atomicMin(&control->error,static_cast<unsigned long long>(i*4+status)); continue; }
            valid[i]=1; bits|=uint8_t(1u<<(i%8));
            if (request.result_kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS) values[i]=matches(matrix,request);
            else for (unsigned j=0;j<9;++j) values[9*i+j]=matrix[j];
        }
        if (bitmap) bitmap[group]=bits;
    }
}
}
extern "C" int cugeo_geometry_cuda_cpp_selected_relate(cugeo_geometry_cuda_relate_source left,cugeo_geometry_cuda_relate_source right,
    cugeo_geometry_cuda_relate_request request,const uint64_t* lrows,const uint64_t* rrows,uint64_t count,
    uint8_t* values,uint8_t* valid,uint8_t* bitmap,cugeo_geometry_cuda_relate_control* control,void* stream) {
    auto s=static_cast<cudaStream_t>(stream);
    auto status=cudaMemsetAsync(control,0xff,sizeof(*control),s);
    if (status!=cudaSuccess || !count) return status;
    const auto groups=count/8+(count%8!=0);
    int device=0,sms=0,warp=0,max_threads=0,minimum_grid=0,threads=0;
    if ((status=cudaGetDevice(&device))!=cudaSuccess) return status;
    if ((status=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device))!=cudaSuccess) return status;
    if ((status=cudaDeviceGetAttribute(&warp,cudaDevAttrWarpSize,device))!=cudaSuccess) return status;
    if ((status=cudaDeviceGetAttribute(&max_threads,cudaDevAttrMaxThreadsPerBlock,device))!=cudaSuccess) return status;
    const auto per_sm=groups/sms+(groups%sms!=0);
    const auto limit=int(std::min<uint64_t>(max_threads,(per_sm+warp-1)/warp*warp));
    status=cudaOccupancyMaxPotentialBlockSize(&minimum_grid,&threads,evaluate,0,limit);
    if (status!=cudaSuccess) return status;
    uint64_t lanes=UINT64_MAX;
    if (const auto error=cugeo_geometry_cuda::fragments::fold_resident_lanes(evaluate,unsigned(threads),&lanes)) return error;
    const auto blocks=unsigned(std::min<uint64_t>(lanes/threads,groups/threads+(groups%threads!=0)));
    evaluate<<<blocks,threads,0,s>>>(left,right,request,lrows,rrows,count,values,valid,bitmap,control);
    return cudaGetLastError();
}
