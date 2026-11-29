// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "proximity.h"
#include "warp_aggregate.cuh"
#include "../geometry/proximity.cuh"
#include <cuda_runtime.h>
#include <cstddef>
#include <initializer_list>

namespace {
struct State {
    cugeo_geometry_cuda::proximity::RegionState region;
    uint64_t point;
    double radius;
    int done;
};
__device__ uint64_t point_index(cugeo_geometry_cuda_pair_domain domain,uint64_t base,uint64_t i) {
    return domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED ? domain.point_indices[i] :
        domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT ? 0 : base+i;
}
__device__ uint64_t right_index(cugeo_geometry_cuda_pair_domain domain,uint64_t base,uint64_t i) {
    return domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED || !domain.mode ? domain.region_indices[i] :
        domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION ? 0 : base+i;
}
__device__ void first(uint64_t* address,uint64_t row) {
    atomicMin(reinterpret_cast<unsigned long long*>(address),static_cast<unsigned long long>(row));
}
__device__ int begin_pair(uint64_t left,uint64_t right,uint64_t left_rows,uint64_t right_rows,
    const uint8_t* left_states,const uint8_t* right_states,
    cugeo_geometry_cuda::geometry::OperandRows left_map,cugeo_geometry_cuda::geometry::OperandRows right_map,
    const int32_t* left_labels,const int32_t* right_labels,int32_t left_uniform,int32_t right_uniform,
    cugeo_geometry_cuda_proximity_threshold threshold,uint64_t slot,uint64_t row,double& radius,
    uint8_t* values,uint8_t* validity,cugeo_geometry_cuda_proximity_control* control) {
    values[row]=0;validity[row]=0;
    const auto valid=threshold.mode ? threshold.validity[slot] : threshold.scalar_valid;
    if (valid>1 || (left!=UINT64_MAX && left>=left_rows) || (right!=UINT64_MAX && right>=right_rows)) {
        first(&control->bad_input_row,row);return 0;
    }
    if (left==UINT64_MAX || right==UINT64_MAX || !valid) return 0;
    const auto ls=left_states[left_map.slot(left)],rs=right_states[right_map.slot(right)];
    if (!ls || !rs) return 0;
    radius=threshold.mode ? threshold.values[slot] : threshold.scalar;
    const bool same_crs=radius<0 || (left_labels ? left_labels[left_map.slot(left)] : left_uniform)==
        (right_labels ? right_labels[right_map.slot(right)] : right_uniform);
    const auto guard=cugeo_geometry_cuda::proximity::guard(ls,rs,true,radius,same_crs);
    if (guard==cugeo_geometry_cuda::proximity::NegativeRadius) {first(&control->radius_error_row,row);return 0;}
    if (guard==cugeo_geometry_cuda::proximity::CrsMismatch) {first(&control->crs_error_row,row);return 0;}
    validity[row]=1;
    return guard==cugeo_geometry_cuda::proximity::Evaluate;
}
__global__ void points(cugeo_geometry_cuda_rt_points a,cugeo_geometry_cuda_rt_points b,cugeo_geometry_cuda_pair_domain domain,cugeo_geometry_cuda_proximity_threshold threshold,
    uint64_t base,uint64_t n,uint8_t* values,uint8_t* valid,cugeo_geometry_cuda_proximity_control* control) {
    uint64_t candidates=0,matches=0;
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto left=point_index(domain,base,i),right=right_index(domain,base,i);double radius=0;
        if(!begin_pair(left,right,a.rows,b.rows,a.states,b.states,a.operand_rows,b.operand_rows,
            a.row_srid,b.row_srid,a.identity.srid,b.identity.srid,
            threshold,i,base+i,radius,values,valid,control)) continue;
        double best=cugeo_geometry_cuda::proximity::initial_distance;
        const auto ls=a.operand_rows.slot(left),rs=b.operand_rows.slot(right);
        cugeo_geometry_cuda::proximity::point_metric(best,a.coordinates[4*ls],a.coordinates[4*ls+1],
            b.coordinates[4*rs],b.coordinates[4*rs+1]);
        const bool matched=radius>=best;values[base+i]=matched;
        ++candidates;matches+=matched;
    }
    const auto warp=cugeo_geometry_cuda::warp::full_warp();
    cugeo_geometry_cuda::warp::add(warp,&control->candidates,candidates);
    cugeo_geometry_cuda::warp::add(warp,&control->matches,matches);
}
__global__ void start(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda_rt_zones z,cugeo_geometry_cuda_pair_domain domain,cugeo_geometry_cuda_proximity_threshold threshold,
    uint64_t base,uint64_t n,State* states,uint8_t* values,uint8_t* valid,cugeo_geometry_cuda_proximity_control* control) {
    uint64_t candidates=0;bool pending=false;
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        auto& s=states[i];s={};s.done=1;
        s.point=point_index(domain,base,i);s.region.zone=right_index(domain,base,i);
        if(!begin_pair(s.point,s.region.zone,p.rows,z.rows,p.states,z.states,p.operand_rows,z.operand_rows,
            p.row_srid,z.row_srid,p.identity.srid,z.identity.srid,
            threshold,i,base+i,s.radius,values,valid,control)) continue;
        s.done=0;s.region.part=z.row_parts[z.operand_rows.offset(s.region.zone, false)];
        pending=true;++candidates;
    }
    const auto warp=cugeo_geometry_cuda::warp::full_warp();
    cugeo_geometry_cuda::warp::add(warp,&control->candidates,candidates);
    cugeo_geometry_cuda::warp::publish_flag(warp,&control->pending,pending);
}
__global__ void advance(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda_rt_zones z,uint64_t base,uint64_t n,uint64_t work,
    State* states,uint8_t* values,cugeo_geometry_cuda_proximity_control* control) {
    uint64_t matches=0;bool pending=false;
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        auto& s=states[i];if(s.done) continue;
        const double px=p.coordinates[4 * p.operand_rows.slot(s.point)],py=p.coordinates[4 * p.operand_rows.slot(s.point)+1];
        for(uint64_t k=0;k<work && !s.done;++k) {
            const int value=cugeo_geometry_cuda::proximity::step(s.region,z,px,py,s.radius);
            if(value==-2) {first(&control->bad_input_row,base+i);s.done=1;continue;}
            if(value<0) continue;
            s.done=1;values[base+i]=value;
            matches+=value!=0;
        }
        pending|=!s.done;
    }
    const auto warp=cugeo_geometry_cuda::warp::full_warp();
    cugeo_geometry_cuda::warp::add(warp,&control->matches,matches);
    cugeo_geometry_cuda::warp::publish_flag(warp,&control->pending,pending);
}
unsigned blocks(uint64_t n,uint32_t grid_blocks) {
    return unsigned((n-1)/128+1>grid_blocks ? grid_blocks : (n-1)/128+1);
}
bool grid_bound(uint32_t grid_blocks) {return grid_blocks>0 && grid_blocks<=cugeo_geometry_cuda_proximity_grid_blocks;}
int initialize(cugeo_geometry_cuda_proximity_control* control,cudaStream_t stream) {
    auto e=cudaMemsetAsync(control,0,sizeof(*control),stream);if(e) return e;
    return cudaMemsetAsync(control,255,3*sizeof(uint64_t),stream);
}
bool descriptor(const cugeo_geometry_cuda_pair_domain* domain,const cugeo_geometry_cuda_proximity_threshold* threshold,
    uint64_t base,uint64_t n,const uint8_t* values,const uint8_t* valid,const cugeo_geometry_cuda_proximity_control* control) {
    if(!domain || !threshold || !control || n>UINT64_MAX-base || threshold->mode>1 || threshold->scalar_valid>1) return false;
    if(n && (!values || !valid || (threshold->mode && (!threshold->values || !threshold->validity)))) return false;
    if(domain->mode>CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION || domain->reserved) return false;
    if(n && ((domain->mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED && (!domain->point_indices || !domain->region_indices)) || (!domain->mode && !domain->region_indices))) return false;
    return true;
}
}
extern "C" uint64_t cugeo_geometry_cuda_cpp_proximity_state_bytes() {return sizeof(State);}
extern "C" int cugeo_geometry_cuda_cpp_proximity_ready() {
    for(const void* kernel:{reinterpret_cast<const void*>(points),reinterpret_cast<const void*>(start),reinterpret_cast<const void*>(advance)}) {
        cudaFuncAttributes a{};const auto e=cudaFuncGetAttributes(&a,kernel);if(e || a.localSizeBytes) return e ? int(e) : int(cudaErrorInvalidConfiguration);
    }
    return 0;
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_points(const cugeo_geometry_cuda_rt_points* a,const cugeo_geometry_cuda_rt_points* b,const cugeo_geometry_cuda_pair_domain* domain,
    const cugeo_geometry_cuda_proximity_threshold* threshold,uint64_t base,uint64_t n,uint8_t* values,uint8_t* valid,cugeo_geometry_cuda_proximity_control* control,uint32_t grid_blocks,void* stream) {
    if(!a || !b || !grid_bound(grid_blocks) || !descriptor(domain,threshold,base,n,values,valid,control)) return cudaErrorInvalidValue;
    const auto s=static_cast<cudaStream_t>(stream);const auto e=initialize(control,s);if(e || !n) return e;
    points<<<blocks(n,grid_blocks),128,0,s>>>(*a,*b,*domain,*threshold,base,n,values,valid,control);return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_regions_start(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_rt_zones* z,const cugeo_geometry_cuda_pair_domain* domain,
    const cugeo_geometry_cuda_proximity_threshold* threshold,uint64_t base,uint64_t n,void* states,uint8_t* values,uint8_t* valid,cugeo_geometry_cuda_proximity_control* control,uint32_t grid_blocks,void* stream) {
    if(!p || !z || !grid_bound(grid_blocks) || !descriptor(domain,threshold,base,n,values,valid,control) || (n && !states) || n>SIZE_MAX/sizeof(State)) return cudaErrorInvalidValue;
    const auto s=static_cast<cudaStream_t>(stream);const auto e=initialize(control,s);if(e || !n) return e;
    start<<<blocks(n,grid_blocks),128,0,s>>>(*p,*z,*domain,*threshold,base,n,static_cast<State*>(states),values,valid,control);return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_regions_step(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_rt_zones* z,uint64_t base,uint64_t n,
    uint64_t work,void* states,uint8_t* values,cugeo_geometry_cuda_proximity_control* control,uint32_t grid_blocks,void* stream) {
    if(!p || !z || !control || !work || !grid_bound(grid_blocks) || n>UINT64_MAX-base || n>SIZE_MAX/sizeof(State) || (n && (!states || !values))) return cudaErrorInvalidValue;
    const auto s=static_cast<cudaStream_t>(stream);const auto e=cudaMemsetAsync(&control->pending,0,sizeof(control->pending),s);if(e || !n) return e;
    advance<<<blocks(n,grid_blocks),128,0,s>>>(*p,*z,base,n,work,static_cast<State*>(states),values,control);return cudaGetLastError();
}
