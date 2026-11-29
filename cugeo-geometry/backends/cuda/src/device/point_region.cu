// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region.h"
#include "../geometry/point_region.cuh"
#include "../geometry/profile_bounds.cuh"
#include "../geometry/predicate.cuh"
#include "../geometry/zones_view.h"
#include "cugeo/geometry/cuda/api.h"
namespace {
struct State:cugeo_geometry_cuda::geometry::State {
    cugeo_geometry_cuda::geometry::Box envelope;
    uint64_t bound_vertex,bound_end;
    uint64_t point;
    bool bounds_done;
};
__global__ void start(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda_rt_zones z,cugeo_geometry_cuda_pair_domain domain,uint64_t base,uint64_t n,
                       uint32_t op,State* states,uint8_t* values,uint8_t* valid,cugeo_geometry_cuda_classification_control* control) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        auto& s=states[i]; s={}; s.done=1;
        s.point=domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED ? domain.point_indices[i] : (domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT ? 0 : base+i);
        s.zone=(domain.mode==0 || domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED) ? domain.region_indices[i] : (domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION ? 0 : base+i);
        values[base+i]=0; valid[base+i]=0;
        if (s.zone==UINT64_MAX || s.point==UINT64_MAX) continue;
        const auto ps=p.states[p.operand_rows.slot(s.point)],zs=z.states[z.operand_rows.slot(s.zone)];
        const bool strict=ps==CUGEO_GEOMETRY_CUDA_NULL || zs==CUGEO_GEOMETRY_CUDA_NULL ||
            (op==CUGEO_GEOMETRY_CUDA_COVERS && (ps==CUGEO_GEOMETRY_CUDA_EMPTY || zs==CUGEO_GEOMETRY_CUDA_EMPTY));
        const bool same=strict || (p.row_srid ? p.row_srid[p.operand_rows.slot(s.point)] : p.identity.srid)==(z.row_srid ? z.row_srid[z.operand_rows.slot(s.zone)] : z.identity.srid);
        const auto guarded=cugeo_geometry_cuda::geometry::guard(op,ps,zs,same);
        if (guarded==cugeo_geometry_cuda::geometry::NullValue) continue;
        valid[base+i]=1;
        if (guarded==cugeo_geometry_cuda::geometry::CrsError) { atomicMin(reinterpret_cast<unsigned long long*>(&control->error_row),i); continue; }
        if (guarded==cugeo_geometry_cuda::geometry::FalseValue) continue;
        s.done=0;
        cugeo_geometry_cuda::geometry::begin_part<false>(s,z.row_parts[z.operand_rows.offset(s.zone, false)]);
        s.envelope=cugeo_geometry_cuda::geometry::empty_box();
        s.bound_vertex=z.ring_coordinates[z.part_rings[s.part]];
        s.bound_end=z.ring_coordinates[z.part_rings[z.row_parts[z.operand_rows.offset(s.zone, true)]]];
        atomicExch(&control->pending,1); atomicAdd(reinterpret_cast<unsigned long long*>(&control->candidates),1ull);
    }
}
// Images: reads_images (geometry::step).
template<bool Images>
__global__ void advance(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda::geometry::RegionView z,uint64_t base,uint64_t n,uint64_t work,uint32_t op,uint32_t order,
                         State* states,uint8_t* values,cugeo_geometry_cuda_classification_control* control) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        auto& s=states[i];
        if (s.done) continue;
        const double px=p.coordinates[4 * p.operand_rows.slot(s.point)],py=p.coordinates[4 * p.operand_rows.slot(s.point)+1];
        for (uint64_t k=0;k<work && !s.done;++k) {
            if (!s.bounds_done) {
                if (s.bound_vertex<s.bound_end) {
                    const auto vertex=s.bound_vertex++;
                    s.envelope=cugeo_geometry_cuda::geometry::merge(s.envelope,cugeo_geometry_cuda::geometry::point_box(z.coordinates[4*vertex],z.coordinates[4*vertex+1]));
                    continue;
                }
                s.bounds_done=true;
                const auto point=cugeo_geometry_cuda::geometry::point_region_box(px,py);
                const bool admitted=cugeo_geometry_cuda::geometry::coarse_admits(op,point,s.envelope);
                if (!admitted) { s.done=1; continue; }
            }
            const int location=cugeo_geometry_cuda::geometry::step<false,Images>(
                s,z,px,py,cugeo_geometry_cuda::geometry::NoSkip{});
            if (location<0) continue;
            s.done=1; const auto value=cugeo_geometry_cuda::geometry::predicate(location,op,order,z.families[z.operand_rows.slot(s.zone)]); values[base+i]=value;
            if (value) atomicAdd(reinterpret_cast<unsigned long long*>(&control->matches),1ull);
        }
        if (!s.done) atomicExch(&control->pending,1);
    }
}
unsigned blocks(uint64_t n) { return static_cast<unsigned>(n/128+(n%128!=0)>65535 ? 65535 : n/128+(n%128!=0)); }
}
extern "C" uint64_t cugeo_geometry_cuda_cpp_classification_state_bytes() { return sizeof(State); }
extern "C" const uint64_t* cugeo_geometry_cuda_cpp_classification_region(const void* states,uint64_t i) { return &static_cast<const State*>(states)[i].zone; }
extern "C" const uint64_t* cugeo_geometry_cuda_cpp_classification_point(const void* states,uint64_t i) { return &static_cast<const State*>(states)[i].point; }
extern "C" int cugeo_geometry_cuda_cpp_classification_ready() {
    cudaFuncAttributes a{};
    auto e=cudaFuncGetAttributes(&a,start); if (e || a.localSizeBytes) return e ? int(e) : int(cudaErrorInvalidConfiguration);
    for (const auto kernel:{advance<false>,advance<true>}) {
        e=cudaFuncGetAttributes(&a,kernel); if (e || a.localSizeBytes) return e ? int(e) : int(cudaErrorInvalidConfiguration);
    }
    return 0;
}
extern "C" int cugeo_geometry_cuda_cpp_classification_start(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_rt_zones* z,const cugeo_geometry_cuda_pair_domain* domain,uint64_t base,uint64_t n,
    uint32_t op,uint32_t,void* states,uint8_t* values,uint8_t* valid,cugeo_geometry_cuda_classification_control* control,void* stream) {
    const auto s=static_cast<cudaStream_t>(stream);
    auto e=cudaMemsetAsync(control,0,sizeof(*control),s); if (e) return e;
    e=cudaMemsetAsync(&control->error_row,255,sizeof(control->error_row),s); if (e || !n) return e;
    start<<<blocks(n),128,0,s>>>(*p,*z,*domain,base,n,op,static_cast<State*>(states),values,valid,control);
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_classification_step(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_rt_zones* z,uint64_t base,uint64_t n,uint64_t work,
    uint32_t op,uint32_t order,void* states,uint8_t* values,cugeo_geometry_cuda_classification_control* control,void* stream) {
    const auto s=static_cast<cudaStream_t>(stream);
    auto e=cudaMemsetAsync(&control->pending,0,sizeof(control->pending),s); if (e || !n) return e;
    (cugeo_geometry_cuda::geometry::reads_images(z->source_families,op) ? advance<true> : advance<false>)<<<blocks(n),128,0,s>>>(*p,cugeo_geometry_cuda::geometry::region_view(*z),base,n,work,op,order,static_cast<State*>(states),values,control);
    return cudaGetLastError();
}
