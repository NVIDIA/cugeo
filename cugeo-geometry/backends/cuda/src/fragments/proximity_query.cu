// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "proximity_query.h"
#include "proximity_group.cuh"
#include "proximity_traversal.cuh"
#include "persistent_lanes.cuh"
#include "../device/warp_aggregate.cuh"
#include "cugeo/geometry/cuda/api.h"
#include <cooperative_groups.h>
#include <initializer_list>
namespace {
using State = cugeo_geometry_cuda::fragments::ProximityTraversalState;
namespace cg = cooperative_groups;
unsigned blocks(uint64_t n) { return unsigned((n-1)/128+1>65535 ? 65535 : (n-1)/128+1); }
__global__ void start(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda_query_domain domain,uint64_t base,uint64_t n,double radius,const uint8_t* flags,
    cugeo_geometry_cuda::proximity_morton::View morton,State* states) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        cugeo_geometry_cuda::fragments::start_proximity_traversal(p,domain,base+i,radius,flags,morton,states[i]);
    }
}
// Per-thread slot reservation; see pair_slots.cuh and fragments/query.cu.
__device__ bool emit_pair(State& s,uint32_t order,const uint64_t* source_rows,uint64_t* left,uint64_t* right,uint64_t capacity,cugeo_geometry_cuda_query_control* control) {
    const auto slot=cugeo_geometry_cuda::fragments::reserve_below(&control->output_count,capacity);
    if (slot==UINT64_MAX) return false;
    const auto region=source_rows ? source_rows[s.region.zone] : s.region.zone;
    left[slot]=order==CUGEO_GEOMETRY_CUDA_POINT_REGION ? s.point : region;
    right[slot]=order==CUGEO_GEOMETRY_CUDA_POINT_REGION ? region : s.point;
    cugeo_geometry_cuda::fragments::advance_after_proximity_match(s); return true;
}
struct PairSink {
    uint32_t order;
    const uint64_t* source_rows;
    uint64_t* left;
    uint64_t* right;
    uint64_t capacity;
    cugeo_geometry_cuda_query_control* control;
    __device__ bool consume(State& state) {
        return emit_pair(state,order,source_rows,left,right,capacity,
                         control);
    }
    __device__ bool resume(State& state) { return consume(state); }
    __device__ bool match(State& state) { return consume(state); }
};
// Persistent-lane DWithin pair continuation; identical scheduling contract to
// fragments/query.cu advance_lanes. A lane claims entry `claimed` of the
// Point order `entries` (device/point_region_order.h; identity when null),
// so a warp's lanes walk nearby Points and share the Morton ranges, index
// nodes and ring edges they load. The order only changes which lane walks a
// Point, never its pairs.
__global__ void advance_lanes(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda_prepared_view view,cugeo_geometry_cuda_query_domain domain,uint64_t lanes,double radius,
    const uint8_t* flags,cugeo_geometry_cuda::proximity_morton::View morton,const uint32_t* entries,uint32_t order,uint64_t work,State* states,uint64_t* next,
    uint64_t* left,uint64_t* right,uint64_t capacity,cugeo_geometry_cuda_query_control* control) {
    const auto warp=cugeo_geometry_cuda::warp::full_warp();
    const auto stride=uint64_t(gridDim.x)*blockDim.x;
    for (uint64_t base=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x-warp.thread_rank();base<lanes;base+=stride) {
        const auto i=base+warp.thread_rank();
        bool pending=false;
        if (i<lanes) {
            State s=states[i];
            PairSink sink{order,view.source_rows,left,right,capacity,control};
            uint64_t completed=0;
            const auto step=cugeo_geometry_cuda::fragments::run_persistent_lane(s,next,domain.point_count,work,
                [&](uint64_t claimed,State& t) {
                    const uint64_t entry=entries ? entries[claimed] : claimed;
                    cugeo_geometry_cuda::fragments::start_proximity_traversal(p,domain,domain.point_begin+entry,radius,flags,morton,t); },
                [&](uint64_t budget,State& t) {
                    uint64_t used=0;
                    cugeo_geometry_cuda::fragments::advance_proximity_traversal(p,view,domain,radius,flags,morton,budget,t,control,sink,&used);
                    return used;
                },completed);
            const bool exhausted=step.exhausted;
            states[i]=s;
            pending=!s.done || !exhausted;
        }
        cugeo_geometry_cuda::warp::publish_flag(warp,&control->pending,pending);
    }
}
// Pair publication of one decided (group, region) row at a warp-uniform
// point: lane 0 reserves the warp's hits with one atomic and each hit lane
// writes its pair at its rank among them. Hits at or past `capacity` stay
// pending for a later page; the counter may overshoot, and only slots below
// capacity are written.
struct GroupPairSink {
    uint32_t order;
    const uint64_t* source_rows;
    uint64_t* left;
    uint64_t* right;
    uint64_t capacity;
    cugeo_geometry_cuda_query_control* control;
    __device__ uint32_t match(const cugeo_geometry_cuda::fragments::LaneWarp& warp,uint64_t zone,bool hit,
                              const cugeo_geometry_cuda::fragments::PointRegionGroupLane& lane) {
        const auto hits=warp.ballot(hit);
        if (!hits) return 0;
        const auto rank=warp.thread_rank();
        uint64_t base=UINT64_MAX;
        if (!rank) {
            auto counter=cugeo_geometry_cuda::cccl::atomic_ref(&control->output_count);
            if (counter.load(cuda::std::memory_order_relaxed)<capacity)
                base=counter.fetch_add(uint64_t(__popc(hits)),cuda::std::memory_order_relaxed);
        }
        base=warp.shfl(base,0);
        const auto slot=base==UINT64_MAX ? UINT64_MAX : base+__popc(hits&((1u<<rank)-1u));
        const bool written=hit && slot<capacity;
        if (written) {
            const auto region=source_rows ? source_rows[zone] : zone;
            left[slot]=order==CUGEO_GEOMETRY_CUDA_POINT_REGION ? lane.point : region;
            right[slot]=order==CUGEO_GEOMETRY_CUDA_POINT_REGION ? region : lane.point;
        }
        return hits&~warp.ballot(written);
    }
};
// Warp-cooperative DWithin pair continuation (fragments/proximity_group.cuh):
// each warp claims Point groups of `groups` from `next` and publishes a
// group's pairs of each region row at once. The cursor's bag of pairs is the
// per-Point traversal's; which page holds a pair, and its place in that page,
// differ.
__global__ void advance_groups(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda_prepared_view view,cugeo_geometry_cuda_query_domain domain,double radius,const uint8_t* flags,
    cugeo_geometry_cuda::fragments::ProximityGroupStorage storage,cugeo_geometry_cuda::fragments::PointRegionGroups groups,uint32_t order,uint64_t work,
    uint64_t* next,uint64_t* left,uint64_t* right,uint64_t capacity,cugeo_geometry_cuda_query_control* control) {
    const auto warp=cg::tiled_partition<32>(cg::this_thread_block());
    const auto warp_stride=uint64_t(gridDim.x)*blockDim.x/warp.size();
    for (uint64_t index=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp.size();index<storage.warps;index+=warp_stride) {
        cugeo_geometry_cuda::fragments::PointRegionGroupTotals totals;
        GroupPairSink sink{order,view.source_rows,left,right,capacity,control};
        const auto step=cugeo_geometry_cuda::fragments::run_proximity_group(warp,p,view,domain,radius,flags,groups,next,work,
            storage.states+index,storage.regions+index*warp.size()+warp.thread_rank(),totals,control,sink);
        using cugeo_geometry_cuda::fragments::publish_lane_total;
        publish_lane_total(warp,&control->candidates,totals.candidates,&control->error);
        publish_lane_total(warp,&control->refinements,totals.refinements,&control->error);
        publish_lane_total(warp,&control->matches,totals.matches,&control->error);
        cugeo_geometry_cuda::fragments::publish_lane_pending(warp,&control->pending,step.holding || !step.exhausted);
    }
}
}
extern "C" uint64_t cugeo_geometry_cuda_cpp_proximity_query_state_bytes() { return sizeof(State); }
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_ready() {
    for (const void* kernel:{reinterpret_cast<const void*>(start),reinterpret_cast<const void*>(cugeo_geometry_cuda::fragments::park_persistent_lanes<State>),reinterpret_cast<const void*>(advance_lanes),
                             reinterpret_cast<const void*>(cugeo_geometry_cuda::fragments::park_proximity_groups<cugeo_geometry_cuda::fragments::ProximityGroupStorage>),reinterpret_cast<const void*>(advance_groups)}) {
        cudaFuncAttributes attr{}; const auto e=cudaFuncGetAttributes(&attr,kernel);
        if (e || attr.localSizeBytes) return e ? int(e) : int(cudaErrorInvalidConfiguration);
    }
    return 0;
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_start(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_query_domain* domain,uint64_t base,uint64_t n,double radius,const uint8_t* flags,const cugeo_geometry_cuda::proximity_morton::View* morton,void* states,void* stream) {
    if (!n) return 0; start<<<blocks(n),128,0,static_cast<cudaStream_t>(stream)>>>(*p,*domain,base,n,radius,flags,*morton,static_cast<State*>(states)); return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_pairs_resident_lanes(uint64_t* out) {
    *out=UINT64_MAX; return cugeo_geometry_cuda::fragments::fold_resident_lanes(advance_lanes,128,out);
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_groups_resident_lanes(uint64_t* out) {
    *out=UINT64_MAX; return cugeo_geometry_cuda::fragments::fold_resident_lanes(advance_groups,128,out);
}
extern "C" uint64_t cugeo_geometry_cuda_cpp_proximity_query_group_state_bytes(uint64_t lanes) {
    return cugeo_geometry_cuda::fragments::proximity_group_storage_bytes(lanes);
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_groups_idle(void* states,uint64_t lanes,void* stream) {
    if (!lanes) return 0; const auto storage=cugeo_geometry_cuda::fragments::proximity_group_storage(states,lanes);
    cugeo_geometry_cuda::fragments::park_proximity_groups<<<blocks(storage.warps),128,0,static_cast<cudaStream_t>(stream)>>>(storage); return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_groups_step(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_prepared_view* view,const cugeo_geometry_cuda_query_domain* domain,uint64_t lanes,double radius,
    const uint8_t* flags,const cugeo_geometry_cuda::fragments::PointRegionGroups* groups,uint32_t order,uint64_t work,void* states,uint64_t* next,uint64_t* left,uint64_t* right,uint64_t capacity,cugeo_geometry_cuda_query_control* control,void* stream) {
    if (!lanes) return 0; const auto s=static_cast<cudaStream_t>(stream);
    const auto e=cudaMemsetAsync(&control->pending,0,sizeof(control->pending),s); if (e) return e;
    const auto storage=cugeo_geometry_cuda::fragments::proximity_group_storage(states,lanes);
    advance_groups<<<blocks(storage.warps*32),128,0,s>>>(*p,*view,*domain,radius,flags,storage,groups ? *groups : cugeo_geometry_cuda::fragments::PointRegionGroups{},
        order,work,next,left,right,capacity,control); return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_lanes_idle(void* states,uint64_t n,void* stream) {
    if (!n) return 0; cugeo_geometry_cuda::fragments::park_persistent_lanes<<<blocks(n),128,0,static_cast<cudaStream_t>(stream)>>>(static_cast<State*>(states),n); return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_query_pairs_lanes_step(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_prepared_view* view,const cugeo_geometry_cuda_query_domain* domain,uint64_t lanes,double radius,
    const uint8_t* flags,const cugeo_geometry_cuda::proximity_morton::View* morton,const uint32_t* entries,uint32_t order,uint64_t work,void* states,uint64_t* next,uint64_t* left,uint64_t* right,uint64_t capacity,cugeo_geometry_cuda_query_control* control,void* stream) {
    if (!lanes) return 0; const auto s=static_cast<cudaStream_t>(stream);
    const auto e=cudaMemsetAsync(&control->pending,0,sizeof(control->pending),s); if (e) return e;
    advance_lanes<<<blocks(lanes),128,0,s>>>(*p,*view,*domain,lanes,radius,flags,*morton,entries,order,work,
        static_cast<State*>(states),next,left,right,capacity,control); return cudaGetLastError();
}
