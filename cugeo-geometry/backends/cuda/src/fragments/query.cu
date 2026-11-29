// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "query.h"
#include "count_increment.cuh"
#include "point_region_traversal.cuh"
#include "persistent_lanes.cuh"
#include "point_region_group.cuh"
#include "../device/warp_aggregate.cuh"
#include "../primitives/cccl_policy.cuh"
#include "cugeo/geometry/cuda/api.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace {
namespace cg=cooperative_groups;
using State=cugeo_geometry_cuda::fragments::PointRegionTraversalState;
unsigned blocks(uint64_t n) { return static_cast<unsigned>(n/128+(n%128!=0)>65535 ? 65535 : n/128+(n%128!=0)); }
__global__ void guard_domain(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda::geometry::RegionView z,uint64_t pb,uint64_t pn,uint64_t rb,uint64_t rn,uint32_t operation,cugeo_geometry_cuda_query_control* control) {
    const auto lane=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x,step=uint64_t(gridDim.x)*blockDim.x;
    for (uint64_t i=lane;i<pn;i+=step)
        if (operation==CUGEO_GEOMETRY_CUDA_COVERS ? p.states[p.operand_rows.slot(pb+i)]==CUGEO_GEOMETRY_CUDA_NONEMPTY : p.states[p.operand_rows.slot(pb+i)]!=CUGEO_GEOMETRY_CUDA_NULL)
            atomicMin(reinterpret_cast<unsigned long long*>(&control->first_point),pb+i);
    for (uint64_t i=lane;i<rn;i+=step)
        if (operation==CUGEO_GEOMETRY_CUDA_COVERS ? z.states[z.operand_rows.slot(rb+i)]==CUGEO_GEOMETRY_CUDA_NONEMPTY : z.states[z.operand_rows.slot(rb+i)]!=CUGEO_GEOMETRY_CUDA_NULL)
            atomicMin(reinterpret_cast<unsigned long long*>(&control->first_region),rb+i);
}
__device__ bool emit_pair(State& s,uint32_t order,const uint64_t* source_rows,uint64_t* left,uint64_t* right,uint64_t capacity,cugeo_geometry_cuda_query_control* control) {
    const auto slot=cugeo_geometry_cuda::fragments::reserve_below(&control->output_count,capacity);
    if (slot==UINT64_MAX) return false;
    const auto region=source_rows ? source_rows[s.zone] : s.zone;
    left[slot]=order==CUGEO_GEOMETRY_CUDA_POINT_REGION ? s.point : region;
    right[slot]=order==CUGEO_GEOMETRY_CUDA_POINT_REGION ? region : s.point;
    cugeo_geometry_cuda::fragments::finish_region_candidate(s); return true;
}
struct SelectionSkip {
    bool enabled;
    const uint64_t* output;
    uint64_t region_begin;
    __device__ bool operator()(uint64_t zone) const {
        return enabled && cugeo_geometry_cuda::cccl::atomic_ref(
            const_cast<uint64_t*>(output)+zone-region_begin)
            .load(cuda::std::memory_order_relaxed);
    }
};
struct QueryMatchSink {
    uint32_t order;
    uint32_t consumer;
    const cugeo_geometry_cuda_prepared_view& view;
    const cugeo_geometry_cuda_query_domain& domain;
    uint64_t* output;
    uint64_t* right;
    uint64_t capacity;
    cugeo_geometry_cuda_query_control* control;

    __device__ bool resume(State& state) {
        return emit_pair(state, order, view.source_rows, output, right,
                         capacity, control);
    }
    __device__ bool match(State& state) {
        if (consumer == CUGEO_GEOMETRY_CUDA_EMIT_PAIRS) {
            state.pending_hit = 1;
            return true;
        }
        if (consumer == CUGEO_GEOMETRY_CUDA_COUNT_ROWS)
            cugeo_geometry_cuda::fragments::count_increment(
                reinterpret_cast<unsigned long long*>(
                    output + view.codes[state.zone]),
                &control->error, domain.bounded_counts);
        else
            atomicExch(reinterpret_cast<unsigned long long*>(
                           output + state.zone - domain.region_begin),
                       1ull);
        cugeo_geometry_cuda::fragments::finish_region_candidate(state);
        return true;
    }
};
// Persistent-lane continuation of the Region-to-Point non-pair consumers
// (CountRows/Exists/NotExists) over the Points [base, base+limit): a lane
// whose Point completes claims the next unstarted one, so a heavy Point holds
// one lane rather than a tile of finished ones. These sinks never defer a
// match, so a lane that stops short of its budget with a live Point is a
// traversal fault.
template<bool UseDirectory,bool Images>
__global__ void advance_consumer_lanes(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda_prepared_view view,cugeo_geometry_cuda_query_domain domain,uint64_t base,uint64_t limit,
                                       uint64_t lanes,uint32_t op,uint32_t consumer,uint64_t work,State* states,uint64_t* next,
                                       uint64_t* output,cugeo_geometry_cuda_query_control* control) {
    constexpr uint32_t order=CUGEO_GEOMETRY_CUDA_REGION_POINT;
    const SelectionSkip skip{consumer==CUGEO_GEOMETRY_CUDA_EXISTS || consumer==CUGEO_GEOMETRY_CUDA_NOT_EXISTS,output,domain.region_begin};
    const auto warp=cugeo_geometry_cuda::warp::full_warp();
    const auto stride=uint64_t(gridDim.x)*blockDim.x;
    for (uint64_t first=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x-warp.thread_rank();first<lanes;first+=stride) {
        const auto i=first+warp.thread_rank();
        bool pending=false;
        if (i<lanes) {
            State s=states[i];
            QueryMatchSink sink{order,consumer,view,domain,output,nullptr,0,control};
            uint64_t completed=0;
            const auto step=cugeo_geometry_cuda::fragments::run_persistent_lane(s,next,limit,work,
                [&](uint64_t claimed,State& t) { t={}; t.node=1; t.point=base+claimed; t.done=p.states[p.operand_rows.slot(t.point)]!=CUGEO_GEOMETRY_CUDA_NONEMPTY; },
                [&](uint64_t budget,State& t) {
                    uint64_t used=0;
                    cugeo_geometry_cuda::fragments::advance_point_region_traversal<UseDirectory,Images>(
                        p,view,domain,op,order,budget,t,control,skip,sink,nullptr,nullptr,&used);
                    return used;
                },completed);
            if (step.stalled) atomicExch(&control->error,CUGEO_GEOMETRY_CUDA_QUERY_LANE_STALLED);
            states[i]=s;
            pending=!step.stalled && (!s.done || !step.exhausted);
        }
        cugeo_geometry_cuda::warp::publish_flag(warp,&control->pending,pending);
    }
}
// Warp-cooperative continuation of the Point-to-Region non-pair consumers
// (fragments/point_region_group.cuh) over the Points of `domain`. Each match
// call carries one region for the whole group, so CountRows adds its hits
// with one update per group; an Exists/NotExists hit flags Point row r at
// output[r - point_base] and retires its lane.
struct GroupConsumerSink {
    uint32_t consumer;
    const cugeo_geometry_cuda_prepared_view& view;
    bool bounded_counts;
    uint64_t point_base;
    uint64_t* output;
    int* error;
    __device__ uint32_t match(const cugeo_geometry_cuda::fragments::LaneWarp& warp,uint64_t zone,bool hit,
                              const cugeo_geometry_cuda::fragments::PointRegionGroupLane& lane) {
        const auto hits=warp.ballot(hit);
        if (!hits) return 0;
        if (consumer==CUGEO_GEOMETRY_CUDA_COUNT_ROWS) {
            if (!warp.thread_rank()) {
                auto* count=reinterpret_cast<unsigned long long*>(output+view.codes[zone]);
                if (bounded_counts) atomicAdd(count,__popc(hits));
                else cugeo_geometry_cuda::fragments::checked_increment(count,__popc(hits),error);
            }
            return 0;
        }
        if (hit) output[lane.point-point_base]=1;
        return hits;
    }
};
__global__ void advance_consumer_groups(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda_prepared_view view,cugeo_geometry_cuda_query_domain domain,uint64_t point_base,
                                        uint32_t op,uint32_t consumer,cugeo_geometry_cuda::fragments::PointRegionGroupStorage storage,
                                        cugeo_geometry_cuda::fragments::PointRegionGroups groups,uint64_t work,uint64_t* next,uint64_t* output,
                                        cugeo_geometry_cuda_query_control* control) {
    const auto warp=cg::tiled_partition<32>(cg::this_thread_block());
    const auto warp_stride=uint64_t(gridDim.x)*blockDim.x/warp.size();
    for (uint64_t index=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/warp.size();index<storage.warps;index+=warp_stride) {
        cugeo_geometry_cuda::fragments::PointRegionGroupTotals totals;
        GroupConsumerSink sink{consumer,view,domain.bounded_counts!=0,point_base,output,&control->error};
        const auto step=cugeo_geometry_cuda::fragments::run_point_region_group<true>(
            warp,p,view,domain,op,groups,next,storage.warps,nullptr,work,storage.states+index,
            storage.windings+index*warp.size()+warp.thread_rank(),totals,sink);
        using cugeo_geometry_cuda::fragments::publish_lane_total;
        publish_lane_total(warp,&control->candidates,totals.candidates,&control->error);
        publish_lane_total(warp,&control->refinements,totals.refinements,&control->error);
        publish_lane_total(warp,&control->matches,totals.matches,&control->error);
        cugeo_geometry_cuda::fragments::publish_lane_pending(warp,&control->pending,step.holding || !step.exhausted);
    }
}
template<bool TrackEdges,bool UseDirectory,bool Images>
__global__ void advance_lanes(cugeo_geometry_cuda_rt_points p,cugeo_geometry_cuda_prepared_view view,cugeo_geometry_cuda_query_domain domain,uint64_t lanes,uint32_t op,uint32_t order,
                              uint64_t work,State* states,uint64_t* next,uint64_t* left,uint64_t* right,uint64_t capacity,cugeo_geometry_cuda_query_control* control) {
    // Warp-uniform stride: all 32 lanes of a warp reach the publication
    // collectives below together; lanes past `lanes` contribute nothing.
    const auto warp=cugeo_geometry_cuda::warp::full_warp();
    const auto stride=uint64_t(gridDim.x)*blockDim.x;
    for (uint64_t base=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x-warp.thread_rank();base<lanes;base+=stride) {
        const auto i=base+warp.thread_rank();
        uint64_t edge_visits=0,edge_skips=0;
        bool pending=false;
        if (i<lanes) {
            State s=states[i];
            QueryMatchSink sink{order,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS,view,domain,left,right,capacity,control};
            uint64_t completed=0;
            // A live lane that returns early (stalled) is blocked on a full page.
            const auto step=cugeo_geometry_cuda::fragments::run_persistent_lane(s,next,domain.point_count,work,
                [&](uint64_t claimed,State& t) { t={}; t.node=1; t.point=domain.point_begin+claimed; t.done=p.states[p.operand_rows.slot(t.point)]!=CUGEO_GEOMETRY_CUDA_NONEMPTY; },
                [&](uint64_t budget,State& t) {
                    uint64_t used=0;
                    cugeo_geometry_cuda::fragments::advance_point_region_traversal<UseDirectory,Images>(
                        p,view,domain,op,order,budget,t,control,
                        cugeo_geometry_cuda::fragments::NeverSkipRegion{},sink,
                        TrackEdges ? &edge_visits : nullptr,TrackEdges ? &edge_skips : nullptr,
                        &used);
                    return used;
                },completed);
            const bool exhausted=step.exhausted;
            states[i]=s;
            // Work remains while this lane holds a live Point, or while it has
            // not yet observed domain exhaustion (conservative: one extra
            // launch).
            pending=!s.done || !exhausted;
        }
        if constexpr (TrackEdges) {
            // telemetry_limits.hpp bounds one lane's per-launch edge counts so
            // the 32-lane sum cannot wrap; the global wrap is detected exactly.
            cugeo_geometry_cuda::warp::add(warp,&control->edge_visits,edge_visits,&control->error);
            cugeo_geometry_cuda::warp::add(warp,&control->edge_skips,edge_skips,&control->error);
        }
        cugeo_geometry_cuda::warp::publish_flag(warp,&control->pending,pending);
    }
}
__global__ void assemble(cugeo_geometry_cuda_prepared_view view,const uint64_t* selected,const uint64_t* counts,const uint64_t* length,int64_t* keys,uint8_t* valid,int64_t* out) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<*length;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto group=selected[i]; keys[i]=view.group_keys[group]; valid[i]=view.group_validity[group]; out[i]=static_cast<int64_t>(counts[group]);
    }
}
__global__ void invert(uint64_t* flags,uint64_t n) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) flags[i]=!flags[i];
}
__global__ void selection(const uint64_t* selected,uint64_t n,uint64_t offset,const uint64_t* source_rows,uint64_t* out) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto row=selected[i]+offset;out[i]=source_rows ? source_rows[row] : row;
    }
}

}
extern "C" uint64_t cugeo_geometry_cuda_cpp_query_state_bytes() { return sizeof(State); }
extern "C" int cugeo_geometry_cuda_cpp_query_ready() {
    cudaFuncAttributes a{};
    #define CHECK(f) do { const auto e=cudaFuncGetAttributes(&a,f); if (e || a.localSizeBytes) return e ? int(e) : int(cudaErrorInvalidConfiguration); } while(0)
    CHECK(guard_domain);
    CHECK((advance_consumer_lanes<false,false>)); CHECK((advance_consumer_lanes<true,false>));
    CHECK((advance_consumer_lanes<false,true>)); CHECK((advance_consumer_lanes<true,true>)); CHECK(advance_consumer_groups);
    CHECK(cugeo_geometry_cuda::fragments::park_point_region_groups<cugeo_geometry_cuda::fragments::PointRegionGroupStorage>);
    CHECK(cugeo_geometry_cuda::fragments::park_persistent_lanes<State>);
    CHECK((advance_lanes<true,false,false>)); CHECK((advance_lanes<true,true,false>));
    CHECK((advance_lanes<true,false,true>)); CHECK((advance_lanes<true,true,true>));
    CHECK(assemble); CHECK(invert); CHECK(selection);
    #undef CHECK
    return 0;
}
extern "C" int cugeo_geometry_cuda_cpp_query_clear(void* p,uint64_t n,void* stream) { return n ? cudaMemsetAsync(p,0,n,static_cast<cudaStream_t>(stream)) : 0; }
extern "C" int cugeo_geometry_cuda_cpp_query_reset(cugeo_geometry_cuda_query_control* p,void* stream) {
    const auto s=static_cast<cudaStream_t>(stream); const auto e=cudaMemsetAsync(p,0,sizeof(*p),s);
    return e ? e : cudaMemsetAsync(p,255,16,s);
}
extern "C" int cugeo_geometry_cuda_cpp_query_guard(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_prepared_view* v,uint64_t pb,uint64_t pn,uint64_t rb,uint64_t rn,uint32_t op,cugeo_geometry_cuda_query_control* control,void* stream) {
    const uint64_t n=pn>rn ? pn : rn; if (!n) return 0;
    guard_domain<<<blocks(n),128,0,static_cast<cudaStream_t>(stream)>>>(*p,v->regions,pb,pn,rb,rn,op,control); return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_query_lanes_step(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_prepared_view* v,const cugeo_geometry_cuda_query_domain* domain,uint64_t base,uint64_t limit,uint64_t lanes,uint32_t op,uint32_t consumer,uint64_t work,void* states,uint64_t* next,uint64_t* output,cugeo_geometry_cuda_query_control* control,void* stream) {
    if (!lanes) return 0; const auto s=static_cast<cudaStream_t>(stream); const auto e=cudaMemsetAsync(&control->pending,0,4,s); if(e) return e;
    const bool images=cugeo_geometry_cuda::geometry::reads_images(v->regions.source_families,op);
    const auto kernel=v->point_region_y.entries
        ? (images ? advance_consumer_lanes<true,true> : advance_consumer_lanes<true,false>)
        : (images ? advance_consumer_lanes<false,true> : advance_consumer_lanes<false,false>);
    kernel<<<blocks(lanes),128,0,s>>>(*p,*v,*domain,base,limit,lanes,op,consumer,work,static_cast<State*>(states),next,output,control);
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_query_groups_park(void* states,uint64_t lanes,void* stream) {
    if (!lanes) return 0;
    cugeo_geometry_cuda::fragments::park_point_region_groups<<<blocks(lanes),128,0,static_cast<cudaStream_t>(stream)>>>(cugeo_geometry_cuda::fragments::point_region_group_storage(states,lanes));
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_query_groups_step(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_prepared_view* v,const cugeo_geometry_cuda_query_domain* domain,uint64_t point_base,uint32_t op,uint32_t consumer,
                                           uint64_t lanes,uint64_t work,void* states,const cugeo_geometry_cuda::fragments::PointRegionGroups* groups,uint64_t* next,uint64_t* output,
                                           cugeo_geometry_cuda_query_control* control,void* stream) {
    if (!lanes) return 0; const auto s=static_cast<cudaStream_t>(stream); const auto e=cudaMemsetAsync(&control->pending,0,4,s); if (e) return e;
    const auto storage=cugeo_geometry_cuda::fragments::point_region_group_storage(states,lanes);
    advance_consumer_groups<<<blocks(storage.warps*32),128,0,s>>>(*p,*v,*domain,point_base,op,consumer,storage,
        groups ? *groups : cugeo_geometry_cuda::fragments::PointRegionGroups{},work,next,output,control);
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_query_assemble(const cugeo_geometry_cuda_prepared_view* v,const uint64_t* selected,const uint64_t* counts,const uint64_t* length,int64_t* keys,uint8_t* valid,int64_t* out,void* stream) {
    if (!v->groups) return 0; assemble<<<blocks(v->groups),128,0,static_cast<cudaStream_t>(stream)>>>(*v,selected,counts,length,keys,valid,out); return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_query_invert(uint64_t* flags,uint64_t n,void* stream) {
    if (!n) return 0; invert<<<blocks(n),128,0,static_cast<cudaStream_t>(stream)>>>(flags,n); return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_query_selection(const uint64_t* selected,uint64_t n,uint64_t offset,const uint64_t* source_rows,uint64_t* out,void* stream) {
    if (!n) return 0; selection<<<blocks(n),128,0,static_cast<cudaStream_t>(stream)>>>(selected,n,offset,source_rows,out); return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_query_resident_lanes(bool groups,uint64_t* out) {
    *out=UINT64_MAX;
    if (groups) return cugeo_geometry_cuda::fragments::fold_resident_lanes(advance_consumer_groups,128,out);
    if (const auto e=cugeo_geometry_cuda::fragments::fold_resident_lanes(advance_consumer_lanes<false,false>,128,out)) return e;
    if (const auto e=cugeo_geometry_cuda::fragments::fold_resident_lanes(advance_consumer_lanes<true,false>,128,out)) return e;
    if (const auto e=cugeo_geometry_cuda::fragments::fold_resident_lanes(advance_consumer_lanes<false,true>,128,out)) return e;
    return cugeo_geometry_cuda::fragments::fold_resident_lanes(advance_consumer_lanes<true,true>,128,out);
}
namespace {
// The advance_lanes variant that pair lanes over view `v` run for `op`: the
// one both the lane count and every lanes step read.
auto lanes_kernel(const cugeo_geometry_cuda_prepared_view& v,uint32_t op) {
    const bool images=cugeo_geometry_cuda::geometry::reads_images(v.regions.source_families,op);
    return v.point_region_y.entries
        ? (images ? advance_lanes<true,true,true> : advance_lanes<true,true,false>)
        : (images ? advance_lanes<true,false,true> : advance_lanes<true,false,false>);
}
}
extern "C" int cugeo_geometry_cuda_cpp_query_pairs_resident_lanes(const cugeo_geometry_cuda_prepared_view* v,uint32_t op,uint64_t* out) {
    *out=UINT64_MAX;
    return cugeo_geometry_cuda::fragments::fold_resident_lanes(lanes_kernel(*v,op),128,out);
}
extern "C" int cugeo_geometry_cuda_cpp_query_lanes_idle(void* states,uint64_t n,void* stream) {
    if (!n) return 0; cugeo_geometry_cuda::fragments::park_persistent_lanes<<<blocks(n),128,0,static_cast<cudaStream_t>(stream)>>>(static_cast<State*>(states),n); return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_query_pairs_lanes_step(const cugeo_geometry_cuda_rt_points* p,const cugeo_geometry_cuda_prepared_view* v,const cugeo_geometry_cuda_query_domain* domain,uint64_t lanes,uint32_t op,uint32_t order,uint64_t work,void* states,uint64_t* next,uint64_t* left,uint64_t* right,uint64_t capacity,cugeo_geometry_cuda_query_control* control,void* stream) {
    if (!lanes) return 0; const auto s=static_cast<cudaStream_t>(stream); const auto e=cudaMemsetAsync(&control->pending,0,4,s); if (e) return e;
    lanes_kernel(*v,op)<<<blocks(lanes),128,0,s>>>(*p,*v,*domain,lanes,op,order,work,static_cast<State*>(states),next,left,right,capacity,control);
    return cudaGetLastError();
}
