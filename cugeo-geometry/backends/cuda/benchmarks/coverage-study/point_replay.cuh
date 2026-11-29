// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "diagonal_point_work.cuh"

namespace point_study {

struct Pair {
    uint64_t point,region;
    bool operator<(const Pair& other) const {
        return point<other.point || (point==other.point && region<other.region);
    }
};
struct Work {
    uint64_t visits,skips;
    uint32_t candidate,completed,covered,refinement,grid;
    int location,hit,status;
};
struct Control { uint32_t pending,fault; };
struct Totals { uint64_t visits,skips,candidates,refinements; };

struct Sink {
    const Pair* pairs;
    uint64_t count;
    Work* output;
    Control* control;

    __device__ uint64_t find(uint64_t point,uint64_t region) const {
        uint64_t lo=0,hi=count;
        while (lo<hi) {
            const auto mid=lo+(hi-lo)/2;
            const auto p=pairs[mid];
            if (p.point<point || (p.point==point && p.region<region)) lo=mid+1;
            else hi=mid;
        }
        if (lo<count && pairs[lo].point==point && pairs[lo].region==region) return lo;
        cugeo_geometry_cuda::cccl::atomic_ref(&control->fault).store(1,cuda::std::memory_order_relaxed);
        return count;
    }
    template<class Lane>
    __device__ void begin(uint64_t region,const Lane& lane,bool candidate,bool admitted) {
        if (!candidate) return;
        const auto slot=find(lane.point,region);
        if (slot==count) return;
        auto& out=output[slot];
        if (out.candidate++) cugeo_geometry_cuda::cccl::atomic_ref(&control->fault).store(1,cuda::std::memory_order_relaxed);
        out.refinement=admitted;
        if (!admitted) { out.completed=1; out.location=cugeo_geometry_cuda::geometry::Outside; }
    }
    template<class Lane>
    __device__ void edges(uint64_t region,const Lane& lane,uint64_t visits,uint64_t skips) {
        const auto slot=find(lane.point,region);
        if (slot<count) { output[slot].visits+=visits; output[slot].skips+=skips; }
    }
    template<class Lane>
    __device__ void covered(uint64_t region,const Lane& lane) {
        const auto slot=find(lane.point,region);
        if (slot<count) ++output[slot].covered;
    }
    template<class Lane>
    __device__ uint32_t match(uint64_t region,bool hit,const Lane& lane,int location,bool admitted) {
        if (!admitted) return 0;
        const auto slot=find(lane.point,region);
        if (slot==count) return 0;
        auto& out=output[slot];
        if (out.completed++) cugeo_geometry_cuda::cccl::atomic_ref(&control->fault).store(1,cuda::std::memory_order_relaxed);
        out.location=location; out.hit=hit;
        return 0;
    }
};

__global__ void numeric_guard(cugeo_geometry_cuda_rt_points points,cugeo_geometry_cuda_prepared_view view,const uint8_t* in_band,
    Control* control) {
    const auto stride=uint64_t(gridDim.x)*blockDim.x;
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<points.rows;i+=stride)
        if (points.states[i]==CUGEO_GEOMETRY_CUDA_NONEMPTY &&
            (!cugeo_geometry_cuda::geometry::region_region::prunable_coordinate(points.coordinates[4*i]) ||
             !cugeo_geometry_cuda::geometry::region_region::prunable_coordinate(points.coordinates[4*i+1])))
            cugeo_geometry_cuda::cccl::atomic_ref(&control->fault).store(1,cuda::std::memory_order_relaxed);
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<view.regions.rows;i+=stride)
        if (view.regions.states[i]==CUGEO_GEOMETRY_CUDA_NONEMPTY && !in_band[i])
            cugeo_geometry_cuda::cccl::atomic_ref(&control->fault).store(1,cuda::std::memory_order_relaxed);
}

__global__ void traverse(cugeo_geometry_cuda_rt_points points,cugeo_geometry_cuda_prepared_view view,cugeo_geometry_cuda_query_domain domain,
    cugeo_geometry_cuda::fragments::PointRegionGroupStorage storage,uint64_t* next,uint64_t quantum,uint32_t operation,
    const Pair* pairs,uint64_t count,Work* output,Control* control,Totals* summary) {
    const auto warp=cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
    const auto index=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    cugeo_geometry_cuda::diagonal_point_work::PointRegionGroupTotals totals;
    Sink sink{pairs,count,output,control};
    const auto step=cugeo_geometry_cuda::diagonal_point_work::run_point_region_group<false>(
        warp,points,view,domain,operation,cugeo_geometry_cuda::fragments::PointRegionGroups{},next,
        storage.warps,nullptr,quantum,storage.states+index,
        storage.windings+index*32+warp.thread_rank(),totals,sink);
    const auto visits=cooperative_groups::reduce(warp,totals.edge_visits,cooperative_groups::plus<uint64_t>());
    const auto skips=cooperative_groups::reduce(warp,totals.edge_skips,cooperative_groups::plus<uint64_t>());
    const auto candidates=cooperative_groups::reduce(warp,totals.candidates,cooperative_groups::plus<uint64_t>());
    const auto refinements=cooperative_groups::reduce(warp,totals.refinements,cooperative_groups::plus<uint64_t>());
    if (!warp.thread_rank()) {
        summary[index].visits+=visits; summary[index].skips+=skips; summary[index].candidates+=candidates;
        summary[index].refinements+=refinements;
        if (step.holding || !step.exhausted)
            cugeo_geometry_cuda::cccl::atomic_ref(&control->pending).store(1,cuda::std::memory_order_relaxed);
    }
}

__global__ void check_candidates(cugeo_geometry_cuda_rt_points points,cugeo_geometry_cuda_prepared_view view,const Pair* pairs,
    uint64_t count,Work* output,Control* control,uint32_t operation,bool unsafe) {
    const auto stride=uint64_t(gridDim.x)*blockDim.x;
    const auto* boxes=static_cast<const Box*>(view.bounds);
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=stride) {
        const auto p=pairs[i];
        output[i].grid=view.coverage.grids && view.coverage.grids[p.region].gx;
        output[i].status=points.states[p.point]==CUGEO_GEOMETRY_CUDA_NULL || view.regions.states[p.region]==CUGEO_GEOMETRY_CUDA_NULL ? 2 : unsafe ? 4 : 0;
        if (unsafe) continue;
        const bool candidate=points.states[p.point]==CUGEO_GEOMETRY_CUDA_NONEMPTY &&
            view.regions.states[p.region]==CUGEO_GEOMETRY_CUDA_NONEMPTY && cugeo_geometry_cuda::geometry::overlaps(
                cugeo_geometry_cuda::geometry::point_box(points.coordinates[4*p.point],points.coordinates[4*p.point+1]),boxes[p.region]);
        if (candidate!=bool(output[i].candidate) ||
            (output[i].completed && output[i].hit!=cugeo_geometry_cuda::geometry::predicate(output[i].location,operation,
                CUGEO_GEOMETRY_CUDA_POINT_REGION,view.regions.families[p.region])))
            cugeo_geometry_cuda::cccl::atomic_ref(&control->fault).store(1,cuda::std::memory_order_relaxed);
    }
}

cugeo_geometry_cuda_rt_points decode_points(const Input& in,Buffers& b,int32_t srid) {
    const auto rows=in.keys.size();
    auto* payload=b.put(in.payload); auto* offsets=b.put(in.offsets); auto* valid=b.put(in.validity);
    auto* status=b.get<uint8_t>(rows); auto* facts=b.get<cugeo_geometry_cuda_cpp_wkb_status>(1);
    uint64_t launches=0,calls=0,scratch_bytes=0;
    ok(cugeo_geometry_cuda_cpp_wkb_status_init(facts,b.stream,&launches));
    ok(cugeo_geometry_cuda_cpp_wkb_scan_rows(payload,in.payload.size(),offsets,8,valid,0,rows,CUGEO_GEOMETRY_CUDA_POINT,srid,
        CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY,nullptr,facts,status,nullptr,b.stream,&launches));
    auto* coordinates=b.get<double>(sx::mul(rows,4));
    auto* states=b.get<uint8_t>(rows); auto* dimensions=b.get<uint8_t>(rows);
    ok(cugeo_geometry_cuda_cpp_wkb_decode_points(payload,in.payload.size(),offsets,8,rows,coordinates,states,dimensions,
        status,1,b.stream,&launches));
    ok(cugeo_geometry_cuda_cpp_wkb_failure_scratch(rows,&scratch_bytes,b.stream));
    auto* scratch=b.get<uint8_t>(scratch_bytes); auto* failed=b.get<cugeo_geometry_cuda_cpp_wkb_failures>(1);
    ok(cugeo_geometry_cuda_cpp_wkb_summarize_failures(payload,offsets,8,status,rows,failed,scratch,scratch_bytes,b.stream,&calls));
    require(!b.read(failed,1)[0].failed_rows,"Point source decode failed");
    return {coordinates,states,dimensions,rows,{3,4,3,4,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,srid}};
}

}

int point_replay(const Input& input,Buffers& b,uint64_t point_rows,uint64_t quantum,int32_t srid,uint32_t operation,
    const char* oracle_path,const char* output_path) {
    using namespace point_study;
    require(point_rows>0 && point_rows<input.keys.size() && quantum>0,"invalid Point/Region split or work quantum");
    const Input left(input,0,point_rows),right(input,point_rows,input.keys.size()-point_rows);
    std::map<int64_t,uint64_t> identities;
    for (uint64_t i=0;i<input.keys.size();++i)
        require(identities.emplace(input.keys[i],i).second,"duplicate source occurrence ID");
    const auto requested=read_pairs(oracle_path,false);
    std::map<Pair,uint64_t> slots;
    for (const auto& pair : requested) {
        const auto a=identities.find(pair.left),c=identities.find(pair.right);
        require(a!=identities.end() && c!=identities.end() && a->second<point_rows && c->second>=point_rows,
                "supplied pair differs from declared Point/Region roles");
        slots.emplace(Pair{a->second,c->second-point_rows},0);
    }
    std::vector<Pair> pairs;
    for (auto& entry : slots) { entry.second=pairs.size(); pairs.push_back(entry.first); }
    cugeo_geometry_cuda_rt_query_stats stats{};
    std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> session(
        prepare(right,b,stats,true,srid),cugeo_geometry_cuda_rt_release_zones);
    cugeo_geometry_cuda_prepared_view view{}; view.struct_size=sizeof(view); view.abi_version=1;
    require(!cugeo_geometry_cuda_cpp_get_prepared_view(session.get(),&view),"missing complete Region view");
    require(view.regions.rows==input.keys.size()-point_rows,"prepared Region source domain differs");
    const auto topology=prepare_topology(view,b);
    const auto points=decode_points(left,b,srid);
    int device=0; cudaDeviceProp prop{};
    check(cudaGetDevice(&device)); check(cudaGetDeviceProperties(&prop,device));
    const unsigned blocks=std::max(1,prop.multiProcessorCount*2);
    const auto warps=uint64_t(blocks)*4;
    auto* control=b.get<Control>(1); check(cudaMemsetAsync(control,0,sizeof(Control),b.stream));
    numeric_guard<<<blocks,128,0,b.stream>>>(points,view,topology.in_band,control);
    check(cudaGetLastError());
    const bool unsafe=b.read(control,1)[0].fault;
    auto* device_pairs=b.put(pairs); auto* output=b.get<Work>(pairs.size());
    check(cudaMemsetAsync(output,0,sx::mul(pairs.size(),sizeof(Work)),b.stream));
    Totals totals{};
    if (!unsafe) {
        auto* state=b.get<cugeo_geometry_cuda::fragments::PointRegionGroupState>(warps);
        auto* winding=b.get<int64_t>(warps*32);
        const cugeo_geometry_cuda::fragments::PointRegionGroupStorage storage{state,winding,warps};
        auto* next=b.get<uint64_t>(1); check(cudaMemsetAsync(next,0,sizeof(uint64_t),b.stream));
        auto* summaries=b.get<Totals>(warps); check(cudaMemsetAsync(summaries,0,warps*sizeof(Totals),b.stream));
        cugeo_geometry_cuda::diagonal_point_work::park_point_region_groups<<<blocks,128,0,b.stream>>>(storage);
        check(cudaGetLastError());
        const cugeo_geometry_cuda_query_domain domain{0,point_rows,0,right.keys.size(),0,0};
        Control progress{};
        do {
            check(cudaMemsetAsync(&control->pending,0,sizeof(control->pending),b.stream));
            traverse<<<blocks,128,0,b.stream>>>(points,view,domain,storage,next,quantum,operation,device_pairs,pairs.size(),
                output,control,summaries);
            check(cudaGetLastError()); progress=b.read(control,1)[0];
            require(!progress.fault,"supplied pairs omit or repeat a traversed box candidate");
        } while (progress.pending);
        for (const auto& value : b.read(summaries,warps)) {
            totals.visits+=value.visits; totals.skips+=value.skips; totals.candidates+=value.candidates;
            totals.refinements+=value.refinements;
        }
    }
    check_candidates<<<blocks,128,0,b.stream>>>(points,view,device_pairs,pairs.size(),output,control,operation,unsafe);
    check(cudaGetLastError());
    require(unsafe || !b.read(control,1)[0].fault,"traversed candidate identities or locations differ");
    const auto measured=b.read(output,pairs.size());
    Totals attributed{};
    for (const auto& value : measured) {
        require(value.candidate<=1 && value.completed==value.candidate,"incomplete Point/Region candidate work");
        attributed.visits+=value.visits; attributed.skips+=value.skips; attributed.candidates+=value.candidate;
        attributed.refinements+=value.refinement;
    }
    require(attributed.visits==totals.visits && attributed.skips==totals.skips &&
            attributed.candidates==totals.candidates && attributed.refinements==totals.refinements,
            "per-pair counters differ from shipped traversal totals");
    std::ofstream stream(output_path); require(bool(stream),"cannot open Point/Region replay output");
    stream<<"occurrence\tleft\tright\tintersects\treplay\treplay_ray_edges\treplay_segment_tests\treplay_edge_skips\treplay_covered\treplay_candidate\treplay_refinement\treplay_location\treplay_predicate\treplay_grid\treplay_status\n";
    uint64_t unknown=0;
    for (uint64_t i=0;i<requested.size();++i) {
        const auto& p=requested[i];
        const auto a=identities.at(p.left),c=identities.at(p.right)-point_rows;
        const auto& value=measured[slots.at(Pair{a,c})];
        const int status=value.status;
        const int hit=status ? -1 : int(value.location!=cugeo_geometry_cuda::geometry::Outside);
        if (!status && p.expected>=0) require(hit==p.expected,"Point/Region replay differs from PostGIS oracle");
        unknown+=status!=0;
        stream<<i<<'\t'<<p.left<<'\t'<<p.right<<'\t'<<hit<<'\t'<<hit<<'\t';
        if (status) stream<<"-1\t-1\t-1\t-1\t-1\t-1\t-1\t-1\t-1";
        else stream<<value.visits<<"\t0\t"<<value.skips<<'\t'<<value.covered<<'\t'<<value.candidate
            <<'\t'<<value.refinement<<'\t'<<value.location<<'\t'<<value.hit<<'\t'<<value.grid;
        stream<<'\t'<<status<<'\n';
    }
    stream.close(); require(bool(stream),"Point/Region output write failed");
    std::cout<<"gpu="<<prop.name<<" point_rows="<<point_rows<<" region_rows="<<view.regions.rows
        <<" supplied_pairs="<<requested.size()<<" candidates="<<totals.candidates<<" edge_visits="<<totals.visits
        <<" refinements="<<totals.refinements<<" edge_skips="<<totals.skips<<" unknown="<<unknown
        <<" srid="<<srid<<" operation="<<operation<<" order=identity-groups\n";
    return unknown ? 2 : 0;
}
