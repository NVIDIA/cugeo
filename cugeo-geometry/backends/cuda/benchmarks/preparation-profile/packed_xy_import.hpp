// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Scoped transform experiment; no pool, geometry reference or allocation
// survives prepare. Mode1 uses a full pageable pack; mode2 uses two4MiB
// pinned buffers. Mode0 is a rebuilt four-slot control, with the same view.
thread_local unsigned xy_mode=0;
thread_local uint64_t xy_host_cap=0;
thread_local int xy_failure=0;
thread_local PreparationXYStats xy_stats{};
constexpr uint64_t xy_chunk=uint64_t(4)<<20;
struct XYRange { explicit XYRange(const char* name) {nvtxRangePushA(name);} ~XYRange() {nvtxRangePop();} };

uint64_t xy_requirement(uint64_t vertices,bool active) {
    if (!active || !vertices) return 0;
    const auto bytes=mul(vertices,16);
    return xy_mode==1 ? sx::round_up(bytes,4096) : mul(2,std::min(xy_chunk,sx::round_up(bytes,4096)));
}
void xy_admit(uint64_t vertices,bool active) {
    xy_stats={}; xy_stats.mode=active ? xy_mode : 0; xy_stats.host_cap=xy_host_cap;
    if (xy_requirement(vertices,active)>xy_host_cap) throw Failure(2,"XY packing host budget exceeded");
}
// memcpy preserves all XY bits, including signed zero. Z/M are never read by
// this transform; their public transport storage and dimensions remain intact.
void xy_pack(double* __restrict__ out,const double* __restrict__ input,uint64_t vertices) {
    for (uint64_t i=0;i<vertices;++i) std::memcpy(out+2*i,input+4*i,16);
}
struct XYStorage {
    void* data[2]{}; cudaEvent_t ready[2]{}; bool busy[2]{};
    uint64_t bytes=0; bool pinned=false,pending=false;
    void close(bool throwing) {
        if (pending) {
            XYRange range("xy.drain");
            const auto begin=Clock::now();const auto e=cudaStreamSynchronize(run_stream());
            xy_stats.drain_ms+=elapsed(begin);pending=false;if(throwing) check(e);
        }
        XYRange range("xy.free");const auto begin=Clock::now();
        for(unsigned i=0;i<2;++i) {
            if(ready[i]) {const auto e=cudaEventDestroy(ready[i]);ready[i]=nullptr;if(throwing) check(e);}
            if(data[i]) {
                if(pinned) {const auto e=cudaFreeHost(data[i]);if(throwing) check(e);}
                else std::free(data[i]);
                data[i]=nullptr;++xy_stats.frees;xy_stats.host_live-=bytes;
            }
        }
        xy_stats.free_ms+=elapsed(begin);
    }
    ~XYStorage() {close(false);}
};
void xy_upload(double* destination,const double* source,uint64_t vertices,cugeo_geometry_cuda_rt_query_stats& native) {
    if(!vertices) return;
    XYRange range("xy.import");
    XYStorage owner;owner.pinned=xy_mode==2;
    owner.bytes=owner.pinned ? std::min(xy_chunk,sx::round_up(mul(vertices,16),4096)) : sx::round_up(mul(vertices,16),4096);
    auto begin=Clock::now();
    {XYRange allocate_range("xy.allocate");for(unsigned i=0;i<(owner.pinned ? 2u : 1u);++i) {
        if(xy_failure==1) throw Failure(2,"injected XY allocation failure");
        if(owner.pinned) {check(cudaHostAlloc(&owner.data[i],owner.bytes,cudaHostAllocDefault));}
        else {owner.data[i]=std::aligned_alloc(4096,owner.bytes);if(!owner.data[i]) throw Failure(2,"XY pageable allocation failed");}
        ++xy_stats.allocations;xy_stats.host_live=add(xy_stats.host_live,owner.bytes);
        xy_stats.host_peak=std::max(xy_stats.host_peak,xy_stats.host_live);
        if(owner.pinned) check(cudaEventCreateWithFlags(&owner.ready[i],cudaEventDisableTiming));
    }}
    xy_stats.allocate_ms+=elapsed(begin);
    if(xy_failure==2) throw Failure(3,"injected XY post-allocation failure");
    uint64_t serial=0;
    for(uint64_t offset=0;offset<vertices;) {
        cancelled();const auto slot=unsigned(serial++%(owner.pinned ? 2 : 1));
        if(owner.busy[slot]) {begin=Clock::now();check(cudaEventSynchronize(owner.ready[slot]));xy_stats.wait_ms+=elapsed(begin);++xy_stats.waits;}
        const auto n=std::min(vertices-offset,owner.bytes/16);
        {XYRange pack_range("xy.pack");begin=Clock::now();xy_pack(static_cast<double*>(owner.data[slot]),source+4*offset,n);xy_stats.pack_ms+=elapsed(begin);}
        xy_stats.source_span_bytes=add(xy_stats.source_span_bytes,mul(n,32));xy_stats.packed_bytes=add(xy_stats.packed_bytes,mul(n,16));
        begin=Clock::now();owner.pending=true;upload(destination+2*offset,static_cast<double*>(owner.data[slot]),n*2,native);
        if(owner.pinned) {check(cudaEventRecord(owner.ready[slot],run_stream()));owner.busy[slot]=true;}
        xy_stats.enqueue_ms+=elapsed(begin);++xy_stats.h2d_calls;offset+=n;
        if(xy_failure==3) throw Failure(3,"injected XY post-transfer failure");
    }
    owner.close(true);
}
