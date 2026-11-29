// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "srid_labels.hpp"
#include "prepared_metadata.hpp"
#include "../fragments/query.h"
#include "../primitives/bridge.h"
namespace cugeo_geometry_cuda::cuda_cpp {
cugeo_geometry_cuda_query_control read_proximity(Context*,cugeo_geometry_cuda_query_control*,cugeo_geometry_cuda_stats*);
bool proximity_preflight(Context*,const cugeo_geometry_cuda_rt_points*,const Prepared&,const cugeo_geometry_cuda_prepared_request&,cugeo_geometry_cuda_query_control*,void*,cugeo_geometry_cuda_stats*);
inline void submitted(int status) { launched(status,"fragment CUDA submission failed"); }
inline void checkpoint(void* cancel) { require(!cugeo_geometry_cuda_cpp_cancel_checkpoint(static_cast<cugeo_geometry_cuda_rt_cancel_token*>(cancel)),CUGEO_GEOMETRY_CUDA_CANCELLED,"fragment cancelled; submitted work drained"); }
// Accepts a block from c->pinned_allocator: page-locked host memory with a
// device address in c->context (current). The first block is checked; a
// rejected block is returned to the allocator, then CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED.
inline void pinned_block(Context* c,void* block,uint64_t bytes,uint64_t alignment) {
    if (c->pinned_checked.load(std::memory_order_acquire)) return;
    CUmemorytype type=static_cast<CUmemorytype>(0);
    CUpointer_attribute attribute=CU_POINTER_ATTRIBUTE_MEMORY_TYPE; void* value=&type;
    // The plural query reports unregistered (pageable) memory as type 0.
    const bool locked=cuPointerGetAttributes(1,&attribute,&value,reinterpret_cast<CUdeviceptr>(block))==CUDA_SUCCESS &&
                      type==CU_MEMORYTYPE_HOST;
    CUdeviceptr device=0;
    const bool mapped=locked && cuMemHostGetDevicePointer(&device,block,0)==CUDA_SUCCESS && device;
    if (!mapped) {
        c->allocator_unpin(block,bytes,alignment);
        require(false,CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,locked
            ? "pinned allocator returned page-locked memory without a device address in the context"
            : "pinned allocator returned memory that is not page-locked");
    }
    c->pinned_checked.store(true,std::memory_order_release);
}
// Page-locked host mirror for repeated control-word downloads. cudaMemcpyAsync
// D2H into pageable memory degrades into a staged synchronous copy through a
// driver bounce buffer; a page-locked destination keeps the transfer a real
// asynchronous DMA that the following stream fence retires. The block is
// admitted against host_output_bytes through Context::reserve_host and
// charged to host_reserved when it is made, and every teardown path,
// including an owner that throws partway through construction, releases it
// exactly once, after the context's stream has retired the copies into it.
// With a pinned allocator, the block comes from it and goes back to it at
// release, and the charge with it; when the synchronization fails the block
// is quarantined: never returned, and the context never calls the
// allocator's release.
// Without one, the block is the request rounded up to 256 bytes, so a mirror
// is charged what it would be on a new context. It comes from the context's
// free mirror blocks of that size, else from cudaHostAlloc, after freeing one
// free block of another size, so the context never holds more blocks than
// mirrors were live at once; when cudaHostAlloc reports page-locked memory
// exhausted, every free block is freed and the allocation retried once. At
// release the block goes back to the context, still charged. A block whose
// synchronization failed is quarantined: freed, never handed on. A mirror
// destroyed by an exception frees a block it pinned itself, so failed work
// adds nothing to the context's reservations.
// Release allocates nothing on any path, so it completes when the
// synchronization fails and memory is exhausted at once. The context mutex
// serializes construction and release.
struct PinnedMirror {
    static constexpr uint64_t alignment=256;
    Context* owner=nullptr;
    void* address=nullptr;
    uint64_t bytes=0;
    bool pinned_here=false;
    int unwinding=std::uncaught_exceptions();
    PinnedMirror(Context* c,uint64_t n):owner(c),bytes(n) {
        const auto& pinned=c->pinned_allocator;
        if (!pinned.allocate) { take(c); return; }
        c->reserve_host(n,"control mirror exceeds host budget");
        try {
            void* block=nullptr;
            const auto status=c->allocator_pin(n,alignment,&block);
            require(status==CUGEO_GEOMETRY_CUDA_SUCCESS && block,CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,"pinned allocator refused a control mirror");
            pinned_block(c,block,n,alignment);
            address=block;
        } catch (...) { c->release_host(n); throw; }
    }
    ~PinnedMirror() {
        if (!address) return;
        const auto& pinned=owner->pinned_allocator;
        const bool retired=!cugeo_geometry_cuda_rt_teardown_stream_sync(owner->stream);
        if (pinned.allocate) {
            owner->release_host(bytes);
            if (!retired) { owner->pinned_quarantined.fetch_add(1,std::memory_order_relaxed); return; }
            owner->allocator_unpin(address,bytes,alignment);
            return;
        }
        if (!retired || (pinned_here && std::uncaught_exceptions()>unwinding)) {
            owner->release_host(bytes);
            owner->unpin_host(address);
            return;
        }
        owner->keep_mirror(address,bytes);
    }
    PinnedMirror(const PinnedMirror&)=delete;
    PinnedMirror& operator=(const PinnedMirror&)=delete;
    template<class T> T* as() const { return static_cast<T*>(address); }
private:
    void take(Context* c) {
        bytes=align(bytes,alignment);
        if ((address=c->take_mirror(bytes))) return;
        c->free_mirrors(1);
        c->reserve_host(bytes,"control mirror exceeds host budget");
        auto status=c->pin_host(bytes,&address);
        if (status==CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED && c->mirror_blocks) {
            c->free_mirrors(UINT64_MAX);
            status=c->pin_host(bytes,&address);
        }
        if (status) { address=nullptr; c->release_host(bytes); check(status); }
        pinned_here=true;
    }
};
inline cugeo_geometry_cuda_geometry_identity public_identity(const cugeo_geometry_cuda_rt_identity& identity) {
    return {identity.hi,identity.lo,identity.assurance_hi,identity.assurance_lo,identity.assurance,identity.srid,identity.srid_mode};
}
inline cugeo_geometry_cuda_query_control read_control(Context* c,cugeo_geometry_cuda_query_control* control,cugeo_geometry_cuda_stats* stats) {
    cugeo_geometry_cuda_query_control host{}; download(c,&host,control,sizeof(host)); synchronize(c);
    stats->d2h_bytes=add(stats->d2h_bytes,sizeof(host)); ++stats->scalar_reads;
    require(host.error!=CUGEO_GEOMETRY_CUDA_QUERY_LANE_STALLED,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"prepared traversal lane stalled");
    require(!host.error,CUGEO_GEOMETRY_CUDA_CAPACITY,"checked count or traversal telemetry overflow"); return host;
}
inline void preflight(Context* c,const cugeo_geometry_cuda_rt_points* p,const Prepared& prepared,const cugeo_geometry_cuda_prepared_request& request,
               cugeo_geometry_cuda_query_control* control,void* cancel,cugeo_geometry_cuda_stats* stats) {
    const auto& domain=prepared.domain;
    const auto& zones=prepared.view.regions;
    if (p->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE || zones.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) {
        const auto nonempty=uint32_t(request.operation==CUGEO_GEOMETRY_CUDA_COVERS);
        auto bounds=label_bounds(c,std::array<cugeo_geometry_cuda_srid_domain,2>{{{p->states,p->row_srid,p->identity.srid,nonempty,domain.point_begin,domain.point_count,nullptr,p->operand_rows},{zones.states,zones.row_srid,zones.identity.srid,nonempty,domain.region_begin,domain.region_count,nullptr,zones.operand_rows}}},stats);
        if (auto bad=label_mismatch(bounds)) {
            const auto family=observed_value(c,zones.families,bad->right_row,stats,zones.operand_rows);
            crs_error(request.operation,request.operand_order,bad->left,bad->right,family);
        }
        return;
    }
    if (p->identity.srid==prepared.view.regions.identity.srid || !domain.point_count || !domain.region_count) return;
    uint64_t pi=0,zi=0; cugeo_geometry_cuda_query_control host{}; host.first_point=host.first_region=UINT64_MAX;
    while ((pi<domain.point_count && host.first_point==UINT64_MAX) || (zi<domain.region_count && host.first_region==UINT64_MAX)) {
        const auto pn=host.first_point==UINT64_MAX ? std::min(c->options.point_tile,domain.point_count-pi) : 0;
        const auto zn=host.first_region==UINT64_MAX ? std::min(c->options.point_tile,domain.region_count-zi) : 0;
        checkpoint(cancel); submitted(cugeo_geometry_cuda_cpp_query_guard(p,&prepared.view,domain.point_begin+pi,pn,
            domain.region_begin+zi,zn,request.operation,control,c->stream)); ++stats->kernel_launches;
        pi+=pn; zi+=zn; host=read_control(c,control,stats);
        if (host.first_point!=UINT64_MAX && host.first_region!=UINT64_MAX) {
            uint8_t family=0; download(c,&family,prepared.view.regions.families+host.first_region,1);
            synchronize(c); ++stats->d2h_bytes; ++stats->scalar_reads;
            crs_error(request.operation,request.operand_order,p->identity.srid,prepared.view.regions.identity.srid,family);
        }
        if ((pi==domain.point_count && host.first_point==UINT64_MAX) || (zi==domain.region_count && host.first_region==UINT64_MAX)) return;
    }
}
}
