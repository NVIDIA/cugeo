// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"
#include "../runtime/device_free_memory.hpp"
// Private implementation utilities, never installed. Provider resources remain
// owned by the same C++ factory; public and alternate providers see only void*.
#include "provider.h"
#include "../primitives/call_site.h"
#include "reuse_count.hpp"
#include "cugeo/geometry/cuda/device_arena.hpp"
#include "../fragments/prepared_view.h"
#include "../geometry/proximity_morton.h"
#include "../device/empty_parts.h"
#include "../device/nearest_leaves.h"
#include "../device/region_pair_candidates.h"
#include "../device/region_pair_facts.h"
#include "../index/packed_str.h"
#include "../index/quadtree_owner.h"
#include "../io/wkb_decode.h"
#include "../io/wkb_states.h"
#include "../io/geometry_export.h"
#include <cuda.h>
#include <algorithm>
#include <array>
#include <vector>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <initializer_list>
#include <new>
#include <string>
struct cugeo_geometry_cuda_cpp_extract_plan;
namespace cugeo_geometry_cuda::cuda_cpp {
struct Failure:std::exception {
    cugeo_geometry_cuda_status status; std::string message;
    Failure(cugeo_geometry_cuda_status s,const char* m):status(s),message(m) {}
    const char* what() const noexcept override { return message.c_str(); }
};
inline void require(bool condition,cugeo_geometry_cuda_status s,const char* message) { if (!condition) throw Failure(s,message); }
template <class Actual>
inline bool same_identity(const cugeo_geometry_cuda_geometry_identity& expected,const Actual& actual) {
    return expected.hi==actual.hi && expected.lo==actual.lo &&
        expected.assurance_hi==actual.assurance_hi && expected.assurance_lo==actual.assurance_lo &&
        expected.assurance==actual.assurance && expected.srid==actual.srid &&
        expected.srid_mode==actual.srid_mode;
}
inline const char* region_family_name(uint8_t family) {
    switch (family) {
        case 1: return "Point";
        case 2: return "LineString";
        case 3: return "Polygon";
        case 4: return "MultiPoint";
        case 5: return "MultiLineString";
        case 6: return "MultiPolygon";
        case 7: return "GeometryCollection";
        default: return "Unknown";
    }
}
[[noreturn]] inline void crs_error(uint32_t operation,uint32_t order,int32_t point_srid,int32_t region_srid,uint8_t family) {
    const char* names[]={"","ST_Intersects","contains","within","covers","coveredby","LWGEOM_dwithin","touches"};
    const char* region=region_family_name(family); const bool reverse=order==CUGEO_GEOMETRY_CUDA_REGION_POINT;
    char message[256]; std::snprintf(message,sizeof(message),"%s: Operation on mixed SRID geometries (%s, %d) != (%s, %d)",
        names[operation],reverse ? region : "Point",reverse ? region_srid : point_srid,
        reverse ? "Point" : region,reverse ? point_srid : region_srid);
    throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,message);
}
inline void check(int status) { if (status) throw Failure(status,cugeo_geometry_cuda_rt_query_error()); }
// Device exhaustion is CUGEO_GEOMETRY_CUDA_CAPACITY, as in sx::check; any other CUDA failure is CUGEO_GEOMETRY_CUDA_DEVICE_ERROR.
inline cugeo_geometry_cuda_status device_status(CUresult status) noexcept { return status==CUDA_ERROR_OUT_OF_MEMORY ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
inline cugeo_geometry_cuda_status device_status(cudaError_t status) noexcept { return status==cudaErrorMemoryAllocation ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
inline void driver(CUresult status) {
    if (status!=CUDA_SUCCESS) { const char* message=nullptr; cuGetErrorString(status,&message); throw Failure(device_status(status),message ? message : "CUDA driver failure"); }
}
// The driver's figures of the current CUDA context's device, for residency
// telemetry (runtime::read_driver_memory: no /proc/meminfo).
inline runtime::DriverMemory driver_memory(const runtime::FreeMemorySources& sources=runtime::real_free_memory_sources()) {
    runtime::DriverMemory memory; driver(runtime::read_driver_memory(memory,sources)); return memory;
}
// A device launcher's result: 0 on success, otherwise a cudaError_t.
inline void launched(int status,const char* what) { if (status) throw Failure(device_status(static_cast<cudaError_t>(status)),what); }
// A CUDA event without timing, destroyed with its scope.
struct Event {
    CUevent value=nullptr;
    Event() { driver(cuEventCreate(&value,CU_EVENT_DISABLE_TIMING)); }
    ~Event() { if (value) cuEventDestroy(value); }
};
inline uint64_t add(uint64_t a,uint64_t b) { require(a<=UINT64_MAX-b,CUGEO_GEOMETRY_CUDA_CAPACITY,"byte/count addition overflow"); return a+b; }
inline uint64_t mul(uint64_t a,uint64_t b) { require(!b || a<=UINT64_MAX/b,CUGEO_GEOMETRY_CUDA_CAPACITY,"byte/count multiplication overflow"); return a*b; }
inline uint64_t align(uint64_t value,uint64_t alignment) { return mul(add(value,alignment-1)/alignment,alignment); }
template<class F> cugeo_geometry_cuda_status guarded(cugeo_geometry_cuda_diagnostic* d,F f) noexcept {
    try { f(); return CUGEO_GEOMETRY_CUDA_SUCCESS; }
    catch (const Failure& e) { if (d) { d->status=e.status; std::snprintf(d->message,sizeof(d->message),"%s",e.what()); } return e.status; }
    catch (const std::bad_alloc&) { if (d) { d->status=CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED; std::snprintf(d->message,sizeof(d->message),"host allocation failed"); } return CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED; }
    catch (const std::exception& e) { if (d) { d->status=CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; std::snprintf(d->message,sizeof(d->message),"%s",e.what()); } return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
    catch (...) { if (d) { d->status=CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; std::snprintf(d->message,sizeof(d->message),"unexpected provider failure"); } return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
}
struct LivePage;
struct Buffer;
struct TemporaryPins;
struct AllocationPlan;
struct Context {
    LivePage* live_pages=nullptr;
    Buffer* live_buffers=nullptr;
    TemporaryPins* temporary_pins=nullptr; // The open TemporaryScope's count.
    AllocationPlan* allocation_plan=nullptr;
    void allocation_preflight(uint64_t bytes) const;
    void allocation_committed(uint64_t bytes) noexcept;
    cugeo_geometry_cuda_context_options options{};
    CUcontext context=nullptr;
    void* stream=nullptr;
    uint64_t granularity=0,owned=0,host_reserved=0,owned_peak=0,host_peak=0;
    // The host's allocator (options.device_allocator), or null for VMM.
    sx::DeviceAllocator* allocator=nullptr;
    // A copy of options.pinned_allocator; allocate is null without one.
    cugeo_geometry_cuda_pinned_allocator pinned_allocator{};
    // Set once a block from pinned_allocator passed pinned_block().
    std::atomic<bool> pinned_checked{false};
    // Blocks of pinned_allocator kept because their copies could not be shown
    // retired; while any exist, release is never called.
    std::atomic<uint64_t> pinned_quarantined{0};
    // Without pinned_allocator: the control-mirror blocks this context pinned
    // itself whose copies its stream retired, free for the next PinnedMirror
    // of their size. Each is linked through its own first bytes, so keeping
    // one allocates nothing, and stays charged to host_reserved until
    // reserve_host(), free_mirrors_for_device() or a PinnedMirror frees it,
    // or ~Context does.
    // mirror_free_bytes is their total.
    struct MirrorBlock { MirrorBlock* next; uint64_t bytes; };
    MirrorBlock* mirror_blocks=nullptr;
    uint64_t mirror_free_bytes=0;
    // The one host-budget admission: charges `bytes` to host_reserved and
    // host_peak, first freeing every free mirror block when the budget is
    // short. Throws CUGEO_GEOMETRY_CUDA_CAPACITY with `what` when the bytes do not fit even
    // then; a free mirror block alone never causes the refusal.
    void reserve_host(uint64_t bytes,const char* what) {
        if (!host_fits(bytes)) free_mirrors(UINT64_MAX);
        require(host_fits(bytes),CUGEO_GEOMETRY_CUDA_CAPACITY,what);
        host_reserved+=bytes; host_peak=std::max(host_peak,host_reserved);
    }
    void release_host(uint64_t bytes) noexcept { host_reserved-=bytes; }
    bool host_fits(uint64_t bytes) const noexcept {
        return host_reserved<=options.host_output_bytes && bytes<=options.host_output_bytes-host_reserved;
    }
    // host_reserved less the free mirror blocks, which reserve_host() frees
    // before it refuses: the bytes held by work, as placement sees them.
    uint64_t host_held() const noexcept { return host_reserved-mirror_free_bytes; }
    // Unlinks a free mirror block of exactly `bytes`, still charged; null when
    // none is free.
    void* take_mirror(uint64_t bytes) noexcept {
        for (MirrorBlock** at=&mirror_blocks; *at; at=&(*at)->next)
            if ((*at)->bytes==bytes) {
                MirrorBlock* block=*at; *at=block->next; mirror_free_bytes-=bytes; page_locked_changed();
                return block;
            }
        return nullptr;
    }
    // Links a block whose copies the stream retired; its charge stays.
    void keep_mirror(void* address,uint64_t bytes) noexcept {
        auto* block=static_cast<MirrorBlock*>(address);
        block->next=mirror_blocks; block->bytes=bytes; mirror_blocks=block; mirror_free_bytes+=bytes;
        page_locked_changed();
    }
    // Frees up to `count` free mirror blocks and removes their charge,
    // allocating nothing.
    void free_mirrors(uint64_t count) noexcept {
        if (!mirror_blocks || !count) return;
        CUcontext previous=nullptr; cuCtxGetCurrent(&previous); cuCtxSetCurrent(context);
        int previous_device=0,previous_independent=0;
        cugeo_geometry_cuda_cpp_runtime_binding(options.device_ordinal,1,&previous_device,&previous_independent);
        for (; mirror_blocks && count; --count) {
            MirrorBlock* block=mirror_blocks; mirror_blocks=block->next;
            host_reserved-=block->bytes; mirror_free_bytes-=block->bytes;
            cugeo_geometry_cuda_rt_teardown_host_free(block);
        }
        page_locked_changed();
        cugeo_geometry_cuda_cpp_runtime_binding(previous_device,previous_independent,nullptr,nullptr);
        cuCtxSetCurrent(previous);
    }
    // Every page-locked pin and free of the context, its own (pin_host,
    // unpin_host, free_mirrors) or through pinned_allocator, with the context
    // current, and every keep or take of a free mirror block (keep_mirror,
    // take_mirror), whose bytes device_free() excludes as page-locked. On an
    // integrated device (runtime::integrated_device) page-locked host memory
    // is memory of the one pool that device_free() reads, so each of these
    // invalidates the residency sample; a discrete device keeps reusing it.
    int pin_host(uint64_t bytes,void** address) noexcept {
        const int status=cugeo_geometry_cuda_rt_runtime_host_allocate(bytes,address); page_locked_changed(); return status;
    }
    void unpin_host(void* address) noexcept { cugeo_geometry_cuda_rt_teardown_host_free(address); page_locked_changed(); }
    cugeo_geometry_cuda_status allocator_pin(uint64_t bytes,uint64_t alignment,void** block) noexcept {
        const auto status=pinned_allocator.allocate(pinned_allocator.user_data,bytes,alignment,block);
        page_locked_changed(); return status;
    }
    void allocator_unpin(void* block,uint64_t bytes,uint64_t alignment) noexcept {
        pinned_allocator.deallocate(pinned_allocator.user_data,block,bytes,alignment); page_locked_changed();
    }
    void page_locked_changed() const noexcept {
        if (runtime::integrated_device(*free_memory_sources)) ++residency_epoch;
    }
    // The step before a device refusal for lack of memory (Buffer::admit) and
    // before private work is sized from free memory (unbound_free). On an
    // integrated device (runtime::integrated_device) free mirror blocks hold
    // memory of the one pool that device_free() reads, so it frees every one
    // with its charge, which invalidates the residency sample; true when it
    // freed any. On a discrete device it does nothing.
    bool free_mirrors_for_device() noexcept {
        if (!mirror_blocks || !runtime::integrated_device(*free_memory_sources)) return false;
        free_mirrors(UINT64_MAX); return true;
    }
    bool retained=false;
    // Set once creation succeeds: the context then owns the limit state.
    bool releases_limit_state=false;
    ~Context() {
        if (context) {
            CUcontext previous=nullptr; cuCtxGetCurrent(&previous); cuCtxSetCurrent(context);
            int previous_device=0,previous_independent=0;
            cugeo_geometry_cuda_cpp_runtime_binding(options.device_ordinal,1,&previous_device,&previous_independent);
            if (stream) { cugeo_geometry_cuda_rt_runtime_stream_sync(stream); cugeo_geometry_cuda_rt_runtime_stream_free(stream); }
            free_mirrors(UINT64_MAX);
            cugeo_geometry_cuda_cpp_runtime_binding(previous_device,previous_independent,nullptr,nullptr);
            cuCtxSetCurrent(previous);
        }
        if (allocator) { allocator->releases=releases_limit_state; allocator->drop(); }
        if (retained) cuDevicePrimaryCtxRelease(options.device_ordinal);
        if (releases_limit_state && options.owned_device_limit_release)
            options.owned_device_limit_release(options.owned_device_limit_state);
        if (releases_limit_state && pinned_allocator.release && !pinned_quarantined.load(std::memory_order_relaxed))
            pinned_allocator.release(pinned_allocator.user_data);
    }
    // Capacity for work sizing and optional accelerators: the owned/shared
    // budget bounded by free device memory and reported pool/allocator reserves.
    // `minimum` is the bytes below which the caller refuses, declines or
    // falls back. On an integrated device the free mirror blocks count as free
    // memory and stay kept; Buffer admission frees them before it refuses.
    // device_free() excludes them as page-locked, and where NvMapMemUsed also
    // counts them that room is short by up to their bytes, so a room below
    // `minimum` frees them and samples again (free_mirrors_for_device),
    // unless the budget alone is below `minimum`: the room never exceeds it.
    // Known-size caller-allocator Buffers check budget_room() alone.
    uint64_t cap(uint64_t minimum) {
        const auto budget=budget_room();
        auto free_bytes=device_free();
        if (mirror_free_bytes && runtime::integrated_device(*free_memory_sources))
            free_bytes=free_bytes>UINT64_MAX-mirror_free_bytes ? UINT64_MAX : free_bytes+mirror_free_bytes;
        const auto room=device_cap(budget,free_bytes);
        return budget>=minimum && room<minimum && free_mirrors_for_device() ? device_cap(budget,device_free()) : room;
    }
    // The budget part of cap(): no device query. Reusing a slot of a live
    // page commits nothing new, so it needs only this admission check.
    uint64_t budget_room() {
        require(owned<=options.owned_device_bytes,CUGEO_GEOMETRY_CUDA_CAPACITY,"owned device budget exceeded");
        uint64_t room=options.owned_device_bytes-owned;
        if (options.owned_device_limit) {
            const uint64_t shared=options.owned_device_limit(options.owned_device_limit_state,owned);
            room=std::min<uint64_t>(room,shared>owned ? shared-owned : 0);
        }
        return room;
    }
    // The device's allocatable memory (runtime::allocatable_memory) of the
    // call's last residency sample while the context has changed nothing since
    // (see observed_residency), otherwise of a new sample. The free mirror
    // blocks are the context's page-locked bytes, which swap cannot take. A
    // caller passes it to both device_cap and device_room.
    uint64_t device_free() const {
        if (!sample_current()) sample();
        if (!free_sample)
            free_sample=runtime::allocatable_memory(driver_sample,mirror_free_bytes,*free_memory_sources).allocatable;
        return *free_sample;
    }
    // Whether device_free() would reuse an earlier sample. Work outside this
    // context may have freed or taken memory since that sample, so a decision
    // it refuses is retaken once on a fresh sample (Buffer::admit, execution).
    bool sample_current() const { return sampled_epoch==residency_epoch; }
    // `free_bytes`, a device_free() sample, for work sized from `budget`:
    // when it bounds the room below the budget and free_mirrors_for_device()
    // frees blocks, a new sample instead. When the budget binds, freeing
    // would not enlarge the room, so the blocks stay.
    uint64_t unbound_free(uint64_t budget,uint64_t free_bytes) {
        return device_cap(budget,free_bytes)<budget && free_mirrors_for_device() ? device_free() : free_bytes;
    }
    // Owned room bounded by device free memory and reusable reserves.
    uint64_t device_cap(uint64_t room,uint64_t free_bytes) const {
        if (free_bytes>=room) return room;
        const auto pooled=pool_reserve(),lent=allocator_reserve();
        const auto reserve=pooled>UINT64_MAX-lent ? UINT64_MAX : pooled+lent;
        return std::min<uint64_t>(room,free_bytes>UINT64_MAX-reserve ? UINT64_MAX : free_bytes+reserve);
    }
    // What the host allocator reports it can still lend from memory it holds.
    uint64_t allocator_reserve() const {
        return allocator && allocator->available ? allocator->available(allocator->user_data) : 0;
    }
    // Private VMM sizing also samples free memory. It cannot exceed this cap
    // or undo a skipped pool trim. A reused sample stands only when the cap
    // is the owned budget and no pool reserve could need trimming.
    cugeo_geometry_cuda_rt_options execution() {
        const auto budget=budget_room();
        const bool reused=sample_current();
        auto free_bytes=device_free();
        if (reused && ((!allocator && pool()) || device_cap(budget,free_bytes)<budget)) {
            forget_residency(); free_bytes=device_free();
        }
        free_bytes=unbound_free(budget,free_bytes);
        const auto room=device_cap(budget,free_bytes);
        device_room(room,free_bytes);
        ++residency_epoch; // The private runtime allocates outside Buffers.
        return {room,options.point_tile,options.work_per_launch};
    }
    CUmemoryPool pool() const { return static_cast<CUmemoryPool>(options.device_memory_pool); }
    uint32_t owned_evidence() const {
        return allocator ? CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR : CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN;
    }
    uint64_t pool_reserve() const {
        if (!pool()) return 0;
        cuuint64_t reserved=0,used=0;
        driver(cuMemPoolGetAttribute(pool(),CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,&reserved));
        driver(cuMemPoolGetAttribute(pool(),CU_MEMPOOL_ATTR_USED_MEM_CURRENT,&used));
        return reserved>used ? reserved-used : 0;
    }
    // Trims the caller's pool until the device has `bytes` free, as far as
    // its reserve allows. free_bytes is a device_free() sample taken since
    // this context last allocated.
    void device_room(uint64_t bytes,uint64_t free_bytes) const {
        if (!pool() || allocator) return;
        if (free_bytes>=bytes) return;
        cuuint64_t reserved=0; driver(cuMemPoolGetAttribute(pool(),CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,&reserved));
        const uint64_t missing=bytes-free_bytes;
        ++residency_epoch;
        driver(cuMemPoolTrimTo(pool(),reserved>missing ? reserved-missing : 0));
    }
    // Tells the caller's shared limit, if any, the owned bytes after a change.
    void owned_changed() const noexcept {
        ++residency_epoch;
        if (options.owned_device_limit) options.owned_device_limit(options.owned_device_limit_state,owned);
    }
    // Device-wide residency (the driver's total minus its free bytes): the
    // stats' runtime_baseline at operation entry. Always a fresh sample.
    uint64_t residency() const { sample(); return driver_sample.residency(); }
    // The driver's figures alone: telemetry reads no /proc/meminfo, and
    // device_free adds the allocatable figure when a room needs it.
    void sample() const {
        driver_sample=driver_memory(*free_memory_sources); free_sample.reset(); sampled_epoch=residency_epoch;
    }
    // Where sample() reads the device's memory.
    const runtime::FreeMemorySources* free_memory_sources=&runtime::real_free_memory_sources();
    // The stats' observed_peak sample. Within one provider call the device
    // residency changes through this context only by its own physical
    // allocations, releases, pool trims and private runtime work, and on an
    // integrated device by its page-locked pins and frees
    // (page_locked_changed), each of which advances residency_epoch; while
    // none happened since this call's
    // last sample, that sample is the current residency (concurrent work of
    // other contexts or processes is unordered with any sample). Calls requesting
    // stats start with a fresh residency(); Scope invalidates every call.
    uint64_t observed_residency() const {
        return sampled_epoch==residency_epoch ? driver_sample.residency() : residency();
    }
    void forget_residency() const noexcept { sampled_epoch=UINT64_MAX; }
    mutable uint64_t residency_epoch=0,sampled_epoch=UINT64_MAX;
    mutable runtime::DriverMemory driver_sample{};
    // The allocatable figure of driver_sample, once a room has needed it.
    mutable std::optional<uint64_t> free_sample{};
};
// Makes the context's CUDA context, device and allocator current for the
// private runtime, restoring the caller's on exit.
struct Scope {
    CUcontext previous=nullptr;
    int previous_device=0,previous_independent=0;
    void* previous_allocator=nullptr;
    Scope(CUcontext context,int device,sx::DeviceAllocator* allocator) {
        driver(cuCtxGetCurrent(&previous)); driver(cuCtxSetCurrent(context));
        cugeo_geometry_cuda_cpp_runtime_binding(device,1,&previous_device,&previous_independent);
        previous_allocator=cugeo_geometry_cuda_cpp_runtime_allocator(allocator);
    }
    explicit Scope(const Context* c):Scope(c->context,c->options.device_ordinal,c->allocator) { c->forget_residency(); }
    ~Scope() {
        cugeo_geometry_cuda_cpp_runtime_allocator(previous_allocator);
        cugeo_geometry_cuda_cpp_runtime_binding(previous_device,previous_independent,nullptr,nullptr); cuCtxSetCurrent(previous);
    }
};
#include "allocation_plan.hpp"
#include "live_pages.hpp"
struct Layout {
    uint64_t bytes=0;
    uint64_t slot(uint64_t n) { const auto offset=align(bytes,256); bytes=add(offset,n); return offset; }
};
template<class T> T* at(Buffer& b,uint64_t offset) {
    return b.address ? reinterpret_cast<T*>(static_cast<uint8_t*>(b.address)+offset) : nullptr;
}
// A reported fence/copy error can leave earlier work pending. Drain here,
// before throwing through a caller whose temporary host destination may then
// leave scope. The outer Drain still protects device-buffer lifetime. Preserve
// the original diagnostic because the retirement call may replace it.
inline void stream_check(Context* c,int status) {
    if (!status) return;
    const Failure original(status,cugeo_geometry_cuda_rt_query_error());
    cugeo_geometry_cuda_rt_runtime_stream_sync(c->stream);
    throw original;
}
inline void synchronize(Context* c) { stream_check(c,cugeo_geometry_cuda_rt_runtime_stream_sync(c->stream)); }
inline void upload(Context* c,void* destination,const void* source,uint64_t bytes) { if (bytes) stream_check(c,cugeo_geometry_cuda_rt_runtime_copy(destination,source,bytes,1,c->stream)); }
inline void download(Context* c,void* destination,const void* source,uint64_t bytes) { if (bytes) stream_check(c,cugeo_geometry_cuda_rt_runtime_copy(destination,source,bytes,2,c->stream)); }
// Retires the context stream when its scope unwinds, so device buffers that
// queued work references outlive that work. retire() is the scope's last
// checked synchronize: once the stream is drained there, the destructor has
// nothing left to wait for. Work queued after retire() must synchronize
// itself before the scope ends.
struct Drain {
    Context* c;
    bool retired=false;
    ~Drain() {
        if (retired) return;
        const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::UnretiredDrain);
        cugeo_geometry_cuda_rt_runtime_stream_sync(c->stream);
    }
    void retire() { synchronize(c); retired=true; }
    // For a scope whose last checked synchronize already drained the
    // stream, with nothing queued since.
    void settled() noexcept { retired=true; }
    // Completion must keep queued work's storage alive after this scope ends.
    void deferred() noexcept { retired=true; }
};
// The device work a stream-ordered call enqueued on a resource's storage:
// recorded after that work on the provider stream. Its destructor waits for
// the work only while it is pending, so it is its owner's last member and is
// destroyed before the storage.
struct Completion {
    CUevent value=nullptr;
    void record(Context* c) {
        if (!value) driver(cuEventCreate(&value,CU_EVENT_DISABLE_TIMING));
        driver(cuEventRecord(value,static_cast<CUstream>(c->stream)));
    }
    Completion()=default;
    Completion(const Completion&)=delete;
    Completion& operator=(const Completion&)=delete;
    ~Completion() {
        if (!value) return;
        if (cuEventQuery(value)==CUDA_ERROR_NOT_READY) cuEventSynchronize(value);
        cuEventDestroy(value);
    }
};
// A producer's readback packet `T`, written after its output, with the
// count of the output's ringless parts after it, laid out the same way in
// device memory, so one copy returns both: the producer enqueues
// count_empty_parts into the word after its device packet once the output's
// part_rings are written, then downloads the pair.
template <class T>
struct WithEmptyParts {
    T packet;
    uint64_t empty_parts;
};
// The device count word after the device packet `packet`.
template <class T>
uint64_t* empty_parts_after(T* packet) {
    static_assert(offsetof(WithEmptyParts<T>,empty_parts)==sizeof(T) && sizeof(T)%8==0,
                  "the count must follow the packet with no padding");
    return reinterpret_cast<uint64_t*>(packet+1);
}
// Enqueues the count of the ringless parts among parts [0, parts) of
// part_rings, or [0, *bound) when the device word *bound is smaller, into
// `slot`, a device word.
inline void count_empty_parts(Context* c,const uint64_t* part_rings,uint64_t parts,uint64_t* slot,
                              cugeo_geometry_cuda_stats* stats,const uint64_t* bound=nullptr) {
    launched(cugeo_geometry_cuda_cpp_count_empty_parts(part_rings,parts,bound,slot,c->stream,&stats->kernel_launches),
             "empty-part count launch failed");
}
// Enqueues the copy of the count count_empty_parts enqueued into `slot` to
// *count, or sets *count to zero with no copy when there is no part, for a
// producer that makes no readback after its output is written. The copy may
// land after the call returns (a page-locked *count): *count stays alive,
// and the caller reads it, only after its next checked synchronize.
inline void read_empty_parts(Context* c,uint64_t* count,const uint64_t* slot,uint64_t parts,
                             cugeo_geometry_cuda_stats* stats) {
    *count=0;
    if (!parts) return;
    download(c,count,slot,sizeof(*count));
    stats->d2h_bytes=add(stats->d2h_bytes,sizeof(*count)); stats->scalar_reads=add(stats->scalar_reads,1);
}
struct WkbImage;
struct WkbPublication {
    cugeo_geometry_cuda_cpp_wkb_validation validation{};
    uint64_t failure=0,claims=0,logical_bytes=0;
};
struct Geometry {
    enum class Storage { Normalized, Wkb };
    Storage storage=Storage::Normalized;
    struct Wkb {
        cugeo_geometry_cuda_cpp_wkb_view view;
        cugeo_geometry_cuda_cpp_wkb_summary summary;
    };
    std::unique_ptr<Wkb> wkb;
    std::shared_ptr<Buffer> buffer;
    uint32_t kind=0;
    std::shared_ptr<Buffer> source_families;
    std::unique_ptr<Buffer> label_storage;
    uint32_t family_mask=0,axes_mask=0,allocation_evidence=0;
    // The families and dimensions of the rows that are not NULL
    // (cugeo_geometry_cuda_geometry_info).
    uint32_t present_family_mask=0,present_axes_mask=0;
    // The dimensions of the present Point rows of a region-layout geometry,
    // recorded by every producer of region rows that can be Points, so a
    // gather of no row reads them without reading a row (point_axes).
    uint32_t present_point_axes_mask=0;
    // A pending geometry's parts, rings and vertices are the bounds its
    // stream-ordered import allocated for, not the rows' counts, and its
    // empty_parts bounds its ringless parts.
    uint64_t rows=0,parts=0,rings=0,vertices=0,empty_parts=0;
    cugeo_geometry_cuda_geometry_identity identity{};
    cugeo_geometry_cuda_rt_points points{};
    cugeo_geometry_cuda_rt_zones zones{};
    // A pending geometry's plans and failure word, consumed by stream-ordered
    // operations. Blocking inspection clears the failure pointer.
    std::unique_ptr<Buffer> evidence;
    const uint64_t* import_failure=nullptr;
    std::unique_ptr<WkbImage> image;
    std::unique_ptr<Buffer> write_scratch;
    WkbPublication* publication=nullptr;
    uint64_t mapped_row_bytes=0;
    std::optional<cugeo_geometry_cuda_cpp_wkb_view> physical;
    const uint64_t* row_map=nullptr;
    const cugeo_geometry_cuda_cpp_extract_plan* row_plan=nullptr;
    std::shared_ptr<Buffer> compaction_source;
    Completion completion;
    Geometry()=default;
    const int32_t* row_labels() const {
        return wkb ? wkb->view.row_srid : kind==CUGEO_GEOMETRY_CUDA_POINT ? points.row_srid : zones.row_srid;
    }
    // Borrowed device row codes, or null when physical families suffice.
    // The Geometry owns either this buffer or the packed region layout.
    const uint8_t* source_family_codes() const {
        return source_families ? static_cast<const uint8_t*>(source_families->address)
                               : zones.source_families;
    }
    Geometry(std::shared_ptr<Buffer> bytes, cugeo_geometry_cuda_cpp_wkb_view view, cugeo_geometry_cuda_cpp_wkb_summary summary,
             const cugeo_geometry_cuda_geometry_identity &id)
        : storage(Storage::Wkb), wkb(std::make_unique<Wkb>(Wkb{view, summary})), buffer(std::move(bytes)),
          kind(CUGEO_GEOMETRY_CUDA_WKB), family_mask(summary.families()), axes_mask(summary.axes_mask),
          allocation_evidence(buffer->owner->owned_evidence()),
          present_family_mask(summary.families()), present_axes_mask(summary.present_axes),
          rows(view.rows), parts(summary.parts),
          rings(summary.rings), vertices(summary.vertices), empty_parts(summary.empty_parts), identity(id) {}
};
void resolve_extraction(Context*,Geometry&,cugeo_geometry_cuda_diagnostic*);
cugeo_geometry_cuda_cpp_export_geometry export_geometry_view(const Geometry& geometry);
// The storage of `g` as cugeo_geometry_cuda_geometry_borrow_storage_device publishes it:
// kind, extents, identity and exact spans, a span of zero bytes null.
// Throws CUGEO_GEOMETRY_CUDA_DEVICE_ERROR when Point or Region storage lacks a span.
void storage_desc(const Geometry* g,cugeo_geometry_cuda_geometry_desc& out);

// Adopts one SDK-owned Buffer after validation and checked producer retirement;
// descriptor rejection leaves storage with the caller. Inputs remain immutable
// through return and become readable after producer_stream. The caller
// serializes/binds c and retains its context through the Geometry's last use.
// Descriptor, capacity, CRS and CUDA failures throw their existing classes.
std::unique_ptr<Geometry> make_wkb(Context* c,std::unique_ptr<Buffer>& storage,
    cugeo_geometry_cuda_cpp_wkb_view view,const cugeo_geometry_cuda_geometry_identity& identity,
    CUstream producer_stream,cugeo_geometry_cuda_stats* stats);
cugeo_geometry_cuda_cpp_wkb_summary validate_wkb(Context* c,const Buffer& storage,const cugeo_geometry_cuda_cpp_wkb_view& view,
    int32_t srid,cugeo_geometry_cuda_stats* stats,bool internal=false);
// The little-endian WKB image of every row of a normalized geometry;
// preserve_members retains EMPTY Multi members through EWKB encoding, without SRID words.
// (geometry_export.h's WKB write): view.offsets (Int64), view.payload and
// the NONEMPTY NaN-XY Point claims view.nan_points in buffer, view.states the
// geometry's own; families and dimensions are absent. Synchronizes the
// context stream unless ordered is true. An ordered image owns its scratch
// and completion; destroying it retires queued reads before returning storage.
struct WkbImage {
    std::unique_ptr<Buffer> buffer,scratch,ring_bytes;
    cugeo_geometry_cuda_cpp_wkb_view view;
    std::unique_ptr<Completion> completion;
};
// A lossless image's sizing passes, ready on the context stream. Its owner
// retains their scratch through writing or abandonment; evidence can share
// the caller's batch readback before exact output allocation.
struct WkbImageEvidence { uint64_t total; cugeo_geometry_cuda_cpp_export_plan plan; uint64_t claims; };
struct WkbImagePlan {
    WkbImage image;
    WkbImageEvidence* evidence=nullptr;
    uint64_t* sizes=nullptr;
    uint64_t* claim_counts=nullptr;
    cugeo_geometry_cuda_cpp_export_wkb encoding{};
};
WkbImagePlan plan_wkb_image(Context*,const Geometry&,cugeo_geometry_cuda_stats*,bool preserve_members=false);
// Sizes/claims/failure come from this plan's completed evidence. ordered
// retains write scratch and completion; otherwise writing blocks.
WkbImage write_wkb_image(Context*,const Geometry&,cugeo_geometry_cuda_stats*,WkbImagePlan&&,
    uint64_t payload,uint64_t claims,uint64_t failure,uint64_t rings,uint64_t vertices,bool ordered);
WkbImage wkb_image(Context* c,const Geometry& g,cugeo_geometry_cuda_stats* stats,bool ordered=false,
                   bool preserve_members=false);
// A packed-STR or quadtree candidate index over a prepared index's row
// bounds (candidate_strategy.hpp), whose `view` reads `retained`. Packed
// STR's `storage` publishes the view, so it is declared after `retained` and
// released first; the quadtree's view reads `quadtree`, whose owner is this
// overlay.
struct CandidateOverlay {
    std::unique_ptr<Buffer> retained;
    cugeo_geometry_cuda::index::PackedStrIndexStorage storage;
    cugeo_geometry_cuda::index::quadtree::Payload quadtree{};
    cugeo_geometry_cuda::index::quadtree::OwnerRecord quadtree_owner{};
    cugeo_geometry_cuda::index::CandidateIndexView view{};
    cugeo_geometry_cuda_region_pair_candidate_extent extent{};
};
// The Morton leaf overlay of a Point-only index (nearest_leaves.hpp), whose
// `view` reads `retained`.
struct NearestLeavesOverlay {
    std::unique_ptr<Buffer> retained;
    cugeo_geometry_cuda_nearest_leaves view{};
};
struct Index {
    Context* owner;
    std::unique_ptr<Buffer> proximity_flags;
    std::unique_ptr<Buffer> proximity_morton_buffer;
    // Built on first use and retained, charged to `owner`, until release.
    std::unique_ptr<CandidateOverlay> packed_str_overlay, quadtree_overlay;
    std::unique_ptr<NearestLeavesOverlay> nearest_leaves;
    // Host copy of the present rows' facts preparation reduced, read when
    // candidate selection first asks for them.
    std::optional<cugeo_geometry_cuda_region_pair_box_facts> candidate_facts;
    proximity_morton::View proximity_morton{};
    bool proximity_metadata_scanned=false; // Protected by owning context serialization.
    bool proximity_morton_scanned=false; // Protected by owning context serialization.
    uint32_t proximity_morton_decline=CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE;
    // Largest appended-extras-per-Point ratio (x 2^16) any classification
    // against this index needed; sizes the next one's first extras guess.
    // Protected by owning context serialization.
    uint64_t classification_extras_ratio=0;
    cugeo_geometry_cuda_rt_query_session* session=nullptr;
    cugeo_geometry_cuda_rt_identity identity{};
    uint64_t rows=0,groups=0,bytes=0,key_hi=0,key_lo=0,reuse_count=0,empty_parts=0;
    uint32_t family_mask=0,axes_mask=0;
    uint32_t point_region_branch=CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_NONE;
    uint32_t point_region_fallback=CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE;
    explicit Index(Context* c):owner(c) {}
    uint64_t retained_bytes() const;
    static const Buffer* retained_of(const std::unique_ptr<CandidateOverlay>& overlay) {
        return overlay ? overlay->retained.get() : nullptr;
    }
    static const Buffer* retained_of(const std::unique_ptr<NearestLeavesOverlay>& overlay) {
        return overlay ? overlay->retained.get() : nullptr;
    }
    ~Index() { if (session) cugeo_geometry_cuda_rt_release_zones(session); owner->owned-=bytes; owner->owned_changed(); }
};
// Retains at most the two batched normalized operands of an operation. WKB
// root authority supplies states before demand/classification; normalized
// inputs pass through without allocation. Move into a cursor to retain its
// independent operands. Callers validate descriptors/spans before use.
// Retired Point windows reuse one fixed-capacity demand/conversion/output
// workspace. Holding all three admits later windows before optional work.
struct OperandWorkspace {
    uint64_t rows=0;
    std::unique_ptr<Buffer> demand,conversion;
    std::shared_ptr<Buffer> output;
    template<class Owner> static Buffer& get(Context* c,Owner& owner,uint64_t bytes) {
        if (!owner || owner->logical_bytes<bytes) {
            owner.reset();
            owner=std::make_unique<Buffer>(c,bytes);
        }
        return *owner;
    }
};
struct Operands {
    Context *context = nullptr;
    cugeo_geometry_cuda_stats *stats = nullptr;
    std::unique_ptr<Geometry> owned[2];
    unsigned used = 0;
    uint64_t source_rows[2]{};
    geometry::OperandRows row_maps[2]{};
    geometry::OperandRows mapping(const Geometry* g) const {
        for (unsigned i=0;i<used;++i)
            if (g==owned[i].get()) return row_maps[i];
        return {};
    }
    uint64_t extent(const Geometry* g) const {
        for (unsigned i=0;i<used;++i)
            if (g==owned[i].get()) return source_rows[i];
        return g->rows;
    }
    cugeo_geometry_cuda_rt_points points(const Geometry* g) const {
        auto view=g->points;
        view.rows=extent(g);
        view.operand_rows=mapping(g);
        return view;
    }
    // State-only preflight borrows immutable source rows without decoding
    // coordinates. Cursors admit their whole-handle kind beforehand.
    cugeo_geometry_cuda_rt_points states(const Geometry* g) const;
    cugeo_geometry_cuda_rt_zones zone_states(const Geometry *g) const;
    cugeo_geometry_cuda_geometry_kind kind(const Geometry *g) const;
    void admit(const Geometry *g, uint64_t count, const uint64_t *selected, uint64_t first);
    bool planar_xy(const Geometry*,uint64_t count,const uint64_t* selected,uint64_t first);
    // Replaces a window; source IDs remain in the retained views. Pending WKB
    // work retires at the next demand read before its storage is released;
    // normalized-only replacement retires explicitly. Without pending_work,
    // A pending predecessor lives until the new demand read retires it.
    // Always pass original handles.
    uint64_t window(Geometry *&a, Geometry *&b, uint64_t remaining, uint64_t first, uint64_t other_first,
                    uint64_t other_step, bool *started = nullptr, cugeo_geometry_cuda_geometry_kind required = CUGEO_GEOMETRY_CUDA_POINT,
                    const uint64_t *selected = nullptr, bool pending_work = false, OperandWorkspace* workspace = nullptr,
                    cugeo_geometry_cuda_geometry_kind other_kind = CUGEO_GEOMETRY_CUDA_POINT, uint64_t window_rows = 0);
    cugeo_geometry_cuda_rt_zones zones(const Geometry* g,cugeo_geometry_cuda_rt_zones view) const {
        view.rows=extent(g);
        view.operand_rows=mapping(g);
        return view;
    }
    cugeo_geometry_cuda_rt_zones zones(const Geometry* g) const { return zones(g,g->zones); }
    std::unique_ptr<Buffer> staging;
    void retain_staging(uint64_t outputs,uint64_t work) {
        if (!staging) return;
        Layout result;
        result.slot(outputs);
        result.slot(outputs);
        result.slot(8);
        PlacementDryRun placement(context);
        placement.place(result.bytes);
        placement.place(work);
        const auto peak=placement.peak();
        if (cached_base || peak>context->cap(peak)) staging.reset();
    }
    const uint64_t *host_left=nullptr,*host_right=nullptr;
    const uint8_t* host_valid=nullptr;
    const uint64_t *staged_left=nullptr,*staged_right=nullptr;
    const uint8_t* staged_valid=nullptr;
    uint64_t cached_base=UINT64_MAX,staging_rows=0;
    void stage(uint64_t base,uint64_t count);
    Operands() = default;
    Operands(Context *c, cugeo_geometry_cuda_stats *s) : context(c), stats(s) {}
    const Buffer *buffer(unsigned i) const {
        return owned[i] ? owned[i]->buffer.get() : nullptr;
    }
    void use(Geometry *&g, const uint8_t *selected = nullptr, cugeo_geometry_cuda_geometry_kind required = CUGEO_GEOMETRY_CUDA_POINT);
    void rows(Geometry *&g, uint64_t count, const uint64_t *rows, uint64_t first, uint64_t step,
              CUstream producer);
    void pairs(Geometry *&a, Geometry *&b, uint64_t count, const uint64_t *ar, const uint64_t *br,
               uint64_t af, uint64_t as, uint64_t bf, uint64_t bs, const uint8_t *valid, CUstream producer,
               bool host = false, bool independent = false, bool pair_diagnostic = false,
               cugeo_geometry_cuda_geometry_kind left_kind = CUGEO_GEOMETRY_CUDA_POINT, cugeo_geometry_cuda_geometry_kind right_kind = CUGEO_GEOMETRY_CUDA_POINT,
               Operands *predecessor = nullptr, OperandWorkspace* workspace = nullptr);
};
// Queues indirect metadata gathering into one caller-owned scratch byte; the
// caller's existing download/retirement keeps its batched completion boundary.
const uint8_t* operand_byte(Context*,const uint8_t*,geometry::OperandRows,uint64_t,uint8_t*,cugeo_geometry_cuda_stats*);
// The region view an operation reads: a region geometry's own, or the
// family-1 view of a Point geometry (one single-vertex ring per NONEMPTY row)
// held by `owner` while the operation reads it (region_source.cpp).
// A NONEMPTY Point with NaN or infinite X or Y has no region row: the call
// throws CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming the first such row among those the device
// mask `selected` marks nonzero, or among all rows when it is null.
struct RegionSource {
    cugeo_geometry_cuda_rt_zones zones{};
    std::unique_ptr<Buffer> owner;
};
RegionSource region_source(Context* c, Geometry* g, cugeo_geometry_cuda_stats* stats, const uint8_t* selected = nullptr);
inline bool areal_families(uint32_t mask) {
    const auto areal=CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
    // A zero mask has no family evidence; its topology is already validated.
    return (mask&~areal)==0;
}
inline void require_areal_families(uint32_t mask) {
    require(areal_families(mask),CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "point-region execution requires Polygon/MultiPolygon regions");
}
// The topology predicates and DWithin also take the Point rows of a mixed
// region-layout column (family 1: geometry::point_vertex_location and
// proximity::traversal_step); cugeo_geometry_cuda_evaluate_pairs, grouped counts and the
// KNN bound require areal rows (require_areal_families).
inline void require_point_region_families(uint32_t mask) {
    require((mask&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT))==0 || areal_families(mask&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT)),
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"point-region predicates require Point, Polygon or MultiPolygon region rows");
}
inline void point_region_path(const cugeo_geometry_cuda_prepared_view& view,bool proximity,
                              bool proximity_morton,
                              uint32_t proximity_morton_decline,
                              uint32_t* branch,uint32_t* fallback) {
    if (proximity) {
        *branch=proximity_morton
            ? CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_MORTON_RANGE
            : CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC;
        *fallback=proximity_morton ? CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE
                                   : proximity_morton_decline;
    } else if (view.point_region_y.entries) {
        *branch=CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_PART_Y_DIRECTORY;
        *fallback=CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE;
    } else if (view.edges) {
        *branch=CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_EDGE_RANGES;
        *fallback=view.point_region_y.decline_reason==cugeo_geometry_cuda::geometry::PointRegionYDirectoryCapacity ||
                  view.point_region_y.decline_reason==cugeo_geometry_cuda::geometry::PointRegionYDirectoryAllocation
            ? CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_PART_Y_DIRECTORY_DECLINED
            : CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE;
    } else {
        *branch=CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_UNPRUNED;
        *fallback=CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_EDGE_RANGES_UNAVAILABLE;
    }
}
inline void point_region_path(const cugeo_geometry_cuda_prepared_view& view,bool proximity,
                              uint32_t* branch,uint32_t* fallback) {
    point_region_path(view,proximity,false,
                      CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE,branch,fallback);
}
inline void record_index_reuse(Index* index) {
    require(increment_reuse_count(index->reuse_count),CUGEO_GEOMETRY_CUDA_CAPACITY,"prepared index reuse count overflow");
}
// Retained resource footprints are physical page unions. Each distinct
// index's prepared private arena is dedicated; its optional buffers and
// `buffers` may share a Buffer page, across indexes too. The union is taken
// over a stack array sized by the argument lists.
template <std::size_t I,std::size_t B>
inline uint64_t retained_bytes(const Index* const (&indexes)[I],
                               const Buffer* const (&buffers)[B]) {
    uint64_t bytes=0;
    std::array<const Buffer*,B+5*I> pinned{};
    auto last=std::copy(std::begin(buffers),std::end(buffers),pinned.data());
    for (auto i=std::begin(indexes);i!=std::end(indexes);++i) {
        if (!*i || std::find(std::begin(indexes),i,*i)!=i) continue;
        bytes=add(bytes,(*i)->bytes);
        *last++=(*i)->proximity_flags.get();
        *last++=(*i)->proximity_morton_buffer.get();
        *last++=Index::retained_of((*i)->packed_str_overlay);
        *last++=Index::retained_of((*i)->quadtree_overlay);
        *last++=Index::retained_of((*i)->nearest_leaves);
    }
    return add(bytes,pin_bytes(pinned.data(),last));
}
template <std::size_t I>
inline uint64_t retained_bytes(const Index* const (&indexes)[I]) {
    const Buffer* const none[]={nullptr};
    return retained_bytes(indexes,none);
}
template <std::size_t B>
inline uint64_t retained_bytes(const Index* index,const Buffer* const (&buffers)[B]) {
    const Index* const indexes[]={index};
    return retained_bytes(indexes,buffers);
}
inline uint64_t Index::retained_bytes() const { return cuda_cpp::retained_bytes({this}); }
// The descriptor charge of each distinct shared page under the index's
// optional buffers.
inline uint64_t retained_host_bytes(const Index* index) {
    const Buffer* const buffers[]={index->proximity_flags.get(),
                                   index->proximity_morton_buffer.get(),
                                   Index::retained_of(index->packed_str_overlay),
                                   Index::retained_of(index->quadtree_overlay),
                                   Index::retained_of(index->nearest_leaves)};
    uint64_t pages=0;
    for (auto i=std::begin(buffers);i!=std::end(buffers);++i)
        pages+=*i && (*i)->page &&
               std::none_of(std::begin(buffers),i,[&](const Buffer* b) { return b && b->page==(*i)->page; });
    return pages*sizeof(LivePage);
}
struct Result {
    Context* owner;
    std::unique_ptr<Buffer> buffer;
    uint32_t kind=0;
    uint64_t capacity=0,length=0,host_bytes=0;
    uint64_t accumulator_count=0;
    void* values=nullptr;
    uint8_t* validity=nullptr;
    uint8_t* validity_bitmap=nullptr;
    int64_t* counts=nullptr;
    uint64_t* right_rows=nullptr;
    uint64_t* region_rows=nullptr;
    uint64_t* valid_counts=nullptr;
    double* area1=nullptr;
    double* area2=nullptr;
    double* overlap=nullptr;
    double* distance=nullptr;
    uint8_t* area1_validity=nullptr;
    uint8_t* area2_validity=nullptr;
    uint8_t* overlap_validity=nullptr;
    uint64_t* device_count=nullptr;
    bool all_valid=false;
    // Per-Point classification (CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS).
    // The multi-match expansion is sized only after the first pass, so it
    // owns a second buffer.
    std::unique_ptr<Buffer> secondary;
    uint64_t first_point=0,region_count=0;
    uint32_t* match_counts=nullptr;
    uint64_t* first_regions=nullptr;
    uint64_t multi_point_count=0,multi_match_count=0;
    uint64_t* multi_points=nullptr;
    uint64_t* multi_offsets=nullptr;
    uint64_t* multi_regions=nullptr;
    // A stream-ordered geometry export's scratch, read by its pending work.
    std::unique_ptr<Buffer> scratch;
    Completion completion;
    explicit Result(Context* c):owner(c) {}
};

cugeo_geometry_cuda_status evaluate_selected_relate_device(void*,void*,void*,const cugeo_geometry_cuda_relate_request*,const cugeo_geometry_cuda_cuda_region_pair_selection_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
std::unique_ptr<Result> make_result(Context*,uint32_t,uint64_t);
cugeo_geometry_cuda_rt_identity identity(const cugeo_geometry_cuda_geometry_identity&);
void assurance(const cugeo_geometry_cuda_geometry_identity&);
void statistics(Context*,const cugeo_geometry_cuda_rt_query_stats&,uint64_t,cugeo_geometry_cuda_stats*,bool preparing=false);
void stream_owner(Context*,CUstream);
void metadata(const cugeo_geometry_cuda_geometry_desc&);
void device_span(Context*,const void*,uint64_t);
// A device byte span; null with zero bytes when absent.
struct DeviceRange { const void* pointer; uint64_t bytes; };
// Refuses with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR an output span that shares a byte with any
// input span, for outputs documented not to overlap their inputs. An empty
// span shares no byte.
void disjoint_output(const DeviceRange& output,std::initializer_list<DeviceRange> inputs,const char* message);
void assurance(const cugeo_geometry_cuda_geometry_identity&);
cugeo_geometry_cuda_status geometry_decode_wkb(void*,const cugeo_geometry_cuda_cuda_wkb_column_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_wkb_states(void*,const cugeo_geometry_cuda_cuda_wkb_column_desc*,const cugeo_geometry_cuda_cuda_wkb_states_desc*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
namespace wkb {
// Shared by the WKB decoder and the WKB row state scan (cuda_cpp.cpp).
uint32_t validate_column(Context*,const cugeo_geometry_cuda_cuda_wkb_column_desc*,bool decoding);
// Refuses an output that overlaps the column's payload, offsets or validity.
void disjoint_from_column(const cugeo_geometry_cuda_cuda_wkb_column_desc*,const DeviceRange& output,const char* message);
void report_facts(cugeo_geometry_cuda_cuda_wkb_decode_report*,const cugeo_geometry_cuda_cpp_wkb_status&,uint32_t family_mask);
[[noreturn]] void reject(const cugeo_geometry_cuda_cpp_wkb_failures&);
// The row failures CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED admits (malformed records), as
// bit (status - CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE).
uint32_t malformed_statuses();
// The diagnostic of a call that fails on `failures`.
std::string message(const cugeo_geometry_cuda_cpp_wkb_failures&);
}
cugeo_geometry_cuda_status geometry_import_arrow(void*,const cugeo_geometry_cuda_cuda_geoarrow_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_decode_shapefile(void*,const cugeo_geometry_cuda_cuda_shapefile_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_export_arrow(void*,void*,const cugeo_geometry_cuda_cuda_geometry_export_desc*,void**,cugeo_geometry_cuda_provider_geometry_export*,cugeo_geometry_cuda_geometry_export_info*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status stream_failure_status(uint64_t,cugeo_geometry_cuda_diagnostic*) noexcept;
// Raises the failure a GeoArrow import's failure slot holds (nonzero, a code
// of io/geoarrow_import.h).
[[noreturn]] void raise_geoarrow_failure(uint64_t slot);
cugeo_geometry_cuda_status geometry_decode_wkb_host(void*,const cugeo_geometry_cuda_wkb_host_column_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_decode_flatgeobuf(void*,const cugeo_geometry_cuda_cuda_flatgeobuf_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
void build_proximity_flags(Context*,Index*,void*,cugeo_geometry_cuda_stats*,const Buffer*,
                           const Buffer* = nullptr,
                           const Buffer* = nullptr,
                           uint64_t* = nullptr);
// The point DWithin Morton-range overlay of `index` as
// select_point_dwithin_range (index/selection.h) decides it for a radius
// below FLT_MAX when `finite_radius`: built and published on the index, or
// its decline recorded there.
void select_proximity_morton(Context*,Index*,bool finite_radius,void*,cugeo_geometry_cuda_stats*,const Buffer*,
                             const Buffer* = nullptr,
                             const Buffer* = nullptr,
                             uint64_t* = nullptr);
cugeo_geometry_cuda_status evaluate_point_region(void*,void*,void*,const cugeo_geometry_cuda_point_region_request*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status evaluate_pairing(void*,void*,void*,const cugeo_geometry_cuda_pairing_request*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status evaluate_selected_region_pairs_device(void*,void*,void*,cugeo_geometry_cuda_operation,const cugeo_geometry_cuda_cuda_region_pair_selection_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status evaluate_pairing_device(void*,void*,void*,const cugeo_geometry_cuda_cuda_pairing_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status evaluate_region_pairs_device(void*,void*,void*,const cugeo_geometry_cuda_cuda_region_pairs_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status evaluate_dwithin_pairs(void*,void*,void*,const cugeo_geometry_cuda_dwithin_pairs_request*,void*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status index_info(void*,void*,cugeo_geometry_cuda_index_info*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status grouped_counts(void*,void*,void*,void*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status execute_prepared(void*,void*,void*,const cugeo_geometry_cuda_prepared_request*,void*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status reduce_prepared_point_regions(void*,void*,void*,const cugeo_geometry_cuda_cuda_point_region_reduction_desc*,void*,void**,cugeo_geometry_cuda_point_region_reduction_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status result_copy_point_region_reductions(void*,void*,uint64_t*,int64_t*,uint64_t*,uint8_t*,uint64_t,uint64_t,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status result_borrow_point_region_reductions(void*,void*,CUstream,cugeo_geometry_cuda_cuda_point_region_reduction_result_view*,void**,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status cursor_create(void*,void*,void*,const cugeo_geometry_cuda_prepared_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
void cursor_destroy(void*,void*) noexcept;
void cursor_point_order(void*,void*,uint64_t* pages,uint64_t* declines) noexcept;
cugeo_geometry_cuda_status geometry_fill(void*,const cugeo_geometry_cuda_cuda_geometry_desc*,cugeo_geometry_cuda_geometry_fill_fn,void*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status point_grid_prepare(void*,void*,const cugeo_geometry_cuda_point_grid_request*,void**,cugeo_geometry_cuda_point_grid_info*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
void point_grid_destroy(void*,void*) noexcept;
cugeo_geometry_cuda_status point_dwithin_join_cursor_create(void*,void*,void*,const cugeo_geometry_cuda_point_dwithin_join_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
void point_dwithin_join_cursor_destroy(void*,void*) noexcept;
cugeo_geometry_cuda_status point_dwithin_join_cursor_next(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_point_dwithin_join_cursor_info*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status cursor_next(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status filter_literal_region_intersects(void*,void*,void*,const cugeo_geometry_cuda_literal_region_intersects_request*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status count_scalar_region_points(void*,void*,void*,const cugeo_geometry_cuda_scalar_region_point_count_request*,uint64_t*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status evaluate_scalar_region_points(void*,void*,void*,const cugeo_geometry_cuda_scalar_region_point_count_request*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status classify_prepared_point_regions(void*,void*,void*,const cugeo_geometry_cuda_cuda_point_region_classification_desc*,void*,void**,cugeo_geometry_cuda_point_region_reduction_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status result_borrow_point_region_classifications(void*,void*,CUstream,cugeo_geometry_cuda_cuda_point_region_classification_result_view*,void**,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status index_prepare_selected(void*,void*,void*,const cugeo_geometry_cuda_group_keys*,void**,cugeo_geometry_cuda_selected_index_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status point_metric_cursor_create(void*,void*,void*,const cugeo_geometry_cuda_point_metric_filter_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_point_metric_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
void point_metric_cursor_destroy(void*,void*) noexcept;
cugeo_geometry_cuda_status point_metric_cursor_next(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_point_metric_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status gather_point_coordinates_device(void*,void*,const cugeo_geometry_cuda_cuda_row_selection_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_decode_wkt(void*,const cugeo_geometry_cuda_cuda_wkt_column_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status decimal_parse_binary64(void*,const cugeo_geometry_cuda_cuda_decimal_column_desc*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status csv_structure(void*,const cugeo_geometry_cuda_cuda_csv_structure_desc*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_decode_geojson(void*,const cugeo_geometry_cuda_cuda_geojson_column_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geojson_frame(void*,const cugeo_geometry_cuda_cuda_geojson_frame_desc*,cugeo_geometry_cuda_geojson_frame_report*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_rt_identity identity(const cugeo_geometry_cuda_geometry_identity&);
void assurance(const cugeo_geometry_cuda_geometry_identity&);
cugeo_geometry_cuda_status region_selection_create_device(void*,void*,const cugeo_geometry_cuda_cuda_row_selection_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_gather_device(void*,void* const*,uint32_t,const cugeo_geometry_cuda_cuda_geometry_gather_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_measure_device(void*,void*,const cugeo_geometry_cuda_cuda_geometry_measure_desc*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_derive_device(void*,void*,const cugeo_geometry_cuda_cuda_geometry_derive_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_relabel_device(void*,void*,const cugeo_geometry_cuda_cuda_geometry_relabel_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_to_geography_device(void*,void*,const cugeo_geometry_cuda_cuda_geometry_relabel_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status measure_distance_pairs_device(void*,void*,void*,const cugeo_geometry_cuda_cuda_distance_pairs_desc*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_overlay_device(void*,void*,void*,const cugeo_geometry_cuda_cuda_geometry_overlay_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_make_valid_device(void*,void*,const cugeo_geometry_cuda_cuda_geometry_make_valid_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_collection_extract_device(void*,void*,const cugeo_geometry_cuda_cuda_geometry_collection_extract_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_union_groups_device(void*,void*,const cugeo_geometry_cuda_cuda_geometry_union_groups_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_collect_groups_device(void*,void*,const cugeo_geometry_cuda_cuda_geometry_collect_groups_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status point_pair_metric_cursor_create(void*,void*,void*,const cugeo_geometry_cuda_point_pair_metric_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_point_pair_metric_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
void point_pair_metric_cursor_destroy(void*,void*) noexcept;
cugeo_geometry_cuda_status point_pair_metric_cursor_next(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_point_pair_metric_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status region_pair_cursor_create(void*,void*,void*,const cugeo_geometry_cuda_region_pair_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_region_pair_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
void region_pair_cursor_destroy(void*,void*) noexcept;
cugeo_geometry_cuda_status region_pair_cursor_next(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_region_pair_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status measure_region_pair_areas_device(void*,void*,void*,const cugeo_geometry_cuda_cuda_region_pair_selection_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status result_copy_region_pair_areas(void*,void*,uint64_t*,uint64_t*,double*,double*,double*,uint8_t*,uint8_t*,uint8_t*,uint64_t,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status result_borrow_region_pair_areas(void*,void*,CUstream,cugeo_geometry_cuda_cuda_region_pair_area_result_view*,void**,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status grouped_point_hull_areas_device(void*,void*,const cugeo_geometry_cuda_cuda_grouped_point_rows_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status grouped_point_hull_vertices_device(void*,void*,const cugeo_geometry_cuda_cuda_grouped_point_rows_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status point_region_nearest_cursor_create(void*,void*,void*,const cugeo_geometry_cuda_point_region_nearest_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_point_region_nearest_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status point_region_nearest_cursor_create_selected_device(void*,void*,void*,const cugeo_geometry_cuda_point_region_nearest_request*,const cugeo_geometry_cuda_cuda_row_selection_desc*,void*,void**,uint32_t*,cugeo_geometry_cuda_point_region_nearest_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
void point_region_nearest_cursor_destroy(void*,void*) noexcept;
cugeo_geometry_cuda_status point_region_nearest_cursor_next(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_point_region_nearest_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status result_copy_point_region_nearest_pairs(void*,void*,uint64_t*,uint64_t*,double*,uint64_t,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status result_borrow_point_region_nearest_pairs(void*,void*,CUstream,cugeo_geometry_cuda_cuda_point_region_nearest_result_view*,void**,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status point_region_knn_bound_cursor_create(void*,void*,void*,const cugeo_geometry_cuda_point_region_knn_bound_request*,const cugeo_geometry_cuda_cuda_row_selection_desc*,void*,void**,uint32_t*,cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
void point_region_knn_bound_cursor_destroy(void*,void*) noexcept;
cugeo_geometry_cuda_status point_region_knn_bound_cursor_next(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status result_copy_point_region_knn_bound(void*,void*,uint64_t*,double*,uint64_t,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status result_borrow_point_region_knn_bound(void*,void*,CUstream,cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view*,void**,cugeo_geometry_cuda_diagnostic*) noexcept;

cugeo_geometry_cuda_status geometry_decode_filegdb(void*,const cugeo_geometry_cuda_cuda_filegdb_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
}

namespace cugeo_geometry_cuda::cuda_cpp {
cugeo_geometry_cuda_status geometry_make_line_device(void*,void*,void*,const cugeo_geometry_cuda_cuda_geometry_make_line_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
cugeo_geometry_cuda_status geometry_construct_device(void*,const cugeo_geometry_cuda_cuda_geometry_construct_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) noexcept;
}

#include "srid_labels.hpp"
