// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"
#include "candidate_strategy.hpp"
#include "fragment_internal.hpp"
#include "runtime/query_internal.h"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>
#include <cstdlib>
#include <type_traits>
using namespace cugeo_geometry_cuda::cuda_cpp;
using cugeo::geometry::cuda::test_support::next_symbol;
using cugeo::geometry::cuda::test_support::seam_symbol;
using cugeo::geometry::cuda::test_support::StreamGate;
// The throwing host-new override is compiled as C++, not CUDA device code.
extern std::atomic<bool> allocation_fail_descriptor;
extern std::atomic<bool> allocation_fail_runtime_buffer;
namespace {
unsigned checks=0;
void ensure(bool v,const char* message) {++checks;if(!v)throw std::runtime_error(message);}
void runtime_check(cudaError_t s) {if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
constexpr const char* allocation_faults="LD_PRELOAD libcugeo_geometry_cuda_allocation_faults";
// The driver figures these cases inject are a context's room only where the
// device reads as discrete: an integrated device's room also counts
// /proc/meminfo (device_free_memory_sources.cpp covers that reading).
CUresult discrete(int* value) {*value=0;return CUDA_SUCCESS;}
const cugeo_geometry_cuda::runtime::FreeMemorySources& discrete_sources() {
    static const auto& real=cugeo_geometry_cuda::runtime::real_free_memory_sources();
    static const cugeo_geometry_cuda::runtime::FreeMemorySources sources{real.mem_get_info,discrete,real.host_meminfo};
    return sources;
}
std::unique_ptr<Context> context() {
    auto c=std::make_unique<Context>();c->free_memory_sources=&discrete_sources();
    c->options.device_ordinal=0;c->options.owned_device_bytes=256ull<<20;
    c->options.host_output_bytes=16ull<<20;
    driver(cuDevicePrimaryCtxRetain(&c->context,0));c->retained=true;
    Scope scope(c.get());uint64_t identity=0;
    check(cugeo_geometry_cuda_rt_runtime_identity(&identity,&c->granularity));
    check(cugeo_geometry_cuda_rt_runtime_stream_create(&c->stream));return c;
}
template<class F> void failure(F f,int status,const char* message=nullptr) {
    bool caught=false;try{f();}catch(const Failure& e){caught=true;ensure(e.status==status,"wrong failure status");if(message)ensure(e.message==message,"wrong failure text");}
    ensure(caught,"expected failure not thrown");
}
uint64_t extent(uint64_t size){return align(size,256);}
void runtime_allocations(uint64_t granularity) {
    cugeo_geometry_cuda_rt_runtime_buffer* raw=nullptr;void* address=nullptr;cugeo_geometry_cuda_rt_query_stats stats{};
    ensure(cugeo_geometry_cuda_rt_runtime_allocate(0,granularity,&raw,&address,&stats)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "zero runtime allocation must refuse");
    ensure(cugeo_geometry_cuda_rt_runtime_allocate(1,granularity,nullptr,&address,&stats)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "missing runtime buffer output must refuse");
    ensure(cugeo_geometry_cuda_rt_runtime_allocate(1,granularity,&raw,nullptr,&stats)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "missing runtime address output must refuse");
    ensure(cugeo_geometry_cuda_rt_runtime_allocate(1,granularity,&raw,&address,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "missing runtime allocation receipt must refuse");
    cudaStream_t stream=nullptr;runtime_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(uint64_t bytes:{uint64_t(1),uint64_t(255),uint64_t(256),uint64_t(257),granularity,granularity+1}) {
        const uint64_t physical=(bytes/granularity+(bytes%granularity!=0))*granularity;
        ensure(cugeo_geometry_cuda_rt_runtime_allocate(bytes,physical-1,&raw,&address,&stats)==CUGEO_GEOMETRY_CUDA_CAPACITY && !raw && !address,
               "runtime reservation must reject a cap below its physical size");
        check(cugeo_geometry_cuda_rt_runtime_allocate(bytes,physical,&raw,&address,&stats));
        std::unique_ptr<cugeo_geometry_cuda_rt_runtime_buffer,decltype(&cugeo_geometry_cuda_rt_runtime_free)> owner(raw,cugeo_geometry_cuda_rt_runtime_free);
        ensure(address && stats.retained_bytes==physical && stats.planned_peak-stats.runtime_baseline==physical,
               "same-cap runtime retry must retain exactly its independently rounded size");
        std::vector<uint8_t> expected(bytes),actual(bytes,0);
        for(uint64_t i=0;i<bytes;++i)expected[i]=uint8_t((i*17+bytes)%251);
        runtime_check(cudaMemcpyAsync(address,expected.data(),bytes,cudaMemcpyHostToDevice,stream));
        runtime_check(cudaMemcpyAsync(actual.data(),address,bytes,cudaMemcpyDeviceToHost,stream));
        runtime_check(cudaStreamSynchronize(stream));
        ensure(actual==expected,"runtime reservation must preserve every caller-written byte");
    }
    runtime_check(cudaStreamDestroy(stream));
}
// The private runtime on an integrated device whose driver reports 2g free
// of 1000g while /proc/meminfo reports 40g available: an arena's room is the
// allocatable 40g (query_internal.h), and runtime_baseline the driver's 998g.
uint64_t integrated_granularity=0;
CUresult integrated_mem_get_info(size_t* free_bytes,size_t* total_bytes) {
    *free_bytes=2*integrated_granularity;*total_bytes=1000*integrated_granularity;return CUDA_SUCCESS;
}
CUresult integrated(int* value) {*value=1;return CUDA_SUCCESS;}
std::optional<cugeo_geometry_cuda::runtime::HostMeminfo> integrated_meminfo() {
    return cugeo_geometry_cuda::runtime::HostMeminfo{1000*integrated_granularity,40*integrated_granularity,0,std::nullopt};
}
void integrated_runtime_room(uint64_t g) {
    static const cugeo_geometry_cuda::runtime::FreeMemorySources sources{integrated_mem_get_info,integrated,integrated_meminfo};
    struct Inject {
        Inject() {cugeo_geometry_cuda::runtime::free_memory_sources=&sources;}
        ~Inject() {cugeo_geometry_cuda::runtime::free_memory_sources=&cugeo_geometry_cuda::runtime::real_free_memory_sources();}
    } inject;
    integrated_granularity=g;
    ensure(cugeo_geometry_cuda::runtime::runtime_free_bytes()==40*g,"integrated runtime room is the allocatable figure");
    cugeo_geometry_cuda_rt_query_stats stats{};
    ensure(cugeo_geometry_cuda::runtime::allocation_room(100*g,stats)==40*g && stats.runtime_baseline==998*g &&
           stats.observed_peak==998*g,"integrated allocation room: allocatable under the cap, driver residency");
    stats={};ensure(cugeo_geometry_cuda::runtime::allocation_room(30*g,stats)==30*g,"integrated allocation room: the cap below it");
    cugeo_geometry_cuda_rt_runtime_buffer* buffer=nullptr;void* address=nullptr;stats={};
    check(cugeo_geometry_cuda_rt_runtime_allocate(4*g,100*g,&buffer,&address,&stats));
    ensure(stats.retained_bytes==4*g && stats.runtime_baseline==998*g,
           "an arena above the driver's free figure fits the integrated room");
    cugeo_geometry_cuda_rt_runtime_free(buffer);
}
void fill(Context* c,Buffer& b,uint64_t n,uint8_t value) {
    std::vector<uint8_t> host(n,value); upload(c,b.address,host.data(),n);synchronize(c);
}
void verify(Context* c,Buffer& b,uint64_t n,uint8_t value) {
    std::vector<uint8_t> host(n,0);download(c,host.data(),b.address,n);synchronize(c);
    for(auto x:host)ensure(x==value,"whole-slice canary mismatch");
}
void disjoint(const Buffer& a,uint64_t an,const Buffer& b,uint64_t bn) {
    const auto aa=reinterpret_cast<uintptr_t>(a.address),bb=reinterpret_cast<uintptr_t>(b.address);
    ensure(aa%256==0 && bb%256==0,"unaligned slice");
    ensure(aa+an<=bb || bb+bn<=aa,"overlapping live slices");
}
__global__ void copy_kernel(const uint8_t* a,uint8_t* b,unsigned n) {
    for(unsigned i=threadIdx.x;i<n;i+=blockDim.x)b[i]=a[i];
}
// Device free-memory queries through the driver (provider) or the runtime
// (private runtime). This executable compiles both, so its definitions take
// every such call and forward it.
std::atomic<uint64_t> memory_query_count{0};
uint64_t memory_query_total() {return memory_query_count.load();}
// The next `understated_queries` driver queries report no free memory, as a
// sample taken before another owner released memory would; query_hook, if
// set, runs after each driver query (a fixture re-arms a fault there).
std::atomic<int> understated_queries{0};
void (*query_hook)()=nullptr;
struct CapacitySample {
    bool active=false;
    CUresult pool_status=CUDA_SUCCESS,trim_status=CUDA_SUCCESS;
    uint64_t reserved=0,used=0,free=0,total=0,trimmed_to=0;
    unsigned trims=0;
} capacity_sample;
}
extern "C" CUresult cuMemGetInfo_v2(size_t* free_bytes,size_t* total) {
    if(capacity_sample.active) {
        ++memory_query_count;*free_bytes=capacity_sample.free;*total=capacity_sample.total;
        return CUDA_SUCCESS;
    }
    static auto real=next_symbol<CUresult(*)(size_t*,size_t*)>("cuMemGetInfo_v2");
    ++memory_query_count;const auto status=real(free_bytes,total);
    if (status==CUDA_SUCCESS && understated_queries.load()>0 && understated_queries.fetch_sub(1)>0) *free_bytes=0;
    if (query_hook) query_hook();
    return status;
}
extern "C" cudaError_t cudaMemGetInfo(size_t* free_bytes,size_t* total) {
    if(capacity_sample.active) {
        ++memory_query_count;*free_bytes=capacity_sample.free;*total=capacity_sample.total;
        return cudaSuccess;
    }
    static auto real=next_symbol<cudaError_t(*)(size_t*,size_t*)>("cudaMemGetInfo");
    ++memory_query_count;return real(free_bytes,total);
}
extern "C" CUresult cuMemPoolGetAttribute(CUmemoryPool pool,CUmemPool_attribute attribute,void* value) {
    if(capacity_sample.active) {
        if(capacity_sample.pool_status!=CUDA_SUCCESS)return capacity_sample.pool_status;
        if(attribute==CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)*static_cast<cuuint64_t*>(value)=capacity_sample.reserved;
        else if(attribute==CU_MEMPOOL_ATTR_USED_MEM_CURRENT)*static_cast<cuuint64_t*>(value)=capacity_sample.used;
        else return CUDA_ERROR_INVALID_VALUE;
        return CUDA_SUCCESS;
    }
    static auto real=next_symbol<CUresult(*)(CUmemoryPool,CUmemPool_attribute,void*)>("cuMemPoolGetAttribute");
    return real(pool,attribute,value);
}
extern "C" CUresult cuMemPoolTrimTo(CUmemoryPool pool,size_t bytes) {
    if(capacity_sample.active) {
        ++capacity_sample.trims;capacity_sample.trimmed_to=bytes;
        return capacity_sample.trim_status;
    }
    static auto real=next_symbol<CUresult(*)(CUmemoryPool,size_t)>("cuMemPoolTrimTo");
    return real(pool,bytes);
}
namespace {
// Pool/free-memory reports and faults are driver boundaries. The integer
// expectations come from the supplied capacities, not a provider sample.
void capacity_queries() {
    struct Reset {
        ~Reset(){capacity_sample={};}
    } reset;
    capacity_sample.active=true;capacity_sample.pool_status=CUDA_ERROR_INVALID_VALUE;
    Context c;c.free_memory_sources=&discrete_sources();c.options.device_memory_pool=reinterpret_cast<void*>(uintptr_t(1));
    for(uint64_t room:{uint64_t(0),uint64_t(1),uint64_t(100),UINT64_MAX}) {
        ensure(c.device_cap(room,room)==room,"device free at the budget admits without reserve");
        ensure(c.device_cap(room,UINT64_MAX)==room,"device free above the budget admits without reserve");
    }
    failure([&]{c.device_cap(100,99);},CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
    capacity_sample.pool_status=CUDA_SUCCESS;capacity_sample.reserved=80;capacity_sample.used=20;
    ensure(c.device_cap(100,10)==70,"constrained admission includes only unused pool bytes");
    ensure(c.device_cap(100,50)==100,"pool reserve cannot exceed the owned budget");
    capacity_sample.reserved=10;capacity_sample.used=20;
    ensure(c.device_cap(100,50)==50,"a nonpositive pool reserve lends nothing");
    capacity_sample.reserved=UINT64_MAX;capacity_sample.used=0;
    ensure(c.device_cap(UINT64_MAX,1)==UINT64_MAX,"free plus reserve saturates without overflow");

    uint64_t lent=25;
    c.allocator=new sx::DeviceAllocator;c.allocator->user_data=&lent;
    c.allocator->available=[](void* state){return *static_cast<uint64_t*>(state);};
    capacity_sample.reserved=30;capacity_sample.used=10;
    ensure(c.device_cap(100,10)==55,"constrained admission includes the allocator's reusable capacity");
    lent=UINT64_MAX;
    ensure(c.device_cap(UINT64_MAX,1)==UINT64_MAX,"pool plus allocator reserve saturates without overflow");
    lent=25;
    c.options.owned_device_bytes=100;c.owned=4;
    c.options.owned_device_limit=[](void*,uint64_t){return uint64_t(20);};
    ensure(c.budget_room()==16 && c.device_cap(c.budget_room(),100)==16,
           "sufficient device free preserves the shared owned quota");
    c.options.owned_device_limit=nullptr;c.owned=0;

    c.options.device_memory_pool=nullptr;capacity_sample.free=0;
    c.allocator->available=[](void*)->uint64_t{throw Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"capacity report failed");};
    c.forget_residency();bool allocated=false;
    const auto known_queries=memory_query_total();
    Buffer::admit(&c,c.budget_room(),16,[&](uint64_t cap){
        ensure(cap==100,"a known allocator request is bounded by the owned room");allocated=true;
    });
    ensure(allocated && memory_query_total()==known_queries,
           "known allocator admission needs neither a free sample nor an optional availability report");
    allocated=false;
    Buffer::admit(&c,c.budget_room(),100,[&](uint64_t cap){
        ensure(cap==100,"exact owned room reaches the allocator unchanged");allocated=true;
    });
    ensure(allocated && memory_query_total()==known_queries,
           "a known allocator request at the exact owned quota succeeds without sampling");
    allocated=false;
    failure([&]{Buffer::admit(&c,c.budget_room(),101,[&](uint64_t){allocated=true;});},CUGEO_GEOMETRY_CUDA_CAPACITY);
    ensure(!allocated && !c.owned && !c.host_reserved,
           "owned quota refusal precedes the allocator without changing charges");
    {
        cugeo_geometry_cuda_stats stats{};stats.runtime_baseline=UINT64_MAX-32;AllocationPlan plan(&c,&stats);
        failure([&]{Buffer::admit(&c,c.budget_room(),33,[&](uint64_t){allocated=true;});},CUGEO_GEOMETRY_CUDA_CAPACITY);
        ensure(!allocated && !c.owned && stats.planned_peak==stats.runtime_baseline,
               "an unrepresentable reservation plan refuses before allocation and preserves the plan");
    }
    for(auto status:{CUGEO_GEOMETRY_CUDA_CAPACITY,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR}) {
        unsigned attempted=0;
        failure([&]{Buffer::admit(&c,c.budget_room(),16,[&](uint64_t){
            ++attempted;throw Failure(status,"allocator failure");
        });},status,"allocator failure");
        ensure(attempted==1 && !c.owned && !c.host_reserved && memory_query_total()==known_queries,
               "an allocator failure keeps its status and is not resampled or retried");
    }
    c.options.device_memory_pool=reinterpret_cast<void*>(uintptr_t(1));
    capacity_sample.pool_status=CUDA_ERROR_INVALID_VALUE;
    c.free_sample=100;c.sampled_epoch=c.residency_epoch;
    const auto sufficient_queries=memory_query_total();
    ensure(c.execution().memory_cap==100 && memory_query_total()==sufficient_queries,
           "a sufficient allocator sizing sample needs no optional reserve report or refresh");
    c.allocator->drop();c.allocator=nullptr;
    capacity_sample.pool_status=CUDA_SUCCESS;capacity_sample.reserved=80;capacity_sample.used=0;
    capacity_sample.free=5;capacity_sample.total=1000;
    c.free_sample=100;c.sampled_epoch=c.residency_epoch;
    const auto stale_sufficient_queries=memory_query_total();
    ensure(c.execution().memory_cap==85 && memory_query_total()==stale_sufficient_queries+1,
           "declared-pool VMM sizing refreshes a sufficient sample after foreign memory consumption");
    ensure(capacity_sample.trims!=0 && capacity_sample.trimmed_to==0,
           "fresh low free memory plus reserve admits sizing and trims before private allocation");
    capacity_sample.pool_status=CUDA_SUCCESS;capacity_sample.reserved=80;capacity_sample.used=20;
    capacity_sample.free=20;capacity_sample.total=1000;
    c.free_sample=10;c.sampled_epoch=c.residency_epoch;
    const auto constrained_queries=memory_query_total();
    ensure(c.execution().memory_cap==80 && memory_query_total()==constrained_queries+1,
           "a constrained reused sample refreshes before private sizing");
    ensure(capacity_sample.trims!=0 && capacity_sample.trimmed_to==20,
           "private sizing returns the reserve its free sample needs");
    capacity_sample.free=40;c.free_sample=99;c.sampled_epoch=c.residency_epoch;
    const auto reserve_queries=memory_query_total();
    ensure(c.execution().memory_cap==100 && memory_query_total()==reserve_queries+1,
           "a cap admitted by reserve still refreshes before private sizing");
    ensure(capacity_sample.trimmed_to==20,"reserve-backed sizing retains the required trim");
    c.free_sample=10;c.sampled_epoch=c.residency_epoch;
    capacity_sample.trim_status=CUDA_ERROR_INVALID_VALUE;
    failure([&]{c.execution();},CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
    capacity_sample.trim_status=CUDA_SUCCESS;capacity_sample.pool_status=CUDA_ERROR_INVALID_VALUE;
    c.free_sample=10;c.sampled_epoch=c.residency_epoch;
    failure([&]{c.execution();},CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
    c.options.device_memory_pool=nullptr;c.forget_residency();
    ensure(c.residency()==960,"explicit residency reporting takes a fresh device sample");
}
// When the provider and the private runtime query free device memory: the
// call's entry sample also bounds its first new allocation, a Buffer's runtime
// reservation samples nothing, any residency change through the context forces
// the next sample, and a private operation samples at admission and after its
// reservations. queries() counts driver and runtime queries.
void memory_queries(Context* c,uint64_t(*queries)()) {
    const uint64_t g=c->granularity;
    {
        Scope call(c);const auto before=queries();
        c->residency();ensure(queries()==before+1,"entry residency sample");
        Buffer dedicated(c,g);ensure(queries()==before+1,"first allocation reuses the unchanged entry sample");
        c->observed_residency();ensure(queries()==before+2,"a commitment forces a new sample");
        Buffer page(c,1);ensure(queries()==before+2,"allocation reuses the post-commitment sample");
        Buffer slot(c,1);c->cap(0);ensure(queries()==before+3,"slot reuse samples nothing; cap after a commitment samples");
        c->execution();ensure(queries()==before+3,"execution reuses an unchanged sample");
        c->observed_residency();ensure(queries()==before+4,"private runtime work forces a new sample");
    }
    {
        Scope call(c);const auto before=queries();c->cap(0);
        ensure(queries()==before+1,"every provider call starts without a sample");
    }
    cugeo_geometry_cuda_rt_query_stats stats{};cugeo_geometry_cuda_rt_runtime_buffer* buffer=nullptr;void* address=nullptr;
    auto before=queries();
    check(cugeo_geometry_cuda_rt_runtime_allocate(1,g,&buffer,&address,&stats));cugeo_geometry_cuda_rt_runtime_free(buffer);
    ensure(queries()==before+2 && stats.runtime_baseline && stats.observed_peak>=stats.runtime_baseline &&
           stats.planned_peak==stats.runtime_baseline+g,"private allocation samples at entry and after");
    before=queries();
    {
        Buffer::Presampled outer;
        {Buffer::Presampled inner;}
        stats={};check(cugeo_geometry_cuda_rt_runtime_allocate(1,g,&buffer,&address,&stats));cugeo_geometry_cuda_rt_runtime_free(buffer);
    }
    ensure(queries()==before && !stats.runtime_baseline && !stats.observed_peak && stats.planned_peak==g &&
           stats.retained_bytes==g,"presampled allocation takes no sample and reports no telemetry");
    failure([&]{Buffer::Presampled presampled;check(cugeo_geometry_cuda_rt_runtime_allocate(1,g-1,&buffer,&address,&stats));},2);
    stats={};check(cugeo_geometry_cuda_rt_runtime_allocate(1,g,&buffer,&address,&stats));cugeo_geometry_cuda_rt_runtime_free(buffer);
    ensure(queries()==before+2 && stats.runtime_baseline,"presampled binding restored after its scope");
    // One polygon and two points: preparation and execution each sample once
    // at admission and once after their reservations.
    std::vector<double> xy={-1,-1,0,0,1,-1,0,0,1,1,0,0,-1,1,0,0,-1,-1,0,0},pxy={0,0,0,0,5,5,0,0};
    std::vector<uint64_t> row_parts={0,1},part_rings={0,1},ring_coordinates={0,5};
    uint8_t state=2,family=3,dimension=0,key_valid=1;int64_t key=7;
    std::vector<uint8_t> point_states={2,2},point_dimensions={0,0};
    const cugeo_geometry_cuda_rt_identity identity{11,17,11,17,1,4326};
    const cugeo_geometry_cuda_rt_zones zones{xy.data(),row_parts.data(),part_rings.data(),ring_coordinates.data(),&state,&family,&dimension,
                         &key,&key_valid,1,1,1,5,identity};
    const cugeo_geometry_cuda_rt_points points{pxy.data(),point_states.data(),point_dimensions.data(),2,identity};
    const cugeo_geometry_cuda_rt_options options{64ull<<20,1024,4096};cugeo_geometry_cuda_rt_query_session* session=nullptr;
    before=queries();stats={};check(cugeo_geometry_cuda_rt_prepare_zones(&zones,&options,&session,&stats));
    ensure(queries()==before+2 && stats.runtime_baseline && stats.observed_peak>=stats.runtime_baseline,
           "preparation samples at admission and after its reservations");
    int64_t ids[2]{},counts[2]{};uint8_t valid[2]{};
    before=queries();stats={};check(cugeo_geometry_cuda_rt_execute_counts(session,&points,&identity,&options,ids,valid,counts,2,&stats));
    cugeo_geometry_cuda_rt_release_zones(session);
    ensure(queries()==before+2 && stats.output_count==1 && ids[0]==7 && valid[0]==1 && counts[0]==1,
           "execution samples at admission and after its reservations");
}
// A free-memory sample reused from earlier in a provider call may be stale.
// A refusal or a VMM exhaustion that rests on it is retaken once on a fresh
// sample; real exhaustion still fails with capacity after that one retry, and
// a refusal on a fresh sample is final.
void (*arm_fault)(int,int)=nullptr;
void rearm_create_oom() {arm_fault(1,int(CUDA_ERROR_OUT_OF_MEMORY));}
void stale_samples(Context* c,uint64_t(*queries)(),unsigned(*injected)()) {
    const uint64_t g=c->granularity;
    for(uint64_t size:{uint64_t(1),g}) {
        Scope call(c);const auto before=queries();
        understated_queries=1;c->residency();ensure(!understated_queries,"stale entry sample taken");
        {Buffer b(c,size);ensure(b.address && c->owned==g,"stale low sample refused a fitting allocation");}
        ensure(queries()==before+2,"stale refusal resamples exactly once");
    }
    {
        Scope call(c);const uint64_t before=queries();const unsigned faults=injected();
        understated_queries=2;c->residency();
        failure([&]{Buffer b(c,g);},CUGEO_GEOMETRY_CUDA_CAPACITY,"owned device allocation exceeds budget");
        ensure(queries()==before+2 && injected()==faults && !c->owned && !c->host_reserved,
               "refusal on the fresh sample is final after one retry");
        understated_queries=0;
    }
    {
        Scope call(c);const auto before=queries();
        const auto budget=c->options.owned_device_bytes;c->options.owned_device_bytes=g-1;
        understated_queries=1;c->sample();
        failure([&]{Buffer b(c,g);},CUGEO_GEOMETRY_CUDA_CAPACITY,"owned device allocation exceeds budget");
        c->options.owned_device_bytes=budget;
        ensure(queries()==before+1,"a context-owned budget refusal is not retried");
        Buffer b(c,g);ensure(queries()==before+2,"the next allocation after a stale refusal resamples");
    }
    for(uint64_t size:{uint64_t(1),g}) {
        Scope call(c);c->residency();const uint64_t before=queries();const unsigned faults=injected();
        arm_fault(1,int(CUDA_ERROR_OUT_OF_MEMORY));
        {Buffer b(c,size);ensure(b.address && c->owned==g,"VMM exhaustion on a reused sample not retried");}
        ensure(injected()==faults+1 && queries()==before+1,"VMM exhaustion retried on one fresh sample");
        ensure(!c->owned && !c->host_reserved,"retried allocation released");
    }
    {
        const char* message=nullptr;driver(cuGetErrorString(CUDA_ERROR_OUT_OF_MEMORY,&message));
        Scope call(c);c->residency();const uint64_t before=queries();const unsigned faults=injected();
        arm_fault(1,int(CUDA_ERROR_OUT_OF_MEMORY));query_hook=rearm_create_oom;
        failure([&]{Buffer b(c,g);},CUGEO_GEOMETRY_CUDA_CAPACITY,message);
        query_hook=nullptr;arm_fault(-1,0);
        ensure(injected()==faults+2 && queries()==before+1 && !c->owned && !c->host_reserved,
               "real exhaustion fails with capacity after one retry");
        Buffer b(c,g);const uint64_t fresh=queries();const unsigned fresh_faults=injected();
        arm_fault(1,int(CUDA_ERROR_OUT_OF_MEMORY));
        failure([&]{Buffer d(c,g);},CUGEO_GEOMETRY_CUDA_CAPACITY,message);
        ensure(injected()==fresh_faults+1 && queries()==fresh+1,"exhaustion on a fresh sample is not retried");
    }
    {
        Scope call(c);const auto before=queries();
        understated_queries=1;c->residency();
        const auto options=c->execution();
        ensure(options.memory_cap>=g && queries()==before+2,
               "execution resamples a stale sample that would bound its cap");
    }
}
// Kept control-mirror blocks on an integrated device (contracts/allocation-
// accounting.md, "Control mirrors"). The readings model one pool: the driver
// reports `pool.free` less the bytes the context under test keeps, and no
// /proc/meminfo, so its allocatable figure is the driver's; a caller
// allocator of the same pool refuses what does not fit there. The attribute
// is read through the same sources. Each case repeats on a device that reads
// as discrete, where nothing counts or frees kept blocks, and its oracle is
// the same request on a new context that keeps nothing. `taken` models
// another owner taking memory while the context frees its blocks: once the
// context keeps nothing, the pool reads that much lower. `fail` is a status
// the caller allocator returns once instead of allocating.
struct Pool {
    const Context* owner=nullptr;
    uint64_t free=0,taken=0;
    int integrated=1;
    int32_t fail=CUGEO_GEOMETRY_CUDA_SUCCESS;
    unsigned queries=0,allocations=0;
} pool;
uint64_t pool_free() {
    return pool.owner->mirror_free_bytes ? pool.free-pool.owner->mirror_free_bytes : pool.free-pool.taken;
}
CUresult pool_mem_get_info(size_t* free_bytes,size_t* total_bytes) {
    ++pool.queries;*free_bytes=pool_free();*total_bytes=4*pool.free;return CUDA_SUCCESS;
}
CUresult pool_integrated(int* value) {*value=pool.integrated;return CUDA_SUCCESS;}
std::optional<cugeo_geometry_cuda::runtime::HostMeminfo> no_meminfo() {return std::nullopt;}
const cugeo_geometry_cuda::runtime::FreeMemorySources pool_sources{pool_mem_get_info,pool_integrated,no_meminfo};
int32_t pool_allocate(void*,uint64_t bytes,uint64_t,CUstream,void** out) {
    ++pool.allocations;
    if(const auto status=pool.fail) {pool.fail=CUGEO_GEOMETRY_CUDA_SUCCESS;return status;}
    if(bytes>pool_free())return CUGEO_GEOMETRY_CUDA_CAPACITY;
    return cudaMalloc(out,bytes)==cudaSuccess ? CUGEO_GEOMETRY_CUDA_SUCCESS : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
}
void pool_deallocate(void*,void* p,uint64_t,uint64_t,CUstream) {cudaFree(p);}
// The blocks a context keeps in these cases: two sizes, as released mirrors
// of two sizes leave them.
constexpr uint64_t kept_sizes[]={256,512},kept_bytes=768;
// A context of `pool`, through a caller allocator of the pool when
// `allocator`, keeping one block of each kept size when `kept`: pinned,
// charged to host_reserved and free, as a released control mirror leaves it.
std::unique_ptr<Context> pool_context(bool kept,bool allocator=false) {
    auto c=context();c->free_memory_sources=&pool_sources;pool.owner=c.get();
    if(allocator) {
        c->allocator=new sx::DeviceAllocator;c->allocator->allocate=pool_allocate;
        c->allocator->deallocate=pool_deallocate;c->allocator->stream=static_cast<CUstream>(c->stream);
        c->granularity=sx::DeviceAllocator::alignment;
    }
    if(kept) {
        Scope scope(c.get());
        for(uint64_t bytes:kept_sizes) {
            void* block=nullptr;c->reserve_host(bytes,"kept block exceeds host budget");
            check(cugeo_geometry_cuda_rt_runtime_host_allocate(bytes,&block));c->keep_mirror(block,bytes);
        }
    }
    return c;
}
bool keeps_all(const Context* c,uint64_t held) {
    return c->mirror_free_bytes==kept_bytes && c->host_reserved==held+kept_bytes;
}
bool keeps_none(const Context* c,uint64_t held) {
    return !c->mirror_blocks && !c->mirror_free_bytes && c->host_reserved==held;
}
// A Buffer's VMM admission. With faults (allocation_contracts' preload),
// also a VMM exhaustion injected once and persistently.
void kept_mirrors_vmm(uint64_t g,void(*persistent_fault)(int,int,uint64_t),unsigned(*injected)()) {
    for(int integrated:{1,0})for(uint64_t size:{uint64_t(1),g}) {
        pool.integrated=integrated;
        const bool unified=integrated!=0;
        const uint64_t descriptor=size<g ? sizeof(LivePage) : 0;
        // At the edge: the allocation fills the pool's free memory when
        // nothing is kept.
        pool.free=g;
        {auto fresh=pool_context(false);Scope call(fresh.get());Buffer b(fresh.get(),size);
         ensure(b.address && fresh->owned==g,"a new context admits the allocation at the edge");}
        {
            auto c=pool_context(true);Scope call(c.get());const unsigned before=pool.queries;
            if(unified) {
                Buffer b(c.get(),size);
                ensure(b.address && c->owned==g,"kept blocks caused a device refusal on an integrated device");
                ensure(keeps_none(c.get(),descriptor),"the refusal freed every kept block with its charge");
                ensure(pool.queries==before+2,"the retry after the freeing takes one fresh sample");
            } else {
                failure([&]{Buffer b(c.get(),size);},CUGEO_GEOMETRY_CUDA_CAPACITY);
                ensure(keeps_all(c.get(),0) && !c->owned,"a discrete device keeps its blocks and refuses");
                ensure(pool.queries==before+1,"a discrete refusal on a fresh sample is not retried");
            }
        }
        if(!persistent_fault)continue;
        // An allocation that fails for lack of memory on a fresh sample.
        pool.free=4*g;
        {
            auto c=pool_context(true);Scope call(c.get());const unsigned before=pool.queries,faults=injected();
            arm_fault(1,int(CUDA_ERROR_OUT_OF_MEMORY));
            if(unified) {
                Buffer b(c.get(),size);
                ensure(b.address && c->owned==g && injected()==faults+1,
                       "an exhausted allocation is retried once after the kept blocks are freed");
                ensure(keeps_none(c.get(),descriptor),"the failure freed every kept block with its charge");
                ensure(pool.queries==before+2,"the freeing invalidated the memory sample");
            } else {
                failure([&]{Buffer b(c.get(),size);},CUGEO_GEOMETRY_CUDA_CAPACITY);
                ensure(injected()==faults+1 && pool.queries==before+1,"a discrete exhaustion on a fresh sample is final");
                ensure(keeps_all(c.get(),0) && !c->owned,"a discrete device keeps its blocks after an exhausted allocation");
            }
            arm_fault(-1,0);
        }
        // Real exhaustion: every allocation fails, so the one retry fails too.
        if(unified) {
            auto c=pool_context(true);Scope call(c.get());const unsigned faults=injected();
            persistent_fault(1,int(CUDA_ERROR_OUT_OF_MEMORY),0);
            failure([&]{Buffer b(c.get(),size);},CUGEO_GEOMETRY_CUDA_CAPACITY);
            arm_fault(-1,0);
            ensure(injected()==faults+2,"exhaustion fails with capacity after one retry");
            ensure(keeps_none(c.get(),0) && !c->owned,"the refused allocation freed every kept block and holds nothing");
        }
    }
}
// A Buffer through a caller allocator: its CUGEO_GEOMETRY_CUDA_CAPACITY refusal at the
// edge of the pool is retried once after the kept blocks are freed; any
// other failure is final and frees nothing.
void kept_mirrors_allocator() {
    constexpr uint64_t size=4096;
    for(int integrated:{1,0}) {
        pool.integrated=integrated;pool.free=size;
        const bool unified=integrated!=0;
        {auto fresh=pool_context(false,true);Scope call(fresh.get());Buffer b(fresh.get(),size);
         ensure(b.address && fresh->owned==size,"a new context's allocator admits the allocation at the edge");}
        {
            auto c=pool_context(true,true);Scope call(c.get());const unsigned before=pool.allocations;
            if(unified) {
                Buffer b(c.get(),size);
                ensure(b.address && c->owned==size,"kept blocks caused an allocator refusal on an integrated device");
                ensure(keeps_none(c.get(),0),"the allocator refusal freed every kept block with its charge");
                ensure(pool.allocations==before+2,"the allocator is asked once more after the freeing");
            } else {
                failure([&]{Buffer b(c.get(),size);},CUGEO_GEOMETRY_CUDA_CAPACITY);
                ensure(keeps_all(c.get(),0) && !c->owned,"a discrete device keeps its blocks and the refusal is final");
                ensure(pool.allocations==before+1,"a discrete allocator refusal is not retried");
            }
        }
        // A refusal the freeing cannot cure: one retry, then the refusal.
        // With nothing kept, nothing is freed and nothing is retried.
        pool.free=size/2;
        for(bool kept:{true,false}) {
            auto c=pool_context(kept,true);Scope call(c.get());const unsigned before=pool.allocations;
            failure([&]{Buffer b(c.get(),size);},CUGEO_GEOMETRY_CUDA_CAPACITY);
            ensure(pool.allocations==before+(unified && kept ? 2 : 1),"an allocator refusal is retried at most once");
            ensure(unified || !kept ? keeps_none(c.get(),0) : keeps_all(c.get(),0),
                   "only an integrated device frees kept blocks for an allocator refusal");
        }
        pool.free=4*size;
        {
            auto c=pool_context(true,true);Scope call(c.get());const unsigned before=pool.allocations;
            pool.fail=CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
            failure([&]{Buffer b(c.get(),size);},CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"the host device allocator failed");
            ensure(pool.allocations==before+1 && !c->owned,"an allocator's device error is not retried");
            ensure(keeps_all(c.get(),0),"an allocator's device error frees no kept block");
        }
    }
}
// Private runtime work sized from free memory (Context::execution): where
// the pool's free memory bounds the room, the kept blocks are freed first;
// where the owned budget bounds it, they stay.
void kept_mirrors_sizing(uint64_t g) {
    for(int integrated:{1,0}) {
        pool.integrated=integrated;pool.free=4*g;
        const bool unified=integrated!=0;
        uint64_t oracle=0;
        {auto fresh=pool_context(false);Scope call(fresh.get());oracle=fresh->execution().memory_cap;}
        ensure(oracle==4*g,"a new context's room is the pool's free memory");
        {
            auto c=pool_context(true);Scope call(c.get());
            const auto room=c->execution().memory_cap;
            if(unified) {
                ensure(room==oracle,"kept blocks shrank the room of work on an integrated device");
                ensure(keeps_none(c.get(),0),"sizing freed every kept block with its charge");
            } else {
                ensure(room==oracle-kept_bytes && keeps_all(c.get(),0),"a discrete device sizes as before and keeps its blocks");
            }
        }
        if(unified) {
            // Another owner takes memory while the blocks are freed: the room
            // is the reading taken after the freeing, not the earlier reading
            // plus the freed bytes.
            auto c=pool_context(true);Scope call(c.get());pool.taken=g;
            const auto room=c->execution().memory_cap;
            pool.taken=0;
            ensure(room==3*g && keeps_none(c.get(),0),"sizing follows the free memory read after the freeing");
        }
        {
            auto c=pool_context(true);Scope call(c.get());c->options.owned_device_bytes=g;
            ensure(c->execution().memory_cap==g && keeps_all(c.get(),0),
                   "where the owned budget binds, sizing keeps the blocks");
        }
    }
}
// Work sized by Context::cap() with no minimum: on an integrated device the
// free kept blocks count as room and stay kept, and a Buffer of exactly that
// room is then admitted, its admission freeing them first. A discrete
// device's room is the free memory alone.
void kept_mirrors_cap(uint64_t g) {
    for(int integrated:{1,0}) {
        pool.integrated=integrated;pool.free=2*g;
        uint64_t oracle=0;
        {auto fresh=pool_context(false);Scope call(fresh.get());oracle=fresh->cap(0);}
        ensure(oracle==2*g,"a new context's room is the pool's free memory");
        auto c=pool_context(true);Scope call(c.get());
        const auto room=c->cap(0);
        if(!integrated) {
            ensure(room==oracle-kept_bytes && keeps_all(c.get(),0),"a discrete room is the free memory alone");
            continue;
        }
        ensure(room==oracle && keeps_all(c.get(),0),"an integrated room counts the kept blocks and keeps them");
        const unsigned before=pool.queries;
        Buffer b(c.get(),room);
        ensure(b.address && c->owned==room,"a Buffer of the room cap() reports is admitted");
        ensure(keeps_none(c.get(),0),"its admission freed every kept block with its charge");
        ensure(pool.queries==before+1,"the retry after the freeing takes one fresh sample");
    }
}
// The integrated estimate where NvMapMemUsed counts the kept blocks too:
// /proc/meminfo reads 52g + 4g of swappable host bytes free once nothing is
// kept, and the kept bytes move from MemAvailable into NvMapMemUsed while
// kept. device_free() then excludes them twice, and the room that adds them
// back is short of a new context's 56g by their bytes. Work whose minimum
// fits that room keeps the blocks, call after call; work whose minimum does
// not makes cap() free them and sample again, and its room, a new
// context's, admits it. The owned budget (256 MiB) stays above it; work
// whose minimum exceeds the budget keeps the blocks, since freeing them
// cannot raise the room above the budget.
uint64_t overlap_unit=0;
std::optional<cugeo_geometry_cuda::runtime::HostMeminfo> overlap_meminfo() {
    const uint64_t g=overlap_unit,kept=pool.owner->mirror_free_bytes;
    return cugeo_geometry_cuda::runtime::HostMeminfo{64*g,52*g-kept,100*g,8*g+kept};
}
const cugeo_geometry_cuda::runtime::FreeMemorySources overlap_sources{pool_mem_get_info,pool_integrated,overlap_meminfo};
void kept_mirrors_overlap(uint64_t g) {
    pool.integrated=1;pool.free=g;overlap_unit=g;
    uint64_t oracle=0;
    {auto fresh=pool_context(false);fresh->free_memory_sources=&overlap_sources;Scope call(fresh.get());oracle=fresh->cap(0);}
    ensure(oracle==56*g,"a new context's room is MemAvailable and the swappable bytes");
    auto c=pool_context(true);c->free_memory_sources=&overlap_sources;Scope call(c.get());
    ensure(c->device_free()==56*g-2*kept_bytes,"the estimate excludes kept blocks NvMapMemUsed also counts");
    for(int call=0;call<3;++call)
        ensure(c->cap(oracle-kept_bytes)==oracle-kept_bytes && keeps_all(c.get(),0),"work that fits keeps the kept blocks");
    ensure(c->cap(c->options.owned_device_bytes+1)==oracle-kept_bytes && keeps_all(c.get(),0),
           "work above the owned budget keeps the kept blocks");
    ensure(c->cap(oracle)==oracle && keeps_none(c.get(),0),"work that does not fit frees the kept blocks and fits");
    Buffer b(c.get(),oracle);
    ensure(b.address && c->owned==oracle,"that work is admitted");
}
// Operands::retain_staging keeps a WKB operand's staged rows only when the
// placement peak of the call's outputs and work fits cap(peak); in the
// overlap model above, the kept blocks' double exclusion leaves the room
// kept_bytes short of a new context's. A peak of exactly that room is
// admitted once cap() frees the blocks; a peak one granule lower fits
// without freeing them; an owned budget below the peak drops the staging
// and keeps every block, since freeing them cannot raise the room above
// the budget.
void kept_mirrors_staging(uint64_t g) {
    pool.integrated=1;pool.free=g;overlap_unit=g;
    constexpr uint64_t outputs=8;
    const uint64_t oracle=56*g;
    // The peak retain_staging places for `work`: its result layout, then the work.
    const auto peak_of=[](Context* c,uint64_t work) {
        Layout result;result.slot(outputs);result.slot(outputs);result.slot(8);
        PlacementDryRun placement(c);placement.place(result.bytes);placement.place(work);
        return placement.peak();
    };
    enum Case {Reclaimed,Spare,Budget};
    for(Case which:{Reclaimed,Spare,Budget}) {
        auto c=pool_context(true);c->free_memory_sources=&overlap_sources;Scope call(c.get());
        Operands ops(c.get(),nullptr);
        ops.staging=std::make_unique<Buffer>(c.get(),g);ops.cached_base=0;
        const auto base=peak_of(c.get(),0);
        ensure(base<oracle && base%g==0,"the result layout commits whole pages");
        const uint64_t peak=which==Spare ? oracle-g : oracle;
        const uint64_t work=peak-base;
        ensure(peak_of(c.get(),work)==peak,"a page-multiple work adds its bytes to the peak");
        if(which==Budget)c->options.owned_device_bytes=c->owned+peak-g;
        ensure(c->cap(0)<peak || which==Spare,"without freeing, the room is below the peak");
        ops.retain_staging(outputs,work);
        switch(which) {
            case Reclaimed:
                ensure(ops.staging && keeps_none(c.get(),0),"freeing the kept blocks makes room for the peak and the staging stays");
                break;
            case Spare:
                ensure(ops.staging && keeps_all(c.get(),0),"a peak that fits keeps the staging and every kept block");
                break;
            case Budget:
                ensure(!ops.staging && keeps_all(c.get(),0),"a peak above the owned budget drops the staging and keeps every block");
                break;
        }
    }
}
// Packed STR's admission (src/index/selection.h, row 12) where NvMapMemUsed
// also counts a kept 256-byte block: a new context's room is 4,194,304 bytes
// plus `str_spare`, and the footprint retains 2,097,152, half of it. The
// block's double exclusion leaves the room 256 bytes short of admitting it, so
// admitted_room_footprint frees the block and measures the footprint at a new
// context's room, which admits it. With spare room the block stays kept.
constexpr uint64_t str_room=4194304,str_retained=2097152,str_block=256;
uint64_t str_spare=0;
std::optional<cugeo_geometry_cuda::runtime::HostMeminfo> str_meminfo() {
    const uint64_t kept=pool.owner->mirror_free_bytes,available=str_room/2+str_spare,host=str_room/2;
    return cugeo_geometry_cuda::runtime::HostMeminfo{64*str_room,available-kept,64*str_room,64*str_room-available-host+kept};
}
const cugeo_geometry_cuda::runtime::FreeMemorySources str_sources{pool_mem_get_info,pool_integrated,str_meminfo};
cugeo_geometry_cuda::index::CandidateFootprint str_footprint(uint64_t room) {
    cugeo_geometry_cuda::index::CandidateFootprint f;
    f.buildable=true;f.room=room;f.retained_bytes=str_retained;
    f.build_peak_bytes=str_retained;f.cursor_bytes=room/4;
    return f;
}
std::unique_ptr<Context> str_context(bool kept) {
    auto c=pool_context(false);c->free_memory_sources=&str_sources;
    if(kept) {
        Scope scope(c.get());void* block=nullptr;
        c->reserve_host(str_block,"kept block exceeds host budget");
        check(cugeo_geometry_cuda_rt_runtime_host_allocate(str_block,&block));c->keep_mirror(block,str_block);
    }
    return c;
}
void kept_mirrors_packed_str() {
    pool.integrated=1;pool.free=str_room/4;
    for(uint64_t spare:{uint64_t(0),uint64_t(1)<<20}) {
        str_spare=spare;
        {auto fresh=str_context(false);Scope call(fresh.get());
         const auto f=cugeo_geometry_cuda::cuda_cpp::admitted_room_footprint(fresh.get(),str_retained,str_footprint);
         ensure(f.room==str_room+spare && cugeo_geometry_cuda::index::packed_str_admitted(f),"a new context admits packed STR");}
        auto c=str_context(true);Scope call(c.get());
        const auto cached=c->cap(0);
        ensure(cached==str_room+spare-str_block && c->mirror_free_bytes==str_block,
               "the kept block's double exclusion leaves the room 256 bytes short");
        const auto f=cugeo_geometry_cuda::cuda_cpp::admitted_room_footprint(c.get(),str_retained,str_footprint);
        ensure(cugeo_geometry_cuda::index::packed_str_admitted(f),"packed STR is admitted at a room cap() reaches");
        if(spare) {
            ensure(f.room==cached && c->mirror_free_bytes==str_block,"a footprint that fits keeps the kept block");
            continue;
        }
        ensure(!cugeo_geometry_cuda::index::packed_str_admitted(str_footprint(cached)),"the room short by the block declines packed STR");
        ensure(f.room==str_room && keeps_none(c.get(),0),"cap() freed the block and packed STR is admitted at a new context's room");
    }
    str_spare=0;
}
// Page-locked pins and frees within one call (contracts/allocation-
// accounting.md, "Control mirrors"). The readings model one pool whose
// driver figure is `locked.base` less the bytes the context under test holds
// page-locked: in these cases every host_reserved byte is a control-mirror
// block, kept or live. On an integrated device the free-memory figure
// (device_free) after a pin or free reads the pool after it; on a device
// that reads as discrete the call's sample is reused and nothing is
// queried. When cap() frees kept blocks is kept_mirrors_overlap's.
struct Locked {const Context* owner=nullptr;uint64_t base=0;int integrated=1;unsigned queries=0;} locked;
CUresult locked_mem_get_info(size_t* free_bytes,size_t* total_bytes) {
    ++locked.queries;*free_bytes=locked.base-locked.owner->host_reserved;*total_bytes=4*locked.base;return CUDA_SUCCESS;
}
CUresult locked_integrated(int* value) {*value=locked.integrated;return CUDA_SUCCESS;}
const cugeo_geometry_cuda::runtime::FreeMemorySources locked_sources{locked_mem_get_info,locked_integrated,no_meminfo};
cugeo_geometry_cuda_status host_pin(void*,uint64_t bytes,uint64_t,void** out) {
    return cudaHostAlloc(out,bytes,cudaHostAllocDefault)==cudaSuccess ? CUGEO_GEOMETRY_CUDA_SUCCESS : CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
}
void host_unpin(void*,void* p,uint64_t,uint64_t) {cudaFreeHost(p);}
// device_free() of a fresh sample: the pool less every page-locked byte.
uint64_t locked_room(const Context* c) {
    return locked.base-c->host_reserved;
}
// A context of `locked`, keeping one block of each kept size when `kept`,
// through a caller pinned allocator when `allocator`.
std::unique_ptr<Context> locked_context(bool kept,bool allocator) {
    auto c=context();c->free_memory_sources=&locked_sources;locked.owner=c.get();
    if(allocator)c->pinned_allocator={sizeof(cugeo_geometry_cuda_pinned_allocator),nullptr,host_pin,host_unpin,nullptr,{}};
    if(kept) {
        Scope scope(c.get());
        for(uint64_t bytes:kept_sizes) {
            void* block=nullptr;c->reserve_host(bytes,"kept block exceeds host budget");
            check(cugeo_geometry_cuda_rt_runtime_host_allocate(bytes,&block));c->keep_mirror(block,bytes);
        }
    }
    return c;
}
unsigned real_queries=0;
CUresult counted_mem_get_info(size_t* free_bytes,size_t* total_bytes) {
    ++real_queries;return cugeo_geometry_cuda::runtime::real_free_memory_sources().mem_get_info(free_bytes,total_bytes);
}
void page_locked_samples(uint64_t g) {
    constexpr uint64_t mirror=4096;
    for(int integrated:{1,0}) {
        locked.integrated=integrated;locked.base=4*g;
        const bool unified=integrated!=0;
        // A host-budget admission that frees the kept blocks (reserve_host).
        {
            auto c=locked_context(true,false);c->options.host_output_bytes=mirror;
            Scope call(c.get());const auto before=c->device_free();const unsigned queries=locked.queries;
            c->reserve_host(mirror,"admission exceeds host budget");
            ensure(keeps_none(c.get(),mirror),"the admission freed every kept block with its charge");
            const auto after=c->device_free();
            if(unified) ensure(after==locked_room(c.get()) && after<before && locked.queries==queries+1,
                               "sizing after an admission freed kept blocks reads the pool after the free");
            else ensure(after==before && locked.queries==queries,"a discrete device reuses its sample across a kept-block free");
            c->release_host(mirror);
        }
        // A control mirror that pins a block (PinnedMirror::take, after
        // freeing a kept block of another size when one is kept, or a caller
        // pinned allocator), then frees it when an exception destroys it.
        for(int variant=0;variant<3;++variant) {
            const bool kept=variant==1,allocator=variant==2;
            auto c=locked_context(kept,allocator);Scope call(c.get());
            const auto before=c->device_free();unsigned queries=locked.queries;
            bool unwound=false;
            try {
                PinnedMirror m(c.get(),mirror);
                const auto during=c->device_free();
                if(unified) ensure(during==locked_room(c.get()) && during<before && locked.queries==queries+1,
                                   "sizing after a mirror's pin reads the pool after the pin");
                else ensure(during==before && locked.queries==queries,"a discrete device reuses its sample across a pin");
                queries=locked.queries;
                throw Failure(CUGEO_GEOMETRY_CUDA_CANCELLED,"work failed after its mirror pinned");
            }catch(const Failure& e){unwound=e.status==CUGEO_GEOMETRY_CUDA_CANCELLED;}
            ensure(unwound && c->host_reserved==(kept ? kept_sizes[0] : 0),"the failed mirror freed its block with its charge");
            const auto after=c->device_free();
            if(unified) ensure(after==locked_room(c.get()) && locked.queries==queries+1,
                               "sizing after a failed mirror's free reads the pool after the free");
            else ensure(after==before && locked.queries==queries,"a discrete device reuses its sample across a free");
        }
    }
    locked={};
    // The device's own attribute decides: a pin resamples where it reads
    // integrated and reuses the sample where it reads discrete.
    static const auto& real=cugeo_geometry_cuda::runtime::real_free_memory_sources();
    static const cugeo_geometry_cuda::runtime::FreeMemorySources counted{counted_mem_get_info,real.integrated,real.host_meminfo};
    auto c=context();c->free_memory_sources=&counted;Scope call(c.get());
    const bool unified=cugeo_geometry_cuda::runtime::integrated_device(counted);
    (void)c->device_free();const unsigned before=real_queries;
    {PinnedMirror m(c.get(),mirror);(void)c->device_free();}
    ensure(real_queries==before+(unified ? 1 : 0),"a pin invalidates the sample exactly where the device reads as integrated");
    std::clog<<"page-locked sample invalidation: device 0 reads as "<<(unified ? "integrated" : "discrete")<<"\n";
}
void kept_mirrors(uint64_t g,void(*persistent_fault)(int,int,uint64_t),unsigned(*injected)()) {
    kept_mirrors_vmm(g,persistent_fault,injected);
    kept_mirrors_allocator();
    kept_mirrors_sizing(g);
    kept_mirrors_cap(g);
    kept_mirrors_overlap(g);
    kept_mirrors_staging(g);
    kept_mirrors_packed_str();
    pool={};
    page_locked_samples(g);
}
// A host allocator callback that re-enters the private cugeo_geometry_cuda_rt_runtime_allocate
// on the presampled thread: the nested call samples and reports telemetry.
struct Reentrant {int depth=0,status=-1;cugeo_geometry_cuda_rt_query_stats stats{};};
int32_t reentrant_allocate(void* user,uint64_t bytes,uint64_t,CUstream,void** out) {
    auto* r=static_cast<Reentrant*>(user);
    if(r->depth++==0) {
        cugeo_geometry_cuda_rt_runtime_buffer* buffer=nullptr;void* address=nullptr;
        r->status=cugeo_geometry_cuda_rt_runtime_allocate(1,UINT64_MAX,&buffer,&address,&r->stats);
        if(!r->status)cugeo_geometry_cuda_rt_runtime_free(buffer);
    }
    --r->depth;
    return cudaMalloc(out,bytes)==cudaSuccess ? 0 : 3;
}
void reentrant_deallocate(void*,void* p,uint64_t,uint64_t,CUstream) {cudaFree(p);}
void nested_presampled(uint64_t(*queries)()) {
    Reentrant state;auto* allocator=new sx::DeviceAllocator;
    allocator->allocate=reentrant_allocate;allocator->deallocate=reentrant_deallocate;allocator->user_data=&state;
    void* previous=cugeo_geometry_cuda_cpp_runtime_allocator(allocator);
    cugeo_geometry_cuda_rt_query_stats stats{};cugeo_geometry_cuda_rt_runtime_buffer* buffer=nullptr;void* address=nullptr;const auto before=queries();
    {Buffer::Presampled presampled;check(cugeo_geometry_cuda_rt_runtime_allocate(1,1ull<<20,&buffer,&address,&stats));
     ensure(cugeo_geometry_cuda_cpp_runtime_presampled(1)==1,"presampled binding restored after the call");}
    cugeo_geometry_cuda_rt_runtime_free(buffer);
    ensure(state.status==0 && state.stats.runtime_baseline && state.stats.observed_peak && queries()==before+2,
           "nested allocation inherited the caller's presampled binding");
    ensure(!stats.runtime_baseline && stats.retained_bytes==sx::DeviceAllocator::alignment,"presampled outer call");
    {Buffer::Presampled presampled;runtime_allocations(sx::DeviceAllocator::alignment);}
    cugeo_geometry_cuda_cpp_runtime_allocator(previous);allocator->drop();
}
}
// A PlacementDryRun read from the context's live pages commits, after each
// construction or release of a seeded sequence, the owned bytes the same
// Buffers commit, and the same peak. Under `host_bytes`, descriptor room runs
// out and new pages fall back to dedicated allocations.
void placement_parity(Context* c,uint64_t host_bytes) {
    const uint64_t g=c->granularity;
    const uint64_t sizes[]={1,255,256,257,1000,4096,65536,g/4,g/2,g-256,g-255,g,g+1,2*g+1};
    const auto saved=c->options.host_output_bytes;c->options.host_output_bytes=host_bytes;
    {
        std::vector<std::unique_ptr<Buffer>> held;
        for(uint64_t n:{uint64_t(1000),g/2,uint64_t(300)})held.push_back(std::make_unique<Buffer>(c,n));
        held.erase(held.begin());
        const uint64_t base=c->owned;
        PlacementDryRun dry(c);
        std::vector<std::pair<size_t,std::unique_ptr<Buffer>>> live;
        uint64_t peak=0,state=0x9e3779b97f4a7c15ull;
        const auto next=[&]{state=state*6364136223846793005ull+1442695040888963407ull;return state>>33;};
        for(unsigned step=0;step<400;++step) {
            if(!live.empty() && (next()%3==0 || live.size()>=32)) {
                const auto i=next()%live.size();
                dry.release(live[i].first);live.erase(live.begin()+i);
            } else {
                const auto n=sizes[next()%(sizeof(sizes)/sizeof(sizes[0]))];
                const auto handle=dry.place(n);
                live.emplace_back(handle,std::make_unique<Buffer>(c,n));
            }
            peak=std::max(peak,c->owned-base);
            ensure(c->owned-base==dry.committed(),"dry run commits what the buffers commit");
            ensure(peak==dry.peak(),"dry run peak is the buffers' peak");
        }
    }
    ensure(!c->owned && !c->host_reserved,"placement parity cleanup");
    c->options.host_output_bytes=saved;
}
int main(int argc,char** argv) {
    try {
        capacity_queries();
        static_assert(noexcept(std::declval<Context&>().allocation_committed(0)));
        static_assert(noexcept(std::declval<AllocationPlan&>().reserve()));
        {
            Context owner; cugeo_geometry_cuda_stats stats{};stats.runtime_baseline=UINT64_MAX-32;
            {AllocationPlan outer(&owner,&stats);
             failure([&]{owner.allocation_preflight(33);},CUGEO_GEOMETRY_CUDA_CAPACITY,"planned residency addition overflow");
             ensure(!owner.owned && stats.planned_peak==stats.runtime_baseline,"failed planning mutated commitment");
             owner.allocation_preflight(16);owner.allocation_committed(16);
             ensure(stats.planned_peak==UINT64_MAX-16,"reservation accounted before work");
             {cugeo_geometry_cuda_stats nested{};nested.runtime_baseline=UINT64_MAX-8;AllocationPlan inner(&owner,&nested);
              failure([&]{owner.allocation_preflight(9);},CUGEO_GEOMETRY_CUDA_CAPACITY,"planned residency addition overflow");
              ensure(owner.owned==16 && owner.allocation_plan==&inner,"nested plan rejection changed owner");}
             ensure(owner.allocation_plan==&outer,"nested plan did not restore parent");owner.owned=0;}
            ensure(owner.allocation_plan==nullptr,"observer escaped its scope");
        }
        if(argc==2 && std::string(argv[1])=="--host") {
            std::cout<<"allocation host reservation contracts checks="<<checks<<" PASS\n";return 0;
        }
        driver(cuInit(0));runtime_check(cudaSetDevice(0));runtime_check(cudaFree(nullptr));
        // The kept-block cases that inject no CUDA API fault, without the
        // fault preload, for the memcheck entry.
        if(argc==2 && std::string(argv[1])=="--kept-mirrors") {
            kept_mirrors(context()->granularity,nullptr,nullptr);
            std::cout<<"allocation kept control-mirror contracts checks="<<checks<<" PASS\n";return 0;
        }
        runtime_allocations(sx::DeviceArena::granularity(0));
        integrated_runtime_room(sx::DeviceArena::granularity(0));
        auto calls=seam_symbol<uint64_t(*)(unsigned)>("live_page_calls",allocation_faults);
        auto arm=seam_symbol<void(*)(int,int)>("live_page_fault",allocation_faults);
        auto injected=seam_symbol<unsigned(*)()>("live_page_injected",allocation_faults);
        auto trace=seam_symbol<int(*)(const char*)>("live_page_trace",allocation_faults);
        auto c=context();Scope scope(c.get());const uint64_t g=c->granularity;
        // Four genuinely concurrent small owners. Reset only observations via
        // snapshots; tracing state remains complete across every case.
        const auto creates=calls(1),releases=calls(5);
        {
            std::unique_ptr<Buffer> b[4];
            for(unsigned i=0;i<4;++i){b[i]=std::make_unique<Buffer>(c.get(),1024);fill(c.get(),*b[i],1024,uint8_t(30+i));}
            for(unsigned i=0;i<4;++i)for(unsigned j=0;j<i;++j)disjoint(*b[i],1024,*b[j],1024);
            for(unsigned i=0;i<4;++i)verify(c.get(),*b[i],1024,uint8_t(30+i));
            ensure(c->owned==g && c->host_reserved==sizeof(LivePage),"shared page charge");
            ensure(pin_bytes({b[0].get(),b[1].get(),b[0].get()})==g,"pin union");
            ensure(reclaimable_bytes({b[0].get(),b[1].get()})==0,"live sibling pins page");
            ensure(reclaimable_bytes({b[0].get(),b[1].get(),b[2].get(),b[3].get(),b[0].get()})==g,"complete reclaimable set");
            auto moved=std::move(b[1]);ensure(!b[1] && moved,"unique ownership move");
            b[0].reset();b[2].reset();b[3].reset();ensure(c->owned==g,"surviving owner footprint");
            verify(c.get(),*moved,1024,31);
        }
        const auto mechanism_creates=calls(1)-creates,mechanism_releases=calls(5)-releases;
        ensure(mechanism_creates==1 && mechanism_releases==1,"expected one real VMM lifecycle");
        ensure(c->owned==0 && c->host_reserved==0,"no idle page retained");
        memory_queries(c.get(),memory_query_total);
        arm_fault=arm;
        stale_samples(c.get(),memory_query_total,injected);
        kept_mirrors(g,seam_symbol<void(*)(int,int,uint64_t)>("live_page_fault_min_bytes",allocation_faults),injected);
        nested_presampled(memory_query_total);
        {bool failed=false;allocation_fail_descriptor=true;
         try{Buffer b(c.get(),1);}catch(const std::bad_alloc&){failed=true;}
         ensure(failed && !allocation_fail_descriptor && !c->owned && !c->host_reserved,"descriptor allocation failure rollback");}
        // Host exhaustion in the runtime allocation is CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED
        // (code 10), never a device error.
        {allocation_fail_runtime_buffer=true;
         failure([&]{Buffer b(c.get(),1);},CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED);
         ensure(!allocation_fail_runtime_buffer && !c->owned && !c->host_reserved,"runtime buffer allocation failure rollback");
         cugeo_geometry_cuda_rt_query_stats failed{};cugeo_geometry_cuda_rt_runtime_buffer* none=nullptr;void* where=nullptr;
         allocation_fail_runtime_buffer=true;
         ensure(cugeo_geometry_cuda_rt_runtime_allocate(1,g,&none,&where,&failed)==CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED && !none && !where,"runtime allocation reports host exhaustion");
         ensure(!allocation_fail_runtime_buffer,"runtime buffer failure consumed");}
        // Device exhaustion from the driver or the runtime is CUGEO_GEOMETRY_CUDA_CAPACITY;
        // any other CUDA failure is CUGEO_GEOMETRY_CUDA_DEVICE_ERROR.
        {const size_t impossible=size_t(1)<<60;CUdeviceptr device=0;void* runtime=nullptr;
         failure([&]{driver(cuMemAlloc(&device,impossible));},CUGEO_GEOMETRY_CUDA_CAPACITY);
         failure([&]{launched(cudaMalloc(&runtime,impossible),"runtime allocation");},CUGEO_GEOMETRY_CUDA_CAPACITY,"runtime allocation");
         (void)cudaGetLastError();
         failure([&]{driver(CUDA_ERROR_OUT_OF_MEMORY);},CUGEO_GEOMETRY_CUDA_CAPACITY);
         failure([&]{driver(CUDA_ERROR_INVALID_VALUE);},CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
         failure([&]{launched(cudaErrorMemoryAllocation,"launch");},CUGEO_GEOMETRY_CUDA_CAPACITY);
         failure([&]{launched(cudaErrorLaunchFailure,"launch");},CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
         failure([&]{launched(cudaErrorInvalidValue,"launch");},CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
         launched(cudaSuccess,"launch");
         ensure(!device && !runtime,"failed allocations returned memory");}
        for(uint64_t n:{uint64_t(0),uint64_t(255),uint64_t(256),uint64_t(257),g-1,g,g+1}) {
            {Buffer b(c.get(),n);ensure(bool(b.address)==bool(n),"zero buffer address");
             ensure(b.bytes==(n?align(n,g):0),"physical pin footprint");
             if(n){fill(c.get(),b,extent(n),0xa7);verify(c.get(),b,extent(n),0xa7);}}
            ensure(!c->owned && !c->host_reserved,"extent cleanup");
        }
        failure([&]{Buffer b(c.get(),UINT64_MAX);},CUGEO_GEOMETRY_CUDA_CAPACITY);
        ensure(!c->owned && !c->host_reserved,"overflow cleanup");
        // Fragmentation with all padding initialized and checked. Releasing a
        // hole cannot change either live neighbour, even when a slice is reused.
        {
            auto a=std::make_unique<Buffer>(c.get(),257),b=std::make_unique<Buffer>(c.get(),1023),d=std::make_unique<Buffer>(c.get(),769);
            fill(c.get(),*a,512,0x19);fill(c.get(),*b,1024,0x27);fill(c.get(),*d,1024,0x83);
            const auto old=b->address;b.reset();Buffer replacement(c.get(),1000);
            ensure(replacement.address==old,"first fitting fragmented hole reuse");
            disjoint(*a,512,replacement,1024);disjoint(*d,1024,replacement,1024);
            fill(c.get(),replacement,1024,0x51);verify(c.get(),*a,512,0x19);verify(c.get(),*d,1024,0x83);
        }
        ensure(!c->owned && !c->host_reserved,"fragment cleanup");
        // Fixed slot storage cannot grow invisibly.
        {std::vector<std::unique_ptr<Buffer>> rows;for(unsigned i=0;i<65;++i)rows.push_back(std::make_unique<Buffer>(c.get(),256));
         ensure(c->owned==2*g && c->host_reserved==2*sizeof(LivePage),"65th slot allocates explicit second page");
        }
        ensure(!c->owned && !c->host_reserved,"slot cleanup");
        // Physical owned cap exact/short and metadata fallback use actual
        // acquisitions, with no result/descriptor early-rejection shortcut.
        c->options.owned_device_bytes=g-1;
        failure([&]{Buffer b(c.get(),1);},CUGEO_GEOMETRY_CUDA_CAPACITY);
        ensure(!c->owned && !c->host_reserved,"short owned cap cleanup");
        c->options.owned_device_bytes=g;
        {Buffer a(c.get(),1);
         Buffer b(c.get(),1);ensure(c->owned==g,"reuse at zero physical headroom");
        }
        c->options.owned_device_bytes=256ull<<20;
        for(uint64_t cap:{uint64_t(0),uint64_t(sizeof(LivePage)-1)}) {
            c->options.host_output_bytes=cap;
            {Buffer a(c.get(),1),b(c.get(),1);ensure(!a.page && !b.page,"host metadata shortage dedicated fallback");ensure(c->owned==2*g && c->host_reserved==0,"fallback accounting");}
        }
        c->options.host_output_bytes=sizeof(LivePage);
        {Buffer a(c.get(),1),b(c.get(),1);ensure(a.page==b.page && a.page,"exact metadata cap");}
        c->options.host_output_bytes=16ull<<20;
        placement_parity(c.get(),16ull<<20);
        placement_parity(c.get(),2*sizeof(LivePage));
        // Device-wide residency is not an admission input: an explicit external
        // allocation still admits both page reuse and a new page. Only the context's own owned
        // budget rejects, and a rejection preserves the owned charge.
        {
            Buffer a(c.get(),1);cugeo_geometry_cuda_rt_runtime_buffer* external=nullptr;void* ptr=nullptr;cugeo_geometry_cuda_rt_query_stats stats{};
            check(cugeo_geometry_cuda_rt_runtime_allocate(g,256ull<<20,&external,&ptr,&stats));
            {Buffer b(c.get(),1);ensure(b.page==a.page && c->owned==g,"external pressure refused page reuse");}
            {Buffer big(c.get(),g);ensure(!big.page && c->owned==2*g,"external pressure refused a new page");}
            const auto owned_budget=c->options.owned_device_bytes;c->options.owned_device_bytes=g;
            failure([&]{Buffer big(c.get(),g);},CUGEO_GEOMETRY_CUDA_CAPACITY,"owned device allocation exceeds budget");
            ensure(c->owned==g,"owned rejection preserves owned charge");
            c->options.owned_device_bytes=owned_budget;
            cugeo_geometry_cuda_rt_runtime_free(external);
        }
        // Two logical provider contexts use the same CUDA primary context but
        // may never share a page. Public owner checks remain separate SDK proof.
        {auto other=context();Buffer a(c.get(),1),b(other.get(),1);disjoint(a,256,b,256);
         ensure(c->owned==g && other->owned==g,"context-local physical ownership");}
        // Force new-page failures with a full-page live survivor. The allocator
        // must preserve original CUDA error type/text and data.
        for(unsigned api=0;api<4;++api)for(int code:{int(CUDA_ERROR_OUT_OF_MEMORY),int(CUDA_ERROR_INVALID_VALUE)}) {
            Buffer survivor(c.get(),g);fill(c.get(),survivor,g,0x63);
            const auto owned=c->owned,host=c->host_reserved;const char* message=nullptr;driver(cuGetErrorString(CUresult(code),&message));
            const auto previous_injected=injected();
            arm(int(api),code);
            failure([&]{Buffer failed(c.get(),1);},code==CUDA_ERROR_OUT_OF_MEMORY?CUGEO_GEOMETRY_CUDA_CAPACITY:CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,message);
            ensure(injected()==previous_injected+1,"VMM fault did not reach requested allocation stage");
            ensure(c->owned==owned && c->host_reserved==host,"partial failure accounting rollback");verify(c.get(),survivor,g,0x63);
        }
        ensure(!c->owned && !c->host_reserved,"fault cleanup");
        // A throw (a cancellation checkpoint after a launch) that unwinds past
        // work still queued on a Buffer retires the stream before the storage
        // is released, with no Drain in scope: neither the page slot nor the
        // dedicated mapping is released while that work is gated.
        {
            const auto stream=static_cast<cudaStream_t>(c->stream);
            StreamGate gate(std::chrono::seconds(3));const auto before=calls(5);uint64_t released_while_gated=~0ull;
            std::thread opener([&]{
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                released_while_gated=calls(5)-before;gate.open();
            });
            bool cancelled=false;
            try {
                Buffer slot(c.get(),1024),dedicated(c.get(),g);
                runtime_check(gate.hold(stream));
                runtime_check(cudaMemsetAsync(slot.address,0x5a,1024,stream));
                runtime_check(cudaMemsetAsync(dedicated.address,0x5a,g,stream));
                throw Failure(CUGEO_GEOMETRY_CUDA_CANCELLED,"cancelled with queued work");
            }catch(const Failure& e){cancelled=e.status==CUGEO_GEOMETRY_CUDA_CANCELLED;}
            opener.join();
            ensure(cancelled,"cancellation unwound the owners");
            ensure(released_while_gated==0,"buffer released before its queued work retired");
            ensure(calls(5)-before==2,"page and dedicated mapping released after the fence");
            ensure(!gate.expired(),"unwind fence waited for the gate, not its limit");
            ensure(cudaStreamQuery(stream)==cudaSuccess,"stream retired by the unwind");
            ensure(!c->owned && !c->host_reserved,"unwound owners reclaimed");
        }
        // Real delayed producer and cross-stream consumer. Warm every kernel
        // before the deterministic gate. The retained slice owner stays alive
        // through the consumer fence even after the caller drops its reference.
        {
            auto source=std::make_shared<Buffer>(c.get(),1024);auto lease=source;
            auto destination=std::make_unique<Buffer>(c.get(),1024);
            fill(c.get(),*source,1024,0xc3);fill(c.get(),*destination,1024,0);
            cudaStream_t consumer;runtime_check(cudaStreamCreateWithFlags(&consumer,cudaStreamNonBlocking));
            cudaEvent_t produced,consumed;runtime_check(cudaEventCreateWithFlags(&produced,cudaEventDisableTiming));runtime_check(cudaEventCreateWithFlags(&consumed,cudaEventDisableTiming));
            copy_kernel<<<1,128,0,consumer>>>(static_cast<const uint8_t*>(source->address),static_cast<uint8_t*>(destination->address),1024);runtime_check(cudaStreamSynchronize(consumer));
            fill(c.get(),*destination,1024,0);StreamGate gate(static_cast<cudaStream_t>(c->stream),std::chrono::seconds(3));
            runtime_check(cudaEventRecord(produced,static_cast<cudaStream_t>(c->stream)));
            runtime_check(cudaStreamWaitEvent(consumer,produced,0));
            copy_kernel<<<1,128,0,consumer>>>(static_cast<const uint8_t*>(source->address),static_cast<uint8_t*>(destination->address),1024);
            runtime_check(cudaEventRecord(consumed,consumer));
            source.reset();ensure(lease.use_count()==1,"retained owner after early drop");
            ensure(cudaEventQuery(consumed)==cudaErrorNotReady,"consumer actually pending");
            const auto before=calls(5);gate.open();
            runtime_check(cudaEventSynchronize(consumed));ensure(calls(5)==before,"no page release before consumer retirement");
            ensure(!gate.expired(),"unexpected synchronization blocked the delayed proof");
            verify(c.get(),*destination,1024,0xc3);lease.reset();ensure(c->owned==g,"last result pins its page");
            destination.reset();ensure(!c->owned && !c->host_reserved,"immediate final delayed-owner reclamation");
            runtime_check(cudaEventDestroy(produced));runtime_check(cudaEventDestroy(consumed));runtime_check(cudaStreamDestroy(consumer));
        }
        const auto final_owned=c->owned,final_host=c->host_reserved;
        ensure(final_owned==0 && final_host==0,"final context memory empty");
        ensure(argc==2 && trace(argv[1])==0,"write complete VMM trace");
        std::cout<<"{\"passed\":true,\"checks\":"<<checks<<",\"page_bytes\":"<<g
          <<",\"mechanism_creates\":"<<mechanism_creates<<",\"mechanism_releases\":"<<mechanism_releases
          <<",\"owned_peak\":"<<c->owned_peak<<",\"host_peak\":"<<c->host_peak
          <<",\"final_owned\":"<<final_owned<<",\"final_host\":"<<final_host<<"}\n";
    }catch(const std::exception& e){
        if(argc==2)if(auto p=dlsym(RTLD_DEFAULT,"live_page_trace"))reinterpret_cast<int(*)(const char*)>(p)(argv[1]);
        std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;
    }
}
