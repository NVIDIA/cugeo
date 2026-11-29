// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bridge.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); std::exit(1); } } while(0)
#define CUDA(x) REQUIRE((x)==cudaSuccess)
extern "C" int primitive_c_abi_host_test(void);
struct Buffer {
    void* p=nullptr; uint64_t bytes;
    explicit Buffer(uint64_t n):bytes(n) { if(n) CUDA(cudaMalloc(&p,n)); }
    ~Buffer() { if(p) cudaFree(p); }
    cugeo_geometry_cuda_primitive_span span() const { return {p,bytes}; }
};
cugeo_geometry_cuda_primitive_request request(unsigned op,uint64_t n,unsigned bits=0) {
    cugeo_geometry_cuda_primitive_request r{}; r.struct_size=sizeof(r); r.operation=op; r.count=n; r.end_bit=bits; return r;
}
uint32_t run(const cugeo_geometry_cuda_primitive_context& c,cugeo_geometry_cuda_primitive_request r) {
    uint32_t selector=0;
    cugeo_geometry_cuda_primitive_requirements q{}; REQUIRE(!cugeo_geometry_cuda_primitive_query(&c,&r,&q));
    REQUIRE(q.scratch_alignment==256); Buffer scratch(q.scratch_bytes);
    REQUIRE(!cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selector));
    CUDA(cudaStreamSynchronize(static_cast<cudaStream_t>(c.stream)));
    return selector;
}
std::vector<uint64_t> read(const Buffer& b,uint64_t n,cudaStream_t s) {
    std::vector<uint64_t> out(n);
    if(n) CUDA(cudaMemcpyAsync(out.data(),b.p,n*8,cudaMemcpyDeviceToHost,s));
    CUDA(cudaStreamSynchronize(s)); return out;
}
#include "capacity_contracts.cuh"
void primitive_tests(const cugeo_geometry_cuda_primitive_context& c) {
    const auto stream=static_cast<cudaStream_t>(c.stream);
    uint32_t selector=0;
    for (const uint64_t n : {uint64_t(0),uint64_t(1),uint64_t(17),uint64_t(257),uint64_t(65537)}) {
        std::vector<uint64_t> keys(n),rows(n),heads(n);
        for(uint64_t i=0;i<n;++i) { keys[i]=i%23==0 ? UINT64_MAX : (n-i)%37; rows[i]=i; heads[i]=i%129==0; }
        Buffer in(n*8),out(n*8),values(n*8),vout(n*8),total(16);
        if(n) { CUDA(cudaMemcpyAsync(in.p,keys.data(),n*8,cudaMemcpyHostToDevice,stream)); CUDA(cudaMemcpyAsync(values.p,rows.data(),n*8,cudaMemcpyHostToDevice,stream)); }
        auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,n,64);
        r.input=in.span(); r.output=out.span(); r.values_input=values.span(); r.values_output=vout.span(); selector=run(c,r);
        const auto got=read(selector ? out : in,n,stream),order=read(selector ? vout : values,n,stream);
        std::stable_sort(rows.begin(),rows.end(),[&](uint64_t a,uint64_t b) { return keys[a]<keys[b]; });
        for(uint64_t i=0;i<n;++i) REQUIRE(got[i]==keys[rows[i]] && order[i]==rows[i]);

        if(n) CUDA(cudaMemcpyAsync(in.p,keys.data(),n*8,cudaMemcpyHostToDevice,stream));
        r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64,n,64);
        r.input=in.span(); r.output=out.span(); selector=run(c,r);
        auto expected_keys=keys;
        std::sort(expected_keys.begin(),expected_keys.end());
        REQUIRE(read(selector ? out : in,n,stream)==expected_keys);
        if(n==257) {
            if(n) CUDA(cudaMemcpyAsync(in.p,keys.data(),n*8,cudaMemcpyHostToDevice,stream));
            r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64,n,51);
            r.input=in.span(); r.output=out.span(); selector=run(c,r);
            constexpr uint64_t mask=(UINT64_C(1)<<51)-1;
            expected_keys=keys;
            std::stable_sort(expected_keys.begin(),expected_keys.end(),
                [mask](uint64_t a,uint64_t b) { return (a&mask)<(b&mask); });
            REQUIRE(read(selector ? out : in,n,stream)==expected_keys);
        }

        if(n) CUDA(cudaMemcpyAsync(in.p,heads.data(),n*8,cudaMemcpyHostToDevice,stream));
        r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,n); r.input=in.span(); r.output=out.span(); run(c,r);
        const auto scan=read(out,n,stream); uint64_t sum=0;
        for(uint64_t i=0;i<n;++i) { REQUIRE(scan[i]==sum); sum+=heads[i]; }
        r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64,n); r.input=in.span(); r.output=out.span(); r.values_output={total.p,8}; run(c,r);
        REQUIRE(read(total,1,stream)[0]==sum); const auto selected=read(out,sum,stream);
        for(uint64_t i=0;i<sum;++i) REQUIRE(selected[i]==i*129);
        r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_REDUCE_CHECKED_U64,n); r.input=in.span(); r.output=total.span(); run(c,r);
        const auto checked=read(total,2,stream); REQUIRE(checked[0]==sum && !checked[1]);
        r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,n); r.input=in.span(); r.output=in.span(); run(c,r);
        REQUIRE(read(in,n,stream)==scan);
    }
    for (const auto& values : std::vector<std::vector<uint64_t>>{{uint64_t(INT64_MAX),0},{uint64_t(INT64_MAX),1},{UINT64_MAX,0},{uint64_t(INT64_MAX)/2,uint64_t(INT64_MAX)/2,2}}) {
        Buffer in(values.size()*8),out(16); CUDA(cudaMemcpyAsync(in.p,values.data(),in.bytes,cudaMemcpyHostToDevice,stream));
        auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_REDUCE_CHECKED_U64,values.size()); r.input=in.span(); r.output=out.span(); run(c,r);
        const auto got=read(out,2,stream); REQUIRE(got[0]==uint64_t(INT64_MAX)); REQUIRE(got[1]==(values[1]!=0 || values[0]==UINT64_MAX));
    }
    // src/primitives/bridge.h: scan's signed CUB tile-count cap is stricter than the other operations' byte-span ceiling; INT_MAX is not an item-count boundary.
    auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,uint64_t(INT_MAX)+1);
    cugeo_geometry_cuda_primitive_requirements q{}; REQUIRE(!cugeo_geometry_cuda_primitive_query(&c,&r,&q));
    REQUIRE(q.maximum_count>uint64_t(INT_MAX));
    const auto scan_maximum_count=q.maximum_count;
    r.count=scan_maximum_count; REQUIRE(!cugeo_geometry_cuda_primitive_query(&c,&r,&q));
    r.count=scan_maximum_count+1; REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY);

    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64,uint64_t(INT_MAX)+1);
    REQUIRE(!cugeo_geometry_cuda_primitive_query(&c,&r,&q)); REQUIRE(q.maximum_count>uint64_t(INT_MAX));
    const auto select_maximum_count=q.maximum_count;
    REQUIRE(select_maximum_count>scan_maximum_count);
    r.count=select_maximum_count; REQUIRE(!cugeo_geometry_cuda_primitive_query(&c,&r,&q));
    r.count=select_maximum_count+1; REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY);

    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,UINT64_MAX,64); REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64,UINT64_MAX,64); REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,4,64);
    auto foreign=c; foreign.provider^=1; REQUIRE(cugeo_geometry_cuda_primitive_query(&foreign,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_PROVIDER);
    foreign=c; foreign.context=reinterpret_cast<void*>(uintptr_t(1)); REQUIRE(cugeo_geometry_cuda_primitive_query(&foreign,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    REQUIRE(!cugeo_geometry_cuda_primitive_query(&c,&r,&q)); Buffer scratch(q.scratch_bytes),in(32),out(32),vi(32),vo(32);
    r.input=in.span(); r.output=out.span(); r.values_input=vi.span(); r.values_output=vo.span();
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,{scratch.p,q.scratch_bytes-1},&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY);
    r.output={out.p,31}; REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY);
    r.output=in.span(); REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r.output=out.span(); r.values_output={static_cast<char*>(in.p)+8,24};
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selector)!=CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    r.values_output=vo.span(); r.input={scratch.p,32}; REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r.input={reinterpret_cast<void*>(UINTPTR_MAX-7),32}; REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64,4,64);
    REQUIRE(!cugeo_geometry_cuda_primitive_query(&c,&r,&q)); Buffer key_scratch(q.scratch_bytes);
    r.input=in.span(); r.output=out.span();
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,key_scratch.span(),nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,{key_scratch.p,q.scratch_bytes-1},&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY);
    r.output={out.p,31}; REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,key_scratch.span(),&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY);
    r.output=in.span(); REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,key_scratch.span(),&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64,4,0);
    REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64,4,65);
    REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,3); r.input={in.p,24}; r.output={static_cast<char*>(in.p)+8,24};
    REQUIRE(!cugeo_geometry_cuda_primitive_query(&c,&r,&q)); Buffer scan_scratch(q.scratch_bytes);
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scan_scratch.span(),&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
}

void sequence_tests(const cugeo_geometry_cuda_primitive_context& c) {
    const auto stream=static_cast<cudaStream_t>(c.stream);
    for (const uint64_t n : {uint64_t(1),uint64_t(17),uint64_t(65537)}) {
        for (const uint64_t first : {uint64_t(0),uint64_t(7),UINT64_MAX-3}) {
            Buffer out(n*8); CUDA(cudaMemsetAsync(out.p,0xff,out.bytes,stream));
            auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64,n); r.output=out.span(); r.first=first;
            cugeo_geometry_cuda_primitive_requirements q{}; REQUIRE(!cugeo_geometry_cuda_primitive_query(&c,&r,&q)); REQUIRE(!q.scratch_bytes);
            REQUIRE(!cugeo_geometry_cuda_primitive_execute(&c,&r,{nullptr,0},nullptr));
            const auto got=read(out,n,stream);
            for(uint64_t i=0;i<n;++i) REQUIRE(got[i]==first+i);
        }
    }
    auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64,0); r.first=5;
    REQUIRE(!cugeo_geometry_cuda_primitive_execute(&c,&r,{nullptr,0},nullptr));
    CUDA(cudaStreamSynchronize(stream)); CUDA(cudaGetLastError());
    Buffer out(40),in(32);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64,4); r.output={out.p,31};
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,{nullptr,0},nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY);
    r.output={nullptr,32}; REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,{nullptr,0},nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r.output={static_cast<char*>(out.p)+4,32}; REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,{nullptr,0},nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r.output=out.span(); r.end_bit=64;
    cugeo_geometry_cuda_primitive_requirements q{}; REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,{nullptr,0},nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,4); r.input=in.span(); r.output=out.span(); r.first=1;
    REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64+1,4); r.output=out.span();
    REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64,UINT64_MAX); REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY);
    CUDA(cudaGetLastError());
}
// src/primitives/bridge.h, Pending errors: request/context rejection preserves a pending recoverable CUDA error; selector, alias and span refusals follow the sizing query that consumes it.
void pending_error_tests(const cugeo_geometry_cuda_primitive_context& c) {
    const auto stream=static_cast<cudaStream_t>(c.stream);
    const auto refuse_allocation=[] {
        void* unused=nullptr;
        REQUIRE(cudaMalloc(&unused,SIZE_MAX/2)==cudaErrorMemoryAllocation);
    };
    constexpr uint64_t n=257;
    std::vector<uint64_t> keys(n),rows(n);
    for(uint64_t i=0;i<n;++i) { keys[i]=(n-i)%37; rows[i]=i; }
    Buffer in(n*8),out(n*8),values(n*8),vout(n*8);
    CUDA(cudaMemcpyAsync(in.p,keys.data(),n*8,cudaMemcpyHostToDevice,stream));
    CUDA(cudaMemcpyAsync(values.p,rows.data(),n*8,cudaMemcpyHostToDevice,stream));
    auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,n,64);
    r.input=in.span(); r.output=out.span(); r.values_input=values.span(); r.values_output=vout.span();
    cugeo_geometry_cuda_primitive_requirements q{};
    refuse_allocation();
    REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    REQUIRE(q.scratch_bytes && cudaGetLastError()==cudaSuccess);
    Buffer scratch(q.scratch_bytes); uint32_t selector=0;
    refuse_allocation();
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    REQUIRE(cudaGetLastError()==cudaSuccess);
    CUDA(cudaStreamSynchronize(stream));
    const auto got=read(selector ? out : in,n,stream),order=read(selector ? vout : values,n,stream);
    std::stable_sort(rows.begin(),rows.end(),[&](uint64_t a,uint64_t b) { return keys[a]<keys[b]; });
    for(uint64_t i=0;i<n;++i) REQUIRE(got[i]==keys[rows[i]] && order[i]==rows[i]);

    refuse_allocation();
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    REQUIRE(cudaGetLastError()==cudaSuccess);

    auto foreign=c; foreign.provider^=1;
    refuse_allocation();
    REQUIRE(cugeo_geometry_cuda_primitive_query(&foreign,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_PROVIDER);
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&foreign,&r,scratch.span(),&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_PROVIDER);
    REQUIRE(cudaGetLastError()==cudaErrorMemoryAllocation);
}
__global__ void fill_ones_u64(uint64_t* p,uint64_t n) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) p[i]=1;
}
// Selection cannot alias input/output, so the boundary probe needs two n*8-byte buffers.
void scan_select_boundary_test(const cugeo_geometry_cuda_primitive_context& c) {
    const auto stream=static_cast<cudaStream_t>(c.stream);
    const uint64_t n=uint64_t(INT_MAX)+4099;
    const uint64_t required=n*8*2+4096;
    size_t free_bytes=0,total_bytes=0; CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));
    const uint64_t safety_margin=uint64_t(4)<<30; // leave 4 GiB for concurrent tenants
    if (free_bytes<required+safety_margin) {
        std::printf("scan_select_boundary_test SKIPPED: %.2f GiB free, need ~%.2f GiB (n=%llu, INT_MAX+4099)\n",
            free_bytes/1073741824.0,required/1073741824.0,(unsigned long long)n);
        return;
    }
    auto check=[&](const Buffer& b,uint64_t index,uint64_t expected) {
        uint64_t got=0; CUDA(cudaMemcpyAsync(&got,static_cast<const char*>(b.p)+index*8,8,cudaMemcpyDeviceToHost,stream));
        CUDA(cudaStreamSynchronize(stream)); REQUIRE(got==expected);
    };
    {
        Buffer input(n*8);
        fill_ones_u64<<<65535,256,0,stream>>>(static_cast<uint64_t*>(input.p),n);
        CUDA(cudaGetLastError());
        auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,n); r.input=input.span(); r.output=input.span();
        run(c,r);
        for (uint64_t index : {uint64_t(0),uint64_t(1),uint64_t(INT_MAX)-2,uint64_t(INT_MAX)-1,
                 uint64_t(INT_MAX),uint64_t(INT_MAX)+1,uint64_t(INT_MAX)+2,n-2,n-1})
            check(input,index,index);
        std::printf("scan_select_boundary_test: scan verified at n=%llu (spot-checked around old INT_MAX=%d)\n",
            (unsigned long long)n,INT_MAX);
    }
    {
        Buffer input(n*8),output(n*8),scalar(8);
        fill_ones_u64<<<65535,256,0,stream>>>(static_cast<uint64_t*>(input.p),n);
        CUDA(cudaGetLastError());
        auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64,n);
        r.input=input.span(); r.output=output.span(); r.values_output=scalar.span();
        run(c,r);
        uint64_t selected_count=0;
        CUDA(cudaMemcpyAsync(&selected_count,scalar.p,8,cudaMemcpyDeviceToHost,stream));
        CUDA(cudaStreamSynchronize(stream));
        // A selected count above INT_MAX exposes accidental narrowing to a signed 32-bit count (src/primitives/bridge.h).
        REQUIRE(selected_count==n);
        for (uint64_t index : {uint64_t(0),uint64_t(1),uint64_t(INT_MAX)-2,uint64_t(INT_MAX)-1,
                 uint64_t(INT_MAX),uint64_t(INT_MAX)+1,uint64_t(INT_MAX)+2,n-2,n-1})
            check(output,index,index);
        std::printf("scan_select_boundary_test: select verified at n=%llu, full 64-bit selected_count=%llu\n",
            (unsigned long long)n,(unsigned long long)selected_count);
    }
}
void profile_primitives(const cugeo_geometry_cuda_primitive_context& c) {
    constexpr uint64_t n=65537;
    Buffer in(n*8),out(n*8),rows(n*8),order(n*8),scalar(16);
    auto stream=static_cast<cudaStream_t>(c.stream);
    CUDA(cudaMemsetAsync(in.p,0,in.bytes,stream)); CUDA(cudaMemsetAsync(rows.p,0,rows.bytes,stream));
    cugeo_geometry_cuda_primitive_request requests[4]={request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,n,64),
        request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,n),request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64,n),request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_REDUCE_CHECKED_U64,n)};
    uint64_t bytes=0;
    for(auto& r:requests) {
        r.input=in.span(); r.output=out.span();
        if(r.operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64) { r.values_input=rows.span(); r.values_output=order.span(); }
        if(r.operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64) r.values_output={scalar.p,8};
        if(r.operation==CUGEO_GEOMETRY_CUDA_PRIMITIVE_REDUCE_CHECKED_U64) r.output=scalar.span();
        cugeo_geometry_cuda_primitive_requirements q{}; REQUIRE(!cugeo_geometry_cuda_primitive_query(&c,&r,&q)); bytes=std::max(bytes,q.scratch_bytes);
    }
    Buffer scratch(bytes); uint32_t selector=0;
    for(const auto& r:requests) REQUIRE(!cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selector));
    CUDA(cudaStreamSynchronize(stream));
    // Only four admitted bridge calls and the explicit caller completion fence
    // are in the capture range. Allocations, uploads and warmup precede it.
    CUDA(cudaProfilerStart());
    for(const auto& r:requests) REQUIRE(!cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selector));
    CUDA(cudaStreamSynchronize(stream)); CUDA(cudaProfilerStop());
    std::printf("profiled four primitive calls with shared admitted scratch %llu bytes\n",(unsigned long long)bytes);
}
int main(int argc,char** argv) {
    REQUIRE(!primitive_c_abi_host_test());
    if(argc==2 && !std::strcmp(argv[1],"--host")) { std::puts("C11 private bridge layout, foreign provider and width admission: PASS"); return 0; }
    CUDA(cudaSetDevice(0)); CUDA(cudaFree(nullptr));
    CUcontext context=nullptr; REQUIRE(cuCtxGetCurrent(&context)==CUDA_SUCCESS);
    cudaStream_t stream; CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cugeo_geometry_cuda_primitive_context c{sizeof(c),CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER,0,0,context,stream};
    if(argc==2 && !std::strcmp(argv[1],"--profile")) { profile_primitives(c); CUDA(cudaStreamDestroy(stream)); return 0; }
    primitive_tests(c); sequence_tests(c); pending_error_tests(c); capacity_contracts::run_all(c); scan_select_boundary_test(c); CUDA(cudaStreamDestroy(stream));
    std::puts("primitive stream/scratch/width/alias/overflow/stability/sequence/pending-error contracts: PASS");
}
