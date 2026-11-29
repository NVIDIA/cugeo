// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// N09: real asynchronous ownership and caller-ordered scratch reuse. This
// executable links the production bridge directly; it does not emulate CUB.
#include "bridge.h"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
void require(bool ok,const char* expression,int line) {
    if(!ok) throw std::runtime_error(std::string("line ")+std::to_string(line)+": "+expression);
}
#define REQUIRE(x) require(bool(x),#x,__LINE__)
#define CUDA(x) REQUIRE((x)==cudaSuccess)
struct Buffer {
    void* data=nullptr; uint64_t bytes;
    explicit Buffer(uint64_t n):bytes(n) { CUDA(cudaMalloc(&data,std::max(uint64_t(1),n))); }
    ~Buffer() { if(data) cudaFree(data); }
    Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
    cugeo_geometry_cuda_primitive_span span() const { return {data,bytes}; }
};
struct Stream {
    cudaStream_t value=nullptr;
    Stream() { CUDA(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { if(value) cudaStreamDestroy(value); }
};
struct Event {
    cudaEvent_t value=nullptr;
    Event() { CUDA(cudaEventCreateWithFlags(&value,cudaEventDisableTiming)); }
    ~Event() { if(value) cudaEventDestroy(value); }
};
struct Coverage {
    unsigned radix_calls=0,selector_mask=0,alias_rejections=0,ordered_calls=0;
} coverage;
std::string active_case;
cugeo_geometry_cuda_primitive_request request(unsigned operation,uint64_t n,unsigned begin=0,unsigned end=0) {
    cugeo_geometry_cuda_primitive_request r{}; r.struct_size=sizeof(r);r.operation=operation;r.count=n;r.begin_bit=begin;r.end_bit=end;return r;
}
cugeo_geometry_cuda_primitive_requirements query(const cugeo_geometry_cuda_primitive_context& c,const cugeo_geometry_cuda_primitive_request& r) {
    cugeo_geometry_cuda_primitive_requirements q{}; REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&r,&q)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);return q;
}
void upload(const Buffer& destination,const std::vector<uint64_t>& values,cudaStream_t stream) {
    REQUIRE(values.size()*8<=destination.bytes);
    CUDA(cudaMemcpyAsync(destination.data,values.data(),values.size()*8,cudaMemcpyHostToDevice,stream));
}
std::vector<uint64_t> read(cugeo_geometry_cuda_primitive_span source,uint64_t count,cudaStream_t stream) {
    std::vector<uint64_t> values(count);
    CUDA(cudaMemcpyAsync(values.data(),source.data,count*8,cudaMemcpyDeviceToHost,stream));
    CUDA(cudaStreamSynchronize(stream));return values;
}
uint64_t bits(uint64_t key,unsigned begin,unsigned end) {
    const auto width=end-begin;
    return width==64 ? key : (key>>begin)&((UINT64_C(1)<<width)-1);
}
std::vector<uint64_t> keys(uint64_t n,unsigned begin,unsigned end) {
    std::vector<uint64_t> result(n);
    const uint64_t mask=end-begin==64 ? UINT64_MAX : ((UINT64_C(1)<<(end-begin))-1)<<begin;
    for(uint64_t i=0;i<n;++i) {
        // Keep distinct bits outside the selected range; a correct permutation
        // must preserve the whole key and paired row ID, not just masked bits.
        const uint64_t noise=(i*UINT64_C(0x9e3779b97f4a7c15))^UINT64_C(0xdabadabac001cafe);
        result[i]=(noise&~mask)|(((n-i)%19<<begin)&mask);
    }
    return result;
}
void verify_radix(const cugeo_geometry_cuda_primitive_context& c,const cugeo_geometry_cuda_primitive_request& r,
                  uint32_t selector,const std::vector<uint64_t>& original) {
    REQUIRE(selector<=1);coverage.selector_mask|=1u<<selector;
    std::vector<uint64_t> order(original.size());std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](uint64_t a,uint64_t b) {
        return bits(original[a],r.begin_bit,r.end_bit)<bits(original[b],r.begin_bit,r.end_bit);
    });
    const auto stream=static_cast<cudaStream_t>(c.stream);
    const auto got=read(selector ? r.output:r.input,r.count,stream);
    const auto rows=read(selector ? r.values_output:r.values_input,r.count,stream);
    for(uint64_t i=0;i<r.count;++i) REQUIRE(rows[i]==order[i] && got[i]==original[order[i]]);
}
void radix_ranges(const cugeo_geometry_cuda_primitive_context& c) {
    const auto stream=static_cast<cudaStream_t>(c.stream);
    const unsigned ranges[][2]={{0,1},{1,2},{3,11},{17,33},{32,64},{63,64},{0,64}};
    for(uint64_t n:{uint64_t(33),uint64_t(4097),uint64_t(65537)}) for(const auto& range:ranges) {
        active_case="radix n="+std::to_string(n)+" bits="+std::to_string(range[0])+":"+std::to_string(range[1]);
        auto original=keys(n,range[0],range[1]);std::vector<uint64_t> rows(n);std::iota(rows.begin(),rows.end(),0);
        Buffer a(n*8),b(n*8),va(n*8),vb(n*8);
        upload(a,original,stream);upload(va,rows,stream);
        CUDA(cudaMemsetAsync(b.data,0xa5,b.bytes,stream));CUDA(cudaMemsetAsync(vb.data,0x5a,vb.bytes,stream));
        auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,n,range[0],range[1]);
        r.input=a.span();r.output=b.span();r.values_input=va.span();r.values_output=vb.span();
        auto q=query(c,r);Buffer scratch(q.scratch_bytes);uint32_t selected=UINT32_MAX;
        REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selected)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
        // A selector is host metadata available at submission, not a device read.
        REQUIRE(selected<=1);++coverage.radix_calls;
        CUDA(cudaStreamSynchronize(stream));verify_radix(c,r,selected,original);
        // Both key/value buffers remain owned until completion. CUB is expressly
        // allowed to overwrite either; only the published selector is consumed.
    }
    REQUIRE(coverage.selector_mask==3);
}
void alias_contracts(const cugeo_geometry_cuda_primitive_context& c) {
    active_case="radix and scan live-span aliases";
    constexpr uint64_t n=257,bytes=n*8;
    auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,n,0,64);
    const auto q=query(c,r);Buffer slab(4*(bytes+8)),scratch(std::max(q.scratch_bytes,bytes+256));
    cugeo_geometry_cuda_primitive_span separate[4];
    for(unsigned i=0;i<4;++i) separate[i]={static_cast<char*>(slab.data)+i*(bytes+8),bytes+8};
    auto set=[&](const cugeo_geometry_cuda_primitive_span (&spans)[4]) {
        r.input=spans[0];r.output=spans[1];r.values_input=spans[2];r.values_output=spans[3];
    };
    auto reject=[&]() {
        uint32_t selected=UINT32_MAX;
        REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selected)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
        REQUIRE(selected==UINT32_MAX);++coverage.alias_rejections;
    };
    for(unsigned i=0;i<4;++i) for(unsigned j=i+1;j<4;++j) {
        cugeo_geometry_cuda_primitive_span test[4];std::copy(separate,separate+4,test);test[j]=test[i];set(test);reject();
        std::copy(separate,separate+4,test);test[j]={static_cast<char*>(test[i].data)+8,bytes};set(test);reject();
    }
    for(unsigned i=0;i<4;++i) {
        cugeo_geometry_cuda_primitive_span test[4];std::copy(separate,separate+4,test);test[i]={scratch.data,bytes};set(test);reject();
    }
    set(separate);REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    for(const auto range:std::vector<std::pair<unsigned,unsigned>>{{0,0},{9,8},{63,65},{64,64}}) {
        auto invalid=r;invalid.begin_bit=range.first;invalid.end_bit=range.second;
        cugeo_geometry_cuda_primitive_requirements unused{};REQUIRE(cugeo_geometry_cuda_primitive_query(&c,&invalid,&unused)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    }
    // Touching endpoints are disjoint: all four spans reside in one allocation,
    // yet have independent capacities. A pointer-identity-only check is wrong.
    auto original=keys(n,0,64);std::vector<uint64_t> rows(n);std::iota(rows.begin(),rows.end(),0);
    const auto stream=static_cast<cudaStream_t>(c.stream);
    CUDA(cudaMemsetAsync(slab.data,0,slab.bytes,stream));
    CUDA(cudaMemcpyAsync(r.input.data,original.data(),bytes,cudaMemcpyHostToDevice,stream));
    CUDA(cudaMemcpyAsync(r.values_input.data,rows.data(),bytes,cudaMemcpyHostToDevice,stream));
    uint32_t selected=UINT32_MAX;REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch.span(),&selected)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    ++coverage.radix_calls;CUDA(cudaStreamSynchronize(stream));verify_radix(c,r,selected,original);
    auto scan=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,n);scan.input=separate[0];scan.output={separate[0].data,bytes};
    const auto scan_q=query(c,scan);Buffer scan_scratch(scan_q.scratch_bytes);
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&c,&scan,scan_scratch.span(),nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    ++coverage.alias_rejections; // Same pointer, unequal capacities is not exact in-place.
}
__global__ void delayed_inputs(uint64_t* heads,uint64_t* key,uint64_t* row,uint64_t n) {
    const auto i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) {
        heads[i]=(i%127==0 || i%257==0);row[i]=i;
        constexpr uint64_t mask=UINT64_C(255)<<3;
        const auto noise=(i*UINT64_C(0x9e3779b97f4a7c15))^UINT64_C(0xdabadabac001cafe);
        key[i]=(noise&~mask)|(((n-i)%19<<3)&mask);
    }
}
void event_ordered_reuse(const cugeo_geometry_cuda_primitive_context& context) {
    active_case="delayed A-to-B-to-A event-ordered scratch reuse";
    constexpr uint64_t n=65537;
    Stream first,second;auto a=context,b=context;a.stream=first.value;b.stream=second.value;
    std::vector<uint64_t> heads(n),original=keys(n,3,11);
    for(uint64_t i=0;i<n;++i) heads[i]=(i%127==0 || i%257==0);
    Buffer input(n*8),scan_output(n*8),selected_rows(n*8),selected_count(8);
    Buffer key_a(n*8),key_b(n*8),value_a(n*8),value_b(n*8);
    // Initialized but incorrect inputs make a hidden/default-stream dispatch
    // observable: the real producer is deliberately queued after the gate.
    CUDA(cudaMemsetAsync(input.data,0,input.bytes,first.value));
    CUDA(cudaMemsetAsync(key_a.data,0,key_a.bytes,first.value));
    CUDA(cudaMemsetAsync(value_a.data,0xff,value_a.bytes,first.value));
    CUDA(cudaMemsetAsync(scan_output.data,0xa5,scan_output.bytes,first.value));
    CUDA(cudaMemsetAsync(selected_rows.data,0xa5,selected_rows.bytes,first.value));
    CUDA(cudaMemsetAsync(selected_count.data,0xa5,8,first.value));
    CUDA(cudaMemsetAsync(key_b.data,0xa5,key_b.bytes,first.value));
    CUDA(cudaMemsetAsync(value_b.data,0xa5,value_b.bytes,first.value));
    auto scan=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,n);scan.input=input.span();scan.output=scan_output.span();
    auto radix=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,n,3,11);
    radix.input=key_a.span();radix.output=key_b.span();radix.values_input=value_a.span();radix.values_output=value_b.span();
    auto select=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64,n);
    select.input=input.span();select.output=selected_rows.span();select.values_output=selected_count.span();
    const auto qa=query(a,scan),qb=query(b,radix),qc=query(a,select);
    Buffer scratch(std::max({qa.scratch_bytes,qb.scratch_bytes,qc.scratch_bytes}));
    // CUDA's first-use lazy module loading can wait for outstanding work.
    // Establish module readiness before deliberately blocking a producer. The
    // first failed unprimed fixture is retained in evidence; this warmup does
    // not replace any event dependency or change the bridge's implementation.
    delayed_inputs<<<unsigned((n+255)/256),256,0,first.value>>>(
        static_cast<uint64_t*>(input.data),static_cast<uint64_t*>(key_a.data),static_cast<uint64_t*>(value_a.data),n);
    CUDA(cudaGetLastError());
    uint32_t warm_selector=UINT32_MAX;
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&a,&scan,scratch.span(),nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&a,&radix,scratch.span(),&warm_selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&a,&select,scratch.span(),nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    CUDA(cudaStreamSynchronize(first.value));REQUIRE(warm_selector<=1);++coverage.radix_calls;
    CUDA(cudaMemsetAsync(input.data,0,input.bytes,first.value));
    CUDA(cudaMemsetAsync(key_a.data,0,key_a.bytes,first.value));
    CUDA(cudaMemsetAsync(value_a.data,0xff,value_a.bytes,first.value));
    for(const auto* buffer:{&scan_output,&selected_rows,&selected_count,&key_b,&value_b})
        CUDA(cudaMemsetAsync(buffer->data,0xa5,buffer->bytes,first.value));
    Event first_done,second_done,all_done;cugeo::geometry::cuda::test_support::StreamGate gate(first.value);
    REQUIRE(gate.wait_entered());REQUIRE(gate.held());
    delayed_inputs<<<unsigned((n+255)/256),256,0,first.value>>>(
        static_cast<uint64_t*>(input.data),static_cast<uint64_t*>(key_a.data),static_cast<uint64_t*>(value_a.data),n);
    CUDA(cudaGetLastError());
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&a,&scan,scratch.span(),nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    CUDA(cudaEventRecord(first_done.value,first.value));
    CUDA(cudaStreamWaitEvent(second.value,first_done.value,0));
    uint32_t selector=UINT32_MAX;
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&b,&radix,scratch.span(),&selector)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    REQUIRE(selector<=1);CUDA(cudaEventRecord(second_done.value,second.value));
    CUDA(cudaStreamWaitEvent(first.value,second_done.value,0));
    REQUIRE(cugeo_geometry_cuda_primitive_execute(&a,&select,scratch.span(),nullptr)==CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    CUDA(cudaEventRecord(all_done.value,first.value));
    REQUIRE(gate.held());
    REQUIRE(cudaEventQuery(first_done.value)==cudaErrorNotReady);
    REQUIRE(cudaEventQuery(second_done.value)==cudaErrorNotReady);
    REQUIRE(cudaEventQuery(all_done.value)==cudaErrorNotReady);
    gate.open();CUDA(cudaEventSynchronize(all_done.value));
    CUDA(cudaStreamSynchronize(second.value));REQUIRE(!gate.expired());
    const auto scanned=read(scan_output.span(),n,first.value);
    std::vector<uint64_t> expected;uint64_t sum=0;
    for(uint64_t i=0;i<n;++i) { REQUIRE(scanned[i]==sum);if(heads[i]) {++sum;expected.push_back(i);} }
    REQUIRE(read(selected_count.span(),1,first.value)[0]==sum);
    REQUIRE(read(selected_rows.span(),sum,first.value)==expected);
    verify_radix(b,radix,selector,original);++coverage.radix_calls;coverage.ordered_calls+=3;
    // Scratch and every double-buffer owner leave scope only after both streams'
    // event-ordered work and all consumers complete. No global/device fence is
    // used to manufacture safety between the three primitive submissions.
}
}
int main() {
    try {
        CUDA(cudaSetDevice(0));CUDA(cudaFree(nullptr));CUcontext current=nullptr;
        REQUIRE(cuCtxGetCurrent(&current)==CUDA_SUCCESS && current);
        Stream stream;cugeo_geometry_cuda_primitive_context c{sizeof(c),CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER,0,0,current,stream.value};
        radix_ranges(c);alias_contracts(c);event_ordered_reuse(c);
        std::printf("{\"passed\":true,\"radix_calls\":%u,\"selector_mask\":%u,\"alias_rejections\":%u,\"delayed_event_ordered_calls\":%u,\"explicit_warmup_calls\":3,\"public_sdk_admission_exercised\":false}\n",coverage.radix_calls,coverage.selector_mask,coverage.alias_rejections,coverage.ordered_calls);
        return 0;
    } catch(const std::exception& error) {std::fprintf(stderr,"primitive lifetime failure [%s]: %s\n",active_case.c_str(),error.what());return 1;}
}
