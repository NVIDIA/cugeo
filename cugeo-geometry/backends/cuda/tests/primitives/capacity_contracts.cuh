// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test-only logical extents and unused-capacity checks through the real bridge.
// Included after the small Buffer/request/run/read helpers in contracts.cu.
namespace capacity_contracts {
constexpr uint64_t poison=0xa5a5a5a5a5a5a5a5ull;
constexpr uint64_t padding=19;

void fill(Buffer& buffer,cudaStream_t stream) {
    CUDA(cudaMemsetAsync(buffer.p,0xa5,buffer.bytes,stream));
}
void upload(Buffer& buffer,const std::vector<uint64_t>& values,bool initialized_tail,cudaStream_t stream) {
    if(initialized_tail) fill(buffer,stream);
    if(!values.empty()) CUDA(cudaMemcpyAsync(buffer.p,values.data(),values.size()*8,cudaMemcpyHostToDevice,stream));
}
void tail(const Buffer& buffer,uint64_t begin,cudaStream_t stream) {
    // Only call for initialized buffers. The other input-tail lane deliberately
    // stays uninitialized so Compute Sanitizer initcheck detects dependent reads.
    const auto values=read(buffer,buffer.bytes/8,stream);
    for(uint64_t i=begin;i<values.size();++i) REQUIRE(values[i]==poison);
}
void equal_prefix(const Buffer& buffer,const std::vector<uint64_t>& expected,cudaStream_t stream) {
    REQUIRE(read(buffer,expected.size(),stream)==expected);
}

unsigned extent(const cugeo_geometry_cuda_primitive_context& c,uint64_t n,bool initialized_tail,unsigned pattern=0) {
    const auto stream=static_cast<cudaStream_t>(c.stream);
    std::vector<uint64_t> keys(n),rows(n),heads(n),scan(n),selected;
    const uint64_t extremes[]={0,UINT64_MAX,uint64_t(INT64_MAX),uint64_t(INT64_MIN),7,7};
    uint64_t sum=0;
    for(uint64_t i=0;i<n;++i) {
        keys[i]=extremes[(n-i)%6]; rows[i]=i;
        heads[i]=pattern==1 ? 0 : pattern==2 ? 1 : i%7==0;
        scan[i]=sum; if(heads[i]) { ++sum; selected.push_back(i); }
    }
    // The declared spans include spare capacity; count alone bounds live rows.
    // Radix input and row-ID input tails remain uninitialized in one lane. Its
    // alternate buffers are output-poisoned in both lanes.
    Buffer input((n+padding)*8),output((n+padding)*8),values((n+padding)*8),alternate((n+padding)*8);
    upload(input,keys,initialized_tail,stream); upload(values,rows,initialized_tail,stream);
    fill(output,stream); fill(alternate,stream);
    auto r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,n,64);
    r.input=input.span(); r.output=output.span(); r.values_input=values.span(); r.values_output=alternate.span();
    const auto selector=run(c,r); REQUIRE(selector<=1);
    std::stable_sort(rows.begin(),rows.end(),[&](uint64_t a,uint64_t b) { return keys[a]<keys[b]; });
    std::vector<uint64_t> sorted(n); for(uint64_t i=0;i<n;++i) sorted[i]=keys[rows[i]];
    equal_prefix(selector ? output : input,sorted,stream);
    equal_prefix(selector ? alternate : values,rows,stream);
    tail(output,n,stream); tail(alternate,n,stream);
    if(initialized_tail) { tail(input,n,stream); tail(values,n,stream); }

    upload(input,keys,initialized_tail,stream); fill(output,stream);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64,n,64);
    r.input=input.span(); r.output=output.span();
    const auto key_selector=run(c,r); REQUIRE(key_selector<=1);
    equal_prefix(key_selector ? output : input,sorted,stream);
    tail(output,n,stream); if(initialized_tail) tail(input,n,stream);

    upload(input,heads,initialized_tail,stream); fill(output,stream);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,n); r.input=input.span(); r.output=output.span(); run(c,r);
    equal_prefix(output,scan,stream); tail(output,n,stream);
    equal_prefix(input,heads,stream); if(initialized_tail) tail(input,n,stream);

    Buffer scalar((2+padding)*8); fill(scalar,stream); fill(output,stream);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64,n); r.input=input.span(); r.output=output.span();
    r.values_output=scalar.span(); run(c,r);
    REQUIRE(read(scalar,1,stream)[0]==sum); tail(scalar,1,stream);
    equal_prefix(output,selected,stream); tail(output,sum,stream);
    equal_prefix(input,heads,stream); if(initialized_tail) tail(input,n,stream);

    fill(scalar,stream);
    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_REDUCE_CHECKED_U64,n); r.input=input.span(); r.output=scalar.span(); run(c,r);
    REQUIRE(read(scalar,2,stream)==std::vector<uint64_t>({sum,0})); tail(scalar,2,stream);
    equal_prefix(input,heads,stream); if(initialized_tail) tail(input,n,stream);

    r=request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,n); r.input=input.span(); r.output=input.span(); run(c,r);
    equal_prefix(input,scan,stream); if(initialized_tail) tail(input,n,stream);
    return n>1 ? (1u<<selector)|(1u<<key_selector) : 0;
}
void run_all(const cugeo_geometry_cuda_primitive_context& c) {
    std::vector<uint64_t> extents{0};
    for(unsigned bit=0;bit<=16;++bit) {
        const uint64_t power=uint64_t(1)<<bit;
        extents.insert(extents.end(),{power-1,power,power+1});
    }
    std::sort(extents.begin(),extents.end()); extents.erase(std::unique(extents.begin(),extents.end()),extents.end());
    unsigned selectors=0;
    for(auto n:extents) for(bool initialized:{false,true}) selectors|=extent(c,n,initialized);
    // Empty compaction and fully selected output are distinct initialization
    // obligations; mixed fixtures alone cannot establish these endpoints.
    for(unsigned pattern:{1u,2u}) for(auto n:{uint64_t(0),uint64_t(1),uint64_t(257)})
        for(bool initialized:{false,true}) selectors|=extent(c,n,initialized,pattern);
    REQUIRE(selectors==3); // Pinned CCCL/sm89 matrix must exercise both live buffers.
    std::printf("primitive capacity matrix: %zu extents (all powers 1..65536 +/-1), two tail lanes, 12 selection endpoints, radix selectors mask=%u: PASS\n",extents.size(),selectors);
}
}
