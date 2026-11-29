// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Independent stable-sort oracle for the prototype's integer reduction helper.
#include "radix_range.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
uint64_t live_bytes=0, peak_bytes=0, assertions=0, cases=0, checked_pairs=0;
void need(bool yes,const char* why) { ++assertions; if(!yes) throw std::runtime_error(why); }
void check(cudaError_t code) { if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code)); }
struct Device {
    void* pointer=nullptr; size_t bytes;
    explicit Device(size_t n):bytes(std::max<size_t>(n,8)) {
        need(bytes<=(64u<<20)-live_bytes,"private proof owned-device cap");
        check(cudaMalloc(&pointer,bytes)); live_bytes+=bytes; peak_bytes=std::max(peak_bytes,live_bytes);
    }
    Device(const Device&)=delete; Device& operator=(const Device&)=delete;
    ~Device() { if(pointer) {cudaFree(pointer);live_bytes-=bytes;} }
    uint64_t* data() const { return static_cast<uint64_t*>(pointer); }
};
__global__ void variations(const uint64_t* keys,uint64_t n,unsigned long long* out) {
    unsigned long long local=0;
    for(uint64_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        local|=keys[i]^keys[0];
    cugeo_geometry_cuda_radix_range::finish(local,out);
}
uint64_t mix(uint64_t value) {
    value+=0x9e3779b97f4a7c15ull;
    value=(value^(value>>30))*0xbf58476d1ce4e5b9ull;
    value=(value^(value>>27))*0x94d049bb133111ebull;
    return value^(value>>31);
}
uint64_t key(unsigned pattern,uint64_t i,uint64_t n) {
    switch(pattern) {
        case 0:return 0;
        case 1:return UINT64_MAX;
        case 2:return 0xa50000000000007bull|((mix(i)&0x1fffffull)<<12);
        case 3:return mix(i);
        case 4:return i+1==n ? 1ull<<63 : 0;
        case 5:return i+1==n ? 1 : 0xf000000000000000ull;
        case 6:return (i%7)==0 ? 0 : ((i%19)^0x8000000000000000ull);
        default:return (n-i)%13;
    }
}
void one(uint64_t n,unsigned pattern,cudaStream_t stream) {
    std::vector<uint64_t> keys(n),values(n),observed_keys(n),observed_values(n);
    std::vector<std::pair<uint64_t,uint64_t>> expected;
    expected.reserve(n);
    for(uint64_t i=0;i<n;++i) {
        keys[i]=key(pattern,i,n); values[i]=mix(i+0x10203040);
        expected.emplace_back(keys[i],values[i]);
    }
    // Deliberately compare keys only. Values are not ordinal-sorted on ties.
    std::stable_sort(expected.begin(),expected.end(),[](const auto& a,const auto& b){return a.first<b.first;});
    if(!n) { ++cases; return; }
    Device keys_a(n*8),keys_b(n*8),values_a(n*8),values_b(n*8),variation(8);
    auto upload=[&] {
        check(cudaMemcpyAsync(keys_a.data(),keys.data(),n*8,cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(values_a.data(),values.data(),n*8,cudaMemcpyHostToDevice,stream));
    };
    upload(); check(cudaMemsetAsync(variation.pointer,0,8,stream));
    variations<<<std::min<uint64_t>(256,(n+127)/128),128,0,stream>>>(keys_a.data(),n,
        static_cast<unsigned long long*>(variation.pointer));
    check(cudaGetLastError());
    uint64_t observed=0;
    check(cudaMemcpyAsync(&observed,variation.pointer,8,cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    uint64_t wanted=0; for(auto k:keys) wanted|=k^keys[0];
    need(observed==wanted,"device key variation differs from complete host fold");
    uint32_t begin=64,end=0;
    for(uint32_t bit=0;bit<64;++bit) if((wanted>>bit)&1) {begin=std::min(begin,bit);end=bit+1;}
    if(!end) begin=0;
    const auto interval=cugeo_geometry_cuda_radix_range::interval(observed);
    need(interval.begin==begin&&interval.end==end,"interval differs from independent bit enumeration");
    cub::DoubleBuffer<uint64_t> full_keys(keys_a.data(),keys_b.data()),full_values(values_a.data(),values_b.data());
    size_t full_bytes=0;
    check(cub::DeviceRadixSort::SortPairs(nullptr,full_bytes,full_keys,full_values,int64_t(n),0,64,stream));
    Device scratch(full_bytes);
    for(unsigned mode=0;mode<2;++mode) {
        upload();
        cub::DoubleBuffer<uint64_t> sorted_keys(keys_a.data(),keys_b.data()),sorted_values(values_a.data(),values_b.data());
        const auto first=mode ? interval.begin : 0, last=mode ? interval.end : 64;
        size_t requested=0;
        if(last) {
            check(cub::DeviceRadixSort::SortPairs(nullptr,requested,sorted_keys,sorted_values,int64_t(n),first,last,stream));
            need(requested<=full_bytes,"selected interval needs more than admitted full-sort scratch");
            size_t available=full_bytes;
            check(cub::DeviceRadixSort::SortPairs(scratch.pointer,available,sorted_keys,sorted_values,int64_t(n),first,last,stream));
        }
        need(sorted_keys.selector==sorted_values.selector,"key/value double-buffer selector differs");
        check(cudaMemcpyAsync(observed_keys.data(),sorted_keys.Current(),n*8,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(observed_values.data(),sorted_values.Current(),n*8,cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for(uint64_t i=0;i<n;++i) need(observed_keys[i]==expected[i].first&&observed_values[i]==expected[i].second,
            "full/ranged CUB output differs from independent stable ordering");
        checked_pairs+=n;
    }
    ++cases;
}
}
int main() {
    cudaStream_t stream=nullptr;
    try {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        for(uint64_t n:{0ull,1ull,31ull,32ull,33ull,127ull,128ull,129ull,65535ull,65536ull,100000ull,1000000ull}) {
            for(unsigned pattern=0;pattern<8;++pattern) {
                one(n,pattern,stream); need(live_bytes==0,"private proof allocation leaked across cases");
            }
        }
        check(cudaStreamDestroy(stream)); stream=nullptr;
        need(cases==96,"missing sort contract cases");
        std::cout<<"{\"passed\":true,\"cases\":"<<cases<<",\"assertions\":"<<assertions
            <<",\"checked_pairs\":"<<checked_pairs<<",\"peak_owned_device_bytes\":"<<peak_bytes
            <<",\"final_owned_device_bytes\":"<<live_bytes<<",\"nondefault_stream\":true}\n";
        return 0;
    } catch(const std::exception& error) {
        if(stream) {cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}
        std::cerr<<error.what()<<'\n'; return 1;
    }
}
