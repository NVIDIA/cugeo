// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "group_dictionary.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <iomanip>
#include <iostream>
#include <link.h>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
uint64_t assertions=0,cases=0,checked_rows=0,live=0,peak=0;
uint64_t sampled_rejections=0,device_rejections=0,selections=0;
uint64_t verified_masks=0,verified_rows=0;
void need(bool okay,const char* why) {++assertions;if(!okay)throw std::runtime_error(why);}
void check(cudaError_t code) {if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));}
struct Device {
    void* pointer=nullptr;size_t bytes;
    explicit Device(size_t n):bytes(std::max<size_t>(n,8)) {
        need(bytes<=(64u<<20)-live,"private device cap exceeded");
        check(cudaMalloc(&pointer,bytes));live+=bytes;peak=std::max(peak,live);
    }
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
    void release() {if(pointer){check(cudaFree(pointer));pointer=nullptr;live-=bytes;}}
    ~Device(){if(pointer){cudaFree(pointer);live-=bytes;}}
};
using Key=std::pair<bool,int64_t>;
Key input(unsigned pattern,uint64_t i,uint64_t n) {
    switch(pattern) {
        case 0:return {false,INT64_MAX};
        case 1:return {true,INT64_MIN};
        case 2:return i%16 ? Key{true,int64_t(i%16)-8} : Key{false,INT64_MIN};
        case 3:return {true,int64_t(i%17)-8};
        case 4:return {true,i>=128 ? INT64_MAX : int64_t(i%3)};
        case 5:return i+1==n ? Key{true,INT64_MIN} : Key{false,INT64_MAX};
        case 6: {
            const int64_t values[5]={INT64_MIN,-1,0,7,INT64_MAX};
            return i%7<5 ? Key{true,values[i%7]} : Key{false,INT64_MIN};
        }
        default:return {true,i+1==n && n>128 ? INT64_MAX : int64_t((n-i)%16)};
    }
}
void one(uint64_t n,unsigned pattern,cudaStream_t stream) {
    std::vector<int64_t> keys(n);
    std::vector<uint8_t> valid(n);
    std::map<Key,uint64_t> domain;
    for(uint64_t i=0;i<n;++i) {
        const auto k=input(pattern,i,n);keys[i]=k.second;valid[i]=k.first;
        domain.emplace(Key{k.first,k.first ? k.second : 0},0);
    }
    uint64_t ordinal=0;for(auto& entry:domain)entry.second=ordinal++;
    // All-NULL input deliberately supplies no readable host key pointer.
    const auto dictionary=cugeo_geometry_cuda_group_dictionary::sample(pattern==0 ? nullptr : keys.data(),valid.data(),n);
    std::map<Key,unsigned> sample_domain;
    for(uint64_t i=0;i<std::min<uint64_t>(n,128);++i)
        sample_domain.emplace(Key{valid[i]!=0,valid[i] ? keys[i] : 0},0);
    need(dictionary.eligible==(sample_domain.size()<=16),"sample eligibility differs from independent map");
    if(!dictionary.eligible){++sampled_rejections;++cases;return;}
    need(dictionary.count==sample_domain.size(),"sample key count differs");
    unsigned j=0;
    for(const auto& entry:sample_domain) {
        need(dictionary.valid[j]==entry.first.first && dictionary.keys[j]==entry.first.second,"sample key ordering differs");++j;
    }
    const uint64_t canary=UINT64_C(0xa5a5a5a5a5a5a5a5);
    const int64_t key_canary=INT64_C(0x5a5a5a5a5a5a5a5a);
    const uint8_t valid_canary=0x6d;
    Device dk(n*8),dv(n),dc((n+2)*8),dg(18*8),dgv(18),du(4);
    std::vector<uint64_t> codes(n+2,canary);
    std::vector<int64_t> group_keys(18,key_canary);
    std::vector<uint8_t> group_valid(18,valid_canary);
    // In the all-NULL cases device key storage remains uninitialized. Initcheck
    // therefore observes any accidental invalid-payload read in the kernel.
    if(n && pattern!=0)check(cudaMemcpyAsync(dk.pointer,keys.data(),n*8,cudaMemcpyHostToDevice,stream));
    if(n)check(cudaMemcpyAsync(dv.pointer,valid.data(),n,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(dc.pointer,codes.data(),codes.size()*8,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(dg.pointer,group_keys.data(),18*8,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(dgv.pointer,group_valid.data(),18,cudaMemcpyHostToDevice,stream));
    check(cudaMemsetAsync(du.pointer,0,4,stream));
    cugeo_geometry_cuda_group_dictionary::encode<<<std::max<uint64_t>(1,std::min<uint64_t>(256,(n+127)/128)),128,0,stream>>>(
        static_cast<int64_t*>(dk.pointer),static_cast<uint8_t*>(dv.pointer),n,dictionary,
        static_cast<uint64_t*>(dc.pointer)+1,static_cast<int64_t*>(dg.pointer)+1,
        static_cast<uint8_t*>(dgv.pointer)+1,static_cast<int*>(du.pointer));
    check(cudaGetLastError());
    int unknown=-1;
    check(cudaMemcpyAsync(codes.data(),dc.pointer,codes.size()*8,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(group_keys.data(),dg.pointer,18*8,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(group_valid.data(),dgv.pointer,18,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(&unknown,du.pointer,4,cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    const bool rejected=domain.size()!=sample_domain.size();
    need(unknown==int(rejected),"full verification missed or invented an unseen key");
    if(rejected)++device_rejections;else ++selections;
    need(codes.front()==canary && codes.back()==canary,"code tail overwritten");
    for(unsigned index=0;index<18;++index) {
        if(index && index<=dictionary.count) {
            need(group_keys[index]==dictionary.keys[index-1] && group_valid[index]==dictionary.valid[index-1],"published dictionary differs");
        } else need(group_keys[index]==key_canary && group_valid[index]==valid_canary,"group tail overwritten");
    }
    ordinal=0;for(auto& entry:sample_domain)entry.second=ordinal++;
    for(uint64_t i=0;i<n;++i) {
        const Key key{valid[i]!=0,valid[i] ? keys[i] : 0};
        const auto found=sample_domain.find(key);
        const auto expected=found==sample_domain.end() ? dictionary.count : found->second;
        need(codes[i+1]==expected,"original-row group code differs");
        if(!rejected)need(codes[i+1]==domain.at(key),"accepted grouping differs from full CPU map");
        ++checked_rows;
    }
    // Reset the outputs so values from the preceding pass cannot hide missing writes.
    std::fill(codes.begin(),codes.end(),canary);
    std::fill(group_keys.begin(),group_keys.end(),key_canary);
    std::fill(group_valid.begin(),group_valid.end(),valid_canary);
    check(cudaMemcpyAsync(dc.pointer,codes.data(),codes.size()*8,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(dg.pointer,group_keys.data(),18*8,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(dgv.pointer,group_valid.data(),18,cudaMemcpyHostToDevice,stream));
    check(cudaMemsetAsync(du.pointer,0,4,stream));
    cugeo_geometry_cuda_group_dictionary::encode_verified<<<std::max<uint64_t>(1,std::min<uint64_t>(256,(n+127)/128)),128,0,stream>>>(
        static_cast<int64_t*>(dk.pointer),static_cast<uint8_t*>(dv.pointer),n,dictionary,
        static_cast<uint64_t*>(dc.pointer)+1,static_cast<int64_t*>(dg.pointer)+1,
        static_cast<uint8_t*>(dgv.pointer)+1,static_cast<unsigned*>(du.pointer));
    check(cudaGetLastError()); unsigned observed=0,wanted_mask=0;
    for(const auto& entry:domain) {
        const auto found=sample_domain.find(entry.first);
        wanted_mask|=found==sample_domain.end() ? 65536u : (1u<<found->second);
    }
    check(cudaMemcpyAsync(&observed,du.pointer,4,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(codes.data(),dc.pointer,codes.size()*8,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(group_keys.data(),dg.pointer,18*8,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(group_valid.data(),dgv.pointer,18,cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    need(observed==wanted_mask,"SDK observed membership mask differs from full independent domain");
    need(codes.front()==canary && codes.back()==canary,"SDK code tail overwritten");
    for(unsigned index=0;index<18;++index) {
        if(index && index<=dictionary.count)
            need(group_keys[index]==dictionary.keys[index-1] && group_valid[index]==dictionary.valid[index-1],"SDK published dictionary differs");
        else need(group_keys[index]==key_canary && group_valid[index]==valid_canary,"SDK group tail overwritten");
    }
    for(uint64_t i=0;i<n;++i) {
        const Key key{valid[i]!=0,valid[i] ? keys[i] : 0};
        const auto found=sample_domain.find(key);
        need(codes[i+1]==(found==sample_domain.end() ? dictionary.count : found->second),"SDK original-row group code differs");
        ++verified_rows;
    }
    ++verified_masks;
    du.release();dgv.release();dg.release();dc.release();dv.release();dk.release();
    need(live==0,"private device ownership remains");++cases;
}
}
int main() {
    cudaStream_t stream=nullptr;
    try {
        check(cudaSetDevice(0));check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        for(uint64_t n:{0ull,1ull,31ull,32ull,33ull,127ull,128ull,129ull,65535ull,65536ull,65537ull,1000000ull})
            for(unsigned pattern=0;pattern<8;++pattern)one(n,pattern,stream);
        check(cudaStreamDestroy(stream));stream=nullptr;
        need(cases==96 && verified_masks==cases-sampled_rejections && verified_rows==checked_rows
            && sampled_rejections && device_rejections && selections && live==0,"incomplete proof domain");
        std::cout<<"{\"passed\":true,\"cases\":"<<cases<<",\"assertions\":"<<assertions
            <<",\"checked_rows\":"<<checked_rows<<",\"sampled_rejections\":"<<sampled_rejections
            <<",\"device_rejections\":"<<device_rejections<<",\"selections\":"<<selections
            <<",\"verified_masks\":"<<verified_masks<<",\"verified_rows\":"<<verified_rows
            <<",\"peak_device_bytes\":"<<peak<<",\"final_device_bytes\":"<<live<<",\"loaded_images\":[";
        std::vector<std::string> images;
        dl_iterate_phdr([](dl_phdr_info* info,size_t,void* opaque) {
            if(info->dlpi_name && info->dlpi_name[0]=='/')
                static_cast<std::vector<std::string>*>(opaque)->emplace_back(info->dlpi_name);
            return 0;
        },&images);
        for(size_t i=0;i<images.size();++i){if(i)std::cout<<',';std::cout<<std::quoted(images[i]);}
        std::cout<<"]}\n";
        return 0;
    } catch(const std::exception& error) {
        if(stream)cudaStreamDestroy(stream);
        std::cerr<<error.what()<<'\n';return 1;
    }
}
