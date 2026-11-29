// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "support.cuh"
#include "import.cuh"
#include <iostream>

namespace codec=metadata_encoding;
using namespace experiment;
namespace {
uint64_t descriptor_cases=0,rejected=0,device_cases=0,checked_bytes=0,failure_drains=0;
template<class Function>void reject(Function call){bool failed=false;try{call();}catch(const std::runtime_error&){failed=true;}require(failed,"invalid contract accepted");++rejected;}
void host_contracts(){
    for(uint64_t n:{0,1,2,3,15,16,17,31,32,33,8191,8192,8193,65535,65536,65537})
    for(unsigned alignment:{0,1,3,7})for(unsigned pattern:{0,1,2}){
        std::array<std::vector<unsigned char>,6> values;std::array<codec::Span,6> spans{};
        for(unsigned f=0;f<6;++f){const auto width=f<3?8:1;const auto bytes=n*width;values[f].resize(bytes+alignment+1);auto* p=values[f].data()+alignment;
            for(uint64_t i=0;i<n;++i){if(f<3){uint64_t v=UINT64_MAX-7+(f+3)*i;if(pattern==1)v^=i%7;if(pattern==2&&n>2&&i+1==n)v^=19;std::memcpy(p+8*i,&v,8);}
                else p[i]=static_cast<unsigned char>(pattern==1?i%4:(pattern==2&&n>1&&i+1==n?61:f+2));}
            spans[f]={static_cast<codec::Field>(f),p,bytes,reinterpret_cast<void*>(0x10000000ULL+f*0x4000000ULL),bytes,n};
        }
        for(uint64_t threshold:{0,65536})for(uint64_t slice:{8,31,4096,1048576}){
            cooperative::State state(spans,threshold);while(!state.done()){const auto consumed=state.advance(slice);require(consumed&&consumed<=slice,"slice progress/bound differs");}
            codec::Stats expected{};
            for(unsigned f=0;f<6;++f){const auto item=codec::recognize(spans[f],threshold,expected);require(std::memcmp(&item,&state.parameters.items[f],sizeof(item))==0,"resumed descriptor differs from frozen recognition");}
            require(expected.scanned_bytes==state.stats.scanned_bytes&&expected.encoded_fields==state.stats.encoded_fields&&expected.materialized_bytes==state.stats.materialized_bytes&&expected.encoded_value_bytes==state.stats.encoded_value_bytes,"resumed accounting differs");++descriptor_cases;
        }
    }
    uint64_t values[3]={0,1,2};std::array<codec::Span,6> good{};
    for(unsigned f=0;f<6;++f)good[f]={static_cast<codec::Field>(f),values,24,reinterpret_cast<void*>(0x10000000ULL+f*0x4000000ULL),24,3};
    for(unsigned which=0;which<8;++which){auto bad=good;
        if(which==0)bad[0].count=UINT64_MAX;
        if(which==1){bad[0].source=reinterpret_cast<void*>(1);bad[5].source_bytes=0;}
        if(which==2)bad[0].source=nullptr;
        if(which==3)bad[0].source=reinterpret_cast<void*>(UINTPTR_MAX-7);
        if(which==4)bad[0].destination=reinterpret_cast<void*>(UINTPTR_MAX-7);
        if(which==5)bad[0].destination=reinterpret_cast<void*>(0x10000001);
        if(which==6)bad[1].destination=bad[0].destination;
        if(which==7)bad[5].field=codec::Field::States;
        reject([&]{cooperative::State state(bad,0);});
    }
    cooperative::State state(good,0);reject([&]{state.advance(0);});reject([&]{state.advance(7);});
}
void device_contracts(){
    Stream stream;constexpr uint64_t rows=65537,capacity_vertices=521,stage_size=512;
    std::vector<uint64_t> coordinates(capacity_vertices*4);const uint64_t patterns[]={0,UINT64_C(0x8000000000000000),1,UINT64_C(0x8000000000000001),UINT64_C(0x0010000000000000),UINT64_C(0x7fefffffffffffff),UINT64_C(0x7ff0000000000000),UINT64_C(0x7ff8000000001234)};
    for(uint64_t i=0;i<coordinates.size();++i)coordinates[i]=patterns[i%8]^(i%13==0?uint64_t(i):0);
    std::vector<int64_t> keys(rows);std::vector<uint8_t> validity(rows);for(uint64_t i=0;i<rows;++i){keys[i]=int64_t(i)^INT64_MIN;validity[i]=i%2;}
    std::array<std::vector<unsigned char>,6> values;std::array<codec::Span,6> spans{};
    uint64_t logical=sx::layout_bytes({capacity_vertices*16+64,rows*8+64,rows+64,rows*8+64,rows*8+64,rows*8+64,rows+64,rows+64,rows+64});
    const auto baseline=residency();require(baseline<device_cap,"private baseline exceeds cap");sx::DeviceArena retained,scratch;
    const auto gran=sx::DeviceArena::granularity(0),physical=sx::round_up(logical,gran);require(physical+gran<=device_cap-baseline,"private reservation exceeds cap");
    retained.reserve(logical,physical,0);scratch.reserve(stage_size,gran,0);
    auto* xy_bytes=retained.allocate<unsigned char>(capacity_vertices*16+64);auto* xy=reinterpret_cast<uint64_t*>(xy_bytes+16);
    auto* key_bytes=retained.allocate<unsigned char>(rows*8+64);auto* output_keys=reinterpret_cast<int64_t*>(key_bytes+16);
    auto* valid_bytes=retained.allocate<unsigned char>(rows+64);auto* output_valid=valid_bytes+16;auto* stage=scratch.allocate<unsigned char>(stage_size);
    std::array<unsigned char*,6> metadata{};
    for(unsigned f=0;f<6;++f){const auto bytes=rows*(f<3?8:1);metadata[f]=retained.allocate<unsigned char>(bytes+64);values[f].resize(bytes+7);
        spans[f]={static_cast<codec::Field>(f),values[f].data()+7,bytes,metadata[f]+16,bytes,rows};}
    auto verify=[&](const void* device,const void* source,uint64_t bytes,uint64_t total){std::vector<unsigned char> got(total);check(cudaMemcpy(got.data(),device,total,cudaMemcpyDeviceToHost));
        if(bytes)require(std::memcmp(got.data()+16,source,bytes)==0,"output active bytes differ");for(uint64_t i=0;i<total;++i)if(i<16||i>=16+bytes)require(got[i]==0xa5,"output canary/spare capacity changed");checked_bytes+=total;};
    // Rebuild each pattern before exercising all three scheduling choices.
    for(unsigned pattern:{0,1,2}){
        for(unsigned f=0;f<6;++f){auto* p=values[f].data()+7;for(uint64_t i=0;i<rows;++i){if(f<3){uint64_t v=UINT64_MAX-9+(f+1)*i;if(pattern==1)v^=i%5;if(pattern==2&&i+1==rows)v^=17;std::memcpy(p+8*i,&v,8);}else p[i]=static_cast<unsigned char>(pattern==1?i%3:(pattern==2&&i+1==rows?7:3));}}
        for(uint64_t vertices:{0,1,17,257,521})for(auto mode:{cooperative::Mode::Raw,cooperative::Mode::Sequential,cooperative::Mode::Cooperative}){
            check(cudaMemsetAsync(retained.phase_storage(),0xa5,retained.physical_bytes(),stream.value));
            const auto result=cooperative::import(reinterpret_cast<const double*>(coordinates.data()),vertices,xy,stage,stage_size,spans,keys.data(),validity.data(),output_keys,output_valid,rows,mode,stream.value,cooperative::Failure::None,stage_size);
            std::vector<uint64_t> expected(vertices*2);for(uint64_t i=0;i<vertices;++i){expected[2*i]=coordinates[4*i];expected[2*i+1]=coordinates[4*i+1];}
            verify(xy_bytes,expected.data(),vertices*16,capacity_vertices*16+64);verify(key_bytes,keys.data(),rows*8,rows*8+64);verify(valid_bytes,validity.data(),rows,rows+64);
            for(unsigned f=0;f<6;++f)verify(metadata[f],spans[f].source,spans[f].source_bytes,spans[f].source_bytes+64);
            require(result.coordinate_bytes==vertices*32&&result.projection_launches==(vertices+15)/16,"coordinate sequence changed");
            if(mode!=cooperative::Mode::Raw){require(result.metadata.scanned_bytes==rows*27,"scan incomplete");require(result.cooperative_scanned_bytes+result.remaining_scanned_bytes==rows*27,"scan phase accounting differs");}
            ++device_cases;
        }
    }
    for(auto mode:{cooperative::Mode::Raw,cooperative::Mode::Sequential,cooperative::Mode::Cooperative})for(auto failure:{cooperative::Failure::AfterCopy,cooperative::Failure::AfterProjection,cooperative::Failure::AfterRecognition}){
        reject([&]{cooperative::import(reinterpret_cast<const double*>(coordinates.data()),17,xy,stage,stage_size,spans,keys.data(),validity.data(),output_keys,output_valid,rows,mode,stream.value,failure,stage_size);});
        require(cudaStreamQuery(stream.value)==cudaSuccess,"failed import leaves outstanding users");++failure_drains;
    }
    reject([&]{cooperative::import(reinterpret_cast<const double*>(coordinates.data()),17,xy,xy,stage_size,spans,keys.data(),validity.data(),output_keys,output_valid,rows,cooperative::Mode::Cooperative,stream.value);});
    require(residency()<=device_cap,"private proof exceeds cap");
}
}
int main(){try{check(cudaSetDevice(0));check(cudaFree(nullptr));host_contracts();device_contracts();std::cout<<"{\"passed\":true,\"scope\":\"private_import_only\",\"descriptor_cases\":"<<descriptor_cases<<",\"rejections\":"<<rejected<<",\"device_cases\":"<<device_cases<<",\"checked_bytes\":"<<checked_bytes<<",\"queued_failure_drains\":"<<failure_drains<<",\"slice_limit\":"<<cooperative::slice_bytes<<",\"stack_state_bytes\":"<<sizeof(cooperative::State)<<"}\n";return 0;}catch(const std::exception& e){std::cerr<<"overlap contracts: "<<e.what()<<'\n';return 1;}}
