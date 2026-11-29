// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "recognition.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace codec=metadata_encoding;
namespace {
using Clock=std::chrono::steady_clock;
constexpr uint64_t cap=512ULL<<20;
double ms(Clock::time_point start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
uint64_t checked_add(uint64_t a,uint64_t b){codec::require(b<=UINT64_MAX-a,"host byte sum overflow");return a+b;}
uint64_t rounded(uint64_t n){return checked_add(n,4095)&~uint64_t(4095);}
uint64_t hash(const void* pointer,uint64_t count){uint64_t h=14695981039346656037ULL;auto* p=static_cast<const unsigned char*>(pointer);for(uint64_t i=0;i<count;++i){h^=p[i];h*=1099511628211ULL;}return h;}
void same(const Measurement& a,const Measurement& b){
    codec::require(std::memcmp(&a.parameters,&b.parameters,sizeof(a.parameters))==0,"descriptor bits differ");
    codec::require(a.stats.scanned_bytes==b.stats.scanned_bytes&&a.stats.materialized_bytes==b.stats.materialized_bytes
        &&a.stats.encoded_value_bytes==b.stats.encoded_value_bytes&&a.stats.encoded_fields==b.stats.encoded_fields,"recognition accounting differs");
}
Spans spans(const std::array<const void*,6>& source,const std::array<uint64_t,6>& counts){
    Spans result{};for(unsigned i=0;i<6;++i){const auto bytes=codec::product(counts[i],i<3?8:1);
        // Non-owning descriptor-only addresses: recognition never submits or
        // dereferences a device destination. Each declared span is disjoint.
        result[i]={static_cast<codec::Field>(i),source[i],bytes,reinterpret_cast<void*>(0x10000000ULL+i*0x4000000ULL),bytes,counts[i]};
    }return result;
}
void contracts(){
    uint64_t cases=0,rejections=0;
    for(uint64_t n:{0,1,2,3,15,16,17,31,32,33,8191,8192,8193,65535,65536,65537})
    for(unsigned offset:{0,1,3,7,15,31})for(unsigned pattern:{0,1,2}){
        std::array<std::vector<unsigned char>,6> storage;std::array<const void*,6> source{};
        for(unsigned i=0;i<6;++i){storage[i].resize(n*(i<3?8:1)+offset+1);auto* p=storage[i].data()+offset;source[i]=p;
            for(uint64_t j=0;j<n;++j){if(i<3){uint64_t v=UINT64_MAX-7+(i+3)*j;if(pattern==1)v^=j%7;if(pattern==2&&n>2&&j+1==n)v^=19;std::memcpy(p+8*j,&v,8);}
                else p[j]=static_cast<unsigned char>(pattern==1?j%4:(pattern==2&&n>1&&j+1==n?61:i+2));}
        }
        auto input=spans(source,{n,n,n,n,n,n});
        for(uint64_t threshold:{0,65536}){auto a=recognize_sse2(input,threshold),b=recognize_avx2(input,threshold);same(a,b);++cases;}
    }
    uint64_t values[3]={UINT64_MAX-1,1,4};std::array<const void*,6> source{};source.fill(values);auto good=spans(source,{3,3,3,3,3,3});
    for(unsigned which=0;which<9;++which){auto bad=good;
        if(which==0)bad[0].count=UINT64_MAX;
        if(which==1){bad[0].source=reinterpret_cast<void*>(1);bad[5].source_bytes=0;}
        if(which==2)bad[0].source=nullptr;
        if(which==3)bad[0].source=reinterpret_cast<void*>(UINTPTR_MAX-7);
        if(which==4)bad[0].destination=reinterpret_cast<void*>(UINTPTR_MAX-7);
        if(which==5)bad[0].destination=reinterpret_cast<void*>(0x10000001);
        if(which==6)bad[1].destination=bad[0].destination;
        if(which==7)bad[5].field=codec::Field::States;
        if(which==8)bad[0].field=static_cast<codec::Field>(99);
        std::string errors[2];for(unsigned v=0;v<2;++v)try{(v?recognize_avx2:recognize_sse2)(bad,0);}catch(const std::runtime_error& e){errors[v]=e.what();}
        codec::require(!errors[0].empty()&&errors[0]==errors[1],"invalid contract status/message differs");++rejections;
    }
    std::cout<<"{\"passed\":true,\"AVX2_admitted\":true,\"descriptor_comparisons\":"<<cases<<",\"exact_error_comparisons\":"<<rejections<<",\"CUDA_calls\":0}\n";
}
struct Buffer{
    std::unique_ptr<void,decltype(&std::free)> pointer{nullptr,std::free};uint64_t bytes=0,physical=0;
    void allocate(uint64_t n){bytes=n;physical=rounded(n);pointer.reset(std::aligned_alloc(4096,physical));codec::require(bool(pointer),"host allocation failed");}
};
struct Fixture{
    std::map<std::string,Buffer> buffers;uint64_t physical=0;
    Fixture(const std::string& input,const std::string& layout){std::ifstream data(input,std::ios::binary),spec(layout);codec::require(bool(data)&&bool(spec),"missing frozen input");
        std::string name;uint64_t count;while(spec>>name>>count){Buffer b;codec::require(checked_add(physical,rounded(count))<=cap,"host fixture exceeds cap");b.allocate(count);physical+=b.physical;
            data.read(static_cast<char*>(b.pointer.get()),count);codec::require(uint64_t(data.gcount())==count,"truncated fixture");codec::require(buffers.emplace(name,std::move(b)).second,"duplicate field");}
        codec::require(buffers.size()==12&&data.peek()==std::char_traits<char>::eof(),"fixture extent differs");}
    const void* get(const char* name,uint64_t bytes)const{const auto& b=buffers.at(name);codec::require(b.bytes==bytes,"fixture field extent differs");return b.pointer.get();}
};
struct Case{
    std::string name;Spans input;std::array<Buffer,6> owned;uint64_t physical=0;
    Measurement expected;std::array<uint64_t,6> hashes{};
};
Case make_case(const Fixture& fixture,unsigned kind){
    Case c;c.name=std::array<const char*,4>{"original_1m","heterogeneous_1m","last_mismatch_1m","original_1k_prefix"}[kind];
    const uint64_t n=kind==3?1024:1000000;
    const std::array<const char*,6> names{"row_parts","part_rings","ring_coordinates","region_states","region_families","region_dimensions"};
    std::array<const void*,6> source{};std::array<uint64_t,6> counts{n+1,n+1,n+1,n,n,n};
    for(unsigned f=0;f<6;++f){source[f]=fixture.get(names[f],f<3?8000008:1000000);const auto bytes=counts[f]*(f<3?8:1);
        if(kind==1||kind==2){c.owned[f].allocate(bytes);c.physical+=c.owned[f].physical;std::memcpy(c.owned[f].pointer.get(),source[f],bytes);auto* p=static_cast<unsigned char*>(c.owned[f].pointer.get());source[f]=p;
            if(kind==2)p[bytes-1]^=1;else for(uint64_t i=0;i<counts[f];++i){if(f<3){uint64_t v=(f==2?5:1)*i+i%2;std::memcpy(p+8*i,&v,8);}else p[i]=static_cast<unsigned char>(f==3?i%3:(f==4?(i%2?6:3):i%4));}}
        c.hashes[f]=hash(source[f],bytes);
    }
    c.input=spans(source,counts);c.expected=recognize_sse2(c.input,65536);same(c.expected,recognize_avx2(c.input,65536));
    codec::require(c.expected.stats.encoded_fields==(kind==0?6:0),"frozen field selection differs");return c;
}
__attribute__((noinline)) void common_prefix(void* destination,const void* source,uint64_t bytes){
    std::memcpy(destination,source,bytes);
    // Make the entire destination observable to the compiler without adding a
    // second cache treatment or timing a checksum in the recognition call.
    asm volatile("" : : "r"(destination) : "memory");
}
void emit(const Measurement& m,const Case& c,const char* policy,int iteration,bool avx,double treatment_ms){
    std::cout<<"{\"case\":\""<<c.name<<"\",\"policy\":\""<<policy<<"\",\"iteration\":"<<iteration<<",\"phase\":\""<<(iteration?"warm":"first_after_readiness")<<"\",\"variant\":\""<<(avx?"avx2":"sse2")
        <<"\",\"complete_recognition_ms\":"<<m.stats.complete_ms<<",\"recognition_ms\":"<<m.stats.recognition_ms<<",\"common_treatment_ms\":"<<treatment_ms
        <<",\"scanned_bytes\":"<<m.stats.scanned_bytes<<",\"encoded_fields\":"<<m.stats.encoded_fields<<",\"field_ms\":[";
    for(unsigned i=0;i<6;++i){if(i)std::cout<<',';std::cout<<m.field_ms[i];}std::cout<<"],\"items\":[";
    for(unsigned i=0;i<6;++i){if(i)std::cout<<',';const auto& item=m.parameters.items[i];std::cout<<'['<<item.destination<<','<<item.count<<','<<item.first<<','<<item.step<<','<<item.width<<','<<item.encoded<<']';}std::cout<<"]}";
}
}
int main(int argc,char** argv){try{
    __builtin_cpu_init();codec::require(!std::getenv("CUGEO_GEOMETRY_CUDA_SIMD_FORCE_UNAVAILABLE")&&__builtin_cpu_supports("avx2"),"AVX2 unavailable: experiment not executed");
    if(argc==2&&std::string(argv[1])=="--contracts"){contracts();return 0;}
    std::string input,layout;int process=0,warm=30;
    for(int i=1;i<argc;++i){codec::require(i+1<argc,"missing argument");const std::string key=argv[i],value=argv[++i];
        if(key=="--input")input=value;else if(key=="--layout")layout=value;else if(key=="--process")process=std::stoi(value);else if(key=="--warm-samples")warm=std::stoi(value);else throw std::runtime_error("unknown argument");}
    codec::require(!input.empty()&&!layout.empty()&&warm>=0,"explicit frozen fixture required");
    auto start=Clock::now();Fixture fixture(input,layout);const auto fixture_ms=ms(start);
    start=Clock::now();std::array<Case,4> cases{make_case(fixture,0),make_case(fixture,1),make_case(fixture,2),make_case(fixture,3)};
    Buffer prefix;prefix.allocate(160000000);uint64_t host_bytes=fixture.physical+prefix.physical;for(const auto& c:cases)host_bytes+=c.physical;codec::require(host_bytes<=cap,"complete host reservation exceeds cap");
    const auto setup_ms=ms(start);const auto* coordinates=fixture.get("region_coordinates",160000000);
    std::cout<<std::setprecision(12)<<"{\"passed\":true,\"AVX2_admitted\":true,\"CUDA_calls\":0,\"process\":"<<process<<",\"warm_pairs_per_case_policy\":"<<warm<<",\"host_payload_cap\":"<<cap<<",\"host_reserved_payload_bytes\":"<<host_bytes
        <<",\"fixture_load_ms\":"<<fixture_ms<<",\"common_setup_ms\":"<<setup_ms<<",\"samples\":[";
    bool comma=false;for(unsigned policy=0;policy<2;++policy)for(int iteration=0;iteration<=warm;++iteration)for(const auto& c:cases)for(unsigned order=0;order<2;++order){
        const bool avx=(process+iteration+order)%2;const auto function=avx?recognize_avx2:recognize_sse2;start=Clock::now();
        if(policy==0)common_prefix(prefix.pointer.get(),coordinates,160000000);else same(function(c.input,65536),c.expected);
        const auto treatment_ms=ms(start);auto result=function(c.input,65536);same(result,c.expected);
        if(comma){std::cout<<',';}
        comma=true;emit(result,c,policy==0?"stream_prefix":"immediate_repeat",iteration,avx,treatment_ms);
    }
    std::cout<<"],\"source_fnv64_before_and_after\":[";comma=false;
    for(const auto& c:cases)for(unsigned i=0;i<6;++i){const auto actual=hash(c.input[i].source,c.input[i].source_bytes);codec::require(actual==c.hashes[i],"source metadata changed");if(comma)std::cout<<',';comma=true;std::cout<<actual;}
    start=Clock::now();for(auto& c:cases)for(auto& b:c.owned)b.pointer.reset();prefix.pointer.reset();fixture.buffers.clear();const auto cleanup_ms=ms(start);
    std::cout<<"],\"common_cleanup_ms\":"<<cleanup_ms<<"}\n";return 0;
}catch(const std::exception& e){std::cerr<<"metadata SIMD: "<<e.what()<<'\n';return 1;}}
