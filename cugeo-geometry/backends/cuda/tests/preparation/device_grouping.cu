// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Complete prepared codes and groups against an independent host map. Private
// hints deliberately disagree with device data; the following unhinted call
// also proves that scoped proposals do not leak into another preparation.
#include "runtime/query_internal.h"
#include "preparation/device_input.h"
#include "preparation/group_order.h"
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
using cugeo_geometry_cuda::runtime::Drain;
using cugeo_geometry_cuda::runtime::RunContext;
using cugeo_geometry_cuda::runtime::RunScope;
using cugeo_geometry_cuda::runtime::upload;
using sx::check;
using sx::layout_bytes;
#include <iostream>
#include <vector>
#include "sanitizer_budget.h"
#include "grouping_trace.h"

namespace proof {
using Key=std::pair<bool,int64_t>;
uint64_t checks=0,cases=0,checked_rows=0,checked_groups=0,selected=0,full_grouping=0,singleton=0,empty=0;
void expect(bool value,const char* why) {++checks;if(!value)throw std::runtime_error(why);}
struct Stream {
    cudaStream_t value=nullptr;
    Stream(){check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~Stream(){cudaStreamDestroy(value);}
};
struct Fixture {
    sx::DeviceArena owner;
    cugeo_geometry_cuda_rt_zones z{};
    std::vector<int64_t> keys;
    std::vector<uint8_t> valid;
    std::map<Key,uint64_t> domain;
    Fixture(uint64_t n,unsigned pattern,cudaStream_t stream):keys(n,9),valid(n,1) {
        std::vector<double> coordinates(n*20);
        std::vector<uint64_t> row_parts(n+1),part_rings(n+1),ring_coordinates(n+1);
        std::vector<uint8_t> states(n,2),families(n,3),dimensions(n);
        const double xy[10]={0,0,2,0,2,2,0,2,0,0};
        for(uint64_t i=0;i<n;++i) {
            for(unsigned j=0;j<5;++j) {coordinates[20*i+4*j]=xy[2*j];coordinates[20*i+4*j+1]=xy[2*j+1];}
            row_parts[i+1]=part_rings[i+1]=i+1;ring_coordinates[i+1]=5*(i+1);
            if(pattern==0) {valid[i]=0;keys[i]=INT64_MAX;}
            if(pattern==1) {valid[i]=i%16!=0;keys[i]=i%16==1 ? INT64_MIN : i%16==2 ? INT64_MAX : int64_t(i%16)-8;}
            if(pattern==2) keys[i]=int64_t(i%17)-8;
            if(pattern==3) keys[i]=i<128 ? 0 : int64_t(i);
            if(pattern==9) keys[i]=9+int64_t(i%2);
            domain.emplace(Key{valid[i]!=0,valid[i] ? keys[i] : 0},0);
        }
        uint64_t code=0;for(auto& item:domain)item.second=code++;
        z.rows=z.parts=z.rings=n;z.vertices=n*5;z.identity={2,0,2,0,1,4326};
        owner.reserve(sx::layout_bytes({n*160,(n+1)*8,(n+1)*8,(n+1)*8,n,n,n,n*8,n}),64ull<<20,0);
        RunContext context;context.stream=stream;RunScope scope(context);Drain drain;cugeo_geometry_cuda_rt_query_stats stats{};
        #define INPUT(field,type,source) {auto* p=owner.allocate<type>(source.size());upload(p,source.data(),source.size(),stats);z.field=p;}
        INPUT(coordinates,double,coordinates);INPUT(row_parts,uint64_t,row_parts);INPUT(part_rings,uint64_t,part_rings);
        INPUT(ring_coordinates,uint64_t,ring_coordinates);INPUT(states,uint8_t,states);INPUT(families,uint8_t,families);
        INPUT(dimensions,uint8_t,dimensions);INPUT(ids,int64_t,keys);INPUT(id_valid,uint8_t,valid);
        #undef INPUT
    }
};
void one(uint64_t n,unsigned pattern,cudaStream_t stream) {
    Fixture f(n,pattern,stream);
    auto dictionary=cugeo_geometry_cuda_group_dictionary::sample(pattern==0 ? nullptr : f.keys.data(),f.valid.data(),n);
    if(pattern>=4) {
        dictionary={};dictionary.count=1;dictionary.keys[0]=9;dictionary.valid[0]=1;
        if(pattern==4 || pattern==7 || pattern==9) {dictionary.count=2;dictionary.valid[1]=1;dictionary.keys[1]=10;}
        if(pattern==5) dictionary.keys[0]=10;
        if(pattern==7) dictionary.keys[1]=9;
        if(pattern==8) dictionary.count=17;
        if(pattern==9) std::swap(dictionary.keys[0],dictionary.keys[1]);
        if(pattern==10) dictionary.valid[0]=2;
        if(pattern==11) dictionary.valid[0]=0;
        if(pattern==12) dictionary.count=0;
    }
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(2ull<<30),128,32768};
    for(bool hinted:{true,false}) {
        cugeo_geometry_cuda_rt_query_session* raw=nullptr;cugeo_geometry_cuda_rt_query_stats stats{};uint64_t copied=0;
        const auto* hint=hinted && pattern!=6 ? &dictionary : nullptr;
        preparation_test::SanitizerBudget budget;
        preparation_test::GroupingTrace trace;
        const auto status=hinted
            ? cugeo_geometry_cuda::preparation::prepare_device(&f.z,&options,stream,nullptr,&raw,&stats,&copied,hint)
            : cugeo_geometry_cuda_rt_prepare_zones_stream(&f.z,&options,stream,nullptr,&raw,&stats,&copied);
        const auto observed=trace.finish();
        budget.finish();
        if(status)throw std::runtime_error(cugeo_geometry_cuda_rt_query_error());
        std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> session(raw,cugeo_geometry_cuda_rt_release_zones);
        expect(session && session->groups==f.domain.size(),"stale hint published a missing or unused group");
        expect(stats.planned_peak>=stats.runtime_baseline&&stats.planned_peak-stats.runtime_baseline<=options.memory_cap,"prepared device grouping exceeded admitted capacity");
        expect(stats.h2d_bytes==0,"device grouping read host geometry");
        using Strategy=preparation_test::GroupingStrategy;
        const bool fast=hinted && n>=65536 && pattern<2;
        const auto expected=n==0 ? Strategy::Empty : n==1 ? Strategy::Singleton :
            fast ? Strategy::Dictionary : Strategy::Generic;
        const auto strategy=observed.strategy();
        expect(strategy==expected,"device grouping did not execute the required strategy");
        expect(!observed.increasing(),"an unproposed device grouping used the increasing strategy");
        selected+=strategy==Strategy::Dictionary;full_grouping+=strategy==Strategy::Generic;
        singleton+=strategy==Strategy::Singleton;empty+=strategy==Strategy::Empty;
        std::vector<uint64_t> codes(n);std::vector<int64_t> keys(session->groups);std::vector<uint8_t> valid(session->groups);
        if(n)check(cudaMemcpyAsync(codes.data(),session->codes,n*8,cudaMemcpyDeviceToHost,stream));
        if(session->groups) {
            check(cudaMemcpyAsync(keys.data(),session->group_keys,keys.size()*8,cudaMemcpyDeviceToHost,stream));
            check(cudaMemcpyAsync(valid.data(),session->group_valid,valid.size(),cudaMemcpyDeviceToHost,stream));
        }
        check(cudaStreamSynchronize(stream));
        for(const auto& item:f.domain) {
            const auto code=item.second;
            expect(valid[code]==item.first.first && (!valid[code] || keys[code]==item.first.second),"prepared group table differs from independent domain");
            ++checked_groups;
        }
        for(uint64_t i=0;i<n;++i) {
            expect(codes[i]==f.domain.at(Key{f.valid[i]!=0,f.valid[i] ? f.keys[i] : 0}),"prepared original-row code differs from independent map");
            ++checked_rows;
        }
        ++cases;
    }
}
}
#include "increasing_groups.cuh"
int main() {
    try {
        check(cudaSetDevice(0));check(cudaFree(nullptr));proof::Stream stream;
        for(uint64_t n:{0ull,1ull,129ull,65535ull,65536ull,65537ull})for(unsigned p=0;p<13;++p) {
            try {proof::one(n,p,stream.value);}catch(...) {std::cerr<<"rows="<<n<<" pattern="<<p<<": ";throw;}
        }
        proof::expect(proof::cases!=0 && proof::selected!=0 && proof::full_grouping!=0
            && proof::singleton!=0 && proof::empty!=0,
            "device hint integration did not observe every grouping strategy");
        increasing_proof::run(stream.value);
        std::cout<<"{\"passed\":true,\"cases\":"<<proof::cases<<",\"selected\":"<<proof::selected
                 <<",\"full_grouping\":"<<proof::full_grouping<<",\"singleton\":"<<proof::singleton<<",\"empty\":"<<proof::empty
                 <<",\"checked_rows\":"<<proof::checked_rows<<",\"checked_groups\":"<<proof::checked_groups
                 <<",\"assertions\":"<<proof::checks<<",\"sanitizer_budget\":"<<preparation_test::budget_json()<<",\"qualification\":false}\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
