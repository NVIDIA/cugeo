// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_y_key.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using cugeo_geometry_cuda::preparation::point_region_y::MembershipKeyLayout;
using cugeo_geometry_cuda::preparation::point_region_y::domain_bits;
using cugeo_geometry_cuda::preparation::point_region_y::membership_key;
using cugeo_geometry_cuda::preparation::point_region_y::membership_key_edge;
using cugeo_geometry_cuda::preparation::point_region_y::membership_key_layout;
using cugeo_geometry_cuda::preparation::point_region_y::membership_key_segment;

void expect(bool value,const char* message) {
    if (!value) throw std::runtime_error(message);
}

void round_trip(MembershipKeyLayout layout,uint64_t segment,uint64_t edge) {
    uint64_t key=0;
    expect(membership_key(layout,segment,edge,&key),
           "valid membership key was rejected");
    expect(membership_key_segment(layout,key)==segment &&
               membership_key_edge(layout,key)==edge,
           "membership key did not round trip");
}
}

int main() {
    try {
        expect(domain_bits(0)==0 && domain_bits(1)==0 &&
                   domain_bits(2)==1 && domain_bits(3)==2 &&
                   domain_bits(UINT64_MAX)==64,
               "membership domain bit width differs");

        const auto sf1=membership_key_layout(UINT64_C(1)<<27,UINT64_C(1)<<24);
        expect(sf1.valid && sf1.edge_bits==27 && sf1.segment_bits==24 &&
                   sf1.total_bits==51 && sf1.edge_mask==(UINT64_C(1)<<27)-1,
               "SF1 membership key domain differs");
        round_trip(sf1,(UINT64_C(1)<<24)-1,(UINT64_C(1)<<27)-1);

        const auto full=membership_key_layout(UINT64_C(1)<<27,UINT64_C(1)<<37);
        expect(full.valid && full.total_bits==64,
               "exact 64-bit membership domain was rejected");
        uint64_t maximum=0;
        expect(membership_key(full,(UINT64_C(1)<<37)-1,
                              (UINT64_C(1)<<27)-1,&maximum) &&
                   maximum==UINT64_MAX,
               "exact 64-bit membership maximum differs");
        expect(!membership_key_layout(UINT64_C(1)<<27,
                                      (UINT64_C(1)<<37)+1).valid,
               "65-bit membership domain was not rejected");

        const auto edge64=membership_key_layout(UINT64_MAX,1);
        expect(edge64.valid && edge64.edge_bits==64 &&
                   edge64.segment_bits==0 && edge64.edge_mask==UINT64_MAX,
               "64-bit edge-only domain differs");
        round_trip(edge64,0,UINT64_MAX-1);
        expect(!membership_key_layout(UINT64_MAX,2).valid,
               "64-bit edge domain accepted a segment bit");
        const auto segment64=membership_key_layout(1,UINT64_MAX);
        expect(segment64.valid && segment64.edge_bits==0 &&
                   segment64.segment_bits==64,
               "64-bit segment-only domain differs");
        round_trip(segment64,UINT64_MAX-1,0);
        uint64_t rejected=0;
        expect(!membership_key(sf1,UINT64_C(1)<<24,0,&rejected) &&
                   !membership_key(sf1,0,UINT64_C(1)<<27,&rejected) &&
                   !membership_key(membership_key_layout(18,4),0,18,&rejected) &&
                   !membership_key(edge64,0,UINT64_MAX,&rejected),
               "out-of-domain membership key was truncated");

        // Independent oracle: two stable sorts over deliberately scrambled source order.
        std::vector<std::pair<uint64_t,uint64_t>> scattered{
            {3,17},{0,9},{3,2},{1,15},{0,1},{1,4},{3,8},{0,7},{1,3}};
        auto legacy=scattered;
        std::stable_sort(legacy.begin(),legacy.end(),[](const auto& a,const auto& b) {
            return a.second<b.second;
        });
        std::stable_sort(legacy.begin(),legacy.end(),[](const auto& a,const auto& b) {
            return a.first<b.first;
        });
        const auto small=membership_key_layout(18,4);
        std::vector<uint64_t> packed;
        for (const auto& [segment,edge]:scattered) {
            uint64_t key=0;
            expect(membership_key(small,segment,edge,&key),
                   "small membership key was rejected");
            packed.push_back(key);
        }
        std::sort(packed.begin(),packed.end());
        for (std::size_t i=0;i<packed.size();++i)
            expect(legacy[i]==std::pair<uint64_t,uint64_t>{
                       membership_key_segment(small,packed[i]),
                       membership_key_edge(small,packed[i])},
                   "packed-key order differs from legacy stable composition");

        std::cout<<"point-region Y-directory packed key passes\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
