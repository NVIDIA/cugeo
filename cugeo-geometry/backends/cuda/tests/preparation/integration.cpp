// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Independent complete grouped-count oracle: each point is strictly inside
// exactly one disjoint rectangle. Exercise actual host and public SDK paths.
#include "cugeo/geometry/cuda/api.hpp"
#include "../count_rows.hpp"
#include "../../examples/sample_data.h"
#include <algorithm>
#include <climits>
#include <iostream>
#include <map>
#include <memory>
#include <utility>
#include <vector>
#include "sanitizer_budget.h"
#include "grouping_trace.h"

namespace {
using Key=std::pair<bool,int64_t>;
uint64_t cases=0,bags=0,checked_rows=0;
uint64_t million_sdk_retained=0,million_sdk_scratch=0;
uint64_t million_sdk_d2d=0;
uint64_t sdk_dictionary_cases=0,sdk_cub_grouping_cases=0,sdk_singleton_cases=0;
void expect(bool value,const char* why) { if (!value) throw std::runtime_error(why); }
struct Fixture {
    uint64_t rows;
    std::vector<double> points,coordinates;
    std::vector<uint8_t> states,dimensions,families,validity;
    std::vector<uint64_t> row_parts,part_rings,ring_coordinates;
    std::vector<int64_t> keys;
    std::map<Key,int64_t> expected;
    Fixture(uint64_t n,unsigned pattern):rows(n),points(n*4),coordinates(n*20),states(n,2),
        dimensions(n),families(n,3),validity(n),row_parts(n+1),part_rings(n+1),ring_coordinates(n+1),keys(n) {
        for (uint64_t i=0;i<n;++i) {
            const double x=double(i%1024)*2,y=double(i/1024)*2;
            points[4*i]=x+.5; points[4*i+1]=y+.5;
            const double xy[10]={x,y,x+1,y,x+1,y+1,x,y+1,x,y};
            for (unsigned j=0;j<5;++j) {
                coordinates[20*i+4*j]=xy[2*j]; coordinates[20*i+4*j+1]=xy[2*j+1];
            }
            row_parts[i+1]=part_rings[i+1]=i+1; ring_coordinates[i+1]=(i+1)*5;
            if (pattern==0) { validity[i]=0; keys[i]=INT64_MAX; }
            if (pattern==1) {
                validity[i]=i%16!=0;
                keys[i]=i%16==1 ? INT64_MIN : i%16==2 ? INT64_MAX : int64_t(i%16)-8;
            }
            if (pattern==2) { validity[i]=1; keys[i]=int64_t(i%17)-8; }
            if (pattern==3) { validity[i]=1; keys[i]=i<128 ? 0 : int64_t(i); }
            ++expected[Key{validity[i]!=0,validity[i] ? keys[i] : 0}];
        }
    }
    cugeo_geometry_cuda_geometry_desc descriptor(bool region) const {
        auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
        d.kind=region ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT; d.rows=rows; d.vertices=region ? rows*5 : rows;
        d.coordinate_stride_bytes=32; d.coordinates=region ? coordinates.data() : points.data();
        d.coordinates_bytes=d.vertices*32; d.states=states.data(); d.dimensions=dimensions.data();
        d.states_bytes=d.dimensions_bytes=rows;
        d.identity.hi=d.identity.assurance_hi=region ? 2 : 1; d.identity.assurance=1; d.identity.srid=4326;
        if (region) {
            d.parts=d.rings=rows; d.families=families.data(); d.families_bytes=rows;
            d.row_parts=row_parts.data(); d.part_rings=part_rings.data(); d.ring_coordinates=ring_coordinates.data();
            d.row_parts_bytes=d.part_rings_bytes=d.ring_coordinates_bytes=(rows+1)*8;
        }
        return d;
    }
    void verify(uint64_t n,const std::vector<int64_t>& values,const std::vector<uint8_t>& valid,
                const std::vector<int64_t>& counts) const {
        expect(n==expected.size(),"complete group count differs from independent oracle");
        // Erasing each found row also rejects duplicates without assuming order.
        auto remaining=expected;
        for (uint64_t i=0;i<n;++i) {
            expect(valid[i]<=1,"result validity is not Boolean");
            const Key key{valid[i]!=0,valid[i] ? values[i] : 0};
            const auto found=remaining.find(key);
            expect(found!=remaining.end() && found->second==counts[i],"missing, duplicate or incorrect grouped row");
            remaining.erase(found); ++checked_rows;
        }
        expect(remaining.empty(),"incomplete result bag"); ++bags;
    }
};
void one(uint64_t n,unsigned pattern) {
    Fixture f(n,pattern);
    const auto capacity=n+1;
    std::vector<int64_t> values(capacity),counts(capacity);
    std::vector<uint8_t> validity(capacity);
    {
        auto o=sample_options(); o.owned_device_bytes=UINT64_C(2)<<30; o.output_rows=capacity;
        o.host_output_bytes=UINT64_C(512)<<20; o.point_tile=4096;
        auto c=cugeo::geometry::cuda::create_context(o);
        auto regions=cugeo::geometry::cuda::upload(c,f.descriptor(true));
        auto points=cugeo::geometry::cuda::upload(c,f.descriptor(false));
        auto keys=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>(); keys.rows=n;
        keys.values=f.keys.data(); keys.validity=f.validity.data(); keys.version_hi=3;
        auto prepare_stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>(); auto prepare_diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_index* raw_index=nullptr;
        preparation_test::GroupingTrace trace;
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_index_prepare(c.get(),regions.get(),&keys,&raw_index,&prepare_stats,&prepare_diagnostic),prepare_diagnostic);
        const auto observed=trace.finish();
        cugeo::geometry::cuda::index index(raw_index); regions.reset();
        expect(prepare_stats.h2d_bytes==n*9,"SDK preparation uploaded coordinates or metadata from the host");
        // Six metadata spans and two key spans, plus at most two row-order
        // copies from radix selectors. Kernel loads/stores are not memcpy.
        expect(prepare_stats.d2d_bytes>=n*36+24 && prepare_stats.d2d_bytes<=n*52+24,"SDK preparation copied a four-slot coordinate payload");
        using Strategy=preparation_test::GroupingStrategy;
        const bool dictionary_selected=n>=65536 && pattern<2;
        const auto expected=n==0 ? Strategy::Empty : n==1 ? Strategy::Singleton :
            dictionary_selected ? Strategy::Dictionary : Strategy::Generic;
        const auto strategy=observed.strategy();
        expect(strategy==expected,"public SDK preparation did not execute the required grouping strategy");
        expect(!observed.increasing(),"non-increasing SDK keys selected increasing grouping");
        sdk_dictionary_cases+=strategy==Strategy::Dictionary;sdk_cub_grouping_cases+=strategy==Strategy::Generic;
        sdk_singleton_cases+=strategy==Strategy::Singleton;
        if (n==1000000 && pattern==0) {million_sdk_retained=prepare_stats.retained_bytes;million_sdk_scratch=prepare_stats.scratch_bytes;million_sdk_d2d=prepare_stats.d2d_bytes;}
        auto result=cugeo::geometry::cuda::test::count_rows(c,points,index);
        auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(result.get(),values.data(),validity.data(),counts.data(),capacity,&diagnostic),diagnostic);
        f.verify(cugeo::geometry::cuda::info(result).length,values,validity,counts);
        result.reset(); index.reset(); points.reset();
        auto memory=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_get_memory_info(c.get(),&memory,&diagnostic),diagnostic);
        expect(memory.owned_device_bytes==0,"SDK preparation resources remained owned after release");
    }
    ++cases;
}

void increasing_sdk(unsigned pattern) {
    Fixture f(257,0);
    f.expected.clear();
    std::vector<double> probes;
    for (uint64_t row=0;row<f.rows;++row) {
        f.validity[row]=1;
        f.keys[row]=row==0 ? INT64_MIN : row+1==f.rows ? INT64_MAX : int64_t(row)*19-4096;
        if (row+1==f.rows) {
            if (pattern==1) f.keys[row]=f.keys[row-1];
            if (pattern==2) f.keys[row]=INT64_MIN;
            if (pattern==3) f.validity[row]=0;
        }
        f.expected[Key{f.validity[row]!=0,f.validity[row] ? f.keys[row] : 0}]+=row+1;
        for (uint64_t copy=0;copy<=row;++copy)
            probes.insert(probes.end(),f.points.begin()+4*row,f.points.begin()+4*(row+1));
    }
    const auto probe_rows=probes.size()/4;
    const std::vector<uint8_t> probe_states(probe_rows,CUGEO_GEOMETRY_CUDA_NONEMPTY),probe_dimensions(probe_rows,CUGEO_GEOMETRY_CUDA_XY);
    auto point_desc=f.descriptor(false);
    point_desc.rows=point_desc.vertices=probe_rows;
    point_desc.coordinates=probes.data();point_desc.coordinates_bytes=probes.size()*sizeof(double);
    point_desc.states=probe_states.data();point_desc.dimensions=probe_dimensions.data();
    point_desc.states_bytes=point_desc.dimensions_bytes=probe_rows;
    auto options=sample_options();options.owned_device_bytes=UINT64_C(2)<<30;
    options.output_rows=f.rows+1;options.point_tile=128;
    auto context=cugeo::geometry::cuda::create_context(options);
    auto regions=cugeo::geometry::cuda::upload(context,f.descriptor(true));
    auto points=cugeo::geometry::cuda::upload(context,point_desc);
    auto keys=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();keys.rows=f.rows;
    keys.values=f.keys.data();keys.validity=f.validity.data();keys.version_hi=3;
    preparation_test::GroupingTrace trace;
    auto index=cugeo::geometry::cuda::prepare(context,regions,keys);
    const auto observed=trace.finish();
    using Strategy=preparation_test::GroupingStrategy;
    expect(observed.increasing()==(pattern==0),"SDK host proposal or complete device rejection selected the wrong strategy");
    expect(observed.strategy()==(pattern==0 ? Strategy::Increasing : Strategy::Generic),
        "SDK rejected key-order proposal did not execute generic grouping");
    regions.reset();
    auto result=cugeo::geometry::cuda::test::count_rows(context,points,index);
    std::vector<int64_t> actual_keys(f.rows+1),counts(f.rows+1);
    std::vector<uint8_t> validity(f.rows+1);
    auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_counts_host(result.get(),actual_keys.data(),validity.data(),
        counts.data(),f.rows+1,&diagnostic),diagnostic);
    f.verify(cugeo::geometry::cuda::info(result).length,actual_keys,validity,counts);
    result.reset();index.reset();points.reset();
    auto memory=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_get_memory_info(context.get(),&memory,&diagnostic),diagnostic);
    expect(memory.owned_device_bytes==0,"increasing grouping kept SDK resources after final release");
}

void invalid_group_validity() {
    Fixture fixture(257,0);
    std::fill(fixture.validity.begin(),fixture.validity.end(),uint8_t{1});
    for (uint64_t row=0;row<fixture.rows;++row) fixture.keys[row]=int64_t(row)*19-4096;
    auto options=sample_options();options.owned_device_bytes=UINT64_C(2)<<30;
    options.output_rows=fixture.rows+1;
    auto context=cugeo::geometry::cuda::create_context(options);
    auto regions=cugeo::geometry::cuda::upload(context,fixture.descriptor(true));
    auto keys=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();keys.rows=fixture.rows;
    keys.values=fixture.keys.data();keys.validity=fixture.validity.data();keys.version_hi=3;
    auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto baseline=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_get_memory_info(context.get(),&baseline,&diagnostic),diagnostic);
    for (uint64_t row:{0ull,127ull,128ull,256ull}) {
        fixture.validity[row]=2;
        cugeo_geometry_cuda_index* raw=nullptr;
        auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
        const auto status=cugeo_geometry_cuda_index_prepare(context.get(),regions.get(),&keys,&raw,&stats,&diagnostic);
        cugeo::geometry::cuda::index index(raw);
        expect(status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"invalid group validity published an index or had the wrong status");
        auto memory=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_get_memory_info(context.get(),&memory,&diagnostic),diagnostic);
        expect(memory.owned_device_bytes==baseline.owned_device_bytes,"invalid group validity retained SDK resources");
        fixture.validity[row]=1;
    }
}
}
int main() {
    try {
        for (uint64_t n:{0ull,1ull,129ull,65535ull,65536ull,65537ull,1000000ull})
            for (unsigned pattern=0;pattern<4;++pattern) {
                try { one(n,pattern); }
                catch (...) { std::cerr<<"rows="<<n<<" pattern="<<pattern<<": "; throw; }
            }
        expect(cases!=0 && bags!=0,"preparation integration checked no complete bags");
        expect(sdk_dictionary_cases!=0 && sdk_cub_grouping_cases!=0 && sdk_singleton_cases!=0,
            "SDK preparation did not observe every grouping strategy");
        for (unsigned pattern=0;pattern<4;++pattern) increasing_sdk(pattern);
        invalid_group_validity();
        expect(million_sdk_retained<(260ull<<20) && million_sdk_scratch==0,
            "SDK preparation retained excessive storage or scratch");
        std::cout<<"{\"passed\":true,\"cases\":"<<cases<<",\"complete_bags\":"<<bags
                 <<",\"checked_group_rows\":"<<checked_rows<<",\"million_sdk_retained\":"<<million_sdk_retained
                 <<",\"million_sdk_scratch\":"<<million_sdk_scratch<<",\"million_sdk_d2d\":"<<million_sdk_d2d
                 <<",\"sdk_dictionary_cases\":"<<sdk_dictionary_cases<<",\"sdk_cub_grouping_cases\":"<<sdk_cub_grouping_cases
                 <<",\"sdk_singleton_cases\":"<<sdk_singleton_cases
                 <<",\"sanitizer_budget\":"<<preparation_test::budget_json()<<",\"qualification\":false}\n";
        return 0;
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
