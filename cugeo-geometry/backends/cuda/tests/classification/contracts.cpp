// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../../examples/sample_data.h"
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
using namespace cugeo::geometry::cuda;
namespace {
void expect(bool b,const char* m) { if (!b) throw std::runtime_error(m); }
cugeo_geometry_cuda_memory_info memory(const context& c) {
    auto info=descriptor<cugeo_geometry_cuda_memory_info>(); auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_context_get_memory_info(c.get(),&info,&d),d); return info;
}
void capacity_case(sample_data& data,cugeo_geometry_cuda_context_options options) {
    auto c=create_context(options); auto p=upload(c,data.point_desc),z=upload(c,data.region_desc);
    const auto before=memory(c); auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* out=nullptr;
    auto r=descriptor<cugeo_geometry_cuda_point_region_request>(); r.operation=CUGEO_GEOMETRY_CUDA_WITHIN; r.targets=data.targets; r.target_count=7;
    expect(cugeo_geometry_cuda_evaluate_point_region(c.get(),p.get(),z.get(),&r,&out,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !out,"predicate exceeded capacity without rejection");
    const auto after=memory(c);
    expect(after.owned_device_bytes==before.owned_device_bytes && after.host_reserved_bytes==before.host_reserved_bytes,"rejected predicate leaked reservations");
    expect(after.owned_device_peak_bytes<=options.owned_device_bytes,"physical allocation cap exceeded");
}
void point_point_pairs(const context& c) {
    const double coordinates[28]={1,2,0,0, 1,2,0,0, 3,4,0,0, 0,-0.,0,0, -0.,0,0,0, 0,0,0,0, 0,0,0,0};
    const uint8_t states[7]={CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_EMPTY,CUGEO_GEOMETRY_CUDA_NULL},dimensions[7]={};
    auto pd=descriptor<cugeo_geometry_cuda_geometry_desc>();pd.kind=CUGEO_GEOMETRY_CUDA_POINT;pd.rows=pd.vertices=7;pd.coordinate_stride_bytes=32;
    pd.coordinates=coordinates;pd.coordinates_bytes=sizeof(coordinates);pd.states=states;pd.states_bytes=7;
    pd.dimensions=dimensions;pd.dimensions_bytes=7;pd.identity.hi=pd.identity.assurance_hi=71;pd.identity.assurance=1;pd.identity.srid=4326;
    auto points=upload(c,pd);
    uint64_t left[7]={0,0,3,0,5,6,2},right[7]={1,2,4,5,0,0,2};
    const std::array<uint8_t,7> equal{1,0,1,0,0,0,1},none{},valid{1,1,1,1,1,0,1};
    for(uint32_t operation:{CUGEO_GEOMETRY_CUDA_INTERSECTS,CUGEO_GEOMETRY_CUDA_CONTAINS,CUGEO_GEOMETRY_CUDA_WITHIN,CUGEO_GEOMETRY_CUDA_COVERS,CUGEO_GEOMETRY_CUDA_COVERED_BY,CUGEO_GEOMETRY_CUDA_TOUCHES})
    for(uint32_t order:{CUGEO_GEOMETRY_CUDA_POINT_REGION,CUGEO_GEOMETRY_CUDA_REGION_POINT}) {
        auto r=descriptor<cugeo_geometry_cuda_pairing_request>();r.operation=operation;r.operand_order=order;r.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;r.pair_count=7;
        r.point_indices=left;r.region_indices=right;r.point_indices_bytes=r.region_indices_bytes=sizeof(left);
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_result* raw=nullptr;
        check(cugeo_geometry_cuda_evaluate_pairing(c.get(),points.get(),points.get(),&r,&raw,nullptr,&d),d);result out(raw);
        std::array<uint8_t,7> values{},validity{};
        check(cugeo_geometry_cuda_result_copy_booleans_host(out.get(),values.data(),validity.data(),7,&d),d);
        for(size_t i=0;i<7;++i) if(!validity[i]) values[i]=0;
        expect(values==(operation==CUGEO_GEOMETRY_CUDA_TOUCHES ? none : equal) && validity==valid,"Point x Point pairing truth table");
    }
}
}
int main() {
    try {
        sample_data data; sample_initialize(&data); auto options=sample_options();
        auto c=create_context(options),other=create_context(options);
        auto p=upload(c,data.point_desc),z=upload(c,data.region_desc),foreign=upload(other,data.region_desc);
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto r=descriptor<cugeo_geometry_cuda_point_region_request>();
        r.operation=CUGEO_GEOMETRY_CUDA_WITHIN; r.targets=data.targets; r.target_count=7;
        auto within=evaluate_point_region(c,p,z,r);
        std::array<uint8_t,7> values{},valid{};
        check(cugeo_geometry_cuda_result_copy_booleans_host(within.get(),values.data(),valid.data(),7,&d),d);
        const std::array<uint8_t,7> expected_values{1,0,0,0,0,1,0},expected_valid{1,1,1,0,1,1,0};
        expect(values==expected_values && valid==expected_valid,"interior/boundary/NULL/empty/missing truth table");
        const auto result_bytes=info(within).owned_device_bytes; within.reset();
        const auto retained=memory(c).owned_device_bytes;
        options.owned_device_bytes=retained+result_bytes;
        {auto shared=create_context(options);auto sp=upload(shared,data.point_desc),sz=upload(shared,data.region_desc);
         auto out=evaluate_point_region(shared,sp,sz,r);
         check(cugeo_geometry_cuda_result_copy_booleans_host(out.get(),values.data(),valid.data(),7,&d),d);
         expect(values==expected_values&&valid==expected_valid,"shared capacity changed classifier output");
         expect(memory(shared).owned_device_peak_bytes<=options.owned_device_bytes,"shared classifier exceeded cap");}
        // A tight host quota deliberately selects dedicated allocations. The
        // cap admits inputs/result but rejects the mandatory scratch page.
        options=sample_options();options.host_output_bytes=14;
        {auto dedicated=create_context(options);auto dp=upload(dedicated,data.point_desc),dz=upload(dedicated,data.region_desc);
         const auto inputs=memory(dedicated).owned_device_bytes;auto out=evaluate_point_region(dedicated,dp,dz,r);
         options.owned_device_bytes=inputs+info(out).owned_device_bytes;}
        capacity_case(data,options);
        options=sample_options(); options.output_rows=6; capacity_case(data,options);
        cugeo_geometry_cuda_result* raw=nullptr;
        expect(cugeo_geometry_cuda_evaluate_point_region(c.get(),p.get(),foreign.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !raw,"foreign provider resource reached classifier");
        r.operand_order=2; expect(cugeo_geometry_cuda_evaluate_point_region(c.get(),p.get(),z.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !raw,"unknown orientation accepted"); r.operand_order=0;
        r.operation=6; expect(cugeo_geometry_cuda_evaluate_point_region(c.get(),p.get(),z.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !raw,"unknown operation accepted"); r.operation=CUGEO_GEOMETRY_CUDA_WITHIN;
        r.reserved[0]=1; expect(cugeo_geometry_cuda_evaluate_point_region(c.get(),p.get(),z.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"nonzero reserved field accepted"); r.reserved[0]=0;
        r.target_count=6; expect(cugeo_geometry_cuda_evaluate_point_region(c.get(),p.get(),z.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"wrong target extent accepted"); r.target_count=7;
        data.targets[0]=2; expect(cugeo_geometry_cuda_evaluate_point_region(c.get(),p.get(),z.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"out-of-range target accepted"); data.targets[0]=0;
        // Same point row order, repeated region rows, preserved missing operand.
        data.targets[0]=data.targets[1]=1;
        auto duplicate=evaluate_point_region(c,p,z,r);
        check(cugeo_geometry_cuda_result_copy_booleans_host(duplicate.get(),values.data(),valid.data(),7,&d),d);
        expect(values[0]==0 && values[1]==0 && valid[0]==1 && valid[1]==1 && valid[6]==0,"duplicate targets changed row semantics");
        point_point_pairs(c);
        std::cout<<"Point x Point pairs, predicate missing/duplicate targets, owner/schema rejection, and physical/host/output budget cleanup pass\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
