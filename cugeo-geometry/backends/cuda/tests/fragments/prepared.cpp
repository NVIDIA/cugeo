// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../../examples/sample_data.h"
#include <array>
#include <iostream>
#include <map>
using namespace cugeo::geometry::cuda;
namespace {
void expect(bool b,const char* m) { if (!b) throw std::runtime_error(m); }
cugeo_geometry_cuda_prepared_request request_for(const cugeo::geometry::cuda::index& index,uint64_t left_count) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto info=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(index.get(),&info,&d),d);
    auto request=descriptor<cugeo_geometry_cuda_prepared_request>(); request.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS; request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.expected_region_identity=info.region_identity; request.expected_key_version_hi=info.key_version_hi; request.expected_key_version_lo=info.key_version_lo;
    request.left_count=left_count; return request;
}
std::map<int,int64_t> execute(const context& c,const geometry& p,const cugeo::geometry::cuda::index& prepared,const cugeo_geometry_cuda_prepared_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto stats=descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw=nullptr;
    check(cugeo_geometry_cuda_execute_prepared(c.get(),p.get(),prepared.get(),&request,&raw,&stats,&d),d); result r(raw);
    expect(stats.reused_index==1 && stats.h2d_bytes==0 && stats.primitive_calls!=0,"prepared counts did not reuse device index/CUB or exported geometry");
    const auto count=info(r).length; std::array<int64_t,3> keys{},counts{}; std::array<uint8_t,3> valid{};
    check(cugeo_geometry_cuda_result_copy_counts_host(r.get(),keys.data(),valid.data(),counts.data(),3,&d),d);
    std::map<int,int64_t> result;
    for (uint64_t i=0;i<count;++i) result[valid[i] ? int(keys[i]) : -1]=counts[i]; return result;
}
}
int main() {
    try {
        sample_data data; sample_initialize(&data); auto options=sample_options(); options.point_tile=2; options.work_per_launch=3;
        auto c=create_context(options); auto p=upload(c,data.point_desc),z=upload(c,data.region_desc);
        auto keys=descriptor<cugeo_geometry_cuda_group_keys>(); keys.rows=2; keys.values=data.keys; keys.validity=data.key_validity; keys.version_hi=101; keys.version_lo=202;
        auto prepared=prepare(c,z,keys); z.reset();
        for (uint32_t op=1;op<=5;++op) for (uint32_t order=0;order<2;++order) {
            auto r=request_for(prepared,order ? 2 : 7); r.operation=op; r.operand_order=order;
            const auto actual=execute(c,p,prepared,r);
            std::map<int,int64_t> expected;
            if (op==1 || (op==4 && order==1) || (op==5 && order==0)) expected={{7,3},{-1,3}};
            if ((op==2 && order==1) || (op==3 && order==0)) expected={{7,2},{-1,1}};
            expect(actual==expected,"five-predicate grouped count or orientation mismatch");
        }
        auto r=request_for(prepared,1); r.left_offset=1;
        expect(execute(c,p,prepared,r)==std::map<int,int64_t>{{7,1}},"point-left domain slice ignored");
        r.operand_order=CUGEO_GEOMETRY_CUDA_REGION_POINT; r.left_offset=1; r.left_count=1;
        expect(execute(c,p,prepared,r)==std::map<int,int64_t>{{-1,3}},"region-left domain slice ignored");
        cugeo_geometry_cuda_result* raw=nullptr; auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
        r=request_for(prepared,7); // Full-domain fast-path candidate must still check both versions.
        ++r.expected_key_version_lo;
        expect(cugeo_geometry_cuda_execute_prepared(c.get(),p.get(),prepared.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_STALE_RESOURCE && !raw,"stale key version accepted"); --r.expected_key_version_lo;
        ++r.expected_region_identity.lo;
        expect(cugeo_geometry_cuda_execute_prepared(c.get(),p.get(),prepared.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_STALE_RESOURCE && !raw,"stale region version accepted"); --r.expected_region_identity.lo;
        r.operand_order=CUGEO_GEOMETRY_CUDA_REGION_POINT; r.left_offset=3; r.left_count=0;
        expect(cugeo_geometry_cuda_execute_prepared(c.get(),p.get(),prepared.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"out-of-range empty domain bypassed validation");
        data.point_desc.identity.srid=3857; auto mismatch=upload(c,data.point_desc);
        r=request_for(prepared,0); expect(execute(c,mismatch,prepared,r).empty(),"zero pair domain evaluated CRS");
        r.left_offset=3; r.left_count=1; expect(execute(c,mismatch,prepared,r).empty(),"strict NULL domain evaluated CRS");
        r.left_offset=4; r.operation=CUGEO_GEOMETRY_CUDA_COVERS; expect(execute(c,mismatch,prepared,r).empty(),"Covers empty domain evaluated CRS");
        r.operation=CUGEO_GEOMETRY_CUDA_COVERED_BY;
        expect(cugeo_geometry_cuda_execute_prepared(c.get(),mismatch.get(),prepared.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !raw,"CoveredBy inherited Covers guard order");
        r.left_offset=2; r.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
        expect(cugeo_geometry_cuda_execute_prepared(c.get(),mismatch.get(),prepared.get(),&r,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !raw,"bbox pruning suppressed declared-domain CRS error");
        std::cout<<"prepared index five predicates/both orders, nullable keys, left slices, version checks and typed CRS guard domains pass\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
