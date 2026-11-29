// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../../examples/sample_data.h"
#include <array>
#include <iostream>
#include <string>
#include <vector>
using namespace cugeo::geometry::cuda;
namespace {
void expect(bool value,const char* message) { if (!value) throw std::runtime_error(message); }
geometry single_point(const context& c,sample_data& data) {
    auto p=data.point_desc; p.rows=p.vertices=1; p.coordinates_bytes=32; p.states_bytes=p.dimensions_bytes=1; return upload(c,p);
}
geometry single_region(const context& c,sample_data& data) {
    auto z=data.region_desc; z.rows=z.parts=z.rings=1; z.vertices=5; z.coordinates_bytes=160;
    z.states_bytes=z.dimensions_bytes=z.families_bytes=1; z.row_parts_bytes=z.part_rings_bytes=z.ring_coordinates_bytes=16; return upload(c,z);
}
void evaluate(const context& c,const geometry& p,const geometry& z,cugeo_geometry_cuda_pairing_request r,const std::vector<int>& location,uint64_t h2d) {
    for (uint32_t op=1;op<=5;++op) for (uint32_t order=0;order<2;++order) {
        r.operation=op; r.operand_order=order; auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto stats=descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw=nullptr;
        check(cugeo_geometry_cuda_evaluate_pairing(c.get(),p.get(),z.get(),&r,&raw,&stats,&d),d); result out(raw);
        expect(info(out).length==location.size(),"pair-domain output length changed");
        expect(stats.h2d_bytes==h2d,"identity/broadcast map unexpectedly materialized or index map byte count wrong");
        std::vector<uint8_t> values(location.size()),valid(location.size());
        check(cugeo_geometry_cuda_result_copy_booleans_host(out.get(),values.data(),valid.data(),values.size(),&d),d);
        for (size_t i=0;i<location.size();++i) {
            bool value=false;
            if (op==1) value=location[i]>0;
            else if ((op==2 && order==1) || (op==3 && order==0)) value=location[i]==2;
            else if ((op==4 && order==1) || (op==5 && order==0)) value=location[i]>0;
            expect(valid[i]==(location[i]>=0) && values[i]==value,"pair-domain predicate/null result mismatch");
        }
    }
}
}
int main() {
    try {
        sample_data data; sample_initialize(&data); auto c=create_context(sample_options());
        auto p=upload(c,data.point_desc),z=upload(c,data.region_desc),one_p=single_point(c,data),one_z=single_region(c,data);
        auto request=descriptor<cugeo_geometry_cuda_pairing_request>(); request.mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT; request.pair_count=2;
        evaluate(c,one_p,z,request,{2,1},0);
        request.mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION; request.pair_count=7;
        evaluate(c,p,one_z,request,{2,1,0,-1,0,0,2},0);
        auto aligned_desc=data.point_desc; aligned_desc.rows=aligned_desc.vertices=2; aligned_desc.coordinates_bytes=64;
        aligned_desc.states_bytes=aligned_desc.dimensions_bytes=2; auto aligned=upload(c,aligned_desc);
        request.mode=CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED; request.pair_count=2; evaluate(c,aligned,z,request,{2,0},0);
        const std::array<uint64_t,7> pi{1,0,1,5,UINT64_MAX,3,4},zi{0,1,0,1,0,0,0};
        request.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED; request.pair_count=7; request.point_indices=pi.data(); request.region_indices=zi.data();
        request.point_indices_bytes=request.region_indices_bytes=56; evaluate(c,p,z,request,{1,1,1,2,-1,-1,0},112);
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* raw=nullptr; request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
        request.mode=CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED;
        expect(cugeo_geometry_cuda_evaluate_pairing(c.get(),p.get(),z.get(),&request,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"inactive aligned maps accepted");
        request.point_indices=request.region_indices=nullptr; request.point_indices_bytes=request.region_indices_bytes=0;
        expect(cugeo_geometry_cuda_evaluate_pairing(c.get(),p.get(),z.get(),&request,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"unequal aligned rows accepted");
        request.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED; request.pair_count=UINT64_MAX;
        expect(cugeo_geometry_cuda_evaluate_pairing(c.get(),p.get(),z.get(),&request,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !raw,"index byte overflow not rejected first");
        // Empty indexed domain does not evaluate a CRS mismatch.
        data.region_desc.identity.srid=3857; auto foreign_crs=upload(c,data.region_desc);
        request.pair_count=0; evaluate(c,p,foreign_crs,request,{},0);
        // The CRS diagnostic names the region family of the first present pair,
        // at position 1 of the second tile (point_tile 128) where the tile's
        // pair 0 has a Polygon: the SQL oracle's text, as
        // tests/classification/postgis-pairs.bin records it.
        std::vector<uint64_t> late_p(130,UINT64_MAX),late_z(130,0); late_p[129]=0; late_z[129]=1;
        request.pair_count=130; request.point_indices=late_p.data(); request.region_indices=late_z.data(); request.point_indices_bytes=request.region_indices_bytes=130*8;
        expect(cugeo_geometry_cuda_evaluate_pairing(c.get(),p.get(),foreign_crs.get(),&request,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !raw &&
               std::string(d.message)=="ST_Intersects: Operation on mixed SRID geometries (Point, 4326) != (MultiPolygon, 3857)",
               "CRS diagnostic does not name the first present pair's MultiPolygon");
        request.point_indices=request.region_indices=nullptr; request.point_indices_bytes=request.region_indices_bytes=0;
        request.mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT; request.pair_count=2;
        expect(cugeo_geometry_cuda_evaluate_pairing(c.get(),p.get(),foreign_crs.get(),&request,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"nonsingleton broadcast accepted");
        auto empty_z=data.region_desc; empty_z.rows=empty_z.parts=empty_z.rings=empty_z.vertices=0;
        empty_z.coordinates=nullptr; empty_z.coordinates_bytes=0; empty_z.states=empty_z.dimensions=empty_z.families=nullptr;
        empty_z.states_bytes=empty_z.dimensions_bytes=empty_z.families_bytes=0;
        empty_z.row_parts_bytes=empty_z.part_rings_bytes=empty_z.ring_coordinates_bytes=8; auto zero_z=upload(c,empty_z);
        auto empty_p=data.point_desc; empty_p.rows=empty_p.vertices=0; empty_p.coordinates=nullptr; empty_p.coordinates_bytes=0;
        empty_p.states=empty_p.dimensions=nullptr; empty_p.states_bytes=empty_p.dimensions_bytes=0; auto zero_p=upload(c,empty_p);
        request.pair_count=0; evaluate(c,one_p,zero_z,request,{},0);
        expect(cugeo_geometry_cuda_evaluate_pairing(c.get(),p.get(),zero_z.get(),&request,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"zero output bypassed singleton-point rule");
        request.mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION; evaluate(c,zero_p,one_z,request,{},0);
        expect(cugeo_geometry_cuda_evaluate_pairing(c.get(),zero_p.get(),z.get(),&request,&raw,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"zero output bypassed singleton-region rule");
        request.mode=CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED; evaluate(c,zero_p,zero_z,request,{},0);
        std::cout<<"aligned/indexed/point-broadcast/region-broadcast all10answers, duplicates/missing, emptydomain and no implicit map upload pass\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
