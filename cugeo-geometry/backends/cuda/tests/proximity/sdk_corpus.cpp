// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../../examples/sample_data.h"
#include "postgis_fixture.hpp"
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>
using namespace cugeo::geometry::cuda;
using proximity_fixture::Case;
using proximity_fixture::fixture;
using proximity_fixture::require;
struct Batch {
    bool points=false;int32_t srid[2]{};
    std::vector<double> pc,rc,radii;
    std::vector<uint8_t> ps,pd,rs,rd,family,radius_valid;
    std::vector<uint64_t> rows{0},parts{0},rings{0},left,right;
    std::vector<int8_t> expected;std::vector<std::string> names;std::vector<proximity_fixture::Observation> observed;
    void append(const Case& c,unsigned order) {
        const auto row=ps.size();const bool swap=points&&order;
        const auto& p=swap ? c.other : c.point;const auto& q=swap ? c.point : c.other;
        pc.insert(pc.end(),p.begin(),p.end());ps.push_back(swap ? c.rs:c.ps);pd.push_back(swap ? c.rd:c.pd);
        rs.push_back(swap ? c.ps:c.rs);rd.push_back(swap ? c.pd:c.rd);family.push_back(c.kind);
        if(points)rc.insert(rc.end(),q.begin(),q.end());
        else {
            const auto ring_base=rings.size()-1,vertex_base=rc.size()/4;
            for(size_t j=1;j<c.parts.size();++j)parts.push_back(ring_base+c.parts[j]);
            for(size_t j=1;j<c.rings.size();++j)rings.push_back(vertex_base+c.rings[j]);
            rows.push_back(parts.size()-1);rc.insert(rc.end(),c.coordinates.begin(),c.coordinates.end());
        }
        for(const auto& o:proximity_fixture::observations(c)) {radii.push_back(o.radius);radius_valid.push_back(o.valid);
            left.push_back(row);right.push_back(row);expected.push_back(o.owed[order]);names.push_back(c.name);observed.push_back(o);}
    }
};

uint64_t observations=0,errors=0,valid_rows=0;proximity_fixture::Coverage coverage;
geometry upload_batch(const context& c,const Batch& b,bool right) {
    auto d=descriptor<cugeo_geometry_cuda_geometry_desc>();
    const auto& coords=right ? b.rc : b.pc; const auto& states=right ? b.rs : b.ps; const auto& dims=right ? b.rd : b.pd;
    d.kind=right && !b.points ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT; d.rows=states.size(); d.vertices=coords.size()/4;
    d.coordinate_stride_bytes=32; d.coordinates=coords.data(); d.coordinates_bytes=coords.size()*8;
    d.states=states.data(); d.dimensions=dims.data(); d.states_bytes=d.dimensions_bytes=states.size();
    d.identity.hi=right ? 2 : 1; d.identity.assurance_hi=d.identity.hi; d.identity.assurance=1; d.identity.srid=b.srid[right];
    if (d.kind==CUGEO_GEOMETRY_CUDA_REGION) {
        d.parts=b.parts.size()-1; d.rings=b.rings.size()-1; d.families=b.family.data(); d.families_bytes=b.family.size();
        d.row_parts=b.rows.data(); d.part_rings=b.parts.data(); d.ring_coordinates=b.rings.data();
        d.row_parts_bytes=b.rows.size()*8; d.part_rings_bytes=b.parts.size()*8; d.ring_coordinates_bytes=b.rings.size()*8;
    }
    return upload(c,d);
}
void execute(const context& c,const Batch& b,unsigned order,bool scalar=false) {
    auto p=upload_batch(c,b,false),z=upload_batch(c,b,true); const bool reverse=!b.points && order;
    auto r=descriptor<cugeo_geometry_cuda_dwithin_pairs_request>(); r.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED; r.pair_count=b.radii.size();
    r.left_indices=reverse ? b.right.data():b.left.data(); r.right_indices=reverse ? b.left.data():b.right.data();
    r.left_indices_bytes=r.right_indices_bytes=r.pair_count*8; r.radius=descriptor<cugeo_geometry_cuda_radius_desc>();
    r.radius.mode=scalar ? CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR:CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR;
    if(scalar) {r.radius.count=1;r.radius.scalar_validity=b.radius_valid[0];std::memcpy(&r.radius.scalar_value,b.radii.data(),8);}
    else {r.radius.count=r.pair_count;r.radius.host_values=b.radii.data();r.radius.host_validity=b.radius_valid.data();
        r.radius.host_values_bytes=r.pair_count*8;r.radius.host_validity_bytes=r.pair_count;}
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* raw=nullptr;
    auto status=cugeo_geometry_cuda_evaluate_dwithin_pairs(c.get(),reverse ? z.get():p.get(),reverse ? p.get():z.get(),&r,&raw,nullptr,&d); result out(raw);
    if (b.expected.size()==1 && b.expected[0]<-1) {
        require(status==(b.expected[0]==-3 ? CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS:CUGEO_GEOMETRY_CUDA_CRS_MISMATCH) && !raw,"wrong SDK semantic error status");
        if(status==CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS)require(!std::strcmp(d.message,"Tolerance cannot be less than zero\n"),"radius error newline changed");
        else {
            const char* region=b.family[0]==3 ? "Polygon":"MultiPolygon";
            const auto* lf=reverse ? region:"Point";const auto* rf=b.points || reverse ? "Point":region;
            const auto ls=b.srid[reverse ? 1:0],rs=b.srid[reverse ? 0:1]; char expected[256];
            std::snprintf(expected,sizeof(expected),"LWGEOM_dwithin: Operation on mixed SRID geometries (%s, %d) != (%s, %d)",lf,ls,rf,rs);
            require(!std::strcmp(d.message,expected),"CRS operand family/order diagnostic changed");
        }
        ++observations;++errors;return;
    }
    check(status,d); require(info(out).length==b.expected.size(),"SDK oracle result length");
    std::vector<uint8_t> values(b.expected.size()),valid(values.size());
    check(cugeo_geometry_cuda_result_copy_booleans_host(out.get(),values.data(),valid.data(),values.size(),&d),d);
    for(size_t i=0;i<values.size();++i) {
        const int actual=valid[i] ? values[i]:-1;
        coverage.count(b.observed[i],order);
        if(b.expected[i]!=proximity_fixture::either && actual!=b.expected[i]) {std::cerr<<b.names[i]<<" order="<<order<<" expected="<<int(b.expected[i])<<" actual="<<actual<<'\n';throw std::runtime_error("SDK oracle mismatch");}
        ++observations;
    }
}
int main(int argc,char** argv) {
    try {
        require(argc>1,"oracle fixture paths required");auto options=sample_options();options.output_rows=1000000;options.host_output_bytes=32*1024*1024;
        options.point_tile=4096;options.work_per_launch=128;auto c=create_context(options);
        for(int arg=1;arg<argc;++arg) {
            auto cases=fixture(argv[arg]);using Key=std::tuple<bool,int32_t,int32_t,unsigned>;std::map<Key,Batch> batches;
            for(const auto& input:cases) {
                valid_rows+=!input.guard;
                for(unsigned order=0;order<2;++order) {
                    const bool pp=input.kind==1;const int32_t a=pp&&order ? input.srid[1]:input.srid[0],b=pp&&order ? input.srid[0]:input.srid[1];
                    if(input.guard) {
                        for(const auto& radius:input.radii) {auto one=input;one.radii={radius};Batch batch;batch.points=pp;batch.srid[0]=a;batch.srid[1]=b;batch.append(one,order);execute(c,batch,order,true);}
                    } else {auto& batch=batches[{pp,a,b,order}];batch.points=pp;batch.srid[0]=a;batch.srid[1]=b;batch.append(input,order);}
                }
            }
            for(const auto& entry:batches)execute(c,entry.second,std::get<3>(entry.first));
        }
        coverage.report("proximity SDK oracle");
        std::cout<<"{\"passed\":true,\"accepted_rows\":"<<valid_rows<<",\"oracle_observations\":"<<observations<<",\"expected_errors\":"<<errors<<",\"accepted_rejections\":0}\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
