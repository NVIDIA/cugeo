// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "distance_pairs_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <algorithm>
#include <iomanip>

using namespace distance_test;

namespace {

struct Row {
    std::string name,left,right,left_wkb,right_wkb;
    cugeo_geometry_cuda_distance_mode mode;
    std::optional<double> expected;
    cugeo_geometry_cuda_status error;
};

std::vector<Row> read_rows(const char* path) {
    std::ifstream in(path);
    expect(bool(in),"cannot open frozen LineString geography rows");
    std::vector<Row> rows;
    for (std::string line;std::getline(in,line);) {
        if (line.empty()||line[0]=='#') continue;
        const auto f=split(line);
        expect(f.size()==7,"malformed LineString geography row");
        expect(f[1]=="sphere"||f[1]=="spheroid","unknown geography mode");
        Row row{f[0],f[2],f[3],f[5],f[6],f[1]=="sphere" ? CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE : CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID,
                {},f[4]=="UNSUPPORTED" ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED :
                    f[4]=="EVALUATION_FAILED" ? CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED : CUGEO_GEOMETRY_CUDA_SUCCESS};
        if (row.error==CUGEO_GEOMETRY_CUDA_SUCCESS && f[4]!="NULL") row.expected=number(f[4]);
        rows.push_back(row);
    }
    expect(!rows.empty(),"empty LineString geography corpus");
    return rows;
}

Geometry stored_wkb(Fixture& f,const std::vector<Row>& rows,bool left) {
    std::vector<uint8_t> bytes,states,dimensions,families;
    std::vector<int64_t> offsets{0};
    uint64_t vertices=0,parts=0;
    for (const auto& row:rows) {
        const auto& text=left ? row.left : row.right;
        const auto& hex=left ? row.left_wkb : row.right_wkb;
        const bool present=text!="NULL",empty=text.find("EMPTY")!=std::string::npos;
        const bool point=text.rfind("POINT",0)==0;
        states.push_back(!present ? CUGEO_GEOMETRY_CUDA_NULL : empty ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY);
        const bool z=text.find(" Z(")!=std::string::npos || text.find(" ZM(")!=std::string::npos;
        const bool m=text.find(" M(")!=std::string::npos || text.find(" ZM(")!=std::string::npos;
        dimensions.push_back(z ? (m ? CUGEO_GEOMETRY_CUDA_XYZM : CUGEO_GEOMETRY_CUDA_XYZ) : m ? CUGEO_GEOMETRY_CUDA_XYM : CUGEO_GEOMETRY_CUDA_XY);
        families.push_back(!present ? 0 : point ? 1 : 2);
        if (present) {
            expect(hex.size()%2==0,"malformed captured EWKB");
            for (size_t i=0;i<hex.size();i+=2) bytes.push_back(std::stoul(hex.substr(i,2),nullptr,16));
            ++parts;
            if (!empty) vertices+=point ? 1 : std::count(text.begin(),text.end(),',')+1;
        }
        offsets.push_back(bytes.size());
    }
    auto input=descriptor<cugeo_geometry_cuda_geometry_desc>();
    input.kind=CUGEO_GEOMETRY_CUDA_WKB; input.rows=rows.size(); input.parts=parts; input.vertices=vertices;
    input.states=states.data(); input.states_bytes=states.size();
    input.dimensions=dimensions.data(); input.dimensions_bytes=dimensions.size();
    input.families=families.data(); input.families_bytes=families.size();
    input.wkb_offsets=offsets.data(); input.wkb_offsets_bytes=offsets.size()*8;
    input.wkb_payload=bytes.data(); input.wkb_payload_bytes=bytes.size();
    input.identity=identity(left ? 9320 : 9321,4326);
    Geometry result;
    auto stats=descriptor<cugeo_geometry_cuda_stats>();
    check(region_members::fill(f.context,f.native,f.ordinal,reinterpret_cast<CUstream>(f.stream),
                               input,&result.value,&stats,&f.diagnostic),f.diagnostic);
    return result;
}

uint64_t occurrences=0,gaps=0;
double maximum[3]{};

void compare(Fixture& f,const Outcome& out,const std::vector<Row>& rows,const std::vector<uint64_t>& order) {
    check(out.status,f.diagnostic);
    expect(out.valid.size()==order.size(),"LineString result extent");
    for (size_t i=0;i<order.size();++i) {
        if (order[i]==UINT64_MAX) { expect(!out.valid[i],"missing map is NULL"); continue; }
        const auto& row=rows[order[i]];
        expect(bool(out.valid[i])==bool(row.expected),row.name+": NULL/EMPTY");
        if (row.expected) {
            const double error=std::fabs(out.distances[i]-*row.expected);
            if (!(std::isfinite(out.distances[i])&&error<=(row.mode==CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE ? 1e-6 : 32e-6))) {
                std::ostringstream message;
                message<<std::setprecision(17)<<row.name<<": actual="<<out.distances[i]<<" expected="<<*row.expected;
                throw std::runtime_error(message.str());
            }
            if (*row.expected==0) expect(out.distances[i]==0,row.name+": exact topology zero");
            else expect(out.distances[i]>0,row.name+": positive distance must not become zero");
            maximum[row.mode]=std::max(maximum[row.mode],error);
        }
        ++occurrences;
    }
}

void corpus(Fixture& f,const std::vector<Row>& all) {
    for (auto mode:{CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE,CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID}) {
        std::vector<Row> rows;
        for (const auto& row:all) if (row.mode==mode && row.error==CUGEO_GEOMETRY_CUDA_SUCCESS) rows.push_back(row);
        std::vector<std::optional<std::string>> left,right;
        for (const auto& row:rows) {
            left.push_back(row.left=="NULL" ? std::nullopt : std::make_optional(row.left));
            right.push_back(row.right=="NULL" ? std::nullopt : std::make_optional(row.right));
        }
        for (bool wkb:{false,true}) {
            auto a=wkb ? stored_wkb(f,rows,true) : f.decode(left);
            auto b=wkb ? stored_wkb(f,rows,false) : f.decode(right);
            Pairs p; p.distance_mode=mode; p.count=rows.size();
            p.left_rows=p.right_rows=iota(rows.size());
            compare(f,f.run(a.value,b.value,p),rows,*p.left_rows);
            std::reverse(p.left_rows->begin(),p.left_rows->end());
            p.left_rows->push_back(p.left_rows->front());
            p.left_rows->push_back(UINT64_MAX);
            p.right_rows=p.left_rows; p.count=p.left_rows->size();
            compare(f,f.run(a.value,b.value,p),rows,*p.left_rows);
            for (auto i:{uint64_t{0},uint64_t(rows.size()/2),uint64_t(rows.size()-1)}) {
                p.left_rows.reset(); p.right_rows.reset(); p.left_row=p.right_row=i; p.count=3;
                compare(f,f.run(a.value,b.value,p),rows,{i,i,i});
            }
        }
        rows.clear(); left.clear(); right.clear();
        for (const auto& row:all) if (row.mode==mode && row.error!=CUGEO_GEOMETRY_CUDA_SUCCESS) {
            rows.push_back(row); left.push_back(row.left); right.push_back(row.right);
        }
        auto a=f.decode(left),b=f.decode(right);
        for (size_t i=0;i<rows.size();++i) {
            Pairs p; p.distance_mode=mode; p.count=1; p.left_row=p.right_row=i;
            expect(f.run(a.value,b.value,p).status==rows[i].error,rows[i].name+": failure classification");
            ++gaps;
        }
    }
}

void point_storage(Fixture& f,const std::vector<Row>& all) {
    for (auto mode:{CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE,CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID}) {
        const auto it=std::find_if(all.begin(),all.end(),[&](const auto& row) {
            return row.name=="point-interior/lr" && row.mode==mode;
        });
        expect(it!=all.end(),"missing Point/LineString storage oracle");
        auto point=f.decode({it->left},CUGEO_GEOMETRY_CUDA_POINT);
        Device map=device_copy(std::vector<uint64_t>{0});
        auto gather=descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
        gather.flags=CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT; gather.count=1;
        gather.rows=static_cast<const uint64_t*>(map.pointer); gather.rows_bytes=8;
        gather.identity=identity(9323,4326); gather.cuda_context=f.native; gather.device_ordinal=f.ordinal;
        gather.producer_stream=reinterpret_cast<CUstream>(f.stream);
        Geometry point_region;
        auto stats=descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_geometry_gather_device(f.context,&point.value,1,&gather,&point_region.value,&stats,&f.diagnostic),f.diagnostic);
        auto point_wkb=stored_wkb(f,{*it},true),line=f.decode({it->right}),line_wkb=stored_wkb(f,{*it},false);
        for (auto a:{point.value,point_region.value,point_wkb.value}) {
            for (auto b:{line.value,line_wkb.value}) {
                Pairs p; p.count=3; p.distance_mode=mode;
                compare(f,f.run(a,b,p),{*it},{0,0,0});
                compare(f,f.run(b,a,p),{*it},{0,0,0});
            }
        }
    }
}

void guards(Fixture& f) {
    auto line=f.decode({"LINESTRING(0 0,0 1)","LINESTRING EMPTY",std::nullopt});
    auto other=f.decode({"LINESTRING(1 0,1 1)"},CUGEO_GEOMETRY_CUDA_ANY,4269);
    auto polygon=f.decode({"POLYGON((0 0,1 0,1 1,0 0))"});
    std::vector<region_members::Row> bad_rows;
    for (region_members::Vertex v: {region_members::Vertex{181,0},
                                    region_members::Vertex{0,91}}) {
        region_members::Row row; row.family=2; row.state=CUGEO_GEOMETRY_CUDA_NONEMPTY;
        row.members={{{{0,0},v}}}; bad_rows.push_back(row);
        row.members={{{{0,0},{0,1},v}}}; bad_rows.push_back(row);
    }
    auto invalid=f.fill(bad_rows);
    const double nonfinite_coordinates[]={NAN,0,0,0};
    const uint8_t state=CUGEO_GEOMETRY_CUDA_NONEMPTY,dimension=CUGEO_GEOMETRY_CUDA_XY;
    auto nonfinite_desc=descriptor<cugeo_geometry_cuda_geometry_desc>();
    nonfinite_desc.kind=CUGEO_GEOMETRY_CUDA_POINT; nonfinite_desc.rows=nonfinite_desc.vertices=1;
    nonfinite_desc.coordinate_stride_bytes=32;
    nonfinite_desc.coordinates=nonfinite_coordinates; nonfinite_desc.coordinates_bytes=32;
    nonfinite_desc.states=&state; nonfinite_desc.states_bytes=1;
    nonfinite_desc.dimensions=&dimension; nonfinite_desc.dimensions_bytes=1;
    nonfinite_desc.identity=identity(9322,4326);
    auto nonfinite=f.upload(nonfinite_desc);
    auto zero=f.decode({},CUGEO_GEOMETRY_CUDA_POINT);
    auto zero_region=f.decode({});
    auto zero_wkb=stored_wkb(f,{},true);
    auto null_points=f.decode({std::nullopt,std::nullopt},CUGEO_GEOMETRY_CUDA_POINT);
    auto null_regions=f.decode({std::nullopt,std::nullopt});
    Row absent{"absent","NULL","NULL","NULL","NULL",CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE,{},CUGEO_GEOMETRY_CUDA_SUCCESS};
    auto null_wkb=stored_wkb(f,{absent,absent},true);
    auto point=f.decode({"POINT(0 0)"},CUGEO_GEOMETRY_CUDA_POINT);
    for (auto mode:{CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE,CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID}) {
        Pairs p; p.distance_mode=mode;
        for (auto a:{zero.value,zero_region.value,zero_wkb.value})
            for (auto b:{zero.value,zero_region.value,zero_wkb.value,line.value,point.value})
                check(f.run(a,b,p).status,f.diagnostic);
        p.count=1;
        expect(f.run(nonfinite.value,line.value,p).status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"nonfinite Point/LineString domain");
        expect(f.run(line.value,nonfinite.value,p).status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"nonfinite LineString/Point domain");
        for (auto a:{null_points.value,null_regions.value,null_wkb.value}) {
            auto out=f.run(a,line.value,p); check(out.status,f.diagnostic);
            expect(!out.valid[0],"all-NULL operand remains admitted");
            out=f.run(line.value,a,p); check(out.status,f.diagnostic);
            expect(!out.valid[0],"all-NULL right operand remains admitted");
        }
        for (uint64_t row:{0,1}) {
            p.left_row=row;
            expect(f.run(line.value,other.value,p).status==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"LineString present/EMPTY CRS guard");
        }
        p.left_row=2;
        auto out=f.run(line.value,other.value,p); check(out.status,f.diagnostic);
        expect(!out.valid[0],"LineString NULL suppresses mixed SRIDs");
        p.left_row=0;
        for (uint64_t i=0;i<bad_rows.size();++i) {
            p.right_row=i;
            expect(f.run(line.value,invalid.value,p).status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"LineString invalid geography domain");
            for (uint64_t row:{1,2}) {
                p.left_row=row;
                auto skipped=f.run(line.value,invalid.value,p); check(skipped.status,f.diagnostic);
                expect(!skipped.valid[0],"LineString NULL/EMPTY avoids invalid payload");
            }
            p.left_row=0;
        }
        p.right_row=0;
        expect(f.run(other.value,other.value,p).status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"LineString no reprojection");
        auto polygon_distance=f.run(polygon.value,line.value,p);
        check(polygon_distance.status,f.diagnostic);
        expect(polygon_distance.valid[0] && polygon_distance.distances[0]==0.,
               "Polygon boundary and LineString meet");
        p.operation=CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
        auto zero_radius=f.run(line.value,line.value,p);
        check(zero_radius.status,f.diagnostic);
        expect(zero_radius.valid[0] && zero_radius.booleans[0],"LineString lies within zero of itself");
    }
    Pairs p; p.count=1;
    auto a=f.decode({"LINESTRING(0 0,0 1)"}),b=f.decode({"POINT(1 0)"});
    auto out=f.run(a.value,b.value,p); check(out.status,f.diagnostic);
    expect(out.valid[0]&&out.distances[0]==1,"unmarked 4326 LineString stays planar");
}

void stream_and_lifetime(Fixture& f,const std::vector<Row>& rows) {
    const auto it=std::find_if(rows.begin(),rows.end(),[](const auto& row) {
        return row.name=="point-interior/lr" && row.mode==CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE;
    });
    expect(it!=rows.end() && it->expected,"missing line stream oracle");
    auto a=f.decode({"POINT(0 0)",it->left},CUGEO_GEOMETRY_CUDA_POINT);
    auto b=f.decode({"LINESTRING(0 0,1 0)",it->right});
    Device map=device_copy(std::vector<uint64_t>{0}), values(8), valid(1);
    auto request=descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
    request.operation=CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE; request.distance_mode=it->mode; request.count=1;
    request.left_rows=request.right_rows=static_cast<const uint64_t*>(map.pointer);
    request.left_rows_bytes=request.right_rows_bytes=8;
    request.values=values.pointer; request.values_bytes=8;
    request.valid=static_cast<uint8_t*>(valid.pointer); request.valid_bytes=1;
    request.cuda_context=f.native; request.device_ordinal=f.ordinal;
    request.producer_stream=reinterpret_cast<CUstream>(f.stream);
    cugeo::geometry::cuda::test_support::StreamGate gate(f.stream);
    cuda(cudaMemsetAsync(map.pointer,0,8,f.stream),"clear map");
    cuda(cudaMemsetAsync(map.pointer,1,1,f.stream),"delayed map");
    cugeo::geometry::cuda::test_support::GateOpener opener(gate,std::chrono::milliseconds(100));
    auto stats=descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_measure_distance_pairs_device(f.context,a.value,b.value,&request,&stats,&f.diagnostic),f.diagnostic);
    expect(!gate.expired(),"line producer gate expired");
    a=Geometry{}; b=Geometry{};
    expect(download<uint8_t>(valid.pointer,1)[0] &&
        std::fabs(download<double>(values.pointer,1)[0]-*it->expected)<=1e-6,
        "line producer order and output lifetime");
    ++occurrences;
}

} // namespace

int main(int argc,char** argv) {
    try {
        expect(argc==2,"expected frozen LineString TSV");
        const auto rows=read_rows(argv[1]);
        Fixture f;
        corpus(f,rows); point_storage(f,rows); guards(f); stream_and_lifetime(f,rows);
        std::cout<<std::setprecision(17)<<"PASS LineString geography: "<<rows.size()<<" frozen rows; "
            <<occurrences<<" SDK occurrences; "<<gaps<<" classified gaps; max sphere "
            <<maximum[CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE]<<" m, spheroid "<<maximum[CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID]<<" m\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
