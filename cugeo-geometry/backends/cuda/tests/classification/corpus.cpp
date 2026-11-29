// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "fixture_identity.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cuda_runtime_api.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>
using namespace cugeo::geometry::cuda;
namespace {
void expect(bool b,const std::string& m) { if (!b) throw std::runtime_error(m); }
template<class T> T read(std::istream& in) { T x{}; in.read(reinterpret_cast<char*>(&x),sizeof(x)); expect(bool(in),"truncated corpus"); return x; }
struct Case {
    std::string id;
    int32_t psrid=0,zsrid=0;
    uint8_t ps=2,pd=0,zs=2,zd=0,family=3;
    std::array<int8_t,10> expected{};
    std::array<std::string,10> error_messages;
    std::array<double,4> point{};
    std::vector<uint64_t> part_rings,ring_coordinates;
    std::vector<double> coordinates;
};
std::vector<Case> load(const char* path) {
    std::ifstream in(path,std::ios::binary);
    cugeo_geometry_cuda_fixture::read_header(in, cugeo_geometry_cuda_fixture::Kind::classification);
    const auto n=read<uint64_t>(in); expect(n>0,std::string("empty corpus declares zero rows: ")+path); expect(n<100000,"unreasonable corpus extent");
    std::vector<Case> cases(n);
    for (auto& c:cases) {
        auto size=read<uint32_t>(in); expect(size<1000,"unreasonable case id"); c.id.resize(size); in.read(c.id.data(),size);
        c.psrid=read<int32_t>(in); c.zsrid=read<int32_t>(in);
        c.ps=read<uint8_t>(in); c.pd=read<uint8_t>(in); c.zs=read<uint8_t>(in); c.zd=read<uint8_t>(in); c.family=read<uint8_t>(in);
        for (auto& value:c.expected) value=read<int8_t>(in);
        const auto parts=read<uint64_t>(in),rings=read<uint64_t>(in),vertices=read<uint64_t>(in);
        expect(parts<10000 && rings<10000 && vertices<1000000,"unreasonable geometry extent");
        for (auto& v:c.point) v=read<double>(in);
        c.part_rings.resize(parts+1); c.ring_coordinates.resize(rings+1); c.coordinates.resize(vertices*4);
        for (auto& v:c.part_rings) v=read<uint64_t>(in);
        for (auto& v:c.ring_coordinates) v=read<uint64_t>(in);
        for (auto& v:c.coordinates) v=read<double>(in);
        for (auto& message:c.error_messages) {
            const auto size=read<uint32_t>(in); expect(size<1000,"unreasonable error text");
            message.resize(size); in.read(message.data(),size);
        }
    }
    expect(in.peek()==std::char_traits<char>::eof(),"unexpected corpus trailing bytes"); return cases;
}
struct Batch {
    std::vector<double> points,coordinates;
    std::vector<uint8_t> ps,pd,zs,zd,family;
    std::vector<uint64_t> row_parts{0},part_rings{0},ring_coordinates{0},targets;
    cugeo_geometry_cuda_geometry_desc p=descriptor<cugeo_geometry_cuda_geometry_desc>(),z=descriptor<cugeo_geometry_cuda_geometry_desc>();
    explicit Batch(const std::vector<const Case*>& cases) {
        for (const auto* c:cases) {
            points.insert(points.end(),c->point.begin(),c->point.end()); ps.push_back(c->ps); pd.push_back(c->pd);
            zs.push_back(c->zs); zd.push_back(c->zd); family.push_back(c->family);
            const auto rings=ring_coordinates.size()-1,vertices=coordinates.size()/4;
            for (size_t i=1;i<c->part_rings.size();++i) part_rings.push_back(rings+c->part_rings[i]);
            for (size_t i=1;i<c->ring_coordinates.size();++i) ring_coordinates.push_back(vertices+c->ring_coordinates[i]);
            coordinates.insert(coordinates.end(),c->coordinates.begin(),c->coordinates.end());
            row_parts.push_back(part_rings.size()-1); targets.push_back(targets.size());
        }
        p.kind=CUGEO_GEOMETRY_CUDA_POINT; p.rows=p.vertices=cases.size(); p.coordinate_stride_bytes=32;
        p.coordinates=points.data(); p.coordinates_bytes=points.size()*8; p.states=ps.data(); p.states_bytes=ps.size();
        p.dimensions=pd.data(); p.dimensions_bytes=pd.size(); p.identity={1,2,1,2,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,cases.front()->psrid};
        z.kind=CUGEO_GEOMETRY_CUDA_REGION; z.rows=cases.size(); z.parts=part_rings.size()-1; z.rings=ring_coordinates.size()-1; z.vertices=coordinates.size()/4;
        z.coordinate_stride_bytes=32; z.coordinates=coordinates.data(); z.coordinates_bytes=coordinates.size()*8;
        z.states=zs.data(); z.states_bytes=zs.size(); z.dimensions=zd.data(); z.dimensions_bytes=zd.size();
        z.families=family.data(); z.families_bytes=family.size(); z.row_parts=row_parts.data(); z.row_parts_bytes=row_parts.size()*8;
        z.part_rings=part_rings.data(); z.part_rings_bytes=part_rings.size()*8; z.ring_coordinates=ring_coordinates.data(); z.ring_coordinates_bytes=ring_coordinates.size()*8;
        z.identity={3,4,3,4,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,cases.front()->zsrid};
    }
};
cugeo_geometry_cuda_context_options options(uint64_t work=7) {
    auto o=descriptor<cugeo_geometry_cuda_context_options>(); o.profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    o.owned_device_bytes=256ull<<20;  o.host_output_bytes=16ull<<20; o.output_rows=100000;
    o.point_tile=127; o.work_per_launch=work; return o;
}
// --divergences FILE (tools/point_region_exact_fixture.py): the stored
// answers whose exact value differs, as corpus, case, column, PostGIS answer
// and exact answer. A corpus file ending in a listed corpus expects the exact
// answer; every listed row must match a stored answer.
struct Divergence { std::string corpus,id; size_t column; int8_t postgis,exact; bool used=false; };
std::vector<Divergence> divergences;
void load_divergences(const char* path) {
    std::ifstream in(path); expect(bool(in),std::string("cannot open ")+path);
    for (std::string line; std::getline(in,line);) {
        std::istringstream fields(line); Divergence d; int postgis=-1,exact=-1;
        expect(bool(fields>>d.corpus),"malformed divergence: "+line);
        if (d.corpus.rfind("tests/classification/",0)!=0) continue;
        expect(bool(fields>>d.id>>d.column>>postgis>>exact),"malformed divergence: "+line);
        d.postgis=int8_t(postgis); d.exact=int8_t(exact); divergences.push_back(d);
    }
}
void apply_divergences(const std::string& path,std::vector<Case>& cases) {
    std::map<std::string,Case*> by_id; for (auto& c:cases) by_id[c.id]=&c;
    for (auto& d:divergences) {
        if (path.size()<d.corpus.size() || path.compare(path.size()-d.corpus.size(),d.corpus.size(),d.corpus)) continue;
        const auto found=by_id.find(d.id);
        expect(found!=by_id.end() && d.column<10 && found->second->expected[d.column]==d.postgis && !d.used,
               "divergence does not match the stored answer: "+d.corpus+" "+d.id);
        found->second->expected[d.column]=d.exact; d.used=true;
    }
}
uint64_t verified=0,errors=0,launches=0;
uint32_t pair_mode=0;
// --device: indexed pairs through cugeo_geometry_cuda_evaluate_pairing_device, its maps
// written on `producer`.
bool device_maps=false;
CUcontext native=nullptr; int32_t ordinal=0; cudaStream_t producer=nullptr;
struct DeviceMap {
    void* pointer=nullptr;
    explicit DeviceMap(const std::vector<uint64_t>& host) {
        expect(cudaMalloc(&pointer,host.size()*8)==cudaSuccess &&
               cudaMemcpyAsync(pointer,host.data(),host.size()*8,cudaMemcpyHostToDevice,producer)==cudaSuccess,"device map upload failed");
    }
    ~DeviceMap() { cudaFree(pointer); }
};
void run(const context& ctx,const std::vector<const Case*>& cases) {
    Batch b(cases); auto p=upload(ctx,b.p),z=upload(ctx,b.z);
    auto request=descriptor<cugeo_geometry_cuda_point_region_request>(); request.targets=b.targets.data(); request.target_count=b.targets.size();
    const size_t output_rows=cases.size()*(pair_mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED ? 2 : 1);
    std::vector<uint64_t> index_map(output_rows);
    for (size_t i=0;i<output_rows;++i) index_map[i]=cases.size()-1-i/2;
    const std::unique_ptr<DeviceMap> device_map=device_maps ? std::make_unique<DeviceMap>(index_map) : nullptr;
    for (uint32_t op=1;op<=5;++op) for (uint32_t order=0;order<2;++order) {
        request.operation=op; request.operand_order=order;
        const auto column=(op-1)*2+order;
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto stats=descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw=reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t(1));
        auto pairing=descriptor<cugeo_geometry_cuda_pairing_request>(); pairing.operation=op; pairing.operand_order=order; pairing.mode=pair_mode; pairing.pair_count=output_rows;
        if (pair_mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED) { pairing.point_indices=pairing.region_indices=index_map.data(); pairing.point_indices_bytes=pairing.region_indices_bytes=index_map.size()*8; }
        auto on_device=descriptor<cugeo_geometry_cuda_cuda_pairing_desc>(); on_device.operation=op; on_device.operand_order=order; on_device.pair_count=output_rows;
        if (device_map) { on_device.point_rows=on_device.region_rows=static_cast<const uint64_t*>(device_map->pointer); on_device.point_rows_bytes=on_device.region_rows_bytes=output_rows*8; }
        on_device.cuda_context=native; on_device.device_ordinal=ordinal; on_device.producer_stream=reinterpret_cast<CUstream>(producer);
        const auto status=device_map ? cugeo_geometry_cuda_evaluate_pairing_device(ctx.get(),p.get(),z.get(),&on_device,&raw,&stats,&d)
                         : pair_mode ? cugeo_geometry_cuda_evaluate_pairing(ctx.get(),p.get(),z.get(),&pairing,&raw,&stats,&d)
                                     : cugeo_geometry_cuda_evaluate_point_region(ctx.get(),p.get(),z.get(),&request,&raw,&stats,&d); result out(raw);
        launches+=stats.kernel_launches;
        const bool rejected=cases.front()->expected[column]==-2;
        if (rejected) {
            expect(cases.size()==1,"error case must be isolated");
            expect(status==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !out,cases.front()->id+": CRS error must reject with typed semantic status and no result");
            expect(cases[0]->error_messages[column]==d.message,cases[0]->id+": independent PostGIS CRS diagnostic mismatch: "+d.message); ++errors; continue;
        }
        expect(status==0,cases.front()->id+": accepted reference case rejected: "+d.message);
        expect(out && info(out).length==output_rows,"logical output extent mismatch");
        std::vector<uint8_t> values(output_rows,77),valid(output_rows,77);
        check(cugeo_geometry_cuda_result_copy_booleans_host(out.get(),values.data(),valid.data(),values.size(),&d),d);
        for (size_t i=0;i<output_rows;++i) {
            const auto index=pair_mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED ? index_map[i] : i;
            const auto expected=cases[index]->expected[column];
            expect(valid[i]==(expected>=0) && values[i]==(expected==1),cases[index]->id+" operation="+std::to_string(op)+" order="+std::to_string(order)+
                " expected="+std::to_string(expected)+" actual="+std::to_string(valid[i] ? values[i] : -1)); ++verified;
        }
    }
}
Case rectangle(std::string id,double x,double y,uint64_t subdivisions) {
    Case c; c.id=std::move(id); c.point={x,y,0,0}; c.part_rings={0,1};
    auto append=[&](double a,double b) { c.coordinates.insert(c.coordinates.end(),{a,b,0,0}); };
    for (uint64_t i=0;i<subdivisions;++i) append(double(i)/subdivisions,0);
    for (uint64_t i=0;i<subdivisions;++i) append(1,double(i)/subdivisions);
    for (uint64_t i=0;i<subdivisions;++i) append(1-double(i)/subdivisions,1);
    for (uint64_t i=0;i<subdivisions;++i) append(0,1-double(i)/subdivisions);
    append(0,0); c.ring_coordinates={0,c.coordinates.size()/4};
    const bool hit=x>=0 && x<=1 && y>=0 && y<=1,inside=x>0 && x<1 && y>0 && y<1;
    c.expected={int8_t(hit),int8_t(hit),0,int8_t(inside),int8_t(inside),0,0,int8_t(hit),int8_t(hit),0}; return c;
}
}
int main(int argc,char** argv) {
    try {
        const auto begin=std::chrono::steady_clock::now();
        auto ctx=create_context(options());
        bool giant_skew=false; uint64_t corpus_files=0;
        for (int a=1;a<argc;++a) giant_skew|=!std::strcmp(argv[a],"--giant-skew");
        if (!giant_skew) {
            for (int a=1;a+1<argc;++a) if (!std::strcmp(argv[a],"--divergences")) load_divergences(argv[++a]);
            for (int a=1;a<argc;++a) {
                if (!std::strcmp(argv[a],"--aligned")) { pair_mode=CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED; continue; }
                if (!std::strcmp(argv[a],"--indexed")) { pair_mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED; continue; }
                if (!std::strcmp(argv[a],"--divergences")) {
                    expect(a+1<argc,"--divergences takes a file"); ++a; continue;
                }
                if (!std::strcmp(argv[a],"--device")) {
                    pair_mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED; device_maps=true; auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
                    check(cugeo_geometry_cuda_context_cuda_identity(ctx.get(),&native,&ordinal,&d),d);
                    expect(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking)==cudaSuccess,"producer stream");
                    continue;
                }
                const auto before=verified+errors; ++corpus_files;
                auto cases=load(argv[a]); apply_divergences(argv[a],cases);
                std::map<std::pair<int,int>,std::vector<const Case*>> accepted;
                for (const auto& c:cases) {
                    bool guard=false; for (const auto e:c.expected) guard|=e<0;
                    if (guard || c.ps!=2 || c.zs!=2 || c.psrid!=c.zsrid) run(ctx,{&c});
                    else accepted[{c.psrid,c.zsrid}].push_back(&c);
                }
                for (const auto& entry:accepted) run(ctx,entry.second);
                expect(verified+errors>before,std::string("corpus compared no output or diagnostic: ")+argv[a]);
                std::cout<<argv[a]<<": "<<cases.size()<<" independent reference rows executed\n";
            }
            expect(corpus_files>0,"corpus mode needs at least one corpus file");
            for (const auto& d:divergences) expect(d.used,"divergence of no loaded corpus: "+d.corpus+" "+d.id);
        } else {
            expect(argc==2,"--giant-skew takes no other argument");
            auto giant=rectangle("giant-interior",.5,.5,25000),boundary=rectangle("giant-boundary",.5,0,25000);
            std::vector<Case> skew; for (unsigned i=0;i<257;++i) skew.push_back(rectangle("skew-"+std::to_string(i),i%3 ? .25 : 2,.25,1));
            std::vector<const Case*> batch{&giant,&boundary}; for (const auto& c:skew) batch.push_back(&c);
            ctx=create_context(options(511)); run(ctx,batch); const auto bounded_launches=launches;
            expect(bounded_launches>1000,"giant ring did not resume across bounded launches");
            ctx=create_context(options(200003)); run(ctx,batch);
            expect(launches-bounded_launches<bounded_launches/10,"work budget did not change resumable submission count");
        }
        expect(verified+errors>0,"the run compared no output or diagnostic");
        std::cout<<"verified_outputs="<<verified<<" expected_crs_errors="<<errors<<" custom_launches="<<launches
                 <<" elapsed_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()<<'\n';
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
