// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device/proximity.h"
#include "postgis_fixture.hpp"
#include "cugeo/geometry/cuda/device_arena.hpp"
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

void require(bool yes,const char* why) {if(!yes) throw std::runtime_error(why);}
using proximity_fixture::Radius;
using proximity_fixture::Case;
using proximity_fixture::fixture;
struct Batch {
    bool points=false;int32_t srid[2]{};
    std::vector<double> pc,rc,radii;
    std::vector<uint8_t> ps,pd,rs,rd,family,radius_valid;
    std::vector<uint64_t> rows{0},parts{0},rings{0},left,right;
    std::vector<int8_t> expected;std::vector<std::string> names;std::vector<proximity_fixture::Observation> observed;std::vector<uint8_t> from_fixture;
    // `band` selects the owed answers of postgis_fixture.hpp; without it each
    // stored threshold owes its stored answer.
    void append(const Case& c,unsigned order,bool band=true) {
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
        auto list=proximity_fixture::observations(c);
        if(!band) list.resize(c.radii.size());
        for(size_t k=0;k<list.size();++k) {const auto& o=list[k];radii.push_back(o.radius);radius_valid.push_back(o.valid);
            left.push_back(row);right.push_back(row);expected.push_back(o.owed[order]);names.push_back(c.name);observed.push_back(o);from_fixture.push_back(k<c.radii.size());}
    }
};
struct Drain {cudaStream_t stream;~Drain(){cudaStreamSynchronize(stream);}};
// One block makes each lane of every launch stride over the pairs of a batch
// larger than 128, the grid-stride path the SDK's grid bound takes on large tiles.
constexpr uint32_t grid_blocks=1;
uint64_t comparisons=0,launches=0,max_rounds=0;proximity_fixture::Coverage coverage;
uint64_t candidate_count(const Batch& b,bool scalar) {
    uint64_t count=0;
    for(size_t i=0;i<b.left.size();++i) {
        const auto left=b.left[i],right=b.right[i],slot=scalar ? 0:i;
        if(left>=b.ps.size() || right>=b.rs.size() || b.radius_valid[slot]!=1)continue;
        count+=b.ps[left]==2 && b.rs[right]==2 && !(b.radii[slot]<0) && b.srid[0]==b.srid[1];
    }
    return count;
}
// `band` counts the batch's observations of argument order `order` toward the
// fixture totals.
void execute(const Batch& b,cudaStream_t stream,uint64_t work,bool scalar=false,bool band=false,unsigned order=0) {
    const uint64_t n=b.radii.size(),rows=b.ps.size(),base=11;require(n>0,"empty test batch");
    auto sizes={b.pc.size()*8,b.rc.size()*8,b.ps.size(),b.pd.size(),b.rs.size(),b.rd.size(),b.family.size(),
        b.rows.size()*8,b.parts.size()*8,b.rings.size()*8,b.left.size()*8,b.right.size()*8,b.radii.size()*8,b.radius_valid.size(),size_t(n+base),size_t(n+base),
        size_t(b.points ? 0:n*cugeo_geometry_cuda_cpp_proximity_state_bytes()),sizeof(cugeo_geometry_cuda_proximity_control)};
    uint64_t bytes=0;for(auto size:sizes)if(size)bytes=sx::add(sx::round_up(bytes,256),size);bytes=sx::round_up(bytes,256);
    // The fixed cap bounds this test's own arena; device-wide residency is not an input.
    size_t free,total;sx::check(cudaMemGetInfo(&free,&total));const uint64_t cap=uint64_t(2)<<30;
    sx::DeviceArena arena;Drain drain{stream};arena.reserve(bytes,std::min<uint64_t>(free,cap),0);
    auto copy=[&](const auto& vector) {using T=typename std::decay_t<decltype(vector)>::value_type;auto* p=arena.allocate<T>(vector.size());if(!vector.empty())sx::check(cudaMemcpyAsync(p,vector.data(),vector.size()*sizeof(T),cudaMemcpyHostToDevice,stream));return p;};
    const cugeo_geometry_cuda_rt_identity pi{1,1,1,1,1,b.srid[0]},ri{1,2,1,2,1,b.srid[1]};
    cugeo_geometry_cuda_rt_points p{copy(b.pc),copy(b.ps),copy(b.pd),rows,pi};
    auto* rc=copy(b.rc);auto* rs=copy(b.rs);auto* rd=copy(b.rd);auto* family=copy(b.family);
    cugeo_geometry_cuda_rt_points q{rc,rs,rd,rows,ri};
    cugeo_geometry_cuda_rt_zones z{rc,copy(b.rows),copy(b.parts),copy(b.rings),rs,family,rd,nullptr,nullptr,rows,b.parts.size()-1,b.rings.size()-1,b.points ? 0:b.rc.size()/4,ri};
    cugeo_geometry_cuda_pair_domain domain{CUGEO_GEOMETRY_CUDA_PAIR_INDEXED,0,copy(b.left),copy(b.right)};
    cugeo_geometry_cuda_proximity_threshold threshold{copy(b.radii),copy(b.radius_valid),0,1,1,{}};
    if(scalar) {threshold.mode=0;threshold.scalar=b.radii[0];threshold.scalar_valid=b.radius_valid[0];}
    auto* values=arena.allocate<uint8_t>(n+base);auto* valid=arena.allocate<uint8_t>(n+base);
    sx::check(cudaMemsetAsync(values,165,n+base,stream));sx::check(cudaMemsetAsync(valid,165,n+base,stream));
    auto* states=b.points ? nullptr:arena.allocate<uint8_t>(n*cugeo_geometry_cuda_cpp_proximity_state_bytes());auto* control=arena.allocate<cugeo_geometry_cuda_proximity_control>(1);
    cugeo_geometry_cuda_proximity_control c{};auto read_control=[&] {sx::check(cudaMemcpyAsync(&c,control,sizeof(c),cudaMemcpyDeviceToHost,stream));sx::check(cudaStreamSynchronize(stream));};
    const int status=b.points ? cugeo_geometry_cuda_cpp_proximity_points(&p,&q,&domain,&threshold,base,n,values,valid,control,grid_blocks,stream):
        cugeo_geometry_cuda_cpp_proximity_regions_start(&p,&z,&domain,&threshold,base,n,states,values,valid,control,grid_blocks,stream);
    sx::check(static_cast<cudaError_t>(status));++launches;read_control();uint64_t rounds=0;
    // The private proximity.h contract counts guarded nonempty input pairs;
    // this model reads input states/maps/radii and no engine intermediate.
    const auto candidates=candidate_count(b,scalar);
    require(c.candidates==candidates,"guarded candidate count differs from input model");
    require(bool(c.pending)==(!b.points && candidates!=0),"initial unfinished-region flag lost work");
    while(c.pending) {require(++rounds<100000,"unbounded numerical continuation");sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_regions_step(&p,&z,base,n,work,states,values,control,grid_blocks,stream)));++launches;read_control();}
    max_rounds=std::max(max_rounds,rounds);
    std::vector<uint8_t> result(n+base),validity(n+base);sx::check(cudaMemcpyAsync(result.data(),values,n+base,cudaMemcpyDeviceToHost,stream));sx::check(cudaMemcpyAsync(validity.data(),valid,n+base,cudaMemcpyDeviceToHost,stream));sx::check(cudaStreamSynchronize(stream));
    for(uint64_t i=0;i<base;++i)require(result[i]==165&&validity[i]==165,"nonzero output base overwrote prefix");
    uint64_t negative=UINT64_MAX,crs=UINT64_MAX,bad=UINT64_MAX,matches=0;
    for(uint64_t i=0;i<n;++i) {
        const auto expected=b.expected[i];if(expected==-4)bad=std::min(bad,base+i);if(expected==-3)negative=std::min(negative,base+i);if(expected==-2)crs=std::min(crs,base+i);
        const int actual=validity[base+i] ? int(result[base+i]):-1;
        matches+=expected==1 || (expected==proximity_fixture::either && actual==1);
        if(expected>=-1 && actual!=expected) {
            uint64_t bits;std::memcpy(&bits,&b.radii[i],8);
            std::cerr<<"mismatch "<<b.names[i]<<" radius_bits="<<std::hex<<bits<<std::dec<<" expected="<<int(expected)<<" actual="<<actual<<" points="<<b.points<<" work="<<work<<'\n';
            throw std::runtime_error("independent DWithin mismatch");
        }
        if(band)coverage.count(b.observed[i],order);
        comparisons+=b.from_fixture[i];
    }
    require(c.bad_input_row==bad&&c.radius_error_row==negative&&c.crs_error_row==crs,"wrong descriptor/threshold/CRS error ordering");
    require(c.candidates==candidates&&c.matches==matches,"private proximity counters differ from independent input/oracle totals");
    require(arena.physical_bytes()<=cap,"own device cap exceeded");
}
Radius radius(double value,int8_t expected) {Radius r{};std::memcpy(&r.bits,&value,8);r.valid=1;r.expected[0]=r.expected[1]=expected;return r;}
Case square(uint64_t side,bool repeated=false) {
    Case c;c.name="bounded-square";c.srid[0]=c.srid[1]=0;c.ps=c.rs=2;c.pd=c.rd=0;c.kind=3;c.guard=0;
    c.point={double(side)/2,double(side)/2,0,0};c.other={};c.parts={0,1};
    auto vertex=[&](double x,double y) {for(unsigned i=0;i<(repeated ? 2u:1u);++i)c.coordinates.insert(c.coordinates.end(),{x,y,0,0});};
    for(uint64_t i=0;i<side;++i)vertex(double(i),0);
    for(uint64_t i=0;i<side;++i)vertex(double(side),double(i));
    for(uint64_t i=0;i<side;++i)vertex(double(side-i),double(side));
    for(uint64_t i=0;i<side;++i)vertex(0,double(side-i));
    vertex(0,0);c.rings={0,c.coordinates.size()/4};c.radii={radius(0,1)};return c;
}
void contracts(cudaStream_t stream) {
    auto run=[&](const Case& c,uint64_t work=1) {Batch b;b.points=c.kind==1;b.append(c,0,false);execute(b,stream,work);};
    auto small=square(8,true);small.radii={radius(0,1),radius(NAN,0)};run(small);
    small.point={9,4,0,0};small.radii={radius(1-0x1p-20,0),radius(1+0x1p-20,1),radius(INFINITY,1)};run(small);
    // Empty components precede a nonempty shell; they are not empty rings.
    auto components=square(1);components.parts={0,0,1};components.kind=6;run(components);
    auto malformed=square(1);malformed.name="malformed-empty-ring";malformed.coordinates.clear();malformed.rings={0,0};malformed.radii={radius(0,-4)};run(malformed);
    malformed=square(1);malformed.name="malformed-short-ring";malformed.coordinates.resize(12);malformed.rings={0,3};malformed.radii={radius(0,-4)};run(malformed);
    malformed=square(1);malformed.name="malformed-past-end-ring";malformed.rings[1]+=1;malformed.radii={radius(0,-4)};run(malformed);
    auto missing=square(1);missing.radii={radius(-1,-1)};Batch b;b.append(missing,0,false);b.left[0]=UINT64_MAX;execute(b,stream,1);
    b.right[0]=1;b.expected[0]=-4;execute(b,stream,1); // malformed map is unconditional even with missing peer
    b.right[0]=UINT64_MAX;b.radius_valid[0]=2;execute(b,stream,1); // malformed validity is unconditional
    b.left[0]=b.right[0]=0;b.radius_valid[0]=0;b.expected[0]=-1;execute(b,stream,1); // negative payload hidden by NULL
    Batch guarded;guarded.srid[0]=4326;guarded.srid[1]=3857;
    for(unsigned i=0;i<67;++i) {
        auto entry=square(1);entry.ps=0;entry.radii={radius(-1,-1)};
        if(i==5 || i==34) {entry.ps=2;entry.radii={radius(0,-2)};}
        if(i==7 || i==35) {entry.ps=2;entry.radii={radius(-1,-3)};}
        guarded.append(entry,0,false);
    }
    guarded.left[3]=guarded.ps.size();guarded.expected[3]=-4;
    guarded.radius_valid[33]=2;guarded.expected[33]=-4;
    execute(guarded,stream,1);
    // A single long row and hundreds of short rows share bounded state. The
    // repeated points exercise metric zero-length handling without topology edits.
    auto giant=square(32768,true);giant.name="giant-repeated-square";
    giant.point={32769,16384,0,0};giant.radii={radius(0,0),radius(1-0x1p-20,0),radius(1+0x1p-20,1),radius(INFINITY,1)};
    Batch skew;skew.append(giant,0,false);
    for(unsigned i=0;i<257;++i)skew.append(components,0,false);
    execute(skew,stream,1024);
    // Zero domains and malformed extent arithmetic do not launch geometry work.
    sx::DeviceArena arena;Drain drain{stream};arena.reserve(sizeof(cugeo_geometry_cuda_proximity_control),sx::DeviceArena::granularity(0),0);
    auto* control=arena.allocate<cugeo_geometry_cuda_proximity_control>(1);cugeo_geometry_cuda_rt_points p{};cugeo_geometry_cuda_rt_zones z{};
    cugeo_geometry_cuda_pair_domain domain{CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED,0,nullptr,nullptr};cugeo_geometry_cuda_proximity_threshold threshold{nullptr,nullptr,0,0,1,{}};
    // A grid bound outside [1, cugeo_geometry_cuda_proximity_grid_blocks] is refused before any
    // work: every other argument is valid, and the control block keeps its bytes.
    cugeo_geometry_cuda_proximity_control sentinel;std::memset(&sentinel,0x5a,sizeof(sentinel));
    sx::check(cudaMemsetAsync(control,0x5a,sizeof(*control),stream));
    for(const uint32_t bound:{0u,cugeo_geometry_cuda_proximity_grid_blocks+1}) {
        require(cugeo_geometry_cuda_cpp_proximity_points(&p,&p,&domain,&threshold,0,0,nullptr,nullptr,control,bound,stream)==cudaErrorInvalidValue,"invalid point grid bound admitted");
        require(cugeo_geometry_cuda_cpp_proximity_regions_start(&p,&z,&domain,&threshold,0,0,nullptr,nullptr,nullptr,control,bound,stream)==cudaErrorInvalidValue,"invalid region grid bound admitted");
        require(cugeo_geometry_cuda_cpp_proximity_regions_step(&p,&z,0,0,1,nullptr,nullptr,control,bound,stream)==cudaErrorInvalidValue,"invalid step grid bound admitted");
    }
    cugeo_geometry_cuda_proximity_control kept{};sx::check(cudaMemcpyAsync(&kept,control,sizeof(kept),cudaMemcpyDeviceToHost,stream));sx::check(cudaStreamSynchronize(stream));
    require(!std::memcmp(&kept,&sentinel,sizeof(kept)),"invalid grid bound wrote the control block");
    sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_points(&p,&p,&domain,&threshold,UINT64_MAX,0,nullptr,nullptr,control,grid_blocks,stream)));
    sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_regions_start(&p,&z,&domain,&threshold,UINT64_MAX,0,nullptr,nullptr,nullptr,control,grid_blocks,stream)));
    require(cugeo_geometry_cuda_cpp_proximity_regions_step(&p,&z,UINT64_MAX,1,1,control,reinterpret_cast<uint8_t*>(control),control,grid_blocks,stream)==cudaErrorInvalidValue,"base+count overflow admitted");
    cugeo_geometry_cuda_proximity_control c{};sx::check(cudaMemcpyAsync(&c,control,sizeof(c),cudaMemcpyDeviceToHost,stream));sx::check(cudaStreamSynchronize(stream));
    require(!c.pending&&!c.candidates&&!c.matches&&c.bad_input_row==UINT64_MAX&&c.radius_error_row==UINT64_MAX&&c.crs_error_row==UINT64_MAX,"zero-domain control mismatch");
}
int main(int argc,char** argv) {
    try {
        require(argc>=3&&argc%2==1,"fixture path and observation count pairs required");sx::check(cudaSetDevice(0));sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_ready()));
        cudaStream_t stream;sx::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        uint64_t cases_seen=0,guard_seen=0;
        for(int arg=1;arg<argc;arg+=2) {
            const uint64_t observations=std::stoull(argv[arg+1]),before=comparisons;require(observations>0,"fixture declares no observations");
            auto cases=fixture(argv[arg]);using Key=std::tuple<bool,int32_t,int32_t,unsigned>;std::map<Key,Batch> batches;
            for(const auto& c:cases) {
                ++cases_seen;guard_seen+=c.guard;
                for(unsigned order=0;order<2;++order) {
                    const bool pp=c.kind==1;const int32_t a=pp&&order ? c.srid[1]:c.srid[0],b=pp&&order ? c.srid[0]:c.srid[1];
                    if(c.guard) {Batch one;one.points=pp;one.srid[0]=a;one.srid[1]=b;one.append(c,order);execute(one,stream,1,true,true,order);continue;}
                    auto& batch=batches[{pp,a,b,order}];batch.points=pp;batch.srid[0]=a;batch.srid[1]=b;batch.append(c,order);
                }
            }
            for(const auto& entry:batches)execute(entry.second,stream,7,false,true,std::get<3>(entry.first));
            require(comparisons-before==observations,"fixture comparisons differ from its declared observations");
        }
        const auto oracle_comparisons=comparisons;coverage.report("proximity numerical oracle");contracts(stream);
        sx::check(cudaStreamDestroy(stream));std::cout<<"{\"passed\":true,\"native_qualification\":false,\"input_cases\":"<<cases_seen<<",\"guard_pairs\":"<<guard_seen<<",\"oracle_comparisons\":"<<oracle_comparisons<<",\"contract_comparisons\":"<<comparisons-oracle_comparisons<<",\"numerical_rejections\":0,\"custom_launches\":"<<launches<<",\"maximum_rounds\":"<<max_rounds<<",\"state_bytes\":"<<cugeo_geometry_cuda_cpp_proximity_state_bytes()<<"}\n";
    } catch(const std::exception& e) {std::cerr<<"proximity numerical failure: "<<e.what()<<'\n';return 1;}
}
