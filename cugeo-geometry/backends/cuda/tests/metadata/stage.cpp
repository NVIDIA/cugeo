// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_bridge.hpp"
#include "cugeo/geometry/cuda/api.hpp"
#include "../../examples/sample_data.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <fstream>
#include <set>
#include <iostream>
#include <string>
#include <vector>
using cugeo_geometry_cuda::metadata_test::Kind;
using cugeo::geometry::cuda::descriptor;
namespace {
uint64_t contract_checks=0;
void expect(bool ok,const char* text) { ++contract_checks; if (!ok) throw std::runtime_error(text); }
struct Fixture {
    sample_data data{};
    cugeo::geometry::cuda::context context;
    cugeo::geometry::cuda::geometry p7,p2,p1,p0,z2,z1,z0;
    cugeo::geometry::cuda::index index;
    cugeo_geometry_cuda_index_info info{};
    Fixture() {
        sample_initialize(&data); context=cugeo::geometry::cuda::create_context(sample_options());
        auto point=[&](uint64_t n) {
            auto d=data.point_desc; d.rows=d.vertices=n; d.coordinates_bytes=n*32;
            d.states_bytes=d.dimensions_bytes=n; return cugeo::geometry::cuda::upload(context,d);
        };
        auto region=[&](uint64_t n) {
            auto d=data.region_desc; d.rows=d.parts=d.rings=n; d.vertices=5*n;
            d.coordinates_bytes=n*160; d.states_bytes=d.dimensions_bytes=d.families_bytes=n;
            d.row_parts_bytes=d.part_rings_bytes=d.ring_coordinates_bytes=(n+1)*8;
            return cugeo::geometry::cuda::upload(context,d);
        };
        p7=point(7); p2=point(2); p1=point(1); p0=point(0);
        z2=region(2); z1=region(1); z0=region(0);
        auto keys=descriptor<cugeo_geometry_cuda_group_keys>(); keys.rows=2; keys.values=data.keys; keys.validity=data.key_validity;
        keys.version_hi=101; keys.version_lo=202; index=cugeo::geometry::cuda::prepare(context,z2,keys); info=cugeo::geometry::cuda::info(index);
    }
    cugeo_geometry_cuda_prepared_request prepared(uint32_t operation,uint32_t order,uint32_t consumer,bool slice) const {
        auto r=descriptor<cugeo_geometry_cuda_prepared_request>(); r.operation=operation; r.operand_order=order; r.consumer=consumer;
        r.expected_region_identity=info.region_identity; r.expected_key_version_hi=info.key_version_hi; r.expected_key_version_lo=info.key_version_lo;
        r.left_offset=slice ? 1 : 0; r.left_count=slice ? 1 : order ? 2 : 7; return r;
    }
};
struct Case {
    std::string name;
    Kind kind=Kind::Pairing;
    uint32_t tuple=0;
    cugeo_geometry_cuda_geometry *left=nullptr,*right=nullptr;
    cugeo_geometry_cuda_index* index=nullptr;
    cugeo_geometry_cuda_pairing_request pairing=descriptor<cugeo_geometry_cuda_pairing_request>();
    cugeo_geometry_cuda_dwithin_pairs_request proximity=descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();
    cugeo_geometry_cuda_prepared_request prepared=descriptor<cugeo_geometry_cuda_prepared_request>();
    std::vector<uint64_t> lm,rm;
    std::vector<double> radii;
    std::vector<uint8_t> validity;
    const void* request() const {
        if (kind==Kind::Pairing) return &pairing;
        if (kind==Kind::DWithinPairs) return &proximity;
        return &prepared;
    }
    void bind() {
        if (kind==Kind::Pairing && pairing.mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED) {
            pairing.point_indices=lm.empty() ? nullptr : lm.data(); pairing.region_indices=rm.empty() ? nullptr : rm.data();
            pairing.point_indices_bytes=lm.size()*8; pairing.region_indices_bytes=rm.size()*8;
        }
        if (kind==Kind::DWithinPairs && proximity.mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED) {
            proximity.left_indices=lm.empty() ? nullptr : lm.data(); proximity.right_indices=rm.empty() ? nullptr : rm.data();
            proximity.left_indices_bytes=lm.size()*8; proximity.right_indices_bytes=rm.size()*8;
        }
        if (kind==Kind::DWithinPairs && proximity.radius.mode==CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR) {
            proximity.radius.host_values=radii.empty() ? nullptr : radii.data(); proximity.radius.host_validity=validity.empty() ? nullptr : validity.data();
            proximity.radius.host_values_bytes=radii.size()*8; proximity.radius.host_validity_bytes=validity.size();
        }
    }
    cugeo_geometry_cuda_status run(Fixture& f,uint64_t* receipt,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) const {
        return cugeo_geometry_cuda::metadata_test::stage(kind,f.context.get(),left,right,index,request(),receipt,stats,d);
    }
};
std::vector<Case> cases(Fixture& f) {
    std::vector<Case> cases;
    for (uint32_t op=1;op<=5;++op) for (uint32_t order=0;order<2;++order) {
        for (uint32_t mode:{CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION}) {
            Case c; c.name="pair-op"+std::to_string(op)+"-order"+std::to_string(order)+"-mode"+std::to_string(mode);
            c.left=mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT ? f.p1.get() : f.p2.get();
            c.right=mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION ? f.z1.get() : f.z2.get();
            c.pairing.operation=op; c.pairing.operand_order=order; c.pairing.mode=mode; c.pairing.pair_count=2; cases.push_back(std::move(c));
        }
        for (uint64_t n:{0,1,1024,65536}) {
            Case c; c.name="pair-indexed-op"+std::to_string(op)+"-order"+std::to_string(order)+"-n"+std::to_string(n);
            c.left=f.p7.get(); c.right=f.z2.get(); c.pairing.operation=op; c.pairing.operand_order=order;
            c.pairing.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED; c.pairing.pair_count=n;
            for (uint64_t i=0;i<n;++i) { c.lm.push_back(i%7 ? i%7 : UINT64_MAX); c.rm.push_back(i%11 ? i%2 : UINT64_MAX); }
            cases.push_back(std::move(c));
        }
        for (uint32_t consumer:{CUGEO_GEOMETRY_CUDA_COUNT_ROWS,CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS}) for (bool slice:{false,true}) {
            Case c; c.kind=consumer==CUGEO_GEOMETRY_CUDA_EMIT_PAIRS ? Kind::Cursor : Kind::Prepared;
            c.name="prepared-op"+std::to_string(op)+"-order"+std::to_string(order)+"-consumer"+std::to_string(consumer)+(slice ? "-slice" : "-full");
            c.left=f.p7.get(); c.index=f.index.get(); c.prepared=f.prepared(op,order,consumer,slice); cases.push_back(std::move(c));
        }
    }
    for (uint32_t tuple=0;tuple<3;++tuple) {
        for (uint32_t mode:std::vector<uint32_t>{CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT,CUGEO_GEOMETRY_CUDA_PAIR_INDEXED}) {
            for (uint64_t n:mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED ? std::vector<uint64_t>{0,1,1024,65536} : std::vector<uint64_t>{2}) {
                Case c; c.kind=Kind::DWithinPairs; c.tuple=tuple; c.name="dwithin-tuple"+std::to_string(tuple)+"-mode"+std::to_string(mode)+"-n"+std::to_string(n);
                c.left=tuple==2 ? (mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT ? f.z1.get() : f.z2.get()) : (mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT ? f.p1.get() : f.p2.get());
                c.right=tuple==1 ? (mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT ? f.z1.get() : f.z2.get()) : (mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT ? f.p1.get() : f.p2.get());
                c.proximity.mode=mode; c.proximity.pair_count=n; c.proximity.radius=descriptor<cugeo_geometry_cuda_radius_desc>();
                if (mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED) {
                    c.proximity.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR; c.proximity.radius.count=n;
                    for (uint64_t i=0;i<n;++i) { c.lm.push_back(i%7 ? i%2 : UINT64_MAX); c.rm.push_back(i%11 ? i%2 : UINT64_MAX); c.radii.push_back(.5); c.validity.push_back(i%5!=0); }
                } else { c.proximity.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR; c.proximity.radius.count=1; c.proximity.radius.scalar_validity=1; c.proximity.radius.scalar_value=.5; }
                cases.push_back(std::move(c));
            }
        }
    }
    for (uint32_t order=0;order<2;++order) for (bool slice:{false,true}) {
        Case c; c.kind=Kind::Cursor; c.name="dwithin-cursor-order"+std::to_string(order)+(slice ? "-slice" : "-full");
        c.left=f.p7.get(); c.index=f.index.get(); c.prepared=f.prepared(CUGEO_GEOMETRY_CUDA_DWITHIN,order,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS,slice);
        c.prepared.radius=descriptor<cugeo_geometry_cuda_radius_desc>(); c.prepared.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR; c.prepared.radius.count=1;
        c.prepared.radius.scalar_validity=1; c.prepared.radius.scalar_value=.5; cases.push_back(std::move(c));
    }
    for (auto& c:cases) c.bind();
    expect(cases.size()==175,"declared metadata workload count changed"); return cases;
}
void emit_metadata(const Case& c) {
    if (c.kind==Kind::Pairing) {
        const auto& r=c.pairing;
        std::cout<<",\"family\":\"pairing\",\"operation\":"<<r.operation<<",\"order\":"<<r.operand_order
            <<",\"mode\":"<<r.mode<<",\"pair_count\":"<<r.pair_count<<",\"host_scan_bytes\":"<<r.point_indices_bytes+r.region_indices_bytes;
    } else if (c.kind==Kind::DWithinPairs) {
        const auto& r=c.proximity;
        std::cout<<",\"family\":\"dwithin_pairs\",\"operation\":6,\"tuple\":"<<c.tuple<<",\"mode\":"<<r.mode
            <<",\"pair_count\":"<<r.pair_count<<",\"radius_mode\":\""<<(r.radius.mode==CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR ? "scalar" : "per_pair")
            <<"\",\"host_scan_bytes\":"<<r.left_indices_bytes+r.right_indices_bytes+r.radius.host_validity_bytes;
    } else {
        const auto& r=c.prepared;
        const char* family=c.kind==Kind::Cursor ? "cursor" : "prepared";
        std::cout<<",\"family\":\""<<family<<"\",\"operation\":"<<r.operation<<",\"order\":"<<r.operand_order
            <<",\"consumer\":"<<r.consumer<<",\"left_offset\":"<<r.left_offset<<",\"left_count\":"<<r.left_count<<",\"host_scan_bytes\":0";
        if (r.operation==CUGEO_GEOMETRY_CUDA_DWITHIN) std::cout<<",\"radius_mode\":\"scalar\"";
    }
}
void contracts(Fixture& f,std::vector<Case>& cases) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto stats=descriptor<cugeo_geometry_cuda_stats>(); uint64_t receipt=0;
    for (const auto& c:cases) { cugeo::geometry::cuda::check(c.run(f,&receipt,&stats,&d),d); expect(receipt,"metadata receipt missing"); }
    auto reject=[&](Case c,cugeo_geometry_cuda_status expected) { c.bind(); receipt=99; const auto status=c.run(f,&receipt,&stats,&d); expect(status==expected && !receipt,"metadata negative contract mismatch"); };
    auto c=cases[0]; c.pairing.struct_size=sizeof(c.pairing)-1; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    c=cases[0]; c.pairing.struct_size=8; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    c=cases[0]; c.pairing.reserved[0]=1; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    c=cases[0]; c.pairing.flags=1; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    c=cases[0]; c.pairing.operation=CUGEO_GEOMETRY_CUDA_DWITHIN; reject(c,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
    c=cases[0]; c.pairing.operand_order=2; reject(c,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
    c=cases[0]; c.pairing.pair_count=0; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    c=cases[0]; c.pairing.point_indices=reinterpret_cast<const uint64_t*>(uintptr_t(8)); reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    c=cases[0]; c.left=f.z2.get(); reject(c,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
    c=cases[0]; c.left=f.p0.get(); c.right=f.z1.get(); c.pairing.mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION; c.pairing.pair_count=0;
    cugeo::geometry::cuda::check(c.run(f,&receipt,&stats,&d),d); // valid singleton even with an empty opposite side
    c.right=f.z0.get(); reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    c=cases[0]; c.left=f.p1.get(); c.right=f.z0.get(); c.pairing.mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT; c.pairing.pair_count=0;
    cugeo::geometry::cuda::check(c.run(f,&receipt,&stats,&d),d);
    c.left=f.p0.get(); reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    c=cases[0]; c.pairing.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED; c.pairing.pair_count=UINT64_MAX;
    reject(c,CUGEO_GEOMETRY_CUDA_CAPACITY); // reject byte overflow before touching a map
    struct Extended { cugeo_geometry_cuda_pairing_request request; uint64_t tail; } extended{cases[0].pairing,1};
    extended.request.struct_size=sizeof(extended);
    expect(cugeo_geometry_cuda::metadata_test::stage(Kind::Pairing,f.context.get(),f.p2.get(),f.z2.get(),nullptr,&extended.request,&receipt,&stats,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
        "nonzero future descriptor extension was accepted");
    extended.tail=0;
    cugeo::geometry::cuda::check(cugeo_geometry_cuda::metadata_test::stage(Kind::Pairing,f.context.get(),f.p2.get(),f.z2.get(),nullptr,&extended.request,&receipt,&stats,&d),d);
    auto other=cugeo::geometry::cuda::create_context(sample_options()); auto foreign=cugeo::geometry::cuda::upload(other,f.data.point_desc);
    c=cases[0]; c.left=foreign.get(); reject(c,CUGEO_GEOMETRY_CUDA_WRONG_OWNER);
    for (const auto& original:cases) if (original.kind==Kind::Pairing && original.pairing.mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED && original.pairing.pair_count==1024) {
        c=original; c.lm.back()=7; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        c=original; c.rm.back()=2; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR); break;
    }
    for (const auto& original:cases) if (original.kind==Kind::DWithinPairs && original.proximity.mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED && original.proximity.pair_count==1024) {
        c=original; c.validity.back()=2; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        c=original; c.proximity.radius.count=1023; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        c=original; c.proximity.radius.scalar_validity=1; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR); break;
    }
    for (const auto& original:cases) if (original.kind==Kind::Prepared || original.kind==Kind::Cursor) {
        c=original; auto& r=c.prepared;
        ++r.expected_region_identity.lo; reject(c,CUGEO_GEOMETRY_CUDA_STALE_RESOURCE); --r.expected_region_identity.lo;
        ++r.expected_key_version_hi; reject(c,CUGEO_GEOMETRY_CUDA_STALE_RESOURCE); --r.expected_key_version_hi;
        r.left_offset=UINT64_MAX; r.left_count=0; reject(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    }
    // These are host metadata successes, not semantic error short circuits.
    c=cases.back(); c.prepared.radius.scalar_value=-1; c.bind(); cugeo::geometry::cuda::check(c.run(f,&receipt,&stats,&d),d);
    c.prepared.radius.scalar_value=std::nan(""); cugeo::geometry::cuda::check(c.run(f,&receipt,&stats,&d),d);
    stats.struct_size=sizeof(stats)-1; expect(c.run(f,&receipt,&stats,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !receipt,"stats descriptor skipped"); stats.struct_size=sizeof(stats);
    expect(c.run(f,nullptr,&stats,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"output validation skipped");
    d.struct_size=sizeof(d)-1; expect(c.run(f,&receipt,&stats,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"diagnostic validation skipped");
    cugeo_geometry_cuda::metadata_test::private_contracts(f.context.get(),f.p7.get(),f.index.get(),f.prepared(1,0,CUGEO_GEOMETRY_CUDA_COUNT_ROWS,false));
}
}
int main(int argc,char** argv) {
    try {
        const bool timing=argc==3 && std::string(argv[1])=="--samples";
        expect(timing || (argc==2 && std::string(argv[1])=="--contracts"),"usage: metadata_stage --contracts | --samples 200");
        const unsigned samples=timing ? unsigned(std::stoul(argv[2])) : 0;
        expect(!timing || samples==200,"declared workload requires exactly 200 samples");
        const auto setup_start=std::chrono::steady_clock::now();
        Fixture fixture; auto workload=cases(fixture); contracts(fixture,workload);
        const auto setup_end=std::chrono::steady_clock::now();
        if (!timing) { std::cout<<"175 request metadata cases and descriptor/owner/span/version/view negative contracts pass\n"; return 0; }
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto stats=descriptor<cugeo_geometry_cuda_stats>();
        auto build=descriptor<cugeo_geometry_cuda_build_info_t>(); cugeo::geometry::cuda::check(cugeo_geometry_cuda_build_info(CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP,&build,&d),d);
        const std::string contract=build.build_contract_json; auto start=contract.find("\"build_sha256\"");
        expect(start!=std::string::npos,"build identity missing"); start=contract.find(':',start); start=contract.find('"',start)+1;
        const auto hash=contract.substr(start,contract.find('"',start)-start);
        expect(hash.size()==64,"invalid build hash");
        std::cout<<"{\"schema_version\":1,\"stage\":\"package_private_request_metadata\",\"case_count\":175,\"samples_per_case\":200,\"contracts_passed\":true,\"contract_checks\":"<<contract_checks
            <<",\"setup_ms\":"<<std::chrono::duration<double,std::milli>(setup_end-setup_start).count()<<",\"build_sha256\":\""<<hash<<"\",\"cases\":[";
        bool first=true; uint64_t checksum=0;
        for (const auto& c:workload) {
            uint64_t receipt=0; cugeo::geometry::cuda::check(c.run(fixture,&receipt,&stats,&d),d); // Explicit one-call untimed warmup per case.
            std::vector<uint64_t> times; times.reserve(samples);
            for (unsigned i=0;i<samples;++i) {
                const auto before=std::chrono::steady_clock::now(); const auto status=c.run(fixture,&receipt,&stats,&d);
                const auto after=std::chrono::steady_clock::now(); cugeo::geometry::cuda::check(status,d); checksum+=receipt;
                times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(after-before).count());
            }
            if (!first) std::cout<<','; first=false;
            std::cout<<"{\"id\":\""<<c.name<<"\""; emit_metadata(c);
            std::cout<<",\"status\":0,\"receipt\":"<<receipt<<",\"raw_ns\":[";
            for (unsigned i=0;i<times.size();++i) { if (i) std::cout<<','; std::cout<<times[i]; }
            std::cout<<"]}";
        }
        std::cout<<"],\"receipt_checksum\":"<<checksum<<",\"build_contract\":"<<contract<<",\"mapped_libraries\":[";
        std::ifstream maps("/proc/self/maps"); std::set<std::string> paths; std::string line;
        while (std::getline(maps,line)) { const auto path=line.find('/'); if (path!=std::string::npos) paths.insert(line.substr(path)); }
        first=true; for (const auto& path:paths) { if (!first) std::cout<<','; first=false; std::cout<<std::quoted(path); }
        std::cout<<"]}\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
