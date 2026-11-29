// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The host pairing entry is checked against the stored independent SQL corpus;
// this differential uses it as the device entry's oracle.
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include "../../examples/sample_data.h"
#include <cuda_runtime_api.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>
using namespace cugeo::geometry::cuda;
namespace {
void expect(bool value,const std::string& message) { if (!value) throw std::runtime_error(message); }
void cuda(cudaError_t status,const char* what) { expect(status==cudaSuccess,std::string("CUDA: ")+what); }
struct Maps { std::vector<uint64_t> points,regions; };
struct Run { cugeo_geometry_cuda_status status{}; std::string message; std::vector<uint8_t> values,valid; cugeo_geometry_cuda_stats stats{}; };
Run collect(cugeo_geometry_cuda_status status,cugeo_geometry_cuda_result* raw,const cugeo_geometry_cuda_diagnostic& d,const cugeo_geometry_cuda_stats& stats,uint64_t count) {
    result out(raw); Run run{status,d.message,{},{},stats};
    if (status) { expect(!raw,"a failed call published a result"); return run; }
    expect(info(out).length==count,"result length is not pair_count");
    run.values.resize(count); run.valid.resize(count); auto diagnostic=descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_result_copy_booleans_host(out.get(),run.values.data(),run.valid.data(),count,&diagnostic),diagnostic);
    return run;
}
// One spare entry past the span, out of range for every geometry here, so a
// read past pair_count fails the call and a span may start 4 bytes in.
struct DeviceMap {
    void* pointer=nullptr;
    DeviceMap(std::vector<uint64_t> host,cudaStream_t stream) {
        host.push_back(UINT64_MAX-1);
        cuda(cudaMalloc(&pointer,host.size()*8),"map allocation");
        cuda(cudaMemcpyAsync(pointer,host.data(),host.size()*8,cudaMemcpyHostToDevice,stream),"map upload");
        cuda(cudaStreamSynchronize(stream),"map upload");
    }
    ~DeviceMap() { cudaFree(pointer); }
    const uint64_t* rows() const { return static_cast<const uint64_t*>(pointer); }
};
struct Fixture {
    sample_data data{}; context c; CUcontext native=nullptr; int32_t ordinal=0; cudaStream_t producer=nullptr;
    Fixture() {
        sample_initialize(&data); c=create_context(sample_options()); auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_context_cuda_identity(c.get(),&native,&ordinal,&d),d);
        cuda(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking),"producer stream");
    }
    ~Fixture() { cudaStreamDestroy(producer); }
    Run host(const geometry& p,const geometry& z,uint32_t op,const Maps& maps,const std::function<void(cugeo_geometry_cuda_pairing_request&)>& edit={},uint32_t order=0) {
        auto r=descriptor<cugeo_geometry_cuda_pairing_request>(); r.operation=op; r.operand_order=order; r.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
        r.pair_count=maps.points.size(); r.point_indices=maps.points.data(); r.region_indices=maps.regions.data();
        r.point_indices_bytes=r.region_indices_bytes=maps.points.size()*8; if (edit) edit(r);
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto stats=descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw=nullptr;
        const auto status=cugeo_geometry_cuda_evaluate_pairing(c.get(),p.get(),z.get(),&r,&raw,&stats,&d); return collect(status,raw,d,stats,r.pair_count);
    }
    cugeo_geometry_cuda_cuda_pairing_desc request(uint32_t op,uint32_t order,const uint64_t* points,const uint64_t* regions,uint64_t count) const {
        auto r=descriptor<cugeo_geometry_cuda_cuda_pairing_desc>(); r.operation=op; r.operand_order=order; r.pair_count=count;
        r.point_rows=points; r.region_rows=regions; r.point_rows_bytes=r.region_rows_bytes=count*8;
        r.cuda_context=native; r.device_ordinal=ordinal; r.producer_stream=reinterpret_cast<CUstream>(producer); return r;
    }
    Run device(const geometry& p,const geometry& z,const cugeo_geometry_cuda_cuda_pairing_desc& r) {
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto stats=descriptor<cugeo_geometry_cuda_stats>(); cugeo_geometry_cuda_result* raw=nullptr;
        const auto status=cugeo_geometry_cuda_evaluate_pairing_device(c.get(),p.get(),z.get(),&r,&raw,&stats,&d); return collect(status,raw,d,stats,r.pair_count);
    }
    Run device(const geometry& p,const geometry& z,uint32_t op,const Maps& maps,const std::function<void(cugeo_geometry_cuda_cuda_pairing_desc&)>& edit={},uint32_t order=0) {
        DeviceMap points(maps.points,producer),regions(maps.regions,producer);
        auto r=request(op,order,points.rows(),regions.rows(),maps.points.size()); if (edit) edit(r); return device(p,z,r);
    }
};
// A host copy of a map that ends where an inaccessible page begins, so the host
// entry fails on any read past its pair_count entries.
struct GuardedMap {
    void* base=MAP_FAILED; size_t bytes=0; uint64_t* rows=nullptr;
    explicit GuardedMap(const std::vector<uint64_t>& host) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE)),data=(host.size()*8+page-1)/page*page; bytes=data+page;
        base=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); expect(base!=MAP_FAILED,"guarded map allocation");
        expect(!mprotect(static_cast<char*>(base)+data,page,PROT_NONE),"guard page");
        rows=reinterpret_cast<uint64_t*>(static_cast<char*>(base)+data)-host.size(); std::copy(host.begin(),host.end(),rows);
    }
    ~GuardedMap() { if (base!=MAP_FAILED) munmap(base,bytes); }
};
// Seeded maps longer than one point tile: missing operands on either side,
// duplicates and rows in no order.
Maps random_maps(uint64_t points,uint64_t regions,uint32_t seed) {
    std::mt19937_64 random(seed); Maps maps;
    for (int i=0;i<1000;++i) {
        maps.points.push_back(random()%10==0 ? UINT64_MAX : random()%points);
        maps.regions.push_back(random()%10==0 ? UINT64_MAX : random()%regions);
    }
    return maps;
}
void parity(Fixture& f,const geometry& p,const geometry& z,uint64_t region_rows) {
    const auto maps=random_maps(f.data.point_desc.rows,region_rows,843);
    const GuardedMap points(maps.points),regions(maps.regions);
    const auto guarded=[&](cugeo_geometry_cuda_pairing_request& r) { r.point_indices=points.rows; r.region_indices=regions.rows; };
    for (uint32_t op:{CUGEO_GEOMETRY_CUDA_INTERSECTS,CUGEO_GEOMETRY_CUDA_CONTAINS,CUGEO_GEOMETRY_CUDA_WITHIN,CUGEO_GEOMETRY_CUDA_COVERS,CUGEO_GEOMETRY_CUDA_COVERED_BY,CUGEO_GEOMETRY_CUDA_TOUCHES}) for (uint32_t order=0;order<2;++order) {
        const auto label="seed 843 operation "+std::to_string(op)+" order "+std::to_string(order)+": ";
        const auto oracle=f.host(p,z,op,maps,guarded,order),run=f.device(p,z,op,maps,{},order);
        expect(!oracle.status && !run.status,label+"rejected: "+oracle.message+run.message);
        expect(run.values==oracle.values && run.valid==oracle.valid,label+"values or validity differ from the host entry");
        // The header's contract: the device entry copies no map between host
        // and device; the host entry stages both maps.
        expect(oracle.stats.h2d_bytes>=16*maps.points.size() && run.stats.h2d_bytes==0,label+"device maps copied to the device");
        expect(run.stats.d2h_bytes<8*maps.points.size(),label+"a device map was read back");
    }
}
void status(const Run& run,cugeo_geometry_cuda_status expected,const std::string& what) {
    expect(run.status==expected,what+": status "+std::to_string(run.status)+" ("+run.message+"), expected "+std::to_string(expected));
}
}
int main() {
    try {
        Fixture f; auto p=upload(f.c,f.data.point_desc),z=upload(f.c,f.data.region_desc);
        parity(f,p,z,f.data.region_desc.rows); parity(f,p,p,f.data.point_desc.rows);
        const auto maps=random_maps(f.data.point_desc.rows,f.data.region_desc.rows,7); const uint32_t op=CUGEO_GEOMETRY_CUDA_INTERSECTS;
        auto bad=maps; bad.points[900]=f.data.point_desc.rows; bad.regions[700]=f.data.region_desc.rows;
        auto run=f.device(p,z,op,bad);
        status(run,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"out-of-range region row"); status(f.host(p,z,op,bad),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host out-of-range region row");
        expect(run.message.find("pair 700 ")!=std::string::npos && run.message.find("region")!=std::string::npos,"range diagnostic does not name pair 700's region row: "+run.message);
        bad.points[700]=f.data.point_desc.rows; run=f.device(p,z,op,bad);
        expect(run.message.find("pair 700 ")!=std::string::npos && run.message.find("Point")!=std::string::npos,"range diagnostic does not name pair 700's Point row first: "+run.message);
        // A range error in the last tile precedes the CRS error of pair 0.
        auto foreign=f.data.region_desc; foreign.identity.srid=3857; auto other_crs=upload(f.c,foreign);
        auto crs=maps; crs.points[0]=crs.regions[0]=0;
        status(f.device(p,other_crs,op,crs),CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"CRS mismatch");
        crs.regions.back()=f.data.region_desc.rows;
        status(f.device(p,other_crs,op,crs),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"range before CRS"); status(f.host(p,other_crs,op,crs),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host range before CRS");
        // The CRS diagnostic names the region family of the first present pair,
        // at position 1 of the second tile (sample_options' point_tile is 128)
        // where the tile's pair 0 has a Polygon: the SQL oracle's text, as
        // tests/classification/postgis-pairs.bin records it.
        Maps late{std::vector<uint64_t>(130,UINT64_MAX),std::vector<uint64_t>(130,0)}; late.points[129]=0; late.regions[129]=1;
        const std::string mixed="ST_Intersects: Operation on mixed SRID geometries (Point, 4326) != (MultiPolygon, 3857)";
        run=f.device(p,other_crs,op,late); const auto host_late=f.host(p,other_crs,op,late);
        status(run,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"late CRS mismatch"); status(host_late,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"host late CRS mismatch");
        expect(run.message==mixed && host_late.message==mixed,"CRS diagnostic does not name pair 129's MultiPolygon: "+run.message+" / "+host_late.message);
        // The range check precedes the region family check and result
        // admission, as in the host entry: a LineString region row, and
        // more pairs than sample_options' output_rows (1024), refuse only
        // in-range maps.
        auto line_desc=f.data.region_desc; const uint8_t line_families[2]{3,2}; line_desc.families=line_families; auto lines=upload(f.c,line_desc);
        status(f.device(p,lines,op,maps),CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"LineString region row"); status(f.host(p,lines,op,maps),CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"host LineString region row");
        status(f.device(p,lines,op,bad),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"range before region family"); status(f.host(p,lines,op,bad),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host range before region family");
        auto wide=maps; wide.points.resize(1025,0); wide.regions.resize(1025,0);
        status(f.device(p,z,op,wide),CUGEO_GEOMETRY_CUDA_CAPACITY,"pairs beyond output_rows"); status(f.host(p,z,op,wide),CUGEO_GEOMETRY_CUDA_CAPACITY,"host pairs beyond output_rows");
        wide.regions.back()=f.data.region_desc.rows;
        status(f.device(p,z,op,wide),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"range before result admission"); status(f.host(p,z,op,wide),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host range before result admission");
        // The range pass launches one resident wave of threads, far fewer than
        // 2^22 on any GPU, so a bad last entry is found only by a later
        // grid stride.
        const uint64_t strided=(uint64_t{1}<<22)+16,outside=f.data.region_desc.rows; void* far[2]{};
        for (auto& rows:far) { cuda(cudaMalloc(&rows,strided*8),"strided map"); cuda(cudaMemsetAsync(rows,0,strided*8,f.producer),"strided map"); }
        cuda(cudaMemcpyAsync(static_cast<uint64_t*>(far[1])+strided-1,&outside,8,cudaMemcpyHostToDevice,f.producer),"strided map");
        run=f.device(p,z,f.request(op,0,static_cast<const uint64_t*>(far[0]),static_cast<const uint64_t*>(far[1]),strided));
        for (auto rows:far) cudaFree(rows);
        status(run,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"bad entry past the first grid stride");
        expect(run.message.find("pair "+std::to_string(strided-1)+" ")!=std::string::npos,"range diagnostic does not name the last pair: "+run.message);
        // An empty domain evaluates nothing, so its CRS mismatch is no error.
        run=f.device(p,other_crs,f.request(op,0,nullptr,nullptr,0)); expect(!run.status && run.values.empty(),"empty device domain rejected: "+run.message);
        status(f.device(p,z,op,maps,[](auto& r) { r.point_rows_bytes-=8; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"short Point map");
        status(f.host(p,z,op,maps,[](auto& r) { r.point_indices_bytes-=8; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host short Point map");
        auto misaligned=[](const uint64_t* rows) { return reinterpret_cast<const uint64_t*>(reinterpret_cast<const char*>(rows)+4); };
        status(f.device(p,z,op,maps,[&](auto& r) { r.region_rows=misaligned(r.region_rows); }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned region map");
        const std::vector<uint64_t> spare(maps.regions.size()+1);
        status(f.host(p,z,op,maps,[&](auto& r) { r.region_indices=misaligned(spare.data()); }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host misaligned region map");
        // With no pairs neither entry reads a map, but both keep the span rules:
        // zero map bytes, and a non-null map 8-byte aligned.
        run=f.device(p,z,f.request(op,0,spare.data(),spare.data(),0)); expect(!run.status,"empty domain with unread host-memory maps rejected: "+run.message);
        status(f.device(p,z,f.request(op,0,misaligned(spare.data()),nullptr,0)),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"empty domain, misaligned map");
        status(f.host(p,z,op,Maps{},[&](auto& r) { r.point_indices=misaligned(spare.data()); }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host empty domain, misaligned map");
        auto sized=f.request(op,0,nullptr,nullptr,0); sized.point_rows_bytes=8;
        status(f.device(p,z,sized),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"empty domain with map bytes");
        status(f.host(p,z,op,Maps{},[](auto& r) { r.point_indices_bytes=8; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host empty domain with map bytes");
        status(f.device(p,z,op,maps,[](auto& r) { r.point_rows=nullptr; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing Point map");
        status(f.device(p,z,op,maps,[&](auto& r) { r.point_rows=maps.points.data(); }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host memory as the Point map");
        status(f.device(p,z,op,maps,[&](auto& r) { r.region_rows=maps.regions.data(); }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host memory as the region map");
        status(f.device(p,z,op,maps,[](auto& r) { r.cuda_context=nullptr; }),CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"foreign CUDA context");
        status(f.device(p,z,op,maps,[](auto& r) { ++r.device_ordinal; }),CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"foreign device");
        status(f.device(p,z,op,maps,[](auto& r) { r.producer_stream=nullptr; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"default producer stream");
        status(f.device(p,z,op,maps,[](auto& r) { r.reserved[3]=1; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved word");
        status(f.host(p,z,op,maps,[](auto& r) { r.reserved[3]=1; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host nonzero reserved word");
        status(f.device(p,z,op,maps,[](auto& r) { r.reserved0=1; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved0");
        status(f.device(p,z,op,maps,[](auto& r) { r.reserved1=1; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved1");
        status(f.device(p,z,op,maps,[](auto& r) { r.flags=1; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero flags");
        status(f.host(p,z,op,maps,[](auto& r) { r.flags=1; }),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"host nonzero flags");
        status(f.device(p,z,CUGEO_GEOMETRY_CUDA_DWITHIN,maps),CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"DWithin"); status(f.host(p,z,CUGEO_GEOMETRY_CUDA_DWITHIN,maps),CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"host DWithin");
        // The maps are read only after producer_stream's prior work: they
        // hold all-missing rows until a copy queued behind a held gate.
        DeviceMap points(std::vector<uint64_t>(maps.points.size(),UINT64_MAX),f.producer),regions(std::vector<uint64_t>(maps.regions.size(),UINT64_MAX),f.producer);
        cugeo::geometry::cuda::test_support::StreamGate gate(f.producer);
        cuda(cudaMemcpyAsync(points.pointer,maps.points.data(),maps.points.size()*8,cudaMemcpyHostToDevice,f.producer),"gated Point map");
        cuda(cudaMemcpyAsync(regions.pointer,maps.regions.data(),maps.regions.size()*8,cudaMemcpyHostToDevice,f.producer),"gated region map");
        std::thread opener([&] { gate.wait_entered(); std::this_thread::sleep_for(std::chrono::milliseconds(200)); gate.open(); });
        run=f.device(p,z,f.request(op,0,points.rows(),regions.rows(),maps.points.size())); opener.join();
        const auto oracle=f.host(p,z,op,maps);
        expect(!gate.expired() && !run.status && run.values==oracle.values && run.valid==oracle.valid,"device maps read before producer_stream's copy: "+run.message);
        std::cout<<"device pair maps equal the host entry for 12 operation/order pairs over two region layouts; range, span, ownership, envelope and stream contracts hold\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
