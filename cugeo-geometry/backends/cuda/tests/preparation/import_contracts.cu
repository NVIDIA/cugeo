// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Actual import helpers and same-stream CUB reuse, with independent byte oracles.
#include CUGEO_GEOMETRY_CUDA_PREPARATION_QUERY_SOURCE
#include "geometry/proximity.cuh"
#include <array>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

namespace proof {
namespace metadata=cugeo_geometry_cuda::preparation::metadata;
uint64_t checks=0,projection_cases=0,metadata_cases=0,descriptor_cases=0,rejections=0,checked_bytes=0;
uint64_t device_projection_cases=0,device_checked_bytes=0;
void expect(bool value,const char* why) { ++checks; if (!value) throw std::runtime_error(why); }
template<class F> void reject(F f) {
    bool failed=false; try { f(); } catch (const sx::Failure&) { failed=true; }
    expect(failed,"invalid bounded extent accepted"); ++rejections;
}
struct Stream {
    cudaStream_t value=nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};
void views() {
    sx::DeviceArena owner;
    const auto gran=sx::DeviceArena::granularity(0); owner.reserve(4096,gran,0);
    auto first=owner.allocate_view(512),second=owner.allocate_view(512);
    auto* start=first.allocate<uint8_t>(1);
    reject([&]{first.allocate<uint64_t>(33);});
    expect(first.allocate<uint64_t>(32)==reinterpret_cast<uint64_t*>(start+256),"failed view allocation moved cursor");
    reject([&]{first.allocate<uint8_t>(1);});
    reject([&]{second.allocate<uint64_t>(UINT64_MAX);});
    auto moved=std::move(second);
    reject([&]{second.allocate<uint8_t>(1);});
    expect(moved.allocate<uint8_t>(512)==start+512,"views alias or move lost extent");
    expect(!first.allocate<int>(0),"zero allocation is not empty");
    reject([&]{owner.allocate_view(UINT64_MAX);});
    expect(owner.allocate_view(256).data()==start+1024,"failed owner allocation moved cursor");
}
void projection(cudaStream_t stream) {
    constexpr uint64_t n=521;
    const uint64_t bits[]={0,UINT64_C(0x8000000000000000),1,UINT64_C(0x8000000000000001),
        UINT64_C(0x7fefffffffffffff),UINT64_C(0xffefffffffffffff),UINT64_C(0x7ff8000000001234),UINT64_C(0x7ff0000000000000)};
    std::vector<uint64_t> source(n*4),heads(n),actual(n*2+4),prefix(n);
    for (uint64_t i=0;i<n;++i) {
        source[4*i]=bits[i%8]; source[4*i+1]=bits[(i+3)%8];
        source[4*i+2]=UINT64_C(0x7ff0000000000001)+i; source[4*i+3]=UINT64_MAX;
        heads[i]=i%17==0;
    }
    const auto pc=primitive_context(); const auto bytes=primitive_bytes(pc,CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,n);
    const auto logical=sx::layout_bytes({(n*2+4)*8,n*8,n*8,bytes});
    sx::DeviceArena owner; Drain drain; owner.reserve(logical,64ull<<20,0);
    auto payload=owner.allocate_view(sx::layout_bytes({(n*2+4)*8,n*8,n*8}));
    auto scratch=owner.allocate_view(bytes);
    auto* out=payload.allocate<uint64_t>(n*2+4); auto* flags=payload.allocate<uint64_t>(n); auto* result=payload.allocate<uint64_t>(n);
    cugeo_geometry_cuda_rt_query_stats initial{}; upload(flags,heads.data(),n,initial);
    for (uint64_t count:{0ull,1ull,17ull,127ull,128ull,129ull,521ull})
    for (uint64_t chunk:{32ull,96ull,256ull,8ull<<20}) {
        check(cudaMemsetAsync(out,0xa5,(n*2+4)*8,stream)); cugeo_geometry_cuda_rt_query_stats stats{};
        cugeo_geometry_cuda::preparation::project_host_xy(reinterpret_cast<double*>(out+2),reinterpret_cast<const double*>(source.data()),
            count,scratch.data(),scratch.size_bytes(),stream,
            [&](double* to,const double* from,uint64_t length){upload(to,from,length,stats);},cancelled,[&]{launched(stats);},chunk);
        auto scan=primitive_request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,n); scan.input={flags,n*8}; scan.output={result,n*8};
        // No fence separates the final projection from actual CUB scratch reuse.
        primitive_execute(pc,scan,{scratch.data(),scratch.size_bytes()});
        check(cudaMemcpyAsync(actual.data(),out,actual.size()*8,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(prefix.data(),result,n*8,cudaMemcpyDeviceToHost,stream)); check(cudaStreamSynchronize(stream));
        for (uint64_t i=0;i<actual.size();++i) {
            const auto wanted=i>=2 && i<2+2*count ? source[4*((i-2)/2)+(i-2)%2] : UINT64_C(0xa5a5a5a5a5a5a5a5);
            expect(actual[i]==wanted,"projected XY or output canary changed");
        }
        uint64_t sum=0; for (uint64_t i=0;i<n;++i) {expect(prefix[i]==sum,"CUB phase reused live staging storage"); sum+=heads[i];}
        expect(stats.h2d_bytes==count*32,"projection transport extent changed"); ++projection_cases;
    }
}
void device_projection(cudaStream_t stream) {
    constexpr uint64_t n=32769;
    const uint64_t bits[]={0,UINT64_C(0x8000000000000000),1,UINT64_C(0x8000000000000001),
        UINT64_C(0x7fefffffffffffff),UINT64_C(0xffefffffffffffff),UINT64_C(0x7ff8000000001234),UINT64_C(0x7ff0000000000000)};
    std::vector<uint64_t> source(n*4+4),after(source.size()),actual(n*2+4);
    for (uint64_t i=0;i<source.size();++i) source[i]=bits[i%8];
    for (uint64_t i=0;i<n;++i) {
        source[4*i+2]=bits[i%8]; source[4*i+3]=bits[(i+3)%8];
        source[4*i+4]=UINT64_C(0x7ff0000000000001)+i;source[4*i+5]=UINT64_MAX;
    }
    sx::DeviceArena owner; Drain drain;
    owner.reserve(sx::layout_bytes({source.size()*8,actual.size()*8}),64ull<<20,0);
    auto* input=owner.allocate<uint64_t>(source.size()); auto* output=owner.allocate<uint64_t>(actual.size());
    check(cudaMemcpyAsync(input,source.data(),source.size()*8,cudaMemcpyHostToDevice,stream));
    const auto project=[&](double* to,const double* from,uint64_t count,cugeo_geometry_cuda_rt_query_stats& stats) {
        cugeo_geometry_cuda::preparation::project_device_xy(to,from,count,stream,cancelled,[&]{launched(stats);});
    };
    cugeo_geometry_cuda_rt_query_stats rejected{};
    reject([&]{project(nullptr,reinterpret_cast<double*>(input+2),1,rejected);});
    reject([&]{project(reinterpret_cast<double*>(output+2),nullptr,1,rejected);});
    reject([&]{project(reinterpret_cast<double*>(output+2),reinterpret_cast<double*>(input+2),UINT64_MAX/32+1,rejected);});
    expect(rejected.launches==0,"invalid device projection submitted work");
    project(nullptr,nullptr,0,rejected);
    expect(rejected.launches==0,"empty device projection submitted work");
    for (uint64_t count:{0ull,1ull,17ull,127ull,128ull,129ull,521ull,32768ull,32769ull}) {
        check(cudaMemsetAsync(output,0xa5,actual.size()*8,stream)); cugeo_geometry_cuda_rt_query_stats stats{};
        project(reinterpret_cast<double*>(output+2),reinterpret_cast<const double*>(input+2),count,stats);
        check(cudaMemcpyAsync(actual.data(),output,actual.size()*8,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(after.data(),input,source.size()*8,cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for (uint64_t i=0;i<actual.size();++i) {
            const auto wanted=i>=2 && i<2+2*count ? source[2+4*((i-2)/2)+(i-2)%2] : UINT64_C(0xa5a5a5a5a5a5a5a5);
            expect(actual[i]==wanted,"device projected XY or output canary changed");
        }
        for (uint64_t i=0;i<source.size();++i) expect(after[i]==source[i],"device projection changed its source");
        expect(stats.launches==(count!=0) && !stats.h2d_bytes && !stats.d2h_bytes,"device projection launch/transfer accounting differs");
        device_checked_bytes+=(source.size()+actual.size())*8; ++device_projection_cases;
    }    // query.h: absent slots are ignored, so an XY caller may leave Z and M
    // unwritten. Only X and Y are written here; preparation_import_contracts_initcheck
    // fails if the projection reads the other two.
    std::unique_ptr<uint64_t,decltype(&cudaFree)> xy_only(nullptr,cudaFree);
    {uint64_t* raw=nullptr; check(cudaMalloc(&raw,n*32)); xy_only.reset(raw);}
    check(cudaMemcpy2DAsync(xy_only.get(),32,source.data()+2,32,16,n,cudaMemcpyHostToDevice,stream));
    check(cudaMemsetAsync(output,0xa5,actual.size()*8,stream)); cugeo_geometry_cuda_rt_query_stats stats{};
    project(reinterpret_cast<double*>(output+2),reinterpret_cast<const double*>(xy_only.get()),n,stats);
    check(cudaMemcpyAsync(actual.data(),output,actual.size()*8,cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    for (uint64_t i=0;i<actual.size();++i) {
        const auto wanted=i>=2 && i<2+2*n ? source[2+4*((i-2)/2)+(i-2)%2] : UINT64_C(0xa5a5a5a5a5a5a5a5);
        expect(actual[i]==wanted,"device projection of XY-only coordinates or output canary changed");
    }
    device_checked_bytes+=actual.size()*8; ++device_projection_cases;
}
uint64_t offset_value(unsigned field,uint64_t i,uint64_t n,unsigned pattern) {
    const auto base=UINT64_MAX-7;
    if (pattern==1) return base+i%2;
    return base+(field+3)*i+uint64_t(pattern==2 && n>2 && i+1==n);
}
uint8_t byte_value(unsigned field,uint64_t i,uint64_t n,unsigned pattern) {
    return uint8_t(pattern==1 ? i%2 : field+2+uint64_t(pattern==2 && n>1 && i+1==n));
}
std::array<metadata::Span,6> spans(std::array<std::vector<uint8_t>,6>& values,uint64_t n,unsigned pattern,unsigned alignment,
                                 const std::array<void*,6>& destinations) {
    std::array<metadata::Span,6> out{};
    for (unsigned f=0;f<6;++f) {
        const auto bytes=n*(f<3 ? 8 : 1); values[f].resize(bytes+alignment+1); auto* p=values[f].data()+alignment;
        for (uint64_t i=0;i<n;++i) {
            if (f<3) {const auto value=offset_value(f,i,n,pattern); std::memcpy(p+8*i,&value,8);}
            else p[i]=byte_value(f,i,n,pattern);
        }
        out[f]={static_cast<metadata::Field>(f),p,bytes,destinations[f],bytes,n};
    }
    return out;
}
void descriptors() {
    std::array<void*,6> destinations{};
    for (unsigned f=0;f<6;++f) destinations[f]=reinterpret_cast<void*>(UINT64_C(0x10000000)+f*UINT64_C(0x4000000));
    for (uint64_t n:{0ull,1ull,2ull,3ull,8191ull,8192ull,8193ull,65535ull,65536ull,65537ull})
    for (unsigned alignment:{0u,1u,3u,7u}) for (unsigned pattern:{0u,1u,2u}) {
        std::array<std::vector<uint8_t>,6> values; const auto input=spans(values,n,pattern,alignment,destinations);
        for (uint64_t minimum:{0ull,65536ull}) for (uint64_t slice:{8ull,31ull,4096ull,1048576ull}) {
            metadata::Recognition state(input,minimum); uint64_t scanned=0,materialized=0;
            while (!state.done()) {const auto progress=state.advance(slice); expect(progress && progress<=slice,"recognition failed bounded progress");}
            for (unsigned f=0;f<6;++f) {
                const auto bytes=input[f].source_bytes; const bool inspect=bytes && bytes>=minimum;
                const bool encoded=inspect && (pattern==0 || n<=(f<3 ? 2u : 1u));
                expect(state.parameters.items[f].encoded==encoded,"recognition accepted irregular metadata or rejected an affine fixture");
                scanned+=inspect ? bytes : 0; materialized+=encoded ? bytes : 0;
            }
            expect(state.scanned_bytes==scanned && state.materialized_bytes==materialized,"recognition byte accounting differs"); ++descriptor_cases;
        }
    }
    std::array<std::vector<uint8_t>,6> values; const auto good=spans(values,3,0,0,destinations);
    for (unsigned failure=0;failure<8;++failure) {
        auto bad=good;
        if (failure==0) bad[0].count=UINT64_MAX;
        if (failure==1) {bad[0].source=reinterpret_cast<void*>(1);bad[5].source_bytes=0;}
        if (failure==2) bad[0].source=nullptr;
        if (failure==3) bad[0].source=reinterpret_cast<void*>(UINTPTR_MAX-7);
        if (failure==4) bad[0].destination=reinterpret_cast<void*>(UINTPTR_MAX-7);
        if (failure==5) bad[0].destination=reinterpret_cast<void*>(1);
        if (failure==6) bad[1].destination=bad[0].destination;
        if (failure==7) bad[5].field=metadata::Field::States;
        reject([&]{metadata::Recognition state(bad,0);});
    }
    metadata::Recognition state(good,0); reject([&]{state.advance(0);}); reject([&]{state.advance(7);});
}
void materialization(cudaStream_t stream) {
    constexpr uint64_t n=65537;
    sx::DeviceArena owner; Drain drain; owner.reserve(sx::layout_bytes({n*8+32,n*8+32,n*8+32,n+32,n+32,n+32}),64ull<<20,0);
    std::array<void*,6> destination{}; std::array<uint8_t*,6> storage{};
    for (unsigned f=0;f<6;++f) {storage[f]=owner.allocate<uint8_t>(n*(f<3 ? 8 : 1)+32); destination[f]=storage[f]+16;}
    for (unsigned pattern:{0u,1u,2u}) for (unsigned alignment:{0u,1u,3u,7u}) {
        std::array<std::vector<uint8_t>,6> values; const auto input=spans(values,n,pattern,alignment,destination);
        for (unsigned f=0;f<6;++f) check(cudaMemsetAsync(storage[f],0xa5,input[f].source_bytes+32,stream));
        cugeo_geometry_cuda_rt_query_stats stats{};
        metadata::upload(input,stream,[&](void* to,const void* from,uint64_t bytes){upload(static_cast<uint8_t*>(to),static_cast<const uint8_t*>(from),bytes,stats);},
            cancelled,[&]{launched(stats);});
        for (unsigned f=0;f<6;++f) {
            const auto bytes=input[f].source_bytes; std::vector<uint8_t> got(bytes+32);
            check(cudaMemcpyAsync(got.data(),storage[f],got.size(),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            expect(std::memcmp(got.data()+16,input[f].source,bytes)==0,"materialized metadata bytes differ");
            for (unsigned j=0;j<16;++j) expect(got[j]==0xa5 && got[bytes+16+j]==0xa5,"metadata canary overwritten");
            checked_bytes+=got.size();
        }
        expect(stats.h2d_bytes==(pattern==0 ? 0 : n*27),"metadata fallback traffic differs"); ++metadata_cases;
    }
}
__global__ void region_steps(RegionView z,int* out) {
    const unsigned i=threadIdx.x; if (i>=4) return;
    const double px=i==0 ? 1 : i==1 ? 0 : i==2 ? 3 : 4,py=i==3 ? 4 : 1;
    cugeo_geometry_cuda::geometry::State state{}; state.ring=UINT64_MAX;
    int result=-1;
    for (unsigned k=0;k<256 && result<0;++k) result=cugeo_geometry_cuda::geometry::step(state,z,px,py,cugeo_geometry_cuda::geometry::NoSkip{});
    out[5*i]=result;
    for (unsigned radius=0;radius<4;++radius) {
        cugeo_geometry_cuda::proximity::RegionState distance{}; result=-1;
        for (unsigned k=0;k<256 && result<0;++k) result=cugeo_geometry_cuda::proximity::step(distance,z,px,py,double(radius));
        out[5*i+1+radius]=result;
    }
}
void coordinate_views(cudaStream_t stream) {
    const std::vector<double> xy{0,0,2,0,2,2,0,2,0,0};
    std::vector<double> full(20,0); for (unsigned i=0;i<5;++i) {full[4*i]=xy[2*i];full[4*i+1]=xy[2*i+1];}
    const uint64_t rows[2]={0,1},rings[2]={0,5};
    sx::DeviceArena owner; Drain drain; owner.reserve(4096,64ull<<20,0);
    auto* a=owner.allocate<double>(20); auto* b=owner.allocate<double>(10); auto* rp=owner.allocate<uint64_t>(2);
    auto* rc=owner.allocate<uint64_t>(2); auto* out=owner.allocate<int>(20); cugeo_geometry_cuda_rt_query_stats stats{};
    upload(a,full.data(),20,stats); upload(b,xy.data(),10,stats); upload(rp,rows,2,stats); upload(rc,rings,2,stats);
    RegionView view; view.row_parts=rp; view.part_rings=rp; view.ring_coordinates=rc;
    view.rows=view.parts=view.rings=1; view.vertices=5;
    const int wanted[20]={2,1,1,1,1, 1,1,1,1,1, 0,0,1,1,1, 0,0,0,0,1};
    for (unsigned stride:{2u,4u}) {
        view.coordinates=stride==2 ? b : a; view.coordinate_stride=stride;
        region_steps<<<1,32,0,stream>>>(view,out); check(cudaGetLastError());
        int result[20]{}; check(cudaMemcpyAsync(result,out,sizeof(result),cudaMemcpyDeviceToHost,stream)); check(cudaStreamSynchronize(stream));
        for (unsigned i=0;i<20;++i) expect(result[i]==wanted[i],"compact/full region classification or proximity step differs");
    }
}
}
int main() {
    try {
        check(cudaSetDevice(0)); check(cudaFree(nullptr)); proof::Stream stream;
        RunContext context; context.stream=stream.value; RunScope scope(context);
        proof::views(); proof::descriptors(); proof::projection(stream.value); proof::device_projection(stream.value);
        proof::materialization(stream.value); proof::coordinate_views(stream.value);
        check(cudaStreamSynchronize(stream.value));
        std::cout<<"{\"passed\":true,\"scope\":\"private_import_helpers\",\"projection_cases\":"<<proof::projection_cases
                 <<",\"device_projection_cases\":"<<proof::device_projection_cases<<",\"device_checked_bytes\":"<<proof::device_checked_bytes
                 <<",\"metadata_cases\":"<<proof::metadata_cases<<",\"descriptor_cases\":"<<proof::descriptor_cases
                 <<",\"rejections\":"<<proof::rejections<<",\"checked_bytes\":"<<proof::checked_bytes
                 <<",\"assertions\":"<<proof::checks<<",\"qualification\":false}\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
