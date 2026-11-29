// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// End the allocation at the final record byte so memcheck catches aligned
// overreads. --control deliberately overruns it by one byte.
#include "../../src/io/wkb_decode.h"
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <utility>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void expect(bool v,const std::string& m) { if (!v) throw std::runtime_error(m); }
void cuda(cudaError_t s,const char* w) { if (s!=cudaSuccess) throw std::runtime_error(std::string(w)+": "+cudaGetErrorString(s)); }
void cuda(int s,const char* w) { cuda(static_cast<cudaError_t>(s),w); }
using Record=std::vector<uint8_t>;
void u32(Record& o,uint32_t v,bool le) { for (unsigned i=0;i<4;++i) o.push_back(uint8_t(v>>(8*(le?i:3-i)))); }
void f64(Record& o,double v,bool le) { uint64_t b;std::memcpy(&b,&v,8);for (unsigned i=0;i<8;++i) o.push_back(uint8_t(b>>(8*(le?i:7-i)))); }
struct Geo { Record bytes; std::vector<double> xy; };  // xy holds x,y,z,m per vertex
Geo point(bool le,double x,double y,unsigned extra=0) {
    Geo g;g.bytes={uint8_t(le)};u32(g.bytes,extra==0?1:extra==1?1001:3001,le);f64(g.bytes,x,le);f64(g.bytes,y,le);
    for (unsigned i=0;i<(extra==0?0:extra==1?1:2);++i) f64(g.bytes,7.5+i,le);
    g.xy={x,y,extra>=1?7.5:0.0,extra==2?8.5:0.0};return g;
}
// type 2 XY, 1002 Z, 2002 M, 3002 ZM: slots 2/3 hold Z/M or zero.
Geo line(bool le,uint32_t type,const std::vector<double>& xy) {
    const unsigned dim=type/1000;Geo g;g.bytes={uint8_t(le)};u32(g.bytes,type,le);u32(g.bytes,uint32_t(xy.size()/2),le);
    for (size_t i=0;i<xy.size();i+=2) {
        f64(g.bytes,xy[i],le);f64(g.bytes,xy[i+1],le);double zm[2]={0,0};
        for (unsigned k=0;k<2;++k) if (dim&(1u<<k)) { zm[k]=1000.0+double(i)+k;f64(g.bytes,zm[k],le); }
        g.xy.insert(g.xy.end(),{xy[i],xy[i+1],zm[0],zm[1]});
    }
    return g;
}
Record poly_body(bool le,const std::vector<std::vector<double>>& rings,std::vector<double>& xy) {
    Record o{uint8_t(le)};u32(o,3,le);u32(o,uint32_t(rings.size()),le);
    for (auto& r:rings) {
        u32(o,uint32_t(r.size()/2),le);
        for (size_t i=0;i<r.size();i+=2) { f64(o,r[i],le);f64(o,r[i+1],le);xy.insert(xy.end(),{r[i],r[i+1],0.0,0.0}); }
    }
    return o;
}
Geo polygon(bool le,const std::vector<std::vector<double>>& rings) { Geo g;g.bytes=poly_body(le,rings,g.xy);return g; }
Geo multipolygon(bool le,const std::vector<std::pair<bool,std::vector<std::vector<double>>>>& children) {
    Geo g;g.bytes={uint8_t(le)};u32(g.bytes,6,le);u32(g.bytes,uint32_t(children.size()),le);
    for (auto& [cle,rings]:children) { auto b=poly_body(cle,rings,g.xy);g.bytes.insert(g.bytes.end(),b.begin(),b.end()); }
    return g;
}
std::vector<double> ring(std::mt19937_64& r,uint32_t n,double cx,double cy) {
    std::uniform_real_distribution<double> j(0.5,1.5);std::vector<double> xy;
    for (uint32_t i=0;i+1<n;++i) { double a=6.283185307179586*i/(n-1);xy.push_back(cx+j(r)*std::cos(a));xy.push_back(cy+j(r)*std::sin(a)); }
    xy.push_back(xy[0]);xy.push_back(xy[1]);return xy;
}
Geo random_region(std::mt19937_64& r) {
    std::uniform_int_distribution<unsigned> kind(0,5),nv(4,40);std::bernoulli_distribution coin(0.5);
    switch (kind(r)) {
    case 0: return polygon(coin(r),{ring(r,nv(r),1,2)});
    case 1: return polygon(coin(r),{ring(r,nv(r),1,2),ring(r,nv(r),1,2)});
    case 2: { const uint32_t t[]={2,1002,2002,3002};std::vector<double> xy;unsigned n=2+nv(r)%10;
              for (unsigned i=0;i<2*n;++i) xy.push_back(double(i)*1.25-3);return line(coin(r),t[kind(r)%4],xy); }
    default: { std::vector<std::pair<bool,std::vector<std::vector<double>>>> c;unsigned p=1+kind(r)%4;
               for (unsigned i=0;i<p;++i) c.push_back({coin(r),{ring(r,nv(r),i,-double(i))}});return multipolygon(coin(r),c); }
    }
}

struct Stats { uint64_t columns=0,vertices=0; } stats;

void run(const std::string& name,const std::vector<Geo>& rows,uint32_t kind,uint64_t misalign,uint64_t prefix,
         uint32_t width,uint64_t slice_begin=0) {
    // Host payload: prefix garbage + records. The LAST record ends at the allocation end.
    Record payload(prefix,0xa5);std::vector<int64_t> offsets;std::vector<double> xyzm;
    for (auto& g:rows) { offsets.push_back(int64_t(payload.size()));payload.insert(payload.end(),g.bytes.begin(),g.bytes.end()); }
    offsets.push_back(int64_t(payload.size()));
    for (size_t i=slice_begin;i<rows.size();++i) xyzm.insert(xyzm.end(),rows[i].xy.begin(),rows[i].xy.end());
    const uint64_t n=rows.size()-slice_begin,payload_bytes=payload.size();
    uint8_t* alloc=nullptr;cuda(cudaMalloc(&alloc,misalign+payload_bytes),"payload");   // exact size
    if (misalign) cuda(cudaMemset(alloc,0xee,misalign),"pad");
    cuda(cudaMemcpy(alloc+misalign,payload.data(),payload_bytes,cudaMemcpyHostToDevice),"payload up");
    const uint8_t* base=alloc+misalign;
    void* doff=nullptr;cuda(cudaMalloc(&doff,(n+1)*width),"offsets");
    if (width==8) cuda(cudaMemcpy(doff,offsets.data()+slice_begin,(n+1)*8,cudaMemcpyHostToDevice),"off");
    else { std::vector<int32_t> w(offsets.begin()+slice_begin,offsets.end());cuda(cudaMemcpy(doff,w.data(),(n+1)*4,cudaMemcpyHostToDevice),"off"); }
    const bool region=kind==CUGEO_GEOMETRY_CUDA_REGION;const uint64_t cbytes=region?(n+1)*sizeof(cugeo_geometry_cuda_cpp_wkb_counts):0;
    uint8_t* scratch=nullptr;cuda(cudaMalloc(&scratch,cbytes+sizeof(cugeo_geometry_cuda_cpp_wkb_status)),"scratch");
    auto* counts=region?reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_counts*>(scratch):nullptr;
    auto* status=reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_status*>(scratch+cbytes);
    uint8_t* row_status=nullptr;cuda(cudaMalloc(&row_status,n),"row status");
    cuda(cugeo_geometry_cuda_cpp_wkb_status_init(status,nullptr,nullptr),"status init");
    cuda(cugeo_geometry_cuda_cpp_wkb_scan_rows(base,payload_bytes,doff,width,nullptr,0,n,kind,0,0,counts,status,row_status,nullptr,nullptr,nullptr),"scan_rows");
    struct { cugeo_geometry_cuda_cpp_wkb_counts t; cugeo_geometry_cuda_cpp_wkb_status s; } ev{};
    uint8_t* temp=nullptr;
    if (region) {
        uint64_t tb=0;cuda(cugeo_geometry_cuda_cpp_wkb_scan_scratch(n+1,&tb,nullptr),"sz");cuda(cudaMalloc(&temp,tb?tb:1),"temp");
        cuda(cugeo_geometry_cuda_cpp_wkb_exclusive_scan(counts,n+1,temp,tb,nullptr,nullptr),"scan");
        cuda(cudaMemcpy(&ev,counts+n,sizeof(ev),cudaMemcpyDeviceToHost),"ev");
    } else cuda(cudaMemcpy(&ev.s,status,sizeof(ev.s),cudaMemcpyDeviceToHost),"ev");
    const uint64_t vertices=region?ev.t.vertices:n;expect(vertices==xyzm.size()/4,name+": vertex count");
    double* coords=nullptr;cuda(cudaMalloc(&coords,vertices*32+1),"coords");
    uint8_t *states=nullptr,*dims=nullptr,*fam=nullptr;cuda(cudaMalloc(&states,n+1),"s");cuda(cudaMalloc(&dims,n+1),"d");cuda(cudaMalloc(&fam,n+1),"f");
    uint64_t *rp=nullptr,*pr=nullptr,*rc=nullptr,*rs=nullptr;
    if (region) {
        cuda(cudaMalloc(&rp,(n+1)*8),"rp");cuda(cudaMalloc(&pr,(ev.t.parts+1)*8),"pr");cuda(cudaMalloc(&rc,(ev.t.rings+1)*8),"rc");
        cuda(cudaMalloc(&rs,ev.t.rings*8+1),"rs");
        cuda(cugeo_geometry_cuda_cpp_wkb_decode_regions(base,payload_bytes,doff,width,n,counts,coords,states,dims,fam,rp,pr,ev.t.parts,
                                          rc,ev.t.rings,vertices,rs,row_status,0,3,nullptr,nullptr),"regions");
    } else cuda(cugeo_geometry_cuda_cpp_wkb_decode_points(base,payload_bytes,doff,width,n,coords,states,dims,row_status,0,nullptr,nullptr),"points");
    std::vector<uint8_t> statuses(n);if (n) cuda(cudaMemcpy(statuses.data(),row_status,n,cudaMemcpyDeviceToHost),"statuses");
    for (uint64_t i=0;i<n;++i)
        expect(statuses[i]>=CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN && statuses[i]<CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE,
               name+": row "+std::to_string(i)+" rejected with status "+std::to_string(statuses[i]));
    std::vector<double> out(vertices*4);if (vertices) cuda(cudaMemcpy(out.data(),coords,vertices*32,cudaMemcpyDeviceToHost),"out");
    expect(out.empty() || !std::memcmp(out.data(),xyzm.data(),out.size()*8),name+": vertex mismatch");
    cudaFree(row_status);
    cudaFree(alloc);cudaFree(doff);cudaFree(scratch);cudaFree(temp);cudaFree(coords);cudaFree(states);cudaFree(dims);cudaFree(fam);
    cudaFree(rp);cudaFree(pr);cudaFree(rc);cudaFree(rs);
    ++stats.columns;stats.vertices+=vertices;
}
__global__ void overrun(const uint8_t* p,uint64_t n,uint8_t* sink) { *sink=p[n]; }
}

int main(int argc,char** argv) {
    try {
        cuda(cudaSetDevice(0),"device");
        if (argc>1 && !std::strcmp(argv[1],"--control")) {
            uint8_t *p,*s;cuda(cudaMalloc(&p,77),"p");cuda(cudaMalloc(&s,1),"s");overrun<<<1,1>>>(p,77,s);
            cudaDeviceSynchronize();std::cout<<"control overrun launched\n";return 0;
        }
        std::mt19937_64 r(0xdec0de);
        const std::vector<double> sq={0.5,0.25,2.5,0.25,2.5,2.5,0.5,2.5,0.5,0.25};
        // Tail shapes: whatever sits last ends exactly at the allocation end.
        std::vector<std::pair<std::string,Geo>> region_tails={
            {"poly LE",polygon(true,{sq})},{"poly BE",polygon(false,{sq})},
            {"poly hole BE",polygon(false,{ring(r,9,5,5),ring(r,5,5,5)})},
            {"line XY LE",line(true,2,{1,2,3,4})},{"line XY BE",line(false,2,{1,2,3,4,5,6})},
            {"line Z BE",line(false,1002,{1,2,3,4})},{"line M LE",line(true,2002,{1,2,3,4})},
            {"line ZM BE",line(false,3002,{1,2,3,4})},
            {"multi LE/BE",multipolygon(true,{{true,{sq}},{false,{sq}}})},
            {"multi BE/LE",multipolygon(false,{{false,{ring(r,6,1,1)}},{true,{ring(r,7,2,2)}}})}};
        std::vector<std::pair<std::string,Geo>> point_tails={
            {"pt LE",point(true,1.5,-2.5)},{"pt BE",point(false,1.5,-2.5)},{"ptZ BE",point(false,3,4,1)},{"ptZM LE",point(true,3,4,2)}};
        for (uint32_t width:{4u,8u}) for (uint64_t m=0;m<8;++m) for (uint64_t prefix=0;prefix<8;++prefix) {
            const std::string tag=" w"+std::to_string(width)+" m"+std::to_string(m)+" p"+std::to_string(prefix);
            for (auto& [nm,g]:region_tails) {
                run("single "+nm+tag,{g},CUGEO_GEOMETRY_CUDA_REGION,m,prefix,width);
                run("pair "+nm+tag,{polygon(prefix&1,{sq}),g},CUGEO_GEOMETRY_CUDA_REGION,m,prefix,width);
                run("slice "+nm+tag,{polygon(true,{sq}),line(false,2,{0,0,1,1}),g},CUGEO_GEOMETRY_CUDA_REGION,m,prefix,width,1+(prefix&1));
            }
            for (auto& [nm,g]:point_tails) {
                run("single "+nm+tag,{g},CUGEO_GEOMETRY_CUDA_POINT,m,prefix,width);
                run("pair "+nm+tag,{point(!(prefix&1),9,8),g},CUGEO_GEOMETRY_CUDA_POINT,m,prefix,width);
                run("slice "+nm+tag,{point(true,1,1),point(false,2,2),g},CUGEO_GEOMETRY_CUDA_POINT,m,prefix,width,1+(prefix&1));
            }
        }
        // Bulk random columns, last record at the allocation end, every misalignment.
        std::vector<Geo> bulk;for (unsigned i=0;i<1000;++i) bulk.push_back(random_region(r));
        std::vector<Geo> bulk_points;for (unsigned i=0;i<2000;++i) bulk_points.push_back(point(r()&1,double(i)*0.5,-double(i),unsigned(r()%3)));
        for (uint32_t width:{4u,8u}) for (uint64_t m=0;m<8;++m) {
            run("bulk regions m"+std::to_string(m),bulk,CUGEO_GEOMETRY_CUDA_REGION,m,m*3%8,width);
            run("bulk regions slice m"+std::to_string(m),bulk,CUGEO_GEOMETRY_CUDA_REGION,m,m,width,345+m);
            run("bulk points m"+std::to_string(m),bulk_points,CUGEO_GEOMETRY_CUDA_POINT,m,m*5%8,width);
        }
        std::cout<<"OOB adversarial: "<<stats.columns<<" columns, "<<stats.vertices<<" vertices, exact-size payload allocations, all match\n";
    } catch (const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n';return 1; }
    return 0;
}
