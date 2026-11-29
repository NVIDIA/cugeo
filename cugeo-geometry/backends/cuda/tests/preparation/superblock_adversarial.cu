// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "runtime/query_internal.h"
#include "geometry/hilbert_code.h"
#include <memory>
#include <stdexcept>
#include <string>
using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::geometry::EdgeBounds;
using cugeo_geometry_cuda::geometry::RegionView;
using cugeo_geometry_cuda::geometry::empty_box;
using cugeo_geometry_cuda::geometry::merge;
using cugeo_geometry_cuda::geometry::point_box;
using cugeo_geometry_cuda::geometry::xy;
using sx::check;
#include "sanitizer_budget.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace review {
uint64_t checks=0;
void expect(bool v,const char* why) { ++checks; if (!v) throw std::runtime_error(why); }

struct Builder {
    std::vector<double> c;
    std::vector<uint64_t> row_parts{0},part_rings{0},ring_coordinates{0};
    std::vector<uint8_t> states,families,dimensions,valid;
    std::vector<int64_t> keys;
    void vertex(double x,double y) { c.insert(c.end(),{x,y,0,0}); }
    void close_ring(double x,double y) { vertex(x,y); ring_coordinates.push_back(c.size()/4); }
    void close_part() { part_rings.push_back(ring_coordinates.size()-1); }
    void close_row(uint8_t family=3,uint8_t state=2) {
        row_parts.push_back(part_rings.size()-1); families.push_back(family); states.push_back(state);
        dimensions.push_back(0); valid.push_back(1); keys.push_back(int64_t(keys.size()));
    }
    void polygon(const std::vector<std::pair<double,double>>& v) {
        for (auto& p:v) vertex(p.first,p.second);
        close_ring(v[0].first,v[0].second);
    }
    cugeo_geometry_cuda_rt_zones view() const {
        return {c.data(),row_parts.data(),part_rings.data(),ring_coordinates.data(),states.data(),
                families.data(),dimensions.data(),keys.data(),valid.data(),states.size(),part_rings.size()-1,
                ring_coordinates.size()-1,c.size()/4,{8,0,8,0,1,4326}};
    }
};

std::vector<std::pair<double,double>> star(double cx,double cy,double rx,double ry,uint64_t n,std::mt19937_64& r,bool rev,bool snap) {
    std::uniform_real_distribution<double> rad(.55,1.);
    std::vector<std::pair<double,double>> v;
    for (uint64_t i=0;i<n;++i) {
        const auto k=rev ? n-i : i;
        const double t=2*M_PI*double(k)/double(n);
        double y=cy+ry*std::sin(t);
        if (snap) y=cy+std::round(ry*std::sin(t)*8)/8;
        v.push_back({cx+rx*rad(r)*std::cos(t),y});
    }
    return v;
}

__global__ void differential(RegionView z,const EdgeBounds* blocks,const EdgeBounds* supers,
                             const double* xs,const double* ys,uint64_t points,
                             int* out,unsigned long long* counters) {
    const auto pairs=points*z.rows;
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<pairs;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto p=i/z.rows,row=i%z.rows;
        const double x=xs[p],y=ys[p];
        if (z.states[row]!=2) { out[4*i]=out[4*i+1]=out[4*i+2]=out[4*i+3]=-2; continue; }
        const auto env=point_box(x,y);
        cugeo_geometry_cuda::geometry::State base{}; base.zone=row;
        cugeo_geometry_cuda::geometry::begin_part<false>(base,z.row_parts[row]);
        int loc[4]; uint64_t visits[4]{},skips[4]{},steps[4]{};
        for (int variant=0;variant<4;++variant) {
            auto s=base; int l=-1; uint64_t guard=0;
            while (l<0 && ++guard<(1u<<26)) {
                ++steps[variant];
                if (variant==0) l=cugeo_geometry_cuda::geometry::step<false>(s,z,x,y,cugeo_geometry_cuda::geometry::NoSkip{},nullptr,&visits[0],&skips[0]);
                else if (variant==1) l=cugeo_geometry_cuda::geometry::step<false>(s,z,x,y,cugeo_geometry_cuda::geometry::EdgeRangeSkip{blocks,env},nullptr,&visits[1],&skips[1]);
                else if (variant==2) l=cugeo_geometry_cuda::geometry::step<false>(s,z,x,y,cugeo_geometry_cuda::geometry::EdgeRangeSkip{blocks,env,supers},nullptr,&visits[2],&skips[2]);
                else l=cugeo_geometry_cuda::geometry::step<false>(s,z,x,y,cugeo_geometry_cuda::geometry::EdgeRangeSkip{nullptr,env,supers},nullptr,&visits[3],&skips[3]);
            }
            loc[variant]=l;
        }
        for (int v=0;v<4;++v) out[4*i+v]=loc[v];
        if (visits[1]!=visits[2]) atomicAdd(counters+0,1ull);            // visit mismatch
        if (steps[2]<steps[1]) atomicAdd(counters+1,1ull);               // superblock saved steps
        atomicAdd(counters+2,steps[1]); atomicAdd(counters+3,steps[2]);
        if (visits[3]<visits[0]) atomicAdd(counters+4,1ull);             // superblock-only skipped something
    }
}

__global__ void serial_bounds(RegionView z,Box* bounds) {
    for (uint64_t r=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;r<z.rows;r+=uint64_t(gridDim.x)*blockDim.x) {
        if (z.states[r]!=2 || z.row_parts[r]==z.row_parts[r+1]) { bounds[r]=empty_box(); continue; }
        const auto begin=z.ring_coordinates[z.part_rings[z.row_parts[r]]];
        const auto end=z.ring_coordinates[z.part_rings[z.row_parts[r+1]]];
        Box b=empty_box();
        for (auto v=begin;v<end;++v) b=merge(b,point_box(xy(z,v,0),xy(z,v,1)));
        bounds[r]=b;
    }
}
__global__ void zero_probe(float* out) {
    volatile float pz=0.f,nz=-0.f;
    out[0]=fminf(pz,nz); out[1]=fminf(nz,pz); out[2]=fmaxf(pz,nz); out[3]=fmaxf(nz,pz);
}

template<class T> std::vector<T> fetch(const T* d,uint64_t n) {
    std::vector<T> h(n); if (n) check(cudaMemcpy(h.data(),d,n*sizeof(T),cudaMemcpyDeviceToHost)); return h;
}

std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> prepare(const Builder& b) {
    const auto zones=b.view();
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(UINT64_C(1)<<30),4096,128};
    cugeo_geometry_cuda_rt_query_session* raw=nullptr; cugeo_geometry_cuda_rt_query_stats stats{};
    if (cugeo_geometry_cuda_rt_prepare_zones(&zones,&options,&raw,&stats)) throw std::runtime_error(cugeo_geometry_cuda_rt_query_error());
    return {raw,cugeo_geometry_cuda_rt_release_zones};
}

void superblocks() {
    std::mt19937_64 r(7);
    Builder b;
    // Row 0: filler to misalign later rings relative to superblocks.
    b.polygon(star(-500,0,5,5,777,r,false,false)); b.close_part(); b.close_row();
    // Row 1: 5000-edge snapped star (multiple superblocks) + 300-edge hole mid-superblock.
    b.polygon(star(0,0,100,40,5000,r,false,true));
    b.polygon(star(0,0,30,10,300,r,true,true)); b.close_part(); b.close_row();
    // Row 2: 150 tiny triangles/squares as separate parts (rings << superblock),
    // spanning superblock boundaries; y values non-representable in float.
    for (int k=0;k<150;++k) {
        const double x0=200+3*k,y0=0.1*k+1e-9;
        if (k%2) b.polygon({{x0,y0},{x0+1,y0},{x0+1,y0+0.3},{x0,y0+0.3}});
        else b.polygon({{x0,y0},{x0+1,y0},{x0+.5,y0+0.7}});
        b.close_part();
    }
    b.close_row(6);
    // Row 3: comb with horizontal edges: 1500 teeth -> ~6000 edges.
    {
        std::vector<std::pair<double,double>> v{{1000,0},{1000+1500,0}};
        for (int t=1500;t>0;--t) { v.push_back({1000+t,2}); v.push_back({1000+t-.5,2}); v.push_back({1000+t-.5,1}); v.push_back({1000+t-1,1}); }
        b.polygon(v); b.close_part(); b.close_row();
    }
    // Row 4: tall thin sawtooth with y at float rounding hazards.
    {
        std::vector<std::pair<double,double>> v;
        for (int k=0;k<2100;++k) v.push_back({3000+(k%2 ? 1.0:0.0)+k*1e-3,1.0+k*std::ldexp(1.0,-30)});
        for (int k=2099;k>=0;--k) v.push_back({2990.0+k*1e-3,1.0+k*std::ldexp(1.0,-30)});
        b.polygon(v); b.close_part(); b.close_row();
    }
    // Row 5: multipart: two big stars in different Y bands.
    b.polygon(star(4000,500,50,50,2500,r,false,false)); b.close_part();
    b.polygon(star(4000,-500,50,50,1300,r,false,false)); b.close_part(); b.close_row(6);
    b.close_row(3,1); // null row
    // Row 7: last partial block/superblock, 37 edges
    b.polygon(star(5000,0,10,10,37,r,false,false)); b.close_part(); b.close_row();

    auto session=prepare(b);
    const auto z=session->z;
    expect(session->edge_superblocks!=nullptr,"no superblocks published");
    const uint64_t nblocks=(z.vertices+31)/32,nsuper=(nblocks+31)/32;
    const auto blocks=fetch(session->edges,nblocks);
    const auto sup=fetch(session->edge_superblocks,nsuper);
    // Superblock = exact union of its blocks.
    for (uint64_t k=0;k<nsuper;++k) {
        float lo=INFINITY,hi=-INFINITY;
        for (uint64_t j=32*k;j<std::min(nblocks,32*k+32);++j) { lo=std::min(lo,blocks[j].ymin); hi=std::max(hi,blocks[j].ymax); }
        expect(std::memcmp(&lo,&sup[k].ymin,4)==0 && std::memcmp(&hi,&sup[k].ymax,4)==0,"superblock is not the union of its blocks");
    }
    std::vector<double> xs,ys;
    auto add=[&](double x,double y){ xs.push_back(x); ys.push_back(y); };
    std::uniform_real_distribution<double> u(0,1);
    for (uint64_t v=0;v<z.vertices;v+=3) add(b.c[4*v],b.c[4*v+1]);
    for (uint64_t ring=0;ring<z.rings;++ring)
        for (auto e=b.ring_coordinates[ring];e+1<b.ring_coordinates[ring+1];++e)
            if (b.c[4*e+1]==b.c[4*(e+1)+1] && e%3==0) add(.5*(b.c[4*e]+b.c[4*(e+1)]),b.c[4*e+1]);
    // Probe every superblock and block bound Y as double, and neighbours, at x across each row.
    std::vector<std::pair<double,double>> xr;
    for (uint64_t row=0;row<z.rows;++row) {
        if (b.states[row]!=2) continue;
        double lo=INFINITY,hi=-INFINITY;
        for (auto v=b.ring_coordinates[b.part_rings[b.row_parts[row]]];v<b.ring_coordinates[b.part_rings[b.row_parts[row+1]]];++v) { lo=std::min(lo,b.c[4*v]); hi=std::max(hi,b.c[4*v]); }
        xr.push_back({lo,hi});
    }
    auto probe_y=[&](double y) {
        for (auto& x:xr) for (int s=0;s<3;++s) {
            const double px=x.first+(x.second-x.first)*u(r);
            add(px,y); add(px,std::nextafter(y,INFINITY)); add(px,std::nextafter(y,-INFINITY));
        }
    };
    for (auto& s:sup) { probe_y(double(s.ymin)); probe_y(double(s.ymax)); }
    for (uint64_t j=0;j<nblocks;j+=5) { probe_y(double(blocks[j].ymin)); probe_y(double(blocks[j].ymax)); }
    for (int k=0;k<4000;++k) { const auto& x=xr[k%xr.size()]; add(x.first+(x.second-x.first)*u(r),-600+1200*u(r)); }
    const auto points=xs.size(),pairs=points*z.rows;
    double *dx,*dy; int* out; unsigned long long* counters;
    check(cudaMalloc(&dx,points*8)); check(cudaMalloc(&dy,points*8)); check(cudaMalloc(&out,pairs*16)); check(cudaMalloc(&counters,5*8));
    check(cudaMemcpy(dx,xs.data(),points*8,cudaMemcpyHostToDevice)); check(cudaMemcpy(dy,ys.data(),points*8,cudaMemcpyHostToDevice));
    check(cudaMemset(counters,0,40));
    differential<<<512,128>>>(z,session->edges,session->edge_superblocks,dx,dy,points,out,counters);
    check(cudaGetLastError()); check(cudaDeviceSynchronize());
    const auto res=fetch(out,pairs*4); const auto cnt=fetch(counters,5);
    cudaFree(dx); cudaFree(dy); cudaFree(out); cudaFree(counters);
    uint64_t loc[3]{};
    for (uint64_t i=0;i<pairs;++i) {
        expect(res[4*i]==res[4*i+1],"block skip changed a location");
        expect(res[4*i]==res[4*i+2],"superblock+block skip changed a location");
        expect(res[4*i]==res[4*i+3],"superblock-only skip changed a location");
        if (res[4*i]>=0) ++loc[res[4*i]];
    }
    expect(cnt[0]==0,"superblocks changed edge visits vs blocks-only");
    expect(cnt[1]>0 && cnt[4]>0,"superblocks never fired");
    expect(loc[0] && loc[1] && loc[2],"not all locations reached");
    std::cout<<"{\"superblock\":{\"pairs\":"<<pairs<<",\"outside\":"<<loc[0]<<",\"boundary\":"<<loc[1]<<",\"interior\":"<<loc[2]
             <<",\"pairs_with_fewer_steps\":"<<cnt[1]<<",\"steps_blocks\":"<<cnt[2]<<",\"steps_super\":"<<cnt[3]
             <<",\"superblocks\":"<<nsuper<<"}}\n";
}

void bounds_bits() {
    // Row vertex sets with +-0, float/double subnormals and rounding hazards,
    // in shuffled order, long enough for multi-tile segmented reductions.
    std::mt19937_64 r(11);
    const double hazards[]={0.0,-0.0,1e-310,-1e-310,1e-40,-1e-40,1e-45,-1e-45,0.1,-0.1,1.0+1e-12,-1.0-1e-12,
                            std::ldexp(1.0,-149),-std::ldexp(1.0,-149),std::ldexp(1.0,-150),-std::ldexp(1.0,-150),
                            3.4e38,-3.4e38,1e39,-1e39};
    Builder b;
    for (uint64_t rows=0;rows<40;++rows) {
        const uint64_t n=rows%3==0 ? 20000 : rows%3==1 ? 4 : 700;
        std::vector<std::pair<double,double>> v;
        std::uniform_int_distribution<int> pick(0,int(std::size(hazards))-1);
        for (uint64_t k=0;k<n;++k) v.push_back({hazards[pick(r)],hazards[pick(r)]});
        // Only-zero rows: all +0 vs -0 mixes
        if (rows==5) for (auto& p:v) { p.first=(r()&1)?0.0:-0.0; p.second=(r()&1)?0.0:-0.0; }
        b.polygon(v); b.close_part(); b.close_row();
    }
    b.close_row(3,1);
    auto session=prepare(b);
    const auto z=session->z;
    Box* ser; check(cudaMalloc(&ser,z.rows*sizeof(Box)));
    serial_bounds<<<4,128>>>(z,ser); check(cudaDeviceSynchronize());
    const auto a=fetch(session->bounds,z.rows),e=fetch(ser,z.rows);
    cudaFree(ser);
    expect(std::memcmp(a.data(),e.data(),z.rows*sizeof(Box))==0,"region bounds differ bitwise from serial loop");
    float* zp; check(cudaMalloc(&zp,16)); zero_probe<<<1,1>>>(zp); check(cudaDeviceSynchronize());
    const auto zr=fetch(zp,4); cudaFree(zp);
    std::cout<<"{\"bounds_bits\":{\"rows\":"<<z.rows<<",\"fminf(+0,-0)_signbit\":"<<std::signbit(zr[0])<<",\"fminf(-0,+0)\":"<<std::signbit(zr[1])
             <<",\"fmaxf(+0,-0)\":"<<std::signbit(zr[2])<<",\"fmaxf(-0,+0)\":"<<std::signbit(zr[3])<<"}}\n";
}

// Host model of the leaf key: each centre quantized to [0, 2^32-2] inside the
// root box, then the order-32 Hilbert index.
uint32_t host_axis(float lower,float upper,float minimum,float maximum) {
    const double span=double(maximum)-double(minimum);
    if (!(span>0)) return 0;
    const double scaled=(.5*double(lower)+.5*double(upper)-double(minimum))/span*4294967294.0;
    return scaled<=0 ? 0u : scaled>=4294967294.0 ? 4294967294u : static_cast<uint32_t>(scaled);
}
// The prepared order must be the stable sort of rows by their host-modelled
// keys: present rows first in key order, rows with equal keys in row order,
// then absent rows in row order.
template<class Session> void expect_stable_key_order(const Session& session,uint64_t rows) {
    const auto order=fetch(session->order,rows);
    const auto bounds=fetch(session->bounds,rows);
    const auto root=fetch(session->tree+1,1)[0];
    std::vector<uint64_t> keys(rows),expected(rows);
    for (uint64_t i=0;i<rows;++i) {
        const auto& x=bounds[i];
        keys[i]=x.xmin<=x.xmax && x.ymin<=x.ymax ? cugeo_geometry_cuda::geometry::hilbert_code::encode(
            host_axis(x.xmin,x.xmax,root.xmin,root.xmax),host_axis(x.ymin,x.ymax,root.ymin,root.ymax),32) : UINT64_MAX;
        expected[i]=i;
    }
    std::stable_sort(expected.begin(),expected.end(),[&](uint64_t a,uint64_t c) { return keys[a]<keys[c]; });
    const auto present=uint64_t(std::count_if(keys.begin(),keys.end(),[](uint64_t k) { return k!=UINT64_MAX; }));
    expect(std::equal(order.begin(),order.begin()+present,expected.begin()),
           "present leaf order is not the stable Hilbert-key order");
    expect(order==expected,"absent rows are not last in row order");
}
void leaf_key_degenerate() {
    for (int mode=0;mode<3;++mode) {
        Builder b;
        const uint64_t rows=mode==2 ? 70000 : 300;
        for (uint64_t k=0;k<rows;++k) {
            if (mode==0) b.polygon({{5,5},{5,5},{5,5},{5,5}});                     // zero-extent union
            else if (mode==1) b.polygon({{0,0},{2,0},{2,2},{0,2}});                // identical centres
            else { const double x=double(k%7),y=double(k%5); b.polygon({{x,y},{x+1,y},{x+1,y+1},{x,y+1}}); }
            b.close_part(); b.close_row();
            if (k%97==0) b.close_row(3,1);
        }
        auto session=prepare(b);
        const auto order=fetch(session->order,session->n);
        std::vector<uint64_t> seen;
        for (auto o:order) if (o!=UINT64_MAX) seen.push_back(o);
        std::sort(seen.begin(),seen.end());
        // Every row (present or absent) appears exactly once.
        expect(seen.size()==b.states.size(),"leaf order is not a permutation of rows");
        for (uint64_t i=0;i<seen.size();++i) expect(seen[i]==i,"leaf order is not a permutation of rows");
        const auto bounds=fetch(session->bounds,b.states.size());
        if (session->n>1) {
            // Implicit heap: the root is slot 1; slot 0 is never written.
            const auto root=fetch(session->tree+1,1);
            Box u{INFINITY,INFINITY,-INFINITY,-INFINITY};
            for (auto& x:bounds) if (x.xmin<=x.xmax) u={std::min(u.xmin,x.xmin),std::min(u.ymin,x.ymin),std::max(u.xmax,x.xmax),std::max(u.ymax,x.ymax)};
            expect(std::memcmp(&u,&root[0],sizeof(Box))==0,"root is not the union of row bounds");
        }
        // Mode 1 gives every present row one key and mode 2 gives 35 keys to
        // 70,000 rows, so both check the order among present rows with equal keys.
        if (mode) expect_stable_key_order(session,b.states.size());
    }
    std::cout<<"{\"leaf_key_degenerate\":\"ok\"}\n";
}

void leaf_order() {
    std::mt19937_64 r(1685);
    std::uniform_real_distribution<double> u(-50,950),size(0,20);
    Builder b;
    for (uint64_t k=0;k<90000;++k) {
        if (k%101==7) { b.close_row(3,1); continue; }
        const double x=k%997==3 ? 100 : u(r),y=k%997==3 ? 100 : u(r),w=size(r),h=size(r);
        b.polygon({{x,y},{x+w,y},{x+w,y+h},{x,y+h}}); b.close_part(); b.close_row();
    }
    auto session=prepare(b);
    expect_stable_key_order(session,b.states.size());
    std::cout<<"{\"leaf_order\":{\"rows\":"<<b.states.size()<<"}}\n";
}
}
int main() {
    try {
        check(cudaSetDevice(0)); check(cudaFree(nullptr));
        review::superblocks(); review::bounds_bits(); review::leaf_key_degenerate(); review::leaf_order();
        std::cout<<"{\"passed\":true,\"assertions\":"<<review::checks<<"}\n"; return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
