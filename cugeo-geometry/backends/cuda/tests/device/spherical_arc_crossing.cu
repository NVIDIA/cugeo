// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/spherical_arc_threshold.cuh"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace arc = cugeo_geometry_cuda::geometry::spherical_arc;
namespace threshold = cugeo_geometry_cuda::geometry::spherical_arc_threshold;
using arc::LonLat;
using arc::State;
using cugeo_geometry_cuda::geography::PointWithin;

namespace {
struct Quad { LonLat p[4]; };
struct Result { double angle; State state; PointWithin within; };

__global__ void compare(const Quad* quads, Result* results, size_t count) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const auto* p=quads[i].p;
    const auto result=arc::arc_arc(p[0],p[1],p[2],p[3]);
    results[i]={result.angle,result.state,threshold::compare_arcs(p[0],p[1],p[2],p[3],0.)};
}
void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

double wrap(double x) { return x>180 ? x-360 : x<-180 ? x+360 : x; }
struct Interval { double lo, hi; };
// Closed longitude interval of a nonpolar arc spanning less than 180 degrees,
// relative to origin; comparisons try the shifts -360, 0 and 360.
Interval longitudes(LonLat a, LonLat b, double origin) {
    const double s=wrap(a.lon-origin), e=s+wrap(b.lon-a.lon);
    return {std::min(s,e),std::max(s,e)};
}
bool overlap(Interval i, Interval j) {
    for (double shift:{-360.,0.,360.})
        if (std::max(i.lo,j.lo+shift)<=std::min(i.hi,j.hi+shift)) return true;
    return false;
}
bool contains(Interval i, Interval j) {
    for (double shift:{-360.,0.,360.})
        if (i.lo<=j.lo+shift && j.hi+shift<=i.hi) return true;
    return false;
}
int sign(double x) { return (x>0)-(x<0); }

// Exact topology from binary64 degrees, without trigonometry or production code.
State model(const LonLat* p) {
    for (int i=0;i<4;++i)
        if (!std::isfinite(p[i].lon) || !std::isfinite(p[i].lat) ||
            std::abs(p[i].lon)>180 || std::abs(p[i].lat)>90) return State::invalid;
    for (int i:{0,2})
        if (p[i].lat==-p[i+1].lat && (std::abs(p[i].lat)==90 ||
            std::abs(wrap(p[i+1].lon-p[i].lon))==180)) return State::antipodal;
    for (int i:{0,2}) {
        // A unique minor arc is a positive combination of its endpoint vectors,
        // so endpoints strictly on one side of the equator keep it there.
        const int j=2-i;
        if (p[i].lat==0 && p[i+1].lat==0 && sign(p[j].lat)!=0 && sign(p[j].lat)==sign(p[j+1].lat))
            return State::disjoint;
    }
    for (int i=0;i<4;++i)
        if (std::abs(p[i].lat)==90 || std::abs(wrap(p[i^1].lon-p[i].lon))>=180)
            throw std::runtime_error("input outside analytic crossing model");
    // Each arc below is the graph of a continuous latitude over its closed
    // longitude interval, or a meridian segment when that interval is a point.
    for (int end:{0,1}) {
        const auto c=p[2+end], d=p[3-end];
        if (wrap(c.lon-p[0].lon)!=0 || wrap(d.lon-p[1].lon)!=0) continue;
        const int first=sign(p[0].lat-c.lat), last=sign(p[1].lat-d.lat);
        // Opposite strict orders cross by continuity; meridian segments overlap.
        if (first && last && first!=last) return State::intersects;
        // Distinct great circles cross transversally at most once within a
        // span below 180 degrees, so equal strict orders exclude a crossing.
        if (first && first==last && wrap(p[1].lon-p[0].lon)!=0) return State::disjoint;
    }
    for (int i:{0,2}) {
        const int j=2-i;
        // An arc with endpoint latitudes of opposite or zero sign meets latitude
        // zero within its own longitude interval.
        if (p[i].lat==0 && p[i+1].lat==0 && sign(p[j].lat)*sign(p[j+1].lat)<=0 &&
            contains(longitudes(p[i],p[i+1],p[0].lon),longitudes(p[j],p[j+1],p[0].lon)))
            return State::intersects;
    }
    if (!overlap(longitudes(p[0],p[1],p[0].lon),longitudes(p[2],p[3],p[0].lon))) return State::disjoint;
    throw std::runtime_error("input outside analytic crossing model");
}

struct Seed { LonLat p[4]; bool near; };
struct Case { Quad quad; State expected; bool near; };

int run() {
    const double h=0x1p-1074;
    // near marks disjoint arcs within a few h degrees: their radians underflow,
    // and the spherical contract keeps such a positive separation unresolved;
    // the zero-radius comparison may still decide outside from the topology.
    const Seed seeds[]={
        {{{-10,-h},{10,h},{-10,h},{10,-h}},false},
        {{{-23,-h},{31,h},{-23,h},{31,-h}},false},
        {{{-30,-h},{30,2*h},{-30,3*h},{30,-h}},false},
        {{{-10,-1e-310},{10,1e-310},{-10,1e-310},{10,-1e-310}},false},
        {{{-10,-1e-20},{10,1e-20},{-10,1e-20},{10,-1e-20}},false},
        {{{-10,-1},{10,1},{-10,1},{10,-1}},false},
        {{{-10,-h},{10,h},{-10,2*h},{10,3*h}},true},
        {{{-10,0},{10,0},{0,-h},{0,10}},false},
        {{{-10,0},{10,0},{-5,-h},{7,10}},false},
        {{{-10,0},{10,0},{0,0},{0,10}},false},
        {{{-10,0},{10,0},{0,h},{0,10}},true},
        {{{-10,0},{10,0},{-5,h},{7,10}},true},
        {{{-10,0},{10,0},{-10,h},{10,h}},true},
        {{{-10,0},{10,0},{0,1e-20},{0,10}},false},
        {{{-10,0},{10,0},{-10,1e-20},{10,1e-20}},false},
        // Strict straddles of the other plane that select different antipodes.
        {{{-10,-h},{10,h},{170,-h},{-170,h}},false},
        // Antipodal arcs keep their guard against arcs a certificate could decide.
        {{{-90,0},{90,0},{0,-h},{0,10}},false},
        {{{0,-90},{0,90},{-10,-h},{10,h}},false},
        {{{-90,-h},{90,h},{-10,0},{10,0}},false},
        // An arc whose normal cannot be certified keeps its partner's antipodal guard.
        {{{89,0},{h,1e-8},{180,0},{0,0}},false},
    };
    std::vector<Case> cases;
    for (const auto& seed:seeds) for (double rotation:{0.,90.,180.,-90.})
        for (int reflection=0;reflection<4;++reflection) for (int order=0;order<8;++order) {
            Case c{};
            std::copy(seed.p,seed.p+4,c.quad.p);
            for (auto& p:c.quad.p) {
                p.lon=wrap((reflection&1 ? -p.lon : p.lon)+rotation);
                if (reflection&2) p.lat=-p.lat;
            }
            auto* p=c.quad.p;
            if (order&1) std::swap(p[0],p[1]);
            if (order&2) std::swap(p[2],p[3]);
            if (order&4) { std::swap(p[0],p[2]); std::swap(p[1],p[3]); }
            c.expected=model(p);
            c.near=seed.near;
            if (c.near && c.expected!=State::disjoint) throw std::runtime_error("near seed is not disjoint");
            cases.push_back(c);
        }
    for (const auto& seed:seeds) for (LonLat invalid:{LonLat{NAN,0},LonLat{0,INFINITY},LonLat{181,0},LonLat{0,91}})
        for (int i=0;i<4;++i) {
            Case c{};
            std::copy(seed.p,seed.p+4,c.quad.p);
            c.quad.p[i]=invalid;
            c.expected=model(c.quad.p);
            cases.push_back(c);
        }
    std::vector<Quad> quads;
    for (const auto& c:cases) quads.push_back(c.quad);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    Quad* inputs=nullptr;
    Result* outputs=nullptr;
    check(cudaMallocAsync(&inputs,quads.size()*sizeof(Quad),stream));
    check(cudaMallocAsync(&outputs,quads.size()*sizeof(Result),stream));
    check(cudaMemcpyAsync(inputs,quads.data(),quads.size()*sizeof(Quad),cudaMemcpyHostToDevice,stream));
    compare<<<(quads.size()+127)/128,128,0,stream>>>(inputs,outputs,quads.size());
    check(cudaGetLastError());
    std::vector<Result> results(quads.size());
    check(cudaMemcpyAsync(results.data(),outputs,results.size()*sizeof(Result),cudaMemcpyDeviceToHost,stream));
    check(cudaFreeAsync(inputs,stream));
    check(cudaFreeAsync(outputs,stream));
    check(cudaStreamSynchronize(stream));
    check(cudaStreamDestroy(stream));
    size_t failures=0;
    for (size_t i=0;i<cases.size();++i) {
        const auto& c=cases[i];
        const auto r=results[i];
        // spherical-arcs.md: intersects is an exact positive zero, disjoint a
        // positive angle, other states NaN; compare_arcs at radius zero is
        // within, outside or refine accordingly.
        bool pass;
        if (c.expected==State::intersects)
            pass=r.state==c.expected && r.angle==0 && !std::signbit(r.angle) && r.within==PointWithin::within;
        else if (c.expected==State::disjoint)
            pass=(r.state==c.expected && r.angle>0 && r.within==PointWithin::outside) ||
                 (c.near && r.state==State::unresolved && std::isnan(r.angle) && r.within!=PointWithin::within);
        else
            pass=r.state==c.expected && std::isnan(r.angle) && r.within==PointWithin::refine;
        if (pass) continue;
        if (++failures<=16)
            std::fprintf(stderr,"case %zu (%a %a, %a %a; %a %a, %a %a): state=%d expected=%d within=%d angle=%a\n",i,
                c.quad.p[0].lon,c.quad.p[0].lat,c.quad.p[1].lon,c.quad.p[1].lat,c.quad.p[2].lon,c.quad.p[2].lat,
                c.quad.p[3].lon,c.quad.p[3].lat,int(r.state),int(c.expected),int(r.within),r.angle);
    }
    std::printf("spherical crossings: %zu cases, %zu failures\n",cases.size(),failures);
    return failures ? 1 : 0;
}
}  // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 2;
    }
}
