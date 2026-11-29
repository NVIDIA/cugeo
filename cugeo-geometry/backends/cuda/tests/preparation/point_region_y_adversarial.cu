// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Differential proof for the production per-part Y-directory builder.
//
// Adversarial rows are prepared through cugeo_geometry_cuda_rt_prepare_zones. Every (point, row)
// location is then classified twice by the sole exact evaluator: once
// unpruned, once through the published directory under several continuation
// budgets. Any dropped crossing or boundary edge changes a location. A host
// pass independently checks directory soundness: every non-degenerate edge
// whose exact Y range contains an admissible probe Y is listed in the slot a
// point with that Y selects.
//
// Rows (all coordinates y-snapped so many edges and vertices lie exactly on
// bin boundaries):
//   0  star polygon, 2048 edges over y in [0, 64]: 64 bins, integer bounds
//   1  shell + hole, 80 bins over a 64-unit span: non-dyadic boundaries
//   2  multipart: dense staircase, small unindexed square, dense comb
//   3  comb with horizontal edges on the lowest boundary and at the maximum
//   4  small square (no directory), 5 empty row
#include "runtime/query_internal.h"
#include "preparation/point_region_y_policy.h"
#include <memory>
#include <stdexcept>
#include <string>
using cugeo_geometry_cuda::geometry::EdgeBounds;
using cugeo_geometry_cuda::geometry::RegionView;
using cugeo_geometry_cuda::geometry::point_box;
using cugeo_geometry_cuda::runtime::point_region_y_minimum_part_edges;
using sx::check;
#include "../../src/geometry/predicate.cuh"
#include "sanitizer_budget.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace proof {
namespace ydir=cugeo_geometry_cuda::preparation::point_region_y;
using cugeo_geometry_cuda::geometry::PointRegionYDirectory;
uint64_t checks=0;
void expect(bool value,const char* why) { ++checks; if (!value) throw std::runtime_error(why); }

struct Builder {
    std::vector<double> coordinates; // four public slots per vertex
    std::vector<uint64_t> row_parts{0},part_rings{0},ring_coordinates{0};
    std::vector<uint8_t> states,families,dimensions,valid;
    std::vector<int64_t> keys;
    void vertex(double x,double y) { coordinates.insert(coordinates.end(),{x,y,0,0}); }
    void close_ring(double x,double y) { vertex(x,y); ring_coordinates.push_back(coordinates.size()/4); }
    void close_part() { part_rings.push_back(ring_coordinates.size()-1); }
    void close_row(uint8_t family,uint8_t state=2) {
        row_parts.push_back(part_rings.size()-1); families.push_back(family); states.push_back(state);
        dimensions.push_back(0); valid.push_back(1); keys.push_back(int64_t(keys.size()));
    }
    // Star ring with exactly `edges` directed edges; y snapped to integers.
    void star(double cx,double cy,double rx,double ry,uint64_t edges,std::mt19937_64& random,bool reverse) {
        std::uniform_real_distribution<double> radius(.55,1.);
        double first_x=0,first_y=0;
        for (uint64_t i=0;i<edges;++i) {
            const auto k=reverse ? edges-i : i;
            const double theta=2*M_PI*double(k)/double(edges);
            double x=cx+rx*radius(random)*std::cos(theta);
            double y=cy+std::round(ry*std::sin(theta));
            if (k==edges/4) y=cy+ry;             // exact maximum
            if (k==3*edges/4) y=cy-ry;           // exact minimum
            if (!i) { first_x=x; first_y=y; }
            vertex(x,y);
        }
        close_ring(first_x,first_y);
    }
    cugeo_geometry_cuda_rt_zones view() const {
        const auto rows=states.size();
        return {coordinates.data(),row_parts.data(),part_rings.data(),ring_coordinates.data(),states.data(),
                families.data(),dimensions.data(),keys.data(),valid.data(),rows,part_rings.size()-1,
                ring_coordinates.size()-1,coordinates.size()/4,{8,0,8,0,1,4326}};
    }
};

// Comb: bottom edge, then teeth whose tops lie on y=top and whose notches end
// on y=notch. Every tooth side spans many bins.
void comb(Builder& b,double x0,double teeth,double notch,double top) {
    b.vertex(x0,0);
    b.vertex(x0+teeth,0);
    for (double t=teeth;t>0;t-=1) {
        b.vertex(x0+t,top); b.vertex(x0+t-.5,top); b.vertex(x0+t-.5,notch);
        b.vertex(x0+t-1,notch);
    }
    b.close_ring(x0,0);
}

// Staircase between y=lo and y=hi, horizontal treads on snapped heights.
void staircase(Builder& b,double x0,double lo,double hi,uint64_t steps) {
    const double rise=(hi-lo)/double(steps);
    b.vertex(x0,lo);
    b.vertex(x0+double(steps)+1,lo);
    b.vertex(x0+double(steps)+1,hi);
    for (uint64_t s=steps;s>0;--s) {
        const double y=lo+rise*double(s);
        b.vertex(x0+double(s),y); b.vertex(x0+double(s),y-rise);
    }
    b.close_ring(x0,lo);
}

__global__ void differential(RegionView z,const EdgeBounds* edges,PointRegionYDirectory directory,
                             const double* xs,const double* ys,uint64_t points,
                             int* reference,int* indexed,unsigned long long* directed) {
    const auto pairs=points*z.rows;
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<pairs;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto p=i/z.rows,row=i%z.rows;
        const double x=xs[p],y=ys[p];
        if (z.states[row]!=2) { reference[i]=indexed[i]=-2; continue; }
        const auto envelope=point_box(x,y);
        cugeo_geometry_cuda::geometry::State base{}; base.zone=row;
        cugeo_geometry_cuda::geometry::begin_part<true>(base,z.row_parts[row]);
        auto a=base; int expected=-1; uint64_t guard=0;
        while (expected<0 && ++guard<(1u<<24))
            expected=cugeo_geometry_cuda::geometry::step<false>(a,z,x,y,cugeo_geometry_cuda::geometry::NoSkip{});
        reference[i]=expected;
        constexpr uint64_t budgets[]={1,3,32,UINT32_MAX};
        int agreed=expected;
        for (const auto budget:budgets) {
            auto b=base; int location=-1; guard=0;
            while (location<0 && ++guard<(1u<<24)) {
                location=cugeo_geometry_cuda::geometry::point_region_step<true>(
                    b,z,x,y,&directory,cugeo_geometry_cuda::geometry::EdgeRangeSkip{edges,envelope},budget).location;
            }
            if (location!=expected) agreed=location==-1 ? -3 : location;
        }
        indexed[i]=agreed;
        for (auto part=z.row_parts[row];part<z.row_parts[row+1];++part) {
            uint64_t slot=0;
            if (cugeo_geometry_cuda::geometry::point_region_y_directory_slot(directory,part,envelope,&slot))
                atomicAdd(directed,1ull);
        }
    }
}

float down(double v) {
    v=std::min(std::max(v,-double(FLT_MAX)),double(FLT_MAX));
    float r=static_cast<float>(v); if (double(r)>v) r=std::nextafterf(r,-INFINITY); return r;
}
float up(double v) {
    v=std::min(std::max(v,-double(FLT_MAX)),double(FLT_MAX));
    float r=static_cast<float>(v); if (double(r)<v) r=std::nextafterf(r,INFINITY); return r;
}

template<class T> std::vector<T> fetch(const T* device,uint64_t n) {
    std::vector<T> host(n); if (n) check(cudaMemcpy(host.data(),device,n*sizeof(T),cudaMemcpyDeviceToHost)); return host;
}

void run() {
    std::mt19937_64 random(20260922);
    Builder b;
    b.star(0,32,100,32,2048,random,false); b.close_part(); b.close_row(3);
    b.star(0,132,100,32,2048,random,false);
    b.star(0,132,40,20,512,random,true); b.close_part(); b.close_row(3);
    staircase(b,300,-1./3,7./3,1100); b.close_part();
    // Disjoint parts: the exact profile stops at the first interior part, so
    // overlapping parts would hide later parts' boundaries.
    b.vertex(1450,0); b.vertex(1451,0); b.vertex(1451,1); b.vertex(1450,1); b.close_ring(1450,0); b.close_part();
    comb(b,1500,160,1,2); b.close_part(); b.close_row(6);
    comb(b,600,128,1,16); b.close_part(); b.close_row(3);
    b.vertex(0,0); b.vertex(1,0); b.vertex(1,1); b.vertex(0,1); b.close_ring(0,0); b.close_part(); b.close_row(3);
    b.close_row(3,1);
    const auto zones=b.view();

    // Exercise the builder on small parts: production admits only parts above
    // the measured floor, but membership soundness must not depend on size.
    point_region_y_minimum_part_edges=0;
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(UINT64_C(2)<<30),4096,128};
    cugeo_geometry_cuda_rt_query_session* raw=nullptr; cugeo_geometry_cuda_rt_query_stats stats{};
    if (cugeo_geometry_cuda_rt_prepare_zones(&zones,&options,&raw,&stats)) throw std::runtime_error(cugeo_geometry_cuda_rt_query_error());
    std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> session(raw,cugeo_geometry_cuda_rt_release_zones);
    const auto& directory=session->point_region_y;
    expect(directory.entries && directory.decline_reason==cugeo_geometry_cuda::geometry::PointRegionYDirectoryAvailable,
           "adversarial rows did not publish a part Y-directory");
    expect(directory.edges_per_bin==ydir::edges_per_bin_tiers.front(),"adversarial directory skipped the finest tier");

    // Host soundness of every published membership.
    const auto parts=zones.parts;
    const auto bins=fetch(directory.part_bins,parts);
    const auto slots=fetch(directory.part_slots,parts);
    const auto ymin=fetch(directory.part_ymin,parts),ymax=fetch(directory.part_ymax,parts);
    const auto offsets=fetch(directory.offsets,directory.slots+1);
    const auto entries=fetch(directory.entries,directory.memberships);
    expect(offsets.front()==0 && offsets.back()==directory.memberships,"directory offsets do not cover memberships");
    uint64_t indexed_parts=0,probes=0,boundary_probes=0;
    for (uint64_t part=0;part<parts;++part) {
        const auto first_vertex=b.ring_coordinates[b.part_rings[part]];
        const auto last_vertex=b.ring_coordinates[b.part_rings[part+1]];
        const auto edge_count=(last_vertex-first_vertex)-(b.part_rings[part+1]-b.part_rings[part]);
        expect(bins[part]==ydir::part_bins(edge_count,directory.edges_per_bin,0),"per-part bin count differs from policy");
        if (!bins[part]) continue;
        ++indexed_parts;
        // Probe Y values: every vertex Y, every computed boundary and its
        // neighbouring doubles, plus both part extremes.
        std::vector<double> ys;
        for (auto v=first_vertex;v<last_vertex;++v) ys.push_back(b.coordinates[4*v+1]);
        const double span=ymax[part]-ymin[part];
        for (uint32_t k=0;k<=bins[part];++k) {
            const double boundary=ymin[part]+span*double(k)/double(bins[part]);
            ys.insert(ys.end(),{boundary,std::nextafter(boundary,INFINITY),std::nextafter(boundary,-INFINITY)});
        }
        std::sort(ys.begin(),ys.end()); ys.erase(std::unique(ys.begin(),ys.end()),ys.end());
        for (const double y:ys) {
            const auto lo=cugeo_geometry_cuda::geometry::point_region_y_bin(double(down(y)),ymin[part],ymax[part],bins[part]);
            const auto hi=cugeo_geometry_cuda::geometry::point_region_y_bin(double(up(y)),ymin[part],ymax[part],bins[part]);
            if (lo<0 || lo!=hi) { ++boundary_probes; continue; }
            const auto slot=slots[part]+uint64_t(lo);
            const auto begin=entries.begin()+offsets[slot],end=entries.begin()+offsets[slot+1];
            expect(std::is_sorted(begin,end),"directory slot is not in original edge order");
            for (auto ring=b.part_rings[part];ring<b.part_rings[part+1];++ring)
                for (auto e=b.ring_coordinates[ring];e+1<b.ring_coordinates[ring+1];++e) {
                    const double ay=b.coordinates[4*e+1],by=b.coordinates[4*(e+1)+1];
                    const bool degenerate=b.coordinates[4*e]==b.coordinates[4*(e+1)] && ay==by;
                    if (degenerate || y<std::min(ay,by) || y>std::max(ay,by)) continue;
                    ++probes;
                    expect(std::binary_search(begin,end,e),"directory slot dropped an edge that reaches its Y band");
                }
        }
    }
    expect(indexed_parts==directory.indexed_parts && indexed_parts==5,"indexed part count differs from the adversarial layout");

    // Device differential over adversarial points against every row.
    std::vector<double> xs,ys;
    const auto add=[&](double x,double y) { xs.push_back(x); ys.push_back(y); };
    for (uint64_t v=0;v<zones.vertices;++v) add(b.coordinates[4*v],b.coordinates[4*v+1]);
    const auto vertex_points=xs.size();
    for (uint64_t ring=0;ring<zones.rings;++ring)
        for (auto e=b.ring_coordinates[ring];e+1<b.ring_coordinates[ring+1];++e) {
            const double ax=b.coordinates[4*e],ay=b.coordinates[4*e+1];
            const double bx=b.coordinates[4*(e+1)],by=b.coordinates[4*(e+1)+1];
            if (ay==by && ax!=bx) add(.5*(ax+bx),ay); // exactly on a horizontal edge
            if (e%7==0) add(.5*(ax+bx),.5*(ay+by));
        }
    std::uniform_real_distribution<double> unit(0,1);
    for (uint64_t part=0;part<parts;++part) {
        if (!bins[part]) continue;
        double xmin=INFINITY,xmax=-INFINITY;
        for (auto v=b.ring_coordinates[b.part_rings[part]];v<b.ring_coordinates[b.part_rings[part+1]];++v) {
            xmin=std::min(xmin,b.coordinates[4*v]); xmax=std::max(xmax,b.coordinates[4*v]);
        }
        const double span=ymax[part]-ymin[part];
        for (uint32_t k=0;k<=bins[part];++k) {
            const double boundary=ymin[part]+span*double(k)/double(bins[part]);
            for (int sample=0;sample<6;++sample) {
                const double x=xmin+(xmax-xmin)*unit(random);
                add(x,boundary); add(x,std::nextafter(boundary,INFINITY)); add(x,std::nextafter(boundary,-INFINITY));
            }
        }
        for (int sample=0;sample<2000;++sample)
            add(xmin+(xmax-xmin)*unit(random),ymin[part]+span*unit(random));
    }
    const auto points=xs.size(),rows=zones.rows,pairs=points*rows;
    double *dx=nullptr,*dy=nullptr; int *reference=nullptr,*indexed=nullptr; unsigned long long* directed=nullptr;
    check(cudaMalloc(&dx,points*8)); check(cudaMalloc(&dy,points*8));
    check(cudaMalloc(&reference,pairs*4)); check(cudaMalloc(&indexed,pairs*4)); check(cudaMalloc(&directed,8));
    check(cudaMemcpy(dx,xs.data(),points*8,cudaMemcpyHostToDevice)); check(cudaMemcpy(dy,ys.data(),points*8,cudaMemcpyHostToDevice));
    check(cudaMemset(directed,0,8));
    differential<<<256,128>>>(session->z,session->edges,directory,dx,dy,points,reference,indexed,directed);
    check(cudaGetLastError()); check(cudaDeviceSynchronize());
    const auto expected=fetch(reference,pairs),observed=fetch(indexed,pairs);
    const auto directed_parts=fetch(directed,1)[0];
    cudaFree(dx); cudaFree(dy); cudaFree(reference); cudaFree(indexed); cudaFree(directed);
    uint64_t locations[3]{},vertex_boundaries=0;
    for (uint64_t i=0;i<pairs;++i) {
        expect(observed[i]==expected[i],"directory traversal changed an exact point-region location");
        if (expected[i]>=0) ++locations[expected[i]];
        const auto p=i/rows,row=i%rows;
        // A vertex point is on its own row's boundary: Intersects/Covers hold,
        // Within/Contains do not, under both traversal paths.
        if (p<vertex_points && row<5) {
            const auto v=p;
            const auto owner_row=[&] {
                uint64_t r=0; while (r<rows && b.ring_coordinates[b.part_rings[b.row_parts[r+1]]]<=v) ++r; return r;
            }();
            if (owner_row==row) {
                expect(observed[i]==cugeo_geometry_cuda::geometry::Boundary,"row vertex did not classify as Boundary");
                expect(cugeo_geometry_cuda::geometry::predicate(observed[i],CUGEO_GEOMETRY_CUDA_INTERSECTS,CUGEO_GEOMETRY_CUDA_POINT_REGION,3) &&
                       cugeo_geometry_cuda::geometry::predicate(observed[i],CUGEO_GEOMETRY_CUDA_COVERED_BY,CUGEO_GEOMETRY_CUDA_POINT_REGION,3) &&
                       !cugeo_geometry_cuda::geometry::predicate(observed[i],CUGEO_GEOMETRY_CUDA_WITHIN,CUGEO_GEOMETRY_CUDA_POINT_REGION,3) &&
                       !cugeo_geometry_cuda::geometry::predicate(observed[i],CUGEO_GEOMETRY_CUDA_CONTAINS,CUGEO_GEOMETRY_CUDA_REGION_POINT,3),
                       "boundary point Within/Intersects semantics differ");
                ++vertex_boundaries;
            }
        }
    }
    expect(locations[cugeo_geometry_cuda::geometry::Outside] && locations[cugeo_geometry_cuda::geometry::Boundary] &&
           locations[cugeo_geometry_cuda::geometry::Interior],"adversarial probes did not reach all three locations");
    expect(directed_parts>pairs/4,"too few probes used directory slots");
    std::cout<<"{\"passed\":true,\"qualification\":false,\"pairs\":"<<pairs<<",\"outside\":"<<locations[0]
             <<",\"boundary\":"<<locations[1]<<",\"interior\":"<<locations[2]
             <<",\"directory_slot_uses\":"<<directed_parts<<",\"vertex_boundaries\":"<<vertex_boundaries
             <<",\"membership_probes\":"<<probes<<",\"straddling_probes\":"<<boundary_probes
             <<",\"indexed_parts\":"<<indexed_parts<<",\"slots\":"<<directory.slots
             <<",\"memberships\":"<<directory.memberships<<",\"assertions\":"<<checks<<"}\n";
}
}
int main() {
    try { check(cudaSetDevice(0)); check(cudaFree(nullptr)); proof::run(); return 0; }
    catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
