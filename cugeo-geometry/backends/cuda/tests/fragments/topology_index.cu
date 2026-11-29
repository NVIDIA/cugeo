// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/point_region.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using cugeo_geometry_cuda::geometry::EdgeBounds;
using cugeo_geometry_cuda::geometry::RegionView;

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void expect(bool value,const char* message) {
    if (!value) throw std::runtime_error(message);
}
template<class T> T* upload(const std::vector<T>& values) {
    T* out=nullptr; check(cudaMalloc(&out,std::max<size_t>(values.size()*sizeof(T),1)));
    if (!values.empty()) check(cudaMemcpy(out,values.data(),values.size()*sizeof(T),cudaMemcpyHostToDevice));
    return out;
}

void rectangle(std::vector<double>& xy,double xmin,double ymin,double xmax,double ymax,unsigned segments) {
    const auto point=[&](double x,double y) { xy.push_back(x); xy.push_back(y); };
    point(xmin,ymin);
    for (unsigned i=1;i<=segments;++i) point(xmin+(xmax-xmin)*i/segments,ymin);
    for (unsigned i=1;i<=segments;++i) point(xmax,ymin+(ymax-ymin)*i/segments);
    for (unsigned i=1;i<=segments;++i) point(xmax-(xmax-xmin)*i/segments,ymax);
    for (unsigned i=1;i<=segments;++i) point(xmin,ymax-(ymax-ymin)*i/segments);
}

float down(double value) {
    value=std::min(std::max(value,-double(FLT_MAX)),double(FLT_MAX));
    float result=static_cast<float>(value);
    if (double(result)>value) result=std::nextafterf(result,-INFINITY);
    return result;
}
float up(double value) {
    value=std::min(std::max(value,-double(FLT_MAX)),double(FLT_MAX));
    float result=static_cast<float>(value);
    if (double(result)<value) result=std::nextafterf(result,INFINITY);
    return result;
}
std::vector<EdgeBounds> edge_bounds(const std::vector<double>& xy) {
    const auto vertices=xy.size()/2;
    std::vector<EdgeBounds> result((vertices+cugeo_geometry_cuda::geometry::edge_block_size-1)/cugeo_geometry_cuda::geometry::edge_block_size);
    for (uint64_t block=0;block<result.size();++block) {
        EdgeBounds bounds{INFINITY,-INFINITY};
        const auto begin=block*cugeo_geometry_cuda::geometry::edge_block_size;
        const auto end=std::min<uint64_t>(begin+cugeo_geometry_cuda::geometry::edge_block_size,vertices-1);
        for (auto vertex=begin;vertex<=end;++vertex) {
            bounds.ymin=std::min(bounds.ymin,down(xy[2*vertex+1]));
            bounds.ymax=std::max(bounds.ymax,up(xy[2*vertex+1]));
        }
        result[block]=bounds;
    }
    return result;
}

struct Probe { double x,y; uint64_t zone; int expected; };
struct Classification { int location; uint64_t steps; };
struct Outcome { int unpruned,indexed; uint64_t unpruned_steps,indexed_steps; };

template<class Skip>
__device__ Classification classify(RegionView regions,const Probe& probe,Skip skip) {
    cugeo_geometry_cuda::geometry::State state{}; state.zone=probe.zone; state.part=regions.row_parts[probe.zone]; state.ring=UINT64_MAX;
    int result=-1; uint64_t steps=0;
    while (result<0 && steps<100000) { result=cugeo_geometry_cuda::geometry::step(state,regions,probe.x,probe.y,skip); ++steps; }
    return {result,steps};
}

__global__ void compare(RegionView regions,const EdgeBounds* bounds,const Probe* probes,uint64_t count,Outcome* outcomes) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto probe=probes[i];
        const auto point=cugeo_geometry_cuda::geometry::point_box(probe.x,probe.y);
        const auto baseline=classify(regions,probe,cugeo_geometry_cuda::geometry::NoSkip{});
        const auto indexed=classify(regions,probe,cugeo_geometry_cuda::geometry::EdgeRangeSkip{bounds,point});
        outcomes[i]={baseline.location,indexed.location,baseline.steps,indexed.steps};
    }
}
}

int main() {
    double* coordinates=nullptr; uint64_t *row_parts=nullptr,*part_rings=nullptr,*ring_coordinates=nullptr;
    EdgeBounds* bounds=nullptr; Probe* probes=nullptr; Outcome* outcomes=nullptr;
    try {
        check(cudaSetDevice(0)); check(cudaFree(nullptr));
        std::vector<double> xy;
        std::vector<uint64_t> rings{0};
        rectangle(xy,0,0,100,100,64); rings.push_back(xy.size()/2);
        // The odd subdivision counts deliberately place both ring starts and
        // ends inside global 32-edge blocks.
        rectangle(xy,40,40,60,60,9); rings.push_back(xy.size()/2);
        rectangle(xy,200,0,220,20,5); rings.push_back(xy.size()/2);
        const double base=1e300,delta=1e290;
        rectangle(xy,base,base,base+delta,base+delta,1); rings.push_back(xy.size()/2);
        const std::vector<uint64_t> rows{0,2,3},parts{0,2,3,4};
        const auto host_bounds=edge_bounds(xy);
        const std::vector<Probe> host_probes{
            {20,50,0,cugeo_geometry_cuda::geometry::Interior}, {50,50,0,cugeo_geometry_cuda::geometry::Outside},
            {40,50,0,cugeo_geometry_cuda::geometry::Boundary}, {20,0,0,cugeo_geometry_cuda::geometry::Boundary},
            {0,0,0,cugeo_geometry_cuda::geometry::Boundary}, {150,50,0,cugeo_geometry_cuda::geometry::Outside},
            {210,10,0,cugeo_geometry_cuda::geometry::Interior}, {220,10,0,cugeo_geometry_cuda::geometry::Boundary},
            {200,0,0,cugeo_geometry_cuda::geometry::Boundary}, {-1,50,0,cugeo_geometry_cuda::geometry::Outside},
            {100,50,0,cugeo_geometry_cuda::geometry::Boundary},
            // Saturated profile bounds must conservatively retain extreme
            // finite coordinates, whose products overflow binary64.
            {base+delta*.5,base+delta*.5,1,cugeo_geometry_cuda::geometry::Interior},
            {base-delta,base,1,cugeo_geometry_cuda::geometry::Outside},
        };
        coordinates=upload(xy); row_parts=upload(rows); part_rings=upload(parts); ring_coordinates=upload(rings);
        bounds=upload(host_bounds); probes=upload(host_probes); check(cudaMalloc(&outcomes,host_probes.size()*sizeof(Outcome)));
        RegionView regions; regions.rows=2; regions.parts=3; regions.rings=4; regions.vertices=xy.size()/2;
        regions.coordinates=coordinates; regions.coordinate_stride=2; regions.row_parts=row_parts;
        regions.part_rings=part_rings; regions.ring_coordinates=ring_coordinates;
        compare<<<1,32>>>(regions,bounds,probes,host_probes.size(),outcomes); check(cudaGetLastError());
        std::vector<Outcome> observed(host_probes.size());
        check(cudaMemcpy(observed.data(),outcomes,observed.size()*sizeof(Outcome),cudaMemcpyDeviceToHost));
        uint64_t unpruned_steps=0,indexed_steps=0;
        for (size_t i=0;i<observed.size();++i) {
            expect(observed[i].unpruned==observed[i].indexed,"indexed and unpruned topology locations differ");
            if (host_probes[i].expected>=0) expect(observed[i].indexed==host_probes[i].expected,"adversarial topology location differs");
            expect(observed[i].indexed_steps<=observed[i].unpruned_steps,"edge index increased logical traversal work");
            unpruned_steps+=observed[i].unpruned_steps; indexed_steps+=observed[i].indexed_steps;
        }
        std::cout<<"indexed/unpruned topology agrees for long rings, holes, multipart boundaries and saturated coordinates; steps "
                 <<unpruned_steps<<" -> "<<indexed_steps<<'\n';
        expect(indexed_steps*3<unpruned_steps*2,"adversarial long rings did not exercise edge-block pruning");
        cudaFree(outcomes); cudaFree(probes); cudaFree(bounds); cudaFree(ring_coordinates); cudaFree(part_rings); cudaFree(row_parts); cudaFree(coordinates);
        return 0;
    } catch (const std::exception& error) {
        if (outcomes) cudaFree(outcomes); if (probes) cudaFree(probes); if (bounds) cudaFree(bounds);
        if (ring_coordinates) cudaFree(ring_coordinates); if (part_rings) cudaFree(part_rings); if (row_parts) cudaFree(row_parts);
        if (coordinates) cudaFree(coordinates);
        std::cerr<<error.what()<<'\n'; return 1;
    }
}
