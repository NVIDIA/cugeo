// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// api.h: cugeo_geometry_cuda_stats.kernel_launches counts direct custom kernel launches and
// primitive_calls counts CUB calls, which launch kernels of their own. The
// preparation launch tally names every kernel the prepare launches; kernels of
// CCCL are the CUB calls' and every other kernel is a custom launch.
#include "runtime/query_internal.h"
#include <stdexcept>
#include <string>
using cugeo_geometry_cuda::runtime::RunContext;
using cugeo_geometry_cuda::runtime::RunScope;
using sx::check;
#include "launch_tally.h"
#include <array>
#include <iostream>
#include <memory>
#include <vector>
#include "sanitizer_budget.h"

namespace proof {
uint64_t checks=0;
void expect(bool value,const std::string& why) {++checks;if(!value)throw std::runtime_error(why);}
// Square rows: bounds, box facts, coverage scan and grouping, with no Y directory.
struct Squares {
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts,part_rings,ring_coordinates;
    std::vector<uint8_t> states,families,dimensions,valid;
    std::vector<int64_t> keys;
    explicit Squares(uint64_t n):coordinates(n*20),row_parts(n+1),part_rings(n+1),ring_coordinates(n+1),
        states(n,2),families(n,3),dimensions(n),valid(n,1),keys(n,9) {
        const double xy[10]={0,0,2,0,2,2,0,2,0,0};
        for (uint64_t i=0;i<n;++i) {
            for (unsigned j=0;j<5;++j) {coordinates[20*i+4*j]=xy[2*j];coordinates[20*i+4*j+1]=xy[2*j+1];}
            row_parts[i+1]=part_rings[i+1]=i+1;ring_coordinates[i+1]=5*(i+1);
        }
    }
    cugeo_geometry_cuda_rt_zones view() const {
        const auto n=keys.size();
        return {coordinates.data(),row_parts.data(),part_rings.data(),ring_coordinates.data(),states.data(),families.data(),
                dimensions.data(),keys.data(),valid.data(),n,n,n,5*n,{2,0,2,0,1,4326}};
    }
};
// One row, one ring: a zigzag of active edges, then repeated vertices, so the
// single part reaches the part Y directory.
struct Directory {
    static constexpr uint64_t vertices=1000003,active_edges=4096;
    std::vector<double> coordinates;
    std::array<uint64_t,2> row_parts{0,1},part_rings{0,1},ring_coordinates{0,vertices};
    std::array<uint8_t,1> states{2},families{3},dimensions{0},valid{1};
    std::array<int64_t,1> keys{9};
    Directory():coordinates(vertices*4) {
        uint64_t vertex=0;
        const auto point=[&](double x,double y) {coordinates[4*vertex]=x;coordinates[4*vertex+1]=y;++vertex;};
        point(0,0);
        for(uint64_t i=1;i<=active_edges;++i) point(double(i),i&1 ? 100. : 0.);
        while(vertex+1<vertices) point(double(active_edges),0);
        point(0,0);expect(vertex==vertices,"directory fixture drifted");
    }
    cugeo_geometry_cuda_rt_zones view() const {
        return {coordinates.data(),row_parts.data(),part_rings.data(),ring_coordinates.data(),states.data(),families.data(),
                dimensions.data(),keys.data(),valid.data(),1,1,1,vertices,{4,0,4,0,1,4326}};
    }
};
struct Stream {
    cudaStream_t value=nullptr;
    Stream() {check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~Stream() {cudaStreamDestroy(value);}
};
// Device copy of a host fixture, written on the stream the prepare waits on.
struct DeviceCopy {
    cudaStream_t stream;
    std::vector<void*> blocks;
    cugeo_geometry_cuda_rt_zones z;
    DeviceCopy(const cugeo_geometry_cuda_rt_zones& source,cudaStream_t s):stream(s),z(source) {
        z.coordinates=copy(source.coordinates,source.vertices*4);z.row_parts=copy(source.row_parts,source.rows+1);
        z.part_rings=copy(source.part_rings,source.parts+1);z.ring_coordinates=copy(source.ring_coordinates,source.rings+1);
        z.states=copy(source.states,source.rows);z.families=copy(source.families,source.rows);
        z.dimensions=copy(source.dimensions,source.rows);z.ids=copy(source.ids,source.rows);
        z.id_valid=copy(source.id_valid,source.rows);
        check(cudaStreamSynchronize(stream));
    }
    ~DeviceCopy() {cudaStreamSynchronize(stream);for(auto* p:blocks)cudaFree(p);}
    template<class T> const T* copy(const T* host,uint64_t count) {
        void* device=nullptr;check(cudaMalloc(&device,count*sizeof(T)));blocks.push_back(device);
        check(cudaMemcpyAsync(device,host,count*sizeof(T),cudaMemcpyHostToDevice,stream));
        return static_cast<const T*>(device);
    }
};
void run() {
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(2ull<<30),128,32768};
    Stream stream;
    // Prepares, then returns the counters beside the launches the tally traced.
    struct Counted {uint64_t launches,primitive_calls,custom,projections,unnamed;};
    const auto prepare=[&](const cugeo_geometry_cuda_rt_zones& input,bool device_input) {
        cugeo_geometry_cuda_rt_query_session* raw=nullptr;cugeo_geometry_cuda_rt_query_stats stats{};
        preparation_test::LaunchTally tally;
        int status;
        if (device_input) {uint64_t d2d=0;status=cugeo_geometry_cuda_rt_prepare_zones_stream(&input,&options,stream.value,nullptr,&raw,&stats,&d2d);}
        else {RunContext context;RunScope scope(context);status=cugeo_geometry_cuda_rt_prepare_zones(&input,&options,&raw,&stats);}
        const auto seen=tally.finish();
        Counted counted{stats.launches,0,seen.custom,seen.projections,seen.unnamed};uint64_t bytes=0;
        cugeo_geometry_cuda_cpp_primitive_telemetry(&counted.primitive_calls,&bytes);
        if (raw) cugeo_geometry_cuda_rt_release_zones(raw);
        if (status) throw std::runtime_error(std::string("prepare: ")+cugeo_geometry_cuda_rt_query_error());
        return counted;
    };
    // Every case runs, so one failure shows each counter that differs.
    std::string failed;
    const auto consistent=[&](const char* name,const cugeo_geometry_cuda_rt_zones& host,bool device_input,uint64_t primitive_calls) {
        std::unique_ptr<DeviceCopy> device;
        if (device_input) device=std::make_unique<DeviceCopy>(host,stream.value);
        const auto c=prepare(device_input ? device->z : host,device_input);
        const std::string label=std::string(name)+(device_input ? " device input" : " host input")+": ";
        const auto check_case=[&](bool value,const std::string& why) {
            ++checks;if(!value) failed+=label+why+"\n";
        };
        check_case(!c.unnamed && c.projections>0,"the tally did not name every launch");
        check_case(c.launches==c.custom+c.projections,
                   "kernel_launches "+std::to_string(c.launches)+" differs from the "+
                   std::to_string(c.custom+c.projections)+" custom kernels launched");
        check_case(primitive_calls ? c.primitive_calls==primitive_calls : c.primitive_calls>0,
                   "primitive_calls "+std::to_string(c.primitive_calls)+" differs from the CUB calls made");
    };
    // Rows of squares reach the bounds, the box facts, the coverage scan and the
    // grouping sorts; their number of CUB calls depends on the grouping path.
    Squares squares(300);
    // The directory fixture makes exactly six CUB calls: the rows' box facts,
    // the coverage scan and the part Y ranges (direct CUB calls), then the part
    // scan, the slot scan and the membership radix sort (bridge primitives).
    // One row needs no grouping or index sort.
    Directory directory;
    for (bool device_input:{false,true}) {
        consistent("squares",squares.view(),device_input,0);
        consistent("directory",directory.view(),device_input,6);
    }
    if (!failed.empty()) throw std::runtime_error(failed);
    std::cout<<"{\"passed\":true,\"assertions\":"<<checks<<",\"qualification\":false}\n";
}
}
int main() {try{check(cudaSetDevice(0));check(cudaFree(nullptr));proof::run();return 0;}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
