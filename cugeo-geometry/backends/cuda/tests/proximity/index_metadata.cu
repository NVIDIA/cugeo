// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/fragments/proximity_metadata.h"
#include "cugeo/geometry/cuda/device_arena.hpp"
#include <array>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <iostream>
#include <stdexcept>
void expect(bool value,const char* why){if(!value)throw std::runtime_error(why);}
// Host model of contracts/proximity-index-proof.md, "Exact input condition":
// bit 1 (fixed lattice) when the coordinate is an integer multiple of 1/32 of
// magnitude at most 2^19, bit 2 (finite bounds) when it lies in the FP32
// finite range of the outward bounds.
uint8_t coordinate_policies(double v){
 const uint8_t general=std::fabs(v)<=double(FLT_MAX)?2:0;
 const bool lattice=std::fabs(v)<=0x1p19&&std::trunc(v*32.)==v*32.;
 return uint8_t(general|(lattice?1:0));
}
int main(){try {
 sx::check(cudaSetDevice(0));cudaStream_t stream;sx::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
 double coords[100];for(unsigned row=0;row<5;++row){const double xy[10]={double(row),0,double(row+1),0,double(row+1),1,double(row),1,double(row),0};for(unsigned v=0;v<5;++v){coords[4*(5*row+v)]=xy[2*v];coords[4*(5*row+v)+1]=xy[2*v+1];coords[4*(5*row+v)+2]=coords[4*(5*row+v)+3]=0;}}
 coords[4*(5*3+2)]=3.1; // This descendant is general-finite but not lattice-safe.
 coords[4*(5*4+2)]=DBL_MAX; // This descendant is ineligible for both policies.
 uint8_t state[7]={2,2,2,2,2,0,1};uint64_t row_parts[8]={0,1,2,3,4,5,5,5},part_rings[6]={0,1,2,3,4,5},ring_coords[6]={0,5,10,15,20,25};
 uint64_t order[8]={4,1,6,0,3,5,2,UINT64_MAX};
 sx::DeviceArena arena;arena.reserve(4096,sx::DeviceArena::granularity(0),0);
 auto copy=[&](auto& a){using T=std::remove_reference_t<decltype(a[0])>;auto* p=arena.allocate<T>(std::size(a));sx::check(cudaMemcpyAsync(p,a,sizeof(a),cudaMemcpyHostToDevice,stream));return p;};
 cugeo_geometry_cuda_prepared_view v{};v.tree_leaves=8;v.order=copy(order);v.regions.coordinates=copy(coords);v.regions.states=copy(state);
 v.regions.row_parts=copy(row_parts);v.regions.part_rings=copy(part_rings);v.regions.ring_coordinates=copy(ring_coords);v.regions.rows=7;
 auto* flags=arena.allocate<uint8_t>(16);auto* cursors=arena.allocate<uint64_t>(8);auto* control=arena.allocate<int>(2);
 // Expected flags: a leaf is the AND over its row's vertices, padding and
 // NULL/EMPTY rows are vacuously true, and a node is the AND of its children.
 std::array<uint8_t,16> model{};uint64_t max_vertices=0,max_eligible_vertices=0;bool any_eligible=false;
 for(unsigned leaf=0;leaf<8;++leaf){
  uint8_t policies=3;const auto row=order[leaf];
  if(row!=UINT64_MAX&&state[row]==2){
   const auto begin=ring_coords[part_rings[row_parts[row]]],end=ring_coords[part_rings[row_parts[row+1]]];
   max_vertices=std::max(max_vertices,end-begin);
   for(auto k=begin;k<end;++k)policies&=uint8_t(coordinate_policies(coords[4*k])&coordinate_policies(coords[4*k+1]));
   if(policies)max_eligible_vertices=std::max(max_eligible_vertices,end-begin);
   any_eligible=any_eligible||policies;
  }
  model[8+leaf]=policies;
 }
 for(unsigned node=7;node>=1;--node)model[node]=uint8_t(model[2*node]&model[2*node+1]);
 expect(std::count(model.begin()+8,model.end(),0)&&std::count(model.begin()+8,model.end(),2)&&std::count(model.begin()+8,model.end(),3),
        "fixture lacks an ineligible, a finite-only or a lattice leaf");
 sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_metadata_start(8,flags,cursors,control,stream)));int host[2]={1,0};uint64_t rounds=0;
 // A step scans at most `work` (here 1) vertices of each leaf row, so a row
 // that keeps a policy needs one step per vertex.
 while(host[0]){expect(++rounds<=max_vertices,"metadata unbounded");sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_metadata_step(&v,1,flags,cursors,control,stream)));sx::check(cudaMemcpyAsync(host,control,8,cudaMemcpyDeviceToHost,stream));sx::check(cudaStreamSynchronize(stream));}
 expect(rounds>=max_eligible_vertices&&host[1]==int(any_eligible),"metadata readiness/eligibility count");
 for(uint64_t base=4;base;base/=2)sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_metadata_parents(base,flags,stream)));
 std::array<uint8_t,16> actual{};sx::check(cudaMemcpyAsync(actual.data(),flags,16,cudaMemcpyDeviceToHost,stream));sx::check(cudaStreamSynchronize(stream));
 for(unsigned i=8;i<16;++i)expect(actual[i]==model[i],"leaf policy AND/padding/null/empty metadata");
 for(unsigned i=1;i<8;++i)expect(actual[i]==model[i],"policy bits did not propagate through every ancestor");
 // The single-pass CUB reduction must publish the same leaves, readiness and parents.
 size_t bytes=0;sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_metadata_reduce(&v,nullptr,nullptr,&bytes,nullptr,stream)));
 sx::DeviceArena reduce_arena;reduce_arena.reserve(bytes+4096,sx::DeviceArena::granularity(0),0);
 auto* reduced=reduce_arena.allocate<uint8_t>(16);auto* temp=reduce_arena.allocate<uint8_t>(bytes?bytes:1);
 sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_metadata_start(8,reduced,cursors,control,stream)));
 sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_metadata_reduce(&v,reduced,temp,&bytes,control,stream)));
 sx::check(cudaMemcpyAsync(host,control,8,cudaMemcpyDeviceToHost,stream));sx::check(cudaStreamSynchronize(stream));
 expect(host[0]==0&&host[1]==1,"single-pass metadata readiness");
 for(uint64_t base=4;base;base/=2)sx::check(static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_proximity_metadata_parents(base,reduced,stream)));
 std::array<uint8_t,16> single{};sx::check(cudaMemcpyAsync(single.data(),reduced,16,cudaMemcpyDeviceToHost,stream));sx::check(cudaStreamSynchronize(stream));
 for(unsigned i=1;i<16;++i)expect(single[i]==actual[i],"single-pass metadata differs from the bounded scan");
 sx::check(cudaStreamDestroy(stream));std::cout<<"real BVH leaves/ANDparents/padding/NULL/empty/work-one/single-pass readiness pass\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
