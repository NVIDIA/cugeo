// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "proximity_metadata.h"
#include "../geometry/proximity_index.cuh"
#include <cub/device/device_segmented_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <climits>
namespace {
unsigned blocks(uint64_t n){return unsigned((n-1)/128+1>65535?65535:(n-1)/128+1);}
__global__ void scan(cugeo_geometry_cuda_prepared_view v,uint64_t work,uint8_t* flags,uint64_t* cursors,int* control) {
 for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<v.tree_leaves;i+=uint64_t(gridDim.x)*blockDim.x) {
  const auto row=v.order[i]; if(row==UINT64_MAX || v.regions.states[row]!=2)continue;
  const auto z=v.regions;const auto begin=z.ring_coordinates[z.part_rings[z.row_parts[row]]],end=z.ring_coordinates[z.part_rings[z.row_parts[row+1]]];
  auto done=cursors[i];auto policies=flags[v.tree_leaves+i];
  for(uint64_t k=0;k<work && begin+done<end && policies;++k,++done)
   policies&=cugeo_geometry_cuda::proximity_index::point_policies(cugeo_geometry_cuda::geometry::xy(z,begin+done,0),cugeo_geometry_cuda::geometry::xy(z,begin+done,1));
  flags[v.tree_leaves+i]=policies;cursors[i]=done;
  if(policies) {if(begin+done<end)atomicExch(control,1);else atomicExch(control+1,1);}
 }
}
// Leaf flags in one pass: a CUB segmented AND over every leaf row's vertex
// range, the same per-vertex policies and the same AND as the bounded scan.
// Rows the scan skips (padding, NULL/EMPTY) get empty segments, which leave
// the preset flag value exactly as the scan does.
struct VertexPolicies {
 cugeo_geometry_cuda::geometry::RegionView z;
 __device__ uint8_t operator()(uint64_t vertex) const {
  return cugeo_geometry_cuda::proximity_index::point_policies(cugeo_geometry_cuda::geometry::xy(z,vertex,0),cugeo_geometry_cuda::geometry::xy(z,vertex,1));
 }
};
struct LeafVertex {
 cugeo_geometry_cuda_prepared_view v; bool end;
 __device__ uint64_t operator()(uint64_t leaf) const {
  const auto row=v.order[leaf];
  if(row==UINT64_MAX || v.regions.states[row]!=2)return 0;
  const auto& z=v.regions;
  return z.ring_coordinates[z.part_rings[z.row_parts[row+(end?1:0)]]];
 }
};
struct PolicyAnd {
 __device__ uint8_t operator()(uint8_t a,uint8_t b) const {return uint8_t(a&b);}
};
constexpr uint8_t all_policies=cugeo_geometry_cuda::proximity_index::fixed_lattice|cugeo_geometry_cuda::proximity_index::finite_bounds;
cudaError_t leaf_reduce(const cugeo_geometry_cuda_prepared_view& v,uint8_t* flags,void* temp,size_t& bytes,cudaStream_t stream) {
 const thrust::counting_iterator<uint64_t> leaves(0),vertices(0);
 return cub::DeviceSegmentedReduce::Reduce(temp,bytes,
  thrust::make_transform_iterator(vertices,VertexPolicies{v.regions}),flags+v.tree_leaves,
  static_cast<int>(v.tree_leaves),
  thrust::make_transform_iterator(leaves,LeafVertex{v,false}),
  thrust::make_transform_iterator(leaves,LeafVertex{v,true}),
  PolicyAnd{},all_policies,stream);
}
// control[1]: some real leaf row kept a policy (the scan's completion flag).
__global__ void any_policy(cugeo_geometry_cuda_prepared_view v,const uint8_t* flags,int* control) {
 for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<v.tree_leaves;i+=uint64_t(gridDim.x)*blockDim.x) {
  const auto row=v.order[i]; if(row==UINT64_MAX || v.regions.states[row]!=2)continue;
  if(flags[v.tree_leaves+i])atomicExch(control+1,1);
 }
}
__global__ void parents(uint64_t base,uint8_t* flags) {
 for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<base;i+=uint64_t(gridDim.x)*blockDim.x)flags[base+i]=flags[2*(base+i)]&flags[2*(base+i)+1];
}
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_metadata_start(uint64_t n,uint8_t* flags,uint64_t* cursors,int* control,void* raw) {
 auto stream=static_cast<cudaStream_t>(raw);auto e=cudaMemsetAsync(flags,cugeo_geometry_cuda::proximity_index::fixed_lattice|cugeo_geometry_cuda::proximity_index::finite_bounds,2*n,stream);if(e)return e;
 e=cudaMemsetAsync(cursors,0,n*8,stream);if(e)return e;return cudaMemsetAsync(control,0,8,stream);
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_metadata_step(const cugeo_geometry_cuda_prepared_view* v,uint64_t work,uint8_t* flags,uint64_t* cursors,int* control,void* raw) {
 auto stream=static_cast<cudaStream_t>(raw);auto e=cudaMemsetAsync(control,0,4,stream);if(e)return e;
 scan<<<blocks(v->tree_leaves),128,0,stream>>>(*v,work,flags,cursors,control);return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_proximity_metadata_parents(uint64_t base,uint8_t* flags,void* raw) {
 if(base)parents<<<blocks(base),128,0,static_cast<cudaStream_t>(raw)>>>(base,flags);return cudaGetLastError();
}
// One-pass leaf flags (see leaf_reduce). With temp null, reports the CUB
// scratch bytes in *temp_bytes. Requires preset flags
// (cugeo_geometry_cuda_cpp_proximity_metadata_start) and at most INT_MAX leaves.
extern "C" int cugeo_geometry_cuda_cpp_proximity_metadata_reduce(const cugeo_geometry_cuda_prepared_view* v,uint8_t* flags,void* temp,size_t* temp_bytes,int* control,void* raw) {
 if(!v || !temp_bytes || v->tree_leaves>uint64_t(INT_MAX))return cudaErrorInvalidValue;
 auto stream=static_cast<cudaStream_t>(raw);
 if(!temp)return leaf_reduce(*v,flags,nullptr,*temp_bytes,stream);
 if(!v->tree_leaves)return cudaMemsetAsync(control,0,8,stream);
 auto e=leaf_reduce(*v,flags,temp,*temp_bytes,stream);if(e)return e;
 e=cudaMemsetAsync(control,0,8,stream);if(e)return e;
 any_policy<<<blocks(v->tree_leaves),128,0,stream>>>(*v,flags,control);return cudaGetLastError();
}
