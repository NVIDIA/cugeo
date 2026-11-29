// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "osm_pbf_device.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <cuda/std/tuple>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
namespace cugeo::geometry::cudf::detail::osm_pbf {
// A multipolygon relation's way members hold endpoints offsets[r] onward, two
// each in member order; segment is offsets[r] and entries name endpoint 2j or
// 2j+1 of member j. Ineligible way members hold +infinity.
struct Endpoint { u64 segment; double x, y; };
struct EndpointKey {
  __host__ __device__ ::cuda::std::tuple<u64&,double&,double&> operator()(Endpoint& e) const { return {e.segment,e.x,e.y}; }
};
__device__ inline bool same(Coord a,Coord b){return a.x==b.x&&a.y==b.y;}
__device__ inline Coord first(View d,Member const& m){return d.coords[d.ways[m.way].coord_first];}
__device__ inline Coord last(View d,Member const& m){auto const& w=d.ways[m.way];return d.coords[w.coord_first+w.coord_count-1];}
__device__ inline Coord begin(View d,Member const& m){return m.reverse?last(d,m):first(d,m);}
__device__ inline Coord end(View d,Member const& m){return m.reverse?first(d,m):last(d,m);}
__device__ inline bool way_member(Member const& m){return m.type==1&&m.role!=3;}
__device__ inline bool eligible(View d,Member const& m){return way_member(m)&&m.way>=0&&d.ways[m.way].coord_count>=2;}
struct WayEndpoints {
  Member const* members;
  __device__ u64 operator()(u64 j) const { return way_member(members[j])?2:0; }
};
struct MemberBegin {
  Entity const* relations;
  __host__ __device__ u64 operator()(u64 r) const { return relations[r].refs; }
};
struct MultipolygonEnd {
  Entity const* relations;
  __host__ __device__ u64 operator()(u64 r) const {
    auto const& e=relations[r];return e.layer==Layer::multipolygons?e.refs+e.ref_count:e.refs;
  }
};
// counts[r] is the endpoint count of relation r: two per way member of a
// multipolygon relation, else zero. It reads relation layers and member types
// and roles only, so it runs before members are resolved. Two-phase CUB
// temporary storage protocol.
inline cudaError_t endpoint_counts(void* temp,std::size_t& temp_bytes,View d,u64* counts,cudaStream_t stream) {
  thrust::counting_iterator<u64> index{0};
  return cub::DeviceSegmentedReduce::Sum(temp,temp_bytes,thrust::make_transform_iterator(index,WayEndpoints{d.members}),counts,
                                         static_cast<::cuda::std::int64_t>(d.nr),
                                         thrust::make_transform_iterator(index,MemberBegin{d.relations}),
                                         thrust::make_transform_iterator(index,MultipolygonEnd{d.relations}),stream);
}
static __global__ void endpoints(View d,u64 const* offsets,Endpoint* keys,u64* entries) {
  for(u64 r=blockIdx.x*blockDim.x+threadIdx.x;r<d.nr;r+=u64(gridDim.x)*blockDim.x) {
    auto const& rel=d.relations[r];if(rel.layer!=Layer::multipolygons)continue;
    auto k=offsets[r];auto none=::cuda::std::numeric_limits<double>::infinity();
    for(u64 j=rel.refs;j<rel.refs+rel.ref_count;++j) {
      auto const& m=d.members[j];if(!way_member(m))continue;
      Coord a{none,none},b{none,none};
      if(eligible(d,m)){a=first(d,m);b=last(d,m);}
      keys[k]={offsets[r],a.x,a.y};keys[k+1]={offsets[r],b.x,b.y};entries[k]=2*j;entries[k+1]=2*j+1;k+=2;
    }
  }
}
// Sorts n endpoints by relation, x and y. The radix sort is stable and treats
// -0.0 as +0.0, so equal coordinates keep relation member order. Segments are
// endpoint offsets below n, so the sort reads the 128 coordinate bits and only
// the bits of n-1 above them.
inline cudaError_t sort_endpoints(void* temp,std::size_t& temp_bytes,Endpoint const* keys,Endpoint* sorted,
                                  u64 const* entries,u64* sorted_entries,u64 n,cudaStream_t stream) {
  int end_bit=128+::cuda::std::bit_width(n?n-1:u64{0});
  return cub::DeviceRadixSort::SortPairs(temp,temp_bytes,keys,sorted,entries,sorted_entries,n,EndpointKey{},0,end_bit,stream);
}
// Smallest-position unconsumed member with an endpoint at p, or -1. head[lo]
// of a run's first entry skips past consumed members, so each entry is
// skipped once.
__device__ inline i64 take(View d,Endpoint const* e,u64 const* entries,u64* head,u64 n,Coord p,u64& work) {
  u64 lo{},hi=n;
  while(lo<hi){++work;auto mid=lo+(hi-lo)/2;if(e[mid].x<p.x||(e[mid].x==p.x&&e[mid].y<p.y))lo=mid+1;else hi=mid;}
  if(lo==n||e[lo].x!=p.x||e[lo].y!=p.y)return -1;
  auto at=head[lo];
  while(at<n&&e[at].x==p.x&&e[at].y==p.y&&d.members[entries[at]/2].ring>=0){++work;++at;}
  head[lo]=at;
  return at<n&&e[at].x==p.x&&e[at].y==p.y?static_cast<i64>(entries[at]/2):-1;
}
// Chains the way members of one multipolygon relation into rings over its
// sorted endpoints (keys, entries and head offset to the relation's first
// endpoint) and returns the endpoint-matching work spent (search steps and
// skipped entries), at most m*log2(2m)+3m for m members. Each ring starts at
// the first unconsumed eligible member in relation order and extends from its
// current end by the first unconsumed eligible member with an endpoint there,
// forward when its first coordinate matches.
__device__ inline u64 chain_relation(View d,Entity& rel,Endpoint const* keys,u64 const* entries,u64* head,u64* sizes) {
  u64 work{},n{};bool good=true,any=false;
  for(u64 j=rel.refs;j<rel.refs+rel.ref_count;++j) {
    auto const& m=d.members[j];if(!way_member(m))continue;
    if(!eligible(d,m)){good=false;continue;}
    if(rel.inherited==-1&&m.role==1&&d.ways[m.way].area&&d.ways[m.way].polygon_significant)rel.inherited=m.way;
    n+=2;
  }
  for(u64 i=0;i<n;++i)head[i]=i;
  for(u64 seed=rel.refs;seed<rel.refs+rel.ref_count;++seed) {
    auto& sm=d.members[seed];if(!eligible(d,sm)||sm.ring>=0)continue;
    any=true;sm.ring=seed;auto start=begin(d,sm);u64 current=seed,total=1;bool closed=false;
    for(;;) {
      auto& m=d.members[current];total+=d.ways[m.way].coord_count-1;auto endpoint=end(d,m);
      if(same(start,endpoint)){closed=true;break;}
      auto next=take(d,keys,entries,head,n,endpoint,work);
      if(next<0)break;
      auto& candidate=d.members[next];candidate.reverse=!same(endpoint,first(d,candidate));
      m.next=next;candidate.ring=seed;current=next;
    }
    if(!closed)good=false;else{sizes[seed]=total;d.rings[seed].count=total;}
  }
  rel.significant=good&&any;
  if(!rel.significant)for(u64 j=rel.refs;j<rel.refs+rel.ref_count;++j){sizes[j]=0;d.rings[j].count=0;}
  return work;
}
}
