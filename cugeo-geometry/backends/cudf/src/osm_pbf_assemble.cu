// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "osm_pbf_chain.cuh"
#include "osm_pbf_launch.hpp"
#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include <cugeo/geometry/cuda/device/ring_classification.cuh>
#include <rmm/exec_policy.hpp>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_scan.h>
#include <algorithm>
namespace cugeo::geometry::cudf::detail::osm_pbf {
namespace {
constexpr unsigned lanes=128;
__device__ i64 lookup(i64 id,i64 const* keys,u64 const* order,u64 n) {
  u64 lo{},hi=n;
  while(lo<hi){auto mid=lo+(hi-lo)/2;if(keys[mid]<id)lo=mid+1;else hi=mid;}
  return lo<n&&keys[lo]==id?static_cast<i64>(order[lo]):-1;
}
__device__ bool polygon_key(Span k) {
  return equal(k,"aeroway")||equal(k,"amenity")||equal(k,"boundary")||equal(k,"building")||equal(k,"craft")||
    equal(k,"geological")||equal(k,"historic")||equal(k,"landuse")||equal(k,"leisure")||equal(k,"military")||
    equal(k,"natural")||equal(k,"office")||equal(k,"place")||equal(k,"shop")||equal(k,"sport")||equal(k,"tourism");
}
__global__ void classify(View d) {
  for(u64 i=blockIdx.x*blockDim.x+threadIdx.x;i<d.nn+d.nw+d.nr;i+=u64(gridDim.x)*blockDim.x) {
    auto& e=i<d.nn?d.nodes[i]:i<d.nn+d.nw?d.ways[i-d.nn]:d.relations[i-d.nn-d.nw];
    bool area{};int explicit_area{};bool interesting{};
    for(u64 j=0;j<e.tag_count;++j) {
      auto t=d.tags[e.tags+j];
      if(i<d.nn)e.significant |= !insignificant(t.key);
      else if(i<d.nn+d.nw) {
        e.significant=true; e.polygon_significant |= !early_ignored(t.key);
        area |= polygon_key(t.key)||((equal(t.key,"highway")||equal(t.key,"public_transport"))&&equal(t.value,"platform"));
        if(!explicit_area&&equal(t.key,"area")){if(equal(t.value,"yes"))explicit_area=1;else if(equal(t.value,"no"))explicit_area=-1;}
      } else {
        if(equal(t.key,"type")) {
          if(equal(t.value,"multipolygon")||equal(t.value,"boundary"))e.layer=Layer::multipolygons;
          else if(e.layer!=Layer::multipolygons&&(equal(t.value,"route")||equal(t.value,"multilinestring")))e.layer=Layer::multilinestrings;
        } else interesting |= !early_ignored(t.key);
      }
    }
    if(i>=d.nn&&i<d.nn+d.nw) e.area=e.ref_count>=2&&d.refs[e.refs]==d.refs[e.refs+e.ref_count-1]&&(explicit_area?explicit_area>0:area);
    if(i>=d.nn+d.nw){e.significant=e.ref_count!=0;e.inherited=interesting?-2:-1;}
  }
}
struct IndexInit {
  Entity const* entities; i64* keys; u64* order;
  __device__ void operator()(u64 i) const { keys[i]=entities[i].id; order[i]=i; }
};
struct Index {
  rmm::device_uvector<i64> keys; rmm::device_uvector<u64> order;
  Index(Entity const* entities,u64 n,::cuda::stream_ref stream,rmm::device_async_resource_ref resource)
      : keys(n,stream,resource),order(n,stream,resource) {
    auto k=keys.data();auto o=order.data();auto policy=rmm::exec_policy_nosync(stream,resource);
    thrust::for_each_n(policy,thrust::make_counting_iterator<u64>(0),n,IndexInit{entities,k,o});
    thrust::stable_sort_by_key(policy,keys.begin(),keys.end(),order.begin());
  }
};
__global__ void way_coords(View d,i64 const* keys,u64 const* order,u64* sizes,u64 const* offsets,bool emit) {
  for(u64 i=blockIdx.x*blockDim.x+threadIdx.x;i<d.nw;i+=u64(gridDim.x)*blockDim.x) {
    auto& w=d.ways[i];u64 n{};Coord first{},last{};
    for(u64 j=0;j<w.ref_count;++j) {
      auto found=lookup(d.refs[w.refs+j],keys,order,d.nn);if(found<0)continue;
      auto const& node=d.nodes[found];last={node.x,node.y};if(!n)first=last;
      if(emit)d.coords[offsets[i]+n]=last;++n;
    }
    if(w.area&&n&&(first.x!=last.x||first.y!=last.y)){if(emit)d.coords[offsets[i]+n]=first;++n;}
    if(!emit)sizes[i]=n;
    else{w.coord_first=offsets[i];w.coord_count=n;}
  }
}
__global__ void match(View d,i64 const* keys,u64 const* order,u64 nm,unsigned type,u64 count) {
  for(u64 i=blockIdx.x*blockDim.x+threadIdx.x;i<nm;i+=u64(gridDim.x)*blockDim.x) {
    auto& m=d.members[i];if(m.type!=type)continue;
    auto found=lookup(m.id,keys,order,count);m.resolved=found>=0;if(type==1)m.way=found;
  }
}
__global__ void chain(View d,u64 const* offsets,Endpoint const* keys,u64 const* entries,u64* head,u64* sizes) {
  for(u64 r=blockIdx.x*blockDim.x+threadIdx.x;r<d.nr;r+=u64(gridDim.x)*blockDim.x) {
    auto& rel=d.relations[r];auto at=offsets[r];
    if(rel.layer==Layer::multipolygons)chain_relation(d,rel,keys+at,entries+at,head+at,sizes);
  }
}
__global__ void emit_rings(View d,u64 const* offsets,u64 base) {
  for(u64 r=blockIdx.x*blockDim.x+threadIdx.x;r<d.nr;r+=u64(gridDim.x)*blockDim.x) {
    auto const& rel=d.relations[r];if(rel.layer!=Layer::multipolygons||!rel.significant)continue;
    for(u64 seed=rel.refs;seed<rel.refs+rel.ref_count;++seed) {
      auto& ring=d.rings[seed];if(!ring.count)continue;
      ring.first=base+offsets[seed];u64 at=ring.first;u64 current=seed;
      for(u64 step=0;step<rel.ref_count;++step) {
        auto const& m=d.members[current];auto const& w=d.ways[m.way];
        for(u64 j=0;j+1<w.coord_count;++j)d.coords[at++]=d.coords[w.coord_first+(m.reverse?w.coord_count-1-j:j)];
        if(m.next<0)break;current=m.next;
      }
      d.coords[at]=d.coords[ring.first];
      double area{};
      for(u64 j=ring.first;j+1<ring.first+ring.count;++j){auto a=d.coords[j],b=d.coords[j+1];area=__dadd_rn(area,__dsub_rn(__dmul_rn(a.x,b.y),__dmul_rn(a.y,b.x)));}
      ring.area=fabs(area);
    }
  }
}
struct RingVertices {
  Coord const* coordinates;
  __device__ Coord operator()(std::uint64_t index) const { return coordinates[index]; }
};
// Assembly work (ring coordinates emitted, candidate rings examined and ring
// edges classified) is charged against one budget per file of kAssemblyWork
// per way node reference and relation member. Ring coordinates are charged
// before they are allocated and nesting gets the remainder as its limit; one
// thread nests a relation, so the budget also bounds the longest thread.
// budget[0] is the published nesting work, budget[1] is set once it passes the
// limit. Each thread publishes in steps of at least kNestingPublish and the
// remainder when its relation ends, so the limit is passed exactly when the
// total work exceeds it.
constexpr u64 kAssemblyWork=u64{1}<<8,kNestingPublish=u64{1}<<12;
__global__ void nesting(View d,unsigned long long* budget,u64 limit) {
  for(u64 r=blockIdx.x*blockDim.x+threadIdx.x;r<d.nr;r+=u64(gridDim.x)*blockDim.x) {
    auto const& rel=d.relations[r];if(rel.layer!=Layer::multipolygons||!rel.significant)continue;
    u64 spent{},published{};
    auto publish=[&] {
      auto total=atomicAdd(budget,static_cast<unsigned long long>(spent-published))+(spent-published);published=spent;
      if(total<=limit)return false;
      atomicExch(budget+1,1ull);return true;
    };
    auto over=[&](u64 work){spent+=work;return spent-published>=kNestingPublish&&publish();};
    for(u64 i=rel.refs;i<rel.refs+rel.ref_count;++i) {
      auto& ring=d.rings[i];if(!ring.count)continue;i64 best=-1;
      for(u64 j=rel.refs;j<rel.refs+rel.ref_count;++j) {
        if(over(1))return;
        auto const& candidate=d.rings[j];
        if(!candidate.count||i==j||candidate.area<ring.area||(candidate.area==ring.area&&j>i))continue;
        if(best>=0&&d.rings[best].area<candidate.area)continue;
        using cugeo::geometry::cuda::device::PointLocation;
        auto contains=PointLocation::boundary;
        auto vertices=RingVertices{d.coords+candidate.first};
        for(u64 k=ring.first;k<ring.first+ring.count&&contains==PointLocation::boundary;++k) {
          if(over(candidate.count))return;
          contains=cugeo::geometry::cuda::device::classify_ring_binary64(candidate.count,vertices,d.coords[k].x,d.coords[k].y);
        }
        for(u64 k=ring.first;k+1<ring.first+ring.count&&contains==PointLocation::boundary;++k) {
          if(over(candidate.count))return;
          auto a=d.coords[k],b=d.coords[k+1];contains=cugeo::geometry::cuda::device::classify_ring_binary64(candidate.count,vertices,__dmul_rn(__dadd_rn(a.x,b.x),0.5),__dmul_rn(__dadd_rn(a.y,b.y),0.5));
        }
        if(contains==PointLocation::interior)best=j;
      }
      ring.parent=best;
    }
    if(spent>published)publish();
  }
}
__global__ void suppress(View d) {
  for(u64 r=blockIdx.x*blockDim.x+threadIdx.x;r<d.nr;r+=u64(gridDim.x)*blockDim.x) {
    auto const& rel=d.relations[r];if(rel.layer!=Layer::multipolygons||!rel.significant)continue;
    for(u64 j=rel.refs;j<rel.refs+rel.ref_count;++j) {
      auto const& m=d.members[j];if(m.type==1&&m.way>=0&&m.role==1)atomicExch(&d.ways[m.way].suppressed,1u);
    }
  }
}
__global__ void candidates(View d,Layer layer,Feature* out,u64 n) {
  for(u64 i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=u64(gridDim.x)*blockDim.x) {
    if(layer==Layer::points)out[i]={0,i};
    else if(layer==Layer::lines)out[i]={1,i};
    else if(layer==Layer::multipolygons)out[i]=i<d.nr?Feature{2,i}:Feature{1,i-d.nr};
    else out[i]={2,i};
  }
}
struct Keep {
  View d;Layer layer;
  __device__ bool operator()(Feature f)const {
    auto const& e=entity(d,f);
    if(f.kind==0)return e.significant;
    if(f.kind==1)return e.significant&&e.coord_count>=2&&(layer==Layer::lines?!e.area:e.area&&e.polygon_significant&&!e.suppressed);
    if(!e.significant||e.layer!=layer)return false;
    if(layer==Layer::multipolygons)return true;
    if(layer==Layer::other_relations) {
      for(u64 j=e.refs;j<e.refs+e.ref_count;++j) {
        auto const& m=d.members[j];
        if(m.type==0&&m.resolved)return true;
        if(m.type==1&&m.way>=0&&d.ways[m.way].coord_count>=2)return true;
      }
      return false;
    }
    for(u64 j=e.refs;j<e.refs+e.ref_count;++j)if(d.members[j].way>=0&&d.ways[d.members[j].way].coord_count>=2)return true;
    return false;
  }
};
u64 offsets(rmm::device_uvector<u64>& sizes,rmm::device_uvector<u64>& starts,::cuda::stream_ref stream,rmm::device_async_resource_ref resource) {
  auto policy=rmm::exec_policy_nosync(stream,resource);
  thrust::exclusive_scan(policy,sizes.begin(),sizes.end(),starts.begin(),u64{});
  u64 total{};require_cuda(cudaMemcpyAsync(&total,starts.data()+sizes.size()-1,sizeof(u64),cudaMemcpyDeviceToHost,stream.get()),"OSM PBF expanded extent read");
  require_cuda(cudaStreamSynchronize(stream.get()),"OSM PBF expanded extent completion");return total;
}
}
void assemble(Data& data,Layer layer,::cuda::stream_ref stream,rmm::device_async_resource_ref resource) {
  auto d=view(data);auto policy=rmm::exec_policy_nosync(stream,resource);
  auto all=d.nn+d.nw+d.nr;
  if(!all)return;
  rmm::device_uvector<unsigned long long> budget(0,stream,resource);
  classify<<<grid(all),lanes,0,stream.get()>>>(d);require_cuda(cudaGetLastError(),"OSM PBF classification launch");
  if(layer!=Layer::points) {
    Index nodes(d.nodes,d.nn,stream,resource);
    rmm::device_uvector<u64> sizes(d.nw+1,stream,resource),starts(d.nw+1,stream,resource);
    require_cuda(cudaMemsetAsync(sizes.data(),0,sizes.size()*sizeof(u64),stream.get()),"OSM PBF way sizes clear");
    if(d.nw){way_coords<<<grid(d.nw),lanes,0,stream.get()>>>(d,nodes.keys.data(),nodes.order.data(),sizes.data(),nullptr,false);require_cuda(cudaGetLastError(),"OSM PBF way counts launch");}
    auto relations=layer==Layer::multipolygons&&d.nr;
    rmm::device_uvector<u64> ends(relations?d.nr+1:0,stream,resource);u64 points{};
    if(relations) {
      require_cuda(cudaMemsetAsync(ends.data()+d.nr,0,sizeof(u64),stream.get()),"OSM PBF ring endpoint count clear");
      std::size_t bytes{};
      require_cuda(endpoint_counts(nullptr,bytes,d,ends.data(),stream.get()),"OSM PBF ring endpoint count size");
      rmm::device_buffer temp(bytes,stream,resource);
      require_cuda(endpoint_counts(temp.data(),bytes,d,ends.data(),stream.get()),"OSM PBF ring endpoint count");
      thrust::exclusive_scan(policy,ends.begin(),ends.end(),ends.begin(),u64{});
      require_cuda(cudaMemcpyAsync(&points,ends.data()+d.nr,sizeof(u64),cudaMemcpyDeviceToHost,stream.get()),"OSM PBF ring endpoint count read");
    }
    // The extent synchronization below also completes the endpoint count read.
    auto total=offsets(sizes,starts,stream,resource);data.coords.resize(total,stream);d=view(data);
    if(d.nw){way_coords<<<grid(d.nw),lanes,0,stream.get()>>>(d,nodes.keys.data(),nodes.order.data(),nullptr,starts.data(),true);require_cuda(cudaGetLastError(),"OSM PBF way coordinates launch");}
    Index ways(d.ways,d.nw,stream,resource);
    auto nm=data.members.size();
    if(nm){match<<<grid(nm),lanes,0,stream.get()>>>(d,nodes.keys.data(),nodes.order.data(),nm,0,d.nn);require_cuda(cudaGetLastError(),"OSM PBF node member resolution launch");
      match<<<grid(nm),lanes,0,stream.get()>>>(d,ways.keys.data(),ways.order.data(),nm,1,d.nw);require_cuda(cudaGetLastError(),"OSM PBF member resolution launch");}
    if(relations) {
      data.rings.resize(nm,stream);if(nm)require_cuda(cudaMemsetAsync(data.rings.data(),0,nm*sizeof(Ring),stream.get()),"OSM PBF ring metadata clear");
      sizes.resize(nm+1,stream);starts.resize(nm+1,stream);require_cuda(cudaMemsetAsync(sizes.data(),0,(nm+1)*sizeof(u64),stream.get()),"OSM PBF ring sizes clear");d=view(data);
      {
        rmm::device_uvector<Endpoint> keys(points,stream,resource),sorted(points,stream,resource);
        rmm::device_uvector<u64> entries(points,stream,resource),sorted_entries(points,stream,resource);
        endpoints<<<grid(d.nr),lanes,0,stream.get()>>>(d,ends.data(),keys.data(),entries.data());require_cuda(cudaGetLastError(),"OSM PBF ring endpoint launch");
        std::size_t bytes{};
        require_cuda(sort_endpoints(nullptr,bytes,keys.data(),sorted.data(),entries.data(),sorted_entries.data(),points,stream.get()),"OSM PBF ring endpoint sort size");
        rmm::device_buffer temp(bytes,stream,resource);
        require_cuda(sort_endpoints(temp.data(),bytes,keys.data(),sorted.data(),entries.data(),sorted_entries.data(),points,stream.get()),"OSM PBF ring endpoint sort");
        // entries is free after the sort and holds the run heads.
        chain<<<grid(d.nr),lanes,0,stream.get()>>>(d,ends.data(),sorted.data(),sorted_entries.data(),entries.data(),sizes.data());require_cuda(cudaGetLastError(),"OSM PBF ring chain launch");
      }
      auto ringcoords=offsets(sizes,starts,stream,resource);
      auto extent=data.refs.size()+nm;auto limit=extent>UINT64_MAX/kAssemblyWork?UINT64_MAX:kAssemblyWork*extent;
      if(ringcoords>limit||ringcoords>UINT64_MAX-total)throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"OSM PBF relation assembly work");
      data.coords.resize(total+ringcoords,stream);d=view(data);
      budget.resize(2,stream);require_cuda(cudaMemsetAsync(budget.data(),0,2*sizeof(unsigned long long),stream.get()),"OSM PBF nesting budget clear");
      emit_rings<<<grid(d.nr),lanes,0,stream.get()>>>(d,starts.data(),total);require_cuda(cudaGetLastError(),"OSM PBF ring coordinates launch");
      nesting<<<grid(d.nr),lanes,0,stream.get()>>>(d,budget.data(),limit-ringcoords);require_cuda(cudaGetLastError(),"OSM PBF ring nesting launch");
      suppress<<<grid(d.nr),lanes,0,stream.get()>>>(d);require_cuda(cudaGetLastError(),"OSM PBF outer suppression launch");
    }
  }
  auto n=layer==Layer::points?d.nn:layer==Layer::lines?d.nw:layer==Layer::multipolygons?d.nr+d.nw:d.nr;
  rmm::device_uvector<Feature> input(n,stream,resource);data.features.resize(n,stream);
  if(n){candidates<<<grid(n),lanes,0,stream.get()>>>(d,layer,input.data(),n);require_cuda(cudaGetLastError(),"OSM PBF feature mapping launch");}
  if(n){auto end=thrust::copy_if(policy,input.begin(),input.end(),data.features.begin(),Keep{d,layer});data.rows=end-data.features.begin();}
  else data.rows=0;
  unsigned long long exceeded{};
  if(budget.size())require_cuda(cudaMemcpyAsync(&exceeded,budget.data()+1,sizeof(exceeded),cudaMemcpyDeviceToHost,stream.get()),"OSM PBF nesting budget read");
  require_cuda(cudaStreamSynchronize(stream.get()),"OSM PBF assembly completion");
  if(exceeded)throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"OSM PBF relation assembly work");
}
}
