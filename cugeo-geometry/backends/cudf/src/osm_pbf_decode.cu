// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "osm_pbf_device.cuh"
#include "osm_pbf_launch.hpp"
#include "osm_pbf_inflate.cuh"
#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <algorithm>
#include <vector>
namespace cugeo::geometry::cudf::detail::osm_pbf {
namespace {
constexpr unsigned lanes=128;
__global__ void inflate(std::uint8_t const* input, Blob const* blobs, u64 n, std::uint8_t* output, unsigned* error) {
  for (u64 i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=u64(gridDim.x)*blockDim.x) {
    auto b=blobs[i]; auto src=input+b.input; auto dest=output+b.output;
    if (!b.compressed) { for(u64 j=0;j<b.output_size;++j) dest[j]=src[j]; }
    else if (b.input_size>=2 && src[0]==31 && src[1]==139) fail(error,2);
    else if (cugeo::geometry::cudf::osm_pbf::inflate_zlib(src,b.input_size,dest,b.output_size)!=cugeo::geometry::cudf::osm_pbf::InflateStatus::success) fail(error);
  }
}
__device__ bool utf8(Span text) {
  u64 i{};
  while(i<text.size) {
    auto c=text.data[i++]; if(!c) return false; if(c<128) continue;
    unsigned n{}, v{}, minimum{};
    if((c&224)==192) { n=1;v=c&31;minimum=128; }
    else if((c&240)==224) { n=2;v=c&15;minimum=2048; }
    else if((c&248)==240) { n=3;v=c&7;minimum=65536; }
    else return false;
    if(n>text.size-i)return false;
    while(n--) { auto b=text.data[i++];if((b&192)!=128)return false;v=(v<<6)|(b&63); }
    if(v<minimum || v>0x10ffff || (v>=0xd800&&v<=0xdfff))return false;
  }
  return true;
}
__device__ u64 count(Span s,unsigned field,bool& good,unsigned wrapper=0) {
  Packed p{s,field,wrapper};u64 n{}, v;while(p.next(v))++n;good &= p.valid();return n;
}
__device__ void count_entity(Block& b,Span s,unsigned kind,bool& good) {
  auto keys=count(s,2,good), vals=count(s,3,good);good &= keys==vals;b.count.tags+=keys;
  if(kind==1)++b.count.nodes;
  if(kind==3) { ++b.count.ways;b.count.refs+=count(s,8,good); }
  if(kind==4) {
    ++b.count.relations;auto n=count(s,9,good);b.count.members+=n;
    good &= count(s,8,good)==n && count(s,10,good)==n;
  }
}
__device__ void dense_count(Block& b,Span s,bool& good) {
  auto n=count(s,1,good,2);b.count.nodes+=n;
  good &= count(s,8,good,2)==n && count(s,9,good,2)==n;
  Packed p{s,10,2};u64 k,v,delimiters{};bool present{};
  while(p.next(k)) { present=true;if(!k){++delimiters;continue;} if(!p.next(v)){good=false;break;} ++b.count.tags; }
  good &= p.valid() && (!present || delimiters==n);
}
__global__ void survey(Block* blocks,u64 n,unsigned* error) {
  for(u64 i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=u64(gridDim.x)*blockDim.x) {
    auto& b=blocks[i];Cursor c{b.bytes};Field f;bool good=true,strings=false;
    while(c.next(f)) {
      if(f.number==1) {
        if(f.wire!=2)continue;strings=true;Cursor t{f.bytes};Field v;
        while(t.next(v))if(v.number==1&&v.wire==2)++b.count.strings;
        good &= t.valid;
      } else if(f.number==2) {
        if(f.wire!=2)continue;Cursor g{f.bytes};Field e;bool dense=false;
        while(g.next(e))if(e.number>=1&&e.number<=5) {
          if(e.wire!=2)continue;
          if(e.number==2)dense=true;
          else if(e.number!=5)count_entity(b,e.bytes,e.number,good);
          else { /* Changesets carry no snapshot geometry. */ }
        }
        if(dense)dense_count(b,f.bytes,good);
        good &= g.valid;
      } else if(f.number==17 || f.number==19 || f.number==20) {
        if(f.wire!=0)continue;
        if(f.number==17)b.granularity=static_cast<i64>(f.value);
        if(f.number==19)b.lat_offset=static_cast<i64>(f.value);
        if(f.number==20)b.lon_offset=static_cast<i64>(f.value);
      }
    }
    if(!c.valid || !good || !strings || !b.count.strings || b.granularity<=0 || b.granularity>INT32_MAX)fail(error);
  }
}
struct Writer {
  Block b; View d; Span* strings; Counts at; unsigned* error;bool good{true};
  __device__ Span string(u64 id) {
    if(id>=b.count.strings){good=false;return {};}
    auto s=strings[b.first.strings+id];if(!utf8(s))good=false;return s;
  }
  __device__ Tag pair(u64 k,u64 v){return {string(k),string(v)};}
  __device__ void tags(Entity& e,Span s) {
    e.tags=at.tags;Packed keys{s,2},values{s,3};u64 k,v;
    while(keys.next(k)) { if(!values.next(v)){good=false;break;}const_cast<Tag*>(d.tags)[at.tags++]=pair(k,v); }
    if(values.next(v))good=false;
    good &= keys.valid()&&values.valid();e.tag_count=at.tags-e.tags;
  }
  __device__ Coord coord(i64 lon,i64 lat) {
    auto x=__dmul_rn(__dadd_rn(double(b.lon_offset),__dmul_rn(double(b.granularity),double(lon))),1e-9);
    auto y=__dmul_rn(__dadd_rn(double(b.lat_offset),__dmul_rn(double(b.granularity),double(lat))),1e-9);
    return {x,y};
  }
  __device__ void ordinary(Span s,unsigned kind) {
    Entity e{};Cursor c{s};Field f;bool id=false,lat=false,lon=false;i64 la{},lo{};
    while(c.next(f)) {
      if(f.number==1&&f.wire==0){e.id=kind==1?zigzag(f.value):static_cast<i64>(f.value);id=true;}
      if(kind==1&&f.wire==0&&(f.number==8||f.number==9)) {
        if(f.number==8){la=zigzag(f.value);lat=true;}else{lo=zigzag(f.value);lon=true;}
      }
    }
    good &= c.valid&&id;tags(e,s);
    if(kind==1) {
      good &= lat&&lon;auto xy=coord(lo,la);e.x=xy.x;e.y=xy.y;d.nodes[at.nodes++]=e;
    } else if(kind==3) {
      e.refs=at.refs;Packed p{s,8};u64 value;i64 absolute{};
      while(p.next(value)){good &= add_delta(absolute,zigzag(value));const_cast<i64*>(d.refs)[at.refs++]=absolute;}
      good &= p.valid();e.ref_count=at.refs-e.refs;d.ways[at.ways++]=e;
    } else {
      e.refs=at.members;Packed ids{s,9},roles{s,8},types{s,10};u64 idvalue,role,type;i64 absolute{};
      while(ids.next(idvalue)) {
        if(!roles.next(role)||!types.next(type)){good=false;break;}
        good &= add_delta(absolute,zigzag(idvalue));auto roletext=string(role);
        if(type>2)good=false;
        Member m{};m.id=absolute;m.type=type;m.role=equal(roletext,"outer")?1:equal(roletext,"inner")?2:equal(roletext,"subarea")?3:0;
        d.members[at.members++]=m;
      }
      if(roles.next(role)||types.next(type))good=false;
      good &= ids.valid()&&roles.valid()&&types.valid();e.ref_count=at.members-e.refs;d.relations[at.relations++]=e;
    }
  }
  __device__ void dense(Span s) {
    Packed ids{s,1,2},lats{s,8,2},lons{s,9,2},tags{s,10,2};u64 iv,lv,ov,k{},v{};i64 id{},lat{},lon{};
    bool has_tags=tags.next(k);
    while(ids.next(iv)) {
      if(!lats.next(lv)||!lons.next(ov)){good=false;break;}
      good &= add_delta(id,zigzag(iv)) && add_delta(lat,zigzag(lv)) && add_delta(lon,zigzag(ov));
      Entity e{};e.id=id;auto xy=coord(lon,lat);e.x=xy.x;e.y=xy.y;e.tags=at.tags;
      if(has_tags) {
        while(k) {
          if(!tags.next(v)){good=false;break;}const_cast<Tag*>(d.tags)[at.tags++]=pair(k,v);
          if(!tags.next(k)){good=false;break;}
        }
        has_tags=tags.next(k);
      }
      e.tag_count=at.tags-e.tags;d.nodes[at.nodes++]=e;
    }
    if(lats.next(lv)||lons.next(ov)||has_tags)good=false;
    good &= ids.valid()&&lats.valid()&&lons.valid()&&tags.valid();
  }
};
__global__ void records(Block const* blocks,u64 n,View data,Span* strings,unsigned* error) {
  for(u64 i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=u64(gridDim.x)*blockDim.x) {
    Writer w{blocks[i],data,strings,blocks[i].first,error};Cursor c{w.b.bytes};Field f;u64 si=w.b.first.strings;
    while(c.next(f))if(f.number==1&&f.wire==2){Cursor t{f.bytes};Field v;while(t.next(v))if(v.number==1&&v.wire==2)strings[si++]=v.bytes;}
    if(!equal(strings[w.b.first.strings],""))w.good=false;
    c=Cursor(w.b.bytes);
    while(c.next(f))if(f.number==2&&f.wire==2) {
      Cursor g{f.bytes};Field e;bool dense=false;
      while(g.next(e))if(e.wire==2){if(e.number==2)dense=true;else if(e.number==1||e.number==3||e.number==4)w.ordinary(e.bytes,e.number);}
      if(dense)w.dense(f.bytes);
    }
    if(!w.good)fail(error);
  }
}
void check(rmm::device_uvector<unsigned>& error,::cuda::stream_ref stream) {
  unsigned value{};require_cuda(cudaMemcpyAsync(&value,error.data(),sizeof(value),cudaMemcpyDeviceToHost,stream.get()),"OSM PBF status read");
  require_cuda(cudaStreamSynchronize(stream.get()),"OSM PBF decode completion");
  if(value)throw StatusError(value==2?CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE:CUGEO_GEOMETRY_CUDF_IO_ERROR,value==2?"OSM PBF gzip-wrapped zlib_data is an optional codec":"malformed OSM PBF payload");
}
void accumulate(Counts& a,Counts b) {
  auto add=[](u64& x,u64 y){if(y>UINT64_MAX-x)throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"OSM PBF decoded extent");x+=y;};
  add(a.nodes,b.nodes);add(a.ways,b.ways);add(a.relations,b.relations);add(a.tags,b.tags);add(a.refs,b.refs);add(a.members,b.members);add(a.strings,b.strings);
}
}
void decode(Data& out,rmm::device_buffer const& staged,Catalog const& cat,::cuda::stream_ref stream,rmm::device_async_resource_ref resource) {
  rmm::device_uvector<unsigned> error(1,stream,resource);require_cuda(cudaMemsetAsync(error.data(),0,sizeof(unsigned),stream.get()),"OSM PBF status clear");
  rmm::device_buffer blobs(cat.blobs.data(),cat.blobs.size()*sizeof(Blob),stream,resource);
  out.payload=rmm::device_buffer(cat.expanded_bytes,stream,resource);
  inflate<<<grid(cat.blobs.size()),lanes,0,stream.get()>>>(static_cast<std::uint8_t const*>(staged.data()),static_cast<Blob const*>(blobs.data()),cat.blobs.size(),static_cast<std::uint8_t*>(out.payload.data()),error.data());
  require_cuda(cudaGetLastError(),"OSM PBF Blob decode launch");check(error,stream);
  std::vector<Block> blocks;
  for(auto const& b:cat.blobs) {
    if(b.header) {
      std::vector<std::uint8_t> h(b.output_size);
      require_cuda(cudaMemcpyAsync(h.data(),static_cast<std::uint8_t const*>(out.payload.data())+b.output,b.output_size,cudaMemcpyDeviceToHost,stream.get()),"OSM PBF header read");
      require_cuda(cudaStreamSynchronize(stream.get()),"OSM PBF header completion");header({h.data(),h.size()});
    } else blocks.push_back({{static_cast<std::uint8_t const*>(out.payload.data())+b.output,b.output_size}});
  }
  out.blocks.resize(blocks.size(),stream);
  if(blocks.empty())return;
  require_cuda(cudaMemcpyAsync(out.blocks.data(),blocks.data(),blocks.size()*sizeof(Block),cudaMemcpyHostToDevice,stream.get()),"OSM PBF block metadata upload");
  survey<<<grid(blocks.size()),lanes,0,stream.get()>>>(out.blocks.data(),blocks.size(),error.data());
  require_cuda(cudaGetLastError(),"OSM PBF survey launch");
  require_cuda(cudaMemcpyAsync(blocks.data(),out.blocks.data(),blocks.size()*sizeof(Block),cudaMemcpyDeviceToHost,stream.get()),"OSM PBF counts read");check(error,stream);
  Counts total;
  for(auto& b:blocks){b.first=total;accumulate(total,b.count);}
  out.nodes.resize(total.nodes,stream);out.ways.resize(total.ways,stream);out.relations.resize(total.relations,stream);
  out.tags.resize(total.tags,stream);out.refs.resize(total.refs,stream);out.members.resize(total.members,stream);out.strings.resize(total.strings,stream);
  require_cuda(cudaMemcpyAsync(out.blocks.data(),blocks.data(),blocks.size()*sizeof(Block),cudaMemcpyHostToDevice,stream.get()),"OSM PBF block extents upload");
  records<<<grid(blocks.size()),lanes,0,stream.get()>>>(out.blocks.data(),blocks.size(),view(out),out.strings.data(),error.data());
  require_cuda(cudaGetLastError(),"OSM PBF records launch");check(error,stream);
}
}
