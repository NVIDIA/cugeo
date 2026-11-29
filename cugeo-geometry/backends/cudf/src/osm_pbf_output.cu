// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "osm_pbf_device.cuh"
#include "osm_pbf_launch.hpp"
#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "text_offsets.hpp"
#include <cub/device/device_reduce.cuh>
#include <cudf/null_mask.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scan.h>
#include <algorithm>
namespace cugeo::geometry::cudf::detail::osm_pbf {
namespace {
constexpr unsigned lanes=128;
__device__ bool promoted(Layer layer,Span key) {
  auto first=layer==Layer::multipolygons?2:1;
  for(unsigned i=first;i+1<field_count(layer);++i){if(layer==Layer::lines&&i==8)continue;if(equal(key,field_name(layer,i)))return true;}
  return false;
}
struct TextWriter {
  std::uint8_t* output;u64 size{};
  __device__ void byte(std::uint8_t c){if(output)output[size]=c;++size;}
  __device__ void bytes(Span s){for(u64 i=0;i<s.size;++i)byte(s.data[i]);}
  __device__ void decimal(i64 id) {
    std::uint8_t digits[20];unsigned n{};u64 value=id<0?0u-u64(id):u64(id);
    do{digits[n++]=static_cast<std::uint8_t>('0'+value%10);value/=10;}while(value);
    if(id<0)byte('-');while(n)byte(digits[--n]);
  }
  __device__ void quote(Span s) {byte('"');for(u64 i=0;i<s.size;++i){if(s.data[i]=='"'||s.data[i]=='\\')byte('\\');byte(s.data[i]);}byte('"');}
};
__device__ i64 text(View d,Layer layer,Feature f,unsigned field,std::uint8_t* output) {
  auto const& e=entity(d,f);TextWriter writer{output};
  if(field==0||(layer==Layer::multipolygons&&field==1)) {
    if(layer==Layer::multipolygons&&((field==0&&f.kind==1)||(field==1&&f.kind==2)))return -1;
    writer.decimal(e.id);return writer.size;
  }
  auto const& attributes=f.kind==2&&e.inherited>=0&&!(layer==Layer::multipolygons&&field==3)?d.ways[e.inherited]:e;
  if(field+1==field_count(layer)) {
    bool any{};
    for(u64 j=0;j<attributes.tag_count;++j) {
      auto t=d.tags[attributes.tags+j];
      if(ignored(t.key)||promoted(layer,t.key)||
          ((layer==Layer::multipolygons||layer==Layer::multilinestrings||layer==Layer::other_relations)&&equal(t.key,"area")))continue;
      if(any)writer.byte(',');any=true;writer.quote(t.key);writer.byte('=');writer.byte('>');writer.quote(t.value);
    }
    return any?static_cast<i64>(writer.size):-1;
  }
  Span value{};
  for(u64 j=0;j<attributes.tag_count;++j)if(equal(d.tags[attributes.tags+j].key,field_name(layer,field)))value=d.tags[attributes.tags+j].value;
  if(!value.data)return -1;writer.bytes(value);return writer.size;
}
__device__ int integer(Span s) {
  u64 i{};while(i<s.size&&(s.data[i]==' '||(s.data[i]>=9&&s.data[i]<=13)))++i;
  bool neg=i<s.size&&s.data[i]=='-';if(i<s.size&&(s.data[i]=='-'||s.data[i]=='+'))++i;
  unsigned value{};while(i<s.size&&s.data[i]>='0'&&s.data[i]<='9')value=value*10+s.data[i++]-'0';
  return static_cast<int>(neg?0u-value:value);
}
__device__ bool truth(Span s){return equal(s,"yes")||equal(s,"true")||equal(s,"1");}
__device__ int z_order(View d,Entity const& e) {
  auto h=tag(d,e,"highway");unsigned rank{};
  if(equal(h,"minor")||equal(h,"road")||equal(h,"unclassified")||equal(h,"residential"))rank=3;
  if(equal(h,"tertiary_link")||equal(h,"tertiary"))rank=4;
  if(equal(h,"secondary_link")||equal(h,"secondary"))rank=6;
  if(equal(h,"primary_link")||equal(h,"primary"))rank=7;
  if(equal(h,"trunk_link")||equal(h,"trunk"))rank=8;
  if(equal(h,"motorway_link")||equal(h,"motorway"))rank=9;
  return static_cast<int>(rank+(truth(tag(d,e,"bridge"))?10u:0u)-(truth(tag(d,e,"tunnel"))?10u:0u)+(tag(d,e,"railway").data?5u:0u)+10u*static_cast<unsigned>(integer(tag(d,e,"layer"))));
}
__global__ void attributes(View d,Layer layer,u64 first,u64 n,unsigned field,i64* sizes,i64 const* offsets,std::uint8_t* chars,::cudf::bitmask_type* mask,int* numeric) {
  for(u64 row=blockIdx.x*blockDim.x+threadIdx.x;row<n;row+=u64(gridDim.x)*blockDim.x) {
    auto f=d.features[first+row];
    if(numeric){numeric[row]=z_order(d,entity(d,f));continue;}
    auto size=text(d,layer,f,field,chars?chars+offsets[row]:nullptr);
    if(sizes)sizes[row]=size<0?0:size;
    if(mask&&size>=0)atomicOr(mask+row/32,1u<<(row%32));
  }
}
struct BinaryWriter {
  std::uint8_t* output;u64 size{};bool valid{true};
  __device__ void byte(std::uint8_t value){if(output)output[size]=value;++size;}
  __device__ void uint32(u64 value){if(value>UINT32_MAX)valid=false;for(unsigned i=0;i<4;++i)byte(static_cast<std::uint8_t>(value>>(8*i)));}
  __device__ void coord(Coord c) {
    auto x=__double_as_longlong(c.x),y=__double_as_longlong(c.y);
    for(unsigned i=0;i<8;++i)byte(static_cast<std::uint8_t>(x>>(8*i)));
    for(unsigned i=0;i<8;++i)byte(static_cast<std::uint8_t>(y>>(8*i)));
  }
  __device__ void header(unsigned type){byte(1);uint32(type);}
  __device__ void coordinates(View d,u64 first,u64 count){uint32(count);for(u64 j=0;j<count;++j)coord(d.coords[first+j]);}
};
__device__ bool hole(View d,u64 index,u64 bound) {
  unsigned depth{};auto p=d.rings[index].parent;
  while(p>=0&&depth<bound){++depth;p=d.rings[p].parent;}return depth%2;
}
__device__ void geometry(View d,Layer layer,Feature f,BinaryWriter& out) {
  auto const& e=entity(d,f);
  if(f.kind==0){out.header(1);out.coord({e.x,e.y});return;}
  if(f.kind==1) {
    if(layer==Layer::lines){out.header(2);out.coordinates(d,e.coord_first,e.coord_count);}
    else{out.header(6);out.uint32(1);out.header(3);out.uint32(1);out.coordinates(d,e.coord_first,e.coord_count);}
    return;
  }
  if(layer==Layer::multilinestrings) {
    u64 count{};for(u64 i=e.refs;i<e.refs+e.ref_count;++i){auto m=d.members[i];if(m.way>=0&&d.ways[m.way].coord_count>=2)++count;}
    out.header(5);out.uint32(count);
    for(u64 i=e.refs;i<e.refs+e.ref_count;++i){auto m=d.members[i];if(m.way>=0&&d.ways[m.way].coord_count>=2){auto w=d.ways[m.way];out.header(2);out.coordinates(d,w.coord_first,w.coord_count);}}
  } else {
    u64 count{};for(u64 i=e.refs;i<e.refs+e.ref_count;++i)if(d.rings[i].count&&!hole(d,i,e.ref_count))++count;
    out.header(6);out.uint32(count);
    for(u64 i=e.refs;i<e.refs+e.ref_count;++i)if(d.rings[i].count&&!hole(d,i,e.ref_count)) {
      u64 rings=1;for(u64 j=e.refs;j<e.refs+e.ref_count;++j)if(d.rings[j].count&&d.rings[j].parent==static_cast<i64>(i))++rings;
      out.header(3);out.uint32(rings);out.coordinates(d,d.rings[i].first,d.rings[i].count);
      for(u64 j=e.refs;j<e.refs+e.ref_count;++j)if(d.rings[j].count&&d.rings[j].parent==static_cast<i64>(i))out.coordinates(d,d.rings[j].first,d.rings[j].count);
    }
  }
}
__global__ void geometries(View d,Layer layer,u64 first,u64 n,i64* sizes,i64 const* offsets,std::uint8_t* chars,unsigned* error) {
  for(u64 row=blockIdx.x*blockDim.x+threadIdx.x;row<n;row+=u64(gridDim.x)*blockDim.x) {
    BinaryWriter out{chars?chars+offsets[row]:nullptr};geometry(d,layer,d.features[first+row],out);
    if(!out.valid||out.size>INT64_MAX)fail(error);if(sizes)sizes[row]=out.size;
  }
}
struct Metadata { i64 extent{}; unsigned long long nulls{}; unsigned error{}; };
void prefix(rmm::device_uvector<i64>& sizes,rmm::device_uvector<i64>& offsets,i64* extent,
            ::cuda::stream_ref stream,rmm::device_async_resource_ref resource) {
  thrust::exclusive_scan(rmm::exec_policy_nosync(stream,resource),sizes.begin(),sizes.end(),offsets.begin(),i64{});
  require_cuda(cudaMemcpyAsync(extent,offsets.data()+offsets.size()-1,sizeof(i64),cudaMemcpyDeviceToDevice,stream.get()),"OSM PBF output extent collect");
}
struct NullWords {
  ::cudf::bitmask_type const* mask;u64 rows;
  __device__ unsigned long long operator()(u64 word)const {
    auto count=rows-word*32;if(count>32)count=32;
    auto bits=mask[word];if(count<32)bits&=(1u<<count)-1;
    return count-__popc(bits);
  }
};
struct TextColumn {
  unsigned field;std::size_t slot;rmm::device_uvector<i64> offsets;rmm::device_buffer mask;
  TextColumn(unsigned f,std::size_t i,u64 n,::cuda::stream_ref stream,rmm::device_async_resource_ref resource)
      :field(f),slot(i),offsets(n+1,stream,resource),
       mask(::cudf::create_null_mask(static_cast<::cudf::size_type>(n),::cudf::mask_state::ALL_NULL,stream,resource)){}
};
}
std::vector<std::unique_ptr<::cudf::column>> columns(Data& data,Layer layer,u64 first,u64 n,
    std::vector<unsigned> const& fields,::cuda::stream_ref stream,rmm::device_async_resource_ref resource) {
  std::vector<std::unique_ptr<::cudf::column>> output(fields.size());
  if(fields.empty())return output;
  if(n>INT32_MAX)throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"OSM PBF column rows");
  auto d=view(data);
  rmm::device_uvector<Metadata> metadata(0,stream,resource);
  rmm::device_uvector<i64> sizes(0,stream,resource);
  std::vector<TextColumn> text_columns;text_columns.reserve(fields.size());
  for(std::size_t i=0;i<fields.size();++i) {
    auto field=fields[i];
    if(layer==Layer::lines&&field==8) {
      rmm::device_buffer values(n*sizeof(int),stream,resource);
      if(n){attributes<<<grid(n),lanes,0,stream.get()>>>(d,layer,first,n,field,nullptr,nullptr,nullptr,nullptr,static_cast<int*>(values.data()));require_cuda(cudaGetLastError(),"OSM PBF z_order launch");}
      output[i]=std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::INT32},static_cast<::cudf::size_type>(n),std::move(values),rmm::device_buffer{},0);
      continue;
    }
    if(metadata.is_empty()) {
      metadata.resize(fields.size(),stream);sizes.resize(n+1,stream);
      require_cuda(cudaMemsetAsync(metadata.data(),0,metadata.size()*sizeof(Metadata),stream.get()),"OSM PBF column metadata clear");
    }
    text_columns.emplace_back(field,i,n,stream,resource);auto& column=text_columns.back();
    require_cuda(cudaMemsetAsync(sizes.data(),0,sizes.size()*sizeof(i64),stream.get()),"OSM PBF text lengths clear");
    if(n){attributes<<<grid(n),lanes,0,stream.get()>>>(d,layer,first,n,field,sizes.data(),nullptr,nullptr,static_cast<::cudf::bitmask_type*>(column.mask.data()),nullptr);require_cuda(cudaGetLastError(),"OSM PBF text lengths launch");}
    prefix(sizes,column.offsets,&metadata.data()[i].extent,stream,resource);
  }
  if(text_columns.empty())return output;
  rmm::device_buffer temporary;
  auto words=(n+31)/32;
  for(auto const& column:text_columns)if(words) {
    auto input=thrust::make_transform_iterator(thrust::make_counting_iterator<u64>(0),NullWords{static_cast<::cudf::bitmask_type const*>(column.mask.data()),n});
    auto* nulls=&metadata.data()[column.slot].nulls;
    if(temporary.is_empty()) {
      std::size_t bytes{};require_cuda(cub::DeviceReduce::Sum(nullptr,bytes,input,nulls,words,stream.get()),"OSM PBF null count workspace");
      temporary=rmm::device_buffer(bytes,stream,resource);
    }
    auto bytes=temporary.size();require_cuda(cub::DeviceReduce::Sum(temporary.data(),bytes,input,nulls,words,stream.get()),"OSM PBF null counts");
  }
  std::vector<Metadata> host(metadata.size());
  require_cuda(cudaMemcpyAsync(host.data(),metadata.data(),host.size()*sizeof(Metadata),cudaMemcpyDeviceToHost,stream.get()),"OSM PBF column metadata read");
  require_cuda(cudaStreamSynchronize(stream.get()),"OSM PBF column metadata completion");
  for(auto& column:text_columns) {
    auto const& info=host[column.slot];if(info.extent<0)throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"OSM PBF output byte extent");
    rmm::device_buffer chars(info.extent,stream,resource);
    if(n){attributes<<<grid(n),lanes,0,stream.get()>>>(d,layer,first,n,column.field,nullptr,column.offsets.data(),static_cast<std::uint8_t*>(chars.data()),nullptr,nullptr);require_cuda(cudaGetLastError(),"OSM PBF text write launch");}
    auto value=text_column(std::move(column.offsets),std::move(chars),stream,resource);
    value->set_null_mask(std::move(column.mask),static_cast<::cudf::size_type>(info.nulls));output[column.slot]=std::move(value);
  }
  return output;
}
Wkb wkb(Data& data,Layer layer,u64 first,u64 n,::cuda::stream_ref stream,rmm::device_async_resource_ref resource) {
  rmm::device_uvector<i64> sizes(n+1,stream,resource),offsets(n+1,stream,resource);rmm::device_uvector<Metadata> metadata(1,stream,resource);
  require_cuda(cudaMemsetAsync(metadata.data(),0,sizeof(Metadata),stream.get()),"OSM PBF geometry metadata clear");
  require_cuda(cudaMemsetAsync(sizes.data(),0,(n+1)*sizeof(i64),stream.get()),"OSM PBF geometry sizes clear");auto d=view(data);auto* error=&metadata.data()->error;
  if(n){geometries<<<grid(n),lanes,0,stream.get()>>>(d,layer,first,n,sizes.data(),nullptr,nullptr,error);require_cuda(cudaGetLastError(),"OSM PBF geometry sizes launch");}
  prefix(sizes,offsets,&metadata.data()->extent,stream,resource);
  Metadata host{};require_cuda(cudaMemcpyAsync(&host,metadata.data(),sizeof(host),cudaMemcpyDeviceToHost,stream.get()),"OSM PBF geometry metadata read");
  require_cuda(cudaStreamSynchronize(stream.get()),"OSM PBF geometry metadata completion");
  if(host.error||host.extent<0)throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"OSM PBF geometry WKB extent");
  rmm::device_buffer chars(host.extent,stream,resource);
  if(n){geometries<<<grid(n),lanes,0,stream.get()>>>(d,layer,first,n,nullptr,offsets.data(),static_cast<std::uint8_t*>(chars.data()),error);require_cuda(cudaGetLastError(),"OSM PBF geometry write launch");}
  return {offsets.release(),std::move(chars)};
}
}
