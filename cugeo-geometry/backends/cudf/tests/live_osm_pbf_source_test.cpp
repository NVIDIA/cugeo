// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "cugeo/geometry/cudf/api.h"
#include "support/host_io.hpp"
#include "support/decode_rejections.hpp"
#include "support/native_test_context.hpp"
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cuda_runtime_api.h>
#include <cassert>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>
namespace {
using cugeo::geometry::cudf::test::download;
struct IoCacheRetirement {
  ~IoCacheRetirement() {
    std::uint64_t released{};
    auto diagnostic=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(cugeo_geometry_cudf_io_pinned_cache_trim(0,&released,&diagnostic)==CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
};


// Refuses every request, or each request over cap bytes.
struct DeviceAllocator { bool refuse{}; std::uint64_t cap{UINT64_MAX}, failures{}; };
cugeo_geometry_cudf_status allocate(void* state,std::uint64_t n,std::uint64_t,std::uintptr_t stream,void** out) {
  auto& allocator=*static_cast<DeviceAllocator*>(state);*out=nullptr;
  if(allocator.refuse||n>allocator.cap){++allocator.failures;return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;}
  return cudaMallocAsync(out,n,reinterpret_cast<cudaStream_t>(stream))==cudaSuccess?CUGEO_GEOMETRY_CUDF_SUCCESS:CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
}
void deallocate(void*,void* p,std::uint64_t,std::uint64_t,std::uintptr_t stream) {
  assert(cudaFreeAsync(p,reinterpret_cast<cudaStream_t>(stream))==cudaSuccess);
}
cugeo_geometry_cudf_bytes bytes(std::string const& s){return {reinterpret_cast<std::uint8_t const*>(s.data()),s.size()};}
void check(cugeo_geometry_cudf_status status,cugeo_geometry_cudf_diagnostic const& d){if(status)throw std::runtime_error(std::to_string(status)+": "+d.message);}
std::string hex(void const* p,std::size_t n){auto b=static_cast<unsigned char const*>(p);std::string s;for(std::size_t i=0;i<n;++i){s+="0123456789abcdef"[b[i]>>4];s+="0123456789abcdef"[b[i]&15];}return s;}
bool valid(std::vector<std::uint8_t>const& mask,std::uint64_t row){return mask.empty()||((mask[row/8]>>(row%8))&1);}
std::uint64_t used(cugeo_geometry_cudf_context* c){auto i=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);auto d=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);check(cugeo_geometry_cudf_context_get_device_memory(c,&i,&d),d);return i.used_bytes;}
void cells(cugeo_geometry_cudf_table* table,std::uint64_t column,bool wide) {
  auto v=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);v.view_flags=CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
  auto d=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);check(cugeo_geometry_cudf_table_borrow_column_cuda(table,column,&v,&d),d);
  assert(v.cuda.producer_handle!=0);assert(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(v.cuda.producer_handle))==cudaSuccess);
  std::vector<std::uint8_t> mask;
  if(v.validity.encoding==CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0)mask=download(v.validity.data,v.validity.byte_length);else assert(v.validity.encoding==CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
  std::vector<std::uint8_t> data;std::vector<std::int64_t> offsets;
  if(v.logical_type==CUGEO_GEOMETRY_CUDF_TYPE_TEXT) {
    if(wide&&v.chars_bytes)assert(v.offset_width==8);
    auto raw=download(v.offsets,v.offsets_bytes);offsets.resize(v.row_count+1);
    for(std::size_t i=0;i<offsets.size();++i){if(v.offset_width==8)std::memcpy(&offsets[i],raw.data()+8*i,8);else{std::int32_t x;std::memcpy(&x,raw.data()+4*i,4);offsets[i]=x;}}
    data=download(v.chars,v.chars_bytes);
  } else {assert(v.logical_type==CUGEO_GEOMETRY_CUDF_TYPE_INT32);data=download(v.values,v.values_bytes);}
  for(std::uint64_t i=0;i<v.row_count;++i) {
    std::cout<<"V "<<column<<' '<<i<<' ';
    if(!valid(mask,v.validity.bit_offset+i))std::cout<<'-';
    else if(v.logical_type==CUGEO_GEOMETRY_CUDF_TYPE_TEXT)std::cout<<'x'<<hex(data.data()+offsets[i],offsets[i+1]-offsets[i]);
    else std::cout<<'x'<<hex(data.data()+i*4,4);
    std::cout<<'\n';
  }
}
void run_case(int argc,char** argv,cugeo::geometry::cudf::test::NativeContext& context,
             DeviceAllocator& device_allocator,bool wide) {
  std::string path=argv[1],layer=argv[2],mode=argv[3];
  auto baseline=used(context.value);
  device_allocator.refuse=mode=="allocation";
  auto d=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);auto desc=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_osm_pbf_source_desc);desc.path=bytes(path);desc.layer=bytes(layer);
  if(mode=="reserved")desc.reserved[0]=1;
  cugeo_geometry_cudf_osm_pbf_source* source=reinterpret_cast<cugeo_geometry_cudf_osm_pbf_source*>(1);
  auto status=cugeo_geometry_cudf_osm_pbf_source_open(context.value,&desc,&source,&d);
  if(status){assert(!source);assert(used(context.value)==baseline);if(mode=="allocation")assert(status==CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED&&device_allocator.failures!=0);std::cout<<"STATUS "<<status<<'\n';return;}
  cugeo_geometry_cudf_osm_pbf_source_retain(source);cugeo_geometry_cudf_osm_pbf_source_release(source);
  auto info=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_osm_pbf_source_info);check(cugeo_geometry_cudf_osm_pbf_source_get_info(source,&info,&d),d);
  assert(info.axes==CUGEO_GEOMETRY_CUDF_AXES_XY);assert(info.file_bytes!=0);
  std::cout<<"INFO_ROWS "<<info.row_count<<'\n';
  std::vector<std::string> names;
  for(std::uint64_t i=0;i<info.column_count;++i) {
    auto c=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);check(cugeo_geometry_cudf_osm_pbf_source_get_column_info(source,i,&c,&d),d);
    std::string name(reinterpret_cast<char const*>(c.name.data),c.name.size);
    std::cout<<"M "<<name<<' '<<c.logical_type<<' '<<c.is_geometry<<' '<<c.geometry_srid<<'\n';
    if(!c.is_geometry)names.push_back(name);else assert(c.geometry_srid==4326);
  }
  if(argc>6)names.assign(argv+6,argv+argc);
  if(mode=="none")names.clear();
  if(mode=="raw-geometry")names={"geometry"};
  if(mode=="absent")names={"absent"};
  if(mode=="duplicate")names={"osm_id","osm_id"};
  std::vector<cugeo_geometry_cudf_bytes> fields;for(auto const& n:names)fields.push_back(bytes(n));
  auto p=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);p.columns=fields.empty()?nullptr:fields.data();p.column_count=fields.size();
  auto range=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);range.first_row=argc>4?std::stoull(argv[4]):0;range.row_count=argc>5?std::stoull(argv[5]):info.row_count;
  if(mode=="bad-range")range.first_row=info.row_count+1;
  if(mode=="range-reserved")range.reserved[0]=1;
  if(mode=="projection-reserved")p.reserved[0]=1;
  bool admit=mode=="admit";
  bool wants=mode=="all"||mode=="collection"||mode=="srid"||admit;
  auto gi=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);cugeo_geometry_cuda_geometry_identity identity{};identity.hi=27;identity.lo=91;identity.srid=mode=="srid"?3857:4326;
  cugeo_geometry_cudf_table* table=reinterpret_cast<cugeo_geometry_cudf_table*>(1);void* geometry=reinterpret_cast<void*>(1);
  auto rejections=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  status=cugeo_geometry_cudf_osm_pbf_source_read(source,&p,&range,wants?CUGEO_GEOMETRY_CUDA_ANY:0,wants?&identity:nullptr,
      admit?CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED:0,admit?&rejections:nullptr,&table,wants?&geometry:nullptr,wants?&gi:nullptr,&d);
  cugeo_geometry_cudf_osm_pbf_source_release(source);
  if(status){assert(!table);if(wants)assert(!geometry);assert(cugeo::geometry::cudf::test::no_rejections(rejections));assert(used(context.value)==baseline);std::cout<<"STATUS "<<status<<'\n';return;}
  if(admit){
    std::vector<std::uint8_t> rejected(range.row_count);
    if(rejections.rejected_rows){assert(rejections.status==CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);rejected=cugeo::geometry::cudf::test::take_rejection_mask(rejections);}
    else assert(cugeo::geometry::cudf::test::no_rejections(rejections));
    for(std::size_t row=0;row<rejected.size();++row)std::cout<<"R "<<row<<' '<<(rejected[row]!=0)<<'\n';
  }
  auto ti=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);check(cugeo_geometry_cudf_table_get_info(table,&ti,&d),d);assert(ti.row_count==range.row_count&&ti.column_count==fields.size());
  std::cout<<"ROWS "<<ti.row_count<<'\n';for(std::uint64_t i=0;i<fields.size();++i)cells(table,i,wide);cugeo_geometry_cudf_table_release(table);
  if(wants) {
    assert(geometry&&gi.rows==range.row_count);
    if(!range.row_count){assert(gi.family_mask==info.family_mask);cugeo_geometry_cudf_spatial_geometry_release(geometry);assert(used(context.value)==baseline);std::cout<<"PASS\n";return;}
    cugeo_geometry_cuda_context* spatial{};check(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(context.value,&spatial,&d),d);
    auto exp=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);exp.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;exp.row_count=range.row_count;
    ArrowSchema schema{};ArrowDeviceArray array{};auto sd=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    auto code=cugeo_geometry_cuda_geometry_export_arrow_device(spatial,static_cast<cugeo_geometry_cuda_geometry*>(geometry),&exp,&schema,&array,nullptr,nullptr,&sd);
    if(code)throw std::runtime_error(sd.message);
    cugeo_geometry_cudf_spatial_geometry_release(geometry);
    auto offsets=download<std::int64_t>(array.array.buffers[1],array.array.length+1);auto data=download(array.array.buffers[2],offsets.back());
    std::vector<std::uint8_t> mask;if(array.array.buffers[0])mask=download(array.array.buffers[0],(array.array.length+7)/8);
    for(std::int64_t i=0;i<array.array.length;++i)std::cout<<"G "<<i<<' '<<(valid(mask,i)?hex(data.data()+offsets[i],offsets[i+1]-offsets[i]):"-")<<'\n';
    array.array.release(&array.array);schema.release(&schema);
  }
  assert(used(context.value)==baseline);std::cout<<"PASS\n";
}
void execute(cugeo::geometry::cudf::test::NativeContext& normal,int argc,char** argv,bool wide) {
  if(argc<4)throw std::runtime_error("file layer mode [first count] [projected fields]");
  std::string mode=argv[3];
  cugeo::geometry::cudf::test::NativeContextResources resources;
  DeviceAllocator device_allocator;
  auto allocator=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);allocator.kind=CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
  allocator.user_data=&device_allocator;allocator.allocate=allocate;allocator.deallocate=deallocate;
  if(mode=="resource")resources.input_device_bytes=1;
  if(mode=="allocation"||mode=="allocation-cap")resources.device_allocator=&allocator;
  if(mode=="allocation-cap")device_allocator.cap=std::uint64_t{64}<<20;
  std::optional<cugeo::geometry::cudf::test::NativeContext> limited;
  if(mode=="resource"||resources.device_allocator)limited.emplace(resources);
  run_case(argc,argv,limited?*limited:normal,device_allocator,wide);
}
}
int main(int argc,char** argv)try {
  IoCacheRetirement retire_cache;
  cugeo::geometry::cudf::test::NativeContext context;
  if(argc!=2||std::string(argv[1])!="--batch") {
    execute(context,argc,argv,false);
    return 0;
  }
  auto const* configured=std::getenv("LIBCUDF_LARGE_STRINGS_THRESHOLD");
  std::optional<std::string> threshold;
  if(configured)threshold=configured;
  int wide{},count{};std::uint64_t index{};
  while(std::cin>>wide) {
    if(!(std::cin>>count)||count<3||(wide!=0&&wide!=1))throw std::runtime_error("invalid batch header");
    std::vector<std::string> args(count+1);
    for(int i=1;i<=count;++i)
      if(!(std::cin>>std::quoted(args[i])))throw std::runtime_error("incomplete batch arguments");
    std::vector<char*> pointers;
    for(auto& arg:args)pointers.push_back(arg.data());
    if(wide)assert(::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD","1",1)==0);
    std::cout<<"BEGIN "<<++index<<std::endl;
    int code{};
    try{execute(context,count+1,pointers.data(),wide!=0);}
    catch(std::exception const& e){std::cerr<<e.what()<<'\n';code=1;}
    if(wide) {
      if(threshold)assert(::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD",threshold->c_str(),1)==0);
      else assert(::unsetenv("LIBCUDF_LARGE_STRINGS_THRESHOLD")==0);
    }
    std::cout<<"END "<<index<<' '<<code<<std::endl;
    if(code)return code;
  }
  if(!index||!std::cin.eof())throw std::runtime_error("invalid or empty batch");
  return 0;
} catch(std::exception const& e){std::cerr<<e.what()<<'\n';return 1;}
