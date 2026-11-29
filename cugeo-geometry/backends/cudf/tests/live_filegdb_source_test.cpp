// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/host_io.hpp"
#include "support/decode_rejections.hpp"
#include "support/source_rows.hpp"
#include "support/native_test_context.hpp"
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cuda_runtime_api.h>
#include <cassert>
#include <atomic>
#include <filesystem>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using cugeo::geometry::cudf::test::download;
struct IoCacheCleanup {
  ~IoCacheCleanup() {
    std::uint64_t released{};auto diag=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(cugeo_geometry_cudf_io_pinned_cache_trim(0,&released,&diag)==CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
};
struct AllocatorState { std::atomic<bool> refuse{};std::atomic<std::uint64_t> refusals{},live{};std::uint64_t largest{~std::uint64_t{0}}; };
cugeo_geometry_cudf_status allocate(void* opaque,std::uint64_t n,std::uint64_t,std::uintptr_t stream,void** out) {
  auto& state=*static_cast<AllocatorState*>(opaque);*out=nullptr;
  if(state.refuse || n>state.largest) { ++state.refusals;return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED; }
  if(cudaMallocAsync(out,n,reinterpret_cast<cudaStream_t>(stream))!=cudaSuccess)return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  state.live+=n;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
void deallocate(void* opaque,void* p,std::uint64_t n,std::uint64_t,std::uintptr_t stream) {
  auto& state=*static_cast<AllocatorState*>(opaque);
  assert(cudaFreeAsync(p,reinterpret_cast<cudaStream_t>(stream))==cudaSuccess);state.live-=n;
}
std::uint64_t used(cugeo_geometry_cudf_context* context) {
  auto info=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);auto diag=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(cugeo_geometry_cudf_context_get_device_memory(context,&info,&diag)==CUGEO_GEOMETRY_CUDF_SUCCESS);return info.used_bytes;
}

using namespace cugeo::geometry::cudf::test::source_rows;

}
int main(int argc,char** argv) try {
  if(argc<6) throw std::runtime_error("directory layer first count geometry [fields]");
  std::string mode=argv[5];
  AllocatorState allocator_state;
  auto allocator=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);allocator.kind=CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
  allocator.user_data=&allocator_state;allocator.allocate=allocate;allocator.deallocate=deallocate;
  cugeo::geometry::cudf::test::NativeContextResources resources;
  if(mode=="compact-budget")resources.input_device_bytes=std::uint64_t{1}<<20;
  if(mode=="allocation" || mode=="unsupported-allocation" || mode=="no-data-allocation" || mode=="compact-no-overread" || mode.starts_with("compact-allocation:"))resources.device_allocator=&allocator;
  IoCacheCleanup cleanup;
  cugeo::geometry::cudf::test::NativeContext context{resources};
  auto baseline=used(context.value);
  auto desc=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_filegdb_source_desc);
  std::string path=argv[1],layer=argv[2];desc.path=bytes(path);desc.layer=bytes(layer);
  auto diag=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  cugeo_geometry_cudf_filegdb_source* source{};
  auto status=cugeo_geometry_cudf_filegdb_source_open(context.value,&desc,&source,&diag);
  if(status) { assert(!source);std::cout << "STATUS " << status << '\n';return 0; }
  auto info=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_filegdb_source_info);
  check(cugeo_geometry_cudf_filegdb_source_get_info(source,&info,&diag),diag);
  if(mode=="metadata") {
    for(std::uint64_t i=0;i<info.column_count;++i) {
      auto column=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
      check(cugeo_geometry_cudf_filegdb_source_get_column_info(source,i,&column,&diag),diag);
      std::cout<<"M "<<i<<' '<<column.logical_type<<' '<<column.is_geometry<<' '<<column.geometry_srid<<'\n';
    }
  }
  cugeo_geometry_cudf_filegdb_source* second{};
  check(cugeo_geometry_cudf_filegdb_source_open(context.value,&desc,&second,&diag),diag);
  auto other=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_filegdb_source_info);
  check(cugeo_geometry_cudf_filegdb_source_get_info(second,&other,&diag),diag);
  assert(info.cache_identity.hi!=other.cache_identity.hi || info.cache_identity.lo!=other.cache_identity.lo);
  cugeo_geometry_cudf_filegdb_source_release(second);
  std::vector<std::string> names;for(int i=6;i<argc;++i)names.emplace_back(argv[i]);
  std::vector<cugeo_geometry_cudf_bytes> fields;for(auto const& name:names)fields.push_back(bytes(name));
  auto projection=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);projection.columns=fields.empty()?nullptr:fields.data();projection.column_count=fields.size();
  auto selection=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_filegdb_selection);
  selection.first_row=std::stoull(argv[3]);selection.row_count=std::stoull(argv[4]);
  bool admit=mode=="admit"||mode.starts_with("admit-replace:");
  bool geometry=mode=="1"||admit;
  if(mode.starts_with("replace:")||mode.starts_with("admit-replace:")) {
    auto component=std::filesystem::path(path)/mode.substr(mode.find(':')+1);
    auto held=component;held+=".held";
    std::filesystem::rename(component,held);
    std::filesystem::copy_file(held,component);
  }
  if(mode=="compact-no-overread")allocator_state.largest=std::uint64_t{1}<<20;
  if(mode.starts_with("compact-allocation:"))allocator_state.largest=std::stoull(mode.substr(19));
  allocator_state.refuse=mode=="allocation" || mode=="unsupported-allocation" || mode=="no-data-allocation";
  cugeo_geometry_cuda_geometry_identity identity{};identity.hi=83;identity.lo=71;identity.srid=info.wkid;
  auto geometry_info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  void* decoded{};cugeo_geometry_cudf_table* table{};
  auto rejections=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  status=cugeo_geometry_cudf_filegdb_source_read(source,&projection,&selection,geometry?CUGEO_GEOMETRY_CUDA_ANY:0,geometry?&identity:nullptr,
      admit?CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED:0,admit?&rejections:nullptr,&table,geometry?&decoded:nullptr,geometry?&geometry_info:nullptr,&diag);
  cugeo_geometry_cudf_filegdb_source_release(source);
  if(status) {
    assert(cugeo::geometry::cudf::test::no_rejections(rejections));
    if(mode=="allocation") { assert(status==CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED && allocator_state.refusals!=0); }
    if(mode=="unsupported-allocation") { assert(status==CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && allocator_state.refusals==0); }
    assert(used(context.value)==baseline);
    std::cerr<<diag.message<<"\n";assert(!table&&!decoded);std::cout << "STATUS " << status << '\n';return 0; }
  if(admit) {
    std::vector<std::uint8_t> rejected(selection.row_count);
    if(rejections.rejected_rows){assert(rejections.status==CUGEO_GEOMETRY_CUDF_IO_ERROR);rejected=cugeo::geometry::cudf::test::take_rejection_mask(rejections);}
    else assert(cugeo::geometry::cudf::test::no_rejections(rejections));
    for(std::size_t row=0;row<rejected.size();++row)std::cout<<"R "<<row<<' '<<(rejected[row]!=0)<<'\n';
  }
  if(mode.starts_with("compact-allocation:"))assert(allocator_state.refusals!=0);
  if(mode=="compact-no-overread")assert(allocator_state.refusals==0);
  auto table_info=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  check(cugeo_geometry_cudf_table_get_info(table,&table_info,&diag),diag);
  assert(table_info.row_count==selection.row_count && table_info.column_count==fields.size());
  for(std::size_t i=0;i<fields.size();++i)cells(table,i);
  cugeo_geometry_cudf_table_release(table);
  if(geometry) {
    assert(decoded && geometry_info.rows==selection.row_count);
    if(selection.row_count==0) { cugeo_geometry_cudf_spatial_geometry_release(decoded);assert(used(context.value)==baseline); std::cout<<"PASS\n";return 0; }
    cugeo_geometry_cuda_context* spatial{};check(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(context.value,&spatial,&diag),diag);
    auto output=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);output.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;output.row_count=selection.row_count;
    ArrowSchema schema{};ArrowDeviceArray array{};auto sd=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    auto result=cugeo_geometry_cuda_geometry_export_arrow_device(spatial,static_cast<cugeo_geometry_cuda_geometry*>(decoded),&output,&schema,&array,nullptr,nullptr,&sd);
    if(result)throw std::runtime_error(sd.message);
    cugeo_geometry_cudf_spatial_geometry_release(decoded);
    auto offsets=download<std::int64_t>(array.array.buffers[1],array.array.length+1);
    auto data=download(array.array.buffers[2],offsets.back());
    std::vector<std::uint8_t> mask;if(array.array.buffers[0])mask=download(array.array.buffers[0],(array.array.length+7)/8);
    for(std::int64_t row=0;row<array.array.length;++row) std::cout << "G " << row << ' ' << (valid(mask,row)?hex(data.data()+offsets[row],offsets[row+1]-offsets[row]):"-") << '\n';
    array.array.release(&array.array);schema.release(&schema);
  }
  assert(used(context.value)==baseline);
  std::cout << "PASS\n";
} catch(std::exception const& e) { std::cerr<<e.what()<<'\n';return 1; }
