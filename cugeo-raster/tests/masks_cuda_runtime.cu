// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/dataset.hpp>
#include <cugeo/raster/io.hpp>
#include <cugeo/raster/read.hpp>
#include <cugeo/raster/memory.hpp>
#include <cuda.h>
#include <cuda_runtime.h>
#include "../kernels/cuda/sample_conversion.cuh"
#include <limits>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

// On-demand public C/C++ mask execution; expected bytes come from the pinned
// GDAL fixture masks or a direct bit/boolean model of the supplied inputs.
#include "data/dataset_masks/native.h"

static void checked(cudaError_t status) { assert(status == cudaSuccess); }
struct Buffer {
  explicit Buffer(size_t bytes) : bytes(bytes) { checked(cudaMalloc(&data, bytes)); }
  ~Buffer() { checked(cudaFree(data)); }
  void *data = nullptr;
  size_t bytes;
};

static cugeo_raster_native_raster_v1 view(
    void *data, size_t bytes, size_t width, size_t height, size_t bands,
    size_t row, size_t pixel, size_t band) {
  cugeo_raster_native_raster_v1 result{};
  result.abi_size = sizeof(result);
  result.sample_type = CUGEO_RASTER_SAMPLE_UINT8;
  result.residency = CUGEO_RASTER_RESIDENCY_CUDA_DEVICE;
  result.data = data; result.extent_bytes = bytes;
  result.width = width; result.height = height; result.bands = bands;
  result.row_stride_bytes = row; result.pixel_stride_bytes = pixel;
  result.band_stride_bytes = band;
  return result;
}

static cugeo_raster_read_geometry_request geometry(size_t width, size_t height) {
  cugeo_raster_read_geometry_request result{};
  result.abi_size = sizeof(result);
  result.image_width = width; result.image_height = height;
  result.window[2] = static_cast<double>(width);
  result.window[3] = static_cast<double>(height);
  return result;
}

static void all_valid(uintptr_t stream, uintptr_t context) {
  auto dataset = cugeo::raster::dataset::open("tests/data/tiff_cuda_masks/all_valid.tif");
  auto request = geometry(4, 4);
  request.window[0] = 1; request.window[2] = 3;
  Buffer output(200);
  checked(cudaMemsetAsync(output.data, 93, output.bytes, reinterpret_cast<cudaStream_t>(stream)));
  auto destination = view(static_cast<uint8_t *>(output.data)+3,109,3,4,3,8,2,40);
  cugeo_raster_mask_cuda_options options{};
  options.abi_size=sizeof(options); options.context=context; options.stream=stream;
  options.memory_budget_bytes=1U<<20; options.retained_device_bytes=output.bytes;
  auto execution=dataset.read_masks_cuda(0,request,{2,1,2},destination,options);
  dataset.close();
  execution.wait();
  assert(execution.query());
  const auto receipt=execution.receipt();
  assert(receipt.operation==3 && receipt.output_bytes==36);
  assert(receipt.output_extent_bytes==109 && receipt.retained_device_bytes==200);
  assert(receipt.storage_read_bytes==0 && receipt.decoded_bytes==0);
  assert(receipt.host_to_device_bytes==0 && receipt.device_to_host_bytes==0);
  assert(receipt.kernel_launches!=0 && receipt.host_waits!=0 && receipt.device_complete==1);
  const auto waits=receipt.host_waits;
  execution.wait();
  assert(execution.receipt().host_waits==waits);
  execution.close();
  std::vector<uint8_t> actual(output.bytes);
  checked(cudaMemcpy(actual.data(),output.data,actual.size(),cudaMemcpyDeviceToHost));
  std::vector<uint8_t> expected(output.bytes,93);
  for(size_t b=0;b<3;++b) for(size_t r=0;r<4;++r) for(size_t c=0;c<3;++c)
    expected[3+b*40+r*8+c*2]=255;
  assert(actual==expected);

  for(const char *path : {"tests/data/dataset_masks/all_valid.tif", "tests/data/dataset_masks/nodata.tif", "tests/data/dataset_masks/internal_lzw.tif", "tests/data/dataset_masks/internal.tif"}) {
    auto source=cugeo::raster::dataset::open(path);
    checked(cudaMemsetAsync(output.data,93,output.bytes,reinterpret_cast<cudaStream_t>(stream)));
    cugeo_raster_error error{}; error.abi_size=sizeof(error);
    cugeo_raster_mask_cuda_execution *pending=nullptr;

    auto full=geometry(4,4);
    auto one=view(output.data,16,4,4,1,4,1,1);
    assert(cugeo_raster_dataset_read_masks_cuda(source.native_handle(),0,&full,CUGEO_RASTER_NEAREST,nullptr,0,1,nullptr,&one,&options,&pending,&error)==CUGEO_RASTER_UNSUPPORTED);
    assert(pending==nullptr);
    checked(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
    checked(cudaMemcpy(actual.data(),output.data,actual.size(),cudaMemcpyDeviceToHost));
    for(auto value:actual) assert(value==93);

  }
  auto source=cugeo::raster::dataset::open("tests/data/tiff_cuda_masks/all_valid.tif");
  options.memory_budget_bytes=199;
  cugeo_raster_error error{}; error.abi_size=sizeof(error);
  cugeo_raster_mask_cuda_execution *pending=nullptr;
  auto full=geometry(4,4);
  auto one=view(output.data,16,4,4,1,4,1,1);
  assert(cugeo_raster_dataset_read_masks_cuda(source.native_handle(),0,&full,CUGEO_RASTER_NEAREST,nullptr,0,1,nullptr,&one,&options,&pending,&error)==CUGEO_RASTER_RESOURCE_LIMIT);
  assert(pending==nullptr);
}

static void source_compute(uintptr_t stream, uintptr_t context) {
  auto dataset=cugeo::raster::dataset::open("tests/data/dataset_masks/nodata.tif");
  auto request=geometry(4,4); request.window[3]=1;
  auto plan=dataset.prepare_mask_plan(0,request,1U<<20);
  auto spec=plan.sample_spec(0).second;
  const uint8_t pixels[]={0,2,1,0,0,0,7,7};
  Buffer decoded(sizeof(pixels)), output(16);
  checked(cudaMemcpyAsync(decoded.data,pixels,sizeof(pixels),cudaMemcpyHostToDevice,reinterpret_cast<cudaStream_t>(stream)));
  checked(cudaMemsetAsync(output.data,93,output.bytes,reinterpret_cast<cudaStream_t>(stream)));
  auto input=view(decoded.data,decoded.bytes,4,1,2,8,2,1);
  auto destination=view(output.data,output.bytes,4,1,1,16,2,1);
  cugeo_raster_mask_cuda_options options{};
  options.abi_size=sizeof(options);options.context=context;options.stream=stream;
  options.retained_device_bytes=decoded.bytes+output.bytes;options.memory_budget_bytes=1U<<20;
  auto execution=cugeo::raster::mask_cuda_execution::sample(spec,&input,destination,options);
  std::memset(&spec,0,sizeof(spec)); dataset.close();
  assert(execution.receipt().retained_host_bytes==cugeo::raster::mask_cuda_execution::primitive_host_bytes());
  execution.wait(); execution.close();
  uint8_t actual[16]; checked(cudaMemcpy(actual,output.data,16,cudaMemcpyDeviceToHost));
  for(size_t i=0;i<4;++i) {assert(actual[i*2]==nodata_masks[i]);assert(actual[i*2+1]==93);}

  const uint8_t bands[]={0,128,0,0,255,0,0,3};
  checked(cudaMemcpyAsync(decoded.data,bands,sizeof(bands),cudaMemcpyHostToDevice,reinterpret_cast<cudaStream_t>(stream)));
  input=view(decoded.data,decoded.bytes,4,1,2,4,1,4);
  execution=cugeo::raster::mask_cuda_execution::any_valid(input,destination,options);
  execution.wait(); execution.close();
  checked(cudaMemcpy(actual,output.data,16,cudaMemcpyDeviceToHost));
  const uint8_t combined[]={255,255,0,255};
  for(size_t i=0;i<4;++i) assert(actual[i*2]==combined[i]);

  const uint8_t bits=0xa0;
  checked(cudaMemcpyAsync(decoded.data,&bits,1,cudaMemcpyHostToDevice,reinterpret_cast<cudaStream_t>(stream)));
  input=view(decoded.data,1,1,1,1,1,1,1);
  destination=view(output.data,output.bytes,3,1,1,16,2,1);
  execution=cugeo::raster::mask_cuda_execution::unpack(input,0,1,destination,options);
  execution.wait(); execution.close();
  checked(cudaMemcpy(actual,output.data,16,cudaMemcpyDeviceToHost));
  assert(actual[0]==255 && actual[2]==0 && actual[4]==255);
}

static void global_destination_origin(uintptr_t stream, uintptr_t context) {
  auto dataset=cugeo::raster::dataset::open("tests/data/dataset_masks/nodata.tif");
  auto plan=dataset.prepare_mask_plan(0,geometry(4,4),1U<<20);
  auto spec=plan.sample_spec(0).second;
  spec.source.kind=4;spec.source.storage_band=0;spec.source.has_nodata=0;
  spec.grid.width=32;spec.grid.height=1;spec.grid.scale[0]=1;spec.grid.scale[1]=1;
  spec.grid.source_window.x=0;spec.grid.source_window.y=0;
  spec.grid.source_window.width=32;spec.grid.source_window.height=1;
  spec.sampling.image_width=32;spec.sampling.image_height=1;
  spec.sampling.output_width=14;spec.sampling.output_height=1;
  spec.sampling.destination_origin[0]=9;spec.sampling.destination_origin[1]=0;
  spec.sampling.destination_to_source[0]=0;spec.sampling.destination_to_source[1]=32./31.;
  spec.sampling.physical_bounds[2]=32;spec.sampling.physical_bounds[3]=1;
  uint8_t values[32];for(size_t x=0;x<32;++x) values[x]=static_cast<uint8_t>(x*7+4);
  Buffer source(sizeof(values)), output(64);
  const auto selected=reinterpret_cast<cudaStream_t>(stream);
  checked(cudaMemcpyAsync(source.data,values,sizeof(values),cudaMemcpyHostToDevice,selected));
  checked(cudaMemsetAsync(output.data,93,output.bytes,selected));
  auto input=view(source.data,source.bytes,32,1,1,32,1,1);
  auto destination=view(static_cast<uint8_t *>(output.data)+3,59,14,1,1,64,2,1);
  cugeo_raster_mask_cuda_options options{};
  options.abi_size=sizeof(options);options.context=context;options.stream=stream;
  options.retained_device_bytes=source.bytes+output.bytes;
  options.memory_budget_bytes=options.retained_device_bytes+cugeo::raster::mask_cuda_execution::primitive_host_bytes();
  auto execution=cugeo::raster::mask_cuda_execution::sample(spec,&input,destination,options);
  execution.close();
  std::vector<uint8_t> actual(output.bytes), expected(output.bytes,93);
  checked(cudaMemcpy(actual.data(),output.data,actual.size(),cudaMemcpyDeviceToHost));
  for(size_t x=0;x<14;++x) expected[3+x*2]=values[32*(2*(9+x)+1)/62];
  assert(actual==expected && actual[3+6*2]==values[16]);
  spec.sampling.destination_origin[0]=std::numeric_limits<size_t>::max();
  cugeo_raster_mask_cuda_execution *pending=nullptr;
  cugeo_raster_error error{};error.abi_size=sizeof(error);
  assert(cugeo_raster_mask_cuda_sample(&spec,&input,&destination,&options,&pending,&error)==CUGEO_RASTER_INVALID_ARGUMENT);
  assert(pending==nullptr);
  checked(cudaMemcpy(actual.data(),output.data,actual.size(),cudaMemcpyDeviceToHost));
  assert(actual==expected);
}

static void shared_backing_primitives(uintptr_t stream, uintptr_t context) {
  Buffer backing(32);
  const auto selected=reinterpret_cast<cudaStream_t>(stream);
  auto dataset=cugeo::raster::dataset::open("tests/data/dataset_masks/nodata.tif");
  auto plan=dataset.prepare_mask_plan(0,geometry(4,4),1U<<20);
  auto spec=plan.sample_spec(0).second;
  spec.source.kind=4;spec.source.storage_band=0;spec.source.has_nodata=0;
  spec.grid.width=8;spec.grid.height=1;spec.grid.scale[0]=1;spec.grid.scale[1]=1;
  spec.grid.source_window.x=0;spec.grid.source_window.y=0;
  spec.grid.source_window.width=8;spec.grid.source_window.height=1;
  spec.sampling.image_width=8;spec.sampling.image_height=1;
  spec.sampling.output_width=8;spec.sampling.output_height=1;
  spec.sampling.physical_bounds[2]=8;spec.sampling.physical_bounds[3]=1;
  cugeo_raster_mask_cuda_options options{};
  options.abi_size=sizeof(options);options.context=context;options.stream=stream;
  options.retained_device_bytes=backing.bytes;
  const auto charge=cugeo::raster::mask_cuda_execution::primitive_host_bytes();
  for(unsigned operation=0;operation<4;++operation) {
    std::vector<uint8_t> original(backing.bytes,93), expected;
    for(size_t i=0;i<8;++i) original[i*2]=static_cast<uint8_t>(i*31);
    if(operation==2) for(size_t i=0;i<8;++i) original[i]=i%3==0?0:128;
    if(operation==3) original[0]=0xa5;
    expected=original;
    auto input=view(backing.data,15,8,1,1,16,2,1);
    auto destination=view(static_cast<uint8_t *>(backing.data)+1,15,8,1,1,16,2,1);
    if(operation==2) {
      input=view(backing.data,20,8,1,1,8,1,1);
      destination=view(static_cast<uint8_t *>(backing.data)+12,20,1,1,1,1,1,1);
      expected[12]=0;
      for(size_t i=0;i<8;++i) if(original[i]) expected[12]|=uint8_t(0x80u>>i);
    } else if(operation==3) {
      input=view(backing.data,15,1,1,1,1,1,1);
      for(size_t i=0;i<8;++i) expected[i*2+1]=(original[0]&(0x80u>>i))?255:0;
    } else for(size_t i=0;i<8;++i)
      expected[i*2+1]=operation==0?original[i*2]:(original[i*2]?255:0);
    for(bool short_budget : {true,false}) {
      checked(cudaMemcpyAsync(backing.data,original.data(),original.size(),cudaMemcpyHostToDevice,selected));
      options.memory_budget_bytes=backing.bytes+charge-size_t(short_budget);
      cugeo_raster_mask_cuda_execution *pending=nullptr;
      cugeo_raster_error error{};error.abi_size=sizeof(error);
      const auto code=operation==0?cugeo_raster_mask_cuda_sample(&spec,&input,&destination,&options,&pending,&error):
          operation==1?cugeo_raster_mask_cuda_any_valid(&input,&destination,&options,&pending,&error):
          operation==2?cugeo_raster_mask_cuda_pack(&input,&destination,&options,&pending,&error):
          cugeo_raster_mask_cuda_unpack(&input,0,1,&destination,&options,&pending,&error);
      assert(code==(short_budget?CUGEO_RASTER_RESOURCE_LIMIT:CUGEO_RASTER_SUCCESS));
      if(short_budget) assert(pending==nullptr);
      else {
        cugeo_raster_mask_cuda_receipt facts{};facts.abi_size=sizeof(facts);
        assert(cugeo_raster_mask_cuda_get_receipt(pending,&facts,&error)==0);
        assert(facts.retained_device_bytes==backing.bytes && facts.retained_host_bytes==charge);
        assert(cugeo_raster_mask_cuda_close(&pending,&error)==0);
      }
      checked(cudaStreamSynchronize(selected));
      std::vector<uint8_t> actual(backing.bytes);
      checked(cudaMemcpy(actual.data(),backing.data,actual.size(),cudaMemcpyDeviceToHost));
      assert(actual==(short_budget?original:expected));
    }
  }
}

static void leased_output(uintptr_t stream, uintptr_t context) {
  auto dataset=cugeo::raster::dataset::open("tests/data/tiff_cuda_masks/all_valid.tif");
  auto allocation=std::make_shared<Buffer>(16);
  std::weak_ptr<Buffer> retained=allocation;
  auto *pointer=allocation->data;
  auto destination=view(pointer,16,4,4,1,4,1,1);
  cugeo_raster_mask_cuda_options options{};
  options.abi_size=sizeof(options);options.context=context;options.stream=stream;
  options.memory_budget_bytes=1U<<20;options.retained_device_bytes=16;
  cugeo::raster::resource_lease lease;
  lease.retain(allocation);
  auto execution=dataset.read_masks_cuda(0,geometry(4,4),{1},destination,options,false,std::move(lease));
  allocation.reset();dataset.close();
  assert(!retained.expired());
  execution.wait();
  uint8_t actual[16];checked(cudaMemcpy(actual,pointer,16,cudaMemcpyDeviceToHost));
  assert(std::memcmp(actual,all_valid_masks,16)==0);
  auto completed_owner=retained.lock();
  assert(cuCtxSetCurrent(nullptr)==CUDA_SUCCESS);
  cugeo_raster_error error{};error.abi_size=sizeof(error);
  assert(cugeo_raster_mask_cuda_wait(execution.native_handle(),&error)==CUGEO_RASTER_CUDA_UNAVAILABLE);
  execution.close();
  CUcontext restored=nullptr;assert(cuCtxGetCurrent(&restored)==CUDA_SUCCESS && restored==nullptr);
  assert(cuCtxSetCurrent(reinterpret_cast<CUcontext>(context))==CUDA_SUCCESS);
  completed_owner.reset();
  assert(retained.expired());
}

__global__ void scalar_conversion(const double *input, uint8_t *u8, uint16_t *u16, float *f32) {
  const auto i=threadIdx.x;
  u8[i]=cugeo_raster_samples::convert<uint8_t>(input[i]);
  u16[i]=cugeo_raster_samples::convert<uint16_t>(input[i]);
  f32[i]=cugeo_raster_samples::convert<float>(input[i]);
}

static void conversion_boundaries(uintptr_t stream) {
  const double values[]={-INFINITY,NAN,-1,0,.5,1.5,2.5,254.5,255.5,65534.5,65535,65535.5,INFINITY};
  const uint8_t expected8[]={0,0,0,0,0,2,2,254,255,255,255,255,255};
  const uint16_t expected16[]={0,0,0,0,0,2,2,254,256,65534,65535,65535,65535};
  constexpr auto count=sizeof(values)/sizeof(values[0]);
  Buffer input(sizeof(values)), u8(sizeof(expected8)), u16(sizeof(expected16)), f32(count*sizeof(float));
  const auto selected=reinterpret_cast<cudaStream_t>(stream);
  checked(cudaMemcpyAsync(input.data,values,sizeof(values),cudaMemcpyHostToDevice,selected));
  scalar_conversion<<<1,count,0,selected>>>(static_cast<const double *>(input.data),static_cast<uint8_t *>(u8.data),
      static_cast<uint16_t *>(u16.data),static_cast<float *>(f32.data));
  checked(cudaGetLastError());checked(cudaStreamSynchronize(selected));
  uint8_t actual8[count];uint16_t actual16[count];float actual32[count];
  checked(cudaMemcpy(actual8,u8.data,sizeof(actual8),cudaMemcpyDeviceToHost));
  checked(cudaMemcpy(actual16,u16.data,sizeof(actual16),cudaMemcpyDeviceToHost));
  checked(cudaMemcpy(actual32,f32.data,sizeof(actual32),cudaMemcpyDeviceToHost));
  assert(std::memcmp(actual8,expected8,sizeof(expected8))==0);
  assert(std::memcmp(actual16,expected16,sizeof(expected16))==0);
  for(size_t i=0;i<count;++i) assert(std::isnan(values[i]) ? std::isnan(actual32[i]) : actual32[i]==static_cast<float>(values[i]));
}

static void finish_samples(uintptr_t stream, uintptr_t context) {
  const uint16_t pixels[]={7,0,3,4,0,7,6,9};
  const uint8_t masks[]={255,0,0,255,0,255,255,255,255,0,0,255};
  const uint16_t expected[]={0,19,19,9,17,0,3,4,0,19,19,9};
  Buffer source(sizeof(pixels)), validity(sizeof(masks)), output(sizeof(expected));
  const auto selected=reinterpret_cast<cudaStream_t>(stream);
  checked(cudaMemcpyAsync(source.data,pixels,sizeof(pixels),cudaMemcpyHostToDevice,selected));
  checked(cudaMemcpyAsync(validity.data,masks,sizeof(masks),cudaMemcpyHostToDevice,selected));
  auto raw=view(source.data,source.bytes,2,2,2,4,2,8);
  raw.sample_type=CUGEO_RASTER_SAMPLE_UINT16;
  auto mask=view(validity.data,validity.bytes,2,2,3,2,1,4);
  auto destination=view(output.data,output.bytes,2,2,3,4,2,8);
  destination.sample_type=CUGEO_RASTER_SAMPLE_UINT16;
  const uint32_t indexes[]={2,1,2};
  const double fills[]={17,19};
  cugeo_raster_mask_pixel_finish_spec spec{};
  spec.abi_size=sizeof(spec);spec.mode=1;spec.indexes=indexes;spec.index_count=3;
  spec.fills=fills;spec.fill_count=2;
  cugeo_raster_mask_cuda_options options{};
  options.abi_size=sizeof(options);options.context=context;options.stream=stream;
  options.retained_device_bytes=source.bytes+validity.bytes+output.bytes;
  options.memory_budget_bytes=1U<<20;
  const auto host_charge=cugeo::raster::mask_cuda_execution::finish_host_bytes(spec,raw,&mask,nullptr,destination,options);
  auto execution=cugeo::raster::mask_cuda_execution::finish_pixels(spec,raw,&mask,nullptr,destination,options);
  execution.wait();
  const auto receipt=execution.receipt();
  assert(receipt.operation==4 && receipt.output_bytes==sizeof(expected));
  assert(receipt.retained_host_bytes==host_charge);
  assert(receipt.host_to_device_bytes==0 && receipt.device_to_host_bytes==0);
  uint16_t actual[12];checked(cudaMemcpy(actual,output.data,sizeof(actual),cudaMemcpyDeviceToHost));
  assert(std::memcmp(actual,expected,sizeof(expected))==0);
  execution.close();
  checked(cudaMemsetAsync(output.data,93,output.bytes,selected));
  options.memory_budget_bytes=options.retained_device_bytes+host_charge-1;
  cugeo_raster_mask_cuda_execution *pending=nullptr;
  cugeo_raster_error error{};error.abi_size=sizeof(error);
  assert(cugeo_raster_mask_cuda_finish_pixels(&spec,&raw,&mask,nullptr,&destination,&options,&pending,&error)==CUGEO_RASTER_RESOURCE_LIMIT);
  assert(pending==nullptr);
  checked(cudaStreamSynchronize(selected));
  uint8_t untouched[sizeof(expected)];
  checked(cudaMemcpy(untouched,output.data,sizeof(untouched),cudaMemcpyDeviceToHost));
  for(auto value:untouched) assert(value==93);
  ++options.memory_budget_bytes;
  execution=cugeo::raster::mask_cuda_execution::finish_pixels(spec,raw,&mask,nullptr,destination,options);
  execution.wait();
  checked(cudaMemcpy(actual,output.data,sizeof(actual),cudaMemcpyDeviceToHost));
  assert(std::memcmp(actual,expected,sizeof(expected))==0);
  execution.close();

  const uint16_t initial_shared[]={7,93,0,93,3,93,4,93};
  const uint16_t expected_shared[]={7,3,0,4,3,7,4,0};
  Buffer shared(sizeof(initial_shared));
  checked(cudaMemcpyAsync(shared.data,initial_shared,shared.bytes,cudaMemcpyHostToDevice,selected));
  raw=view(shared.data,shared.bytes-2,2,1,2,8,4,8);
  destination=view(static_cast<uint8_t *>(shared.data)+2,shared.bytes-2,2,1,2,8,4,8);
  raw.sample_type=destination.sample_type=CUGEO_RASTER_SAMPLE_UINT16;
  const uint32_t shared_indexes[]={2,1};
  spec.mode=0;spec.indexes=shared_indexes;spec.index_count=2;
  spec.fills=nullptr;spec.fill_count=0;
  options.retained_device_bytes=shared.bytes;
  options.memory_budget_bytes=1U<<20;
  const auto shared_charge=cugeo::raster::mask_cuda_execution::finish_host_bytes(
      spec,raw,nullptr,nullptr,destination,options);
  options.memory_budget_bytes=shared.bytes+shared_charge-1;
  pending=nullptr;
  assert(cugeo_raster_mask_cuda_finish_pixels(&spec,&raw,nullptr,nullptr,
      &destination,&options,&pending,&error)==CUGEO_RASTER_RESOURCE_LIMIT);
  assert(pending==nullptr);
  checked(cudaStreamSynchronize(selected));
  uint16_t actual_shared[8];
  checked(cudaMemcpy(actual_shared,shared.data,shared.bytes,cudaMemcpyDeviceToHost));
  assert(std::memcmp(actual_shared,initial_shared,shared.bytes)==0);
  ++options.memory_budget_bytes;
  execution=cugeo::raster::mask_cuda_execution::finish_pixels(
      spec,raw,nullptr,nullptr,destination,options);
  execution.wait();
  assert(execution.receipt().retained_device_bytes==shared.bytes);
  checked(cudaMemcpy(actual_shared,shared.data,shared.bytes,cudaMemcpyDeviceToHost));
  assert(std::memcmp(actual_shared,expected_shared,shared.bytes)==0);
  execution.close();
}

static void packed_masks(uintptr_t stream, uintptr_t context) {
  const uint8_t pixels[]={0,1,128,255,0,1,0,255,128,255,0,0,1,128,0,1,0,0};
  Buffer source(sizeof(pixels)), output(16);
  const auto selected=reinterpret_cast<cudaStream_t>(stream);
  checked(cudaMemcpyAsync(source.data,pixels,sizeof(pixels),cudaMemcpyHostToDevice,selected));
  checked(cudaMemsetAsync(output.data,93,output.bytes,selected));
  auto raw=view(source.data,source.bytes,9,2,1,9,1,1);
  auto destination=view(static_cast<uint8_t *>(output.data)+1,7,2,2,1,5,1,1);
  cugeo_raster_mask_cuda_options options{};
  options.abi_size=sizeof(options);options.context=context;options.stream=stream;
  options.retained_device_bytes=source.bytes+output.bytes;options.memory_budget_bytes=1U<<20;
  auto job=cugeo::raster::mask_cuda_execution::pack(raw,destination,options);
  job.wait();
  const auto receipt=job.receipt();
  assert(receipt.operation==5 && receipt.output_bytes==4 && receipt.output_extent_bytes==7);
  assert(receipt.host_to_device_bytes==0 && receipt.device_to_host_bytes==0);
  job.close();
  uint8_t actual[16];checked(cudaMemcpy(actual,output.data,16,cudaMemcpyDeviceToHost));
  const uint8_t expected[]={93,0x75,0x80,93,93,93,0x9a,0,93,93,93,93,93,93,93,93};
  assert(std::memcmp(actual,expected,sizeof(expected))==0);
}

static void retained_mask_source(uintptr_t stream) {
  auto source = cugeo::raster::dataset::open("tests/data/dataset_masks/shared_sidecar.tif");
  const std::uint64_t band = 0;
  cugeo_raster_raster destination{};
  auto prepared = cugeo::raster::io::nvtiff::prepared::from_dataset(source, 0, &band,
      cugeo::raster::cuda_stream_ref(stream), destination);
  assert(destination.dtype == CUGEO_RASTER_UINT8 && destination.bands == 1);
  assert(destination.width == 4 && destination.height == 4 && destination.data == nullptr);
  const auto records = prepared.record_cost();
  assert(records.prepared_identity != 0 && records.prepared_bytes != 0 && records.execution_bytes != 0);
  assert(records.sampling_plan_identity == 0 && records.sampling_plan_bytes == 0);
  Buffer output(destination.extent_bytes);
  destination.data = output.data;
  auto execution = prepared.enqueue(destination);
  source.close();
  prepared.close();
  execution.wait();
  uint8_t actual[16];
  checked(cudaMemcpy(actual, output.data, sizeof(actual), cudaMemcpyDeviceToHost));
  assert(std::memcmp(actual, shared_sidecar_masks, sizeof(actual)) == 0);
  execution.close();
}

static void ordinary_outside_window(uintptr_t stream) {
  auto source = cugeo::raster::dataset::open("tests/data/tiff_cuda_masks/all_valid.tif");
  auto request = geometry(4, 4);
  request.window[0] = 9; request.window[1] = 9;
  request.window[2] = 3; request.window[3] = 2;
  request.boundless = 1;
  auto prepared = cugeo::raster::nvtiff_window_prepared::create(source.native_handle(), 0,
      request, 1, cugeo::raster::cuda_stream_ref(stream), true);
  const auto receipt = prepared.receipt();
  assert(receipt.decode_required == 0 && receipt.scratch.extent_bytes == 0);
  const auto records = prepared.record_cost();
  assert(records.prepared_identity != 0 && records.prepared_bytes != 0 && records.execution_bytes != 0);
  assert(records.sampling_plan_identity != 0 && records.sampling_plan_bytes != 0);
  Buffer output(36), status(6);
  checked(cudaMemsetAsync(output.data, 93, output.bytes, reinterpret_cast<cudaStream_t>(stream)));
  cugeo::raster::decode_sampling_io io{};
  io.abi_size = sizeof(io);
  io.decode_scratch = receipt.scratch;
  io.destination.abi_size = sizeof(io.destination);
  io.destination.dtype = CUGEO_RASTER_UINT16;
  io.destination.data = output.data; io.destination.extent_bytes = output.bytes;
  io.destination.width = 3; io.destination.height = 2; io.destination.bands = 3;
  io.destination.row_stride_bytes = 18; io.destination.pixel_stride_bytes = 6;
  io.destination.band_stride_bytes = 2;
  io.status = static_cast<uint8_t *>(status.data); io.status_bytes = status.bytes;
  auto execution = prepared.enqueue(io);
  source.close(); prepared.close();
  execution.wait();
  uint16_t actual[18];
  checked(cudaMemcpy(actual, output.data, sizeof(actual), cudaMemcpyDeviceToHost));
  for (auto value : actual) assert(value == 0);
  execution.close();
}

int main() {
  int devices=0;
  if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0) {
    std::puts("SKIP CUDA mask qualification requires a live device");
    return 77;
  }
  checked(cudaSetDevice(0));
  CUcontext context=nullptr; assert(cuCtxGetCurrent(&context)==CUDA_SUCCESS && context);
  cudaStream_t stream=nullptr;checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  for(uintptr_t selected : {reinterpret_cast<uintptr_t>(stream),uintptr_t{0},uintptr_t{1},uintptr_t{2}}) {
    retained_mask_source(selected);
    ordinary_outside_window(selected);
    packed_masks(selected,reinterpret_cast<uintptr_t>(context));
    conversion_boundaries(selected);
    finish_samples(selected,reinterpret_cast<uintptr_t>(context));
    all_valid(selected,reinterpret_cast<uintptr_t>(context));
    source_compute(selected,reinterpret_cast<uintptr_t>(context));
    shared_backing_primitives(selected,reinterpret_cast<uintptr_t>(context));
    global_destination_origin(selected,reinterpret_cast<uintptr_t>(context));
    leased_output(selected,reinterpret_cast<uintptr_t>(context));
  }
  checked(cudaStreamDestroy(stream));
  std::puts("PASS public C/C++ mask lifecycle, all-valid source, sample/OR/pack/unpack/pixel finishing, four streams, native selection, padding, typed refusal and budget");
}
